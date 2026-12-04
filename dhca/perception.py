"""Stage 3 - coordinate estimation from RGB-D.

Pipeline: instance mask -> depth back-projection -> point cloud -> top-surface
extraction -> minimum-area rectangle -> object pose (x, y, z, yaw) + grasp yaw.

v1 uses the simulator's segmentation buffer as a stand-in for a learned
instance-segmentation model; the geometry part is real and runs on noisy depth.
Swap `_instance_mask` for a learned detector (e.g. Mask R-CNN / SAM) in v2.
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import config as C


@dataclass
class PoseEstimate:
    ok: bool
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    yaw: float = 0.0              # yaw of the box's long axis
    grasp_yaw: float = 0.0        # direction in which the fingers should close
    extent: np.ndarray = field(default_factory=lambda: np.zeros(2))
    n_points: int = 0
    source: str = ""


class Camera:
    def __init__(self, model: mujoco.MjModel, cam_name: str, res: tuple[int, int],
                 depth_noise: float, rng: np.random.Generator, extrinsic_err: dict | None = None,
                 cal_rng: np.random.Generator | None = None):
        """rng: per-frame depth noise. cal_rng: the one-off mounting error (default: rng)."""
        self.m = model
        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        self.name = cam_name
        self.w, self.h = res
        self.noise = depth_noise
        self.rng = rng
        self.r = mujoco.Renderer(model, self.h, self.w)
        fovy = np.deg2rad(model.cam_fovy[self.cam_id])
        self.f = 0.5 * self.h / np.tan(fovy / 2)
        # Calibration error: the software's belief of the camera pose differs from the
        # true mount by a small, fixed offset (sampled once, like a real installation).
        err = extrinsic_err or dict(pos_std=0.0, rot_std_deg=0.0)
        cal = cal_rng if cal_rng is not None else rng
        self.dp = cal.normal(0.0, err["pos_std"], 3)
        rv = np.deg2rad(cal.normal(0.0, err["rot_std_deg"], 3))
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, rv / (np.linalg.norm(rv) + 1e-12), np.linalg.norm(rv))
        Rerr = np.zeros(9)
        mujoco.mju_quat2Mat(Rerr, q)
        self.Rerr = Rerr.reshape(3, 3)

    def capture(self, data):
        r = self.r
        r.update_scene(data, camera=self.cam_id)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        depth = r.render().copy()
        r.disable_depth_rendering()
        seg = self._segmentation()
        if self.noise > 0:
            depth = depth + self.rng.normal(0.0, self.noise, depth.shape)
        return rgb, depth, seg

    def _segmentation(self):
        """Segmentation pass with a bounds-safe id lookup.

        mujoco.Renderer's built-in decoder indexes a table sized by the scene's
        geom count, which overflows in large scenes; decode it ourselves.
        """
        r = self.r
        scn, ctx, rect = r._scene, r._mjr_context, r._rect
        flags = scn.flags.copy()
        try:
            scn.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = True
            scn.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = True
            if r._gl_context:
                r._gl_context.make_current()
            mujoco.mjr_render(rect, scn, ctx)
            rgb = np.empty((self.h, self.w, 3), dtype=np.uint8)
            mujoco.mjr_readPixels(rgb, None, rect, ctx)
        finally:
            scn.flags[:] = flags
        ids = rgb[..., 0].astype(np.int64) + rgb[..., 1].astype(np.int64) * 256 \
            + rgb[..., 2].astype(np.int64) * 65536
        ng = scn.ngeom
        lut = np.full((max(int(ids.max()) + 1, ng + 1), 2), -1, dtype=np.int32)
        geoms = [g for g in scn.geoms[:ng] if g.segid != -1]
        if geoms:
            sid = np.array([g.segid + 1 for g in geoms])
            lut[sid, 0] = [g.objid for g in geoms]
            lut[sid, 1] = [g.objtype for g in geoms]
        out = lut[ids]
        if r._gl_context:
            out = np.flipud(out)
        return out

    def backproject(self, data, depth, mask):
        v, u = np.nonzero(mask)
        d = depth[v, u]
        x = (u + 0.5 - self.w / 2) / self.f * d
        y = -(v + 0.5 - self.h / 2) / self.f * d
        pc = np.stack([x, y, -d], axis=1)              # camera frame (looks along -z)
        R = data.cam_xmat[self.cam_id].reshape(3, 3) @ self.Rerr   # believed orientation
        return pc @ R.T + data.cam_xpos[self.cam_id] + self.dp


def _instance_mask(seg, geom_id):
    return (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & (seg[..., 0] == geom_id)


def min_area_rect(xy: np.ndarray):
    """Rotating search for the minimum-area bounding rectangle of 2-D points."""
    def area(th):
        c, s = np.cos(th), np.sin(th)
        p = xy @ np.array([[c, -s], [s, c]])
        ext = p.max(0) - p.min(0)
        return ext[0] * ext[1], p, ext

    coarse = np.deg2rad(np.arange(0, 90, 1.0))
    th = coarse[int(np.argmin([area(t)[0] for t in coarse]))]
    fine = th + np.deg2rad(np.arange(-1, 1, 0.05))
    th = fine[int(np.argmin([area(t)[0] for t in fine]))]
    _, p, ext = area(th)
    c, s = np.cos(th), np.sin(th)
    centre_rot = (p.max(0) + p.min(0)) / 2
    centre = np.array([[c, -s], [s, c]]) @ centre_rot
    axes = np.array([[c, s], [-s, c]])  # rows: rectangle axes in world xy
    return centre, ext, axes


class PoseEstimator:
    def __init__(self, camera: Camera, min_pixels=12):
        self.cam = camera
        self.min_pixels = min_pixels
        self.last_frame = None  # (rgb, depth, seg) for debugging / portfolio images

    def estimate(self, data, geom_id) -> PoseEstimate:
        rgb, depth, seg = self.cam.capture(data)
        self.last_frame = (rgb, depth, seg)
        mask = _instance_mask(seg, geom_id)
        n = int(mask.sum())
        if n < self.min_pixels:
            return PoseEstimate(ok=False, n_points=n, source=self.cam.name)
        pts = self.cam.backproject(data, depth, mask)
        z_top = np.percentile(pts[:, 2], 90)
        top = pts[pts[:, 2] > z_top - 0.008]
        if len(top) < 6:
            top = pts
        centre, ext, axes = min_area_rect(top[:, :2])
        long_i = int(np.argmax(ext))
        long_axis, short_axis = axes[long_i], axes[1 - long_i]
        # Known object model (CAD prior): centre is half a box-height below the top face.
        z = float(np.median(top[:, 2])) - C.OBJ_HALF[2]
        return PoseEstimate(
            ok=True,
            pos=np.array([centre[0], centre[1], z]),
            yaw=float(np.arctan2(long_axis[1], long_axis[0])),
            grasp_yaw=float(np.arctan2(short_axis[1], short_axis[0])),
            extent=np.array([ext[long_i], ext[1 - long_i]]),
            n_points=n,
            source=self.cam.name,
        )


def yaw_error_sym(a, b, period=np.pi):
    """Smallest angle difference for a shape symmetric under `period` rotation."""
    d = (a - b) % period
    return min(d, period - d)
