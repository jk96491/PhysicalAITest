"""Stage 5 - precise kitting-tray insertion (contact-rich, 1.5 mm total clearance).

Abstraction (Stage 2a): the part is held by a compliant wrist - a mocap "hand"
welded softly to the part (impedance-controlled wrist). The policy commands
small TCP deltas at 20 Hz; contact physics between part and tray is simulated
by MuJoCo. Stage 2b maps the same deltas through the RB-Y1 arm IK.

Uncertainty: the pocket pose comes from perception with error (xy ~1.3 mm,
yaw ~0.8 deg), larger than the 0.75 mm per-side clearance, so open-loop
placement often lands on the wall top. Pockets have a 1.5 mm chamfer.

Policies (all see the same observation, no ground truth):
  OpenLoopPolicy  - rule-based MP only: go to estimate, push straight down
  ForceSearchExpert - scripted force-guided compliance + spiral search
                    (stand-in for teleoperated demonstrations)
  StudentPolicy   - imitation learning (BC, MLP, obs history, action chunk)
"""
import math
from dataclasses import dataclass

import mujoco
import numpy as np

PART_HALF = np.array([0.02, 0.03, 0.02])
CLEAR = 0.00075                  # per side -> 1.5 mm total
CHAMFER = 0.0015
DEPTH = 0.015                    # shallow kitting pocket: the fingers stay above the walls
WALL_T = 0.006
FINGER_RELIEF = 0.024            # half-width of the cut-out in the side walls for the fingers
TABLE_TOP = 0.75
TRAY_FLOOR = TABLE_TOP + 0.01
TRAY_TOP = TRAY_FLOOR + DEPTH
POCKETS = np.array([[-0.035, -0.045], [0.035, -0.045], [-0.035, 0.045], [0.035, 0.045]])
TRAY_POS = np.array([0.0, 0.0])
SEATED_Z = TRAY_FLOOR + PART_HALF[2]

DT_CTRL = 0.05
SUBSTEPS = 50                    # timestep 1 ms
MAX_STEPS = 160                  # 8 s
ACT_MAX = np.array([0.0015, 0.0015, 0.002, np.deg2rad(0.6)])
F_LIMIT = 15.0                   # safety guard: contact force limit (N)
EST_XY_SIGMA = 0.0013
EST_YAW_SIGMA = np.deg2rad(0.8)
START_DZ = 0.02                  # part bottom above tray top at hand-over from MP
FT_NOISE = 0.05
OBS_DIM = 12


def yaw_quat(y):
    return np.array([math.cos(y / 2), 0.0, 0.0, math.sin(y / 2)])


def quat_yaw(q):
    return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


def _wall(body, center, u, half_len, inner, top, floor, rgba):
    """One pocket wall with a 45 deg chamfer on its inner top edge.
    u: outward unit vector (xy), inner: distance from pocket centre to inner face."""
    G = mujoco.mjtGeom
    u3 = np.array([u[0], u[1], 0.0])
    v3 = np.cross([0, 0, 1.0], u3)
    rot = np.column_stack([u3, v3, [0, 0, 1.0]])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, rot.flatten())
    c = np.array([center[0], center[1], 0.0])
    lo_h = (top - CHAMFER - floor) / 2
    body.add_geom(type=G.mjGEOM_BOX, pos=c + u3 * (inner + WALL_T / 2) + [0, 0, floor + lo_h],
                  quat=q, size=[WALL_T / 2, half_len, lo_h], rgba=rgba)
    t_up = WALL_T - CHAMFER
    body.add_geom(type=G.mjGEOM_BOX, pos=c + u3 * (inner + CHAMFER + t_up / 2) + [0, 0, top - CHAMFER / 2],
                  quat=q, size=[t_up / 2, half_len, CHAMFER / 2], rgba=rgba)
    # ramp: box whose face runs from (inner, top-ch) to (inner+ch, top)
    h = 0.002
    xa = (u3 + [0, 0, 1]) / math.sqrt(2)
    za = (-u3 + [0, 0, 1]) / math.sqrt(2)
    rr = np.column_stack([xa, v3, za])
    qr = np.zeros(4)
    mujoco.mju_mat2Quat(qr, rr.flatten())
    mid = c + u3 * (inner + CHAMFER / 2) + [0, 0, top - CHAMFER / 2]
    body.add_geom(type=G.mjGEOM_BOX, pos=mid - za * h, quat=qr,
                  size=[CHAMFER / math.sqrt(2), half_len, h], rgba=rgba)


def add_kitting_tray(body, pockets, z0, plate_half, depth=DEPTH, prefix="pocket", solref=(0.004, 1.0)):
    """Kitting tray on `body` (its frame: z0 = table top). Pockets: list of local (x, y),
    long axis along local y. The tray has contact priority: low friction / stiff contact
    against parts even if the part itself is grippy."""
    G = mujoco.mjtGeom
    floor, top = z0 + 0.01, z0 + 0.01 + depth
    body.add_geom(type=G.mjGEOM_BOX, pos=[0, 0, z0 + 0.005], size=[plate_half[0], plate_half[1], 0.005],
                  rgba=[0.12, 0.13, 0.15, 1])
    wall_rgba = [0.18, 0.2, 0.24, 1]
    hx, hy = PART_HALF[0] + CLEAR, PART_HALF[1] + CLEAR
    for k, (px, py) in enumerate(pockets):
        for u, inner, hl in (((0, 1), hy, hx + CHAMFER + WALL_T), ((0, -1), hy, hx + CHAMFER + WALL_T)):
            _wall(body, (px, py), u, hl, inner, top, floor, wall_rgba)              # end walls
        # side walls (where the fingers are) with a finger-relief cut-out in the middle
        hl = hy + CHAMFER + WALL_T
        seg = (hl - FINGER_RELIEF) / 2
        for u in ((1, 0), (-1, 0)):
            for sgn in (-1, 1):
                _wall(body, (px, py + sgn * (FINGER_RELIEF + seg)), u, seg, hx, top, floor, wall_rgba)
        body.add_site(name=f"{prefix}{k}", pos=[px, py, floor], size=[0.004, 0.004, 0.0005],
                      type=G.mjGEOM_BOX, rgba=[0.2, 0.9, 0.3, 0.0])
    for g in body.geoms:
        g.friction = [0.3, 0.005, 0.0001]
        g.condim = 3
        g.priority = 1
        g.solref, g.solimp = list(solref), [0.95, 0.99, 0.0005, 0.5, 2]    # stiff: <0.01 mm penetration
    return floor, top


def build_insertion_model():
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.001
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    G = mujoco.mjtGeom
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.32, 0.33, 0.35], rgb2=[0.28, 0.29, 0.31], width=512, height=512)
    mat = spec.add_material(name="floor")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    mat.texrepeat = [8, 8]
    wb = spec.worldbody
    wb.add_light(pos=[0.3, -0.4, 2.0], dir=[-0.1, 0.2, -1], diffuse=[0.8, 0.8, 0.8])
    wb.add_light(pos=[-0.5, 0.5, 2.0], dir=[0.2, -0.2, -1], diffuse=[0.4, 0.4, 0.4])
    wb.add_geom(type=G.mjGEOM_PLANE, size=[3, 3, 0.1], material="floor")
    wb.add_geom(type=G.mjGEOM_BOX, pos=[0, 0, TABLE_TOP / 2], size=[0.35, 0.3, TABLE_TOP / 2],
                rgba=[0.55, 0.57, 0.6, 1])
    tray = wb.add_body(name="tray", pos=[TRAY_POS[0], TRAY_POS[1], 0])
    add_kitting_tray(tray, POCKETS, TABLE_TOP, (0.09, 0.115), solref=(0.002, 1.0))

    z0 = TRAY_TOP + START_DZ + PART_HALF[2]
    hand = wb.add_body(name="hand", mocap=True, pos=[0, 0, z0])
    hand.add_geom(type=G.mjGEOM_BOX, pos=[0, 0, PART_HALF[2] + 0.035], size=[0.03, 0.05, 0.02],
                  rgba=[0.85, 0.85, 0.88, 1], contype=0, conaffinity=0)
    for s in (-1, 1):
        hand.add_geom(type=G.mjGEOM_BOX, pos=[s * (PART_HALF[0] + 0.004), 0, PART_HALF[2] - 0.002],
                      size=[0.004, 0.012, 0.016], rgba=[0.3, 0.3, 0.32, 1], contype=0, conaffinity=0)
    part = wb.add_body(name="part", pos=[0, 0, z0])
    part.add_freejoint(name="part_free")
    part.add_geom(name="part", type=G.mjGEOM_BOX, size=PART_HALF.tolist(), mass=0.1,
                  rgba=[0.9, 0.15, 0.15, 1], friction=[0.3, 0.005, 0.0001], condim=3,
                  solref=[0.002, 1.0], solimp=[0.95, 0.99, 0.0005, 0.5, 2])
    eq = spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name1="hand", name2="part",
                           objtype=mujoco.mjtObj.mjOBJ_BODY)
    eq.solref = [-1000.0, -63.0]       # compliant wrist: ~2 N/mm (measured), critically damped
    eq.data = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 30] + [0] * (len(eq.data) - 11)  # anchor, relpose, torquescale
    # torquescale 30: the grasp resists tilting (without it the part cants and wedges)
    wb.add_camera(name="side", pos=[0.35, -0.35, 0.95], xyaxes=[0.7, 0.7, 0, -0.25, 0.25, 0.93])
    model = spec.compile()
    return model


@dataclass
class EpisodeResult:
    success: bool
    steps: int
    max_force: float
    guard_stops: int
    final_xy_err_mm: float
    final_z_err_mm: float
    fallback: bool = False


class InsertionEnv:
    """20 Hz delta-pose control of the compliant wrist; observation without ground truth."""

    def __init__(self, model=None):
        self.m = model or build_insertion_model()
        self.d = mujoco.MjData(self.m)
        self.part_b = self.m.body("part").id
        self.part_g = self.m.geom("part").id
        self.tray_b = self.m.body("tray").id
        self.mocap = self.m.body_mocapid[self.m.body("hand").id]
        self.jadr = self.m.jnt_qposadr[self.m.joint("part_free").id]
        self.rng = np.random.default_rng(0)

    # --- episode ---------------------------------------------------------
    def reset(self, seed):
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.m, self.d)
        k = int(rng.integers(len(POCKETS)))
        self.pocket = np.array([*(TRAY_POS + POCKETS[k]), 0.0])          # true (x, y, yaw)
        err = np.array([*rng.normal(0, EST_XY_SIGMA, 2), rng.normal(0, EST_YAW_SIGMA)])
        err[:2] = np.clip(err[:2], -3 * EST_XY_SIGMA, 3 * EST_XY_SIGMA)
        self.est = self.pocket + err                                          # perception estimate
        self.cmd = np.array([self.est[0], self.est[1], TRAY_TOP + START_DZ + PART_HALF[2], self.est[2]])
        self._set_mocap(self.cmd)
        self.d.qpos[self.jadr:self.jadr + 3] = self.cmd[:3]
        self.d.qpos[self.jadr + 3:self.jadr + 7] = yaw_quat(self.cmd[3])
        mujoco.mj_forward(self.m, self.d)
        for _ in range(200):
            mujoco.mj_step(self.m, self.d)
        self.t = 0
        self.t_contact = -1
        self.prev_act = np.zeros(4)
        self.max_force = 0.0
        self.guard_stops = 0
        self.ft = np.zeros(4)
        self.ft_rng = rng
        return self.obs()

    def _set_mocap(self, c):
        self.d.mocap_pos[self.mocap] = c[:3]
        self.d.mocap_quat[self.mocap] = yaw_quat(c[3])

    def part_pose(self):
        p = self.d.xpos[self.part_b]
        return np.array([p[0], p[1], p[2], quat_yaw(self.d.xquat[self.part_b])])

    def contact_wrench(self):
        """Force/torque on the part from the tray (world frame): Fx, Fy, Fz, Tz."""
        f6 = np.zeros(6)
        F, tz = np.zeros(3), 0.0
        pc = self.d.xpos[self.part_b]
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if self.part_g not in (c.geom1, c.geom2):
                continue
            mujoco.mj_contactForce(self.m, self.d, i, f6)
            fw = c.frame.reshape(3, 3).T @ f6[:3]
            if c.geom1 == self.part_g:     # force is from geom1 on geom2 -> flip for the part
                fw = -fw
            F += fw
            tz += np.cross(c.pos - pc, fw)[2]
        return np.array([F[0], F[1], F[2], tz])

    def obs(self):
        """Robot-side observation: kinematic part pose (measured), commanded pose, F/T, contact time,
        all relative to the *estimated* pocket."""
        pp = self.part_pose()
        rel = np.array([pp[0] - self.est[0], pp[1] - self.est[1], pp[2] - (TRAY_TOP + PART_HALF[2]),
                        pp[3] - self.est[2]])
        crel = np.array([self.cmd[0] - self.est[0], self.cmd[1] - self.est[1],
                         self.cmd[2] - (TRAY_TOP + PART_HALF[2])])
        tc = 0.0 if self.t_contact < 0 else (self.t - self.t_contact) * DT_CTRL
        ft = self.ft + self.ft_rng.normal(0, FT_NOISE, 4) * np.array([1, 1, 1, 0.01])
        return np.concatenate([rel * [1000, 1000, 1000, 57.3], crel * 1000, ft[:3], [ft[3] * 100], [tc]]
                              ).astype(np.float32)

    def step(self, a):
        a = np.clip(np.asarray(a, float), -ACT_MAX, ACT_MAX)
        prev = self.cmd.copy()
        self.cmd = self.cmd + a
        self.cmd[2] = max(self.cmd[2], SEATED_Z - 0.006)       # never command deep into the tray
        fmax = 0.0
        ft = np.zeros(4)
        for k in range(SUBSTEPS):
            self._set_mocap(prev + (self.cmd - prev) * (k + 1) / SUBSTEPS)
            mujoco.mj_step(self.m, self.d)
            if k % 10 == 9:
                w = self.contact_wrench()
                ft += w / (SUBSTEPS / 10)
                fmax = max(fmax, float(np.linalg.norm(w[:3])))
        self.ft = ft
        self.max_force = max(self.max_force, fmax)
        guard = fmax > F_LIMIT
        if guard:                                      # safety guard: back off, keep xy
            self.guard_stops += 1
            self.cmd[2] += 0.004
            self._set_mocap(self.cmd)
            for _ in range(SUBSTEPS):
                mujoco.mj_step(self.m, self.d)
        if self.t_contact < 0 and np.linalg.norm(self.ft[:3]) > 0.5:
            self.t_contact = self.t
        self.t += 1
        self.prev_act = a
        return self.obs(), guard

    def seated_obs(self, o):
        """Robot-side completion check: measured part height near the seated height."""
        return o[2] < (SEATED_Z - TRAY_TOP - PART_HALF[2]) * 1000 + 1.5

    def ground_truth(self):
        pp = self.part_pose()
        xy = 1000 * float(np.linalg.norm(pp[:2] - self.pocket[:2]))
        z = 1000 * float(pp[2] - SEATED_Z)
        ok = xy < 1.2 and abs(z) < 2.0 and abs(pp[3] - self.pocket[2]) < np.deg2rad(2.0)
        return ok, xy, z


# --- policies ------------------------------------------------------------------
class OpenLoopPolicy:
    """Rule-based MP only: straight descent to the estimated pocket, no force feedback."""
    name = "open_loop_mp"

    def reset(self):
        pass

    def act(self, o):
        return np.array([0.0, 0.0, -ACT_MAX[2] if o[2] > 3.0 else -0.0008, 0.0])


class ForceSearchExpert:
    """Scripted force-guided insertion (no ground truth): compliance on the chamfer,
    Archimedean spiral search when stuck on the wall top, yaw compliance from Tz."""
    name = "force_search_expert"
    PRESS_DZ = 0.0008              # command 0.8 mm below contact -> ~1.6 N press
    R_MAX = 0.0045                 # ~3.5 sigma of the perception error

    def __init__(self, pitch=0.0014, arc=0.0012):
        self.pitch, self.arc = pitch, arc

    def reset(self):
        self.mode, self.theta, self.stuck = "descend", 0.0, 0

    def act(self, o):
        relz = o[2] / 1000                  # part bottom height above the tray top (0 = touching)
        cx, cy, cz = o[4] / 1000, o[5] / 1000, o[6] / 1000
        fx, fy, fz, tz = o[7], o[8], o[9], o[10] / 100
        a = np.zeros(4)
        comp = 0.0004 * np.array([fx, fy])                          # lateral compliance (m per N)
        if relz < -0.0006:                  # dropped into the pocket mouth
            self.mode = "insert"
        if self.mode == "descend":
            a[2] = -ACT_MAX[2] if relz > 0.003 and fz < 0.5 else -0.0008   # slow near contact
            a[:2] = comp - 0.3 * np.array([cx, cy])                   # stay on the estimate
            if fz > 1.5 and np.linalg.norm([fx, fy]) < 0.6 * fz:
                self.stuck += 1
            if self.stuck >= 2:
                self.mode = "search"
        elif self.mode == "search":         # ride on the wall top with a constant light press
            self.theta += self.arc / max(self.pitch * self.theta / (2 * math.pi), self.arc)
            r = self.pitch * self.theta / (2 * math.pi)
            if r > self.R_MAX:                    # restart the spiral
                self.theta, r = 0.0, 0.0
            tgt = np.array([r * math.cos(self.theta), r * math.sin(self.theta)])
            a[:2] = np.clip(tgt - np.array([cx, cy]), -0.001, 0.001) + 2 * comp
            a[2] = (-self.PRESS_DZ) - cz                               # position-based press
        else:  # insert: comply laterally and in yaw, push down
            a[:2] = comp
            a[3] = 0.1 * tz
            a[2] = -0.0012 if fz < 3.0 else 0.0
        return np.clip(a, -ACT_MAX, ACT_MAX)


def run_episode(env: InsertionEnv, policy, seed, max_steps=MAX_STEPS, noise=0.0, record=None,
                fallback=None, viewer=None, realtime=False):
    """Run one insertion. noise: DART action noise (fraction of ACT_MAX) for demo collection.
    record: list to append (obs, expert_action) pairs to. fallback: policy used if the
    first one times out (safety-net path)."""
    import time
    o = env.reset(seed)
    policy.reset()
    rng = np.random.default_rng(seed + 10_000)
    used_fb = False
    pol = policy
    seated_for = 0
    for t in range(max_steps):
        if fallback is not None and not used_fb and t == int(max_steps * 0.6):
            ok_now = env.seated_obs(o)
            if not ok_now:
                pol, used_fb = fallback, True
                pol.reset()
        a = pol.act(o)
        if record is not None:
            record.append((o.copy(), a.copy()))
        if noise > 0:
            a = a + rng.normal(0, noise, 4) * ACT_MAX
        t0 = time.time()
        o, _ = env.step(a)
        if viewer is not None:
            viewer.sync()
            if realtime:
                time.sleep(max(0.0, DT_CTRL - (time.time() - t0)))
        seated_for = seated_for + 1 if env.seated_obs(o) else 0
        if seated_for >= 3:
            break
    ok, xy, z = env.ground_truth()
    return EpisodeResult(ok, env.t, env.max_force, env.guard_stops, xy, z, used_fb)
