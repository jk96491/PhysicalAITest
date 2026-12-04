"""Scene construction: Franka Panda + floor + boxes + cameras, built with MjSpec."""
from dataclasses import dataclass

import mujoco
import numpy as np

from . import config as C
from .factory import add_factory


@dataclass
class SceneIds:
    tcp_site: int
    cam_site: int
    wrist_cam: int
    overhead_cam: int
    obj_bodies: list
    obj_geoms: list
    obj_qpos_adr: list
    finger_bodies: tuple
    arm_bodies: set


def build_model(n_objects: int = C.N_OBJECTS, factory: bool = True) -> tuple[mujoco.MjModel, SceneIds]:
    if not C.PANDA_XML.exists():
        raise FileNotFoundError(
            f"Panda model not found at {C.PANDA_XML}. Run setup (see README) to fetch mujoco_menagerie."
        )
    spec = mujoco.MjSpec.from_file(str(C.PANDA_XML))
    spec.option.timestep = 0.002

    # Franka arms run internal gravity compensation; emulate it so the joint
    # position servos track accurately.
    for body in spec.bodies:
        if body.name.startswith("link") or body.name in ("hand", "left_finger", "right_finger"):
            body.gravcomp = 1.0

    # Stronger gripper (the stock tendon servo is soft for 80 g boxes).
    act = spec.actuator("actuator8")
    act.gainprm[0] *= 3.0
    act.biasprm[1] *= 3.0
    act.biasprm[2] *= 3.0

    wb = spec.worldbody
    if factory:
        add_factory(spec)
    else:
        wb.add_light(pos=[0.4, 0.0, 2.5], dir=[0, 0, -1], diffuse=[0.7, 0.7, 0.7])
        wb.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.05],
                    rgba=[0.30, 0.34, 0.40, 1])
    # pick area marker (visual only)
    wb.add_geom(name="work_area", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.14, 0.22, 0.0003], pos=[0.50, 0.08, 0.0015],
                rgba=[0.95, 0.95, 0.95, 0.35], contype=0, conaffinity=0)

    for i in range(n_objects):
        b = wb.add_body(name=f"obj{i}", pos=[0.5, 0.1 * i, C.OBJ_HALF[2]])
        b.add_freejoint(name=f"obj{i}_free")
        b.add_geom(name=f"obj{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=C.OBJ_HALF.tolist(),
                   mass=C.OBJ_MASS, rgba=[0.5, 0.5, 0.5, 1], friction=[1.5, 0.02, 0.002],
                   condim=4)

    # Coarse global camera, looking straight down (MuJoCo cameras look along -z).
    wb.add_camera(name="overhead", pos=[0.50, 0.08, 1.25], quat=[1, 0, 0, 0], fovy=45)

    hand = spec.body("hand")
    hand.add_site(name="tcp", pos=[0, 0, C.TCP_OFFSET], size=[0.004, 0.004, 0.004],
                  rgba=[1, 0, 0, 0.6], group=4)
    # Eye-in-hand camera: rotate 180 deg about x so it looks along +z of the hand.
    hand.add_camera(name="wrist", pos=C.WRIST_CAM_OFFSET.tolist(), quat=[0, 1, 0, 0], fovy=58)
    hand.add_site(name="wrist_cam", pos=C.WRIST_CAM_OFFSET.tolist(), quat=[0, 1, 0, 0],
                  size=[0.004, 0.004, 0.004], group=4)

    model = spec.compile()

    name2id = lambda t, n: mujoco.mj_name2id(model, t, n)  # noqa: E731
    obj_bodies = [name2id(mujoco.mjtObj.mjOBJ_BODY, f"obj{i}") for i in range(n_objects)]
    ids = SceneIds(
        tcp_site=name2id(mujoco.mjtObj.mjOBJ_SITE, "tcp"),
        cam_site=name2id(mujoco.mjtObj.mjOBJ_SITE, "wrist_cam"),
        wrist_cam=name2id(mujoco.mjtObj.mjOBJ_CAMERA, "wrist"),
        overhead_cam=name2id(mujoco.mjtObj.mjOBJ_CAMERA, "overhead"),
        obj_bodies=obj_bodies,
        obj_geoms=[name2id(mujoco.mjtObj.mjOBJ_GEOM, f"obj{i}") for i in range(n_objects)],
        obj_qpos_adr=[model.jnt_qposadr[model.body_jntadr[b]] for b in obj_bodies],
        finger_bodies=(name2id(mujoco.mjtObj.mjOBJ_BODY, "left_finger"),
                       name2id(mujoco.mjtObj.mjOBJ_BODY, "right_finger")),
        arm_bodies={name2id(mujoco.mjtObj.mjOBJ_BODY, n)
                    for n in [f"link{k}" for k in range(1, 8)] + ["hand"]},  # link0 is bolted down
    )
    return model, ids


def yaw_to_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def randomize_scene(model, data, ids: SceneIds, rng: np.random.Generator) -> list[int]:
    """Reset the robot to home and scatter boxes with random poses and priorities."""
    mujoco.mj_resetData(model, data)
    data.qpos[:C.N_ARM] = C.HOME_Q
    data.qpos[7:9] = 0.04
    data.ctrl[:C.N_ARM] = C.HOME_Q
    data.ctrl[7] = C.GRIPPER_OPEN

    n = len(ids.obj_bodies)
    positions = []
    while len(positions) < n:
        p = np.array([rng.uniform(*C.SPAWN_X), rng.uniform(*C.SPAWN_Y)])
        if all(np.linalg.norm(p - q) > C.SPAWN_MIN_DIST for q in positions):
            positions.append(p)
    values = [int(v) for v in rng.integers(1, 4, size=n)]
    for i in range(n):
        adr = ids.obj_qpos_adr[i]
        data.qpos[adr:adr + 3] = [positions[i][0], positions[i][1], C.OBJ_HALF[2] + 1e-3]
        data.qpos[adr + 3:adr + 7] = yaw_to_quat(rng.uniform(-np.pi, np.pi))
        model.geom_rgba[ids.obj_geoms[i]] = C.VALUE_RGBA[values[i]]
    mujoco.mj_forward(model, data)
    return values


def object_ground_truth(data, ids: SceneIds, i: int) -> tuple[np.ndarray, float]:
    b = ids.obj_bodies[i]
    R = data.xmat[b].reshape(3, 3)
    # yaw of the box's long (local y) axis, matching PoseEstimate.yaw
    return data.xpos[b].copy(), float(np.arctan2(R[1, 1], R[0, 1]))


def panda_arm_spec(model, ids: SceneIds):
    """ArmSpec for the fixed Franka Panda of the v1 cell."""
    from .arm import ArmSpec, actuator_ids, joint_indices
    qadr, dadr, lo, hi = joint_indices(model, [f"joint{k}" for k in range(1, 8)])
    fq, _, _, _ = joint_indices(model, ["finger_joint1", "finger_joint2"])
    return ArmSpec(
        name="panda", qpos_adr=qadr, dof_adr=dadr,
        ctrl_ids=actuator_ids(model, [f"actuator{k}" for k in range(1, 8)]),
        lo=lo, hi=hi, home_q=C.HOME_Q.copy(), clear_q=C.CLEAR_Q.copy(),
        gripper_ctrl=int(actuator_ids(model, ["actuator8"])[0]),
        grip_open=C.GRIPPER_OPEN, grip_closed=C.GRIPPER_CLOSED,
        finger_qpos_adr=tuple(fq), finger_bodies=ids.finger_bodies,
        monitored_bodies=ids.arm_bodies, tcp_site=ids.tcp_site, cam_site=ids.cam_site,
        cam_name="wrist", wrist_bodies={mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")})


def panda_seed_fn(pos):
    """Extra IK seed for the Panda: point joint 1 at the target."""
    q = C.HOME_Q.copy()
    q[0] = np.arctan2(pos[1], pos[0])
    return [q]
