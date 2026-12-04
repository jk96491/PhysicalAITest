"""v2 scene: Rainbow Robotics RB-Y1 wheeled humanoid in a factory with stations.

Layout (top view, floor z = 0)

      rack            pallets                     Infeed A (table)
                                                      [dock]
     Packing  |  AGV  |     HOME ->      [island]
     (tote)   | lane  |                                [dock]
                                                  Infeed B (table)      CNC
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import config as C
from . import mobile_config as M
from .arm import ArmSpec, actuator_ids, body_id, joint_indices
from .factory import add_factory, euler_quat
from .insertion import add_kitting_tray

G = mujoco.mjtGeom


def rot2(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def dock_to_world(dock, local_xy):
    x, y, yaw = dock
    return np.array([x, y]) + rot2(yaw) @ np.asarray(local_xy, float)


@dataclass
class Station:
    name: str
    kind: str
    label: str
    dock: tuple
    table_center: np.ndarray
    yaw: float
    top_z: float
    geom_ids: set = field(default_factory=set)


@dataclass
class MobileIds:
    base_body: int
    base_qadr: int
    base_dadr: int
    wheel_act: tuple            # (left, right)
    wheel_radius: float
    track_width: float
    torso_act: np.ndarray
    torso_qadr: np.ndarray
    head_act: np.ndarray
    head_qadr: np.ndarray
    arms: dict                  # side -> ArmSpec
    head_cam: int
    part_bodies: list
    part_geoms: list
    part_qadr: list
    agv_mocap: int
    agv_geoms: set
    barrier_mocap: dict
    barrier_geoms: set
    stations: dict
    obstacles: list             # (cx, cy, hx, hy, yaw) static rectangles for the nav map
    robot_bodies: set
    base_geoms: set
    kit_sites: dict = field(default_factory=dict)      # side -> pocket site ids (floor centre)
    kit_geoms: set = field(default_factory=set)
    grasp_eq: dict = field(default_factory=dict)       # (side, part) -> weld equality id


def _arm_spec(model, side, cam_site_name, cam_name):
    s = side[0]  # 'r' / 'l'
    qadr, dadr, lo, hi = joint_indices(model, [f"{side}_arm_{k}" for k in range(7)])
    fq, _, _, _ = joint_indices(model, [f"gripper_finger_{s}1", f"gripper_finger_{s}2"])
    mon = {body_id(model, f"link_{side}_arm_{k}") for k in range(7)}
    mon.add(body_id(model, f"EE_BODY_{s.upper()}"))
    act = actuator_ids(model, [f"{side}_arm_{k}_act" for k in range(1, 8)])
    # usable range = joint range intersected with the servo's ctrlrange
    lo = np.maximum(lo, model.actuator_ctrlrange[act, 0])
    hi = np.minimum(hi, model.actuator_ctrlrange[act, 1])
    return ArmSpec(
        name=side, qpos_adr=qadr, dof_adr=dadr,
        ctrl_ids=act, lo=lo, hi=hi, home_q=M.ARM_HOME[side].copy(), clear_q=M.ARM_TUCK[side].copy(),
        gripper_ctrl=int(actuator_ids(model, [f"{side}_finger_act"])[0]),
        grip_open=M.GRIP_OPEN, grip_closed=M.GRIP_CLOSED,
        finger_qpos_adr=tuple(fq),
        finger_bodies=(body_id(model, f"ee_finger_{s}1"), body_id(model, f"ee_finger_{s}2")),
        monitored_bodies=mon,
        tcp_site=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"tcp_{s}"),
        cam_site=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, cam_site_name),
        cam_name=cam_name, gap_sign=-1.0,
        wrist_bodies={body_id(model, f"link_{side}_arm_6"), body_id(model, f"EE_BODY_{s.upper()}")})


def build_mobile_model(n_parts=None):
    n_parts = n_parts or M.PARTS_PER_STATION * 2
    spec = mujoco.MjSpec.from_file(str(M.RBY1_XML))
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 100          # as in the menagerie RB-Y1 scene: stiff friction cone
    spec.option.noslip_iterations = 3   # removes slow grip creep of carried parts

    # --- drivetrain: grippy wheels, low-friction casters, stronger wheel servos
    for g in spec.body("base").geoms:
        g.friction = [0.02, 0.001, 0.001]
    for side in "rl":
        for g in spec.body(f"wheel_{side}").geoms:
            g.friction = [1.5, 0.01, 0.001]
    for a in ("left_wheel_act", "right_wheel_act"):
        act = spec.actuator(a)
        act.gainprm[0] = M.WHEEL_KV
        act.biasprm[2] = -M.WHEEL_KV
        act.forcelimited = 1
        act.forcerange = [-60, 60]

    # --- grippers: stiff finger coupling (the stock soft equality lets the fingers drift
    # apart under load, and the coupling force then slowly pushes the part out)
    for eq in spec.equalities:
        if eq.name in ("right_finger", "left_finger"):
            eq.solref = [0.004, 1.0]
            eq.solimp = [0.98, 0.995, 0.001, 0.5, 2.0]

    # --- tool sites & cameras on both wrists, camera on the head
    for side, s in (("right", "r"), ("left", "l")):
        l6 = spec.body(f"link_{side}_arm_6")
        # site axes: x = link y, y = link x (finger travel), z = -link z (approach)
        l6.add_site(name=f"tcp_{s}", pos=[0, 0, M.TCP_Z], quat=[0, 0.7071068, 0.7071068, 0],
                    size=[0.005] * 3, group=4)
        cpos = M.WRIST_CAM_POS * [1, 1 if s == "r" else -1, 1]
        l6.add_camera(name=f"wrist_{s}", pos=cpos.tolist(), quat=[1, 0, 0, 0], fovy=62)
        l6.add_site(name=f"wrist_cam_{s}", pos=cpos.tolist(), size=[0.004] * 3, group=4)
    Rh = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)   # look along head +x
    qh = np.zeros(4)
    mujoco.mju_mat2Quat(qh, Rh.ravel())
    spec.body("link_head_2").add_camera(name="head_cam", pos=[0.09, 0, 0.04], quat=qh.tolist(),
                                       fovy=70)

    add_factory(spec, floor_z=0.0, cell=False)
    # low floor friction: the passive casters must slide (MuJoCo uses the max of both geoms);
    # the drive wheels carry their own high friction
    spec.geom("factory_floor").friction = [0.02, 0.001, 0.001]
    wb = spec.worldbody
    obstacles = []
    YELLOW, STEEL, DARK = [0.96, 0.78, 0.05, 1], [0.55, 0.57, 0.60, 1], [0.2, 0.22, 0.25, 1]

    # --- stations -----------------------------------------------------------
    stations = {}
    for name, cfg in M.STATIONS.items():
        dock = cfg["dock"]
        yaw = dock[2]
        c = dock_to_world(dock, [M.DOCK_STANDOFF + M.TABLE_HALF[1], 0.0])
        top = M.TABLE_H
        g = wb.add_geom(name=f"table_{name}", type=G.mjGEOM_BOX,
                        pos=[c[0], c[1], top - 0.02],
                        size=[M.TABLE_HALF[1], M.TABLE_HALF[0], 0.02],
                        rgba=[0.62, 0.64, 0.66, 1], friction=[1.0, 0.01, 0.001])
        g.quat = euler_quat([0, 0, yaw])
        for lx in (-1, 1):
            for ly in (-1, 1):
                p = c + rot2(yaw) @ [lx * (M.TABLE_HALF[1] - 0.04), ly * (M.TABLE_HALF[0] - 0.04)]
                wb.add_geom(type=G.mjGEOM_BOX, pos=[p[0], p[1], (top - 0.04) / 2],
                            size=[0.025, 0.025, (top - 0.04) / 2], rgba=STEEL,
                            contype=0, conaffinity=0)
        # dock marking on the floor + station sign
        for k, (lx, ly, hx, hy) in enumerate([(0, 0.40, 0.42, 0.015), (0, -0.40, 0.42, 0.015),
                                              (-0.42, 0, 0.015, 0.40)]):
            p = dock_to_world(dock, [lx, ly])
            mg = wb.add_geom(type=G.mjGEOM_BOX, pos=[p[0], p[1], 0.001], size=[hx, hy, 0.001],
                             rgba=YELLOW, contype=0, conaffinity=0)
            mg.quat = euler_quat([0, 0, yaw])
        sp = dock_to_world(dock, [M.DOCK_STANDOFF + 2 * M.TABLE_HALF[1] + 0.03, 0.0])
        wb.add_geom(type=G.mjGEOM_BOX, pos=[sp[0], sp[1], 1.25], size=[0.015, 0.015, 0.5],
                    rgba=STEEL, contype=0, conaffinity=0)
        sg = wb.add_geom(type=G.mjGEOM_BOX, pos=[sp[0], sp[1], 1.75], size=[0.01, 0.30, 0.10],
                         rgba=[0.1, 0.45, 0.8, 1] if cfg["kind"] == "infeed" else [0.15, 0.65, 0.3, 1],
                         contype=0, conaffinity=0)
        sg.quat = euler_quat([0, 0, yaw])
        obstacles.append((c[0], c[1], M.TABLE_HALF[1], M.TABLE_HALF[0], yaw))
        stations[name] = Station(name, cfg["kind"], cfg["label"], dock, c, yaw, top)

        if cfg["kind"] == "pack":   # kitting tray (1.5 mm clearance pockets) on the packing table
            tc = dock_to_world(dock, [M.KIT_CENTER_X, 0.0])
            kit = wb.add_body(name="kit_tray", pos=[tc[0], tc[1], 0], quat=euler_quat([0, 0, yaw]))
            add_kitting_tray(kit, M.KIT_POCKETS["right"] + M.KIT_POCKETS["left"], top,
                             (0.10, 0.38), prefix="kit", solref=(0.004, 1.0))

    # --- island shelving between the stations (forces the planner around it)
    ix, iy, ihx, ihy = 1.75, 0.35, 0.2, 0.35
    wb.add_geom(name="island", type=G.mjGEOM_BOX, pos=[ix, iy, 0.8], size=[ihx, ihy, 0.8],
                rgba=[0.93, 0.42, 0.08, 1])
    for z in (0.4, 0.9, 1.4):
        wb.add_geom(type=G.mjGEOM_BOX, pos=[ix, iy, z + 0.12], size=[ihx * 0.8, ihy * 0.9, 0.11],
                    rgba=[0.70, 0.52, 0.32, 1], contype=0, conaffinity=0)
    obstacles.append((ix, iy, ihx, ihy, 0.0))

    # --- AGV lane floor marking + moving AGV (mocap) --------------------------
    for sx in (-1, 1):
        for k in range(24):
            y = M.AGV_Y[0] - 0.6 + k * 0.25
            wb.add_geom(type=G.mjGEOM_BOX, pos=[M.AGV_LANE_X + sx * 0.6, y, 0.001],
                        size=[0.02, 0.08, 0.001], rgba=YELLOW, contype=0, conaffinity=0)
    agv = wb.add_body(name="agv", mocap=True, pos=[M.AGV_LANE_X, M.AGV_Y[0], 0])
    ah = M.AGV_HALF
    agv.add_geom(name="agv_body", type=G.mjGEOM_BOX, pos=[0, 0, ah[2] + 0.02],
                 size=[ah[1], ah[0], ah[2]], rgba=[0.95, 0.65, 0.05, 1])
    agv.add_geom(name="agv_top", type=G.mjGEOM_BOX, pos=[0, 0, 2 * ah[2] + 0.03],
                 size=[ah[1] - 0.02, ah[0] - 0.02, 0.01], rgba=DARK, contype=0, conaffinity=0)
    agv.add_geom(name="agv_load", type=G.mjGEOM_BOX, pos=[0, 0.05, 2 * ah[2] + 0.20],
                 size=[0.25, 0.30, 0.16], rgba=[0.70, 0.52, 0.32, 1], contype=0, conaffinity=0)
    agv.add_geom(name="agv_beacon", type=G.mjGEOM_CYLINDER, pos=[0.25, ah[0] - 0.08, 2 * ah[2] + 0.10],
                 size=[0.03, 0.06, 0], rgba=[1.0, 0.5, 0.0, 1], contype=0, conaffinity=0)
    for sy in (-1, 1):
        agv.add_geom(type=G.mjGEOM_BOX, pos=[0, sy * (ah[0] + 0.005), ah[2] + 0.02],
                     size=[ah[1] - 0.05, 0.004, 0.02], rgba=[0.1, 0.1, 0.1, 1],
                     contype=0, conaffinity=0)

    # --- static obstacles from the building decor (for the nav map) ----------
    obstacles += [(-4.6, -1.0, 0.6, 4.1, 0.0),                  # pallet rack
                  (-2.4, -3.2, 0.6, 0.55, 0.0), (-1.2, -3.2, 0.6, 0.55, 0.0), (3.8, 3.4, 0.6, 0.55, 0.0),
                  (4.6, -3.2, 1.0, 0.8, 0.0)]                   # CNC cell
    for x in (-3.0, 1.5, 6.0):
        for y in (-4.5, 4.5):
            obstacles.append((x, y - 0.055, 0.15, 0.15, 0.0))
    obstacles += [(-6.0, 0, 0.2, 8, 0), (9.0, 0, 0.2, 8, 0), (1.5, -8.0, 7.5, 0.2, 0), (1.5, 8.0, 7.5, 0.2, 0)]

    # --- maintenance barriers (mocap, visual only; parked underground) --------
    for name in ("A", "B"):
        bb = wb.add_body(name=f"barrier_{name}", mocap=True, pos=[0, 0, -5])
        for k in range(5):           # red/white striped beam
            bb.add_geom(type=G.mjGEOM_BOX, pos=[0, -0.40 + k * 0.2, 0.85], size=[0.03, 0.1, 0.06],
                        rgba=[0.9, 0.1, 0.1, 1] if k % 2 == 0 else [0.95, 0.95, 0.95, 1],
                        contype=0, conaffinity=0)
        for sy in (-0.5, 0.5):
            bb.add_geom(type=G.mjGEOM_BOX, pos=[0, sy, 0.45], size=[0.03, 0.03, 0.45],
                        rgba=[0.2, 0.2, 0.2, 1], contype=0, conaffinity=0)
            bb.add_geom(type=G.mjGEOM_CYLINDER, pos=[-0.35, sy, 0.18], size=[0.10, 0.18, 0],
                        rgba=[1.0, 0.45, 0.0, 1], contype=0, conaffinity=0)     # traffic cones
        bb.add_geom(type=G.mjGEOM_BOX, pos=[0, 0, 1.12], size=[0.02, 0.28, 0.12],
                    rgba=[1.0, 0.85, 0.0, 1], contype=0, conaffinity=0)          # warning sign
    # facility camera (looks straight down; image top = +y = station A)
    wb.add_camera(name="facility", pos=[1.0, 0.0, 4.4], quat=[1, 0, 0, 0], fovy=62)   # below the roof truss

    # --- parts ----------------------------------------------------------------
    for i in range(n_parts):
        b = wb.add_body(name=f"part{i}", pos=[10 + i, 10, C.OBJ_HALF[2]])
        b.add_freejoint(name=f"part{i}_free")
        b.add_geom(name=f"part{i}", type=G.mjGEOM_BOX, size=C.OBJ_HALF.tolist(), mass=C.OBJ_MASS,
                   rgba=[0.5, 0.5, 0.5, 1], friction=[2.0, 0.1, 0.005], condim=4)

    # assisted grasp: one (inactive) weld per arm x part, switched on after the tactile
    # check confirms a grasp. The stock gripper collides with two spheres (point contacts),
    # so without it carried parts pivot and slip in the fingers. Part-vs-tray contact
    # during insertion is still fully simulated.
    for s_ in "rl":
        side = "right" if s_ == "r" else "left"
        for i in range(n_parts):
            eq = spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name=f"grasp_{s_}{i}",
                                   name1=f"link_{side}_arm_6", name2=f"part{i}",
                                   objtype=mujoco.mjtObj.mjOBJ_BODY)
            eq.active = False
            eq.solref = [0.004, 1.0]
    spec.visual.global_.azimuth = 135
    spec.visual.global_.elevation = -30
    spec.stat.center = [0.5, 0.0, 0.6]
    spec.stat.extent = 4.0

    model = spec.compile()

    # --- ids --------------------------------------------------------------------
    bid = lambda n: body_id(model, n)  # noqa: E731
    base = bid("base")
    robot_bodies = {b for b in range(model.nbody) if _is_descendant(model, b, base)}
    wheel_geom = next(g for g in range(model.ngeom)
                      if model.geom_bodyid[g] == bid("wheel_r") and model.geom_contype[g])
    wheel_radius = float(model.geom_aabb[wheel_geom][5])
    for st in stations.values():
        st.geom_ids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"table_{st.name}")}
    tq, _, _, _ = joint_indices(model, [f"torso_{k}" for k in range(6)])
    hq, _, _, _ = joint_indices(model, ["head_0", "head_1"])
    free_j = model.body_jntadr[base]
    parts_b = [bid(f"part{i}") for i in range(n_parts)]
    agv_b = bid("agv")
    ids = MobileIds(
        base_body=base, base_qadr=int(model.jnt_qposadr[free_j]),
        base_dadr=int(model.jnt_dofadr[free_j]),
        wheel_act=tuple(actuator_ids(model, ["left_wheel_act", "right_wheel_act"])),
        wheel_radius=wheel_radius, track_width=0.53,
        torso_act=actuator_ids(model, [f"link{k}_act" for k in range(1, 7)]),
        torso_qadr=tq,
        head_act=actuator_ids(model, ["head_0_act", "head_1_act"]), head_qadr=hq,
        arms={"right": _arm_spec(model, "right", "wrist_cam_r", "wrist_r"),
              "left": _arm_spec(model, "left", "wrist_cam_l", "wrist_l")},
        head_cam=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam"),
        part_bodies=parts_b,
        part_geoms=[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"part{i}") for i in range(n_parts)],
        part_qadr=[int(model.jnt_qposadr[model.body_jntadr[b]]) for b in parts_b],
        agv_mocap=int(model.body_mocapid[agv_b]),
        barrier_mocap={k: int(model.body_mocapid[bid(f"barrier_{k}")]) for k in ("A", "B")},
        barrier_geoms={g for g in range(model.ngeom)
                       if model.geom_bodyid[g] in (bid("barrier_A"), bid("barrier_B"))},
        agv_geoms={g for g in range(model.ngeom) if model.geom_bodyid[g] == agv_b},
        kit_sites={"right": [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"kit{k}") for k in range(4)],
                   "left": [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"kit{k}") for k in range(4, 8)]},
        grasp_eq={(sd, i): mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"grasp_{sd[0]}{i}")
                  for sd in ("right", "left") for i in range(n_parts)},
        kit_geoms={g for g in range(model.ngeom) if model.geom_bodyid[g] == bid("kit_tray")},
        stations=stations, obstacles=obstacles, robot_bodies=robot_bodies,
        base_geoms={g for g in range(model.ngeom) if model.geom_bodyid[g] in
                    {base, bid("wheel_r"), bid("wheel_l")}},
    )
    return model, ids


def _is_descendant(model, b, root):
    while b > 0:
        if b == root:
            return True
        b = model.body_parentid[b]
    return b == root


# ----------------------------------------------------------------------------- state
def base_pose(data, ids: MobileIds):
    q = data.qpos[ids.base_qadr:ids.base_qadr + 7]
    yaw = np.arctan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2))
    return np.array([q[0], q[1], yaw])


def base_frame(data, ids: MobileIds):
    """(origin, R) of the base for workspace checks."""
    b = ids.base_body
    return data.xpos[b].copy(), data.xmat[b].reshape(3, 3).copy()


def set_posture(model, data, ids: MobileIds, torso=None, head=None, arms=None):
    """Teleport joints and set matching servo targets (used at reset)."""
    if torso is not None:
        data.qpos[ids.torso_qadr] = torso
        data.ctrl[ids.torso_act] = torso
    if head is not None:
        data.qpos[ids.head_qadr] = head
        data.ctrl[ids.head_act] = head
    for side, q in (arms or {}).items():
        a = ids.arms[side]
        data.qpos[a.qpos_adr] = q
        data.ctrl[a.ctrl_ids] = q
        data.ctrl[a.gripper_ctrl] = M.GRIP_OPEN
        for fa in a.finger_qpos_adr:
            data.qpos[fa] = M.GRIP_OPEN


def randomize_mobile(model, data, ids: MobileIds, rng):
    """Reset robot at HOME and spawn parts on the infeed tables.

    Returns a list of dicts: value, station, side (arm that can reach it).
    """
    mujoco.mj_resetData(model, data)
    a = ids.base_qadr
    x, y, yaw = M.HOME
    data.qpos[a:a + 3] = [x, y, 0.0]
    data.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    set_posture(model, data, ids, torso=M.TORSO_DRIVE, head=M.HEAD_DRIVE,
                arms={"right": M.ARM_TUCK["right"], "left": M.ARM_TUCK["left"]})
    data.ctrl[list(ids.wheel_act)] = 0.0
    data.mocap_pos[ids.agv_mocap] = [M.AGV_LANE_X, M.AGV_Y[0], 0.0]
    for k, mid in ids.barrier_mocap.items():
        data.mocap_pos[mid] = [0, 0, -5]

    infeed = [s for s in ids.stations.values() if s.kind == "infeed"]
    parts = []
    k = 0
    for st in infeed:
        placed = []
        for _ in range(M.PARTS_PER_STATION):
            for _try in range(100):
                side = "right" if rng.random() < 0.5 else "left"
                lx = rng.uniform(*M.PART_X)
                ly = rng.uniform(*M.PART_Y_ABS) * (-1 if side == "right" else 1)
                if all(np.hypot(lx - px, ly - py) > 0.11 for px, py in placed):
                    break
            placed.append((lx, ly))
            w = dock_to_world(st.dock, [lx, ly])
            qa = ids.part_qadr[k]
            pyaw = rng.uniform(-np.pi, np.pi)
            data.qpos[qa:qa + 3] = [w[0], w[1], st.top_z + C.OBJ_HALF[2] + 1e-3]
            data.qpos[qa + 3:qa + 7] = [np.cos(pyaw / 2), 0, 0, np.sin(pyaw / 2)]
            v = int(rng.integers(1, 4))
            model.geom_rgba[ids.part_geoms[k]] = C.VALUE_RGBA[v]
            parts.append(dict(value=v, station=st.name, side=side))
            k += 1
    mujoco.mj_forward(model, data)
    return parts


def place_barrier(data, ids: MobileIds, station):
    """Put the maintenance barrier in front of an infeed station (visual only)."""
    st = ids.stations[station]
    p = dock_to_world(st.dock, [-0.15, 0.0])
    yaw = st.dock[2]
    mid = ids.barrier_mocap[station]
    data.mocap_pos[mid] = [p[0], p[1], 0.0]
    data.mocap_quat[mid] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    c = dock_to_world(st.dock, [-0.32, 0.0])
    return (c[0], c[1], 0.25, 0.62, yaw)      # map rectangle (cx, cy, hx, hy, yaw)


def render_facility(model, data, size=(640, 480), ids=None, labels=True):
    """Facility-camera image for the VLM planner, with HMI-style zone labels."""
    from PIL import Image, ImageDraw, ImageFont
    r = mujoco.Renderer(model, size[1], size[0])
    r.update_scene(data, camera="facility")
    img = Image.fromarray(r.render())
    r.close()
    if labels and ids is not None:
        cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "facility")
        cp, fovy = model.cam_pos[cam], np.deg2rad(model.cam_fovy[cam])
        f = 0.5 * size[1] / np.tan(fovy / 2)
        dr = ImageDraw.Draw(img, "RGBA")
        try:
            font = ImageFont.truetype("arialbd.ttf", 20)
        except OSError:
            font = ImageFont.load_default()
        for st in ids.stations.values():
            x, y = st.table_center
            u = size[0] / 2 + f * (x - cp[0]) / (cp[2] - st.top_z)
            v = size[1] / 2 - f * (y - cp[1]) / (cp[2] - st.top_z)
            text = "PACKING" if st.kind == "pack" else f"STATION {st.name}"
            u = float(np.clip(u, 60, size[0] - 60))
            v = float(np.clip(v, 15, size[1] - 15))
            bb = dr.textbbox((u, v), text, font=font, anchor="mm")
            dr.rectangle([bb[0] - 4, bb[1] - 3, bb[2] + 4, bb[3] + 3], fill=(0, 0, 0, 170))
            dr.text((u, v), text, font=font, anchor="mm", fill=(255, 255, 255, 255))
    return img


def station_crops(model, data, ids: MobileIds, size=(448, 336), half=1.2):
    """Per-station crops for the VLM's visual check: a top-view camera centred on each station."""
    from PIL import Image
    r = mujoco.Renderer(model, size[1], size[0])
    out = {}
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    for st in ids.stations.values():
        if st.kind != "infeed":
            continue
        c = dock_to_world(st.dock, [0.1, 0.0])
        cam.lookat[:] = [c[0], c[1], 0.5]
        cam.distance, cam.elevation, cam.azimuth = 3.2, -70, np.rad2deg(st.dock[2]) + 180
        r.update_scene(data, cam)
        out[st.name] = Image.fromarray(r.render())
    r.close()
    return out


def part_ground_truth(data, ids: MobileIds, i):
    b = ids.part_bodies[i]
    R = data.xmat[b].reshape(3, 3)
    return data.xpos[b].copy(), float(np.arctan2(R[1, 1], R[0, 1]))
