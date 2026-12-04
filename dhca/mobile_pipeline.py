"""DHCA v2 - mobile humanoid (RB-Y1) material handling.

  Stage 1  Decision AI      which part to fetch / when to deliver (time-aware MDP,
                            action masking incl. deadline feasibility)
  Stage 0  Navigation       A* + pure pursuit + docking, lidar speed & separation
  Stage 2  Approach Motion  torso lean + per-arm safe-height corridor
  Stage 3  Coordinate Est.  head camera (coarse, after docking) -> wrist camera (fine)
  Stage 4  Manipulation     grasp + tactile check with the arm on the part's side,
                            carry tucked, place into the packing tote

Both arms share one physics loop / contact monitor; each arm has its own IK,
planner and safety guard working in the mobile base frame.
"""
import json
import time
from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from . import config as C
from . import mobile_config as M
from .control import IKSolver, Robot, SafetyGuard, SafetyViolation, min_jerk, top_down_rotation
from .mobile_decision import (DELIVERED, HELD, LOST, ON_TABLE, MobileTaskState, action_mask_m,
                              action_name_m, expected_times)
from .navigation import AGVController, GridMap, Navigator
from .perception import Camera, PoseEstimator, yaw_error_sym
from .task_spec import TaskSpec, apply_spec
from .rby1 import (base_frame, base_pose, dock_to_world, part_ground_truth, place_barrier,
                   randomize_mobile, render_facility, station_crops,
                   rot2)
from .skills import Manipulator, MotionPlanner


@dataclass
class MobilePickRecord:
    part: int
    value: int
    arm: str
    station: str
    coarse_err_mm: float = float("nan")
    fine_err_mm: float = float("nan")
    fine_yaw_err_deg: float = float("nan")
    grasp_ok: bool = False
    reason: str = ""
    duration_s: float = 0.0


@dataclass
class MobileEpisodeLog:
    seed: int
    policy: str
    parts: list
    actions: list = field(default_factory=list)
    picks: list = field(default_factory=list)
    deliveries: list = field(default_factory=list)
    violations: list = field(default_factory=list)
    delivered_value: int = 0
    reward: float = 0.0
    sim_time_s: float = 0.0
    wall_time_s: float = 0.0
    nav: dict = field(default_factory=dict)
    action_times: list = field(default_factory=list)
    spec: dict = field(default_factory=dict)
    insertions: list = field(default_factory=list)


class MobileRig:
    """All low-level machinery of the RB-Y1: arms, cameras, navigation."""

    def __init__(self, model, data, ids, viewer=None, realtime=False, frame_hook=None,
                 rng=None, log=print, agv=True, install_seed=0):
        self.m, self.d, self.ids = model, data, ids
        self.rng = rng or np.random.default_rng(0)
        # camera mounting errors belong to the robot installation, not to an episode
        install = np.random.default_rng(install_seed)
        self.log = log
        frame = lambda: base_frame(data, ids)  # noqa: E731
        self.guards, self.robots, self.planners, self.manips, self.wrist = {}, {}, {}, {}, {}
        primary = None
        for side in ("right", "left"):
            arm = ids.arms[side]
            g = SafetyGuard(model, arm, M.ARM_WS_MIN, M.ARM_WS_MAX, frame=frame)
            r = Robot(model, data, arm, g, viewer, realtime, frame_hook, sim=primary)
            primary = primary or r
            ik = IKSolver(model, arm, data)
            pl = MotionPlanner(r, ik, g, arm, surface_z=M.TABLE_H, safe_dz=M.SAFE_DZ,
                               min_transit_dz=0.05, seed_fn=self._seeds(side))
            pl.sweep_region = lambda p: self.base_local(p)[0] > M.DOCK_STANDOFF - 0.02
            pl.via_fn = lambda p, pl=pl: self.edge_via_points(p, max(pl.safe_z, p[2]))
            self.guards[side], self.robots[side], self.planners[side] = g, r, pl
            # the RB-Y1 wrist housing sits only ~23 mm above the pad centre: grasp higher
            self.manips[side] = Manipulator(r, pl, arm, grasp_dz=0.012)
            self.wrist[side] = PoseEstimator(Camera(model, arm.cam_name, (320, 240),
                                                    C.WRIST_DEPTH_NOISE, self.rng,
                                                    C.WRIST_EXTRINSIC_ERR, cal_rng=install))
        self.sim = primary
        self.head = PoseEstimator(Camera(model, "head_cam", (320, 240), 0.003, self.rng,
                                         dict(pos_std=0.005, rot_std_deg=0.4), cal_rng=install),
                                  min_pixels=8)
        self.agv = AGVController(model, ids, self.rng, enabled=agv)
        primary.step_hooks.append(self.agv)
        self.grid = GridMap(ids.obstacles)
        self.nav = Navigator(model, data, ids, primary, self.grid, log=log)
        self.nav.agv = self.agv
        self.holding = {"right": -1, "left": -1}
        self.work_carry_q = {}
        self.posture = "drive"
        self.stage = ""
        self.active_arm = "right"

    @staticmethod
    def _seeds(side):
        rng = np.random.default_rng(7)
        jitter = [rng.uniform(-0.6, 0.6, 7) for _ in range(3)]

        def fn(pos):
            q = M.ARM_HOME[side].copy()
            alt = q.copy()
            alt[5] = -alt[5]
            return [q, alt] + [q + j for j in jitter]   # a few diverse seeds for the 7-DoF arm
        return fn

    # ------------------------------------------------------------------ helpers
    def reset_commands(self):
        for r in self.robots.values():
            r.reset_command()

    def set_stage(self, s):
        self.stage = s
        self.log(s)

    def move_group(self, act_ids, target, duration):
        """Min-jerk interpolation of a group of position servos (torso / head)."""
        q0 = self.d.ctrl[act_ids].copy()
        target = np.asarray(target, float)
        n = max(1, int(duration / self.m.opt.timestep))
        for k in range(1, n + 1):
            self.d.ctrl[act_ids] = q0 + min_jerk(k / n) * (target - q0)
            self.sim.step()

    def hold(self, side, i):
        b = self.ids.part_bodies[i] if i >= 0 else None
        self._weld(side, self.holding[side], False)
        if i >= 0:
            self._weld(side, i, True)
        self.holding[side] = i
        self.guards[side].allowed_bodies = {b} if b is not None else set()
        self.planners[side].ignore_bodies = {b} if b is not None else set()
        self.planners[side].loaded = b is not None

    def _weld(self, side, i, on):
        """Assisted grasp: lock the part to the wrist at its current relative pose."""
        if i is None or i < 0:
            return
        m, d = self.m, self.d
        k = self.ids.grasp_eq[(side, i)]
        if on:
            b1 = m.body(f"link_{side}_arm_6").id
            b2 = self.ids.part_bodies[i]
            R1 = d.xmat[b1].reshape(3, 3)
            q1inv = np.zeros(4)
            mujoco.mju_negQuat(q1inv, d.xquat[b1])
            rq = np.zeros(4)
            mujoco.mju_mulQuat(rq, q1inv, d.xquat[b2])
            m.eq_data[k, :] = 0.0
            m.eq_data[k, 3:6] = R1.T @ (d.xpos[b2] - d.xpos[b1])
            m.eq_data[k, 6:10] = rq
            m.eq_data[k, 10] = 1.0
        d.eq_active[k] = 1 if on else 0

    def tuck_arms(self):
        for side in ("right", "left"):
            if self.holding[side] >= 0:
                continue                      # a loaded arm stays in its carry pose
            pl, rb = self.planners[side], self.robots[side]
            if np.max(np.abs(rb.q_cmd - self.ids.arms[side].clear_q)) > 1e-3:
                lift, q = pl.plan_lift(rb.q_cmd.copy())
                pl.execute(lift + [pl.plan_transit(q, self.ids.arms[side].clear_q)])
            rb.wait_converged()

    def to_work_posture(self, surface_z):
        if self.posture == "work":
            return
        self.set_stage("Stage 2 | Torso lean into work posture")
        for pl in self.planners.values():
            pl.set_surface(surface_z)
        self.move_group(self.ids.torso_act, M.TORSO_WORK, 2.0)
        self.move_group(self.ids.head_act, M.HEAD_WORK, 0.6)
        self.sim.settle(0.3)
        self.posture = "work"

    def to_drive_posture(self):
        if self.posture == "drive":
            return
        self.set_stage("Stage 2 | Torso upright, tuck arms for driving")
        # straighten first: this lifts the arms up and back, away from the table
        for pl in self.planners.values():
            try:
                pl.execute(pl.plan_lift(pl.robot.q_cmd.copy())[0])
            except SafetyViolation:
                pass                    # no straight lift available: the torso lift does it
        self.move_group(self.ids.torso_act, M.TORSO_DRIVE, 2.0)
        self.move_group(self.ids.head_act, M.HEAD_DRIVE, 0.5)
        self.posture = "drive"
        self.tuck_arms()
        for side in ("right", "left"):
            if self.holding[side] >= 0:
                self.to_drive_carry(side)
        for rb in self.robots.values():
            rb.wait_converged()

    def to_carry(self, side, part_body):
        """Hold a grasped part in front of the chest, inside the robot footprint."""
        pl, arm = self.planners[side], self.ids.arms[side]
        o, R = base_frame(self.d, self.ids)
        loc = self.base_local(self.d.site_xpos[arm.tcp_site])
        if loc[0] < M.AXLE_X + M.BASE_RADIUS - 0.08 and loc[2] > pl.safe_z - 0.02:
            return                     # the lifted pose already is a valid carry pose
        sgn = -1 if side == "right" else 1
        goal = o + R @ np.array([M.CARRY_LOCAL[0], sgn * M.CARRY_LOCAL[1], 0.0])
        goal[2] = M.CARRY_LOCAL[2]
        yaw0 = pl.current_closing_yaw()
        try:
            # the part is held: any top-down yaw / slightly lower height is acceptable
            for dz in (0.0, -0.05, -0.10):
                for dyaw in (0.0, np.pi / 2, -np.pi / 2, np.pi):
                    g = goal + [0, 0, dz]
                    try:
                        sols = pl.ik_multi_seed(arm.tcp_site, g, top_down_rotation(yaw0 + dyaw),
                                                self.robots[side].q_cmd)
                    except SafetyViolation:
                        continue
                    for cand in sols:
                        try:
                            seg = pl.plan_transit(self.robots[side].q_cmd.copy(), cand)
                            pl.execute([(seg[0], seg[1], 0.4)])     # slow: part in hand
                            return
                        except SafetyViolation:
                            continue
            raise SafetyViolation("no collision-free carry pose")
        finally:
            pass

    def arm_in_footprint(self, side, q=None, margin=0.06):
        """All links of the arm (incl. the held part) inside the swept base circle."""
        pl, arm = self.planners[side], self.ids.arms[side]
        if q is not None:
            pl.ik.set_q(q)
            d = pl.ik.d
        else:
            d = self.d
        x, y, yaw = base_pose(self.d, self.ids)
        c = np.array([x + M.AXLE_X * np.cos(yaw), y + M.AXLE_X * np.sin(yaw)])
        bodies = set(arm.monitored_bodies) | set(arm.finger_bodies)
        held = self.holding.get(side, -1)
        if held >= 0:
            bodies.add(self.ids.part_bodies[held])
        # extent of the collision geometry, not just the body origins: a link's capsule
        # reaches well past its origin (an upper arm that "passed" clipped the island shelf)
        m = self.m
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies
                 and (m.geom_contype[g] or m.geom_conaffinity[g])]
        r = max(np.linalg.norm(d.geom_xpos[g][:2] - c) + self._planar_extent(g) for g in geoms)
        return r <= M.BASE_RADIUS - margin, r

    def _planar_extent(self, g):
        """Conservative horizontal half-extent of a geom (bounding radius, capped by its size)."""
        m = self.m
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            return float(m.geom_rbound[g])
        return float(min(m.geom_rbound[g], np.linalg.norm(m.geom_size[g][:2]) if
                         m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else m.geom_rbound[g]))

    def to_drive_carry(self, side):
        """Compact carry pose for driving (upright torso), checked against the footprint."""
        ok, r = self.arm_in_footprint(side)
        if ok:
            return
        pl, arm, rb = self.planners[side], self.ids.arms[side], self.robots[side]
        o, R = base_frame(self.d, self.ids)
        sgn = -1 if side == "right" else 1
        for lx, ly, z in M.DRIVE_CARRY_TARGETS:
            goal = o + R @ np.array([lx, sgn * ly, 0.0])
            goal[2] = z
            for dyaw in (0.0, np.pi / 2, -np.pi / 2, np.pi):
                try:
                    sols = pl.ik_multi_seed(arm.tcp_site, goal,
                                            top_down_rotation(pl.current_closing_yaw() + dyaw), rb.q_cmd)
                except SafetyViolation:
                    continue
                for cand in sols:
                    if not self.arm_in_footprint(side, cand)[0]:
                        continue
                    try:
                        seg = pl.plan_transit(rb.q_cmd.copy(), cand)
                    except SafetyViolation:
                        continue
                    pl.execute([(seg[0], seg[1], C.LOADED_JOINT_VEL)])
                    return
        self.log(f"warning: {side} arm load sticks out of the footprint by {r - M.BASE_RADIUS:.2f} m")

    def drive_to(self, station):
        self.to_drive_posture()
        self.set_stage(f"Stage 0 | Navigate to {station.label}")
        self.nav.go_to_station(station)

    def drive_home(self):
        self.to_drive_posture()
        self.set_stage("Stage 0 | Navigate home")
        self.nav.go_to(self.nav.axle_point(M.HOME), M.HOME[2], label="home")

    def base_local(self, p):
        o, R = base_frame(self.d, self.ids)
        return R.T @ (np.asarray(p) - o)

    def edge_via_points(self, p, safe_z):
        """Points just in front of the table edge (outside the sweep region) at the
        target's lateral offset, at transit height and a bit above."""
        o, R = base_frame(self.d, self.ids)
        y = self.base_local(p)[1]
        out = []
        for x, dz in ((M.DOCK_STANDOFF - 0.06, 0.0), (M.DOCK_STANDOFF - 0.06, 0.08),
                      (M.DOCK_STANDOFF - 0.10, 0.08)):
            w = o + R @ np.array([x, y, 0.0])
            w[2] = safe_z + dz
            out.append(w)
        return out


class MobileDHCAPipeline:
    def __init__(self, model, data, ids, policy, policy_name="rl", viewer=None, realtime=False,
                 frame_hook=None, verbose=True, seed=0, agv=True, insertion="student"):
        self.m, self.d, self.ids = model, data, ids
        self.policy, self.policy_name = policy, policy_name
        self.verbose = verbose
        self.rig = MobileRig(model, data, ids, viewer, realtime, frame_hook,
                             np.random.default_rng(seed), self.log, agv=agv)
        self.times = expected_times(self.rig.nav)
        self.coarse = {}
        self.failures = {}
        self.excluded = set()
        # Stage 5 precise insertion: IL student with the scripted force search as fallback
        from .insertion import ForceSearchExpert, OpenLoopPolicy
        self.ins_fallback = ForceSearchExpert()
        path = C.MODEL_DIR / "insertion_bc.pt"
        if insertion == "student" and path.exists():
            from .imitation import StudentPolicy
            self.ins_policy = StudentPolicy.load(path)
        elif insertion == "openloop":
            self.ins_policy, self.ins_fallback = OpenLoopPolicy(), None
        else:
            self.ins_policy, self.ins_fallback = ForceSearchExpert(), None
        self.insertions = []

    def log(self, msg):
        if self.verbose:
            print(f"  [t={self.d.time:6.1f}s] {msg}")

    @property
    def stage(self):
        return self.rig.stage

    # ------------------------------------------------------------------ perception
    def perceive_station(self, station, state: MobileTaskState):
        rig = self.rig
        rig.set_stage(f"Stage 3 | Head camera: coarse detection at {station.label}")
        rig.sim.settle(0.2)
        for i, p in enumerate(state.parts):
            if p.station != station.name or p.status != ON_TABLE:
                continue
            est = rig.head.estimate(self.d, self.ids.part_geoms[i])
            if est.ok:
                self.coarse[i] = est
                ly = rig.base_local(est.pos)[1]
                p.side = "right" if ly < 0 else "left"
            else:
                self.coarse.pop(i, None)
            p.visible = est.ok and self.failures.get(i, 0) < 2 and i not in self.excluded

    def gt_err(self, i, est):
        pos, yaw = part_ground_truth(self.d, self.ids, i)
        return np.linalg.norm(est.pos - pos) * 1e3, np.rad2deg(yaw_error_sym(est.yaw, yaw))

    # ------------------------------------------------------------------ skills
    def do_pick(self, i, state):
        rig, p = self.rig, state.parts[i]
        st = self.ids.stations[p.station]
        t0 = self.d.time
        if rig.nav.docked_at is not st:
            rig.drive_to(st)
        rig.to_work_posture(st.top_z)
        self.perceive_station(st, state)
        rec = MobilePickRecord(part=i, value=p.value, arm=p.side, station=p.station)
        if i not in self.coarse:
            rec.reason = "not visible from the head camera"
            rec.duration_s = self.d.time - t0
            return rec
        side = p.side
        if state.holding[side] >= 0:
            rec.reason = f"{side} arm busy"
            rec.duration_s = self.d.time - t0
            return rec
        rig.active_arm = side
        coarse = self.coarse[i]
        rec.arm = side
        rec.coarse_err_mm = self.gt_err(i, coarse)[0]
        pl, man = rig.planners[side], rig.manips[side]
        arm = self.ids.arms[side]
        rig.set_stage(f"Stage 2 | {side} arm: approach part{i} (coarse estimate)")
        pl.approach(arm.cam_site, coarse.pos[:2], coarse.grasp_yaw, coarse.pos[2] + M.OBSERVE_DZ)
        rig.sim.settle(0.15)
        rig.set_stage(f"Stage 3 | {side} wrist camera: fine estimate of part{i}")
        fine = rig.wrist[side].estimate(self.d, self.ids.part_geoms[i])
        if not fine.ok:
            rec.reason = "not visible in wrist camera"
            rec.duration_s = self.d.time - t0
            pl.execute(pl.plan_lift(rig.robots[side].q_cmd.copy())[0])
            return rec
        rec.fine_err_mm, rec.fine_yaw_err_deg = self.gt_err(i, fine)
        rig.set_stage(f"Stage 4 | {side} arm: grasp part{i}")
        res = man.grasp(fine, self.ids.part_geoms[i], self.ids.part_bodies[i])
        rec.grasp_ok, rec.reason = res.success, res.reason
        self.log(f"grasp {'OK' if res.success else 'FAILED'}: {res.reason} "
                 f"(tactile {res.finger_forces[0]:.1f}/{res.finger_forces[1]:.1f} N)")
        if res.success:
            rig.hold(side, i)
            rig.set_stage(f"Stage 4 | {side} arm: carry pose")
            rig.to_carry(side, self.ids.part_bodies[i])
            rig.work_carry_q[side] = rig.robots[side].q_cmd.copy()   # known-good over a table
        rec.duration_s = self.d.time - t0
        return rec

    def still_holding(self, side, i):
        f = self.rig.robots[side].finger_contact_forces(self.ids.part_geoms[i])
        return min(f) > C.MIN_CONTACT_FORCE * 0.5

    def do_deliver(self, state):
        rig = self.rig
        st = self.ids.stations["P"]
        rig.drive_to(st)
        rig.to_work_posture(st.top_z)
        delivered = []
        for side in ("right", "left"):
            i = state.holding[side]
            if i < 0:
                continue
            if not self.still_holding(side, i):
                self.log(f"part{i} was lost from the {side} gripper during transport")
                state.holding[side] = -1
                rig.hold(side, -1)
                state.parts[i].status = LOST
                continue
            rig.active_arm = side
            q_wc = rig.work_carry_q.get(side)
            if q_wc is not None:      # restore the work-posture carry configuration first
                pl = rig.planners[side]
                try:
                    seg = pl.plan_transit(rig.robots[side].q_cmd.copy(), q_wc)
                    pl.execute([(seg[0], seg[1], C.LOADED_JOINT_VEL)])
                    rig.robots[side].wait_converged()
                except SafetyViolation:
                    pass
            res, pocket = self.kit_insert(side, i)
            rig.hold(side, -1)
            state.holding[side] = -1
            if res.success:
                state.parts[i].status = DELIVERED
                delivered.append(i)
            else:
                state.parts[i].status = LOST
                self.log(f"part{i} not seated in the kit pocket (xy {res.final_xy_err_mm:.1f} mm, "
                         f"z {res.final_z_err_mm:.1f} mm) -> flagged for the operator")
        return delivered

    def align_in_hand(self, side, i, est, part_goal, tol=0.0004, iters=3):
        """In-hand pose check (wrist camera on the held part, ~0.3 mm noise) and a small
        corrective move: the part slips a few mm in the fingers while driving."""
        from .insertion import quat_yaw
        from .mobile_insertion import rz, wrap_half
        rig = self.rig
        pl, rb, arm = rig.planners[side], rig.robots[side], self.ids.arms[side]
        pb = self.ids.part_bodies[i]
        for _ in range(iters):
            pp = self.d.xpos[pb] + rig.rng.normal(0, 0.0003, 3)
            yaw = quat_yaw(self.d.xquat[pb]) + rig.rng.normal(0, 0.005)
            dp = part_goal - pp
            dyaw = wrap_half(est[2] - yaw)
            if np.linalg.norm(dp) < tol and abs(dyaw) < 0.005:
                break
            tcp, R = rb.site_pose(arm.tcp_site)
            Rn = rz(dyaw) @ R
            new_tcp = part_goal - rz(dyaw) @ (pp - tcp)
            try:
                pl.execute([pl.plan_line(arm.tcp_site, new_tcp, Rn, rb.q_cmd.copy())])
            except SafetyViolation:
                break
            rb.wait_converged(0.003)
            rb.settle(0.1)

    def kit_insert(self, side, i):
        """Stage 4 (MP) brings the part above the estimated pocket, Stage 5 (IL) inserts it."""
        from .insertion import DEPTH, PART_HALF, START_DZ
        from .mobile_insertion import ArmInsertion, estimate_pocket, insert, tcp_goal_for, wrap_pi
        rig = self.rig
        pl, rb, arm = rig.planners[side], rig.robots[side], self.ids.arms[side]
        free = [s for s in self.ids.kit_sites[side]
                if all(np.linalg.norm(self.d.xpos[b][:2] - self.d.site_xpos[s][:2]) > 0.03
                       for b in self.ids.part_bodies)]
        if not free:
            raise SafetyViolation(f"{side} half of the kit tray is full")
        pb = self.ids.part_bodies[i]
        tcp_p, R0 = rb.site_pose(arm.tcp_site)
        o_local = R0.T @ (self.d.xpos[pb] - tcp_p)              # grasp model (part in the TCP frame)
        from .insertion import quat_yaw
        c0 = pl.current_closing_yaw()
        rel = wrap_pi(quat_yaw(self.d.xquat[pb]) - c0)
        err = None
        for s in free:
            est = estimate_pocket(self.m, self.d, s, rig.rng)
            top = self.d.site_xpos[s][2] + DEPTH
            part_goal = np.array([est[0], est[1], top + START_DZ + PART_HALF[2]])
            cands = sorted([wrap_pi(est[2] - rel), wrap_pi(est[2] + np.pi - rel)],
                           key=lambda c: abs(wrap_pi(c - c0)))
            for c in cands:
                goal, _ = tcp_goal_for(pl, arm, o_local, part_goal, c)
                try:
                    plan, _ = pl.plan_approach(arm.tcp_site, goal[:2], [c], goal[2])
                except SafetyViolation as e:
                    err = e
                    continue
                rig.set_stage(f"Stage 4 | {side} arm: carry part{i} above kit pocket (MP)")
                pl.execute(plan)
                rb.wait_converged(0.005)
                self.align_in_hand(side, i, est, part_goal)
                rig.set_stage(f"Stage 5 | {side} arm: precise insertion, 1.5 mm clearance "
                              f"({self.ins_policy.name})")
                env = ArmInsertion(rig, side, i, s, est, rig.rng)
                res = insert(env, self.ins_policy, self.ins_fallback,
                             on_step=lambda m: rig.set_stage(
                                 f"Stage 5 | {side} arm: IL timeout -> rule-based force search"))
                rig.hold(side, -1)                     # release the grasp lock, then open
                rb.gripper(True, 0.4)
                tcp_now, Rn = rb.site_pose(arm.tcp_site)
                for lift in (0.10, 0.06, 0.03):          # retreat straight up, as far as reachable
                    try:
                        pl.execute([pl.plan_line(arm.tcp_site, tcp_now + [0, 0, lift], Rn, rb.q_cmd.copy())])
                        break
                    except SafetyViolation:
                        continue
                rec = dict(part=i, arm=side, success=res.success, time_s=round(res.steps * 0.05, 2),
                           max_force_N=round(res.max_force, 1), guard_stops=res.guard_stops,
                           fallback=res.fallback, xy_err_mm=round(res.final_xy_err_mm, 2),
                           est_err_mm=round(1000 * float(np.linalg.norm(est[:2] - self.d.site_xpos[s][:2])), 2),
                           finger_hits=env.finger_hits)
                self.insertions.append(rec)
                self.log(f"Stage 5 | {'SEATED' if res.success else 'NOT SEATED'} in {rec['time_s']}s, "
                         f"max force {rec['max_force_N']} N, pocket est. error {rec['est_err_mm']} mm"
                         + (" (fallback used)" if res.fallback else ""))
                return res, s
        raise err or SafetyViolation("no reachable kit pocket")

    def _fail(self, state, i):
        """Two failed attempts on a part -> report it as unreachable (masked out)."""
        self.failures[i] = self.failures.get(i, 0) + 1
        if self.failures[i] >= 2 and state.parts[i].status == ON_TABLE:
            state.parts[i].visible = False
            self.log(f"part{i} marked unreachable after {self.failures[i]} attempts (needs an operator)")

    def free_slots(self, side):
        x, y, yaw = base_pose(self.d, self.ids)
        out = []
        for lx, ly in M.PACK_SLOTS[side]:
            w = np.array([x, y]) + rot2(yaw) @ [lx, ly]
            if all(np.linalg.norm(self.d.xpos[b][:2] - w) > 0.05 for b in self.ids.part_bodies):
                out.append(w)
        if not out:
            raise SafetyViolation(f"{side} half of the tote is full")
        return out

    def free_slot(self, side):
        x, y, yaw = base_pose(self.d, self.ids)
        for lx, ly in M.PACK_SLOTS[side]:
            w = np.array([x, y]) + rot2(yaw) @ [lx, ly]
            if all(np.linalg.norm(self.d.xpos[b][:2] - w) > 0.05 for b in self.ids.part_bodies):
                return w
        raise SafetyViolation(f"{side} half of the tote is full")

    def nearest_loc(self):
        """Stage 1 location when not docked (e.g. after an aborted drive): the nearest of
        home and the stations' pre-dock points, instead of assuming 'home'."""
        nav = self.rig.nav
        x, y, yaw = base_pose(self.d, self.ids)
        p = np.array([x + M.AXLE_X * np.cos(yaw), y + M.AXLE_X * np.sin(yaw)])
        pts = {"H": nav.axle_point(M.HOME)}
        for k in ("A", "B", "P"):
            pts[k] = nav.predock(self.ids.stations[k])
        return min(pts, key=lambda k: np.linalg.norm(np.asarray(pts[k]) - p))

    # ------------------------------------------------------------------ episode
    def run_episode(self, seed, spec=None, barrier=None, planner=None, instruction=None):
        """Run one shift. Either pass a ready TaskSpec, or a planner + instruction
        (the planner then sees the facility camera after the scene is set up)."""
        wall0 = time.time()
        rng = np.random.default_rng(seed)
        parts = randomize_mobile(self.m, self.d, self.ids, rng)
        # per-episode state: an episode depends only on its seed, not on earlier episodes
        # (same noise stream and AGV start as a freshly built pipeline with this seed)
        self.rig.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
        self.rig.agv.reset(self.rig.rng)
        self.rig.nav.reset()
        self.rig.work_carry_q = {}
        self.rig.active_arm = "right"
        extra = [place_barrier(self.d, self.ids, barrier)] if barrier else []
        self.rig.grid = GridMap(self.ids.obstacles + extra)     # barriers are added to the map
        self.rig.nav.grid = self.rig.grid
        mujoco.mj_forward(self.m, self.d)
        if planner is not None:
            self.rig.set_stage("Layer 0 | VLM task planner: reading instruction + facility camera")
            try:
                spec = planner.plan(instruction or "", render_facility(self.m, self.d, ids=self.ids),
                                    crops=station_crops(self.m, self.d, self.ids))
            except TypeError:             # planners without a crops argument (RulePlanner)
                spec = planner.plan(instruction or "", render_facility(self.m, self.d, ids=self.ids))
        spec = spec or TaskSpec(source="default")
        self.spec = spec
        self.log(f"Layer 0 | TaskSpec ({spec.source}): priority {spec.priority}, exclude {spec.exclude}, "
                 f"max_parts {spec.max_parts}, budget {spec.time_budget_s:.0f}s"
                 + (f" | issues: {spec.issues}" if spec.issues else ""))
        parts = apply_spec(spec, parts)
        self.excluded = {i for i, p in enumerate(parts) if p["excluded"]}
        budget = spec.time_budget_s
        rig = self.rig
        rig.reset_commands()
        rig.posture = "drive"
        rig.hold("right", -1)
        rig.hold("left", -1)
        rig.nav.docked_at = None
        rig.nav.stats = type(rig.nav.stats)()
        self.coarse = {}
        self.failures = {}
        rig.sim.settle(0.5)
        state = MobileTaskState.from_parts(parts, budget=budget)
        for i in self.excluded:
            state.parts[i].visible = False
        log = MobileEpisodeLog(seed=seed, policy=self.policy_name, parts=parts)
        log.spec = json.loads(spec.to_json())
        self.insertions = log.insertions
        t_start = self.d.time
        done = False
        while not done:
            state.time_left = budget - (self.d.time - t_start)
            state.loc = rig.nav.docked_at.name if rig.nav.docked_at else self.nearest_loc()
            mask = action_mask_m(state, self.times)
            if spec.max_parts is not None and \
                    sum(p.status in (DELIVERED, HELD) for p in state.parts) >= spec.max_parts:
                mask[:state.n] = False                  # quota reached: deliver / finish only
            a = self.policy.act(state, mask)
            name = action_name_m(a, state.n)
            rig.set_stage(f"Stage 1 | Decision AI -> {name}  (time left {state.time_left:.0f}s, "
                          f"mask {mask.astype(int).tolist()})")
            log.actions.append(name)
            t_a = self.d.time
            reward = -0.05
            try:
                if a < state.n:
                    rec = self.do_pick(a, state)
                    log.picks.append(asdict(rec))
                    if rec.grasp_ok:
                        state.holding[rec.arm] = a
                        state.parts[a].status = HELD
                    else:
                        rig.planners[rec.arm].recover()
                        self._fail(state, a)
                elif a == state.n:
                    got = self.do_deliver(state)
                    log.deliveries.append(got)
                    reward += sum(state.parts[i].value for i in got)
                else:
                    done = True
            except SafetyViolation as e:
                self.log(f"SAFETY GUARD: {e} -> recovery")
                log.violations.append(str(e))
                # protective stop: freeze everything, then recover with the monitor muted
                rig.sim.monitor_contacts = False
                try:
                    rig.nav.stop(0.3)
                    if rig.posture == "drive" and rig.nav.docked_at is None:
                        rig.nav.back_off(0.2)
                    for r in rig.robots.values():
                        r.reset_command()
                    rig.sim.settle(0.5)
                    for side in ("right", "left"):
                        if state.holding[side] >= 0 and not self.still_holding(side, state.holding[side]):
                            state.parts[state.holding[side]].status = LOST
                            state.holding[side] = -1
                            rig.hold(side, -1)
                    if state.holding[rig.active_arm] < 0:
                        rig.planners[rig.active_arm].recover()
                finally:
                    rig.sim.monitor_contacts = True
                if a < state.n and not str(e).startswith(("base collision", "navigation", "rotation",
                                                          "docking", "no collision-free path")):
                    self._fail(state, a)          # only manipulation failures count against a part
            log.action_times.append((name, round(self.d.time - t_a, 1)))
            if self.d.time - t_start >= budget:
                done = True
            log.reward += reward
        held = sum(1 for v in state.holding.values() if v >= 0)
        log.reward -= 0.5 * held
        try:
            rig.drive_home()
        except SafetyViolation as e:
            log.violations.append(str(e))
        rig.sim.settle(0.5)
        log.delivered_value = sum(p.value for p in state.parts if p.status == DELIVERED)
        log.sim_time_s = round(self.d.time, 1)
        log.wall_time_s = round(time.time() - wall0, 1)
        s = rig.nav.stats
        log.nav = dict(distance_m=round(s.distance, 1), protective_stops=s.protective_stops,
                       dock_err_mm=[round(e) for e in s.dock_errors_mm])
        return log
