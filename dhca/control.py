"""Low-level deterministic control: IK, trajectory execution, gripper, safety guard.

This is the 'MP' half of "flexible decisions (RL), precise actions (MP)".
Nothing here is learned: every command is checked by the SafetyGuard before it
reaches the actuators (control-layer action masking). All robot specifics come
from an ArmSpec, so the same code drives the Panda (v1) and the RB-Y1 (v2).
"""
import time

import mujoco
import numpy as np

from . import config as C
from .arm import ArmSpec


class SafetyViolation(RuntimeError):
    """Raised when a planned or executed motion breaks a physical constraint."""


# ----------------------------------------------------------------------------- math
def quat_from_mat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


def mat_from_quat(q: np.ndarray) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def slerp(q0, q1, t):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(dot)
    return (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def top_down_rotation(closing_yaw: float) -> np.ndarray:
    """Gripper pointing down; fingers close along world direction `closing_yaw`."""
    z = np.array([0.0, 0.0, -1.0])
    y = np.array([np.cos(closing_yaw), np.sin(closing_yaw), 0.0])
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------- safety
class SafetyGuard:
    """Physical-constraint mask applied to every low-level command.

    The Cartesian workspace is an xy box expressed in `frame()` (world for a
    fixed arm, the mobile base frame for RB-Y1) plus a minimum TCP height
    `z_floor` that the planner sets to the current work surface.
    """

    def __init__(self, model: mujoco.MjModel, arm: ArmSpec, ws_min=C.WORKSPACE_MIN,
                 ws_max=C.WORKSPACE_MAX, frame=None):
        self.model, self.arm = model, arm
        self.lo = arm.lo + C.JOINT_MARGIN
        self.hi = arm.hi - C.JOINT_MARGIN
        self.ws_min, self.ws_max = np.asarray(ws_min, float), np.asarray(ws_max, float)
        self.frame = frame                 # callable -> (origin, R) or None (= world)
        self.z_floor = float(ws_min[2])
        self.allowed_bodies = set()        # e.g. the part currently held by this arm

    def inside_xy(self, p):
        p = np.asarray(p, float)
        if self.frame is not None:
            o, R = self.frame()
            p = R.T @ (p - o)
        return bool(np.all(p[:2] >= self.ws_min[:2]) and np.all(p[:2] <= self.ws_max[:2]))

    def check_cartesian(self, p, what: str):
        p = np.asarray(p, float)
        if self.frame is not None:
            o, R = self.frame()
            pl = R.T @ (p - o)
        else:
            pl = p
        inside = np.all(pl[:2] >= self.ws_min[:2]) and np.all(pl[:2] <= self.ws_max[:2])
        if not inside or p[2] < self.z_floor or p[2] > self.ws_max[2]:
            raise SafetyViolation(f"{what}: target {np.round(p, 3)} outside workspace")

    def check_joints(self, q, what: str):
        if np.any(q < self.lo) or np.any(q > self.hi):
            raise SafetyViolation(f"{what}: joint limit")

    def check_path(self, qs, what: str):
        for a, b in zip(qs[:-1], qs[1:]):
            if np.max(np.abs(b - a)) > C.MAX_WAYPOINT_JUMP:
                raise SafetyViolation(f"{what}: discontinuous IK path (configuration flip)")

    def check_contacts(self, data: mujoco.MjData):
        """Runtime monitor: the arm (except fingers) must not touch anything."""
        m = self.model
        mon = self.arm.monitored_bodies
        for i in range(data.ncon):
            c = data.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            arm1, arm2 = b1 in mon, b2 in mon
            if arm1 and arm2 and not ({b1, b2} <= self.arm.wrist_bodies):
                raise SafetyViolation("arm self-collision between '"
                                      + str(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1)) + "' and '"
                                      + str(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2)) + "'")
            if arm1 != arm2:  # arm vs. environment (or the rest of the robot)
                other = c.geom2 if arm1 else c.geom1
                if m.geom_bodyid[other] in self.allowed_bodies:
                    continue
                me = c.geom1 if arm1 else c.geom2
                if m.geom_bodyid[other] in self.arm.finger_bodies and                         m.geom_bodyid[me] in self.arm.wrist_bodies:
                    continue      # wrist housing vs. its own fingers is not a collision
                name = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other)
                        or mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[other])
                        or f"geom{other}")
                me = c.geom1 if arm1 else c.geom2
                part = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[me])
                raise SafetyViolation(f"unexpected arm contact with '{name}' ({part})")


# ----------------------------------------------------------------------------- IK
def arm_collisions(model, data, arm, ignore_bodies=()):
    """Contacts of the arm (incl. fingers) with anything else, after mj_fwdPosition."""
    mujoco.mj_fwdPosition(model, data)
    own = arm.monitored_bodies | set(arm.finger_bodies)
    hits = []
    for i in range(data.ncon):
        c = data.contact[i]
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        a1, a2 = b1 in own, b2 in own
        if not (a1 or a2):
            continue
        if a1 and a2:   # self-collision inside the arm (parent/child pairs never collide)
            fing = set(arm.finger_bodies)
            if {b1, b2} <= fing or (b1 in fing and b2 in arm.wrist_bodies) or                     (b2 in fing and b1 in arm.wrist_bodies):
                continue
            hits.append((b1, b2))
            continue
        me, other = (b1, b2) if a1 else (b2, b1)
        if other in ignore_bodies:
            continue
        if other in arm.finger_bodies or (me in arm.finger_bodies and other in arm.wrist_bodies):
            continue
        ja = model.body_jntadr[other]
        if me in arm.finger_bodies and ja >= 0 and model.jnt_type[ja] == mujoco.mjtJoint.mjJNT_FREE:
            continue      # fingers touching a free object = grasping it
        hits.append((me, other))
    return hits


class IKSolver:
    """Damped-least-squares IK with null-space posture bias (kinematics only).

    Works on a private MjData that is synced from the live state before every
    solve, so the current base pose / torso posture of a mobile robot is used.
    """

    def __init__(self, model: mujoco.MjModel, arm: ArmSpec, live_data: mujoco.MjData):
        self.m, self.arm, self.live = model, arm, live_data
        self.d = mujoco.MjData(model)
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))

    def set_q(self, q):
        """Load the live state, overwrite the arm joints with q, run kinematics."""
        self.d.qpos[:] = self.live.qpos
        self.d.qpos[self.arm.qpos_adr] = q
        mujoco.mj_kinematics(self.m, self.d)

    def solve(self, site_id, pos, R, q_init, iters=200, damping=0.02, rest=None):
        m, d, arm = self.m, self.d, self.arm
        rest = arm.home_q if rest is None else rest
        q = np.array(q_init, float)
        tq = quat_from_mat(R)
        err_p, err_r = np.inf, np.inf
        d.qpos[:] = self.live.qpos
        for _ in range(iters):
            d.qpos[arm.qpos_adr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            e_p = pos - d.site_xpos[site_id]
            cq = quat_from_mat(d.site_xmat[site_id].reshape(3, 3))
            e_r_local = np.zeros(3)
            mujoco.mju_subQuat(e_r_local, tq, cq)
            e_r = d.site_xmat[site_id].reshape(3, 3) @ e_r_local
            err_p, err_r = np.linalg.norm(e_p), np.linalg.norm(e_r)
            if err_p < 2e-4 and err_r < 2e-3:
                break
            mujoco.mj_jacSite(m, d, self.jacp, self.jacr, site_id)
            J = np.vstack([self.jacp[:, arm.dof_adr], self.jacr[:, arm.dof_adr]])
            e = np.concatenate([e_p, e_r])
            dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), e)
            # null-space posture bias keeps the elbow in a sane configuration
            N = np.eye(arm.n) - np.linalg.pinv(J) @ J
            dq += N @ (0.2 * (rest - q))
            q = np.clip(q + np.clip(dq, -0.15, 0.15), arm.lo, arm.hi)
        ok = err_p < C.IK_POS_TOL and err_r < C.IK_ROT_TOL
        return q, ok, err_p, err_r


# ----------------------------------------------------------------------------- robot
class Robot:
    """Executes joint trajectories on one simulated arm (position servos).

    step() is the only place where physics advances, so the safety monitor,
    viewer, video capture and per-step hooks (base hold, moving AGV, ...) run
    whichever skill is active.
    """

    def __init__(self, model, data, arm: ArmSpec, guard: SafetyGuard, viewer=None,
                 realtime=False, frame_hook=None, sim=None):
        self.m, self.d, self.arm, self.guard = model, data, arm, guard
        # sim: another Robot that owns stepping (several arms on one robot share one
        # physics loop, one viewer and one contact monitor covering every arm)
        self.sim = sim
        self.contact_guards = [guard]
        if sim is not None:
            sim.contact_guards.append(guard)
        self.viewer = viewer
        self.realtime = realtime
        self.frame_hook = frame_hook      # optional callback(data) at ~30 Hz (video)
        self.step_hooks = []              # callables(data) run before every mj_step
        self.dt = model.opt.timestep
        self.q_cmd = data.qpos[arm.qpos_adr].copy()
        self._last_sync = 0.0
        self._last_frame = -1.0
        self._wall0 = None
        self._monitor = True

    @property
    def monitor_contacts(self):
        return (self.sim or self)._monitor

    @monitor_contacts.setter
    def monitor_contacts(self, v):
        (self.sim or self)._monitor = v

    # -- low level
    def reset_command(self):
        self.q_cmd = self.d.qpos[self.arm.qpos_adr].copy()
        self.d.ctrl[self.arm.ctrl_ids] = self.q_cmd

    def step(self, n=1):
        if self.sim is not None:
            return self.sim.step(n)
        for _ in range(n):
            for h in self.step_hooks:
                h(self.d)
            mujoco.mj_step(self.m, self.d)
            if self._monitor:
                for g in self.contact_guards:
                    g.check_contacts(self.d)
            t = self.d.time
            if t < self._last_sync or t < self._last_frame:   # new episode: sim clock reset
                self._last_sync, self._last_frame, self._wall0 = 0.0, -1.0, None
            if self.viewer is not None and t - self._last_sync >= 1 / 60:
                if not self.viewer.is_running():
                    raise KeyboardInterrupt("viewer closed")
                self.viewer.sync()
                self._last_sync = t
                if self.realtime:
                    if self._wall0 is None:
                        self._wall0 = (time.perf_counter(), t)
                    w0, s0 = self._wall0
                    lag = (t - s0) - (time.perf_counter() - w0)
                    if lag > 0:
                        time.sleep(lag)
            if self.frame_hook is not None and t - self._last_frame >= 1 / 30:
                self.frame_hook(self.d)
                self._last_frame = t

    def wait_converged(self, tol=0.03, timeout=3.0):
        """Hold until the measured joints reach the command (weak wrist servos lag)."""
        t0 = self.d.time
        while np.max(np.abs(self.d.qpos[self.arm.qpos_adr] - self.q_cmd)) > tol:
            if self.d.time - t0 > timeout:
                return False
            self.step(10)
        return True

    def settle(self, seconds=0.2):
        self.step(int(seconds / self.dt))

    def q(self):
        return self.d.qpos[self.arm.qpos_adr].copy()

    def site_pose(self, site_id):
        return self.d.site_xpos[site_id].copy(), self.d.site_xmat[site_id].reshape(3, 3).copy()

    # -- joint-space motion
    def move_joints(self, q_goal, min_time=0.4, max_vel=None):
        q_goal = np.asarray(q_goal, float)
        self.guard.check_joints(q_goal, "move_joints")
        q0 = self.q_cmd.copy()
        T = max(min_time, 1.875 * np.max(np.abs(q_goal - q0)) / (max_vel or C.MAX_JOINT_VEL))
        n = max(1, int(T / self.dt))
        for k in range(1, n + 1):
            self.d.ctrl[self.arm.ctrl_ids] = q0 + min_jerk(k / n) * (q_goal - q0)
            self.step()
        self.q_cmd = q_goal

    def follow_path(self, qs, duration):
        """Min-jerk time-scaled traversal of a dense joint-space waypoint path."""
        qs = np.asarray(qs)
        n = max(1, int(duration / self.dt))
        last = len(qs) - 1
        for k in range(1, n + 1):
            u = min_jerk(k / n) * last
            i = min(int(u), last - 1) if last > 0 else 0
            f = u - i
            self.d.ctrl[self.arm.ctrl_ids] = qs[i] if last == 0 else (1 - f) * qs[i] + f * qs[i + 1]
            self.step()
        self.q_cmd = qs[-1].copy()

    # -- gripper
    def gripper(self, open_: bool, seconds=0.5):
        self.d.ctrl[self.arm.gripper_ctrl] = self.arm.grip_open if open_ else self.arm.grip_closed
        self.step(int(seconds / self.dt))

    def finger_gap(self):
        return self.arm.finger_gap(self.d)

    def finger_contact_forces(self, geom_id):
        """Tactile proxy: normal force between each finger and the given geom."""
        forces = [0.0, 0.0]
        f6 = np.zeros(6)
        fb = self.arm.finger_bodies
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if geom_id not in (c.geom1, c.geom2):
                continue
            other = c.geom2 if c.geom1 == geom_id else c.geom1
            body = self.m.geom_bodyid[other]
            if body in fb:
                mujoco.mj_contactForce(self.m, self.d, i, f6)
                forces[fb.index(body)] += abs(f6[0])
        return forces
