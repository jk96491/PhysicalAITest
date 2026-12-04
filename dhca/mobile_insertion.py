"""Stage 5 on the RB-Y1: kitting-tray insertion with the real arm.

The insertion policy (IL student, scripted fallback) was trained in the
compliant-wrist env (dhca/insertion.py). Here the same observation / action
interface is executed on the 7-DoF arm with a torque-level Cartesian impedance
controller (as cobots do for contact tasks):

    policy delta (20 Hz) -> part command -> TCP target through the grasp model
    tau = J^T [K (x_d - x) - D v] + bias (gravity / Coriolis) + null-space posture

K = 2 N/mm matches the training wrist, so the policy sees the same contact
behaviour. The arm's position servos are switched off only during insertion.
"""
import math

import mujoco
import numpy as np

from . import mobile_config as M
from .insertion import (ACT_MAX, DEPTH, DT_CTRL, F_LIMIT, FT_NOISE, MAX_STEPS, PART_HALF,
                        EpisodeResult, quat_yaw)

K_LIN = 2000.0           # N/m   (= training wrist)
D_LIN = 90.0             # Ns/m
K_ROT = 20.0             # Nm/rad
D_ROT = 1.2              # Nms/rad
K_NULL, D_NULL = 40.0, 4.0


def wrap_half(a):
    """Box symmetry: yaw difference modulo pi, in [-pi/2, pi/2)."""
    return (a + math.pi / 2) % math.pi - math.pi / 2


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class CartesianImpedance:
    """Step hook: joint torques for a TCP spring-damper; position servos of the arm off."""

    def __init__(self, m, d, arm):
        self.m, self.d, self.arm = m, d, arm
        self.dofs = np.asarray(arm.dof_adr)
        self.jp = np.zeros((3, m.nv))
        self.jr = np.zeros((3, m.nv))
        self.p_d, self.R_d = d.site_xpos[arm.tcp_site].copy(), d.site_xmat[arm.tcp_site].reshape(3, 3).copy()
        self.q_rest = d.qpos[arm.qpos_adr].copy()
        ids = arm.ctrl_ids
        self._saved = (m.actuator_gainprm[ids, 0].copy(), m.actuator_biasprm[ids, 1].copy(),
                       m.actuator_biasprm[ids, 2].copy())
        m.actuator_gainprm[ids, 0] = 0.0
        m.actuator_biasprm[ids, 1] = 0.0
        m.actuator_biasprm[ids, 2] = 0.0

    def __call__(self, d):
        m, arm, s = self.m, self.arm, self.arm.tcp_site
        mujoco.mj_jacSite(m, d, self.jp, self.jr, s)
        Jp, Jr = self.jp[:, self.dofs], self.jr[:, self.dofs]
        dq = d.qvel[self.dofs]
        p, R = d.site_xpos[s], d.site_xmat[s].reshape(3, 3)
        e_r = 0.5 * (np.cross(R[:, 0], self.R_d[:, 0]) + np.cross(R[:, 1], self.R_d[:, 1])
                     + np.cross(R[:, 2], self.R_d[:, 2]))
        F = K_LIN * (self.p_d - p) - D_LIN * (Jp @ dq)
        Tq = K_ROT * e_r - D_ROT * (Jr @ dq)
        J = np.vstack([Jp, Jr])
        tau = J.T @ np.concatenate([F, Tq])
        q = d.qpos[arm.qpos_adr]
        N = np.eye(len(self.dofs)) - np.linalg.pinv(J) @ J
        tau += N @ (K_NULL * (self.q_rest - q) - D_NULL * dq)
        d.qfrc_applied[self.dofs] = tau + d.qfrc_bias[self.dofs]

    def close(self):
        m, ids = self.m, self.arm.ctrl_ids
        m.actuator_gainprm[ids, 0], m.actuator_biasprm[ids, 1], m.actuator_biasprm[ids, 2] = self._saved
        self.d.qfrc_applied[self.dofs] = 0.0


class ArmInsertion:
    """InsertionEnv-compatible interface (obs / step / seated_obs / ground_truth) on the arm."""

    def __init__(self, rig, side, part_idx, pocket_site, est, rng):
        self.rig, self.side, self.rng = rig, side, rng
        ids = rig.ids
        self.m, self.d = rig.m, rig.d
        self.robot, self.arm = rig.robots[side], ids.arms[side]
        self.pb, self.pg = ids.part_bodies[part_idx], ids.part_geoms[part_idx]
        self.kit = ids.kit_geoms
        sp = self.d.site_xpos[pocket_site]
        self.pocket = np.array([sp[0], sp[1], quat_yaw(self.d.xquat[self.m.site_bodyid[pocket_site]])])
        self.floor = float(sp[2])
        self.top = self.floor + DEPTH
        self.est = np.asarray(est, float)
        # grasp model: part centre in the TCP frame, measured at hand-over
        tcp_p, self.R0 = self.robot.site_pose(self.arm.tcp_site)
        pp = self.part_pose()
        self.o_local = self.R0.T @ (pp[:3] - tcp_p)
        self.yaw0 = pp[3]
        self.cmd = pp.copy()                       # commanded part pose (x, y, z, yaw)
        self.t, self.t_contact = 0, -1
        self.ft = np.zeros(4)
        self.max_force = 0.0
        self.guard_stops = 0
        self.finger_hits = 0
        self.ctl = CartesianImpedance(self.m, self.d, self.arm)
        self.hooks = (self.robot.sim or self.robot).step_hooks     # the primary arm owns stepping
        self.hooks.append(self.ctl)
        self._target(self.cmd)
        self.robot.step(25)

    def close(self):
        if self.ctl in self.hooks:
            self.hooks.remove(self.ctl)
        self.ctl.close()
        self.robot.reset_command()

    # --- sensing ----------------------------------------------------------
    def part_pose(self):
        p = self.d.xpos[self.pb]
        return np.array([p[0], p[1], p[2], quat_yaw(self.d.xquat[self.pb])])

    def contact_wrench(self):
        f6 = np.zeros(6)
        F, tz = np.zeros(3), 0.0
        pc = self.d.xpos[self.pb]
        fingers = self.arm.finger_bodies
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if (g1 in self.kit and self.m.geom_bodyid[g2] in fingers) or \
                    (g2 in self.kit and self.m.geom_bodyid[g1] in fingers):
                self.finger_hits += 1
            if self.pg not in (g1, g2):
                continue
            other = g2 if g1 == self.pg else g1
            if other not in self.kit:
                continue
            mujoco.mj_contactForce(self.m, self.d, i, f6)
            fw = c.frame.reshape(3, 3).T @ f6[:3]
            if g1 == self.pg:
                fw = -fw
            F += fw
            tz += np.cross(c.pos - pc, fw)[2]
        return np.array([F[0], F[1], F[2], tz])

    def obs(self):
        pp = self.part_pose()
        base = self.top + PART_HALF[2]
        rel = np.array([pp[0] - self.est[0], pp[1] - self.est[1], pp[2] - base,
                        wrap_half(pp[3] - self.est[2])])
        crel = np.array([self.cmd[0] - self.est[0], self.cmd[1] - self.est[1], self.cmd[2] - base])
        tc = 0.0 if self.t_contact < 0 else (self.t - self.t_contact) * DT_CTRL
        ft = self.ft + self.rng.normal(0, FT_NOISE, 4) * np.array([1, 1, 1, 0.01])
        return np.concatenate([rel * [1000, 1000, 1000, 57.3], crel * 1000, ft[:3], [ft[3] * 100], [tc]]
                              ).astype(np.float32)

    # --- actuation --------------------------------------------------------
    def _target(self, part_target):
        """Part pose target -> TCP target of the impedance controller (grasp model)."""
        R = rz(part_target[3] - self.yaw0) @ self.R0
        self.ctl.p_d = part_target[:3] - R @ self.o_local
        self.ctl.R_d = R

    def _run(self, prev, new, n_tick=5):
        steps = int(round(DT_CTRL / self.m.opt.timestep)) // n_tick
        ft_sum, fmax = np.zeros(4), 0.0
        for k in range(n_tick):
            self._target(prev + (new - prev) * (k + 1) / n_tick)
            self.robot.step(steps)
            w = self.contact_wrench()
            ft_sum += w
            fmax = max(fmax, float(np.linalg.norm(w[:3])))
        return ft_sum / n_tick, fmax

    def step(self, a):
        a = np.clip(np.asarray(a, float), -ACT_MAX, ACT_MAX)
        prev = self.cmd.copy()
        self.cmd = self.cmd + a
        self.cmd[2] = max(self.cmd[2], self.floor + PART_HALF[2] - 0.006)
        self.ft, fmax = self._run(prev, self.cmd)
        self.max_force = max(self.max_force, fmax)
        guard = fmax > F_LIMIT
        if guard:
            self.guard_stops += 1
            prev = self.cmd.copy()
            self.cmd[2] += 0.004
            self._run(prev, self.cmd)
        if self.t_contact < 0 and np.linalg.norm(self.ft[:3]) > 0.5:
            self.t_contact = self.t
        self.t += 1
        return self.obs(), guard

    def seated_obs(self, o):
        return o[2] < -DEPTH * 1000 + 1.5

    def ground_truth(self):
        pp = self.part_pose()
        xy = 1000 * float(np.linalg.norm(pp[:2] - self.pocket[:2]))
        z = 1000 * float(pp[2] - (self.floor + PART_HALF[2]))
        ok = xy < 1.2 and abs(z) < 2.0 and abs(wrap_half(pp[3] - self.pocket[2])) < np.deg2rad(2.0)
        return ok, xy, z


def insert(env: ArmInsertion, policy, fallback=None, max_steps=MAX_STEPS, on_step=None):
    """Closed-loop insertion; switches to `fallback` at 60 % of the budget if not seated."""
    try:
        o = env.obs()
        policy.reset()
        pol, used_fb, seated_for = policy, False, 0
        for t in range(max_steps):
            if fallback is not None and not used_fb and t == int(max_steps * 0.6) and not env.seated_obs(o):
                pol, used_fb = fallback, True
                pol.reset()
                if on_step:
                    on_step("fallback")
            o, _ = env.step(pol.act(o))
            seated_for = seated_for + 1 if env.seated_obs(o) else 0
            if seated_for >= 3:
                break
        ok, xy, z = env.ground_truth()
        return EpisodeResult(bool(ok), env.t, env.max_force, env.guard_stops, xy, z, used_fb)
    finally:
        env.close()


def estimate_pocket(m, d, site, rng):
    """Tray localisation (perception) with error - the policy never sees ground truth."""
    p = d.site_xpos[site]
    yaw = quat_yaw(d.xquat[m.site_bodyid[site]])
    return np.array([p[0] + rng.normal(0, M.KIT_EST_XY_SIGMA), p[1] + rng.normal(0, M.KIT_EST_XY_SIGMA),
                     yaw + rng.normal(0, M.KIT_EST_YAW_SIGMA)])


def tcp_goal_for(pl, arm, o_local, part_goal, closing_yaw):
    """TCP pose that puts the grasped part centre at part_goal with the given closing yaw."""
    from .control import top_down_rotation
    R = top_down_rotation(closing_yaw)
    return part_goal - R @ o_local, R


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi
