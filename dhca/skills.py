"""Stage 2 (Approach Motion) and Stage 4 (Precise Manipulation) - deterministic MP skills.

Every motion is *planned completely before it is executed*: if any waypoint is
infeasible (IK failure, joint limit, configuration flip, unsafe sweep), the
planner re-plans with an alternative grasp symmetry / IK seed, and only raises
SafetyViolation when no candidate is feasible. Nothing is sent to the actuators
until a full, validated plan exists.
"""
from dataclasses import dataclass

import mujoco
import numpy as np

from . import config as C
from .control import (IKSolver, Robot, SafetyGuard, SafetyViolation, arm_collisions, mat_from_quat,
                      quat_from_mat, slerp, top_down_rotation, wrap_pi)
from .arm import ArmSpec

SWEEP_STEP = 0.02      # rad: max joint motion between two collision checks of a transit


@dataclass
class GraspResult:
    success: bool
    reason: str
    finger_forces: tuple = (0.0, 0.0)
    finger_gap: float = 0.0


# A plan is a list of segments: ("path", [q...], duration) or ("joints", q_goal, None)
Plan = list


class MotionPlanner:
    """Stage 2: collision-avoiding approach via a safe-height corridor.

    v1 planner: lift (Cartesian line) -> transit at SAFE_Z (joint space, FK-swept)
    -> descend (Cartesian line). v2: swap in RRT*/OMPL or cuRobo for clutter.
    """

    def __init__(self, robot: Robot, ik: IKSolver, guard: SafetyGuard, arm: ArmSpec,
                 surface_z=0.0, seed_fn=None, safe_dz=C.SAFE_Z,
                 min_transit_dz=C.MIN_TRANSIT_TCP_Z):
        self.robot, self.ik, self.guard, self.arm = robot, ik, guard, arm
        self.seed_fn = seed_fn            # optional: target pos -> extra IK seeds
        self.safe_dz = safe_dz
        self.min_transit_dz = min_transit_dz
        self.check_collisions = True
        # region where the TCP must stay high during transits (above the parts);
        # default: the whole arm workspace, mobile robot: only over the table
        self.sweep_region = None
        self.ignore_bodies = set()       # e.g. the part currently held
        self.loaded = False              # slower joint transits while carrying a part
        # optional: transit goal (world) -> via points (world) outside the sweep region,
        # used to rise first when a direct joint-space transit would dip over the table
        self.via_fn = None
        # extra transit heights (above safe_z) tried in order when the nominal one is blocked
        self.transit_dz = (0.0,)
        self.replans = 0
        self.set_surface(surface_z)

    def set_surface(self, z):
        """Height of the work surface the arm operates on (table top)."""
        self.surface_z = float(z)
        self.safe_z = self.surface_z + self.safe_dz
        self.min_transit_z = self.surface_z + self.min_transit_dz
        self.guard.z_floor = self.surface_z + 0.004

    # ------------------------------------------------------------ planning
    def plan_line(self, site, p1, R1, q0, speed=C.CART_SPEED):
        """Straight Cartesian line for `site` from configuration q0. Returns a path segment."""
        self.guard.check_cartesian(p1, "line goal")
        last_err = None
        for step, iters in ((0.01, 60), (0.004, 150)):   # retry with finer resolution
            try:
                qs = self._line_waypoints(site, p1, R1, q0, step, iters)
                p0, R0 = self.fk(site, q0)
                dur = max(0.35, 1.875 * np.linalg.norm(p1 - p0) / speed,
                          1.875 * self._rot_angle(R0, R1) / 1.5)
                return ("path", qs, dur)
            except SafetyViolation as e:
                last_err = e
        raise last_err

    def _line_waypoints(self, site, p1, R1, q0, step, iters):
        p0, R0 = self.fk(site, q0)
        n = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / step)) + 1)
        n = max(n, int(np.ceil(self._rot_angle(R0, R1) / 0.05)) + 1)
        qa, qb = quat_from_mat(R0), quat_from_mat(R1)
        qs, q = [np.array(q0, float)], np.array(q0, float)
        for k in range(1, n):
            t = k / (n - 1)
            q, ok, ep, er = self.ik.solve(site, p0 + t * (p1 - p0),
                                          mat_from_quat(slerp(qa, qb, t)), q, iters=iters)
            if not ok:
                raise SafetyViolation(f"IK failed on line (pos {ep*1e3:.1f} mm, rot {er:.3f} rad)")
            self.guard.check_joints(q, "line waypoint")
            if self.check_collisions:          # Cartesian lines are swept like transits
                self.ik.set_q(q)
                hits = arm_collisions(self.ik.m, self.ik.d, self.arm, self.ignore_bodies)
                if hits:
                    nm = mujoco.mj_id2name(self.ik.m, mujoco.mjtObj.mjOBJ_BODY, hits[0][1])
                    raise SafetyViolation(f"line would collide with '{nm}'")
            qs.append(q.copy())
        self.guard.check_path(qs, "line")
        return qs

    def ik_multi_seed(self, site, pos, R, q_now):
        """Solve IK from several seeds; return valid solutions, best posture first."""
        seeds = list(self.seed_fn(pos)) if self.seed_fn else []
        seeds += [q_now, self.arm.home_q]
        sols = []
        for seed in seeds:
            q_s, ok, ep, er = self.ik.solve(site, pos, R, seed, iters=300)
            if ok and np.all(q_s > self.guard.lo) and np.all(q_s < self.guard.hi):
                sols.append(q_s)
        if not sols:
            raise SafetyViolation(f"IK failed for transit (pos {ep*1e3:.1f} mm, rot {er:.3f})")
        span = self.guard.hi - self.guard.lo
        def cost(qq):  # posture: distance to home + proximity to joint limits
            margin = np.minimum(qq - self.guard.lo, self.guard.hi - qq) / span
            return np.linalg.norm(qq - self.arm.home_q) + 2.0 * np.sum(np.maximum(0, 0.08 - margin))
        return sorted(sols, key=cost)

    def plan_transit(self, q0, q1, samples=25):
        """Joint-space transit, swept for TCP height and for arm collisions."""
        self.guard.check_joints(q1, "transit")
        # sweep resolution: at most SWEEP_STEP rad of joint motion between checks (a fixed
        # count of samples let long transits clip thin obstacles between samples)
        samples = max(samples, int(np.ceil(np.max(np.abs(np.asarray(q1) - q0)) / SWEEP_STEP)) + 1)
        for t in np.linspace(0, 1, samples):
            q = q0 + t * (q1 - q0)
            p, _ = self.fk(self.arm.tcp_site, q)
            over = self.sweep_region(p) if self.sweep_region else self.guard.inside_xy(p)
            if p[2] < self.min_transit_z and over and not self.loaded:
                # (while loaded the collision sweep covers fingers + part vs. table/tote)
                raise SafetyViolation(f"transit would sweep TCP down to z={p[2]:.3f}")
            if self.check_collisions and t > 0:
                hits = arm_collisions(self.ik.m, self.ik.d, self.arm, self.ignore_bodies)
                if hits:
                    nm = mujoco.mj_id2name(self.ik.m, mujoco.mjtObj.mjOBJ_BODY, hits[0][1])
                    raise SafetyViolation(f"transit would collide with '{nm}'")
        return ("joints", np.array(q1, float), C.LOADED_JOINT_VEL if self.loaded else None)

    def plan_lift(self, q0):
        """Vertical line up to SAFE_Z if we are below it."""
        p, R = self.fk(self.arm.tcp_site, q0)
        if p[2] >= self.safe_z - 0.01:
            return [], q0
        try:   # parked outside the workspace (e.g. tucked carry pose): no lift needed,
            self.guard.check_cartesian(np.array([p[0], p[1], self.safe_z]), "lift")
        except SafetyViolation:   # the collision-swept joint transit takes over
            return [], q0
        try:
            seg = self.plan_line(self.arm.tcp_site, np.array([p[0], p[1], self.safe_z]), R, q0)
        except SafetyViolation:   # no straight lift from this configuration: transit instead
            return [], q0
        return [seg], seg[1][-1]

    def _detour(self, q, q_t, R, goal_p):
        """Two-leg transit when the direct one fails: via the ready pose, then via
        points from `via_fn` (rise outside the table first, then move over it high)."""
        try:
            return [self.plan_transit(q, self.arm.home_q), self.plan_transit(self.arm.home_q, q_t)]
        except SafetyViolation as e:
            err = e
        for p in (self.via_fn(goal_p) if self.via_fn else []):
            try:
                self.guard.check_cartesian(p, "via point")
                sols = self.ik_multi_seed(self.arm.tcp_site, p, R, q)
            except SafetyViolation as e:
                err = e
                continue
            for q_v in sols:
                try:
                    return [self.plan_transit(q, q_v), self.plan_transit(q_v, q_t)]
                except SafetyViolation as e:
                    err = e
        raise err

    def plan_approach(self, site, target_xy, yaw_candidates, final_z, extra=None):
        """Plan lift -> transit -> descend so `site` ends at (target_xy, final_z).

        `extra(q_end, R)` may append more segments (e.g. the grasp descent) and is
        planned inside the same feasibility loop, so a failure there also triggers
        re-planning with the next candidate.
        """
        tcp = self.arm.tcp_site
        plan, q = self.plan_lift(self.robot.q_cmd.copy())
        local = self._site_local_offset(site)
        errors = []
        cands = [(dz, ci, yaw) for dz in self.transit_dz for ci, yaw in enumerate(yaw_candidates)]
        for dz, ci, yaw in cands:
            R = top_down_rotation(yaw)
            offset = R @ local
            transit = np.array([target_xy[0] - offset[0], target_xy[1] - offset[1], self.safe_z + dz])
            goal = np.array([target_xy[0], target_xy[1], final_z]) - offset
            try:
                self.guard.check_cartesian(transit, "transit goal")
                sols = self.ik_multi_seed(tcp, transit, R, q)
            except SafetyViolation as e:
                errors.append(str(e))
                continue
            for k, q_t in enumerate(sols):
                try:
                    try:
                        segs = [self.plan_transit(q, q_t)]
                    except SafetyViolation:
                        segs = self._detour(q, q_t, R, transit)
                    q_end = q_t
                    if abs(goal[2] - transit[2]) > 1e-3:
                        seg = self.plan_line(tcp, goal, R, q_t)
                        segs.append(seg)
                        q_end = seg[1][-1]
                    if extra is not None:
                        more, q_end = extra(q_end, R)
                        segs += more
                    if ci > 0 or k > 0 or dz > 0:
                        self.replans += 1
                    return plan + segs, R
                except SafetyViolation as e:
                    errors.append(str(e))
        raise SafetyViolation("no feasible approach: " + " | ".join(dict.fromkeys(errors)))

    # ------------------------------------------------------------ execution
    def execute(self, plan: Plan):
        for kind, payload, dur in plan:
            if kind == "path":
                self.robot.follow_path(payload, dur)
            else:
                self.robot.move_joints(payload, max_vel=dur)   # dur slot = optional joint speed

    def approach(self, site, target_xy, closing_yaw, final_z):
        plan, R = self.plan_approach(site, target_xy, self.grasp_yaw_candidates(closing_yaw), final_z)
        self.execute(plan)
        return R

    def retreat_home(self):
        plan, q = self.plan_lift(self.robot.q_cmd.copy())
        plan.append(self.plan_transit(q, self.arm.home_q))
        self.execute(plan)

    def park_clear(self):
        """Move the arm out of the overhead camera's view."""
        plan, q = self.plan_lift(self.robot.q_cmd.copy())
        plan.append(self.plan_transit(q, self.arm.clear_q))
        self.execute(plan)

    def recover(self):
        """Safe recovery after a violation: hold, back off upward, go home."""
        self.robot.monitor_contacts = False
        try:
            self.robot.reset_command()
            self.robot.gripper(True, 0.3)
            q = self.robot.q_cmd.copy()
            p, R = self.fk(self.arm.tcp_site, q)
            try:
                up = np.array([p[0], p[1], min(self.safe_z, p[2] + 0.10)])
                self.execute([self.plan_line(self.arm.tcp_site, up, R, q, speed=0.1)])
            except SafetyViolation:
                pass
            try:   # only move on if a collision-free way home exists; otherwise hold still
                self.execute([self.plan_transit(self.robot.q_cmd.copy(), self.arm.home_q)])
            except SafetyViolation:
                pass
            self.robot.settle(0.3)
        finally:
            self.robot.monitor_contacts = True

    # ------------------------------------------------------------ helpers
    def current_closing_yaw(self, q=None):
        _, R = self.fk(self.arm.tcp_site, self.robot.q_cmd if q is None else q)
        return float(np.arctan2(R[1, 1], R[0, 1]))  # hand-y direction

    def grasp_yaw_candidates(self, yaw):
        """Parallel fingers are symmetric: yaw and yaw+pi; try the one nearer the wrist first."""
        cur = self.current_closing_yaw()
        cands = [wrap_pi(yaw), wrap_pi(yaw + np.pi)]
        return sorted(cands, key=lambda c: abs(wrap_pi(c - cur)))

    def fk(self, site, q):
        self.ik.set_q(q)
        d = self.ik.d
        return d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()

    def _site_local_offset(self, site):
        """tcp->site vector expressed in the TCP frame (rigid, so any q works)."""
        p_t, R_t = self.fk(self.arm.tcp_site, self.arm.home_q)
        p_s, _ = self.fk(site, self.arm.home_q)
        return R_t.T @ (p_s - p_t)

    @staticmethod
    def _rot_angle(Ra, Rb):
        c = (np.trace(Ra.T @ Rb) - 1) / 2
        return float(np.arccos(np.clip(c, -1, 1)))


class Manipulator:
    """Stage 4: precise grasp / place with tactile verification."""

    def __init__(self, robot: Robot, planner: MotionPlanner, arm: ArmSpec, grasp_dz=0.004):
        self.robot, self.planner, self.arm = robot, planner, arm
        self.grasp_dz = grasp_dz          # TCP height above the part centre when closing

    def grasp(self, est, geom_id, body_id) -> GraspResult:
        pl, rb, tcp = self.planner, self.robot, self.arm.tcp_site
        x, y, z = est.pos

        stash = {}

        def descent(q_end, R):
            seg = pl.plan_line(tcp, np.array([x, y, z + self.grasp_dz]), R, q_end, speed=0.12)
            stash["lift"] = pl.plan_line(tcp, np.array([x, y, pl.safe_z]), R, seg[1][-1], speed=0.2)
            return [seg], seg[1][-1]

        # pre-grasp above the refined pose, then the final descent - planned as one unit
        plan, R = pl.plan_approach(tcp, (x, y), pl.grasp_yaw_candidates(est.grasp_yaw),
                                   z + C.PREGRASP_DZ, extra=descent)
        rb.gripper(True, 0.25)
        pl.execute(plan)
        rb.settle(0.1)
        rb.wait_converged(0.01)
        z0 = rb.d.xpos[body_id][2]
        rb.gripper(False, 0.6)
        forces = rb.finger_contact_forces(geom_id)
        gap = rb.finger_gap()
        if gap < C.MIN_FINGER_GAP:
            return self._fail("gripper closed on nothing", forces, gap)
        if min(forces) < C.MIN_CONTACT_FORCE:
            return self._fail("insufficient tactile contact", forces, gap)
        pl.execute([stash["lift"]])
        rb.settle(0.15)
        forces = rb.finger_contact_forces(geom_id)
        lifted = rb.d.xpos[body_id][2] - z0
        if lifted < 0.6 * (pl.safe_z - (z + self.grasp_dz)) or min(forces) < C.MIN_CONTACT_FORCE:
            return self._fail(f"object slipped during lift (lifted {lifted*100:.1f} cm)", forces, gap)
        return GraspResult(True, "ok", tuple(forces), gap)

    def place(self, slot_xy):
        pl, tcp = self.planner, self.arm.tcp_site
        place_z = pl.surface_z + C.OBJ_HALF[2] + 0.012
        cur = pl.current_closing_yaw()
        # the box may be released at any yaw inside the tote -> 4 candidates
        cands = [wrap_pi(cur + k * np.pi / 2) for k in (0, 1, -1, 2)]
        stash = {}

        def retreat(q_end, R):
            stash["up"] = pl.plan_line(tcp, np.array([slot_xy[0], slot_xy[1], pl.safe_z]), R, q_end)
            return [], q_end

        plan, R = pl.plan_approach(tcp, slot_xy, cands, place_z, extra=retreat)
        pl.execute(plan)
        self.robot.wait_converged(0.01)          # release only once the wrist has arrived
        self.robot.gripper(True, 0.4)
        pl.execute([stash["up"]])

    def _fail(self, reason, forces, gap):
        self.robot.gripper(True, 0.3)
        return GraspResult(False, reason, tuple(forces), gap)
