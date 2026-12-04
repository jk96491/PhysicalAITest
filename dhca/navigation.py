"""Stage 0 - Navigation (deterministic MP for the mobile base).

  GridMap        occupancy grid from the static obstacle registry, inflated by
                 the robot footprint
  plan_path      8-connected A* + line-of-sight shortcutting
  Navigator      pure-pursuit differential-drive tracking, rotate-in-place,
                 straight-line docking / undocking at stations
  SSM            speed & separation monitoring from a planar lidar (mj_ray):
                 slow down / protective stop for dynamic obstacles (the AGV)
  AGVController  patrolling AGV on its lane (it also yields to the robot)

The base never runs a learned controller: as on real AMRs, motion is planned on
a map and tracked by a feedback law, and the safety layer can always override it.
"""
import heapq
from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import mobile_config as M
from .control import SafetyViolation, wrap_pi
from .rby1 import MobileIds, Station, base_pose, dock_to_world


# ----------------------------------------------------------------------------- map
class GridMap:
    def __init__(self, obstacles, res=0.05, bounds=(-5.8, 8.8, -7.8, 7.8),
                 inflate=M.BASE_RADIUS + M.NAV_MARGIN):
        self.res = res
        self.x0, self.x1, self.y0, self.y1 = bounds
        self.nx = int(np.ceil((self.x1 - self.x0) / res))
        self.ny = int(np.ceil((self.y1 - self.y0) / res))
        xs = self.x0 + (np.arange(self.nx) + 0.5) * res
        ys = self.y0 + (np.arange(self.ny) + 0.5) * res
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        self.occ = np.zeros((self.nx, self.ny), bool)
        self.dist = np.full((self.nx, self.ny), np.inf)    # distance to nearest obstacle
        for cx, cy, hx, hy, yaw in obstacles:
            c, s = np.cos(yaw), np.sin(yaw)
            lx = c * (X - cx) + s * (Y - cy)
            ly = -s * (X - cx) + c * (Y - cy)
            dx = np.maximum(np.abs(lx) - hx, 0)
            dy = np.maximum(np.abs(ly) - hy, 0)
            self.dist = np.minimum(self.dist, np.hypot(dx, dy))
        self.occ = self.dist <= inflate

    def to_cell(self, p):
        return (int(np.clip((p[0] - self.x0) / self.res, 0, self.nx - 1)),
                int(np.clip((p[1] - self.y0) / self.res, 0, self.ny - 1)))

    def to_world(self, c):
        return np.array([self.x0 + (c[0] + 0.5) * self.res, self.y0 + (c[1] + 0.5) * self.res])

    def free(self, c):
        return 0 <= c[0] < self.nx and 0 <= c[1] < self.ny and not self.occ[c]

    def line_free(self, a, b):
        n = int(np.ceil(np.linalg.norm(b - a) / (self.res * 0.5))) + 1
        for t in np.linspace(0, 1, n):
            if not self.free(self.to_cell(a + t * (b - a))):
                return False
        return True


def plan_path(grid: GridMap, start, goal):
    """A* on the inflated grid, then greedy line-of-sight shortcutting."""
    s, g = grid.to_cell(start), grid.to_cell(goal)
    if not grid.free(g):
        raise SafetyViolation(f"navigation goal {np.round(goal, 2)} is inside an obstacle")
    if not grid.free(s):  # we may start slightly inside the inflation: escape to nearest free cell
        s = _nearest_free(grid, s)
    nbrs = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    # soft cost: prefer the middle of aisles
    clearance_cost = 0.6 * np.exp(-(grid.dist - M.BASE_RADIUS) / 0.25)
    openq = [(0.0, s)]
    came, cost = {s: None}, {s: 0.0}
    while openq:
        _, cur = heapq.heappop(openq)
        if cur == g:
            break
        for dx, dy, w in nbrs:
            n = (cur[0] + dx, cur[1] + dy)
            if not grid.free(n):
                continue
            nc = cost[cur] + w * (1.0 + clearance_cost[n])
            if nc < cost.get(n, np.inf):
                cost[n] = nc
                came[n] = cur
                h = np.hypot(g[0] - n[0], g[1] - n[1])
                heapq.heappush(openq, (nc + h, n))
    if g not in came:
        raise SafetyViolation("no collision-free path to the goal")
    cells = []
    c = g
    while c is not None:
        cells.append(c)
        c = came[c]
    pts = [grid.to_world(c) for c in reversed(cells)]
    pts[0], pts[-1] = np.asarray(start[:2], float), np.asarray(goal[:2], float)
    # shortcut
    out, i = [pts[0]], 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not grid.line_free(pts[i], pts[j]):
            j -= 1
        out.append(pts[j])
        i = j
    return np.array(out)


def _nearest_free(grid, c):
    best, bd = None, np.inf
    for dx in range(-15, 16):
        for dy in range(-15, 16):
            n = (c[0] + dx, c[1] + dy)
            if grid.free(n) and dx * dx + dy * dy < bd:
                best, bd = n, dx * dx + dy * dy
    if best is None:
        raise SafetyViolation("robot is trapped inside an obstacle")
    return best


def path_length(path):
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


# ----------------------------------------------------------------------------- AGV
class AGVController:
    """Mocap AGV shuttling along its lane; it stops if the robot is in its way."""

    def __init__(self, model, ids: MobileIds, rng, enabled=True):
        self.m, self.ids, self.enabled = model, ids, enabled
        self.dt = model.opt.timestep
        self.reset(rng)

    @staticmethod
    def lane_half():
        """Half-width of the lane corridor in which the robot (footprint centre) counts as
        'in the lane'. Shared by the AGV's yield rule and the robot's traffic rule."""
        return M.AGV_HALF[1] + M.BASE_RADIUS + 0.15

    def reset(self, rng):
        """Start-of-episode state (position drawn from `rng`)."""
        self.dir = 1
        self.pause = 0.0
        self.y = M.AGV_Y[0] + rng.uniform(0, M.AGV_Y[1] - M.AGV_Y[0])
        self.blocked = False
        self.blocked_t = 0.0
        self.escape_t = 0.0
        self.reversals = 0

    def __call__(self, data):
        if not self.enabled:
            data.mocap_pos[self.ids.agv_mocap] = [M.AGV_LANE_X, -6.5, 0]
            return
        if self.pause > 0:
            self.pause -= self.dt
        else:
            rx, ry, ryaw = base_pose(data, self.ids)
            # robot footprint centre (axle) and the AGV's own protective field
            cx, cy = rx + M.AXLE_X * np.cos(ryaw), ry + M.AXLE_X * np.sin(ryaw)
            ahead = (cy - self.y) * self.dir
            in_lane = abs(cx - M.AGV_LANE_X) < self.lane_half()
            self.blocked = in_lane and -(M.AGV_HALF[0] + 0.3) < ahead < M.AGV_HALF[0] + M.BASE_RADIUS + 0.6
            touching = self._touching(data)
            if touching:                      # bumper hit: back off a little
                self.y -= self.dir * 0.3 * self.dt
                self.blocked = True
            # deadlock recovery: a parked AGV can sit on the robot's crossing path and inside
            # its protective field (robot stopped by SSM, AGV waiting for the robot) -> after
            # yielding for a while the AGV drives away from the robot: it turns around if the
            # robot is ahead, or simply continues if the robot is behind it
            self.blocked_t = self.blocked_t + self.dt if self.blocked else 0.0
            if self.blocked_t > M.AGV_YIELD_REVERSE_S:
                if ahead > 0:
                    self.dir *= -1
                self.blocked_t = 0.0
                self.reversals += 1
                self.escape_t = M.AGV_ESCAPE_S
            if self.escape_t > 0:
                self.escape_t -= self.dt
                moving_away = (cy - self.y) * self.dir <= 0      # robot behind w.r.t. travel
                if moving_away and not touching:
                    self.blocked = False
            if not self.blocked:
                self.y += self.dir * M.AGV_SPEED * self.dt
            if self.y > M.AGV_Y[1] or self.y < M.AGV_Y[0]:
                self.y = np.clip(self.y, *M.AGV_Y)
                self.dir *= -1
                self.pause = M.AGV_PAUSE
        data.mocap_pos[self.ids.agv_mocap] = [M.AGV_LANE_X, self.y, 0]
        yaw = 0.0 if self.dir > 0 else np.pi
        data.mocap_quat[self.ids.agv_mocap] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]


    def _touching(self, data):
        for i in range(data.ncon):
            c = data.contact[i]
            if c.geom1 in self.ids.agv_geoms or c.geom2 in self.ids.agv_geoms:
                other = c.geom2 if c.geom1 in self.ids.agv_geoms else c.geom1
                if self.m.geom_bodyid[other] in self.ids.robot_bodies:
                    return True
        return False


# ----------------------------------------------------------------------------- nav
@dataclass
class NavStats:
    distance: float = 0.0
    drive_time: float = 0.0
    protective_stops: int = 0
    slowdown_time: float = 0.0
    dock_errors_mm: list = field(default_factory=list)
    dock_yaw_errors_deg: list = field(default_factory=list)


class Navigator:
    def __init__(self, model, data, ids: MobileIds, stepper, grid: GridMap, log=print):
        self.m, self.d, self.ids, self.stepper, self.grid = model, data, ids, stepper, grid
        self.log = log
        self.r, self.W = ids.wheel_radius, ids.track_width
        self.ctrl_every = 10                          # 50 Hz base control
        self.docked_at: Station | None = None
        self.stats = NavStats()
        self.mute_static = False
        self._stopped = False
        self.lidar_min = np.inf
        floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "factory_floor")
        self.floor_geom = floor
        self.stage_cb = None
        self.agv = None                 # AGVController, for lane-crossing traffic control
        self._waiting = False

    def reset(self):
        """Start-of-episode state."""
        self.docked_at = None
        self.stats = NavStats()
        self.mute_static = False
        self._stopped = False
        self._waiting = False
        self.lidar_min = np.inf

    # ------------------------------------------------------------- pose
    def pose(self):
        """Pose of the wheel-axle centre: the rotation centre of the diff drive."""
        x, y, yaw = base_pose(self.d, self.ids)
        return np.array([x + M.AXLE_X * np.cos(yaw), y + M.AXLE_X * np.sin(yaw), yaw])

    def axle_point(self, dock, back=0.0):
        """Axle-centre position for a base-origin dock pose, `back` metres behind it."""
        return dock_to_world(dock, [M.AXLE_X - back, 0.0])

    # ------------------------------------------------------------- wheels
    def _wheels(self, v, w):
        wl = (v - w * self.W / 2) / self.r
        wr = (v + w * self.W / 2) / self.r
        k = max(1.0, abs(wl) / M.WHEEL_MAX, abs(wr) / M.WHEEL_MAX)
        self.d.ctrl[self.ids.wheel_act[0]] = wl / k
        self.d.ctrl[self.ids.wheel_act[1]] = wr / k

    def back_off(self, dist=0.2, speed=0.1):
        """Reverse a little to release a contact (used by recovery, monitors muted)."""
        n = int(dist / speed / (self.ctrl_every * self.m.opt.timestep))
        for _ in range(n):
            self._wheels(-speed, 0.0)
            self.stepper.step(self.ctrl_every)
        self.stop(0.3)

    def stop(self, settle=0.4):
        self._wheels(0, 0)
        self.stepper.step(int(settle / self.m.opt.timestep))

    # ------------------------------------------------------------- safety
    def lidar(self, backwards=False):
        x, y, yaw = self.pose()
        h = yaw + (np.pi if backwards else 0.0)
        o = np.array([x, y, M.LIDAR_HEIGHT]) + np.array([np.cos(h), np.sin(h), 0]) * 0.36
        gid = np.array([-1], dtype=np.int32)
        stop_d, slow_d = np.inf, np.inf
        for a in np.linspace(-M.LIDAR_FOV / 2, M.LIDAR_FOV / 2, M.LIDAR_RAYS):
            vec = np.array([np.cos(h + a), np.sin(h + a), 0.0])
            dist = mujoco.mj_ray(self.m, self.d, o, vec, None, 1, self.ids.base_body, gid)
            if dist < 0 or dist > M.LIDAR_RANGE:
                continue
            g = int(gid[0])
            if self.m.geom_bodyid[g] in self.ids.robot_bodies:
                continue
            if self.m.geom_bodyid[g] == 0 or g in self.ids.barrier_geoms:
                continue          # mapped static structure: clearance is guaranteed by the planner
            if self.mute_static and g not in self.ids.agv_geoms:
                continue          # docking-field muting: only dynamic objects count
            fwd, lat = dist * np.cos(a), abs(dist * np.sin(a))
            # protective / warning fields: rectangles ahead of the robot (like a safety lidar)
            if lat < M.SSM_FIELD_HALFWIDTH:
                stop_d = min(stop_d, fwd)
            if lat < M.SSM_FIELD_HALFWIDTH + 0.25:
                slow_d = min(slow_d, fwd)
        self.lidar_min = stop_d
        return stop_d, slow_d

    def ssm_scale(self, backwards=False, v_cmd=M.V_MAX):
        """Velocity scale for translation from the protective / warning fields.

        The protective field length grows with the commanded speed (like a
        safety lidar with speed-dependent field sets): 0.15 m + 1.3 s * v.
        """
        dmin, dslow = self.lidar(backwards)
        stop_dist = min(M.SSM_STOP, 0.15 + 1.3 * abs(v_cmd))
        if dmin < stop_dist:
            if not self._stopped:
                self.stats.protective_stops += 1
                self.log(f"SSM: protective stop (obstacle at {dmin:.2f} m)")
            self._stopped = True
            return 0.0
        if self._stopped:
            self.log("SSM: path clear, resuming")
        self._stopped = False
        if dslow < M.SSM_SLOW:
            return float(np.clip((dslow - M.SSM_STOP) / (M.SSM_SLOW - M.SSM_STOP), 0, 1)) * 0.7 + 0.3
        return 1.0

    def lane_clear(self, p_now, p_next):
        """Traffic rule: enter the AGV lane only when the AGV is well away."""
        if self.agv is None or not self.agv.enabled:
            return True
        # Same test as the AGV's own yield check (footprint centre at the axle, same margin):
        # whenever the AGV considers the robot to be in its lane and stops for it, the robot
        # must consider itself in the lane and keep going, otherwise both wait forever.
        _, _, yaw = self.pose()
        axle = M.AXLE_X * np.array([np.cos(yaw), np.sin(yaw)])
        half = AGVController.lane_half()
        in_now = abs(p_now[0] + axle[0] - M.AGV_LANE_X) < half
        in_next = abs(p_next[0] + axle[0] - M.AGV_LANE_X) < half
        if in_now or not in_next:
            return True
        dy = self.agv.y - p_next[1]
        clearance = M.AGV_HALF[0] + M.BASE_RADIUS + 0.3
        t_cross = 2 * half / (0.6 * M.V_MAX)              # time to clear the lane corridor
        approaching = dy * self.agv.dir < 0
        if not approaching:                               # moving away (or paused past us)
            return abs(dy) > clearance
        return abs(dy) > clearance + M.AGV_SPEED * t_cross

    def check_base_contacts(self):
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            for g, o in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if g in self.ids.base_geoms and o != self.floor_geom and \
                        self.m.geom_bodyid[o] not in self.ids.robot_bodies:
                    name = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, o) or f"geom{o}"
                    raise SafetyViolation(f"base collision with '{name}'")

    # ------------------------------------------------------------- control loops
    def _tick(self):
        self.stepper.step(self.ctrl_every)
        self.check_base_contacts()
        self.stats.drive_time += self.ctrl_every * self.m.opt.timestep

    def follow(self, path, final_tol=0.07, timeout=120.0):
        path = np.asarray(path)
        seg = 0
        t0 = self.d.time
        last = self.pose()[:2]
        while True:
            x, y, yaw = self.pose()
            p = np.array([x, y])
            self.stats.distance += np.linalg.norm(p - last)
            last = p
            goal = path[-1]
            dgoal = np.linalg.norm(goal - p)
            if dgoal < final_tol:
                break
            if self.d.time - t0 > timeout:
                raise SafetyViolation("navigation timeout")
            # advance segment index
            while seg < len(path) - 2 and np.linalg.norm(path[seg + 1] - p) < M.LOOKAHEAD:
                seg += 1
            target = self._lookahead(path, seg, p)
            alpha = wrap_pi(np.arctan2(target[1] - y, target[0] - x) - yaw)
            scale = self.ssm_scale()
            ahead = p + 0.35 * np.array([np.cos(yaw), np.sin(yaw)])
            if not self.lane_clear(p, ahead):
                if not self._waiting:
                    self.log("Stage 0 | traffic control: waiting for the AGV to pass")
                self._waiting = True
                self._wheels(0.0, 0.0)
                self._tick()
                continue
            self._waiting = False
            near = self.lidar_min < 0.35          # too close to swing the casters around
            if scale < 1:
                self.stats.slowdown_time += self.ctrl_every * self.m.opt.timestep
            if dgoal < M.LOOKAHEAD:
                # point stabilisation near the goal: face it, then creep in
                ag = wrap_pi(np.arctan2(goal[1] - y, goal[0] - x) - yaw)
                if abs(ag) > np.deg2rad(20):
                    self._wheels(0.0, np.clip(1.8 * ag, -M.W_MAX, M.W_MAX))
                else:
                    vg = min(M.V_MAX, 0.6 * dgoal + 0.03)
                    sc = self.ssm_scale(v_cmd=vg)
                    self._wheels(vg * sc, 1.5 * ag * sc)
            elif abs(alpha) > np.deg2rad(50) or (scale == 0.0 and abs(alpha) > np.deg2rad(8)):
                # rotate in place: allowed during a protective stop unless something is very close
                self._wheels(0.0, 0.0 if near else np.clip(1.8 * alpha, -M.W_MAX, M.W_MAX))
            else:
                v = M.V_MAX * np.cos(alpha) * min(1.0, dgoal / 0.6 + 0.25)
                Ld = max(np.linalg.norm(target - p), 0.15)
                w = np.clip(2 * v * np.sin(alpha) / Ld, -M.W_MAX, M.W_MAX)
                self._wheels(v * scale, w * scale)
            self._tick()

    def _lookahead(self, path, seg, p):
        for k in range(seg, len(path) - 1):
            a, b = path[k], path[k + 1]
            d = b - a
            L = np.linalg.norm(d)
            if L < 1e-9:
                continue
            # intersection of the segment with a circle of radius LOOKAHEAD around p
            f = a - p
            A, B, Cc = d @ d, 2 * f @ d, f @ f - M.LOOKAHEAD ** 2
            disc = B * B - 4 * A * Cc
            if disc >= 0:
                t = (-B + np.sqrt(disc)) / (2 * A)
                if 0 <= t <= 1:
                    return a + t * d
        return path[-1]

    def rotate_to(self, yaw_goal, timeout=20.0):
        t0 = self.d.time
        while True:
            yaw = self.pose()[2]
            e = wrap_pi(yaw_goal - yaw)
            if abs(e) < M.YAW_TOL:
                break
            if self.d.time - t0 > timeout:
                raise SafetyViolation("rotation timeout")
            w = np.clip(2.0 * e, -M.W_MAX, M.W_MAX)
            if abs(w) < 0.12:
                w = 0.12 * np.sign(w)
            self._wheels(0.0, w)
            self._tick()
        self.stop(0.3)

    def straight(self, goal_xy, yaw_ref, speed=0.12, backwards=False, tol=M.GOAL_TOL, timeout=30.0):
        """Straight line with heading + cross-track correction (docking)."""
        t0 = self.d.time
        sgn = -1.0 if backwards else 1.0
        u = np.array([np.cos(yaw_ref), np.sin(yaw_ref)])
        start = self.pose()[:2]
        while True:
            x, y, yaw = self.pose()
            p = np.array([x, y])
            along = (goal_xy - p) @ u * sgn        # remaining distance in travel direction
            if along < tol:
                break
            if self.d.time - t0 > timeout:
                raise SafetyViolation("docking timeout")
            dp = p - goal_xy
            cross = u[0] * dp[1] - u[1] * dp[0]     # + = left of the line
            yaw_cmd = yaw_ref - np.clip(2.0 * cross, -0.3, 0.3) * sgn
            e = wrap_pi(yaw_cmd - yaw)
            v = sgn * min(speed, 0.6 * along + 0.02)
            scale = self.ssm_scale(backwards, v_cmd=v)
            self._wheels(v * scale, np.clip(2.5 * e, -0.5, 0.5) * scale)
            self._tick()
        self.stats.distance += np.linalg.norm(p - start)
        self.stop(0.4)

    # ------------------------------------------------------------- high level
    def predock(self, st: Station):
        return self.axle_point(st.dock, back=M.PREDOCK_BACK)

    def undock(self):
        if self.docked_at is None:
            return
        st = self.docked_at
        self.mute_static = True
        try:
            self.straight(self.predock(st), st.dock[2], speed=0.15, backwards=True, tol=0.03)
        finally:
            self.mute_static = False
        self.docked_at = None

    def go_to(self, xy, yaw=None, label="goal"):
        self.undock()
        x, y, _ = self.pose()
        path = plan_path(self.grid, np.array([x, y]), np.asarray(xy, float))
        self.log(f"Stage 0 | A* path to {label}: {len(path)} waypoints, {path_length(path):.2f} m")
        self.last_path = path
        self.follow(path)
        self.stop(0.2)
        if yaw is not None:
            self.rotate_to(yaw)

    def go_to_station(self, st: Station):
        if self.docked_at is st:
            return
        self.go_to(self.predock(st), st.dock[2], label=st.label)
        self.log(f"Stage 0 | docking at {st.label}")
        self.mute_static = True
        try:
            self.straight(self.axle_point(st.dock), st.dock[2], speed=0.12)
            self.rotate_to(st.dock[2])
        finally:
            self.mute_static = False
        self.docked_at = st
        x, y, yaw = base_pose(self.d, self.ids)
        err = np.hypot(x - st.dock[0], y - st.dock[1]) * 1e3
        self.stats.dock_errors_mm.append(err)
        self.stats.dock_yaw_errors_deg.append(np.rad2deg(abs(wrap_pi(yaw - st.dock[2]))))
        self.log(f"Stage 0 | docked: position error {err:.0f} mm, "
                 f"yaw error {self.stats.dock_yaw_errors_deg[-1]:.1f} deg")

    def travel_estimate(self, a_xy, b_xy):
        """Path length between two points on the static map (used by Stage 1)."""
        return path_length(plan_path(self.grid, np.asarray(a_xy), np.asarray(b_xy)))
