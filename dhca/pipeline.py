"""DHCA orchestrator: Stage 1 (RL) -> Stage 2 (MP) -> Stage 3 (Vision) -> Stage 4 (MP).

  Stage 1  Decision AI      chooses the next skill from the masked action set
  Stage 2  Approach Motion  safe-height corridor to an observation pose above
                            the *coarse* (overhead camera) estimate
  Stage 3  Coordinate Est.  eye-in-hand RGB-D refinement -> mm-level pose
  Stage 4  Manipulation     grasp at the refined pose, tactile verification,
                            place into the outfeed tote

Failures in Stages 2-4 never crash the episode: they are caught, the robot
recovers to a safe pose, the world is re-perceived and the decision layer
re-plans from the updated task state (closed loop).
"""
import time
from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from . import config as C
from .control import IKSolver, Robot, SafetyGuard, SafetyViolation
from .decision import ON_TABLE, PLACED, ObjState, TaskState, action_mask, action_name
from .perception import Camera, PoseEstimator, yaw_error_sym
from .scene import object_ground_truth, panda_arm_spec, panda_seed_fn, randomize_scene
from .skills import Manipulator, MotionPlanner


@dataclass
class PickRecord:
    obj: int
    value: int
    coarse_err_mm: float = float("nan")
    fine_err_mm: float = float("nan")
    fine_yaw_err_deg: float = float("nan")
    refined_shift_mm: float = float("nan")
    grasp_ok: bool = False
    reason: str = ""
    duration_s: float = 0.0


@dataclass
class EpisodeLog:
    seed: int
    policy: str
    values: list
    actions: list = field(default_factory=list)
    picks: list = field(default_factory=list)
    violations: list = field(default_factory=list)
    placed_value: int = 0
    reward: float = 0.0
    sim_time_s: float = 0.0
    wall_time_s: float = 0.0
    replans: int = 0


class DHCAPipeline:
    def __init__(self, model, data, ids, policy, policy_name="rl", viewer=None,
                 realtime=False, frame_hook=None, verbose=True, seed=0):
        self.m, self.d, self.ids = model, data, ids
        self.policy, self.policy_name = policy, policy_name
        self.verbose = verbose
        self.rng = np.random.default_rng(seed)
        self.arm = panda_arm_spec(model, ids)
        self.guard = SafetyGuard(model, self.arm)
        self.ik = IKSolver(model, self.arm, data)
        self.robot = Robot(model, data, self.arm, self.guard, viewer, realtime, frame_hook)
        self.planner = MotionPlanner(self.robot, self.ik, self.guard, self.arm,
                                     seed_fn=panda_seed_fn)
        self.manip = Manipulator(self.robot, self.planner, self.arm)
        self.overhead = PoseEstimator(Camera(model, "overhead", C.OVERHEAD_CAM_RES,
                                             C.OVERHEAD_DEPTH_NOISE, self.rng,
                                             C.OVERHEAD_EXTRINSIC_ERR))
        self.wrist = PoseEstimator(Camera(model, "wrist", C.WRIST_CAM_RES,
                                          C.WRIST_DEPTH_NOISE, self.rng, C.WRIST_EXTRINSIC_ERR))
        self.stage = ""          # shown in videos / HUD
        self.coarse = {}

    # ------------------------------------------------------------------ utils
    def log(self, msg):
        if self.verbose:
            print(f"  [t={self.d.time:6.2f}s] {msg}")

    def set_stage(self, s):
        self.stage = s
        self.log(s)

    def perceive_scene(self, state: TaskState):
        """Coarse global detection with the overhead camera (arm parked out of view)."""
        self.set_stage("Perception | overhead camera: coarse detection")
        self.planner.park_clear()
        self.robot.settle(0.2)
        for i, g in enumerate(self.ids.obj_geoms):
            if state.objs[i].status != ON_TABLE:
                continue
            est = self.overhead.estimate(self.d, g)
            self.coarse[i] = est
            o = state.objs[i]
            o.reachable = bool(est.ok and np.all(est.pos[:2] > C.WORKSPACE_MIN[:2])
                               and np.all(est.pos[:2] < C.WORKSPACE_MAX[:2]))
            o.easy = bool(est.ok and np.hypot(*est.pos[:2]) < C.REACH_EASY_RADIUS)

    def gt_err(self, i, est):
        p, yaw = object_ground_truth(self.d, self.ids, i)
        return (np.linalg.norm(est.pos - p) * 1e3,
                np.rad2deg(yaw_error_sym(est.yaw, yaw)))

    def next_free_slot(self):
        for s in C.PLACE_SLOTS:
            if all(np.linalg.norm(self.d.xpos[b][:2] - s) > 0.05 for b in self.ids.obj_bodies):
                return s
        raise SafetyViolation("outfeed tote is full")

    # ------------------------------------------------------------------ skills
    def do_pick(self, i, state: TaskState) -> PickRecord:
        rec = PickRecord(obj=i, value=state.objs[i].value)
        t0 = self.d.time
        coarse = self.coarse[i]
        rec.coarse_err_mm = self.gt_err(i, coarse)[0]

        self.set_stage(f"Stage 2 | Approach motion -> obj{i} (coarse estimate)")
        self.planner.approach(self.ids.cam_site, coarse.pos[:2], coarse.grasp_yaw,
                              coarse.pos[2] + C.OBSERVE_HEIGHT)
        self.robot.settle(0.15)

        self.set_stage(f"Stage 3 | Eye-in-hand coordinate estimation (obj{i})")
        fine = self.wrist.estimate(self.d, self.ids.obj_geoms[i])
        if not fine.ok:  # object not in view -> back off and look again (replanning)
            self.planner.approach(self.ids.cam_site, coarse.pos[:2], coarse.grasp_yaw,
                                  coarse.pos[2] + C.OBSERVE_HEIGHT + 0.12)
            self.robot.settle(0.15)
            fine = self.wrist.estimate(self.d, self.ids.obj_geoms[i])
        if not fine.ok:
            rec.reason = "not visible in wrist camera"
            rec.duration_s = self.d.time - t0
            return rec
        rec.fine_err_mm, rec.fine_yaw_err_deg = self.gt_err(i, fine)
        shift = np.linalg.norm(fine.pos[:2] - coarse.pos[:2])
        rec.refined_shift_mm = shift * 1e3
        if shift > C.REPLAN_THRESHOLD:
            self.planner.replans += 1
            self.log(f"refined pose shifted {shift*1e3:.1f} mm -> grasp re-planned on fine pose")

        self.set_stage(f"Stage 4 | Precise manipulation: grasp obj{i}")
        res = self.manip.grasp(fine, self.ids.obj_geoms[i], self.ids.obj_bodies[i])
        rec.grasp_ok, rec.reason = res.success, res.reason
        self.log(f"grasp {'OK' if res.success else 'FAILED'}: {res.reason} "
                 f"(tactile {res.finger_forces[0]:.1f}/{res.finger_forces[1]:.1f} N)")
        rec.duration_s = self.d.time - t0
        return rec

    def do_place(self, i):
        slot = self.next_free_slot()
        self.set_stage(f"Stage 4 | Place obj{i} into tote")
        self.manip.place(slot)
        b = self.ids.obj_bodies[i]
        in_tote = abs(self.d.xpos[b][1] - (-0.37)) < 0.13 and abs(self.d.xpos[b][0] - 0.5) < 0.18
        return bool(in_tote)

    # ------------------------------------------------------------------ episode
    def run_episode(self, seed: int) -> EpisodeLog:
        wall0 = time.time()
        rng = np.random.default_rng(seed)
        values = randomize_scene(self.m, self.d, self.ids, rng)
        self.robot.reset_command()
        self.robot.settle(0.3)
        self.planner.replans = 0
        state = TaskState(objs=[ObjState(value=v, easy=True) for v in values])
        log = EpisodeLog(seed=seed, policy=self.policy_name, values=values)
        self.perceive_scene(state)

        done = False
        while not done:
            mask = action_mask(state)
            a = self.policy.act(state, mask)
            name = action_name(a, state.n)
            self.set_stage(f"Stage 1 | Decision AI -> {name}  "
                           f"(budget {state.steps_left}, mask {mask.astype(int).tolist()})")
            log.actions.append(name)
            reward = -C.STEP_COST
            try:
                if a < state.n:
                    rec = self.do_pick(a, state)
                    log.picks.append(asdict(rec))
                    if rec.grasp_ok:
                        state.holding = a
                    else:
                        self.planner.recover()
                        self.perceive_scene(state)
                elif a == state.n:
                    i = state.holding
                    ok = self.do_place(i)
                    state.holding = -1
                    if ok:
                        state.objs[i].status = PLACED
                        state.placed.append(i)
                        reward += state.objs[i].value
                    else:
                        self.perceive_scene(state)
                else:
                    done = True
            except SafetyViolation as e:
                self.log(f"SAFETY GUARD: {e} -> recovery")
                log.violations.append(str(e))
                if state.holding >= 0:
                    state.holding = -1     # recovery opens the gripper
                self.planner.recover()
                self.perceive_scene(state)
            state.steps_left -= 1
            if state.steps_left <= 0:
                done = True
            if done and state.holding >= 0:
                reward -= 0.5
            log.reward += reward

        self.set_stage("Episode done | returning home")
        try:
            self.planner.retreat_home()
        except SafetyViolation:
            self.planner.recover()
        self.robot.settle(0.5)
        log.placed_value = sum(state.objs[i].value for i in state.placed)
        log.sim_time_s = round(self.d.time, 2)
        log.wall_time_s = round(time.time() - wall0, 2)
        log.replans = self.planner.replans
        return log
