"""Stage 5 viewer: kitting-tray insertion (1.5 mm clearance), rule-only MP vs IL student.

    python run_insertion.py                     # viewer, slow motion
    python run_insertion.py --policy student --episodes 6
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from dhca import config as C
from dhca.imitation import StudentPolicy
from dhca.insertion import (DT_CTRL, ForceSearchExpert, InsertionEnv, OpenLoopPolicy, run_episode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["compare", "student", "expert", "openloop"], default="compare")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--slowmo", type=float, default=4.0)
    args = ap.parse_args()
    env = InsertionEnv()
    student = StudentPolicy.load(C.MODEL_DIR / "insertion_bc.pt")
    pols = {"student": [student], "expert": [ForceSearchExpert()], "openloop": [OpenLoopPolicy()],
            "compare": [OpenLoopPolicy(), student]}[args.policy]
    # seeds where the perception error is large enough to matter (open loop tends to fail)
    seeds, s = [], args.seed
    while len(seeds) < args.episodes:
        env.reset(s)
        if np.linalg.norm((env.est - env.pocket)[:2]) > 0.0016 or args.policy != "compare":
            seeds.append(s)
        s += 1
    with mujoco.viewer.launch_passive(env.m, env.d, show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:] = [0.0, 0.0, 0.79]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.42, 135, -30
        for sd in seeds:
            for pol in pols:
                if not v.is_running():
                    return
                env.reset(sd)
                err = (env.est - env.pocket) * [1000, 1000, 57.3]
                print(f"\nseed {sd} | {pol.name:20s} | perception error x {err[0]:+.1f} mm, "
                      f"y {err[1]:+.1f} mm, yaw {err[2]:+.2f} deg")
                v.sync()
                time.sleep(1.0)
                r = run_episode(env, pol, sd, viewer=_SlowViewer(v, args.slowmo))
                print(f"   -> {'SUCCESS' if r.success else 'FAILED '} in {r.steps * DT_CTRL:.2f}s, "
                      f"max force {r.max_force:.1f} N, guard stops {r.guard_stops}, "
                      f"final xy err {r.final_xy_err_mm:.2f} mm, z err {r.final_z_err_mm:.1f} mm")
                time.sleep(1.5)


class _SlowViewer:
    """Viewer proxy: sync + sleep so a 50 ms control step lasts slowmo x 50 ms."""

    def __init__(self, v, slowmo):
        self.v, self.slowmo, self.t = v, slowmo, time.time()

    def sync(self):
        self.v.sync()
        dt = DT_CTRL * self.slowmo - (time.time() - self.t)
        if dt > 0:
            time.sleep(dt)
        self.t = time.time()


if __name__ == "__main__":
    main()
