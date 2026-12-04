"""Stage 0 preview: RB-Y1 navigating the factory (A* + pure pursuit + docking + SSM).

    python run_nav_preview.py              # viewer
    python run_nav_preview.py --headless   # just print the stats
"""
import argparse

import mujoco
import mujoco.viewer
import numpy as np

from dhca import mobile_config as M
from dhca.control import Robot, SafetyGuard, SafetyViolation
from dhca.navigation import AGVController, GridMap, Navigator
from dhca.rby1 import base_frame, build_mobile_model, randomize_mobile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--route", default="A,P,B,P,home")
    args = ap.parse_args()

    model, ids = build_mobile_model()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(args.seed)
    randomize_mobile(model, data, ids, rng)

    viewer = None
    if not args.headless:
        viewer = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
        viewer.cam.lookat[:] = [0.6, 0.0, 0.4]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 7.5, 205, -45

    arm = ids.arms["right"]
    guard = SafetyGuard(model, arm, M.ARM_WS_MIN, M.ARM_WS_MAX, frame=lambda: base_frame(data, ids))
    stepper = Robot(model, data, arm, guard, viewer, realtime=viewer is not None)
    stepper.step_hooks.append(AGVController(model, ids, rng))
    grid = GridMap(ids.obstacles)
    nav = Navigator(model, data, ids, stepper, grid,
                    log=lambda s: print(f"  [t={data.time:6.1f}s] {s}"))
    stepper.settle(0.5)

    try:
        for stop in args.route.split(","):
            if stop == "home":
                nav.go_to(nav.axle_point(M.HOME), M.HOME[2], label="home")
            else:
                nav.go_to_station(ids.stations[stop])
            stepper.settle(1.0)
    except SafetyViolation as e:
        print("SAFETY:", e)
    except KeyboardInterrupt:
        print("viewer closed")
    s = nav.stats
    print(f"\ndistance {s.distance:.1f} m, drive time {s.drive_time:.1f} s, "
          f"protective stops {s.protective_stops}, slowed {s.slowdown_time:.1f} s")
    if s.dock_errors_mm:
        print(f"dock error mean {np.mean(s.dock_errors_mm):.0f} mm / "
              f"{np.mean(s.dock_yaw_errors_deg):.1f} deg over {len(s.dock_errors_mm)} dockings")
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
