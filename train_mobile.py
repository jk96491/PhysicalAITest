"""Train the v2 Stage-1 Decision AI (time-aware, dual-arm, mobile) and benchmark it.

Travel times come from A* path lengths on the real factory map, so the abstract
MDP and the physics pipeline share one time model.

    python train_mobile.py --episodes 300000
"""
import argparse
import json
import time

import mujoco  # noqa: F401  (model build)

from dhca import config as C
from dhca.control import Robot, SafetyGuard
from dhca.mobile_decision import (GreedyValuePolicy, NearestPolicy, PlannerPolicy, evaluate_m,
                                  expected_times, train_q_m)
from dhca.navigation import GridMap, Navigator
from dhca.rby1 import build_mobile_model


def travel_model():
    model, ids = build_mobile_model()
    data = mujoco.MjData(model)
    arm = ids.arms["right"]
    stepper = Robot(model, data, arm, SafetyGuard(model, arm))
    nav = Navigator(model, data, ids, stepper, GridMap(ids.obstacles), log=lambda s: None)
    return expected_times(nav)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    T = travel_model()
    print("expected leg times [s]:")
    for (a, b), v in sorted(T["travel"].items()):
        if a != b:
            print(f"  {a}->{b}: {v:5.1f}")

    t0 = time.time()
    pol, curve = train_q_m(T, args.episodes, args.seed)
    t_mask = time.time() - t0
    pol_nt, curve_nt = train_q_m(T, args.episodes, args.seed, temporal=False)

    bench = {
        "RL + logical & temporal masking": evaluate_m(pol, T),
        "RL, no masking": evaluate_m(pol_nt, T, temporal=False),
        "Greedy (highest value first)": evaluate_m(GreedyValuePolicy(), T),
        "Nearest station first": evaluate_m(NearestPolicy(), T),
        "Planner (MPC, expected times)": evaluate_m(PlannerPolicy(T), T, episodes=2000),
    }
    print(f"\ntrained {args.episodes} episodes in {t_mask:.0f}s, {len(pol.q)} states\n")
    print(f"{'policy':<34}{'return':>9}{'delivered value':>17}{'invalid/ep':>12}")
    for k, v in bench.items():
        print(f"{k:<34}{v['mean_return']:>9.2f}{v['mean_delivered_value']:>17.2f}{v['invalid_per_ep']:>12.2f}")
    print("\nlearning curve (mean return / 10k episodes):")
    for (e, a), (_, b) in list(zip(curve, curve_nt))[::3]:
        print(f"  {e:>7}  masked {a:6.2f}   unmasked {b:6.2f}")

    path = C.MODEL_DIR / "q_policy_mobile.json"
    pol.save(path)
    C.LOG_DIR.mkdir(parents=True, exist_ok=True)
    (C.LOG_DIR / "mobile_decision_training.json").write_text(json.dumps(
        {"episodes": args.episodes, "benchmark": bench, "curve_masked": curve,
         "curve_unmasked": curve_nt,
         "travel": {f"{a}>{b}": v for (a, b), v in T["travel"].items()}}, indent=2))
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
