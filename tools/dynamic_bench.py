"""Hybrid-architecture ablation, layer 1 (decision): RL vs rules vs a model-based planner
on the dynamic-arrival task (dhca/dynamic_decision.py), abstract MDP with the
calibrated v2 time model.

    python tools/dynamic_bench.py --episodes 1500000     # -> models/q_policy_dynamic.json,
                                                          #    logs/dynamic_bench.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1_500_000)
    ap.add_argument("--eval", type=int, default=5000)
    ap.add_argument("--p-pick-b", type=float, default=None,
                    help="true pick success at station B (unmodelled by planner / greedy)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--bucket", type=float, default=None, help="Stage 1 time bucket (s) for the tabular RL state")
    args = ap.parse_args()
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)

    from dhca import config as C
    from dhca import dynamic_decision as D
    from dhca import mobile_config as M
    if args.bucket:
        M.TIME_BUCKET = args.bucket
    print("time bucket", M.TIME_BUCKET)
    from train_mobile import travel_model
    T = travel_model()
    kw = {} if args.p_pick_b is None else {"p_pick": {"A": D.P_PICK, "B": args.p_pick_b}}
    print("env:", kw or "nominal")

    t0 = time.time()
    print("RL with logical + temporal masking")
    pol, curve = D.train_q(T, args.episodes, seed=0, **kw)
    pol.save(C.MODEL_DIR / f"q_policy_dynamic{args.tag}.json")
    print(f"  {time.time() - t0:.0f}s, {len(pol.q)} states")
    print("RL without masking")
    pol_nm, curve_nm = D.train_q(T, args.episodes, seed=0, temporal=False, **kw)

    res = {}
    for name, p, n, temporal in [("RL + masking", pol, args.eval, True),
                                 ("RL, no masking", pol_nm, args.eval, False),
                                 ("Greedy + wait", D.GreedyWait(), args.eval, True),
                                 ("Nearest + wait", D.NearestWait(), args.eval, True),
                                 ("Planner (MPC) + wait", D.PlannerWait(T), min(args.eval, 2000), True)]:
        res[name] = D.evaluate(p, T, episodes=n, temporal=temporal, **kw)
        r = res[name]
        print(f"  {name:22} value {r['mean_delivered_value']:5.2f} ± {r['ci95_value']:.2f}  "
              f"return {r['mean_return']:5.2f}  invalid/ep {r['invalid_per_ep']:.3f}  "
              f"trips {r['trips_per_ep']:.2f}  waits {r['waits_per_ep']:.2f}", flush=True)
    out = dict(episodes=args.episodes, results=res, curve_masked=curve, curve_unmasked=curve_nm,
               task=dict(rate=D.RATE, value_p=D.VALUE_P, shift=D.SHIFT, wait=D.WAIT_T, **{k: v for k, v in kw.items()}))
    (C.LOG_DIR / f"dynamic_bench{args.tag}.json").write_text(json.dumps(out, indent=2))
    print(f"-> {C.LOG_DIR / f'dynamic_bench{args.tag}.json'}")


if __name__ == "__main__":
    main()
