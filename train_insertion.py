"""Stage 5: collect expert demos, train the IL student, compare against baselines.

    python train_insertion.py                  # CPU, ~5 min
    python train_insertion.py --demos 800 --device cuda
"""
import argparse
import json
import time

import numpy as np
import torch

from dhca import config as C
from dhca.imitation import StudentPolicy, collect_demos, make_dataset, train_bc
from dhca.insertion import ForceSearchExpert, InsertionEnv, OpenLoopPolicy, run_episode

EVAL_SEEDS = range(1000, 1200)


def evaluate(env, pol, fallback=None):
    t0 = time.time()
    res = [run_episode(env, pol, s, fallback=fallback) for s in EVAL_SEEDS]
    f = np.array([r.max_force for r in res])
    ok = [r for r in res if r.success]
    out = {
        "success_rate": float(np.mean([r.success for r in res])),
        "mean_time_s_success": float(np.mean([r.steps for r in ok]) * 0.05) if ok else None,
        "max_force_mean_N": float(f.mean()), "max_force_p95_N": float(np.percentile(f, 95)),
        "episodes_with_guard_stop": int(sum(r.guard_stops > 0 for r in res)),
        "fallback_used": int(sum(r.fallback for r in res)),
        "eval_wall_s": round(time.time() - t0, 1),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", type=int, default=400)
    ap.add_argument("--noise", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    env = InsertionEnv()
    t0 = time.time()
    eps = collect_demos(env, range(args.demos), noise=args.noise)
    X, Y = make_dataset(eps)
    print(f"dataset {X.shape} -> {Y.shape} ({time.time() - t0:.0f}s)")
    net = train_bc(X, Y, epochs=args.epochs, device=args.device)
    C.MODEL_DIR.mkdir(exist_ok=True)
    torch.save(net.state_dict(), C.MODEL_DIR / "insertion_bc.pt")
    student = StudentPolicy(net)
    results = {}
    for name, pol, fb in [("open_loop_mp (rule only)", OpenLoopPolicy(), None),
                          ("force_search_expert (teacher)", ForceSearchExpert(), None),
                          ("il_student", student, None),
                          ("il_student + rule fallback", student, ForceSearchExpert())]:
        results[name] = evaluate(env, pol, fb)
        print(f"{name:32s} {results[name]}")
    results["_meta"] = {"demos_kept": len(eps), "samples": int(len(X)), "eval_seeds": "1000-1199",
                        "clearance_mm": 1.5, "perception_sigma_mm": 1.3}
    C.LOG_DIR.mkdir(exist_ok=True)
    (C.LOG_DIR / "insertion_eval.json").write_text(json.dumps(results, indent=2))
    print(f"total {time.time() - t0:.0f}s -> logs/insertion_eval.json, models/insertion_bc.pt")


if __name__ == "__main__":
    main()
