"""Train the Stage-1 Decision AI (tabular Q-learning) and benchmark it.

    python train_decision.py --episodes 60000

Outputs
  models/q_policy.json             trained policy
  logs/decision_training.json      learning curves (masked vs. unmasked) + benchmark
"""
import argparse
import json
import time

from dhca import config as C
from dhca.decision import GreedyPolicy, RandomPolicy, evaluate, train_q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=150000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    pol, curve_mask = train_q(args.episodes, use_mask=True, seed=args.seed)
    t_mask = time.time() - t0
    t0 = time.time()
    pol_nomask, curve_nomask = train_q(args.episodes, use_mask=False, seed=args.seed)
    t_nomask = time.time() - t0

    bench = {
        "RL + action masking": evaluate(pol),
        "RL without masking": evaluate(pol_nomask, use_mask=False),
        "Greedy priority list": evaluate(GreedyPolicy()),
        "Random (valid actions)": evaluate(RandomPolicy()),
    }
    print(f"\ntrained {args.episodes} episodes: masked {t_mask:.1f}s, unmasked {t_nomask:.1f}s, "
          f"{len(pol.q)} states visited\n")
    print(f"{'policy':<26}{'return':>10}{'placed value':>15}{'invalid/ep':>12}")
    for k, v in bench.items():
        print(f"{k:<26}{v['mean_return']:>10.3f}{v['mean_placed_value']:>15.3f}"
              f"{v['invalid_actions_per_ep']:>12.3f}")
    print("\nlearning curve (mean return per 2k episodes)")
    print(f"{'episodes':>9}{'masked':>10}{'unmasked':>10}")
    for (e, a), (_, b) in list(zip(curve_mask, curve_nomask))[::3]:
        print(f"{e:>9}{a:>10.3f}{b:>10.3f}")

    path = C.MODEL_DIR / "q_policy.json"
    pol.save(path)
    C.LOG_DIR.mkdir(parents=True, exist_ok=True)
    (C.LOG_DIR / "decision_training.json").write_text(json.dumps(
        {"episodes": args.episodes, "benchmark": bench,
         "curve_masked": curve_mask, "curve_unmasked": curve_nomask}, indent=2))
    print(f"\nsaved policy -> {path}")


if __name__ == "__main__":
    main()
