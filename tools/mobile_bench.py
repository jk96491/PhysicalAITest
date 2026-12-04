"""v2 integrated batch evaluation: full physics shifts of the RB-Y1 per policy and seed.

    python tools/mobile_bench.py                          # rl, greedy, nearest x seeds 0-9
    python tools/mobile_bench.py --policies rl --seeds 0-4
    python tools/mobile_bench.py --report

Every finished episode is appended to logs/mobile_bench.jsonl, so the run can be
stopped and restarted at any time (finished (policy, seed) pairs are skipped).
Runs headless at below-normal priority. Besides the KPIs it logs, per decision,
the Stage 1 time model's expected duration next to the measured one, to check the
calibration that the deadline mask relies on.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def lower_priority():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def parse_seeds(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


class Recording:
    """Wraps a Stage 1 policy and stores the time model's estimate for each chosen action."""

    def __init__(self, policy, times):
        self.policy, self.T, self.rows = policy, times, []

    def act(self, s, mask, **kw):
        a = self.policy.act(s, mask, **kw)
        T = self.T
        if a < s.n:
            st = s.parts[a].station
            exp = T["travel"][(s.loc, st)] + T["pick"]
        elif a == s.n:
            exp = T["travel"][(s.loc, "P")] + T["place"] * s.n_held()
        else:
            exp = 0.0
        self.rows.append(dict(loc=s.loc, time_left=round(s.time_left, 1), expected_s=round(exp, 1),
                              n_held=s.n_held()))
        return a


def load_done(path):
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["policy"], r["seed"])] = r
    return done


def report(path):
    import numpy as np
    rows = list(load_done(path).values())
    if not rows:
        print("no results yet")
        return
    print("(pick ok = successful grasps / PICK actions, incl. attempts aborted by the safety guard)")
    print(f"\n{'policy':8} {'n':>3} {'value':>6} {'reward':>7} {'pick ok':>8} {'insert':>7} "
          f"{'viol':>5} {'over':>5} {'shift s':>8} {'dist m':>7} {'wall s':>7}")
    for pol in ("rl", "greedy", "nearest"):
        rs = [r for r in rows if r["policy"] == pol]
        if not rs:
            continue
        picks = [p for r in rs for p in r["picks"]]
        ins = [x for r in rs for x in r["insertions"]]
        over = sum(r["shift_s"] > r["budget_s"] + 1e-6 for r in rs)
        n_pick = sum(a.startswith("PICK") for r in rs for a in r["actions"])
        print(f"{pol:8} {len(rs):3} {np.mean([r['delivered_value'] for r in rs]):6.2f} "
              f"{np.mean([r['reward'] for r in rs]):7.2f} "
              f"{sum(p['grasp_ok'] for p in picks):3}/{n_pick:<4} "
              f"{sum(x['success'] for x in ins):3}/{len(ins):<3} "
              f"{sum(len(r['violations']) for r in rs):5} {over:5} "
              f"{np.mean([r['shift_s'] for r in rs]):8.1f} {np.mean([r['nav']['distance_m'] for r in rs]):7.1f} "
              f"{np.mean([r['wall_time_s'] for r in rs]):7.0f}")
    # time-model calibration
    cal = {}
    for r in rows:
        for (name, actual), d in zip(r["action_times"], r["decisions"]):
            kind = "PICK" if name.startswith("PICK") else name
            if kind == "FINISH":
                continue
            cal.setdefault((kind, d["loc"]), []).append((d["expected_s"], actual))
    print("\nStage 1 time model: expected vs measured (s)")
    print(f"  {'action':8} {'from':4} {'n':>3} {'expected':>9} {'measured':>9} {'ratio':>6} {'p95 meas':>9}")
    for (kind, loc), v in sorted(cal.items()):
        e, a = np.array(v).T
        print(f"  {kind:8} {loc:4} {len(v):3} {e.mean():9.1f} {a.mean():9.1f} {a.sum() / e.sum():6.2f} "
              f"{np.percentile(a, 95):9.1f}")
    viol = [(r["policy"], r["seed"], v) for r in rows for v in r["violations"]]
    if viol:
        print("\nsafety violations:")
        for p, s, v in viol:
            print(f"  [{p}] seed {s}: {v[:120]}")
    fails = [(r["policy"], r["seed"], p["reason"]) for r in rows for p in r["picks"] if not p["grasp_ok"]]
    if fails:
        print("\nfailed picks:")
        for p, s, why in fails:
            print(f"  [{p}] seed {s}: {why}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", default="rl,greedy,nearest")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--insertion", default="student", choices=["student", "expert", "openloop"])
    ap.add_argument("--out", default=str(ROOT / "logs" / "mobile_bench.jsonl"))
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    if args.report:
        report(out)
        return
    lower_priority()

    import mujoco
    from run_mobile import load_policy
    from dhca.mobile_pipeline import MobileDHCAPipeline
    from dhca.rby1 import build_mobile_model

    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out)
    seeds = parse_seeds(args.seeds)
    for pol in args.policies.split(","):
        todo = [s for s in seeds if (pol, s) not in done]
        if not todo:
            continue
        model, ids = build_mobile_model()
        data = mujoco.MjData(model)
        base = load_policy(pol)
        pipe = MobileDHCAPipeline(model, data, ids, base, pol, verbose=False, seed=todo[0],
                                  insertion=args.insertion)
        for seed in todo:
            rec = Recording(base, pipe.times)
            pipe.policy = rec
            t0 = time.time()
            log = pipe.run_episode(seed)
            r = dict(log.__dict__)
            r["decisions"] = rec.rows
            r["budget_s"] = pipe.spec.time_budget_s
            r["shift_s"] = round(sum(t for _, t in log.action_times), 1)
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, default=float) + "\n")
            print(f"[{pol}] seed {seed}: value {log.delivered_value} reward {log.reward:.2f} "
                  f"shift {r['shift_s']}s viol {len(log.violations)} wall {time.time() - t0:.0f}s",
                  flush=True)
    report(out)


if __name__ == "__main__":
    main()
