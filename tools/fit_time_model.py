"""Fit the Stage 1 time model to measured physics durations (from tools/mobile_bench.py logs).

    python tools/fit_time_model.py logs/mobile_bench_v4.jsonl

Model (per decision, expected travel legs T from A* on the map):
    PICK    measured = k_travel * T[loc -> station] + pick
    DELIVER measured = k_travel * T[loc -> P]       + place * n_held
Least squares over all decisions; writes logs/time_model_fit.json, which
dhca.mobile_decision.calibrated_times() applies to the map-based legs.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs" / "mobile_bench.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    sys.path.insert(0, str(ROOT))
    from train_mobile import travel_model
    T = travel_model()
    A, y, kinds = [], [], []
    for r in rows:
        acts = r["actions"]
        for k, ((name, dt), dec) in enumerate(zip(r["action_times"], r["decisions"])):
            if name == "FINISH":
                continue
            loc = dec["loc"]
            # where was the part? decisions do not store it, recover from the parts list
            if name.startswith("PICK"):
                st = r["parts"][int(name.split("_")[1])]["station"]
                leg = T["travel"][(loc, st)]
                A.append([leg, 1.0, 0.0])
            else:
                leg = T["travel"][(loc, "P")]
                A.append([leg, 0.0, float(dec["n_held"])])
            y.append(dt)
            kinds.append(name.split("_")[0])
    A, y = np.array(A), np.array(y)
    # drop aborted/instant actions (e.g. a pick refused at the station: < 3 s)
    keep = y > 3.0
    coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
    k_travel, pick, place = coef
    pred = A @ coef
    res = y[keep] - pred[keep]
    print(f"decisions used: {keep.sum()} / {len(y)}")
    print(f"k_travel = {k_travel:.3f}   pick = {pick:.1f} s   place = {place:.1f} s/part")
    print(f"residual std {res.std():.1f} s, p95 |res| {np.percentile(np.abs(res), 95):.1f} s")
    for kind in ("PICK", "DELIVER"):
        m = keep & (np.array(kinds) == kind)
        print(f"  {kind:7} n={m.sum():3}  measured {y[m].mean():5.1f}  fitted {pred[m].mean():5.1f}  "
              f"old model {np.mean([(a[0] + (T['pick'] if a[1] else T['place'] * a[2])) for a in A[m]]):5.1f}")
    out = dict(k_travel=float(k_travel), pick=float(pick), place=float(place),
               residual_std=float(res.std()), source=str(path.name), n=int(keep.sum()))
    (ROOT / "logs" / "time_model_fit.json").write_text(json.dumps(out, indent=2))
    print("-> logs/time_model_fit.json")


if __name__ == "__main__":
    main()
