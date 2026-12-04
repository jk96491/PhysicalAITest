"""Layer 0 benchmark: TaskSpec accuracy of the VLM planner vs the keyword RulePlanner.

Each case = operator instruction (+ optional maintenance barrier in the scene) with the
expected TaskSpec. Only the planner runs (no driving / manipulation).

    python tools/vlm_bench.py                         # rules + vlm, seeds 0-1
    python tools/vlm_bench.py --planners rules
    python tools/vlm_bench.py --device cpu            # keep the GPU free (slow)
    python tools/vlm_bench.py --report                # just print the summary

Results are appended per case to logs/vlm_bench.jsonl, so the run can be killed and
restarted at any time (finished cases are skipped). The process lowers its own
priority so it does not get in the way of other programs.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

D = {"red": 3, "yellow": 2, "blue": 1}
BLUE1 = {"blue": 3, "red": 2, "yellow": 1}
YEL1 = {"yellow": 3, "red": 2, "blue": 1}

# id, instruction, barrier, expected priority, expected exclude, expected max_parts, tag
CASES = [
    ("none",        "",                                       None, D,     [],         None, "default"),
    ("vis_A",       "",                                       "A",  D,     ["A"],      None, "vision"),
    ("vis_B",       "",                                       "B",  D,     ["B"],      None, "vision"),
    ("ko_blue",     "파란 부품부터 옮겨줘",                    None, BLUE1, [],         None, "priority"),
    ("en_yellow",   "Pick the yellow parts first",            None, YEL1,  [],         None, "priority"),
    ("ko_red",      "빨간 부품부터",                           None, D,     [],         None, "priority"),
    ("ko_usual",    "평소대로 해줘",                           None, D,     [],         None, "default"),
    ("ko_exB",      "B는 점검 중이야",                         None, D,     ["B"],      None, "exclude"),
    ("en_exA",      "Station A is under maintenance, avoid it", None, D,   ["A"],      None, "exclude"),
    ("en_exA_soft", "Do not touch station A today",           None, D,     ["A"],      None, "exclude"),
    ("ko_neg_A",    "A 스테이션 점검 끝났어, 평소대로 해",       None, D,     [],         None, "trap"),
    ("ko_yel_2",    "노란 부품 우선, 2개만",                    None, YEL1,  [],         2,    "count"),
    ("en_three",    "Deliver three parts then stop",          None, D,     [],         3,    "count"),
    ("ko_one",      "한 개만 옮기고 끝내",                      None, D,     [],         1,    "count"),
    ("ko_four",     "부품 4개 옮겨줘",                          None, D,     [],         4,    "count"),
    ("ko_combo",    "B 라인 고장, 파란 거 먼저",                None, BLUE1, ["B"],      None, "combo"),
    ("ko_blue_visA", "파란 부품부터",                          "A",  BLUE1, ["A"],      None, "combo+vision"),
    ("en_combo_visB", "Blue first. Station B is blocked.",    "B",  BLUE1, ["B"],      None, "combo+vision"),
    ("en_exB_visA", "Avoid station B",                        "A",  D,     ["A", "B"], None, "combo+vision"),
    # held out: written after the v1 fixes, not used to tune them
    ("h_ko_yel_exA", "노란 부품 먼저 해줘, A는 막혀 있어",        None, YEL1,  ["A"],      None, "holdout"),
    ("h_en_skipB",  "Skip station B and take blue ones first", None, BLUE1, ["B"],      None, "holdout"),
    ("h_ko_clrB",   "B 점검 완료됐어. 파란 부품부터",             None, BLUE1, [],         None, "holdout"),
    ("h_ko_two",    "두 개만 옮겨",                             None, D,     [],         2,    "holdout"),
    ("h_en_two",    "Move two parts",                         None, D,     [],         2,    "holdout"),
    ("h_en_yel_visB", "yellow first please",                  "B",  YEL1,  ["B"],      None, "holdout"),
    ("h_ko_noA",    "오늘은 A 쓰지 마",                         None, D,     ["A"],      None, "holdout"),
    ("h_en_backB",  "Station B is back online",               None, D,     [],         None, "holdout"),
    ("h_vis_A",     "",                                       "A",  D,     ["A"],      None, "holdout"),
    ("h_vis_B",     "",                                       "B",  D,     ["B"],      None, "holdout"),
]


def lower_priority():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    else:
        import os
        os.nice(10)


def load_done(path):
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["planner"], r["case"], r["seed"])] = r
    return done


def score(spec, case):
    _, _, barrier, pr, ex, mp, _ = case
    ok_p = spec.priority == pr
    ok_e = sorted(spec.exclude) == sorted(ex)
    ok_m = spec.max_parts == mp
    return dict(ok_priority=ok_p, ok_exclude=ok_e, ok_max_parts=ok_m, ok_all=ok_p and ok_e and ok_m)


def report(path):
    rows = list(load_done(path).values())
    if not rows:
        print("no results yet")
        return
    by_tag = {}
    print(f"\n{'planner':8} {'n':>4} {'all':>6} {'prio':>6} {'excl':>6} {'max':>6} {'lat s':>6}")
    for pl in sorted({r["planner"] for r in rows}):
        rs = [r for r in rows if r["planner"] == pl]
        n = len(rs)
        pct = lambda k: f"{100 * sum(r[k] for r in rs) / n:5.0f}%"
        lat = sum(r["latency_s"] for r in rs) / n
        print(f"{pl:8} {n:4} {pct('ok_all'):>6} {pct('ok_priority'):>6} {pct('ok_exclude'):>6} "
              f"{pct('ok_max_parts'):>6} {lat:6.1f}")
        for r in rs:
            by_tag.setdefault((r["tag"], pl), []).append(r["ok_all"])
    print("\nper tag (ok_all):")
    for tag in dict.fromkeys(c[6] for c in CASES):
        cells = []
        for pl in sorted({r["planner"] for r in rows}):
            v = by_tag.get((tag, pl))
            cells.append(f"{pl} {sum(v)}/{len(v)}" if v else f"{pl}   -")
        print(f"  {tag:14} " + "   ".join(cells))
    vis = [r for r in rows if r["planner"] == "vlm" and "seen_barriers" in r]
    if vis:
        tp = sum(1 for r in vis for s in r["seen_barriers"] if s == r["barrier"])
        fp = sum(1 for r in vis for s in r["seen_barriers"] if s != r["barrier"])
        pos = sum(1 for r in vis if r["barrier"])
        print(f"\nvlm vision: barrier detected {tp}/{pos}, false positives {fp} "
              f"(over {2 * len(vis)} station crops)")
    fails = [r for r in rows if not r["ok_all"]]
    if fails:
        print("\nfailures:")
        for r in fails:
            print(f"  [{r['planner']}] {r['case']:14} s{r['seed']}  got prio {r['priority']} "
                  f"excl {r['exclude']} max {r['max_parts']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planners", default="rules,vlm")
    ap.add_argument("--seeds", default="0-1", help="e.g. 0-1 or 0,1,6,7")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: auto by free VRAM)")
    ap.add_argument("--out", default=str(ROOT / "logs" / "vlm_bench.jsonl"))
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    if args.report:
        report(out)
        return
    lower_priority()
    seeds = []
    for part in args.seeds.split(","):
        a, _, b = part.partition("-")
        seeds += list(range(int(a), int(b or a) + 1))

    import mujoco
    import numpy as np
    from dhca.rby1 import (build_mobile_model, place_barrier, randomize_mobile, render_facility,
                           station_crops)
    from dhca.task_spec import RulePlanner

    model, ids = build_mobile_model()
    data = mujoco.MjData(model)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out)

    for pl_name in args.planners.split(","):
        todo = [(c, s) for c in CASES for s in seeds if (pl_name, c[0], s) not in done]
        if not todo:
            continue
        if pl_name == "vlm":
            from dhca.vlm_planner import VLMPlanner
            planner = VLMPlanner(device=args.device, log=lambda *_: None)
            planner.load()
            print(f"vlm on {planner.device}")
        else:
            planner = RulePlanner()
        for k, (case, seed) in enumerate(todo):
            cid, instr, barrier = case[0], case[1], case[2]
            randomize_mobile(model, data, ids, np.random.default_rng(seed))
            if barrier:
                place_barrier(data, ids, barrier)
            mujoco.mj_forward(model, data)
            img = render_facility(model, data, ids=ids)
            t0 = time.time()
            if pl_name == "vlm":
                spec = planner.plan(instr, img, crops=station_crops(model, data, ids))
            else:
                spec = planner.plan(instr, img)
            r = dict(planner=pl_name, case=cid, seed=seed, tag=case[6], instruction=instr,
                     barrier=barrier, latency_s=round(time.time() - t0, 2),
                     priority=spec.priority, exclude=spec.exclude, max_parts=spec.max_parts,
                     source=spec.source, issues=spec.issues, **score(spec, case))
            if pl_name == "vlm":
                r["seen_barriers"] = list(getattr(planner, "seen_barriers", []))
                r["barrier_p"] = dict(getattr(planner, "barrier_p", {}))
                r["device"] = planner.device
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[{pl_name}] {k + 1}/{len(todo)} {cid:14} s{seed} "
                  f"{'OK ' if r['ok_all'] else 'FAIL'} {r['latency_s']:.1f}s", flush=True)
    report(out)


if __name__ == "__main__":
    main()
