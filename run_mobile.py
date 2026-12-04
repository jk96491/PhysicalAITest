"""DHCA v2: RB-Y1 wheeled humanoid doing material handling in the factory.

    python run_mobile.py                         # interactive viewer, RL policy
    python run_mobile.py --record media/mobile.mp4 --headless
    python run_mobile.py --headless --episodes 5 --policy greedy --quiet
"""
import argparse
import json
import math

import mujoco
import mujoco.viewer
import numpy as np

from dhca import config as C
from dhca import mobile_config as M
from dhca.mobile_decision import GreedyValuePolicy, NearestPolicy, QPolicyM
from dhca.mobile_pipeline import MobileDHCAPipeline
from dhca.rby1 import base_pose, build_mobile_model


class ChaseRecorder:
    """Off-screen video: chase camera on the robot + active wrist camera + head camera."""

    def __init__(self, model, ids, path, pipe_ref, width=1280, height=720, fps=30):
        import imageio
        from PIL import Image, ImageDraw, ImageFont
        self.Image, self.ImageDraw = Image, ImageDraw
        try:
            self.font = ImageFont.truetype("arial.ttf", 22)
            self.small = ImageFont.truetype("arial.ttf", 15)
        except OSError:
            self.font = self.small = ImageFont.load_default()
        self.ids = ids
        self.r = mujoco.Renderer(model, height, width)
        self.inset = mujoco.Renderer(model, 180, 240)
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.elevation = 3.2, -28
        self.look = None
        self.writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=8)
        self.pipe = pipe_ref
        self.n = 0

    def __call__(self, data):
        x, y, yaw = base_pose(data, self.ids)
        target = np.array([x, y, 0.75])
        self.look = target if self.look is None else 0.96 * self.look + 0.04 * target
        self.cam.lookat[:] = self.look
        self.cam.azimuth = 215 + 10 * math.sin(self.n / 400)
        self.r.update_scene(data, self.cam)
        img = self.Image.fromarray(self.r.render())
        pipe = self.pipe[0] if self.pipe else None
        side = pipe.rig.active_arm if pipe else "right"
        for k, (cam, label) in enumerate([(f"wrist_{side[0]}", f"{side} wrist RGB-D (Stage 3 fine)"),
                                          ("head_cam", "head camera (Stage 3 coarse)")]):
            self.inset.update_scene(data, camera=cam)
            x0, y0 = img.width - 256, 16 + k * 215
            img.paste(self.Image.fromarray(self.inset.render()), (x0, y0))
            dr = self.ImageDraw.Draw(img, "RGBA")
            dr.rectangle([x0 - 2, y0 - 2, x0 + 241, y0 + 181], outline=(255, 255, 255, 200), width=2)
            dr.text((x0, y0 + 184), label, font=self.small, fill=(255, 255, 255, 230))
        dr = self.ImageDraw.Draw(img, "RGBA")
        dr.rectangle([0, img.height - 52, img.width, img.height], fill=(0, 0, 0, 150))
        dr.text((18, img.height - 42), pipe.stage if pipe else "", font=self.font, fill=(255, 255, 255, 255))
        if pipe is not None:
            hold = pipe.rig.holding
            dr.text((18, 14), f"DHCA v2 | RB-Y1 | sim t = {data.time:5.1f} s | carrying "
                    f"R:{'part' + str(hold['right']) if hold['right'] >= 0 else '-'} "
                    f"L:{'part' + str(hold['left']) if hold['left'] >= 0 else '-'}",
                    font=self.small, fill=(255, 255, 255, 230))
        self.writer.append_data(np.asarray(img))
        self.n += 1

    def close(self):
        self.writer.close()


def load_policy(name):
    if name == "greedy":
        return GreedyValuePolicy()
    if name == "nearest":
        return NearestPolicy()
    path = C.MODEL_DIR / "q_policy_mobile.json"
    if not path.exists():
        raise SystemExit("no trained mobile policy: run `python train_mobile.py` first")
    return QPolicyM.load(path)


def summarize(logs):
    picks = [p for l in logs for p in l["picks"]]
    ok = [p for p in picks if p["grasp_ok"]]
    def stat(k):
        v = np.array([p[k] for p in picks if not math.isnan(p[k])])
        return f"{v.mean():5.1f} / {np.percentile(v, 95):5.1f}" if len(v) else "  n/a"
    dock = [e for l in logs for e in l["nav"]["dock_err_mm"]]
    print("\n================ DHCA v2 summary ================")
    print(f"episodes                  : {len(logs)}")
    print(f"delivered value / episode : {np.mean([l['delivered_value'] for l in logs]):.2f}")
    print(f"task reward / episode     : {np.mean([l['reward'] for l in logs]):.2f}")
    print(f"grasp success             : {len(ok)}/{len(picks)}")
    print(f"coarse (head) err mean/p95: {stat('coarse_err_mm')} mm")
    print(f"fine (wrist) err mean/p95 : {stat('fine_err_mm')} mm")
    print(f"docking error mean        : {np.mean(dock):.0f} mm" if dock else "docking error: n/a")
    print(f"distance driven / episode : {np.mean([l['nav']['distance_m'] for l in logs]):.1f} m")
    print(f"protective stops (SSM)    : {sum(l['nav']['protective_stops'] for l in logs)}")
    print(f"safety-guard interventions: {sum(len(l['violations']) for l in logs)}")
    ins = [r for l in logs for r in l.get("insertions", [])]
    if ins:
        print(f"kit insertions seated     : {sum(r['success'] for r in ins)}/{len(ins)} "
              f"(fallback {sum(r['fallback'] for r in ins)}, mean {np.mean([r['time_s'] for r in ins]):.1f}s, "
              f"max force {max(r['max_force_N'] for r in ins):.1f} N)")
    print("=================================================")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["rl", "greedy", "nearest"], default="rl")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--record", type=str, default=None)
    ap.add_argument("--no-agv", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--insertion", choices=["student", "expert", "openloop"], default="student",
                    help="Stage 5 kit insertion controller (IL student falls back to the force search)")
    ap.add_argument("--instruction", type=str, default=None,
                    help='operator instruction for the top layer, e.g. "B는 점검 중, 파란 부품부터"')
    ap.add_argument("--planner", choices=["vlm", "rules", "none"], default="vlm",
                    help="top layer: local VLM (needs .venv_ml), keyword rules, or none")
    ap.add_argument("--spec", type=str, default=None,
                    help="reuse a TaskSpec JSON (e.g. logs/last_spec.json) instead of calling the planner")
    ap.add_argument("--barrier", choices=["A", "B"], default=None,
                    help="place a maintenance barrier at a station (visible to the VLM)")
    args = ap.parse_args()

    model, ids = build_mobile_model()
    data = mujoco.MjData(model)
    policy = load_policy(args.policy)
    pipe_ref = []
    rec = ChaseRecorder(model, ids, args.record, pipe_ref) if args.record else None
    viewer = None
    if not args.headless:
        viewer = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
        viewer.cam.lookat[:] = [0.6, 0.0, 0.5]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 7.0, 205, -42
    pipe = MobileDHCAPipeline(model, data, ids, policy, args.policy, viewer=viewer,
                              realtime=viewer is not None and not args.record, frame_hook=rec,
                              verbose=not args.quiet, seed=args.seed, agv=not args.no_agv,
                              insertion=args.insertion)
    pipe_ref.append(pipe)
    planner = None
    if args.instruction is not None or args.barrier:
        if args.planner == "vlm":
            from dhca.vlm_planner import VLMPlanner
            planner = VLMPlanner(log=print)
        elif args.planner == "rules":
            from dhca.task_spec import RulePlanner
            planner = RulePlanner()
    logs = []
    try:
        for ep in range(args.episodes):
            seed = args.seed + ep
            print(f"\n=== episode {ep + 1}/{args.episodes} (seed {seed}, policy {args.policy}, "
                  f"shift {M.TIME_BUDGET:.0f}s) ===")
            spec = None
            if args.spec:
                from dhca.task_spec import TaskSpec
                spec = TaskSpec(**json.loads(open(args.spec, encoding="utf-8").read()))
                planner = None
            log = pipe.run_episode(seed, spec=spec, barrier=args.barrier, planner=planner,
                                   instruction=args.instruction or "")
            C.LOG_DIR.mkdir(parents=True, exist_ok=True)
            (C.LOG_DIR / "last_spec.json").write_text(pipe.spec.to_json(), encoding="utf-8")
            logs.append(log.__dict__)
            print(f"  -> actions {log.actions}")
            print(f"  -> delivered value {log.delivered_value}, reward {log.reward:.2f}, "
                  f"sim {log.sim_time_s}s, wall {log.wall_time_s}s, violations {len(log.violations)}")
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        if rec:
            rec.close()
            print(f"video saved -> {args.record}")
        if viewer is not None:
            viewer.close()
    if logs:
        summarize(logs)
        C.LOG_DIR.mkdir(parents=True, exist_ok=True)
        out = C.LOG_DIR / f"mobile_episodes_{args.policy}.json"
        out.write_text(json.dumps(logs, indent=2, default=float))
        print(f"log -> {out}")


if __name__ == "__main__":
    main()
