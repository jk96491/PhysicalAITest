"""Run the DHCA pick-and-place demo in the MuJoCo factory cell.

    python run_demo.py                          # interactive viewer, RL policy
    python run_demo.py --record demo.mp4        # also render a portfolio video
    python run_demo.py --headless --episodes 20 --policy greedy   # batch benchmark
"""
import argparse
import json
import math

import mujoco
import mujoco.viewer
import numpy as np

from dhca import config as C
from dhca.decision import GreedyPolicy, QPolicy, RandomPolicy, train_q
from dhca.pipeline import DHCAPipeline
from dhca.scene import build_model


class VideoRecorder:
    """Off-screen renderer: cell view + wrist-camera inset + stage caption."""

    def __init__(self, model, path, pipeline_ref, width=1280, height=720, fps=30):
        import imageio
        from PIL import Image, ImageDraw, ImageFont
        self.Image, self.ImageDraw = Image, ImageDraw
        try:
            self.font = ImageFont.truetype("arial.ttf", 22)
            self.font_small = ImageFont.truetype("arial.ttf", 16)
        except OSError:
            self.font = self.font_small = ImageFont.load_default()
        self.r = mujoco.Renderer(model, height, width)
        self.inset = mujoco.Renderer(model, 240, 320)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.42, -0.05, 0.05]
        self.cam.distance, self.cam.elevation = 1.3, -33   # stays inside the safety fence
        self.az0 = 150
        self.writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8,
                                         macro_block_size=8)
        self.pipe = pipeline_ref
        self.n = 0

    def __call__(self, data):
        self.cam.azimuth = self.az0 + 8 * math.sin(self.n / 300)   # slow orbit
        self.r.update_scene(data, self.cam)
        img = self.Image.fromarray(self.r.render())
        self.inset.update_scene(data, camera="wrist")
        img.paste(self.Image.fromarray(self.inset.render()), (img.width - 336, 16))
        dr = self.ImageDraw.Draw(img, "RGBA")
        dr.rectangle([img.width - 338, 14, img.width - 14, 258], outline=(255, 255, 255, 200), width=2)
        dr.text((img.width - 330, 262), "wrist RGB-D camera (Stage 3)", font=self.font_small,
                fill=(255, 255, 255, 230))
        dr.rectangle([0, img.height - 52, img.width, img.height], fill=(0, 0, 0, 150))
        dr.text((18, img.height - 42), self.pipe[0].stage if self.pipe else "", font=self.font,
                fill=(255, 255, 255, 255))
        dr.text((18, 14), f"DHCA  |  sim t = {data.time:5.1f} s", font=self.font_small,
                fill=(255, 255, 255, 230))
        self.writer.append_data(np.asarray(img))
        self.n += 1

    def close(self):
        self.writer.close()


def load_policy(name):
    if name == "greedy":
        return GreedyPolicy()
    if name == "random":
        return RandomPolicy()
    path = C.MODEL_DIR / "q_policy.json"
    if not path.exists():
        print("no trained policy found -> training Q-learning policy (about 30 s)...")
        pol, _ = train_q()
        pol.save(path)
        return pol
    return QPolicy.load(path)


def summarize(logs):
    picks = [p for l in logs for p in l["picks"]]
    ok = [p for p in picks if p["grasp_ok"]]
    def stat(key):
        v = np.array([p[key] for p in picks if not math.isnan(p[key])])
        return f"{v.mean():6.1f} / {np.percentile(v, 95):6.1f}" if len(v) else "   n/a"
    print("\n================ DHCA summary ================")
    print(f"episodes                 : {len(logs)}")
    print(f"mean task reward         : {np.mean([l['reward'] for l in logs]):.2f}")
    print(f"mean placed value        : {np.mean([l['placed_value'] for l in logs]):.2f}")
    print(f"grasp success            : {len(ok)}/{len(picks)}")
    print(f"coarse pose err mean/p95 : {stat('coarse_err_mm')} mm   (overhead camera)")
    print(f"fine pose err   mean/p95 : {stat('fine_err_mm')} mm   (eye-in-hand, Stage 3)")
    print(f"safety-guard interventions: {sum(len(l['violations']) for l in logs)}")
    print(f"re-plans                 : {sum(l['replans'] for l in logs)}")
    cyc = [p["duration_s"] for p in ok]
    if cyc:
        print(f"pick cycle time (sim)    : {np.mean(cyc):.1f} s")
    print("==============================================")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["rl", "greedy", "random"], default="rl")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--headless", action="store_true", help="no interactive viewer")
    ap.add_argument("--realtime", action="store_true", help="pace the viewer to real time")
    ap.add_argument("--record", type=str, default=None, help="write an mp4 of the run")
    ap.add_argument("--no-factory", action="store_true", help="bare scene (faster rendering)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    model, ids = build_model(factory=not args.no_factory)
    data = mujoco.MjData(model)
    policy = load_policy(args.policy)

    pipe_ref = []
    rec = VideoRecorder(model, args.record, pipe_ref) if args.record else None

    viewer = None
    if not args.headless:
        viewer = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
        viewer.cam.lookat[:] = [0.42, -0.05, 0.05]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.9, 145, -28

    pipe = DHCAPipeline(model, data, ids, policy, args.policy, viewer=viewer,
                        realtime=args.realtime or (viewer is not None and not args.record),
                        frame_hook=rec, verbose=not args.quiet, seed=args.seed)
    pipe_ref.append(pipe)

    logs = []
    try:
        for ep in range(args.episodes):
            seed = args.seed + ep
            print(f"\n=== episode {ep + 1}/{args.episodes} (seed {seed}, policy {args.policy}) ===")
            log = pipe.run_episode(seed)
            d = log.__dict__
            logs.append(d)
            print(f"  -> actions {log.actions}")
            print(f"  -> placed value {log.placed_value}, reward {log.reward:.2f}, "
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
        out = C.LOG_DIR / f"episodes_{args.policy}.json"
        out.write_text(json.dumps(logs, indent=2, default=float))
        print(f"log -> {out}")


if __name__ == "__main__":
    main()
