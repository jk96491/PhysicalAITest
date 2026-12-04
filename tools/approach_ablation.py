"""Hybrid-architecture ablation, layer 2 (approach): rule-based MP vs a learned (BC) approach.

Task: RB-Y1 right arm, docked at station A in the work posture, starts in the tucked
carry pose and must bring the wrist camera to the observation pose above a part
(the real Stage 2 approach). Evaluation is kinematic with the same safety checks the
MP is held to: arm collisions (MuJoCo contacts), TCP over the table below the minimum
transit height, joint limits. Success = camera site within 15 mm / 0.15 rad of the goal
with no violation on the way.

Methods
  mp        MotionPlanner.plan_approach (IK candidates, swept transit, via points)
  bc        MLP, (q, goal, obstacle) -> joint step, trained on MP demonstrations
            of the training distribution (behaviour cloning, DART-style noise)

Conditions
  nominal   goals in the training range, no obstacle
  ood_goal  goals outside the training range (still reachable for the arm)
  obstacle  training goals plus a 18 cm tall fixture between table edge and goal

    python tools/approach_ablation.py collect        # MP demos (cached in logs/)
    python tools/approach_ablation.py train
    python tools/approach_ablation.py eval           # -> logs/approach_ablation.json
    python tools/approach_ablation.py all
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from dhca import config as C  # noqa: E402
from dhca import mobile_config as M  # noqa: E402
from dhca.control import SafetyViolation, arm_collisions  # noqa: E402
from dhca.mobile_pipeline import MobileRig  # noqa: E402
from dhca.rby1 import build_mobile_model, randomize_mobile, set_posture  # noqa: E402
from dhca.skills import top_down_rotation  # noqa: E402

LOG = ROOT / "logs"
SIDE = "right"
STEP = 0.02                      # rad: max joint change per step (demos and policy)
TRAIN_X, TRAIN_Y = (0.48, 0.66), (-0.40, -0.28)
OOD_X, OOD_Y = (0.40, 0.76), (-0.52, -0.16)
OBST_HALF = np.array([0.04, 0.04, 0.09])
POS_TOL, ROT_TOL = 0.015, 0.15


def lower_priority():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------- scene
class Scene:
    def __init__(self):
        self.m, self.ids = build_mobile_model()
        self.d = mujoco.MjData(self.m)
        self.rig = MobileRig(self.m, self.d, self.ids, log=lambda *_: None, agv=False)
        self.st = self.ids.stations["A"]
        self.arm = self.ids.arms[SIDE]
        self.pl = self.rig.planners[SIDE]
        self.pl.transit_dz = (0.0, 0.12, 0.22)       # rule: if blocked, transit higher
        self.q_tuck = M.ARM_TUCK[SIDE].copy()
        self._make_obstacle()

    def _make_obstacle(self):
        """Re-use the (disabled) AGV mocap body as a fixture: one box geom, others off."""
        m = self.m
        self.obst_mocap = self.ids.agv_mocap
        body = int(np.flatnonzero(m.body_mocapid == self.obst_mocap)[0])
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body]
        box = next(g for g in geoms if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX)
        for g in geoms:
            if g != box:
                m.geom_contype[g] = m.geom_conaffinity[g] = 0
                m.geom_rgba[g, 3] = 0.0
        m.geom_size[box] = OBST_HALF
        m.geom_rbound[box] = float(np.linalg.norm(OBST_HALF))
        m.geom_pos[box] = 0.0
        m.geom_contype[box] = m.geom_conaffinity[box] = 1
        self.obst_geom = box

    def local_to_world(self, p):
        x, y, yaw = self.st.dock
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([x + c * p[0] - s * p[1], y + s * p[0] + c * p[1], p[2]])

    def reset(self, obstacle_local=None):
        m, d, ids = self.m, self.d, self.ids
        randomize_mobile(m, d, ids, np.random.default_rng(0))
        a = ids.base_qadr
        x, y, yaw = self.st.dock
        d.qpos[a:a + 3] = [x, y, 0.0]
        d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        set_posture(m, d, ids, torso=M.TORSO_WORK, head=M.HEAD_WORK,
                    arms={"right": M.ARM_TUCK["right"], "left": M.ARM_TUCK["left"]})
        for k in range(len(ids.part_qadr)):          # parts out of the way
            qa = ids.part_qadr[k]
            d.qpos[qa:qa + 3] = [0.0, 0.0, -3.0 - k]
        if obstacle_local is None:
            pos = np.array([0.0, 0.0, -6.0])
        else:
            pos = self.local_to_world([obstacle_local[0], obstacle_local[1],
                                       self.st.top_z + OBST_HALF[2]])
        d.mocap_pos[self.obst_mocap] = pos
        d.mocap_quat[self.obst_mocap] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(m, d)
        for pl in self.rig.planners.values():                  # collision data of the planners
            pl.ik.d.mocap_pos[:] = d.mocap_pos
            pl.ik.d.mocap_quat[:] = d.mocap_quat
            pl.set_surface(self.st.top_z)
        for r in self.rig.robots.values():
            r.reset_command()

    # --------------------------------------------------------------- checks
    def site_pose(self, q):
        return self.pl.fk(self.arm.cam_site, q)

    def violation(self, q):
        """Same constraints the MP enforces, evaluated on one configuration."""
        g = self.pl.guard
        if np.any(q <= g.lo) or np.any(q >= g.hi):
            return "joint limit"
        p, _ = self.pl.fk(self.arm.tcp_site, q)
        if p[2] < self.pl.min_transit_z and self.pl.sweep_region(p):
            return "TCP low over the table"
        if arm_collisions(self.m, self.pl.ik.d, self.arm):
            return "collision"
        return None

    def goal_error(self, q, goal):
        p, _ = self.site_pose(q)                      # camera site position
        _, R = self.pl.fk(self.arm.tcp_site, q)       # top_down_rotation() is the TCP frame
        pe = np.linalg.norm(p - goal["pos"])
        best = np.inf
        for yaw in (goal["yaw"], goal["yaw"] + np.pi):
            Rg = top_down_rotation(yaw)
            c = np.clip((np.trace(Rg.T @ R) - 1) / 2, -1, 1)
            best = min(best, float(np.arccos(c)))
        return pe, best


def sample_goal(rng, cond):
    while True:
        if cond == "ood_goal":
            x, y = rng.uniform(*OOD_X), rng.uniform(*OOD_Y)
            if TRAIN_X[0] - 0.02 <= x <= TRAIN_X[1] + 0.02 and TRAIN_Y[0] - 0.02 <= y <= TRAIN_Y[1] + 0.02:
                continue
        else:
            x, y = rng.uniform(*TRAIN_X), rng.uniform(*TRAIN_Y)
        break
    yaw = rng.uniform(-np.pi, np.pi)
    obst = None
    if cond == "obstacle":
        obst = np.array([x - rng.uniform(0.10, 0.14), y + rng.uniform(-0.03, 0.03)])
    return dict(local=np.array([x, y]), yaw=yaw, obstacle=obst)


def goal_world(sc: Scene, g):
    z = sc.st.top_z + C.OBJ_HALF[2] + M.OBSERVE_DZ
    p = sc.local_to_world([g["local"][0], g["local"][1], z])
    yaw_w = wrap(g["yaw"] + sc.st.dock[2])
    return dict(pos=p, xy=p[:2], z=z, yaw=yaw_w)


def features(q, g, sc: Scene):
    """Policy input: joints, goal in the base frame, obstacle (or zeros + flag)."""
    loc = g["local"]
    ob = np.zeros(3) if g["obstacle"] is None else np.array([*g["obstacle"], 1.0])
    yaw = g["yaw"]
    return np.concatenate([q, loc, [np.cos(yaw), np.sin(yaw), np.cos(2 * yaw), np.sin(2 * yaw)], ob])


# ----------------------------------------------------------------------------- MP
def densify(q0, plan):
    out, q = [np.array(q0, float)], np.array(q0, float)
    for seg in plan:
        targets = [seg[1]] if seg[0] == "joints" else list(seg[1])
        for qt in targets:
            qt = np.asarray(qt, float)
            n = max(1, int(np.ceil(np.max(np.abs(qt - q)) / STEP)))
            for k in range(1, n + 1):
                out.append(q + (qt - q) * k / n)
            q = qt
    return out


def run_mp(sc: Scene, g):
    gw = goal_world(sc, g)
    q0 = sc.rig.robots[SIDE].q_cmd.copy()
    t0 = time.time()
    try:
        plan, _ = sc.pl.plan_approach(sc.arm.cam_site, gw["xy"], sc.pl.grasp_yaw_candidates(gw["yaw"]),
                                      gw["z"])
    except SafetyViolation as e:
        return dict(ok=False, refused=True, reason=str(e)[:80], traj=None, t=time.time() - t0)
    traj = densify(q0, plan)
    return dict(ok=True, refused=False, traj=traj, t=time.time() - t0)


def check_traj(sc: Scene, traj, gw):
    for q in traj:
        v = sc.violation(q)
        if v:
            return v
    pe, re = sc.goal_error(traj[-1], gw)
    return None if (pe < POS_TOL and re < ROT_TOL) else f"missed goal ({pe * 1e3:.0f} mm, {re:.2f} rad)"


# ----------------------------------------------------------------------------- BC
def collect(n, cond, seed, sc: Scene):
    rng = np.random.default_rng(seed)
    X, Y, kept, tried = [], [], 0, 0
    t0 = time.time()
    while kept < n:
        tried += 1
        g = sample_goal(rng, cond)
        sc.reset(g["obstacle"])
        r = run_mp(sc, g)
        if not r["ok"] or check_traj(sc, r["traj"], goal_world(sc, g)) is not None:
            continue
        traj = r["traj"]
        for k in range(len(traj)):
            nxt = traj[min(k + 1, len(traj) - 1)]
            X.append(features(traj[k], g, sc))
            Y.append((nxt - traj[k]) / STEP)
            # DART-style: a perturbed copy of the state, labelled towards the demo
            for _ in range(2):
                qn = traj[k] + rng.normal(0, 0.03, 7)
                tgt = traj[min(k + 3, len(traj) - 1)]
                d = tgt - qn
                d = d / max(1.0, np.max(np.abs(d)) / STEP)
                X.append(features(qn, g, sc))
                Y.append(d / STEP)
        kept += 1
        if kept % 100 == 0:
            print(f"  {cond}: {kept}/{n} demos ({tried} tried, {time.time() - t0:.0f}s)", flush=True)
    return np.asarray(X, np.float32), np.asarray(Y, np.float32), tried


def train(X, Y, epochs=60, seed=0):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    net = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                        nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 7))
    Xt, Yt = torch.tensor((X - mu) / sd), torch.tensor(Y)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    n = len(Xt)
    idx = np.random.default_rng(seed).permutation(n)
    va, tr = idx[: n // 10], idx[n // 10:]
    for ep in range(epochs):
        perm = np.random.default_rng(ep).permutation(tr)
        for b in range(0, len(perm), 512):
            j = perm[b:b + 512]
            loss = ((net(Xt[j]) - Yt[j]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (ep + 1) % 20 == 0:
            with torch.no_grad():
                vl = ((net(Xt[va]) - Yt[va]) ** 2).mean().item()
            print(f"  epoch {ep + 1}: train {loss.item():.4f} val {vl:.4f}", flush=True)
    return dict(net=net, mu=mu, sd=sd)


def run_bc(sc: Scene, g, pol, max_steps=400):
    import torch
    gw = goal_world(sc, g)
    q = sc.rig.robots[SIDE].q_cmd.copy()
    traj = [q.copy()]
    for _ in range(max_steps):
        x = (features(q, g, sc) - pol["mu"]) / pol["sd"]
        with torch.no_grad():
            dq = pol["net"](torch.tensor(x, dtype=torch.float32)[None])[0].numpy() * STEP
        dq = np.clip(dq, -STEP, STEP)
        q = q + dq
        traj.append(q.copy())
        pe, re = sc.goal_error(q, gw)
        if pe < POS_TOL * 0.5 and re < ROT_TOL * 0.5:
            break
        if np.max(np.abs(dq)) < 1e-4:
            break
    return traj


# ----------------------------------------------------------------------------- eval
def evaluate(sc: Scene, pols, n, seed=1000):
    res = {}
    for cond in ("nominal", "ood_goal", "obstacle"):
        rng = np.random.default_rng(seed + hash(cond) % 1000)
        goals = [sample_goal(rng, cond) for _ in range(n)]
        for name in ["mp"] + list(pols):
            rows = []
            for g in goals:
                sc.reset(g["obstacle"])
                gw = goal_world(sc, g)
                if name == "mp":
                    r = run_mp(sc, g)
                    if not r["ok"]:
                        rows.append(dict(outcome="refused", reason=r["reason"]))
                        continue
                    traj = r["traj"]
                else:
                    traj = run_bc(sc, g, pols[name])
                bad = check_traj(sc, traj, gw)
                if bad is None:
                    rows.append(dict(outcome="success", steps=len(traj)))
                elif bad.startswith("missed"):
                    rows.append(dict(outcome="missed", reason=bad))
                else:
                    rows.append(dict(outcome="unsafe", reason=bad))
            cnt = {k: sum(r["outcome"] == k for r in rows) for k in ("success", "unsafe", "missed", "refused")}
            res[(cond, name)] = dict(n=n, **cnt,
                                     reasons=sorted({r.get("reason", "")[:40] for r in rows if r["outcome"] != "success"}))
            print(f"  {cond:9} {name:10} success {cnt['success']:4}/{n}  unsafe {cnt['unsafe']:4}  "
                  f"missed {cnt['missed']:4}  refused {cnt['refused']:4}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "train", "eval", "all"])
    ap.add_argument("--demos", type=int, default=800)
    ap.add_argument("--demos-obst", type=int, default=400)
    ap.add_argument("--eval-n", type=int, default=200)
    args = ap.parse_args()
    lower_priority()
    sc = Scene()
    data_path = LOG / "approach_demos.npz"
    if args.cmd in ("collect", "all"):
        t0 = time.time()
        Xn, Yn, tn = collect(args.demos, "nominal", 0, sc)
        Xo, Yo, to = collect(args.demos_obst, "obstacle", 1, sc)
        np.savez_compressed(data_path, Xn=Xn, Yn=Yn, Xo=Xo, Yo=Yo, tried=[tn, to])
        print(f"demos saved -> {data_path} ({time.time() - t0:.0f}s; MP success while collecting "
              f"{args.demos}/{tn} nominal, {args.demos_obst}/{to} with obstacle)")
    if args.cmd in ("train", "eval", "all"):
        import torch
        z = np.load(data_path)
        model_path = LOG / "approach_bc.pt"
        if args.cmd == "eval" and model_path.exists():
            pols = torch.load(model_path, weights_only=False)
        else:
            print("train bc (nominal demos only)")
            p1 = train(z["Xn"], z["Yn"])
            print("train bc+obs (nominal + obstacle demos)")
            p2 = train(np.concatenate([z["Xn"], z["Xo"]]), np.concatenate([z["Yn"], z["Yo"]]))
            pols = {"bc": p1, "bc+obs": p2}
            torch.save(pols, model_path)
        if args.cmd in ("eval", "all"):
            res = evaluate(sc, pols, args.eval_n)
            out = {f"{c}|{n}": v for (c, n), v in res.items()}
            (LOG / "approach_ablation.json").write_text(json.dumps(out, indent=2))
            print(f"-> {LOG / 'approach_ablation.json'}")


if __name__ == "__main__":
    main()
