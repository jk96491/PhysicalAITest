"""Hybrid-architecture ablation, layer 3 (final fine adjustment): learned vs rule-based
insertion (Stage 5 compliant-wrist env, 1.5 mm total clearance).

The existing BC student imitates the scripted force-search rule, so it can at best tie
with it. Here the student is distilled from a *privileged* teacher instead (an oracle
that knows the true pocket pose; not deployable), with DAgger: the student only sees the
deployable observation (estimate-relative pose, commanded pose, F/T, contact time) over
a longer history and has to learn where the pocket is from contact cues.

Policies at test time (none uses ground truth)
  open_loop       rule: straight down to the estimate
  force_search    rule: hand-designed compliance + spiral search (nominal tuning)
  bc_student      IL: BC of force_search (models/insertion_bc.pt)
  dagger_student  IL: DAgger from the privileged oracle (this script)

Conditions: perception error sigma 1.3 mm (nominal, = training) and 2.5 mm (OOD).

    python tools/fine_ablation.py              # train + eval -> logs/fine_ablation.json
"""
import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from dhca import insertion as I  # noqa: E402

HIST = 10
LOG = ROOT / "logs"


def set_sigma(mm):
    I.EST_XY_SIGMA = mm / 1000.0


class Oracle:
    """Privileged teacher: knows the true pocket pose; aligns above it, then inserts."""
    name = "oracle"

    def __init__(self, env):
        self.env = env

    def reset(self):
        pass

    def act(self, o):
        env = self.env
        a = np.zeros(4)
        relz = o[2] / 1000
        fx, fy, fz, tz = o[7], o[8], o[9], o[10] / 100
        tgt = env.pocket
        part_xy = np.array([o[0], o[1]]) / 1000 + env.est[:2]
        if relz < -0.0006:                                   # in the pocket: comply and push
            a[:2] = 0.0004 * np.array([fx, fy])
            a[2] = -0.0012 if fz < 3.0 else 0.0
            a[3] = 0.1 * tz
            return np.clip(a, -I.ACT_MAX, I.ACT_MAX)
        a[:2] = np.clip(tgt[:2] - env.cmd[:2], -0.001, 0.001)
        a[3] = np.clip(I.wrap_half(tgt[2] - env.cmd[3]) if hasattr(I, "wrap_half") else tgt[2] - env.cmd[3],
                       -I.ACT_MAX[3], I.ACT_MAX[3])
        aligned = np.linalg.norm(tgt[:2] - part_xy) < 0.0004
        if aligned:
            a[2] = -I.ACT_MAX[2] if relz > 0.003 else -0.0012
        else:
            a[2] = np.clip(0.002 - relz, -I.ACT_MAX[2], I.ACT_MAX[2])   # hover ~2 mm above the top
        return np.clip(a, -I.ACT_MAX, I.ACT_MAX)


class Net(nn.Module):
    def __init__(self, din=I.OBS_DIM * HIST, width=256):
        super().__init__()
        self.register_buffer("mu", torch.zeros(din))
        self.register_buffer("sd", torch.ones(din))
        self.net = nn.Sequential(nn.Linear(din, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 4))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd)


class HistPolicy:
    """Student wrapper with an observation history."""
    name = "dagger_student"

    def __init__(self, net):
        self.net = net

    def reset(self):
        self.h = deque(maxlen=HIST)

    def feat(self, o):
        if not self.h:
            for _ in range(HIST):
                self.h.append(o)
        else:
            self.h.append(o)
        return np.concatenate(self.h).astype(np.float32)

    def act(self, o):
        x = torch.tensor(self.feat(o)[None])
        with torch.no_grad():
            return np.clip(self.net(x)[0].numpy() * I.ACT_MAX, -I.ACT_MAX, I.ACT_MAX)


def train(X, Y, epochs=40, seed=0, net=None):
    torch.manual_seed(seed)
    net = net or Net()
    net.mu.copy_(torch.tensor(X.mean(0)))
    net.sd.copy_(torch.tensor(X.std(0) + 1e-3))
    Xt, Yt = torch.tensor(X), torch.tensor(Y)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            loss = nn.functional.smooth_l1_loss(net(Xt[b]), Yt[b], beta=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def dagger(env, iters=6, eps_per_iter=300, log=print):
    oracle = Oracle(env)
    X, Y = [], []
    net = None
    for it in range(iters):
        beta = 1.0 if it == 0 else 0.5 ** it
        student = HistPolicy(net) if net is not None else None
        rng = np.random.default_rng(100 + it)
        ok = 0
        for e in range(eps_per_iter):
            seed = 50_000 + it * 10_000 + e
            o = env.reset(seed)
            sh = HistPolicy(net) if net is not None else HistPolicy(None)
            sh.reset()
            seated = 0
            for t in range(I.MAX_STEPS):
                x = sh.feat(o)
                a_t = oracle.act(o)
                X.append(x)
                Y.append(a_t / I.ACT_MAX)
                if student is None or rng.random() < beta:
                    a = a_t + (rng.normal(0, 0.2, 4) * I.ACT_MAX if it == 0 else 0)
                else:
                    with torch.no_grad():
                        a = np.clip(net(torch.tensor(x[None]))[0].numpy() * I.ACT_MAX, -I.ACT_MAX, I.ACT_MAX)
                o, _ = env.step(a)
                seated = seated + 1 if env.seated_obs(o) else 0
                if seated >= 3:
                    break
            ok += env.ground_truth()[0]
        net = train(np.asarray(X, np.float32), np.asarray(Y, np.float32), seed=it)
        log(f"  DAgger iter {it}: beta {beta:.2f}, rollout success {ok}/{eps_per_iter}, dataset {len(X)}",
            flush=True) if log is print else log(f"iter {it}")
    return net


def evaluate(env, policy, sigma_mm, n=300, seed0=1000):
    set_sigma(sigma_mm)
    rs = [I.run_episode(env, policy, seed0 + k) for k in range(n)]
    ok = [r for r in rs if r.success]
    return dict(success=len(ok) / n,
                time_s=float(np.mean([r.steps * I.DT_CTRL for r in ok])) if ok else None,
                max_force_mean=float(np.mean([r.max_force for r in rs])),
                max_force_p95=float(np.percentile([r.max_force for r in rs], 95)),
                guard_stops=int(sum(r.guard_stops for r in rs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--eps", type=int, default=300)
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    env = I.InsertionEnv()
    set_sigma(1.3)
    t0 = time.time()
    oracle_check = evaluate(env, Oracle(env), 1.3, n=100)
    print(f"oracle (privileged, not deployable): {oracle_check}", flush=True)
    net = dagger(env, args.iters, args.eps)
    torch.save(net.state_dict(), ROOT / "models" / "insertion_dagger.pt")
    print(f"DAgger trained in {time.time() - t0:.0f}s", flush=True)

    from dhca.imitation import StudentPolicy
    pols = {"open_loop": I.OpenLoopPolicy(), "force_search": I.ForceSearchExpert(),
            "bc_student": StudentPolicy.load(ROOT / "models" / "insertion_bc.pt"),
            "dagger_student": HistPolicy(net)}
    res = {}
    for sigma in (1.3, 2.5):
        for name, p in pols.items():
            r = evaluate(env, p, sigma, n=args.n)
            res[f"sigma{sigma}|{name}"] = r
            print(f"  sigma {sigma} mm  {name:15} success {r['success']:.3f}  time {r['time_s'] or 0:.2f}s  "
                  f"force mean {r['max_force_mean']:.1f} N p95 {r['max_force_p95']:.1f} N  "
                  f"guard {r['guard_stops']}", flush=True)
    res["oracle_sigma1.3"] = oracle_check
    (LOG / "fine_ablation.json").write_text(json.dumps(res, indent=2))
    print(f"-> {LOG / 'fine_ablation.json'}")


if __name__ == "__main__":
    main()
