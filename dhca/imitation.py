"""Imitation learning for the precise insertion phase (Stage 5).

Demonstrations: ForceSearchExpert with DART action noise (the executed action is
perturbed, the label is the expert's clean action) so the student also sees
recovery states. Only successful demos are kept.

Student: behaviour cloning, MLP on a short observation history, predicting an
action chunk (K future actions, ACT-style) executed with temporal ensembling.
Runs on CPU (tiny network); the same code trains on CUDA if asked.
"""
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from .insertion import ACT_MAX, OBS_DIM, ForceSearchExpert, InsertionEnv, run_episode

HIST = 3
CHUNK = 4


def collect_demos(env: InsertionEnv, seeds, noise=0.25, log=print):
    episodes, kept = [], 0
    expert = ForceSearchExpert()
    for s in seeds:
        rec = []
        r = run_episode(env, expert, s, noise=noise, record=rec)
        if r.success:
            episodes.append((np.stack([o for o, _ in rec]), np.stack([a for _, a in rec])))
            kept += 1
    log(f"demos: kept {kept}/{len(seeds)} successful episodes, "
        f"{sum(len(e[0]) for e in episodes)} steps")
    return episodes


def make_dataset(episodes):
    X, Y = [], []
    for obs, act in episodes:
        T = len(obs)
        for t in range(T):
            h = [obs[max(0, t - k)] for k in range(HIST - 1, -1, -1)]
            c = [act[min(T - 1, t + k)] for k in range(CHUNK)]
            X.append(np.concatenate(h))
            Y.append(np.concatenate(c) / np.tile(ACT_MAX, CHUNK))
    return np.asarray(X, np.float32), np.asarray(Y, np.float32)


class BCNet(nn.Module):
    def __init__(self, din=OBS_DIM * HIST, dout=4 * CHUNK, width=256):
        super().__init__()
        self.register_buffer("mu", torch.zeros(din))
        self.register_buffer("sd", torch.ones(din))
        self.net = nn.Sequential(nn.Linear(din, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, width), nn.ReLU(), nn.Linear(width, dout))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd)


def train_bc(X, Y, epochs=60, lr=1e-3, batch=256, device="cpu", log=print, seed=0):
    torch.manual_seed(seed)
    net = BCNet().to(device)
    net.mu.copy_(torch.tensor(X.mean(0)))
    net.sd.copy_(torch.tensor(X.std(0) + 1e-3))
    Xt, Yt = torch.tensor(X, device=device), torch.tensor(Y, device=device)
    n = len(Xt)
    idx = torch.randperm(n)
    nval = n // 10
    val, tr = idx[:nval], idx[nval:]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        net.train()
        perm = tr[torch.randperm(len(tr))]
        tot = 0.0
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            loss = nn.functional.smooth_l1_loss(net(Xt[b]), Yt[b], beta=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        sched.step()
        if ep % 10 == 9 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                vl = nn.functional.smooth_l1_loss(net(Xt[val]), Yt[val], beta=0.1).item()
            log(f"  epoch {ep + 1:3d}: train {tot / len(tr):.4f}  val {vl:.4f}")
    return net.cpu().eval()


class StudentPolicy:
    """BC student with action chunking + temporal ensembling (exp weights, newest least)."""
    name = "il_student"

    def __init__(self, net: BCNet, ens_k=0.0):     # uniform averaging gave the smoothest contact
        self.net, self.ens_k = net, ens_k

    @classmethod
    def load(cls, path):
        net = BCNet()
        net.load_state_dict(torch.load(path, map_location="cpu"))
        return cls(net.eval())

    def reset(self):
        self.hist = deque(maxlen=HIST)
        self.chunks = deque(maxlen=CHUNK)

    def act(self, o):
        if not self.hist:
            for _ in range(HIST):
                self.hist.append(o)
        else:
            self.hist.append(o)
        x = torch.tensor(np.concatenate(self.hist)[None], dtype=torch.float32)
        with torch.no_grad():
            c = self.net(x)[0].numpy().reshape(CHUNK, 4) * ACT_MAX
        self.chunks.append(c)
        preds, w = [], []
        n = len(self.chunks)
        for age, ch in enumerate(self.chunks):          # age 0 = oldest
            k = n - 1 - age                             # this chunk's index for the current step
            preds.append(ch[k])
            w.append(np.exp(-self.ens_k * age))        # ACT: oldest prediction weighted most
        w = np.asarray(w) / np.sum(w)
        return np.clip((np.asarray(preds) * w[:, None]).sum(0), -ACT_MAX, ACT_MAX)
