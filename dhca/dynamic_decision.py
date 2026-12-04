"""Stage 1 (v3 task) - decisions under dynamic arrivals (conveyor infeed).

Why: in the static v2 task (4 parts on the tables at t=0) Greedy already matches an
exhaustive model-based planner, so no decision layer can show an advantage there.
Here parts keep arriving during the shift, so the decision layer has to trade off
  * deliver one part now vs. wait for a second arrival and batch (two arms),
  * where to wait (station A: frequent, mostly low value; B: rare, mostly high),
  * when to stop,
under stochastic arrivals that a myopic planner cannot see.

Slots: 2 per infeed station, each reachable by one arm (slot side fixed). An empty
slot (never filled, delivered, lost) is refilled with probability 1 - exp(-rate dt)
during every action of duration dt. Hidden / empty slots: visible = False, value 0.

Actions: PICK_i (i < n), DELIVER (n), FINISH (n+1), WAIT (n+2, stay WAIT_T s).
The time model (travel, pick, place, margin) is the calibrated v2 one.
"""
import json

import numpy as np

from . import mobile_config as M
from .mobile_decision import (AGV_DELAY_MAX, DELIVERED, HELD, LOST, ON_TABLE, P_PICK, MobileTaskState,
                              PartState, canon, time_to_deliver, time_to_finish_pick)

SLOTS = [("A", "right"), ("A", "left"), ("B", "right"), ("B", "left")]
RATE = {"A": 1 / 45.0, "B": 1 / 110.0}                 # arrivals per second per empty slot
VALUE_P = {"A": (0.6, 0.3, 0.1), "B": (0.1, 0.3, 0.6)}  # P(value = 1, 2, 3)
INIT_FILL = 0.5
SHIFT = 360.0
WAIT_T = 10.0


def n_actions(n):
    return n + 3


def action_name(a, n):
    if a < n:
        return f"PICK_{a}"
    return ("DELIVER", "FINISH", "WAIT")[a - n]


def empty(p: PartState):
    return (not p.visible) or p.status in (DELIVERED, LOST)


def mask(s: MobileTaskState, T, temporal=True):
    m = np.zeros(n_actions(s.n), dtype=bool)
    for i, p in enumerate(s.parts):
        ok = p.visible and p.status == ON_TABLE and s.holding[p.side] < 0
        if ok and temporal:
            ok = time_to_finish_pick(s, i, T) <= s.time_left - M.TIME_MARGIN
        m[i] = ok
    m[s.n] = s.n_held() > 0 and (not temporal or time_to_deliver(s, T) <= s.time_left - M.TIME_MARGIN)
    m[s.n + 1] = True
    m[s.n + 2] = s.time_left > WAIT_T
    return m


class DynamicTaskEnv:
    def __init__(self, T, seed=0, temporal=True, rate=None, value_p=None, shift=SHIFT, p_pick=None):
        self.T, self.temporal = T, temporal
        # true pick success per station (the planner / mask only know the nominal P_PICK)
        self.p_pick = p_pick or {"A": P_PICK, "B": P_PICK}
        self.rng = np.random.default_rng(seed)
        self.rate, self.value_p, self.shift = rate or RATE, value_p or VALUE_P, shift

    def _new_value(self, st):
        return int(self.rng.choice([1, 2, 3], p=self.value_p[st]))

    def reset(self):
        parts = []
        for st, side in SLOTS:
            p = PartState(0, st, side, ON_TABLE, False)
            if self.rng.random() < INIT_FILL:
                p.value, p.visible = self._new_value(st), True
            parts.append(p)
        self.s = MobileTaskState(parts=parts, time_left=self.shift)
        return self.s

    def _arrivals(self, dt):
        for p in self.s.parts:
            if empty(p) and self.rng.random() < 1 - np.exp(-self.rate[p.station] * dt):
                p.value, p.status, p.visible = self._new_value(p.station), ON_TABLE, True

    def _travel(self, a, b):
        t = self.T["travel"][(a, b)]
        if a != b and ("P" in (a, b) or "H" in (a, b)):
            t += self.rng.uniform(0, AGV_DELAY_MAX)
        return t

    def step(self, a):
        s, T = self.s, self.T
        m = mask(s, T, self.temporal)
        r, done, dt = -0.05, False, 0.0
        if not m[a]:
            r -= 1.0
            dt = 5.0
        elif a < s.n:
            p = s.parts[a]
            dt = self._travel(s.loc, p.station) + max(3.0, self.rng.normal(T["pick"], 2.0))
            s.loc = p.station
            if self.rng.random() < self.p_pick[p.station]:
                p.status = HELD
                s.holding[p.side] = a
        elif a == s.n:
            dt = self._travel(s.loc, "P") + T["place"] * s.n_held()
            s.loc = "P"
            if s.time_left - dt >= 0:
                for side in ("right", "left"):
                    i = s.holding[side]
                    if i >= 0:
                        r += s.parts[i].value
                        # the slot is empty again (same state key as a never-filled slot)
                        s.parts[i].status, s.parts[i].visible, s.parts[i].value = ON_TABLE, False, 0
                        s.holding[side] = -1
        elif a == s.n + 1:
            done = True
        else:
            dt = WAIT_T
            r += 0.05                       # waiting is not penalised like a wasted move
        s.time_left -= dt
        if dt > 0:
            self._arrivals(dt)
        if s.time_left <= 0:
            done = True
        if done:
            r -= 0.5 * s.n_held()
        return s, r, done, {"valid": bool(m[a])}


# ----------------------------------------------------------------------------- policies
def key_of(s):
    k, perm = canon(s)
    return k, perm


def to_c(a, perm, n):
    return perm.index(a) if a < n else a


def from_c(k, perm, n):
    return perm[k] if k < n else k


class QPolicyD:
    def __init__(self, q=None, n=4):
        self.q, self.n = q or {}, n

    def values(self, key):
        v = self.q.get(key)
        if v is None:
            v = np.zeros(n_actions(self.n))
            self.q[key] = v
        return v

    def act(self, s, m, eps=0.0, rng=None):
        if rng is not None and rng.random() < eps:
            return int(rng.choice(np.flatnonzero(m)))
        key, perm = key_of(s)
        cm = np.array([m[from_c(k, perm, s.n)] for k in range(len(m))])
        q = self.values(key).copy()
        q[~cm] = -np.inf
        return from_c(int(np.argmax(q)), perm, s.n)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"n": self.n, "q": {k: v.tolist() for k, v in self.q.items()}}))

    @classmethod
    def load(cls, path):
        d = json.loads(path.read_text())
        return cls({k: np.array(v) for k, v in d["q"].items()}, d["n"])


class GreedyWait:
    """Highest visible value first; deliver when nothing else fits; otherwise wait."""

    def act(self, s, m, **_):
        picks = [i for i in range(s.n) if m[i]]
        if picks:
            return max(picks, key=lambda i: (s.parts[i].value, s.parts[i].station == s.loc))
        if m[s.n]:
            return s.n
        return s.n + 2 if m[s.n + 2] else s.n + 1


class NearestWait:
    def act(self, s, m, **_):
        here = [i for i in range(s.n) if m[i] and s.parts[i].station == s.loc]
        if here:
            return max(here, key=lambda i: s.parts[i].value)
        if m[s.n]:
            return s.n
        picks = [i for i in range(s.n) if m[i]]
        if picks:
            return max(picks, key=lambda i: s.parts[i].value)
        return s.n + 2 if m[s.n + 2] else s.n + 1


class PlannerWait:
    """MPC over the visible parts (expected times, P_PICK, mean AGV delay), re-planned at
    every decision; waits when it has nothing to do. It does not model arrivals."""

    def __init__(self, T):
        from .mobile_decision import PlannerPolicy
        self.inner = PlannerPolicy(T)

    def act(self, s, m, **_):
        m2 = m.copy()
        m2[s.n + 2] = False
        if not m2[: s.n + 1].any():
            return s.n + 2 if m[s.n + 2] else s.n + 1
        a = self.inner.act(s, m2[: s.n + 2])
        if a == s.n + 1 and m[s.n + 2]:     # planner sees nothing worth doing now: wait
            return s.n + 2
        return a


def train_q(T, episodes=1_000_000, seed=0, alpha=0.1, gamma=0.995, temporal=True, log_every=50000,
            log=print, **env_kw):
    env = DynamicTaskEnv(T, seed, temporal, **env_kw)
    pol = QPolicyD(n=len(SLOTS))
    rng = np.random.default_rng(seed + 1)
    curve, window = [], []
    for ep in range(episodes):
        eps = 0.05 + 0.95 * max(0.0, 1 - ep / (0.6 * episodes))
        s = env.reset()
        done, ret = False, 0.0
        while not done:
            m = mask(s, T, temporal) if temporal else np.ones(n_actions(s.n), bool)
            key, perm = key_of(s)
            a = pol.act(s, m, eps, rng)
            ca = to_c(a, perm, s.n)
            s, r, done, _ = env.step(a)
            ret += r
            q = pol.values(key)
            if done:
                target = r
            else:
                nkey, nperm = key_of(s)
                nq = pol.values(nkey).copy()
                if temporal:
                    nm = mask(s, T)
                    nq[~np.array([nm[from_c(k, nperm, s.n)] for k in range(len(nm))])] = -np.inf
                target = r + gamma * np.max(nq)
            q[ca] += alpha * (target - q[ca])
        window.append(ret)
        if (ep + 1) % log_every == 0:
            curve.append((ep + 1, float(np.mean(window))))
            log(f"  episode {ep + 1}: mean return {curve[-1][1]:.2f}, states {len(pol.q)}")
            window = []
    return pol, curve


def evaluate(policy, T, episodes=5000, seed=123, temporal=True, **env_kw):
    env = DynamicTaskEnv(T, seed, temporal, **env_kw)
    rets, vals, invalid, trips, waits = [], [], 0, 0, 0
    for _ in range(episodes):
        s = env.reset()
        done, ret, val = False, 0.0, 0
        while not done:
            m = mask(s, T, temporal) if temporal else np.ones(n_actions(s.n), bool)
            a = policy.act(s, m)
            trips += a == s.n
            waits += a == s.n + 2
            s, r, done, info = env.step(a)
            invalid += not info["valid"]
            ret += r
            val += max(0.0, r + 0.05) if a == s.n and info["valid"] else 0
        rets.append(ret)
        vals.append(val)
    return {"mean_return": float(np.mean(rets)), "mean_delivered_value": float(np.mean(vals)),
            "ci95_value": float(1.96 * np.std(vals) / np.sqrt(episodes)),
            "invalid_per_ep": invalid / episodes, "trips_per_ep": trips / episodes,
            "waits_per_ep": waits / episodes}
