"""Stage 1 (v2) - time-aware task decisions for the mobile humanoid.

Actions: PICK_i (drive to the part's station if needed, pick with the arm on its
side), DELIVER (drive to packing, place everything carried), FINISH.

Why RL here: a shift has a fixed time budget, stations are far apart (travel
costs 25-45 s), the robot can carry two parts (one per arm) and parts differ
in value. "Highest value first" makes long empty trips; the learned policy
trades value against travel time and batching.

Action masking has two layers:
  * logical  - part on the table, the arm on its side is free, something to deliver
  * temporal - an action is allowed only if the part can still be *delivered*
               before the shift ends (deadline feasibility from expected times)
"""
import json
from dataclasses import dataclass, field

import numpy as np

from . import mobile_config as M

ON_TABLE, HELD, DELIVERED, LOST = 0, 1, 2, 3
LOCS = ("H", "A", "B", "P")
V_NAV = 0.19          # m/s effective (incl. slow-down near goals)
DOCK_T, UNDOCK_T = 12.0, 10.0   # incl. torso posture changes (calibrated from logs)
AGV_DELAY_MAX = 6.0   # random waiting for the AGV on legs through the lane
P_PICK = 0.92


@dataclass
class PartState:
    value: int
    station: str
    side: str
    status: int = ON_TABLE
    visible: bool = True


@dataclass
class MobileTaskState:
    parts: list
    loc: str = "H"
    holding: dict = field(default_factory=lambda: {"right": -1, "left": -1})
    time_left: float = M.TIME_BUDGET

    @property
    def n(self):
        return len(self.parts)

    @classmethod
    def from_parts(cls, parts, budget=M.TIME_BUDGET):
        return cls(parts=[PartState(p["value"], p["station"], p["side"]) for p in parts],
                   time_left=budget)

    def n_held(self):
        return sum(1 for v in self.holding.values() if v >= 0)


def n_actions_m(n):
    return n + 2


def action_name_m(a, n):
    return f"PICK_{a}" if a < n else ("DELIVER" if a == n else "FINISH")


# ----------------------------------------------------------------------------- times
def expected_times(nav=None, travel=None):
    """Expected durations. Travel legs come from A* path lengths on the real map."""
    if travel is None:
        from .rby1 import dock_to_world  # noqa: F401
        pts = {"H": nav.axle_point(M.HOME)}
        for k in ("A", "B", "P"):
            pts[k] = nav.predock(nav.ids.stations[k])
        travel = {}
        for a in LOCS:
            for b in LOCS:
                if a == b:
                    travel[(a, b)] = 0.0
                    continue
                L = nav.travel_estimate(pts[a], pts[b])
                travel[(a, b)] = M.TRAVEL_SCALE * (L / V_NAV + (UNDOCK_T if a != "H" else 0)
                                                   + (DOCK_T if b != "H" else 0))
    return {"travel": travel, "pick": M.PICK_TIME, "place": M.PLACE_TIME}


def time_to_finish_pick(s: MobileTaskState, i, T):
    st = s.parts[i].station
    return (T["travel"][(s.loc, st)] + T["pick"] + T["travel"][(st, "P")]
            + T["place"] * (s.n_held() + 1))


def time_to_deliver(s: MobileTaskState, T):
    return T["travel"][(s.loc, "P")] + T["place"] * s.n_held()


def action_mask_m(s: MobileTaskState, T, temporal=True):
    m = np.zeros(n_actions_m(s.n), dtype=bool)
    for i, p in enumerate(s.parts):
        ok = p.status == ON_TABLE and p.visible and s.holding[p.side] < 0
        if ok and temporal:
            ok = time_to_finish_pick(s, i, T) <= s.time_left - M.TIME_MARGIN
        m[i] = ok
    m[s.n] = s.n_held() > 0 and (not temporal or time_to_deliver(s, T) <= s.time_left - M.TIME_MARGIN)
    m[s.n + 1] = True
    return m


def canon(s: MobileTaskState):
    """Symmetry-reduced state key.

    Parts at the same station are interchangeable, so they are sorted by
    (status, value, side); `perm[k]` is the original index of canonical slot k.
    Holdings are encoded as the held part's value (who it is does not matter).
    """
    perm = []
    for st in ("A", "B"):
        idx = [i for i, p in enumerate(s.parts) if p.station == st]
        idx.sort(key=lambda i: (s.parts[i].status, -s.parts[i].value, s.parts[i].side))
        perm += idx
    parts = "".join(f"{s.parts[i].status if s.parts[i].visible or s.parts[i].status != ON_TABLE else 3}"
                    f"{s.parts[i].value}{s.parts[i].side[0]}" for i in perm)
    hv = "".join(str(s.parts[s.holding[k]].value if s.holding[k] >= 0 else 0) for k in ("right", "left"))
    tb = int(max(0.0, s.time_left) // M.TIME_BUCKET)
    return f"{s.loc}|{hv}|{parts}|{tb}", perm


def encode_m(s: MobileTaskState) -> str:
    return canon(s)[0]


def _to_canon(a, perm, n):
    return perm.index(a) if a < n else a


def _from_canon(k, perm, n):
    return perm[k] if k < n else k


# ----------------------------------------------------------------------------- env
class MobileTaskEnv:
    def __init__(self, T, seed=0, temporal_mask=True):
        self.T = T
        self.rng = np.random.default_rng(seed)
        self.temporal = temporal_mask
        self.s = None

    def reset(self):
        parts = []
        for st in ("A", "B"):
            for _ in range(M.PARTS_PER_STATION):
                parts.append(PartState(int(self.rng.integers(1, 4)), st,
                                       "right" if self.rng.random() < 0.5 else "left"))
        self.s = MobileTaskState(parts=parts, time_left=M.TIME_BUDGET)
        return self.s

    def _travel(self, a, b):
        t = self.T["travel"][(a, b)]
        if a != b and ("P" in (a, b) or "H" in (a, b)):
            t += self.rng.uniform(0, AGV_DELAY_MAX)
        return t

    def step(self, a):
        s = self.s
        mask = action_mask_m(s, self.T, self.temporal)
        r, done = -0.05, False
        if not mask[a]:
            r -= 1.0
            s.time_left -= 5.0
        elif a < s.n:
            p = s.parts[a]
            dt = self._travel(s.loc, p.station) + max(5.0, self.rng.normal(self.T["pick"], 2.0))
            s.loc = p.station
            if self.rng.random() < P_PICK:
                p.status = HELD
                s.holding[p.side] = a
            s.time_left -= dt
        elif a == s.n:
            dt = self._travel(s.loc, "P") + self.T["place"] * s.n_held()
            s.time_left -= dt
            s.loc = "P"
            if s.time_left >= 0:
                for side in ("right", "left"):
                    i = s.holding[side]
                    if i >= 0:
                        s.parts[i].status = DELIVERED
                        r += s.parts[i].value
                        s.holding[side] = -1
        else:
            done = True
        if s.time_left <= 0:
            done = True
        if done:
            r -= 0.5 * s.n_held()
        return s, r, done, {"valid": bool(mask[a])}


# ----------------------------------------------------------------------------- policies
class QPolicyM:
    def __init__(self, q=None, n=4, T=None):
        self.q, self.n, self.T = q or {}, n, T

    def values(self, key):
        v = self.q.get(key)
        if v is None:
            v = np.zeros(n_actions_m(self.n))
            self.q[key] = v
        return v

    def act(self, s, mask, eps=0.0, rng=None):
        if rng is not None and rng.random() < eps:
            return int(rng.choice(np.flatnonzero(mask)))
        key, perm = canon(s)
        cmask = np.array([mask[_from_canon(k, perm, s.n)] for k in range(len(mask))])
        q = self.values(key).copy()
        q[~cmask] = -np.inf
        return _from_canon(int(np.argmax(q)), perm, s.n)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        T = {"travel": {f"{a}>{b}": v for (a, b), v in self.T["travel"].items()},
             "pick": self.T["pick"], "place": self.T["place"]}
        path.write_text(json.dumps({"n": self.n, "T": T,
                                    "q": {k: v.tolist() for k, v in self.q.items()}}))

    @classmethod
    def load(cls, path):
        d = json.loads(path.read_text())
        T = d["T"]
        T["travel"] = {tuple(k.split(">")): v for k, v in T["travel"].items()}
        return cls({k: np.array(v) for k, v in d["q"].items()}, d["n"], T)


class GreedyValuePolicy:
    """Baseline: always fetch the most valuable reachable part; deliver when it
    cannot pick anything else (ignores travel time)."""

    def act(self, s, mask, **_):
        picks = [i for i in range(s.n) if mask[i]]
        if picks:
            return max(picks, key=lambda i: (s.parts[i].value, s.parts[i].station == s.loc))
        if mask[s.n]:
            return s.n
        return s.n + 1


class NearestPolicy:
    """Baseline: clear the current station first, then deliver."""

    def act(self, s, mask, **_):
        here = [i for i in range(s.n) if mask[i] and s.parts[i].station == s.loc]
        if here:
            return max(here, key=lambda i: s.parts[i].value)
        if mask[s.n]:
            return s.n
        picks = [i for i in range(s.n) if mask[i]]
        if picks:
            return max(picks, key=lambda i: s.parts[i].value)
        return s.n + 1


class PlannerPolicy:
    """Model-based baseline (MPC): exhaustive search over action sequences on the
    expected-time model, re-planned at every decision. Expected value of a sequence:
    each pick succeeds with P_PICK; a part only counts if it is delivered before the
    shift ends (with the same margin the mask uses)."""

    def __init__(self, T, depth=10, mean_agv_delay=AGV_DELAY_MAX / 2):
        # expected times incl. the mean AGV wait on legs through the lane (P / H)
        travel = {k: v + (mean_agv_delay if k[0] != k[1] and ("P" in k or "H" in k) else 0.0)
                  for k, v in T["travel"].items()}
        self.T, self.depth = dict(T, travel=travel), depth

    def act(self, s, mask, **_):
        self.memo = {}
        best, best_a = -np.inf, s.n + 1
        for a in np.flatnonzero(mask):
            v = self._q(s, int(a), self.depth)
            if v > best + 1e-9:
                best, best_a = v, int(a)
        return best_a

    @staticmethod
    def _copy(s):
        return MobileTaskState(parts=[PartState(p.value, p.station, p.side, p.status, p.visible)
                                      for p in s.parts],
                               holding=dict(s.holding), loc=s.loc, time_left=s.time_left)

    def _v(self, s, depth):
        """Optimal expected future value from state s (FINISH = 0)."""
        if depth == 0:
            return 0.0
        key = (encode_m(s).rsplit("|", 1)[0], round(s.time_left), depth)
        if key in self.memo:
            return self.memo[key]
        m = action_mask_m(s, self.T)
        v = 0.0
        for a in np.flatnonzero(m[:-1]):            # FINISH is the 0 baseline
            v = max(v, self._q(s, int(a), depth))
        self.memo[key] = v
        return v

    def _q(self, s, a, depth):
        """Expected delivered value of taking `a` in s, then acting optimally."""
        T = self.T
        if a == s.n + 1:
            return 0.0
        if a < s.n:
            p = s.parts[a]
            dt = T["travel"][(s.loc, p.station)] + T["pick"]
            ok, fail = self._copy(s), self._copy(s)
            for x in (ok, fail):
                x.loc, x.time_left = p.station, s.time_left - dt
            ok.parts[a].status = HELD
            ok.holding[p.side] = a
            # a failed pick leaves the part on the table; only time is lost
            return P_PICK * self._v(ok, depth - 1) + (1 - P_PICK) * self._v(fail, depth - 1)
        x = self._copy(s)
        x.time_left -= T["travel"][(s.loc, "P")] + T["place"] * s.n_held()
        x.loc = "P"
        gain = 0.0
        for side in ("right", "left"):
            i = x.holding[side]
            if i >= 0:
                gain += x.parts[i].value
                x.parts[i].status = DELIVERED
                x.holding[side] = -1
        return gain + self._v(x, depth - 1)


def train_q_m(T, episodes=300000, seed=0, alpha=0.1, gamma=0.99, temporal=True, log_every=10000):
    env = MobileTaskEnv(T, seed, temporal)
    pol = QPolicyM(n=4, T=T)
    rng = np.random.default_rng(seed + 1)
    curve, window = [], []
    for ep in range(episodes):
        eps = 0.05 + 0.95 * max(0.0, 1 - ep / (0.6 * episodes))
        s = env.reset()
        done, ret = False, 0.0
        while not done:
            mask = action_mask_m(s, T, temporal) if temporal else np.ones(n_actions_m(s.n), bool)
            key, perm = canon(s)
            a = pol.act(s, mask, eps, rng)
            ca = _to_canon(a, perm, s.n)
            s, r, done, _ = env.step(a)
            ret += r
            q = pol.values(key)
            if done:
                target = r
            else:
                nkey, nperm = canon(s)
                nq = pol.values(nkey).copy()
                if temporal:
                    nm = action_mask_m(s, T)
                    nq[~np.array([nm[_from_canon(k, nperm, s.n)] for k in range(len(nm))])] = -np.inf
                target = r + gamma * np.max(nq)
            q[ca] += alpha * (target - q[ca])
        window.append(ret)
        if (ep + 1) % log_every == 0:
            curve.append((ep + 1, float(np.mean(window))))
            window = []
    return pol, curve


def evaluate_m(policy, T, episodes=5000, seed=123, temporal=True):
    env = MobileTaskEnv(T, seed, temporal)
    rets, vals, invalid = [], [], 0
    for _ in range(episodes):
        s = env.reset()
        done, ret = False, 0.0
        while not done:
            mask = action_mask_m(s, T, temporal) if temporal else np.ones(n_actions_m(s.n), bool)
            a = policy.act(s, mask)
            s, r, done, info = env.step(a)
            invalid += not info["valid"]
            ret += r
        rets.append(ret)
        vals.append(sum(p.value for p in s.parts if p.status == DELIVERED))
    return {"mean_return": float(np.mean(rets)), "mean_delivered_value": float(np.mean(vals)),
            "invalid_per_ep": invalid / episodes}
