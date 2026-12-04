"""Stage 1 - Decision AI (RL) with action masking.

The RL agent works on an *abstract task MDP*: it never outputs joint commands,
only which skill to run next (PICK object i / PLACE / FINISH). Low-level
execution is delegated to the deterministic MP stages.

Why RL is needed here: the step budget is smaller than the work available, and
objects differ in value (priority) and in grasp-success probability (reach).
The best order is therefore a trade-off between value and risk, not a fixed
priority list.

Action masking: logically/physically impossible actions (pick while holding,
place with an empty gripper, pick an unreachable or already-placed object) are
removed from the action set *before* the policy chooses.
"""
import json
from dataclasses import dataclass, field

import numpy as np

from . import config as C

ON_TABLE, PLACED = 0, 1


@dataclass
class ObjState:
    value: int          # 1..3 priority
    easy: bool          # inside the easy-reach radius
    status: int = ON_TABLE
    reachable: bool = True


@dataclass
class TaskState:
    objs: list
    holding: int = -1
    steps_left: int = C.STEP_BUDGET
    placed: list = field(default_factory=list)

    @property
    def n(self):
        return len(self.objs)


def n_actions(n_objs):
    return n_objs + 2          # PICK_0..PICK_{n-1}, PLACE, FINISH


def action_name(a, n_objs):
    if a < n_objs:
        return f"PICK_{a}"
    return "PLACE" if a == n_objs else "FINISH"


def encode(s: TaskState) -> str:
    parts = [f"{o.status}{o.value}{int(o.easy)}{int(o.reachable)}" for o in s.objs]
    return "|".join(parts) + f"|h{s.holding}|t{s.steps_left}"


def action_mask(s: TaskState) -> np.ndarray:
    m = np.zeros(n_actions(s.n), dtype=bool)
    if s.holding < 0:
        for i, o in enumerate(s.objs):
            m[i] = o.status == ON_TABLE and o.reachable
    else:
        m[s.n] = True          # PLACE
    m[s.n + 1] = True          # FINISH is always allowed
    return m


def p_success(o: ObjState) -> float:
    return C.P_SUCCESS["easy" if o.easy else "hard"]


class TaskEnv:
    """Fast abstract simulator of the task level (used for training)."""

    def __init__(self, n_objs=C.N_OBJECTS, use_mask=True, seed=0):
        self.n = n_objs
        self.use_mask = use_mask
        self.rng = np.random.default_rng(seed)
        self.s = None

    def reset(self) -> TaskState:
        objs = []
        for _ in range(self.n):
            x = self.rng.uniform(*C.SPAWN_X)
            y = self.rng.uniform(*C.SPAWN_Y)
            objs.append(ObjState(value=int(self.rng.integers(1, 4)),
                                 easy=bool(np.hypot(x, y) < C.REACH_EASY_RADIUS)))
        self.s = TaskState(objs=objs)
        return self.s

    def step(self, a):
        s = self.s
        valid = action_mask(s)[a]
        r = -C.STEP_COST
        done = False
        if not valid:
            r -= 1.0                       # only reachable when masking is disabled
        elif a < s.n:                      # PICK_i
            if self.rng.random() < p_success(s.objs[a]):
                s.holding = a
        elif a == s.n:                     # PLACE
            o = s.objs[s.holding]
            o.status = PLACED
            s.placed.append(s.holding)
            r += o.value
            s.holding = -1
        else:                              # FINISH
            done = True
        s.steps_left -= 1
        if s.steps_left <= 0:
            done = True
        if done and s.holding >= 0:
            r -= 0.5                       # ended the shift with a part in the gripper
        return s, r, done, {"valid": bool(valid)}


# ----------------------------------------------------------------------------- policies
class QPolicy:
    def __init__(self, q=None, n_objs=C.N_OBJECTS):
        self.q = q or {}
        self.n_objs = n_objs

    def values(self, key):
        v = self.q.get(key)
        if v is None:
            v = np.zeros(n_actions(self.n_objs))
            self.q[key] = v
        return v

    def act(self, s: TaskState, mask=None, eps=0.0, rng=None):
        mask = action_mask(s) if mask is None else mask
        if rng is not None and rng.random() < eps:
            return int(rng.choice(np.flatnonzero(mask)))
        q = self.values(encode(s)).copy()
        q[~mask] = -np.inf
        return int(np.argmax(q))

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"n_objs": self.n_objs,
                                    "q": {k: v.tolist() for k, v in self.q.items()}}))

    @classmethod
    def load(cls, path):
        d = json.loads(path.read_text())
        return cls({k: np.array(v) for k, v in d["q"].items()}, d["n_objs"])


class GreedyPolicy:
    """Baseline: fixed priority list (highest value first, ignore risk)."""

    def act(self, s, mask=None, **_):
        mask = action_mask(s) if mask is None else mask
        if mask[s.n]:
            return s.n
        picks = [i for i in range(s.n) if mask[i]]
        if not picks:
            return s.n + 1
        return max(picks, key=lambda i: s.objs[i].value)


class RandomPolicy:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, s, mask=None, **_):
        mask = action_mask(s) if mask is None else mask
        valid = np.flatnonzero(mask[:-1]) if mask[:-1].any() else np.flatnonzero(mask)
        return int(self.rng.choice(valid))


# ----------------------------------------------------------------------------- training
def train_q(episodes=150000, use_mask=True, seed=0, alpha=0.1, gamma=0.98,
            eps_start=1.0, eps_end=0.05, log_every=2000):
    env = TaskEnv(use_mask=use_mask, seed=seed)
    pol = QPolicy()
    rng = np.random.default_rng(seed + 1)
    all_mask = np.ones(n_actions(env.n), dtype=bool)
    curve, window = [], []
    for ep in range(episodes):
        eps = eps_end + (eps_start - eps_end) * max(0.0, 1 - ep / (0.6 * episodes))
        s = env.reset()
        done, ret = False, 0.0
        while not done:
            mask = action_mask(s) if use_mask else all_mask
            key = encode(s)
            a = pol.act(s, mask, eps, rng)
            s, r, done, _ = env.step(a)
            ret += r
            q = pol.values(key)
            if done:
                target = r
            else:
                nq = pol.values(encode(s)).copy()
                if use_mask:
                    nq[~action_mask(s)] = -np.inf
                target = r + gamma * np.max(nq)
            q[a] += alpha * (target - q[a])
        window.append(ret)
        if (ep + 1) % log_every == 0:
            curve.append((ep + 1, float(np.mean(window))))
            window = []
    return pol, curve


def evaluate(policy, episodes=5000, seed=123, use_mask=True):
    env = TaskEnv(use_mask=use_mask, seed=seed)
    all_mask = np.ones(n_actions(env.n), dtype=bool)
    rets, invalid, placed_value = [], 0, []
    for _ in range(episodes):
        s = env.reset()
        done, ret = False, 0.0
        while not done:
            mask = action_mask(s) if use_mask else all_mask
            a = policy.act(s, mask)
            s, r, done, info = env.step(a)
            invalid += not info["valid"]
            ret += r
        rets.append(ret)
        placed_value.append(sum(s.objs[i].value for i in s.placed))
    return {"mean_return": float(np.mean(rets)), "std_return": float(np.std(rets)),
            "mean_placed_value": float(np.mean(placed_value)),
            "invalid_actions_per_ep": invalid / episodes}
