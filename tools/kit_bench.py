"""Dev bench for Stage 5 on the RB-Y1: replay saved hand-over states of the kit insertion.

    python tools/kit_bench.py collect --seeds 0-5     # run episodes, snapshot every kit insertion
    python tools/kit_bench.py eval --insertion student
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dhca import config as C  # noqa: E402
from dhca.mobile_decision import GreedyValuePolicy  # noqa: E402
from dhca.mobile_pipeline import MobileDHCAPipeline  # noqa: E402
from dhca.rby1 import build_mobile_model  # noqa: E402

SNAP = C.LOG_DIR / "kit_snapshots.pkl"
SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


def make(insertion, verbose=False):
    m, ids = build_mobile_model()
    d = mujoco.MjData(m)
    pipe = MobileDHCAPipeline(m, d, ids, GreedyValuePolicy(), "greedy", verbose=verbose, seed=0,
                              agv=True, insertion=insertion)
    return m, d, ids, pipe


def grab(m, d, pipe, side, i):
    st = np.zeros(mujoco.mj_stateSize(m, SPEC))
    mujoco.mj_getState(m, d, st, SPEC)
    return dict(state=st, qcmd={s: r.q_cmd.copy() for s, r in pipe.rig.robots.items()},
                holding=dict(pipe.rig.holding), side=side, i=i)


def restore(m, d, pipe, snap):
    mujoco.mj_setState(m, d, snap["state"], SPEC)
    mujoco.mj_forward(m, d)
    for s, q in snap["qcmd"].items():
        pipe.rig.robots[s].q_cmd = q.copy()
    for side, i in snap["holding"].items():
        pipe.rig.hold(side, i)            # also re-arms the contact monitor's held-part allowance


def collect(seeds):
    m, d, ids, pipe = make("expert")
    snaps = []
    orig = pipe.kit_insert

    def hook(side, i):
        snaps.append(grab(m, d, pipe, side, i))
        return orig(side, i)
    pipe.kit_insert = hook
    for s in seeds:
        t0 = time.time()
        try:
            pipe.run_episode(s)
        except Exception as e:  # noqa: BLE001
            print(f"seed {s}: episode aborted: {type(e).__name__}: {e}")
        print(f"seed {s}: {len(snaps)} snapshots so far ({time.time() - t0:.0f}s)")
    SNAP.write_bytes(pickle.dumps(snaps))
    print(f"-> {SNAP}")


def trace_steps():
    import dhca.mobile_insertion as MI
    ostep = MI.ArmInsertion.step

    def step(self, a):
        o, g = ostep(self, a)
        if self.t == 1:
            q = self.d.qpos[self.arm.qpos_adr]
            dof = self.arm.dof_adr
            print("   q    ", np.round(q, 2))
            print("   lo/hi", np.round(self.arm.lo, 2), np.round(self.arm.hi, 2))
            print("   damping", self.m.dof_damping[dof], "armature", self.m.dof_armature[dof],
                  "frictionloss", self.m.dof_frictionloss[dof])
            print("   qfrc_applied", np.round(self.d.qfrc_applied[dof], 1))
            print("   qfrc_constraint", np.round(self.d.qfrc_constraint[dof], 1))
            print("   qfrc_actuator", np.round(self.d.qfrc_actuator[dof], 1))
        if self.t % 3 == 1:
            pp, (tcp, _) = self.part_pose(), self.robot.site_pose(self.arm.tcp_site)
            print(f"   t{self.t:3d} a {np.round(np.asarray(a)[:3] * 1e3, 1)} part z {o[2]:6.1f} cmd z {o[6]:6.1f} "
                  f"xy err {np.round((pp[:2] - self.pocket[:2]) * 1e3, 1)} F {np.round(o[7:11], 1)} "
                  f"in-hand {np.round(self.R0.T @ (pp[:3] - tcp) * 1e3, 1)} tcp-err mm "
                  f"{np.round((self.ctl.p_d - tcp) * 1e3, 1)} {'GUARD' if g else ''}")
        return o, g
    MI.ArmInsertion.step = step


def evaluate(insertion, verbose, only=None):
    if verbose:
        trace_steps()
    m, d, ids, pipe = make(insertion, verbose)
    snaps = pickle.loads(SNAP.read_bytes())
    out = []
    for k, sn in enumerate(snaps):
        if only is not None and k not in only:
            continue
        restore(m, d, pipe, sn)
        pipe.rig.rng = np.random.default_rng(100 + k)
        try:
            res, _ = pipe.kit_insert(sn["side"], sn["i"])
            r = pipe.insertions[-1]
        except Exception as e:  # noqa: BLE001
            r = dict(success=False, error=f"{type(e).__name__}: {e}")
        out.append(r)
        print(k, sn["side"], sn["i"], r)
    ok = [r for r in out if r.get("success")]
    print(f"\n{insertion}: seated {len(ok)}/{len(out)}, fallback "
          f"{sum(r.get('fallback', False) for r in out)}, max force "
          f"{max([r.get('max_force_N', 0) for r in out]):.1f} N")


def reach(only=None):
    """Which pocket orientations can the MP reach from each saved hand-over state?"""
    from dhca.control import SafetyViolation
    from dhca.insertion import DEPTH, PART_HALF, START_DZ, quat_yaw
    from dhca.mobile_insertion import tcp_goal_for, wrap_pi
    m, d, ids, pipe = make("expert")
    snaps = pickle.loads(SNAP.read_bytes())
    for k, sn in enumerate(snaps):
        restore(m, d, pipe, sn)
        side, i = sn["side"], sn["i"]
        pl, rb, arm = pipe.rig.planners[side], pipe.rig.robots[side], ids.arms[side]
        tcp, R0 = rb.site_pose(arm.tcp_site)
        pb = ids.part_bodies[i]
        o_local = R0.T @ (d.xpos[pb] - tcp)
        c0 = pl.current_closing_yaw()
        rel = wrap_pi(quat_yaw(d.xquat[pb]) - c0)
        row = []
        for s in ids.kit_sites[side]:
            p = d.site_xpos[s]
            goal_part = np.array([p[0], p[1], p[2] + DEPTH + START_DZ + PART_HALF[2]])
            res = []
            for off in (0.0, np.pi / 2):            # pocket long axis along base y / along base x
                yaw = quat_yaw(d.xquat[m.site_bodyid[s]]) + off
                ok = False
                for c in (wrap_pi(yaw - rel), wrap_pi(yaw + np.pi - rel)):
                    goal, _ = tcp_goal_for(pl, arm, o_local, goal_part, c)
                    try:
                        pl.plan_approach(arm.tcp_site, goal[:2], [c], goal[2])
                        ok = True
                        break
                    except SafetyViolation:
                        pass
                res.append("Y" if ok else ".")
            row.append("".join(res))
        print(k, side, "pockets [y-axis|x-axis]:", row, " rel", round(np.rad2deg(rel)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "eval", "reach"])
    ap.add_argument("--seeds", default="0-5")
    ap.add_argument("--insertion", default="student")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--only", default=None, help="comma-separated snapshot indices")
    a = ap.parse_args()
    if a.cmd == "collect":
        lo, hi = map(int, a.seeds.split("-"))
        collect(range(lo, hi + 1))
    elif a.cmd == "reach":
        reach()
    else:
        evaluate(a.insertion, a.v, None if a.only is None else {int(x) for x in a.only.split(",")})
