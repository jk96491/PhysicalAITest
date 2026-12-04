"""Robot-agnostic description of one manipulator arm (indices, limits, gripper, sites).

Everything in control.py / skills.py talks to an arm only through an ArmSpec,
so the same MP stack drives the fixed Panda (v1) and either arm of the mobile
RB-Y1 humanoid (v2).
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass
class ArmSpec:
    name: str
    qpos_adr: np.ndarray
    dof_adr: np.ndarray
    ctrl_ids: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    home_q: np.ndarray
    clear_q: np.ndarray
    gripper_ctrl: int
    grip_open: float
    grip_closed: float
    finger_qpos_adr: tuple
    finger_bodies: tuple
    monitored_bodies: set           # must not touch the environment
    tcp_site: int
    cam_site: int
    cam_name: str
    gap_sign: float = 1.0           # finger_gap = gap_sign * sum(finger qpos)
    wrist_bodies: set = field(default_factory=set)   # may touch their own fingers
    posture_weights: np.ndarray = field(default=None)

    @property
    def n(self):
        return len(self.qpos_adr)

    def finger_gap(self, data):
        return float(self.gap_sign * sum(data.qpos[a] for a in self.finger_qpos_adr))


def joint_indices(model, joint_names):
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
    if min(jids) < 0:
        raise KeyError(f"unknown joint in {joint_names}")
    qadr = np.array([model.jnt_qposadr[j] for j in jids])
    dadr = np.array([model.jnt_dofadr[j] for j in jids])
    rng = model.jnt_range[jids]
    return qadr, dadr, rng[:, 0].copy(), rng[:, 1].copy()


def actuator_ids(model, names):
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names]
    if min(ids) < 0:
        raise KeyError(f"unknown actuator in {names}")
    return np.array(ids)


def body_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def site_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
