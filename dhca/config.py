"""Global configuration for the DHCA (Distributed Hybrid Control Architecture) sim."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PANDA_XML = ROOT / "assets" / "mujoco_menagerie" / "franka_emika_panda" / "panda.xml"
MODEL_DIR = ROOT / "models"
LOG_DIR = ROOT / "logs"

# --- Robot -----------------------------------------------------------------
N_ARM = 7
HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
CLEAR_Q = np.array([1.9, -0.6, 0.0, -2.6, 0.0, 2.0, 0.785])   # arm parked out of the overhead view
GRIPPER_OPEN = 255.0
GRIPPER_CLOSED = 0.0
TCP_OFFSET = 0.1034          # hand frame -> finger pad centre (m)
WRIST_CAM_OFFSET = np.array([0.065, 0.0, 0.04])  # camera on the side of the hand

# --- Objects ---------------------------------------------------------------
N_OBJECTS = 3
OBJ_HALF = np.array([0.02, 0.03, 0.02])   # 4 x 6 x 4 cm boxes (grasp across the 4 cm side)
OBJ_MASS = 0.08
# value (priority) -> colour
VALUE_RGBA = {
    3: [0.90, 0.15, 0.15, 1.0],   # red    = high priority
    2: [0.95, 0.75, 0.10, 1.0],   # yellow = medium
    1: [0.15, 0.40, 0.90, 1.0],   # blue   = low
}
SPAWN_X = (0.38, 0.62)
SPAWN_Y = (-0.12, 0.28)
SPAWN_MIN_DIST = 0.11

# --- Place zone ------------------------------------------------------------
PLACE_SLOTS = np.array([[0.40, -0.42], [0.50, -0.42], [0.60, -0.42], [0.50, -0.32]])

# --- Motion planning (Stage 2 / 4) -----------------------------------------
SAFE_Z = 0.28            # TCP transit height (clears every object)
PREGRASP_DZ = 0.08       # TCP height above object centre before final descent
OBSERVE_HEIGHT = 0.26    # wrist camera height above the object for Stage 3
MAX_JOINT_VEL = 1.2      # rad/s, used for min-jerk time scaling
LOADED_JOINT_VEL = 0.5   # rad/s while a part is in the gripper
CART_SPEED = 0.25        # m/s for straight-line Cartesian segments

# --- Safety guard (action masking at the control layer) --------------------
WORKSPACE_MIN = np.array([0.20, -0.60, 0.004])
WORKSPACE_MAX = np.array([0.80, 0.50, 0.70])
JOINT_MARGIN = 0.03          # rad away from joint limits
IK_POS_TOL = 1.5e-3          # m
IK_ROT_TOL = 1.5e-2          # rad
MAX_WAYPOINT_JUMP = 0.35     # rad between consecutive IK waypoints (detects flips)
MIN_TRANSIT_TCP_Z = 0.12     # m: TCP must stay above this during joint-space transit

# --- Perception (Stage 3) --------------------------------------------------
OVERHEAD_CAM_RES = (128, 96)   # coarse global camera
WRIST_CAM_RES = (320, 240)     # fine eye-in-hand camera
OVERHEAD_DEPTH_NOISE = 0.004   # m (std)
WRIST_DEPTH_NOISE = 0.001      # m (std)
# Extrinsic calibration error of the cameras (true mount vs. what the software believes)
OVERHEAD_EXTRINSIC_ERR = dict(pos_std=0.006, rot_std_deg=0.4)
WRIST_EXTRINSIC_ERR = dict(pos_std=0.0007, rot_std_deg=0.15)
REPLAN_THRESHOLD = 0.008       # m: fine vs coarse discrepancy that triggers replanning

# --- Grasp verification (tactile) ------------------------------------------
MIN_CONTACT_FORCE = 0.5      # N per finger
MIN_FINGER_GAP = 0.01        # m: fully closed gripper means we missed

# --- Decision layer (Stage 1) ----------------------------------------------
STEP_BUDGET = 5              # high-level actions per episode (forces prioritisation)
REACH_EASY_RADIUS = 0.55     # m: objects closer than this are "easy"
P_SUCCESS = {"easy": 0.95, "hard": 0.60}  # prior grasp-success model used for training
STEP_COST = 0.1
