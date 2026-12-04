"""Configuration for the v2 mobile-humanoid (Rainbow Robotics RB-Y1) scenario."""
import numpy as np

from .config import ROOT

RBY1_XML = ROOT / "assets" / "mujoco_menagerie" / "rainbow_robotics_rby1" / "rby1a_1.2.xml"

# --- robot posture ---------------------------------------------------------
TORSO_WORK = np.array([0.0, 0.5, -0.4, 0.3, 0.0, 0.0])   # lean forward over a 0.75 m table
TORSO_DRIVE = np.zeros(6)                                 # upright while driving
HEAD_WORK = np.array([0.0, 0.75])                          # pan, tilt (look at the table)
HEAD_DRIVE = np.array([0.0, 0.25])
ARM_HOME = {"right": np.array([0.2, -0.3, 0.0, -1.8, 0.0, 0.5, 0.0]),
            "left": np.array([0.2, 0.3, 0.0, -1.8, 0.0, 0.5, 0.0])}
ARM_TUCK = {"right": np.array([0.4, -0.45, 0.5, -1.3, 0.0, 0.73, 0.0]),   # collision-free carry pose
            "left": np.array([0.4, 0.45, -0.5, -1.3, 0.0, 0.73, 0.0])}
TCP_Z = -0.226                     # finger-pad centre below link_*_arm_6
WRIST_CAM_POS = np.array([0.0, 0.075, -0.135])   # offset perpendicular to finger travel
GRIP_OPEN, GRIP_CLOSED = -0.05, 0.0
CARRY_LOCAL = np.array([0.62, 0.25, 0.95])     # TCP carry point (base x, |y|, world z)
DRIVE_CARRY_TARGETS = [(0.45, 0.22, 1.05), (0.40, 0.25, 1.00), (0.50, 0.20, 1.10), (0.35, 0.28, 0.95)]

# --- base / wheels ---------------------------------------------------------
WHEEL_KV = 80.0
WHEEL_MAX = 3.1                    # rad/s (actuator limit 3.14)
AXLE_X = 0.228                     # m: wheel axle ahead of the base origin (rotation centre)
BASE_RADIUS = 0.55                 # m: footprint radius about the axle centre (casters swing wide)
PREDOCK_BACK = 0.75                # m: straight docking run
NAV_MARGIN = 0.07
V_MAX = 0.30                       # m/s
W_MAX = 0.8                        # rad/s
LOOKAHEAD = 0.45
GOAL_TOL = 0.025                   # m
YAW_TOL = np.deg2rad(1.5)

# --- speed & separation monitoring (lidar) ----------------------------------
LIDAR_HEIGHT = 0.30
LIDAR_FOV = np.deg2rad(120)
LIDAR_RAYS = 25
LIDAR_RANGE = 2.5
SSM_STOP = 0.55                    # m: protective stop
SSM_SLOW = 1.20                    # m: reduced speed
SSM_FIELD_HALFWIDTH = 0.40         # m: protective field width (robot half-width + margin)

# --- work surfaces / stations ----------------------------------------------
TABLE_H = 0.75
TABLE_HALF = np.array([0.50, 0.30])        # along edge, depth
DOCK_STANDOFF = 0.42                       # base centre -> table edge
SAFE_DZ = 0.12                             # TCP transit height above the table
OBSERVE_DZ = 0.15                          # wrist camera height above the part
# station: dock pose (x, y, yaw); the table sits in front of the docked robot
STATIONS = {
    "A": dict(dock=(2.6, 1.35, np.pi / 2), kind="infeed", label="Infeed A"),
    "B": dict(dock=(2.8, -1.35, -np.pi / 2), kind="infeed", label="Infeed B"),
    "P": dict(dock=(-2.0, 0.0, np.pi), kind="pack", label="Packing"),
}
HOME = (0.5, 0.0, 0.0)
PARTS_PER_STATION = 2
# parts are spawned in the base frame of the docked robot (reachable by one arm)
PART_X = (0.48, 0.66)
PART_Y_ABS = (0.28, 0.40)                  # |y|: y<0 -> right arm, y>0 -> left arm (outer band: reachable)
# packing tote slots in the docked base frame, per arm
PACK_SLOTS = {"right": [(0.56, -0.32), (0.67, -0.32), (0.62, -0.23), (0.74, -0.25)],
              "left": [(0.56, 0.32), (0.67, 0.32), (0.62, 0.23), (0.74, 0.25)]}

# --- moving AGV (dynamic obstacle) ------------------------------------------
AGV_LANE_X = -0.40
AGV_Y = (-2.3, 2.3)
AGV_SPEED = 0.45
AGV_PAUSE = 2.0
AGV_YIELD_REVERSE_S = 3.0          # yielding this long -> drive away from the robot (deadlock recovery)
AGV_ESCAPE_S = 4.0                 # how long the AGV keeps driving away before yielding again
AGV_HALF = np.array([0.55, 0.38, 0.17])    # long axis along its travel (y)

# --- arm workspace in the base frame (xy) -----------------------------------
ARM_WS_MIN = np.array([0.30, -0.60, 0.0])
ARM_WS_MAX = np.array([0.95, 0.60, 1.60])

# --- decision layer (Stage 1) -----------------------------------------------
TIME_BUDGET = 240.0                # s of shift time per episode
# Stage 1 time model, least-squares fit to 104 measured decisions of the physics batch
# eval (tools/fit_time_model.py on logs/mobile_bench_v4.jsonl; residual std 4.8 s).
# Before the fit: PICK 14 s, PLACE 9 s, no travel scale -> DELIVER was 28 % too optimistic.
TRAVEL_SCALE = 1.17                # measured / map-based leg time
PICK_TIME = 6.4                    # s at the station (posture, head + wrist perception, grasp)
PLACE_TIME = 15.1                  # s per carried part (incl. Stage 5 kit insertion)
TIME_MARGIN = 5.0                  # s: an action must finish this long before the shift ends
DOCK_OVERHEAD = 6.0                # s per navigation leg (turns, docking)
TIME_BUCKET = 15.0

# --- kitting tray at the packing station (Stage 5: precise insertion) --------
KIT_CENTER_X = 0.63                          # dock frame (= base frame when docked)
KIT_POCKETS = {"right": [(-0.05, -0.24), (0.05, -0.24), (-0.05, -0.33), (0.05, -0.33)],
               "left": [(-0.05, 0.24), (0.05, 0.24), (-0.05, 0.33), (0.05, 0.33)]}
KIT_EST_XY_SIGMA = 0.0013                    # tray localisation error (same as the training env)
KIT_EST_YAW_SIGMA = 0.014
