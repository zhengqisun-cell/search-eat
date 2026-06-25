"""Tunable parameters for the 07 GraspNet grasp demo.

Edit constants here to tune observation, grasp execution, and live GUI overlays
without touching the controller logic. Model-derived ids still belong in the
runtime scripts because they require a loaded MuJoCo model.
"""

# =============================================================================
# 1. Platform geometry
# =============================================================================

PLAT_TOP = 0.05


# =============================================================================
# 2. Robot observation poses
# =============================================================================

# Six controlled joints: pan / lift / elbow / wrist / wrist_roll / gripper.
HOME = (0.0, -0.8, 0.6, 0.6, 0.0, 0.5)

# Active RGB-D observation offsets from HOME. Each view is rendered from the
# wrist camera and fused into the current target understanding.
OBSERVATION_OFFSETS = {
    "home": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "left_pan": (0.22, -0.03, 0.04, -0.03, 0.0, 0.0),
    "high": (0.0, -0.15, 0.18, -0.03, 0.0, 0.0),
    "wrist_roll": (0.0, 0.0, 0.0, 0.0, 0.35, 0.0),
}


# =============================================================================
# 3. RGB-D perception
# =============================================================================

RGBD_WIDTH = 240
RGBD_HEIGHT = 180
PERCEPTION_MODE = "rgbd"
OBSERVATION_MODE = "active"
MIN_TARGET_POINTS = 80

# Point-cloud box estimation used by the live overlay only. Planning uses the
# observed cloud projection along the jaw axis.
TARGET_BOX_PERCENTILES = (5.0, 95.0)
TARGET_BOX_ANCHOR_BOTTOM = True
TARGET_MAX_H = 0.055


# =============================================================================
# 4. Grasp execution
# =============================================================================

GRIP_OPEN = 0.55
GFC = -8.0
CLOSE_STEPS = 1000
APPROACH_DZ = 0.055
GRASP_GAP = 0.010
GRASP_Z_BIAS = 0.004
MOVE_STEP = 0.006
LIFT_STEP = 0.006

SEARCH_CANDIDATES = 48
SELECTION_MODE = "physical"
OBSERVE_STEPS = 220
HOLD_SECONDS = 30.0

# Candidate ranking before physical execution. GraspNet sometimes puts visually
# plausible but edge-biased grasps first; these terms softly prefer grasps whose
# predicted center is closer to the observed target cloud center. They are soft
# penalties, not filters, so off-center but reachable candidates can still win.
RANK_CANDIDATES_BY_STABILITY = True
CANDIDATE_CENTER_WEIGHT = 0.006
CANDIDATE_CENTER_DEADZONE = 0.45
CANDIDATE_Z_CENTER_WEIGHT = 0.0015
CANDIDATE_Z_DEADZONE = 1.00
CANDIDATE_ORDER_WEIGHT = 0.0005

PAD_PROXY_RANKING = True
PAD_PROXY_MARGIN = 0.003
PAD_PROXY_NEAR_MARGIN = 0.006
PAD_PROXY_NO_CONTACT_PENALTY = 0.08
PAD_PROXY_SINGLE_PAD_PENALTY = 0.035
PAD_PROXY_BALANCE_WEIGHT = 0.015
PAD_PROXY_COLUMN_XY_RATIO_MIN = 0.75
PAD_PROXY_COLUMN_Z_RATIO_MIN = 1.05
PAD_PROXY_COLUMN_Z_RATIO_MAX = 1.80
PAD_PROXY_COLUMN_POSITIVE_JAW_Y_PENALTY = 0.07

# Success must be a real grasp, not an object launched by a collision impulse.
SUCCESS_MIN_LIFT = 0.055
SUCCESS_MIN_CLOSE_CONTACTS = 1
SUCCESS_MAX_FINAL_Z = 0.45


# =============================================================================
# 5. Live MuJoCo GUI overlay
# =============================================================================

SHOW_TARGET_UNDERSTANDING = True
SHOW_TARGET_EXTENT_AXES = True
SHOW_CAM_FRUSTUM = True
FRUSTUM_FAR = 0.35
OVERLAY_RADIUS = 0.0014

GUI_VIEWER_LOOKAT = (0.25, 0.0, 0.08)
GUI_VIEWER_DISTANCE = 0.75
GUI_VIEWER_AZIMUTH = 125
GUI_VIEWER_ELEVATION = -25

TARGET_CENTER_RGBA = (1.00, 0.05, 0.85, 0.70)
TARGET_BOX_RGBA = (1.00, 0.15, 1.00, 0.72)
TARGET_EXTENT_X_RGBA = (1.00, 0.05, 0.85, 0.45)
TARGET_EXTENT_Y_RGBA = (0.05, 0.90, 1.00, 0.45)
TARGET_EXTENT_Z_RGBA = (1.00, 0.90, 0.05, 0.45)

FRUSTUM_EDGE_RGBA = (1.00, 0.85, 0.20, 0.88)
FRUSTUM_CENTER_RGBA = (1.00, 0.85, 0.20, 0.95)

BEST_GRASP_CENTER_RGBA = (1.00, 0.05, 0.05, 1.00)
BEST_GRASP_JAW_RGBA = (0.10, 0.95, 0.25, 1.00)
BEST_GRASP_APPROACH_RGBA = (0.10, 0.35, 1.00, 1.00)

STAGE_BEACON_POS = (0.18, -0.18, 0.17)
STAGE_BEACON_HEIGHT = 0.045

STAGE_COLORS = {
    "observe": (0.80, 0.80, 0.80, 0.85),
    "compute candidates": (0.25, 0.55, 1.00, 0.90),
    "select best": (1.00, 0.75, 0.10, 0.90),
    "pregrasp": (1.00, 0.55, 0.05, 0.95),
    "descend": (0.95, 0.25, 0.95, 0.95),
    "close": (0.95, 0.15, 0.10, 0.95),
    "lift": (0.15, 0.80, 1.00, 0.95),
    "hold": (0.25, 0.95, 0.25, 0.95),
    "result": (0.10, 0.95, 0.25, 0.95),
    "failed": (1.00, 0.05, 0.05, 0.95),
}
