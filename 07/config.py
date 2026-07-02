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
    "left_sweep": (0.28, -0.04, 0.06, -0.04, -0.12, 0.0),
    "right_sweep": (-0.28, -0.04, 0.06, -0.04, 0.12, 0.0),
    "high_left": (0.16, -0.20, 0.22, -0.09, -0.24, 0.0),
    "high_right": (-0.16, -0.20, 0.22, -0.09, 0.24, 0.0),
}


# =============================================================================
# 3. RGB-D perception
# =============================================================================

RGBD_WIDTH = 240
RGBD_HEIGHT = 180
PERCEPTION_MODE = "rgbd"
OBSERVATION_MODE = "active"
MIN_TARGET_POINTS = 80

# Point-cloud box estimation is optional debug visualization. The default
# grasp pipeline deliberately does not use the estimated box, so GraspNet can
# be evaluated against the raw RGB-D target cloud.
TARGET_BOX_PERCENTILES = (5.0, 95.0)
TARGET_BOX_ANCHOR_BOTTOM = True
TARGET_MAX_H = 0.070
TARGET_OBB_OVERLAY = False
TARGET_BOX_CONSERVATIVE_COMPLETION = True
TARGET_BOX_XY_COMPLETION_SCALE = 1.25
TARGET_BOX_XY_COMPLETION_MARGIN = 0.004
TARGET_BOX_MIN_HALF_XY = 0.010
TARGET_BOX_Z_COMPLETION_MARGIN = 0.006
TARGET_BOX_MIN_HEIGHT = 0.022

# Execution-side visible-cloud completion. This does not use target truth; it
# only prevents a single visible RGB-D surface from being treated as the full
# physical object thickness. Keep TARGET_VOLUME_GUIDES_EXECUTION disabled when
# testing the raw GraspNet + RGB-D behavior without OBB completion.
TARGET_CLOUD_HALF_SCALE = 1.20
TARGET_CLOUD_HALF_MARGIN = 0.004
TARGET_CLOUD_MIN_HALF = 0.007
TARGET_VOLUME_GUIDES_EXECUTION = False
TARGET_VOLUME_CENTER_BLEND = 0.20

# When executing an RGB-D GraspNet candidate, keep the local grasp position from
# GraspNet in the dimensions perpendicular to the jaw. The jaw-axis thickness is
# still estimated from the observed cloud. This prevents tilted or elongated
# targets from being pulled back to the whole-cloud median.
GRASPNET_CENTER_GUIDES_EXECUTION = True
GRASPNET_CENTER_SIDE_MARGIN = 0.006
GRASPNET_CENTER_Z_MARGIN = 0.004
GRASPNET_3D_JAW_AXES = True
GRASPNET_JAW_MIN_NORM = 0.20
GRASPNET_JAW_MAX_ABS_Z = 0.30
GRASPNET_POSE_GUIDES_ENGAGE_Z = False
POSE_MODE = "jaw_only"
FULL_POSE_ORIENTATION_WEIGHT = 0.75
FULL_POSE_MAX_PRE_ROT = 0.65
FULL_POSE_MAX_GRASP_ROT = 0.55


# =============================================================================
# 3b. Robustness randomization for evaluation setup only
# =============================================================================

# These ranges are used to initialize the MuJoCo scene for robustness tests.
# They are not available to the grasp planner, which still uses RGB-D points.
RANDOM_TARGET_X_RANGE = (0.285, 0.315)
RANDOM_TARGET_Y_RANGE = (-0.035, 0.035)
RANDOM_TARGET_YAW_DEG_RANGE = (-60.0, 60.0)
RANDOM_TARGET_MASS_RANGE = (0.012, 0.020)
RANDOM_TARGET_FRICTION_SLIDE_RANGE = (14.0, 24.0)
RANDOM_TARGET_FRICTION_TORSION_RANGE = (0.35, 0.65)
RANDOM_TARGET_FRICTION_ROLL_RANGE = (0.006, 0.014)


# =============================================================================
# 4. Grasp execution
# =============================================================================

GRIP_OPEN = 0.55
GFC = -8.0
CLOSE_STEPS = 1000
APPROACH_DZ = 0.055
SIDE_APPROACH_ENABLED = True
SIDE_APPROACH_RETRACT = 0.060
SIDE_APPROACH_SETTLE_STEPS = 70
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
PAD_PROXY_MIN_DIST_WEIGHT = 1.50
PAD_PROXY_COLUMN_XY_RATIO_MIN = 0.75
PAD_PROXY_COLUMN_Z_RATIO_MIN = 1.05
PAD_PROXY_COLUMN_Z_RATIO_MAX = 1.80
PAD_PROXY_COLUMN_POSITIVE_JAW_Y_PENALTY = 0.07

# Candidate ranking only: penalize grasps whose direct joint interpolation from
# the current observation pose to pregrasp would sweep gripper collision boxes
# through the perceived target volume. This does not insert waypoints.
PATH_PROXY_RANKING = True
PATH_PROXY_SAMPLES = 12
PATH_PROXY_MARGIN = 0.004
PATH_PROXY_HIT_PENALTY = 0.045
PATH_PROXY_MIN_DIST_WEIGHT = 0.45
PATH_PROXY_GEOMS = ("fixed_pad_col", "moving_pad_col", "fixed_root_col", "moving_root_col")

# Shape-agnostic local refinement around each GraspNet candidate. These offsets
# are evaluated only with the observed target point cloud and the robot gripper
# collision geometry; no target truth geometry is used.
EXECUTION_MICRO_SEARCH = True
MICRO_SEARCH_INWARD_OFFSETS = (0.0, 0.005, 0.009)
MICRO_SEARCH_Z_OFFSETS = (-0.010, -0.004, 0.0)
MICRO_SEARCH_MAX_OPTIONS = 9
CANDIDATE_MAX_JAW_AXES = 4
MICRO_SEARCH_RERANK_TOP = 4
MICRO_SEARCH_NO_CONTACT_PENALTY = 0.12
MICRO_SEARCH_SINGLE_PAD_PENALTY = 0.055
MICRO_SEARCH_BALANCE_WEIGHT = 0.018
MICRO_SEARCH_IK_WEIGHT = 1.0
MICRO_SEARCH_CONTACT_WEIGHT = 1.0
NEAR_FIELD_REOBSERVE = False
NEAR_FIELD_MIN_TARGET_POINTS = 60

# Success must be a real grasp, not an object launched by a collision impulse.
SUCCESS_MIN_LIFT = 0.055
SUCCESS_MIN_CLOSE_CONTACTS = 1
SUCCESS_REQUIRE_BOTH_PADS = True
SUCCESS_MAX_FINAL_Z = 0.45
TARGET_DISTURB_XY_THRESHOLD = 0.012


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
BEST_GRASP_BINORMAL_RGBA = (0.95, 0.85, 0.05, 1.00)
BEST_GRASP_RAW_AXIS_ALPHA = 0.55
CANDIDATE_CENTER_RGBA = (1.00, 0.18, 0.05, 0.70)
CANDIDATE_FEASIBLE_CENTER_RGBA = (0.10, 0.95, 0.25, 0.78)
PRIVILEGED_CANDIDATE_CENTER_RGBA = (0.05, 0.80, 1.00, 0.70)
PRIVILEGED_CANDIDATE_FEASIBLE_CENTER_RGBA = (0.10, 0.95, 1.00, 0.82)
CANDIDATE_AXIS_ALPHA = 0.42
CANDIDATE_CENTER_RADIUS = 0.0038
CANDIDATE_AXIS_RADIUS = 0.0011
CANDIDATE_AXIS_LENGTH = 0.026

# Optional Open3D companion window shown next to the MuJoCo GUI. This window is
# intentionally perception-only: it draws fused RGB-D points, the estimated OBB,
# wrist-camera frustums, workspace bounds, and the selected GraspNet candidate.
SHOW_UNDERSTANDING_WINDOW = True
UNDERSTANDING_WINDOW_WIDTH = 760
UNDERSTANDING_WINDOW_HEIGHT = 620
UNDERSTANDING_MAX_POINTS = 6000
UNDERSTANDING_POINT_SIZE = 4.0
UNDERSTANDING_WORKSPACE_MIN = (0.18, -0.16, PLAT_TOP)
UNDERSTANDING_WORKSPACE_MAX = (0.40, 0.16, 0.20)
UNDERSTANDING_CAMERA_FRUSTUM_COLOR = (1.00, 0.72, 0.05)
UNDERSTANDING_WORKSPACE_COLOR = (0.45, 0.45, 0.45)
UNDERSTANDING_OBB_COLOR = (1.00, 0.10, 0.85)
UNDERSTANDING_CENTER_COLOR = (1.00, 0.05, 0.05)
UNDERSTANDING_JAW_COLOR = (0.05, 0.85, 0.20)
UNDERSTANDING_APPROACH_COLOR = (0.05, 0.25, 1.00)
UNDERSTANDING_BINORMAL_COLOR = (0.95, 0.85, 0.05)

STAGE_BEACON_POS = (0.18, -0.18, 0.17)
STAGE_BEACON_HEIGHT = 0.045

STAGE_COLORS = {
    "observe": (0.80, 0.80, 0.80, 0.85),
    "compute candidates": (0.25, 0.55, 1.00, 0.90),
    "candidate view": (1.00, 0.25, 0.10, 0.90),
    "select best": (1.00, 0.75, 0.10, 0.90),
    "side approach": (0.10, 0.75, 1.00, 0.95),
    "pregrasp": (1.00, 0.55, 0.05, 0.95),
    "descend": (0.95, 0.25, 0.95, 0.95),
    "close": (0.95, 0.15, 0.10, 0.95),
    "lift": (0.15, 0.80, 1.00, 0.95),
    "hold": (0.25, 0.95, 0.25, 0.95),
    "result": (0.10, 0.95, 0.25, 0.95),
    "failed": (1.00, 0.05, 0.05, 0.95),
}
