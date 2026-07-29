"""Tunable parameters for the 07 GraspNet grasp demo.

Edit constants here to tune observation, grasp execution, and live GUI overlays
without touching the controller logic. Model-derived ids still belong in the
runtime scripts because they require a loaded MuJoCo model.
"""

# =============================================================================
# 1. Platform geometry
# =============================================================================

PLAT_TOP = 0.05
PLATFORM_X_RANGE = (0.13, 0.33)
PLATFORM_Y_RANGE = (-0.27, 0.27)
PLATFORM_FRICTION = "0.3 0.005 0.0001"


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

# Wider platform survey used by the cluttered scene before push planning. These
# views trade target point density for broad obstacle coverage; the final
# GraspNet target scan still uses OBSERVATION_OFFSETS above.
ENVIRONMENT_SCAN_FOVY = 130.0
WORKSPACE_SCAN_GRID_RESOLUTION = 0.025
WORKSPACE_SCAN_MIN_PLANE_COVERAGE = 0.95
WORKSPACE_SCAN_MAX_EXTRA_VIEWS = 8
# Real RGB-D workplane coverage uses a finer grid than the legacy theoretical
# frustum audit above. The 24 mm default target would disappear inside one
# 25 mm cell, so dynamic frontiers need an independent resolution.
# 真实 RGB-D 台面覆盖使用更细网格；旧 25 mm 网格仅保留兼容诊断。
WORKPLANE_GRID_RESOLUTION = 0.008
WORKPLANE_Z_TOLERANCE = 0.005
WORKPLANE_CELL_MIN_POINTS = 2
WORKPLANE_OBJECT_MASK_DILATION = 1

# Observation-driven global next-best-view exploration. Fixed env_* poses remain
# available only as a bounded fallback when online camera-pose planning fails.
# 基于当前未知区域在线生成全局补扫视角；固定视角只作为有界回退。
GLOBAL_COVERAGE_NBV_ENABLED = True
GLOBAL_COVERAGE_FIXED_FALLBACK_ENABLED = True
GLOBAL_VIEW_MAX_VIEWS = 6
GLOBAL_VIEW_MIN_EXPECTED_GAIN = 0.02
GLOBAL_VIEW_MIN_REAL_CELL_GAIN = 3
GLOBAL_VIEW_LOW_GAIN_PATIENCE = 2
GLOBAL_ACCOUNTED_COVERAGE_GOAL = 0.95
GLOBAL_MIN_DISTINCT_VIEWS = 3
GLOBAL_FRONTIER_MIN_CELLS = 3
GLOBAL_CANDIDATE_MAX_FRONTIERS = 3
GLOBAL_CANDIDATE_MAX_IK = 12
GLOBAL_VIEW_IK_POSITION_ERROR = 0.030
GLOBAL_VIEW_IK_ANGULAR_ERROR = 0.22
GLOBAL_VIEW_REPEAT_JOINT_DISTANCE = 0.10
GLOBAL_VIEW_UNKNOWN_PATH_SAFE_Z = 0.23
GLOBAL_VIEW_PLANNING_TIME_BUDGET = 3.0
# Decide global-search completion from observation-derived target-placement
# hypotheses instead of a fixed platform-coverage percentage. A grid cell is a
# target hypothesis only when the nominal target footprint fits entirely in
# currently unexplained workplane cells. A hypothesis is resolved only after it
# is observed as free space or consistently attributed to a sufficiently
# observed blocker shadow.
# 全局搜索不再只看固定覆盖率，而是检查“还有没有足以容纳目标、且尚未解释
# 的区域”。只有该区域被看到为空，或能稳定归因到已有足够多视角证据的障碍
# 阴影，才算解决。
TARGET_HYPOTHESIS_NBV_ENABLED = True
TARGET_HYPOTHESIS_SHADOW_MARGIN = 0.004
TARGET_HYPOTHESIS_MIN_BLOCKER_VIEWS = 2
# After a clear action, revisit the small set of camera directions that
# contributed most of the pre-clear target cloud. This makes target-change
# verification compare like-for-like observations instead of a multi-view
# cloud against one HOME frame.
# 清障后重访清障前贡献目标点最多的少量视角，避免用多视角点云与单个 HOME
# 帧直接比较。
POST_CLEAR_REVISIT_MAX_VIEWS = 3
POST_CLEAR_REVISIT_TARGET_POINT_RATIO = 0.80
POST_CLEAR_REVISIT_MIN_JOINT_DISTANCE = 0.10
# A clear action can expose a different target face, so matched rescans may
# contain fewer points even when they still describe the same object. Accept
# that case only when the XY footprint nearly coincides and the observed center
# moves by at most 8 mm. The normal point-retention gate remains the first path.
# 清障会改变可见表面，因此同方向重扫的点数可能下降。只有 XY 投影高度
# 重合且观测中心偏移不超过 8 mm 时，才允许几何身份门控补充确认同一目标；
# 原有点数保持率门控仍是首选路径。
POST_CLEAR_GEOMETRIC_IDENTITY_MAX_SHIFT = 0.008
POST_CLEAR_GEOMETRIC_IDENTITY_MIN_XY_OVERLAP = 0.90
# Run the broad survey only after the normal bootstrap cannot see enough target
# points. Require several distinct successful views even when one wide frustum
# already covers most platform cells, because obstacle shape confidence depends
# on surface diversity rather than frustum coverage alone.
# 仅在常规启动视角无法看到足够目标点时执行广角普查。即使单个广角
# 视锥已覆盖大部分平台，仍要求多个成功视角，以获得障碍多表面信息。
HIDDEN_TARGET_ENVIRONMENT_SURVEY_ENABLED = True
ENVIRONMENT_SCAN_MIN_VIEWS = 3
ENVIRONMENT_OBSERVATION_OFFSETS = {
    "env_home": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "env_pan_left": (0.80, 0.0, 0.0, 0.0, 0.0, 0.0),
    "env_pan_right": (-0.80, 0.0, 0.0, 0.0, 0.0, 0.0),
    "env_left_pan": (0.22, -0.03, 0.04, -0.03, 0.0, 0.0),
    "env_high": (0.0, -0.15, 0.18, -0.03, 0.0, 0.0),
    "env_wrist_roll": (0.0, 0.0, 0.0, 0.0, 0.35, 0.0),
    "env_roll_left": (0.0, -0.25, 0.45, -0.55, 1.0, 0.0),
    "env_top_left": (0.75, -0.55, 0.65, -0.75, 0.0, 0.0),
    "env_top_right": (-0.75, -0.55, 0.65, -0.75, 0.0, 0.0),
}

# Extra safe wrist-camera poses used only when the initial environment survey
# leaves part of the platform grid uncovered. Each pose is still a real robot
# pose, so the scan remains sensor-based rather than simulator-privileged.
ENVIRONMENT_SUPPLEMENTAL_OFFSETS = {
    "env_left_edge_fill": (0.0, -0.25, 0.47, 0.20, 1.20, 0.0),
    "env_sweep_left_low": (1.05, -0.20, 0.35, -0.35, 0.45, 0.0),
    "env_sweep_right_low": (-1.05, -0.20, 0.35, -0.35, -0.45, 0.0),
    "env_sweep_front_left": (0.55, -0.35, 0.55, -0.65, 0.75, 0.0),
    "env_sweep_front_right": (-0.55, -0.35, 0.55, -0.65, -0.75, 0.0),
    "env_sweep_center_high": (0.0, -0.50, 0.80, -0.85, 0.0, 0.0),
    "env_sweep_left_high": (0.95, -0.50, 0.80, -0.85, 0.35, 0.0),
    "env_sweep_right_high": (-0.95, -0.50, 0.80, -0.85, -0.35, 0.0),
    "env_sweep_roll_back": (0.0, -0.30, 0.55, -0.45, -1.0, 0.0),
}


# =============================================================================
# 3. RGB-D perception
# =============================================================================

RGBD_WIDTH = 240
RGBD_HEIGHT = 180
PERCEPTION_MODE = "rgbd"
OBSERVATION_MODE = "active"
MIN_TARGET_POINTS = 80

# Observation-limited target completion used by easy-task planning. GraspNet
# still receives the visible target point cloud; these completed points are only
# for conservative obstacle/clearance reasoning when the target is partially
# occluded. The default size matches the deterministic easy-task cube.
TARGET_SYMMETRIC_COMPLETION_ENABLED = True
TARGET_SYMMETRIC_COMPLETION_MIN_EXTENT = (0.024, 0.024, 0.025)
TARGET_SYMMETRIC_COMPLETION_GRID = (5, 5, 4)
TARGET_SYMMETRIC_COMPLETION_Z_ANCHOR = PLAT_TOP
# Hidden-target placement hypotheses use the same public nominal target size as
# conservative completion; this avoids a second independently tuned size.
# 隐藏目标位置假设复用同一个公开目标标称尺寸，避免再维护一套手调尺寸。
TARGET_HYPOTHESIS_MIN_EXTENT_XY = TARGET_SYMMETRIC_COMPLETION_MIN_EXTENT[:2]
TARGET_HYPOTHESIS_MIN_HEIGHT = TARGET_SYMMETRIC_COMPLETION_MIN_EXTENT[2]

# Active next-best-view sensing for easy tasks. The initial scan still uses the
# normal bootstrap observation poses; any extra view is generated from the
# currently observed point-cloud gaps and nearby blockers.
ACTIVE_VIEW_PLANNING_ENABLED = True
ACTIVE_VIEW_MAX_VIEWS = 4
ACTIVE_VIEW_MIN_GAIN = 0.12
ACTIVE_VIEW_MAX_UNKNOWN_SURFACE_RATIO = 0.35
ACTIVE_VIEW_FACE_GRID = (3, 3)
ACTIVE_VIEW_FACE_MIN_COVERAGE = 0.25
ACTIVE_VIEW_MIN_FACE_POINTS = 12

# Observation-only line-of-sight filter for dynamic next-best views. Candidate
# camera poses are tested against the completed target AABB and clutter AABBs
# reconstructed from RGB-D scans. Disable this switch to restore the previous
# workspace-footprint-only ranking without changing code.
ACTIVE_VIEW_OCCLUSION_FILTER_ENABLED = True
# `voxel` uses completed obstacle point clouds for final ray tests while AABBs
# remain a broad-phase accelerator. Set to `aabb` for the previous behavior.
ACTIVE_VIEW_OCCLUSION_GEOMETRY = "voxel"
ACTIVE_VIEW_OCCLUSION_AABB_MARGIN = 0.003
ACTIVE_VIEW_OCCLUSION_VOXEL_SIZE = 0.005
ACTIVE_VIEW_OCCLUSION_VOXEL_DILATION = 1
ACTIVE_VIEW_OCCLUSION_SYMMETRIC_COMPLETION = True
ACTIVE_VIEW_OCCLUSION_ENDPOINT_CLEARANCE = 0.004
ACTIVE_VIEW_MIN_SURFACE_FRUSTUM_RATIO = 0.05
ACTIVE_VIEW_MIN_LINE_OF_SIGHT_RATIO = 0.10

# Occluded-space search fallback / 遮挡空间搜索回退
#
# ``MIN_TARGET_POINTS`` only proves that a small target fragment was segmented;
# it does not prove that the space behind an occluder was explored. When the
# target cloud is still sparse, the unknown-surface ratio remains high, and all
# safe next-best views are exhausted, use a short target-reveal push before
# ordinary workspace clearing. Disable this switch to restore the previous
# ``MIN_TARGET_POINTS``-only transition.
# ``MIN_TARGET_POINTS`` 只能证明分割到了少量目标点，不代表遮挡物后方
# 空间已被探索。若目标点仍稀疏、未知面比例仍高，且安全 NBV 已耗尽，
# 先执行一次短距离“揭露空间”推动，然后立即重扫。
OCCLUDED_SPACE_REVEAL_ENABLED = True

# Point-cloud box estimation used by the live overlay only. Planning uses the
# observed cloud projection along the jaw axis.
TARGET_BOX_PERCENTILES = (5.0, 95.0)
TARGET_BOX_ANCHOR_BOTTOM = True
TARGET_MAX_H = 0.055


# =============================================================================
# 3b. Cluttered scene challenge
# =============================================================================

CLUTTER_MIN_OBJECTS = 20
CLUTTER_MAX_OBJECTS = 35
CLUTTER_DROP_SECONDS = 30.0
CLUTTER_SPAWN_X_RANGE = (0.16, 0.31)
CLUTTER_SPAWN_Y_RANGE = (-0.18, 0.18)
CLUTTER_SPAWN_Z_RANGE = (0.16, 0.34)
CLUTTER_TARGET_SPAWN_KEEP_OUT = 0.06
CLUTTER_TARGET_NEAR_SPAWN_PROB = 0.30
CLUTTER_TARGET_NEAR_SPAWN_RADIUS = (0.012, 0.060)
CLUTTER_CLEAR_RADIUS = 0.08
CLUTTER_GRASP_CLEARANCE = 0.035
CLUTTER_GRASP_READY_TARGET_POINTS = 700
OCCLUDED_SPACE_MIN_RELIABLE_TARGET_POINTS = CLUTTER_GRASP_READY_TARGET_POINTS
CLUTTER_MIN_SCAN_COVERAGE = 0.70
CLUTTER_MAX_CLEAR_PUSHES = 6
# Target-centred workspace gate / 目标中心工作区门控。
#
# After the target has been reconstructed from RGB-D, physical grasp planning is
# blocked until every observed clutter occupancy is outside this 3-D sphere.
# The radius is a robot capability parameter: 60 mm covers the SO-101 jaw body,
# approach uncertainty, and a small perception margin. Push distance is derived
# from occupancy geometry; it is not a fixed 35 mm command.
# 目标点云定位后，只要有观测障碍仍进入该三维球形区域，就禁止进入
# 抓取。60 mm 是由 SO-101 夹爪尺寸、接近误差和感知余量决定的能力参数；
# 推动距离由观测占用退出该区域所需的几何位移计算，不再固定为 35 mm。
TARGET_WORKSPACE_CLEAR_ENABLED = True
TARGET_WORKSPACE_RADIUS = 0.060
# Push beyond the nominal boundary by an observation-derived buffer:
# 0.5 * cross-view centre spread + one occupancy voxel, capped here. This is
# not part of the grasp workspace itself; it prevents a new scan from moving
# the estimated OBB back inside the 60 mm gate.
# 推动终点在名义边界外增加观测不确定性余量：跨视角中心离散度的一半
# 加一个占用体素，并受此上限约束。该余量不改变 60 mm 工作区定义。
TARGET_WORKSPACE_UNCERTAINTY_BUFFER_MAX = 0.015
TARGET_WORKSPACE_MAX_PUSH_SEGMENT = 0.080
TARGET_WORKSPACE_MIN_PROGRESS = 0.004
TARGET_WORKSPACE_PUSH_FIRST = True
CLUTTER_CONTACT_HEIGHT_CAP = 0.012
CLUTTER_APPROACH_GAP = 0.05
CLUTTER_APPROACH_LIFT = 0.07
# 50 mm 仍是首选；35 mm 仅在远侧低位姿态 IK 超限时尝试，且必须通过完整几何守卫。
CLUTTER_APPROACH_GAP_OPTIONS = (0.05, 0.035, 0.075, 0.10)
CLUTTER_APPROACH_LIFT_OPTIONS = (0.07, 0.10, 0.13)
# The guarded approach may graze the blocker it is explicitly preparing to
# push. Keep this aligned with the Easy-task shallow-contact allowance; target
# and unrelated clutter remain zero-tolerance during approach.
CLUTTER_APPROACH_BLOCKER_CONTACT_TOLERANCE = 0.0015
CLUTTER_END_OVERSHOOT = 0.04
CLUTTER_PUSH_STEP = 0.0025
CLUTTER_PUSH_IK_MAX_ERR = 0.008
# IK 中的姿态项是软目标，以优先满足 8 mm 接触位置精度；
# 执行前再用硬性轴对齐门限确保夹垫姿态仍适合推动。
CLUTTER_PUSH_ROTATION_WEIGHT = 0.10
CLUTTER_PUSH_MIN_AXIS_ALIGNMENT = 0.97
# Reuse the gentler 06_active_search sweep schedule: slow first contact, earlier
# force response, and gradual recovery instead of immediately returning to full
# joint advance.
CLUTTER_PUSH_START_ADVANCE = 0.15
CLUTTER_PUSH_CONTACT_SLOW_DISTANCE = 0.015
CLUTTER_PUSH_CONTACT_ADVANCE = 0.08
CLUTTER_PUSH_EFFORT_LOADING_RATIO = 1.10
CLUTTER_PUSH_EFFORT_LOADING_DELTA = 0.40
CLUTTER_PUSH_EFFORT_RELEASE_RATIO = 0.78
CLUTTER_PUSH_EFFORT_MIN_FOLLOW = 0.003
CLUTTER_PUSH_EFFORT_RELEASE_SAMPLES = 3
CLUTTER_PUSH_EFFORT_CLEAR_RATIO = 1.20
# Runtime push control uses a state-conditioned motor-current residual.  The
# baseline lookup compares joint position, velocity, and servo tracking error,
# so gravity, commanded motion, and carried load are not mistaken for contact.
# MuJoCo contact force is display/offline-audit data only.
#
# 运行时推动控制使用“状态相关电机电流残差”。基线检索同时比较关节位置、
# 速度和伺服跟踪误差，避免把重力、正常动作或已有负载误认为接触。
# MuJoCo 接触力只允许用于录像显示和离线审计。
CLUTTER_PUSH_EFFORT_BASELINE_MAX_SAMPLES = 240
CLUTTER_PUSH_EFFORT_BASELINE_NEIGHBORS = 12
CLUTTER_PUSH_EFFORT_BASELINE_MIN_SAMPLES = 8
CLUTTER_PUSH_EFFORT_STATE_Q_SCALE = 0.12
CLUTTER_PUSH_EFFORT_STATE_V_SCALE = 0.60
CLUTTER_PUSH_EFFORT_STATE_TRACKING_SCALE = 0.04
CLUTTER_PUSH_EFFORT_SLOW_RESIDUAL = 0.80
CLUTTER_PUSH_EFFORT_ABORT_RESIDUAL = 8.00
ADJACENT_GROUP_PUSH_EFFORT_ABORT_RESIDUAL = 6.00
# 12 mm minimum useful gap progress plus one 4 mm occupancy voxel.
CLUTTER_PUSH_LOW_RESISTANCE_PROGRESS = 0.016
# Motion inference confirms that the blocker is yielding; it is not evidence
# that the planned grasp corridor is already clear. Keep advancing to the
# observation-planned endpoint unless a force/collision guard aborts. Enabling
# this switch restores the pre-20260720 early-stop behavior.
CLUTTER_PUSH_STOP_ON_MOTION_INFERENCE = False
# Current residual-controller step-size parameters. The obsolete simulator
# force thresholds were removed; historical result files remain self-contained.
# 当前电流残差控制器的步长参数。旧仿真接触力门限已移除，历史结果可自行解释。
CLUTTER_SLOW_FACTOR = 0.5
CLUTTER_MIN_ADVANCE = 0.08
CLUTTER_RECOVER_FACTOR = 1.08
# Push safety profile.  The legacy path estimated contact height from the
# robust Z thickness and targeted gripperframe with a fingertip offset.  That
# fails when an occluder contributes only a thin top-surface cloud.  Keep both
# switches explicit so the previous behaviour remains available for rollback.
CLUTTER_PUSH_SUPPORT_ANCHORED_HEIGHT = True
CLUTTER_PUSH_CONTACT_HEIGHT_FRACTION = 0.50
CLUTTER_PUSH_CONTACT_HEIGHT_MIN = 0.012
CLUTTER_PUSH_CONTACT_HEIGHT_MAX = 0.050
CLUTTER_PUSH_REQUIRE_CONFIDENT_OCCUPANCY = True
# Straight pushes use the broad fixed-jaw root face by default.  ``fixed_pad``
# restores the previous fingertip-pad pusher without changing planner code.
# 直推默认使用面积更大的固定夹爪根部受力面；改回 ``fixed_pad`` 即可恢复
# 原爪尖垫片推动路径，无需删除任何实现。
CLUTTER_PUSH_CONTACT_MODE = "fixed_root"
# Select the physical pusher from observation-derived blocker scale. Compact
# single blockers use the fingertip pad; tall, broad, or coupled blockers keep
# the fixed-root face. Disabling this switch restores the global mode above.
# 根据观测障碍尺度选择真实受力面：紧凑单障碍使用爪尖垫片，高大、宽大或
# 成组障碍继续使用固定根部宽面。关闭该开关即可恢复上方全局模式。
CLUTTER_PUSH_SCALE_AWARE_CONTACT = True
CLUTTER_PUSH_PAD_MAX_HEIGHT = 0.080
CLUTTER_PUSH_PAD_MAX_PLANAR_EXTENT = 0.065
CLUTTER_PUSH_USE_FIXED_PAD_TCP = True
CLUTTER_PUSH_CONTACT_SITE = "fixed_pad"
CLUTTER_PUSH_ALLOWED_CONTACT_GEOMS = ("fixed_pad_col", "moving_pad_col")
CLUTTER_PUSH_ROOT_CONTACT_SITE = "fixed_root_push"
CLUTTER_PUSH_ROOT_ALLOWED_CONTACT_GEOMS = ("fixed_root_col",)
CLUTTER_PUSH_ROOT_FORBIDDEN_CONTACT_GEOMS = (
    "fixed_pad_col",
    "moving_pad_col",
    "moving_root_col",
)
# 推动时不要把夹爪张到物块外侧：SO-101 的 0.28 指令约对应 41 mm 垫片间距，
# 旧值 0.60 约为 63 mm。这样 40-45 mm 的障碍会落在夹爪中心接触区域；
# 如果任一夹爪根部可能撞到观测占用，几何守卫仍会拒绝该姿态。
CLUTTER_PUSH_CENTERED_GRIP = True
CLUTTER_PUSH_GRIP_TARGET = 0.28
CLUTTER_PUSH_LEGACY_GRIP_TARGET = 0.60
ADJACENT_GROUP_PUSH_MAX_GRIP_TARGET = 0.45
CLUTTER_PUSH_EDGE_CONTACT_ENABLED = True
CLUTTER_PUSH_EDGE_CONTACT_OVERHANG = 0.003
# Ported from 06_active_search CONTACT_GAP. The original value describes the
# fingertip FACE clearance. Our TCP is the fixed-pad centre, so its known half
# depth must be added to preserve the same physical 8 mm standoff.
CLUTTER_PUSH_PAD_HALF_DEPTH = 0.006
CLUTTER_PUSH_ROOT_HALF_DEPTH = 0.006
# Minimum root TCP height above the support plane.  The fixed and moving
# fingertips extend about 64 mm below the broad root TCP in the admissible
# straight-push roll family; 68 mm includes a small platform-clearance margin.
# 根部 TCP 相对支撑面的最低高度。允许的直推滚转姿态下，两侧爪尖会比根部
# TCP 低约 64 mm；取 68 mm 可留下少量平台净空。
CLUTTER_PUSH_ROOT_MIN_HEIGHT_ABOVE_SUPPORT = 0.068
CLUTTER_PUSH_PRECONTACT_FACE_GAP = 0.008
CLUTTER_PUSH_PAD_CONTACT_GAP = CLUTTER_PUSH_PAD_HALF_DEPTH + CLUTTER_PUSH_PRECONTACT_FACE_GAP
# `shove_distance` 表示物块需要移动的距离。夹爪指令额外加入 8 mm 接触间隙，
# 防止自由靠近段占用推动行程，导致物块在规划点之前停止。
CLUTTER_PUSH_COMPENSATE_PRECONTACT_GAP = True
# Estimate the upstream contact face from the outer observed cloud rather than
# the 5/95 percent robust planning box, which can shrink inside a real cube face.
CLUTTER_PUSH_SURFACE_PERCENTILE = 1.0
# Settle at the outside contact waypoint before beginning the shove. The gate
# uses robot joint tracking only; failure to settle within this window aborts.
CLUTTER_PUSH_PRECONTACT_MAX_HOLD = 200
CLUTTER_PUSH_PRECONTACT_TRACKING_MAX = 0.003
CLUTTER_PUSH_PRECONTACT_SETTLE_SAMPLES = 8
CLUTTER_PUSH_PRECONTACT_STEP = 0.001
CLUTTER_PUSH_PRECONTACT_ADVANCE = 0.03
CLUTTER_PUSH_PRECONTACT_MIN_ADVANCE = 0.02
# 精确终点控制：最后 12 mm 平滑缩小关节指令超前量，并逐步降低允许电机努力量。
# 到达规划点后释放位置误差，直到努力量略低于根据滑动阶段估计的摩擦阈值。
# 关闭该开关即可恢复旧的恒定推进和仅按路径结束的行为。
CLUTTER_PUSH_FORCE_TAPER_ENABLED = True
CLUTTER_PUSH_TERMINAL_TAPER_DISTANCE = 0.012
CLUTTER_PUSH_TERMINAL_MIN_ADVANCE = 0.02
CLUTTER_PUSH_TERMINAL_EFFORT_RATIO = 0.95
CLUTTER_PUSH_TERMINAL_RELEASE_BLEND = 0.85
CLUTTER_PUSH_TERMINAL_RELEASE_STEPS = 40
CLUTTER_PUSH_TERMINAL_STABLE_SAMPLES = 4
CLUTTER_PUSH_TERMINAL_POSITION_TOLERANCE = 0.0015
# Planning-time geometry guard.  It uses only robot FK and segmented RGB-D
# occupancy: the pads may be the intentional pusher, while the jaw roots must
# remain clear throughout approach and shove.  Disable this switch to restore
# the pre-20260720 IK-only push candidate screening.
CLUTTER_PUSH_GEOMETRY_GUARD = True
CLUTTER_PUSH_FORBIDDEN_CONTACT_GEOMS = ("fixed_root_col", "moving_root_col")
CLUTTER_PUSH_GEOMETRY_MARGIN = 0.001
CLUTTER_PUSH_TARGET_GEOMETRY_MARGIN = 0.002
CLUTTER_PUSH_GEOMETRY_SAMPLES = 7
# Bounded friction-lag envelope / 有界摩擦滞后包络
#
# A confident, support-stable observed blocker is allowed to trail the pushing
# pad by 8-18 mm. Planning checks the whole interval between that lagged pose
# and ideal following. Uncertain or unstable occupancy retains the previous
# stationary-plus-ideal worst-case guard. During execution, actuator effort
# must confirm sliding before the pad advances beyond the selected bound.
# 高置信且支撑稳定的观测障碍可落后夹垫 8-18 mm；规划器检查滞后位置到
# 理想随动位置的整个区间。占用不确定或支撑不稳定时仍使用原“静止+理想
# 随动”最坏情况守卫。执行时，夹垫越过该界限前必须由电机努力量确认滑动。
CLUTTER_PUSH_BOUNDED_LAG_ENABLED = True
CLUTTER_PUSH_BOUNDED_LAG_MIN_CONFIDENCE = 0.80
CLUTTER_PUSH_BOUNDED_LAG_MIN_DISTANCE = 0.008
CLUTTER_PUSH_BOUNDED_LAG_MAX_DISTANCE = 0.018
CLUTTER_PUSH_BOUNDED_LAG_SAMPLES = 4
CLUTTER_PUSH_BOUNDED_LAG_CONFIRMATION_MARGIN = 0.004
# Runtime-only numerical graze tolerance / 仅执行期的数值轻擦容差
#
# Planning still forbids jaw-root occupancy overlap, so this does not make a
# root geom a legal pushing face. During the shove only, a sub-millimetre root
# contact with the selected blocker is treated as a numerical/light brush.
# Any deeper root contact, target contact, or contact with another blocker is
# still an immediate collision. Set to 0.0 for the previous strict behaviour.
# 规划阶段仍禁止夹爪根部进入障碍占用，因此根部不会成为合法推面。仅在推动
# 当前选中障碍时容许亚毫米级数值/轻微擦碰；更深接触、目标接触以及其他障碍
# 接触仍立即中止。设为 0.0 即恢复原严格行为。
CLUTTER_PUSH_ROOT_GRAZE_TOLERANCE = 0.0002
CLUTTER_MIN_BLOCKER_POINTS = 40
CLUTTER_LOCAL_CLEAR_ENABLED = True
CLUTTER_LOCAL_CLEAR_SHOVES = (0.035, 0.05, 0.07, 0.11, 0.16)
CLUTTER_LOCAL_CLEAR_KEEP_OUT = 0.018
# A local clear may make safe partial progress and then rescan instead of
# requiring one long IK trajectory to reach the final grasp clearance. The
# strict waypoint IK/contact guards still apply to every incremental shove.
CLUTTER_LOCAL_CLEAR_INCREMENTAL = True
CLUTTER_LOCAL_CLEAR_SINGLE_SHOVE_MAX = 0.035
CLUTTER_LOCAL_CLEAR_INCREMENTAL_MAX_SHOVE = 0.035
CLUTTER_LOCAL_CLEAR_MIN_GAP_PROGRESS = 0.012
CLUTTER_LOCAL_CLEAR_MAX_TARGET_LOSS = 0.35
CLUTTER_PLATFORM_KEEP_MARGIN = 0.012
CLUTTER_MIN_PUSH_TRAVEL = 0.012
CLUTTER_LOCAL_CLEAR_PLAN_ATTEMPTS = 3

# Adjacent large-blocker group push / 相邻大型障碍整体推动。
#
# Two observation-derived large blockers may be too close for the gripper to
# enter between them. In that case the planner treats them as one translating
# group, contacts only the taller member, and pushes from that member toward the
# other so force is transmitted through the pair. The normal platform, target,
# IK, geometry, live-contact and motor-effort guards remain active. Disable this
# switch to restore independent single-blocker planning.
# 两个大型障碍过近时，夹爪可能无法从中间进入。此时规划器将它们视为共同
# 平移的一组，只接触较高障碍，并沿“较高障碍 -> 另一障碍”方向传力。
# 平台边界、目标避让、IK、几何、实时接触和电机负载守卫均保持不变。
ADJACENT_GROUP_PUSH_ENABLED = True
ADJACENT_GROUP_PUSH_MAX_GAP = 0.018
ADJACENT_GROUP_PUSH_MIN_HEIGHT_RATIO = 0.50
ADJACENT_GROUP_PUSH_MIN_DIRECTION_COS = 0.999
# Stability-first mode: push exactly along the observed centre-to-centre force
# line. Angled alternatives can shear, rotate, or separate a touching pair.
# Wrist pitch and side-contact placement remain searchable; if the straight
# translation is unreachable, the group push is rejected safely.
# 稳定优先模式：只沿观测到的两物体中心传力线直推。斜推可能造成剪切、
# 旋转或分离，因此完全禁用；腕部俯仰和侧面接触点仍可搜索。若直推不可达，
# 则安全拒绝整组推动。
ADJACENT_GROUP_PUSH_DIRECTION_OFFSETS_DEG = (0.0,)
ADJACENT_GROUP_PUSH_SHOVES = (0.050, 0.080)
# The legacy segment cap remains available as an immediate rollback.  In broad
# root-contact mode, the planner may instead use the exact observation-derived
# distance needed to move every coupled blocker outside the target workspace.
# The long-stroke ceiling is a robot/platform safety limit, not a commanded
# distance: the command still comes from ``required_group_workspace_exit_distance``.
#
# 旧的分段上限保留为即时回退。在根部宽面推动模式下，规划器可以改用观测
# 几何算出的精确距离，把整组障碍全部移出目标工作区。长行程上限只是机械臂
# 和平台的安全边界，不是固定推动指令；实际指令仍由
# ``required_group_workspace_exit_distance`` 在线计算。
ADJACENT_GROUP_PUSH_MAX_SEGMENT = 0.050
ADJACENT_GROUP_PUSH_LONG_STROKE_ENABLED = True
ADJACENT_GROUP_PUSH_LONG_STROKE_MAX = 0.130
# Solve an intermediate IK waypoint at least every 25 mm while keeping one
# continuous contact episode. Endpoint-only joint interpolation can bow away
# from the intended Cartesian line over a 100+ mm stroke.
# 长推过程中至少每 25 mm 求解一个中间 IK 路点，并保持一次连续接触。
# 只连接首末关节角会让 100 mm 以上轨迹偏离期望笛卡尔直线。
ADJACENT_GROUP_PUSH_LONG_STROKE_WAYPOINT_STEP = 0.025
# Long paths receive one full robot/target/blocker geometry audit at least every
# occupancy voxel.  This prevents a 110 mm motion from being accepted using
# only the seven samples intended for a short shove.
# 长路径至少每个占用体素执行一次完整的机器人/目标/障碍几何检查，避免
# 约 110 mm 的轨迹仍只用短推动时期的七个采样点。
ADJACENT_GROUP_PUSH_LONG_STROKE_SAMPLE_STEP = 0.004
ADJACENT_GROUP_PUSH_MIN_TARGET_GAP = 0.006
# Contact near the taller member's vertical side centre to reduce tipping
# moment. The maximum keeps the push point below the observed top even for a
# tall blocker. / 在较高障碍的竖直侧面中心附近接触，以减小倾倒力矩；
# 高度上限确保高障碍上的推点也保持在观测顶面以下。
ADJACENT_GROUP_PUSH_CONTACT_HEIGHT_FRACTION = 0.55
ADJACENT_GROUP_PUSH_CONTACT_HEIGHT_MAX = 0.065
# No unplanned root graze is tolerated.  In ``fixed_root`` mode the selected
# fixed root face is an explicitly planned contact, while every other root/pad
# remains forbidden.  The unload tolerance below applies only after motion has
# stopped. / 不容许非计划的根部擦碰；在 ``fixed_root`` 模式下，仅选定的
# 固定根部宽面属于计划接触，其余根部和垫片仍被禁止。下方卸载容差只在
# 物体停止后生效。
ADJACENT_GROUP_PUSH_ROOT_GRAZE_TOLERANCE = 0.0
# After a group push, the moved blocker can remain in numerical contact with
# either gripper root. Only the short reverse-unload phase may tolerate this
# near-zero contact; normal retreat immediately returns to strict collision
# checking. / 整组推动后，已移动障碍可能与任一夹爪根部保持数值级接触。
# 仅短暂反向卸载阶段允许该接触，正常退让随即恢复严格碰撞检查。
ADJACENT_GROUP_UNLOAD_ROOT_GRAZE_TOLERANCE = 0.0002
# A long group push must unload near its endpoint. Reversing to the original
# contact/pre-contact poses would retrace the complete 100+ mm stroke toward
# the target workspace. The local reverse removes normal load, then a local
# vertical lift clears the moved blocker before strict HOME retreat.
# 长行程整组推动必须在终点附近卸力。若退回原始接触/预接触位姿，就会沿
# 100 mm 以上的完整推动路径朝目标工作区回扫。先局部反向释放法向载荷，
# 再在终点附近竖直抬高，最后才严格返回 HOME。
ADJACENT_GROUP_ENDPOINT_UNLOAD_ENABLED = True
ADJACENT_GROUP_ENDPOINT_UNLOAD_REVERSE_DISTANCE = 0.006
ADJACENT_GROUP_ENDPOINT_UNLOAD_LIFT = 0.045
ADJACENT_GROUP_ENDPOINT_UNLOAD_PATH_SAMPLES = 9
# The pad may advance at most one occupancy voxel before motor effort must
# confirm that the contacted group is sliding. Planning checks the same lag
# envelope. / 夹垫最多先进一个占用体素，之后必须由电机努力量
# 确认整组已滑动；规划与执行使用同一滞后上限。
ADJACENT_GROUP_PUSH_MAX_UNCONFIRMED_TRAVEL = 0.004
# The broad root face must confirm planned contact shortly after crossing the
# observed face estimate. This is a generic group-push margin, not a remnant of
# the removed vertical dual-tip controller.
# 宽根部推面越过观测受力面后应尽快确认计划接触；这是通用整组推动余量，
# 与已移除的竖直双爪尖控制器无关。
ADJACENT_GROUP_PUSH_CONTACT_DEADLINE_MARGIN = 0.002
# ``run_joint_path`` clamps its low-resistance confirmation distance to this
# per-plan bound. This keeps the low-resistance branch reachable before the
# confirmation guard fires, while still requiring actual pad progress and an
# effort reading below the static-loading threshold.
# ``run_joint_path`` 会把低阻力确认距离限制在该规划的未确认行程内，使
# “低阻力滑动”分支能在中止门限之前到达；它仍要求夹垫真实前进，且电机
# 努力量保持在静摩擦加载门限以下。
# Lower-rate, lower-force execution for coupled bodies. A 12 N probe launched
# the contact member before the pair could translate together, so group motion
# uses a fine command ramp and stops at 30 N for an observation-driven rescan.
# 双物体耦合推动采用更细的控制斜坡；12 N 探测会先弹走直接接触物体，
# 当前实验将整组上限提高到 30 N，并继续依赖细进给、接触守卫和推后重扫
# 限制意外运动。
ADJACENT_GROUP_PUSH_START_ADVANCE = 0.02
ADJACENT_GROUP_PUSH_MIN_ADVANCE = 0.005
ADJACENT_GROUP_PUSH_CONTACT_ADVANCE = 0.01
# Historical simulator-contact threshold; runtime now uses the observable
# effort-residual threshold above. / 历史仿真接触力门限；运行时现使用上方
# 可观测努力量残差门限。
ADJACENT_GROUP_PUSH_FORCE_ABORT_THRESHOLD = 30.0

# Observation-limited occupancy used by grasp, push, and relocation planning.
# Raw AABBs remain available for diagnostics and rollback compatibility.
ROBUST_OBJECT_OCCUPANCY = True
OCCUPANCY_VOXEL_SIZE = 0.004
OCCUPANCY_ROBUST_PERCENTILES = (5.0, 95.0)
OCCUPANCY_CENTER_SPREAD_LIMIT = 0.015
# Per-view visible-surface medians move naturally when opposite object faces
# become visible. Treat the absolute limit as a floor and scale the effective
# limit with the fused XY OBB half-diagonal.
OCCUPANCY_CENTER_SPREAD_RELATIVE_LIMIT = 0.85
OCCUPANCY_MIN_POINTS = 40

# Independent rollback switches for this end-to-end optimization batch.
SIDE_CENTER_GRASP_RANKING = True
BLOCKER_RELOCATION_ENABLED = True
GRASPNET_SESSION_CACHE = True
# Observation-driven clear-action selector. Disable this switch to restore the
# previous fixed order (local push first, relocation only as fallback).
SIZE_AWARE_CLEAR_ACTIONS = True
TARGET_SEARCH_CLEAR_ENABLED = True
# In target-search mode, honour the observation-only size/stability assessment
# instead of unconditionally forcing a reveal push. This lets a graspable
# neighbour be relocated before attempting to push a mutually blocked occluder.
# 目标搜索阶段遵守观测尺寸/稳定性评估，不再无条件“先推”。
# 关闭该开关即可恢复旧的 target-search 强制推动顺序。
TARGET_SEARCH_RESPECT_SIZE_AWARE_ACTION = True
# Survey-gated fallback. After the coverage-driven survey, a broad, push-stable
# occluder may use conservative raw observed bounds even when cross-view surface
# medians remain inconsistent. This also covers a target first discovered by
# that survey; ordinary target-visible clearing still requires confident OBBs.
# 仅对已完成环境普查的场景生效：宽底大型遮挡物可用原始观测边界
# 保守规划，包括普查后刚发现目标的情况。普通可见目标仍使用原 OBB 信心门限。
TARGET_SEARCH_CONSERVATIVE_PUSH_ENABLED = True
TARGET_SEARCH_CONSERVATIVE_PUSH_MIN_VIEWS = 2
TARGET_SEARCH_CONSERVATIVE_PUSH_MIN_POINTS = 200
# Rollback switch for the bounded survey proxy. Set to False to restore the
# former unbounded raw-XY envelope without reverting files.
# 有界普查代理的快速回退开关。设为 False 可恢复旧版无限制 raw XY 包络。
TARGET_SEARCH_BOUNDED_CONSERVATIVE_XY = True
# The survey fallback may retain raw Z so a top-only observation does not
# underestimate blocker height. XY planning is different: isolated or
# cross-object segmentation points must not expand one blocker across the
# target workspace. Bound each XY side to the robust observed footprint plus
# at most two occupancy voxels.
# 普查回退继续保留 raw Z，避免只看到顶面时低估障碍高度；XY 规划则将每一边
# 限制在稳健观测足迹外最多两个体素，防止孤立点或相邻物体串扰把一个障碍
# 错误扩张进目标工作区。
TARGET_SEARCH_CONSERVATIVE_XY_MARGIN_VOXELS = 2.0
# A surveyed tall blocker may require the pad slightly above mid-height so the
# jaw roots clear its observed top edge. The value remains below the top face
# and is used only by the conservative raw-bounds branch.
# 对已普查的高障碍，夹垫提高到观测高度的 60% 以让夹爪根部
# 越过顶部边缘；仅保守 raw-bounds 分支使用。
TARGET_SEARCH_CONSERVATIVE_PUSH_CONTACT_FRACTION = 0.60
TARGET_SEARCH_CONSERVATIVE_PUSH_CONTACT_MAX = 0.065
# Pre-execution scan-motion safety. The planner checks interpolated robot
# collision geometry against RGB-D voxel occupancy; the live contact guard
# remains enabled as a second layer.
ACTIVE_VIEW_PATH_OCCUPANCY_GUARD = True
ACTIVE_VIEW_PATH_SAMPLE_STEP = 0.035
ACTIVE_VIEW_PATH_OCCUPANCY_MARGIN = 0.002
# The relocation planner already used 75 mm as its mechanical width limit.
# Keep the action selector tied to that same robot capability rather than to a
# benchmark case name or simulator object type.
BLOCKER_MAX_GRASP_WIDTH = 0.075
BLOCKER_GRASP_WIDTH_MARGIN = 0.90
BLOCKER_SMALL_EXTENT_RATIO = 0.60
BLOCKER_PUSH_STABILITY_MIN = 0.45
# Only after the hidden-target environment survey has completed, raw RGB-D
# bounds may use this lower width/height ratio. The observed object must still
# satisfy the source-view and point-count gates, and every member of a proposed
# group push is checked independently. Normal visible-target pushing remains at
# BLOCKER_PUSH_STABILITY_MIN.
# 仅在隐藏目标环境普查完成后，原始 RGB-D 边界才可使用这个较低宽高比。
# 物体仍需满足来源视角数和点数门控；整体推动的每个成员都要单独通过。
# 常规可见目标清障继续使用 BLOCKER_PUSH_STABILITY_MIN。
TARGET_SEARCH_CONSERVATIVE_PUSH_STABILITY_MIN = 0.33
# Large/tall blockers may fit between the pads but have poor rotational
# stability. Keep relocation for compact objects only; False restores the
# legacy tall-graspable relocation preference.
# 大/高障碍即使夹口宽度足够，双指搬运的抗倾覆能力仍不足；仅搬移紧凑物体。
BLOCKER_RELOCATION_COMPACT_ONLY = True
BLOCKER_REVEAL_SHOVES = (0.035, 0.050)
# Reachability search for target-reveal pushes. Directions remain inside the
# camera-facing half-plane, contact points remain on the observed upstream
# face, and every accepted chain still uses the normal 8 mm IK/geometry guards.
# 揭露推动的可达性搜索：方向只在朝向相机的安全半平面内展开，
# 接触点保持在观测近侧面上，所有候选仍必须通过 8 mm IK 和几何守卫。
BLOCKER_REVEAL_DIRECTION_STEP_DEG = 15.0
BLOCKER_REVEAL_DIRECTION_MAX_DEG = 75.0
# Centre, half-edge and edge contacts mirror the proven local-push contact
# family. At +/-1 the planner adds the configured pad overhang, keeping pad
# overlap while moving the thicker jaw root outside the observed side face.
# 中心、半边缘和完整边缘接触与普通局部推动共用同一几何意义。
BLOCKER_REVEAL_LATERAL_FRACTIONS = (0.0, -0.5, 0.5, -1.0, 1.0)
BLOCKER_REVEAL_CONTACT_HEIGHT_FRACTIONS = (0.50, 0.35, 0.65)
BLOCKER_REVEAL_TILT_DEGREES = (0, 30, 60, 90)
BLOCKER_REVEAL_MAX_IK_CONFIGURATIONS = 192
BLOCKER_REVEAL_MAX_FEASIBLE_CANDIDATES = 8
BLOCKER_RELOCATION_MIN_CONFIDENCE = 0.45
# Relocation approach/transit geometry / 障碍搬移接近与搬运几何。
# A 20 mm guarded stand-off remains outside the observed side-grasp point while
# avoiding the unreachable 55 mm vertical pose. Transit height is computed so
# the carried blocker's observed top clears all other occupancies by 15 mm.
BLOCKER_RELOCATION_APPROACH_DZ = 0.010
BLOCKER_RELOCATION_MIN_LIFT = 0.025
BLOCKER_RELOCATION_TOP_CLEARANCE = 0.015
BLOCKER_RELOCATION_JAW_OFFSETS_DEG = (0, -15, 15, -30, 30)
# Carried blockers need slower joint interpolation than an empty gripper.
# 搬运受夹物体时使用更细的关节步长，并在各段末端短暂力控稳定。
BLOCKER_RELOCATION_MOVE_STEP = 0.002
BLOCKER_RELOCATION_HOLD_STEPS = 80
# Lower beyond the nominal support pose; contact/current feedback stops the
# descent as soon as the carried blocker seats on the known platform.
# 名义放置高度下方的搜索余量；障碍接触平台后由接触/电流反馈立即停止。
BLOCKER_RELOCATION_PLACE_SEAT_DZ = 0.010
# Stop force closure as soon as bilateral contact is stable instead of
# squeezing a tall blocker for the full generic CLOSE_STEPS interval.
# 双侧夹垫接触连续稳定后立即停止闭合，避免高障碍被持续挤出夹口。
BLOCKER_RELOCATION_BILATERAL_STABLE_STEPS = 5
GEOMETRIC_PREGRASP_MAX_ERR = 0.018
GEOMETRIC_GRASP_MAX_ERR = 0.014
IK_MULTI_SEED_PERTURBATION_DEG = 15.0
IK_MULTI_SEED_REFINE_CANDIDATES = 12
SIDE_CENTER_DEADZONE = 0.25
SIDE_CENTER_WEIGHT = 0.025

# One-shot grasp preflight / 一次抓取预检
#
# Before any real close motion, use only the fused target cloud and robot
# forward kinematics to verify that the open approach is clear and that jaw
# closure can form bilateral pad support before either finger root hits target.
# 在真实闭合前，仅使用融合目标点云和机器人正运动学，验证张开夹爪的
# 接近路径不碰目标，并且闭合过程能在指根碰撞前形成双侧夹垫支撑。
# Set this one switch to False to restore the legacy fully-closed pad proxy.
# 将此开关设为 False 即可恢复旧的“完全闭合夹垫代理”逻辑。
ONE_SHOT_GRASP_PREFLIGHT = True
GRASP_PREFLIGHT_PATH_SAMPLES = 12
GRASP_PREFLIGHT_CLOSURE_SAMPLES = 33
GRASP_PREFLIGHT_PATH_MARGIN = 0.0010
GRASP_PREFLIGHT_ROOT_MARGIN = 0.0010
GRASP_PREFLIGHT_WIDTH_TOLERANCE = 0.0040
GRASP_PREFLIGHT_MAX_TARGET_SHIFT = 0.018
GRASP_PREFLIGHT_MIN_PAD_POINTS = 1
GRASP_PREFLIGHT_SHIFT_WEIGHT = 0.50
GRASP_PREFLIGHT_GEOMS = (
    "fixed_pad_col",
    "moving_pad_col",
    "fixed_root_col",
    "moving_root_col",
)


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

# Extra outward offset for the pre-close gripper pose. This gives the fixed pad
# a small kinematic clearance so the robot can descend without touching the
# target before the close stage begins.
PRECLOSE_CLEARANCE = 0.003

# Safety gate before the gripper starts closing. MuJoCo can report micron-scale
# negative distances while the pad is numerically resting at the planned target
# boundary. Permit at most 0.25 mm of penetration so this solver noise is not
# treated like an impact; deeper contact remains a hard candidate failure.
# Input/output units are meters, matching ``mujoco.MjContact.dist``.
PRECLOSE_COLLISION_DISTANCE = -0.00025

SEARCH_CANDIDATES = 48
SELECTION_MODE = "physical"
OBSERVE_STEPS = 220
HOLD_SECONDS = 30.0

# Candidate ranking before physical execution. GraspNet sometimes puts visually
# plausible but edge-biased grasps first; these terms are a center-first soft
# constraint that prefers grasps whose predicted center is close to the observed
# target cloud center. Physical feasibility and stable lift still dominate; this
# never hard-filters off-center grasps, so narrow or irregular objects can still
# use reachable edge-biased candidates when needed.
RANK_CANDIDATES_BY_STABILITY = True
CANDIDATE_CENTER_WEIGHT = 0.015
CANDIDATE_CENTER_DEADZONE = 0.25
CANDIDATE_Z_CENTER_WEIGHT = 0.002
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
# RGB-D runs may use a target-size-aware lift requirement: the object must rise
# by its observed height plus clearance, bounded by the floor and legacy cap.
# This avoids classifying a stable 4-5 cm cube lift as failure merely because a
# fixed-orientation arm cannot follow the old 14 cm Cartesian lift target.
SUCCESS_MIN_LIFT = 0.055
SUCCESS_MIN_LIFT_FLOOR = 0.035
SUCCESS_LIFT_CLEARANCE = 0.015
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
