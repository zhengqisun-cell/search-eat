"""Tunable parameters for the 07 GraspNet grasp demo.

Edit constants here to tune observation, grasp execution, and live GUI overlays
without touching the controller logic. Model-derived ids still belong in the
runtime scripts because they require a loaded MuJoCo model.
"""

# =============================================================================
# 1. Platform geometry
# =============================================================================

PLAT_TOP = 0.05
# Robot-reachable search envelope, not a platform-geometry prior.  Online NBV
# discovers the platform support and boundary from RGB-D pixels carrying the
# platform geom id.  ``PLATFORM_*`` is initialized to this envelope and is
# narrowed to observation-derived bounds only after boundary closure.
# 机械臂可达搜索包络，不是平台几何先验。NBV 仅根据平台 geom-id
# 像素的 RGB-D 点云探索平台边界；边界闭合后才把运行时操作范围
# 收紧为观测推导的平台范围。
WORKPLANE_DISCOVERY_X_RANGE = (-0.02, 0.48)
WORKPLANE_DISCOVERY_Y_RANGE = (-0.36, 0.36)
# Compatibility placeholders for modules imported outside ``workflow.run``.
# Production startup immediately replaces them with the reach envelope, then
# with observation-derived bounds after boundary closure. They are never used
# as online platform knowledge. / 仅供脱离主流程的旧调用者兼容；
# 生产流程启动时立即换成可达探索包络，边界闭合后再换成
# 观测推导边界，绝不作为在线平台先验。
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

# Every RGB-D stage uses the RealSense D435 depth-camera field of view. MuJoCo
# exposes vertical FOV only, so the 58-degree value is paired with a 1.72:1 render
# aspect to approximate the D435's nominal 87 x 58 degree depth view. The image
# is downsampled below; downsampling changes point density, not field of view.
# 所有 RGB-D 阶段统一使用 RealSense D435 深度相机视场。MuJoCo 只提供
# 垂直视场参数，因此使用 58 度垂直视场和 1.72:1 画幅近似 D435 标称的
# 87 x 58 度视野。下方分辨率经过降采样，只改变点密度，不改变视场。
RGBD_CAMERA_FOVY = 58.0
# Backward-compatible planner name; it must remain identical to the capture FOV.
# 保留旧规划器变量名，但必须与真实采集视场完全一致。
ENVIRONMENT_SCAN_FOVY = RGBD_CAMERA_FOVY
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
PLATFORM_BOUNDARY_DISCOVERY_ENABLED = True
PLATFORM_BOUNDARY_MIN_POINTS = 40
PLATFORM_BOUNDARY_MIN_VIEWS = 1
# An incomplete boundary may be completed only from repeated RGB-D evidence.
# Short collinear support-to-outside transitions are merged into convex-polygon
# edge lines; all edges must close consistently. The legacy conservative inner
# rectangle remains only as a sparse-evidence fallback. Simulator platform
# pose/size is never an input.
# 边界不完整时，只能使用多视角 RGB-D 证据推测。共线的短“支撑到外部”
# 片段会合并为凸多边形边线，且所有边必须一致闭合；旧的保守内接矩形只作
# 稀疏证据回退。该过程不读取仿真平台位姿或尺寸。
PLATFORM_BOUNDARY_INFERENCE_ENABLED = True
PLATFORM_BOUNDARY_INFERENCE_MIN_VIEWS = 3
PLATFORM_BOUNDARY_INFERENCE_MIN_EDGE_CELLS = 3
PLATFORM_BOUNDARY_INFERENCE_MIN_CONFIDENCE = 0.78
# If only a short frontier remains, two independent views are enough to use
# the conservative inner-boundary hypothesis. This changes only the boundary
# evidence gate; target-sized unattributed regions still force more NBV scans.
# 当只剩少量边界 frontier 时，两个独立视角即可接受保守内边界。
# 该优化只影响平台边界门；未归属目标区域仍会强制继续 NBV。
PLATFORM_BOUNDARY_INFERENCE_NEAR_COMPLETE_MIN_VIEWS = 2
PLATFORM_BOUNDARY_INFERENCE_NEAR_COMPLETE_MAX_OPEN_RATIO = 0.10
PLATFORM_PLANE_BIN_SIZE = 0.003
PLATFORM_PROJECTION_DEPTH_TOLERANCE = 0.004
# RGB-D platform continuation at the image boundary. An edge is considered
# open only when platform-plane pixels occur in both the outer band and the
# adjacent inner band; a depth jump to background therefore contributes no
# exploration evidence.
# RGB-D 图像边缘的平台延续证据。只有外侧边带及其相邻内侧边带都出现台面
# 平面点时，才认为该方向仍有平台；跳变到背景时不会产生探索奖励。
WORKPLANE_EDGE_BAND_PIXELS = 6
WORKPLANE_EDGE_MIN_CONTINUOUS_RAYS = 4

# Observation-driven global next-best-view exploration. Production scanning
# uses online candidates; fixed env_* views are not controlled by a hidden
# feature flag here.
# 基于当前未知区域在线生成全局补扫视角；生产扫描不再由
# 此处的隐藏开关切换到固定 env_* 视角。
GLOBAL_COVERAGE_NBV_ENABLED = True
GLOBAL_VIEW_MAX_VIEWS = 6
# A D435-like vertical FOV needs more viewpoints than the wide synthetic
# survey camera, but only after candidate ranking actively favours distinct
# camera rays and unresolved platform edges.  The wide-camera production
# budget remains unchanged.
# D435 类窄纵向视场需要更多观察位姿，但前提是排序会主动选择不同视线并
# 指向未闭合平台边界；宽视场生产配置仍保持原来的 6 次预算。
GLOBAL_VIEW_NARROW_FOVY_THRESHOLD = 75.0
GLOBAL_VIEW_NARROW_MAX_VIEWS = 12
GLOBAL_VIEW_NARROW_CELL_GAIN_REFERENCE = 32
GLOBAL_VIEW_NARROW_POSITION_DIVERSITY_REFERENCE = 0.12
GLOBAL_VIEW_NARROW_AXIS_DIVERSITY_DEGREES = 35.0
GLOBAL_VIEW_NARROW_MIN_JOINT_STEP = 0.16
GLOBAL_VIEW_NARROW_ABSOLUTE_GAIN_WEIGHT = 0.18
GLOBAL_VIEW_NARROW_BOUNDARY_WEIGHT = 0.28
GLOBAL_VIEW_NARROW_DIVERSITY_WEIGHT = 0.22
GLOBAL_VIEW_NARROW_SMALL_STEP_PENALTY = 0.18
# A short observed segment represents its whole polygon edge. Candidates whose
# selected frontier still lies on that confirmed support line receive a soft
# rank penalty, leaving routes toward unobserved edges first without changing
# IK or collision feasibility. / 一小段已观测边缘代表整条多边形边；仍沿该
# 直线补扫的候选只会被降权，IK 与碰撞可行性保持不变。
GLOBAL_VIEW_CONFIRMED_EDGE_REVISIT_WEIGHT = 0.22
GLOBAL_VIEW_MIN_EXPECTED_GAIN = 0.02
GLOBAL_VIEW_MIN_REAL_CELL_GAIN = 3
GLOBAL_VIEW_LOW_GAIN_PATIENCE = 2
# Preferred fraction of currently observable free platform that must be seen.
# Reliable obstacle footprints are removed from the denominator; their shadows
# are not. The legacy name remains as a compatibility alias for external tools.
# 已确认的障碍占地从可扫描自由台面分母中扣除，但障碍后方阴影不扣除。
GLOBAL_FREE_SPACE_COVERAGE_GOAL = 0.80
GLOBAL_ACCOUNTED_COVERAGE_GOAL = GLOBAL_FREE_SPACE_COVERAGE_GOAL
GLOBAL_MIN_DISTINCT_VIEWS = 3
GLOBAL_FRONTIER_MIN_CELLS = 3
GLOBAL_CANDIDATE_MAX_FRONTIERS = 3
GLOBAL_CANDIDATE_MAX_IK = 24
GLOBAL_VIEW_IK_POSITION_ERROR = 0.030
GLOBAL_VIEW_IK_ANGULAR_ERROR = 0.22
GLOBAL_VIEW_REPEAT_JOINT_DISTANCE = 0.10
# Default hard gate used by generic path checks. Dynamic NBV may use the lower
# exploration-specific threshold below, but only at its explicit routing seam.
# 通用路径检查保留原有的 230 mm 硬门控。动态 NBV 只能在自己的
# 路由接口处显式使用下方更低的探索阈值，不得全局放宽。
GLOBAL_VIEW_UNKNOWN_PATH_SAFE_Z = 0.23
GLOBAL_VIEW_DYNAMIC_UNKNOWN_PATH_SAFE_Z = 0.16
# A scan may start just inside the conservative observation margin while still
# having positive physical clearance. NBV may leave such a state only along a
# monotonically increasing-clearance path whose endpoint regains the full
# margin. This is not a collision tolerance and never permits penetration.
# 扫描起点可能仅欠少少量保守观测余量，但仍有正物理净空。NBV 只能
# 沿净空单调增加且终点恢复完整余量的路线离开，绝不允许穿透。
GLOBAL_VIEW_START_MARGIN_ESCAPE_MAX_DEBT = 0.001
# Deterministic NBV work budgets. Recording, logging, or temporary CPU load may
# make one decision slower, but must not change which candidates are inspected.
# The wall-clock watchdog is deliberately much larger than a normal decision
# and exists only to escape a stuck dependency, not to divide normal work.
#
# 确定性 NBV 工作预算。录像、日志或短时 CPU 负载只能让决策变慢，
# 不得改变被检查的候选集。墙钟看门狗远大于正常规划耗时，
# 只用于退出异常卡死，不参与正常工作量分配。
GLOBAL_VIEW_CARTESIAN_CANDIDATE_BUDGET = 24
GLOBAL_VIEW_JOINT_CANDIDATE_BUDGET = 48
# Candidate generation is comparatively cheap; full whole-arm route audits are
# not. Rank every generated endpoint with IK/FK, frustum, LOS, and expected gain,
# then spend exact collision/known-free checks only on these deterministic
# shortlists. This changes planner work, never the final route safety contract.
#
# 候选生成相对便宜，整机路线扫掠审计则很昂贵。先用 IK/FK、视锥、
# LOS 和预期收益对所有终点排序，再只对以下确定性短名单执行
# 精确碰撞/已知自由空间检查。它只改变规划工作量，不改变最终路线的安全契约。
GLOBAL_VIEW_CARTESIAN_ROUTE_AUDIT_BUDGET = 16
GLOBAL_VIEW_JOINT_ROUTE_AUDIT_BUDGET = 32
GLOBAL_VIEW_PLANNING_WATCHDOG_SECONDS = 300.0
# Observation-constrained joint-space candidates do not request a fixed 6-D
# camera pose. They perturb the current or previously verified safe arm state,
# align only the optical axis with an unresolved RGB-D frontier, and let FK
# image gain plus the existing whole-arm/pad route guard select the endpoint.
# Only the best endpoints consume route checks, keeping the work deterministic.
#
# 观察约束关节候选不要求固定的 6D 相机位姿。它在当前或历史
# 已验证安全关节状态附近发散，只对齐光轴与实时 RGB-D frontier；
# 最终由 FK 图像收益与现有整机/夹垫路线守卫决定。只有高价值终点
# 消耗路线检查预算，因此工作量可复现。
GLOBAL_VIEW_OBSERVATION_JOINT_RADIUS = 0.28
GLOBAL_VIEW_OBSERVATION_JOINT_SEED_STEP = 0.14
GLOBAL_VIEW_OBSERVATION_JOINT_MAX_ANCHORS = 3
GLOBAL_VIEW_OBSERVATION_JOINT_ROUTE_BUDGET = 16
# Fingertip pad geoms are calibrated collision proxies for the real fingertip
# occupancy. They must participate in NBV route planning and runtime scan
# guards even though no separate pad part exists on the physical SO-101.
# Keep this tuple as an emergency rollback switch only; adding geom names here
# restores the former scan-only collision bypass.
# 夹垫 geom 是经过标定的爪尖占用碰撞代理。虽然真实 SO-101 上没有独立
# 夹垫零件，NBV 路径规划和扫描执行守卫仍必须检查它们。此空元组仅作为
# 紧急回退开关保留；重新填入 geom 名称即可恢复旧的扫描期绕过行为。
GLOBAL_VIEW_IGNORED_PROXY_GEOMS: tuple[str, ...] = ()
# Measured-joint scan execution / 实测关节扫描执行
#
# NBV routes are collision-checked in joint space, so their physical execution
# must remain close to the checked command polyline. Build interpolation targets
# at 1/3/5 mrad according to segment length, while the measured-joint lead
# limiter still caps every issued arm command below 1 mrad. Stop issuing new
# samples while any arm joint exceeds the tracking gate, and keep a bounded
# no-progress wait so a stalled servo cannot hang the episode.
# On contact or timeout, replay the measured joint history in reverse instead
# of drawing a new straight-line shortcut through clutter.
# NBV 路线在关节空间中完成碰撞检查，因此真实执行必须贴近已检查
# 的指令折线。根据线段长度以 1/3/5 毫弧度生成插值目标，
# 但每次真实发出的机械臂指令仍由实测关节超前包络限制在
# 1 毫弧度以内。误差超限时暂停新采样，并用有界的无进展
# 等待防止卡死。接触或超时后倒放
# 实测关节历史，不生成可能穿过障碍的新直线回撤路径。
GLOBAL_VIEW_MOVE_STEP = 0.001
GLOBAL_VIEW_MOVE_STEP_MEDIUM = 0.003
GLOBAL_VIEW_MOVE_STEP_COARSE = 0.005
GLOBAL_VIEW_MOVE_MEDIUM_DISTANCE = 0.20
GLOBAL_VIEW_MOVE_COARSE_DISTANCE = 0.80
# Observation-certified fast scan motion / 观测认证的快速扫描运动
#
# A long scan transfer may use a wider measured-joint lead envelope only when
# the complete robot route remains collision-free after every RGB-D occupancy
# is expanded to a 20 mm total clearance.  Runtime contact guards and measured
# retracing remain enabled.  Set the fast tracking limit equal to
# ``ARM_PATH_TRACKING_MAX`` to disable the speed-up without changing routing.
# 只有长距离扫描转移在将每个 RGB-D 占用扩张到 20 mm 总净空后，
# 整机路径仍无碰撞，才允许使用更大的实测关节超前包络。
# 运行期接触守卫与实测轨迹回放始终保留。将快速门限设为
# ``ARM_PATH_TRACKING_MAX`` 即可不改路线地禁用加速。
GLOBAL_VIEW_FAST_CLEARANCE_MARGIN = 0.020
GLOBAL_VIEW_FAST_MIN_JOINT_DISTANCE = 0.15
GLOBAL_VIEW_FAST_TRACKING_MAX = 0.002
# Shared free-space arm tracking contract / 共享的自由空间机械臂跟踪约定
#
# NBV, push approach, and pre-contact push motion all follow collision-checked
# joint polylines before declared object contact. They therefore use one gate,
# one local wait budget, and one recovery policy instead of three identical
# threshold families. Confirmed contact retains its separate 3 mrad authority.
# NBV、推动接近和接触前推动都在自由空间跟随已检查的关节折线，
# 因此共用一组门限、局部等待预算和恢复策略。确认接触后仍保留
# 独立的 3 mrad 权限。
ARM_PATH_TRACKING_MAX = 0.001
ARM_PATH_TRACKING_WAIT_STEPS = 250
ARM_PATH_TRACKING_RELAX_ERROR = True
# One route can contain many individually recoverable command samples.  Bound
# their accumulated waits as deterministic work, so a sequence of local waits
# cannot reset forever and turn one low-value NBV move into several minutes.
# This does not relax the 1 mrad tracking gate or skip checked path samples.
# 一条路线可以包含很多单独可恢复的指令采样点。这里对累计等待量
# 设置确定性工作预算，避免局部计数不断清零，使一个低价值 NBV 动作
# 耗时数分钟。该预算不放宽 1 毫弧度跟踪门限，也不跳过路径点。
GLOBAL_VIEW_PATH_TRACKING_TOTAL_WAIT_STEPS = 6000
# A limited command that still approaches its current interpolation target is
# normal servo following, not a wait. Only reductions smaller than this value
# count as no progress. / 受限指令只要仍在接近当前目标，
# 就属于正常伺服跟随，不计为等待；误差减少小于该值才算无进展。
GLOBAL_VIEW_PROGRESS_EPSILON = 1e-8
# Shared measured-path hysteresis / 共享实测路径滞回
#
# The 1 mrad gate remains the hard acceptance boundary. Commands use only 80%
# of that lead while recovering, and a blocked path resumes below 90%. This
# margin prevents floating-point values infinitesimally above 1 mrad from
# waiting forever at the exact clipping boundary. Set both ratios to 1.0 to
# restore the previous edge-clipping behaviour.
# 1 毫弧度仍是硬接受门限。恢复时指令最多超前门限的 80%，误差
# 降到 90% 以下才继续路径。这个余量避免浮点值略高于 1 毫弧度时
# 永久卡在裁剪边界。两个比例都设为 1.0 即恢复旧行为。
PATH_TRACKING_RECOVERY_LEAD_RATIO = 0.80
PATH_TRACKING_RESUME_RATIO = 0.90
# Arm gravity feed-forward / 机械臂重力前馈
#
# The SO-101 position servos otherwise need a steady joint-angle error to
# produce the torque that holds the arm against gravity.  That physical servo
# residual can sit exactly on the 1 mrad path-tracking gate and make a healthy
# collision-checked path look stalled.  During guarded push-path execution,
# apply MuJoCo's current bias force to the five arm joints for one simulation
# step, then restore qfrc_applied immediately.  At the deliberately low path
# speeds used here qfrc_bias is gravity-dominated; the ratio remains explicit
# so real-hardware calibration can replace this simulator feed-forward.
#
# SO-101 位置伺服器若单独承受重力，必须保留一小段关节角误差才能
# 产生托住机械臂的力矩。这个正常稳态残差可能恰好卡在 1 mrad 路径
# 跟踪门限附近，导致已通过碰撞检查的路径被误判为卡死。因此在受守卫
# 的推动路径执行中，每个仿真步临时向前五个机械臂关节施加当前
# MuJoCo bias 力，然后立即恢复 qfrc_applied。当前路径速度很低，
# qfrc_bias 中以重力项为主；显式比例参数便于未来用真机标定替换。
ARM_PATH_GRAVITY_COMPENSATION_ENABLED = True
ARM_PATH_GRAVITY_COMPENSATION_RATIO = 1.0
GLOBAL_VIEW_RETRACE_ON_INTERRUPT = True
GLOBAL_VIEW_HISTORY_MIN_JOINT_DELTA = 0.0005
GLOBAL_VIEW_ROUTE_COST_WEIGHT = 0.08
# Compare a small bounded set of safe target-search routes before committing.
# This keeps route planning deterministic while preventing the current anchor
# from making the first merely-safe, low-value prefix win by accident.
# 在最高阴影层内有界比较少量安全路线，避免当前锚点让第一条“勉强安全”
# 的低收益前缀偶然胜出。
TARGET_SEARCH_SAFE_ROUTE_COMPARE_LIMIT = 4
# Bound attempted candidates as well as successful routes. Without this second
# budget, a difficult shadow tier can reject hundreds of candidates while never
# reaching the successful-route limit above. The count is deterministic, so
# recording overhead and host load cannot alter the decision.
# 除安全路线比较数外，也限制完整检查的候选数。否则困难阴影层可能连续
# 拒绝大量候选，却永远达不到上面的“成功路线数”门槛。该预算按工作量计数，
# 不受录像开销或主机负载影响。
TARGET_SEARCH_SAFE_ROUTE_ATTEMPT_LIMIT = 8
GLOBAL_VIEW_START_EXIT_CELL_MARGIN = 2
GLOBAL_VIEW_EXPLORATORY_DESCENT_GEOMS = (
    "wrist",
    "gripper",
    "fixed_root_col",
    "fixed_pad_col",
    "moving_pad_col",
)
GLOBAL_VIEW_EXPLORATORY_DESCENT_MIN_FRACTION = 0.70

# SO-101 safe-roadmap receding-horizon exploration. These settings govern the
# sole production NBV route implementation.
# SO-101 安全路线图短步探索参数；它们现在直接服务于唯一主流程 NBV。
# Keep one extra interpolation sample between a scan endpoint and the first
# unknown-space rejection. This is route conservatism, not collision tolerance.
# 安全前缀终点与首个未知空间拒绝点之间多保留一个插值样本；
# 这是路线保守性，不是碰撞容差。
SAFE_NBV_PREFIX_BACKOFF_SAMPLES = 5
SAFE_NBV_PREFIX_MAX_ROUTE_FRACTION = 0.90
SAFE_NBV_PREFIX_MIN_ROUTE_FRACTION = 0.12
SAFE_NBV_PREFIX_MIN_JOINT_DISTANCE = 0.06
# NBV routes use a slightly larger observation-occupancy clearance than later
# manipulation paths.  This compensates for one-sided RGB-D surfaces without
# changing the runtime contact tolerance or any object geometry.
# NBV 路线对观测占用使用稍大的安全余量，用于补偿 RGB-D 只看到
# 物体一侧表面的误差；它不改变运行时接触容差和任何物体几何。
GLOBAL_VIEW_PATH_OCCUPANCY_MARGIN = 0.004
# SO-101 joints 3 and 4 primarily orient the wrist camera. Safe prefixes try
# these distal joints at partial/full target orientation while retaining the
# already-safe proximal arm route; every variant is checked again before use.
# SO-101 的第 3、4 号关节主要调整腕部相机方向。安全短步会尝试让这些远端
# 关节部分或完全朝向目标视角，同时保留已安全的近端路线；每个变体都重检。
SAFE_NBV_GAZE_JOINT_INDICES = (3, 4)
SAFE_NBV_GAZE_BLEND_FACTORS = (1.0, 0.5, 0.0)
# ``safe_roadmap`` expands the verified-free configuration set with bounded
# coordinate directions around the current pose. This is a joint-space radius,
# not a named camera pose or scene-specific offset.
# ``safe_roadmap`` 在当前安全姿态附近沿各关节坐标方向扩展。该值是关节空间
# 半径，不是预设相机姿态，也不依赖场景名称。
SAFE_ROADMAP_LOCAL_JOINT_STEP = 0.10
SAFE_ROADMAP_LOCAL_ROLL_STEP = 0.14
# Multi-scale local expansion lets the wrist camera take a small verified step
# when a 0.10 rad jump is blocked, while retaining the established larger step
# for escaping shallow dead ends. / 多尺度局部扩展允许相机在
# 0.10 rad 跳跃受阻时先走小步，同时保留大步跳出浅层死路。
SAFE_ROADMAP_LOCAL_JOINT_STEPS = (0.04, 0.07, 0.10)
SAFE_ROADMAP_LOCAL_COMBINATION_SAMPLES = 16

# Episode object-motion envelope / 回合实体运动包络
#
# MuJoCo object truth is used only for post-contact motion confirmation and
# offline acceptance. It never enters NBV, shadow ranking, push-face selection,
# or endpoint planning.
# MuJoCo 物体真值只用于接触后运动确认与离线验收，不参与 NBV、
# 阴影排序、推面选择或终点规划。
OBJECT_MOTION_WINDOW_S = 0.010
# Diagnostic acceptance limit: raise only the absolute filtered object-speed
# ceiling from 0.05 to 0.15 m/s so the complete task can reveal whether later
# stages remain viable. Delta-speed, force, contact, and displacement guards
# remain active; this is not a claim that 0.15 m/s is the final safe limit.
# 诊断验收门限：仅将实体滤波绝对速度上限从 0.05 提高到 0.15 m/s，
# 用于观察后续阶段是否可继续完成。速度变化、推力、接触和位移守卫仍然启用；
# 0.15 m/s 不代表最终安全门限。
OBJECT_MOTION_MAX_SPEED = 0.15
OBJECT_MOTION_MAX_DELTA_SPEED = 0.04
# During post-release retreat, a single 10 ms delta-speed spike can come from
# contact-solver settling. Require two consecutive windows before treating only
# the delta-speed condition as a hard violation. Absolute speed remains an
# immediate stop, and every isolated spike remains available in diagnostics.
# 在卸力后回撤阶段，单个 10 ms 的速度变化尖峰可能来自接触求解器
# 的瞬态回稳。仅对“速度变化”要求连续两窗越界才硬中止；绝对
# 速度越界仍立即中止，孤立尖峰仍保留在诊断记录中。
OBJECT_MOTION_RETREAT_DELTA_CONFIRM_WINDOWS = 2
# A fresh execution audit first needs one calm 10 ms window. This prevents
# residual settling from a preceding rescan/recovery from being attributed to
# the next physical action. / 新执行审计先等待一个平稳的 10 ms 窗口，避免把
# 上一次重扫或回撤留下的余振误算成下一次物理动作造成的运动。
OBJECT_MOTION_STABLE_WINDOWS = 1
UNPLANNED_CONTACT_SHALLOW_TOLERANCE = 0.002
# Offline unplanned-contact motion audit / 计划外接触位移离线审计
#
# These thresholds classify simulator-truth evidence after execution. They do
# not stop an online path because a physical robot without external tracking
# cannot measure millimetre-scale object displacement during contact. The
# 3 mm level is a warning; 5 mm rejects final offline acceptance. Online safety
# continues to use contact penetration, joint tracking, force, and effort.
# 这两个门限只在执行后对仿真真值分类，不得中止在线路径，因为没有外部
# 跟踪的真实机械臂无法在接触中测得毫米级物体位移。3 mm 为离线预警，
# 5 mm 使最终离线验收失败；在线安全仍使用接触穿透、关节跟踪、推力和电流。
UNPLANNED_CONTACT_EARLY_STOP_DISPLACEMENT = 0.003
UNPLANNED_CONTACT_HARD_DISPLACEMENT = 0.005
# Post-release planned-contact hysteresis / 卸力后计划接触滞回
#
# MuJoCo's soft contact solver may retain a few micrometres of mathematical
# overlap after force release. During the measured reverse path only, tolerate
# at most 0.2 mm between the selected blocker and the declared pusher geoms.
# This is an exact pair allowance: target, platform, unrelated clutter, and all
# other robot parts remain strict, while the existing 3/5 mm object-motion
# envelope remains active.
#
# MuJoCo 软接触求解器在卸力后可能保留数微米的数学重叠。仅在实测路径
# 反向回撤期间，允许当前障碍与声明推力部件之间最多 0.2 mm 的配对滞回。
# 目标、平台、其它障碍及其它机械臂部件仍严格检查，既有 3/5 mm 实体
# 位移包络继续生效。
CLUTTER_PUSH_POST_RELEASE_CONTACT_HYSTERESIS = 0.0002
# Absolute shoulder/elbow/wrist posture for a folded, high-clearance transit.
# Interpolating HOME toward this posture raises the gripper root before it
# retracts toward the base; positive offsets did the opposite on SO-101.
# 动态高位中转的绝对肩/肘/腕姿态。HOME 向该姿态插值时夹爪根部先上升，
# 再向底座收拢；SO-101 上简单增加正偏移反而会降低夹爪根部。
GLOBAL_VIEW_DYNAMIC_HIGH_ARM_POSTURE = (-0.30, -1.20, -0.15)
# Reject camera poses that technically see a few platform cells at the image
# edge while their optical axis points mostly into empty air. The optical-axis
# hit may extend 10 mm beyond the nominal platform to tolerate RGB-D/OBB noise;
# the selected frontier must remain inside the central 60% of each image axis.
# 拒绝“画面边缘勉强带到少量平台、主视线却看向空气”的候选。主光轴落点
# 可超出平台 10 mm 以容忍 RGB-D/OBB 误差，但 frontier 必须位于图像两轴
# 中央 60% 范围内。
GLOBAL_VIEW_PLATFORM_FRAMING_MARGIN = 0.010
GLOBAL_VIEW_MIN_DOWNWARD_AXIS_COMPONENT = 0.10
GLOBAL_VIEW_FRONTIER_MAX_NORMALIZED_IMAGE_OFFSET = 0.60
GLOBAL_VIEW_EDGE_CONTINUATION_SCORE_WEIGHT = 0.20
# Production NBV policy / 主流程 NBV 策略
#
# ``safe_roadmap`` is now the only live wrist-camera NBV implementation. It
# generates views from current RGB-D evidence and executes only fully checked
# routes or checked short prefixes. Historical adapters are kept under
# ``recycle/`` and no longer participate in runtime selection.
# ``safe_roadmap`` 现在是唯一运行中的腕部相机 NBV：视角由当前
# RGB-D 证据生成，且只执行通过整机检查的完整路线或安全短段。
NBV_BACKEND = "safe_roadmap"
WORKSPACE_SCAN_POLICY = "dynamic_only"

# Full 80% coverage remains the preferred completion condition. A lower
# semantic gate may transfer control to shadow clearing only when several
# online views have identified a concrete blocker, attributed unresolved
# target-sized cells to its shadow, and exhausted safe camera access.
# 80% 仍是理想覆盖目标。只有当多个在线视角已识别具体障碍、
# 把未解释的目标尺寸区域归因到其阴影，且安全相机路线已耗尽时，
# 才允许在较低覆盖率下转入清障；这不代表“已完整扫描”。
NBV_SEMANTIC_SHADOW_COVERAGE_FLOOR = 0.75
NBV_SEMANTIC_SHADOW_MIN_VIEWS = 3
# Once the platform survey is otherwise ready, spend remaining NBV views only
# on blockers whose unresolved shadows are both substantial in absolute grid
# area and close to the largest current shadow. This prevents a one-cell
# residual from consuming the geometry-refinement budget.
# 平台扫描满足其余交接条件后，仅对绝对面积足够、且接近当前最大收益的
# 阴影障碍使用剩余 NBV 预算，避免单个残余网格耗尽几何补扫次数。
NBV_SHADOW_GEOMETRY_MIN_HYPOTHESIS_CELLS = 8
NBV_SHADOW_GEOMETRY_MIN_RELATIVE_GAIN = 0.50

# On-demand pre-push blocker refinement / 按需推动前障碍补扫
#
# A blocker can accumulate many points from nearly the same camera bearing and
# still expose an incomplete push face. After a planning-only clear failure,
# capture at most two new safe views around that blocker, rebuild its observed
# occupancy, and replan once. No object truth enters this decision.
# 障碍可能从几乎相同的相机方位获得很多点，但推面仍不完整。
# 纯规划失败后，最多对该障碍补拍两个安全视角，重建观测占用并只重规划
# 一次。该决策不使用任何物体真值。
PREPUSH_BLOCKER_REFINEMENT_ENABLED = True
PREPUSH_BLOCKER_REFINEMENT_MAX_VIEWS = 2
PREPUSH_BLOCKER_REFINEMENT_MAX_ATTEMPTS = 1
PREPUSH_BLOCKER_MIN_SOURCE_VIEWS = 3
PREPUSH_BLOCKER_MIN_ANGULAR_SPAN_DEG = 40.0
PREPUSH_BLOCKER_MAX_RAW_ROBUST_EXTENT_RATIO = 1.35
# Cross-view geometry must agree before its fused OBB can authorize a push.
# The ratios are scale-free: they compare center drift to the median observed
# footprint and fused extent to the largest single-view extent. Near-square
# views do not vote on yaw because their principal axis is underdetermined.
# 推动前，各视角几何必须对融合 OBB 给出一致证据。这些比值
# 与物体绝对尺寸无关；近似正方形的视角不参与主轴角投票。
PREPUSH_BLOCKER_MAX_VIEW_CENTER_SPREAD_RATIO = 1.50
PREPUSH_BLOCKER_MAX_FUSED_VIEW_EXTENT_RATIO = 2.50
# PCA yaw is not identifiable for nearly square footprints. Only clearly
# elongated fused and per-view shapes cast an axis-consistency vote.
# 近似正方形的水平截面无法稳定确定 PCA 主轴；只有明显细长的
# 融合形状和单视角形状才参与主轴一致性硬门控。
PREPUSH_BLOCKER_MIN_AXIS_ASPECT_RATIO = 1.50
PREPUSH_BLOCKER_MAX_VIEW_AXIS_DEVIATION_DEG = 45.0
# Observation-derived OBB sufficiency / 纯观测 OBB 充分性
#
# View count and bearing span remain diagnostics only. A blocker can authorize
# planning when its cumulative OBB has converged, observed points fit cuboid
# surfaces, and every possible expansion direction is constrained by a
# measured face segment. All thresholds are expressed relative to object size
# or occupancy voxels and use no simulator object truth.
# 视角数量与角度跨度仅保留为诊断。累计 OBB 收敛、点云贴合盒体表面，且
# 每个潜在扩张方向都被实测表面约束后，即可进入规划；不读取仿真物体真值。
PREPUSH_OBB_MAX_CENTER_SHIFT_RATIO = 0.15
PREPUSH_OBB_MAX_SIZE_CHANGE_RATIO = 0.18
PREPUSH_OBB_MAX_YAW_CHANGE_DEG = 12.0
PREPUSH_OBB_SURFACE_BAND_VOXELS = 1.5
PREPUSH_OBB_MAX_SURFACE_P90_VOXELS = 1.5
PREPUSH_OBB_MIN_SURFACE_SUPPORT_RATIO = 0.80
PREPUSH_OBB_MIN_FACE_SUPPORT_POINTS = 4
PREPUSH_OBB_MIN_FACE_SPAN_RATIO = 0.30
HYBRID_NBV_PATH_CORRIDOR_LENGTH = 0.090
HYBRID_NBV_PATH_CORRIDOR_HALF_WIDTH = 0.018
HYBRID_NBV_PATH_MAX_UNKNOWN_RATIO = 0.10
HYBRID_NBV_PATH_SCORE_WEIGHT = 0.30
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
# A pushed blocker's old OBB is translated by the commanded shove only to aim
# the verification camera. Confidence is deliberately reduced and uncertainty
# spans the full commanded displacement; fresh RGB-D must replace this hint
# before collision or push planning.
# 推动后仅用指令位移平移旧 OBB，用来引导验证相机。置信度主动
# 降低，不确定区间覆盖完整指令位移；新 RGB-D 确认前不参与避障或推动。
POST_CLEAR_REACQUISITION_CONFIDENCE_SCALE = 0.45
POST_CLEAR_REACQUISITION_MIN_UNCERTAINTY = 0.008
POST_CLEAR_REACQUISITION_MAX_VIEWS = 2
POST_CLEAR_REACQUISITION_MAX_IK_POSITION_ERROR = 0.035
POST_CLEAR_REACQUISITION_MAX_IK_ANGULAR_ERROR = 0.25
# A clear action can expose a different target face, so matched rescans may
# contain fewer points even when they still describe the same object. Accept
# that case only when the XY footprint nearly coincides and the observed center
# moves by at most 8 mm. The normal point-retention gate remains the first path.
# 清障会改变可见表面，因此同方向重扫的点数可能下降。只有 XY 投影高度
# 重合且观测中心偏移不超过 8 mm 时，才允许几何身份门控补充确认同一目标；
# 原有点数保持率门控仍是首选路径。
POST_CLEAR_GEOMETRIC_IDENTITY_MAX_SHIFT = 0.008
POST_CLEAR_GEOMETRIC_IDENTITY_MIN_XY_OVERLAP = 0.90
# One-way support is robust to newly revealed surfaces: old observed XY samples
# must still be represented by the new cloud, but the new cloud may be larger.
# 单向支持率允许清障后多出新表面，但要求旧观测样本仍能在新点云中找到。
POST_CLEAR_TARGET_SUPPORT_DISTANCE = 0.003
POST_CLEAR_TARGET_SUPPORT_MIN_RATIO = 0.55
POST_CLEAR_TARGET_SUPPORT_MAX_SAMPLES = 96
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

# A modest downsample keeps the D435-like frustum without increasing NBV
# rendering cost. / 适度降采样保留 D435 视锥且不增加 NBV 渲染开销。
RGBD_WIDTH = 248
RGBD_HEIGHT = 144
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

# Robust target-box percentiles shared by the live overlay and the inexpensive
# push-direction shortlist. Full grasp and push collision checks still use the
# filtered target OBB rather than this axis-aligned coarse box.
# 实时叠加层和推动方向粗筛共用的稳健目标边界分位数。完整抓取与推动碰撞
# 检查仍使用过滤后的目标 OBB，而不是这个轴对齐粗包围盒。
TARGET_BOX_PERCENTILES = (5.0, 95.0)
TARGET_BOX_ANCHOR_BOTTOM = True
TARGET_MAX_H = 0.055


# =============================================================================
# 3b. Cluttered scene challenge
# =============================================================================

CLUTTER_GRASP_CLEARANCE = 0.035
CLUTTER_GRASP_READY_TARGET_POINTS = 700
OCCLUDED_SPACE_MIN_RELIABLE_TARGET_POINTS = CLUTTER_GRASP_READY_TARGET_POINTS
# Target-workspace anchoring is deliberately weaker than grasp readiness.
# A filtered cloud of this size can locate the target-centred clearance region,
# while 700 points and 70% observed surface remain mandatory for grasp-ready.
# 目标工作区定位门槛低于抓取就绪门槛：达到该点数只允许切换到
# “清理目标工作区”，不代表已可抓取。
TARGET_WORKSPACE_ANCHOR_MIN_POINTS = 200
TARGET_WORKSPACE_ANCHOR_MAX_XY_EXTENT = 0.060
TARGET_WORKSPACE_RESIDUAL_RESCAN_MARGIN = 0.0025
# Target-centred workspace gate / 目标中心工作区门控。
#
# After the target has been reconstructed from RGB-D, physical grasp planning is
# blocked until every observed clutter occupancy is outside this 3-D sphere.
# The radius is a robot capability parameter. Regression evidence showed that
# 48 mm leaves the target graspable while avoiding a redundant second push in
# scenes whose verified post-clear distance is about 49 mm. Push distance is
# derived from occupancy geometry; it is not a fixed command.
# 目标点云定位后，只要有观测障碍仍进入该三维球形区域，就禁止进入
# 抓取。48 mm 是 SO-101 的能力参数：回归结果表明，它能保留抓取空间，
# 同时避免在重扫已确认约 49 mm 净空时进行多余的第二次推动。推动距离仍由
# 观测占用退出该区域所需的几何位移计算，不是固定命令。
TARGET_WORKSPACE_CLEAR_ENABLED = True
TARGET_WORKSPACE_RADIUS = 0.048
# Opportunistic direct grasp / 机会式直接抓取。
#
# Once the observed target cloud reaches the reliable point threshold, run one
# GraspNet inference and normal whole-arm grasp preflight before enforcing the
# conservative workspace sphere. This bypasses only the 48 mm workspace gate;
# obstacle occupancy, two-finger collision, path, contact, and motion guards stay
# authoritative. The opportunity is bounded to once per unchanged scene epoch.
# It is disabled by default while the workspace-clear-first flow is the stable
# baseline; set this switch to ``True`` only for an explicit experiment.
# 当真实目标点云达到可靠点数门槛时，在强制清空保守工作区前
# 先运行一次 GraspNet 与现有整臂抓取预检。它只绕过 48 mm 工作区门控；
# 障碍占用、两爪碰撞、路径、接触和物体运动守卫仍然全部有效。当前默认
# 关闭，以“先清空工作区，再调用 GraspNet”作为稳定基线。
DIRECT_GRASP_BEFORE_WORKSPACE_CLEAR_ENABLED = False
# Grasp-corridor short clear / 抓取通道短程清障。
#
# If the one-shot direct GraspNet probe is blocked by one observed obstacle,
# reuse the normal guarded push planner for one short, observation-derived
# segment. The planner clears only the target-sized keep-out needed by that
# candidate, then the workflow must rescan and rerun GraspNet. It does not
# relax IK, target, platform, whole-arm collision, contact, or force guards.
# Disable this switch to restore the previous direct-grasp -> full-workspace
# clear transition.
# 当一次机会式 GraspNet 抓取仅被一个已观测障碍挡住时，复用现有受保护
# 推动规划器执行一次短分段。规划目标只是打开候选所需的目标尺度通道，
# 随后必须重扫并重新运行 GraspNet；IK、目标、平台、整臂碰撞、接触和
# 推力守卫均不放宽。关闭开关即可恢复“直接抓取 -> 完整工作区清障”。
GRASP_CORRIDOR_SHORT_CLEAR_ENABLED = True
GRASP_CORRIDOR_SHORT_CLEAR_MAX_PUSH = 0.025
GRASP_CORRIDOR_SHORT_CLEAR_MAX_ACTIONS = 1
# Push beyond the nominal boundary by an observation-derived buffer:
# 0.5 * cross-view centre spread + one occupancy voxel, capped here. This is
# not part of the grasp workspace itself; it prevents a new scan from moving
# the estimated OBB back inside the 48 mm gate.
# 推动终点在名义边界外增加观测不确定性余量：跨视角中心离散度的一半
# 加一个占用体素，并受此上限约束。该余量不改变 48 mm 工作区定义。
TARGET_WORKSPACE_UNCERTAINTY_BUFFER_MAX = 0.015
TARGET_WORKSPACE_MAX_PUSH_SEGMENT = 0.085
TARGET_WORKSPACE_MIN_PROGRESS = 0.004
TARGET_WORKSPACE_PUSH_FIRST = True
CLUTTER_CONTACT_HEIGHT_CAP = 0.012
CLUTTER_APPROACH_GAP = 0.05
CLUTTER_APPROACH_LIFT = 0.07
# 50 mm 仍是首选；35 mm 仅在远侧低位姿态 IK 超限时尝试，且必须通过完整几何守卫。
CLUTTER_APPROACH_GAP_OPTIONS = (0.05, 0.035, 0.075, 0.10)
CLUTTER_APPROACH_LIFT_OPTIONS = (0.07, 0.10, 0.13)
# Verified low pre-contact free run / 已验证的低位预接触自由运行段
#
# The solved low stand-off, not merely its Cartesian request, must remain at
# approximately the contact height. Its required horizontal distance is the
# selected pushing assembly's forward overhang plus this 10 mm contact-free run.
# Larger fingers or assisting roots therefore request a longer stand-off while
# compact pushers are not forced through an unrelated fixed 35 mm gate.
#
# 使用求解后的真实低位起点而非只相信笛卡尔请求：它必须与接触点
# 基本同高。水平退距按“当前推动总成沿推动方向的前伸量 + 10 mm
# 必须无接触的行程”计算。较大爪指或辅助爪根会自动要求更远起点，
# 紧凑推面则不再被无关的固定 35 mm 门限阻塞。目标、平台和其他障碍
# 的完整避碰检查保持不变。
CLUTTER_PUSH_LOW_PRECONTACT_MIN_FREE_RUN = 0.010
CLUTTER_PUSH_LOW_PRECONTACT_MAX_HEIGHT_DELTA = 0.012
# Near-neutral face direction band / 近中性推面方向带
#
# A face-normal push may be almost perpendicular to the target-blocker vector.
# Do not discard it merely because RGB-D centre noise gives up to 6 mm of
# apparent motion toward the target. This is only a shortlist tolerance: the
# target keepout and full 3-D swept-arm guard remain mandatory. Set to 0 for
# the former strict monotonic-away shortlist.
#
# 侧面法向可能几乎与“目标-障碍”连线垂直。不因 RGB-D 中心误差造成的
# 最多 6 mm 表观朝目标进展就删除该正推方向。这只是候选粗筛容差；
# 目标保护区和整机三维扫掠检查仍必须通过。
CLUTTER_PUSH_NEUTRAL_DIRECTION_TOLERANCE = 0.006
# Snap an observed face normal to the nearest platform axis only when the
# measured deviation is at most 10 degrees. This suppresses small PCA/partial-
# view noise without converting genuinely rotated obstacles into axis-aligned
# ones. Set to 0 to disable the correction.
# 当观测推面法向与平台主轴偏差不超过 10 度时，将其吸附到该主轴；这样可
# 抑制 PCA 和局部可见点造成的小角度噪声，同时保留真正旋转障碍的方向。
# 设为 0 即关闭该修正。
CLUTTER_PUSH_FACE_AXIS_SNAP_DEGREES = 10.0
# Closed-loop nominal workspace exit / 闭环名义工作区退出
#
# Prefer clearing the uncertainty-inflated workspace. If the platform boundary
# makes that impossible but a face-normal push can clear the nominal 60 mm
# sphere, allow that bounded segment and require a fresh RGB-D verification.
# The episode still cannot report grasp-ready until the observed occupancy is
# outside the nominal sphere. Disable to restore inflated-radius-only planning.
#
# 优先退出含不确定性缓冲的工作区。若平台边界使其不可能，但正推可以
# 退出名义 60 mm 球，则允许该有界分段并强制 RGB-D 重扫。只有新观测
# occupancy 确认离开名义球后，才能输出 grasp-ready。
TARGET_WORKSPACE_NOMINAL_EXIT_FALLBACK = True
# Closed-loop verification margin for the nominal fallback. A plan that ends
# at exactly 60 mm is vulnerable to voxel quantization and small execution
# lag, causing an unstable second push for a millimetre-scale shortfall. Try a
# 4 mm observed-space margin first; the planner may still use the exact nominal
# radius when the platform cannot provide that margin.
# 名义回退终点的闭环验证余量。精确停在 60 mm 会受体素量化和微小执行滞后
# 影响，进而为毫米级缺口生成不稳定的二次推动。规划器先尝试额外 4 mm；
# 若平台无法提供该余量，仍可回退到严格 60 mm 并重扫。
TARGET_WORKSPACE_NOMINAL_EXIT_MARGIN = 0.004
# Raise the staging TCP above the observed raw blocker top before descending.
# The extra 20 mm covers pusher thickness and RGB-D boundary uncertainty.
# Disable to restore the fixed lift-option order above.
# 下降到接触点前，高位转向 TCP 必须高于观测障碍的原始顶面；
# 额外 20 mm 用于覆盖推面厚度和 RGB-D 边界不确定性。
CLUTTER_PUSH_ADAPTIVE_OVERHEAD_CLEARANCE = True
CLUTTER_PUSH_OVERHEAD_TOP_CLEARANCE = 0.020
# Local-clear approach order / 局部清障接近顺序
#
# Preserve the established low, collinear pre-contact route whenever it is
# feasible. If exact IK fails, ``constrained_region`` searches a complete
# collision-aware route to the strictly solved contact goal. Declared pusher
# contact is permitted only inside the existing planned-contact envelope; the
# contact and shove poses retain their strict IK and swept-geometry guards.
# Set this tuple to
# ``("linear_pre",)`` to disable the new fallback.
# 原有低位共线预接触路径始终优先。若精确 IK 失败，
# ``constrained_region`` 直接搜索到严格求解接触姿态的完整无碰路线。
# 只有进入既有计划接触包络后才允许指定推面接触；接触和推动
# 姿态仍保留严格 IK 与扫掠几何守卫。设为 ``("linear_pre",)``
# 可关闭新回退。
CLUTTER_LOCAL_CLEAR_APPROACH_MODES = ("linear_pre", "constrained_region")
CLUTTER_PUSH_CONSTRAINED_APPROACH_ENABLED = True
CLUTTER_PUSH_CONSTRAINED_APPROACH_MAX_NODES = 120
CLUTTER_PUSH_CONSTRAINED_APPROACH_MAX_STEP = 0.20
# One local-clear planning call shares deterministic node and expensive-edge
# budgets across every constrained-region IK variant. Recording, logging, and
# CPU load may change wall time but cannot change which candidates are tested.
# Cheap IK and direct-path checks remain available after the edge budget is
# exhausted.
# 一次局部清障调用中，所有约束区域 IK 候选共享确定性节点和
# 昂贵边检查预算。录像、日志和 CPU 负载只能改变耗时，不得改变
# 被检查的候选集；边预算耗尽后仍可继续廉价 IK 与直达路径检查。
CLUTTER_PUSH_CONSTRAINED_APPROACH_EDGE_CHECK_BUDGET = 160
# Fair local-clear candidate budget / 公平局部清障候选预算
#
# The cap is per push direction, so an expensive first face cannot starve the
# remaining faces or contact modes. Expensive geometry checks still run only
# after IK succeeds. / 预算按推动方向独立计算，避免第一个困难推面耗尽全部
# 时间，让后续推面和接触部件也能参与；昂贵几何检查仍只在 IK 通过后执行。
CLUTTER_PUSH_MAX_IK_PER_DIRECTION = 24

# Opt-in risky clear fallback / 可选风险清障回退
#
# Considered only after normal safe planning has no solution. It preserves IK,
# joint limits, self-collision and platform containment, while relaxing target
# and other-clutter clearance. / 仅在普通安全规划无解后参与；保留 IK、
# 关节限位、自碰撞和平台范围，放宽目标与其它障碍净空。
ALLOW_RISKY_CLEAR_FALLBACK = False
RISKY_CLEAR_MAX_TILT_DEG = 45.0
RISKY_CLEAR_PLATFORM_MARGIN = 0.0
RISKY_CLEAR_SUPPORT_Z_TOLERANCE = 0.005
# Fixed-pad five-dimensional contact search / 夹垫五维接触搜索
#
# The pad TCP position contributes three constraints and its physical face
# normal contributes two. Rotation around that normal is free, so deterministic
# wrist-roll starts expose alternative postures without relaxing Cartesian IK
# accuracy or whole-arm collision checks. The legacy posture is always first.
# 夹垫 TCP 位置提供三个约束，真实接触面法向提供两个约束。
# 绕法向的转角保持自由，因此使用确定性腕滚转初值探索更安全的
# 姿态；位置 IK 精度和整机碰撞检查均不放宽，旧姿态始终最先。
CLUTTER_PUSH_FIXED_PAD_ROLL_SEARCH_ENABLED = True
CLUTTER_PUSH_FIXED_PAD_ROLL_SEED_DEGREES = (0.0, -45.0, 45.0, -90.0, 90.0)
CLUTTER_PUSH_FIXED_PAD_BASE_SEEDS = 1
# The overhead orientation-staging waypoint is intentionally not a contact
# waypoint. A five-DOF arm may form the required push frame only by accepting a
# small Cartesian offset at that raised pose. The complete robot geometry is
# still audited from the accurate overhead pose through this staging pose and
# down to contact; contact and shove waypoints retain CLUTTER_PUSH_IK_MAX_ERR.
# Set this to CLUTTER_PUSH_IK_MAX_ERR for the previous uniform IK gate.
#
# 上方转向路点不是接触路点。五自由度机械臂可能只有在高位允许少量位置偏差时
# 才能形成所需推面姿态；规划器仍会完整检查“准确上方点 -> 转向点 -> 接触点”
# 的整机扫掠几何，接触和推动路点继续使用 CLUTTER_PUSH_IK_MAX_ERR。
# 将该值设为 CLUTTER_PUSH_IK_MAX_ERR 即可恢复原统一门限。
CLUTTER_PUSH_OVERHEAD_STAGE_MAX_ERR = 0.020
# Planned-contact spatial envelope / 计划接触空间包络
#
# A robot geom may be the declared pusher and still hit the blocker from the
# wrong side or while staging above it.  Such contact is accepted only when the
# pushing TCP is within 12 mm of the contact waypoint verified by IK.  Set to
# ``float("inf")`` to restore the former identity-only contact rule.
# 即使某个碰撞体属于声明推面，它也可能从错误侧或高位转向阶段碰到障碍。
# 只有推动 TCP 距经 IK 验证的接触路点不超过 12 mm 时才允许转换阶段；设为
# ``float("inf")`` 可恢复旧的“只检查接触身份”规则。
CLUTTER_PUSH_PLANNED_CONTACT_POSITION_TOLERANCE = 0.012
# The guarded approach may graze the blocker it is explicitly preparing to
# push. Keep this aligned with the Easy-task shallow-contact allowance; target
# and unrelated clutter remain zero-tolerance during approach.
# Approach must remain contact-free. Planned blocker contact starts only in
# precontact/push, where current feedback and the selected pusher allow-list are
# active. A non-zero value restores the former shallow-graze behavior.
# 接近阶段必须保持无接触；只有进入 precontact/push 后，才允许在电流
# 反馈和计划推面白名单保护下接触障碍。改回非零值可恢复旧浅擦碰行为。
CLUTTER_APPROACH_BLOCKER_CONTACT_TOLERANCE = 0.0
# Main shove interpolation step / 主推动插值步长
#
# 3.0 mrad keeps the contact phase smooth while requiring about 17% fewer
# simulator control updates than the previous 2.5 mrad setting. Pre-contact
# motion and the final force-taper region have separate limits below, so this
# small increase does not bypass their slower, guarded behaviour.
# 3.0 mrad 在保持接触阶段平滑的同时，比原 2.5 mrad 设置少约 17%
# 的仿真控制更新。预接触和终点力衰减分别使用下方的独立限制，
# 因此这次小幅提速不会绕过它们的低速安全逻辑。
CLUTTER_PUSH_STEP = 0.0030
CLUTTER_PUSH_IK_MAX_ERR = 0.010
# Endpoint unload is already outside the force-bearing push chain and remains
# protected by full swept-geometry checks. Permit 12 mm Cartesian IK residual
# there while contact and shove waypoints retain the strict 10 mm gate.
# 终点卸力路点已位于受力推动链之外，且仍接受完整扫掠几何检查；仅该阶段
# 允许 12 mm 笛卡尔 IK 残差，接触和推动路点继续保持严格的 10 mm。
CLUTTER_PUSH_ENDPOINT_UNLOAD_IK_MAX_ERR = 0.012
# IK 中的姿态项是软目标，以优先满足 10 mm 接触位置精度；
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
# Push-feedback source / 推动反馈来源
#
# The current study focuses on perception, clearing decisions, and motion
# planning rather than motor-current model identification. Therefore the
# default simulation path deliberately uses privileged MuJoCo contact identity,
# normal contact force, and blocker pose for execution feedback. Set this to
# ``"observable_effort"`` to restore the robot-observable current-residual path.
#
# 当前研究聚焦感知、清障决策和运动规划，暂不研究电机电流模型
# 辨识。因此默认仿真路径明确使用 MuJoCo 接触对象、法向接触力和
# 障碍位姿真值作为执行反馈。改为 ``"observable_effort"`` 即可恢复原有
# 机器人可观测电流残差路径。
CLUTTER_PUSH_FEEDBACK_MODE = "privileged_simulator"
CLUTTER_PUSH_FEEDBACK_MODES = ("privileged_simulator", "observable_effort")

# Simulator-truth force controller. One blocker keeps the established 160 N
# ceiling; adjacent groups use their stricter 30 N ceiling below. Force above
# 4 N slows command advance. One millimetre of true along-axis blocker motion
# confirms that static friction has been overcome.
# 仿真真值力控制：单障碍保留 160 N 上限，相邻障碍组使用下方
# 30 N 上限。超过 4 N 时减速；障碍沿推动轴真实移动 1 mm
# 即确认已克服静摩擦。
CLUTTER_FORCE_SLOW_THRESH = 4.0
CLUTTER_FORCE_ABORT_THRESH = 160.0
CLUTTER_PUSH_PRIVILEGED_MIN_MOTION = 0.001
CLUTTER_PUSH_TERMINAL_FORCE_RATIO = 0.95

# Startup contact-force guard / 启动接触力守卫
#
# The normal force needed to start sliding is much lower than the legacy
# 160 N emergency ceiling.  During the first 3 mm of measured blocker motion,
# stop and unload when a short contact impulse exceeds 30 N.  This guard is
# deliberately limited to the breakaway window so normal sliding and terminal
# force release keep their existing behavior.  Disable the switch to restore
# the previous executor exactly.
#
# 启动滑动所需的法向力远低于旧的 160 N 紧急上限。在障碍实际位移的
# 前 3 mm 内，如果短时接触脉冲超过 30 N，立即停止接着加载，并进入
# 卸力和安全回撤。该守卫只作用于启动窗口，不改变正常滑动和终点卸力。
# 关闭开关即可完整恢复之前的执行逻辑。
CLUTTER_PUSH_STARTUP_FORCE_GUARD_ENABLED = True
CLUTTER_PUSH_STARTUP_FORCE_LIMIT = 30.0
CLUTTER_PUSH_STARTUP_MOTION_WINDOW = 0.003

# Per-step push diagnostics / 逐步推动诊断
# Record every 1 ms simulation step during push/unload.  Approach and retreat
# are sampled sparsely to keep result JSON files manageable.
# 推动和卸力阶段保留每个 1 ms 仿真步；接近与回撤稀疏采样，避免
# 诊断 JSON 无限增大。
CLUTTER_PUSH_TRACE_ENABLED = True
CLUTTER_PUSH_TRACE_NONPUSH_STRIDE = 10
CLUTTER_PUSH_TRACE_MAX_SAMPLES = 12000

# Observable rollback path / 可观测回退路径
# Runtime push control can still use a state-conditioned motor-current residual.
# 运行时仍保留状态相关电机电流残差实现，供回退和后续研究。
# The baseline lookup compares joint position, velocity, and servo tracking error,
# so gravity, commanded motion, and carried load are not mistaken for contact.
# This model changes execution only in ``observable_effort`` mode.
#
# 运行时推动控制使用“状态相关电机电流残差”。基线检索同时比较关节位置、
# 速度和伺服跟踪误差，避免把重力、正常动作或已有负载误认为接触。
# 该模型只在 ``observable_effort`` 模式下改变执行结果。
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
# Shared feedback-controller step-size parameters.
# 两种反馈适配器共用的控制步长参数。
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
# Adaptive low fingertip-pad contact / 自适应低位爪尖接触
#
# A fixed-pad push uses the observed support width in the selected push
# direction to reduce overturning moment. The contact height is capped by both
# 85% of that support half-width and 45% of observed object height. A second
# physical lower bound keeps the jaw root above the observed top with 8 mm
# clearance, while the existing platform-clearance minimum remains authoritative. This applies only
# to single-blocker fixed-pad pushes; fixed-root and coupled pushes retain their
# physically constrained height logic. Disable the switch to restore the
# previous support-anchored height unchanged.
# fixed-pad 根据当前推动方向上的观测支撑半宽降低受力点，以减小倾覆力矩。
# 高度同时不超过“支撑半宽的 85%”和“物高的 45%”；另一个物理下限
# 保证夹爪根部高于观测顶面至少 8 mm。只影响单障碍 fixed-pad 推动；
# fixed-root 与成组推动保持原逻辑。
CLUTTER_PUSH_ADAPTIVE_LOW_PAD_HEIGHT = True
# If the low contact cannot pass the complete IK and swept-geometry checks,
# retry the unchanged legacy height. A reachable high contact with bounded
# force is safer than forcing an unreachable low contact.
# 若低位接触无法通过完整 IK 与扫掠几何检查，则恢复旧高度重试。受控推力的
# 可达高位接触，比强行采用不可达低位接触更安全。
CLUTTER_PUSH_ADAPTIVE_LOW_PAD_FEASIBILITY_FALLBACK = True
CLUTTER_PUSH_LOW_PAD_SUPPORT_HALF_RATIO = 0.85
CLUTTER_PUSH_LOW_PAD_MAX_HEIGHT_FRACTION = 0.45
CLUTTER_PUSH_PAD_TO_ROOT_VERTICAL_SEPARATION = 0.055
CLUTTER_PUSH_PAD_ROOT_TOP_CLEARANCE = 0.008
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
# Alternate contact planning fallback / 替代接触规划回退
#
# A large single blocker still prefers the broad fixed-root face. If and only
# if every root candidate fails before execution, the planner may regenerate
# the action with the fingertip pad under the unchanged IK, swept-collision,
# target-occupancy, platform, and endpoint-unload guards. Coupled-blocker
# pushes remain root-only because one fingertip cannot reliably transmit a
# stable load through the full group. Disable this switch to restore root-only
# planning for large single blockers.
# 大型单障碍仍优先使用宽爪根推面。仅当所有爪根候选在执行前均失败时，
# 规划器才能在不放宽 IK、整机扫掠碰撞、目标占用、平台和卸力路线守卫的
# 前提下，重新生成爪尖候选。相邻成组障碍仍只允许爪根推动，因为单爪尖
# 无法稳定地将力传遍整组。关闭开关即恢复大型单障碍的纯爪根规划。
CLUTTER_PUSH_ROOT_TO_PAD_FALLBACK = True
# Compact blockers normally prefer the fingertip pad. If all pad candidates
# fail before execution, allow one complete fixed-root replan under exactly
# the same IK, swept-collision, target, platform and unload guards. This is a
# single-blocker, one-shot alternative; it never applies to coupled groups.
# 紧凑障碍通常首选爪尖垫片。若所有爪尖候选在执行前均失败，允许在
# 完全相同的 IK、整机扫掠碰撞、目标、平台和卸力守卫下重新规划一次
# 爪根接触。该回退只适用于单障碍且只能触发一次，不用于成组推动。
CLUTTER_PUSH_PAD_TO_ROOT_FALLBACK = True
# Physical finger-shaft candidate / 实体爪指中段候选
#
# A single blocker is planned with the root, finger-guided gripper assembly and
# fingertip as independent complete candidates. The finger candidate controls
# the physical finger-shaft TCP, while any named jaw surface may become the
# first selected-blocker contact during the final precontact segment. Target,
# platform and unrelated blocker guards are unchanged. Disable to restore the
# previous root/pad-only selector.
# 单障碍将爪根、爪指 TCP 引导的夹爪总成和爪尖作为三个独立
# 完整候选规划。爪指候选控制爪指中段 TCP，但进入最后预接触段后
# 任一具名夹爪表面都可以成为当前障碍的首个接触部件。目标、
# 平台和其他障碍的守卫不变。关闭开关即恢复原爪根/爪尖二选一。
CLUTTER_PUSH_FINGER_CONTACT_CANDIDATE = True
CLUTTER_PUSH_FINGER_CONTACT_SITE = "fixed_finger_push"
CLUTTER_PUSH_FINGER_ALLOWED_CONTACT_GEOMS = (
    "fixed_root_col",
    "moving_root_col",
    "fixed_finger_col",
    "moving_finger_col",
    "fixed_pad_col",
    "moving_pad_col",
)
CLUTTER_PUSH_FINGER_FORBIDDEN_CONTACT_GEOMS = (
    "fixed_root_col",
    "moving_root_col",
    "fixed_pad_col",
    "moving_pad_col",
)
CLUTTER_PUSH_FINGER_HALF_DEPTH = 0.008
# Primary scale selection reserves pad contact for genuinely compact blockers.
# Above 70 mm the broad root remains the first choice; the guarded fallback
# above may still test the pad after every root candidate is rejected.
# 主尺度策略只为真正紧凑的障碍直接选择夹垫。高于 70 mm 时仍首选宽爪根；
# 只有在全部爪根候选被拒绝后，上方的受守卫回退才会额外测试爪尖。
CLUTTER_PUSH_PAD_MAX_HEIGHT = 0.070
CLUTTER_PUSH_PAD_MAX_PLANAR_EXTENT = 0.065
# Large single blockers may make first contact with a jaw root even when the
# planner has fallen back to a fingertip-pad push.  In privileged simulation,
# accept that root as an auxiliary load path only after the selected blocker
# has verifiably started moving.  Disabling this switch restores pad-only
# contact confirmation without changing planning or collision tolerances.
# 大型单障碍回退到爪尖推动后，实际受力可能先经过夹爪根部。特权仿真中
# 只有“爪根接触当前障碍”且“该障碍已确认开始移动”同时成立时，才把它
# 作为辅助受力路径。关闭此开关即可恢复仅由夹垫确认接触的旧行为。
CLUTTER_PUSH_AUXILIARY_ROOT_CONTACT_ENABLED = True
# During a closed, single-blocker fixed-root or fixed-pad push, the two
# physical finger collision bodies may share load with the declared primary
# push face. They are bounded auxiliary members, never primary push surfaces:
# only the selected blocker may touch them, penetration stays below 2 mm, and
# contact confirms the push only after that blocker starts moving. Disable to
# restore the prior hard finger-contact stop.
# 单障碍闭爪的根部或爪垫直推时，两个真实爪指碰撞体可与已声明的
# 主推面共同传力。它们只是有界辅助成员，不是新的主推面：只允许
# 接触当前障碍，侵入不得超过 2 mm，且必须在障碍已开始移动后才能
# 辅助确认接触。关闭开关即恢复旧版“爪指一接触就硬中止”。
CLUTTER_PUSH_AUXILIARY_FINGER_CONTACT_ENABLED = True
CLUTTER_PUSH_AUXILIARY_FINGER_CONTACT_TOLERANCE = 0.002
# Once the robot has entered the selected blocker's guarded contact corridor,
# any robot collision geom may share a shallow load path with the declared
# pusher. This permission applies only to the selected blocker and never turns
# an auxiliary contact into planned contact without confirmed blocker motion.
# 机械臂进入当前障碍的受控接触走廊后，任意机器人碰撞体都可以在 2 mm
# 范围内辅助传力。该许可只针对当前障碍；未确认障碍运动时，辅助接触不能
# 冒充计划接触。目标、其它障碍和平台仍保持原守卫。
CLUTTER_PUSH_SELECTED_BLOCKER_AUXILIARY_CONTACT_ENABLED = True
CLUTTER_PUSH_SELECTED_BLOCKER_AUXILIARY_CONTACT_TOLERANCE = 0.002
# A fixed-pad fallback may use a root as a bounded auxiliary load path, but the
# object must not already be undergoing a substantial push or tilt before the
# explicit push phase begins. Crossing either limit stops through the existing
# measured-path recovery and requests a fresh RGB-D scan.
# fixed-pad 回退可以让爪根辅助传力，但在正式 push 开始前，障碍不得已经
# 发生明显位移或倾斜。越界时沿既有实测路径安全回撤并请求 RGB-D 重扫。
CLUTTER_PUSH_AUXILIARY_ROOT_PRECONTACT_MAX_MOTION = 0.003
CLUTTER_PUSH_AUXILIARY_ROOT_PRECONTACT_MAX_TILT_DEG = 3.0
CLUTTER_PUSH_USE_FIXED_PAD_TCP = True
CLUTTER_PUSH_CONTACT_SITE = "fixed_pad"
CLUTTER_PUSH_ALLOWED_CONTACT_GEOMS = ("fixed_pad_col", "moving_pad_col")
CLUTTER_PUSH_ROOT_CONTACT_SITE = "fixed_root_push"
# In a vertical five-DOF push the passive jaw root may reach the same selected
# blocker first. Treat both roots as one planned broad-contact assembly for a
# single fixed-root action; object identity and every non-root robot part remain
# guarded. Set the switch False to restore fixed-root-only contact.
# 五自由度机械臂竖直推动时，活动爪根可能先接触同一个指定障碍。
# 单障碍根部推动将两个爪根视为一个计划宽接触组件；物体身份和
# 其它机器人部件仍受守卫。关闭开关可恢复仅固定爪根接触。
# A five-DOF straight-push posture cannot always choose which jaw root reaches
# the same blocker first. Treat both broad roots as one declared contact
# assembly, while target, passive clutter, pads, wrist, and links remain under
# their normal guards. Set False to restore fixed-root-only confirmation.
# 五自由度直推姿态不能总是决定哪一侧爪根先接触同一障碍。因此将两个
# 宽爪根视为一个声明的接触组件；目标、其它障碍、夹垫、手腕和连杆仍
# 保持原守卫。设为 False 可恢复仅固定爪根确认接触。
CLUTTER_PUSH_ROOT_CONTACT_ASSEMBLY = True
CLUTTER_PUSH_ROOT_ALLOWED_CONTACT_GEOMS = (
    "fixed_root_col",
    "moving_root_col",
)
CLUTTER_PUSH_ROOT_FORBIDDEN_CONTACT_GEOMS = (
    "fixed_pad_col",
    "moving_pad_col",
    "moving_root_col",
)
# Controlled passive moving-root graze / 受控活动根部浅擦碰
#
# The moving root is roughly 38-44 mm behind the fixed pushing face, so it is
# not a second planned pusher. During a single-blocker fixed-root shove it may,
# however, brush the selected blocker's trailing side as the obstacle lags.
# Permit only a shallow 1 mm contact during shove/retreat. Approach motion,
# target/other-blocker contacts, pads, and deeper moving-root penetration remain
# forbidden. Set the switch to False for the previous strict behaviour.
# 活动根部比固定推面后退约 38-44 mm，因此它不是第二个计划推面。但在单障碍
# 固定根部直推时，障碍发生有限滞后可能让活动根部轻擦其后侧。这里只在推动和
# 回撤阶段允许不超过 1 mm 的浅接触；接近阶段、目标/其它障碍、夹垫以及更深
# 侵入仍然禁止。将开关设为 False 即恢复原来的严格行为。
CLUTTER_PUSH_MOVING_ROOT_GRAZE_ENABLED = True
CLUTTER_PUSH_MOVING_ROOT_GRAZE_TOLERANCE = 0.001
# Controlled wrist graze / 受控手腕浅擦碰
#
# A vertical fixed-root push can bring the wrist shell into negligible contact
# with the selected tall blocker. Permit at most 2 mm during precontact, shove,
# and the direct guarded retreat for a single blocker. This does not authorize
# wrist contact with the target, platform, unrelated clutter, group pushes, or
# the strict high approach. Set the switch to False to restore strict wrist
# collision handling.
# 垂直姿态的固定根部直推可能使手腕外壳轻擦当前选中的高障碍。
# 只在单障碍的预接触、推动和直接受守卫回撤阶段允许最多 2 mm；目标、
# 平台、其它障碍、成组推动及高位接近仍严格禁止。关闭开关即恢复严格行为。
CLUTTER_PUSH_WRIST_GRAZE_ENABLED = True
CLUTTER_PUSH_WRIST_GRAZE_TOLERANCE = 0.002
# Direct-blocker observation tolerance / 直接障碍观测误差容差
#
# RGB-D voxel surfaces are not exact collision boundaries. During planning,
# permit at most 1 mm between the observed surface estimate and a true hard
# penetration decision for the blocker intentionally being pushed. This does
# not apply to the target, platform, or unrelated clutter, and it is separate
# from the larger, body-specific controlled-contact limits above.
# RGB-D 体素表面并不是精确碰撞边界。规划当前直接推动的障碍时，在“观测
# 表面重叠”和“真实深穿透”之间保留最多 1 mm 误差带。该容差不适用于目标、
# 平台或无关障碍，也不替代上方针对手腕等部件的受控接触上限。
CLUTTER_PUSH_DIRECT_OBSERVED_PENETRATION_TOLERANCE = 0.001
# Root-assembly precontact observation tolerance / 爪根总成预接触观测容差
#
# The RGB-D planner may accept a candidate whose observed blocker surface is
# within 2 mm of a jaw-root assembly. For one selected blocker, this band
# covers both named roots during a fixed-pad fallback. During a fixed-root push
# it covers only the planned fixed root and the unnamed collision mesh attached
# to the same fixed ``gripper`` body. The moving jaw, pads, wrist, target,
# platform, unrelated blockers, and deeper contact remain hard stops. Set this
# value to 0.0 to restore strict execution.
#
# RGB-D 规划的障碍表面可与爪根总成存在 2 mm 误差带。爪尖回退时
# 容许两个命名爪根；固定爪根推动时，只允许计划爪根及同一
# ``gripper`` 刚体上的匿名碰撞网格。活动爪、夹垫、手腕、目标、平台、
# 其它障碍与更深接触仍硬中止。设为 0.0 可恢复严格执行。
CLUTTER_PUSH_EXECUTION_PRECONTACT_ROOT_TOLERANCE = 0.002
# Temporary post-contact root allowance / 临时推动期根部接触许可
#
# SO-101 has five arm DOFs.  During a long horizontal fixed-root push, keeping
# the pushing direction fixed can make contact between the other jaw root and a
# tall blocker kinematically unavoidable.  Once the selected root face has
# reached the selected single blocker, treat both jaw roots as planned contact
# geometry for that blocker only.  Approach motion, the target, unrelated
# clutter, group pushes, pads, and all path/effort guards remain unchanged.
# Set this switch to False to restore the previous bounded 1 mm graze policy.
#
# SO-101 机械臂只有五个自由度。执行长行程水平根部直推时，为保持推力方向，
# 另一侧夹爪根部与高障碍接触可能在运动学上不可避免。固定根部推面到达当前
# 单个障碍后，把两个夹爪根部都视为只针对该障碍的计划内接触几何。接近阶段、
# 目标、其它障碍、成组推动及路径/电流守卫仍保持不变；夹垫代理由下一个独立
# 开关控制。设为 False 即恢复原来的 1 mm 有界浅擦碰策略。
CLUTTER_PUSH_POSTCONTACT_ROOT_CONTACT_RELAXED = True
# The compact pad boxes are simulation proxies used for grasp-contact
# localization; they are not extra protruding parts on the real gripper. During
# a single-blocker fixed-root shove, do not let those proxies reject or abort
# contact with the blocker already selected for pushing. Their sites and
# physical contacts remain available for grasp scoring and telemetry. Approach,
# platform, target, unrelated-clutter, and group-push guards remain strict.
# Set to False to restore the previous pad-proxy rejection.
#
# 两个紧凑夹垫盒是用于夹取接触定位的仿真代理，不是现实夹爪上额外凸出的零件。
# 单障碍固定根部进入推动阶段后，不再让这些代理因为接触当前障碍而拒绝规划或
# 中断执行；其 site 与物理接触仍保留给夹取评分和遥测。接近阶段、平台、目标、
# 其它障碍和成组推动继续严格检查。设为 False 即恢复旧的夹垫代理拒绝逻辑。
CLUTTER_PUSH_POSTCONTACT_PAD_PROXY_CONTACT_IGNORED = True
# The pad boxes are localization proxies, not physical SO-101 parts. During a
# fixed-root push they are omitted from planning against the selected blocker
# and their MuJoCo contact bits are suspended for that action only. The model
# settings are restored in a ``finally`` block, so pad-based grasp scoring and
# compact-blocker pad pushes keep their original behavior.
# 夹垫盒只是定位代理，不是 SO-101 的真实结构。根部推动时，它们不参与
# 当前障碍的规划碰撞否决，且仅在该动作内暂停 MuJoCo 接触。``finally``
# 会恢复模型，因此夹取评分和小障碍夹垫推动不受影响。
CLUTTER_PUSH_FIXED_ROOT_PAD_PROXIES_NONPHYSICAL = True
# Fixed-root roll redundancy search / 固定根部滚转冗余搜索
#
# Root pushing constrains the TCP position and pushing-face normal but leaves
# rotation around that normal free. Seeds are ordered with the legacy posture
# first, so a geometry-valid default exits immediately; extra wrist-roll starts
# are solved only after the preceding posture fails IK or path geometry. This
# preserves the fast stable path while allowing the passive pad to rotate away
# from a blocker during a difficult approach. Set the switch to False to restore
# the single-seed planner.
# 根部推动约束 TCP 位置和推面法向，但绕法向的滚转仍是自由量。初值按
# “旧姿态优先”排列；默认姿态通过时会立即结束搜索，只有前面的姿态被
# IK 或路径几何拒绝后，才会尝试额外腕滚转。这样既保留简单场景的快速路径，
# 又能在困难接近时把非受力夹垫转离障碍。设为 False 即恢复单初值规划。
CLUTTER_PUSH_ROOT_ROLL_SEARCH_ENABLED = True
CLUTTER_PUSH_ROOT_ROLL_SEED_DEGREES = (0.0, -45.0, 45.0, -90.0, 90.0)
# Fixed-root pushes need both the current observation posture and HOME as
# deterministic IK basins before wrist-roll exploration. / 固定爪根推动在搜索
# 腕滚转前，同时使用当前观测姿态与 HOME 两个确定性 IK 初值域。
CLUTTER_PUSH_ROOT_BASE_SEEDS = 2
# Strict fixed-root pad approach clearance / 固定爪根接近时夹垫严格净空
#
# Pad boxes are contact-localization proxies, but they remain physical collision
# geoms in MuJoCo. Before planned root contact they must therefore stay outside
# the selected blocker instead of inheriting the blocker's generic 1 mm RGB-D
# surface uncertainty band. Post-contact proxy handling remains controlled by
# `CLUTTER_PUSH_POSTCONTACT_PAD_PROXY_CONTACT_IGNORED`. Set False to restore the
# previous uniform observation tolerance.
# 夹垫盒主要用于接触定位，但在 MuJoCo 中仍是真实碰撞几何。在计划爪根接触
# 发生之前，夹垫不得继承直接障碍通用的 1 mm RGB-D 表面误差带。接触后是否
# 忽略夹垫仍由上方独立开关管理。设为 False 即恢复旧的统一观测容差。
CLUTTER_PUSH_STRICT_PAD_APPROACH_CLEARANCE = True
# Push approach sampling / 推动接近路径采样
#
# Seven samples per long joint segment can miss a brief pad/blocker crossing
# between samples. For every contact mode, insert enough samples that no
# controlled arm joint advances more than 0.0125 rad between geometry checks.
# This includes the fixed-pad fallback that previously retained only seven
# samples. Set both values below to 0.0 to restore the old fixed sample count.
# 长关节路径每段只检查 7 个姿态时，可能漏掉两个采样点之间短暂的夹垫-障碍
# 穿越。所有接触模式都会自动插入采样点，使受控手臂关节在相邻几何检查间
# 的变化不超过 0.0125 rad；这也覆盖此前仍只检查 7 点的爪尖回退路径。
# 将下面两个值都设为 0.0 可恢复旧的固定采样数。
CLUTTER_PUSH_APPROACH_MAX_JOINT_STEP = 0.0125
# Legacy fixed-root-only fallback used when the generic switch is disabled.
# 通用开关关闭时保留旧版仅固定爪根加密的回退入口。
CLUTTER_PUSH_ROOT_APPROACH_MAX_JOINT_STEP = 0.025
# Planning-only platform clearance / 仅规划阶段的平台净空
#
# Runtime still treats any platform contact as a collision. Candidate planning
# additionally keeps the calibrated fingertip envelope 0.5 mm above the table,
# absorbing interpolation and sub-milliradian tracking error without changing
# runtime tolerances or pad dimensions. Set to 0.0 to restore edge-touching
# candidate acceptance.
# 运行时仍把任何平台接触视为碰撞。候选规划额外要求标定指尖包络高于台面
# 0.5 mm，用于吸收插值误差和亚毫弧度跟踪误差；不修改运行时容差或夹垫尺寸。
# 设为 0.0 可恢复允许候选几乎贴着台面的旧行为。
CLUTTER_PUSH_PLATFORM_PLANNING_CLEARANCE = 0.0005
# Bounded gripper-platform graze / 有界夹爪-平台浅擦碰
#
# 夹爪在推动时允许出现很小的“擦到台面”量，这类浅擦碰用于吸收轨迹跟踪和建模误差。
# 为兼容当前策略，pad 与 root 同时使用同一容差上限，当前默认 1 mm。超过容差仍拒绝。
# Set to 0.0 to restore strict platform clearance.
# 夹爪在推动阶段允许出现很小的“浅擦碰”而不直接中止，默认 1 mm，并用于吸收
# 轨迹跟踪和建模误差；超过该值一律拒绝。设为 0.0 恢复严格平台净空。
CLUTTER_PUSH_PAD_PLATFORM_GRAZE_TOLERANCE = 0.001
CLUTTER_PUSH_ROBOT_PLATFORM_GRAZE_TOLERANCE = 0.001
# Guarded approach command speed / 受守卫接近命令速度
#
# The generic path runner advances one command sample per MuJoCo step. Its
# legacy 0.005 rad step can outrun the position servos during a large base/roll
# transition, causing the physical qpos path to bow into clutter even when the
# commanded path is collision-free. Use the same conservative 0.001 rad step as
# precontact for the non-contact approach. Set to 0.005 to restore old timing.
# 通用路径执行器每个 MuJoCo 步长都会前进一个命令采样。旧的 0.005 rad 在底座或
# 腕滚转大幅过渡时可能快于位置伺服器，使真实 qpos 轨迹弯向障碍，即使命令轨迹
# 本身无碰撞。非接触接近阶段改用与 precontact 相同的 0.001 rad 步长。设回
# 0.005 即恢复旧速度。
CLUTTER_PUSH_APPROACH_STEP = 0.0005
# Measured-path tracking gate for non-contact approach / 非接触接近的实测轨迹门控
#
# Do not advance to the next command sample while the five arm joints lag the
# current command by more than 1.0 mrad. This makes the physical qpos path follow
# the collision-checked command path instead of cutting through its corners.
# The finite wait limit prevents a stalled actuator from hanging an episode.
# 五个机械臂关节与当前指令的最大误差超过 1.0 毫弧度时，不继续
# 发送下一个轨迹采样点。这使真实 qpos 路径贴近已做碰撞检查的
# 指令路径，而不是从弯角内侧“抄近路”。有限等待步数避免执行器卡死整个任务。
# When measured joints exceed the approach tracking limit, pull the stored
# position command back to that limit before waiting. Freezing progression
# alone can leave an already-ahead target that keeps loading an obstacle.
# Disable this switch to restore the previous wait-only behaviour.
# 实测关节超过接近跟踪门限时，先把已经超前的位置指令拉回到门限边缘，
# 再等待机械臂跟上。若只暂停新指令，旧目标仍可继续向障碍加载。
# 关闭该开关可恢复原来“只等待、不收回指令”的行为。
# Interrupted-approach pad recovery / 接近中断后的夹垫回撤容差
#
# A pad-proxy contact still stops every forward approach immediately. During
# the one reverse recovery path only, tolerate up to 0.2 mm penetration between
# a non-physical pad proxy and the currently selected blocker so the arm can
# unload and return to HOME for a mandatory RGB-D rescan. Target and unrelated
# clutter contacts remain zero-tolerance. Set to 0.0 to restore strict retreat.
# 夹垫代理一旦在向前接近中接触，仍会立即中止。仅在中止后的反向回撤路径
# 上，允许非实体夹垫代理与当前选定障碍保持最多 0.2 mm 浅接触，使机械臂
# 能卸力并返回 HOME 后强制 RGB-D 重扫。目标和其它障碍仍是零容差。设为
# 0.0 即恢复严格回撤。
CLUTTER_PUSH_RECOVERY_PAD_PROXY_TOLERANCE = 0.0002
# Retrace interrupted approach / 中断接近原路返回
#
# Record the robot's measured arm qpos during approach and precontact. If the
# contact guard stops motion, reverse that measured history before returning to
# HOME instead of interpolating a new shortcut through clutter. This uses only
# robot joint state; simulator truth remains limited to triggering the contact
# stop and measuring post-contact object motion. Set False to restore the old
# direct planned-waypoint recovery.
# 接近和预接触期间记录机器人实测关节 qpos。接触守卫中止动作后，先倒放这段
# 实际轨迹，再回到 HOME，避免新的直线插值捷径扫过障碍。该路径只使用机器人
# 关节状态；仿真真值仍只用于触发接触停止和测量接触后物体位移。设为
# False 即恢复旧的计划路点回撤。
CLUTTER_PUSH_RETRACE_APPROACH_ON_INTERRUPT = True
CLUTTER_PUSH_RECOVERY_HISTORY_MIN_JOINT_DELTA = 0.0005
# Neutralize stale forward commands before retracing / 回放前清除残留前向指令
#
# A contact guard may stop while the position controller still holds a target
# several milliradians ahead of the measured joints. Starting recovery from
# that stale target first drives the arm farther into the obstacle. Synchronize
# the recovery command to measured qpos, then reverse the measured history.
# This uses robot state only. Set False to restore command-continuous recovery.
# 接触守卫中止时，位置控制器可能仍保留一个超前数毫弧度的目标。
# 若从该旧指令开始回撤，机械臂会先继续压向障碍。因此先把回撤目标
# 同步到机器人实测 qpos，再倒放实测接近轨迹。该操作只使用机器人
# 状态。设为 False 可恢复旧的连续指令回撤。
CLUTTER_PUSH_RECOVERY_SYNC_CTRL_TO_QPOS = True
# Push-stage interruption recovery / 推动阶段中断回撤
#
# A push that stops before its planned endpoint must not execute an unload path
# that assumes the endpoint was reached. Record measured push states, replay
# them in reverse, then continue through the measured approach history to HOME.
# Set False to restore the legacy endpoint-unload behaviour after a shortfall.
# 推动若在规划终点前中断，不得执行假设“已到终点”的卸力
# 路径。系统倒放实测推动轨迹，再沿实测接近轨迹返回 HOME。
# 设为 False 可恢复终点不足后仍走旧卸力路径的行为。
CLUTTER_PUSH_RETRACE_PUSH_ON_INTERRUPT = True
# Unload and recovery move while contact may still be present. Their joint
# interpolation step is intentionally lower than the ordinary precontact step;
# the former 1 mrad step produced about 55 mm/s reverse TCP motion in seed 5006.
# Endpoint telemetry later showed that 0.2 mrad still released a lateral load
# quickly enough to violate the 10 ms velocity-change envelope, so unload alone
# uses 0.1 mrad while free-space recovery keeps the validated 0.2 mrad step.
# 卸力与事故回撤时可能仍有接触，因此使用比普通预接触更小的
# 关节插值步长。seed 5006 中旧的 1 mrad 步长曾产生约 55 mm/s
# 的反向末端速度；后续遥测发现 0.2 mrad 仍会较快释放横向载荷，
# 因此仅将受力卸力降为 0.1 mrad，无接触回撤仍保持 0.2 mrad。
CLUTTER_PUSH_UNLOAD_STEP = 0.0001
CLUTTER_PUSH_RECOVERY_STEP = 0.0002
# Interrupted pushes first reverse only until selected-blocker contact has
# remained absent for 30 ms. The longer confirmation window rejects a brief
# contact gap followed by elastic blocker rebound; the later free-space
# retreat keeps its strict zero-contact guard and independent speed envelope.
# 中断推动先只反向到指定障碍接触连续 30 ms 消失。较长确认窗
# 会排除“短暂脱离后障碍回弹再接触”；之后的自由空间回撤
# 仍保持严格零接触守卫和独立速度包络。
CLUTTER_PUSH_INTERRUPT_RELEASE_SETTLE_STEPS = 30
# After the contact-free settle window, continue a short distance along the
# already measured reverse-push history before strict retreat.  This creates a
# real clearance margin instead of treating one contact-free pose as enough.
# It never authorizes a new path or forward object motion.  Set to 0.0 to
# restore immediate retreat after release confirmation.
# 接触连续消失并稳定后，继续沿已记录的反向推动轨迹退出少量关节
# 距离，使严格回撤从真实净空而不是“某一帧无接触”开始。
# 它不会生成新路径，也不授权继续向前推动。设为 0.0 可恢复原行为。
CLUTTER_PUSH_RELEASE_CLEARANCE_JOINT_DISTANCE = 0.001
# Minimal post-push experiment / 最小推动后闭环实验
#
# After any push, reverse only the measured push history until selected-blocker
# contact disappears. Then replay the contact-free precontact/approach history
# to HOME and request a fresh RGB-D scan. Set False to restore the legacy
# staged unload/release controller without changing planning.
# 每次推动后，只倒放实测 push 轨迹直到当前障碍接触消失；
# 然后倒放无接触的 precontact/approach 轨迹返回 HOME 并重扫。
# 设为 False 即恢复原有分阶段卸力逻辑。
CLUTTER_PUSH_SIMPLE_HOME_RETRACE = True
CLUTTER_PUSH_RECOVERY_TCP_SPEED_LIMIT = 0.005
CLUTTER_PUSH_RECOVERY_TCP_ACCEL_LIMIT = 0.10
# Pad-only solid completion / 仅夹垫使用的障碍实体补全
#
# A high-confidence RGB-D occupancy may omit the hidden side that a passive pad
# sweeps through. During fixed-root approach only, check named pad proxies
# against the observation-derived solid OBB volume. Other robot parts keep the
# surface-cloud rule, and uncertain occupancies are never completed this way.
# Set False to restore surface-only pad checking.
# 高置信 RGB-D 占用仍可能缺少非受力夹垫将要扫过的背面。仅在固定爪根接近
# 阶段，用观测建立的实体 OBB 检查有名夹垫代理。其他机器人部件继续使用表面
# 点云，不确定占用也不使用该补全。设为 False 即恢复夹垫的纯表面检查。
CLUTTER_PUSH_STRICT_PAD_SOLID_COMPLETION = True
# Pad pushing uses the -0.1 rad closed limit so the two fingertips form the
# narrowest available pushing face. Root pushing remains at neutral 0 rad via
# ``CLUTTER_PUSH_ROOT_GRIP_TARGET`` below; this trial therefore changes only
# the selected fixed-pad contact profile.
# 爪尖推动使用 -0.1 rad 闭合极限，使两个爪尖形成最窄的可用推面。
# 下方爪根推动仍保持 0 rad 中性姿态，因此本试验只改变选中
# fixed-pad 接触模式时的夹爪开度。
CLUTTER_PUSH_CENTERED_GRIP = True
CLUTTER_PUSH_GRIP_TARGET = -0.1
# A fixed-root push does not need an open jaw. Closing to the neutral 0 rad
# posture keeps the passive root and fingertip swept volume compact while the
# fixed broad face remains the sole pusher. Pad pushes keep the value above.
# 根部推动不需要张开夹爪。0 rad 中性闭合姿态可缩小活动爪根与指尖
# 的扫掠体积，而固定宽根部仍是唯一计划推面。夹垫推动保留上方数值。
CLUTTER_PUSH_ROOT_GRIP_TARGET = 0.0
CLUTTER_PUSH_LEGACY_GRIP_TARGET = 0.60
# Face-centre contact only / 仅使用侧面中心接触
#
# Keep the pusher on the centre line of the selected observed OBB side face.
# Edge and half-edge offsets can make a nominally straight translation load an
# object corner and introduce yaw or lateral drift. Set True to restore the
# legacy centre/half-edge/edge contact family.
# 推动接触点保持在所选观测 OBB 侧面的中心线上。半边缘和完整边缘候选即使
# 推动方向为面法向，也可能对棱角施力并引入旋转或侧漂。设为 True 可恢复
# 旧的“中心、半边缘、完整边缘”候选族。
CLUTTER_PUSH_EDGE_CONTACT_ENABLED = False
CLUTTER_PUSH_EDGE_CONTACT_OVERHANG = 0.003
# Ported from 06_active_search CONTACT_GAP. The original value describes the
# fingertip FACE clearance. Our TCP is the fixed-pad centre, so its known half
# depth must be added to preserve the same physical 8 mm standoff.
CLUTTER_PUSH_PAD_HALF_DEPTH = 0.006
CLUTTER_PUSH_ROOT_HALF_DEPTH = 0.006
# Fused RGB-D points may protrude slightly beyond the robust OBB face. Keep the
# root TCP 1 mm farther upstream during precontact and add the same distance to
# commanded travel, preserving the planned final endpoint without relaxing any
# collision tolerance. / 融合 RGB-D 点可能略微伸出稳健 OBB 推面。预接触时
# 让爪根 TCP 额外外退 1 mm，并把同样距离补入指令行程；规划终点不变，
# 碰撞容差也不放宽。
CLUTTER_PUSH_ROOT_OBSERVED_STANDOFF = 0.001
# Minimum root TCP height above the support plane.  The fixed and moving
# fingertips extend about 64 mm below the broad root TCP in the admissible
# straight-push roll family; 68 mm includes a small platform-clearance margin.
# 根部 TCP 相对支撑面的最低高度。允许的直推滚转姿态下，两侧爪尖会比根部
# TCP 低约 64 mm；取 68 mm 可留下少量平台净空。
CLUTTER_PUSH_ROOT_MIN_HEIGHT_ABOVE_SUPPORT = 0.068
# Observation-adaptive root contact height / 观测自适应根部接触高度
#
# Tall single blockers need the broad root TCP above the 68 mm fingertip-floor
# limit to keep the wrist and opposite jaw clear during long horizontal pushes.
# Use one height derived from the observed support-to-top extent: 75% of the
# height, capped at 80 mm and one occupancy voxel below the observed top. Short
# blockers retain the 68 mm physical floor. This is a single deterministic
# candidate, not a scene-specific or exhaustive height search. Set the switch
# to False to restore the previous fixed 68 mm minimum.
#
# 高大的单障碍在长距离水平推动时，根部 TCP 需高于 68 mm 的
# 爪尖平台净空下限，以给手腕和对侧夹爪留出空间。根据观测到的
# “支撑面到顶面”高度只计算一个确定性接触高度：取 75%，上限
# 80 mm，且至少低于观测顶面一个体素。矮障碍仍使用 68 mm 下限。
# 关闭开关即恢复原固定下限逻辑。
CLUTTER_PUSH_ROOT_ADAPTIVE_CONTACT_HEIGHT = True
CLUTTER_PUSH_ROOT_CONTACT_HEIGHT_FRACTION = 0.75
CLUTTER_PUSH_ROOT_CONTACT_HEIGHT_MAX = 0.080
CLUTTER_PUSH_PRECONTACT_FACE_GAP = 0.008
CLUTTER_PUSH_PAD_CONTACT_GAP = CLUTTER_PUSH_PAD_HALF_DEPTH + CLUTTER_PUSH_PRECONTACT_FACE_GAP
# `shove_distance` 表示物块需要移动的距离。夹爪指令额外加入 8 mm 接触间隙，
# 防止自由靠近段占用推动行程，导致物块在规划点之前停止。
CLUTTER_PUSH_COMPENSATE_PRECONTACT_GAP = True
# Single-blocker long root push / 单障碍根部长行程推动
#
# A single endpoint lets joint interpolation bow away from the intended
# Cartesian force line.  For fixed-root travel above 50 mm, solve deterministic
# waypoints every 25 mm and audit observed geometry every 4 mm.  Disable the
# switch to restore the former endpoint-only interpolation.
# 单终点关节插值可能偏离笛卡尔受力直线。固定爪根推动超过 50 mm 时，每
# 25 mm 求解一个确定性路点，并每 4 mm 审计一次观测几何；关闭开关即可
# 恢复旧的仅终点插值。
CLUTTER_PUSH_SINGLE_ROOT_LONG_STROKE_ENABLED = True
CLUTTER_PUSH_SINGLE_ROOT_LONG_STROKE_THRESHOLD = 0.050
CLUTTER_PUSH_SINGLE_ROOT_LONG_STROKE_WAYPOINT_STEP = 0.025
CLUTTER_PUSH_SINGLE_ROOT_LONG_STROKE_SAMPLE_STEP = 0.004
# Zero-displacement recovery is independent from the three successful scene
# actions. A blocker that has already consumed this budget is filtered before
# another physical command is issued. / 零位移恢复与三次有效清障
# 预算相互独立；预算用完后，执行前就会过滤已冷却障碍。
ZERO_MOTION_RECOVERY_BUDGET = 2
# The percentile trims isolated segmented-depth outliers while recovering the
# outer face along each OBB axis. Contact is still the centre-line/face
# intersection, never the off-centre point that supplied an extreme projection.
# 百分位只用于剪掉分割深度离群点，并沿 OBB 局部轴恢复外表面。
# 最终接触点仍是中心线与侧面交点，不使用产生极值投影的偏心点。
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
# Terminal convergence is judged in task space after the reference path is
# complete. A 0.1 mm projection gain counts as progress; one simulated second
# without that gain returns an explicit shortfall. Every waypoint also has a
# 30 s simulation-time ceiling, preventing recording or feedback oscillation
# from creating an unbounded controller loop. These guards do not relax force,
# collision, or measured-joint tracking limits.
# 参考路径完成后，终点收敛改用任务空间判断：投影累计前进 0.1 mm 视为
# 有进展；连续 1 个仿真秒没有该进展则明确报告终点不足。每个路点另设
# 30 个仿真秒的绝对上限，防止录像或反馈振荡造成无限循环。这些门控不
# 放宽推力、碰撞或实测关节跟踪限制。
CLUTTER_PUSH_ENDPOINT_PROGRESS_EPSILON = 0.0001
CLUTTER_PUSH_ENDPOINT_NO_PROGRESS_TIME = 1.0
CLUTTER_PATH_MAX_WAYPOINT_SIM_TIME = 30.0
# Smooth leverage-aware push profile / 杠杆风险自适应平滑推动
#
# Contact height alone does not determine tipping. The executor compares the
# observed contact height with the support half-width in the push direction.
# A high leverage ratio gradually selects a slower static-friction startup,
# lower command lead during sliding, and an earlier terminal taper. Set the
# feature switch to False to restore the exact legacy motion parameters. At
# full risk, interpolation advance keeps a 0.005 floor instead of the accidental
# 0.0005 value that made an 80 mm root push take tens of thousands of steps.
# The existing TCP speed, acceleration, tracking, and contact limits still
# provide the physical smoothing.
# Restore the four values below to 0.040/0.015/0.025/0.012 to recover the
# pre-20260803 high-leverage profile.
# 接触高度本身不能决定是否倾倒。执行器比较“观测接触高度”和“推动方向
# 支撑半宽"；杠杆比越高，静摩擦启动越慢、滑动时指令超前越小、终点减力
# 越早。高杠杆候选的插值推进下限保持为 0.005，不再使用会让
# 80 mm 根部推动产生数万步的意外 0.0005。现有 TCP 速度、加速度、
# 跟踪和接触门限仍负责物理平滑性。关闭开关即可精确恢复
# 旧运动参数。将下列四项恢复为 0.040/0.015/0.025/0.012，可回退到
# 20260803 启动峰值修正前的高杠杆配置。
CLUTTER_PUSH_LEVERAGE_PROFILE_ENABLED = True
CLUTTER_PUSH_LEVERAGE_LOW = 0.60
CLUTTER_PUSH_LEVERAGE_HIGH = 1.40
CLUTTER_PUSH_HIGH_LEVERAGE_START_ADVANCE = 0.020
CLUTTER_PUSH_HIGH_LEVERAGE_MIN_ADVANCE = 0.005
# This value advances a fraction of the discretized joint-path index; it is
# not a Cartesian distance. 0.010 avoids tens of thousands of duplicate
# controller iterations while the separate TCP limits remain authoritative.
# 该值是离散关节路径索引的推进比例，不是笛卡尔距离。0.010 可避免
# 数万次重复控制循环，物理速度仍由独立 TCP 速度/加速度门限决定。
CLUTTER_PUSH_HIGH_LEVERAGE_CONTACT_ADVANCE = 0.010
CLUTTER_PUSH_CONTACT_RAMP_DISTANCE = 0.040
CLUTTER_PUSH_HIGH_LEVERAGE_TERMINAL_TAPER_DISTANCE = 0.022
# Contact-zone TCP speed and tracking envelope / 接触区 TCP 速度与跟踪包络
#
# Begin limiting planar TCP command speed 15 mm before the planned contact
# projection. The 20 mm/s limit applies only to the shove path; it prevents the
# first position-control sample from striking the blocker at the previously
# measured 0.455 m/s. Before that path starts, synchronize control targets to
# measured joints. During the shove, never issue another path sample while any
# arm joint lags by more than 1 mrad; release excess command error instead of
# letting the physical arm cut across a collision-checked joint-space corner.
# Set the speed limit to 0 or disable synchronization/relaxation to restore the
# previous executor behavior.
#
# 在规划接触投影前 15 mm 开始限制 TCP 平面指令速度。20 mm/s 上限只作用于
# 推动路径，避免首个位置控制采样以此前测得的 0.455 m/s 撞击障碍。推动开始前
# 先把控制目标同步到实测关节；推动中任一机械臂关节滞后超过 1 mrad 时，不再
# 发送下一轨迹采样，并释放多余指令误差，防止真实机械臂在已检查的关节路径
# 拐角处“抄近路”。将速度上限设为 0，或关闭同步/释放开关，即可恢复旧行为。
CLUTTER_PUSH_CONTACT_TCP_SPEED_LIMIT = 0.005
# Bound the rate at which the planar TCP command-speed cap can rise from the
# measured TCP speed. The 1 m/s^2 command limit sits below the 2 m/s^2 object
# acceptance envelope and reduces stored servo energy before static friction
# breaks. Set to 0 to restore speed-only limiting.
# 平面 TCP 命令速度从实测速度向上增长时，再施加 1 m/s^2 加速度上限；它低于
# 实体运动验收对应的 2 m/s^2，可减少克服静摩擦前积累的伺服能量。设为 0
# 即恢复仅限速度的旧行为。
CLUTTER_PUSH_CONTACT_TCP_ACCEL_LIMIT = 0.25
# Privileged simulation feedback is allowed to confirm post-contact motion.
# Before sliding, force above the slow threshold releases stored servo error;
# after motion begins, an instantaneous blocker-speed trigger applies a stronger
# release. Both controls only alter execution compliance, never planning.
# 特权仿真反馈只用于确认接触后的运动状态。尚未滑动时，超过减速力门限便
# 释放伺服积累误差；开始滑动后，瞬时障碍速度触发更强阻尼。两者只影响执行
# 顺应性，不参与任何规划。
CLUTTER_PUSH_PRIVILEGED_MOTION_DAMPING_SPEED = 0.015
CLUTTER_PUSH_PRIVILEGED_MOTION_DAMPING_BLEND = 0.10
CLUTTER_PUSH_CONTACT_SPEED_LIMIT_DISTANCE = 0.015
# Free-space motion remains at 1 mrad. Only after the declared pusher has
# touched the selected blocker may position control use this bounded extra
# authority to overcome static friction; force and no-progress guards remain.
# 自由空间仍保持 1 mrad。只有声明的推力部件已接触指定障碍
# 后，位置控制才可使用该有界额外权限克服静摩擦；限力和
# 无进展守卫仍然生效。
CLUTTER_PUSH_CONFIRMED_CONTACT_PATH_TRACKING_MAX = 0.003
# Interrupted pushes that finish within this robot-TCP error may use the
# already validated endpoint-local reverse-and-lift route. Farther failures
# still unload through measured history. / 中断推动的机器人 TCP
# 距终点低于此值时，可使用已验证的终点局部后退并抬升路径。
CLUTTER_PUSH_INTERRUPT_ENDPOINT_UNLOAD_MAX_TCP_ERROR = 0.008
CLUTTER_PUSH_SYNC_CTRL_BEFORE_CONTACT = True
# High-leverage static-friction compliance. The loading threshold is relative
# to the state-conditioned no-contact current baseline. Once crossed, the
# controller yields part of its joint tracking error instead of storing more
# position-control force against a stationary obstacle.
# 高杠杆静摩擦顺应：加载门限相对于状态相关空载电流基线；越过门限后，
# 控制器释放部分关节跟踪误差，不再持续对静止障碍积累位置控制力。
CLUTTER_PUSH_HIGH_LEVERAGE_LOADING_RATIO = 1.02
CLUTTER_PUSH_HIGH_LEVERAGE_LOADING_DELTA = 0.10
CLUTTER_PUSH_HIGH_LEVERAGE_RELEASE_RATIO = 0.92
CLUTTER_PUSH_HIGH_LEVERAGE_RELAX_BLEND = 0.45
# Planned-contact latch / 计划接触锁存
#
# A virtual TCP crossing the observed object face is not sufficient evidence
# that a physical pusher actually loaded the object.  Require a small increase
# above the pose-conditioned no-contact current before allowing the remaining
# long stroke.  This is robot-observable and does not use MuJoCo contact truth.
# Disable the switch to restore the previous fixed-root-only confirmation.
#
# 虚拟 TCP 越过观测物体表面，并不证明真实推面已经对物体加载。
# 长行程继续前，要求电流相对本姿态空载基线有一个小而可重复的增量。
# 该信号完全来自机器人可观测电流，不读取 MuJoCo 接触真值。
CLUTTER_PUSH_REQUIRE_OBSERVED_LOADING = True
CLUTTER_PUSH_MIN_CONTACT_EFFORT_RISE = 0.020
# Planning-time geometry guard.  It uses only robot FK and segmented RGB-D
# occupancy: the pads may be the intentional pusher, while the jaw roots must
# remain clear throughout approach and shove.  Disable this switch to restore
# the pre-20260720 IK-only push candidate screening.
CLUTTER_PUSH_GEOMETRY_GUARD = True
CLUTTER_PUSH_FORBIDDEN_CONTACT_GEOMS = ("fixed_root_col", "moving_root_col")
CLUTTER_PUSH_GEOMETRY_MARGIN = 0.001
# Observed target points are expanded by 1 mm when screening the complete
# approach and shove path. / 完整接近与推动路径筛选时，将观测目标点云外扩 1 mm。
CLUTTER_PUSH_TARGET_GEOMETRY_MARGIN = 0.001
CLUTTER_PUSH_GEOMETRY_SAMPLES = 7
# Startup-to-coupled push model / 启动到同步跟随推动模型
#
# Before blocker motion is confirmed, planning permits at most 3 mm of pusher
# travel while the blocker remains stationary. Once motion is confirmed, the
# blocker is treated as coupled to the pusher with no accumulating lag. If the
# blocker has not moved by the startup limit, execution stops and retreats.
# 在确认障碍开始移动前，规划最多允许推动器前进 3 mm 而障碍保持静止。
# 一旦确认移动，障碍按与推动器同步跟随处理，不再累积滞后。到达启动
# 上限仍未移动时，执行器会停止并安全回撤。
CLUTTER_PUSH_STARTUP_COUPLING_ENABLED = True
CLUTTER_PUSH_MAX_UNCONFIRMED_TRAVEL = 0.003

# Legacy bounded-lag rollback / 旧有界滞后回退
# These values are used only when ``CLUTTER_PUSH_STARTUP_COUPLING_ENABLED`` is
# false. / 仅在关闭新的启动同步开关时使用。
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
# Depth and segmentation are rendered in separate passes. At a silhouette,
# rasterization can assign the semantic ID of one surface to depth from the
# neighboring surface. Keep only pixels whose complete local neighborhood has
# the same geom ID before producing target or blocker point clouds.
# 深度和分割由不同渲染通道生成。物体轮廓处可能出现“语义 ID 属于
# 当前物体、深度来自相邻表面”的像素；转点云前仅保留局部邻域内
# geom ID 完全一致的内部像素。
RGBD_GEOM_INTERIOR_EROSION_PIXELS = 1
CLUTTER_LOCAL_CLEAR_ENABLED = True
CLUTTER_LOCAL_CLEAR_SHOVES = (0.035, 0.05, 0.07, 0.11, 0.16)
# Absolute floor for the target-centre push-line guard. The planner combines
# this 10 mm floor with the observed target XY half-size plus the margin below,
# so the effective value is 14 mm for the nominal 24 mm cube and 18 mm for the
# enlarged 32 mm cube. Full robot-versus-target swept-geometry checks remain
# mandatory after this inexpensive coarse gate.
# 目标中心推动线保护的绝对下限。规划器会把这个 10 mm 下限与观测目标的
# XY 半尺寸及下方余量组合：标准 24 mm 方块的有效门限为 14 mm，放大后的
# 32 mm 方块仍为 18 mm。该廉价粗筛之后仍必须通过整机与目标的扫掠几何检查。
CLUTTER_LOCAL_CLEAR_KEEP_OUT = 0.010
CLUTTER_LOCAL_CLEAR_TARGET_HALF_MARGIN = 0.002
# Height-aware coarse target keepout / 高度感知的目标粗筛保护
#
# A close XY push line is rejected immediately while the selected contact site
# is at or below the observed target top plus this margin. A higher contact is
# not declared safe here: it is only allowed to continue into the mandatory
# full robot-versus-target swept-geometry guard. Set the switch to False to
# restore the previous unconditional 2-D centreline rejection.
# 当推动中心线在 XY 中距目标过近，且选定接触位点不高于“观测目标顶面
# + 余量”时仍立即拒绝。高位候选在此不会被直接判安全，只是允许继续进入
# 必须通过的整机-目标三维扫掠几何守卫。关闭开关即恢复原无条件二维否决。
CLUTTER_PUSH_HEIGHT_AWARE_TARGET_KEEP_OUT = True
CLUTTER_PUSH_TARGET_VERTICAL_MARGIN = 0.005
# Straight side-face pushing / 仅沿障碍侧面法向正推
#
# When enabled, local-clear and hidden-target reveal planners may only command
# an observed OBB side-face normal. They no longer add target-away, tangent,
# world-axis, or rotated reveal-cone directions. For uncertain occupancies the
# conservative fallback is the four world axes. Disable this switch to restore
# the previous direction fan without changing any other push setting.
# 开启后，局部清障和隐藏目标揭露规划只能沿观测 OBB 的侧面法向推动，
# 不再添加远离目标、切向、世界轴或旋转方向锥候选。占用不确定时保守退回
# 四个世界轴方向。关闭本开关即可恢复旧方向扇，不改变其他推动参数。
CLUTTER_STRAIGHT_PUSH_ONLY = True
# Generate local-clear directions from accessible observed OBB faces before
# trying the legacy away/tangent/world-axis direction fan. Face-first candidates
# receive a bounded deterministic IK search; every target, platform, clutter,
# and full swept-geometry guard still applies. This remains experimental and is
# disabled by default because current large-blocker trials are still rejected
# by the opposite jaw root. Enable explicitly for controlled comparisons.
# 局部清障先根据可接近的观测 OBB 侧面生成方向，再尝试旧的远离/切向/世界轴
# 方向扇。面优先候选使用有界确定性 IK，但仍须通过现有目标、平台、其他
# 障碍和完整扫掠几何守卫。当前大障碍实验仍会被对侧夹爪根部守卫拒绝，因此
# 默认关闭；仅在受控对比实验中显式开启。
CLUTTER_FACE_FIRST_PUSH_ENABLED = False
# Bound the extra IK work for one observed-face direction. The face candidate
# adds geometric diversity, not another exhaustive IK search.
# 限制单个观测侧面方向的额外 IK 计算：该候选只补充几何方向，不再复制一轮
# 穷举式 IK 搜索。
CLUTTER_FACE_FIRST_IK_SEEDS = 1
CLUTTER_FACE_FIRST_TILT_DEGREES = (0, 45, 90)
# A local clear may make safe partial progress and then rescan instead of
# requiring one long IK trajectory to reach the final grasp clearance. The
# strict waypoint IK/contact guards still apply to every incremental shove.
CLUTTER_LOCAL_CLEAR_INCREMENTAL = True
CLUTTER_LOCAL_CLEAR_SINGLE_SHOVE_MAX = 0.035
CLUTTER_LOCAL_CLEAR_INCREMENTAL_MAX_SHOVE = 0.035
CLUTTER_LOCAL_CLEAR_MIN_GAP_PROGRESS = 0.012
CLUTTER_LOCAL_CLEAR_MAX_TARGET_LOSS = 0.35
# Keep the complete observed OBB on the platform with a 10 mm edge reserve.
# The previous 12 mm reserve made the stable face-normal exit stop roughly
# 2 mm inside the 60 mm target workspace in the distributed triple scene.
# 保证观测 OBB 完整留在平台内并保留 10 mm 边缘余量。旧的 12 mm 余量会
# 让稳定正推在分散三障碍场景中停在目标 60 mm 工作区内约 2 mm。
CLUTTER_PLATFORM_KEEP_MARGIN = 0.010
CLUTTER_MIN_PUSH_TRAVEL = 0.012
# Scene-action accounting / 场景动作预算记账
#
# A safely interrupted push whose observation-derived displacement is below
# 1 mm is retained in diagnostics but does not consume the finite scene-action
# budget. The episode cycle cap still prevents endless zero-progress retries.
# 安全中止且观测位移不足 1 mm 的推动仍写入诊断，但不消耗有限的场景动作
# 预算；回合循环上限仍会阻止无进展动作无限重试。
SCENE_ACTION_MIN_EFFECTIVE_PUSH_DISTANCE = 0.001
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
# Privileged simulator-force ceiling for coupled blockers. Observable-effort
# rollback mode uses its independent residual threshold above.
# 特权仿真模式的组合障碍力上限；可观测回退模式使用上方独立残差门限。
ADJACENT_GROUP_PUSH_FORCE_ABORT_THRESHOLD = 30.0

# Observation-limited occupancy used by grasp, push, and relocation planning.
# Raw AABBs remain available for diagnostics and rollback compatibility.
ROBUST_OBJECT_OCCUPANCY = True
OCCUPANCY_VOXEL_SIZE = 0.004
OCCUPANCY_CENTER_SPREAD_LIMIT = 0.015
# Per-view visible-surface medians move naturally when opposite object faces
# become visible. Treat the absolute limit as a floor and scale the effective
# limit with the fused XY OBB half-diagonal.
OCCUPANCY_CENTER_SPREAD_RELATIVE_LIMIT = 0.85
# Build robust bounds from the union of occupied voxels, not from raw pixel
# counts. This keeps one dense top-down image from overwhelming older side
# observations. / 用占用体素并集而不是原始像素数计算稳健边界，
# 避免一幅密集顶视图淹没旧的侧面观测。
OCCUPANCY_VOXEL_LOW_PERCENTILE = 1.0
OCCUPANCY_VOXEL_HIGH_PERCENTILE = 99.0
# Anchor the platform support only when RGB-D already reaches within two
# occupancy voxels of it. This confirms visible support instead of inventing a
# bottom for a fully unseen or suspended object. / 只有 RGB-D 已到达平台
# 两个体素以内时才锚定底面，不为未见或悬空物体虚构底面。
OCCUPANCY_SUPPORT_ANCHOR_VOXELS = 2.0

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
# If the highest-ranked observed occluder has no feasible push/relocation plan,
# try the next observation-implicated blocker before failing the episode. This
# is permitted only while the rejected candidate produced no physical motion.
# Any successful alternative action returns to the normal RGB-D rescan loop,
# where all blockers, including the previously unavailable one, are reranked.
# 若最高优先级遮挡物没有可行推动/搬移方案，且尚未产生实际物理动作，则尝试
# 下一个由观测阴影关联的障碍。替代动作成功后必须回到正常 RGB-D 重扫循环，
# 重新评估包括原不可达障碍在内的全部障碍。关闭此开关可恢复单障碍失败即停。
ALTERNATE_BLOCKER_ON_PLANNING_FAILURE = True
# Keep only symbolic, episode-local exploration history across post-clear
# rescans. Fresh RGB-D always rebuilds geometry, while blockers with fewer
# completed search-clear actions are tried first. Disable to restore the raw
# per-scan occluder order.
# 清障重扫后只保留“哪些障碍已处理过”的回合级符号记忆，不保留过期点云。
# 已完成搜索清障次数更少的障碍优先；关闭后恢复每轮纯观测排序。
SEARCH_CLEAR_EXPLORATION_MEMORY_ENABLED = True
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

# Grasp approach paths use a smaller *total* observation margin than scanning
# and clearing.  The value already includes any voxel-radius allowance: callers
# must not add half a voxel again.  This changes only pregrasp route filtering;
# MuJoCo execution contacts, platform checks, NBV, and push safety keep their
# existing margins.
#
# 抓取接近路径使用独立的“总观测余量”，其中已经包含体素半径补偿，调用方
# 不得再次叠加半个体素。本参数只影响预抓取路线筛选；MuJoCo 实际接触、平台、
# NBV 和推动安全门限保持不变。
GRASP_APPROACH_OCCUPANCY_TOTAL_MARGIN = 0.001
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
# Hidden-target reveal uses the same face-centre rule as local clearing. The
# legacy rollback tuple is ``(0.0, -0.5, 0.5, -1.0, 1.0)``.
# 隐藏目标揭露推动与普通清障统一只用侧面中心。旧候选族可通过恢复元组
# ``(0.0, -0.5, 0.5, -1.0, 1.0)`` 回退。
BLOCKER_REVEAL_LATERAL_FRACTIONS = (0.0,)
BLOCKER_REVEAL_CONTACT_HEIGHT_FRACTIONS = (0.50, 0.35, 0.65)
BLOCKER_REVEAL_TILT_DEGREES = (0, 30, 60, 90)
# Align the selected physical pusher at the raised stand-off before descending.
# The legacy position-only high pose remains the second candidate and can be
# restored exclusively by setting this tuple to ("position_only",).
# 在高位接近点先对齐真实推动面，再下降到低位预接触点。旧的位置优先高位
# 姿态仍作为第二候选；设为 ("position_only",) 即可完全回退旧行为。
BLOCKER_REVEAL_HIGH_APPROACH_MODES = ("push_aligned", "position_only")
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
# Build the target collision solid from the fused/completed cloud after voxel
# deduplication and robust percentile filtering. GraspNet still consumes the
# original filtered point cloud; this OBB is only the preclose safety model.
# 将融合/补全目标点云先做体素去重和稳健分位过滤，再建立抓取前碰撞 OBB。
# GraspNet 仍使用原滤波点云，该 OBB 只服务于接近安全检查。
GRASP_PREFLIGHT_TARGET_OBB_VOXEL_SIZE = 0.002
GRASP_PREFLIGHT_TARGET_OBB_LOW_PERCENTILE = 2.0
GRASP_PREFLIGHT_TARGET_OBB_HIGH_PERCENTILE = 98.0
GRASP_PREFLIGHT_TARGET_OBB_CACHE_SIZE = 4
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
# Collision-aware route from the measured scan pose to pregrasp. The strict
# pregrasp-to-grasp descend remains one direct checked segment. A bounded local
# detour is preferred; HOME is considered only when that search fails.
# 从实测扫描姿态到预抓取姿态的无碰路由参数。预抓取到抓取
# 的下降段仍是一条严格检查的直达路线；优先局部绕行，失败后才考虑 HOME。
GRASP_APPROACH_ROUTE_MAX_NODES = 72
GRASP_APPROACH_ROUTE_MAX_STEP = 0.18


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
# MuJoCo's passive GLFW viewer exits on a daemon UI thread. Give that thread a
# short grace period after ``Handle.close()`` so Python does not unload GLFW
# while native teardown is still running.
# MuJoCo 被动 GLFW viewer 在后台 UI 线程退出。关闭 Handle 后短暂等待，避免
# Python 在原生清理尚未完成时卸载 GLFW，从而触发进程退出阶段的段错误。
GUI_CLOSE_SETTLE_SECONDS = 0.35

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
