"""search.py 可调参数 / Tunable parameters for search.py (06_active_search).

修改本文件中的常量即可调整搜索 / 推动 / 感知 / 可视化行为，无需触碰 search.py
的核心逻辑。Edit the constants here to tweak behaviour without touching search.py.

模型派生量（M、各 geom/site id、SCALE、FINGER 集合等）仍留在 search.py 顶部，
因为它们要在 import MuJoCo 模型后才能算出，不是"调参旋钮"。
Model-derived values (M, geom/site ids, SCALE, the FINGER set, ...) stay in
search.py -- they're computed from the loaded model at import time.

分组 / Sections:
  1. 平台几何      Platform geometry
  2. 机械臂姿态    Robot pose
  3. 推动行为      Push behaviour
  4. 扫描与感知    Scan & perception
  5. 可视化叠加层  Visualisation overlays
  6. 测试场景      Test scaffolding
"""

# =============================================================================
# 1. 平台几何 / Platform geometry
# =============================================================================

# 平台顶面 z（米）。必须与 model/search_scene.xml 中 platform 的 pos 匹配。
# Platform top z (m). MUST match the platform geom's pos in search_scene.xml.
PLAT_TOP = 0.05

# 平台 xy 边界（米）：xmin, xmax, ymin, ymax。已向机器人左右两侧加宽。
# Platform XY edges (m): xmin, xmax, ymin, ymax. Widened to the robot's L/R sides.
PX0, PX1, PY0, PY1 = 0.13, 0.33, -0.27, 0.27


# =============================================================================
# 2. 机械臂姿态 / Robot pose
# =============================================================================

# 夹爪闭合关节角；越负越闭合。推动时夹爪闭合成一个平推面。
# Gripper "closed" joint target; more negative = tighter. Closed jaw = flat pusher.
GRIP_CLOSED = -0.1

# 休息 / "看平台" 姿态：6 个受控关节（pan / lift / elbow / wrist / wrist_roll / gripper）。
# Resting / "look at the platform" pose: 6 controlled joints.
HOME = (0.0, -0.8, 0.6, 0.6, 0.0, GRIP_CLOSED)

# gripperframe 站点沿推动方向位于指尖前方的距离（米，按 sin(倾角) 缩放）。瞄准时把目标
# 前移此值，让指尖落在物体表面。改前请慎重 —— 与机械臂模型耦合。
# Gripperframe sits this far ahead of the fingertips along the push direction (m,
# scaled by sin(tilt)). Handle with care -- coupled to the arm model.
FINGER_OFFSET = 0.05


# =============================================================================
# 3. 推动行为 / Push behaviour
# =============================================================================

# 力反馈阈值（牛）：sweep 时接触力超过此值就把推进速率乘 SLOW_FACTOR 减速（下限 MIN_ADV），
# 力降了再乘 RECOVER_FACTOR 恢复。比 cat_loop 的 6.0 低 -> 推动更温和。
# Contact-force threshold (N): during the sweep, when felt force exceeds this the
# advance rate is multiplied by SLOW_FACTOR (floored at MIN_ADV); when it eases the
# rate recovers by RECOVER_FACTOR. Lower than cat_loop's 6.0 -> a gentler push.
PUSH_FORCE_THRESH = 4.0
SWEEP_START_ADV = 0.15   # sweep 启动推进速率（慢启动，第一下接触温和）/ gentle start rate
SLOW_FACTOR = 0.5        # 超阈减速系数 / multiplier when above threshold
MIN_ADV = 0.08           # 减速下限 / floor on the slowed rate
RECOVER_FACTOR = 1.08    # 恢复系数（放缓加速，别冲）/ slow ramp back toward full speed

# 推动 sweep 的每帧关节步长（弧度）。越小越缓、位控误差越小、推力越温和。
# Per-tick joint advance (rad) for the push sweep. Smaller = gentler.
PUSH_STEP = 0.0025

# 指尖停在障碍近边外侧的间隙（米）：先停在外面，再靠 sweep 温和贴上去，避免冲撞出大力。
# Fingertip stops this far OUTSIDE the obstacle's near edge (m): the sweep then makes
# contact gently instead of slamming in (that slam was the old force spike).
CONTACT_GAP = 0.008

# 推动 sweep 目标越过障碍远边的余量（米）。sweep 会在夹爪越过远边时提前停（露出即停），
# 此值只是给一个略远的目标点，确保障碍确实离开它原本的占据框。
# Margin past the obstacle's far edge for the sweep target (m). The sweep STOPS early
# once the gripper crosses the far edge; this just aims a touch beyond it.
REVEAL_MARGIN = 0.06


# =============================================================================
# 4. 扫描与感知 / Scan & perception
# =============================================================================

# 判定"看清目标"的洋红像素阈值。低于此值（如遮挡漏光 ~50px）不算真正看到 —— 真实
# 露出通常 270+。Magenta-pixel threshold for a CLEAR capture. Below this (e.g. ~50px
# of leakage through an occluder) doesn't count -- a real reveal is 270+.
TARGET_SEEN_PX = 100

# 扫描位姿：抬高的俯视排 + 斜视排，跨 pan 扫过平台。pan 偏正以覆盖 -y 侧 —— 腕部相机装在
# +y 偏置处，看 -y（cyan）需要更大的 pan。抬高让扫描时夹爪远离障碍顶面，不擦碰。
# Scan poses: a raised top-down row + an oblique row, swept across pan. Pan is biased
# toward +pan to cover the -y side (the wrist cam sits +y off-axis, so the -y obstacle
# needs a larger pan). Raised so the fingers clear obstacle tops while scanning.
SCAN_POSES = [
    (j0, -1.20, 0.60, 1.50, 0.0, GRIP_CLOSED)
    for j0 in (-0.35, 0.05, 0.45, 0.78)
] + [
    (j0, -1.75, 1.00, 1.35, 0.0, GRIP_CLOSED) for j0 in (-0.30, 0.10, 0.50, 0.78)
]

# 主动视觉（active vision）：扫描后若没看到目标，机器人不是直接推物体，而是先找出具体的视线
# 盲区网格，针对每个盲区算一个能直接看进去的相机位姿（越过矮障碍俯视进去）并 IK 过去看。只有
# 当某盲区任何可达视角都看不进去（目标被真正遮死）时，才推开挡在它前面的障碍。
# Active vision: after the scan, instead of pushing, the robot locates the actual line-of-sight blind
# grid regions and, for each, aims the wrist cam straight in from an overhead vantage (over the short
# occluder) via camera-pose IK. Only a region NO reachable viewpoint can see into triggers a push of
# the occluder fronting it.

COVERAGE_RES = 0.02         # 可见地面 / 盲区网格分辨率（米）/ floor-coverage & blind grid cell size (m)
BLIND_MIN_CELLS = 5         # 小于这么多格的盲区忽略（噪声）/ ignore blind clusters smaller than this

# 看进盲区的俯视视点候选：相机抬到盲区上方 LOOK_HEIGHTS 高度、并朝 base 方向回退 LOOK_BACKOFFS，
# 使视线越过矮障碍顶面斜插进盲区。LOOK_REACH_TOL 是相机位姿 IK 容差，LOOK_COVERED_FRAC 是判定
# "盲区已被这次观察覆盖（里面没有目标）"的可见格子占比阈值。
# Overhead vantages for looking into a blind region: lift the cam to LOOK_HEIGHTS above the region and
# back off LOOK_BACKOFFS toward the base so the sightline clears the short occluder top. LOOK_REACH_TOL
# is the camera-pose IK position tolerance; LOOK_COVERED_FRAC is the visible-cell fraction at which the
# region counts as covered (looked into, no target there).
LOOK_HEIGHTS = (0.15, 0.18, 0.21)
LOOK_BACKOFFS = (0.04, 0.0, 0.08)
LOOK_REACH_TOL = 0.05
LOOK_COVERED_FRAC = 0.6

# 目标盒子高度上限（米）。俯视采到的 magenta 点云会有少量杂散高点，超过 PLAT_TOP+这个值的点
# 丢弃；目标 OBB 的底也锚在平台面上，使抓取深度跨视角一致。Target box max height (m): magenta
# points above PLAT_TOP+this are discarded as back-projection noise, and the target OBB bottom is
# anchored to the platform so the grasp depth stays consistent across viewpoints.
TARGET_MAX_H = 0.045


# =============================================================================
# 5. 可视化叠加层 / Visualisation overlays (3rd-person viewer)
# =============================================================================
# 只影响 main() 里的实时 viewer，对 headless 决策逻辑没影响。
# Only affect the live viewer in main(); no effect on the headless search logic.

SHOW_PERCEIVED = True       # 障碍 OBB + 视线盲区框 / obstacle OBBs + line-of-sight blind boxes
SHOW_CAM_FRUSTUM = True     # 腕部相机视锥 / wrist-cam view frustum
FRUSTUM_FAR = 0.35          # 视锥远端距离（米，仅外观）/ frustum far-plane distance (m, visual only)

# 叠加层颜色（RGBA, 0..1）。Overlay colours (RGBA, 0..1).
OBST_SEEN_RGBA     = (0.20, 1.00, 0.20, 1.00)   # 绿：障碍 OBB / green: obstacle OBB
HIDDEN_ACTIVE_RGBA = (1.00, 0.55, 0.10, 0.95)   # 橙：当前正在探查的盲区 / orange: probing now
HIDDEN_NEW_RGBA    = (0.45, 0.75, 1.00, 0.95)   # 蓝：已知但未探查的盲区 / blue: known, not yet
HIDDEN_MEMORY_RGBA = (0.62, 0.55, 0.70, 0.80)   # 灰紫：探查过、内容已知 / grey-violet: explored
FRUSTUM_EDGE_RGBA  = (1.00, 0.85, 0.20, 0.85)   # 黄：视锥边线 / yellow: frustum edges
FRUSTUM_FACE_RGBA  = (1.00, 0.85, 0.20, 0.18)   # 半透明黄：远端面 / translucent far plane


# =============================================================================
# 6. 抓取 / Grasp (after the search SEES the target, pick it up + lift)
# =============================================================================

# 接近抓取时夹爪张开的关节角（jaw straddling the target）。比闭合更张开，让两指跨在目标两侧。
# Jaw-open joint target while approaching, so the two fingers straddle the target.
STRADDLE = 0.5

# 恒定闭合力矩（牛·米，负号 = 闭合方向）。位控伺服被关掉后用 qfrc_applied 施加，
# 让夹爪持续夹紧目标。Constant closing torque (negative = close) applied via qfrc_applied
# once the position servo is disabled, so the jaw keeps squeezing the target.
GFC = -8.0

# 抓取接近点相对目标 -y 面的间隙（米）：指尖落在面外侧一点，闭合前不撞目标。
# Gap (m) of the engage point off the target's -y face: fingertips sit just outside it
# so they don't knock the target before the jaw closes.
GRASP_GAP = 0.012

# 抓取接近 / 抬升的每帧关节步长（弧度）。比推动更慢更稳。
# Per-tick joint advance (rad) for the grasp approach / lift. Slower than the push.
GRASP_SPEED = 0.004
LIFT_SPEED = 0.005

# 进刀高度（米）：RRT 规划到 engage 正上方这么高的预备位（在目标上方，横向路径不会把夹爪
# 卡死在目标上），再竖直下插到 engage 面。取小值——边缘目标在高处会出工作空间。
# Pre-engage height (m): the RRT goes to this far above the engage point (above the target, so the
# lateral path can't jam the gripper against it), then descends straight down. Small on purpose --
# a tall pre-engage leaves the reachable workspace for edge targets.
APPROACH_HEIGHT = 0.04

# 到达预备位 / engage 后、推进下一步前，在该位姿上 settle 的步数。位控伺服有滞后，直驱后
# 需多 settle 几帧把夹爪真正拉到位（边缘目标尤其需要）。
# Steps to settle on the pre-engage / engage pose before the next move. The position servo lags;
# the straight pull plus this settle gets the gripper fully there (edge targets need the most).
ENGAGE_SETTLE = 300

# RRT 接近规划的障碍膨胀余量（米），按 geom 分别设：接近时给障碍/目标留间隙，但抓取目标
# 时贴得很近（小余量），离地面保持一点高度。These inflate the obstacles for the collision-
# free RRT approach: a normal gap to obstacles, a TIGHT gap to the target (we must hug it),
# and a small floor clearance.
APPROACH_MARGIN = 0.002      # 障碍（其他方块）膨胀 / obstacles (other boxes); small -- they sit close
#                              to the revealed target, so a big margin makes the goal unreachable.
#                              The approach is slow (GRASP_SPEED) so a thin margin still stays clear.
GRASP_TGT_MARGIN = 0.003     # 目标膨胀（贴近）/ target (hug it)
GRASP_FLOOR_MARGIN = 0.006   # 地面/平台膨胀 / floor clearance


# =============================================================================
# 7. 测试场景 / Test scaffolding
# =============================================================================

# 每次运行目标随机藏在某个障碍后方（其 +x 侧，从 base 视角被该障碍遮挡）。机器人不知道
# 是哪个，必须逐个推开障碍来搜索。下面是三个候选藏点，供 headless 测试遍历。
# Each run hides the target behind a RANDOM obstacle (its +x side, occluded from the
# base-side scan). The robot doesn't know which -- it must search. These are the three
# candidate hide spots, iterated by the headless tests.
TARGET_HIDE_SPOTS = {
    "red":   (0.25, 0.21),
    "green": (0.30, 0.00),
    "cyan":  (0.25, -0.21),
}

# Randomise obstacle positions at the start of each run. The target is placed behind one randomly
# selected obstacle along the base->obstacle line of sight, so the robot still has to search.
RANDOMIZE_OBSTACLES = True
OBSTACLE_X_RANGE = (0.17, 0.245)
OBSTACLE_X_JITTER = 0.010
OBSTACLE_Y_RANGE = (-0.18, 0.18)
OBSTACLE_Y_SLOTS = (-0.16, 0.0, 0.16)
OBSTACLE_Y_JITTER = 0.012
OBSTACLE_MIN_SEP = 0.105
TARGET_HIDE_DIST = 0.080
TARGET_SIDE_Y = 0.235
TARGET_EDGE_MARGIN = 0.018

# Extra focused views after the coarse sweep. Each detected object gets a few collision-planned
# eye-in-hand views aimed at its preliminary OBB centre; the extra depth points are fused before
# the final OBB is published to planning and overlay rendering.
SCAN_REFINE_ENABLED = True
SCAN_REFINE_MAX_VIEWS = 2
SCAN_REFINE_MIN_GAIN = 12
SCAN_REFINE_OFFSETS = (
    (-0.08,  0.00, 0.22),
    (-0.04,  0.09, 0.21),
    (-0.04, -0.09, 0.21),
    ( 0.02,  0.00, 0.24),
)

TARGET_OBB_RGBA = (1.00, 0.15, 1.00, 1.00)

POST_LIFT_HOLD_SEC = 20.0
POST_LIFT_DROP_TOL = 0.04
POST_LIFT_MIN_Z = PLAT_TOP + 0.08
PUSH_PLAN_TIMEOUT_SEC = 12.0
GRASP_BLOCKER_PUSH_LIMIT = 2
