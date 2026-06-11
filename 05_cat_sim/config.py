"""cat_loop.py 可调参数 / Tunable parameters for cat_loop.py.

修改本文件中的常量即可调整仿真行为；不需要触碰 cat_loop.py 的核心逻辑。
Edit the constants here to tweak simulation behaviour without touching the
main loop logic in cat_loop.py.

分组顺序 / Sections:
  1. 平台几何        Platform geometry
  2. 机械臂姿态      Robot pose
  3. 物体随机生成    Object spawning
  4. 颜色            Colours
  5. 推动行为        Push behaviour
  6. 循环节奏        Loop pacing
  7. 末端运动学      End-effector kinematics  (改前请慎重 / handle with care)
"""

# =============================================================================
# 1. 平台几何 / Platform geometry
# =============================================================================

# 平台顶面 z（米）。必须与 model/cat_loop_scene.xml 中 platform 的位置匹配。
# Platform top z (m). MUST match the platform geom's pos in cat_loop_scene.xml.
PLAT_TOP = 0.05

# 平台 xy 边界（米）：x 最小/最大、y 最小/最大。
# Platform XY edges (m): xmin, xmax, ymin, ymax.
# 注意 +x 边贴近机械臂 ~0.29m 可达半径上限，不建议再外扩。
# Note: +x edge already sits at the arm's reach limit (~0.29 m); don't push it
# further out without also moving the robot base back.
PX0, PX1 = 0.13, 0.33      # +x edge extended; far objects reached with the horizontal gripper
PY0, PY1 = -0.13, 0.13

# 机器人 base 的 z（米）。仅用于 reach 半径计算。
# Robot base z (m), used only for the reach-radius cap.
H_BASE = 0.0


# =============================================================================
# 2. 机械臂姿态 / Robot pose
# =============================================================================

# 夹爪闭合关节角度；越负越闭合。
# Gripper jaw "closed" target; more negative = tighter closure.
GRIP_CLOSED = -0.1

# 抬起 / "看平台" 姿态：6 个受控关节
# （pan / lift / elbow / wrist / wrist_roll / gripper）。
# Resting / "look at the platform" pose: 6 controlled joints
# (pan / lift / elbow / wrist / wrist_roll / gripper).
HOME = (0.0, -0.8, 0.6, 0.6, 0.0, GRIP_CLOSED)


# =============================================================================
# 3. 物体随机生成 / Object spawning
# =============================================================================

# "x 锁" 青色物体出现的概率。Agent 不预知此规则，靠物理失败发现。
# 设 0.0 完全关闭；设 1.0 则全部都是 cyan。
# Probability of spawning a cyan "x-pinned" object. The agent has no
# foreknowledge; it discovers the constraint by trying +x and the object
# refusing to move. Set 0.0 to disable; set 1.0 to spawn nothing else.
P_YONLY = 0.0

# 重物概率（其余为轻物）。重物给出大力反馈但 ≤ MASS_HEAVY_HI 时仍能被推动。
# Probability of spawning a "heavy" object (otherwise light). Heavy ones give
# notable felt-force but are still pushable up to MASS_HEAVY_HI.
P_HEAVY = 0.25

# 轻物质量区间（kg）：对数均匀采样，跨多个数量级。
# Light-object mass band (kg), log-uniform sampling across decades.
MASS_LIGHT_LO, MASS_LIGHT_HI = 0.02, 0.35

# 重物质量区间（kg）：均匀采样。上限 ≤ 0.5；更重的物体机械臂推不动。
# Heavy-object mass band (kg), uniform sampling. Keep <= 0.5 -- above that the
# arm physically cannot push the object off the platform.
MASS_HEAVY_LO, MASS_HEAVY_HI = 0.3, 0.5

# 各形状出现的权重。键是形状名，值是相对权重（正数即可，不必归一化）。
# 设为 0 即关闭该形状；改大就更常出现。
# Per-shape spawn weights. Key = shape name, value = relative weight (any
# positive number; doesn't need to sum to 1). Set a weight to 0 to disable a
# shape; raise it to spawn that shape more often.
# 注：cylinder / capsule 在 elliptic-cone 摩擦下不稳定，暂未启用。
# tetra / octa 走 cat_loop_scene.xml 里预定义的 mesh，尺寸固定。
# cylinder / capsule are unstable under elliptic-cone friction, not used.
# tetra / octa use the meshes defined in cat_loop_scene.xml at fixed size.
SHAPE_WEIGHTS = {
    "box":    3.0,
    "sphere": 2.0,
    "tetra":  1.0,
    "octa":   1.0,
}

# 方块每轴半边长区间（米）；sx / sy / sz 各自独立采样 -> 扁块 / 高块 / 立方等不同形态。
# Box half-extent range (m) per axis; sx / sy / sz sampled independently
# -> flat / tall / cubic shapes etc.
BOX_HALF_LO, BOX_HALF_HI = 0.010, 0.030

# 球体半径区间（米）。直径远大于闭合夹爪指缝，不会被夹爪兜不住。
# Sphere radius range (m). Diameter is far wider than the closed jaw gap,
# so the ball can't slip between the fingers.
SPHERE_R_LO, SPHERE_R_HI = 0.012, 0.030

# 物体在平台顶面的随机落点 xy 范围（米），需在平台内并预留几厘米边距，
# 避免下落后立即滚出。
# Object spawn XY range on the platform top (m); kept inside the platform
# footprint with a margin so the object doesn't immediately roll off.
SPAWN_X_LO, SPAWN_X_HI = 0.170, 0.300
SPAWN_Y_LO, SPAWN_Y_HI = -0.095, 0.095


# =============================================================================
# 4. 颜色 / Colours
# =============================================================================

# 青色（RGBA），用于 cyan / y-only 物体的视觉标识。
# 仅供人类观察者识别；agent 不读颜色做决策。
# Cyan (RGBA) for the y-only objects. Visual cue for the human viewer ONLY;
# the agent does not look at colour to decide its actions.
CYAN_RGBA = (0.15, 0.85, 0.95, 1.0)


# =============================================================================
# 5. 推动行为 / Push behaviour
# =============================================================================

# 单个物体最多尝试推动的次数；每次重试自动换一条未试过的边方向。
# Max push attempts per object; each retry automatically picks a different
# untried edge direction.
MAX_ATTEMPTS = 3

# 力反馈阈值（牛）：实测接触力超过此值就把后续轨迹推进速率减半 -> 慢慢压。
# 物体不再抵抗时按 RECOVER_FACTOR 恢复回 1.0。
# Contact-force threshold (N): once felt force exceeds this, the trajectory
# advance rate is halved each tick (capped at MIN_ADV). When force drops,
# rate recovers by RECOVER_FACTOR per tick toward 1.0.
FORCE_SLOW_THRESH = 6.0   # 更早察觉阻力就减速，避免力冲高 / slow earlier to avoid force spikes
SLOW_FACTOR = 0.5     # 减速系数 / multiplier when above threshold
MIN_ADV = 0.1         # 减速下限 / minimum advance rate
RECOVER_FACTOR = 1.2  # 恢复系数 / multiplier when below threshold

# 推动 sweep 的每帧步长（弧度）。比默认 0.005 小 -> sweep 更缓、位控误差小、推力温和，
# 避免接触瞬间一次性给力过大。仅用于推动那一段，空中接近仍用默认步长（不拖慢）。
# Per-tick joint advance (rad) for the push sweep. Smaller than the default 0.005 so
# the push is gentler (less actuator force on contact). Only the sweep uses it; the
# in-air approach keeps the default so it isn't slowed down.
PUSH_STEP = 0.0025


# =============================================================================
# 6. 循环节奏 / Loop pacing
# =============================================================================

# 物体落下后等其稳定的仿真步数。
# Number of sim steps to wait for the spawned object to settle.
SETTLE_STEPS = 250

# 一轮结束后等下一物体的时间（秒）：成功 / 卡住分别等多久。
# Wait between cycles (seconds): one timing for a successful fall, another for
# an object still stuck on the platform after MAX_ATTEMPTS.
WAIT_AFTER_FALL = 1.0
WAIT_AFTER_STUCK = 1.5


# =============================================================================
# 7. 末端运动学 / End-effector kinematics  (改前请慎重 / handle with care)
# =============================================================================
# 以下值与机械臂模型耦合紧密，乱改会让 IK 无解或夹爪意外碰撞。
# These are tightly coupled to the arm model; bad values cause IK failures or
# unintended collisions.

# 可达半径上限（米）：完全水平姿态下手臂最远能够到的距离；推动终点超过则缩回。
# run_cycle 总是选能够到的最小倾角，所以 0 倾角=竖直(~0.30)、满倾角=水平(~0.40)。
# Max reach radius (m): the arm's farthest reach at full (horizontal) tilt; push ends
# beyond this are pulled back. run_cycle picks the smallest tilt that reaches the end
# (0 tilt = vertical ~0.30, full tilt = ~0.40).
HORIZ_REACH = 0.40

# gripperframe 站点沿推动方向位于指尖前方的距离（米，按 sin(倾角) 缩放：竖直时为 0，
# 水平时为全值）。瞄准时把目标前移此值，让指尖（而非站点）落在物体表面。实测约 0.065。
# Gripperframe sits this far ahead of the fingertips along the push direction (m,
# scaled by sin(tilt): 0 when vertical, full when horizontal), so the fingertips land
# on the object face. Measured ~0.065.
FINGER_OFFSET = 0.065

# 推动终点向平台边再外伸的距离（米）；让物体明确越过边而非停在边缘。
# Overshoot distance past the platform edge (m), so the object clearly crosses
# the edge instead of resting on it.
END_OVERSHOOT = 0.04

# 进入接触前的 "上游" 站位距离（米）：先到这里再贴上去。
# Stand-off distance upstream of contact (m): the gripper approaches this point
# first, then sweeps in level to the object.
APPROACH_GAP = 0.05

# 站位时位于接触高度上方的额外抬高（米），避免下降时蹭到物体顶面。
# Extra height above contact level when first approaching (m), so the gripper
# clears the object's top before descending.
APPROACH_LIFT = 0.07

# 接触高度上限（米）：实际接触取 min(物体半高, 此值)。
# 取低让高块的力臂短，推时不翻倒。
# Contact-height cap (m): actual contact height = min(object half-height, cap).
# Low contact = short lever arm on tall items -> they slide, don't tip.
CONTACT_HEIGHT_CAP = 0.012


# =============================================================================
# 8. 腕部相机感知 / Wrist-cam perception
# =============================================================================

# 深度图分辨率（高 × 宽，像素）。越大越精确，渲染也越慢。
# Wrist-cam depth render resolution (H, W). Higher = sharper geometry estimate
# but slower to render. 180x240 is a good headless default.
PERCEIVE_HW = (180, 240)

# 感知扫描位姿序列（左 / 中 / 右），让腕部相机依次扫过 -y / 0 / +y 三个角度，
# 把三次的点云合并以覆盖整个 spawn 区域。单个位姿可视半径 ~8 cm，所以单姿态
# 看不到边缘的 ±y spawn；三姿态合并后视场覆盖 y=[-0.17, +0.16]。
# wrist=1.5 把镜头朝下；fov=60° 覆盖大部分平台；pan 控制视野中心 y 位置。
# Wrist-cam scan poses (left / centre / right). The agent visits each in turn,
# accumulates the spawn point cloud across all three, and computes the AABB
# from the merged cloud -- a single pose's visible radius (~8 cm) misses the
# y-edge spawns, so three poses together cover y in [-0.17, +0.16].
# wrist=1.5 tilts the camera down; fov=60° widens the cone; pan steers the
# view centre in y.
# Order: centre first -- most spawns are central, so a single scan is usually
# enough and the agent moves on without visiting the wing poses.
# 顺序：中央位姿在前 -- 多数 spawn 落在中央，第一次扫描就够，无需再走两侧。
# 扫描位姿对（pose pairs）：每个 attempt 用一对显著不同视角的位姿。
# 如果第 0 次（中央对）由于 FOV 盲区失败，第 1 次会换到 +y 偏移对，第 2 次换
# 到 -y 偏移对 —— agent 主动"换角度看看"，而不是死循环同样的姿态。
# 每对内部：一次俯视（pitch≈75°）+ 一次斜视（pitch≈48°）的组合，配合
# MIN_CONFIRMATIONS=2 强制 "两个角度都看到才算数"。
# Scan-pose pairs: each attempt uses a different pair so a retry actually
# explores a NEW viewing geometry rather than repeating the same failure.
# Attempt 0 uses the centred pair; if it can't 2-confirm (typically because the
# object sits at a y-edge of the FOV), attempt 1 shifts to a +y-biased pair and
# attempt 2 to a -y-biased pair.
# Inside each pair: one top-down (pitch≈75°) + one oblique (pitch≈48°), so
# MIN_CONFIRMATIONS=2 always sees the same object from genuinely different
# pitches.
# 姿态已整体抬高（top-down lift -1.20、oblique 收 elbow 至 1.00 + lift 顶到 -1.75），
# 让扫描时夹爪最低点远离大物体顶面：top-down 指尖 z≈0.188、oblique≈0.161，对最大
# 物体（顶面 z≈0.106）留出 5~8 cm 余量，避免扫描阶段擦碰。lift 关节上限 -1.75。
# Poses are RAISED (top-down lift -1.20; oblique tucks elbow to 1.00 + lift maxed at
# -1.75) so the fingers clear big objects during scanning: fingertip z ≈ 0.188 / 0.161
# vs a max object top of ≈0.106 → 5-8 cm clearance.
SCAN_POSE_PAIRS = (
    # pair 0: centred (view centre ≈ y=0)
    (( 0.30, -1.20, 0.60, 1.50, 0.0, GRIP_CLOSED),
     ( 0.32, -1.75, 1.00, 1.35, 0.0, GRIP_CLOSED)),
    # pair 1: shifted to +y (view centre ≈ y=+0.10)
    ((-0.20, -1.20, 0.60, 1.50, 0.0, GRIP_CLOSED),
     (-0.20, -1.75, 1.00, 1.35, 0.0, GRIP_CLOSED)),
    # pair 2: shifted to -y (view centre ≈ y=-0.14)
    (( 0.90, -1.20, 0.60, 1.50, 0.0, GRIP_CLOSED),
     ( 0.90, -1.75, 1.00, 1.35, 0.0, GRIP_CLOSED)),
)

# 感知失败时是否退回到读 MuJoCo 的真值（geom_size / qpos）。
# 关掉的话感知失败 = 该 attempt 失败，让 retry 重新看。
# Fallback to ground-truth (geom_size / qpos) when perception fails to see the
# object. If False, a perception miss counts as a failed attempt and retry will
# re-render (possibly from a slightly different arm pose).
PERCEIVE_FALLBACK_TO_GT = False

# 多角度确认：必须有至少这么多个 SCAN_POSES 各自看到物体（每个角度至少
# `MIN_PIXELS_PER_POSE` 个像素），才把感知结果当作 "可信"。少于则该 attempt
# 失败，避免 agent 只看到 FOV 边缘的一小片就草率提交。
# Multi-angle confirmation: the agent must see the object from at least this
# many scan poses (each contributing >= MIN_PIXELS_PER_POSE pixels) before it
# trusts the merged AABB. Below that, the attempt is dropped -- prevents
# committing to a sliver glimpsed at one pose's FOV edge.
MIN_CONFIRMATIONS = 2
MIN_PIXELS_PER_POSE = 400    # 每个角度至少 400 像素才算"看清"；阻止擦边切片通过
                             # 又能让"边缘但大半可见"的情形（~500 像素）通过 confirmation。
                             # Full view ~ 2000+; edge-of-FOV-mostly-visible ~ 400-700;
                             # thin sliver / edge bleed ~ 100-300 (rejected).


# =============================================================================
# 9. 可视化叠加层 / Visualisation overlays (3rd-person viewer)
# =============================================================================
# 这些开关只影响 main() 里的 viewer 显示，对 _test() 和决策逻辑没影响。
# These only affect the live viewer in main(); they don't influence headless
# tests or the agent's decisions.

# 显示感知到的物体边框（绿色 = 实际看到的点云 AABB；淡蓝 = 假设的下半截，
# 从 PLAT_TOP 向上推到点云底）。两个框都跟着物体 yaw 旋转（OBB via PCA）。
# Show the perceived bounding box. Green = the cloud's own AABB ("seen");
# light blue = the extrapolated volume from PLAT_TOP up to the seen slab's
# bottom ("guessed"). Both rotate with the visible PCA orientation.
SHOW_PERCEIVED_OBB = True

# 显示腕部相机视锥（4 条 apex→远端角的连线 + 远端一面半透明矩形当画面）。
# Show the wrist-cam view frustum (4 apex→corner edges + a translucent
# rectangle at the far plane as the "screen").
SHOW_CAM_FRUSTUM = True

# 视锥远端到相机的距离（米）。只影响外观，不影响感知。
# Frustum far-plane distance from camera (m). Visual only.
FRUSTUM_FAR = 0.35

# 各叠加层的颜色（RGBA, 0..1）。
# Overlay colours (RGBA, 0..1).
OBB_SEEN_RGBA    = (0.20, 1.00, 0.20, 1.00)   # 绿色 / green   -- actually seen
OBB_GUESS_RGBA   = (0.45, 0.75, 1.00, 1.00)   # 淡蓝 / blue    -- guessed below
FRUSTUM_EDGE_RGBA = (1.00, 0.85, 0.20, 0.85)  # 黄色边线 / yellow edges
FRUSTUM_FACE_RGBA = (1.00, 0.85, 0.20, 0.18)  # 半透明黄色远端面 / translucent far plane
