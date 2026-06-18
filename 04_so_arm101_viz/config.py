"""reveal.py / scan_env.py 可调参数 / Tunable parameters for 04_so_arm101_viz.

修改本文件中的常量即可调整扫描 / 感知 / 瞄准 / 推动 / 抓取 / 可视化行为，无需触碰
reveal.py、scan_env.py 的核心逻辑。reveal.py 和 scan_env.py 都 `from config import *`。
Edit the constants here to tweak behaviour; reveal.py and scan_env.py both do
`from config import *`, so the same names are shared by both.

模型派生量（MODEL、各 geom/joint/site id、SCALE、WID/TID/FID、含 id 的 margin 字典等）
仍留在 reveal.py / scan_env.py，因为它们要在 import MuJoCo 模型后才能算出。
Model-derived values (MODEL, geom/joint/site ids, SCALE, the id-keyed margin
dicts, ...) stay in the source files -- they need the loaded model.

分组 / Sections:
  1. 扫描与感知      Scan & perception
  2. 瞄准搜索        Aim search
  3. 推动接近 + RRT  Push approach + RRT planning
  4. 抓取            Grasp        (FINGER_OFFSET / GRASP_GAP / STRADDLE 改前请慎重)
  5. 可视化          Visualisation overlays
"""
import numpy as np

# =============================================================================
# 1. 扫描与感知 / Scan & perception
# =============================================================================

# 腕部相机深度图分辨率（高 × 宽，像素）。越大越精确，渲染越慢。
# Wrist-cam depth render resolution (H, W px). Higher = sharper but slower.
H, W = 180, 240

# 点云体素下采样尺寸（米）。越小越密、越慢。
# Voxel downsampling size (m) for the accumulated cloud. Smaller = denser, slower.
VOX = 0.008

# 抬高的"看平台"相机姿态：lift/elbow 把相机举高并收回（cam x≈0.14，不前伸越过物体），
# 让腕部在整个 pan 扫描中都在物体上方、不碰撞。scan_env 扫描与 reveal 观察都用它。
# Raised "look at platform" camera pose: lift/elbow hold the camera high and pulled
# IN so the wrist arcs above the objects, collision-free across the pan sweep. Shared
# by scan_env's sweep and reveal's observe phase. (lift, elbow, wrist_roll, gripper)
LIFT, ELBOW, ROLL, GRIP = -1.0, 0.5, 0.0, 0.5

# scan_env.py 全景扫描：shoulder_pan 方位角序列（~±90°）与 wrist_flex 俯仰（浅→陡）。
# scan_env.py full sweep: shoulder_pan azimuths (~±90 deg) and wrist_flex pitches.
PANS = np.linspace(-1.6, 1.6, 13)
PITCHES = [1.0, 1.5]

# reveal.py 观察阶段：陡俯视的 wrist_flex（让墙在身后投下地面阴影），常规 pan 扫角，
# 以及墙未被 2+ 视角确认时再加的更宽 pan 角。
# reveal.py observe phase: a steep top-down wrist_flex (so the wall shadows the floor
# behind it), the regular pan angles, and extra-wide pans if the wall isn't 2-confirmed.
PITCH_STEEP = 1.5
SCAN_PANS = np.linspace(-0.4, 0.4, 5)
WIDE_PANS = [-0.7, 0.7, -0.55, 0.55]

# 多视角确认：必须有 >= MIN_CONF 个相机角度各自看到 >= 像素阈值（墙、目标分别用不同
# 阈值），才信任感知出的 OBB。防止只瞥见 FOV 边缘一小片就草率提交。
# Multi-view confirmation: >= MIN_CONF camera angles must EACH see >= the pixel
# threshold (wall and target use different ones) before the perceived OBB is trusted.
MIN_CONF, MIN_WALL_PX, MIN_TGT_PX = 2, 30, 4


# =============================================================================
# 2. 瞄准搜索 / Aim search
# =============================================================================

# 窄 FOV 相机必须精确指向盲区，aim_poses 在此关节网格上搜一个无碰撞的瞄准姿态。
# The narrow-FOV camera must point precisely over the blind region; aim_poses searches
# this joint grid for a collision-free aiming pose.
AIM_GRID = dict(pan=np.linspace(-0.8, 0.8, 9), lift=[-1.0, -0.4, 0.2],
                elbow=[0.0, 0.4, 0.8, 1.2], wrist=np.linspace(0.2, 1.4, 5))


# =============================================================================
# 3. 推动接近 + RRT 规划 / Push approach + RRT planning
# =============================================================================

# 推动接近站位：FINGER_OFFSET = gripperframe 站点在指尖前方的距离（米，改前请慎重，
# 与机械臂模型耦合）；APPROACH_GAP = 在墙上游端后方的接近站位距离（米）；PUSH_GRIP =
# 推动时夹爪开合（0=闭合成平推面）。
# Push approach stand-off: FINGER_OFFSET = gripperframe ahead of the fingertips (m;
# handle with care -- coupled to the arm model); APPROACH_GAP = stand-off behind the
# wall's upstream end (m); PUSH_GRIP = jaw opening during push (0 = closed flat pusher).
FINGER_OFFSET, APPROACH_GAP, PUSH_GRIP = 0.065, 0.13, 0.0

# RRT 规划时给障碍/目标/地面充气的安全裕量（米），让动态执行的路径即使有滞后也留出真实间隙。
# 地面用更小的值，因为推动起点很低（必须贴近地面），不能过度充气。
# RRT inflation margins (m) so the executed (laggy) path keeps a real gap. The floor
# uses a smaller value because the push starts low and mustn't be over-inflated.
APPROACH_MARGIN = 0.02
FLOOR_MARGIN = 0.008

# 抓取贴合：GRASP_GAP = 在 _tip 上的接合偏移（米，改前请慎重 —— 盒面比 _tip 凸出约 8mm，
# 与指尖几何耦合）；抓取接近时目标/地面用更紧的 RRT 裕量（贴着目标在低 z 接合）。
# Grasp engage: GRASP_GAP = engage offset on _tip (m; handle with care -- the box face
# protrudes ~8mm past _tip, coupled to fingertip geometry); the grasp approach uses
# tighter target/floor margins to hug the target at low z.
GRASP_GAP = 0.012
GRASP_TGT_MARGIN = 0.003
GRASP_FLOOR_MARGIN = 0.006

# 推动 sweep 力自适应：每帧步长（弧度）、接触力阈值（牛）超过就乘 SLOW_FACTOR 减速
# （下限 MIN_ADV），力降了乘 RECOVER_FACTOR 恢复。
# Push-sweep force adaptation: per-tick advance (rad); above FORCE_SLOW_THRESH (N) the
# rate is multiplied by SLOW_FACTOR (floored at MIN_ADV), recovering by RECOVER_FACTOR.
PUSH_STEP = 0.0025
FORCE_SLOW_THRESH, SLOW_FACTOR, MIN_ADV, RECOVER_FACTOR = 6.0, 0.5, 0.1, 1.2

# 推动 IK 的初始臂构型（抬起、夹爪闭合 -> 一个结实的平推面）。
# Initial arm config for the push IK (raised, jaw closed -> a solid pusher).
PUSH_SEED = (0.0, -0.8, 0.6, 0.6, 0.0, PUSH_GRIP)


# =============================================================================
# 4. 抓取 / Grasp   (STRADDLE 改前请慎重 / handle STRADDLE with care)
# =============================================================================

# STRADDLE = 夹爪张开角（定义抓取几何，改前请慎重）；GFC = 力控闭合扭矩（牛·米，负=闭合）。
# STRADDLE = jaw straddle angle (defines the grasp geometry; handle with care);
# GFC = force-controlled closing torque (N·m, negative = closing).
STRADDLE, GFC = 0.5, -8.0

# 抓取 / 抬起阶段末端速度（弧度/帧）：放慢，避免快速下降把轻目标从夹爪下撞飞。
# End-effector speed while grasping / carrying (rad/tick): slow, so a fast descend
# doesn't knock the light target out from under the jaw.
GRASP_SPEED, LIFT_SPEED = 0.004, 0.005


# =============================================================================
# 5. 可视化 / Visualisation overlays
# =============================================================================
# 只影响 viewer 显示，对感知 / 决策逻辑没影响。
# Only affect the viewer; no effect on perception or decision logic.

# 感知 OBB 线框颜色（从点云的 PCA 估计，绝非 sim 真值）。
# Perceived-OBB wireframe colours (PCA on the cloud, never sim truth).
PERCEIVED_WALL_RGBA = (1.0, 0.85, 0.2, 0.9)    # 黄：障碍墙 / yellow: obstacle wall
PERCEIVED_TGT_RGBA = (0.2, 1.0, 0.3, 0.9)      # 绿：目标 / green: target

# 腕部相机视锥（黄色锥，显示眼在手相机当前朝向 + 可视距离）。关掉就不画。
# Wrist-cam view frustum (yellow cone: where the eye-in-hand camera looks + how far).
SHOW_CAM_FRUSTUM = True
FRUSTUM_FAR = 0.35                              # 视锥远端距离（米，仅外观）/ far-plane distance (m, visual)
FRUSTUM_EDGE_RGBA = (1.00, 0.85, 0.20, 0.85)   # 黄：视锥边线 / yellow: frustum edges
FRUSTUM_FACE_RGBA = (1.00, 0.85, 0.20, 0.18)   # 半透明黄：远端面 / translucent far plane

# 关键点 marker 球颜色（RGBA）。
# Key-point marker sphere colours (RGBA).
MARKER_YELLOW = [1, 0.85, 0, 0.5]
MARKER_GREEN = [0.2, 0.9, 0.2, 0.45]
MARKER_CYAN = [0.1, 0.8, 0.9, 0.5]

# 第三人称 viewer 相机（仅外观）。Side-on so the wall's -y push is visible.
VIEWER_DISTANCE = 1.0
VIEWER_LOOKAT = [0.21, -0.07, 0.06]
VIEWER_AZIMUTH = 60
VIEWER_ELEVATION = -28
