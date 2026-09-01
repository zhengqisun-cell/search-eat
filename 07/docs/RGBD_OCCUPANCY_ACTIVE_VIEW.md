# RGB-D Occupancy And Active-View Pipeline / RGB-D 障碍占用与主动视角流程

## Purpose / 文档用途

This document explains the current implementation path from wrist-camera
RGB-D images to accumulated object point clouds, robust obstacle occupancy, and
the next wrist-camera scan pose. It describes the code as it runs today rather
than a proposed architecture.

**Current runtime status (2026-08-04):** `safe_roadmap` and `dynamic_only` are
the sole production NBV choices. Historical `legacy`, `hybrid`, and
`safe_hybrid` sections below are retained only as implementation history. The
preferred survey gate is 80% observable-free-space coverage with no remaining
unattributed target-sized unknown region; a clearing-only semantic transfer
is allowed at 75% when three views explicitly attribute
unresolved target-sized space to a named blocker and safe camera access is
exhausted. See `DEV_LOG_20260804_NBV_ROUTE_SHADOW_FIX.md`.

本文说明当前代码如何把腕部相机 RGB-D 图像转换为累积物体点云和稳健障碍
占用，以及如何从这些观测计算下一次腕部相机扫描位姿。本文描述的是现行实现，
不是未来方案。

**当前运行状态（2026-08-04）：** 主流程只接受 `safe_roadmap` 和
`dynamic_only`。下文出现的 `legacy`/`hybrid`/`safe_hybrid` 只是历史记录。
理想普查门槛是 80% 可扫描自由区域覆盖，且不存在未归属的目标尺寸未知区；
若自由区域覆盖达 75%、三个视角已将
未解释的目标尺寸空间归因到具名障碍阴影，且安全相机路线已耗尽，
则只允许转入清障。详见 `DEV_LOG_20260804_NBV_ROUTE_SHADOW_FIX.md`。

## Runtime Information Boundary / 运行时信息边界

Allowed inputs are RGB-D, segmentation, camera extrinsics, robot joint state,
robot kinematics, a broad robot-reachable exploration envelope, and previous view history. Platform geom-id labels identify visible platform pixels but do not provide platform pose, shape, size, or bounds. MuJoCo body poses
and object qpos truth are not active-view or occupancy-planning inputs. MuJoCo
contact may still act as an execution-time emergency stop.

允许的运行时输入包括 RGB-D、分割、相机外参、机器人关节状态、机器人运动学、
机械臂可达的宽探索包络和历史视角。platform geom-id 只标识可见平台像素，不提供平台位姿、形状、尺寸或边界。MuJoCo 物体 body 位姿与物体 qpos 真值不会进入主动视角或
占用规划。MuJoCo 接触信息仅可作为执行阶段的紧急安全联锁。

The simulator currently provides the segmentation image used to separate
`clutter_*` instances. On a real robot, an external segmentation component must
provide equivalent persistent object labels.

当前仿真通过 segmentation 图像分离 `clutter_*` 实例。迁移到真实机器人时，
需要外部分割模块提供等价且跨视角一致的物体标签。

## End-To-End Call Graph / 完整调用图

```mermaid
flowchart TD
    A[workflow.perceive_easy_scene] --> B[capture_view]
    B --> C[clutter_perception.perceive_current_view]
    C --> D[render_wrist_rgbd_segmentation]
    D --> E[rgbd_perception.camera_points]
    E --> F[Per-view target and clutter ObjectCloud]
    F --> G[clutter_perception.merge_views]
    G --> H[observed_occupancy.build_observed_occupancy]
    H --> I[ObservedOccupancy: voxels, robust bounds, XY OBB, confidence]
    G --> J[complete_scan]
    J --> K[active_view_planning.target_surface_uncertainty]
    K --> L[active_view_planning.rank_active_view_candidates]
    L --> M[known_target_vantage_specs or target_search_hypotheses]
    M --> N[camera_pose_ik / camera_look_at_ik]
    N --> O[frustum, line-of-sight and gain scoring]
    O --> P[Highest candidate above threshold]
    P --> Q[Observed-path safety check]
    Q --> B
```

## 1. RGB-D To World Point Cloud / RGB-D 转世界坐标点云

### Capture / 图像采集

`clutter_perception.render_wrist_rgbd_segmentation()` renders three aligned
images from `wrist_cam`:

- RGB image;
- metric depth image;
- segmentation image containing geometry ids.

`clutter_perception.render_wrist_rgbd_segmentation()` 从 `wrist_cam` 获取三张
像素对齐的图像：RGB、米制深度和包含几何体 id 的 segmentation 图像。

### Back-projection / 深度反投影

`rgbd_perception.camera_points()` converts every depth pixel `(u, v, z)` into
the camera frame with a pinhole model:

```text
f = 0.5 * image_height / tan(fovy / 2)
x_cam = (u - image_width / 2) / f * z
y_cam = -(v - image_height / 2) / f * z
p_cam = [x_cam, y_cam, -z]
p_world = camera_position + p_cam * camera_rotation^T
```

`camera_position` and `camera_rotation` come from robot forward kinematics for
the current wrist pose. Therefore every view is immediately expressed in the
same world frame and does not need later point-cloud registration.

`rgbd_perception.camera_points()` 使用针孔模型把每个深度像素 `(u, v, z)`
反投影到相机坐标系，再使用当前腕部位姿对应的相机位置和旋转变换到世界坐标系。
因此所有视角从产生时就位于同一世界坐标系，不需要额外执行 ICP 配准。

### Valid-point and instance masks / 有效点与实例掩码

`clutter_perception.perceive_current_view()` keeps points satisfying:

```text
0.04 m < depth < 1.0 m
world_z > generic robot-workspace lower limit
```

The magenta RGB mask identifies the target. Segmentation geometry ids are
mapped to stable `clutter_XX` names by `_clutter_geom_ids()` and
`blocker_name_from_geom()`. Each object becomes one `ObjectCloud` containing
world points, source-view metadata, and per-view bounds.

`clutter_perception.perceive_current_view()` 首先滤除过近、过远和超出通用机器人工作高度下限的点。平台顶面高度之后由 platform geom-id 点的高度分箱估计，不作为过滤先验。
目标由洋红色 RGB 掩码识别；障碍则由 segmentation 几何体 id 通过
`_clutter_geom_ids()` 和 `blocker_name_from_geom()` 映射为稳定的
`clutter_XX` 名称。每个物体被封装为包含世界坐标点、来源视角和边界的
`ObjectCloud`。

## 2. Multi-view Accumulation / 多视角点云累积

`workflow.perceive_easy_scene()` owns a `view_outputs` list. Every successful
`capture_view()` call performs the following sequence:

1. Check the planned joint path against occupancy already observed.
2. Move the robot with a live contact stop.
3. Call `perceive_current_view()` at the reached pose.
4. Append the per-view result to `view_outputs`.
5. Call `clutter_perception.merge_views(view_outputs)` again.

`workflow.perceive_easy_scene()` 持有 `view_outputs` 列表。每次成功执行
`capture_view()` 时，会先检查到候选位姿的关节路径，再带实时接触联锁移动，
到位后采集当前视角，把结果加入列表，并重新调用 `merge_views()`。

`merge_views()` groups points by stable object name and concatenates all chunks
with `numpy.vstack`. It also records:

- the set of contributing view names;
- the median visible center from each source view;
- the observed platform support, outside-platform evidence, and unresolved image-edge continuation cells;
- target RGB colors and per-object geometry ids.

`merge_views()` 按稳定物体名称分组并使用 `numpy.vstack` 连接各视角点云；同时
记录贡献视角集合、各视角可见点中位中心、实测平台支撑、平台外证据与未解决画面边缘延伸、
目标颜色和物体几何体 id。

### Polygon platform boundary / 多边形平台边界

`observed_platform.merge_platform_views()` extracts local support-to-outside
transition samples from the fine workplane grid. Disconnected samples that are
collinear vote for one edge line, so an obstacle may hide the middle of an edge
without erasing that edge evidence. Under the explicit convex-platform
assumption, adjacent outward-facing edge lines are intersected to form a closed
polygon. The polygon is accepted only when every fitted half-plane is mutually
consistent and contains the observed platform support. One edge segment proves
only one line; it never invents the remaining platform sides.

`observed_platform.merge_platform_views()` 从细网格中提取局部“平台支撑到
平台外部”转换点。被障碍隔开的共线短片段会共同投票给同一条边线，因此无需
逐点看完整条边。在明确的凸平台假设下，相邻外法向边线求交形成闭合多边形；
只有所有半平面互相一致且包含已观测平台支撑时才接受。一条短边只能证明一条
直线，绝不会自动虚构剩余平台边。

Before polygon closure, `workspace_nbv.build_workspace_coverage()` ranks
frontiers away from confirmed edge lines first. Candidate scoring also records
`confirmed_edge_revisit_ratio` and softly penalizes repeated observation along
an already fitted edge. This changes only information-gain ordering; IK,
whole-arm collision, pad collision, and known-free path checks remain unchanged.

在多边形闭合前，`workspace_nbv.build_workspace_coverage()` 会优先排列远离
已确认边线的 frontier。候选评分同时记录 `confirmed_edge_revisit_ratio`，
对沿已拟合边重复观察进行软降权。它只改变信息收益排序，不改变 IK、整机碰撞、
pad 碰撞和已知自由空间路径检查。

Each successful view also preserves the robot-kinematic wrist-camera position
and the fine 8 mm workplane cells inside that view's frustum. These fields do
not count as measured coverage. They let the planner test whether a still
unknown target-sized region was hidden behind an observed obstacle from every
relevant view.

每个成功视角还会保留机器人运动学得到的腕部相机位置，以及该视角视锥内的
8 mm 细台面网格。这些字段不直接计作实测覆盖，只用于判断一个仍未知且足以
容纳目标的区域，是否在所有相关视角中都位于已观测障碍后方。

### Target-placement hypothesis map / 目标位置假设图

When the target is absent, `workspace_nbv.build_workspace_coverage()` erodes
the unexplained workplane by the known minimum target footprint. It then
classifies every surviving target-centre cell as:

- unattributed: at least one relevant view has no observed blocker on the ray;
- unverified shadow: blockers explain the rays, but lack two source views;
- resolved shadow: every relevant ray is explained by sufficiently observed
  blocker occupancy.

Global NBV plans only around unattributed and unverified cells. It stops when
the target is directly detected or when this search-priority set is empty.
`TARGET_HYPOTHESIS_NBV_ENABLED=False` restores the former fixed-coverage stop.

### Dynamic-only route contract / 纯动态路线契约

`--workspace-scan-policy dynamic_only` turns accounted coverage into a hard
pre-action gate. HOME remains the one bootstrap observation and may be used as
a safe transit, but no `env_*` observation pose may be captured. Every online
candidate carries its final qpose and one of four complete route modes:
`direct`, `via_home`, `via_dynamic_high`, or `via_home_dynamic_high`.
`plan_next_workspace_view()` checks every segment with whole-arm observed
occupancy and known-workplane guards. Calibrated `fixed_pad_col` and
`moving_pad_col` fingertip proxies remain part of the guarded robot geometry.
The four base route modes are tried first; bounded deterministic joint detours
may be tested only when those interpolations collide. Route length is included
in the score.

Execution follows the same checked route through `scan_motion.move_to_measured()`.
The controller starts from measured qpos and uses `1/3/5 mrad` interpolation
targets for short, medium, and long segments. These are bookkeeping targets,
not command jumps: every issued command remains inside the unchanged `0.8 mrad`
measured-joint lead envelope and the `1 mrad` tracking gate. Normal lead-limited
servo progress is counted separately and does not consume the abnormal-wait
budget; only a hard-gate exceedance or measured lack of progress does. A view is
not accepted until measured joints reach the endpoint. Contact or a real
tracking timeout reverses the measured route history. Thus a slow servo cannot
cut across a collision-checked joint-space corner, while a long healthy route
is not mistaken for a stalled route. A failed safe-prefix family and physical
endpoint are suppressed before replanning.

`dynamic_only` 把 accounted coverage 变成物理动作前的硬门槛。HOME 仍是唯一
启动视角，也可作为安全中转点，但不得采集任何 `env_*` 预设视角。每个在线
候选都带有最终 qpose、完整中转路线和四种路线模式之一。规划会检查整条机械臂，
其中也包括用于表示真实爪尖占用的 `fixed_pad_col` 和 `moving_pad_col` 标定
碰撞代理。四类基础路线均失败后，才会尝试同样接受整机检查的有界确定性
关节绕行。

执行阶段通过 `scan_motion.move_to_measured()` 跟随同一条已检查路线。控制器
从实测 qpos 开始，并按短、中、长行程使用 `1/3/5 mrad` 的内部插值目标。
这些只是调度目标，不是允许跳跃的指令：每次实际指令仍受 `0.8 mrad`
实测关节超前包络和 `1 mrad` 跟踪门限约束。受超前限制但仍在接近目标的
正常伺服跟随单独计数，不消耗异常等待预算；只有超过硬门限或实测无进展
才消耗该预算。实测关节到达终点后才接受视角；接触或真实跟踪超时后
倒放实测路径历史。因此慢伺服既不能在已检查的关节空间拐角内侧抄近路，
健康的长路线也不会被误判为卡死。失败的 safe-prefix 家族和物理终点会在
重规划前被禁用。

Every RGB-D stage now uses one RealSense D435-like depth frustum: nominal
`87 x 58 degrees`, represented in MuJoCo by `58 degrees` vertical FOV and a
roughly 1.72:1 image. The `248 x 144` image is a runtime downsample; it changes
point density but not the modeled field of view. `capture_view()` normalizes
legacy per-view requests to this value, so HOME, workspace NBV, shadow search,
geometry refinement, and post-clear revisits cannot silently use different
lenses.

现在所有 RGB-D 阶段统一使用 D435 类深度视锥：标称 `87 x 58 度`，在
MuJoCo 中用 `58 度` 垂直视场和约 1.72:1 图像近似。`248 x 144` 是运行时
降采样，只改变点密度，不改变模拟视野。`capture_view()` 会把旧的逐视角
请求统一成该值，因此 HOME、工作区 NBV、阴影搜索、几何补扫和清障后重访
不会再悄悄使用不同镜头。

The same planner uses its narrow-view rank adjustment rather than a second NBV
implementation. It rewards absolute predicted cell gain, cells on the current
open platform boundary, and camera-position/optical-axis diversity. Consecutive
small joint moves receive a soft penalty, and the successful-view ceiling is
eight. All IK, swept-body, pad, observed-occupancy, and framing gates remain
unchanged; safe-route exhaustion can therefore stop before the ceiling.

系统仍使用同一套 NBV，只启用窄视场排序修正：奖励绝对新增网格、开放平台
边界命中以及相机位置/视轴发散，并软惩罚连续小关节步长。成功视角上限为
8。IK、整机扫掠、pad、观测占用和取景硬门保持不变，因此安全路线耗尽时
仍可在到达上限前停止。

The loop uses the RGB-D-derived polygon as the platform domain. It reports
direct plane coverage and accounted coverage for audit, but the preferred gate
uses free-space coverage: directly observed free platform divided by the
inferred platform domain after reliable obstacle footprints are removed. At
least `0.80` free-space coverage is required, and no unattributed target-sized
unknown region may remain. Obstacle shadows stay unknown until they are
observed or explicitly handed to shadow clearing. The wide and narrow profiles
allow at most six and eight successful dynamic NBVs respectively.
Exhaustion returns `dynamic_coverage_unreachable`. Each decision serializes IK,
path, framing, expected-gain, route-mode, and rejection evidence.

循环以 RGB-D 推导的多边形作为平台域。直接平台覆盖和 accounted
coverage 继续用于审计；停止门使用 free-space coverage：直接看见的
自由台面，除以推测平台域扣除可靠障碍占地后的面积。该比例至少
`0.80`，且不得剩下未归属的目标尺寸未知区。障碍后方阴影仍是
未知区，直到直接观察或显式交给阴影清障。

目标不可见时，系统先按已知目标最小占地尺寸过滤未知区，再将剩余位置分为
未归因、待验证障碍阴影和已解决阴影。动态 NBV 只搜索前两类；目标出现或
未解决集合为空时才停止。关闭对应开关可恢复旧固定覆盖率逻辑。

Shadow tests use a 3D ray aimed at the nominal target-centre height. The ray
must intersect both the observed XY OBB and the observed blocker Z range, so a
low obstacle does not receive credit when the camera can see over it.

阴影测试使用指向标称目标中心高度的三维射线；射线必须同时穿过障碍的观测
XY OBB 和 Z 范围，低矮障碍不会在相机实际可越过时被误算为遮挡。

Target points remain a dense visible cloud for GraspNet. Obstacle points are
subsequently converted to robust occupancy, where voxelization removes excess
duplicate surface samples.

目标点保留为稠密的真实可见点云供 GraspNet 使用；障碍点随后进入稳健占用
构建过程，由体素化消除过量重复表面采样。

## 3. Building Observed Obstacle Occupancy / 建立观测障碍占用

The public occupancy entry is:

```python
build_observed_occupancy(object_clouds, voxel_size=0.004)
    -> dict[str, ObservedOccupancy]
```

It is called by `clutter_perception.merge_views()`. For each object,
`observed_occupancy.build_occupancy()` performs these steps:

1. Remove NaN and infinite points.
2. Save raw min/max bounds for diagnostics.
3. Compute per-axis 5th/95th percentiles and retain points inside all three
   robust intervals. If too few survive, fall back to the raw cloud.
4. Run `voxel_downsample()` at 4 mm resolution. Every occupied voxel is
   represented by the centroid of its input points.
5. Run `_xy_obb()` on voxel centroids: use the median XY center, PCA covariance
   eigenvectors as axes, and 2nd/98th projected percentiles as OBB extents.
6. Use the robust Z percentile range as `z_range`.
7. Compare the median visible centers from different views to estimate
   cross-view consistency and confidence.

公开入口 `build_observed_occupancy()` 由 `merge_views()` 调用。对每个物体，
`build_occupancy()` 会：清除非有限点、保留原始边界、计算三轴 5%/95% 稳健
范围、以 4 mm 分辨率进行体素降采样、通过 XY 平面 PCA 建立旋转包围盒，
并使用各视角可见中心的离散程度计算一致性和置信度。

The effective cross-view spread limit is:

```text
object_radius_xy = norm(obb_half_xy)
effective_limit = max(0.015 m, 0.85 * object_radius_xy)
```

An occupancy is marked `uncertain` when it has fewer than 40 input points or
its cross-view center spread exceeds this effective limit. Confidence combines
70% point-count confidence and 30% view consistency.

当输入点少于 40，或跨视角中心离散超过上述动态上限时，占用被标记为
`uncertain`。最终置信度由 70% 点数置信度和 30% 多视角一致性组成。

### Occupancy outputs / 占用输出

`ObservedOccupancy` provides:

- `voxel_points` and integer `voxel_indices`;
- `robust_mins` / `robust_maxs`;
- `obb_center_xy`, `obb_axes_xy`, `obb_half_xy`, and OBB corners;
- `z_range`;
- source views, center spread, confidence, and uncertainty state;
- original raw points and bounds for diagnostics.

规划主要使用体素点、稳健边界和 XY OBB。原始点与原始 AABB 只用于诊断和
兼容回退，不应重新成为默认碰撞几何。

## 4. Estimating What Is Still Unknown / 估计尚未观测的区域

After every fusion, `workflow.complete_scan()` optionally calls
`clutter_perception.complete_target_cloud_symmetric()`. This creates a
conservative axis-aligned target completion for planning only. The original
`target_points` remains unchanged and is still the cloud sent to GraspNet.

每次融合后，`workflow.complete_scan()` 可调用
`complete_target_cloud_symmetric()` 生成仅供规划使用的目标对称补全。
真实的 `target_points` 不会被替换，GraspNet 仍只接收真实可见目标点云。

For a partially visible target,
`active_view_planning.target_surface_uncertainty()`:

1. obtains the completed target bounds;
2. examines all six box faces;
3. counts visible points near each face;
4. converts low face support into an `unknown` value;
5. averages the six values into `unknown_surface_ratio`;
6. identifies the nearest observed grasp blocker as `occluded_by`.

对于部分可见目标，`target_surface_uncertainty()` 在补全包围盒的六个面附近
统计真实可见点，得到每个面的覆盖率与未知度，再计算
`unknown_surface_ratio`，同时记录最近的观测遮挡物。

## 5. Computing The Next Scan Pose / 计算下一个扫描位姿

### Workspace continuation after HOME / HOME 后的工作区延续探索

HOME is the only unconditional bootstrap view. After that frame,
`observed_platform.observe_platform_view()` inspects narrow outer and inner image
bands. A direction is useful only when the same image rays contain valid bare
platform points in both bands. Invalid depth, segmented objects, or a depth
jump from platform to background contribute no continuation evidence.

HOME 是唯一无条件执行的启动视角。此后
`observed_platform.observe_platform_view()` 比较图像边缘的外层与内层
窄带：只有同一组像素射线在两层中都是有效裸露台面时，
该方向才值得继续探索。无效深度、物体分割边缘或台面到背景的
深度突变都不会产生探索证据。

For every continuous ray, the world-space vector from the inner band to the
outer band is extrapolated by one to three 8 mm cells. These cells seed a
narrow RGB-D-supported frontier. `workspace_nbv.plan_next_workspace_view()`
then generates camera goals around that frontier, solves camera IK, rejects
poses whose optical axis misses the platform or frontier, predicts new visible
cells, and applies full observed-occupancy and known-free-path guards before
ranking expected gain.

对每条连续射线，程序沿“内层台面点指向外层台面点”的世界
坐标方向外推 1至3 个 8 mm 网格，得到窄条的 RGB-D 支持
frontier。`workspace_nbv.plan_next_workspace_view()` 围绕该 frontier 生成
相机候选，依次执行相机 IK、主光轴台面构图检查、新可见网格预测、
完整观测占用与已知自由路径守卫，最后按预期收益排序。

If RGB-D says the frontier remains useful but all safe camera paths are blocked
by the same observed object, the survey reports
`open_frontier_blocked_by_observed_occupancy`. It skips the fixed `env_*`
fallback because another preset camera pose cannot remove a physical blocker;
the blocker is instead passed to the normal reveal-space clearing queue.

如果 RGB-D 表明该 frontier 仍值得探索，但所有安全相机路径都被
同一个已观测物体挡住，普查返回
`open_frontier_blocked_by_observed_occupancy`。此时不再继续固定
`env_*` 回退视角，因为预设相机姿态不能消除实体遮挡；该障碍会进入
现有的揭露空间清障队列。

### Actual runner entry / 当前主循环入口

The current runner calls:

```python
candidates, uncertainty = active_view_planning.rank_active_view_candidates(
    mujoco,
    model,
    data,
    scan,
    visited_qposes,
    visited_names,
    failed_faces,
    minimum_target_points=args.min_target_points,
)
```

It then selects the first safe candidate whose `score >= --min-view-gain`
(default `0.12`). Ranking and threshold selection intentionally live in the
active loop so action masks and failed-face feedback are audited in one place.

当前主循环直接调用 `rank_active_view_candidates()`，再选择第一个安全且分数
不低于 `--min-view-gain`（默认 `0.12`）的候选。排序和门限选择保留在主动
视角循环内，使动作 mask 与失败视角反馈可以在同一位置审计。
目标点数低于 `minimum_target_points` 时，排序器调用
`_rank_target_search_candidates()`，对所有观测障碍的阴影生成在线候选；
达到该点数后，才切换为基于目标表面不确定性的定向 NBV。

### A. Target is partially visible / A. 目标部分可见

`_candidate_directions()` creates directions from:

- normals of target faces with poor visible support;
- the observed vector from target center to nearby blockers;
- behind, left, and right tangential directions around those blockers.

`_candidate_directions()` 根据低覆盖目标面的法向、目标到附近障碍的观测方向，
以及障碍后方和左右切向方向生成在线候选方向。

For nearby blockers, `known_target_vantage_specs()` computes three geometric
camera goals from target completion and blocker occupancy:

- above the blocker while looking at the target;
- left of the blocker silhouette;
- right of the blocker silhouette.

`camera_pose_ik()` converts each `(camera_position, look_at)` goal into a
six-joint command. It starts from HOME and current joints, jointly minimizes
camera-position and look-at errors, and rejects candidates above 30 mm position
error or 0.22 rad angular error. If no camera-pose candidate is valid,
`_qposes_from_direction()` supplies a deterministic kinematic fallback derived
from the same observed direction.

对于附近障碍，`known_target_vantage_specs()` 根据目标补全和障碍观测占用生成
越过障碍、障碍左侧和障碍右侧三个相机目标。`camera_pose_ik()` 从 HOME 和
当前关节两个初值求解相机位置与朝向；位置误差超过 30 mm 或角度误差超过
0.22 rad 的候选被拒绝。如果没有有效的相机位姿候选，系统才使用由同一观测
方向生成的 `_qposes_from_direction()` 关节模板作为回退。

### B. Target is completely hidden / B. 目标完全不可见

When no usable target cloud exists, `rank_active_view_candidates()` delegates
to `_rank_target_search_candidates()`:

1. `target_search_hypotheses()` projects a shadow volume behind every observed
   blocker relative to the current camera. Each shadow has left, center, and
   right overlapping cells.
2. `target_search_union_vantage()` proposes one overhead camera goal covering
   the union of a multi-blocker shadow.
3. Per-blocker overhead goals and an online high/side search lattice are also
   generated.
4. `camera_pose_ik()` and `camera_look_at_ik()` turn those observation-derived
   goals into reachable joint commands.

当目标完全不可见时，`rank_active_view_candidates()` 转入
`_rank_target_search_candidates()`。`target_search_hypotheses()` 根据当前
相机到各障碍的方向，在每个障碍后方建立左、中、右三个重叠阴影单元；
`target_search_union_vantage()` 为多障碍阴影并集生成一个高位观察目标；随后
加入逐障碍高位目标和在线高位/侧向搜索格点，并通过 `camera_pose_ik()` 与
`camera_look_at_ik()` 转换为可达关节命令。

These shadow cells mean “the target could be here.” They are not target truth.
In hidden-target search mode the normal gain floor is temporarily reduced to
zero so exploration is not stopped before the first target points appear.

阴影单元只表示“目标可能位于这里”，不是目标真值。完全隐藏搜索阶段会暂时将
普通收益门限降为零，避免在首次看到目标点之前过早停止探索。

## 6. Candidate Visibility And Ranking / 候选可见性与排序

For every candidate, a scratch `MjData` applies the candidate robot qpose and
obtains the resulting wrist-camera pose through forward kinematics. No physical
scene state is changed during this prediction.

对每个候选，系统在独立的临时 `MjData` 中应用候选关节位姿，通过正运动学
获得腕部相机位姿，不会改变真实执行状态。

`_candidate_target_visibility()` evaluates sparse target/completion surface
samples:

1. `_camera_frustum_mask()` tests which samples project into the image.
2. Observed obstacle AABBs provide a cheap ray-intersection broad phase.
3. `_build_voxel_occlusion_grid()` builds a separate 5 mm named occlusion grid
   from visible and symmetry-completed obstacle points.
4. `VoxelOcclusionGrid.ray_blockers()` checks camera-to-sample rays against
   actual occupied voxels, preventing a coarse AABB from being the final
   visibility decision.

`_candidate_target_visibility()` 先检查目标表面样本是否进入相机视锥，再用
障碍 AABB 做射线粗筛，最后使用 `_build_voxel_occlusion_grid()` 建立的 5 mm
具名遮挡体素网格进行精确射线检查。因此 AABB 只负责加速，不是最终可见性判定。

For a partially visible target, the current score is:

```text
occlusion_gain = 0.25 for an occlusion-directed candidate, otherwise 0
uncertainty_gain = min(1,
    0.75 * face_weight + occlusion_gain + 0.10 * workspace_gain)
expected_gain = clamp(
    uncertainty_gain * expected_visible_surface_ratio - repeat_penalty,
    0, 1)
```

`expected_visible_surface_ratio` becomes zero when minimum frustum or
line-of-sight thresholds are not met. Already visited names, near-duplicate
joint poses, and face families that produced low real gain are removed.

若候选视锥覆盖或视线比例低于阈值，则其可见性分数直接归零。已访问名称、
与历史关节位姿过近的候选，以及本轮真实扫描收益过低的方向族都会被过滤。

For a completely hidden target, the search score is:

```text
score = clamp(
    0.82 * predicted_visibility
  + 0.12 * shadow_region_overlap
  + 0.06 * new_workspace_coverage,
    0, 1)
```

Candidates are sorted by descending score. Before the selected qpose is
executed, `capture_view()` calls
`observed_path_safety.check_observed_joint_path()` against current observed
occupancies. A live contact guard remains active during movement. Unsafe views
are skipped and added to the failed-view set.

候选按分数降序排列。执行选中位姿前，`capture_view()` 使用
`observed_path_safety.check_observed_joint_path()` 对当前观测占用检查完整关节
路径；运动期间继续启用实时接触联锁。不安全视角会被跳过并加入失败集合。

## 7. Feedback Loop And Stop Conditions / 闭环与停止条件

After a successful scan, the new view is appended, all clouds and occupancies
are rebuilt, and uncertainty is recomputed. The loop continues when any of the
following is true:

- target points remain below the required minimum;
- `unknown_surface_ratio` exceeds the configured limit;
- a grasp blocker still requests a boundary view;
- a relevant occupancy is uncertain;
- the previous view had low real point gain and another candidate exists.

成功扫描后，新视角会加入累积集合，所有点云和占用都会重建，然后重新计算
不确定性。目标点不足、未知面比例过高、仍有抓取阻挡物、相关占用不确定，或
上一个视角真实增益过低时，循环会继续。

The loop stops on resolved uncertainty, exhausted view budget, or no safe and
informative candidate. Low-gain views are not treated as successful evidence.

循环在不确定性已解决、视角预算耗尽，或不存在安全且有信息的候选时停止。
低收益视角不会被当作有效感知证据。

## 8. Important Distinction Between Two Voxel Grids / 两种体素网格的区别

The implementation intentionally has two related but different grids:

| Grid | Default resolution | Purpose |
|---|---:|---|
| `ObservedOccupancy.voxel_points` | 4 mm | Robot, grasp, push, and relocation collision geometry |
| `VoxelOcclusionGrid` | 5 mm plus configured dilation | Camera-to-target line-of-sight estimation |

代码中存在两个用途不同的体素网格：4 mm `ObservedOccupancy` 用于机械臂、
抓取、推动和搬移碰撞规划；5 mm `VoxelOcclusionGrid` 用于相机到目标样本的
视线遮挡估计。两者不可混为同一个缓存或同一套安全阈值。

## 9. Main Functions / 关键函数索引

| Stage / 阶段 | Function / 函数 | Output / 输出 |
|---|---|---|
| RGB-D capture / 采集 | `render_wrist_rgbd_segmentation()` | RGB, depth, segmentation |
| Back-projection / 反投影 | `rgbd_perception.camera_points()` | Dense world-coordinate points |
| Per-view segmentation / 单视角分割 | `perceive_current_view()` | Target points, clutter, `ObjectCloud` |
| Multi-view fusion / 多视角融合 | `merge_views()` | Fused scan dictionary |
| Robust occupancy / 稳健占用 | `build_observed_occupancy()` | Named `ObservedOccupancy` records |
| Target uncertainty / 目标不确定性 | `target_surface_uncertainty()` | Unknown faces and ratio |
| Hidden-space hypotheses / 隐藏空间假设 | `target_search_hypotheses()` | Observation-derived shadow cells |
| Geometric camera goals / 几何相机目标 | `known_target_vantage_specs()` | `(camera_position, look_at)` records |
| Camera IK / 相机逆解 | `camera_pose_ik()` | Reachable six-joint qpose and errors |
| Candidate ranking / 候选排序 | `rank_active_view_candidates()` | Ranked `ActiveViewCandidate` list |
| Execution and refusion / 执行与重新融合 | nested `capture_view()` inside `perceive_easy_scene()` | Appended view and rebuilt scan |

## 10. Debugging Interface / 调试接口

Use `--active-view-debug-dir` to save every uncertainty record, candidate score,
selected view, visibility estimate, and reason:

```bash
cd /home/zhengqi-sun/桌面/search-eat/07

MUJOCO_GL=egl ./run.sh \
  --case partial_occlusion \
  --no-gui --hold-seconds 0 \
  --active-view-debug-dir results/active_view_debug/rgbd_pipeline \
  --result-json results/diagnostics/rgbd_pipeline.json
```

使用该目录可以审计每次扫描为何被选择或拒绝，而无需读取 MuJoCo 物体位姿
真值。

## 11. Scan-Only Timing Check / 纯扫描速度检查

On 2026-08-03, the same deterministic
`distributed_triple_clutter00_occlusion` scene was run twice per policy with
physical clearing disabled by `--max-scene-actions 0`. The measured perception
times were:

| Policy / 策略 | Runs / 两次耗时 | Mean / 平均 |
|---|---:|---:|
| RGB-D-guided dynamic NBV | 5.949 s, 5.895 s | 5.922 s |
| Fixed-view survey | 11.260 s, 11.242 s | 11.251 s |

The RGB-D-guided path therefore reduced this scan-stage time by 47.4% and was
about 1.90 times as fast. It stopped after identifying that an RGB-D-supported
open frontier was physically blocked by `clutter_02`; the fixed survey kept
moving through preset views. Both runs ended with `target_search_exhausted`
because clearing was deliberately disabled, so this benchmark demonstrates
faster transition to the clearing decision, not improved task success.

2026-08-03 使用同一个确定性三障碍场景，并通过
`--max-scene-actions 0` 故意禁用物理清障。RGB-D 引导 NBV 平均
感知耗时为 5.922 s，固定视角普查为 11.251 s，前者减少
47.4%，约快 1.90 倍。加速来自系统及时识别“值得扫描的平台方向
被 `clutter_02` 物理挡住”，而非继续执行预设视角。两组都因禁用
清障而以 `target_search_exhausted` 结束，因此该数据只证明更快地
转入清障决策，不代表端到端成功率已提高。

Raw audits / 原始审计：

- `results/diagnostics/nbv_speed_dynamic_1_20260803.json`
- `results/diagnostics/nbv_speed_dynamic_2_20260803.json`
- `results/diagnostics/nbv_speed_fixed_1_20260803.json`
- `results/diagnostics/nbv_speed_fixed_2_20260803.json`

## 12. Sealed Legacy And Hybrid Wrist NBV / 封装旧流程与混合腕部 NBV

The runtime now exposes one explicit backend boundary in
`core/nbv_policy.py`. `LegacyNBVBackend.decide()` preserves the former target
scan stopping rules and remains the command-line default. The new
`HybridNBVBackend.decide()` and `SafeHybridNBVBackend` are opt-in through
`--nbv-backend hybrid|safe_hybrid`; therefore experiments with either combined
policy cannot silently alter established runs.

运行时现在通过 `core/nbv_policy.py` 提供唯一显式后端边界。
`LegacyNBVBackend.decide()` 完整保留旧的目标扫描停止条件，并且仍是
命令行默认值。新的 `HybridNBVBackend.decide()` 只有在显式传入
`--nbv-backend hybrid` 或 `safe_hybrid` 时才启用，因此不会悄悄改变既有实验。

The hybrid phase order is:

```text
workspace_exploration
-> target_discovery / target_completion
-> path_safety_observation
-> stop_scanning
```

### 12.1 Unknown workspace / 未知工作区

The first phase reuses `workspace_nbv.build_workspace_coverage()` and
`workspace_nbv.plan_next_workspace_view()`. It scores observation-derived
frontiers by expected newly explained cells, intended-frontier coverage,
viewpoint diversity, motion cost, and route cost. This follows the general
information-gain principle of Potthast and Sukhatme's probabilistic NBV work;
the local implementation remains a deterministic RGB-D grid planner rather
than a reproduction of their probabilistic belief model.

第一阶段复用当前的工作区 frontier 规划器。它按预期新解释网格、
frontier 覆盖、视角多样性、关节运动代价和中转路线代价评分。这里只是
借鉴“未观测空间的信息收益”思想，并未声称复刻论文的概率信念模型。

### 12.2 Closed-loop target gain / 闭环目标收益

After global evidence is sufficient, the normal
`active_view_planning.rank_active_view_candidates()` loop continues to score
missing target surfaces and target-blocker boundaries. Every successful camera
motion triggers real RGB-D capture, refusion, and a fresh decision. This is the
same closed-loop pattern emphasized by ActiveGrasp: predicted information only
selects an action; the next decision uses the updated reconstruction.

全局证据足够后，系统继续为目标缺失表面和目标-障碍边界评分。
每个安全执行的视角都会产生新 RGB-D，然后重新融合、重新决策。预测收益只负责
选择动作，真实观测才决定下一步。

### 12.3 Provisional path-safety observation / 临时路径安全观测

`build_provisional_path_safety()` rasterizes four horizontal gripper-approach
envelopes around the observation-derived target cloud. It chooses the corridor
with the fewest observed obstacle cells, then the smallest unknown ratio. When
that ratio exceeds `HYBRID_NBV_PATH_MAX_UNKNOWN_RATIO`, its coarse cells are
passed to `rank_active_view_candidates()` as an additional soft score:

```text
hybrid_expected_gain = target_information_gain
                     + path_weight * visible_path_corridor_ratio
                     - repeat_penalty
```

This stage is inspired by Arruda et al.'s safety view planning, which observes
space relevant to a grasp trajectory. The current implementation is deliberately
more conservative in what it claims: before a final grasp exists, it observes a
robot-sized provisional approach envelope. It does **not** certify final IK or
whole-arm safety; the existing grasp preflight remains mandatory.

`build_provisional_path_safety()` 在观测目标周围栅格化四条水平夹爪接近走廊。
它先选已观测障碍网格最少的走廊，再比较未知比例。若走廊仍含大量未知区，
该区域就作为相机候选的额外软评分。由于此时还没有最终抓取姿态，它只表示
“最有希望的机器人尺寸接近包络已被看清”，不代表 IK 或整机械臂路径已通过。

Primary references / 原始资料：

- [Potthast and Sukhatme, A Probabilistic Framework for Next Best View Estimation in a Cluttered Environment](https://robotics.usc.edu/resl/publications/821/)
- [Breyer et al., Closed-Loop Next-Best-View Planning for Target-Driven Grasping](https://arxiv.org/abs/2207.10543)
- [Arruda et al., Active Vision for Dexterous Grasping of Novel Objects](https://arxiv.org/abs/1708.04185)

### 12.4 SO-101 safe receding-horizon routes / SO-101 安全短步路线

`safe_hybrid` keeps the same phase order as `hybrid`, but changes the workspace
route contract. A full candidate route must pass observed 3-D occupancy,
fixed-workcell, whole-arm, fingertip-pad, and measured-free-workplane checks.
It may not use the compatibility backend's guarded descent into unknown space.

When only the final part enters unknown workplane space,
`safe_workspace_exploration.build_safe_route_prefix()` backs away from the
first rejected sample and preserves earlier HOME/high-transit waypoints.
`gaze_aligned_prefix_variants()` then turns only the SO-101 wrist-camera joints
toward the intended frontier. Every gaze variant is checked again. The best
safe intermediate pose captures real RGB-D; all occupancy/frontier evidence is
rebuilt before the next route is selected. If no meaningful prefix exists, the
planner reports no safe candidate without relying on contact to discover the
failure.

`safe_hybrid` 的阶段顺序与 `hybrid` 相同，但工作区路线契约更严格。完整路线
必须通过观测三维占用、固定工作台、整条机械臂、两个爪尖 pad 和已测自由台面
检查，不能使用旧后端“末段进入未知区、交给接触守卫”的兼容例外。

若只有路线末段进入未知台面，`build_safe_route_prefix()` 会退到首个拒绝采样
之前，同时保留 HOME/高位中转；`gaze_aligned_prefix_variants()` 仅让 SO-101
腕部相机关节提前看向 frontier。每个变体仍重新执行完整安全检查。安全中间
位姿拍到真实 RGB-D 后，系统重建占用和 frontier，再决定下一小步。

This is an SO-101 adaptation of three published ideas rather than a line-by-line
reproduction: unknown-space expansion, closed-loop target gain, and
collision-aware whole-body gaze.

### 12.5 Failure and rollback semantics / 失败与回退语义

- `legacy`: path evidence is ignored and old stopping behavior is preserved.
- `hybrid`: unresolved global coverage cannot fall through to a target view;
  unresolved path evidence returns `hybrid_path_safety_unresolved` without a
  physical action.
- `safe_hybrid`: unknown-space route endings become safe observation prefixes;
  no valid prefix ends with `dynamic_coverage_unreachable` and no fixed pose.
- Unknown backend names fail during setup.
- The pre-change files and exact manual restore commands live in
  `backups/combined_wrist_nbv_20260804-164900/`.
- The safe-route pre-change snapshot lives in
  `backups/safe_hybrid_nbv_20260804-172512/`.

### 12.6 Incremental safe roadmap / 增量安全路线图

`--nbv-backend safe_roadmap` evaluates Cartesian camera poses, frontier-joint
poses, and local-roadmap expansion in every decision. Cartesian IK receives
55% of the bounded planning time; the remaining budget is reserved for the
other families. Local expansion uses deterministic 0.04/0.07/0.10-rad steps,
including coupled pan, shoulder, elbow, wrist, and roll motion toward the live
frontier. A blocked route may be shortened only to a prefix that passes the
whole-arm, both-pad, observed-occupancy, known-free-space, camera-framing, and
positive-gain checks. Guarded descent into unknown space is forbidden.
Every successful roadmap edge retains its executed waypoint sequence.
Backtracking replays that sequence in reverse under the runtime guard instead
of creating a new straight interpolation between graph nodes.

The same public `plan_safe_camera_route()` interface guards workspace-frontier
and target-shadow views. Hidden-target candidates are first partitioned by
descending blocker `hypothesis_cells`; route cost and visibility rank candidates
only inside that blocker tier. The planner may enter the next tier only after
every candidate in the higher tier has a recorded route rejection or a
candidate-local zero-gain suppression. The latter is stored as a
`(blocker, face)` key in `shadow_tier_audit`, so failure on one blocker cannot
hide the same face of another blocker.

The preferred stop uses 80% free-space coverage plus resolved target-sized
unknown-space evidence. A semantic handoff at 75% free-space coverage
requires three distinct successful views, at least one positive named blocker
shadow, no unattributed target-sized region, and exhausted safe NBV branches.
This handoff is explicitly recorded as `blocker_shadow_understood`; it is not
reported as full 80% coverage.

每次决策都同时评估 Cartesian、frontier joint 和局部路网候选。
Cartesian IK 最多使用 55% 规划时间，其余时间留给另两类。局部路网用
0.04/0.07/0.10 rad 多尺度步长，并让 pan、肩、肘、腕与 roll 朝实时
frontier 联动。安全前缀必须同时通过整机械臂、两个 pad、观测占用、
已知自由空间、取景和正收益检查；不允许受守护下降进入未知空间。
每条已成功路网边保存实际执行的 waypoint 序列；回退时在运行守卫下精确
逆序重放，不在两个图节点之间重新直线插值。

工作区与目标阴影视角共用 `plan_safe_camera_route()`。隐藏目标候选先按
`hypothesis_cells` 降序分成障碍层；视线、收益和路线代价只在同层内排序。
只有上一层全部候选都有明确路线拒绝或当前候选零实测收益证据，才允许
降级到下一障碍。零收益抑制按 `(blocker, face)` 记录到
`shadow_tier_audit`，不会误伤另一障碍的同方向视角。

理想停止改为 80% 自由区域覆盖，并要求目标尺寸未知空间证据闭合。
75% 自由区域覆盖的语义交接还必须有三个成功不同视角、
正的具名障碍阴影、不再存在未归属的目标尺寸区域，且安全 NBV 分支已耗尽。
该状态记为 `blocker_shadow_understood`，不会冒充 80% 完整覆盖。

Rollback snapshot / 回退快照：
`backups/safe_roadmap_nbv_20260804-180234/`.

Current route/shadow rollback snapshot / 当前路网与阴影排序回退快照：
`backups/nbv_route_shadow_20260804-200358/`.

## Rollback / 回退

This file is documentation only and does not change runtime behavior. To remove
it, move it into `recycle/rgbd_active_view_doc_20260722_155259/` and restore the
README from that folder.

本文档不改变运行时行为。如需回退，将本文档移动到
`recycle/rgbd_active_view_doc_20260722_155259/`，并从该目录恢复 README。
