# RGB-D Occupancy And Active-View Pipeline / RGB-D 障碍占用与主动视角流程

## Purpose / 文档用途

This document explains the current implementation path from wrist-camera
RGB-D images to accumulated object point clouds, robust obstacle occupancy, and
the next wrist-camera scan pose. It describes the code as it runs today rather
than a proposed architecture.

本文说明当前代码如何把腕部相机 RGB-D 图像转换为累积物体点云和稳健障碍
占用，以及如何从这些观测计算下一次腕部相机扫描位姿。本文描述的是现行实现，
不是未来方案。

## Runtime Information Boundary / 运行时信息边界

Allowed inputs are RGB-D, segmentation, camera extrinsics, robot joint state,
robot kinematics, platform bounds, and previous view history. MuJoCo body poses
and object qpos truth are not active-view or occupancy-planning inputs. MuJoCo
contact may still act as an execution-time emergency stop.

允许的运行时输入包括 RGB-D、分割、相机外参、机器人关节状态、机器人运动学、
平台边界和历史视角。MuJoCo 物体 body 位姿与物体 qpos 真值不会进入主动视角或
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
world_z > platform_top - 0.01 m
```

The magenta RGB mask identifies the target. Segmentation geometry ids are
mapped to stable `clutter_XX` names by `_clutter_geom_ids()` and
`blocker_name_from_geom()`. Each object becomes one `ObjectCloud` containing
world points, source-view metadata, and per-view bounds.

`clutter_perception.perceive_current_view()` 首先滤除过近、过远和平台下方点。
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
- the union of platform-grid cells covered by all camera frusta;
- target RGB colors and per-object geometry ids.

`merge_views()` 按稳定物体名称分组并使用 `numpy.vstack` 连接各视角点云；同时
记录贡献视角集合、各视角可见点中位中心、所有相机视锥覆盖的平台网格并集、
目标颜色和物体几何体 id。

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

### Actual runner entry / 当前主循环入口

The current runner calls:

```python
candidates, uncertainty = active_view_planning.rank_active_view_candidates(
    mujoco, model, data, scan, visited_qposes, visited_names, failed_faces
)
```

It then selects the first safe candidate whose `score >= --min-view-gain`
(default `0.12`). Ranking and threshold selection intentionally live in the
active loop so action masks and failed-face feedback are audited in one place.

当前主循环直接调用 `rank_active_view_candidates()`，再选择第一个安全且分数
不低于 `--min-view-gain`（默认 `0.12`）的候选。排序和门限选择保留在主动
视角循环内，使动作 mask 与失败视角反馈可以在同一位置审计。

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

## Rollback / 回退

This file is documentation only and does not change runtime behavior. To remove
it, move it into `recycle/rgbd_active_view_doc_20260722_155259/` and restore the
README from that folder.

本文档不改变运行时行为。如需回退，将本文档移动到
`recycle/rgbd_active_view_doc_20260722_155259/`，并从该目录恢复 README。
