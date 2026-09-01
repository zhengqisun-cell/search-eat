# RGB-D 障碍占用与主动视角：完整中文白话说明

本文说明当前 `07` 代码怎样从腕部相机的 RGB-D 图像得到世界坐标点云，
怎样融合多个视角，怎样建立障碍占用，以及怎样在线计算下一个扫描位姿。

> **当前版本提示（2026-08-04）：** 主流程只使用
> `safe_roadmap + dynamic_only`。下文的 `legacy`/`hybrid`/`safe_hybrid`
> 内容保留为历史说明。理想扫描结束要求 80% 可扫描自由区域覆盖，
> 并且不存在未归属的目标尺寸未知区；若已达 75%，三个视角又能把
> 未解释区域明确归因到某个障碍阴影，
> 不再存在未归属的目标尺寸区域，并且安全相机路线已耗尽，
> 系统可以转入清障，但还不能直接抓取。

文中所说的“观测”只来自 RGB-D、segmentation、相机位姿和机器人运动学。
MuJoCo 物体的真实 body 位姿和物体 qpos 不允许进入感知、占用或视角规划。
MuJoCo contact 只可在机器人已经运动时当紧急停止信号。

先记住几个白话词汇：

- **RGB**：普通彩色图像。
- **Depth**：每个像素到相机的距离。
- **Segmentation**：每个像素属于哪个物体的标签图。
- **点云**：很多个三维坐标点的集合。
- **AABB**：始终与世界 X/Y/Z 轴平行的长方盒。
- **OBB**：可以跟着物体在 XY 平面旋转的长方盒。
- **体素**：三维空间里的小方格，类似三维像素。
- **视锥**：相机镜头能够看到的锥形空间。
- **IK**：先给出相机或夹爪想到的位置，再反求机器人各关节应该转多少。

---

## 1. RGB-D To World Point Cloud / RGB-D 转世界坐标点云

### 1.1 采集三张对齐图像

入口函数是 `core/clutter_perception.py` 中的
`render_wrist_rgbd_segmentation()`。

它使用同一个 `wrist_cam` 和同一个画面尺寸渲染：

1. `rgb`：彩色图；
2. `depth`：深度图，单位是米；
3. `seg`：分割图，像素里保存 MuJoCo geom id。

三张图宽高完全相同，因此 RGB 中第 `(u,v)` 个像素、depth 中第 `(u,v)` 个数值和
segmentation 中第 `(u,v)` 个标签表示同一条相机射线。

函数内部创建三个 renderer，分别开启普通彩色、深度和 segmentation 渲染。
渲染完成后会在 `finally` 中关闭它们，避免积累显存和渲染资源。

输入：`mujoco, model, data, camera_name, width, height`。

输出：`(rgb, depth, seg)`。

失败意义：如果 XML 中没有 `wrist_cam`，后续坐标转换无法进行，程序会明确报错。

### 1.2 把每个深度像素变成三维点

函数是 `core/rgbd_perception.py` 中的 `camera_points()`。

假设一个深度像素的坐标是 `(u,v)`，深度是 `z`。函数先根据相机垂直视场角
`fovy` 计算焦距：

```text
focal = 0.5 * image_height / tan(fovy / 2)
```

然后把像素反投影到相机坐标系：

```text
x_cam = (u - image_width / 2) / focal * z
y_cam = -(v - image_height / 2) / focal * z
p_cam = [x_cam, y_cam, -z]
```

`-z` 是因为 MuJoCo 相机朝自己的局部 `-Z` 方向看。

最后用机器人当前关节状态经过正运动学得到的相机位置 `cam_pos` 和旋转
`cam_mat` 转成世界坐标：

```text
p_world = cam_pos + p_cam * cam_mat^T
```

结果仍然保留图像的高和宽，形状为 `height x width x 3`。也就是每个像素现在都有
一个世界 `(x,y,z)` 坐标。

这个设计的好处是：每个视角的点一生成就在同一个世界坐标系中，后面融合时
可以直接连接，不需要再做 ICP 点云配准。

### 1.3 删掉无效点

`perceive_current_view()` 设置有效点条件：

```text
0.04 m < depth < 1.00 m
world_z > platform_top - 0.01 m
```

这会删除：

- 离镜头太近的深度噪声；
- 超过工作范围的远点；
- 平台下方的无关点。

### 1.4 区分目标和每个障碍

`magenta_target_mask()` 用颜色门限识别洋红色目标：

```text
R > 150, G < 110, B > 150
```

这个颜色 mask 和上面的有效深度 mask 取交集，得到 `target_points`。

`_clutter_geom_ids()` 遍历场景里的 geom，只保留名字以 `clutter_` 开头的 geom。
`blocker_name_from_geom()` 再把同一个障碍的多个几何部件归并为稳定名称，
例如 `clutter_03_top` 和 `clutter_03_side` 都归到 `clutter_03`。

对每个 geom id，segmentation 图会产生一个 mask。像素数少于
`CLUTTER_MIN_BLOCKER_POINTS` 时，该物体在这个视角里太小或噪声太多，会被忽略。

### 1.5 单视角输出里有什么

`_object_cloud()` 把一个物体包装成 `ObjectCloud`。空点云返回 `None`；非空点云记录：

- 稳定物体名称；
- geom id；
- 世界坐标点云；
- 可选 RGB 颜色；
- 该视角点云的 `mins/maxs`；
- 来源视角；
- 是否为目标。

`perceive_current_view()` 最终返回：

- 目标点和颜色；
- RGB、depth、segmentation 和 target mask；
- 每个障碍的 `ClutterAABB`；
- 目标与障碍的 `ObjectCloud` 列表；
- 当前相机视锥覆盖的平台网格单元。

`camera_workspace_cells()` 负责最后一项。它把平台上的二维网格中心投影回相机画面，
返回真正落在画面且深度有效的网格 id。这用来表示“这个视角看过了平台的哪些区域”。

现在还会额外记录 `camera_position` 和
`camera_workplane_cells()` 产生的 8 mm 细网格。前者来自机器人相机运动学，
后者只说明某个细网格处于该视角的理论视锥内。它们配合真实台面点判断“这个
未知区域是否位于某个已观测障碍后方”，但理论视锥本身仍不能算真实覆盖。

---

## 2. Multi-view Accumulation / 多视角点云累积

### 2.1 累积的总入口

`workflow.perceive_easy_scene()` 是当前完整感知主函数。它内部维护：

- `view_outputs`：所有成功视角的原始输出；
- `visited_qposes`：已经真实到达的关节位姿；
- `failed_active_view_names`：被路径或碰撞拒绝的视角；
- `failed_active_view_faces`：实际收益过低的方向族；
- `active_debug_records`：每轮候选排名和选择原因。

如果 `--perception` 不是 `rgbd`，该函数会转入兼容路径，不会建立本文所说的障碍占用。

### 2.2 `capture_view()` 是单次扫描的完整封装

`capture_view()` 是 `perceive_easy_scene()` 内部的局部函数。输入包括视角名称、六关节指令、
进度、视角类型、选择理由和兼容旧记录的视场请求。实际采集始终统一为
D435 标称 `87° x 58°` 深度视野。

它严格按以下顺序工作：

1. 保存当前关节姿态作为安全回撤点；
2. 如果已有观测占用，调用 `check_observed_joint_path()` 在动作前检查整条关节路径；
3. 路径不安全时，把名称放入失败集合，返回 `(0,0)`，机器人不动；
4. 路径通过后，用 `scan_motion.move_to_measured()` 沿已检查路线运动，同时持续运行 `scan_motion_guard()`；
5. 到位后短暂稳定；
6. 如果运动中碰到目标或障碍，立即停止并回到扫描起点，返回 `(0,0)`；
7. 把旧记录中的逐视角 `fovy` 请求统一为 D435 的 `58°` 垂直视场，采集后恢复模型值；
8. 调用 `perceive_current_view()`；
9. 把结果追加到 `view_outputs`；
10. 把关节位姿追加到 `visited_qposes`；
11. 立即重新调用 `merge_views()`；
12. 返回本视角新看到的目标点数和障碍数。

`scan_motion_guard()` 只看执行期 contact，它不读物体位姿来规划。它的作用是防止
“本来只想换视角，却在路上把障碍推走”。

`move_to_measured()` 会按关节行程为短、中、长路线生成 `1/3/5 mrad` 的内部
插值目标，以减少长路线中没有必要的目标数量。但机器人不会在这些目标之间
跳跃：每次真实发出的指令仍只允许领先实测关节 `0.8 mrad`，并保留 `1 mrad`
跟踪硬门限。伺服虽然慢、但仍持续接近当前目标时，只记入
`lead_limited_steps`，不消耗异常等待预算；只有实测关节停止进展或超过跟踪
门限才累计 `tracking_wait_steps`。因此长而正常的路线不会再因固定预算被误判
为卡死，真正停滞的路线仍会有界中止并按实测历史原路回撤。

### 2.3 开机扫描和隐藏目标广域普查

系统先执行 `observation_qposes()` 给出的少量 bootstrap 视角。这些视角只负责给系统第一批
点云，之后的主动视角由当前点云和遮挡关系在线生成。

如果 bootstrap 之后目标点仍少于 `--min-target-points`（默认 `80`），且广域普查
开关已开启，`run_hidden_target_environment_survey()` 会：

1. 获取广角环境候选位姿；
2. `predicted_environment_cells()` 在临时 `MjData` 中预测每个位姿能覆盖哪些平台网格；
3. 每次选择“能新覆盖最多未看网格”的候选；
4. 分数相同时选关节移动更小的；
5. 只有实际新视角至少看到目标点或障碍点，才计为成功普查视角；
6. 每次采集后重建目标位置假设图；没有未归因或待验证的目标尺寸区域后停止；
7. 基础候选不够时再用 supplemental 候选，但受额外视角上限约束；
8. 普查后检查回 HOME 的路径，安全才回去。

这个普查仍然是广角几何覆盖，不是从 MuJoCo 真值读取目标所在区域。

### 2.4 目标位置假设图怎样决定是否继续扫

`workspace_nbv.build_workspace_coverage()` 不再只问平台是否达到固定 95% 覆盖。
当目标尚未出现时，它按以下顺序处理：

1. 真实看到的空台面排除目标位置；
2. 已观测障碍 OBB 占据的台面位置也不能放目标；
3. 用已知的目标最小 XY 尺寸腐蚀剩余未知区，细缝和小孔不会被当成藏目标空间；
4. 对每个仍能容纳目标的中心网格，检查所有覆盖它的历史相机视角；
5. 若某个视角到该网格的射线没有穿过已观测障碍，该网格仍是
   `unattributed_target_hypothesis_cells`，必须继续全局搜索；
6. 若射线都穿过障碍，但障碍还没有至少两个来源视角支持，该网格进入
   `unverified_shadow_hypothesis_cells`，系统优先补看障碍侧面；
7. 只有全部相关视角都由证据充分的障碍解释时，才进入
   `resolved_shadow_hypothesis_cells`。

这里使用的是指向标称目标中心高度的三维射线。射线必须同时穿过障碍的观测
XY OBB 和 Z 范围，因此相机能从低障碍上方看到目标区域时，不会把它误记为
该障碍的阴影。

动态 NBV 只围绕前两类未解决网格生成 frontier。目标已找到，或
`search_priority_cells` 为空时，全局搜索才能结束。此时
`likely_occluders` 按它们解释的目标假设网格数排序，给后续清障提供“主要遮挡物”
证据。关闭 `TARGET_HYPOTHESIS_NBV_ENABLED` 可恢复旧覆盖率停止方式。

### 2.5 `merge_views()` 怎样融合

`merge_views()` 对所有成功视角做以下操作：

1. 用 `numpy.vstack` 连接所有目标点和颜色；
2. 按稳定物体名称连接每个障碍的点；
3. 记录每个物体的来源视角集合；
4. 对每个物体保存每视角可见点的中位中心；
5. 对平台视锥网格取并集，得到已观测区域；
6. 重新构造每个 `ObjectCloud`；
7. 调用 `build_observed_occupancy()` 重建每个物体的占用；
8. 如果稳健占用开启，`ClutterAABB.points/mins/maxs` 改用体素点和稳健边界；
9. 仍单独保留 `raw_mins/raw_maxs` 供诊断和严格门控后的保守回退；
10. 用目标点中位数建立观测 `target_pose`。

返回的融合 `scan` 中包含：目标点云、目标点、障碍列表、物体点云、命名占用、
不确定占用名单、已覆盖平台网格和每视角摘要。

---

## 3. Building Observed Obstacle Occupancy / 建立观测障碍占用

### 3.1 公开入口和输出

公开入口是：

```python
build_observed_occupancy(object_clouds, voxel_size=0.004)
    -> dict[str, ObservedOccupancy]
```

它遍历每个非空 `ObjectCloud`，调用 `build_occupancy()`，最后返回“物体名 -> 占用”字典。

`ObservedOccupancy` 不是一个简单盒子。它同时保存：

- `raw_points`：清除 NaN/无穷大后的全部原始点；
- `robust_points`：删除边缘离群点后的稳健点；
- `voxel_points`：每个被占小方格的质心；
- `voxel_indices`：被占小方格的整数索引；
- 原始和稳健 `mins/maxs`；
- XY OBB 的中心、两根方向轴、半宽和四角；
- Z 高度范围；
- 来源视角和每视角中心；
- 多视角中心离散、有效上限和相对比值；
- `confidence` 和 `uncertain`；
- 体素尺寸。

### 3.2 清理点云

`_finite_points()` 把输入整理成 `N x 3` 数组，删掉任何一个坐标为 NaN 或无穷大的点。
如果清理后一个点都没有，`build_occupancy()` 抛出 `ValueError`，不会伪造一个空障碍。

### 3.3 原始边界和 5%/95% 稳健边界

`build_occupancy()` 先保存全部原始点的 `raw_mins/raw_maxs`。然后在 X、Y、Z 每个轴上分别计算
5% 和 95% 分位数，只保留同时落在三个稳健区间里的点。

目的是不让一个飞得很远的深度噪声把整个障碍“拉胖”。但如果过滤后点数少于
`max(8, min(min_points, raw_count)//2)`，说明过滤太激进，系统会退回原始点和原始边界。

### 3.4 4 mm 体素降采样

`voxel_downsample()` 用以下方式把点分配到体素：

```text
voxel_key = floor(point / voxel_size)
```

同一个 key 的所有点最后只留一个质心。这会减少重复表面点，使不同扫描距离下的点密度
对碰撞计算影响更小。默认体素边长是 `0.004 m`。

### 3.5 XY OBB 是怎样算的

`_xy_obb()` 只在平台 XY 平面上建立旋转盒：

1. 用所有 XY 点的中位数作为初始中心；
2. 点数至少为 3 且有明显展开时，计算协方差矩阵；
3. 对协方差矩阵做特征值分解，最大特征值的方向当作物体主轴；
4. 若轴方向构成了镜像坐标系，翻转第二根轴；
5. 把所有点投影到两根轴；
6. 使用投影的 2% 和 98% 分位数计算中心和半宽；
7. 每个半宽最少是 `4 mm`。

点太少或几乎重合时，它使用世界 X/Y 轴作为回退。

### 3.6 多视角一致性和置信度

对同一物体，系统已保存每个视角可见点的中位中心。当至少有两个视角时：

```text
median_center = 所有视角中心的中位数
center_spread = 最远视角中心到 median_center 的 XY 距离
object_radius_xy = norm(obb_half_xy)
effective_limit = max(0.015 m, 0.85 * object_radius_xy)
```

对大障碍，允许的中心差异会随它的尺寸增大；对小障碍，下限是 `15 mm`。

点数置信度：

```text
point_confidence = min(1, raw_count / (40 * 5))
```

多视角一致性：

```text
consistency = max(0, 1 - spread / (effective_limit * 2))
```

最终：

```text
confidence = 0.7 * point_confidence + 0.3 * consistency
```

当原始点少于 `40`，或 `center_spread > effective_limit` 时，`uncertain=True`。
这会迫使系统再看一看，而不是拿不稳定的占用直接开始推动。

### 3.7 占用辅助函数

- `ObservedOccupancy.center`：用 OBB XY 中心和 Z 范围中点构造观测中心。
- `ObservedOccupancy.half`：返回 XY OBB 半宽和 Z 半高，Z 半高最少 `4 mm`。
- `obb_corners_xy`：返回 XY OBB 的四个世界坐标角点。
- `translated_corners_xy()`：返回假设物体平移后的四个角。
- `segment_distance_xy()`：一次计算很多点到一条 XY 线段的最短距离。
- `corridor_intersects()`：检查一条有半径和高度范围的扫掠走廊是否碰到占用体素。
- `point_sets_distance_xy()`：分块计算两组点的最小 XY 距离，避免一次建立过大矩阵。
- `translated_occupancy_on_platform()`：检查平移后每个 OBB 角点是否留在平台边界内。

---

## 4. Estimating What Is Still Unknown / 估计还没被看到的部分

### 4.1 为什么要有“规划点云”

相机通常只看到目标面向镜头的几个面。如果直接把它当成完整物体，规划器会把背面
的空间错认为空地。

`complete_scan()` 是 `perceive_easy_scene()` 里的局部函数。它调用
`complete_target_cloud_symmetric()` 生成 `planning_target_points`。

重要区别：

- `target_points`：真实看到的点，供 GraspNet 使用；
- `planning_target_points`：真实点加上保守对称补全，供避碰和空间规划使用。

补全点绝不会冒充真实观测点送给 GraspNet。

### 4.2 对称补全怎样工作

`complete_target_cloud_symmetric()` 至少需要 3 个目标点；否则原样返回，并记录
`target_cloud_too_small`。

有足够点时：

1. 对 X/Y/Z 取 5% 和 95% 分位数；
2. 可见尺寸与任务允许的保守最小尺寸逐轴取较大值；
3. XY 中心用稳健边界中点，Z 底部锚定到支撑面；
4. 在估计长方体网格上生成合成点；
5. 将合成点和真实可见点连接。

输出除了规划点云，还包括可见/补全点数、估计边界和估计尺寸，方便日志审计。

### 4.3 怎样计算“未知表面比例”

`target_surface_uncertainty()` 先通过 `_completion_bounds()` 获得补全边界。如果目标点
少于 3 或补全不可用，会返回“目标点太少”的不确定结果。

`_face_coverage()` 检查长方体六个面：`x_min/x_max/y_min/y_max/z_min/z_max`。
对每个面：

1. 选出离该面足够近的真实目标点；
2. 把该面分成 `3 x 3` 小格；
3. 统计有真实点支持的格子比例；
4. 同时记录这个面附近的真实点数；
5. 当覆盖低于 `0.25`，或点数少于 `12`时，该面被认为未知。

六个面的未知程度取平均，得到 `unknown_surface_ratio`。它越接近 1，说明目标越多
表面还没有真实点云支持。

`target_surface_uncertainty()` 还会从 `grasp_blockers` 里找一个最相关遮挡物，写入
`occluded_by`，后面可以针对该障碍左侧、右侧或上方生成视角。

---

## 5. Computing The Next Scan Pose / 计算下一个扫描位姿

### 5.1 当前真正使用的入口

当前主循环直接调用：

```python
candidates, uncertainty = rank_active_view_candidates(
    mujoco, model, data, scan,
    visited_qposes, visited_names, failed_faces,
)
```

返回值是已排序的 `ActiveViewCandidate` 列表和当前不确定性记录。
`workflow.py` 主循环直接从中选择第一个通过安全门且达到收益门限的候选，
使动作 mask、失败视角和重规划反馈都在同一位置接受审计。

`ActiveViewCandidate` 保存视角名、六关节姿态、总分、期望收益、面方向、理由、视锥覆盖、
视线比例、重复惩罚和遮挡几何类型，并可通过 `to_json()` 写入调试文件。

### 5.2 目标已经部分可见

`_candidate_directions()` 从当前点云动态生成方向，不是读取某个 case 的固定扫描顺序。

来源包括：

- 目标六个面中覆盖低的面法向；
- 从目标观测中心指向附近障碍的方向；
- 障碍后方、左侧和右侧切向。

`known_target_vantage_specs()` 在已知部分目标中心时，对每个相关障碍生成三个真正的
相机位置和注视点：

1. 越过障碍顶部看目标；
2. 从障碍轮廓左侧看目标；
3. 从障碍轮廓右侧看目标。

位置里的高度和横向偏移由当前观测到的障碍边界计算，不是某个场景的手写坐标。

`camera_pose_ik()` 对每个 `(camera_position, look_at)` 求解。它只优化前 5 个机械臂关节，
保留夹爪关节。每轮使用位置 Jacobian 和角速度 Jacobian 联合减小误差，并将每次
关节更新限制在小范围内，避免数值跳变。

目标可见模式中，位置误差超过 `30 mm` 或注视角误差超过 `0.22 rad` 的候选会被拒绝。
如果这些几何相机位置都无法求解，`_qposes_from_direction()` 才使用由同一观测方向
生成的确定性关节模板回退。

### 5.3 目标完全不可见

目标点云不足时，`rank_active_view_candidates()` 转入 `_rank_target_search_candidates()`。

`target_search_hypotheses()` 根据“当前相机 -> 观测障碍”的方向，在每个障碍背后生成
左、中、右三个相互重叠的搜索阴影。这些阴影只表示“目标可能在这里”。

`_box_surface_samples()` 在这些阴影盒表面采样，用来预测候选相机能否看见这片空间。

`target_search_union_vantage()` 对多个障碍生成一个覆盖整个阴影并集的高位视角，
避免在还没有目标点时过早认定某一个障碍就是真遮挡物。系统还会加入每个障碍的
高位视角和在线高位/侧向搜索格点。

`camera_look_at_ik()` 重点修正相机朝向，使镜头对准阴影。它用角度 Jacobian 优化前 5 个关节，
最终返回关节姿态和注视角误差。误差超过 `0.28 rad` 的搜索候选不会进入排名。

完全隐藏模式下，当前主循环会把候选收益下限临时设为 `0`。原因是第一个目标点出现前，
预测收益本来就可能很低；如果仍使用普通 `0.12` 门限，系统可能在探索开始前就停下。

---

## 6. Candidate Visibility And Ranking / 候选可见性与排序

### 6.1 候选预测不会移动真实场景

对每个候选，规划器新建一个临时 `MjData`，把候选关节姿态放入临时状态，
然后调用正运动学得到相机位置和朝向。这一步不会修改正在运行的真实 `data`。

### 6.2 先检查表面样本是否在画面里

`_target_surface_samples()` 在目标补全盒的表面上生成稀疏样本点。
`_camera_frustum_mask()` 把每个样本转到候选相机坐标系，检查：

- 样本是否在相机前方；
- 深度是否在有效范围内；
- 水平和垂直角度是否落在视锥内。

返回一个与样本数相同的布尔 mask。

### 6.3 再检查视线是否被障碍挡住

`_candidate_target_visibility()` 分两层检查从相机到每个目标/阴影样本的射线：

1. `_segment_intersects_aabb()` 用障碍 AABB 快速筛出“可能相交”的射线；
2. 最终判断使用 `VoxelOcclusionGrid.ray_blockers()` 检查真正被占的体素。

`_symmetry_complete_obstacle_points()` 可以对障碍可见点做保守对称补全，防止射线从没被相机看到的
障碍背面“穿过去”。`_build_voxel_occlusion_grid()` 把这些点放入默认 `5 mm` 体素网格，
再按配置膨胀一层。每个体素保留障碍名，因此调试记录可以说明是哪个障碍挡住视线。

`VoxelOcclusionGrid.ray_blockers()` 从相机到样本点沿射线取样，查询经过的具名体素，并在
目标端点前保留 `4 mm` 距离，避免把目标紧邻的表面误当成遮挡。

因此 AABB 在这里只是快速粗筛，不是最后可见性决定。

### 6.4 部分可见目标的分数

`_aabb_cells()` 把目标或边界区域投入工作区网格。
`_target_visibility_cells()` 生成目标需要被看到的网格，
`_boundary_visibility_cells()` 生成目标-障碍边界需要被看到的网格，
`_overlap_ratio()` 计算候选相机视锥对它们的覆盖比例。

当前部分可见模式的核心分数是：

```text
occlusion_gain = 遮挡导向候选时为 0.25，否则为 0

uncertainty_gain = min(1,
    0.75 * face_weight
  + occlusion_gain
  + 0.10 * workspace_gain)

expected_gain = clamp(
    uncertainty_gain * expected_visible_surface_ratio
  - repeat_penalty,
    0, 1)
```

如果表面样本进入视锥的比例小于 `0.05`，或通过障碍视线检查的比例小于 `0.10`，
`expected_visible_surface_ratio` 归零。

名称已访问、关节姿态与旧视角过近、或某个面方向之前的真实收益过低时，
候选会被删除或受到重复惩罚。

### 6.5 完全隐藏目标的分数

`_rank_target_search_candidates()` 的分数为：

```text
score = clamp(
    0.82 * predicted_visibility
  + 0.12 * shadow_region_overlap
  + 0.06 * new_workspace_coverage,
    0, 1)
```

- `predicted_visibility`：阴影表面样本中，同时进入视锥且视线没被挡住的比例；
- `shadow_region_overlap`：候选视锥覆盖阴影工作区网格的比例；
- `new_workspace_coverage`：该相机将新看到的平台网格比例。

这个分数只用于同一个障碍内的候选排序。隐藏目标时，系统先把
障碍按 `hypothesis_cells` 降序分层：最高层只要还有一个安全视角，
就不允许低层用更短路线“抢走”优先级。只有高层候选全部因 IK、
碰撞、取景或重复被拒绝，才转向下一障碍。失败抑制键是
`(blocker, face)`，一个障碍的失败不会屏蔽另一障碍的同方向视角。

### 6.6 分数高也不等于可以执行

候选关节位姿选中后，`capture_view()` 首先调用
`observed_path_safety.check_observed_joint_path()`。

`robot_collision_geom_ids()` 找到需要与观测占用检查的机器人几何体。
`check_observed_joint_path()` 沿当前关节角到目标关节角进行采样，每次前进不超过配置的
`0.035 rad`，并通过 `_points_touch_geom()` 检查占用点是否进入机器人几何体加安全余量的范围。

静态路径通过后，机器人真正运动时还会启用 `scan_motion_guard()`。
所以安全有两层：动作前用观测占用预检，动作中用 contact 紧急停止。

---

## 7. Feedback Loop And Stop Conditions / 闭环与停止条件

### 7.1 每次新扫描后会重做什么

成功执行一个主动视角后，系统不是只把点数加一下，而是完整重做：

1. 把新视角加入 `view_outputs`；
2. `merge_views()` 重新融合所有目标和障碍点；
3. `build_observed_occupancy()` 重新建立所有占用；
4. `complete_scan()` 重新建立目标规划点云；
5. `blockers_for_grasp()` 重新计算哪些障碍进入抓取周边；
6. `target_surface_uncertainty()` 重新计算六个面和未知比例；
7. 下一轮基于新状态重新生成候选。

这才是“闭环”：扫描 -> 重建认知 -> 再决定下一步，而不是一开始就把全部扫描顺序写死。

### 7.2 什么时候继续扫描

以下任一条成立时，系统会尝试继续：

1. 目标点少于 `--min-target-points`，默认 `80`；
2. 目标已经有基本点云，但 `unknown_surface_ratio > --max-unknown-surface-ratio`，默认 `0.35`；
3. 还有 `grasp_blockers`，而且这是第一个主动视角，或上一个视角真实收益低；
4. 与目标或当前遮挡有关的 occupancy 仍是 `uncertain`。

当目标少于 `80` 点时，所有观测障碍都被视为相关占用；目标已可见时，只关注
`grasp_blockers` 中不确定的占用。

### 7.3 主循环怎样选一个候选

普通情况下，主循环选择第一个 `score >= --min-view-gain` 的候选，默认门限是 `0.12`。
因为候选已经按分数降序排列，所以这就是当前的启发式 top-1 决策。

完全隐藏搜索时，门限临时为 `0`，但候选仍必须通过视锥、视线、IK、去重和路径安全检查。

### 7.4 什么是“低真实收益”

候选分数只是执行前预测。真正到位后，`capture_view()` 返回这个视角实际看到的
目标点数 `view_points`。

当 `view_points < ACTIVE_VIEW_MIN_FACE_POINTS`，当前默认是 `12`，则：

- `last_active_view_low_gain=True`；
- 低收益视角名加入失败集合；
- 它对应的面方向加入 `failed_active_view_faces`；
- 日志输出 `active view retry | reason=low_observed_gain`；
- 如果还有候选，下一轮继续。

因此“预测分数高”不会被当成已经获得新点云的证据。

### 7.5 主动扫描的停止原因

当前循环会在以下任一情况停止：

1. `uncertainty_resolved`：目标点数足够，未知面不超标，也没有必须继续补扫的相关障碍；
2. `no_safe_or_informative_view`：没有候选能同时通过收益、IK、去重、视线和安全条件；
3. `view_budget_exhausted`：已用完 `--max-active-views`，默认 `4`；
4. 主动视角功能被关闭，或 `--observation-mode single`；
5. 视角执行期碰撞，当前候选被拒绝并回撤；若还有预算则尝试别的候选。

### 7.6 主动扫描停止后还会做一次总判断

主动视角循环结束后，`occluded_space_search_state()` 区分“已经可以规划”和“视角用尽但
遮挡空间仍未解决”。

物理揭露空间需要同时满足：

- 功能开启；
- 主动视角已用尽；
- 存在观测到的可能遮挡物；
- 目标点仍少于 `80`，或目标点少于 `700` 且未知面比例仍大于 `0.35`。

如果目标仍少于 `80` 点，`perceive_easy_scene()` 返回 `target_search_exhausted=True`，
让上层考虑揭露空间清障。如果有少量目标点但仍少于 `700`、未知比例仍高，
也可返回 `reveal_required=True`，避免将“刚看到一个小角”误当成感知已经足够。

清障的后续细节见
[`REVEAL_SPACE_CLEARING_ZH.md`](REVEAL_SPACE_CLEARING_ZH.md)。

### 7.7 调试记录怎样保存

如果命令行提供 `--active-view-debug-dir`，`write_active_debug()` 会对每一轮写出：

- 当前 `unknown_surface_ratio`；
- `occluded_by`；
- 前 12 个候选的分数、视锥、视线和原因；
- 选中视角，或没有候选的原因；
- 当前收益门限；
- 被低真实收益压制的面方向。

可用以下命令记录一次完整闭环：

```bash
cd /home/zhengqi-sun/桌面/search-eat/07

MUJOCO_GL=egl ./run.sh \
  --case partial_occlusion \
  --no-gui --hold-seconds 0 \
  --active-view-debug-dir results/active_view_debug/rgbd_pipeline_zh \
  --result-json results/diagnostics/rgbd_pipeline_zh.json
```

### 7.8 `safe_hybrid` 怎样避免“用碰撞发现未知空间”

原来的兼容路线在高位中转已经安全、但最后一小段进入未观测台面时，可以让
机器人继续下降，再依靠执行期接触守卫停止。这不会穿透物体，但对于腕部相机
来说仍然太晚：爪尖 pad 可能先碰到遮挡物，视角却没有采集成功。

显式传入 `--nbv-backend safe_hybrid` 后，逻辑改为：

1. `workspace_nbv.plan_next_workspace_view()` 仍然从实时 frontier 生成候选；
2. 完整路线先检查观测障碍 occupancy、平台、整条机械臂和两个 pad；
3. `check_known_free_qpose_chain()` 若发现末段进入未知台面，不再批准冒险下降；
4. `safe_workspace_exploration.build_safe_route_prefix()` 退到首个失败采样之前；
5. `gaze_aligned_prefix_variants()` 保持肩肘安全路线，只让腕部相机提前转向 frontier；
6. 每个腕部凝视变体再次做同一套完整检查；
7. 到达安全中间位姿后拍 RGB-D，重新融合点云、占用和 frontier，再规划下一步。

因此它是“看一小步、走一小步、再看”的闭环，而不是一次性赌完整路线。
`legacy` 和 `hybrid` 没有被改写；只有 `safe_hybrid` 使用此契约。

一次 `partial_occlusion` CPU/EGL 回归中，旧路线在 HOME 后只有约 `4.3%`
accounted coverage；`safe_hybrid` 用两个无接触在线中间视角达到约 `84.6%`，
并获得 26 个真实目标点。该数据验证了安全扫描改进，不表示后续清障和抓取已经
全部通过。

### 7.9 `safe_roadmap` 怎样继续扩展安全空间

`safe_hybrid` 只会在路线进入未知台面前停下。如果一条远端路线先被已经观测
到的障碍挡住，它会直接拒绝。显式选择 `--nbv-backend safe_roadmap` 后，系统
还会尝试以下闭环：

1. 在首次预计碰撞采样之前退后若干插值点；
2. 对截短路线重新检查整条机械臂、两个 pad、平台、观测占用和已知自由台面；
3. 若远端候选仍不可用，在当前安全关节姿态附近生成小范围局部 PRM 样本；
4. 只保留能看到实时 frontier、视线未被占用遮挡且收益足够的样本；
5. 移动一小步并采集 RGB-D，然后用新点云重新生成下一批候选；
6. 目标阴影补扫也必须通过同一个 `plan_safe_camera_route()`，不能直接跳过
   pad 路径检查。

当前路网不再把 Cartesian 全部失败当作启动条件。每次决策都会比较
Cartesian、frontier joint 和 local-roadmap 三类候选；Cartesian 最多使用
55% 规划时间。局部路网用 0.04/0.07/0.10 rad 步长，并加入 pan、肩、
肘、腕、roll 朝 frontier 的联动。当前节点无路时，机器人退回上一个已验证
节点再展开其他分支；历史节点和已试候选仍保留在审计图中。
每条成功边还会保存它实际执行过的关节 waypoint。回退时系统在执行守卫下
将这条安全路线精确倒放，不会在两个节点之间重新直线插值、抄近路。

安全前缀不仅要“不碰”，还必须确实对准平台/frontier 并有正收益。
受守护的未知空间下降已从 `safe_roadmap` 禁用。

目标阴影视角先按障碍的 `hypothesis_cells` 分层。只有更高层的路线全部不可行，
或该层已尝试视角的实测阴影减少为零，才能尝试下一层。零收益只按
`(blocker, face)` 屏蔽当前障碍的当前面，并写入 `shadow_tier_audit`；
不会因为一个障碍失败就屏蔽其他障碍的同方向视角。

修改前快照与恢复命令位于：
`backups/safe_roadmap_nbv_20260804-180234/`。

本轮路网和阴影排序修改的快照与恢复命令位于：
`backups/nbv_route_shadow_20260804-200358/`。

早期中文版文档整理时的 README 副本和 SHA256 仍保存在：

```text
recycle/rgbd_active_view_zh_20260722_161740/
```
