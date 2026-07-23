# 07 全局工作平面覆盖 NBV 改造计划

## 1. 计划状态

- 状态：设计阶段，尚未实现。
- 目标模块：`07` 的 RGB-D 多视角感知流程。
- 主要替换范围：第二页“多视角点云累积”中，除首个安全启动视角以外的固定扫描动作。
- 保留范围：第五页开始的目标表面 NBV、抓取规划、清障与整回合安全审计。
- 核心原则：只使用机器人可获得的 RGB-D、关节状态、标定模型和观测派生 occupancy，不读取目标或障碍物的仿真真值。

## 2. 改造目标

当前第二页先执行固定的 bootstrap 视角，再在目标观测不足时从固定的环境普查候选池中选择视角。改造后应变为：

1. 只保留一个经过验证的固定安全启动视角 `HOME`。
2. 从 `HOME` 的真实 RGB-D 中提取实际可见的工作平面点。
3. 把工作平面离散成二维网格，维护“已真实观察”“已被可靠障碍解释”和“仍未知”三种状态。
4. 根据最大未知区域、遮挡边界和当前覆盖缺口，动态生成相机位置和 `look_at` 目标。
5. 复用相机位姿 IK、视锥预测、体素 LOS、重复视角过滤和观测路径安全守卫。
6. 选择预计新增有效覆盖最大的安全候选，真实移动并重新采集 RGB-D。
7. 每次扫描后重新构建覆盖状态、重新生成候选，不一次性固定后续视角序列。
8. 达到覆盖目标、增益下限、最大视角预算或安全候选耗尽时停止。

本计划优化的是“新增唯一工作平面覆盖”，不是原始点云点数。靠近同一小块区域取得大量密集点，不应被误认为获得了大量新信息。

## 3. 当前实现与主要问题

### 3.1 当前三层视角

当前代码使用三组预设关节偏移：

1. 普通 bootstrap：
   - `home`
   - `left_pan`
   - `high`
   - `wrist_roll`
2. 环境普查候选：
   - `env_home`
   - `env_pan_left`
   - `env_pan_right`
   - `env_left_pan`
   - `env_high`
   - `env_wrist_roll`
   - `env_roll_left`
   - `env_top_left`
   - `env_top_right`
3. 覆盖不足时的 supplemental 候选：
   - `env_left_edge_fill`
   - `env_sweep_left_low`
   - `env_sweep_right_low`
   - `env_sweep_front_left`
   - `env_sweep_front_right`
   - `env_sweep_center_high`
   - `env_sweep_left_high`
   - `env_sweep_right_high`
   - `env_sweep_roll_back`

当前环境普查已经会按“预计新增平台网格数”动态选择执行顺序，但候选姿态本身仍是人工设定的离散列表。

### 3.2 当前覆盖不是实际 RGB-D 平面覆盖

`clutter_perception.camera_workspace_cells()` 当前根据：

- 候选相机位置；
- 候选相机方向；
- 相机 FOV；
- 固定平台高度；

计算哪些平台网格理论上会落入相机视锥。

它没有证明对应网格真的产生了工作平面深度点，也没有完整处理障碍遮挡。因此目前的 `workspace_cells` 更接近“视锥覆盖”，而不是“真实观测覆盖”。

可能出现：

```text
平台网格进入相机画面
        ↓
被统计为已覆盖
        ↓
实际该区域完全被障碍挡住，没有取得平面点
```

### 3.3 固定视角不能针对实际缺口调整

固定视角库只能在预先设计的几个关节偏移中选择，不能根据当前未知区域现场生成：

- 面向平台左后角的新相机位姿；
- 绕过某个观测障碍边界的侧视位姿；
- 同时覆盖多个未知区域的联合俯视位姿；
- 与当前关节状态更接近但信息收益相同的替代姿态。

### 3.4 冷启动仍需要一个固定安全种子

第一次观测之前没有：

- 目标点云；
- 障碍 occupancy；
- 工作平面覆盖；
- 安全可见空间。

因此不能在零观测状态下可靠地生成任意动态姿态。改造后仍保留一个固定且经过验证的 `HOME` 视角，用于打破“需要观测才能计算视角”的循环依赖。

## 4. 设计原则

### 4.1 观测受限

允许使用：

- 实际采集的 RGB；
- 实际采集的深度；
- 相机内参和标定外参；
- 机器人关节编码和运动学模型；
- 已知、标定过的固定工作台范围和高度；
- 从 RGB-D 得到的目标点云、平面点云和障碍 occupancy；
- 基于观测信息做出的保守补全。

禁止使用：

- 目标 `body.xpos` 或自由关节真值；
- 障碍物真实姿态；
- 未观测物体的真实网格；
- 在候选相机位置提前渲染真实仿真场景；
- 使用隐藏目标真值作为 `look_at`；
- 通过仿真场景真值直接判断某候选能否看见目标。

### 4.2 真实覆盖优先

覆盖状态必须来自实际 RGB-D 平面点，而不是只根据视锥推测。

视锥和 LOS 只用于候选的预期收益评分；候选执行后，必须以真实扫描结果更新状态。

### 4.3 空间唯一性优先

评分使用新增网格数量，不使用新增原始点数：

```text
coverage_gain =
|predicted_visible_plane_cells - accounted_cells|
-------------------------------------------------
               |workspace_cells|
```

### 4.4 安全优先

动态生成的候选必须依次通过：

1. 工作区相机位置约束；
2. 相机位姿 IK；
3. 关节限位；
4. 机器人自碰检查；
5. 与已观测 occupancy 的候选位姿碰撞检查；
6. 与已观测 occupancy 的运动路径检查；
7. 执行期接触守卫；
8. 失败回撤和候选抑制。

任何信息增益都不能覆盖安全拒绝。

### 4.5 有界、可停止、可审计

动态循环必须设置：

- 最大扫描视角数；
- 最小有效增益；
- 连续低收益次数；
- 重复视角抑制；
- 无安全候选停止原因；
- 每次候选选择的 JSON 审计记录。

## 5. 新的数据模型

### 5.1 单视角输出新增字段

建议在 `perceive_current_view()` 输出中新增：

```python
{
    "plane_points": np.ndarray,          # 本视角实际看到的工作平面点
    "observed_plane_cells": set[int],    # 本视角真实平面点覆盖的网格
    "visible_workspace_cells": set[int], # 仅用于调试的理论视锥覆盖
    "plane_model": {
        "normal": [x, y, z],
        "offset": value,
        "source": "calibrated_height" | "ransac",
        "inlier_count": int,
        "residual": float,
    },
}
```

### 5.2 融合 scan 新增字段

建议在 `merge_views()` 输出中新增：

```python
{
    "plane_points": np.ndarray,
    "observed_plane_cells": set[int],
    "confident_obstacle_footprint_cells": set[int],
    "accounted_workspace_cells": set[int],
    "unknown_workspace_cells": set[int],
    "plane_coverage_ratio": float,
    "accounted_coverage_ratio": float,
    "coverage_source_views": dict[int, tuple[str, ...]],
}
```

定义：

```text
observed_plane_cells
    实际由 RGB-D 工作平面点支持的网格。

confident_obstacle_footprint_cells
    被高置信障碍 occupancy 占据、无法直接看到底层平面的网格。

accounted_workspace_cells
    observed_plane_cells ∪ confident_obstacle_footprint_cells。

unknown_workspace_cells
    workspace_cells - accounted_workspace_cells。
```

### 5.3 为什么需要 accounted coverage

放在平台上的物体会永久遮住其底部平面。如果只要求实际平面点覆盖达到 95%，机器人可能无限尝试观察永远不可见的物体底面。

因此：

- `plane_coverage_ratio` 用于报告真实看到多少裸平面；
- `accounted_coverage_ratio` 用于决定场景是否已被充分解释；
- 障碍 footprint 只有在 occupancy 足够可靠时才能计入 accounted；
- occupancy 不确定时，相关区域仍保留为未知。

## 6. 工作平面点提取

### 6.1 推荐的第一版：标定高度带

当前场景已有标定平台高度 `PLAT_TOP`。第一版可使用：

```python
inside_xy = workspace_min_xy <= point.xy <= workspace_max_xy
near_plane = abs(point.z - PLAT_TOP) <= PLANE_Z_TOLERANCE
not_object = ~target_mask & ~clutter_mask
plane_mask = valid_depth & inside_xy & near_plane & not_object
```

建议新增配置：

```python
WORKPLANE_Z_TOLERANCE = 0.005
WORKPLANE_MIN_VIEW_POINTS = 20
WORKPLANE_CELL_MIN_POINTS = 2
```

要求：

- 只使用有效深度；
- 排除目标和障碍分割点；
- 限制在工作区 XY 边界内；
- 对离群点做统计或体素过滤；
- 单个网格至少获得最低点数才标记为实际观察。

### 6.2 可选增强：RANSAC 平面验证

为了防止固定高度误差，可对候选平面点运行 RANSAC：

1. 拟合最大支持平面；
2. 要求法线与世界 Z 轴夹角小于阈值；
3. 要求拟合高度接近标定 `PLAT_TOP`；
4. 要求内点覆盖面积和点数达到下限；
5. 失败时不更新平面覆盖，并记录原因。

推荐策略不是完全放弃标定高度，而是：

```text
标定高度负责限定搜索范围
RANSAC 负责验证实际平面一致性
```

### 6.3 网格化

复用或扩展现有 `workspace_grid()`：

```python
cell_x = floor((point.x - workspace_min_x) / resolution)
cell_y = floor((point.y - workspace_min_y) / resolution)
cell_id = cell_y * width + cell_x
```

第一版使用独立的 8 mm 实测工作平面网格。现有 2.5 cm 网格仅保留给
旧版理论视锥覆盖日志，不能参与新的覆盖完成判定。默认目标宽度约
24 mm，2.5 cm 网格会让一个目标或窄未知区落入单个网格，无法可靠表达
frontier。8 mm 网格在当前平台范围内约有 1700 个单元，计算量仍可控。

## 7. 未知区域与 frontier 构建

仅获得一个未知网格集合不足以指导相机。建议进一步构建连续区域：

1. 对 `unknown_workspace_cells` 做四邻域或八邻域连通分量分析；
2. 删除面积小于阈值的孤立噪声区域；
3. 为每个区域计算：
   - 面积；
   - XY 中心；
   - 边界网格；
   - 到最近已观察区域的距离；
   - 到最近障碍 occupancy 的距离；
   - 是否位于障碍后方；
   - 是否曾被候选观察但没有实际新增点。
4. 按区域面积、遮挡可能性和历史失败次数排序。

建议的数据结构：

```python
@dataclass(frozen=True)
class WorkspaceFrontier:
    frontier_id: str
    cells: frozenset[int]
    boundary_cells: frozenset[int]
    center: np.ndarray
    area: float
    nearest_blocker: str | None
    occlusion_likelihood: float
    failed_view_count: int
```

## 8. 动态相机候选生成

### 8.1 候选来源

建议生成四类候选：

1. `global_overview`
   - 面向最大未知区域中心的高位俯视视角。
2. `frontier_orbit`
   - 围绕未知区域中心，从不同方位和高度观察。
3. `blocker_boundary`
   - 对障碍邻近未知区域，从障碍左、右、上方观察。
4. `fallback_safe`
   - 保留少量已验证固定视角，只在动态 IK 无候选时使用。

### 8.2 基于未知区域的采样

对每个优先 frontier，可采样：

```text
方位角：8 个
水平距离：2 个
高度：3 个
look_at：frontier 中心或边界中心
```

初始最多产生：

```text
8 × 2 × 3 = 48 个 camera pose specs / frontier
```

为了控制计算量：

- 每轮只处理最大的 2～3 个 frontier；
- 先进行工作区边界和粗几何过滤；
- 再进入 IK；
- 最终最多评分固定数量的可达候选。

### 8.3 相机位置约束

候选相机位置必须位于预定义安全观察壳层内：

```text
workspace center 周围的允许 XY 范围
平台上方的允许高度范围
相机与平台的最小距离
相机与观测障碍的最小距离
```

不允许仅因为 IK 可达就把相机放入未知障碍区域。

### 8.4 复用相机 IK

复用第五页的 `camera_pose_ik()`：

```python
camera_position = sampled_position
look_at = frontier_center
seeds = (HOME, current_q, nearest_success_q)
```

候选需要满足位置和角度误差门限。建议第一版沿用已有门限，再通过测试调优：

```text
position_error <= 0.030 m
angular_error <= 0.22 rad
```

SO-101 的五自由度手腕不一定能同时满足任意相机位置和 look-at。若这一
Cartesian camera-pose family 没有安全解，可使用 `frontier_joint_family`
回退：根据当前 frontier 方位在线计算 pan，再生成少量通用高位姿态；只有
真实视锥覆盖该 frontier 且通过相同路径硬门控时才能执行。这仍不是固定
扫描序列，也不能直接调用 `env_*` 具名视角。

### 8.5 去重

拒绝：

- 已执行的候选名称；
- 已失败的 candidate family；
- 前五关节与历史姿态距离小于阈值；
- 相机位置和朝向都与已访问视角过近；
- 预计可见网格集合与已有候选高度重合。

除了关节距离，建议新增视角空间距离：

```text
camera position distance < 20 mm
and camera forward angle < 10 degrees
```

## 9. 候选可见性预测

### 9.1 前向运动学

候选预测只计算：

- 机器人候选关节状态；
- 腕部相机位置和朝向；
- 相机 FOV。

第一阶段必须使用 robot-only scratch state：只写机器人关节和控制量，
禁止复制完整 `data.qpos`。物体自由关节即使变化，也不得改变候选 FK/IK
和排序结果。

### 9.2 视锥过滤

将以下样本投影到候选相机：

- 未知 frontier 网格中心；
- frontier 边界网格；
- 障碍边界邻近网格；
- 少量已观察网格，用于估计重叠。

得到：

```text
frustum_unknown_cells
frustum_frontier_cells
frustum_known_cells
```

### 9.3 LOS 与障碍遮挡

从候选相机位置向每个未知网格中心发射射线：

```text
candidate camera → unknown plane cell center
```

遮挡几何只允许来自：

- 已观测障碍 occupancy；
- 对观测障碍做出的保守补全；
- 固定、已知的工作台结构。

不使用仿真物体真实几何。

候选的预计新增覆盖为：

```text
predicted_visible_new_cells =
frustum_unknown_cells
- cells_blocked_by_observed_occupancy
```

### 9.4 对未知空间保持保守

未观测空间不能自动视为空闲。建议：

- 相机光线穿越未知区可以获得信息收益，但降低置信度；
- 机器人实体运动路径进入未知 occupancy 区必须直接拒绝，不能用高信息
  收益抵消；
- 优先选择从已知自由高空区域观察未知平面的姿态；
- 动态扫描尽量通过 `HOME` 或高位安全 waypoint 连接。

## 10. 评分函数

建议第一版评分：

```text
coverage_gain =
    predicted_visible_new_cells / total_workspace_cells

frontier_gain =
    predicted_visible_frontier_cells / frontier_cells

boundary_gain =
    predicted_visible_blocker_boundary_cells / boundary_cells

view_diversity =
    与历史相机方向的差异

motion_cost =
    当前关节状态到候选关节状态的归一化距离

repeat_penalty =
    与历史低收益视角的相似程度
```

初始组合建议：

```text
score =
  1.00 * coverage_gain
+ 0.25 * frontier_gain
+ 0.20 * boundary_gain
+ 0.10 * view_diversity
- 0.15 * motion_cost
- 0.50 * repeat_penalty
```

这些权重是初始工程值，不作为最终结论。调参必须基于固定场景集和审计日志，不允许只挑成功案例。

### 10.1 必须先门控再评分

以下条件不满足时，候选直接丢弃，不允许靠高分抵消：

- IK 门限；
- 关节限位；
- 相机位置壳层；
- 自碰；
- 目标候选姿态静态碰撞；
- 观测 occupancy 路径安全；
- 机器人低位扫掠体积完全位于已知自由空间；
- 最低视锥覆盖；
- 最低预期新增覆盖。

## 11. 动态全局覆盖循环

建议伪代码：

```python
capture_fixed_home_view()
scan = merge_and_complete(view_outputs)

for coverage_index in range(max_global_views):
    scan = rebuild_workspace_coverage(scan)

    if stop_by_coverage(scan):
        stop_reason = "coverage_resolved"
        break

    frontiers = build_workspace_frontiers(scan)
    candidate_specs = generate_workspace_camera_specs(frontiers, scan)
    candidates = solve_filter_and_score(candidate_specs, scan)

    candidate = best_candidate_above_threshold(candidates)
    if candidate is None:
        stop_reason = "no_safe_or_informative_global_view"
        break

    result = capture_view(candidate)
    write_global_view_debug(candidate, result, scan)

    if result.rejected:
        suppress_candidate(candidate)
        continue

    scan = merge_and_complete(view_outputs)
    update_real_plane_coverage(scan)

    if result.new_accounted_cells < low_gain_limit:
        suppress_candidate_family(candidate)
        consecutive_low_gain += 1
    else:
        consecutive_low_gain = 0

    if consecutive_low_gain >= low_gain_patience:
        stop_reason = "global_view_low_gain"
        break
```

## 12. 停止条件

目标仍不可见或证据不足时，第一版必须满足以下正常完成条件：

```text
accounted_coverage_ratio >= 0.95
and successful_distinct_views >= 3
```

如果启动扫描已经获得足够目标点，并且目标附近的观测占用允许进入现有
目标表面 NBV/抓取检查，则立即结束全局覆盖阶段。不能为了满足三个全局
视角而延误原本可直接处理的简单场景。

同时支持以下安全或预算停止：

- 达到 `GLOBAL_VIEW_MAX_VIEWS`；
- 最佳候选预计新增覆盖低于阈值；
- 连续两次真实新增覆盖低于阈值；
- 所有候选 IK 失败；
- 所有候选路径不安全；
- 候选均与失败视角重复；
- 工作平面提取连续失败；
- 执行期接触守卫触发且无法安全恢复。

每次停止必须记录明确的 `stop_reason`，不能只返回空候选。

建议新增配置：

```python
GLOBAL_COVERAGE_NBV_ENABLED = True
GLOBAL_VIEW_MAX_VIEWS = 6
GLOBAL_VIEW_MIN_EXPECTED_GAIN = 0.02
GLOBAL_VIEW_MIN_REAL_CELL_GAIN = 3
GLOBAL_VIEW_LOW_GAIN_PATIENCE = 2
GLOBAL_ACCOUNTED_COVERAGE_GOAL = 0.95
GLOBAL_MIN_DISTINCT_VIEWS = 3
GLOBAL_FRONTIER_MIN_CELLS = 3
GLOBAL_CANDIDATE_MAX_FRONTIERS = 3
GLOBAL_CANDIDATE_MAX_IK = 12
WORKPLANE_GRID_RESOLUTION = 0.008
GLOBAL_VIEW_UNKNOWN_PATH_SAFE_Z = 0.23
```

## 13. 与目标 NBV 的衔接

### 13.1 两个 NBV 的职责

```text
Global Coverage NBV
    解释整个工作平面和障碍分布。

Target Surface NBV
    减少目标表面未知度并看清目标/障碍边界。
```

二者应共享：

- 相机姿态 IK；
- 候选 FK；
- 相机视锥投影；
- 体素 LOS；
- 重复视角检测；
- 失败 family 抑制；
- 路径安全；
- 调试 JSON。

二者不应共享同一个未经区分的评分目标。

### 13.2 推荐切换逻辑

第一版采用带直接可见早停的串行切换：

```text
HOME 实际扫描
      ↓
目标证据是否充分? ──是──→ 目标补全和目标表面 NBV
      │否
      ↓
全局覆盖 NBV
      ↓
完成或有界停止
      ↓
目标补全和目标表面 NBV
```

后续版本可加入自适应权重：

- 目标完全不可见：全局覆盖权重最高；
- 目标刚出现但点数不足：全局覆盖和目标证据并重；
- 目标信息充分：目标表面 NBV 权重最高；
- 目标工作区存在 blocker：目标/障碍边界权重最高。

第一版不建议立即实现统一连续权重优化，以免难以定位覆盖和目标 NBV 的回归原因。

## 14. 文件级改造方案

### 14.1 `core/config.py`

新增：

- 工作平面提取容差；
- 平面网格最低点数；
- 全局 NBV 开关；
- 最大动态全局视角数；
- 覆盖目标；
- 最低预计/实际增益；
- frontier 规模门限；
- 候选采样范围；
- 安全观察壳层；
- 评分权重；
- 调试输出开关。

保留现有固定环境视角配置作为兼容 fallback，完成验收前不删除。

### 14.2 `core/clutter_perception.py`

新增或拆分：

```python
extract_workplane_points(...)
workplane_cells_from_points(...)
observed_obstacle_footprint_cells(...)
merge_workplane_observations(...)
```

修改：

- `perceive_current_view()` 返回真实平面字段；
- `merge_views()` 合并真实覆盖；
- `camera_workspace_cells()` 改名或明确标记为预测视锥覆盖，避免与真实覆盖混用。

推荐重命名：

```text
camera_workspace_cells()
→ predicted_workspace_frustum_cells()
```

### 14.3 `core/workspace_nbv.py`

新增一个职责完整的深模块，公开接口保持很小：

```python
build_workspace_coverage(scan, scene_epoch=0) -> WorkspaceCoverageState
plan_next_workspace_view(...) -> WorkspaceViewDecision
```

模块内部负责 frontier、动态 camera pose、粗过滤、IK、视锥/LOS、未知空间
硬路径守卫和评分。`workflow.py` 只负责调用和执行，不再继续堆叠候选生成
细节。内部尽量复用：

- `camera_pose_ik()`；
- `_camera_frustum_mask()`；
- `VoxelOcclusionGrid`；
- `_build_voxel_occlusion_grid()`；
- 射线遮挡检查；
- `ActiveViewCandidate` 或抽取通用基类。

候选审计需要新增或明确以下字段：

```python
predicted_new_plane_cells: int
predicted_frontier_ratio: float
predicted_boundary_ratio: float
motion_cost: float
coverage_before: float
coverage_after_expected: float
target_kind: "workspace" | "target" | "hidden_target"
```

未知路径不是评分字段；命中未知低位扫掠区域的候选在评分前直接拒绝。

### 14.4 `core/active_view_planning.py`

将相机 FK/IK 改为 robot-only scratch state：只写入机器人关节和控制量，
不得从 live `data.qpos` 复制物体自由关节。工作平面 NBV 通过公开的通用
相机 IK/视锥接口复用能力。

### 14.5 `workflow.py`

改造 `perceive_easy_scene()`：

1. `single` 模式维持原行为；
2. 非 `single` 模式先执行固定 `HOME`；
3. 立即融合并建立真实平面覆盖；
4. 目标点已达到阈值时跳过全局覆盖，否则进入 `run_global_coverage_nbv()`；
5. 每轮动态生成、排序、执行一个候选；
6. 完成后进入现有 `complete_scan()` 和目标 NBV；
7. 保留旧环境候选池作为 feature-flag fallback。

新增审计字段：

```python
global_view_search = {
    "enabled": bool,
    "requested": bool,
    "completed": bool,
    "stop_reason": str,
    "selected_views": int,
    "rejected_views": int,
    "low_gain_views": int,
    "plane_coverage_ratio": float,
    "accounted_coverage_ratio": float,
    "successful_distinct_views": int,
}
```

### 14.5 `core/observed_path_safety.py`

第一版优先复用现有路径检查。随后评估：

- 动态相机候选是否需要高位 waypoint；
- 是否需要未知空间风险估计；
- 是否需要候选相机壳层静态检查；
- 是否需要单独记录“已知碰撞”和“未知风险”。

### 14.6 `docs`

实现完成后更新：

- `RGBD_ACTIVE_VIEW_FLOWCHART.html` 第二页；
- `RGBD_OCCUPANCY_ACTIVE_VIEW_ZH.md`；
- `RGBD_OCCUPANCY_ACTIVE_VIEW.md`；
- 必要时新增全局覆盖 NBV 调试字段说明。

流程图必须明确区分：

- 真实工作平面覆盖；
- 预测视锥覆盖；
- 障碍 accounted coverage；
- 动态候选生成；
- 候选排名；
- 路径安全；
- 实际扫描后的闭环更新。

## 15. 非特权审计要求

### 15.1 数据流审计

新增全局 NBV 函数不得读取：

- `model.body(...).pos` 中的动态目标/障碍位置；
- `data.xpos` 中的目标/障碍世界位置；
- 动态物体自由关节真值；
- 候选视角的仿真渲染结果；
- 真实隐藏目标中心。

### 15.2 不变性测试

构造测试：

1. 固定同一份 RGB-D 派生 `scan`；
2. 保持机器人状态和标定不变；
3. 随机改变 scratch 中隐藏目标和障碍物的仿真真值；
4. 重新运行候选生成和排序；
5. 要求候选名称、分数和排名不变。

这能证明候选规划没有从完整仿真状态中泄漏场景真值。

### 15.3 分割输入单独标注

当前 geom-id segmentation 是否符合最终评测规则，需要独立决定。全局覆盖 NBV 应尽量只依赖：

- 深度；
- 世界坐标；
- 工作平面几何；
- 普通可替代的目标/障碍掩码。

不能因为规划器本身不读真值，就忽略分割输入可能带来的评测口径问题。

## 16. 测试计划

### 16.1 单元测试

#### 工作平面提取

- 平坦无障碍场景能提取正确高度带；
- 倾斜噪声和深度离群点不会错误扩大覆盖；
- 目标和障碍点不会计入平面；
- 工作区外点不会计入；
- 一个网格点数不足时不标记为已观察；
- RANSAC 失败时返回明确原因。

#### 网格融合

- 多视角覆盖取并集；
- 覆盖率单调不下降；
- 重复扫描相同区域不会增加唯一覆盖；
- 障碍 footprint 只有在 occupancy 可靠时计入 accounted；
- 删除某视角后能够重建一致覆盖。

#### frontier

- 连续未知区域正确聚类；
- 单格噪声按阈值删除；
- 最大区域排序稳定；
- 障碍后方 frontier 能关联最近 blocker；
- 历史失败次数能降低优先级。

#### 候选生成

- 候选围绕 frontier 而不是隐藏目标真值；
- 相机 `look_at` 指向观测派生区域；
- 候选位置位于安全壳层；
- IK 失败候选被丢弃；
- 重复相机姿态被去重；
- 无 frontier 时返回明确停止原因。

#### 可见性与评分

- 进入视锥但被 occupancy 挡住的平面格不计为预计可见；
- 新区域比重复区域得分高；
- 相同覆盖下，运动距离较短候选优先；
- 高风险路径不能因覆盖收益高而通过门控；
- 评分对候选遍历顺序稳定。

### 16.2 集成测试场景

至少覆盖：

1. 空平台：
   - `HOME` 后应快速达到高覆盖；
   - 不应无意义执行大量视角。
2. 单个中央大障碍：
   - 应生成上方或侧方动态视角；
   - 障碍底部 footprint 应被 accounted。
3. 平台边缘遮挡：
   - 应生成针对边缘 frontier 的视角；
   - 不依赖固定 `env_top_left/right` 名称。
4. 多障碍环绕：
   - 应覆盖多个 frontier；
   - 不应只围绕第一个障碍。
5. 目标直接可见：
   - 启动扫描达到目标点阈值后跳过全局覆盖，正常进入目标 NBV 和抓取。
6. 目标完全隐藏：
   - 全局覆盖先建立障碍证据；
   - 随后目标搜索阴影能够生成。
7. 所有高收益候选 IK 失败：
   - 正确进入 fallback 或有界停止。
8. 路径被观测 occupancy 拒绝：
   - 不执行危险动作；
   - 尝试下一候选。
9. 执行期发生接触：
   - 立即停止并回撤；
   - 候选被标记失败。
10. 深度噪声或平面提取失败：
    - 不伪造覆盖；
    - 输出明确失败原因。

### 16.3 回归测试

必须确认：

- `single` 模式行为不变；
- GraspNet 继续只使用真实可见目标点；
- 目标补全仍只用于规划；
- 现有目标表面 NBV 排名不受全局候选字段影响；
- 清障、搬移或其它物理场景变化必须递增 `scene_epoch`，并从新 RGB-D
  扫描重建覆盖状态；旧 frontier、失败视角和 coverage 不得跨 epoch 复用；
- 失败视角抑制不会错误屏蔽不同 frontier；
- JSON 调试输出可序列化；
- 现有端到端安全审计仍能运行。

## 17. 验收标准

### 17.1 功能验收

- 非 `single` 模式只固定执行首个 `HOME`；
- 后续至少一个成功视角来自动态生成的 camera pose，而非固定环境名称；
- 每次真实扫描后重新生成候选；
- 覆盖状态来自实际 RGB-D 平面点；
- 预测覆盖与实际覆盖分别记录；
- 目标不可见时仍能进行全局探索；
- 无候选时有明确停止原因。

### 17.2 安全验收

- 动态候选全部通过 IK 和路径检查；
- 已知不安全路径在运动前拒绝；
- 执行期接触能够停止和回撤；
- 不因高覆盖收益绕过安全门控；
- 连续失败不会无限循环；
- 至少保留一个可配置固定安全 fallback。

### 17.3 非特权验收

- 候选生成和排序不读取动态物体真值；
- 候选评分不渲染假想真实场景；
- 隐藏物体真值随机化不改变固定 scan 下的候选排名；
- 所有 `look_at` 来源可追溯到工作区、真实平面覆盖或观测 occupancy；
- 调试日志能够说明每个候选使用了哪些观测字段。

### 17.4 效果验收

在固定测试场景集上对比旧版：

- accounted coverage 不低于旧版；
- 达到相同覆盖时平均扫描视角数不高于旧版；
- 重复区域的无效扫描减少；
- 隐藏目标场景的首次有效目标观测率不降低；
- 观测动作导致的非目标接触不增加；
- 不只报告成功案例，失败和低收益视角全部保留。

建议记录：

```text
初始覆盖率
最终 plane coverage
最终 accounted coverage
执行视角数
拒绝视角数
每视角预计新增覆盖
每视角真实新增覆盖
预测误差
IK 失败数
路径拒绝数
接触守卫触发数
首次发现目标的视角序号
总扫描时间
```

## 18. 分阶段实施

### Phase 0：建立基线

- 在不改行为的情况下记录当前固定视角：
  - 理论视锥覆盖；
  - 实际平面覆盖；
  - 实际新增覆盖；
  - 目标点增益；
  - 障碍表面增益。
- 保存固定场景集的旧版结果。
- 明确评测是否允许 geom-id segmentation。

完成标准：能够量化当前预设视角中哪些是真正有收益的。

### Phase 1：加入真实工作平面观测

- 实现工作平面点提取；
- 增加单视角 `plane_points` 和 `observed_plane_cells`；
- 修改 `merge_views()`；
- 保持原固定扫描行为不变；
- 添加单元测试和调试可视化。

完成标准：实际覆盖与理论视锥覆盖可同时报告，且不影响现有任务。

### Phase 2：加入 accounted coverage 和 frontier

- 从可靠障碍 occupancy 提取 footprint；
- 建立 accounted/unknown cells；
- 实现 frontier 聚类；
- 加入覆盖停止逻辑的 dry-run 计算；
- 仍不改变机器人动作。

完成标准：对固定扫描结果能稳定生成符合直觉的未知区域。

### Phase 3：动态候选生成 Shadow Mode

- 实现基于 frontier 的 camera pose specs；
- 复用 `camera_pose_ik()`；
- 实现视锥、LOS和评分；
- 只记录“如果启用会选择什么”，实际仍执行旧动作；
- 对比动态候选预计收益和旧候选实际收益。

完成标准：动态候选排名稳定、无真值依赖，并能解释选择原因。

### Phase 4：执行动态候选，保留固定 fallback

- `HOME` 后启用动态全局覆盖；
- 动态候选耗尽时才使用固定环境候选；
- 启用完整路径和接触守卫；
- 每轮真实扫描后重新规划；
- 写入全局 NBV JSON 审计。

完成标准：核心测试场景能够完成全局覆盖并进入现有目标 NBV。

### Phase 5：调参与端到端回归

- 固定场景集批量评估；
- 调整候选采样、增益门限和停止条件；
- 检查扫描时间和动作数量；
- 回归抓取、清障、重扫和安全审计；
- 保留失败样本和预测偏差。

完成标准：达到第 17 节验收指标。

### Phase 6：默认启用与文档更新

- 默认启用 `GLOBAL_COVERAGE_NBV_ENABLED`；
- 固定环境候选降级为兼容 fallback；
- 更新流程图第二页；
- 更新中英文设计文档；
- 明确非特权边界和已知限制。

## 19. 回滚策略

在完成全部验收前，保留配置：

```python
GLOBAL_COVERAGE_NBV_ENABLED = False
GLOBAL_COVERAGE_FIXED_FALLBACK_ENABLED = True
```

运行时支持三种模式：

```text
legacy_fixed
    完全使用原固定 bootstrap 和环境候选。

dynamic_with_fallback
    HOME + 动态全局 NBV；失败时回退固定候选。

dynamic_only
    HOME + 动态全局 NBV；无候选时有界停止。
```

默认切换顺序：

```text
legacy_fixed
→ dynamic_with_fallback
→ dynamic_only
```

不允许在缺少端到端安全测试时直接删除固定 fallback。

## 20. 主要风险与应对

### 风险 1：追求点数而不是覆盖

应对：只使用新增唯一网格作为主要增益。

### 风险 2：障碍底面造成永不收敛

应对：使用可靠障碍 footprint 构建 accounted coverage，并保留低增益停止。

### 风险 3：平面高度误差造成虚假覆盖

应对：标定高度带加 RANSAC 验证，记录残差。

### 风险 4：动态 IK 姿态跳变

应对：多种 seed、运动代价、相机壳层、候选去重和高位 waypoint。

### 风险 5：未知空间被误认为安全

应对：区分视线探索和机器人实体路径；实体路径对未知空间更保守。

### 风险 6：LOS 使用不完整障碍点云

应对：使用观测 occupancy 的保守补全和不确定性膨胀，执行后以真实扫描纠正。

### 风险 7：动态扫描计算开销过高

应对：限制 frontier 数、候选数；先粗过滤，再 IK 和体素射线评分。

### 风险 8：全局覆盖延误直接可抓目标

应对：第一版即实现“目标已充分可见且局部观测占用允许继续”的早停，
并回归验证简单场景扫描次数不增加。

### 风险 9：仿真真值通过 scratch 状态间接泄漏

应对：在第一阶段先完成 robot-only FK；scratch `MjData` 只写机器人关节
和控制量。再用不变性测试证明物体 qpos 改变不影响候选排名。

## 21. 第一版推荐范围

为了控制改造风险，第一版建议只实现：

1. 固定 `HOME`；
2. 标定高度带提取真实工作平面；
3. 8 mm 实测平面网格，旧 2.5 cm 网格仅用于兼容诊断；
4. accounted coverage；
5. 最大三个 frontier；
6. 高位/侧位离散 camera pose 采样；
7. robot-only camera pose IK；
8. 复用体素 LOS；
9. 最大六个动态全局视角；
10. 固定环境候选 fallback；
11. 每轮粗候选后最多 12 个候选进入 IK，并记录规划耗时；
12. JSON 审计；
13. 场景变化以 `scene_epoch` 强制覆盖状态失效；
14. 不改变后续目标 NBV 和抓取逻辑。

第一版暂不实现：

- 连续相机位姿优化；
- 学习型视角策略；
- 强化学习；
- 神经网络信息增益预测；
- 同时联合优化全局覆盖和目标表面；
- 自动修改平台网格边界；
- 依赖仿真真值的可见性预渲染。

## 22. 最终目标流程

```text
固定 HOME 安全扫描
        ↓
真实 RGB-D 工作平面提取
        ↓
融合 observed/accounted coverage
        ↓
覆盖是否充分？
  是 ───────────────────────────┐
  否                            │
   ↓                            │
构建未知区域与 frontier          │
   ↓                            │
动态生成相机位置 + look_at       │
   ↓                            │
camera pose IK                  │
   ↓                            │
视锥 + 观测 occupancy LOS        │
   ↓                            │
覆盖收益、运动代价和风险评分      │
   ↓                            │
观测路径安全检查                 │
   ↓                            │
执行最高分视角并采集真实 RGB-D    │
   └──────────── 闭环更新 ──────┘
                                ↓
目标补全与目标表面 NBV
                                ↓
抓取工作区检查、清障、抓取与审计
```

该改造完成后，第二页的含义将从“执行一组预设多视角并累积点云”变为：

> 从一个固定安全种子出发，利用真实 RGB-D 工作平面覆盖和观测障碍 occupancy，主动选择下一次最有价值且安全可达的全局扫描动作。
