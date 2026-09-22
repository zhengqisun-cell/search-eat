# 方法与代码重复审计及精简建议

## 1. 文档目的

本文档分析当前 `07` 方法与生产代码中的重复实现，并给出不改变任务语义和安全边界的精简建议。

本次工作只进行静态审计和提出建议，不修改任何运行时代码、参数、控制逻辑或实验结果。

2026-09-04 的第一阶段实施结果、代码量统计、回退方式和多场景回归见
[`WORKFLOW_HEALTH_REFACTOR_20260904.md`](WORKFLOW_HEALTH_REFACTOR_20260904.md)。

## 2. 审计范围

本次统计覆盖 `07` 中的生产 Python 代码，包括：

- `workflow.py`；
- `core/`；
- `scenes/` 和其他运行时模块。

以下内容不计入重复函数统计：

- `tests/`；
- `tools/`；
- `__pycache__/`；
- `.cache/`；
- 生成的诊断结果和可视化文件。

审计对象共包含：

| 项目 | 数量 |
|---|---:|
| 生产 Python 文件 | 35 |
| 函数定义总数 | 817 |
| 顶层函数和类方法 | 722 |
| 嵌套函数 | 95 |

## 3. 重复判定方法

“重复函数”不能只根据函数名判断。本次采用三层口径：

1. **确定重复**：移除文档字符串并统一局部变量名称后，函数语法树相同。
2. **高度相似**：函数至少 12 行，控制结构和代码标记相似度达到 80% 以上。
3. **职责重复**：实现并不逐行相同，但重复承担同一种数据转换、安全检查或状态推导。

静态检测得到：

| 口径 | 结果 |
|---|---:|
| 确定重复函数组 | 4 组 |
| 高相似函数中的额外函数位 | 27 个 |
| 排除合理相似和嵌套检测重叠后 | 约 23 个重复实现 |

因此应采用以下结论：

- 确定下限：4 个重复函数实现；
- 可重构规模：约 23 个重复函数实现；
- 静态检测上限：28 个，但其中包含语义不同的合理相似函数。

这里的“23 个”不是指存在 23 项多余功能，而是同一底层行为被多处实现。重构时，一部分函数可以删除，另一部分应保留名称清晰的薄包装器。

## 4. 可以确定的重复函数

### 4.1 XY 包围盒间距

- `core/clutter_perception.py::xy_aabb_gap`
- `core/push_planning.py::_xy_aabb_gap`

二者计算相同的二维包围盒间距。建议保留一个几何工具函数，由感知和推动规划共同调用。

### 4.2 仅设置机器人状态

- `core/active_view_planning.py::set_robot_only_state`
- `core/observed_path_safety.py::_set_robot_only_state`

二者都负责在不推进完整场景的情况下写入机器人关节状态。建议统一到机器人状态工具模块。

### 4.3 接触穿透量计算

- `workflow.py::contact_penetration`
- `core/evaluate_grasp_shapes.py::_GraspExecutionAudit._contact_penetration`

二者从 MuJoCo 接触距离计算穿透量。建议把实现放入接触审计模块，工作流只读取审计结果。

### 4.4 点云融合嵌套函数

- `workflow.py::perceive_easy_scene.fused_points`
- `core/grasp_execution.py::active_perceive_target.fused_points`

二者都从多次观测中整理和拼接有效点。建议由统一的 scene belief 更新器完成。

## 5. 高度相似且适合共享实现的函数

### 5.1 碰撞几何与接触规则

这一类约包含 10 个额外实现，主要包括：

- `_moving_root_graze_geom_ids`；
- `_postcontact_root_contact_geom_ids`；
- `_postcontact_pad_proxy_geom_ids`；
- `_push_forbidden_contact_geom_ids`；
- `postcontact_root_contact_allowed`；
- `postcontact_pad_proxy_contact_ignored`；
- `_fixed_root_pad_needs_planning_clearance`；
- 多处临时禁用碰撞几何的上下文管理；
- 点与几何体接触判断和最小有符号间距计算；
- 平台拒绝、目标拒绝和推动拒绝的重复记录逻辑。

这些函数不应简单合并成一个无法理解的大函数。建议建立统一的 `ContactPolicy` 或 `CollisionContext`，由调用者显式提供：

- 当前动作阶段；
- 允许接触的对象；
- 禁止接触的对象；
- 是否允许夹垫、夹爪根部或其他连杆接触；
- 所需安全间距；
- 拒绝原因标签。

这样可以统一底层枚举、过滤和间距计算，同时保留推动、抓取和观测阶段不同的物理语义。

### 5.2 感知、点云与显示

这一类约包含 6 个额外实现：

- `render_wrist_rgbd_segmentation` 与 `render_wrist_rgbd`；
- `camera_workspace_cells` 与 `camera_workplane_cells`；
- 两处 `fused_points`；
- `live_scene_overlay` 与 `live_observe_overlay`；
- `sync_viewer` 与 `_sync_viewer`；
- 环境预测网格与目标搜索网格的重复生成逻辑。

建议将其整理为三层：

1. `RGBDFrame`：一次相机采集的颜色、深度、分割和相机参数；
2. `BeliefUpdater`：把一帧或多帧观测融合进场景 belief；
3. `ObservationRenderer`：只负责可视化，不参与任务决策。

感知结果只能计算一次，然后由 NBV、推动和抓取共同读取。显示功能不得重新推导业务状态。

### 5.3 运动候选和路径安全

这一类约包含 5 个额外实现：

- `ik_seed_candidates` 与 `push_ik_seed_candidates`；
- `fixed_root_roll_seed_candidates` 与 `fixed_pad_roll_seed_candidates`；
- `_pickup_descend_guard` 与 `_placement_descend_guard`；
- `check_known_free_joint_path` 与 `check_observed_joint_path`；
- 多个相似的相机、推动和抓取接近路线检查入口。

建议建立统一的 `MotionCandidate` 和 `ValidationReport`：

- 各动作模块只生成目标位姿、关节候选及允许接触规则；
- 通用运动层执行逆运动学、关节限位、路径插值和碰撞检查；
- 验证结果使用统一字段返回；
- 有意接触段仍由推动或抓取专用控制器执行。

统一运动验证不等于取消动作差异。相机转移、推动接近和抓取下降可以共用自由空间验证器，但接触阶段必须保持独立。

### 5.4 参数解析

- `workflow.py::parse_gap_candidates`
- `workflow.py::parse_z_bias_candidates`

二者可以使用一个通用的浮点候选列表解析器，并分别保留语义明确的参数名称和错误消息。

## 6. 不应作为赘余删除的相似函数

以下函数虽然结构相近，但物理意义或输出不同：

### 6.1 膨胀与腐蚀

- `_dilate_pixel_mask`
- `_erode_pixel_mask`

二者属于相反的形态学操作。可以共享邻域遍历工具，但不能把两个行为合并为同一个不透明函数。

### 6.2 占用中心与半尺寸

- `ObservedOccupancy.center`
- `ObservedOccupancy.half`

二者从边界计算不同的几何量，应继续保留独立属性。

### 6.3 完整排名与增量排名

- `_LocalClearCandidate.full_rank`
- `_LocalClearCandidate.incremental_rank`

二者对应不同的排序场景。可以共享排序键构造器，但不应删除其语义入口。

### 6.4 分组成员与成员名称

- `AdjacentPushGroup.members`
- `AdjacentPushGroup.names`

一个返回对象，一个返回名称。两者用途不同，不属于真正重复。

## 7. 更严重的流程级赘余

函数复制并不是主要问题。当前更大的复杂度来自重复维护任务状态。

### 7.1 工作流同时承担过多职责

`workflow.py::run` 约 2197 行，并维护约 142 个被赋值的局部名称。它同时承担：

- 场景状态；
- 动作预算；
- 目标证据；
- NBV 重试；
- 清障协调；
- 抓取重试；
- 重扫要求；
- 日志和最终审计。

这使得任务状态分散在大量布尔值、集合和字典字段中。

### 7.2 三层控制权重叠

当前以下三处都在决定流程如何继续：

- `workflow.py::run`；
- `core/task_supervisor.py::TemporalTaskSupervisor`；
- `core/clear_action_coordinator.py::ClearActionCoordinator`。

三者都部分维护 scene epoch、预算、重扫、失败恢复和 pending action。增加一种恢复策略时，往往需要同时修改多个模块。

### 7.3 多套重扫路径

初始扫描、工作平面补扫、目标搜索补扫、推动后重扫、清障失败重扫和抓取失败重扫，本质上都是：

1. 选择一个观测动作；
2. 移动到安全视角；
3. 获取 RGB-D；
4. 更新 belief；
5. 重新评估任务状态。

现在这些步骤分散在多条分支中，导致同一状态反复推导。

## 8. 建议的精简结构

建议最终将方法组织为一个统一闭环：

```text
观测并更新 BeliefState
        ↓
生成一次 TaskAssessment
        ↓
选择 ActionIntent
Observe / Clear / Grasp / Stop
        ↓
生成对应的 ActionCandidate
        ↓
统一执行可达性与安全验证
        ↓
执行一个动作
        ↓
根据 ExecutionResult 使受影响的 belief 失效
        └──────────→ 返回观测
```

建议使用五个核心数据对象：

### 8.1 `BeliefState`

保存当前观测能够证明的场景状态，包括目标点云、障碍占用、工作平面覆盖和观测代次。

### 8.2 `TaskAssessment`

一次性计算并冻结本轮使用的：

- 目标是否足够可见；
- 目标工作区是否被阻挡；
- 是否存在可用抓取候选；
- 是否仍存在有信息价值的视角；
- 当前可以执行哪些动作。

同一轮中的所有模块都读取这份结果，避免重复推导。

### 8.3 `ActionCandidate`

使用统一接口描述 NBV、推动、搬移和抓取候选，但保留动作类型和允许接触规则。

### 8.4 `ValidationReport`

统一返回：

- 逆运动学是否成功；
- 是否满足关节限位；
- 是否穿过未知空间；
- 是否与固定结构、已观测障碍或自身碰撞；
- 最小安全间距；
- 明确的拒绝原因。

### 8.5 `ExecutionResult`

统一描述：

- 动作是否开始；
- 是否改变场景；
- 是否安全完成；
- 是否必须重扫；
- 新的 scene epoch；
- 成功或失败原因。

## 9. 必须保留的安全冗余

精简的目标不是减少安全检查。以下行为即使看起来重复，也必须保留：

- 每次物理清障后的新鲜 RGB-D 验证；
- 高层策略只使用已观测信息；
- 执行前的整臂、自碰撞和固定工作单元检查；
- 未知工作平面不能自动视为自由空间；
- 推动和抓取接触段的独立低速守卫；
- 执行状态与 scene epoch 的一致性校验；
- 动作预算和明确的保守失败出口；
- 最终抓取或清理成功的独立结果审计。

应删除的是重复实现和重复状态推导，而不是不同时间点上的必要安全确认。

## 10. 推荐重构顺序

### 第一阶段：合并4个确定副本

风险最低，行为应保持完全一致。每次合并后运行原有测试并比较输出。

### 第二阶段：统一纯工具函数

依次整理：

- viewer 同步；
- RGB-D 渲染；
- 参数列表解析；
- IK seed 生成；
- 几何间距和接触查询。

这一阶段不改变高层状态机。

### 第三阶段：统一运动验证接口

让 NBV、推动接近和抓取接近共同调用一个自由空间验证入口，同时保留各自的允许接触策略。

### 第四阶段：统一观测与 belief 更新

把各种重扫归并为“观测动作 + belief 更新”，消除多处点云融合和状态写回。

### 第五阶段：收回唯一流程控制权

让任务监督器成为高层状态的唯一拥有者。`workflow.run` 只负责调度，不再自行维护另一套隐式状态机；清障协调器只管理清障事务，不决定整个任务的下一阶段。

## 11. 对论文 Method 的建议

论文中的方法部分也可以对应压缩为：

1. Observation-derived scene belief；
2. Unified task assessment and action selection；
3. Action-specific candidate generation；
4. Shared admissibility and safety validation；
5. Execution feedback and termination。

“Reobservation and Replanning”不必作为重复描述完整流程的独立方法模块，可以并入统一反馈闭环。Temporal Logic 部分只有在它确实是论文贡献且实验中得到验证时才需要展开；否则可压缩为任务监督器的约束说明。

## 12. 最终结论

当前代码中可以确认存在 4 个直接重复函数，静态检测和人工复核表明约有 23 个重复实现值得重构。但项目的主要赘余并不只是这些函数，而是感知、路径安全、重扫和任务状态在多个模块中被重复维护。

建议先合并确定副本和纯工具函数，再统一运动验证与观测更新，最后精简任务状态机。整个过程必须保持观测信息边界、执行后重扫、精确碰撞验证和接触安全守卫不变。
