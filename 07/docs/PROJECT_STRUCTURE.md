# Project Structure

## Public Interface

### `main.py`

Purpose: the only public Python entry point.

Input: operator CLI arguments.

Output: the exit code returned by `workflow.run(argv)`.

### `run.sh`

Purpose: the only public shell entry point.

Input: the same CLI arguments as `main.py`.

Output: a viewer or headless MuJoCo run with the correct rendering backend.

### `workflow.py`

Purpose: preserve the stable public workflow interface and compatibility hooks.
The file contains imports, thin dependency-injection wrappers, and the
``run`` alias only; it owns no perception, clearing, grasping, or episode-loop
algorithm.

用途：保留稳定的公共工作流接口和兼容钩子。文件只包含导入、薄依赖注入
包装器和 ``run`` 别名，不拥有感知、清障、抓取或回合循环算法。

Input: `workflow.run(argv: Sequence[str] | None)`.

Output: process-style exit code plus console, recording, and optional JSON
results. Internal planning does not consume MuJoCo object pose truth.

## Internal Modules

### `core/`

- `task_runtime.py`: the single high-level episode loop. It reads the public
  CLI namespace, asks the supervisor for legal stage transitions, and composes
  the focused modules below. Input: public ``argv``. Output: stable exit code,
  logs, optional recording, and result JSON. / 唯一高层回合循环；读取公共参数，
  由监督器授权阶段转换，再组合下列专用模块。输入为 ``argv``，输出保持原有
  退出码、日志、可选录像和 JSON。
- `workflow_cli.py`: build the public argument parser and temporarily apply
  parsed grasp fallback parameters. It owns no simulator state. / 构建公共命令行
  解析器并临时应用抓取回退参数，不拥有仿真状态。
- `scene_runtime.py`: resolve/generate MJCF, load and settle MuJoCo, and apply
  observation-derived runtime platform geometry. It does not choose task
  actions. / 解析或生成 MJCF、装载并稳定 MuJoCo，以及应用观测得到的平台
  几何；不选择任务动作。
- `observation_cycle.py`: own observation/revisit/refinement orchestration and
  produce one fused RGB-D belief dictionary. It does not commit clear actions
  or scene epochs. / 组织初扫、重访和几何补扫，输出一份融合 RGB-D belief；
  不提交清障动作或 scene epoch。
- `task_logic.py`: derive target readiness, authorize temporal transitions,
  and verify one pending clear transaction from frozen evidence. It never moves
  the robot. / 从冻结证据推导目标就绪状态、授权时序转换并验证一次待确认
  清障事务；不移动机器人。
- `clear_workflow.py`: select and execute one clear operation using fresh
  observed geometry and explicit dependency interfaces. Global stage and epoch
  ownership remain in the supervisor/coordinator. / 使用新鲜观测几何选择并执行
  一次清障；全局阶段和 epoch 仍由监督器/协调器独占。
- `grasp_workflow.py`: generate, filter, rank, and execute guarded grasp
  candidates through an explicit dependency record. It does not decide when a
  grasp is legal. / 通过显式依赖记录生成、过滤、排序并执行受保护抓取候选；
  不决定何时允许抓取。
- `result_audit.py`: JSON conversion, timings, final summaries, and offline
  geometry/motion audits. It is diagnostic-only and never feeds truth back to
  planning. / 负责 JSON 转换、计时、最终汇总和离线几何/运动审计；诊断结果
  不反馈给规划。
- `config.py`: shared physical, perception, planning, and execution constants.
- `rgbd_perception.py`, `clutter_perception.py`: RGB-D rendering and scan fusion.
  One append-only `ViewFusionCache` recomputes target, obstacle OBB, occupancy,
  and platform evidence only after a successful new capture; repeated NBV route
  checks receive fresh top-level dictionaries from the same cached snapshot. /
  一次观测会话使用一个追加式 `ViewFusionCache`，仅在成功采集新视角后重算
  目标、障碍 OBB、占用和平台证据；重复 NBV 路线检查从同一缓存快照取得新的
  顶层字典。
- `point_cloud_overlay.py`: event-driven XY/XZ visualization of accumulated
  target, per-geom blocker, and platform observations. It rebuilds only after
  successful scans and never feeds display data back into planning. /
  以事件驱动方式显示累计目标、逐 geom 障碍和平台点云；仅在成功扫描后
  重建，显示数据不会反馈到规划。
- `active_view_planning.py`: observation-derived next-best-view planning.
- `workspace_nbv.py`: build observed workspace coverage/frontiers, generate and
  rank online camera candidates, and plan checked routes. It is a pure planner:
  it does not execute motion or capture images. / 根据观测构建工作区覆盖与
  frontier，生成、排序在线相机候选并规划受检路线；只规划，不执行运动或采图。
  `SafeCameraRoutePlanningSession` reuses pure IK, FK, visibility, point-index,
  and route-edge audits only for the exact same scan and coverage objects. /
  `SafeCameraRoutePlanningSession` 只在扫描与覆盖对象完全相同时复用纯 IK、
  FK、可见性、点索引和路线边审计。
  `WorkspaceCoverageMemory` persists only explained workplane cells across a
  clear action; moved-object swept cells are invalidated, while point clouds,
  occupancy, and OBB geometry remain scene-local. / 覆盖记忆只跨清障动作
  保存已解释平台网格；移动障碍的局部扫掠网格会失效，点云、占用和 OBB
  始终只在当前场景版本内有效。
- `workspace_nbv_controller.py`: own the closed-loop workspace survey. Its
  single public entry point plans one view at a time, asks workflow adapters to
  move/capture, measures real RGB-D gain, backtracks verified roadmap edges,
  and returns the scan-to-clearing audit. / 工作空间扫描闭环控制器；唯一公开
  入口逐视角规划，通过工作流适配器执行运动与采图，核算真实 RGB-D 收益，
  沿已验证路线回退，并返回扫描到清障的交接审计。
  One observation-versioned belief snapshot survives no-capture backtracking;
  every successful RGB-D capture invalidates both that snapshot and its
  planning session before another decision. / 一份按观测版本管理的信念快照可
  跨无采图回溯复用；每次成功采图都会在下一决策前令快照及规划会话失效。
- `nbv_policy.py`: the sole production `safe_roadmap` phase policy plus the
  scan-to-clearing semantic gate. It consumes fused observation evidence and
  never executes robot motion. / 唯一主流程 `safe_roadmap` 阶段策略，
  同时集中管理“扫描转清障”语义门控；只读融合观测证据。
- `safe_workspace_exploration.py`: route-only SO-101 receding-horizon adapter.
  It backs a route away from the first rejected sample, creates bounded
  wrist-gaze variants, and returns checked-route inputs to `workspace_nbv`.
  It may stop before unknown workplane or observed occupancy and never executes
  motion or reads object truth. / SO-101 安全短步路线适配器；在首个允许处理的
  拒绝采样前截断路线并生成有界腕部凝视变体，可在未知台面或
  已观测障碍前安全停下。
- `observed_occupancy.py`: robust voxels, percentile bounds, and XY OBBs.
- `observed_path_safety.py`: robot path checks against observed occupancy.
- `blocker_action_policy.py`: choose push versus pick-and-place.
- `push_clearance.py`: stable compatibility seam for all pushing operations.
  Callers provide observed occupancy/target points and robot state, then receive
  a `PushPlan`, `None`, or an execution result without importing implementation
  modules directly. / 推动功能的稳定兼容入口；调用方只通过该文件传入观测占用、
  目标点云和机器人状态。
- `push_planning.py`: observation-only push geometry, workspace-exit distance,
  candidate generation, IK/path rejection, and local/reveal/edge planning.
  It returns `PushPlan | None` and never advances simulation state or reads
  object pose truth. Candidate work uses a per-direction IK cap so one difficult
  face cannot consume the complete search budget. With the explicit
  `--allow-risky-clear-fallback` switch, the same planner may run a second tier
  only after safe planning is exhausted; the default remains off. / 负责仅基于
  观测信息的推动规划，不执行仿真。候选使用逐方向 IK 上限，避免一个困难推面
  吃完全部预算；显式开启 `--allow-risky-clear-fallback` 后，普通安全规划耗尽
  才允许进入第二层风险回退，默认仍关闭。
- `push_execution.py`: shared push telemetry, contact classification, and
  force/effort feedback helpers. It does not expose duplicate execution entry
  points and does not own
  path interpolation or task-level phase sequencing. / 保存推动遥测、接触分类、
  力/努力量反馈辅助函数，不再重复导出执行入口，也不承担路径插值
  或任务级阶段编排。
- `push_path_controller.py`: execute one validated joint path with tracking,
  TCP-speed, contact, force, and effort guards. It returns one phase-local path
  result and never selects blockers or later phases. Endpoint catch-up advances
  all arm joints with one scalar segment progress, preventing command oscillation
  without bending the checked path. / 执行单条已验证关节路径，负责跟踪、
  末端速度、接触、推力和努力量守卫，但不选择障碍或后续阶段。终点追赶让
  所有关节共享同一线段进度，既消除命令振荡，也不掰弯已检查路线。
  A tracking timeout reports the exact phase, waypoint, worst actuator,
  command/measurement vectors, gate, consecutive wait, and segment progress;
  these fields are diagnostic-only. / 跟踪超时会记录准确阶段、路点、
  最差执行器、指令/实测向量、门限、连续等待及线段进度；这些字段
  仅用于诊断。
  Recovery hysteresis still pauses progress, while only samples above the hard
  tracking gate consume the consecutive timeout streak. / 恢复滞回区仍会
  暂停路径进度，但只有高于硬跟踪门限的采样才消耗连续超时计数。
  Each simulation step also applies configurable gravity-dominated bias
  feed-forward to the five arm joints and restores the previous
  `qfrc_applied` immediately afterwards. This removes the position-servo
  steady error needed merely to hold the arm, without changing the planned
  joint path or leaving force in later phases. / 每个仿真步还会向前五个
  机械臂关节施加可配置的重力主导偏置力前馈，并在步进后立即恢复
  原 `qfrc_applied`。它消除了位置伺服器仅为托住机械臂而必需的稳态
  误差，不改动规划关节路径，也不向后续阶段泄漏外力。
  NBV、推动接近和接触前运动共用 `ARM_PATH_TRACKING_MAX`、
  `ARM_PATH_TRACKING_WAIT_STEPS` 和 `ARM_PATH_TRACKING_RELAX_ERROR`；
  确认接触后的跟踪权限仍使用独立门限。 / NBV, push
  approach, and pre-contact motion share one free-space tracking contract;
  confirmed contact retains its separate tracking authority.
- `push_plan_executor.py`: sequence recovery, approach, precontact, push,
  unload, and retreat for one `PushPlan`; assemble the legacy result dictionary
  without duplicating path-control logic. The final phase explicitly owns
  `status` and `stop_reason`; fully allowed and shallow-tolerated robot contact
  sets are made disjoint before path execution. / 编排单个推动计划的恢复、接近、
  预接触、推动、卸载和回撤，并组装兼容结果字典。最终阶段明确拥有
  `status` 与 `stop_reason`；完整许可和浅接触容差集合会在执行前变为互斥。
  风险回退动作结束后使用独立的特权审计，只接受目标和所有障碍未倾倒、完整
  足迹仍在已观测工作平面内的结果；绕竖直轴旋转不构成失败。
  进入当前障碍的受控接触阶段后，任意机器人碰撞体均可在 2 mm 内作为辅助
  接触成员，但该许可不扩展到目标、其它障碍或平台；辅助成员只有在当前障碍
  已确认运动后才能协助确认接触，卸力则等待全部机器人接触消失。
- `blocker_relocation.py`, `blocker_relocation_execution.py`: placement planning
  and guarded blocker relocation.
- `graspnet_session.py`, `graspnet_from_mujoco.py`: cached GraspNet sessions,
  dependency loading, target-body pose conversion, and candidate-generation
  bridge. The former one-caller `dependencies.py`, `grasp_io.py`, and
  `project_paths.py` modules were merged here. / 负责 GraspNet 会话缓存、
  依赖加载、目标位姿转换和候选生成桥接；原先只有一个调用方的
  三个浅模块已合并到这个现有接口。
- `grasp_execution.py`, `evaluate_grasp_shapes.py`: candidate ranking, IK,
  observation-only open-path/bilateral-closure preflight, physical execution,
  live overlays, and success checks. / 负责候选排序、IK、仅基于观测的抓取前
  检查、物理执行、实时标注与成功判定。
- `offscreen_recorder.py`: copy MuJoCo state snapshots during control, then
  render them with independent `MjData` after the episode. Recording therefore
  cannot change perception, planning, contact, or grasp decisions. / 控制阶段只
  复制 MuJoCo 状态快照，回合结束后使用独立 `MjData` 回放编码，录像不会
  改变感知、规划、接触或抓取决策。
- `geometry_cloud.py`: internal point-cloud geometry helpers. Historical
  shape-benchmark generation lives under
  `recycle/`, outside the active runtime.
- `model/`: SO-101 assets and base MJCF.

No file in `core/` is a public program entry point.

## Core Maintainability Scan / Core 可维护性检查

Checked on 2026-07-23 after the push-module and hotspot refactors. Function
length is only a warning signal; recommendations also consider interface width
and mixed responsibilities. / 函数长度只作为预警，还同时检查接口宽度和职责混杂。

| Status | Module | Current evidence | Implemented boundary |
| --- | --- | --- | --- |
| Improved, monitor | `push_planning.py` | `plan_local_clear_push()` remains a long exhaustive search, but its former 21-position tuples and numeric ranking indexes are gone. | `_LocalClearCandidate` names every IK, clearance, workspace, and waypoint field and owns full/incremental ranking semantics. The public `push_clearance.py` facade is unchanged. |
| Improved | `evaluate_grasp_shapes.py` | `_attempt_candidate_live()` is 273 lines, down from 469, and now contains the physical close/lift sequence rather than selection and audit setup. | `_select_live_grasp_option()` owns jaw/IK/preflight selection; `_GraspExecutionAudit` owns episode contact and motion evidence. |
| Improved | `blocker_relocation_execution.py` | `execute_relocation_plan()` is now a short phase orchestrator rather than a 277-line executor. | `_prepare_relocation_runtime()`, `_execute_pickup_and_lift()`, and `_execute_transit_place_release()` have explicit phase contracts; `_relocation_failure()` standardizes failure records. |
| Follow-up 2 | `active_view_planning.py` | Two ranking paths are 226 and 171 lines. The overall module remains observation-NBV cohesive. | Share an internal candidate-evidence record; no file split required yet. |
| Improved, monitor | `workspace_nbv.py` | `plan_next_workspace_view()` remains the cohesive candidate planner; episode-level loops no longer live in `workflow.py`. | `workspace_nbv_controller.py` now owns execution, measured gain, roadmap backtracking, and survey handoff behind one public function. |
| Monitor | `clutter_perception.py` | `merge_views()` is 164 lines but owns one coherent fusion operation. | Keep as-is; prefer small merge-stage helpers if metadata grows. |

## Function Documentation / 函数说明

Every synchronous and asynchronous function under `core/*.py` carries a
structured bilingual contract. Each contract records:

- qualified function name and purpose / 函数限定名与用途；
- exact parameter names / 精确参数名；
- declared return type or explicit return-path form / 返回类型或返回路径形式；
- direct calls and decision/iteration count / 直接调用及判断、循环数量；
- detectable mutation or I/O side effects / 可检测的状态修改或 I/O 副作用。

Existing hand-written explanations remain before the generated contract.
`tools/document_core_functions.py` audits coverage by default, adds missing
contracts with `--write`, and refreshes generated facts with
`--write --refresh`. `tests/test_structure_boundaries.py` enforces this
requirement for future functions. / 原有人工说明会保留在契约之前；工具默认只
审计，`--write` 补写遗漏，`--write --refresh` 刷新自动提取的事实，结构测试
会阻止新函数漏写双语契约。

Current push interface / 当前推动接口：

```text
push_clearance.py
    -> push_planning.py
    -> push_plan_executor.py -> push_path_controller.py
                             -> push_execution.py
    -> push_execution.py (shared telemetry and feedback helpers)
```

The compatibility seam exports ten recommended names. Historical private
helpers remain resolvable for old diagnostics and tests but are not part of
`__all__`. / 兼容入口只推荐十个正式名称；历史内部函数仍可被旧工具和测试
解析，但不属于正式接口。

Grasp preflight contract / 抓取预检契约：

- The measured scan pose is not connected to pregrasp by an assumed straight
  joint interpolation. The shared bounded joint planner first accepts a safe
  direct edge, otherwise searches a collision-checked local detour; only after
  local exhaustion may it use the two checked segments through `HOME`.
  实测扫描姿态不再默认用一条关节直线连到预抓取姿态。共享的
  有界关节规划器先接受安全直达边，否则搜索整机无碰的局部绕行；
  只有局部搜索耗尽后，才允许使用两段都已检查的 `HOME` 回退路线。
- Every approach edge checks the observed target cloud, all observed obstacle
  occupancies, the complete robot collision model, both fingertip pad proxies,
  and known platform geometry. Candidates with failed IK do not consume route
  search work.
  每条接近边都检查目标点云、障碍观测占用、整机碰撞体、两个夹垫代理
  和已知平台几何；IK 本身不合格的候选不消耗绕行搜索预算。
- `pregrasp -> grasp` remains one strict direct descend. The planner may not
  detour around an unsafe descend because that would change grasp contact
  semantics. Runtime execution follows the exact accepted route waypoints and
  retains the existing contact guard.
  `pregrasp -> grasp` 仍是一条严格直降路线；不得通过绕行躲开不安全下降，
  因为这会改变抓取接触语义。执行阶段逐点复用已通过检查的路线，并保留原接触守卫。

- Input / 输入：融合目标点云、当前机器人关节状态、候选预抓取与抓取 IK、
  夹爪碰撞几何；
- Output / 输出：张开路径安全性、首个阻挡几何、预计双侧夹垫接触、闭合
  夹口、宽度误差和目标沿夹爪轴的预计就位位移；
- Failure / 失败：`target_cloud_in_preclose_path` 或
  `no_predicted_bilateral_closure`，候选不会进入真实闭合；
- Information boundary / 信息边界：不读取目标 body/qpos/contact 真值，
  真实接触守卫仍作为感知误差下的最后安全联锁。

#### `clear_action_coordinator.py`

This deep module is the only owner of state that survives across clear-action
cycles. `task_runtime.py` supplies current RGB-D observations and executor
results, then interprets one returned directive; it must not mutate the
lifecycle state.

该深模块是跨清障周期状态的唯一所有者。`task_runtime.py` 只提交当前 RGB-D
观测和执行器结果，再解释唯一返回指令；回合循环不得直接修改生命周期状态。

Public interface / 对外接口：

```python
coordinator.plan_search(observation) -> ClearDirective
coordinator.record_execution(intent, pre_scan, clear_result) -> ClearDirective
coordinator.accept_verification(observation) -> ClearDirective
coordinator.to_json() -> dict[str, object]
```

Inputs / 输入：当前观测中的障碍名称和阴影顺序、现有执行器遥测、动作前
RGB-D 状态、动作后新 RGB-D 验证。过期 OBB 不会进入探索记忆。

Outputs / 输出：`SELECT`、`EXECUTE` 后的 `VERIFY`、`REFINE_BLOCKER`、
`REFRESH_ALTERNATES`、`CONTINUE` 或 `FAIL` 指令，以及 JSON 安全审计状态。

Owned state / 独占状态：`scene_epoch`、持久工作区覆盖、唯一
`PendingClearAction`、单调 `action_id`、清障预算、空推恢复、边排除、冷却、
几何补扫请求和逐障碍已验证完成次数。

Lifecycle / 生命周期：

```text
OBSERVE -> SELECT_CLEAR -> EXECUTE_CLEAR --physical action--> CLEAR_RESULT
        -> VERIFY_CLEAR -> OBSERVE / GRASP / DONE / FAILED
```

`EXECUTE_CLEAR` is a pre-action authorization and remains the stable state while
the push or relocation executor runs. `CLEAR_RESULT` is submitted only after
the executor returns; it creates the pending verification transaction. The
search-clear path additionally commits `SEARCH_TARGET` before `SELECT_CLEAR`.

`EXECUTE_CLEAR` 是动作前授权，并在推动或搬移执行期间保持为稳定状态；
执行器返回后才提交 `CLEAR_RESULT`，由它建立待验证事务。隐藏目标清障还会在
`SELECT_CLEAR` 前显式提交 `SEARCH_TARGET`。

An effective action increments the epoch and invalidates affected coverage once.
A zero-motion action does neither and consumes only the bounded recovery budget.
Completion memory changes only after matching `action_id` and epoch are verified
from fresh RGB-D. Duplicate, stale, or out-of-order verification fails explicitly.
For an explicitly enabled risky push, a changed target observation is accepted
only when the same action carries a passed upright/on-platform postcondition;
the fresh RGB-D geometry then replaces the stale target model.

有效动作只递增一次场景版本并只失效一次相关覆盖。零位移动作两者都不做，
只消耗有界恢复预算。只有新 RGB-D 以匹配的 `action_id` 和 epoch 验证成功后，
探索完成次数才会更新；重复、过期或乱序验证会明确失败。
显式风险推动后，只有同一动作的“未倾倒、未出台面”后验通过，才接受目标
观测变化，并以新 RGB-D 几何替换旧目标模型。

#### `task_supervisor.py`

This deep module owns the complete observe-search-clear-verify-grasp-lift
sequence through three public methods:

```python
supervisor.decide(evidence: TaskEvidence) -> TaskDirective
supervisor.advance(event) -> TemporalDirective
supervisor.snapshot() -> dict[str, object]
```

Inputs / 输入：工作流在三个固定决策接缝提交 `TaskEvidence`，并在动作后提交
`TaskEvent`。证据只包含已经算出的布尔事实、计数和失败原因；模块不接收点云、
IK、MuJoCo `model/data` 或具体动作规划器。

Outputs / 输出：`decide()` 返回唯一的下一阶段指令；`advance()` 提交可观察
转换并检查不变量；`snapshot()` 输出决策、状态、违规和内部清障事务记录。
完整结果写入 `result.temporal_task_supervisor`。

`advance()` treats `_required_actions()` as the hard transition table. An
illegal event is retained in the audit trace but does not call `_apply()` and
therefore cannot mutate task state. Workflow side effects use
`require_task_transition()`; a rejected transition stops before the associated
physical executor and is reported as `temporal_transition_rejected`. `FAILED`
is absorbing and permits only explicit failure termination.

`advance()` 将 `_required_actions()` 作为硬转换表。非法事件会保留在审计轨迹中，
但不会调用 `_apply()`，因此不能修改任务状态。工作流所有副作用通过
`require_task_transition()` 提交；拒绝发生时会在物理执行器之前停止，并报告
`temporal_transition_rejected`。`FAILED` 是吸收态，只允许显式失败终止。

The supervisor is **authoritative**. `task_runtime.py` composes adapter facts
and executes the returned directive, but it keeps no competing high-level stage
order. `workflow.py` is only the public compatibility facade. Frozen priority
tests replaced the temporary shadow comparison; there is no legacy/new dual
runtime path.

监督器现在是**权威高层控制器**。`task_runtime.py` 只组合适配事实并执行返回
指令，不再保留另一套高层阶段顺序；`workflow.py` 只是公共兼容外观。
迁移期影子比较已固化为优先级回归测试，正式运行中不存在 legacy/new 双路径。

```text
scene change -> next observation
clear action -> observed blocker -> fresh observation -> matching verification
grasp action -> target visible and workspace ready
full-task success -> stable lift
```

State model / 状态模型：

```text
OBSERVE_WORKSPACE -> SEARCH_TARGET -> REFINE_GEOMETRY
                  -> SELECT_CLEAR -> EXECUTE_CLEAR -> CLEAR_RESULT -> VERIFY_CLEAR
                  -> ASSESS_GRASP -> EXECUTE_GRASP -> VERIFY_LIFT
                  -> DONE / FAILED
```

Ownership remains non-overlapping: `TemporalTaskSupervisor` owns stage order
and contains the only `ClearActionCoordinator`; that coordinator owns only the
clear transaction, epoch, budget, and fresh-verification commit.
`task_runtime.py` holds the local execution adapter state.

职责保持互斥：`TemporalTaskSupervisor` 独占阶段顺序，并包含唯一的
`ClearActionCoordinator`；后者只管理清障事务、epoch、预算和新观测提交。
`task_runtime.py` 只保存本次回合所需的执行适配状态，不是第二个高层所有者。

### `scenes/`

`generate.py` defines all Easy/Median/generalization cases and writes canonical
or seeded MJCF. Generated XML goes to `scenes/model/` by default and is not
required in a clean checkout.

Interface:

```python
build_case_xml(case, output_directory, instance=optional_instance) -> Path
```

### `tools/`

- `trace_push.py`: CSV/JSON/video telemetry for one planned push.
- `document_core_functions.py`: audit or add per-function structured bilingual
  contracts without changing executable statements.
- `evaluate_end_to_end.py`: resumable multi-case acceptance evaluator.
- `run-acceptance.sh`: evaluator wrapper.
- `compile-thinkgrasp-extensions.sh`: CUDA extension build helper.
- `setup-gpu-system-deps.sh`: Ubuntu/NVIDIA environment helper.

Tools are operator utilities, not runtime imports of `main.py`.

### `tests/`

All tests share one discovery command and cover scene generation, occupancy,
push contact geometry, relocation, grasp stability, result parsing, and the
single-entry structure rule.

## Generated Data

- `results/`: recordings, traces, generated randomized scenes, and acceptance
  reports; created on demand and ignored.
- `scenes/model/*.xml`: generated scene files; reproducible from `scenes.generate`.
- `__pycache__/`: generated Python bytecode; ignored.

## Runtime Information Boundary

Allowed planning inputs:

- RGB-D and segmentation;
- observed point clouds, voxels, OBBs, and uncertainty;
- camera pose and view history;
- robot state, kinematics, collision geometry, and platform bounds.

MuJoCo body/qpos truth may appear in offline diagnostics and execution safety
attribution, but it is not accepted by the view, clear-action, placement, or
grasp-selection interfaces.

## Rollback

`recycle/core_bilingual_docs_20260723-162014/` contains a compressed snapshot
of the complete pre-documentation `core/` tree, its SHA256, and bilingual
verification/restore commands.

`recycle/core_hotspots_123_20260723-160703/` contains the exact pre-refactor
versions of the three hotspot modules, `grasp_execution.py`, and this document,
plus `SHA256SUMS` and copy-based restore commands in its `README.md`.

`recycle/20260721-single-entry-structure/before-active.tar.gz` contains the
complete activity tree from before this structure change. The adjacent
`restore.sh` verifies its SHA256, saves the new layout, and restores the old
layout.
