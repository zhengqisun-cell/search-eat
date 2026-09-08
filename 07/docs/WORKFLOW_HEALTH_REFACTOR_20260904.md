# Workflow Health Refactor Report / 工作流健康重构报告

Date / 日期：2026-09-04 (updated / 更新：2026-09-08)

## 1. Goal / 目标

Split the oversized root workflow into focused modules without changing the
public CLI, JSON fields, diagnostic tokens, control parameters, or task decision
order. Remove confirmed duplicate implementations while retaining the existing
test and monkeypatch compatibility surface.

在不改变公共 CLI、JSON 字段、诊断代码、控制参数和任务决策顺序的前提下，
把过大的根工作流拆成按职责组织的模块，并删除已经确认的重复实现，同时保留
现有测试和替换钩子的兼容接口。

## 2. Rollback / 回退

The complete pre-refactor working tree snapshot is stored at
`backups/workflow_health_20260904_141954/`. It includes SHA256 checksums,
the dirty-tree baseline, the original test result, and per-file restore commands
in `MANIFEST.md`. The backup is intentionally excluded from Git.

完整的改动前工作树快照位于
`backups/workflow_health_20260904_141954/`。其中 `MANIFEST.md` 保存 SHA256、
原工作树状态、测试基线和逐文件恢复命令。该备份有意不提交到 Git。

## 3. Resulting Structure / 重构后结构

```text
main.py
  -> workflow.py                 stable public facade / 稳定公共外观
      -> core/task_runtime.py    one episode loop / 唯一回合循环
          -> workflow_cli.py     CLI and parsed parameters / 参数接口
          -> scene_runtime.py    scene and runtime geometry / 场景运行时
          -> observation_cycle.py RGB-D belief update / 观测与 belief 更新
              -> clutter_perception.py append-only fusion cache / 追加式融合缓存
          -> task_logic.py       evidence and authorization / 证据与授权
          -> clear_workflow.py   one clear operation / 单次清障
          -> grasp_workflow.py   grasp selection and attempt / 抓取流程
          -> result_audit.py     timing and offline audit / 计时与离线审计
```

| Module / 模块 | Input / 输入 | Output / 输出 | Does not own / 不负责 |
|---|---|---|---|
| `workflow.py` | Public imports and compatibility calls / 公共导入与兼容调用 | Stable wrappers and `run` alias / 稳定包装器和 `run` 别名 | Any task algorithm / 任何任务算法 |
| `task_runtime.py` | `argv`, module interfaces / 参数和模块接口 | One complete episode result / 完整回合结果 | Perception, clear, or grasp algorithms / 具体算法 |
| `observation_cycle.py` | Robot state and observation requests / 机器人状态与观测请求 | Fused RGB-D belief / 融合 RGB-D belief | Physical clear commits / 物理清障提交 |
| `clutter_perception.py` | Successful RGB-D view outputs / 成功采集的 RGB-D 视角 | Cached fused cloud, OBBs, occupancy, and platform / 缓存的融合点云、OBB、占用和平台 | View planning or safety decisions / 视角规划或安全决策 |
| `task_logic.py` | Frozen evidence and pending transaction / 冻结证据与待验证事务 | Readiness and directives / 就绪状态与指令 | Motion or image capture / 运动或采图 |
| `clear_workflow.py` | Fresh blocker/target geometry / 新鲜障碍和目标几何 | One clear result / 单次清障结果 | Global stage and epoch ownership / 全局阶段与 epoch |
| `grasp_workflow.py` | Target cloud and grasp candidates / 目标点云和抓取候选 | Ranked attempt or rejection / 候选执行或拒绝 | Grasp authorization / 抓取授权 |
| `result_audit.py` | Completed runtime records / 已完成的运行记录 | Timings, JSON, offline audit / 计时、JSON、离线审计 | Online decisions / 在线决策 |

`TemporalTaskSupervisor` remains the only high-level stage owner.
`ClearActionCoordinator` remains the only owner of clear transactions, epochs,
budgets, and fresh-verification commits.

`TemporalTaskSupervisor` 仍是唯一高层阶段所有者；
`ClearActionCoordinator` 仍是清障事务、epoch、预算和新观测验证提交的唯一
所有者。

## 4. Code Metrics / 代码量统计

The comparison uses the frozen snapshot above and counts `workflow.py` plus
top-level `core/*.py` files. Generated files, tests, results, backups, and
recycle material are excluded.

统计以冻结快照为基线，只计算 `workflow.py` 与顶层 `core/*.py`。生成文件、
测试、结果、备份和回收内容均不计入。

| Metric / 指标 | Before / 修改前 | After / 修改后 | Change / 变化 |
|---|---:|---:|---:|
| Active Python files / 活跃 Python 文件 | 33 | 41 | +8 focused modules / +8 个专用模块 |
| Active Python lines / 活跃 Python 行 | 57,750 | 58,914 | +1,164 net / 净增 1,164 |
| Function definitions / 函数定义 | 833 | 848 | +15 interface/cache functions / +15 个接口与缓存函数 |
| `workflow.py` lines / 行数 | 10,805 | 367 | -10,438 (-96.60%) |
| `workflow.py` top-level functions / 顶层函数 | 90 | 8 | -82 local definitions |

The eight focused workflow modules now contain 11,298 lines. Most of that code
was relocated from the former root workflow rather than newly invented. Across
the active production tree, the net change is +1,164 lines while `workflow.py`
itself loses 10,438 lines. Excluding this report, the 2026-09-08 cache follow-up
changes five tracked files by +141/-7 lines: production code grows by 85 lines,
and tests and structure documentation account for the remaining net 49 lines.
The later observation-session optimization changes two production modules by
+261/-53 lines and two test modules by +95/-2 lines before documentation. A
final diagnostic-key correction adds +18/-8 production lines and +11/-2 test
lines without changing control behavior.

8 个专用工作流模块目前共 11,298 行，其中绝大多数来自旧根工作流的迁移，
并非新造逻辑。整个活跃生产代码净增 1,164 行，而 `workflow.py` 本身减少
10,438 行。除本报告外，2026-09-08 的缓存后续改动涉及 5 个受跟踪文件，共
新增 141 行、删除 7 行；生产代码净增 85 行，其余净增 49 行来自测试和结构
文档。之后的观测会话优化在补写文档前涉及 2 个生产模块（+261/-53）和
2 个测试模块（+95/-2）。最后的诊断键修正增加生产代码 +18/-8 行、测试
代码 +11/-2 行，不改变控制行为。

The 10,438-line reduction in `workflow.py` is a structural relocation, not a
claim that 10,438 lines of task behavior were deleted. Confirmed permanent
removal is reported separately below: seven duplicate function bodies across
four behavior families. / `workflow.py` 减少 10,438 行主要表示结构迁移，并非
删除了 10,438 行任务行为。可确认的永久删除单独统计如下：4 组功能中的
7 个重复函数体。

## 5. Duplicate Removal / 重复实现清理

Four confirmed duplicate families were consolidated. This removes seven
duplicate function bodies while retaining one canonical implementation for each
behaviour.

本次合并 4 组确定重复，共删除 7 个重复函数体，每种行为只保留一个标准实现。

| Behaviour / 行为 | Canonical owner / 标准实现 | Removed duplicate bodies / 删除副本数 |
|---|---|---:|
| XY AABB gap / 二维包围盒间距 | `clutter_perception.xy_aabb_gap` | 1 |
| Robot-only state update / 仅设置机器人状态 | `robot_observation.set_robot_only_state` | 2 |
| Contact penetration / 接触穿透量 | `observed_path_safety.contact_penetration` | 2 |
| Latest fused point cloud / 最新融合点云 | `point_cloud_overlay.LatestPointCloudProvider` | 2 |

An AST duplicate scan finds no remaining non-trivial exact duplicate function
bodies across `workflow.py` and `core/*.py`.

AST 重复扫描在 `workflow.py` 与 `core/*.py` 中未发现剩余的非平凡完全重复
函数体。

## 6. Behaviour Preservation / 行为保持证据

The original `workflow.run()` body and the extracted
`task_runtime.run_episode()` body are AST-identical after normalizing only the
function name. This proves the high-level statement order and branches were
moved rather than rewritten. Structural tests additionally prevent algorithms
from returning to the public facade and verify the extracted context-manager
contract.

只统一函数名后，原 `workflow.run()` 与迁移后的
`task_runtime.run_episode()` 函数体 AST 完全一致。这证明高层语句顺序和分支
只是被迁移，并未重写。结构测试还会阻止算法重新堆回公共外观，并检查迁移后
上下文管理器的接口契约。

Baseline / 基线：`559 passed, 9 subtests passed`。

Initial refactor / 首轮重构：`562 passed, 9 subtests passed`。The three added
tests protect the facade boundary, canonical helper ownership, and extracted
context-manager contract. An AST documentation audit also confirmed bilingual
docstrings on all 128 functions in the eight new modules. / 新增 3 项测试分别保护
公共外观边界、标准辅助函数所有权和迁移后的上下文管理器契约；AST 文档审计
确认 8 个新模块中的 128 个函数均有双语 docstring。

Current / 当前：`565 passed, 9 subtests passed`。Three added tests lock the
fusion-cache invalidation, controller reuse, and observation-session lifetime;
two existing tests additionally assert cache wiring and audit fields. /
新增 3 项测试锁定融合缓存失效、控制器复用和观测会话生命周期；另增强
2 项既有测试以检查缓存接线和审计字段。

## 7. Initial Scenario Regression / 首轮多场景回归

These runs were recorded with the 2026-09-04 refactor state and a fixed runtime
seed. Recording was disabled so rendering could not affect the controller.
Generated JSON files are local evidence and are not committed.

这些结果来自 2026-09-04 的首轮重构状态，并使用固定运行时种子。测试不录像，
避免渲染影响控制；生成的 JSON 只作为本地证据，不提交到 Git。

| Scene / 场景 | Outcome / 结果 | Time / 耗时 | Actions / 动作 | Safety evidence / 安全证据 |
|---|---|---:|---|---|
| `single_cube` | `stable_lift` (目标稳定抬起) | 131.05 s | 0 push, 1 grasp | no non-target contact or motion / 无非目标接触或移动 |
| `partial_occlusion` | `grasp_ready` (目标已暴露且工作区清空) | 242.51 s | 1 push | 7,638 target points, 76.8% surface / 目标点 7,638，表面 76.8% |
| `dual_full_occlusion` | `grasp_ready` (目标已暴露且工作区清空) | 199.11 s | 1 group push | 3,082 target points, 89.2% surface / 目标点 3,082，表面 89.2% |
| `distributed_triple_clutter00_occlusion` | `blocker_geometry_refinement_required` (障碍几何仍要求补扫) | 163.45 s | 0 physical actions | conservative stop, no contact or motion / 保守停止且无接触或移动 |
| `distributed_triple_second_largest_occlusion` | `physical_action_before_survey_gate` (环境普查门控尚未授权物理动作) | 243.19 s | 0 physical actions | supervisor rejected before execution / 监督器在执行前拒绝 |

The single-object, partial-occlusion, and dual-full-occlusion capabilities are
preserved. The two triple-obstacle failures expose existing conservative survey
handoff and repeated geometry-refinement bottlenecks. They did not crash, cause
unplanned object motion, or bypass the supervisor. This structure-only health
action deliberately does not retune NBV, IK, collision, push, or grasp policy to
hide those failures.

单物体、部分遮挡和双障碍全遮挡能力得到保留。两个三障碍失败暴露的是既有的
保守普查交接和重复几何补扫瓶颈；运行没有崩溃、没有计划外物体移动，也没有
绕过监督器。本次只整理结构，因此没有通过调整 NBV、IK、碰撞、推动或抓取
策略来掩盖这些失败。

## 8. Verification Commands / 验证命令

```bash
cd /home/zhengqi-sun/桌面/search-eat/07

# Full automated suite / 完整自动测试
PYTHONDONTWRITEBYTECODE=1 .venv-gpu/bin/python -m pytest -q

# Public interface smoke test / 公共接口冒烟测试
./run.sh --help

# Syntax and repository checks / 语法与仓库检查
.venv-gpu/bin/python -m compileall -q workflow.py core tests
git diff --check -- core docs/PROJECT_STRUCTURE.md \
  docs/WORKFLOW_HEALTH_REFACTOR_20260904.md tests/test_workspace_nbv_controller.py
```

The unrelated user-owned `docs/paper/experimental_setup.tex` working-tree edit
is excluded from the scoped check and from this commit. / 用户自行修改且与本轮
无关的 `docs/paper/experimental_setup.tex` 不参与该范围检查，也不会进入本次提交。

## 9. Remaining Work / 后续问题

1. Diagnose why some three-obstacle scans repeatedly request blocker geometry
   refinement after already reaching high workplane coverage. / 调查部分三障碍
   场景在工作平台覆盖较高后仍反复要求障碍几何补扫的原因。
2. Align the survey gate's boundary-completion evidence with the clear planner
   without weakening the pre-action supervisor authorization. / 对齐平台边界
   完成证据与清障规划入口，但不削弱动作前监督器授权。
3. Continue reducing the first complete route audit after each new RGB-D view.
   No-capture backtracking reuse is now measured and retained, but a new belief
   still needs one expensive safety audit. / 继续压缩每次新 RGB-D 观测后的首次
   完整路线审计；无采图回溯复用已验证并保留，但新信念仍需一次昂贵安全审计。

## 10. Observation Fusion Cache Follow-up / 观测融合缓存后续优化

### 10.1 Change and ownership / 改动与所有权

`ViewFusionCache` now belongs to one observation cycle. A successful camera
capture appends one immutable view and invalidates the cache. Repeated belief
reads reuse the fused target cloud, obstacle OBBs, occupancy, and observed
platform until another view is appended. Each caller receives a fresh top-level
dictionary, so phase-local metadata cannot modify the cached result.

`ViewFusionCache` 现在由单次观测周期独占。每次相机成功采图后只追加一个不可变
视角并令缓存失效；在下一视角追加前，重复读取信念会复用已经融合的目标点云、
障碍 OBB、占用和已观测平台。每个调用方都会得到新的顶层字典，因此阶段局部
元数据不会污染缓存结果。

The cache does not store or bypass NBV ranking, IK, route collision checks,
control execution, safety gates, or stopping decisions. It only removes repeated
calls to the same deterministic point-cloud fusion operation.

缓存不保存、也不绕过 NBV 排序、IK、路线碰撞检查、控制执行、安全门控或停止
决策；它只消除对同一批点云反复执行完全相同融合运算的浪费。

Rollback snapshot / 回退快照：
`backups/observation_fusion_cache_20260908_075836/`。The directory contains the
original files, SHA256 checksums, baseline results, and restore instructions and
is intentionally excluded from Git. / 目录中包含原文件、SHA256、基线结果和
恢复说明，并有意排除在 Git 提交之外。

### 10.2 Strict A/B evidence / 严格 A/B 证据

The old commit and current tree were run with the same scene, command,
`PYTHONHASHSEED=0`, runtime `--seed 0`, EGL headless execution, `dynamic_only`,
`safe_roadmap`, and 12 active-view attempts. Recording and GraspNet were
disabled. / 旧提交与当前代码使用相同场景、命令、`PYTHONHASHSEED=0`、运行时
`--seed 0`、EGL 无头模式、`dynamic_only`、`safe_roadmap` 和 12 次主动视角
预算；录像与 GraspNet 均关闭。

| Run / 测试 | Old / 旧版 | New / 新版 | Behaviour check / 行为核对 |
|---|---:|---:|---|
| Dual survey total / 双障碍普查总耗时 | 79.96 s | 79.46 s | same 6 views and 96.1% accounted coverage / 同为 6 个视角和 96.1% 已解释覆盖率 |
| Partial full task total / 部分遮挡完整任务 | 165.34 s | 160.91 s | same views, +Y root push, 62 mm motion, and `grasp_ready` (已满足抓取条件) |
| Partial perception / 部分遮挡感知阶段 | 137.05 s | 132.74 s | same final belief, 3.1% faster / 最终信念相同，提速 3.1% |
| Dual full task / 双障碍全遮挡任务 | 129.26 s | 129.13 s | same `blocker_geometry_refinement_required` (障碍几何补扫后仍不足) and no push / 同一保守结果且均未推动 |

The partial task's selected view sequence and push signature are identical down
to blocker, edge, contact mode, direction, status, and measured displacement.
The dual-full failure is therefore a frozen policy limitation, not a cache
regression. / 部分遮挡任务的视角序列以及障碍、边、接触模式、方向、状态和实测
位移均完全一致。双障碍全遮挡失败因此是冻结策略本身的限制，并非缓存回归。

### 10.3 Current multi-scene regression / 当前多场景回归

| Scene / 场景 | Result / 结果 | Time / 耗时 | Safety / 安全结果 |
|---|---|---:|---|
| `single_cube` | `grasp_ready` (已满足抓取条件) | 29.87 s | 0 physical actions, no contact or object motion / 0 次物理动作，无接触或物体移动 |
| `partial_occlusion` | `grasp_ready` (已满足抓取条件) | 160.91 s | 1 verified push, no unplanned motion / 1 次已验证推动，无计划外移动 |
| `dual_full_occlusion` | `blocker_geometry_refinement_required` (障碍几何补扫后仍不足) | 129.13 s | conservative stop before contact / 接触前保守停止 |
| `distributed_triple_clutter00_occlusion` | `dynamic_coverage_unreachable` (安全动态视角耗尽但平台边界或未归属区域仍未闭合) | 263.17 s | 0 physical actions, no contact or object motion / 0 次物理动作，无接触或物体移动 |

The triple scene reached 82.7% accounted coverage but did not close the observed
platform boundary. Some backtracking rounds audited about 1,900-2,200 candidate
routes, with individual planning calls taking up to 32.18 s. This remains the
largest measured runtime hotspot; the fusion cache intentionally leaves those
safety checks intact. / 三障碍场景达到 82.7% 已解释覆盖率，但观测平台边界尚未
闭合。部分回溯轮次审计约 1,900-2,200 条候选路线，单次规划调用最高耗时
32.18 s。这仍是当前最大的实测耗时热点；融合缓存有意保留了这些安全检查。

## 11. Observation-Session Planning Reuse / 观测会话规划复用

### 11.1 Boundary and rollback / 边界与回退

`workspace_nbv_controller.py` now owns one exact fused scan, coverage state,
and `SafeCameraRoutePlanningSession` for each append-only RGB-D revision. If a
roadmap branch is rejected and the robot backtracks without taking an image,
the next decision reuses pure IK, FK, camera visibility, point-index, and route
edge audit results. A successful capture changes the revision and discards all
mutable planning caches before the next decision.

`workspace_nbv_controller.py` 现在为每个追加式 RGB-D 版本独占一份精确融合
扫描、覆盖状态和 `SafeCameraRoutePlanningSession`。路线分支被拒绝且机器人
只回退、不采图时，下一决策会复用纯 IK、FK、相机可见性、点索引和路线边审计；
任何成功采图都会改变版本，并在下一次决策前丢弃全部可变规划缓存。

Candidate generation, ranking, route-result ranking, current robot start pose,
collision margins, pad checks, safety gates, and execution remain unchanged.
The result JSON reports cumulative cache counters, but those counters never feed
back into control. / 候选生成与排序、路线结果排序、当前机械臂起点、碰撞边界、
夹垫检查、安全门控和执行均未改变。结果 JSON 只输出累计缓存计数，这些计数
绝不反馈给控制。

Rollback snapshot / 回退快照：
`backups/nbv_observation_session_cache_20260908_085805/`。It contains the
original files, SHA256 checksums, and restore instructions and is excluded from
Git. / 其中保存原文件、SHA256 和恢复说明，并排除在 Git 提交之外。

### 11.2 Strict triple-scene A/B / 三障碍严格对照

The same `distributed_triple_clutter00_occlusion` command, scene, runtime seed,
12-view budget, and headless backend were used before and after this change.
All 12 successful view names, all 15 decision outcomes, final coverage, stop
reason, and safety results are identical.

严格对照使用相同三障碍场景、命令、运行时种子、12 视角预算和无头后端。
12 个成功视角名称、15 次决策结果、最终覆盖、停止原因和安全结果逐项一致。

| Metric / 指标 | Before / 修改前 | After / 修改后 | Change / 变化 |
|---|---:|---:|---:|
| Episode total / 回合总耗时 | 263.17 s | 230.83 s | -32.34 s (-12.3%) |
| Summed planner time / 规划累计耗时 | 238.80 s | 206.55 s | -32.25 s (-13.5%) |
| Accounted coverage / 已解释覆盖率 | 82.70% | 82.70% | identical / 相同 |
| Successful views / 成功视角 | 12 | 12 | identical names and order / 名称与顺序相同 |
| Decision attempts / 决策次数 | 15 | 15 | identical outcomes / 结果相同 |
| Final result / 最终结果 | `dynamic_coverage_unreachable` (动态安全视角耗尽但仍有未解释区域) | same / 相同 | no policy change / 无策略变化 |

Both runs performed zero physical actions and recorded no contact or object
motion. / 两次运行均未执行物理动作，且没有接触或物体移动。

### 11.3 Cross-scene regression / 跨场景回归

| Scene / 场景 | Current result / 当前结果 | Time / 耗时 | Preserved evidence / 能力保持证据 |
|---|---|---:|---|
| `single_cube` | `grasp_ready` (已满足抓取条件) | 29.76 s | same 12-view sequence; no contact or motion / 12 视角序列相同，无接触或移动 |
| `partial_occlusion` | `grasp_ready` (已满足抓取条件) | 160.97 s | one 62 mm root push, about 1 mm lateral drift, verified rescan / 一次 62 mm 爪根推动，约 1 mm 横漂并完成重扫 |
| `dual_full_occlusion` | `blocker_geometry_refinement_required` (障碍几何补扫后仍不足) | 128.21 s | same six survey views and conservative stop before contact / 同一 6 视角并在接触前保守停止 |
| `distributed_triple_clutter00_occlusion` | `dynamic_coverage_unreachable` (动态安全视角耗尽但仍有未解释区域) | 230.83 s | strict A/B identity; no contact or motion / 严格对照一致，无接触或移动 |

The optimization preserves both successful behavior and conservative failures.
It removes repeated work only when no new sensor evidence exists; it does not
claim to solve the remaining dual/triple-scene planning limits. / 本优化同时
保持成功行为和保守失败，只在没有新增传感器证据时删除重复计算；它不宣称
已经解决双/三障碍场景剩余的规划限制。
