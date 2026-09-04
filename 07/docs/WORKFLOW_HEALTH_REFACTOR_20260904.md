# Workflow Health Refactor Report / 工作流健康重构报告

Date / 日期：2026-09-04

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
| Active Python lines / 活跃 Python 行 | 57,750 | 58,611 | +861 net / 净增 861 |
| Function definitions / 函数定义 | 833 | 841 | +8 interface functions / +8 个接口函数 |
| `workflow.py` lines / 行数 | 10,805 | 365 | -10,440 (-96.62%) |
| `workflow.py` top-level functions / 顶层函数 | 90 | 8 | -82 local definitions |

Line-based source comparison reports 11,631 inserted and 10,770 deleted lines.
Most of those lines are relocation, not new or removed behaviour. The eight new
modules contain 11,294 lines in total, including bilingual contracts and explicit
dependency records. The active production tree therefore grows by only 861
lines while the root workflow shrinks by 10,440 lines.

逐行源码比较显示新增 11,629 行、删除 10,767 行，其中大部分是代码迁移，
不能当成功能新增或删除。8 个新模块共 11,297 行，其中包含双语契约和显式
依赖记录。因此生产代码总量只净增 861 行，而根 `workflow.py` 减少 10,440 行。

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

Final / 最终：`562 passed, 9 subtests passed`。The three added tests protect
the facade boundary, canonical helper ownership, and extracted context-manager
contract. An AST documentation audit also confirmed bilingual docstrings on all
128 functions in the eight new modules. / 新增 3 项测试分别保护公共外观边界、
标准辅助函数所有权和迁移后的上下文管理器契约；AST 文档审计确认 8 个新模块
中的 128 个函数均有双语 docstring。

## 7. Scenario Regression / 多场景回归

All runs use the same current production code and fixed runtime seed. Recording
was disabled so rendering could not affect the controller. Generated JSON files
are local evidence and are not committed.

所有运行使用同一份当前生产代码和固定运行时种子。测试不录像，避免渲染影响
控制；生成的 JSON 只作为本地证据，不提交到 Git。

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
git diff --check
```

## 9. Remaining Work / 后续问题

1. Diagnose why some three-obstacle scans repeatedly request blocker geometry
   refinement after already reaching high workplane coverage. / 调查部分三障碍
   场景在工作平台覆盖较高后仍反复要求障碍几何补扫的原因。
2. Align the survey gate's boundary-completion evidence with the clear planner
   without weakening the pre-action supervisor authorization. / 对齐平台边界
   完成证据与清障规划入口，但不削弱动作前监督器授权。
3. Reduce NBV and constrained-route planning time as a separate measured change.
   / 将 NBV 与受约束路线规划耗时作为独立、可测量的后续优化。
