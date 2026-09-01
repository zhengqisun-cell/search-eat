# Temporal Task Supervisor / 任务时序监督器

## Purpose / 目的

Move the complete scan-clear-grasp stage order into one authoritative temporal
controller without changing NBV, IK, collision, push, or grasp algorithms.

把完整“扫描-清障-抓取”阶段顺序迁入一个权威时序控制器，同时不修改 NBV、
IK、碰撞、推动或抓取算法。

## Files / 文件

- `core/task_supervisor.py`: owns `TaskEvidence -> TaskDirective`, transition
  auditing, and the single clear coordinator；拥有高层决策、转换审计和唯一清障协调器。
- `workflow.py`: computes adapter facts and executes directives；计算适配事实并执行指令。
- `tests/test_task_supervisor.py`: frozen legacy-priority, legal-trace, and
  invariant regression tests；冻结旧优先级、合法轨迹和不变量回归测试。
- `tests/test_structure_boundaries.py`: rejects dual high-level owners；拒绝双高层所有者。
- `docs/PROJECT_STRUCTURE.md`: module ownership and state model；模块职责与状态图。

## Inputs And Outputs / 输入与输出

`TaskEvidence` contains only facts already computed at three seams: after scan,
after target analysis, and after grasp assessment. `TaskEvent` commits observed
results such as scene changes, verified clear actions, and stable lift.

`TaskEvidence` 只包含三个接缝已有的事实：扫描后、目标分析后和抓取评估后。
`TaskEvent` 提交场景变化、已验证清障和稳定抬升等实际结果。

The output is stored under:

```text
result.temporal_task_supervisor
```

It contains the current state, goal, authority mode, selected directives,
invariants, legal next actions, event trace, violations, and clear transaction.
The returned directive is the only high-level command consumed by the workflow.

输出包含当前状态、目标、权威模式、所选指令、不变量、合法后继动作、事件轨迹、
违规和清障事务。工作流只消费监督器返回的这一条高层指令。

## Ownership Contract / 所有权约定

- No NBV, IK, collision, push, grasp, budget, or threshold was changed.
- `TemporalTaskSupervisor.decide()` is the sole high-level decision source.
- The contained `ClearActionCoordinator` is the sole clear lifecycle owner.
- `workflow.py` may compute evidence and execute directives, but may not rank a
  competing next stage.
- The temporary shadow comparison was removed after frozen priority tests passed.

- 未修改 NBV、IK、碰撞、推动、抓取、预算或门限。
- `TemporalTaskSupervisor.decide()` 是唯一高层决策来源。
- 监督器内部的 `ClearActionCoordinator` 是唯一清障生命周期所有者。
- `workflow.py` 可以计算证据和执行指令，但不能再排序一套竞争的下一阶段。
- 冻结优先级测试通过后，临时影子比较已删除。

## Enforcement Pass / 强制执行修复

The v3 enforcement pass closes three audit gaps without changing motion policy:

1. `_required_actions()` is now the hard transition table. Rejected events are
   audited but never applied, so illegal grasp execution and post-failure
   observation cannot change state.
2. Every search, workspace, and reactive clear branch commits
   `SELECT_CLEAR -> EXECUTE_CLEAR` before calling the physical executor.
   Hidden-target clearing first commits `SEARCH_TARGET`.
3. `EXECUTE_CLEAR` remains active during physical motion. The executor result
   is committed separately as `CLEAR_RESULT`, followed by fresh `OBSERVE` and
   matching `VERIFY_CLEAR`.

v3 强制执行阶段在不修改运动策略的前提下补齐三处审计缺口：

1. `_required_actions()` 成为硬转换表；被拒事件只记录、不应用，非法抓取和
   失败后的观察都不能修改状态。
2. 搜索清障、工作区清障和反应式清障都必须在调用物理执行器前提交
   `SELECT_CLEAR -> EXECUTE_CLEAR`；隐藏目标清障还会先提交 `SEARCH_TARGET`。
3. 物理动作期间保持 `EXECUTE_CLEAR`，执行器返回后单独提交 `CLEAR_RESULT`，
   再经过新 `OBSERVE` 和匹配的 `VERIFY_CLEAR`。

## Verification / 验证

```bash
./.venv-gpu/bin/python -m pytest -q
```

Frozen baseline before authority migration: `511 passed, 5 subtests passed`.
After authority migration: `515 passed, 9 subtests passed in 11.27 s`.
After v3 enforcement: `520 passed, 9 subtests passed in 11.33 s`.

权威迁移前冻结基线为 `511 passed, 5 subtests passed`；迁移后为
`515 passed, 9 subtests passed in 11.27 s`；v3 强制执行后为
`520 passed, 9 subtests passed in 11.33 s`。

Representative behavior-neutral workspace-survey run:

```bash
./run.sh \
  --case partial_occlusion \
  --perception rgbd \
  --active-view-planning \
  --workspace-scan-policy dynamic_only \
  --nbv-backend safe_roadmap \
  --max-active-views 3 \
  --stop-after-workspace-survey \
  --no-gui --hold-seconds 0 \
  --result-json /tmp/temporal_supervisor_workspace_survey.json
```

Observed result: success, workspace coverage `0.965`, state `done`,
`mode=authoritative`, `valid=true`, one `post_scan` decision, and no pending
clear transaction.

实测结果：任务成功，工作区覆盖率 `0.965`，状态 `done`，
`mode=authoritative`、`valid=true`，只有一个 `post_scan` 决策且没有待验证
清障事务。

Representative physical-clear run / 代表性真实清障运行：

```bash
MUJOCO_GL=egl ./run.sh \
  --case partial_occlusion \
  --active-view-planning \
  --workspace-scan-policy dynamic_only \
  --nbv-backend safe_roadmap \
  --max-active-views 6 \
  --stop-after-target-exposed \
  --no-gui --hold-seconds 0 \
  --result-json results/diagnostics/task_supervisor_v3_partial_clear_20260901.json
```

The run succeeded with one 53 mm push and no unplanned contact or motion. Its
accepted trace is `OBSERVE -> SELECT_CLEAR -> EXECUTE_CLEAR -> CLEAR_RESULT ->
OBSERVE -> VERIFY_CLEAR -> TERMINATE_SUCCESS`; the v3 audit is valid with no
violations and no pending action.

该运行以一次约 53 mm 推动成功，且无计划外接触或运动。合法轨迹为
`OBSERVE -> SELECT_CLEAR -> EXECUTE_CLEAR -> CLEAR_RESULT -> OBSERVE ->
VERIFY_CLEAR -> TERMINATE_SUCCESS`；v3 审计无违规，最终无待验证动作。

## Rollback / 回退

The pre-change files, hashes, baseline, and restore commands are stored in:

```text
backups/task_supervisor_enforcement_20260901_143117/
```

回退通过清单中的复制命令恢复本次涉及文件，不使用 `git reset`，也不触碰
工作区内其他未提交改动。
