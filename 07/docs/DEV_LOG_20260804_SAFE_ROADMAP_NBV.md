# Safe Roadmap Wrist NBV / 安全路线图腕部 NBV

## Purpose / 目的

This document records the prototype phase of `safe_roadmap`. It was promoted
to the sole production backend by
`DEV_LOG_20260804_NBV_REPLACEMENT.md`; historical adapters are now archived.

本文档记录 `safe_roadmap` 的原型阶段。它已在
`DEV_LOG_20260804_NBV_REPLACEMENT.md` 中升级为唯一主流程后端，历史
适配器已回收归档。

## Inputs / 输入

- Fused wrist RGB-D target, blocker, and platform point clouds.
- Observed occupancy, known-free workplane cells, and live frontiers.
- Current robot joints and checked-in robot kinematics.
- No case name or MuJoCo object pose truth enters route selection.

## Outputs / 输出

- A full safe camera route, a fully rechecked safe prefix, or no action.
- Route mode, cost, rejected samples, blocking robot geom/object, and warnings.
- Actual RGB-D gain after every executed local step.

## Program Flow / 程序流程

1. Rank the normal online frontier or target-shadow camera candidates.
2. Check complete routes using every robot collision geom, including both pads.
3. If observed occupancy blocks a far route, back off before first collision.
4. Recheck the prefix against occupancy and known-free workplane evidence.
5. If distant views remain unavailable, sample a bounded deterministic local
   joint-space neighbourhood around the current safe qpose.
6. Require real predicted frontier visibility and line of sight; execute one
   short step, capture RGB-D, and replan.

## Verification / 验证

- 37 focused policy/workspace tests pass with `unittest`.
- Partial occlusion, randomized seed 4100: 92.6% accounted coverage, target
  evidence increased from 61 to 218 points, no contact or object motion.
- Full occlusion, randomized seed 4200: the original scan-only run reached
  76.4% with three safe online views. The production replacement now records
  this as `blocker_shadow_understood` when explicit shadow evidence is present.
- A 48-candidate experiment regressed to 69.1% because greedy gain selected a
  locally high-gain dead end; it was not retained.

## Remaining Work / 剩余问题

The score does not yet estimate whether a selected node has safe outgoing
neighbours. The minimal recovery below now backtracks from a dead end, so an
expandability score is no longer required for correctness and can be evaluated
later as a performance optimization.

当前评分尚未估计候选节点是否仍有安全的后续出口。下一轮应加入可扩展性或
最小回退机制现在会从死路返回，因此可扩展性评分不再是正确性的
前提，可在以后作为性能优化单独评估。

## Minimal Branch Recovery / 最小分支回退

- Runs without an explicit policy seed now use the scene seed, or zero for a
  canonical scene. The safe-roadmap PRM keeps its request-derived local RNG.
- `WorkspaceRoadmapMemory` records only successfully observed robot qposes.
- When the current node has no safe successor, the workflow returns one edge
  to its parent under the current occupancy and contact guards, then replans.
- Before handing control to target exploration or clearing, it returns to the
  roadmap root edge-by-edge. Failed return checks stop safely and do not mutate
  the memory.

- 没有显式策略种子时，运行使用场景种子；标准场景使用零。
  safe-roadmap PRM 仍使用由当前请求派生的独立随机源。
- `WorkspaceRoadmapMemory` 只记录成功采集过 RGB-D 的机器人关节姿态。
- 当前节点没有安全后继时，系统在当前占用与接触守卫下回退
  一条边，再从父节点选择次优分支。
- 转入目标探索或清障前，系统沿已验证边逐层返回根节点。回退
  检查失败时安全停止，不会篡改路线图状态。

Seed 4200 regression: coverage increased from the previous dead-end result of
61.4% to 92.3% with five online views. Five guarded backtracks returned the
roadmap to depth one. The later clear stage reached its pre-existing push IK
gate instead of failing HOME recovery.

Seed 4200 回归：覆盖率从死路结果 `61.4%` 提高到 `92.3%`，共执行五个
在线视角。五次受守卫回退将路线图恢复到深度一。后续清障现在
到达既有的推动 IK 门限，不再失败于 HOME 恢复。

## Measured Scan Trajectory Execution / 实测扫描轨迹执行

The collision checker validates a joint-space polyline, but the legacy scan
executor advanced `data.ctrl` every 2 ms without waiting for `data.qpos`.
Different servo lag across joints could therefore bend the physical route
inside a checked corner. `core/scan_motion.py` now provides the sole NBV motion
interface:

- synchronize stale control to measured qpos before every segment;
- generate 1/3/5 mrad interpolation targets for short, medium, and long
  segments, while keeping every issued command inside the unchanged 0.8 mrad
  measured-joint lead envelope;
- count healthy lead-limited progress separately from abnormal waiting;
- withhold or relax the next command while arm tracking error exceeds 1 mrad,
  and consume the bounded wait budget only for that condition or no measured
  progress;
- wait for the measured endpoint before accepting a camera view;
- on contact or timeout, reverse measured joint history instead of creating a
  direct recovery shortcut;
- report tracking peak, wait count, command/measured sample counts, and recovery
  outcome for every scan move.

碰撞检查器验证的是关节空间折线，但旧扫描执行器每 2 ms 就更新
`data.ctrl`，没有等待 `data.qpos`。各关节滞后量不同时，真实路径会从
已检查拐角内侧“抄近路”。`core/scan_motion.py` 现在是 NBV 唯一扫描运动
接口：每段先同步旧指令与实测 qpos，按行程用 1/3/5 毫弧度生成内部目标，
但每次真实指令仍被限制在实测关节前方 0.8 毫弧度以内。正常追赶只记遥测，
不消耗异常等待预算；只有误差超过 1 毫弧度或实测无进展才计为等待。
实测终点到达后才采集；接触或真实超时后倒放实测历史。

Runtime failures suppress both the generated `__safe_prefix_NN` name and its
base planner family. Failed qposes are also remembered so two frontier names
cannot retry the same physical endpoint. A route that stops before image
capture does not consume low-gain patience.

运行失败会同时禁用 `__safe_prefix_NN` 执行名和基础规划家族，并记住失败
qpose，防止不同 frontier 名称重试同一物理终点。采集前安全中止不再
消耗 low-gain 耐心。

### 2026-08-14 Adaptive Scan Steps / 自适应扫描步长

The former total-wait counter charged every lead-limited servo step even when
measured joints were continuously approaching the target. On seed 5006 this
misclassified 22 healthy first-waypoint traversals as
`path_tracking_total_wait_budget`. The executor now uses distance-dependent
`1/3/5 mrad` interpolation targets and separates `lead_limited_steps` from
`tracking_wait_steps`. Only a tracking-gate exceedance or no measured progress
consumes the latter. The issued-command lead, collision-checked route, runtime
contact guard, and measured-history retrace are unchanged.

原累计等待计数会把所有受超前包络限制的伺服步骤都算作异常，即使实测关节
一直在接近目标。seed 5006 因此有 22 条健康路线在第一个路点被误判为
`path_tracking_total_wait_budget`。执行器现在按行程使用 `1/3/5 mrad`
内部目标，并把 `lead_limited_steps` 与 `tracking_wait_steps` 分开；只有超过
跟踪门限或实测无进展才消耗后者。真实指令超前包络、已检查路线、运行时
接触守卫和实测历史回撤均未改变。

Verification: `384 passed, 3 subtests passed`. The frozen seed 5006 run reached
`88.9%` pre-action coverage, exposed 1015 target points with `83.3%` observed
surface, cleared the workspace in one push, and ended `grasp_ready` with no
unplanned contacts or motion-envelope violations. Its result is
`results/diagnostics/seed5006_nbv_adaptive_motion_20260814.json`. Rollback files
and checksums are under `backups/scan_motion_adaptive_20260814_164718/`.

验证结果：`384 passed, 3 subtests passed`。冻结 seed 5006 在物理动作前达到
`88.9%` 覆盖，获得 1015 个目标点和 `83.3%` 观测表面，一次推动后工作区
清空并返回 `grasp_ready`，没有计划外接触或运动包络违规。结果与回退位置
见上述路径。

### Verification Evidence / 验证证据

- Full suite: `293/293` tests passed.
- Random full occlusion seed 4302: the first fixed-pad penetration decreased
  from `0.074 mm` to `0.002 mm`; measured-history retrace succeeded; the exact
  failed qpose was not retried. Coverage improved from `5.5%` and zero views to
  `64.4%` and two safe online views.
- Seed 4306: after two guarded prefix contacts, three different local views were
  captured; coverage improved from `5.6%` to `72.5%`.
- Seed 4305 remains a planner regression: strict tracking produced `63.9%`
  instead of the legacy `92.4%`. The legacy run selected later candidates from
  a servo-lagged physical state, so reproducing it by permitting route cutting
  would violate the trajectory contract. Safe outgoing-view availability is
  the next independent NBV issue.
- Deterministic `partial_occlusion` end-to-end regression reached `84.2%`
  accounted workspace coverage before physical action, fused `3274` target
  points before clearing, recovered safely from one zero-motion push abort, and
  then moved the blocker `63 mm` for a planned `65 mm`. The final audit reported
  `7201` target points, `97.7%` observed surface, a clear `60 mm` workspace, and
  `success=True, reason=grasp_ready` in
  `results/diagnostics/partial_occlusion_measured_tracking_regression.json`.
  同一回归的中文摘要：物理动作前工作区覆盖率为 `84.2%`，清障前
  融合 `3274` 个目标点；一次零位移安全中止后成功恢复，随后将障碍
  实际推动 `63 mm / 65 mm`。最终获得 `7201` 个目标点、`97.7%`
  表面观测率，并清空 `60 mm` 目标工作区。

### Rollback / 回退

Restore only this change with
`backups/nbv_measured_tracking_20260804-201500/MANIFEST.md`.

## Rollback / 回退

Restore the snapshot and commands in:
`backups/safe_roadmap_nbv_20260804-180234/`.

To restore only the minimal branch-recovery change, use:
`backups/nbv_simple_backtracking_20260804-184759/`.

## 2026-08-21 Start-Margin Escape And Tangent Fallback / 起点余量逃离与切向备用

- Root cause: seeds 5002/5005 rejected every dynamic route at sample zero.
  `fixed_finger_col` had `5.554 mm` positive clearance against a conservative
  `6 mm` planning margin; there was no penetration.
- The workspace-NBV route checker now accepts only a monotonic, same-pair
  departure from at most `1 mm` start-margin debt. The endpoint must satisfy
  the full margin. All other robot parts, blockers, penetrations, and later
  route samples retain the original hard checks.
- Frontier-tangent look targets are a fallback after ordinary Cartesian and
  joint candidates. Duplicate qposes are removed before route checking.
- Host evidence: seed 5002 reached `95.5%` accounted coverage; seed 5005
  reached `96.2%`. Both closed the RGB-D-derived platform boundary and observed
  all three clutter objects. No physical action was enabled in these scan-only
  runs.

- 根因：seed 5002/5005 的所有动态路线都在第一采样点被拒绝。
  `fixed_finger_col` 对障碍仍有 `5.554 mm` 正净空，只是略小于
  `6 mm` 保守规划余量，并没有穿入。
- 新规则只允许同一接触对从最多 `1 mm` 起点余量债务中单调离开，
  终点必须恢复完整余量；穿入、其他部件/障碍和后续路段均不放宽。
- frontier 切向注视点只在普通候选不可用时启用；贵的路线检查前先对
  重复关节姿态去重。
- 本机证据：seed 5002/5005 分别达到 `95.5%`/`96.2%` 已解释覆盖，
  闭合平台边界并观测到三个障碍；专项扫描未启用任何物理动作。
