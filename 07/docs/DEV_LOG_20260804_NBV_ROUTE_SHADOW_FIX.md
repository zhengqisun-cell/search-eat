# NBV Route And Shadow Priority Fix / NBV 路网与阴影优先级修复

## Purpose / 目的

This change repairs two runtime contracts without adding case-name branches:
safe online workspace exploration must not stop while useful routes remain,
and target-shadow views must obey blocker `hypothesis_cells` as a hard tier.

本轮不增加场景名特判，只修复两个运行契约：在线工作区探索不得在
仍有有用安全路线时提前停止；目标阴影视角必须严格遵守障碍
`hypothesis_cells` 硬分层。

## Inputs And Information Boundary / 输入与信息边界

- RGB-D, segmentation, camera extrinsics, measured robot joints, kinematics,
  platform bounds, observed occupancy, and view history are online inputs.
- MuJoCo object pose/qpos truth is not used by NBV, shadow attribution, tier
  ranking, or route planning.
- Both fingertip pad collision proxies and every physical robot link remain in
  route planning and runtime scan guards.
- No fixed `env_*` observation pose is available under `dynamic_only`.

- 在线输入只包括 RGB-D、分割、相机外参、实测关节、运动学、平台边界、
  观测占用和历史视角。
- NBV、阴影归属、硬分层和路线规划不读取 MuJoCo 物体位姿/qpos 真值。
- 两个爪尖 pad 碰撞代理和全部机械臂连杆仍参与规划与执行守卫。
- `dynamic_only` 不允许使用固定 `env_*` 观察姿态。

## Implementation / 实现

### Safe roadmap / 安全路网

- `plan_next_workspace_view()` evaluates Cartesian, frontier-joint, and local
  roadmap families in each call. Cartesian IK receives at most 55% of the
  bounded planning time.
- Local expansion uses deterministic 0.04/0.07/0.10-rad scales. It retains the
  proven 0.10-rad diagonal family and adds a wrist-camera-Jacobian look-at step
  that couples pan, shoulder, elbow, wrist, and roll toward the live frontier.
- Fragmented target hypotheses fall back to the remaining live unknown grid,
  not a fixed pose.
- `WorkspaceRoadmapMemory` records verified graph nodes, parents, active path,
  attempted candidate signatures, and bounded backtracking.
- Each successful graph edge stores the exact executed qpose sequence. A
  backtrack replays that sequence in reverse under the runtime scan guard, so
  the arm cannot replace a safe routed edge with a new straight interpolation.
- A route or safe prefix must pass whole-arm/pad occupancy, known-free-space,
  framing, and positive unknown-cell gain checks. `safe_roadmap` cannot fall
  through to legacy guarded descent into unknown space.
- The local-roadmap repeat gate scales below its own step size so 0.04/0.07-rad
  intermediate nodes are not discarded by the normal 0.10-rad completed-view
  deduplication threshold.

### Semantic handoff / 语义交接

`evaluate_workspace_survey()` returns `blocker_shadow_understood` only when:

1. accounted coverage is at least 75%;
2. at least three distinct views succeeded;
3. at least one named blocker has positive `hypothesis_cells`;
4. no target-sized unknown region remains unattributed; and
5. safe NBV branches are exhausted.

The result is a clearing-only handoff and never claims full 80% coverage.

### Hard shadow tiers / 阴影硬分层

- `rank_active_view_candidates(..., shadow_priorities=...)` annotates every
  hidden-target candidate with blocker name, cell count, priority rank, and
  within-blocker score.
- `workflow.py` tries every candidate route in the highest tier through the
  shared `plan_safe_camera_route()` interface before considering the next tier.
- A union view belongs to the highest tier it predicts observing.
- Failure suppression is keyed by `(blocker, face)`. Zero measured shadow
  reduction removes only the current candidate.
- Logs retain tier order, route rejection evidence, selected tier, and measured
  before/after shadow cells.
- If every face in a higher tier has already produced zero observed reduction,
  `shadow_tier_audit` records those `(blocker, face)` suppressions before a
  lower tier can be selected.

## Outputs / 输出

- `environment_survey` records route families, route modes, candidate
  rejections, graph memory, coverage, unattributed region count, and semantic
  gate evidence.
- Active-view debug JSON records `shadow_priorities`, `shadow_tier_audit`, the
  selected blocker, route evidence, and actual shadow reduction.
- Frozen regression artifacts are stored under
  `results/nbv_triple_shadow_route_shadow_20260804/`.

## Verification / 验证

- Unit suite: `302/302` passed with
  `python -m unittest discover -s tests -p 'test_*.py'`.
- Frozen scenes: seeds 5000..5009 from the pre-change generated MJCF files,
  `safe_roadmap + dynamic_only`, six-view budget, and zero physical actions.
- Final frozen result: mean accounted coverage `80.3%`; `8/10` runs observed
  all three blockers; `7/10` reached full coverage or semantic handoff;
  `10/10` used no fixed view and produced no scan contact. The requested
  `8/10` handoff target is therefore not yet met. Seeds 5001, 5004, and 5007
  retain 1--2 unattributed target-sized regions when safe routes are exhausted.
- A rank-1 audit replay for seed 5000 confirms that `clutter_02` is selected
  only after all four rank-0 `clutter_00` faces are recorded as suppressed.
- Full metrics and evidence paths are in
  `results/nbv_triple_shadow_route_shadow_20260804/random10_final2/REPORT.md`.

## Downstream Integration / 后续清障接入

Three scan-to-clearing checks reached the physical-action stage. Their later
failures were outside this NBV change: two stopped on the existing object
motion envelope during push/unload, and one exhausted the existing safe return
and relocation planners. This change does not modify push, relocation, grasp,
pad size, or collision tolerances.

三次“扫描到清障”接入测试都已进入物理动作阶段。后续失败不属于本轮
NBV 范围：两次在推动/卸力阶段被现有物体运动包络中止，一次耗尽
现有安全回程与搬移规划。本轮没有修改推动、搬移、抓取、pad 尺寸或
碰撞容差。

## Rollback / 回退

Pre-change files, SHA256 hashes, the previous ten-run report, and the executable
restore command are stored in:

```text
backups/nbv_route_shadow_20260804-200358/
```

Restore with:

```bash
bash backups/nbv_route_shadow_20260804-200358/RESTORE.sh
```
