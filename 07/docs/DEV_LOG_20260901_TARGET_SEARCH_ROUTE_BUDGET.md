# Target-Search Route Cache And Budget / 目标阴影路线缓存与预算

## Purpose / 目的

Reduce repeated planning work in target-shadow NBV without changing candidate
ranking, IK thresholds, collision geometry, pad participation, or route safety.

降低目标阴影 NBV 中的重复规划开销，同时不修改候选排序、IK 门槛、碰撞
几何、pad 参与方式和路线安全判定。

## Inputs And Outputs / 输入与输出

- Input: one fused RGB-D scan, its `WorkspaceCoverageState`, ranked shadow-view
  candidates, and the current MuJoCo robot state.
- Output: the same `SafeCameraRoute` decisions plus cache and route-attempt audit
  fields in the active-view debug JSON.
- 输入：一轮融合 RGB-D、对应覆盖状态、已排序阴影视角和当前机器人状态。
- 输出：原有 `SafeCameraRoute` 决策，以及活动视角调试 JSON 中的缓存和尝试
  预算审计字段。

## Behavior / 行为

1. All candidates examined for one frozen observation share one
   `SafeCameraRoutePlanningSession`. FK results, occupancy point indices, and
   identical route-edge checks are reused only inside that decision.
2. A new observation, model, coverage state, or scene epoch rejects old-session
   reuse.
3. At most `TARGET_SEARCH_SAFE_ROUTE_ATTEMPT_LIMIT=8` candidates in the current
   hard shadow tier receive full route checks. The existing safe-route comparison
   limit remains 4.
4. If the highest tier still has untested candidates after all eight attempts
   fail, target-view search stops and returns control to clearing. It does not
   silently select a lower shadow tier.

1. 同一冻结观测中的候选共享一个 `SafeCameraRoutePlanningSession`；FK、占用
   点索引和相同路线边结果只在本次决策内复用。
2. 新观测、模型、覆盖状态或场景版本会拒绝旧缓存。
3. 当前阴影硬层最多对 8 个候选执行完整路线检查；原有 4 条安全路线比较
   上限保持不变。
4. 若最高层 8 次全部失败且仍有候选，视角搜索结束并交回清障流程，不会
   静默降级到较低阴影收益层。

## Rollback / 回退

Restore the files recorded in
`backups/target_search_cache_budget_20260901_151343/RESTORE.md` and verify them
against that backup's `SHA256SUMS`.

按 `backups/target_search_cache_budget_20260901_151343/RESTORE.md` 恢复文件，
并使用同目录 `SHA256SUMS` 校验。

## Verification / 验证结果

- Targeted tests: `3 passed`.
- Full suite: `523 passed, 9 subtests passed`.
- Seed 5006 reused the exact scene XML with SHA256 `a2a15f7d...` and runtime
  seed `0`. Before this change the first perception cycle was manually stopped
  after `653.771 s` while still planning a target-shadow view. After this change
  it left perception after `229.628 s`, explicitly reported
  `target_search_route_attempt_budget_exhausted`, and completed the episode in
  `266.959 s`. The later `clear_action_unavailable` came from frozen push IK,
  platform keepout, and blocker-geometry gates; no physical action occurred.
- The single-blocker `full_occlusion` regression left initial perception after
  `104.984 s` and obtained 543 target points after refinement. It did not stall
  in shadow routing, but the existing geometry-quality gate still rejected the
  blocker before a push.

- 针对性测试：`3 passed`。
- 完整测试：`523 passed, 9 subtests passed`。
- seed 5006 复用 SHA256 为 `a2a15f7d...` 的同一场景 XML，运行时种子为
  `0`。修改前首轮感知运行 `653.771 s` 后仍卡在目标阴影视角规划并被人工
  中止；修改后 `229.628 s` 离开感知阶段，明确报告
  `target_search_route_attempt_budget_exhausted`，整回合于 `266.959 s`
  结束。后续 `clear_action_unavailable` 来自本轮冻结的推动 IK、平台边界和
  障碍几何门；没有执行物理动作。
- 单障碍 `full_occlusion` 在 `104.984 s` 离开首轮感知，补扫后获得 543 个
  目标点。阴影路线没有卡死，但既有几何质量门仍在推动前拒绝了障碍。
