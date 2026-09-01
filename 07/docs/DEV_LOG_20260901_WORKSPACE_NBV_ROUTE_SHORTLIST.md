# Workspace NBV Route Shortlist / 工作区 NBV 路线审计短名单

## Problem / 问题

`plan_next_workspace_view()` generated at most 24 Cartesian and 48 joint-space
endpoints, then performed the expensive whole-arm swept-route audit for almost
every surviving endpoint. The seed-5006 baseline spent 149.0 seconds across all
recorded workspace-planner decisions, while the first perception cycle took
229.6 seconds.

`plan_next_workspace_view()` 最多生成 24 个笛卡尔终点和 48 个关节终点，
随后对几乎所有存活终点执行昂贵的整机扫掠路线审计。seed5006
基线中，包含失败回溯决策在内的所有工作区规划累计 149.0 秒，
首轮感知耗时 229.6 秒。

## Change / 修改

1. Generate the same bounded endpoint families.
2. Rank every IK-valid endpoint using FK, camera framing, line of sight,
   expected new cells, view diversity, and direct joint-distance cost.
3. Run the unchanged exact route guard only for the top 16 Cartesian and top 32
   joint endpoints.
4. Record deferred endpoints as `route_audit_budget`, and serialize generation
   counts separately from exact route-audit counts.

1. 保持原有有界候选族和生成数量。
2. 对所有 IK 可行终点先用 FK、相机取景、视线、预期新网格、视角差异和
   直达关节距离进行廉价排序。
3. 只对排名前 16 的笛卡尔终点和前 32 的关节终点执行原完整路线守卫。
4. 未审计终点记录为 `route_audit_budget`，候选生成数与精确路线审计数
   分开写入 JSON。

No candidate is executable after the cheap rank alone. The final route still
checks the complete arm, both fingertip pads, observed occupancy, fixed
environment, and known-free workplane space.

廉价排名不能授权任何动作。最终路线仍检查完整机械臂、两个夹垫、已观测
占用、固定环境与已知自由工作平面空间。

## Validation / 验证

- Focused tests after implementation: `101 passed, 3 subtests passed`.
- Full suite: `525 passed, 9 subtests passed`.
- Frozen XML SHA256:
  `a2a15f7d2927bd7d4df71a69c857dd43e463fe27b73fcc14775b129e7eef06bb`.
- Runtime seed remained `0`.
- `8/16`: 72.1-second perception, but only three platform edges; rejected.
- `16/24`: 182.4-second perception, but only three platform edges; rejected.
- `16/32`: closed all four platform edges, reached 90.0% accounted coverage,
  and entered shadow-ranked clearing. First perception took 162.6 seconds.
- All workspace planner calls recorded in the accepted `16/32` result total
  about 90.8 seconds, including failed backtrack decisions. This is a 39.0%
  planning reduction; first-perception time fell by 29.2%.
- The later `clear_action_unavailable` result is a frozen downstream
  geometry/IK issue; no physical action occurred in this benchmark.

## Files / 文件

- `core/config.py`: deterministic generation and exact-audit budgets.
- `core/workspace_nbv.py`: cheap proposal ranking, bounded route audit, telemetry.
- `tests/test_workspace_nbv.py`: shortlist ordering, budget, and JSON tests.
- `backups/workspace_nbv_route_shortlist_20260901_153635/`: rollback snapshot.
