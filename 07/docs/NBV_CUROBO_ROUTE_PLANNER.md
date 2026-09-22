# cuRobo NBV Route Planner / cuRobo NBV 路线规划器

## Purpose / 用途

The existing NBV module still selects **where the wrist camera should look**.
The optional cuRobo adapter only proposes **how the arm may reach each
shortlisted camera joint pose**.

现有 NBV 模块仍负责选择**腕部相机应该看哪里**。可选的 cuRobo
适配器只负责为入选相机关节姿态提供**机械臂如何到达**的
候选路线。

## Inputs And Outputs / 输入与输出

`core/curobo_nbv_route.py` receives:

- the measured six-joint start state;
- an ordered shortlist of NBV endpoint joint states;
- obstacle OBBs and accepted platform bounds derived from fused RGB-D data.
- observed-free workplane cells and the frontier currently being explored.

It returns one ordered `CuroboRouteResult` per endpoint. A successful result is
only a route proposal. It cannot authorize motion by itself.

`core/curobo_nbv_route.py` 接收：

- 实测的六维起始关节状态；
- 按 NBV 收益预排序的终点关节姿态短名单；
- 由融合 RGB-D 观测得到的障碍 OBB 和已接受的平台边界。
- 已确认自由的工作平面网格和当前待探 frontier。

它按原顺序返回 `CuroboRouteResult`。即使结果成功，也只是候选
路线，不能单独授权机械臂运动。

## Runtime Flow / 运行流程

1. NBV generates and cheaply ranks camera endpoints.
2. The adapter converts observed obstacle OBBs into cuboids. Thin vertical
   walls close the boundary between observed-free and unobserved workplane
   cells. Only the active frontier receives a robot-sized local aperture.
3. Up to 32 shortlisted endpoints are sent to cuRobo in one CUDA batch.
4. Dense cuRobo trajectories are simplified with a 3 mrad joint-space chord
   tolerance.
5. Every simplified segment is interpolated and checked again by the existing
   whole-arm, pad, observed-occupancy, and known-free-space audits.
6. Only audited routes participate in the final NBV ranking and execution.

1. NBV 生成相机终点并先做低成本排序。
2. 适配器把已观测障碍 OBB 转成立方体，并用竖直薄墙封住
   已知自由网格与未观测网格的边界。只在当前 frontier 附近
   打开一个与机器人碰撞包络匹配的局部开口。
3. 每批最多 32 个终点通过一次 CUDA 批处理交给 cuRobo。
4. 使用 3 mrad 关节空间弦误差简化 cuRobo 的密集轨迹。
5. 原有的整机、夹垫、已观测占用和已知自由空间审计会重新
   插值并检查每一段简化路线。
6. 只有通过审计的路线才能参与 NBV 最终排序和执行。

The adapter and collision-world conversion live entirely in
`core/curobo_nbv_route.py`. The exact audit remains in `core/workspace_nbv.py`.
`workflow.py` only selects and passes the optional backend; it does not contain
cuRobo collision construction or route-safety decisions.

适配器和碰撞世界转换全部位于 `core/curobo_nbv_route.py`，精确审计
仍位于 `core/workspace_nbv.py`。`workflow.py` 只选择并传递可选后端，
不包含 cuRobo 碰撞体构建或路线安全决策。

## Safety Audit Finding / 安全审计结论

The audit is not redundant. Before unknown-space walls were added, it modified
5 of 7 executed cuRobo routes. With the walls and controlled frontier aperture,
the latest seed-5006 run still recorded 76 `unknown_workplane_path` and 56
`observed_occupancy_collision` rejections across all audited candidates. The
coarse cuRobo world therefore reduces risk early but does not replace the exact
point-cloud and known-free-space audit.

安全审计不是多余的。加入未知空间墙之前，seed 5006 中 7 条
实际执行路线有 5 条被改为安全前缀。加入边界墙和受控 frontier
开口后，最新测试的全部审计候选仍记录了 76 次
`unknown_workplane_path`（路线仍会进入未确认自由空间）和 56 次
`observed_occupancy_collision`（路线与已观测障碍占用相交）拒绝。
因此 cuRobo 粗粒度世界可以提前降低风险，但不能替代精确审计。

## Current Benchmark / 当前基准

Scene: `distributed_triple_second_largest_occlusion__seed_005006.xml`, runtime
seed `0`, D435-style RGB-D, dynamic-only workspace survey, maximum 8 views.

| Planner | Episode time | Free-space coverage | Views | Outcome |
|---|---:|---:|---:|---|
| `safe_roadmap` | 67.24 s | 89.4% | 7 | survey complete |
| serial cuRobo prototype | 75.72 s | 88.5% | 8 | incomplete |
| batched and simplified cuRobo | 34.69 s | 72.9% | 5 | incomplete |
| cuRobo + unknown walls + frontier aperture | 104.52 s | 88.9% | 8 | incomplete: 1 unattributed region |

The unknown-space model now works inside cuRobo and no longer blocks the first
view, but its graph fallback and conservative cuboids increase planning cost.
It is not yet a behaviour-preserving or faster replacement. Therefore
`safe_roadmap` remains the default; cuRobo is enabled only with
`--nbv-route-planner curobo`.

未知空间信念现在已进入 cuRobo，也不再在第一个视角就封死路线，
但图搜索回退和保守立方体使规划成本上升。它尚不能保持原有行为，
也没有更快。因此默认仍使用 `safe_roadmap`；只有显式传入
`--nbv-route-planner curobo` 才启用实验后端。

## Rollback / 回退

Pre-change files, checksums, baseline results, and restore instructions are in
`backups/curobo_unknown_space_20260902_155517/`.

修改前文件、校验和、基线结果和恢复命令位于
`backups/curobo_unknown_space_20260902_155517/`。
