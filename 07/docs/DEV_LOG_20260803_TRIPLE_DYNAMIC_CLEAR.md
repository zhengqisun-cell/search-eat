# Triple-Blocker Dynamic Scan And Clear / 三障碍动态扫描与清障

## Purpose / 用途

This change makes the existing observation-derived workflow reach
`grasp_ready` in distributed three-blocker scenes without reading the case
name. GraspNet and target lifting are outside this acceptance stage.

本次修改使现有观测驱动工作流能够在分散三障碍场景中达到
`grasp_ready`，不读取场景名称特判。本轮不加载 GraspNet，也不执行抓取抬起。

## Inputs And Outputs / 输入与输出

Inputs are wrist RGB-D and segmentation, robot joint state, kinematics,
platform bounds, and execution guards. Simulator object truth is used only to
confirm contact-time object motion and for offline acceptance; it does not
select a view, blocker, push face, or endpoint.

输入为腕部 RGB-D 与分割、机器人关节状态、运动学、平台边界和执行守卫。
仿真物体真值只用于确认接触后的物体运动和离线验收，不参与视角、障碍、
推面或终点选择。

The result JSON reports the survey threshold time, coverage before the first
physical action, all NBV route modes and rejections, shadow ranking, clearing
and zero-motion recovery counts, per-entity motion envelopes, unplanned contact
recovery, and final `grasp_ready` evidence.

结果 JSON 记录覆盖门槛到达时间、首次物理动作前覆盖率、NBV 路线与拒绝原因、
阴影排序、清障与零位移恢复次数、各实体运动包络、计划外接触恢复以及
最终 `grasp_ready` 证据。

## Program Flow / 程序流程

1. Capture HOME once, then build measured workplane coverage.
2. Generate online frontier views and test `direct`, `via_home`,
   `via_dynamic_high`, and `via_home_dynamic_high` routes with whole-arm
   occupancy checks. Calibrated fingertip pad proxies remain collision-active
   during both route planning and scan execution.
3. In `dynamic_only`, continue until accounted coverage is at least `0.80` and
   at least three distinct successful views exist. Candidate exhaustion returns
   `dynamic_coverage_unreachable`; fixed `env_*` poses are forbidden.
4. Rank unresolved blocker shadows by `hypothesis_cells`. A planning-only
   failure falls through to the next blocker.
5. A zero-motion stop retreats and rescans, cools that blocker temporarily,
   and consumes one of two recovery attempts, but not one of three clearing
   actions. Real scene motion advances the scene epoch and invalidates stale
   geometry while retaining explored-shadow memory.
6. Target-workspace clearing starts only after at least 700 real target points
   and 70% observed surface. `grasp_ready` additionally requires no observed
   occupancy inside the 60 mm target workspace.
7. Planned pusher contact transitions approach into precontact/push. Other
   contacts allow at most 2 mm shallow penetration, pause, retreat, and rescan;
   3 mm object motion stops early and 5 mm is a hard failure.
8. A 10 ms motion envelope enforces filtered speed below `0.05 m/s` and
   adjacent-window speed change below `0.02 m/s`.

## 2026-08-04 NBV Fingertip-Pad Collision Correction

`fixed_pad_col` and `moving_pad_col` are calibrated collision proxies for the
space occupied by the real fingertips. They are not separate physical parts,
but ignoring them allowed an NBV route to place a fingertip through observed
occupancy. The default scan ignore list is now empty. Candidate routes, transit
waypoints, HOME recovery, MuJoCo scan dynamics, and the runtime contact guard
all include both pads. Their size and push/grasp semantics are unchanged.

`fixed_pad_col` 和 `moving_pad_col` 是用于表示真实爪尖占用空间的标定碰撞
代理。它们不是独立实体零件，但忽略它们会允许 NBV 路线让爪尖穿过已观测
占用。现在扫描忽略列表默认为空；候选路线、中转路点、HOME 回撤、MuJoCo
扫描动力学和运行时接触守卫均检查两个 pad。pad 尺寸以及推动、抓取语义不变。

The original direct/HOME/high-transit routes remain first. When their joint
interpolation alone sweeps guarded geometry through occupancy, the planner may
try a bounded deterministic joint detour between the high transit and the same
online-selected camera qpose. Detours do not relax collision checks or add a
fixed observation pose.

原直达、HOME 和高位中转路线仍最先尝试。只有它们的关节插值扫过观测占用
时，规划器才会在高位中转与同一个在线相机 qpose 之间尝试有界、确定性的
关节绕行。绕行不放宽碰撞检查，也不会增加固定观察姿态。

A pad crossing observed occupancy remains a hard rejection. A high-transit
route may still perform the existing guarded final descent over unknown
workplane cells when the violation occurs late in the route; pad collisions
stay active and the runtime guard stops on first contact.

pad 穿过已观测占用仍是硬拒绝。若未知台面门控只在高位路线末段触发，则可
沿用已有的受守卫探索下降；pad 碰撞始终启用，运行时首次接触立即停止。

Single-view RGB-D can contain only an obstacle's top surface. For pad safety,
the observed XY OBB is therefore extended down to the known platform support
plane and checked only against the two calibrated pads. Other robot geoms keep
the existing voxel check, avoiding a return to whole-arm AABB rejection.

单视角 RGB-D 可能只包含障碍顶面。为保护 pad，系统把观测 XY OBB 向下延伸
到已知平台支撑面，但只用该棱柱检查两个标定 pad；其他机器人 geom 继续使用
原体素检查，避免退回整机械臂 AABB 误拒绝。

Emergency rollback / 紧急回退：将
`GLOBAL_VIEW_IGNORED_PROXY_GEOMS` 恢复为
`("fixed_pad_col", "moving_pad_col")`，或恢复
`backups/nbv_pad_collision_20260804-161417/` 中的文件。

## Rollback / 回退

The pre-change files, SHA256 manifest, baseline-result paths, and restore
command are stored in `backups/triple_dynamic_clear_20260803-191732/`.
Compatibility mode remains available through
`--workspace-scan-policy dynamic_then_fixed`. Individual push changes retain
switches in `core/config.py`, including the planned-contact envelope and
single-root long-stroke segmentation.

修改前文件、SHA256 清单、基线结果路径和恢复命令保存在上述目录。
`dynamic_then_fixed` 保留兼容回退；计划接触包络和单障碍长行程分段也都有
`core/config.py` 开关。

## Reliable-Target And Recovery Clarifications / 可靠目标与恢复语义

A target fragment below `--min-target-points` is search evidence, not a stable
target model. The active-view ranker therefore keeps all observation-derived
blocker shadows in competition instead of assigning the sparse fragment to its
nearest blocker. This prevents one incorrect `occluded_by` estimate from
exhausting the complete NBV budget.

低于 `--min-target-points` 的目标碎片只是搜索线索，不是稳定目标
模型。因此主动视角排序仍让全部观测派生的障碍阴影参与竞争，
不会因一次不稳定的 `occluded_by` 估计把全部 NBV 预算消耗在一个障碍上。

An interrupted-contact retreat continues until the robot unloads and reaches
HOME even if telemetry observes a new motion-envelope violation. The violation
is never erased: the episode-level acceptance gate changes an otherwise
successful result to `object_motion_envelope_violation`. This separates
physical recovery from acceptance without allowing a non-smooth run to pass.

计划外接触中断后，即使遥测发现新的速度包络越界，机械臂仍会
继续卸力并回到 HOME。越界不会被删除：回合验收会将原本的成功
结果改为 `object_motion_envelope_violation`。这样既不把机械臂留在
接触中，也不会让不平滑的运行通过验收。

A zero-motion interruption also records the planner edge that was actually
executed. Fresh RGB-D may update confidence, but it may not select that same
blocker/edge pair again in the same scene epoch. Confirmed non-zero motion
clears this route memory together with stale geometry. If a moved blocker is
missing from all pre-clear revisit views, one bounded `dynamic_only` workspace
survey attempts to observe it before verification fails.

零位移中断还会记住真实执行过的规划边。新 RGB-D 可以更新
置信度，但同一 scene epoch 内不得再选相同的“障碍/边”。
确认非零位移后，该记忆与过期几何一同清空。若被推动障碍
离开全部清障前重访视锥，系统先执行一次受限 `dynamic_only`
普查，仍无法观测才宣告验证失败。

The direction-derived `occlusion_joint_template_fallback` remains allowed in
`dynamic_only`: despite its legacy name, it is generated online from the
current blocker/shadow bearing and is rescored with current frustum, LOS, gain,
IK, and observed-path safety. It is not an `env_*` fixed observation pose.

`occlusion_joint_template_fallback` 虽然名字里有 fallback，但在
`dynamic_only` 中仍是合法的：它由当前障碍/阴影方位在线生成，并用
当前视锥、LOS、收益、IK 和观测路径安全性重新评分。它不是 `env_*`
固定观测姿态。

## Verified Evidence / 已验证证据

Two deterministic three-blocker runs reached `grasp_ready` without GraspNet:

| Scene | Pre-action coverage | Target points | Surface | Pushes | Motion envelope | Time |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `distributed_triple_clutter00_occlusion` | `0.8293` | `1517` | `0.8333` | `2` | pass | `70.99 s` |
| `distributed_triple_clutter01_occlusion` | `0.8185` | `1039` | `1.0000` | `1` | pass | `67.57 s` |

`distributed_triple_second_largest_occlusion` now passes the `0.80` survey
gate and selects `clutter_01` first from shadow gain. A shallow unplanned
contact completes its mandatory retreat/rescan and consumes the separate
zero-motion budget correctly. The scene is not accepted yet: the next safe
approach can still exhaust or stall, and one observed retreat contained a
`0.0322 m/s` adjacent-window velocity change. This limitation remains explicit
instead of being hidden by threshold relaxation.

`distributed_triple_second_largest_occlusion` 已通过 `0.80` 工作区普查门槛，
并按阴影收益首先选择 `clutter_01`。浅层计划外接触可以完成强制
回撤/重扫，也正确消耗独立零位移恢复预算。但本场景尚未验收：
后续安全接近仍可能候选耗尽或停滞，且一次回撤的相邻时窗速度变化为
`0.0322 m/s`。该限制被如实保留，没有通过放宽门限隐藏。

Regression spot checks after the route-memory and verification changes:

- `full_occlusion`: pass, `grasp_ready`, `810` target points, `0.863`
  observed surface; a two-view online survey recovered the moved blocker.
- `partial_occlusion`: not accepted. Two distinct straight-push routes were
  tried, but wrist/gripper geometry touched the blocker before the designated
  root face. Both contacts retreated safely and consumed the recovery slots.
- `dual_full_occlusion`: not accepted. Individual pushes intersect the adjacent
  blocker occupancy and the coupled straight-push shortlist is empty before IK.

路线记忆和清障后验证修改后的旧场景抽查：

- `full_occlusion` 通过：`grasp_ready`，`810` 个目标点，
  `0.863` 表面；两个在线视角找回了移动后的障碍。
- `partial_occlusion` 尚未通过：已尝试两条不同正推路线，
  但腕部/非指定夹爪几何先于根部推面接触障碍；两次均安全回撤。
- `dual_full_occlusion` 尚未通过：单独推动会穿过相邻障碍占用，
  整体正推在 IK 前的几何候选为空。

The complete project-environment unittest tree passes `271/271`. Use
`tools/run-triple-dynamic-acceptance.sh --runs 5` for the full 15-run acceptance
matrix; that long matrix has not been claimed as complete in this change.

完整项目环境 unittest 测试树通过 `271/271`。完整 15 次验收矩阵可用
`tools/run-triple-dynamic-acceptance.sh --runs 5` 执行；本次修改没有将尚未跑完的
长矩阵宣称为已通过。
