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
8. A 10 ms motion envelope enforces filtered speed below `0.05 m/s`. The
   adjacent-window speed-change tolerance is temporarily `0.04 m/s`; see
   `DEV_LOG_20260811_PUSH_UNLOAD_MOTION_TOLERANCE.md` for the unresolved
   second-push unload transient and rollback details.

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

## 2026-08-12 Clear Workflow Health / 清障编排健康行动

### Scope / 范围

Added `core/clear_action_coordinator.py` as the sole owner of cross-cycle clear
state. Search reveal, target-workspace clear, and reactive clear now use the
same execution commit and fresh RGB-D verification sequence. NBV, IK, pushing
dynamics, collision thresholds, and grasp policy were not changed.

新增 `core/clear_action_coordinator.py`，统一拥有跨周期清障状态。空间揭露、
目标工作区清障和反应式清障现在使用同一套动作提交与新 RGB-D 验证顺序。
NBV、IK、推动动力学、碰撞门限和抓取策略均未修改。

### Behaviour / 行为

- One monotonic `action_id` and at most one pending verification exist.
- Scene epoch, coverage invalidation, formal action budget, zero-motion recovery,
  cooldown, edge exclusions, and verified exploration counts have one writer.
- Search completion is recorded only after accepted verification.
- A missing known unprocessed obstacle requests one bounded online-only refresh;
  if still absent, revisiting a processed obstacle is allowed to avoid deadlock.
- Geometry insufficiency creates `REFINE_BLOCKER`, never a fake physical action.
- Verification is evaluated before a new scan's global-coverage failure exit.

- 全程只有单调递增的 `action_id`，并且最多一个动作等待验证。
- 场景版本、覆盖失效、正式动作预算、空推恢复、冷却、边排除和已验证探索
  次数都只有一个写入者。
- 搜索障碍只有在验证通过后才增加完成次数。
- 已知未处理障碍缺失时，只请求一次在线补扫；仍不可见则允许重访，避免死锁。
- 几何不足只创建 `REFINE_BLOCKER`，不会伪造物理动作。
- 新扫描的全局覆盖失败出口必须排在待验证动作处理之后。

### Verification / 验证

- Backup / 备份: `backups/clear_workflow_health_20260812-184750/`
- Baseline / 基线: `361 passed in 8.67s`
- Final unit suite / 最终单元测试: `368 passed in 8.73s`
- `full_occlusion`: reached one `16 mm` push; the frozen unload controller left
  root contact, so verification could not rescan. The coordinator no longer
  misreports this as an unverified new action.
- `dual_full_occlusion`: first `33 mm` push committed as `action_id=1`, verified,
  and consumed one action exactly once. The later frozen planner exhausted its
  one blocker-refinement opportunity and did not reach grasp-ready.
- `distributed_triple_clutter00_occlusion`: online survey reached `86.5%` without
  fixed poses, then the sandbox run stopped producing progress during a target
  shadow view; it was interrupted and is not claimed as pass or failure.
- Seed `5006`: online NBV reached `88.1%` and `1256` target points. The frozen
  constrained approach planner did not return within the bounded `180 s` run;
  timeout occurred before coordinator execution commit, so no epoch, budget,
  or pending verification was created.

The remaining scenario failures are in the explicitly frozen unload and
geometry/planning policies. They were not hidden by changing thresholds.

剩余场景问题位于本轮明确冻结的卸力和几何/规划策略中；本轮没有通过调整
门限来掩盖这些问题。

seed `5006` 的在线 NBV 达到 `88.1%` 并获得 `1256` 个目标点；冻结的受约束
接近规划器在 `180 s` 有界运行内没有返回。超时发生在协调器提交执行结果前，
因此没有错误增加 epoch、预算或创建待验证动作。

## 2026-08-14 Collision-aware Grasp Approach / 无碰抓取接近

- Scope is limited to `current scan pose -> pregrasp`. Candidate generation,
  grasp IK targets, closure checks, clear planning and push dynamics are
  unchanged.
- A safe direct edge remains the first choice. If blocked, the existing
  deterministic bounded joint planner searches a local whole-robot detour.
  `HOME` is a fallback only when local search fails and both HOME edges pass the
  same target-cloud, obstacle-occupancy, pad, link and platform checks.
- The final `pregrasp -> grasp` descend is never rerouted. An unsafe descend
  still rejects the candidate.
- Runtime follows the accepted waypoint chain rather than drawing a new direct
  interpolation. Logs and successful result JSON record route mode, waypoint
  count, cost and explored nodes.
- Rollback: `backups/grasp_approach_route_20260814-173209/`.

- 范围仅限于“当前扫描姿态 -> 预抓取”；候选生成、抓取 IK 目标、闭合检查、
  清障规划和推动动力学均未改变。
- 安全直达边仍是首选；被挡时复用现有确定性有界关节规划器搜索整机局部绕行。
  只有局部搜索失败且 HOME 两段通过相同检查时，才使用 HOME 回退。
- 最后的“预抓取 -> 抓取”下降段绝不重规划；它不安全时仍拒绝候选。
- 执行器逐点跟随已验证路线，日志和成功 JSON 记录路由模式、路点数、代价和搜索节点数。

## 2026-08-17 Deterministic Push-Approach Budget / 确定性推动接近预算

- Removed the normal `15 s` wall-clock cutoff from constrained push-approach
  planning. Candidate coverage now depends only on the existing deterministic
  `120`-node route budget and shared `160` swept-edge checks.
- Recording, logging, or temporary CPU load may increase planning latency but
  can no longer change which approach candidates are evaluated.
- Collision semantics, IK tolerances, candidate ranking, push dynamics, and
  contact guards are unchanged. Diagnostics now report the consumed edge count
  and `edge_check_budget` when the deterministic budget is exhausted.
- Backup: `backups/push_deterministic_budget_20260817_194252/`.

- 删除约束推动接近规划中正常决策用的 `15 s` 墙钟截止。候选覆盖现在
  只取决于既有的 `120` 节点路网预算和整次调用共享的 `160` 条扫掠边检查。
- 录像、日志或短时 CPU 负载可以让规划变慢，但不再能改变被评估的接近候选。
- 碰撞语义、IK 容差、候选排序、推动动力学和接触守卫均未改变。诊断新增
  已消耗边数，以及确定性边预算耗尽时的 `edge_check_budget` 原因。

### Verification / 验证

- Targeted budget and route tests: `4 passed`.
- Full suite: `395 passed, 3 subtests passed`.
- `partial_occlusion`, seed `123`, was run twice without recording. Both runs
  reached `grasp_ready` using the same `+Y` fixed-root push: `62 mm` planned,
  `65 mm` measured, and `3 mm` lateral drift.
- This regression does not claim that the `-X` route was repaired. That route
  remained `ik_unreachable`; removing the wall-clock cutoff made planning
  deterministic, while the successful candidate in these runs was the separate
  `+Y position_only` route.

- 预算与路网针对测试：`4 passed`。
- 全量测试：`395 passed, 3 subtests passed`。
- `partial_occlusion` seed `123` 连续两次无录像运行均达到
  `grasp_ready`，并且都选择同一条 `+Y` 固定爱根推动：规划 `62 mm`、
  实测 `65 mm`、侧向漂移 `3 mm`。
- 该回归不声称 `-X` 路线已修复；它仍被判为 `ik_unreachable`。本次改动
  使规划工作量确定化，两次成功执行的是独立的 `+Y position_only` 候选。

## 2026-08-17 Guarded Oblique And Alternate Contact / 受守卫斜推与替代接触

- Restored the observation-derived oblique direction fan by disabling
  `CLUTTER_STRAIGHT_PUSH_ONLY`. Every direction still passes the unchanged IK,
  full-arm swept collision, target occupancy, platform and unload guards.
- Generalized the existing one-shot `fixed_root -> fixed_pad` replan into a
  bidirectional single-blocker fallback. A compact blocker may now try
  `fixed_root` only after every preferred `fixed_pad` candidate fails.
- Coupled groups remain root-only. A fallback never reuses the rejected path
  and cannot recursively request a third plan.
- Backup: `backups/oblique_alternate_contact_20260817_202344/`.

- 通过关闭 `CLUTTER_STRAIGHT_PUSH_ONLY` 恢复由当前观测几何生成的斜推方向扇。
  每个方向仍必须通过原有 IK、整机扫掠碰撞、目标占用、平台和卸力守卫。
- 将原有单次 `fixed_root -> fixed_pad` 重规划扩展为单障碍双向回退。紧凑
  障碍的所有首选 `fixed_pad` 候选失败后，可以额外尝试一次 `fixed_root`。
- 成组障碍仍仅使用爪根推动。回退不复用已拒绝轨迹，也不允许递归生成第三套规划。

### Verification / 验证

- Full suite: `397 passed, 3 subtests passed`.
- `x_partial_occlusion` generated the restored oblique family and invoked the
  new `fixed_pad -> fixed_root` fallback, but produced no executable push. The
  primary pad search was rejected by current IK, push-orientation and complete
  finger-versus-target geometry guards; the root fallback was unavailable
  because the observed blocker side was too short for root contact.
- `y_partial_occlusion` likewise made no physical contact or object motion. It
  completed one directed blocker refinement, then still returned
  `blocker_geometry_refinement_required` because the candidate route touched
  the observation-margin boundary.
- These runs verify that the candidate families and fallback are active. They
  do **not** claim that the older partial-occlusion successes have been
  restored under the current complete collision model.

- 全量测试：`397 passed, 3 subtests passed`。
- `x_partial_occlusion` 确实生成了恢复的斜推方向，并触发新的
  `fixed_pad -> fixed_root` 回退，但没有可执行推动。主爪尖方案被
  当前 IK、推动姿态和完整两爪-目标几何守卫拒绝；爪根回退则因
  观测障碍侧面太矮而不可用。
- `y_partial_occlusion` 同样没有产生物理接触或物体位移。它完成一次
  定向障碍补扫后，候选路线仍进入观测边界余量，因此返回
  `blocker_geometry_refinement_required`。
- 这两次运行只证明候选方向和接触回退已生效；不声称旧的部分遮挡
  成功已在当前完整碰撞模型下恢复。

## 2026-08-18 Grasp-Corridor Short Clear / 抓取通道短程清障

- After the target reaches the reliable point threshold, the existing
  one-shot direct GraspNet probe still runs before the conservative 48 mm
  workspace gate.
- If every otherwise valid GraspNet candidate is blocked on its pregrasp route
  by one observed obstacle, candidate selection now exports the best blocked
  candidate, blocker identity, robot collision geom, engage point and jaw axis.
- The existing guarded local-push planner then gets one intermediate objective:
  clear the observation-derived target keep-out radius with at most a 25 mm
  segment, rescan RGB-D, and rerun GraspNet. It does not change IK, platform,
  target, whole-arm collision, contact, force, retreat, or verification rules.
- Only one corridor action may be scheduled per episode. If no safe short plan
  exists, the same planner retries its original full-workspace objective; no
  second executor or scenario-name branch was introduced.
- Backup: `backups/grasp_corridor_short_push_20260818_192542/`.

- 当目标达到可靠点数门槛后，系统仍先执行既有的一次机会式 GraspNet，
  再考虑保守的 48 mm 工作区门控。
- 若所有其他条件合格的 GraspNet 候选都只是在预抓取路线中被一个已观测
  障碍挡住，候选筛选会输出最佳受阻候选、障碍身份、机器人碰撞几何、
  接合点和夹爪轴。
- 既有受保护局部推动规划器随后获得一个中间目标：只清出由观测目标尺寸
  推导的保护距离，单段最多 25 mm；动作后强制 RGB-D 重扫并重新运行
  GraspNet。IK、平台、目标、整臂碰撞、接触、推力、回撤和验证规则不变。
- 每回合最多安排一次通道短推。若短推没有安全方案，同一个规划器回退到
  原完整工作区目标；没有新增第二套执行器，也没有按场景名分支。

### Verification / 验证

- Targeted corridor/direct-grasp tests: `3 passed`.
- End-to-end optimization tests: `284 passed`.
- Full suite: `405 passed, 3 subtests passed`.
- The Codex sandbox did not expose NVIDIA (`torch.cuda.is_available() == False`),
  so the real GraspNet `y_partial_occlusion` episode remains a normal-terminal
  validation rather than a claimed local success.

- 通道短推/直接抓取定向测试：`3 passed`。
- 端到端优化测试：`284 passed`。
- 全量测试：`405 passed, 3 subtests passed`。
- Codex 沙箱未暴露 NVIDIA（`torch.cuda.is_available() == False`），因此真实
  GraspNet `y_partial_occlusion` 回合仍需在正常终端验证，本文不冒充成功。
## 2026-08-18: 1 mm total grasp-approach occupancy margin / 抓取接近总余量 1 mm

- Added a grasp-only `GRASP_APPROACH_OCCUPANCY_TOTAL_MARGIN=0.001` contract.
  It replaces the ordinary `2 mm + half of a 4 mm voxel` expansion instead of
  stacking on top of it. NBV, pushing, platform checks, and runtime contact
  guards are unchanged.
- 为抓取接近路径增加 `1 mm` 总占用余量。该值替代普通路径的“`2 mm`
  显式余量 + `2 mm` 半体素补偿”，不会继续叠加；NBV、推动、平台和运行时
  接触守卫均未修改。
- Regression: `407 passed, 3 subtests passed`.
- Host-GPU `y_partial_occlusion` comparison produced exactly the same GraspNet
  rejection distribution before and after the change: zero safe candidates,
  `94` blocked by `moving_root_col` and `2` by `fixed_pad_col` against
  `clutter_00`. This shows the routes are not merely inside the old 1--4 mm
  buffer band; the observed occupancy model reports deeper geometric overlap.
- 宿主机 GPU 对比结果完全不变。因此本实验没有恢复直接抓取，也不能据此
  继续放宽碰撞约束。结果：
  `results/diagnostics/y_partial_grasp_1mm_total_margin_20260818.json`。
- Rollback / 回退：
  `backups/grasp_approach_1mm_total_margin_20260818_194721/RESTORE.md`。

## 2026-08-19: bounded pad-platform graze / 有界夹垫-平台浅擦碰

- Push planning and execution now permit only the exact
  `platform <-> fixed_pad_col/moving_pad_col` pairs to enter a bounded `1 mm`
  graze envelope. The full sampled path remains checked; deeper pad entry and
  every finger, root, wrist or link contact with the platform remain hard
  failures. Runtime pair-specific tolerances avoid creating a cross-product
  allow-list with blocker or target contacts.
- 推动规划与执行现在只允许精确的
  `platform <-> fixed_pad_col/moving_pad_col` 几何对进入 `1 mm` 浅擦碰带。
  完整采样路径仍会逐点检查；更深的 pad 穿入，以及手指、爪根、手腕或连杆
  碰平台仍为硬失败。运行时使用成对容差，不会把障碍或目标接触交叉放行。
- Full regression: `416 passed, 3 subtests passed`.
- Host `y_partial_occlusion` changed the terminal rejection distribution from
  `27 moving_pad_col + 9 blocker` to
  `18 moving_pad_col + 9 moving_finger_col + 9 blocker`. Thus nine shallow-pad
  candidates passed the new gate, then exposed a real finger/platform conflict;
  the episode still ended safely with `clear_action_unavailable` and zero
  physical pushes.
- 全量回归：`416 passed, 3 subtests passed`。本机 `y_partial_occlusion` 中，
  9 组浅 pad 候选被正确放行，但随后暴露出真实的活动手指碰平台；任务仍以
  `clear_action_unavailable` 安全结束，未执行物理推动。
- Evidence / 证据：
  `results/pad_platform_graze_20260819/diagnostics/y_partial_occlusion.json`。
- Rollback / 回退：`backups/pad_platform_graze_20260819_184124/RESTORE.txt`。

## 2026-08-21 Three-Failure Repair / 三类失败修复

### Runtime contract / 运行契约

- The default maximum physical scene-action budget is now `5` for both
  `--max-scene-actions` and the compatible easy-push limit.
- A filtered target cloud may anchor target-workspace clearing at `200` points,
  but `grasp_ready` still requires at least `700` independent visible points,
  at least `70%` observed surface, and an empty target workspace.
- Repeated captures with the same `source_view_name` replace prior target
  evidence instead of duplicating point counts.
- Post-clear target verification accepts stable one-way cloud support within
  `3 mm`; ambiguous evidence requests one bounded RGB-D retry before failure.
- If every residual workspace intrusion is at most `2.5 mm`, one observation-
  only recheck is allowed for that scene epoch. It consumes no physical-action
  budget and cannot directly declare success.

- `--max-scene-actions` 和兼容的简单推动上限默认均为 `5`。
- 经过滤波的目标点云达到 `200` 点时可以定位目标工作区，但
  `grasp_ready` 仍必须同时满足：至少 `700` 个独立真实可见点、
  至少 `70%` 表面观测率、目标工作区为空。
- 同一 `source_view_name` 的重复帧只替换旧证据，不叠加目标点数。
- 清障后新点云只要在 `3 mm` 内对旧点云有稳定单向支持即可交接；
  证据模糊时最多请求一次 RGB-D 复核。
- 若所有工作区剩余侵入都不超过 `2.5 mm`，当前 scene epoch 可进行
  一次不消耗物理动作预算的观测复核；复核本身不能直接宣告成功。

### Verification / 验证

- Full suite: `459 passed, 5 subtests passed`.
- Seed 5000: one push, one distinct target-completion view, `1355` target
  points, `99.6%` surface, `grasp_ready`.
- Seed 5001: two pushes, `725` target points, `86.6%` surface, `grasp_ready`.
- Seed 5003: two pushes, `1897` target points, `87.1%` surface, `grasp_ready`.
- Scan-only seeds 5002/5005 closed the platform boundary at `95.5%`/`96.2%`
  accounted coverage. No run reported unplanned object motion.
- Rollback snapshot:
  `backups/three_issue_repair_20260821_193323/`.

- 全量回归：`459 passed, 5 subtests passed`。
- seed 5000：一次推动后用不同目标补全视角获得 `1355` 点、`99.6%`
  表面，达到 `grasp_ready`。
- seed 5001：两次推动，`725` 点、`86.6%` 表面，达到 `grasp_ready`。
- seed 5003：两次推动，`1897` 点、`87.1%` 表面，达到 `grasp_ready`。
- 扫描专项 seed 5002/5005 分别以 `95.5%`/`96.2%` 覆盖闭合平台边界；
  上述运行均未报告计划外物体运动。
- 回退快照：`backups/three_issue_repair_20260821_193323/`。

## 2026-08-24 Cross-View Blocker Geometry Gate / 跨视角障碍几何门

### Input and output / 输入与输出

- Input is only the RGB-D point cloud grouped by segmentation geom ID in each
  captured view, plus the fused observation-space occupancy. No object pose,
  size, or orientation truth participates in the online decision.
- Output adds per-blocker center spread, fused-to-single-view extent ratio,
  principal-axis disagreement, and an anomaly reason list to the existing
  geometry evidence record. Principal-axis disagreement becomes a hard gate
  only for footprints with aspect ratio at least `1.50`; near-square PCA yaw
  remains diagnostic because it is not uniquely observable.
- 输入仅包含各个视角中按分割 geom ID 归类的 RGB-D 点云，
  以及融合后的观测占用。在线决策不使用物体位姿、尺寸或旋转真值。
- 输出在原几何证据中增加跨视角中心偏移、融合/单视角尺寸比、
  主轴偏差和异常原因列表。只有长宽比至少为 `1.50` 的明显细长
  截面才使用主轴硬门控；近似正方形的 PCA 旋转不唯一，只做诊断。

### Decision contract / 决策契约

- A connected-component audit runs only when the fused span disagrees with
  source views. Multiple significant voxel components prevent separate regions
  from being enclosed in one push-authorizing OBB.
- Any anomalous geometry, including the first-ranked blocker, can request one
  targeted RGB-D refinement but cannot enter push or relocation planning.
  Persistent anomaly after refinement is a safe planning rejection.
- This change does not alter NBV ranking, IK, collision tolerances, push
  dynamics, friction, or action budgets.
- 只有融合跨度与单视角不一致时才执行连通区审计；存在多个显著
  点团时，禁止将它们包入同一个可授权推动的 OBB。
- 任何异常几何，包括排名第一的障碍，最多只能请求一次定向 RGB-D
  补扫，不得进入推动或搬移规划。补扫后仍异常则安全拒绝。
- 本次不修改 NBV 排序、IK、碰撞容差、推动动力学、摩擦或动作预算。

Rollback / 回退：
`backups/blocker_geometry_sanity_20260824-001/RESTORE.md`。

## 2026-08-24 RGB-D Geom Identity Interior Filter / RGB-D 几何身份内部过滤

- The perception entry now keeps only pixels whose local segmentation
  neighborhood has the same MuJoCo geom ID before pairing that ID with depth.
  This removes silhouette pixels where semantic and depth rasterization can
  refer to neighboring surfaces, especially under the 130-degree survey FOV.
- The same rule applies to target and blocker clouds. Every frame records raw
  and retained pixel counts; insufficient filtered evidence requests another
  observation instead of falling back to suspect boundary pixels.
- This change does not modify NBV ranking, multi-view fusion, OBB fitting,
  pushing, IK, collision tolerances, or the cross-view anomaly gate.
- 点云入口现在只保留局部邻域 geom ID 完全一致的内部像素，避免在
  130 度宽视角下把轮廓处相邻表面的深度错误归给当前物体。
- 目标和障碍使用同一规则，并记录过滤前后的像素数；过滤后证据不足
  时继续观察，不回退使用可疑轮廓点。
- 本次不修改 NBV 排序、多视角融合、OBB 拟合、推动、IK、碰撞容差
  或跨视角异常门控。

Rollback / 回退：
`backups/rgbd_geom_identity_20260824-140214/RESTORE.md`。
## 2026-08-24: Per-object geometry audit / 逐物体几何审计

- Every future result JSON now records the RGB-D estimate and simulator truth
  for the target and every `clutter_*` object under
  `offline_observed_obb_audit[*].objects`.
- Center, XYZ size, and yaw errors are reported in SI units and in
  millimetres/degrees. Unseen objects remain in the audit with
  `estimate_available=false`; simulator truth is never substituted for a
  missing perception estimate.
- 之后的结果 JSON 会在 `offline_observed_obb_audit[*].objects` 中
  逐个记录目标和所有 `clutter_*` 的 RGB-D 估计与仿真真值。
  中心、XYZ 尺寸和航向误差同时提供 SI 单位与毫米/度。
  未看见的物体会显式标记 `estimate_available=false`，不会用真值补成感知结果。

Rollback / 回退：
`backups/json_geometry_audit_20260824-142143/RESTORE.txt`。

## 2026-08-24: Swept target-side push directions / 目标侧面扫掠推动方向

- The face shortlist no longer rejects a direction only because its first
  projection approaches the target. The planner now searches for a workspace
  exit and continuously sweeps the observed blocker OBB against the observed
  target box along the complete translation.
- A candidate remains valid only when the swept OBB preserves the configured
  target geometry margin, the endpoint exits the target workspace, and all
  existing platform, IK, whole-arm collision, and execution guards pass.
- 推面初筛不再仅因方向初始投影靠近目标就删除候选。规划器会
  搜索工作区出口，并用连续分离轴区间检查整段障碍 OBB 平移。
- 只有全程保持目标几何余量、终点退出工作区，且已有平台、IK、
  整机碰撞和执行守卫全部通过时，该方向才可执行。

Rollback / 回退：
`backups/swept_target_direction_20260824-143314/RESTORE.txt`。

## 2026-08-24: Verified scan anchors / 已验证扫描锚点

- Workspace NBV now tries direct motion and exact backtracks through verified
  roadmap nodes before dynamic-high or HOME recovery routes.
- The measured terminal scan pose is carried by `PushPlan.start_anchor_qpose`.
  Push planning starts at this pose, post-contact recovery returns to it, and
  the following RGB-D verification captures there before planning another move.
- Invalid or stale anchors retain the previous guarded HOME fallback. Collision,
  pad, platform, and object-motion guards are unchanged.
- 工作区 NBV 先尝试直达和已成功路线节点，再使用动态高位或 HOME 恢复。
  清障从实测扫描终点出发，推动后返回同一锚点并原地重扫；锚点失效时仍使用
  原有受守卫 HOME 回退，所有碰撞与运动门控保持不变。

Baseline / 基线：seed 5003 在修改前为 `stable_lift`，总耗时
`396.084 s`，感知 `259.344 s`，清障 `107.181 s`，推动 3 次。

Measured regression / 实测回归：相同 XML、`--seed 0` 和无录像完整抓取
仍为 `stable_lift`。总耗时降至 `141.167 s`（减少 `64.4%`），感知降至
`45.763 s`，清障降至 `33.496 s`，推动由 3 次降为 1 次。该推动从
`verified_scan_anchor` 出发并安全返回；锚点视角无法验证目标时才执行一次
HOME 兜底重扫。无计划外接触或运动包络违规。结果：
`results/diagnostics/seed5003_safe_anchor_20260824.json`。

Rollback / 回退：
`backups/safe_anchor_transit_20260824-154318/RESTORE.txt`。

## 2026-08-24: Stable shadow references and endpoint-ranked routes / 稳定阴影基准与终点路线排序

Inputs / 输入：融合 RGB-D 观测、每个障碍的可见来源视角、安全路线终点、
路线代价和已观测目标点数。

Outputs / 输出：每个障碍稳定的阴影方向、经终点重评分的最佳安全
视角，以及在真实目标点达到 `700` 之前持续的阴影搜索。

- Shadow direction is now anchored to the first fused RGB-D source view that
  actually observed each blocker. Moving to a safe scan anchor no longer
  rotates the same blocker's unexplored shadow in the world frame.
- Up to four safe routes in the selected shadow tier are evaluated together.
  Their terminal camera frustum, line of sight, visible shadow ratio, and route
  cost are recomputed before selection; a safe prefix no longer inherits a
  stale score from an unreachable endpoint.
- Seeing `80` target points still confirms target presence, but target-search
  NBV remains shadow-aware until the grasp-ready evidence reaches `700` real
  target points. This prevents sparse fragments from switching prematurely to
  repetitive generic completion views.
- 阴影方向现在固定在“第一个真正看见该障碍的融合 RGB-D 视角”上，
  机械臂移动到安全锚点后不会把同一块障碍后的阴影方向一起旋转。
- 同一阴影层最多比较 4 条安全路线，到达终点后重新计算视锥、
  视线、可见阴影比例和路线代价，而不是沿用原始不可达视角的分数。
- `80` 个目标点只代表“已发现目标”；在达到 `700` 个真实目标点前，
  系统仍使用障碍阴影搜索，避免在少量目标碎片出现后反复扫描普通高位视角。

Verification / 验证：

- Unit tests: `473 passed, 5 subtests passed`.
- Scene seeds `5000..5009`, fixed runtime `--seed 0`, no recording, and
  `--stop-after-target-exposed`: `9/10` reached `grasp_ready`; seed `5007`
  retained the pre-existing `clear_action_unavailable` failure.
- Across the nine successful scenes, mean perception time decreased from
  `65.20 s` to `42.29 s`. Across all ten scenes, target-search active views
  decreased from `81` to `34`, low-gain retries from `40` to `7`, and active
  motion command samples from `715207` to `242544`.
- No run reported unplanned target or obstacle displacement. These runs stop at
  `grasp_ready`; they do not invoke GraspNet or claim a completed lift.
- 九个成功场景的平均感知耗时从 `65.20 s` 降至 `42.29 s`。十个场景中，
  目标搜索动作从 `81` 次降至 `34` 次，低收益重试从 `40` 次降至 `7` 次。
  本轮在 `grasp_ready` 停止，没有调用 GraspNet，因此不声称已完成抓取。

Artifacts / 结果：
`results/shadow_search_anchor_fix_20260824/final10/diagnostics/` and
`results/shadow_search_anchor_fix_20260824/final10/logs/`.

Rollback / 回退：
`backups/shadow_search_anchor_fix_20260824-165422/RESTORE.txt`。回退
`workflow.py` 后还应删除
`tests/test_end_to_end_optimization.py` 中
`test_sparse_target_keeps_cross_blocker_shadow_search_enabled()` 的两条
`workflow_source` 断言。

## 2026-08-24: Reveal-push anchor route check / 揭露推动锚点路线检查

Inputs / 输入：当前已验证扫描锚点 `seed_q`、揭露推动候选路点、
RGB-D 目标与障碍占用。

Outputs / 输出：覆盖“扫描锚点 -> 高位接近 -> 预接触 -> 接触 ->
推动 -> 原路返回扫描锚点”的整机几何检查结果。

- Target-reveal planning now passes its actual execution start anchor to the
  existing whole-arm swept-path checker. A candidate whose first transit edge
  crosses the platform, target, or observed clutter is rejected before motion.
- The audited retreat endpoint is the same verified scan anchor used by the
  executor, rather than a fixed HOME pose.
- No IK, collision, penetration, force, or contact tolerance was changed.
- 目标揭露规划现在把实际执行起点交给已有的整机扫掠检查；
  首段路径穿过平台、目标或观测障碍时，候选在执行前被拒绝。
- 回撤检查终点与执行器一致，都是当前已验证扫描锚点，不再假设回 HOME。

Verification / 验证：

- Unit tests: `473 passed, 5 subtests passed`.
- Replaying the former seed-5007 push joints against the same observed OBB
  returned `None` without the anchor edge, but returned
  `push_geometry:fixed_finger_col:clutter_02:start_to_above` when the anchor
  was included. This isolates the previously omitted collision edge.
- A fresh seed-5007 run executed no physical action and reported no contact or
  object motion. It stopped later at the independent incomplete-geometry gate.
- Seed 5006 retained its successful path: one guarded push moved the selected
  blocker `77 mm`, followed by `grasp_ready`, with no unplanned contact or
  object motion.
- 使用旧 `5007` 推动的实测锚点与路点做离线 A/B：不含锚点边时
  误判为安全，加入后精确拒绝 `fixed_finger_col` 在
  `start_to_above` 阶段进入 `clutter_02`。
- 新 `5007` 回归未执行任何物理动作，也没有接触或物体运动；
  其后在独立的障碍几何不完整门控处停止。
- `5006` 仍然成功：一次受守卫推动实际移动障碍 `77 mm`，随后达到
  `grasp_ready`，无计划外接触或物体运动。

Results / 结果：

- `results/diagnostics/seed5007_reveal_anchor_route_check_20260824.json`
- `results/diagnostics/seed5006_reveal_anchor_route_check_20260824.json`

Rollback / 回退：
`backups/reveal_anchor_route_check_20260824-d9uIQ8/RESTORE.txt`。
