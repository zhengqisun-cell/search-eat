# Pre-push Blocker Geometry Refinement / 推动前障碍几何补扫

## Purpose / 目的

When a selected blocker has only narrow-angle RGB-D evidence and push planning
fails before physical execution, the workflow performs one targeted rescan of
that blocker and replans once. This avoids treating a coarse incidental scan as
complete push geometry.

当被选障碍只有小角度的 RGB-D 证据，且推动在物理执行前规划失败时，
工作流会对该障碍执行一次定向补扫，然后只重新规划一次。这可避免把环境
扫描时顺带获得的粗略点云误当成完整的推动几何。

## Trigger And Budget / 触发与预算

- The failure must be planning-only: no push or relocation has occurred.
- The blocker needs insufficient source-view count, angular diversity, or
  consistent raw/robust extents.
- At most one refinement request is allowed per blocker and at most two safe
  views are captured.
- Switching from a planning-failed blocker to another blocker requires one
  targeted geometry verification before any push or relocation. Existing
  multi-view points are retained and the targeted RGB-D views are fused into
  them. If geometry remains insufficient, that blocker is skipped without
  physical contact.
- Verification results are stored per blocker for the current scene epoch, so
  checking a later blocker does not erase an earlier result. The online cache
  is cleared after any physical scene change; the audit history is retained.
- If refinement is unavailable or still insufficient, the existing fallback
  and alternate-blocker flow remains in control.

- 只有“纯规划失败”才触发：尚未发生推动或搬移。
- 障碍的来源视角数、观测方位跨度或 raw/robust 尺寸一致性不足。
- 每个障碍最多请求一次，每次最多采集两个通过整机安全检查的视角。
- 首选障碍规划失败后，若切换到另一个障碍，任何推动或搬移之前都必须
  做一次定向几何验证。旧的多视角点云会保留，新 RGB-D 点云与之融合。
  如果补扫后几何仍不充分，则不发生物理接触，直接跳过该障碍。
- 验证结果在当前场景 epoch 内按障碍分别保存，验证后一个障碍不会覆盖
  前一个的结果。任何物理场景变化都会清空在线缓存，但完整审计历史仍保留。
- 补扫不可用或仍不充分时，继续使用现有回退与替代障碍流程。

## Inputs And Outputs / 输入与输出

Inputs are fused observed occupancy, source camera poses, current robot state,
visited qposes, and planning failure diagnostics. Candidate views are derived
from the observed XY OBB axes and ranked by angular novelty.

输入是融合后的观测占用、来源相机位姿、当前机器人状态、已访问 qpose 和规划
失败诊断。候选视角由观测 XY OBB 的主轴生成，并按观测角度新颖度排序。

The result JSON records:

- before/after source views, angular span, confidence and extent consistency;
- every candidate route and its rejection evidence;
- captured views and whether geometry became sufficient;
- an offline observed-versus-true OBB audit for position, size and yaw.

结果 JSON 记录：补扫前后的视角数、方位跨度、置信度和尺寸一致性；
所有候选路线与拒绝证据；实际采集视角；以及观测 OBB 与真实障碍在位置、
尺寸和平面旋转角上的离线差异。

## Voxel-balanced OBB Correction / 体素均衡 OBB 修正

The first diagnosis showed that old points were retained but numerically
overwhelmed by a dense top-down view. Occupancy construction now performs a
global voxel union before robust statistics, so each spatial voxel contributes
one vote. XY orientation and extents use the minimum-area rectangle of the
observed voxel convex hull. The lower Z bound is anchored to the platform only
when measured RGB-D points already reach within two voxels of that support.

首次诊断证明旧点云并未丢失，但会被密集顶视图在数值上淹没。现在会先对
全部视角构建全局体素并集，每个空间体素只投一票。XY 方向和尺寸由观测体素
凸包的最小面积矩形给出。只有 RGB-D 点已到达支撑面两个体素以内时，才将
Z 下界锚定到平台，不会为悬空物体虚构底面。

New comparison / 新对比：

- `results/diagnostics/seed5006_obb_cloud_compare_voxel_balanced/clutter00_before_after.html`
- `results/diagnostics/seed5006_obb_cloud_compare_voxel_balanced/clutter00_before_after.png`
- `results/diagnostics/seed5006_obb_cloud_compare_voxel_balanced/clutter00_before_after_metrics.json`

| Metric / 指标 | Before targeted rescan / 补扫前 | After targeted rescan / 补扫后 |
| --- | ---: | ---: |
| Center error / 中心误差 | 1.35 mm | 1.06 mm |
| Size-vector error / 尺寸向量误差 | 1.26 mm | 0.96 mm |
| Yaw error / 航向误差 | 1.00 deg | 0.06 deg |

In the controlled seed 5006 run, the corrected geometry also changed the
post-refinement push from unavailable to a completed 35 mm push with about
1 mm lateral drift. The diagnostic run was intentionally stopped during a
later unrelated planning cycle after the comparison snapshots were saved.

在受控 seed 5006 运行中，修正后的几何还使补扫后推动从“不可用”变为完成
35 mm 推动，侧向漂移约 1 mm。对比快照保存后，诊断运行在后续无关长规划阶段
被有意中止。

## Information Boundary / 信息边界

MuJoCo object pose and geom size are read only by
`offline_observed_obb_audit()` after a scan snapshot is complete. They are
written to result diagnostics with `truth_usage=offline_audit_only` and are not
passed into view generation, route safety, occupancy fusion, push-face choice,
or push planning.

MuJoCo 物体位姿和 geom 尺寸只由 `offline_observed_obb_audit()` 在一次扫描快照
完成后读取。它们以 `truth_usage=offline_audit_only` 写入诊断结果，不会进入
视角生成、路线安全、占用融合、推面选择或推动规划。

## Seed 5006 Result / Seed 5006 结果

Controlled regression result:
`results/diagnostics/seed5006_prepush_blocker_refinement_audit.json`

- `clutter_00` source views: `3 -> 5`.
- Angular span: `23.13 deg -> 99.88 deg`.
- The first targeted view exposed `359` real target points.
- Push IK changed from zero feasible solutions to two feasible solutions; the
  remaining rejection became an explicit `3.7-4.5 mm` observed root-contact
  intrusion plus unavailable workspace exits.
- Yaw error improved from `0.96 deg` to `0.26 deg`.
- Center error changed from `5.86 mm` to `15.01 mm`; size-vector error changed
  from `13.09 mm` to `31.36 mm` because the post-scan robust vertical range was
  still incomplete. The geometry therefore correctly remained insufficient.

- `clutter_00` 来源视角：`3 -> 5`。
- 观测方位跨度：`23.13° -> 99.88°`。
- 第一个定向视角获得了 `359` 个真实目标点。
- 推动 IK 从零个可行解变为两个；剩余失败被定位为爪根路径对观测障碍
  产生 `3.7-4.5 mm` 侵入，以及其他方向无法退出目标工作区。
- 平面旋转误差从 `0.96°` 降到 `0.26°`。
- 中心误差从 `5.86 mm` 变为 `15.01 mm`，尺寸向量误差从 `13.09 mm` 变为
  `31.36 mm`。原因是补扫后的 robust 垂直范围仍不完整，因此系统没有把该几何
  误判为“已充分”。

## Rollback / 回退

See `backups/prepush_blocker_refinement_20260805-164249/README.md`.
见 `backups/prepush_blocker_refinement_20260805-164249/README.md`。

## Sparse-target Handoff And Root Standoff / 稀疏目标交接与爪根外退

The clearing workflow now keeps using `search_reveal_push` until the target
meets the shared observation gate: at least 700 real target points and at
least 70% observed surface. A sparse but localized cloud still protects the
target keep-out region, but it no longer turns a distant shadow blocker into a
zero-distance target-workspace push.

清障工作流现在会持续使用 `search_reveal_push`，直到目标达到统一观测门槛：
至少 700 个真实目标点并观测到至少 70% 表面。稀疏但已定位的点云仍用于保护
目标区域，但不会再把远处的阴影障碍错误转换成零行程的目标工作区推动。

Fixed-root contact planning also starts 1 mm farther upstream of the observed
face. The command travel receives the same 1 mm compensation, so the final
planned endpoint is unchanged and the 2 mm collision tolerance is not relaxed.

固定爪根接触规划还会从观测推面上游额外外退 1 mm；指令行程同步增加 1 mm，
因此最终规划终点不变，2 mm 碰撞门限也没有放宽。

Seed 5006 verification:
`results/diagnostics/seed5006_search_reveal_root_standoff_exposure.json`

- The 584-point target remained in shadow-reveal mode.
- `clutter_00` completed a 35 mm search push; measured travel was 35.1 mm,
  lateral drift was 1.0 mm, and peak push force was 1.93 N.
- The rescan reached 1,427 target points and 83.6% observed surface, then
  correctly switched to target-workspace clearing.
- The later workspace push remained unavailable because the stationary-lag
  swept guard rejected the shove segment. This is a separate follow-up and was
  not bypassed by changing collision tolerances.

- 584 点目标保持在阴影揭露模式。
- `clutter_00` 完成 35 mm 搜索推动；实测 35.1 mm，侧漂 1.0 mm，推动峰值
  1.93 N。
- 重扫获得 1,427 个目标点和 83.6% 观测表面，随后正确切换到目标工作区清障。
- 后续工作区推动仍被静止滞后扫掠守卫拒绝。这是独立后续问题，本次没有通过
  放宽碰撞门限绕过它。

## 3D OBB Diagnosis / 3D OBB 诊断

Artifacts / 产物：

- Interactive comparison / 可交互对比：
  `results/diagnostics/seed5006_obb_cloud_compare/clutter00_before_after.html`
- Static comparison / 静态对比：
  `results/diagnostics/seed5006_obb_cloud_compare/clutter00_before_after.png`
- Numeric comparison / 数值对比：
  `results/diagnostics/seed5006_obb_cloud_compare/clutter00_before_after_metrics.json`

The rescan increased raw samples from 3,693 to 22,894, but 89.1% of the new
fused cloud lay near the top surface. Only 7.1% remained at or below the true
object center. Because robust Z currently uses unweighted per-point 5th/95th
percentiles, the dense top samples raised the lower robust Z bound from about
56.7 mm to 79.9 mm. This explains nearly all of the post-rescan center and
height error. The object did not move.

补扫使原始点从 3,693 增加到 22,894，但融合点云中有 89.1% 集中在顶面
附近，位于真值中心或其下方的点只剩 7.1%。当前 robust Z 直接对未加权的
单点取 5%/95% 分位数，因此密集顶面点把 robust Z 下界从约 56.7 mm 抬高到
79.9 mm。这几乎完全解释了补扫后的中心和高度误差；障碍本身并未移动。

## Continuous Low-Support Lag / 低支撑比连续滞后

`bounded_push_lag_limit()` no longer maps every blocker below the `0.45`
support-ratio threshold to an unbounded stationary worst case. A confident,
non-uncertain observation now remains inside the existing `8-18 mm` finite lag
band. The blocker is still marked `push_stable=False`, so tipping-risk action
selection and the cautious execution profile are unchanged.

`bounded_push_lag_limit()` 不再把所有低于 `0.45` 支撑比的障碍
直接映射为“可能全程静止”。当观测置信且不确定性通过时，
现在使用原有 `8-18 mm` 有限滞后区间。障碍仍保留
`push_stable=False`，因此侧翻风险决策和保守执行参数不变。

Seed 5006 verification:
`results/diagnostics/seed5006_continuous_lag_exposure.json`

- The first search push used `bounded_observed_low_support`, planned and moved
  about `35 mm`, drifted laterally about `1 mm`, and peaked at `1.93 N`.
- The rescan recovered 1,427 target points and 83.6% observed surface.
- The second workspace-clear attempt still failed. Fourteen root candidates
  intersected the blocker under the finite lag envelope; the remaining
  candidates failed IK or push-orientation checks. The minimal change therefore
  removed the hard stationary assumption but did not make the full episode
  successful.

- 第一次搜索推动使用 `bounded_observed_low_support`，计划和实际
  位移均约 `35 mm`，侧漂约 `1 mm`，峰值推力 `1.93 N`。
- 重扫后获得 1,427 个目标点和 83.6% 观测表面。
- 第二次工作区清障仍失败：14 个爪根候选在有限滞后包络下与
  障碍相交，其余候选被 IK 或推动姿态检查拒绝。因此这个最小修改
  去掉了过度的静止假设，但未使整个 episode 成功。

Rollback / 回退:
`backups/continuous_push_lag_20260805-183149/README.md`

## Startup-To-Coupled Motion / 启动到同步跟随

The continuous lag interpretation above was superseded by a two-state switch.
Planning permits a stationary blocker only during the first `3 mm` of pusher
travel. Once privileged displacement or observable effort confirms sliding,
`blocker_started_moving` remains true and the blocker is planned as moving
synchronously with the pusher. Failure to confirm motion inside the startup
window causes a guarded stop and retreat.

上述“持续滞后”解释已由两状态开关取代。只在推动器的前 `3 mm`
行程内允许障碍仍静止；仿真位移或可观测电流状态确认滑动后，
`blocker_started_moving` 粘性保持为真，规划只考虑障碍与推动器
同步移动。启动窗口内未确认移动则安全停止并回撤。

Seed 5006 verification:
`results/diagnostics/seed5006_startup_coupled_exposure.json`

- The first 35 mm reveal push completed with
  `blocker_started_moving=True`, 1.0 mm lateral drift, and 1.93 N peak force.
- The second workspace-clear push became plannable, proving that the former
  persistent-lag rejection was removed.
- Execution then stopped during approach, before pushing, because
  `moving_pad_col` touched the platform by approximately `0.006-0.013 mm`.
  No blocker motion occurred. This is a separate platform-approach issue.

- 第一次 35 mm 推动成功，`blocker_started_moving=True`，侧漂
  1.0 mm，峰值推力 1.93 N。
- 第二次工作区推动已能生成方案，证明原有持续滞后误拒绝已解除。
- 但执行在接近阶段尚未推动时中止：`moving_pad_col` 与平台接触约
  `0.006-0.013 mm`。障碍未移动，这是独立的平台接近问题。

Rollback / 回退:
`backups/startup_coupled_push_20260806-155102/README.md`

## Push Approach Platform Clearance / 推动接近平台净空

The second seed-5006 workspace-clear candidate used the fixed-pad fallback and
passed the old seven-point geometry audit, but execution later produced a
`0.006-0.013 mm` `moving_pad_col` contact with the platform. Measured tracking
error stayed below about `0.001 rad`, so this was not the earlier controller
shortcut failure. The planned path itself had essentially zero platform
clearance, and sparse fixed-pad interpolation could miss its lowest pose.

Seed 5006 的第二次工作区清障使用爪尖回退。旧规划只检查 7 个姿态，
因此候选通过；执行时 `moving_pad_col` 随后与平台产生约
`0.006-0.013 mm` 接触。实测跟踪误差始终低于约 `0.001 rad`，所以它不是
此前的控制器走捷径问题，而是规划轨迹本身几乎没有平台净空，且爪尖路径
采样过稀，漏掉了最低点。

The planner now applies two narrow safeguards:

- every push approach mode, including fixed-pad fallback, is sampled so no
  controlled joint changes by more than `0.0125 rad` between checks;
- the calibrated fingertip envelope must remain at least `0.5 mm` above the
  platform throughout the planned approach, shove, and retreat.

规划器现在只增加两项窄范围保护：

- 所有推动接触模式（包括爪尖回退）都会加密采样，使相邻检查之间每个受控
  关节变化不超过 `0.0125 rad`；
- 规划的接近、推动和回撤全程中，标定指尖包络必须至少高于平台 `0.5 mm`。

Runtime collision tolerance remains unchanged: any platform contact still
stops execution. IK thresholds, force limits, motion speed, pad dimensions,
and startup-to-coupled blocker motion are unchanged.

运行时碰撞语义没有放宽：任何平台接触仍会中止。IK 门限、推力上限、
动作速度、夹垫尺寸和“启动到同步跟随”障碍模型均未改变。

The first replay showed that clearance and denser planning samples alone were
not sufficient. Although tracking error stayed near `0.001 rad`, the approach
controller clipped every joint independently toward measured qpos on every
step. The resulting command pose was about `0.153 rad` away from the audited
joint-space line and reproduced the same platform contact. Independent
clipping now runs only after the tracking gate is actually exceeded; normal
commands remain on the planner-audited scalar interpolation.

第一次回放说明，仅增加净空和规划采样还不够。虽然跟踪误差始终约为
`0.001 rad`，接近控制器过去每一步都会把各关节独立裁向实测 qpos，导致
实际命令姿态偏离已审计的关节空间直线约 `0.153 rad`，并再次触发相同平台
接触。现在只有真正超过跟踪门限时才执行逐关节收回；正常命令始终沿规划器
检查过的同步标量插值前进。

Final seed-5006 verification:
`results/diagnostics/seed5006_platform_clearance_reference_path_exposure.json`

- Planning rejected 48 fixed-pad approach samples and 10 shove samples for
  insufficient `moving_pad_col` platform clearance before selecting a route.
- The selected second approach completed with no platform contact. It paused
  2,643 simulation steps under the existing 1 mrad tracking gate instead of
  deforming the reference path.
- The following precontact phase stopped on a separate contact:
  `fixed_root_col` touched the selected blocker by about `0.001 mm`. The blocker
  moved only about `0.004 mm`; guarded retreat and RGB-D rescan both completed.
- The episode finally returned `clear_action_unavailable` because the contacted
  route entered cooldown and the remaining direction failed IK. No platform
  contact recurred.

最终 seed 5006 验证：

- 规划器在选出路径前，因 `moving_pad_col` 平台净空不足拒绝了 48 个爪尖
  接近采样和 10 个推动采样。
- 第二次接近阶段完整通过且没有平台接触；现有 1 mrad 跟踪门控让整条参考
  轨迹暂停等待了 2643 个仿真步，而没有再掰弯轨迹。
- 随后的预接触阶段被另一类接触中止：`fixed_root_col` 与所选障碍轻触约
  `0.001 mm`。障碍只移动约 `0.004 mm`，受守卫回撤和 RGB-D 重扫均成功。
- 最终因该路线进入冷却、另一方向 IK 不可达而返回
  `clear_action_unavailable`；平台接触没有再次出现。

## Fixed-Pad Dual-Root Precontact / 爪尖推动双爪根预接触

The seed-5006 replay exposed a policy asymmetry rather than a new trajectory
failure. Single-blocker fixed-pad precontact already allowed a bounded `2 mm`
graze for `moving_root_col`, but rejected `fixed_root_col` at only `0.001 mm`.
For a tall blocker, either root can become the passive shallow-contact surface
while the pad remains the declared pusher. Both roots now share the existing
`2 mm` bound during fixed-pad precontact against the selected blocker only.

Seed 5006 的回放暴露的是规则不对称，而不是新的轨迹错误。单障碍爪尖推动
预接触原本允许 `moving_root_col` 在 `2 mm` 内浅触，却会在
`fixed_root_col` 仅接触 `0.001 mm` 时中止。推动较高障碍时，任一爪根都
可能成为被动浅接触面，而爪尖仍是声明推面。现在两个爪根在爪尖预接触阶段
共用现有 `2 mm` 上限，且只允许接触当前选定障碍。

The target, platform, unrelated blockers, multi-blocker pushes, and any root
penetration deeper than `2 mm` remain hard stops. Planning and execution use
the same bound.

目标、平台、其它障碍、成组推动以及超过 `2 mm` 的爪根接触仍是硬中止；
规划与执行使用同一门限。

Rollback / 回退：
`backups/fixed_pad_dual_root_precontact_20260806-161747/README.md`

Seed 5006 verification:
`results/diagnostics/seed5006_dual_root_precontact_exposure.json`

- Both fixed-pad approaches and precontact phases completed without a root
  contact abort, confirming the bounded dual-root policy is active.
- The following pushes moved the blocker about `12 mm` and `9 mm`, with roughly
  `1 mm` lateral drift each, but stopped as `planned_contact_unconfirmed` because
  the declared pad did not touch while a root supplied the physical load.
- The target-to-blocker workspace distance increased from about `18 mm` to
  `32 mm`; the `48 mm` clearance target was not reached before the three-action
  budget expired. Final result: `target_workspace_not_clear`.

Seed 5006 验证：

- 两次爪尖接近和预接触均完成，没有再因爪根轻触中止，证明双爪根有界
  容差已经生效。
- 随后两次推动分别使障碍移动约 `12 mm` 和 `9 mm`，侧漂均约 `1 mm`；
  但由于声明的爪尖没有接触、实际载荷由爪根承担，系统以
  `planned_contact_unconfirmed` 提前停止。
- 目标到障碍的工作区距离从约 `18 mm` 增至 `32 mm`，三次动作预算耗尽前
  未达到 `48 mm`，最终结果为 `target_workspace_not_clear`。

This leaves a separate policy decision: whether a root contact plus confirmed
blocker motion should count as an auxiliary planned contact during a large
fixed-pad fallback. That semantic has not been changed here.

仍有一个独立策略问题：大型障碍爪尖回退时，是否应把“爪根接触且障碍已
确认移动”视为辅助计划接触。本次没有改动这一语义。

Rollback / 回退:
`backups/push_approach_platform_clearance_20260806-160155/README.md`
# 2026-08-06: Large-blocker auxiliary root contact / 大障碍爪根辅助接触

- A single large blocker that falls back to `fixed_pad` may load through
  `fixed_root_col` or `moving_root_col` before the pad touches. These roots are
  now eligible only as an auxiliary confirmation path.
- Root contact alone remains insufficient. Privileged execution must also
  confirm motion of the selected blocker before the planned contact gate opens.
- Platform, target, unrelated clutter, grouped pushes, the 2 mm root envelope,
  force limits, IK checks, and motion guards are unchanged.
- 单个大型障碍回退到 `fixed_pad` 后，可能先由两个爪根之一传力。现在仅把
  它们作为辅助确认路径；爪根接触本身仍不够，必须同时确认当前障碍已经
  移动。平台、目标、其它障碍、组合推动、2 mm 容差、限力、IK 与运动守卫
  均未放宽。
- Seed 5006 validation: the second push used `fixed_root -> fixed_pad`, confirmed
  contact through `auxiliary_root_contact_with_motion`, moved the blocker
  `44.3 mm` for a planned `45 mm`, and exposed `1700` target points with
  `83.3%` observed surface. The final result was `grasp_ready`; lateral drift
  was `4.18 mm`, below the `5 mm` episode limit.
- Seed 5006 验证：第二次推动采用 `fixed_root -> fixed_pad`，通过
  `auxiliary_root_contact_with_motion` 确认传力；计划 `45 mm`、实际移动
  `44.3 mm`，最终得到 `1700` 个目标点和 `83.3%` 观测表面，结果为
  `grasp_ready`。横向漂移 `4.18 mm`，低于回合 `5 mm` 上限。

## Measured-path tracking hysteresis / 实测路径跟踪滞回

The scan and push path followers previously clipped an over-leading command to
exactly the 1 mrad acceptance gate. Floating-point and servo settling could
leave the measured error at `1.000344 mrad`, so the route never re-entered the
gate and timed out after 251 consecutive waits. The hard gate remains 1 mrad;
recovery now pulls command lead to 80% of the gate and resumes below 90%.

扫描和推动路径执行器过去会把超前指令恰好裁到 1 毫弧度接受门限。
浮点误差和伺服稳态可能使实测误差停在 `1.000344 mrad`，因而连续
等待 251 步后超时。现在硬门限仍为 1 毫弧度；恢复时将指令超前量
拉回到门限的 80%，并在误差低于 90% 后才继续路径。碰撞、IK、推力、
接触和运动包络均未放宽。

Rollback / 回退：
`backups/path_tracking_hysteresis_20260806-165132/README.md`

### Regression evidence / 回归证据

All `323` tests pass. Four exposure-only three-blocker runs produced no
`path_tracking_timeout`; temporary overshoot was paused and recovered instead
of advancing the reference path.

`323` 项测试全部通过。4 次三障碍无抓取回归都没有出现
`path_tracking_timeout`；短暂超差时系统暂停参考路径并恢复，而不是继续
向前发送路点。

- Seed 5006: `grasp_ready`; two pushes; `1679` target points; `83.3%`
  observed surface; `83.2%` coverage before the first physical action.
- Seed 5007: failed as `clear_action_interrupted_without_safe_rescan` after
  the preferred blocker had no reachable root/pad push and an alternate
  blocker's precontact triggered an unauthorized-contact abort. Coverage was
  `80.9%`; this was not a tracking timeout.
- Seed 5008: `grasp_ready`; one `84 mm` push with negligible lateral drift;
  `942` target points; `93.1%` observed surface; `87.8%` pre-action coverage.
- Seed 5009: failed as `blocker_geometry_refinement_required`; the preferred
  blocker had no safe reveal push and the alternate blocker requested another
  geometry refinement after the workflow's bounded refinement opportunity.
  Coverage was `82.7%`; this was not a tracking timeout.

Result files / 结果文件：

- `results/diagnostics/seed5006_tracking_hysteresis_exposure.json`
- `results/diagnostics/seed5007_tracking_hysteresis_exposure.json`
- `results/diagnostics/seed5008_tracking_hysteresis_exposure.json`
- `results/diagnostics/seed5009_tracking_hysteresis_exposure.json`
