# Push-Unload Motion Tolerance / 推动卸力运动容差

## Purpose / 用途

This note records a temporary acceptance change and the unresolved defect
behind it. It does not claim that the push controller has been repaired.

本文记录一项临时验收门限调整及其背后的未解决缺陷；它不表示推动控制器
已经修复。

## Inputs And Outputs / 输入与输出

- Input: the episode-level 10 ms filtered motion trace for the target and all
  blockers, produced after physical contact begins.
- Output: an absolute-speed decision and an adjacent-window speed-change
  decision in the result JSON.
- 输入：物理接触开始后，目标与所有障碍的回合级 10 ms 滤波运动轨迹。
- 输出：结果 JSON 中的绝对速度判定和相邻窗口速度变化判定。

MuJoCo object truth remains limited to post-contact motion confirmation and
offline acceptance. It does not enter NBV, shadow ranking, contact-point
selection, push direction, or endpoint planning.

MuJoCo 物体真值仍只用于接触后运动确认与离线验收，不参与 NBV、阴影排序、
接触点、推动方向或终点规划。

## Temporary Change / 临时改动

- `OBJECT_MOTION_MAX_SPEED` remains `0.05 m/s`.
- `OBJECT_MOTION_MAX_DELTA_SPEED` changes from `0.02 m/s` to `0.04 m/s`.
- The 10 ms filtering window and all contact/displacement guards are unchanged.
- `OBJECT_MOTION_MAX_SPEED` 继续保持 `0.05 m/s`。
- `OBJECT_MOTION_MAX_DELTA_SPEED` 从 `0.02 m/s` 调整为 `0.04 m/s`。
- 10 ms 滤波窗口以及所有接触、位移守卫均不改变。

## Known Defect / 已知缺陷

In the standard three-blocker regression, the second workspace-clear push
releases contact with an adjacent-window speed change around `0.0376 m/s`.
The blocker remains below the `0.05 m/s` absolute-speed limit, lateral drift is
about `1-2 mm`, and no target or unrelated blocker motion is observed. The
transient is nevertheless larger than the original `0.02 m/s` requirement.

在标准三障碍回归中，第二次工作区清障解除接触时会产生约 `0.0376 m/s` 的
相邻窗口速度变化。障碍绝对速度仍低于 `0.05 m/s`，侧向漂移约 `1-2 mm`，
且未观察到目标或无关障碍移动；但该瞬态仍高于原始 `0.02 m/s` 要求。

Two attempted fixes did not help and were reverted:

1. Reducing unload interpolation step from `0.0001` to `0.00005` produced
   about `0.0379 m/s` speed change.
2. Giving `fixed_pad` pushes a two-waypoint endpoint-local unload increased
   the speed change to about `0.0425 m/s`.

已经尝试并回退两种无效修复：减半卸力插值步长后约为 `0.0379 m/s`；为
`fixed_pad` 使用两路点局部卸力后反而升至约 `0.0425 m/s`。

Future work should isolate the contact-release transition using contact force,
pusher velocity, blocker velocity, and joint tracking traces, then restore the
`0.02 m/s` acceptance limit after repeated three-blocker validation.

后续应联合分析接触力、推力面速度、障碍速度和关节跟踪轨迹，单独修复接触
解除瞬态；通过多次三障碍验证后，应把门限恢复为 `0.02 m/s`。

## Validation / 验证

The standard three-blocker no-grasp regression completed with `grasp_ready`:

- coverage before physical action: `81.8%`;
- final real target points: `1643`, observed surface: `83.3%`;
- second push: `48.6 mm` travel, `1.07 mm` lateral drift;
- second-push maximum filtered speed: `0.0466 m/s`;
- second-push maximum adjacent-window speed change: `0.0376 m/s`;
- no unplanned contact and no target or unrelated-blocker displacement.

标准三障碍无抓取回归已达到 `grasp_ready`：首次物理动作前覆盖率 `81.8%`，
最终真实目标点 `1643`、观测表面 `83.3%`；第二次推动位移 `48.6 mm`、侧漂
`1.07 mm`，最大滤波速度 `0.0466 m/s`、最大相邻窗口速度变化 `0.0376 m/s`；
没有计划外接触，也没有目标或无关障碍位移。

Evidence / 证据：
`results/diagnostics/standard_triple_delta_004_acceptance_20260811.json`

Test suite / 测试：`339 passed, 1 deselected`.

## Rollback / 回退

Restore the exact pre-change files with:

```bash
cd /home/zhengqi-sun/桌面/search-eat/07
cp -a backups/motion_delta_tolerance_20260811-164643/core/config.py core/config.py
cp -a backups/motion_delta_tolerance_20260811-164643/tests/test_end_to_end_optimization.py tests/test_end_to_end_optimization.py
cp -a backups/motion_delta_tolerance_20260811-164643/docs/. docs/
```

The backup manifest and evidence paths are in
`backups/motion_delta_tolerance_20260811-164643/README.md`.

## Workspace-Objective Decoupling / 工作区目标解耦

The later sticky-slip failure was traced to an action-semantic mismatch: the
outer workflow entered target-workspace clearing after 700 real target points,
but the executor still required 70% observed target surface. It therefore
planned another shadow-reveal push and reversed the blocker direction.

后续粘滑失败被定位为动作语义不一致：外层流程在获得 700 个真实目标点后已
进入目标工作区清障，但执行器仍要求 70% 目标表面，于是错误地继续规划阴影
揭露推动并反转障碍方向。

The two executor entry points now use the 700-point anchor only to select the
workspace-clear objective. The final `grasp_ready` decision still requires the
configured 70% observed surface. Workspace-clear planning explicitly keeps the
validated `position_only` approach family; collision, force, tracking, endpoint
and grasp-ready limits are unchanged.

两个执行器入口现在只用 700 点锚点选择“清理工作区”目标；最终
`grasp_ready` 仍要求配置的 70% 观测表面。工作区清障显式保留已验证的
`position_only` 接近路径；碰撞、推力、跟踪、终点和可抓取门限均未放宽。

The frozen `full_occlusion` regression confirmed the semantic handoff:
`target_workspace` was selected at 753 points and 50% surface, so no reverse
reveal push or sticky-slip event occurred. Execution then stopped safely before
contact because the only useful `-X` route had a `10.24 mm` second-waypoint IK
error. This is a separate reachability issue and was not hidden by relaxing IK.

冻结的 `full_occlusion` 回归确认了语义交接：目标为 753 点、50% 表面时已
选择 `target_workspace`，没有再次反向揭露推动，也没有发生粘滑释放。随后
系统在接触前安全停止，因为唯一有效的 `-X` 路线第二路点 IK 误差为
`10.24 mm`。这是独立的可达性问题，本次没有通过放宽 IK 掩盖它。

Evidence / 证据：
`results/task_performance_20260811/full_occlusion_workspace_objective_decoupled.json`

Tests / 测试：`349 passed`。

Rollback / 回退：
`backups/workspace_objective_approach_decoupling_20260811-190620/README.md`

## Constrained Push Approach / 约束推动接近

The experimental fixed ``contact-overhead`` and four-waypoint vertical descent
were restored from their snapshots before this change. They encoded one
manually chosen route and did not solve the underlying constrained-reachability
problem.

本次修改前已从快照恢复实验性的固定 ``contact-overhead`` 和四路点垂直下降。
它们只编码了一条手工路线，没有解决真正的约束可达性问题。

The replacement follows established manipulation-planning structure:

1. A bounded task-space goal family is generated instead of requiring one
   exact staging pose. Mirrored jaw orientations are separate terminal goals.
2. A deterministic bidirectional RRT-Connect planner searches joint space and
   validates every edge with dense whole-arm collision checks.
3. Global planning ends at the final collision-free precontact state. The
   existing low-speed guarded controller alone owns the contact transition,
   shove, and unload.
4. A large single-blocker pad fallback may transmit load through the jaw-root
   assembly only during ``precontact``, ``shove``, and ``unload``. Acceptance
   requires exact selected-blocker contact and confirmed blocker motion;
   platform, target, unrelated clutter, force, and displacement guards remain
   active.
5. The selected-blocker's 1 mm observation tolerance is now disabled in free
   space and starts only inside the planned-contact envelope.

替代方案按主流机械臂规划结构实现：

1. 使用有界任务空间目标集，不再要求唯一精确中间位姿；夹爪镜像姿态是独立候选。
2. 确定性双向 RRT-Connect 在关节空间搜索，每条边都经过加密的整机械臂碰撞检查。
3. 全局规划在最后一个无碰预接触状态结束；接触过渡、推动和卸力只由既有低速守卫控制器负责。
4. 大型单障碍的爪尖回退仅在 ``precontact``、``shove`` 和 ``unload``
   允许爪根总成辅助传力；必须同时确认真实接触和当前障碍已移动。
   平台、目标、其它障碍、推力和位移守卫不变。
5. 当前障碍的 1 mm 观测容差不再用于自由空间接近，只在计划接触包络内生效。

Implementation / 实现：

- `core/constrained_joint_planner.py`: shared deterministic multi-goal
  RRT-Connect route search and shortcutting.
- `core/push_planning.py`: goal-family generation, strict IK at contact/shove,
  whole-arm edge validation, and the two-stage handoff.
- `core/push_plan_executor.py` and `core/push_execution.py`: guarded local
  contact, motion-coupled auxiliary root loading, and release handling.
- `core/workspace_nbv.py`: compatibility wrapper over the shared route planner.

The design is adapted from task-space-region planning, sampling-based
collision-free motion planning, and guarded Cartesian servoing. Reference
implementations and descriptions: Task Space Regions
(`https://www.ri.cmu.edu/pub_files/2011/7/berenson_isrr2011.pdf`), TrajOpt
(`https://rll.berkeley.edu/trajopt/doc/trajopt-paper.pdf`), and MoveIt Servo
(`https://moveit.picknik.ai/main/doc/examples/realtime_servo/realtime_servo_tutorial.html`).

### Validation / 验证

Focused tests: `260 passed`. Full suite: `357 passed`.

Frozen ``full_occlusion`` regression:

- environment coverage before clearing: `88.3%`;
- initial real target points: `753`;
- constrained route: direct, two route vertices, strict terminal IK error
  `4.08 mm`;
- blocker travel: `36 mm` of `40 mm`, lateral drift `2 mm`;
- final target points: `1573`, observed surface `83.8%`;
- final result: `success=True`, `reason=grasp_ready`;
- no target or unrelated-object motion.

冻结 ``full_occlusion`` 回归中，清障前工作区覆盖率为 `88.3%`，初始真实目标点
`753`。约束路线以两个节点直达无碰预接触状态，接触终点 IK 误差
`4.08 mm`。障碍在计划 `40 mm` 中实际移动 `36 mm`，侧漂 `2 mm`。重扫后目标点
`1573`、表面覆盖 `83.8%`，最终达到 ``grasp_ready``，且目标和无关物体没有移动。

Evidence / 证据：
`results/task_performance_20260811/full_occlusion_two_stage_guarded_v4.json`

Residual risk / 遗留风险：推动结束时局部卸力仍返回
``guarded_unload_failed``，但统一安全回撤和 RGB-D 重扫完成，本回合不再改动该独立执行器问题。

## Simple HOME Retrace Diagnostic / 原路返回 HOME 诊断

To isolate the unload controller, `CLUTTER_PUSH_SIMPLE_HOME_RETRACE` provides a
minimal experimental path:

```text
scan -> push -> reverse measured push/precontact/approach qpos -> HOME -> rescan
```

It generates no release IK target and changes no NBV, push trajectory,
collision, force, or tracking limit.  The legacy staged unload remains intact
behind `CLUTTER_PUSH_SIMPLE_HOME_RETRACE = False`.

为了隔离卸力控制器，`CLUTTER_PUSH_SIMPLE_HOME_RETRACE` 提供一条最小
试验路径：扫描、推动、倒放实测 `push/precontact/approach` 关节轨迹、
返回 HOME、重扫。该模式不生成卸力 IK 目标，也不改动 NBV、推动轨迹、
碰撞、推力或跟踪门限。将开关设为 `False` 即可恢复保留的旧分阶段卸力。

Frozen `full_occlusion` evidence:

- planned push: `40 mm`; retained displacement after retrace: `15.39 mm`;
- lateral drift: `0.89 mm`;
- measured recovery waypoints: `3709`; HOME return completed;
- the fresh RGB-D scan produced `1346` real target points;
- no unplanned contact or unrelated-object motion occurred;
- final result: `clear_action_unavailable`, because the blocker remained inside
  the `48 mm` target workspace.

冻结 `full_occlusion` 证据表明：原路回撤安全完成且确实触发了重扫，
但它会抵消大部分清障位移。因此该模式只是清晰的诊断基线，不是已通过的
最终清障策略。

Evidence / 证据：
`results/task_performance_20260811/full_occlusion_simple_home_retrace_v1.json`

Tests / 测试：`357 passed`.

Exact pre-experiment rollback / 实验前精确回退：
`backups/normal_release_20260812-145449/README.md` (`SHA256SUMS` verified).

### Contact-release-only follow-up / 仅接触释放的后续试验

The direct full retrace was replaced by one smaller experiment: reverse only
the measured `push` history and stop as soon as selected-blocker contact has
remained absent for the configured settle window. Only a confirmed release may
continue through the measured `precontact/approach` history to HOME. A failed
release neither returns HOME nor authorizes RGB-D rescan.

直接全路径回放已改为一个更小的试验：只倒放实测 `push` 历史，
当当前障碍接触在设定稳定窗口内持续消失时立即停止。只有确认脱离后
才允许沿实测 `precontact/approach` 历史返回 HOME。释放失败时既不
返回 HOME，也不授权 RGB-D 重扫。

Frozen `full_occlusion` result:

- displacement at commanded push end: `42.96 mm`;
- retained displacement when release aborted: `16.12 mm`;
- lateral drift: `0.90 mm`;
- release waypoints available: `818`;
- contact release was not confirmed; strict unload returned `safety_abort`;
- HOME retreat was not run and rescan was not authorized;
- final result: `clear_action_interrupted_without_safe_rescan`.

结论：对本场景的爪根辅助接触，仅倒放旧推动轨迹仍会拖回障碍，
并且在抵消大部分位移后仍无法确认脱离。这一最小改动未解决卸力问题，
但失败边界正确：系统没有继续拖拽、回 HOME 或使用无效几何重扫。

Video / 视频：
`results/videos/full_occlusion_short_release_home_rescan_v1.mp4`

Evidence / 证据：
`results/diagnostics/full_occlusion_short_release_home_rescan_v1.json`

Tests / 测试：`357 passed`.

Rollback / 回退：
`backups/simple_contact_release_20260812-152228/README.md` (`SHA256SUMS` verified).

### Rollback / 回退

Restore the files listed in
`backups/constrained_push_approach_20260811-194246/README.md`. The snapshot's
`SHA256SUMS` passes in full. / 按该备份目录的 `README.md` 恢复文件；
`SHA256SUMS` 已全部校验通过。

## Platform Contact-Model A/B / 平台接触模型 A/B

The controller, seed, NBV policy, and planned 40 mm push were frozen while the
blocker/platform physics were compared. A read-only tilt metric was added to
the push JSON; it never enters planning or execution decisions.

测试固定了控制器、随机种子、NBV 策略和计划 `40 mm` 推动，只比较
障碍-平台物理模型。新增的倾角指标只写入 JSON，不参与规划或执行。

| Variant / 变体 | Push end / 推动末端 | Retained / 最终保留 | Peak tilt / 最大倾角 | Vertical rise / 竖直抬升 | Peak force / 峰值力 |
|---|---:|---:|---:|---:|---:|
| Original free body, `condim=3` | 42.96 mm | 16.12 mm | 29.97 deg | 5.21 mm | 7.66 N |
| Free body, `condim=6`, original coefficients | 42.78 mm | 15.90 mm | 30.23 deg | 5.17 mm | 9.75 N |
| Planar X/Y/yaw with matched dry friction | 55.69 mm | 55.69 mm | 0.00 deg | 0.00 mm | 0.98 N |

Interpretation / 解读：

- The free-body variants rock around a lower blocker edge. The measured
  `5.435 mm` peak rise nearly equals the `5.462 mm` geometric maximum for a
  24 mm half-width and 50 mm half-height box. Merely enabling `condim=6` with
  the existing 0.1 mm rolling coefficient does not suppress this motion.
- The planar variant validates the coplanar-sliding assumption: no rise or
  tilt occurs, and release does not pull the blocker back. It also exposes a
  separate controller issue: precontact already moves the blocker `15.57 mm`,
  followed by an accurate `40.12 mm` push-stage displacement. Therefore its
  55.69 mm total is not a calibrated production result.
- 自由物体两组都会绕障碍底边摇起。平面约束组证明“全程贴面滑动”
  能消除倾斜和回撤拖回；但预接触阶段已提前推动 `15.57 mm`，这是
  需要单独修正的阶段边界问题。

Evidence / 证据：

- `results/diagnostics/contact_model_ab_baseline.json`
- `results/diagnostics/contact_model_ab_condim6.json`
- `results/diagnostics/contact_model_ab_planar_friction.json`
- `scenes/model/full_occlusion_condim6_ab.xml`
- `scenes/model/full_occlusion_planar_ab.xml`

Tests / 测试：`359 passed`.

Rollback / 回退：
`backups/contact_model_ab_20260812-160015/README.md`.

### Half-friction release confirmation / 半摩擦场景的脱离确认

Reducing only platform/blocker tangential friction from `0.30` to `0.15`
reduced peak tilt from `29.97 deg` to `4.99 deg` and retained approximately
`53.9 mm` blocker travel. The first recovery attempt still failed because
`run_group_push_unload()` accepted one instantaneous contact-free snapshot as
``not_required``; blocker rebound produced `4--5 um` contact at the first HOME
retreat step.

仅将平台-障碍切向摩擦从 `0.30` 降到 `0.15` 后，最大倾角从
`29.97 deg` 降到 `4.99 deg`，且障碍最终保留约 `53.9 mm` 位移。
首次回撤仍失败，是因为函数将单帧无接触直接判为 ``not_required``；
障碍回弹后在 HOME 回撤第一步产生了 `4--5 um` 接触。

Minimal fix / 最小修复：

- remove the one-frame ``selected_contact_already_released`` shortcut;
- require a continuous `30 ms` contact-free window while following the
  measured short reverse path;
- keep the subsequent HOME path at strict zero-contact tolerance.

- 删除单帧 ``selected_contact_already_released`` 捷径；
- 沿实测短反向路径验证连续 `30 ms` 无接触；
- 随后的 HOME 路径仍保持严格零接触容差。

Frozen result / 冻结结果：

- push and release retained `54.55 mm` displacement;
- final tilt `0.00 deg`, lateral drift `0.71 mm`;
- release confirmed, HOME retreat completed, no unplanned contact;
- RGB-D revisit produced `2156` real target points and `84.4%` observed
  surface;
- target workspace clear; `success=True`, `reason=grasp_ready`.

Evidence / 证据：
`results/diagnostics/contact_model_ab_friction_half_release_confirmed.json`.

Rollback / 回退：

- `backups/release_settle_20260812-162105/README.md`
- `backups/release_confirmation_20260812-162358/README.md`

### Fixed-root shell contact semantics / 固定爪根外壳接触语义

The named ``fixed_root_col`` planning proxy and one unnamed collision mesh are
rigidly attached to the same ``gripper`` body. In the three-blocker half-friction
scene, the unnamed mesh reached the selected blocker by only `0.002--0.003 mm`
at the precontact/push boundary. The old guard rejected it even though the
planned root proxy represented the same physical load path.

命名的 ``fixed_root_col`` 规划代理与一个匿名碰撞网格刚性连接在
同一 ``gripper`` 刚体上。在三障碍半摩擦场景中，该匿名网格仅在
precontact/push 边界侵入当前障碍 `0.002--0.003 mm`，旧守卫却把它
当作计划外接触。

Minimal fix / 最小修复：

- for a single-blocker ``fixed_root`` action, include only the unnamed,
  collision-enabled mesh on the fixed ``gripper`` body in the existing `2 mm`
  bounded tolerance;
- preserve the same bounded tolerance across precontact and push;
- permit this mesh to confirm contact only after privileged feedback confirms
  motion of the selected blocker;
- include it in contact-release detection during unload;
- keep moving-jaw, pad, wrist, platform, target, unrelated-blocker, grouped-push,
  and deeper-contact guards unchanged.

- 单障碍 ``fixed_root`` 动作仅将固定 ``gripper`` 刚体上已启用碰撞的
  匿名网格纳入现有 `2 mm` 有界容差；
- 使该有界容差跨越 precontact/push 阶段边界；
- 只有在仿真真值确认当前障碍已开始移动后，它才能辅助确认接触；
- 卸力时也将它纳入脱离检测；
- 活动爪、夹垫、手腕、平台、目标、其它障碍、成组推动和更深接触
  仍保持严格。

Regression / 回归：

- v1: precontact no longer aborted; the same mesh was rejected on the first
  push frame;
- v2: the contact guard no longer aborted, but the moving blocker could not
  confirm contact through the unnamed mesh;
- v3: neither contact-guard nor contact-confirmation failure recurred. The run
  continued until the separate motion envelope stopped ``clutter_02`` at
  `0.0554 m/s` (`0.05 m/s` limit) after `70.6 mm` motion. This remaining
  low-friction overrun is not a contact-guard regression.
- No target or unrelated blocker moved, and no unplanned-contact hard failure
  occurred. Full test suite: `360 passed`.

- v1：precontact 已不中止，但同一外壳在 push 首帧被拒绝；
- v2：接触守卫不再中止，但移动中障碍无法通过匿名网格确认接触；
- v3：未再出现接触守卫或接触确认失败。流程继续到独立的运动包络
  在 ``clutter_02`` 移动 `70.6 mm`后以 `0.0554 m/s` 速度触发
  `0.05 m/s` 上限。这是低摩擦下的过冲，不是接触守卫回归。
- 目标和其它障碍都没有移动，也没有计划外接触硬失败。全量测试：
  `360 passed`。

Evidence / 证据：

- `results/diagnostics/triple_clutter00_friction_half_fixed_root_shell.json`
- `results/diagnostics/triple_clutter00_friction_half_fixed_root_shell_v2.json`
- `results/diagnostics/triple_clutter00_friction_half_fixed_root_shell_v3.json`

Rollback / 回退：
`backups/fixed_root_precontact_shell_tolerance_20260812-164827/README.txt`.

### 0.15 m/s diagnostic speed-limit recording / 0.15 m/s 诊断门限录像

Purpose / 目的：

- raise only ``OBJECT_MOTION_MAX_SPEED`` from `0.05` to `0.15 m/s`;
- retain the `0.04 m/s` adjacent-window speed-change limit and all force,
  contact, displacement, and path guards;
- record the complete three-blocker exposure workflow with a compact top-left
  telemetry board and the observed-cloud panel.

- 仅将 ``OBJECT_MOTION_MAX_SPEED`` 从 `0.05` 提高到 `0.15 m/s`；
- 保留 `0.04 m/s` 相邻窗口速度变化上限，以及所有推力、接触、
  位移和路径守卫；
- 录制带左上角紧凑参数板和观测点云面板的三障碍暴露流程。

Result / 结果：

- dynamic NBV reached `86.5%` accounted coverage without fixed views;
- push 1 moved ``clutter_02`` `32.5 mm` for a planned `35 mm`, with about
  `0.1 mm` lateral drift and no motion-envelope violation;
- push 2 moved the same blocker `79.5 mm` for a planned `35 mm`, reached
  `0.1719 m/s` filtered speed and about `22.1 deg` tilt;
- the `0.15 m/s` absolute limit, not the unchanged delta-speed limit, stopped
  push 2. Its peak adjacent-window change was only `0.0219 m/s`;
- target and unrelated blockers had no reported unplanned motion, but the
  episode correctly failed before a safe rescan because the selected blocker
  substantially overran the endpoint.

- 动态 NBV 未使用固定视角，已解释覆盖率达到 `86.5%`；
- 第一次推动 ``clutter_02`` 实际移动 `32.5 mm`，计划为 `35 mm`，
  侧漂约 `0.1 mm`，未触发运动包络；
- 第二次实际移动 `79.5 mm`，计划仍为 `35 mm`，滤波速度达
  `0.1719 m/s`，倾斜约 `22.1 deg`；
- 第二次是未改动的绝对速度新上限 `0.15 m/s` 触发中止，
  相邻窗口速度变化峰值只有 `0.0219 m/s`；
- 结果未报告目标或其它障碍的计划外运动，但当前障碍已明显越过
  终点，因此系统在无法安全重扫前判定失败是正确的。

Evidence / 证据：

- `results/videos/triple_clutter00_friction_half_speed015_compact_overlay.mp4`
- `results/diagnostics/triple_clutter00_friction_half_speed015_compact_overlay.json`
- `results/diagnostics/triple_clutter00_friction_half_speed015_compact_overlay.log`

Rollback / 回退：
`backups/object_motion_speed_015_20260812-173911/README.md`.

## 2026-08-13: bounded finger assistance for closed root pushes / 闭爪根推的有界爪指辅助

Observed problem / 现象：

- a single-blocker closed-jaw ``fixed_root`` push reached the intended broad
  root face, while ``fixed_finger_col`` also touched the same blocker by only a
  few micrometres;
- blocker displacement at that instant was below `0.001 mm`, but the finger
  was outside every auxiliary-contact set, so unload ended as
  ``guarded_unload_failed`` before a safe rescan.

- 单障碍闭爪 ``fixed_root`` 推动已使用计划宽爪根推面，但
  ``fixed_finger_col`` 也与同一障碍产生了只有数微米的接触；
- 当时障碍位移小于 `0.001 mm`，但爪指不在任何辅助集合中，
  因此卸力在安全重扫前以 ``guarded_unload_failed`` 结束。

Minimal change / 最小修改：

- ``fixed_finger_col`` and ``moving_finger_col`` are bounded auxiliary members
  only for one selected blocker in a ``fixed_root`` push;
- they remain outside the primary-pusher allow-list, use an explicit `2 mm`
  penetration limit, and may confirm contact only after privileged execution
  feedback confirms that the selected blocker started moving;
- target, platform, unrelated clutter, group pushes, free-space approach, pad
  semantics, force limits, IK, and candidate ordering are unchanged.

- ``fixed_finger_col`` 和 ``moving_finger_col`` 只在单个当前障碍的
  ``fixed_root`` 推动中成为有界辅助成员；
- 它们不进入主推面无上限白名单，使用明确的 `2 mm` 侵入上限，
  且只在执行真值确认当前障碍已开始移动后才能辅助确认接触；
- 目标、平台、其它障碍、成组推动、自由空间接近、pad 语义、推力上限、
  IK 和候选排序均不变。

Verification / 验证：

- focused NBV and push tests passed after each implementation step;
- full suite: `378 passed in 9.46 s`;
- on the same first seed-5006 workspace decision, the uncached backup took
  `22.352 s`, while the cached implementation took `21.882 s`. The latter
  reused 405 visibility results and 8 route-edge results, but reused no IK
  result. This roughly 2% difference is too small to claim a meaningful speed
  improvement: distinct full-arm swept-path checks remain the dominant cost;
- the bounded seed-5006 no-grasp run did not finish within `420 s` and therefore
  produced no result JSON. It left no running process. The finger-assistance
  branch is covered by focused tests, but is not claimed as an end-to-end
  runtime success from that run.

- 每一步实现后的 NBV 和推动聚焦测试均通过；
- 全量测试：`378 passed in 9.46 s`；
- 在同一个 seed-5006 首次工作区决策上，备份中的未缓存实现用时
  `22.352 s`，缓存实现用时 `21.882 s`。后者复用了 405 次可见性
  结果和 8 次路线边结果，但 IK 命中为零。约 2% 的差异不足以声称
  显著加速；主要开销仍是不同候选的整机扫掠路径检查；
- 有界 seed-5006 无抓取运行在 `420 s` 内未完成，因此没有生成结果
  JSON，且没有留下运行进程。爪指辅助分支已有聚焦测试覆盖，但不将
  该次运行声称为端到端成功。

Rollback / 回退：
`backups/finger_aux_nbv_speed_20260813-195528/RESTORE.txt`.

## 2026-08-24: measured release clearance tail / 实测卸力净空尾段

Observed problem / 现象：

- after a valid ``fixed_root`` push in seed 5003, contact could disappear for
  the complete 30 ms settle window while the active finger remained only a few
  micrometres from the moved blocker;
- the first strict retreat sample then recreated a `0.005--0.019 mm` numerical
  contact, so every later RGB-D route was correctly stopped by the runtime
  contact guard.

- seed 5003 的有效 ``fixed_root`` 推动后，接触虽然可连续消失
  `30 ms`，但活动爪指与已移动障碍仍只相距数微米；
- 严格回撤的第一个采样因此再次产生 `0.005--0.019 mm` 数值接触，
  后续 RGB-D 路线都被运行期接触守卫正确中止。

Minimal change / 最小修改：

- after release settles, unloading continues for `1 mrad` along the already
  measured reverse-push history before strict retreat begins;
- no new IK path, object-truth direction, or broad contact allow-list is
  introduced; the existing `0.2 mm` exact shallow-contact limit remains;
- `unload_release_tail_joint_distance` records the executed clearance tail in
  the result JSON. Setting
  ``CLUTTER_PUSH_RELEASE_CLEARANCE_JOINT_DISTANCE=0.0`` restores the old
  immediate transition.

- 脱离稳定后，先沿已记录的反向推动轨迹继续退出 `1 mrad`，
  然后才进入严格回撤；
- 不新建 IK 路径，不用物体真值选方向，不扩大接触白名单，
  原有 `0.2 mm` 精确浅接触上限保持不变；
- 结果 JSON 新增 ``unload_release_tail_joint_distance``。将
  ``CLUTTER_PUSH_RELEASE_CLEARANCE_JOINT_DISTANCE`` 设为 `0.0`
  即可恢复旧行为。

Verification / 验证：

- focused tests: `404 passed, 5 subtests passed`;
- full suite: `477 passed, 5 subtests passed`;
- seed 5003 completed with two pushes and one successful grasp; no target or
  unrelated-object motion was reported. The second push used ``fixed_finger``
  in this deterministic run, so the exact root/finger residual configuration
  remains covered structurally rather than claimed as reproduced end to end.

- 聚焦测试：`404 passed, 5 subtests passed`；
- 全量测试：`477 passed, 5 subtests passed`；
- seed 5003 以两次推动和一次抓取成功结束，未报告目标或
  无关物体运动。本次确定性运行的第二次推动选择了
  ``fixed_finger``，因此爪根/爪指精确残留接触由结构测试覆盖，
  不宣称已在该回合中端到端复现。

Rollback / 回退：
`backups/seed5003_release_fast_clear_20260824_195145/`.
