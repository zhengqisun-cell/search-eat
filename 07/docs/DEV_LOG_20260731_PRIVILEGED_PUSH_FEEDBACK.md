# Privileged Push Feedback / 特权推动反馈

## Scope / 范围

This change deliberately isolates the current research question from motor-current
model identification. RGB-D still selects views, blockers, contact faces, push
directions, and travel. Only the low-level MuJoCo push executor uses privileged
truth.

本次修改有意把当前研究问题与电机电流模型辨识分离。视角、障碍、
接触面、推动方向和距离仍由 RGB-D 规划；只有 MuJoCo 底层推动
执行器使用特权真值。

## Inputs / 输入

- selected blocker geom ID and planned pusher geom IDs;
- MuJoCo contact pairs and `mj_contactForce()` normal force;
- selected blocker body position and planned XY push direction;
- planned contact projection, endpoint, lag bound, and safety allow-lists.

- 所选障碍 geom ID 与计划推面 geom ID；
- MuJoCo 接触对与 `mj_contactForce()` 法向力；
- 所选障碍 body 位置与计划 XY 推动方向；
- 计划接触投影、终点、滞后上限和安全白名单。

## Program Flow / 程序流程

1. `push_feedback_mode()` validates `CLUTTER_PUSH_FEEDBACK_MODE` before motion.
2. `simulator_planned_contact()` confirms only the selected blocker/planned
   pusher pair; incidental robot contact cannot confirm the plan.
3. `run_joint_path()` computes true along-axis blocker displacement. At least
   1 mm means sliding is confirmed.
4. `simulator_contact_force_for_audit()` supplies normal force to the explicit
   privileged adapter. Above 4 N the command slows. The hard ceiling is 160 N
   for one blocker and 30 N for an adjacent group.
5. The bounded-lag check aborts if the pusher advances past its confirmation
   line while true blocker motion remains below 1 mm.
6. Near the endpoint, command advance tapers. At the endpoint, the command is
   relaxed until force stays below 95% of the median force sampled during true
   sliding.
7. Unauthorized target, platform, unrelated-blocker, or robot-surface contact
   still causes the existing guarded abort and safe retreat.

1. `push_feedback_mode()` 在动作前校验反馈模式。
2. `simulator_planned_contact()` 只认所选障碍与计划推面的真实接触。
3. `run_joint_path()` 计算障碍沿推动轴的真实位移；达到 1 mm 即确认滑动。
4. 法向力超过 4 N 时减速；单障碍和相邻障碍组的硬上限分别为 160 N 和 30 N。
5. 推面越过滞后确认线但障碍仍未真实移动时，安全中止。
6. 靠近终点时逐步减速；到达后卸力至低于真实滑动力中位数的 95%。
7. 目标、平台、其它障碍或非授权机器人部件接触仍会中止并安全回撤。

## Outputs / 输出

Push results retain the existing result dictionary and add
`push_feedback_mode`. Failure reasons distinguish `push_force_limit`,
`planned_contact_unconfirmed`, `push_motion_unconfirmed`, and unauthorized
contact. Video overlays show the active feedback mode and terminal force target.

推动结果保持原字典契约，新增 `push_feedback_mode`。失败原因可区分
真值力超限、计划接触未确认、真实运动未确认和非授权接触。

## Rollback / 回退

- Runtime-only rollback: set `CLUTTER_PUSH_FEEDBACK_MODE = "observable_effort"`.
- Exact file rollback: follow
  `backups/privileged_push_feedback_20260731-203155/RESTORE.txt` and verify
  `SHA256SUMS`.

- 仅回退运行模式：设为 `observable_effort`。
- 精确文件回退：执行备份目录中 `RESTORE.txt` 并校验 `SHA256SUMS`。

## Regression Record / 回归记录

Command / 命令：

```bash
MUJOCO_GL=egl ./run.sh \
  --case distributed_triple_clutter00_occlusion \
  --no-gui --hold-seconds 0 \
  --stop-after-target-exposed \
  --result-json results/diagnostics/distributed_triple_clutter00_privileged_feedback_20260731.json
```

The first run exposed a phase-contract bug: endpoint unload has no push axis,
but the privileged displacement branch asserted that a projection existed.
The fix restricts true along-axis displacement checks to paths with both
`stop_direction` and `stop_projection`. Approach, unload, and retreat still
retain privileged force and contact guards.

首次运行暴露了一个阶段契约问题：终点卸载没有推动轴，但特权
位移分支错误地要求必须存在投影。现在只有同时提供 `stop_direction`
和 `stop_projection` 的真正推动路径才检查沿轴真实位移；接近、
卸载和回撤仍保留特权限力与接触守卫。

Final observed outcome / 最终观测结果：

- `clutter_02` completed one push with `status=ok`,
  `motion_state=sliding_truth`, and
  `push_feedback_mode=privileged_simulator`.
- Planned travel was 35 mm; true along-axis travel was 63.37 mm, lateral drift
  was 14.06 mm, and peak selected-blocker contact force was 80.20 N.
- The old false `push_effort_limit` did not recur; recorded effort residual was
  zero because it is telemetry-only in this mode.
- The episode later stopped while approaching `clutter_01`. The safety guard
  observed two unplanned `fixed_pad_col` contacts with penetrations of
  0.029 mm and 0.336 mm. No second push was executed.
- Final episode result was
  `clear_action_interrupted_without_safe_rescan`, not a force-observer failure.

- `clutter_02` 的第一次推动成功：`status=ok`、
  `motion_state=sliding_truth`、`push_feedback_mode=privileged_simulator`。
- 计划推动 35 mm，沿轴真实位移 63.37 mm，横向漂移 14.06 mm，
  所选障碍的峰值接触力为 80.20 N。
- 没有再出现旧的误判 `push_effort_limit`；本模式中电机努力量只记录、
  不改变控制。
- 之后接近 `clutter_01` 时，守卫检测到两次未授权
  `fixed_pad_col` 接触，穿透量分别为 0.029 mm 和 0.336 mm，
  因此第二次推动并未开始。
- 整轮最终为 `clear_action_interrupted_without_safe_rescan`，
  它是接近阶段安全守卫中止，不是力/电流观测器失败。

## Current Stop Point / 当前停点

Privileged push feedback is integrated and the false effort-residual abort is
removed from the default path. Precise endpoint tracking remains imperfect in
this regression (28.37 mm overshoot and 14.06 mm lateral drift), and the next
blocker's approach path still triggers an unauthorized-contact guard. These
are recorded follow-up issues; no further planner, tolerance, or controller
change was made in this work session.

特权推动反馈已接入，默认路径不再被错误的电流残差中止。但这次
回归仍有 28.37 mm 超调和 14.06 mm 横向漂移，后续障碍的接近路径
也会触发未授权接触守卫。它们已记为后续问题；本次到此停止，
没有继续改规划器、容差或控制器。

## 2026-08-03 Approach Path Tracking Fix / 接近轨迹跟踪修复

### Problem / 问题

The collision-checked joint command path was safe, but `run_joint_path()` sent
a new sample every MuJoCo step without waiting for measured joints to catch up.
The physical qpos path therefore cut across command-path corners. During the
second `clutter_01` approach, `fixed_pad_col` reached the obstacle before the
planned `fixed_root_col` contact surface.

已做碰撞检查的关节指令路径本身安全，但 `run_joint_path()` 每个
MuJoCo 步都发送新采样点，没有等实测关节追上。真实 qpos 轨迹因此
从指令路径弯角内侧穿过；第二次接近 `clutter_01` 时，
`fixed_pad_col` 在计划的 `fixed_root_col` 接触前先碰到了障碍。

### Changes And Contracts / 修改与契约

- `PushExecutionTelemetry` records measured robot qpos during approach and
  precontact. On interruption, the executor reverses this history before HOME.
- Recovery first synchronizes `data.ctrl` to measured robot qpos, cancelling a
  stale forward command. Object pose and force are not inputs to this route.
- Non-contact approach uses a 0.5 mrad command resolution and a 0.5 mrad
  measured tracking gate. A new command sample is withheld while tracking
  error exceeds the gate; 250 consecutive waits produce
  `path_tracking_timeout` instead of hanging.
- Results expose `path_tracking_peak`, `path_tracking_wait_steps`,
  `recovery_path_mode`, `recovery_ctrl_qpos_gap_before`, and retreat status.

- `PushExecutionTelemetry` 记录接近和预接触阶段的机器人实测 qpos；
  中断后先倒放该历史，再返回 HOME。
- 回撤开始时先把 `data.ctrl` 同步到实测 qpos，消除残留前向指令。
  该路线不使用物体位姿或力。
- 非接触接近使用 0.5 毫弧度指令分辨率和 0.5 毫弧度实测跟踪门限。
  误差超限时保持当前指令；连续等待 250 步则返回
  `path_tracking_timeout`，不会无限卡住。
- 结果新增实测跟踪峰值、等待步数、回撤路径模式、同步前误差和
  回撤状态字段。

### Regression Evidence / 回归证据

The same deterministic three-obstacle scene was run after each isolated
change. The premature contact still triggers the strict guard, but its effect
is now negligible:

| Variant / 版本 | Peak force / 峰值力 | Object XY motion / 物体 XY 位移 |
|---|---:|---:|
| Measured retrace only / 仅实测轨迹回放 | 48.72 N | about 8.0 mm |
| 1 mrad tracking gate | 19.21 N | 1.20 mm |
| 0.5 mrad tracking gate | 5.70 N | 0.150 mm |

Final evidence:
`results/diagnostics/distributed_triple_clutter00_tracking_gate_0p5mrad_v11_20260803.json`.
The selected contact penetration was 0.0095 mm; the guard stopped, safely
retraced, and required a fresh RGB-D scan. The episode later failed at a
separate `clutter_00` push-force limit, so this run validates approach safety,
not complete task success. Unit regression: 156 tests passed.

最终证据见上述 JSON。本次接触侵入为 0.0095 mm；守卫中止后安全
原路回撤，并强制新的 RGB-D 重扫。任务后续在 `clutter_00` 推力上限处
失败，因此这次验证的是接近安全性，而不是完整任务成功。单元回归为
156 项全部通过。

### Rollback / 回退

- Before command synchronization:
  `backups/recovery_ctrl_sync_20260803-154126/RESTORE.txt`.
- Before measured tracking gate:
  `backups/approach_tracking_gate_20260803-154606/RESTORE.txt`.
- Set `CLUTTER_PUSH_RECOVERY_SYNC_CTRL_TO_QPOS = False` to disable command
  synchronization without restoring files.
- Restore the second backup to disable the tracking-gated approach exactly.

- 控制指令同步前的文件见第一个备份目录。
- 实测跟踪门控前的文件见第二个备份目录。
- 也可用上述配置开关单独关闭控制指令同步。

## 2026-08-03 Context-Aware Unload Force Limit / 按推动类型选择卸载力门限

### Problem / 问题

`run_group_push_unload()` was shared by grouped and single-blocker pushes, but
it always applied the conservative 30 N adjacent-group force limit. A valid
single-blocker push therefore completed at 34.64 N and was then incorrectly
reported as `push_force_limit` when unload force briefly reached 46.24 N.

`run_group_push_unload()` 同时服务成组推动与单障碍推动，但之前始终套用
相邻障碍组的保守 30 N 上限。结果是单障碍已在 34.64 N 下完成推动，卸载时
短暂升至 46.24 N，却被错误报告为 `push_force_limit`。

### Change And Interface / 修改与接口

- The unload helper now requires explicit `force_abort_threshold` and
  `effort_abort_residual` keyword arguments.
- Adjacent-group pushes retain the 30 N group threshold.
- Single-blocker pushes use the existing 160 N single-blocker threshold. This
  does not raise the configured physical limit; it prevents the unload phase
  from silently substituting the unrelated group limit.
- Result records expose `unload_force_abort_threshold` and
  `unload_effort_abort_residual` for audit.

- 卸载函数现在必须显式接收 `force_abort_threshold` 和
  `effort_abort_residual`。
- 相邻障碍组推动仍使用 30 N 组推门限。
- 单障碍推动使用既有的 160 N 单障碍门限；这不是提高物理上限，而是防止
  卸载阶段偷偷换成无关的组推门限。
- 结果中记录 `unload_force_abort_threshold` 和
  `unload_effort_abort_residual`，便于审计。

### Regression Evidence / 回归证据

`results/diagnostics/distributed_triple_clutter00_unload_threshold_v12_20260803.json`
completed with `reason=target_exposed`. The target reached 387 visible points
and its 60 mm workspace was clear. The `clutter_00` unload reached 46.24 N,
used the recorded 160 N limit, returned `unload_status=ok`, and completed a
safe retreat. The earlier `clutter_01` approach guard still stopped at only
5.70 N with approximately 0.15 mm XY motion. Unit regression: 156 tests passed.

上述回归最终以 `target_exposed` 成功结束：目标达到 387 个可见点，60 mm
工作区已清空。`clutter_00` 卸载峰值为 46.24 N，记录并使用 160 N 门限，
`unload_status=ok` 且安全回撤。此前 `clutter_01` 的接近守卫仍在 5.70 N
时停止，XY 位移约 0.15 mm。单元回归 156 项全部通过。

### Rollback / 回退

Restore the files using
`backups/unload_force_threshold_20260803-155934/RESTORE.txt`.

按 `backups/unload_force_threshold_20260803-155934/RESTORE.txt` 中的命令
即可恢复本次修改。
