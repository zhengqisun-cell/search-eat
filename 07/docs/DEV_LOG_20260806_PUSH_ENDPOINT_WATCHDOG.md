# Bounded Push Endpoint Convergence / 有界推动终点收敛

## Problem / 问题

A recorded seed-5006 run completed the joint reference path (`131/131`) but
continued for more than 140,000 simulation steps. TCP speed limiting advanced
the command while tracking recovery and motion damping repeatedly pulled it
toward measured joints. The old `1e-6 rad` command-target equality condition
therefore never became false, and the consecutive tracking timeout kept being
reset by small oscillations below its threshold.

seed 5006 录像运行已经完成关节参考路径（`131/131`），却继续执行超过
140,000 个仿真步。TCP 限速推动控制命令前进，而跟踪恢复和运动阻尼反复
把命令拉回实测关节。旧的 `1e-6 rad` 命令相等条件始终无法满足，连续
跟踪超时又会被门限下方的小幅振荡反复清零。

## Interface And Behaviour / 接口与行为

`PushEndpointWatchdog.observe()` receives the current pusher projection, the
planned stop projection, and whether the reference path is complete. It returns
one of four states: continue, reached, no progress, or absolute step limit.

`PushEndpointWatchdog.observe()` 接收当前推面投影、规划终点投影及参考路径
是否完成，返回继续、到达、无进展或绝对步数上限四种状态。

- Within 1.5 mm of the planned endpoint: release force and finish normally.
- After the reference path is complete, less than 0.1 mm accumulated progress
  for one simulated second: release stored command error, report
  `push_endpoint_shortfall`, then use the existing guarded unload/retreat.
- More than 30 simulated seconds on one waypoint: bounded timeout.
- Scan and approach tracking still use the unchanged 1 mrad gate and hysteresis.

- 距规划终点 1.5 mm 内：卸力并正常完成。
- 参考路径完成后，一个仿真秒内累计进展不足 0.1 mm：释放累积命令误差，
  报告 `push_endpoint_shortfall`，随后沿用既有守卫卸力和回撤。
- 单路点超过 30 个仿真秒：有界超时。
- 扫描与接近仍使用原 1 mrad 跟踪门限和滞回。

## Information Boundary / 信息边界

The endpoint decision uses the planned TCP projection. Simulator object motion
is only retained in existing post-contact confirmation and diagnostics; it does
not alter the planned endpoint.

终点判断使用规划 TCP 投影。物体仿真真值仍只用于已有的接触后运动确认和
诊断，不修改规划终点。

## Rollback / 回退

Restore the files listed in
`backups/push_endpoint_watchdog_20260806-172404/README.md`.

## Verification / 验证

- Full unit/static suite: `327 passed`.
- Targeted endpoint tests cover tolerance success, bounded no-progress,
  measurable-progress reset, and the absolute step limit.
- The Codex sandbox exposes no `/dev/nvidia*`; its OSMesa import also fails
  before project startup. Therefore the GPU/MuJoCo seed-5006 replay must be run
  from the user's normal terminal and is not claimed as completed here.

- 完整单元/静态测试：`327 passed`。
- 定向测试覆盖容差成功、有界无进展、真实进展重置和绝对步数上限。
- Codex 沙箱看不到 `/dev/nvidia*`，OSMesa 也在项目启动前导入失败；因此
  seed 5006 的 GPU/MuJoCo 重放需在用户普通终端执行，本记录不冒充已完成。
