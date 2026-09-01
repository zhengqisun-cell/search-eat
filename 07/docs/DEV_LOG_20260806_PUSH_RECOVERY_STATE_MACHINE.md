# Push Recovery State Machine / 推动回撤状态机

## Problem / 问题

In seed 5006, the endpoint watchdog correctly bounded a stalled push, but the
executor then treated the arm as if it had reached the planned endpoint. It ran
the endpoint-local unload from the wrong joint state, producing about
`0.055 m/s` reverse TCP motion and an object-speed guard violation. The failed
unload prevented retreat, rescan, and all later planning.

seed 5006 中，终点看门狗正确中止了卡住的推动，但执行器仍按
“已到达规划终点”执行局部卸力。错误起点造成约 `0.055 m/s` 的
反向末端速度，触发物体速度守卫，随后回撤、重扫和后续规划都无法继续。

## State Contract / 状态契约

```text
push reached endpoint -> slow endpoint unload -> strict retreat
push interrupted       -> skip endpoint unload -> measured-path retrace -> HOME -> rescan
unload interrupted     -> guarded outward recovery -> HOME -> rescan
```

- `PushExecutionTelemetry.observe()` now stores measured joints during
  `approach`, `precontact`, and `push`.
- Interrupted pushes call `reversed_robot_joint_history()` and do not execute
  endpoint waypoints that belong to an unreached pose.
- Unload and recovery use `0.2 mrad` command steps; normal retreat explicitly
  retains zero contact tolerance.
- A rescan is authorized only after guarded recovery reaches HOME.

- `PushExecutionTelemetry.observe()` 现在保存 `approach`、`precontact`、
  `push` 三阶段的实测关节。
- 推动中断时调用 `reversed_robot_joint_history()`，不会再执行只对
  未到达终点有效的卸力路点。
- 卸力与异常回撤使用 `0.2 mrad` 指令步长；普通回撤显式保持
  零接触容忍。
- 只有受守卫回撤成功到达 HOME 后，工作流才可以重扫。

## Inputs And Outputs / 输入输出

Input is the existing validated `PushPlan`, measured robot joint history, phase
status, and existing force/contact guards. No new planner input is introduced.

输入仍是已验证的 `PushPlan`、机器人实测关节历史、阶段状态和现有
力/接触守卫，没有新增规划输入。

Result JSON adds or stabilizes:

- `post_push_recovery_mode`
- `recovery_path_mode`
- `recovery_waypoint_count`
- `safe_retreat_complete`
- `rescan_required`

## Information Boundary / 信息边界

Recovery geometry comes from the already validated route and measured robot
joints. Simulator object truth remains limited to contact and post-contact
motion confirmation; it does not choose the route.

回撤几何来自已验证路线和机器人实测关节。仿真物体真值仍只用于
接触与接触后运动确认，不参与回撤路线选择。

## Verification And Rollback / 验证与回退

- Python compile and diff whitespace checks passed.
- Full unit/static suite: `328 passed`.
- End-to-end seed-5006 replay remains a normal-terminal GPU/MuJoCo test and is
  not claimed as passed by this code-only verification.
- Restore instructions:
  `backups/push_recovery_state_machine_20260806-174607/README.md`.

- Python 编译和 diff 空白检查通过。
- 完整单元/静态测试：`328 passed`。
- seed 5006 端到端重放仍需在普通终端中执行 GPU/MuJoCo 测试，
  本次不把代码级验证冒充为端到端通过。
