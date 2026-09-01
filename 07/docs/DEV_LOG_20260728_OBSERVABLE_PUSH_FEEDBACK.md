# Observable Push Feedback / 可观测推动反馈

Date / 日期: `2026-07-28`

## Purpose / 目的

This change removes three simulator-truth dependencies from push execution:

1. speed reduction and overload stopping no longer read
   `mujoco.mj_contactForce()`;
2. planned contact is no longer confirmed by MuJoCo geom contact identity;
3. recovery no longer parses contact-object names to choose whether to rescan.

本次修改从推动执行中移除三处仿真真值依赖：

1. 减速和过载停止不再读取 `mujoco.mj_contactForce()`；
2. 预计接触不再由 MuJoCo geom 接触身份确认；
3. 恢复逻辑不再解析接触物体名称来决定是否重扫。

## Inputs / 输入

Runtime control receives only robot-observable or planned information:

- arm joint positions and velocities;
- commanded joint positions and tracking error;
- calibrated per-joint motor-current/effort values;
- the planned pushing TCP, direction, contact plane, and endpoint;
- RGB-D-derived occupancy used before execution.

运行时控制只接收机器人可观测信息或规划结果：

- 机械臂关节位置和速度；
- 关节指令与跟踪误差；
- 标定后的逐关节电流/努力量；
- 计划推动 TCP、方向、接触平面和终点；
- 执行前由 RGB-D 建立的占用。

`execute_push_plan(..., effort_reference=...)` accepts a pre-calibrated
`StateConditionedEffortMonitor`. If it is omitted, guarded approach motion
collects an episode-local no-contact baseline.

`execute_push_plan(..., effort_reference=...)` 可接收预标定的
`StateConditionedEffortMonitor`。若未提供，系统会在受守卫的接近动作中
采集本回合无接触基线。

## Program Flow / 程序流程

### 1. State-conditioned current residual / 状态相关电流残差

`motor_state_vector()` combines joint position, velocity, and servo tracking
error. `StateConditionedEffortMonitor` stores trusted no-contact samples, finds
the nearest robot states, and subtracts their median effort vector from the
current effort vector.

`motor_state_vector()` 合并关节位置、速度和伺服跟踪误差。
`StateConditionedEffortMonitor` 保存可信的无接触样本，检索最相近的机器人
状态，并从当前努力量向量中减去这些样本的中位向量。

The controller uses the resulting maximum absolute residual:

- above `CLUTTER_PUSH_EFFORT_SLOW_RESIDUAL`: reduce command advance;
- above the single/group residual abort threshold: stop the push;
- below the sliding residual envelope near the endpoint: release load.

控制器只使用最大绝对残差：

- 超过 `CLUTTER_PUSH_EFFORT_SLOW_RESIDUAL`：减小指令进给；
- 超过单物体/整组残差中止门限：停止推动；
- 接近终点且低于滑动残差包络：释放载荷。

### 2. Planned-contact confirmation / 预计接触确认

`planned_contact_from_observation()` requires both:

1. the planned TCP has reached the observation-derived contact plane;
2. the effort observer reports `loading`, `sliding`, or
   `low_resistance_progress`.

It never reads the selected blocker geom or the contacting robot geom.

`planned_contact_from_observation()` 同时要求：

1. 计划 TCP 已到达由观测几何得到的接触平面；
2. 努力量观察器报告 `loading`、`sliding` 或
   `low_resistance_progress`。

它不读取被推动障碍或机器人接触面的 geom 身份。

### 3. Interrupt, retreat, rescan / 中断、回撤、重扫

Every interrupted execution calls `recover_after_interrupt()` or the normal
post-push retreat. The result exposes:

- `safe_retreat_complete`;
- `rescan_required`.

`workflow.interrupted_push_should_rescan()` checks only these booleans. It does
not inspect contact labels, blocker names, force, or object displacement.

每次执行中断都会调用 `recover_after_interrupt()` 或推动后的正常回撤，并
输出：

- `safe_retreat_complete`；
- `rescan_required`。

`workflow.interrupted_push_should_rescan()` 只检查这两个布尔值，不解析接触
标签、障碍名称、接触力或物体位移。

## Privileged Safety Boundary / 特权安全边界

`guarded_robot_contacts()` may still read MuJoCo contact identities, but its
only authority is to produce a generic `safety_abort`. Detailed labels are
stored under `offline_safety_contacts` and cannot select a runtime branch.

`simulator_contact_force_for_audit()` may still call `mj_contactForce()`, but
only for video and result audit fields. It cannot affect speed or stopping.

`guarded_robot_contacts()` 仍可读取 MuJoCo 接触身份，但其唯一权限是产生统一
的 `safety_abort`。详细标签只写入 `offline_safety_contacts`，不能选择运行
分支。

`simulator_contact_force_for_audit()` 仍可调用 `mj_contactForce()`，但只用于
录像和结果审计字段，不能影响速度或停止判断。

## Outputs / 输出

Push results now include:

- `effort_residual_peak`: peak residual during the push phase;
- `episode_effort_residual_peak`: peak across approach, push, and retreat;
- `effort_baseline_samples`;
- `planned_contact_confirmed`;
- `safe_retreat_complete`;
- `rescan_required`;
- optional `offline_safety_contacts`.

推动结果现在包含同名字段：推动阶段残差峰值、整段执行残差峰值、基线样本
数、预计接触确认、安全回撤完成、是否需要重扫，以及可选的离线安全接触标签。

## Regression Results / 回归结果

The following fresh runs did not overwrite prior results:

| Case / 场景 | Push result / 推动结果 | Final result / 最终结果 |
|---|---|---|
| `partial_occlusion` | 59 mm planned, 58.9 mm measured, 1.7 mm lateral drift | success, one push, one grasp |
| `full_occlusion` | no push executed; planner found no safe candidate | failed before execution (`clear_action_unavailable`) |
| `dual_full_occlusion` | 113 mm planned, 118.5 mm measured, 3.0 mm lateral drift | target revealed; later grasp filtering failed |

The two executed pushes completed without residual-limit false positives.
`full_occlusion` failed in pre-existing push planning, before the modified
executor was called. `dual_full_occlusion` cleared the target workspace; its
terminal failure occurred later in grasp candidate filtering.

两次实际推动都没有被新残差门限误停。`full_occlusion` 在调用修改后的执行器
之前就因既有推动规划失败而结束。`dual_full_occlusion` 已完成目标工作区
清理，最终失败发生在之后的抓取候选过滤阶段。

## Verification / 验证

```bash
.venv-gpu/bin/python -m unittest tests.test_end_to_end_optimization
```

Result / 结果: `113 tests`, all passed.

## Rollback / 回退

Original files, SHA256 values, and restore commands are stored in:

```text
backups/observable_push_feedback_20260728-182442/RESTORE.md
```

原始文件、SHA256 和恢复命令均保存在上述路径。
