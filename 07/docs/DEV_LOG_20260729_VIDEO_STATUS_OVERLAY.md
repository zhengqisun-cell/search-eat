# Video Stage Status Overlay / 视频阶段状态板

Date / 日期: 2026-07-29

## Purpose / 目的

Recorded MP4/GIF runs now keep a readable top-left status panel throughout
scanning, next-best-view selection, clearing, rescanning, grasping, and final
audit stages.

录制的 MP4/GIF 现在会在扫描、下一最佳视角选择、清障、重扫、抓取和最终
审计阶段持续显示左上角状态板。

## Inputs / 输入

- Stage events emitted by `core/grasp_execution.py::print_stage()`.
- Existing scan, push, and grasp overlays.
- Current MuJoCo simulation time and robot contact pairs for video-only audit.

- `core/grasp_execution.py::print_stage()` 发出的阶段事件。
- 现有扫描、推动和抓取叠加层。
- 当前 MuJoCo 仿真时间，以及仅供录像审计的机器人接触对。

## Outputs / 输出

Each recorded frame may show:

- current stage and latest workflow event;
- case, cycle, attempt, candidate, blocker, view, and decision details;
- wall/simulation time and frame number;
- `SIM COLLISION: NONE` or penetrating robot contact pairs;
- the existing push telemetry: planned/measured distance, drift, force, motor
  effort, motion state, completion, and stop reason.

每帧可显示当前阶段、最新事件、场景/循环/候选信息、时间、逐帧仿真接触
审计，以及原有的推动距离、漂移、推力、电机努力量、运动状态和停止原因。

Decision-only events receive four hold frames (about 0.24 seconds) so final
success or rejection stages are not lost when no later simulation motion occurs.

没有后续运动的决策事件会保留四帧（约 0.24 秒），避免最终成功或拒绝状态
未进入录像。

## Information Boundary / 信息边界

`SIM COLLISION` reads MuJoCo contact truth only while rendering a frame. It is
not returned to the planner, contact guard, push controller, or task decision.
Runtime behavior remains driven by the existing observation and robot-state
interfaces.

`SIM COLLISION` 只在渲染录像帧时读取 MuJoCo 接触真值，不会反馈给规划器、
接触守卫、推动控制器或任务决策。

## Dual-Obstacle Verification / 双障碍验证

Command:

```bash
MUJOCO_GL=egl ./run.sh \
  --case dual_full_occlusion \
  --no-gui --hold-seconds 0 \
  --stop-after-target-exposed \
  --show-collision \
  --record-path results/videos/dual_full_occlusion_detailed_stages_final.mp4 \
  --result-json results/diagnostics/dual_full_occlusion_detailed_stages_final.json
```

Result:

- target exposure success;
- one 113 mm planned group push, 119 mm measured;
- 3 mm lateral drift;
- post-clear target points: 881;
- observed surface ratio: 0.915;
- target workspace clear;
- `147/147` unit and structure tests passed.

## Rollback / 回退

The pre-change files, checksums, and restore commands are stored at:

```text
/home/zhengqi-sun/桌面/search-eat/.backups/07/video_status_overlay_20260729-161932/
```
