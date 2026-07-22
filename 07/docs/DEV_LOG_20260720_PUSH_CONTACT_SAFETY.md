# Development Log: Observation-Limited Push Contact Safety

Date: 2026-07-20

> Archive note: result and backup paths below describe their locations at the
> time of each experiment. They are now preserved under
> `../recycle/20260721-generalized-clear-grasp-cleanup/files/`; active runs now
> recreate root `results/` on demand. Remaining old paths are historical.

## Purpose

This change prevents a local-clear plan from treating a jaw root collision as
the intended push contact. It also prevents a thin observed top surface from
being interpreted as the complete vertical extent of a blocker.

## Inputs

- Segmented RGB-D point clouds for the selected `clutter_*` object.
- The robot-known platform support plane (`PLAT_TOP`).
- Observation-derived robust occupancy, raw vertical extent, and view-center
  consistency.
- Robot joint state, kinematics, and collision geometry.

MuJoCo object body pose, qpos, size truth, and contact truth are not used to
select a push. Runtime contact data remains a safety interlock and offline
diagnostic source.

## Outputs

- A `PushPlan` whose position target is `fixed_pad`.
- A support-anchored blocker height estimate and side-contact height.
- A refusal reason when occupancy remains uncertain or a jaw root intersects
  the observation-derived blocker occupancy.
- Runtime push execution that permits blocker contact only through
  `fixed_pad_col` or `moving_pad_col`.

## Pipeline

1. Fuse bootstrap and active-view scans.
2. Estimate blocker height from the known support plane to the 95th percentile
   of raw observed Z, guarded by the robust observed top.
3. If multi-view occupancy remains uncertain, exhaust the configured active
   rescan budget and reject the push.
4. Generate push direction, stand-off, lift, and tilt candidates.
5. Solve `above_pre -> pre -> contact -> end` IK for each candidate.
6. Sample the complete low approach and shove path against blocker voxels.
   During the shove, translate those voxels by the planned motion fraction.
7. Reject any candidate where `fixed_root_col` or `moving_root_col` intersects
   the blocker. Pads are the only planned contact geoms.
8. During real execution, abort if any non-pad robot geom contacts the blocker,
   or if the robot contacts the target or unrelated clutter.

## Configuration And Rollback

The current safe defaults are:

```text
CLUTTER_PUSH_SUPPORT_ANCHORED_HEIGHT = True
CLUTTER_PUSH_REQUIRE_CONFIDENT_OCCUPANCY = True
CLUTTER_PUSH_USE_FIXED_PAD_TCP = True
CLUTTER_PUSH_GEOMETRY_GUARD = True
```

Each switch can be disabled independently for diagnosis. The exact pre-change
files and a restore script are stored in:

```text
backups/push_contact_safety_20260720_210515/
```

## Verification

Static and unit checks:

```bash
cd /home/zhengqi-sun/桌面/search-eat/07
.venv-gpu/bin/python -m py_compile \
  current_stack/config.py \
  current_stack/push_clearance.py \
  easy_tasks/run_easy_task_gui.py
PYTHONPATH=current_stack:easy_tasks .venv-gpu/bin/python -m unittest \
  current_stack.tests.test_end_to_end_optimization
```

The focused `partial_occlusion` scan used all four dynamic rescan slots. Its
blocker center spread remained `0.0237 m`, above the `0.015 m` confidence
limit, so the default policy produced no push. This is the intended safe
failure: unresolved occupancy is not converted into a speculative collision.

The pre-change physical trace is retained at:

```text
easy_tasks/results/push_traces/partial_occlusion_local_clear_fidelity_pose_20260720.json
easy_tasks/results/push_traces/partial_occlusion_local_clear_pad_tcp_diagnostic_20260720.json
```

Those traces show that the old low push let `fixed_root_col` contact the
blocker and produced much more object motion than the requested shove.

## Size-Aware View Consistency Follow-Up

The first safe run rejected the large blocker because its per-view visible
surface medians differed by about `23.6 mm`. That was not a direct registration
error: the block XY half extents are approximately `22 x 24 mm`, so opposite
visible faces naturally shift the median by this amount.

The uncertainty gate now uses the larger of the `15 mm` absolute floor and
`0.85` times the fused OBB half-diagonal. A large, consistently fused block is
therefore not rejected merely because different faces were observed, while a
small object or a shift larger than its own footprint remains uncertain. Logs
include the measured spread, effective limit, and normalized ratio.

## Incremental Local Clear Follow-Up

The `partial_occlusion` blocker required about `70 mm` of predicted translation
to satisfy the complete grasp-clearance test in one action. A fixed-pad IK
sweep showed that `20-50 mm` shove trajectories remain below the strict
`8 mm` waypoint error limit, while `60 mm` and `70 mm` reach about `8.83 mm`
and `10.13 mm` respectively.

Local clear now permits a bounded incremental push when it increases the
observation-derived target/blocker gap by at least `12 mm`. One increment is
limited to `35 mm`; the normal easy-task loop then rescans and replans. This
does not weaken the IK, platform, target keepout, clutter-corridor, root-geom,
or runtime contact guards.

Rollback switches:

```text
CLUTTER_LOCAL_CLEAR_INCREMENTAL = True
CLUTTER_LOCAL_CLEAR_SINGLE_SHOVE_MAX = 0.035
CLUTTER_LOCAL_CLEAR_INCREMENTAL_MAX_SHOVE = 0.035
CLUTTER_LOCAL_CLEAR_MIN_GAP_PROGRESS = 0.012
```

The exact pre-change files are stored in:

```text
backups/push_incremental_clear_20260720_215835/
```

## Pad Edge Contact Follow-Up

The centered fixed-pad pose was IK-feasible but placed `fixed_root_col` over the
blocker. Raising the pad enough to clear the root made the low path unreachable.
The planner now searches object-relative lateral contact offsets derived from
the observed blocker half-width. The fixed pad may overhang the side edge by
`3 mm`, while the jaw opens to `0.6 rad`; both jaw roots must still pass the
voxel geometry guard.

The same change fixes the vertical estimate to include `blocker.raw_maxs` even
when fused occupancy points contain only a thin visible surface. MuJoCo object
pose and size truth remain excluded from planning.

Rollback switches and parameters:

```text
CLUTTER_PUSH_GRIP_TARGET = 0.6
CLUTTER_PUSH_EDGE_CONTACT_ENABLED = True
CLUTTER_PUSH_EDGE_CONTACT_OVERHANG = 0.003
```

The exact pre-change files are stored in:

```text
backups/push_pad_edge_contact_20260720_221254/
```

The first physical pad-edge trace confirmed zero approach force and pad-only
contact, but a `70 mm` command let the low-friction blocker coast about
`187 mm`. Local clear therefore caps every single shove at `35 mm` and reuses
the gentler sweep schedule from `06_active_search`: start advance `0.15`, force
threshold `4 N`, minimum advance `0.08`, and recovery factor `1.08`. The policy
must rescan before deciding whether another shove is necessary.

## Current And Pre-Contact Feedback Follow-Up

The first `35 mm` traces still produced a one-step impact because the robust XY
bound lay inside the observed cube face and the position-controlled pad reached
the contact waypoint with significant tracking lag. The corrected execution
now:

1. estimates the near face from the `1%` projection of segmented raw RGB-D
   points, while keeping robust occupancy for corridor planning;
2. interprets the 06 `8 mm` contact gap as pad-face clearance and adds the known
   `6 mm` fixed-pad half depth, yielding a `14 mm` TCP stand-off;
3. approaches that stand-off with a `0.001 rad` joint step and a maximum
   interpolation advance of `0.03`;
4. requires the robot joint tracking error to remain below `0.003 rad` for
   eight samples before the shove begins;
5. observes actuator effort as the simulation analogue of motor-current-based
   torque feedback during the shove.

Motor current alone is not treated as object-motion truth. A high-load then
release sequence produces `sliding`; when the pad advances `16 mm` beyond the
observation-derived contact point without a sustained current rise, execution
reports `low_resistance_progress`. These states confirm that the blocker is
yielding, but do not prove that the complete grasp corridor is clear. The
default executor therefore continues to the observation-planned endpoint and
then requires an RGB-D rescan. MuJoCo object pose is used only by the trace tool
for offline validation.

Focused `partial_occlusion` results:

```text
pre-fix:       push force 108.6 N, blocker +69.6 mm along push
8 mm TCP gap:  push force  95.1 N, blocker +58.2 mm along push
face gap only: push force  48.3 N, motion began during precontact
current gate:  push force   8.47 N, precontact force 0 N,
               first motion in push, blocker +13.55 mm along push
```

The final production-path smoke returned `status=ok`,
`motion_state=low_resistance_progress`, no guarded contacts, and strict waypoint
IK errors below `0.8 mm`. Trace artifacts are stored at:

```text
easy_tasks/results/push_traces/partial_occlusion_local_clear_current_rescan_stop_20260720.csv
easy_tasks/results/push_traces/partial_occlusion_local_clear_current_rescan_stop_20260720.json
```

A push-focused H.264 MP4 was recorded without invoking GraspNet:

```text
easy_tasks/results/videos/partial_occlusion_local_clear_current_feedback_20260720.mp4
```

It contains 251 frames at 640x480. Visual inspection agrees with the trace:
the pad remains clear during pre-contact, the blocker first moves during the
formal shove, the target remains stationary, and retreat is clean. This is one
incremental clear action, not proof that the blocker has left the complete
work area; the normal pipeline must rescan before any second action.

`OffscreenRecorder` now selects GIF or H.264 MP4 output from the path suffix.
The MP4 recorder has its own rollback at:

```text
backups/mp4_recorder_20260720_224706/
```

The pre-change files for the complete surface/settling/current-stop change are
stored in:

```text
backups/push_precontact_surface_20260720_223349/
```

## Complete Incremental Clear Follow-Up

The initial current-aware implementation stopped its first push after about
`13.55 mm` because low resistance was incorrectly treated as completion. That
was sufficient to infer blocker motion, but not sufficient to clear the target
grasp corridor.

The current implementation separates motion inference from task completion:

- `sliding` and `low_resistance_progress` remain effort-derived diagnostics;
- force and collision guards can still abort immediately;
- successful motion inference does not shorten the planned shove by default;
- completion is the planned endpoint followed by an observation-driven rescan;
- the legacy early stop is available through
  `CLUTTER_PUSH_STOP_ON_MOTION_INFERENCE=True`.

Blocker action classification now uses the largest of robust observed height,
raw vertical extent, and support-plane-to-observed-top height. A thin top layer
can no longer classify a tall blocker as a small relocation object. The small
object test also includes vertical extent instead of considering XY footprint
alone. If the selected blocker occupancy is uncertain after active rescan, the
runner rejects physical clearing rather than guessing a contact height.

The synchronized one-push trace reported:

```text
approach/precontact force: 0 N
maximum push force:        6.29 N
blocker planar motion:     20.9 mm
first blocker motion:      push phase
stopped_early:             false
```

Trace artifacts:

```text
easy_tasks/results/push_traces/partial_occlusion_local_clear_full_planned_push_v2.csv
easy_tasks/results/push_traces/partial_occlusion_local_clear_full_planned_push_v2.json
```

The initial endpoint-only `partial_occlusion` summary reported two planned
pushes, no final-attempt non-target motion, and a stable target lift:

```text
success=True, reason=stable_lift
pushes=2, relocations=0, grasp_attempts=3
target lift=138 mm, target contacts=4
```

The later full-episode audit below shows that an intermediate grasp, rather
than the planned pushes alone, moved the blocker outside the target corridor.
This recording must therefore not be treated as a clean success.
The H.264 recording is:

```text
easy_tasks/results/videos/easy_partial_occlusion_full_push_v2_20260720.mp4
```

It contains 1089 frames at 640x480 and lasts 65.34 seconds. The complete
classification, execution, trace-tool, test, and documentation rollback is:

```text
backups/push_clear_completion_20260720_231109/restore.sh
```

## Full-Episode Safety Audit

Frame review suggested that the second planned push had not moved the blocker
far enough and that a later grasp attempt displaced it. The old final summary
reported only the last attempt, so a subsequent stable lift erased evidence
from earlier failed attempts.

`run_easy_task_gui.py` now accepts an optional offline-only output:

```text
--result-json PATH
```

The file records each real grasp candidate, close/final contacts, blocker body
positions before and after execution, and thresholded non-target motion. These
MuJoCo positions are written only after execution and never enter perception,
candidate selection, pushing, or runtime policy observations. Episode-level
contact and motion fields retain the worst earlier attempt. A final stable lift
is rejected as `episode_non_target_contact_or_motion` if an earlier grasp
attempt caused an unsafe disturbance.

The deterministic audit reproduced the visual concern:

```text
after two pushes, blocker remained in grasp_blockers
target-to-blocker observed raw gap: about 10.3 mm
attempt 1: preclose target collision during descend; blocker motion 0 mm
attempt 2: dropped_or_not_lifted; blocker motion 67.37 mm
blocker start: [0.27380, 0.05470, 0.07800]
blocker end:   [0.21493, 0.08691, 0.07200]
attempt 3: stable target lift 137.99 mm
episode result: unsafe failure
```

No blocker contact was present in the old endpoint-only contact samples. A
follow-up per-step trace identified the exact transient interaction:

```text
first contact stage: pregrasp_settle
simulation time:     28.319 s
contact: clutter_00 <-> moving_pad_col
penetration:          0.090 mm
later contact stages: descend, descend_settle
peak motion stage:    close at 28.735 s
peak displacement:    67.374 mm
```

There was no target-to-blocker contact event. The moving pad directly brushed
the blocker. Its `0.090 mm` penetration was below the configured `1.5 mm`
non-target contact tolerance, so execution continued even though the
low-friction blocker had begun moving. The blocker disappeared from the next
scan only after this unplanned motion; therefore the third grasp cannot be
counted as a clean success.

The geometric false negative came from using robust occupied voxels whose near
Y face started near `30.2 mm`, while raw segmented observations reached about
`22.8 mm`. The target observed face ended near `12.5 mm`, leaving only about
`10.3 mm` raw clearance. That is insufficient for the moving pad sweep even
though the robust-voxel quick check accepted candidate 36.

Artifacts:

```text
easy_tasks/results/videos/easy_partial_occlusion_safety_audit_20260720.mp4
easy_tasks/results/push_traces/easy_partial_occlusion_safety_audit_20260720.log
easy_tasks/results/push_traces/easy_partial_occlusion_safety_audit_20260720.json
easy_tasks/results/videos/easy_partial_occlusion_execution_trace_20260720.mp4
easy_tasks/results/push_traces/easy_partial_occlusion_execution_trace_20260720.log
easy_tasks/results/push_traces/easy_partial_occlusion_execution_trace_20260720.json
```

The audit-output and episode-aggregation change can be reverted independently:

```text
backups/episode_safety_audit_20260720_233605/restore.sh
```

The per-simulation-step contact/motion tracer can be reverted separately:

```text
backups/grasp_execution_trace_20260720_234646/restore.sh
```

## Push-Precision Video Telemetry

Recorded GIF/MP4 frames now burn in live push execution values:

```text
phase
planned push distance
fixed-pad advance
SIM measured blocker distance along the planned direction
remaining distance and completion ratio
lateral and vertical drift
current/peak contact force
motor-effort proxy, inferred motion state, status, and stop reason
```

The blocker displacement is MuJoCo truth labelled `SIM measured`. It is used
only for recording, CSV/JSON audit, and post-run accuracy assessment. It is not
fed into planning, control, action guards, or stopping conditions. A real-robot
equivalent must obtain object motion from perception/tracking; motor current
alone indicates load changes but does not directly measure displacement.

`trace_local_clear_push.py` now calls the same guarded
`push_clearance.execute_push_plan()` used by the easy-task runner. Its optional
telemetry callback only samples state, so the trace tool no longer maintains a
second approximate push controller.

Push-only recording command:

```bash
cd /home/zhengqi-sun/桌面/search-eat/07/easy_tasks
MUJOCO_GL=egl ../.venv-gpu/bin/python trace_local_clear_push.py \
  --case partial_occlusion \
  --tag video_telemetry_20260720 \
  --sample-every 2 --record-every 6 \
  --record-width 640 --record-height 480 \
  --record-path results/videos/partial_occlusion_push_precision_telemetry_20260720.mp4
```

Measured result:

```text
planned distance: 35.0 mm
actual along-direction displacement: 20.51 mm
remaining distance: 14.49 mm
completion: 58.6%
lateral drift: 5.92 mm
peak contact force: 8.47 N
controller result: ok / path_complete
```

This confirms that `path_complete` currently means the commanded pad path
completed; it does not prove that the blocker reached the planned destination.
The telemetry exposes that distinction without changing controller behavior.

Artifacts:

```text
easy_tasks/results/videos/partial_occlusion_push_precision_telemetry_20260720.mp4
easy_tasks/results/push_traces/partial_occlusion_local_clear_video_telemetry_20260720.csv
easy_tasks/results/push_traces/partial_occlusion_local_clear_video_telemetry_20260720.json
easy_tasks/results/videos/partial_occlusion_push_precision_telemetry_final_20260720.mp4
easy_tasks/results/push_traces/partial_occlusion_local_clear_video_telemetry_final_20260720.csv
easy_tasks/results/push_traces/partial_occlusion_local_clear_video_telemetry_final_20260720.json
```

The `final` MP4 is the compact verified artifact: H.264, 640x480, 386 frames,
23.16 seconds. Its sampled PUSH frame shows live motion inference without text
buffer corruption.

Rollback:

```text
backups/push_video_telemetry_20260720_235919/restore.sh
```

## Centred Grip And Terminal Effort Taper

The precision push controller changes only blocker pushing. Grasp selection,
active perception, and blocker relocation are unchanged.

Inputs:

- observation-derived blocker occupancy and planned object travel;
- robot joint position and actuator effort (the simulation motor-current
  counterpart);
- known gripper kinematics and platform geometry.

Outputs:

- a centred, guarded push trajectory;
- terminal position and effort checks;
- explicit `push_endpoint_shortfall`, `push_endpoint_overshoot`,
  `terminal_position_drift`, or `terminal_effort_not_released` failures;
- offline-only object displacement and drift in the existing telemetry files.

The pushing jaw target changed from `0.60` (about 63 mm pad spacing) to `0.28`
(about 41 mm). This keeps both pads over a 40-45 mm blocker face. The final
12 mm of pad travel uses a smooth command-step taper. At the endpoint, joint
command error is relaxed until actuator effort remains below 95% of the
estimated sliding effort for four samples. No object pose or MuJoCo contact
force enters this feedback loop.

`shove_distance` continues to mean desired object travel. The pad command now
adds the 8 mm precontact face gap, preventing free approach from consuming the
planned push distance.

Rollback switches:

```text
CLUTTER_PUSH_CENTERED_GRIP = False
CLUTTER_PUSH_FORCE_TAPER_ENABLED = False
CLUTTER_PUSH_COMPENSATE_PRECONTACT_GAP = False
```

Deterministic `partial_occlusion` comparison:

```text
                                   old          centred+taper
planned object travel              35.00 mm     35.00 mm
actual along-direction travel      20.51 mm     35.38 mm
distance error                    -14.49 mm     +0.38 mm
lateral drift                       5.92 mm      1.19 mm
peak contact force                  8.47 N       6.34 N
terminal effort target                 -         0.225
terminal effort final                  -         0.203
terminal pad position error            -         0.743 mm
```

Artifacts:

```text
easy_tasks/results/push_traces/partial_occlusion_local_clear_precision_taper_final_20260721.csv
easy_tasks/results/push_traces/partial_occlusion_local_clear_precision_taper_final_20260721.json
easy_tasks/results/push_traces/partial_occlusion_local_clear_precision_taper_video_final_20260721.csv
easy_tasks/results/push_traces/partial_occlusion_local_clear_precision_taper_video_final_20260721.json
easy_tasks/results/videos/partial_occlusion_precision_push_taper_final_20260721.mp4
```

The MP4 is H.264, 640 x 480, 16.67 fps, and 12.72 seconds. Its overlay shows
the current phase, planned object travel, pad travel, offline simulator-measured
object travel, remaining distance, lateral drift, contact force, and current /
terminal-target actuator effort. Values labelled `SIM` remain audit-only and do
not enter the push controller.

Full file rollback:

```text
backups/precision_push_control_20260721_112925/restore.sh
```
