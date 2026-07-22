# Project Structure

## Public Interface

### `main.py`

Purpose: the only public Python entry point.

Input: operator CLI arguments.

Output: the exit code returned by `workflow.run(argv)`.

### `run.sh`

Purpose: the only public shell entry point.

Input: the same CLI arguments as `main.py`.

Output: a viewer or headless MuJoCo run with the correct rendering backend.

### `workflow.py`

Purpose: own the complete scan-clear-grasp program flow behind one interface.

Input: `workflow.run(argv: Sequence[str] | None)`.

Output: process-style exit code plus console, recording, and optional JSON
results. Internal planning does not consume MuJoCo object pose truth.

## Internal Modules

### `core/`

- `config.py`: shared physical, perception, planning, and execution constants.
- `rgbd_perception.py`, `clutter_perception.py`: RGB-D rendering and scan fusion.
- `active_view_planning.py`: observation-derived next-best-view planning.
- `observed_occupancy.py`: robust voxels, percentile bounds, and XY OBBs.
- `observed_path_safety.py`: robot path checks against observed occupancy.
- `blocker_action_policy.py`: choose push versus pick-and-place.
- `push_clearance.py`: guarded feedback-based blocker pushing.
- `blocker_relocation.py`, `blocker_relocation_execution.py`: placement planning
  and guarded blocker relocation.
- `graspnet_session.py`, `graspnet_from_mujoco.py`: shared GraspNet loading and
  candidate generation.
- `grasp_execution.py`, `evaluate_grasp_shapes.py`: candidate ranking, IK,
  observation-only open-path/bilateral-closure preflight, physical execution,
  overlays, and success checks.
- `geometry_cloud.py`, `grasp_io.py`, `shape_scene.py`: internal geometry,
  serialization, and base-scene helpers.
- `model/`: SO-101 assets and base MJCF.

No file in `core/` is a public program entry point.

Grasp preflight contract / 抓取预检契约：

- Input / 输入：融合目标点云、当前机器人关节状态、候选预抓取与抓取 IK、
  夹爪碰撞几何；
- Output / 输出：张开路径安全性、首个阻挡几何、预计双侧夹垫接触、闭合
  夹口、宽度误差和目标沿夹爪轴的预计就位位移；
- Failure / 失败：`target_cloud_in_preclose_path` 或
  `no_predicted_bilateral_closure`，候选不会进入真实闭合；
- Information boundary / 信息边界：不读取目标 body/qpos/contact 真值，
  真实接触守卫仍作为感知误差下的最后安全联锁。

### `scenes/`

`generate.py` defines all Easy/Median/generalization cases and writes canonical
or seeded MJCF. Generated XML goes to `scenes/model/` by default and is not
required in a clean checkout.

Interface:

```python
build_case_xml(case, output_directory, instance=optional_instance) -> Path
```

### `tools/`

- `trace_push.py`: CSV/JSON/video telemetry for one planned push.
- `evaluate_end_to_end.py`: resumable multi-case acceptance evaluator.
- `run-acceptance.sh`: evaluator wrapper.
- `compile-thinkgrasp-extensions.sh`: CUDA extension build helper.
- `setup-gpu-system-deps.sh`: Ubuntu/NVIDIA environment helper.

Tools are operator utilities, not runtime imports of `main.py`.

### `tests/`

All tests share one discovery command and cover scene generation, occupancy,
push contact geometry, relocation, grasp stability, result parsing, and the
single-entry structure rule.

## Generated Data

- `results/`: recordings, traces, generated randomized scenes, and acceptance
  reports; created on demand and ignored.
- `scenes/model/*.xml`: generated scene files; reproducible from `scenes.generate`.
- `__pycache__/`: generated Python bytecode; ignored.

## Runtime Information Boundary

Allowed planning inputs:

- RGB-D and segmentation;
- observed point clouds, voxels, OBBs, and uncertainty;
- camera pose and view history;
- robot state, kinematics, collision geometry, and platform bounds.

MuJoCo body/qpos truth may appear in offline diagnostics and execution safety
attribution, but it is not accepted by the view, clear-action, placement, or
grasp-selection interfaces.

## Rollback

`recycle/20260721-single-entry-structure/before-active.tar.gz` contains the
complete activity tree from before this structure change. The adjacent
`restore.sh` verifies its SHA256, saves the new layout, and restores the old
layout.
