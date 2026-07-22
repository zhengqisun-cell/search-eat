# Complex Five-Occluder Active-View Demo

## Purpose

`complex_five_occluders` is an additional visualization scene, not a new
training or benchmark default. It demonstrates active wrist-camera view
selection in a workspace containing five large obstacles.

## Scene Contract

Inputs:

- the standard magenta target cube;
- three tall non-target boxes directly between the home camera and target;
- two large non-target boxes farther to the platform sides;
- the same RGB-D, perfect segmentation, robot kinematics, and active-view
  policy used by the other Easy/Median cases.

Outputs:

- generated MJCF through the normal `scenes.generate` interface;
- target and per-object point clouds through `clutter_perception`;
- a GIF showing heuristic active scans followed by the normal grasp/clear
  pipeline; the recording remains useful even if the final grasp fails.

The policy receives no case-specific hint, object pose truth, or predefined
answer view. `complex_five_occluders` is intentionally absent from
`DEFAULT_TRAINING_CASES`.

## Recording Command

```bash
cd /home/zhengqi-sun/桌面/search-eat/07
MUJOCO_GL=egl ./run.sh \
  --case complex_five_occluders \
  --max-active-views 6 \
  --no-gui --hold-seconds 0 \
  --record-width 640 --record-height 480 --record-every 18 \
  --record-path results/gifs/successful_suite_20260715/complex_five_occluders_active_view.gif
```

The old learning-capable runner with `--active-view-only` is outside the active
tree under the root cleanup recycle bundle.

## Rollback

Pre-change scene generator and test files are stored under
`../recycle/20260721-generalized-clear-grasp-cleanup/files/backups/`. The
bundle's `restore.sh` restores the complete pre-cleanup layout without
overwriting current files.
