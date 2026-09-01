# Safe-Hybrid Wrist NBV For SO-101

## Goal / 目标

Adapt published safe-exploration, closed-loop NBV, and whole-body gaze ideas to
the SO-101 wrist camera without replacing the established controller.

借鉴安全未知空间探索、闭环 NBV 和全身凝视思想，为 SO-101 增加一个可选的
安全腕部相机后端，同时不改写既有控制器。

## Public interface / 公开接口

```text
--nbv-backend legacy|hybrid|safe_hybrid
```

- `legacy`: unchanged default behavior.
- `hybrid`: existing compatibility hybrid policy.
- `safe_hybrid`: hybrid phase decisions plus strict receding-horizon workspace routes.

## Module responsibilities / 模块职责

- `core/nbv_policy.py`: names the opt-in backend; performs no motion.
- `core/workspace_nbv.py`: generates frontier views, requests routes, predicts
  visibility, and ranks candidates.
- `core/safe_workspace_exploration.py`: converts a route whose final segment
  enters unknown space into a conservative prefix and bounded wrist-gaze variants.
- `core/observed_path_safety.py`: remains the authority for whole-arm, pad,
  platform, observed-occupancy, and known-free-workplane checks.
- `workflow.py`: executes only the selected checked route, captures RGB-D, and
  replans from fused evidence.

## Information boundary / 信息边界

Planning consumes robot FK, RGB-D segmentation, measured platform cells,
observation-derived occupancies, and current joints. Object body pose/qpos truth
does not select a view or route. `fixed_pad_col` and `moving_pad_col` remain
collision-active because they represent real fingertip occupation.

规划只使用机器人正运动学、RGB-D 分割、真实测得的台面网格、观测占用和当前
关节。物体 body/qpos 真值不参与视角或路线选择。两个 pad 始终参与碰撞检查。

## Verification / 验证

- `284/284` unit and regression tests passed.
- `single_cube`: `98.1%` accounted coverage, `912` real target points,
  `grasp_ready`, and no contacts.
- `partial_occlusion`: two online safe-prefix views raised coverage from about
  `4.3%` to `84.6%`, first revealed `26` real target points, and produced no
  scan contact. The later episode still failed after clearing because a new
  scene epoch reapplied the global 80% coverage gate; that is a separate
  workflow-stage issue.

## Rollback / 回退

Pre-change files, SHA256 values, and restore commands are stored in:

```text
backups/safe_hybrid_nbv_20260804-172512/
```
