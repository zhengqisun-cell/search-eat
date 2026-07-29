# Safe Runtime Code Cleanup / 运行时代码安全清理

Date / 日期: 2026-07-29

## Purpose / 目的

Remove superseded or unreachable runtime code without changing the current
observation-driven NBV, obstacle clearing, relocation, grasping, or safety
behavior.

删除已被替代或无法到达的运行时代码，同时保持当前基于观测的 NBV、清障、
搬移、抓取和安全行为不变。

## Inputs And Outputs / 输入与输出

- **Inputs / 输入:** the active `07` Python runtime, its tests, and generated
  symbol catalog.
- **Outputs / 输出:** a smaller active runtime, historical files under
  `recycle/`, synchronized documentation, and regression-test evidence.
- **Runtime interface / 运行接口:** `main.py`, `run.sh`, and all current CLI
  behavior remain the public interface.

## Removed From The Active Runtime / 从活动运行时移除

- The infeasible vertical dual-fingertip push branch and its dedicated IK,
  configuration, telemetry aliases, and tests.
- The unsafe historical platform-edge push fallback and its no-op CLI options.
- Uncalled wrappers and duplicate helpers in active-view, clutter, grasp,
  RGB-D, and push modules.
- The superseded shape benchmark generator and evaluator tail.
- Historical root-level backups; these were moved intact to `recycle/`.

已移除不可实现的竖直双爪尖推动分支、旧平台边缘推动回退、无效 CLI、零调用
包装器与重复辅助函数，以及旧形状基准生成/评估代码。根目录历史备份未删除，
而是完整移入 `recycle/`。

## Preserved Behavior / 保留行为

- Large or coupled blockers use the broad `fixed_root` straight-push surface.
- Compact single blockers may use `fixed_pad`.
- Target-directed and workspace-search NBV remain observation driven.
- Strict IK, platform, target, clutter, effort-residual, retreat, and rescan
  guards remain enabled.
- Existing relocation and grasp execution interfaces remain unchanged.

## Rollback / 回退

The pre-cleanup files and SHA256 manifest are stored at:

```text
recycle/code_cleanup_20260729-150243/
```

Restore the saved files from the repository root with:

```bash
cp -a recycle/code_cleanup_20260729-150243/before/. .
```

Historical backups moved during cleanup are at:

```text
recycle/historical_backups_20260729/
```

## Verification / 验证

The cleanup is accepted only after:

1. full Python compilation;
2. the complete `unittest` suite;
3. repeated NBV, scene, structure, and end-to-end planning regressions;
4. a headless MuJoCo scenario smoke test.

### Recorded Results / 实际结果

- Full compile: passed.
- Complete unit suite: `143/143` passed.
- Focused NBV, planning, and structure suite: `124/124` passed twice.
- `single_cube` exposure smoke: success in `1.91 s`, 810 observed target
  points, estimated surface ratio `0.863`.
- `partial_occlusion` exposure smoke: success in `51.84 s`; one `fixed_pad`
  push moved the blocker by the planned `59 mm` with about `2 mm` lateral
  drift, then matched-view rescanning raised target points to 6198 and surface
  ratio to `0.977`.
- Full `single_cube` grasp smoke: checkpoint loading succeeded, but this
  process reported `torch cuda not available`; the supported CPU fallback
  generated candidates but all were rejected by existing pre-close/IK safety
  gates. No grasp motion occurred. This is recorded as an environment-limited
  end-to-end check, not as a passing grasp result.

完整编译、全部单元测试和两次重点回归均通过。两个 RGB-D 场景级暴露测试
通过；完整抓取烟测因当前进程不可用 CUDA 而未进入抓取动作，已如实记录，
没有把它计作成功。
