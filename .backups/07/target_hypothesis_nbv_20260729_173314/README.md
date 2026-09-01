# Target-Hypothesis NBV Backup / 目标假设 NBV 备份

This directory preserves the files immediately before the target-placement
hypothesis map was added on 2026-07-29.

本目录保存 2026-07-29 加入目标位置假设图之前的文件。

## Scope / 范围

- `workspace_nbv.py`
- `clutter_perception.py`
- `config.py`
- `workflow.py`
- `test_workspace_nbv.py`
- `RGBD_ACTIVE_VIEW_FLOWCHART.html`

The SHA256 values are recorded in the Codex execution log for this change.
本次修改的 Codex 执行日志中记录了各文件的 SHA256。

## Restore / 恢复

Restore only the file that needs rollback. For example:
只恢复确实需要回退的文件，例如：

```bash
cp ../.backups/07/target_hypothesis_nbv_20260729_173314/workspace_nbv.py \
  core/workspace_nbv.py
```

Do not restore the whole directory over a dirty worktree because these files
already contained earlier project changes.

不要在脏工作区中整体覆盖恢复，因为这些文件在本次修改前已经包含其他项目改动。
