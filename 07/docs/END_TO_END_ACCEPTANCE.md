# Easy/Median End-to-End Acceptance

## Purpose

`evaluate_end_to_end.py` evaluates the complete observation-limited task:

```text
RGB-D bootstrap and active views
-> heuristic next-best-view ranking
-> visible target point cloud
-> GraspNet candidates
-> geometric obstacle filtering
-> optional local clear
-> physical grasp and lift
```

It measures whether the complete hand-tuned 07 task is completed.

## Input Contract

- Named Easy/Median cases from `scenes/generate.py`.
- A deterministic seed interval.
- The GPU environment at `../.venv-gpu` and `THINKGRASP_ROOT`.

The evaluator always uses `--selection-mode geometric`. It does not enable
MuJoCo clone candidate probes and does not pass object truth to the policy.

## Output Contract

Each output directory contains:

- `logs/<case>_seed<seed>.log`: full child-process output and exact command;
- `run_records.json`: one structured record per completed run;
- `summary.json`: aggregate metrics and acceptance checks;
- `summary.md`: human-readable per-case report.

Task failure, process crash, timeout, non-target contact, and non-target motion
are reported separately. Disturbance is parsed from every real grasp attempt,
not only the final status line; planned local-clear motion is excluded.
`--resume` is enabled by default and reuses logs that already contain a complete
final status line.

## Smoke Test

```bash
cd /home/zhengqi-sun/桌面/search-eat/07
./tools/run-acceptance.sh \
  --cases single_cube x_partial_occlusion \
  --seed-count 1 \
  --output-dir results/end_to_end/smoke-20260714
```

## Full Easy/Median Acceptance

```bash
cd /home/zhengqi-sun/桌面/search-eat/07
./tools/run-acceptance.sh \
  --cases \
    single_cube adjacent_touching y_adjacent_touching \
    x_partial_occlusion y_partial_occlusion full_occlusion \
    median_partial_multi_occlusion median_full_multi_occlusion \
  --seed-start 400 \
  --seed-count 5 \
  --search-candidates 96 \
  --max-active-views 4 \
  --max-easy-pushes 2 \
  --min-overall-success-rate 0.75 \
  --min-case-success-rate 0.50 \
  --require-pass \
  --output-dir results/end_to_end/easy-median-seeds400-404
```

The thresholds describe task-level acceptance for the hand-tuned reference
policy, including process reliability and non-target disturbance.

## Rollback

The pre-cleanup evaluator, learned runner, and historical source snapshots are
preserved under
`../recycle/20260721-generalized-clear-grasp-cleanup/files/`. Restore the
complete original layout with that bundle's `restore.sh`; it refuses to
overwrite current files.
