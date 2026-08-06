# Production NBV Replacement / 主流程 NBV 替换

## Purpose / 目的

Replace the selectable historical NBV adapters with the tested
`safe_roadmap` implementation, while allowing a survey that explicitly
understands a blocker shadow to transfer control to clearing below the ideal
80% geometric coverage target.

用已验证的 `safe_roadmap` 取代可选历史 NBV 后端。同时将“达到理想
80% 覆盖”与“已明确理解障碍阴影，可以转入清障”分开记录。

## Interface / 接口

- Runtime backend: `safe_roadmap` only.
- Runtime scan policy: `dynamic_only` only; HOME remains a startup/transit pose.
- `evaluate_workspace_survey(...) -> WorkspaceSurveyGate` is the sole
  scan-to-action gate.
- Inputs are RGB-D coverage, view history, unresolved target-sized regions,
  blocker-shadow attribution, and candidate-exhaustion evidence.
- Case names and simulator object poses are not accepted.

## Gate Semantics / 门控语义

Preferred completion:

```text
accounted coverage >= 0.80 and distinct online views >= 3
```

Shadow-clearing transfer:

```text
coverage >= 0.75
and distinct online views >= 3
and unresolved target-sized regions remain
and at least one named blocker owns positive shadow hypothesis cells
and that blocker closes the open frontier
and no safe online camera candidate remains
```

The second condition authorizes only blocker clearing. It does not declare the
scene fully scanned and does not bypass target-point, surface, workspace, IK,
or collision gates for grasping.

## Archived Code And Rollback / 旧代码与回退

- Historical backend source: `recycle/legacy_nbv_20260804-182239/`.
- Full pre-change snapshot: `backups/nbv_replacement_20260804-182239/`.
- Run the copy commands in `RESTORE.txt` to restore the previous interface.

## Verification / 验证

- Focused policy and workspace tests: `37/37` passed.
- Full suite: `288/288` passed.
- Randomized `full_occlusion`, seed `4200`: `76.36%` accounted coverage,
  three online views, `87` hypothesis cells attributed to `clutter_00`, and
  `blocker_shadow_understood`. The workflow entered `search clear` and tried
  `clutter_00`; clearing was rejected before contact because one direction had
  no workspace exit and the other had no acceptable IK (`12.5 mm` best final
  error). No contact, push, or object motion occurred.
- Canonical `full_occlusion`: `57.31%`, one online view, and therefore no
  semantic transfer. It correctly returned `dynamic_coverage_unreachable`.

结论：NBV 到清障的阶段接线已生效，但 seed 4200 的操纵可达性仍是
独立瓶颈；本次没有为了追求结果而放宽 IK 或平台安全条件。
