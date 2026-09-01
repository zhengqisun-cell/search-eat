# Root-To-Pad Planning Fallback / 爪根到爪尖的规划回退

## Purpose / 目的

Large single blockers prefer the broad `fixed_root` contact surface. Some arm
poses, however, make every root candidate fail IK or swept-geometry safety even
though a smaller fingertip contact remains feasible. Both target-workspace
clearing and hidden-target reveal planning now perform one guarded `fixed_pad`
search after the root search is completely exhausted.

大型单障碍优先使用较宽的 `fixed_root` 接触面。但在某些机械臂姿态下，
所有爪根候选都会因 IK 或扫掠碰撞检查失败，而体积更小的爪尖仍可能可达。
现在目标工作区清障与隐藏目标揭露推动都会在爪根搜索完全耗尽后，额外
进行一次受守卫的 `fixed_pad` 搜索。

## Program Flow / 程序流程

```text
select scale-aware contact mode
-> evaluate every fixed_root candidate
-> root candidate accepted? yes: return root plan
-> no: single blocker and fallback enabled?
-> no: return original failure
-> yes: rebuild candidates with fixed_pad
-> rerun height, IK, full-arm sweep, target OBB, platform and unload checks
-> return pad plan only if every guard passes
```

```text
按观测尺度选择接触模式
-> 检查所有 fixed_root 候选
-> 有爪根候选通过：返回爪根方案
-> 全部失败：是否为单障碍且开启回退？
-> 否：返回原失败
-> 是：用 fixed_pad 重建候选
-> 重新检查高度、IK、整机扫掠、目标 OBB、平台和卸力路线
-> 只有全部通过才返回爪尖方案
```

## Inputs And Outputs / 输入与输出

- Input: the same RGB-D occupancies, target cloud, robot state and platform
  bounds used by the root planner.
- Output: a normal `PushPlan` whose `contact_mode` is `fixed_pad`, or `None`.
- Diagnostics: `root_to_pad_fallback`, root rejection details, fallback mode
  and fallback outcome.
- Runtime stage logs print `contact_fallback=fixed_root->fixed_pad`, the root
  rejection trigger, and whether the pad search selected a plan.
- Information boundary: no case name or object qpos truth enters planning.
- Scope: the retry is enabled for one observed blocker only. Coupled-blocker
  pushes remain root-only because a fingertip cannot safely transfer force
  across the group.

- 输入：与爪根规划相同的 RGB-D 占用、目标点云、机器人状态和平台边界。
- 输出：`contact_mode=fixed_pad` 的普通 `PushPlan`，或 `None`。
- 诊断：记录爪根拒绝详情、爪尖回退模式和最终结果。
- 运行日志直接显示 `contact_fallback=fixed_root->fixed_pad`、爪根失败原因和
  爪尖搜索是否选中方案。
- 信息边界：规划不读取场景名或物体 qpos 真值。
- 作用范围：仅单障碍允许回退；相邻障碍整体推动仍只使用爪根，因为爪尖
  无法可靠地向整个障碍组传递推力。

## Rollback / 回退

Set `CLUTTER_PUSH_ROOT_TO_PAD_FALLBACK = False` for an immediate behavioral
rollback, or restore the files from
`backups/target_reveal_root_to_pad_20260805-162459/` for only this extension.
The earlier local-clear baseline remains in
`backups/root_to_pad_fallback_20260805-155631/`.

将 `CLUTTER_PUSH_ROOT_TO_PAD_FALLBACK` 设为 `False` 可立即恢复纯爪根行为；
只撤销本次隐藏目标扩展时，可恢复
`backups/target_reveal_root_to_pad_20260805-162459/`；更早的局部清障基线仍在
`backups/root_to_pad_fallback_20260805-155631/`。

## Verification / 验证

- Static and unit regression after extending the fallback to hidden-target
  reveal planning: `309 passed`.
- Seed 5006 reproduced the original first `fixed_root` push (`77.3 mm`).
- During the second clear request, all root candidates were exhausted and the
  planner regenerated two straight `fixed_pad` direction families (`+X` and
  `-Y`). Both pad families remained unavailable because their independently
  recomputed IK/orientation checks failed, so no unsafe second action ran.
- Result:
  `results/nbv_triple_shadow_route_shadow_20260805/root_to_pad_fallback_seed5006.json`.
- A dedicated hidden-target smoke run limited target-search NBV to two views.
  It reached 82.4% workspace coverage, kept the target hidden, then logged
  `contact_fallback=fixed_root->fixed_pad` for `clutter_00` and later
  `clutter_02`. Both pad searches independently tested 192 IK configurations
  and remained unavailable; therefore the integration is verified, but this
  seed is not claimed as a successful clear.
- Smoke result:
  `results/diagnostics/seed5006_hidden_reveal_pad_fallback_smoke.json`.

- 将回退扩展到隐藏目标揭露规划后的静态与单元回归：`309 passed`。
- seed 5006 复现了原先的第一次 `fixed_root` 推动，实际位移 `77.3 mm`。
- 第二次清障时，爪根候选耗尽后，规划器确实重建了 `+X` 和 `-Y`
  两组爪尖正推候选。它们在各自重新计算的 IK/姿态检查中仍失败，
  因此没有执行不安全的第二次动作。
- 专门的隐藏目标 smoke 将目标补扫限制为两个视角。扫描覆盖率达到
  `82.4%` 且目标保持隐藏，随后 `clutter_00` 和 `clutter_02` 均明确记录
  `contact_fallback=fixed_root->fixed_pad`。两次爪尖搜索各自独立测试
  `192` 组 IK，但仍不可达；因此只能确认回退链已接通，不能把该 seed
  宣称为清障成功。
- smoke 结果：
  `results/diagnostics/seed5006_hidden_reveal_pad_fallback_smoke.json`。
