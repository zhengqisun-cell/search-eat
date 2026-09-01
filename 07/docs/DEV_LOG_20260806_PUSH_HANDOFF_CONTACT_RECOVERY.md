# Push Handoff And Contact Recovery / 推动交接与接触恢复

## Purpose / 目的

This change fixes a failure chain in which a valid push was stopped by a strict
tracking gate, a full reverse trajectory pulled the blocker back, and the next
scan discarded still-valid observations after near-zero motion.

本次修复针对一条连锁失败：有效推动被过严的跟踪门控中止，完整逆轨迹回撤又把
障碍拉回，而后续扫描在物体几乎未移动时仍丢弃了有效的旧观测。

## Inputs And Outputs / 输入与输出

- Input: RGB-D observations, observed occupancy, planned push waypoints,
  measured robot joints, planned-contact state, and simulator contact/motion
  truth allowed by the current experimental boundary.
- 输入：RGB-D 观测、观测占用、规划推动路点、机器人实测关节、计划接触状态，
  以及当前实验边界允许的仿真接触与物体运动真值。
- Output: push status and telemetry, contact-release recovery evidence,
  scene-change classification, preserved stationary RGB-D evidence, and final
  `grasp_ready` evidence.
- 输出：推动状态与遥测、接触释放恢复证据、场景变化分类、静止场景中保留的
  RGB-D 证据和最终 `grasp_ready` 证据。

## Changes / 修改

1. `core/push_path_controller.py` keeps the normal 1 mrad tracking limit for
   free-space motion and permits 3 mrad only during a confirmed planned push.
   It can stop an unload trajectory as soon as the selected contact is released.
2. `core/push_plan_executor.py` unloads along measured joint history only until
   contact release, then uses collision-checked free-space recovery. Recovery
   TCP speed and acceleration are capped.
3. `workflow.py` counts a blocker as explored only after measured scene motion
   and RGB-D verification. A zero-motion attempt does not consume exploration
   completion and preserves the prior scan as stationary evidence.
4. `core/config.py` exposes the confirmed-contact limit, recovery speed limits,
   and contact-release settling window as independent parameters.

1. `core/push_path_controller.py` 对自由空间运动继续使用 1 mrad 跟踪上限，
   只在已确认的计划推动阶段允许 3 mrad；卸力轨迹在接触释放后立即停止。
2. `core/push_plan_executor.py` 沿实测关节历史只回退到接触释放，之后执行经碰撞
   检查的自由空间恢复，并限制恢复阶段的 TCP 速度和加速度。
3. `workflow.py` 只在测得场景移动且 RGB-D 验证通过后才将障碍标记为已探索。
   零位移尝试不会假冒完成，并保留旧扫描作为静止证据。
4. `core/config.py` 独立暴露已确认接触跟踪上限、恢复速度上限和接触释放稳定窗口。

## Non-Conflict Check / 功能互斥检查

- The relaxed tracking limit is gated by both `phase == "push"` and confirmed
  planned contact; approach, scan, retreat, and recovery retain the strict limit.
- Contact-release stopping is enabled only for unload; normal path execution is
  unchanged.
- Prior RGB-D evidence is reused only when measured scene motion is below the
  scene-change threshold; moved geometry still forces a fresh scene epoch.
- Zero-motion recovery and successful-clear accounting use separate budgets and
  cannot mark the same failed attempt as completed.

- 放宽跟踪门限必须同时满足 `phase == "push"` 和已确认计划接触；接近、扫描、
  撤离和恢复仍使用严格门限。
- 接触释放停止只在卸力阶段启用，普通路径执行不变。
- 只有实测场景移动低于场景变化门限时才复用旧 RGB-D；物体真正移动仍会
  开启新的 scene epoch。
- 零位移恢复预算与成功清障计数相互独立，失败尝试不会被标记为已完成。

## Verification / 验证

- Static and unit regression: `294 passed`.
- Seed 5006 no-grasp run: `grasp_ready` in 200.852 s.
- Coverage before first physical action: 0.8316.
- Push 1: 35.0 mm planned, 34.88 mm actual, 0.79 mm lateral drift,
  2.06 N peak force.
- Push 2: 53.32 mm planned, 48.60 mm actual, 5.33 mm lateral drift,
  2.18 N peak force; endpoint shortfall triggered a safe RGB-D rescan.
- Final evidence: 1676 target points, 0.833 observed-surface ratio, clear
  48 mm workspace, no unplanned robot contacts, and no non-target displacement.

- 静态与单元回归：`294 passed`。
- seed 5006 无抓取运行：200.852 s 后达到 `grasp_ready`。
- 首次物理动作前覆盖率：0.8316。
- 第一次推动：计划 35.0 mm，实际 34.88 mm，横向漂移 0.79 mm，峰值力 2.06 N。
- 第二次推动：计划 53.32 mm，实际 48.60 mm，横向漂移 5.33 mm，峰值力
  2.18 N；终点短缺会触发安全 RGB-D 重扫。
- 最终证据：1676 个目标点、0.833 观测表面比、48 mm 工作区清空，无计划外
  机器人接触，也无非目标位移。

Result / 结果：
`results/diagnostics/seed5006_handoff_contact_recovery_nograsp.json`

## Rollback / 回退

Backup / 备份：
`backups/push_handoff_contact_recovery_20260806-181003/`

Run the restore commands documented in the backup `README.md`, then rerun the
targeted regression tests. 执行备份 `README.md` 中的恢复命令，然后重跑定向回归测试。
