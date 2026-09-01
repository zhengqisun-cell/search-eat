# Clearing Handoff, Target Guard, And Verified Return

## Purpose / 目的

Repair three downstream failures found after the safe-roadmap NBV survey, and
restore clearing collision protection for the platform and target.

修复 safe-roadmap NBV 扫描之后的三个清障故障，并恢复清障阶段
对平台和目标的碰撞保护。

## Inputs And Outputs / 输入输出

- Input: the latest fused RGB-D scan, observation-derived occupancies, measured
  robot joints, and an observation-safe push candidate.
- Output: an ordered clearing-blocker list, a verified return route to HOME,
  and either a geometrically safe push plan or an explicit rejection reason.
- 输入：最新融合 RGB-D、观测占用、机器人实测关节和候选推动。
- 输出：清障候选顺序、已验证的 HOME 返程，以及安全推动计划
  或明确拒绝原因。

Object qpos truth is not used by these planners. Simulator contacts and object
motion remain execution-time safety and audit evidence only.

这些规划器不读取物体 qpos 真值。仿真接触和物体运动仅用于
执行期安全中止与离线审计。

## Changes / 修改

1. `search_clear_occluder_order()` sends an already located target's direct
   workspace blocker into clearing even when hidden-target hypotheses are empty.
2. Every successful scan segment records its measured start pose. Clearing
   first uses `verified_scan_retrace`; stale or incomplete records fall back to
   the existing observation-safe generic route search.
3. Local-clear planning supplements sparse target points with an
   observation-derived target OBB support prism. This prevents a gripper root
   or pad from passing between sampled surface points.
4. Pad geoms are no longer excluded from target or platform checks. Runtime
   clearing guards now include the platform, target, and all clutter. Only the
   selected blocker's planned contact surface may be phase-authorized.

1. 目标已定位时，即使隐藏目标假设列表为空，也会把当前直接
   工作区阻挡物交给清障流程。
2. 每段成功扫描运动记录实测起点；清障前优先倒序复用，
   记录过期时才回退到原通用安全路线。
3. 用观测目标 OBB 支撑棱柱补足稀疏点云，防止爪根或 pad
   从表面采样点之间穿过目标。
4. pad 不再被目标/平台检查忽略；执行守卫包含平台、目标
   和所有障碍，只允许当前指定障碍的计划推面接触。

## Verification / 验证

- `.venv-gpu/bin/python -m pytest -q`: `305 passed`.
- Seed 5006: direct blocker handoff worked; `verified_scan_retrace` returned to
  HOME, then `clutter_00` moved 77.3 mm with 1.3 mm lateral drift. A later
  second push had no collision-safe candidate under the restored pad guards.
- Seed 5008: reached `grasp_ready`; two pushes moved `clutter_02` by 85.2 mm
  and 20.3 mm. Final evidence was 3028 target points, 87.7% observed surface,
  and a clear 60 mm target workspace. No target/platform contact occurred.
- Seed 5009: the formerly unavailable return route succeeded repeatedly via
  `verified_scan_retrace`. A later third approach still stopped on the existing
  unauthorized-contact/high-load guard; this is a separate residual execution
  issue, not a return-route failure.

Evidence: `results/nbv_triple_shadow_route_shadow_20260805/clear_connected_fix_20260805/`.

## Rollback / 回退

Restore the files listed in:
`backups/clearing_handoff_guard_route_20260805-152756/README.md`.

按上述备份 README 中的命令可逐文件恢复本轮修改。
