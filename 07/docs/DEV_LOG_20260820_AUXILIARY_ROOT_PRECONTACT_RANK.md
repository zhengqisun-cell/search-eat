# Auxiliary-Root Precontact Ranking / 爪根预接触排序

## Purpose / 用途

Large-blocker `fixed_pad` pushes may place a jaw root in front of the intended
pad along the precontact path. The executor correctly stops when this auxiliary
root contact moves the blocker by more than `3 mm` or tilts it by more than
`3 deg`, but the old joint selector could still prefer that plan because it had
larger unrelated-obstacle clearance.

大障碍的 `fixed_pad` 推动中，爪根可能比预定夹垫更早碰到障碍。
执行器会在这种辅助接触已导致障碍位移超过 `3 mm` 或倾斜超过
`3 deg` 时正确中止，但旧联合选择器可能因该方案对其他物体的净空较大
而仍然选中它。

## Inputs And Outputs / 输入与输出

`auxiliary_root_precontact_risk()` receives the RGB-D-derived blocker proxy,
the robot model, and the planned precontact/contact joint states. It samples 17
states and reports the first nominal-contact fraction for the two jaw roots and
two pads. It does not read object pose truth.

`auxiliary_root_precontact_risk()` 输入 RGB-D 建立的障碍占用代理、机械臂
模型及预接触/接触关节状态；沿路径采样 17 个状态，输出两个爪根
和两个夹垫首次进入名义接触的路径比例。本函数不读取物体位姿真值。

## Decision Contract / 决策契约

1. Every root and pad plan still completes the existing IK, whole-arm swept
   collision, platform, target, blocker, and retreat checks.
2. A `fixed_pad` plan receives a risk penalty only when a root reaches nominal
   contact at least one sample interval before the pad.
3. A complete root plan then wins over the risky pad plan. If no complete root
   plan exists, the pad plan may still run under the unchanged execution guard.
4. Runtime `3 mm / 3 deg` limits and all collision tolerances are unchanged.

1. 爪根和夹垫方案仍需完整通过原有 IK、整机扫掠碰撞、平台、目标、
   障碍和回撤检查。
2. 只有当爪根至少比夹垫早一个采样段进入名义接触时，才对
   `fixed_pad` 方案加风险惩罚。
3. 若存在完整可行的爪根方案，则优先选它；若爪根方案不可用，
   夹垫方案仍可在原执行守卫下尝试。
4. 执行期 `3 mm / 3 deg` 条件及全部碰撞容差保持不变。

## Verification / 验证

- Unit/regression suite: `423 passed, 3 subtests passed`.
- `full_occlusion` no-grasp regression reached `grasp_ready` with 1,830 target
  points, `86.8%` observed surface, and a clear `48 mm` target workspace.
- Push sequence: root `38 mm` success; root zero-motion guarded abort; alternate
  root `51 mm` success. No target or non-target motion violation was reported.

## Rollback / 回退

See `backups/auxiliary_root_precontact_rank_20260820_164732/RESTORE.md`.
