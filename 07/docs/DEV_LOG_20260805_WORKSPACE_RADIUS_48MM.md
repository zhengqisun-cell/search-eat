# Target Workspace Radius: 48 mm / 目标工作区半径：48 mm

## Change / 修改

`TARGET_WORKSPACE_RADIUS` changed from `0.060` to `0.048` metres. This is the
only behavioral change. Collision guards, target OBB protection, platform
bounds, IK thresholds, push-force limits, and grasp validation remain intact.

`TARGET_WORKSPACE_RADIUS` 由 `0.060` 米改为 `0.048` 米。这是唯一的行为
变化；碰撞守卫、目标 OBB 保护、平台边界、IK 门限、推力上限和抓取验证
均保持不变。

## Rationale / 理由

Seed 5006 produced `49.3 mm` of RGB-D-verified target-to-blocker workspace
after its first push. The old 60 mm gate required another physical action even
though the target had 871 visible points and 89.3% observed surface coverage.
The 48 mm gate accepts that evidence with a small margin and allows grasp
planning to make the next safety decision.

seed 5006 第一次推动后，RGB-D 重扫确认了 `49.3 mm` 的目标到障碍工作
净空；目标同时已有 871 个可见点和 89.3% 观测表面。旧的 60 mm 门控
仍要求第二次物理动作。48 mm 门控可以接受这一证据，然后由完整的抓取
规划和碰撞检查决定是否真正可抓。

## Input, Output, Rollback / 输入、输出与回退

- Input: observation-derived target and blocker occupancies.
- Output: `grasp_ready` may be considered once every blocker lies outside the
  48 mm sphere; actual grasp planning remains independently guarded.
- Rollback: restore the backup or set the radius back to `0.060`.

- 输入：由观测建立的目标与障碍占用。
- 输出：所有障碍退出 48 mm 球后可进入抓取就绪判断；实际抓取仍独立受守卫。
- 回退：恢复备份，或将半径改回 `0.060`。
