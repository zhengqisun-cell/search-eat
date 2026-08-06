# Hybrid Wrist-Camera NBV / 混合腕部相机 NBV

## Purpose / 目的

The established target-view controller is sealed behind the default
`legacy` backend. The opt-in `hybrid` backend combines three observation
objectives without changing the default task flow:

1. explain globally unknown workspace frontiers;
2. discover and complete target evidence in closed loop;
3. explain one provisional gripper-approach corridor before physical action.

现有目标视角控制器已封装为默认 `legacy` 后端。只有显式选择
`hybrid` 时，才依次解释全局未知工作区、目标证据和一条临时夹爪
接近走廊。

## Runtime Contract / 运行契约

- Entry: `--nbv-backend legacy|hybrid|safe_hybrid`; default is `legacy`.
- Input: fused RGB-D target/obstacle evidence, workspace grids, camera poses,
  robot state, and scalar thresholds.
- Output: an immutable phase decision and JSON-safe corridor evidence.
- Excluded: case names, MuJoCo object body poses, and object qpos truth.
- The corridor stage is an observation objective, not final grasp IK or
  whole-arm collision certification.

- 入口：`--nbv-backend legacy|hybrid|safe_hybrid`，默认为 `legacy`。

`safe_hybrid` was added later as a route-level extension. Its implementation,
evidence, and rollback are documented in
`DEV_LOG_20260804_SAFE_HYBRID_NBV.md`; the phase arbitration described here is
unchanged.
- 输入：融合 RGB-D 目标/障碍证据、工作区网格、相机位姿、机器人状态和门限。
- 输出：不可变阶段决策和可写入 JSON 的走廊证据。
- 禁止输入：场景名称、MuJoCo 物体 body 位姿和物体 qpos 真值。
- 走廊阶段只负责“看清”，不取代最终抓取 IK 和整机械臂碰撞检查。

## Files / 文件

- `core/nbv_policy.py`: backend interface, phase arbitration, and provisional
  corridor evidence.
- `core/active_view_planning.py`: optional soft score for corridor visibility.
- `workflow.py`: CLI wiring, phase loop, failure handling, and result logging.
- `tests/test_nbv_policy.py`: legacy isolation, hybrid phase order, and grid
  evidence tests.

## Rollback / 回退

Pre-change files, SHA256 hashes, and exact restore commands are stored in:

`backups/combined_wrist_nbv_20260804-164900/`

回退不需要删除其他未提交改动；只恢复该目录 `README.md` 列出的相关文件。
