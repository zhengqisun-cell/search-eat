# Development Log: Target-Hypothesis Workspace NBV

Date: 2026-07-29

## Purpose / 目的

Replace the hidden-target global-search stop condition from a fixed platform
coverage percentage to an observation-derived question: does any unexplained
region large enough to contain the target remain?

把隐藏目标全局搜索的停止条件，从固定平台覆盖率改为一个纯观测问题：是否仍有
足以容纳目标、但尚未解释的区域？

## Inputs / 输入

- measured empty-workplane cells from RGB-D;
- segmented obstacle point clouds and observed XY OBBs;
- wrist-camera positions from robot kinematics;
- per-view fine-grid frustum membership;
- known minimum target XY footprint.

- RGB-D 实测空台面网格；
- 分割后的障碍点云与观测 XY OBB；
- 机器人运动学得到的腕部相机位置；
- 每视角细网格视锥范围；
- 已知目标最小 XY 占地尺寸。

No MuJoCo target body pose, blocker body pose, or object qpos enters this
decision. / 本决策不读取 MuJoCo 目标或障碍 body 位姿、物体 qpos。

## Outputs / 输出

`WorkspaceCoverageState` now records target-sized hypothesis cells,
unattributed cells, under-observed blocker shadows, resolved shadows,
search-priority cells, likely occluders, and a stop reason.

`WorkspaceCoverageState` 现在记录目标尺寸假设、未归因区域、证据不足阴影、
已解决阴影、搜索优先区域、主要遮挡物和停止原因。

## Runtime Flow / 在线流程

1. Remove measured empty platform and observed object footprints.
2. Erode remaining unknown space by the target footprint.
3. Cast camera-to-cell XY rays through observed obstacle OBBs.
4. Keep unattributed and under-observed shadows as NBV frontiers.
5. Execute a guarded view and rebuild the map from real RGB-D.
6. Stop on direct target evidence or an empty unresolved set.

1. 排除已测空台面和已观测物体占地；
2. 按目标占地尺寸过滤剩余未知区；
3. 从历史相机位置向候选网格发射 XY 射线并检查障碍 OBB；
4. 将未归因和证据不足阴影保留为 NBV frontier；
5. 安全执行视角并用真实 RGB-D 重建；
6. 目标直接出现或未解决集合为空时停止。

## Rollback / 回退

Set `TARGET_HYPOTHESIS_NBV_ENABLED=False` to restore legacy coverage-based
stopping. Pre-change files are stored under:

设置 `TARGET_HYPOTHESIS_NBV_ENABLED=False` 可恢复旧覆盖率停止逻辑。修改前
文件位于：

`../.backups/07/target_hypothesis_nbv_20260729_173314/`
