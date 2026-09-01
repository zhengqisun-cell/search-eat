# Grasp Approach Clearance Diagnostics / 抓取接近净空诊断

## Purpose / 目的

This document first records the clearance-only diagnostic baseline, then the
small follow-up repair that replaces noisy target-point path collision with a
robust target OBB. Candidate ranking, IK, clearing, and execution remain
unchanged.

本文先记录只增加净空日志的诊断基线，再记录后续的小范围修复：使用稳健目标
OBB 代替带噪目标点进行路径碰撞检查。候选排序、IK、清障和执行逻辑不变。

## Inputs And Outputs / 输入与输出

- Input: the same observed point clouds, occupancy OBBs, robot FK, and sampled
  joint route already used by the existing safety check.
- Output: each `rejection_details` entry now includes
  `minimum_signed_clearance`, `nominal_clearance`, `safety_margin`,
  `estimated_penetration`, `path_sample`, `path_sample_count`,
  `joint_fraction`, and `clearance_reference`.
- `clearance_reference=target_points` means the distance is measured against
  the target cloud. `observed_obstacle_occupancy` means it is measured against
  an observed obstacle occupancy model.

- 输入：原安全检查已经使用的观测点云、占用 OBB、机器人正运动学和采样关节路线。
- 输出：每条 `rejection_details` 增加带符号净空、名义间距、安全余量、估算穿入、
  路径采样位置和测量参考对象。
- `target_points` 表示测量目标点云；`observed_obstacle_occupancy` 表示测量
  观测障碍占用。

Signed clearance is positive outside the nominal collision geometry, zero at
its surface, and negative inside it. `estimated_penetration` is
`max(-minimum_signed_clearance, 0)`.

带符号净空在碰撞体外为正、表面为零、内部为负；`estimated_penetration`
等于负净空的非负部分。

## Robust Target OBB Repair / 稳健目标 OBB 修复

### Program Flow / 程序流程

1. Keep the fused/completed target cloud as the GraspNet input.
2. Voxel-deduplicate the same cloud and reject sparse extremes with the
   configured 2nd/98th percentiles.
3. Fit one upright XY-oriented bounding box with a robust Z interval by reusing
   `observed_occupancy.build_occupancy()`.
4. Cache that OBB for the perception cycle, then use SAT signed clearance to
   check both pads and both finger roots along the sampled pregrasp route.
5. Keep the existing point-cloud bilateral closure preflight for the final
   grasp contact decision.

1. 融合/补全目标点云继续原样传给 GraspNet。
2. 对同一目标点云做体素去重，并用 2%/98% 分位过滤稀疏极值。
3. 复用 `observed_occupancy.build_occupancy()`，拟合水平旋转 OBB 和稳健 Z 范围。
4. 在一个感知周期内缓存该 OBB，再用分离轴定理检查两块夹垫和两侧指根的
   预抓取采样路线。
5. 最终是否能形成双侧夹持，仍由原有的点云闭合预检决定。

### Interface Boundary / 接口边界

- Input: `target_points: (N, 3)` in world coordinates.
- Safety output: `safe`, first blocking geom, signed clearance, path sample,
  `clearance_reference=filtered_target_obb`, and fitted OBB diagnostics.
- The obstacle path check already uses `ObservedOccupancy`; this change only
  removes raw target-point noise from target self-collision checks.
- No simulator target pose, case name, or object-truth geometry is consumed.

- 输入：世界坐标系中的 `target_points: (N, 3)`。
- 安全输出：安全标志、首个阻挡几何、带符号净空、路径采样位置、
  `filtered_target_obb` 参考类型和拟合 OBB 诊断值。
- 障碍路径检查原本就使用 `ObservedOccupancy`；本次只消除目标自身碰撞检查中
  原始噪点造成的误判。
- 不读取仿真目标位姿、场景名称或物体真值几何。

## Verification / 验证

- Diagnostic baseline tests: `408 passed, 3 subtests passed`.
- Target OBB repair tests: `409 passed, 3 subtests passed`.
- Runtime diagnostic:
  `results/diagnostics/y_partial_grasp_clearance_diagnostics_final2_20260818.json`.
- Runtime OBB regression:
  `results/diagnostics/y_partial_target_obb_preflight_final_20260818.json`.
- Target-derived pregrasp rejections fall from 113 raw-point rejections to 3
  robust-OBB rejections. The remaining 121 path rejections come from the
  already-existing observed obstacle occupancy check.
- The run still ends at `clear_action_unavailable` because the later push
  planner reports `no_safe_push_candidate`; that downstream result is outside
  this repair.

- 诊断基线测试：`408 passed, 3 subtests passed`。
- 目标 OBB 修复测试：`409 passed, 3 subtests passed`。
- 运行时诊断文件：
  `results/diagnostics/y_partial_grasp_clearance_diagnostics_final2_20260818.json`。
- OBB 回归文件：
  `results/diagnostics/y_partial_target_obb_preflight_final_20260818.json`。
- 目标几何导致的预抓取拒绝由 113 条原始点拒绝降至 3 条稳健 OBB 拒绝；
  剩余 121 条来自原本已有的观测障碍占用检查。
- 该回合仍以 `clear_action_unavailable` 结束，因为后续推动规划返回
  `no_safe_push_candidate`；这不属于本次修复范围。

## Stationary Grasp-Retry Evidence / 静态抓取重试证据

When a direct-grasp probe generates no executable candidate, no physical action
has occurred. The next perception cycle now seeds fusion with the preceding raw
RGB-D views and revisits the camera poses that contributed the most target
points. This context is consumed once. A real push still advances the scene
epoch and invalidates changed geometry through the existing clear coordinator.

当直接抓取探测没有生成可执行候选时，场景并未发生物理变化。
下一个感知周期现在会使用上一轮原始 RGB-D 视角作为融合起点，并
重访目标点贡献最大的相机位姿。该上下文只消费一次；真实推动
仍由既有清障协调器递增场景版本并使变化区域的旧几何失效。

Runtime regression:

- Before repair: the HOME-only follow-up replaced `761` retained target points
  with `0`, then incorrectly returned to target-search clearing.
- After repair: HOME contributes `0` new points but the fused scan remains at
  `761`; targeted refinement later raises it to `901` points.
- Result artifact:
  `results/diagnostics/easy_full_occlusion_grasp_retry_evidence_20260819.json`.
- The run still ends at `clear_action_unavailable` because the later
  target-workspace push has no safe candidate. That is a separate planning
  failure; target evidence is no longer lost.

运行时回归：

- 修复前：HOME 局部观测将已有 `761` 个目标点替换为 `0`，继而
  错误返回目标搜索清障。
- 修复后：HOME 仍只增加 `0` 个新点，但融合点保持 `761`；定向
  补扫后进一步增长到 `901`。
- 结果文件：
  `results/diagnostics/easy_full_occlusion_grasp_retry_evidence_20260819.json`。
- 任务仍在后续目标工作区推动规划阶段返回
  `clear_action_unavailable`；这是独立的规划问题，不再是目标证据丢失。
