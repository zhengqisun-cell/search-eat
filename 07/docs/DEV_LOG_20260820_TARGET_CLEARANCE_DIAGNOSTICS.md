# Target-Clearance Diagnostics / 目标净空诊断

## Purpose / 目的

This behavior-neutral audit explains why an IK-feasible push route can still
be rejected by target or platform geometry. It does not change collision
thresholds, candidate ranking, IK, or execution.

本次仅补充诊断，用于解释为什么已通过 IK 的推动路线仍会被目标或
平台几何拒绝。未修改碰撞门限、候选排名、IK 或执行逻辑。

## Inputs And Outputs / 输入与输出

- Inputs: RGB-D target points, observation-derived target occupancy, robot FK,
  candidate route samples, and the existing safety margin.
- 输入：RGB-D 目标点云、由观测构建的目标占用体、机器人正运动学、
  候选路径采样点和现有安全余量。
- Outputs: `target_rejection_summary`, bounded
  `target_rejection_samples`, and per-candidate `target_clearance` records.
- 输出：`target_rejection_summary`、有界的
  `target_rejection_samples`，以及每个候选的 `target_clearance` 记录。

Each record includes the measurement source, robot geometry, signed nominal
clearance, safety margin, estimated penetration, threshold shortfall, path
phase, sample index, candidate parameters, and qpose.

每条记录包含测量来源、机器人几何体、名义有符号净空、安全余量、
估算侵入、门限差值、路径阶段、采样索引、候选参数和关节位姿。

## Reproduction / 复现

- Result: `results/diagnostics/partial_occlusion_target_clearance_audit_20260820.json`
- Terminal log: `results/logs/partial_occlusion_target_clearance_audit_20260820.log`
- Outcome: `clear_action_unavailable`, with zero pushes and zero object motion.

## Findings / 结论

For the `-X` route, 240 configurations were tested. IK rejected 122 and the
post-IK geometry guards rejected 118. The new target audit retained 94 target
rejections:

- 46 were margin-only rejects: nominal clearance remained positive but was
  below the configured 2 mm margin.
- 24 occupancy rejects at a 50 mm approach gap overlapped the conservative
  target occupancy by about 7.48 mm.
- 24 point-cloud rejects at a 35 mm approach gap penetrated observed target
  points by about 0.84 to 0.87 mm.
- The 75 mm constrained goals retained about 1.35 mm physical clearance.
- The 100 mm approach paths retained about 0.94 mm physical clearance at the
  first rejected pre-contact sample (`10/33`, fraction `0.28125`).
- Platform rejects were separate and deeper: calibrated fingertip-envelope
  penetration ranged from about 2.62 to 5.40 mm.

在 `-X` 路线中共检查 240 组姿态：122 组未通过 IK，118 组在 IK
之后被几何守卫拒绝。其中保留了 94 条目标净空证据：

- 46 条只是安全余量不足：物理间隙仍为正，但小于 2 mm。
- 50 mm 接近间距的 24 条候选与保守目标占用体重叠约 7.48 mm。
- 35 mm 接近间距的 24 条候选与实际观测目标点云侵入约
  0.84–0.87 mm。
- 75 mm 受约束目标姿态仍有约 1.35 mm 物理间隙。
- 100 mm 接近路径在首个被拒采样点（`10/33`，进度 `0.28125`）
  仍有约 0.94 mm 物理间隙。
- 平台拒绝是独立问题：标定指尖包络估计侵入约 2.62–5.40 mm。

An offline simulator-truth audit was then applied only to these rejected
qposes; it did not feed planning. All 35 mm candidates had real
`fixed_root_col`-to-target contact, with about 1.24–1.27 mm penetration. The
50, 75, and 100 mm groups had no MuJoCo contact. This confirms that the target
occupancy prism is materially more conservative than the physical target for
those longer-gap groups.

随后仅对这些已被拒绝的关节姿态执行了离线仿真真值审计，真值没有
反馈给规划器。35 mm 组的所有候选都确实发生了爪根与目标接触，
侵入约 1.24–1.27 mm；50、75 和 100 mm 组均未发生 MuJoCo 接触。
这证明对于较大接近间距，目标占用棱柱明显比真实目标几何更保守。

The evidence therefore separates real shallow/deep overlap from conservative
margin rejection. Any later threshold or posture change should be evaluated
against these two populations separately.

因此，日志现在能区分真实浅层/深层重叠与仅由保守余量引起的拒绝。
后续如果要调整姿态或门限，应分别验证这两类样本。

## Verification And Rollback / 验证与回退

- Tests: `423 passed, 3 subtests passed`.
- Backup: `backups/target_clearance_diagnostics_20260820_171221/`.
- Restore instructions and baseline SHA256 values are in that folder's
  `RESTORE.md`.

## Full OBB SAT Repair / 完整 OBB SAT 修复

The target support prism and the four calibrated gripper boxes now use the
complete 15-axis oriented-box separating-axis test. The implementation checks
the three face normals of each box and the nine pairwise cross-product axes.
It therefore rejects real overlap without treating overlap on only the target
OBB axes as a collision. The calculation is vectorized because it runs for
many path samples and candidate postures.

目标支撑棱柱与四个标定夹爪碰撞盒现在使用完整的 15 轴 OBB 分离轴
检测：两盒各三条面法向，加上九条两两叉积轴。因此，真实重叠仍会被
拒绝，但不会再因为只在目标 OBB 轴上投影重叠而误判碰撞。由于该计算会
用于大量路径采样和候选姿态，实现采用向量化计算。

The configured target clearance is an end-to-end `1 mm` contract. Previously,
the raw-point guard used that value while the occupancy guard silently replaced
it with half of the `4 mm` voxel size (`2 mm`). The target occupancy call now
passes `total_margin=CLUTTER_PUSH_TARGET_GEOMETRY_MARGIN`, so both layers use
the same total clearance. This does not relax raw-point penetration or platform
collision checks.

配置中的目标净空是端到端 `1 mm` 契约。此前原始点云守卫使用 1 mm，
而占用守卫会悄悄改用半个 `4 mm` 体素，即 2 mm。目标占用调用现在显式
传入 `total_margin=CLUTTER_PUSH_TARGET_GEOMETRY_MARGIN`，两层判定因而
使用同一总净空。原始点云侵入和平台碰撞门控没有放宽。

### Scenario Result / 场景结果

- Result: `results/diagnostics/partial_occlusion_obb_sat_total1mm_20260820.json`
- Terminal log: `results/logs/partial_occlusion_obb_sat_total1mm_20260820.log`
- Outcome: `grasp_ready`, one push, no unplanned contact or object motion.
- NBV accounted coverage: `93.8%`; first perception: `49.97 s`.
- Planned/actual push: `62.27/65.14 mm`; lateral drift: `2.80 mm`.
- Post-clear target evidence: `6646` points and `93.6%` observed surface.
- Total episode time: `162.97 s`.

结果从 `clear_action_unavailable` 变为 `grasp_ready`。系统执行一次推动，
规划/实际距离为 `62.27/65.14 mm`，横向漂移 `2.80 mm`；清障后目标有
`6646` 个真实点和 `93.6%` 观测表面。全程没有计划外接触或实体移动。

### Verification And Rollback / 验证与回退

- Focused tests: `60 passed, 3 subtests passed`.
- Full suite: `425 passed, 3 subtests passed in 10.70 s`.
- Backup: `backups/obb_sat_target_guard_20260820_172745/`.
- The backup includes every touched pre-change file, SHA256 values, and exact
  restore commands.
