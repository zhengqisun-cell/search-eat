# Target-Centred Workspace Clearing / 目标中心工作区清障

Date / 日期: 2026-07-21

## Purpose / 目的

The previous workflow attempted a grasp first and only cleared clutter after a
failure. Local pushes were also limited by a fixed short-shove policy. The new
workflow locates the target, clears a robot-sized region around it, verifies the
result by RGB-D rescan, and only then permits grasp planning.

旧流程会先尝试抓取，失败后才清障，而且局部推动受固定短行程策略
限制。新流程先定位目标，清空其周围由机器人物理决定的区域，通过
RGB-D 重扫验证，然后才允许抓取规划。

## Inputs And Outputs / 输入与输出

Inputs / 输入:

- visible or symmetrically completed target point cloud;
- segmented clutter point clouds and robust PCA-OBB occupancies;
- wrist-camera source views, robot kinematics, and known platform bounds;
- configurable robot capability radius, default `0.060 m`.
- 可见或对称补全的目标点云；
- 分割障碍点云与鲁棒 PCA-OBB 占用；
- 腕部相机来源视角、机器人运动学和已知平台边界；
- 可配置的机器人能力半径，默认 `0.060 m`。

Outputs / 输出:

- list of observed blockers intruding into the target work sphere;
- geometry-derived push direction and required travel;
- RGB-D verified clear/not-clear state before grasp planning;
- stage logs and JSON push diagnostics.
- 侵入目标工作球的观测障碍列表；
- 由几何推导的推动方向与必需行程；
- 抓取规划前由 RGB-D 验证的已清空/未清空状态；
- 阶段日志和 JSON 推动诊断。

## Program Flow / 程序流程

```text
bootstrap scan + active rescan / 初始扫描 + 主动补扫
-> target_workspace_center() / 观测目标中心
-> target_workspace_blockers() / 检测 60 mm 工作球侵入
-> required_workspace_exit_distance() / 计算每个方向的退出行程
-> IK + platform + clutter + target swept-geometry guards
   / IK + 平台 + 障碍 + 目标扫掠几何守卫
-> force-tapered push / 接近终点逐渐减力推动
-> RGB-D rescan / RGB-D 重扫
-> repeat if occupied, otherwise GraspNet / 仍被占用则重复，否则进入 GraspNet
```

The nominal gate remains 60 mm. The commanded endpoint adds
`min(15 mm, 0.5 * centre_spread + voxel_size)` so a new view does not move the
estimated blocker back inside the gate. Long moves are split by the configured
80 mm mechanical segment limit and always followed by a rescan.

名义门控仍为 60 mm。指令终点增加
`min(15 mm, 0.5 * 中心离散度 + 体素尺寸)`，防止新视角将障碍估计重新
移回门控内。超长位移受 80 mm 机械分段上限约束，每段后必须重扫。

## Information Boundary / 信息边界

Planning does not use MuJoCo object body positions, qpos, mass, or friction
truth. Simulator object displacement is shown only in video/offline telemetry.
Runtime continuation after an interrupted shove is based on contact safety and
a fresh RGB-D scan.

规划不使用 MuJoCo 物体 body 位置、qpos、质量或摩擦真值。仿真物体位移
只用于视频/离线遥测。推动中断后是否继续，由接触安全状态和新的 RGB-D
扫描决定。

## Verification / 验证

```bash
.venv-gpu/bin/python -m py_compile core/config.py core/push_clearance.py workflow.py
.venv-gpu/bin/python -m unittest discover -s tests
./run.sh --case partial_occlusion --seed 123 --no-gui --hold-seconds 0 \
  --result-json results/diagnostics/partial_occlusion_target_workspace_gpu_20260721.json
```

Observed clear-stage result / 已观测清障结果:

- nominal work radius: `60 mm`;
- uncertainty-buffered planning radius: `74 mm`;
- planned blocker travel: `60 mm`;
- simulator audit travel: `59 mm` with `6 mm` lateral drift;
- post-push RGB-D: `grasp_blockers=0`, then and only then GraspNet started;
- final episode failed later at target grasp stability (`dropped_or_not_lifted`).
- 名义工作半径 `60 mm`，加感知余量的规划半径 `74 mm`；
- 计划推动 `60 mm`，仿真审计实际推动 `59 mm`，横向漂移 `6 mm`；
- 推后 RGB-D 显示 `grasp_blockers=0`，此后才启动 GraspNet；
- 回合最终在后续目标抓取稳定性阶段失败，不是清障失败。

## Rollback / 回退

Full snapshot and hashes / 完整快照与哈希:

```text
recycle/20260721-141611-target-workspace-clear/RESTORE.md
```

Runtime-only rollback / 仅运行时回退:

```python
TARGET_WORKSPACE_CLEAR_ENABLED = False
```

## Full-Occlusion Generalization / 完全遮挡泛化

### Inputs And Outputs / 输入与输出

Inputs are robot-observable RGB-D points, segmentation labels, camera poses,
joint state, kinematics, and platform bounds. The hidden-target survey does not
read MuJoCo object position, qpos, mass, or friction truth.

输入只包括机器人可观测的 RGB-D 点云、分割标签、相机位姿、关节状态、
运动学和工作台边界。隐藏目标补扫不读取 MuJoCo 物体位置、qpos、质量或
摩擦真值。

Outputs add environment-coverage logs, survey-gated conservative-push reasons,
planned/actual push telemetry, a post-push RGB-D verification, result JSON, and
optional MP4. Actual displacement and force fields marked as offline audit are
diagnostics only and never feed the planner.

输出新增环境覆盖率日志、补扫门控的保守推动原因、计划/实际推动遥测、推后
RGB-D 验证、结果 JSON 和可选 MP4。标记为 offline audit 的实际位移与力只
用于诊断，不反馈给规划器。

### Flow / 流程

```text
bootstrap scan / 初始扫描
-> collision-guarded environment survey / 带碰撞守卫的广域补扫
-> target-search next-best view / 目标搜索主动视角
-> survey-gated raw-bound push assessment / 补扫门控的原始边界推动评估
-> moving + friction-lag swept guards / 随动与摩擦滞后扫掠守卫
-> force-tapered incremental push / 渐减推力的分段推动
-> key-view RGB-D revisit and matched verification / 关键视角 RGB-D 重访与同条件验证
-> GraspNet, or observation-only axis fallback for the exact unsupported CPU backend
   / GraspNet；仅在明确不支持 CPU 后端时使用观测点云主轴回退
```

Before a normal clear action, the workflow records up to three diverse camera
joint poses that contributed at least 80% of the selected target evidence.
After clearing, those poses are revisited through the unchanged occupancy and
contact guards. Target motion is then checked using only the matched pre/post
view clouds; the full fused cloud remains a compatibility fallback when old
scan metadata has no revisit poses.

普通清障前，工作流记录最多三个关节姿态不同、合计贡献至少 80% 目标证据的
关键相机视角。清障后，这些姿态仍通过原有占用与接触守卫重访；目标是否移动
只比较重访方向对应的清障前后点云。仅当旧扫描没有可重访元数据时，才兼容
回退到完整融合点云比较。

The conservative push contact height combines the support plane and raw
vertical extent; it never uses a thin robust top slice alone. Uncertain
occupancy is rescanned first, and only `fixed_pad_col` may be the intended push
contact. `fixed_root_col` remains forbidden along both the nominal and
friction-lagging blocker paths.

保守推动高度同时使用支撑平面和原始垂直范围，禁止只依赖顶部薄层 robust Z
范围。占用不确定时先补扫；预期推动接触只能是 `fixed_pad_col`，而
`fixed_root_col` 在障碍理想随动与摩擦滞后路径上始终禁止接触。

### Verification Evidence / 验证证据

The deterministic `full_occlusion` run on 2026-07-21 produced:

- environment coverage `89.2%` from 7 useful, 13 attempted guarded views;
- hidden-target discovery: `0 -> 289` visible points;
- planned push `80 mm`, simulator audit displacement `76 mm`;
- push error `-4 mm`, lateral drift `10 mm`, terminal position error `0.2 mm`;
- no robot/blocker collision reported during the selected push;
- post-push target cloud `3257` points and `grasp_blockers=0`.

2026-07-21 的确定性 `full_occlusion` 运行得到：环境覆盖率 `89.2%`；
7 个有效、13 个尝试视角；隐藏目标可见点由 `0` 增至 `289`；计划推动
`80 mm`，仿真审计实际移动 `76 mm`；误差 `-4 mm`、横向漂移 `10 mm`、
终点误差 `0.2 mm`；选定推动过程未报告机械臂/障碍碰撞；推后目标点云
增至 `3257`，且 `grasp_blockers=0`。

The final grasp was not executed because the current NVIDIA driver was
unavailable. The exact PointNet2 CPU-backend error entered the observation-only
fallback; all 36 fallback candidates were safely rejected by strict preclose,
bilateral-closure, or IK checks. The episode therefore ended as a controlled
`clear_action_unavailable` failure rather than a crash or unsafe close.

最终抓取未执行，因为当前 NVIDIA 驱动不可用。明确的 PointNet2 CPU 后端
错误进入观测几何回退后，36 个候选均被严格的预闭合、双侧支撑或 IK 检查
安全拒绝，因此回合以受控的 `clear_action_unavailable` 结束，而不是崩溃或
冒险闭合。

Artifacts / 产物:

```text
results/videos/full_occlusion_generalization_final_20260721.mp4
results/diagnostics/full_occlusion_generalization_final_20260721.json
results/diagnostics/full_occlusion_generalization_final_20260721.log
```

Rollback / 回退:

```text
recycle/full_occlusion_generalization_20260721_154137/RESTORE.md
```

## Bounded Friction-Lag Envelope / 有界摩擦滞后包络

### Purpose / 目的

The previous shove guard checked the blocker as both completely stationary and
perfectly following the pad for the entire push. This rejected valid long
pushes whenever the robot root would overlap the blocker's original location
after the blocker had already started sliding.

旧守卫在整个推动过程中同时检查“障碍完全静止”和“障碍理想随动”两个端点。
障碍实际已经开始滑动后，夹爪根部仍可能经过其原始位置，因此有效长推也会
被误拒绝。

### Inputs And Outputs / 输入与输出

Inputs are observation-only occupancy confidence, uncertainty, support ratio,
robot FK, segmented RGB-D voxels, and actuator-effort feedback. Object pose,
friction, mass, and contact truth are excluded from planning and control.

输入仅为观测占用置信度、不确定性、支撑比例、机器人正运动学、分割 RGB-D
体素和关节电机努力量反馈。物体位姿、摩擦、质量与接触真值不参与规划或控制。

The planner outputs `lag_bound` and `lag_mode`. `bounded_observed` samples the
whole interval from maximum lag to ideal following; `stationary_worst_case`
retains the old conservative endpoints. Execution may additionally return
`push_motion_unconfirmed` when effort feedback does not confirm sliding before
the pad exceeds the bound.

规划输出 `lag_bound` 与 `lag_mode`。`bounded_observed` 检查从最大滞后到
理想随动的完整区间；`stationary_worst_case` 保留旧的保守端点。若夹垫越过
滞后上限前电机努力量仍未确认滑动，执行返回 `push_motion_unconfirmed`。

### Safety Boundary / 安全边界

- The envelope is enabled only for confident, non-uncertain, push-stable
  observed occupancy.
- Uncertain, missing, or tip-prone occupancy keeps the stationary guard.
- `fixed_pad_col` and `moving_pad_col` remain the only intended push surfaces.
- Root overlap remains forbidden in planning. During the shove only, a root
  graze no deeper than `0.2 mm` against the selected blocker is treated as a
  numerical/light brush; deeper root contact and every target/other-blocker
  contact still abort immediately.

- 仅高置信、无不确定标记且支撑稳定的观测占用启用包络。
- 缺失、不确定或易倾倒占用继续使用静止守卫。
- `fixed_pad_col` 与 `moving_pad_col` 仍是唯一预期推面。
- 规划阶段仍禁止根部重叠。仅在推动当前障碍时，将不超过 `0.2 mm` 的根部
  擦碰视为数值/轻微碰触；更深根部接触及任何目标/其他障碍接触仍立即中止。

### Verification / 验证

The deterministic `partial_occlusion` v3 regression reported:

```text
planned push:              60.1 mm
simulator audit travel:    59.0 mm
distance error:            about -1 mm
lateral drift:             6 mm
terminal position error:   0.2 mm
terminal effort:           0.183 < 0.215 target
push status:               ok / path_complete_effort_released
post-push grasp blockers:  0
```

The complete episode did not grasp because this execution sandbox exposed no
CUDA to PointNet2; GraspNet generated zero candidates and the observation-only
axis fallback was safely rejected. This is downstream of the verified push.

确定性 `partial_occlusion` v3 回归中，计划 `60.1 mm`、仿真审计实际约
`59.0 mm`、误差约 `-1 mm`、横漂 `6 mm`、终点误差 `0.2 mm`，终端努力量
`0.183 < 0.215`，推动状态为 `ok/path_complete_effort_released`，推后重扫
确认 `grasp_blockers=0`。完整回合未夹取是因为当前工具沙箱没有 CUDA，
PointNet2 未生成候选；该限制发生在已验收推动之后。

Artifacts / 产物:

```text
results/diagnostics/partial_occlusion_bounded_lag_v3_20260721.json
results/diagnostics/partial_occlusion_bounded_lag_v3_20260721.log
```

### Rollback / 回退

```python
CLUTTER_PUSH_BOUNDED_LAG_ENABLED = False
CLUTTER_PUSH_ROOT_GRAZE_TOLERANCE = 0.0
```

Full pre-change snapshot / 完整改动前快照:

```text
recycle/bounded_push_lag_20260721_171920/RESTORE.md
```

## Straight-Only Adjacent-Group Push / 相邻障碍仅直推

### Purpose / 目的

Adjacent blockers are temporarily treated as a force-transfer group only when
their observed occupancy supports that interpretation. For stability, group
pushes no longer fan out angled XY directions. The planner uses only the
observed center-to-center transfer axis, directed from the contacted blocker
toward the passive member.

仅当观测占用支持“相邻障碍可传力”时，系统才将它们视为一个推动组。为提高
稳定性，群组推动不再展开斜向 XY 候选；规划器只使用由观测到的两个障碍中心
计算出的传力轴，并从直接接触障碍指向被动障碍。

### Inputs And Outputs / 输入与输出

`core.push_planning` consumes segmented RGB-D occupancy, group membership,
observed blocker centers, robot kinematics, and guarded path geometry. It
produces one centerline XY direction for group pushes. The jaw target is chosen
from the observed lateral group width plus an 8 mm clearance and is capped at
the robot-safe target `0.45`.

`core.push_planning` 输入分割 RGB-D 占用、群组成员、观测障碍中心、机器人
运动学和路径守卫几何。群组推动只输出一个中心线 XY 方向。夹爪开度由观测到
的群组横向宽度加 `8 mm` 余量计算，并限制在机器人安全目标值 `0.45` 内。

Execution uses smaller approach increments and an experimental `30 N`
group-force stop. If a
push terminates early, the arm retreats through the reverse guarded waypoint
sequence `contact -> pre-push -> above -> HOME`; it no longer returns directly
to HOME without checking the selected blocker and all protected objects.

执行阶段使用较小的进给步长和实验性的 `30 N` 群组推力上限。推动提前结束
时，机械臂沿 `接触点 -> 推前点 -> 上方点 -> HOME` 的反向受保护路径回撤，
不再未经检查直接返回 HOME。

### Verification / 验证

The deterministic `dual_full_occlusion` regression showed:

```text
selected XY direction:      [0.008, -1.000]
angled direction fan:       disabled
first observed travel:      10 mm
lateral drift:              1 mm
pad advance before stop:    3 mm
stop force:                 5.016 N
unplanned retreat travel:   removed (previously about 54 mm total travel)
final task result:          safe failure, no second straight entry path
```

确定性 `dual_full_occlusion` 回归选择 `[0.008, -1.000]` 的近似纯 `-Y`
直推方向；首次观测位移 `10 mm`、横漂 `1 mm`、夹垫推进 `3 mm` 后在
`5.016 N` 停止。受保护回撤消除了此前约 `54 mm` 的非预期总位移。重扫后
没有找到不碰撞的第二次直推进场路径，因此任务以安全失败结束；这不是完整
任务成功，但验证了“禁用斜推”和“失败后不再继续带动物体”。

Artifact / 产物:

```text
results/diagnostics/dual_full_occlusion_guarded_retreat_20260724.json
```

### 30 N Trial / 30 N 实验

Raising only the adjacent-group force limit from `5 N` to `30 N` increased the
first observed travel from about `10 mm` to `36 mm`, with `3 mm` lateral drift.
The controller stopped at `21.5 N` before reaching the new force ceiling because
the observation-only effort monitor remained in `loading` and could not confirm
low-resistance sliding. The guarded retreat completed successfully.

仅将相邻群组推力上限从 `5 N` 提高到 `30 N` 后，首次观测位移由约 `10 mm`
增加到 `36 mm`，横漂为 `3 mm`。控制器并未达到新上限，而是在 `21.5 N`
时因为仅依赖可观测努力量的监视器持续处于 `loading`、无法确认低阻滑动而
停止；第一次受保护回撤成功。

After rescan, the target had only `65` points against the required `80`. A
second straight push was planned along the newly observed group axis, but its
guarded retreat detected a near-zero-depth `moving_root_col` contact and safely
ended with `retreat_collision`. The full task therefore remains unsuccessful.

重扫后目标只有 `65` 点，低于要求的 `80` 点。系统沿重新观测到的群组传力轴
规划了第二次直推，但受保护回撤检测到近零深度的 `moving_root_col` 接触，
因此以 `retreat_collision` 安全结束；完整任务仍未成功。

Artifact / 产物:

```text
results/diagnostics/dual_full_occlusion_straight_30n_20260724.json
```

The `5 N` configuration can be restored without affecting other work:

```bash
cp \
  '/home/zhengqi-sun/桌面/search-eat-backups/group_push_force_30n_20260724-170523/core/config.py' \
  '/home/zhengqi-sun/桌面/search-eat/07/core/config.py'
```

### Rollback / 回退

The complete pre-change snapshot is:

```text
/home/zhengqi-sun/桌面/search-eat-backups/multi_obstacle_gates_20260724-154730
```

Restore with:

```bash
cp -a \
  '/home/zhengqi-sun/桌面/search-eat-backups/multi_obstacle_gates_20260724-154730/07/.' \
  '/home/zhengqi-sun/桌面/search-eat/07/'
```

To re-enable an explicit angle fan without restoring other work, change
`ADJACENT_GROUP_PUSH_DIRECTION_OFFSETS_DEG` from `(0.0,)` and lower
`ADJACENT_GROUP_PUSH_MIN_DIRECTION_COS`. This is intentionally not enabled in
the current stability-first configuration.

若只想重新启用斜向候选而不回退其他改动，可修改
`ADJACENT_GROUP_PUSH_DIRECTION_OFFSETS_DEG=(0.0,)` 并降低
`ADJACENT_GROUP_PUSH_MIN_DIRECTION_COS`。当前稳定性优先配置有意不启用
该能力。

## Coupled-Push Reverse Unload / 整组推动反向卸载

### Problem And Boundary / 问题与边界

After a coupled push, the selected blocker can move into a near-zero-depth
contact with `moving_root_col`. The previous retreat checked the old free-space
path immediately, so it could report `retreat_collision` before the arm had a
chance to reverse and remove the residual load.

整组推动后，当前障碍可能移动到与 `moving_root_col` 保持近零深度接触。
旧退让逻辑会立即按推动前的自由空间执行碰撞检查，机械臂还没来得及反向
卸载就可能报告 `retreat_collision`。

`run_group_push_unload()` now separates recovery into two safety domains:

1. Reverse through the already IK-validated `q_contact -> q_pre` path.
2. During that short phase only, tolerate at most `0.2 mm` contact between the
   selected blocker and either `fixed_root_col` or `moving_root_col`.
3. Keep the target, passive blocker, and all other robot surfaces protected.
4. At `q_pre`, perform a zero-tolerance contact check.
5. Only after release is confirmed, execute strict `q_above -> HOME` retreat.

`run_group_push_unload()` 将恢复过程拆成两个安全域：

1. 沿已经通过 IK 的 `q_contact -> q_pre` 路径反向运动。
2. 仅在这段短卸载阶段，允许当前障碍与 `fixed_root_col` 或
   `moving_root_col` 保持最多 `0.2 mm` 的浅接触。
3. 目标、被动障碍和其它机械结构始终禁止接触。
4. 到达 `q_pre` 后执行一次零容忍接触检查。
5. 只有确认完全脱离后，才严格执行 `q_above -> HOME`。

The unload decision uses robot contacts and motor effort only. Simulator object
pose remains restricted to offline video/JSON telemetry.

卸载控制只使用机器人接触和电机努力量；仿真物体位姿仍仅用于离线视频和
JSON 遥测。

### Verification Result / 验证结果

```text
tests:                       128 passed
first target points:         200
post-push target points:     763
planned push distance:       50.0 mm
offline observed travel:     66.5 mm
offline lateral drift:       9.4 mm
unload_status:               ok
unload_release_confirmed:    true
retreat_status:              ok
robot contacts:              0
unplanned object motion:     0
final task result:           clear_action_unavailable
```

The original `moving_root_col` retreat collision is fixed. The full task is not
yet successful: after rescan, the changed two-blocker geometry had no safe
straight group-push plan, and the remaining single-blocker candidates were
rejected by IK, platform, and observed-occupancy guards.

原来的 `moving_root_col` 退让碰撞已经消失，但完整任务尚未成功：重扫后，
变化后的双障碍几何没有安全直推方案；其余单障碍候选又被 IK、平台边界和
观测占用守卫拒绝。

Artifact / 产物:

```text
results/diagnostics/dual_full_occlusion_reverse_unload_20260728.json
```

### Focused Rollback / 精确回退

The pre-change files and SHA256 manifest are stored at:

```text
/home/zhengqi-sun/桌面/search-eat-backups/group_reverse_unload_20260728-143506
```

Restore only this change with:

```bash
cp \
  /home/zhengqi-sun/桌面/search-eat-backups/group_reverse_unload_20260728-143506/core/push_execution.py \
  /home/zhengqi-sun/桌面/search-eat/07/core/push_execution.py
cp \
  /home/zhengqi-sun/桌面/search-eat-backups/group_reverse_unload_20260728-143506/core/config.py \
  /home/zhengqi-sun/桌面/search-eat/07/core/config.py
cp \
  /home/zhengqi-sun/桌面/search-eat-backups/group_reverse_unload_20260728-143506/tests/test_end_to_end_optimization.py \
  /home/zhengqi-sun/桌面/search-eat/07/tests/test_end_to_end_optimization.py
```

## Broad Root-Face Straight Push / 夹爪根部宽面直推

### Purpose And Contract / 目的与契约

Straight pushes now use the broad face of `fixed_root_col` instead of a
fingertip or pad. `fixed_root_push` is the root TCP at that face centre.
Runtime planning inputs remain RGB-D occupancy, target points, platform
geometry, robot joints, and robot kinematics. Movable-object MuJoCo poses are
not planning inputs.

直推现在使用 `fixed_root_col` 的宽面，不再使用爪尖或垫片。
`fixed_root_push` 是位于该宽面中心的根部 TCP。运行时规划输入仍仅为
RGB-D 占用、目标点云、平台几何、机器人关节和运动学；可动物体的 MuJoCo
位姿不参与规划。

The implementation:

1. Solves a five-dimensional contact task: root TCP XYZ plus two constraints
   aligning the root-face normal with the straight push direction.
2. Leaves roll around the push normal free because SO-101 has five arm DOFs.
3. Uses `fixed_root_push` for both IK and the hard orientation audit. The
   calibrated `gripperframe` has a local 90-degree rotation and cannot represent
   the root box normal.
4. Keeps the root TCP at least 68 mm above the support plane so the longer
   fingertips do not penetrate the platform.
5. Checks robot-platform contact over every sampled approach and shove pose.
6. Allows only `fixed_root_col` to touch the selected blocker. Pads, the moving
   root, the target, and passive blockers remain guarded.
7. Samples planned contact every physics step and latches confirmation, avoiding
   a false failure caused by a one-frame numerical gap after sliding begins.

实现逻辑：

1. 求解五维接触任务：根部 TCP 的 XYZ，加上让宽面法向对齐直推方向的
   两个姿态约束。
2. 由于 SO-101 机械臂只有五个自由度，绕推动法向的滚转角保持自由。
3. IK 和硬姿态复核都使用 `fixed_root_push`。带局部 90 度标定旋转的
   `gripperframe` 不能代表根部碰撞盒法向。
4. 根部 TCP 至少高于支撑面 68 mm，避免更长的爪尖穿入平台。
5. 对接近和推动全路径逐样本检查机器人与平台的接触。
6. 只允许 `fixed_root_col` 接触选中障碍；垫片、移动根部、目标和被动
   障碍仍受严格守卫。
7. 每个物理步采样并锁存计划接触，避免障碍开始滑动后某一帧的数值间隙
   造成假失败。

Set `CLUTTER_PUSH_CONTACT_MODE = "fixed_pad"` to restore the legacy pad TCP
without restoring files.

将 `CLUTTER_PUSH_CONTACT_MODE` 改为 `"fixed_pad"`，即可只恢复旧垫片 TCP
路径，无需恢复文件。

### Verification / 验证

```text
case:                         dual_full_occlusion
contact_mode:                 fixed_root
planned push distance:        50 mm
offline actual distance:      55 mm
distance error:               +5 mm
offline lateral drift:        2 mm
terminal TCP error:           0.8 mm
peak blocker force:           6.81 N
planned contact confirmed:    true
push status:                  ok
target points before/after:   200 / 781
```

The root push is successful and controlled. The complete task still ends with
`clear_action_unavailable`: the legacy 50 mm group-segment cap leaves one
blocker inside the 60 mm target workspace, while a second same-side push is
correctly rejected because a fingertip swept volume would intersect target
points. This is a remaining long-stroke strategy issue, not a root-contact
failure.

根部直推已经成功且受控。完整任务仍以 `clear_action_unavailable` 结束：
旧的 50 mm 整组分段上限使一个障碍仍留在目标 60 mm 工作区内；第二次从
同侧推动会让爪尖扫掠体穿过目标点云，因此被安全守卫正确拒绝。这是后续
长行程策略问题，不是根部接触失败。

Artifacts / 产物：

```text
results/diagnostics/dual_full_occlusion_root_push_latched_20260728.json
results/diagnostics/dual_full_occlusion_root_push_full_20260728.json
```

### Rollback / 回退

The pre-change snapshot and restoration commands are stored in:

```text
/home/zhengqi-sun/桌面/search-eat/07/recycle/rollback_root_pusher_20260728/
```

## Guarded Long-Stroke Root Push / 受守卫的根部长行程推动

### Purpose / 目的

The 50 mm root push above exposed the target but did not move both coupled
blockers outside the observation-derived 60 mm target workspace. A second
approach was unsafe because its swept gripper volume crossed the newly visible
target cloud. The planner must therefore complete the safe translation during
the original contact episode.

上面的 50 mm 根部直推能揭露目标，但没有把两个相邻障碍全部移出由观测定义
的 60 mm 目标工作区。第二次重新接近会让夹爪扫掠体穿过新看到的目标点云，
因此必须在第一次连续接触中完成安全平移。

### Interface And Information Boundary / 接口与信息边界

The public workflow interface is unchanged. `plan_local_clear_push()` still
returns one `PushPlan` or `None`. The commanded distance is calculated by
`required_group_workspace_exit_distance()` from fused RGB-D occupancies,
target workspace radius, push direction, target gap, and platform bounds.
`ADJACENT_GROUP_PUSH_LONG_STROKE_MAX` is only a mechanical ceiling.

工作流接口不变，`plan_local_clear_push()` 仍只返回一个 `PushPlan` 或
`None`。实际推动距离由 `required_group_workspace_exit_distance()` 使用
融合 RGB-D 占用、目标工作区半径、推动方向、目标间隙和平台边界在线计算；
`ADJACENT_GROUP_PUSH_LONG_STROKE_MAX` 只是机械安全上限，不是固定指令。

Runtime planning does not read MuJoCo object pose truth. Object displacement,
lateral drift, and force listed below are offline execution-audit fields only.

运行时规划不读取 MuJoCo 物体位姿真值。下方物体位移、侧漂和受力只属于
执行后的离线审计字段。

### Program Flow / 程序流程

1. Compute the exact common translation that places every group member outside
   the buffered target workspace while preserving the target gap.
2. Permit distances above the legacy 50 mm cap only for a multi-blocker
   `fixed_root` plan with the long-stroke switch enabled.
3. Reject a result above the 130 mm robot/platform ceiling.
4. Subdivide a qualified long stroke into Cartesian targets no farther than
   25 mm apart and solve each target with the previous IK result as its seed.
5. Audit every joint-path segment against platform, target cloud, selected
   blocker lag envelope, passive blockers, and forbidden robot surfaces.
6. Execute all push waypoints in one continuous contact episode. Existing live
   contact, 30 N force, effort-motion confirmation, terminal taper, unload,
   and retreat guards remain active.

1. 计算让整组所有障碍离开带缓冲目标工作区、且始终保持目标间隙的精确位移。
2. 只有多障碍 `fixed_root` 计划且长行程开关启用时，才可超过旧 50 mm 上限。
3. 超过 130 mm 机械臂/平台安全上限的候选直接拒绝。
4. 合格长推按不大于 25 mm 的笛卡尔间距生成目标，每个目标以上一个 IK
   结果作为初值求解。
5. 对每段关节路径检查平台、目标点云、主动障碍滞后包络、被动障碍和禁止
   接触的机器人表面。
6. 所有推动路点在一次连续接触中执行；原有实时接触、30 N 力限、电机努力
   量运动确认、终点减力、卸载和退让守卫全部保留。

### Verification / 验证

```text
case:                         dual_full_occlusion
planned push distance:        113.094 mm
offline actual distance:      118.534 mm
distance error:               +5.440 mm
offline lateral drift:        3.162 mm
terminal TCP error:           0.588 mm
peak blocker force:           10.765 N
planned contact confirmed:    true
push/unload/retreat:           ok / ok / ok
target points before/after:   200 / 882
workspace distance planned:   21.1 -> 75.0 mm
IK push segments:              5
geometry path samples:         30
```

The long-stroke clearing action succeeded. The same run did not complete the
final grasp because the host NVIDIA driver became unavailable:
`torch.cuda.is_available()` returned `False`, `nvidia-smi` could not communicate
with the driver, and PointNet2 fell back to an unsupported CPU backend. The
geometric grasp fallback then produced no candidate satisfying the existing
target pre-close safety check. No grasp safety threshold was weakened.

长行程清障动作已经成功。同一次运行未完成最终抓取，原因是主机 NVIDIA
驱动失联：`torch.cuda.is_available()` 返回 `False`，`nvidia-smi` 无法连接
驱动，PointNet2 因而落入不支持的 CPU 后端。几何抓取回退也没有生成满足
现有目标预闭合安全检查的候选。本轮没有削弱任何抓取安全门限。

Artifacts / 产物：

```text
results/diagnostics/dual_full_occlusion_long_root_push_20260728.json
results/diagnostics/dual_full_occlusion_long_root_push_segmented_20260728.json
```

### Rollback / 回退

Set `ADJACENT_GROUP_PUSH_LONG_STROKE_ENABLED = False` for the fast rollback, or
restore the complete snapshot from:

快速回退可设置 `ADJACENT_GROUP_PUSH_LONG_STROKE_ENABLED = False`；完整快照：

```text
/home/zhengqi-sun/桌面/search-eat/07/recycle/rollback_long_root_push_20260728/
```

## Bounded Survey Proxy And Repeatability / 有界普查代理与可重复性

### Problem / 问题

The first long-stroke run successfully pushed the touching pair, but a later
recorded run produced no push candidate and entered no IK search. The scene and
policy were unchanged. The failed run contained a few segmented raw points that
expanded `clutter_00` toward the target and into `clutter_01`:

第一次长行程运行成功推动了紧贴障碍组，但后续录制运行没有生成推动候选，
也完全没有进入 IK 搜索。场景和策略未改变。失败运行中，少量分割 raw 点把
`clutter_00` 错误扩张到了目标侧和相邻 `clutter_01` 内：

```text
failed recorded raw max X:  296.3 mm
successful raw max X:       285.0 mm
failed recorded raw min Y:  -37.7 mm
```

`conservative_push_proxy()` previously retained the complete raw XY extrema.
`required_group_workspace_exit_distance()` therefore judged every group
direction incapable of preserving the target gap and returned `None`. Because
all required distances were `None`, the shove list was empty; this explains the
absence of IK diagnostics.

旧版 `conservative_push_proxy()` 保留全部 raw XY 极值。因此
`required_group_workspace_exit_distance()` 判定所有整组方向都无法保持目标
间隙并返回 `None`。所有所需位移都是 `None` 后，推动距离列表为空，所以日志
中不会出现 IK 记录。

### Fix / 修复

- Raw Z remains conservative so top-only RGB-D observations cannot
  underestimate blocker height.
- XY is limited to the robust observed footprint plus two 4 mm occupancy
  voxels on each side.
- Raw points outside that bounded XY envelope no longer enter push path
  geometry.
- Every workspace direction now records its direction and
  `workspace_required_travel` before IK. An impossible direction is reported as
  `workspace_exit_unavailable`.
- `TARGET_SEARCH_BOUNDED_CONSERVATIVE_XY = False` restores the old XY behavior.

- Raw Z 继续保守保留，避免只看到顶面时低估障碍高度。
- XY 限定在 robust 观测足迹每侧外加两个 4 mm 占用体素内。
- 超出有界 XY 包络的 raw 点不再进入推动路径几何。
- 每个工作区方向在 IK 前记录方向和 `workspace_required_travel`；无法清空的
  方向明确记录为 `workspace_exit_unavailable`。
- 设置 `TARGET_SEARCH_BOUNDED_CONSERVATIVE_XY = False` 可恢复旧版 XY 行为。

Inputs remain RGB-D segmented points, source views, camera poses, robot
kinematics, and the known platform. MuJoCo object pose truth is not used for
planning. Actual displacement, drift, and force below are offline execution
audit values.

输入仍仅为 RGB-D 分割点、来源视角、相机姿态、机器人运动学和已知平台。
规划不使用 MuJoCo 物体位姿真值。下方实际位移、漂移和受力仅用于离线执行
审计。

### Repeat Verification / 重复验证

The deterministic `dual_full_occlusion` scene was run three times after the
fix: once with MP4 recording and twice without recording. All three clearing
actions produced the same result:

修复后对确定性 `dual_full_occlusion` 场景运行三次：一次录制 MP4，两次不
录制。三次清障动作结果一致：

```text
push planning/execution:     3 / 3 ok
planned distance:            113.094 mm
actual distance:             118.534 mm
distance error:              +5.440 mm
lateral drift:               3.162 mm
peak force:                  10.765 N
terminal TCP error:          0.588 mm
workspace distance:          21.1 -> 75.0 mm
target points:               200 -> 882
unload / retreat:            ok / ok
```

Artifacts / 产物：

```text
results/videos/dual_full_occlusion_bounded_proxy_repeat1_20260728.mp4
results/diagnostics/dual_full_occlusion_bounded_proxy_repeat1_20260728.json
results/diagnostics/dual_full_occlusion_bounded_proxy_repeat2_20260728.json
results/diagnostics/dual_full_occlusion_bounded_proxy_repeat3_20260728.json
```

The earlier single successful push was a genuine physical execution result,
not a fabricated success, but one sample was insufficient and the old planner
was sensitive to raw-point extrema. In that sense it was partly fortunate. The
bounded proxy removes the identified source of variation, and the push is now
reproduced in 3/3 post-fix runs including the previously failing recording
condition.

此前的单次成功是真实执行结果，并非伪成功；但单样本不足以证明稳定，且旧
规划器对 raw 点极值敏感，因此从统计意义上说确实带有运气成分。修复消除了
已确认的波动来源，推动现已在修复后的 3/3 次运行中复现，其中包括此前失败
的录制条件。

This does not mean the complete pick task passed. The three runs cleared the
workspace and exposed the target, but the host had no usable CUDA PointNet2
backend. The geometric fallback rejected all grasps under existing pre-close
and IK safety rules, so the episode ended with `clear_action_unavailable` and
zero grasp attempts. Push success and end-to-end task success are reported
separately.

这不代表完整夹取任务通过。三次运行均清空工作区并暴露目标，但主机没有可用
的 CUDA PointNet2 后端；几何 fallback 在现有预闭合与 IK 安全规则下拒绝了
全部抓取，episode 以 `clear_action_unavailable` 和 0 次抓取尝试结束。推动
成功与端到端任务成功必须分开报告。

### Rollback / 回退

```text
/home/zhengqi-sun/桌面/search-eat/07/recycle/rollback_bounded_survey_proxy_20260728/
```

## Endpoint-Local Unload After Long Push / 长推后的终点局部卸载

### Root Cause / 根因

The former group-push unload path was described as a short reverse motion, but
the implementation sent the arm from the long-stroke endpoint back through the
original contact pose and original pre-contact pose. After a 100+ mm push this
replayed almost the complete push path toward the target workspace. In the
recorded failure, `fixed_pad_col` consequently touched the newly exposed target
by 0.011 mm during unload.

旧版整组推动卸载在说明中称为“短距离反向卸载”，但实现实际让机械臂从长推
终点返回原始接触位姿和原始预接触位姿。推动超过 100 mm 后，这相当于沿
几乎整段推程重新扫向目标工作区。失败录像中，`fixed_pad_col` 因此在卸载
阶段以 0.011 mm 的浅接触碰到了刚暴露出来的目标。

### New Program Flow / 新程序流程

`solve_endpoint_unload_waypoints()` now derives two waypoints from the planned
push endpoint:

`solve_endpoint_unload_waypoints()` 现在根据规划推动终点生成两个路点：

1. Reverse 6 mm against the push direction to release normal load.
2. Lift 45 mm locally while preserving the endpoint gripper orientation.
3. From that lifted pose, retreat through the safe transit route to HOME.

1. 沿推动反方向局部退回 6 mm，释放法向载荷。
2. 在终点附近保持夹爪姿态并竖直抬高 45 mm。
3. 从局部抬高位姿经安全过渡路径返回 HOME。

`endpoint_unload_path_reason()` audits the complete endpoint, reverse, lift,
and HOME path before the push candidate is accepted. It samples robot geometry
against the known platform and the observed target cloud. Runtime execution
uses the shallow direct-blocker tolerance only during the two local unload
waypoints; the following retreat immediately restores strict contact guards.

`endpoint_unload_path_reason()` 会在接受推动候选前审计终点、反向、抬高和
返回 HOME 的完整路径。它用机器人几何检查已知平台和观测目标点云。执行期
只有两个局部卸载路点允许对直接接触障碍使用浅接触容差；随后退让立即恢复
严格接触守卫。

Inputs are the planned endpoint joint state, observed target points, push
direction, robot kinematics, and platform geometry. Outputs are two IK
waypoints, their errors, and an optional rejection reason. Object body poses or
qpos truth are not planning inputs.

输入包括规划终点关节状态、观测目标点、推动方向、机器人运动学和平台几何。
输出为两个 IK 路点、各自误差以及可选拒绝原因。物体 body pose 或 qpos 真值
不进入规划输入。

### Verification / 验证

Static and unit verification:

静态与单元验证：

```text
py_compile: passed
tests.test_end_to_end_optimization: 111 tests passed
```

The no-record smoke run and the final MP4 run both completed the long push,
endpoint unload, and strict retreat without touching the target:

无录像烟测和最终 MP4 运行都完成了长推、终点卸载与严格退让，且未接触目标：

```text
planned distance:          113.094 mm
actual distance:           118.534 mm
lateral drift:               3.162 mm
peak force:                 10.765 N
unload path mode:          endpoint_local
unload waypoints:          2
unload release confirmed:  true
unload / retreat:          ok / ok
unexpected contacts:       none
target points:             200 -> 882
```

Artifacts / 产物：

```text
results/videos/dual_full_occlusion_endpoint_unload_final_20260728.mp4
results/diagnostics/dual_full_occlusion_endpoint_unload_final_20260728.json
```

One automated reproduction ended with `clear_action_unavailable` because both
post-clear GraspNet calls produced zero candidates. A subsequent operator-run
recording with the same endpoint-local unload implementation completed the
entire task:

一次自动复现因清障后两次 GraspNet 调用均生成 0 个候选，以
`clear_action_unavailable` 结束。随后由操作者使用相同终点局部卸载实现录制，
完整任务成功：

```text
push status:                  ok
planned / actual push:        115.998 / 118.150 mm
lateral drift:                1.072 mm
unload / retreat:             ok / ok
grasp candidate:              87
grasp / close attempts:       1 / 1
target-finger contacts:       3
lift delta:                   138.7 mm
episode non-target contacts:  0
episode non-target motion:    0
result:                       stable_lift
one-shot grasp:               true
episode time:                 135.589 s
```

The successful result proves that clearing, endpoint-local unloading, rescanning,
candidate generation, grasping, and lifting can complete in one episode. The
earlier zero-candidate run remains relevant evidence of downstream candidate
availability variation; one success does not yet establish a success rate.

该成功结果证明清障、终点局部卸载、重新扫描、候选生成、抓取和抬升可以在
同一 episode 内完整执行。此前的零候选运行仍说明下游候选可用性存在波动；
单次成功尚不能代表稳定成功率。

Successful artifacts / 成功产物：

```text
results/videos/dual_full_occlusion_complete_final.mp4
results/diagnostics/dual_full_occlusion_complete_final.json
```

### Rollback / 回退

```text
/home/zhengqi-sun/桌面/search-eat/07/recycle/rollback_endpoint_local_unload_20260728/
```

## Scale-Aware Pad/Root Contact / 尺度感知的爪尖与根部接触

### Problem / 问题

After the fixed-root group-push work, every straight push inherited the global
`fixed_root` profile. Compact blockers therefore failed with
`root_contact_surface_too_short` before IK, even though their side faces were
appropriate for the smaller fingertip pad.

完成固定根部整组推动后，所有直推都继承了全局 `fixed_root` 模式。因此紧凑
障碍即使侧面适合爪尖垫片，也会在进入 IK 前被
`root_contact_surface_too_short` 拒绝。

### Selection Rule / 选择规则

`scale_aware_push_contact_mode()` now selects contact from segmented RGB-D
occupancy dimensions:

`scale_aware_push_contact_mode()` 现在根据 RGB-D 分割占用尺寸选择受力面：

```text
single blocker
and observed height <= 80 mm
and maximum observed XY extent <= 65 mm
    -> fixed_pad

coupled blockers, tall blockers, or broad blockers
    -> configured fixed_root profile
```

No case name, MuJoCo body pose, geom size, mass, or friction enters this
decision. `CLUTTER_PUSH_SCALE_AWARE_CONTACT = False` restores the global
contact profile.

该决策不使用场景名称、MuJoCo body pose、geom size、质量或摩擦。
设置 `CLUTTER_PUSH_SCALE_AWARE_CONTACT = False` 可恢复全局接触模式。

The selected mode is carried explicitly through contact offset, TCP selection,
IK, orientation checks, forbidden robot geoms, path geometry, execution, and
JSON/log output. The planner never mutates the global mode while evaluating a
candidate.

选定模式会显式传递给接触偏移、TCP 选择、IK、姿态检查、禁止机器人几何、
路径几何、执行以及 JSON/日志输出。规划候选时不会临时修改全局模式。

### Verification / 验证

```text
tests.test_end_to_end_optimization: 113 tests passed

partial_occlusion:
  target_exposed=true
  pushes=1
  contact_mode=fixed_pad
  target_points=6198
  estimated_surface=97.7%

adjacent_touching:
  target_exposed=true
  pushes=1
  contact_mode=fixed_pad
  target_points=1758
  estimated_surface=85.4%

x_partial_occlusion:
  target_exposed=true
  pushes=2
  contact_mode=fixed_pad,fixed_pad
  target_points=3722
  estimated_surface=100%

dual_full_occlusion regression:
  target_exposed=true
  pushes=1
  contact_mode=fixed_root
  target_points=882
  estimated_surface=90.6%
```

Four other compact-scene orientations no longer fail the root-height gate, but
still have no safe plan because of IK reachability, target keepout, orientation,
or the second blocker. Those are separate directional-planning limitations;
they were not weakened to claim success.

另外四个紧凑场景方向已不再被根部高度门限拒绝，但仍因 IK 可达性、目标
保护区、姿态或第二个障碍而没有安全方案。这些属于后续方向规划限制，本轮
没有放宽安全门限来制造成功。

Artifacts / 产物：

```text
results/exposure_regression/scale_aware_contact_20260728/
```

### Rollback / 回退

```text
/home/zhengqi-sun/桌面/search-eat/07/recycle/rollback_scale_aware_push_contact_20260728/
```
