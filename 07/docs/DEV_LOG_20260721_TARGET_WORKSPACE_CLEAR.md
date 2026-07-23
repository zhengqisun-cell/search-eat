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
