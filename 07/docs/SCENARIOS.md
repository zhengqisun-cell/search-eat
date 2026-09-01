# Easy Tasks

This folder contains the Easy and Median benchmark scenarios from the
experiment list. Scene XML is generated on demand from the canonical Python
scene definitions.

## Goal

Build benchmark cases that use one shared method:

- perfect simulator point clouds and object segmentation are allowed as
  perception inputs;
- GraspNet provides grasp candidates;
- cleanup should be intelligent and minimal, preferring better viewpoints or
  short local pushes before broader clearing;
- environment generation may be scripted, but policy logic must not hardcode a
  per-case solution.

## Cases

- `single_cube`: pick up a visible cube.
- `adjacent_touching`: pick up a cube touching another cube along X without
  blocking common Y-axis grasps; expected behavior is no push.
- `y_adjacent_touching`: pick up a cube touching another cube along Y, which
  blocks common Y-axis grasps; expected behavior is to prefer X-axis grasping
  before pushing.
- `partial_occlusion`: pick up a cube partially occluded by a larger cube;
  expected behavior is to seek a better view before pushing.
- `x_partial_occlusion` and `y_partial_occlusion`: orientation variants of the
  one-blocker partial-occlusion task. The Y variant keeps the robot-side table
  edge at `x=0.13 m` but extends its far edge to `x=0.45 m`, preventing the
  platform boundary from artificially eliminating otherwise valid straight
  pushes. Target and blocker poses are unchanged.
- `full_occlusion`: pick up a cube fully occluded by a larger cube; expected
  behavior is minimal disturbance cleanup before grasping.
- `separated_dual_full_occlusion`: two obstacles are spatially separated; only
  the smaller obstacle hides the target from HOME. This tests whether the
  shared policy identifies and clears the relevant occluder instead of
  mechanically selecting the largest object.
- `separated_triple_full_occlusion`: three obstacles retain at least 50 mm of
  pairwise surface clearance for independent pushing. Only the smallest one
  hides the target, while the other two test observation-driven search order.
- `separated_triple_second_largest_occlusion`: the same three physical obstacle
  sizes remain independently separated, but the second-largest obstacle alone
  hides the target. This isolates whether search and clearing decisions follow
  observed occlusion evidence instead of a fixed smallest/largest-object rule.
- `distributed_triple_second_largest_occlusion`: preserves that same target and
  obstacle-size relation, but places the two distractors near opposite
  positive/negative Y platform edges. The negative-Y `clutter_01` is shifted
  30 mm toward the robot base to isolate far-reach effects. Pairwise surface
  clearance remains at least 140 mm, and the runtime policy is unchanged.
- `distributed_triple_clutter00_occlusion`: retains central `clutter_02` and
  negative-Y `clutter_01`. Positive-Y `clutter_00` lies between the robot's
  interior observation region and a target placed 0.5 mm beyond its +Y face,
  toward the platform edge. Its wide-X/shallow-Y footprint closes oblique
  sightlines while keeping its volume smaller than both distractors. This
  preserves a long inward clearing direction. The shared runtime policy ranks
  blockers by observed unresolved-shadow evidence and receives no case label or
  target pose.
- `distributed_triple_clutter01_occlusion`: moves the target and its sole
  `clutter_01` occluder together to the positive-Y side of the platform. The
  other two obstacles occupy separate negative-Y regions with at least 80 mm
  pairwise surface clearance. The runtime policy is unchanged and receives no
  target-region or occluder label.
- `clutter02_only_full_occlusion`: diagnostic isolation using the default
  platform and the exact target/`clutter_02` geometry and poses from the
  distributed three-blocker scene, with `clutter_00/01` removed.
- `median_partial_multi_occlusion`: pick up a cube partially occluded by two
  larger cubes.
- `median_full_multi_occlusion`: pick up a cube fully occluded from the home
  view by three larger cubes.

The X/Y variants are deliberate orientation tests and use the same policy.
Task names and scene-generation parameters are offline provenance only; the
runtime policy receives RGB-D/segmentation point clouds and robot state.

For a fully occluded scene, exhausting all observation-derived views without
finding the target is a valid active-view training outcome. Collection records
it as `active_view_only_target_search_exhausted` instead of inventing a target
cloud or reading target pose truth. In the complete manipulation task the
runner now treats this result as a request for search clearing: it estimates
possible target shadows behind observed occluders, moves one occluder, and
rescans. It does not stop merely because the target has zero visible points.

## Generate Scenes

Generate all deterministic MJCF scenes:

```bash
cd /home/zhengqi-sun/桌面/search-eat/07
.venv-gpu/bin/python -m scenes.generate
```

Generate one scene:

```bash
.venv-gpu/bin/python -m scenes.generate --case partial_occlusion
```

Outputs:

```text
scenes/model/single_cube.xml
scenes/model/adjacent_touching.xml
scenes/model/y_adjacent_touching.xml
scenes/model/partial_occlusion.xml
scenes/model/x_partial_occlusion.xml
scenes/model/y_partial_occlusion.xml
scenes/model/full_occlusion.xml
scenes/model/separated_dual_full_occlusion.xml
scenes/model/separated_triple_full_occlusion.xml
scenes/model/separated_triple_second_largest_occlusion.xml
scenes/model/distributed_triple_second_largest_occlusion.xml
scenes/model/median_partial_multi_occlusion.xml
scenes/model/median_full_multi_occlusion.xml
```

The XML files include the SO-101 robot from `core/model` and name non-target
bodies as `clutter_XX`, so core perception and push logic can
reuse the same segmentation conventions.

## Run Robot

Run the baseline visible-cube task without opening the viewer:

```bash
cd /home/zhengqi-sun/桌面/search-eat/07
MUJOCO_GL=egl THINKGRASP_ROOT=/home/zhengqi-sun/桌面/ThinkGrasp-git \
./run.sh --case single_cube --no-gui --hold-seconds 0
```

Audit only whether scanning and clearing expose the target, without loading
GraspNet or executing a grasp:

仅检查扫描和清障是否已经暴露目标，不加载 GraspNet，也不执行抓取：

```bash
MUJOCO_GL=egl ./run.sh \
  --case full_occlusion \
  --no-gui --hold-seconds 0 \
  --max-unknown-surface-ratio 0.30 \
  --stop-after-target-exposed \
  --min-exposure-surface-ratio 0.70 \
  --result-json results/diagnostics/full_occlusion_exposure.json
```

Exposure-only success requires enough observed target points, at least 70%
observation-derived surface coverage, and no observed blocker inside the
60 mm target workspace. These are point-cloud and occupancy checks; simulator
object pose truth is not a policy input.

暴露审计成功需要目标观测点数达标、基于观测估计的表面覆盖率至少为 70%，
且目标周围 60 mm 工作区内没有观测障碍。这些都是点云和占用检查；仿真物体
位姿真值不作为策略输入。

Run with the MuJoCo viewer:

```bash
cd /home/zhengqi-sun/桌面/search-eat/07
MUJOCO_GL=glfw THINKGRASP_ROOT=/home/zhengqi-sun/桌面/ThinkGrasp-git \
./run.sh --case single_cube
```

Do not combine `MUJOCO_GL=egl` with viewer mode. Use `egl` only with
`--no-gui`; use `glfw` for the MuJoCo viewer.

Inputs:

- `--case`: any case listed above, including both Median multi-occluder cases.
- `--xml`: optional direct MJCF path; overrides `--case`.
- Grasp runtime flags such as `--perception`, `--observation-mode`,
  `--search-candidates`, `--no-gui`, and `--hold-seconds` are forwarded to the
  reused core grasp pipeline.
- `--selection-mode geometric`: default policy for benchmark claims. It uses
  GraspNet candidates plus scanned target/clutter point clouds and AABBs, but
  does not clone MuJoCo to pre-execute candidates. If the chosen grasp fails
  because a visible non-target blocks the grasp, the runner performs a short
  observation-limited local clear, rescans, and retries until `--max-easy-pushes`
  is exhausted.
- `--selection-mode physical`: simulator oracle/debugging policy. It clone-probes
  candidates in MuJoCo before choosing, so it should be reported separately from
  the observation-limited benchmark method.
- `--blocker-axis-weight`: soft ranking penalty for closing the gripper along
  the target-to-blocker direction.
- `--blocker-axis-hard-threshold`: compatibility name for the audit threshold
  that marks jaw axes nearly parallel to a nearby blocker direction. Alignment
  remains a ranking penalty; checked route geometry and the observed closure
  corridor own hard collision rejection.
- `--side-grasp-gap-candidates`: extra side-grasp clearance values used by
  physical/oracle retries after the normal `--grasp-gap`.
- `--side-grasp-z-bias-candidates`: extra side-grasp height biases used by
  physical/oracle retries after the normal `--grasp-z-bias`; geometric benchmark
  selection does not use these clone-probe fallbacks.
- `--max-easy-pushes`: maximum local-clear pushes after all safe grasp
  candidates fail. The default is `2`.
- `--max-observed-target-shift`: maximum allowed target-cloud center shift after
  a local clear before the runner asks for AABB overlap evidence. This check
  uses the next RGB-D scan, not MuJoCo body truth.
- `--min-observed-target-overlap`: minimum target AABB overlap ratio accepted
  when clearing an occluder changes which target surfaces are visible.
- `--disable-easy-clear`: run grasp-only evaluation without local pushes.

### Clear-action policy

The default cleanup policy is observation-driven and shared by all cases:

```text
safe active views
-> estimate occluder size/support from RGB-D occupancy
-> compact and comfortably graspable: pick and place
-> larger with broad support: short guarded push
-> retry the capability-compatible fallback when planning fails
-> rescan before planning the target grasp
```

Inputs are segmented object point clouds, 4 mm voxel occupancy, XY OBBs,
camera-derived target-search shadows, robot kinematics, and known platform
bounds. MuJoCo object poses, masses, and case names are not policy inputs.

`core/config.py::SIZE_AWARE_CLEAR_ACTIONS` is the rollback switch. Set
it to `False` to restore the previous fixed push-then-relocation order.
`TARGET_SEARCH_CLEAR_ENABLED` separately disables cleanup when all active views
still see zero target points.

When a small target fragment is visible but the occluded surface remains above
the uncertainty limit, `OCCLUDED_SPACE_REVEAL_ENABLED` keeps the run in search
mode until safe active views are exhausted. The controller then attempts one
short `search_reveal_push` away from the estimated shadow and immediately
rescans; it does not treat sparse points as permission to start ordinary grasp
workspace clearing.

当只看到少量目标点、遮挡未知面仍超过门限时，
`OCCLUDED_SPACE_REVEAL_ENABLED` 会让系统继续处于空间搜索模式。只有在
所有安全主动视角耗尽后，才尝试一次远离遮挡阴影的短距离
`search_reveal_push`，随后立即重扫；稀疏目标点不再直接触发普通抓取工作区清理。

Reveal-push reachability is searched inside a camera-facing direction cone.
The planner samples observed-face centre/offset contacts, support-anchored
heights, wrist tilts, stand-off heights, and deterministic robot-only IK seeds.
Candidates entering the possible target shadow, leaving the platform, touching
other observed clutter, exceeding the 10 mm contact/push IK limit, or failing the full robot
geometry guard remain rejected. `BLOCKER_REVEAL_*` constants bound this search.

揭露推动的可达性在朝相机的方向锥内搜索。规划器会尝试观测近侧面的
中心/偏置接触点、基于支撑面的多个高度、腕部倾角、悬停高度和仅依赖机器人
状态的确定性 IK 初值。任何进入可能目标阴影、超出平台、碰到其它观测障碍、
接触/推动路点超过 10 mm IK 误差或未通过完整机器人几何守卫的候选仍会被拒绝。
阴影退让判定使用每个阴影的相机径向轴，不用世界坐标 AABB 代替旋转阴影。

In a mutually blocked target-search scene, the controller now honours the
observation-only action assessment: a graspable compact or tipping-prone
neighbour is relocated first, while a broad stable blocker is still pushed.
`TARGET_SEARCH_RESPECT_SIZE_AWARE_ACTION=False` restores the former forced-push
order. Every successful relocation is followed by RGB-D placement verification
and a complete replan.

在多障碍互锁的目标搜索场景中，控制器现在遵守仅基于观测的动作评估：
可稳定夹取的紧凑或易倾倒邻近障碍先搬移，宽底稳定障碍仍优先推动。搬移后
必须通过 RGB-D 验证放置位置并完整重规划。

Before an active scan move, the runner checks the interpolated robot path
against voxel occupancies built from the scans already available. A predicted
intersection rejects the view before motion. Runtime target/clutter contact
still rejects the view and retreats to the scan-start pose as a second safety
layer. Contact is therefore not an implicit push.
Explicit push stages guard possible target shadows and other clutter. Relocation
stops descent on the first selected-blocker touch, then closes; target and other
blockers remain hard guarded.

GraspNet candidate centers are preserved by the RGB-D execution path. Only the
coordinate along the jaw closing axis is projected to the observed target
mid-plane; the candidate's side-face tangent and height remain part of the
executed grasp. Among safe and reachable candidates, ranking is stability-first:
bilateral pad support, side-face center offset, blocker-axis clearance, target
center distance, IK error, then the aggregate candidate score.

Outputs:

- Console logs for active RGB-D observation, fused target point count, visible
  clutter occupancies, clear-action assessments, pushes/relocations, selected
  candidate, and final grasp result.
- No benchmark result files are written by default.

## Active-View Policy Boundary

Easy/Median tasks use the hand-tuned observation-limited planner in
`core/active_view_planning.py`. The runner ranks dynamic camera views
by visible-cloud uncertainty, line of sight, expected surface coverage, path
safety, and minimum gain. It does not load a learned gain predictor.

Historical episode collection, BC, gain-predictor, and AB-evaluation material
is outside the active tree under the root cleanup recycle bundle. Maintained RL
experiments live in the sibling `08rl/` project.

Benchmark scoring remains strict: a grasp is rejected if it carries or
significantly disturbs a non-target `clutter_*` object.

## Reuse Policy

Prefer extending modules behind `workflow.py` rather than adding another
program entry point:

- scene XML and SO-101 model generation;
- RGB-D/segmentation and point-cloud utilities;
- GraspNet loading and candidate ranking;
- minimal-disturbance push planning and execution.

Do not copy large blocks of control or perception code into this folder unless a
benchmark-specific adapter is genuinely needed.

### Stable blocker pickup / 稳定障碍夹取

Blocker relocation uses the same force-controlled closing interval as target
grasping: the gripper position servo is temporarily released while `GFC`
closes the moving pad. The measured seated aperture is then latched as the
position-hold setpoint. Force control remains active during lift, transit, and
placement motion, and the position servo is restored after each guarded motion
segment. Carried-object motion uses a smaller joint interpolation step and a
short force-controlled settling interval to prevent inertial slip. Relocation still
requires simultaneous contact on `fixed_pad_col` and `moving_pad_col`; root
contact or unilateral pad contact is a failed pickup, not a successful move.

障碍搬移与目标抓取使用相同的力控闭合区间：`GFC` 驱动活动夹垫时临时释放
夹爪位置伺服；形成双侧接触后，将实际闭合角锁存为抬升和搬运时的位置
保持目标。抬升、水平搬运和下放运动期间继续由夹紧力主导，每段受保护
运动结束后恢复位置伺服；持物运动采用更细的关节插值，并在每段末端短暂
力控稳定，避免惯性滑移。搬移仍严格要求 `fixed_pad_col` 与
`moving_pad_col` 同时接触；指根接触或单侧夹垫接触均判定为夹取失败。

`placement_center` always denotes the expected observed object center. The
gripper transport uses a separate XY-only translation, so post-placement RGB-D
verification does not compare an object center with a side-grasp height.

`placement_center` 始终表示预计可观测的物体中心；夹爪搬运使用独立的纯 XY
平移，因此放置后 RGB-D 验证不会再把物体中心与侧面抓取高度错误比较。
放置验收保持 30 mm 的 XY 误差上限；由顶视点云切换为侧视点云造成的 Z
中心变化单独记录为诊断值，不作为平面放置失败。

After opening at the placement point, the gripper settles, retreats vertically,
and verifies that the blocker has detached before returning HOME. The released
blocker is included in the HOME-path contact guard, preventing pad drag.

夹爪在放置点张开后先稳定、垂直退离并确认障碍已经脱离，再返回 HOME；
已放置障碍会加入 HOME 回程接触守卫，防止夹垫拖拽物体。

Placement descends through a 10 mm observation-planned seating allowance and
stops as soon as blocker-platform support is detected. This simulates the
motor-current/support-force feedback available to a real arm; opening is slow
and is forbidden before support exists.

放置阶段在名义高度下方保留 10 mm 落座搜索余量，并在检测到障碍-平台支撑
后立即停止；这对应真实机械臂可用的电机电流/支撑反力反馈。未确认支撑前
禁止张开夹爪，确认后以较慢速度释放。

Blocker closure is feedback-terminated: `GFC` stops as soon as both pad
contacts remain stable for the configured short window. It does not continue
for the generic fixed `CLOSE_STEPS`, which can eject a tall blocker after the
first valid pinch.

障碍闭合采用反馈终止：两个夹垫接触在短窗口内连续稳定后立即停止 `GFC`，
不再执行完整的固定 `CLOSE_STEPS`，避免首次有效夹持后继续挤压并弹出高物体。

By default, relocation is limited to compact blockers. Large or tall blockers
may fit the jaw width but still rotate or topple under two-finger transport;
they use guarded pushing only and fail closed when no safe push exists. Set
`BLOCKER_RELOCATION_COMPACT_ONLY = False` to restore the legacy preference.

默认仅允许搬移紧凑障碍。大型或高障碍即使宽度可夹，双指搬运时仍可能旋转
或倾倒，因此只使用受保护推动；无安全推动方案时明确失败。将
`BLOCKER_RELOCATION_COMPACT_ONLY = False` 可恢复旧策略。

Adjacent large blockers may be pushed as one translating group when a gripper
cannot safely enter between them. Selection uses only segmented RGB-D occupancy:
the compensated XY gap must be no more than
`ADJACENT_GROUP_PUSH_MAX_GAP`, both objects must be large, and the shorter
object must be at least `ADJACENT_GROUP_PUSH_MIN_HEIGHT_RATIO` (default `0.50`)
of the taller one. The taller observed blocker is the direct contact member.
Stability-first mode accepts only the observed centre-to-centre force line:
the push/transfer-direction cosine must be at least `0.999`, and angled group
pushes are disabled. The coupled group uses the broad `fixed_root_col` as its
explicit planned pusher; pads, the moving root, target, and passive blocker
remain protected. The planner computes the exact observation-derived travel
needed to move both occupancies out of the target workspace, up to a guarded
`130 mm` ceiling. For travel above the legacy `50 mm` segment, it inserts a
Cartesian IK waypoint at least every `25 mm` and audits geometry at least every
`4 mm`. Coupled execution uses fine command increments, allows at most `4 mm`
unconfirmed travel before effort must indicate sliding, and aborts at a `30 N`
force proxy. At the endpoint it reverses locally by `6 mm`, lifts by `45 mm`,
and only then returns HOME. Every successful action still invalidates stale
geometry and requires fresh RGB-D scanning. Set
`ADJACENT_GROUP_PUSH_ENABLED = False` to restore independent blocker planning;
set `ADJACENT_GROUP_PUSH_LONG_STROKE_ENABLED = False` to restore the `50 mm`
distance ceiling.

当夹爪无法安全进入两个相邻大型障碍之间时，系统可将它们视为共同平移的一组。
该判断只使用分割 RGB-D 占用：补偿观测分辨率后的 XY 间隙不得超过
`ADJACENT_GROUP_PUSH_MAX_GAP`，两个物体都必须是大型障碍，且较矮者高度必须
至少达到较高者的 `ADJACENT_GROUP_PUSH_MIN_HEIGHT_RATIO`（默认 `0.50`）。
系统始终只让固定夹爪根部宽面接触观测高度更高的障碍，并要求推动方向从高障碍指向被动成员。
稳定优先模式只接受观测到的两物体中心传力线：推动方向与传力方向的余弦必须
至少为 `0.999`，斜向整组推动被禁用。组合障碍明确使用 `fixed_root_col`
根部宽面接触较高成员；垫片、活动根部、目标和被动障碍仍受保护。
规划器根据观测几何在线计算让两个占用都退出目标工作区所需的距离，上限为
`130 mm`。超过旧 `50 mm` 短行程时，至少每 `25 mm` 插入一个笛卡尔 IK
路点，并至少每 `4 mm` 复核一次整机几何。执行采用更细的指令步进；推面最多
前进 `4 mm` 就必须由电机努力量确认滑动，并在力代理达到 `30 N` 时中止。
到达终点后先局部反向 `6 mm`、抬高 `45 mm`，再返回 HOME。成功动作仍会
使旧几何失效并强制重新 RGB-D 扫描。将
`ADJACENT_GROUP_PUSH_ENABLED = False` 可恢复逐个障碍规划；将
`ADJACENT_GROUP_PUSH_LONG_STROKE_ENABLED = False` 可恢复 `50 mm` 距离上限。

Straight-push contact is also scale-aware. A single blocker uses the fixed
fingertip pad only when its RGB-D-derived height is at most `80 mm` and its
maximum robust XY extent is at most `65 mm`. Coupled, tall, or broad blockers
use the configured broad root face. The selected mode is propagated through
contact gap, TCP site, IK, orientation audit, geometry checks, and execution.
Set `CLUTTER_PUSH_SCALE_AWARE_CONTACT = False` to restore the global mode.

直推受力面还会按尺度选择。只有 RGB-D 观测高度不超过 `80 mm`、稳健 XY
最大尺寸不超过 `65 mm` 的单障碍才使用固定爪尖垫片；成组、高大或宽障碍
使用配置的根部宽面。选中的模式会贯穿接触间隙、TCP site、IK、硬姿态复核、
几何检查和执行。将 `CLUTTER_PUSH_SCALE_AWARE_CONTACT = False` 可恢复全局模式。
