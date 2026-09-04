# Search-Eat 07

Observation-driven obstacle removal followed by target grasping with an SO-101
robot in MuJoCo.

## Main File

The only public Python entry point is [`main.py`](main.py).

```bash
cd /home/zhengqi-sun/桌面/search-eat/07

# Viewer
./run.sh --case partial_occlusion

# Headless run
./run.sh --case complex_five_occluders --no-gui --hold-seconds 0

# MP4 recording
./run.sh --case partial_occlusion --no-gui --hold-seconds 0 \
  --record-path results/videos/partial_occlusion.mp4
```

`run.sh` selects the correct MuJoCo rendering backend and forwards every option
to `main.py`. Run `./run.sh --help` for the complete interface.

## Diagnostic Reporting Convention / 诊断汇报约定

When a report mentions an internal status, rejection reason, gate, or parameter
name, keep the exact machine-readable token and immediately add a plain-language
explanation in parentheses. For example:
`target_search_route_attempt_budget_exhausted` (the target-search route-check
budget was used up; this does not prove that every direction is infeasible).
This reporting rule does not rename JSON fields or change runtime behaviour.

汇报内部状态、拒绝原因、门控或参数名时，保留原始机器可读字段，并紧接一个
白话括号说明。例如：`target_search_route_attempt_budget_exhausted`
（目标搜索允许检查的路线次数已经用完；不代表所有方向都不可行）。该约定
只规范说明方式，不重命名 JSON 字段，也不改变运行行为。

## Program Flow

```text
main.py
-> workflow.py (public compatibility facade)
-> core/task_runtime.py (one high-level episode loop)
-> core/observation_cycle.py / core/clear_workflow.py / core/grasp_workflow.py
-> RGB-D scan and active rescan
-> observed occupancy and path safety
-> locate target and build a target-centred 60 mm work sphere
-> push every observed intruder outside the work sphere
-> rescan and verify the sphere is clear
-> GraspNet candidate ranking
-> open-path and bilateral-closure preflight from the observed target cloud
-> guarded target grasp
-> result and optional recording
```

The 60 mm radius is a robot capability parameter in `core/config.py`, not a
case-specific scene constant. At the default open command, the moving fingertip
collision box reaches about 61 mm from the grasp TCP, so reducing this spherical
gate without replacing it with a direction-aware swept-gripper volume would
remove useful protection. Push distance is computed from observed occupancy
geometry and includes a bounded perception-uncertainty endpoint buffer. The
coarse push-line target keepout uses a 10 mm absolute floor plus the observed
target half-size and a 2 mm margin; full swept-geometry checks remain mandatory.
Compact-blocker relocation remains a safety fallback when pushing is
unreachable.

### Three-blocker dynamic scan acceptance / 三障碍动态扫描验收

Use `dynamic_only` when HOME must be followed only by online NBV poses and
never by a fixed `env_*` fallback:

```bash
MUJOCO_GL=egl ./run.sh \
  --case distributed_triple_clutter00_occlusion \
  --no-gui --hold-seconds 0 \
  --workspace-scan-policy dynamic_only \
  --stop-after-target-exposed \
  --result-json results/diagnostics/triple_dynamic_clear.json
```

The production scan path is `safe_roadmap + dynamic_only`; both are now the
defaults. HOME is the only preset startup/transit pose. Every later camera view
comes from current RGB-D workplane frontiers, target evidence, or provisional
path evidence, and every route checks the whole arm and both pad proxies.

The preferred survey exit remains 80% accounted coverage with at least three
distinct online views. The system may transfer control to **shadow clearing**
at 75% only when all of the following are observed: at least three online
views, unresolved target-sized cells attributed to a named blocker shadow, an
open frontier blocked by that obstacle, and exhaustion of safe NBV routes. This
semantic exit does not authorize grasping.

```bash
MUJOCO_GL=egl ./run.sh \
  --case distributed_triple_clutter00_occlusion \
  --no-gui --hold-seconds 0 \
  --stop-after-target-exposed \
  --active-view-debug-dir results/active_view_debug/safe_roadmap \
  --result-json results/diagnostics/safe_roadmap_clear.json
```

主流程现在默认使用 `safe_roadmap + dynamic_only`。HOME 是唯一预设的
启动/中转位姿，之后的视角都根据当前 RGB-D 证据在线计算。理想停止
条件仍是 80% accounted coverage 和至少三个不同视角。若覆盖率已达
75%，且系统已将未解释区域归因到具体障碍阴影、开放前沿又被该
障碍挡住、安全 NBV 候选已耗尽，则只允许转入“阴影清障”。这不等于
允许抓取；抓取仍需满足 700 真实目标点、70% 观测表面和 60 mm
工作区无障碍。旧 NBV 后端已移入 `recycle/`。

A target fragment below `--min-target-points` remains a search clue. It does
not collapse NBV to the nearest blocker; online candidates continue to inspect
all observation-derived shadows in gain order. During accidental-contact
recovery, motion-envelope violations remain recorded but cannot strand the arm
in contact. Any recorded violation still rejects final `grasp_ready`.

低于 `--min-target-points` 的目标碎片仍只是搜索线索，不会把 NBV
缩减为只看最近障碍；系统仍按收益检查所有观测派生的阴影。
计划外接触回撤中，运动包络越界仍会被记录，但不会把机械臂留在
接触中；任何已记录越界仍会否决最终 `grasp_ready`。
零位移回撤后会保留“障碍名+已失败接近边”，重扫后必须尝试
其它观测推面。确认非零位移后 scene epoch 变化，该路线记忆随
过期几何一同清空。清障后若必需验证的障碍离开原重访视锥，系统
会额外执行一次在线 `dynamic_only` 工作区普查，仍找不到才失败。

Scene-action budget counts effective physical changes, not raw attempts. A
safely interrupted push with less than 1 mm observed displacement remains in
the audit log but consumes no scene-action budget; the independent episode
cycle cap prevents infinite retries.

For a single-blocker fixed-pad push, execution also mirrors the planner's 1 mm
uncertainty band during precontact, but only for ``moving_root_col`` against the
currently selected blocker. Deeper root contact and every contact with the
target, platform, unrelated clutter, or another robot body remain hard stops.

中文：目标点云定位后，系统先清理以目标为中心的 60 mm 三维
工作区，重扫确认无障碍侵入后才允许抓取。默认张开命令下，活动夹垫
碰撞盒距抓取 TCP 最远约 61 mm；在没有改成方向相关夹爪扫掠体之前，
直接缩小球形门控会失去有效保护。推动距离由观测占用几何计算，并加入
有上限的感知不确定性终点余量。推动中心线粗筛采用 10 mm 绝对下限，
再叠加观测目标半尺寸和 2 mm 余量；完整扫掠几何检查仍不可跳过。
推动不可达时，小障碍搬移仍作为安全回退。

场景动作预算统计有效物理变化，而不是原始尝试次数。安全中止且观测位移
不足 1 mm 的推动仍保留在审计日志中，但不消耗场景动作预算；独立的回合
循环上限继续防止无限重试。

对单障碍 fixed-pad 推动，执行期在预接触阶段也使用与规划器一致的
1 mm 边界，但只适用于 ``moving_root_col`` 与当前直接障碍的接触。
更深的根部接触，以及与目标、平台、其它障碍或其它机器人部件的接触
仍会硬中止。

When a blocker is very close to the target, local clearing first enumerates the
four side faces of its observed OBB. Faces that require entering the target
keepout, initially move the blocker toward the target, or have no platform
travel are discarded. Each surviving face normal receives one bounded
deterministic IK search before the legacy direction fan is considered. This
ordering is observation-driven and does not weaken any downstream safety guard.
The option is experimental and disabled by default; set
`CLUTTER_FACE_FIRST_PUSH_ENABLED = True` only for controlled comparisons.

中文：障碍与目标极近时，局部清障先枚举观测 OBB 的四个侧面。需要进入
目标保护区、会先把障碍推向目标、或没有平台行程的侧面会被丢弃；剩余面
法向推动先执行一次有界的确定性 IK 搜索，再考虑旧方向扇。该排序只依赖
观测结果，不会放宽后续任何安全守卫。
该选项目前属于实验功能并默认关闭；只在受控对比时将
`CLUTTER_FACE_FIRST_PUSH_ENABLED` 设为 `True`。

Before the first real gripper close, each candidate is checked with the open
gripper along its current-to-pregrasp-to-grasp joint path. The same preflight
then samples jaw closure and requires predicted support from both fingertip
pads without a finger-root collision. Failed candidates are rejected during
planning, so they do not consume a physical grasp attempt. The preflight uses
the fused target cloud and robot forward kinematics only.

中文：第一次真实闭合前，系统用张开夹爪检查“当前姿态 -> 预抓取 ->
抓取”关节路径，再采样夹爪闭合过程；只有预计两个指尖夹垫都能支撑目标，
且指根不会先碰到目标的候选才允许执行。失败候选在规划阶段被拒绝，不消耗
真实抓取次数。预检只使用融合目标点云和机器人正运动学。

Runtime decisions use RGB-D, segmentation, observed occupancy, camera pose,
robot state, kinematics, and platform bounds. MuJoCo object pose truth is not a
planning input.

Path safety is evaluated for the whole robot, not only the tool centre point.
The shared guard in `core/observed_path_safety.py` interpolates every planned
joint segment, applies forward kinematics, and checks every collidable robot
geometry against the static platform and RGB-D-derived occupancies. It covers
scan motions, push approach/contact/shove/retreat, target-grasp preflight, and
blocker pickup/lift/transit planning. Unrelated blockers and the platform remain
hard planning constraints. For the directly pushed blocker, observed-surface
overlap is separated into a 1 mm RGB-D uncertainty band, explicitly planned
contact surfaces, and jaw/wrist mesh overlaps that require exact runtime contact
validation. The wrist alone keeps its existing 2 mm execution limit; unnamed
jaw meshes have zero runtime contact tolerance. Relocation placement and retreat
retain execution-time guards and are not claimed as fully preplanned here.

中文：路径安全检查面向整台机器人，而不只检查末端点。
`core/observed_path_safety.py` 会对每段关节路径插值、计算正运动学，再把
所有可碰撞机器人部件与静态平台及 RGB-D 观测占用逐一比较。该守卫已用于
扫描运动、推动的接近/接触/推动/回撤、目标抓取预检，以及障碍拾取/抬升/
转运规划。平台和无关障碍始终是规划期硬约束。对于直接推动的障碍，系统
区分 1 mm RGB-D 观测误差带、明确指定的计划推面，以及必须交给执行期精确
接触判断的夹爪/手腕网格重叠。只有手腕保留现有 2 mm 执行上限；未命名
夹爪网格仍是零真实接触容差。障碍放置及其回撤目前保留执行期守卫，本文
不将其描述为已经完成全路径预规划。

For a completely hidden target, the workflow first runs a broad, collision-
guarded environment survey. A target-search next-best view may then reveal a
partial target cloud. If the blocker occupancy remains uncertain, pushing is
allowed only after the survey has enough independent views and raw RGB-D bounds
show a support-anchored, push-stable obstacle. The push planner protects a
60 mm target workspace plus at most 15 mm of perception margin, checks both a
moving and friction-lagging blocker, and rescans before any grasp attempt.

中文：目标完全不可见时，工作流先执行带碰撞守卫的广域环境补扫，再由
目标搜索 next-best-view 尝试发现部分目标点云。若障碍占用仍不确定，只有
补扫视角数量充足，且原始 RGB-D 边界显示障碍受工作台支撑并适合推动时，
系统才允许保守推动。推动规划保护 60 mm 目标工作区并最多加入 15 mm 感知
余量，同时检查障碍随动和摩擦滞后两种状态；任何抓取前都必须重新扫描。

## Structure

```text
main.py       public Python entry
run.sh        public shell entry
workflow.py   compatibility facade and stable public helper interface
core/task_runtime.py   high-level episode orchestration
core/         focused CLI, scene, observation, task, clear, grasp, and audit modules
scenes/       task definitions and MJCF generation
tests/        all unit and structure tests
tools/        diagnostics, acceptance, and environment maintenance
docs/         detailed contracts and development evidence
results/      generated on demand
recycle/      reversible historical material
```

## Inputs And Outputs

Inputs:

- `--case` or an explicit `--xml` scene;
- optional randomized scene seed;
- RGB-D/segmentation and robot state produced during execution;
- GraspNet checkpoint through `THINKGRASP_ROOT`.

Outputs:

- stage-by-stage console diagnostics;
- optional MP4/GIF via `--record-path`;
- optional JSON audit via `--result-json`;
- process exit code indicating task completion.

## Support Commands

```bash
# Generate all canonical scenes
.venv-gpu/bin/python -m scenes.generate

# Run all unit tests
PYTHONDONTWRITEBYTECODE=1 .venv-gpu/bin/python -m unittest discover -s tests -v

# Run the end-to-end acceptance harness
./tools/run-acceptance.sh --help
```

See [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md) for internal module
contracts and [`docs/SCENARIOS.md`](docs/SCENARIOS.md) for scene semantics.
The measured outcome and rollback instructions for the workflow split are in
[`docs/WORKFLOW_HEALTH_REFACTOR_20260904.md`](docs/WORKFLOW_HEALTH_REFACTOR_20260904.md).
The complete environment-to-strategy flow is available in
[`workflow_e.md`](workflow_e.md) (English) and
[`workflow_zh.md`](workflow_zh.md) (中文).
The RGB-D point-cloud fusion, observed occupancy, and next-best-view details are
documented bilingually in
[`docs/RGBD_OCCUPANCY_ACTIVE_VIEW.md`](docs/RGBD_OCCUPANCY_ACTIVE_VIEW.md).
For a shorter Chinese explanation focused only on how NBV achieves high
workspace coverage, see
[`docs/NBV_HIGH_COVERAGE_SCAN_ZH.md`](docs/NBV_HIGH_COVERAGE_SCAN_ZH.md).
Its complete plain-Chinese companion, covering sections 1 through 7 from RGB-D
back-projection to feedback-loop stop conditions, is
[`docs/RGBD_OCCUPANCY_ACTIVE_VIEW_ZH.md`](docs/RGBD_OCCUPANCY_ACTIVE_VIEW_ZH.md).
The same pipeline is available as a standalone interactive decision flowchart:
[`docs/RGBD_ACTIVE_VIEW_FLOWCHART.html`](docs/RGBD_ACTIVE_VIEW_FLOWCHART.html).

上述 RGB-D、占用与主动视角第 1 至第 7 节的完整白话中文版见
[`docs/RGBD_OCCUPANCY_ACTIVE_VIEW_ZH.md`](docs/RGBD_OCCUPANCY_ACTIVE_VIEW_ZH.md)。
对应的交互式详细判断流程图见
[`docs/RGBD_ACTIVE_VIEW_FLOWCHART.html`](docs/RGBD_ACTIVE_VIEW_FLOWCHART.html)。
The complete plain-Chinese explanation of hidden-space reveal clearing,
including every directly involved planner and executor function, is in
[`docs/REVEAL_SPACE_CLEARING_ZH.md`](docs/REVEAL_SPACE_CLEARING_ZH.md).

隐藏目标时的“揭露空间清障”完整白话中文说明，包括直接相关的
规划与执行函数，见
[`docs/REVEAL_SPACE_CLEARING_ZH.md`](docs/REVEAL_SPACE_CLEARING_ZH.md)。

## Rollback

The one-shot grasp preflight can be disabled with
`core/config.py:ONE_SHOT_GRASP_PREFLIGHT = False`. The exact source snapshot
from before this change is preserved at
`recycle/20260721-150332-one-shot-grasp/` with checksums and restore commands.

中文：可将 `core/config.py` 中的 `ONE_SHOT_GRASP_PREFLIGHT` 设为
`False` 回退到旧抓取排序；完整改动前快照、校验值和恢复命令位于
`recycle/20260721-150332-one-shot-grasp/`。

The pre-refactor active tree is preserved at
`recycle/20260721-single-entry-structure/`. Its `restore.sh` first saves the
current layout and then restores the previous one without deleting either copy.

The full-occlusion generalization snapshot, source hashes, and per-file restore
commands are stored in `recycle/full_occlusion_generalization_20260721_154137/`.

中文：完全遮挡泛化改动前的快照、源码哈希和逐文件恢复命令保存在
`recycle/full_occlusion_generalization_20260721_154137/`。

The push planner uses a startup-to-coupled motion contract. During the first
`3 mm` of pusher travel, planning covers the possibility that the blocker is
still stationary. Once blocker motion is confirmed, only synchronous following
is considered; lag cannot continue accumulating. If motion is not confirmed
inside the startup window, execution stops and retreats.
Push-path planning also keeps the calibrated fingertip envelope at least
`0.5 mm` above the platform and limits adjacent approach checks to at most
`0.0125 rad` per controlled joint. These are planning margins only: runtime
platform contact remains a zero-tolerance stop, and IK, force, speed, and pad
dimensions are unchanged.
Jaw roots remain forbidden planning surfaces. Single-blocker execution only
tolerates a configurable `0.2 mm` numerical graze. Adjacent-group pushing has
a separate observation-voxel-bounded exception: `fixed_root_col` may brush the
selected taller blocker by at most 4 mm, while target and passive-blocker
contact remain forbidden.

中文：推动规划器现在使用“启动到同步跟随”契约。推动器的前 `3 mm`
行程内，规划会覆盖障碍仍可能静止的情况；确认障碍开始移动后，只考虑
障碍与推动器同步跟随，不允许滞后继续累积。启动窗口内未确认移动时，
执行器停止并回撤。推动路径规划还要求标定指尖包络至少高于平台
`0.5 mm`，并把接近路径相邻检查间的受控关节变化限制为最多
`0.0125 rad`。这些都只是规划余量：运行时平台接触仍为零容忍中止，
IK、推力、速度和夹垫尺寸均未改变。夹爪根部始终不是合法规划推面；单障碍推动仅允许
可配置的 `0.2 mm` 数值级轻擦。整组推动有独立的观测体素上限例外：
`fixed_root_col` 最多可轻擦选中的高障碍 4 mm，目标和被动障碍仍禁止接触。

Rollback / 回退：将 `CLUTTER_PUSH_STARTUP_COUPLING_ENABLED` 设为
`False` 恢复旧的有界滞后模型；将 `CLUTTER_PUSH_ROOT_GRAZE_TOLERANCE` 设为 `0.0`
恢复执行期零容忍。完整改动前快照位于
`recycle/bounded_push_lag_20260721_171920/`。

## Push Feedback Mode / 推动反馈模式

`core/config.py:CLUTTER_PUSH_FEEDBACK_MODE` currently defaults to
`privileged_simulator`. Geometric planning still uses RGB-D occupancy only,
but low-level push execution reads MuJoCo contact identity, normal force, and
selected-blocker displacement. It slows above 4 N, keeps the 160 N
single-blocker ceiling and 30 N coupled-group ceiling, confirms sliding after
1 mm true along-axis motion, and unloads below 95% of measured sliding force.

中文：当前默认值为 `privileged_simulator`。视角、障碍排序、推面、
方向和距离仍只由 RGB-D 占用规划；但底层推动执行直接读取
MuJoCo 接触身份、法向力和所选障碍位移。设为 `observable_effort`
可恢复原状态相关电流残差执行器。本次修改前快照位于
`backups/privileged_push_feedback_20260731-203155/`。
