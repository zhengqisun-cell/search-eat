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

## Program Flow

```text
main.py
-> workflow.py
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
case-specific scene constant. The push distance is computed from observed
occupancy geometry and includes a bounded perception-uncertainty endpoint
buffer. Compact-blocker relocation remains a safety fallback when pushing is
unreachable.

中文：目标点云定位后，系统先清理以目标为中心的 60 mm 三维
工作区，重扫确认无障碍侵入后才允许抓取。60 mm 是由机器人物理
尺寸决定的能力参数，推动距离由观测占用几何计算，并加入有上限的
感知不确定性终点余量。推动不可达时，小障碍搬移仍作为安全回退。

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
workflow.py   complete task orchestration
core/         perception, planning, push, relocation, and grasp implementation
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
The complete environment-to-strategy flow is available in
[`workflow_e.md`](workflow_e.md) (English) and
[`workflow_zh.md`](workflow_zh.md) (中文).
The RGB-D point-cloud fusion, observed occupancy, and next-best-view details are
documented bilingually in
[`docs/RGBD_OCCUPANCY_ACTIVE_VIEW.md`](docs/RGBD_OCCUPANCY_ACTIVE_VIEW.md).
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

The push planner uses a bounded friction-lag envelope only for an observed
blocker with confident occupancy and stable support. It checks every sampled
blocker pose from the maximum lag to ideal pad following. Uncertain or
tip-prone blockers retain the stationary worst-case guard. During execution,
motor-effort inference must confirm motion before the pad outruns the bound.
Jaw roots remain forbidden planning surfaces. Single-blocker execution only
tolerates a configurable `0.2 mm` numerical graze. Adjacent-group pushing has
a separate observation-voxel-bounded exception: `fixed_root_col` may brush the
selected taller blocker by at most 4 mm, while target and passive-blocker
contact remain forbidden.

中文：推动规划器仅对“占用高置信且支撑稳定”的已观测障碍使用有界摩擦
滞后包络，并检查从最大滞后到理想随动之间的全部采样位姿。不确定或易倾倒
障碍仍采用静止最坏情况守卫；执行时，夹垫越过滞后上限前必须由关节电机
努力量确认物体在运动。夹爪根部始终不是合法规划推面；单障碍推动仅允许
可配置的 `0.2 mm` 数值级轻擦。整组推动有独立的观测体素上限例外：
`fixed_root_col` 最多可轻擦选中的高障碍 4 mm，目标和被动障碍仍禁止接触。

Rollback / 回退：将 `CLUTTER_PUSH_BOUNDED_LAG_ENABLED` 设为 `False`
恢复静止最坏情况；将 `CLUTTER_PUSH_ROOT_GRAZE_TOLERANCE` 设为 `0.0`
恢复执行期零容忍。完整改动前快照位于
`recycle/bounded_push_lag_20260721_171920/`。
