"""Public command-line contract for the Search-Eat 07 workflow.

中文：集中定义 Search-Eat 07 工作流的公共命令行接口和夹取参数解析。

Inputs / 输入:
    Operator arguments accepted by root ``main.py`` and ``run.sh``.
    根目录 ``main.py`` 与 ``run.sh`` 接收的操作者参数。

Outputs / 输出:
    A stable ``ArgumentParser`` plus parsed grasp fallback values. This module
    owns no simulator state and performs no task action.
    稳定的参数解析器及夹取回退参数；本模块不拥有仿真状态，也不执行任务动作。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import config as cfg
import evaluate_grasp_shapes as eval_shapes
import graspnet_from_mujoco as bridge
from scenes.generate import CASES


ROOT_07 = Path(__file__).resolve().parents[1]
SCENES_DIR = ROOT_07 / "scenes"


def make_parser() -> argparse.ArgumentParser:
    """Create the workflow command-line interface.

    中文：创建工作流命令行接口，集中定义场景、感知、清障、抓取、录制和
    审计参数；调用者无需了解 ``core/`` 的内部模块参数组织。

    Inputs / 输入:
        Command-line arguments supplied by the operator.
        操作者通过 ``main.py`` 或 ``run.sh`` 提供的命令行参数。

    Outputs / 输出:
        Parsed options with the same fields expected by core helpers.
        返回 ``ArgumentParser``；解析结果字段可直接供核心模块使用。
    """

    parser = argparse.ArgumentParser(description="Run SO-101 on a canonical or seeded Easy/Median scene.")
    parser.add_argument("--case", choices=sorted(CASES), default="single_cube")
    parser.add_argument("--xml", type=Path, help="Direct MJCF scene path. Overrides --case.")
    parser.add_argument("--model-dir", type=Path, default=SCENES_DIR / "model")
    parser.add_argument(
        "--randomize-scene",
        action="store_true",
        help=(
            "Generate a reproducible geometry variation for the selected case. "
            "This affects environment generation only and is not a policy observation."
        ),
    )
    parser.add_argument(
        "--scene-seed",
        type=int,
        help="Environment seed used with --randomize-scene; defaults to --seed.",
    )
    parser.add_argument(
        "--generated-scene-dir",
        type=Path,
        default=ROOT_07 / "results" / "generated_scenes",
        help="Output directory for randomized MJCF and offline scene metadata.",
    )
    parser.add_argument("--thinkgrasp-root", type=Path, default=Path(os.environ.get("THINKGRASP_ROOT", bridge.DEFAULT_THINKGRASP_ROOT)))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--perception", choices=("rgbd", "privileged"), default=cfg.PERCEPTION_MODE)
    parser.add_argument("--observation-mode", choices=("active", "single"), default=cfg.OBSERVATION_MODE)
    parser.add_argument("--min-target-points", type=int, default=cfg.MIN_TARGET_POINTS)
    parser.add_argument("--points-per-geom", type=int, default=2000)
    parser.add_argument("--search-candidates", type=int, default=cfg.SEARCH_CANDIDATES)
    parser.add_argument(
        "--allow-risky-clear-fallback",
        action="store_true",
        default=cfg.ALLOW_RISKY_CLEAR_FALLBACK,
        help=(
            "After normal safe local-clear planning is exhausted, allow one "
            "explicitly audited fallback that relaxes task-object clearance. "
            "IK, robot/platform feasibility, no-tip and on-platform checks remain."
        ),
    )
    parser.add_argument(
        "--disable-target-completion",
        action="store_false",
        dest="target_completion",
        default=cfg.TARGET_SYMMETRIC_COMPLETION_ENABLED,
        help=(
            "Disable symmetric target-cloud completion for planning. "
            "When enabled, GraspNet still receives visible points, but avoidance and pushing use completed points."
        ),
    )
    parser.add_argument(
        "--active-view-planning",
        action="store_true",
        dest="active_view_planning",
        default=cfg.ACTIVE_VIEW_PLANNING_ENABLED,
        help="Enable observation-limited next-best-view scans before grasping or clearing.",
    )
    parser.add_argument(
        "--disable-active-view-planning",
        action="store_false",
        dest="active_view_planning",
        help="Disable dynamic next-best-view scans and use only the bootstrap observation poses.",
    )
    parser.add_argument("--max-active-views", type=int, default=cfg.ACTIVE_VIEW_MAX_VIEWS)
    parser.add_argument(
        "--workspace-scan-policy",
        choices=("dynamic_only",),
        default=cfg.WORKSPACE_SCAN_POLICY,
        help=(
            "Use online-only workspace NBV. HOME remains a startup and transit pose; "
            "fixed environment scan poses are not part of the production flow."
        ),
    )
    parser.add_argument(
        "--nbv-backend",
        choices=("safe_roadmap",),
        default=cfg.NBV_BACKEND,
        help=(
            "Use the production safe_roadmap incremental verified-free "
            "wrist-camera exploration policy."
        ),
    )
    parser.add_argument(
        "--nbv-route-planner",
        choices=("safe_roadmap", "curobo"),
        default="safe_roadmap",
        help=(
            "Choose how an NBV endpoint receives a free-space joint route. "
            "curobo keeps the existing view policy and final RGB-D safety audit."
        ),
    )
    parser.add_argument("--min-view-gain", type=float, default=cfg.ACTIVE_VIEW_MIN_GAIN)
    parser.add_argument("--max-unknown-surface-ratio", type=float, default=cfg.ACTIVE_VIEW_MAX_UNKNOWN_SURFACE_RATIO)
    parser.add_argument(
        "--active-view-debug-dir",
        type=Path,
        help="Optional directory for next-best-view uncertainty and candidate JSON records.",
    )
    parser.add_argument(
        "--selection-mode",
        choices=("physical", "geometric", "ik"),
        default="geometric",
        help=(
            "Candidate selection policy. geometric uses only scanned point clouds/AABBs; "
            "physical uses MuJoCo clone probes and is an oracle upper bound."
        ),
    )
    parser.add_argument("--rank-candidates", action="store_true", default=cfg.RANK_CANDIDATES_BY_STABILITY)
    parser.add_argument("--no-rank-candidates", action="store_false", dest="rank_candidates")
    parser.add_argument("--observe-steps", type=int, default=cfg.OBSERVE_STEPS)
    parser.add_argument("--hold-seconds", type=float, default=cfg.HOLD_SECONDS)
    parser.add_argument("--enhanced-gui", action="store_true", default=True)
    parser.add_argument("--basic-gui", action="store_false", dest="enhanced_gui")
    parser.add_argument("--show-collision", action="store_true")
    parser.add_argument("--latch-grasp", action="store_true")
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument(
        "--record-path",
        type=Path,
        help="Optional .gif or .mp4 path. In --no-gui mode this records the offscreen run instead of opening a viewer.",
    )
    parser.add_argument(
        "--result-json",
        type=Path,
        help=(
            "Optional offline audit JSON containing per-attempt contacts and clutter motion. "
            "MuJoCo position truth is written only after execution and is never used for planning."
        ),
    )
    parser.add_argument(
        "--stop-after-target-exposed",
        action="store_true",
        help=(
            "Exposure-only audit: stop before loading GraspNet when the target has "
            "enough observed points, the estimated observed surface ratio passes "
            "--min-exposure-surface-ratio, and its workspace contains no blocker."
        ),
    )
    parser.add_argument(
        "--stop-after-workspace-survey",
        action="store_true",
        help=(
            "Workspace-NBV audit: write the normal result JSON immediately after "
            "the initial workspace survey, before target-shadow search or any "
            "physical action."
        ),
    )
    parser.add_argument(
        "--min-exposure-surface-ratio",
        type=float,
        default=0.70,
        help="Minimum observation-derived target surface ratio for exposure-only success.",
    )
    parser.add_argument("--record-every", type=int, default=24, help="Capture one video frame every N simulation sync steps.")
    parser.add_argument(
        "--record-sim-time",
        action="store_true",
        help=(
            "Encode recorded media from MuJoCo timestep x --record-every and "
            "omit decision-only hold frames, so video time follows simulation time."
        ),
    )
    # Keep the public default within MuJoCo's standard 640x480 offscreen buffer.
    # 公共默认值必须不超过标准场景的 640x480 离屏 framebuffer。
    parser.add_argument("--record-width", type=int, default=640, help="Offscreen recording width.")
    parser.add_argument("--record-height", type=int, default=480, help="Offscreen recording height.")
    parser.add_argument(
        "--point-cloud-overlay",
        action="store_true",
        help=(
            "Show the accumulated observed target, blocker, and platform point "
            "clouds as a lightweight XY/XZ panel in recorded media."
        ),
    )
    parser.add_argument(
        "--max-easy-pushes",
        type=int,
        default=5,
        help="Compatibility alias for the maximum number of scene-clearing actions.",
    )
    parser.add_argument(
        "--max-scene-actions",
        type=int,
        default=5,
        help="Maximum total local pushes plus blocker relocations before stopping.",
    )
    parser.add_argument(
        "--force-search-clear-blocker",
        help=(
            "Diagnostic override: try this currently observed likely occluder first "
            "during hidden-target search clear. All normal planning and safety gates "
            "remain active; an unseen name is ignored."
        ),
    )
    parser.add_argument("--max-grasp-attempts", type=int, default=3, help="Maximum distinct real grasp candidates per episode.")
    parser.add_argument("--max-postclose-failures", type=int, default=2, help="Maximum failed attempts that reached gripper close.")
    parser.add_argument(
        "--disable-easy-clear",
        action="store_true",
        help="Disable local clutter clearing after all grasp candidates are blocked.",
    )
    parser.add_argument(
        "--blocker-axis-weight",
        type=float,
        default=0.08,
        help="Soft ranking penalty for closing the gripper along the target-to-blocker direction.",
    )
    parser.add_argument(
        "--blocker-axis-hard-threshold",
        type=float,
        default=0.92,
        help=(
            "Audit threshold for jaw axes almost parallel to a nearby blocker direction. "
            "Alignment affects ranking but is not an independent collision veto."
        ),
    )
    parser.add_argument(
        "--max-geometric-pre-err",
        type=float,
        default=cfg.GEOMETRIC_PREGRASP_MAX_ERR,
        help=(
            "Reject geometric candidates whose pregrasp IK position error is larger than this. "
            "This uses only robot kinematics, not simulator object truth."
        ),
    )
    parser.add_argument(
        "--max-geometric-grasp-err",
        type=float,
        default=cfg.GEOMETRIC_GRASP_MAX_ERR,
        help=(
            "Reject geometric candidates whose grasp IK position error is larger than this. "
            "This uses only robot kinematics, not simulator object truth."
        ),
    )
    parser.add_argument(
        "--disable-geometric-axis-fallback",
        action="store_false",
        dest="geometric_axis_fallback",
        default=True,
        help=(
            "Disable observed-cloud x/y side-grasp fallback candidates. "
            "The fallback uses only target point clouds and robot IK, not object truth."
        ),
    )
    parser.add_argument(
        "--no-opposite-jaw-probe",
        action="store_false",
        dest="opposite_jaw_probe",
        default=True,
        help="Disable retrying the opposite jaw direction for blocker-aware candidates.",
    )
    parser.add_argument(
        "--side-grasp-gap-candidates",
        default="0.006,0.004,0.002",
        help=(
            "Comma-separated extra GRASP_GAP values for easy-task side-grasp probes. "
            "The primary --grasp-gap is always tried first."
        ),
    )
    parser.add_argument(
        "--side-grasp-z-bias-candidates",
        default="-0.006,0.000",
        help=(
            "Comma-separated extra GRASP_Z_BIAS values for easy-task side-grasp probes. "
            "The primary --grasp-z-bias is always tried first."
        ),
    )
    parser.add_argument(
        "--allow-non-target-contact",
        action="store_true",
        help="Allow gripper contact with clutter during close/lift. Disabled by default for benchmark scoring.",
    )
    parser.add_argument(
        "--non-target-contact-tolerance",
        type=float,
        default=0.0015,
        help=(
            "Allow shallow robot-vs-clutter contact up to this penetration depth in meters. "
            "Target pre-close contact remains forbidden; clutter motion limits still apply."
        ),
    )
    parser.add_argument(
        "--max-non-target-lift",
        type=float,
        default=0.015,
        help="Reject a grasp if any clutter body rises more than this many meters.",
    )
    parser.add_argument(
        "--max-non-target-displacement",
        type=float,
        default=0.025,
        help="Reject a grasp if any clutter body moves farther than this many meters.",
    )
    parser.add_argument(
        "--max-observed-target-shift",
        type=float,
        default=0.012,
        help=(
            "Observed target-cloud center shift that is considered suspicious "
            "after local clear. A larger shift is allowed when the old and new "
            "target AABBs still overlap, because clearing an occluder can reveal "
            "new target surfaces."
        ),
    )
    parser.add_argument(
        "--min-observed-target-overlap",
        type=float,
        default=0.20,
        help=(
            "Minimum XY AABB overlap ratio between target scans before and after "
            "local clear when center shift exceeds --max-observed-target-shift."
        ),
    )
    parser.add_argument("--gfc", type=float, default=eval_shapes.GFC)
    parser.add_argument("--grip-open", type=float, default=eval_shapes.GRIP_OPEN)
    parser.add_argument("--close-steps", type=int, default=eval_shapes.CLOSE_STEPS)
    parser.add_argument("--grasp-gap", type=float, default=eval_shapes.GRASP_GAP)
    parser.add_argument("--grasp-z-bias", type=float, default=eval_shapes.GRASP_Z_BIAS)
    parser.add_argument("--move-step", type=float, default=eval_shapes.MOVE_STEP)
    parser.add_argument("--lift-step", type=float, default=eval_shapes.LIFT_STEP)
    return parser


def parse_gap_candidates(args: argparse.Namespace) -> list[float]:
    """Return side-grasp gap candidates, preserving the operator default first.

    中文：解析侧向夹取间隙候选，并始终把操作者指定的默认间隙放在首位。

    Inputs / 输入:
        args.grasp_gap: the normal runtime gap used by core grasp execution.
        args.side_grasp_gap_candidates: comma-separated fallback gaps.
        即默认夹取间隙和逗号分隔的回退间隙字符串。

    Outputs / 输出:
        Unique positive gap values, in the order they should be probed.
        按尝试顺序排列的、去重后的正间隙值。
    """

    gaps = [float(args.grasp_gap)]
    for raw in str(args.side_grasp_gap_candidates).split(","):
        raw = raw.strip()
        if not raw:
            continue
        try:
            value = float(raw)
        except ValueError:
            continue
        gaps.append(value)
    unique: list[float] = []
    for value in gaps:
        if value <= 0.0:
            continue
        if not any(abs(value - existing) < 1e-9 for existing in unique):
            unique.append(value)
    return unique or [float(args.grasp_gap)]


def parse_z_bias_candidates(args: argparse.Namespace) -> list[float]:
    """Return side-grasp height bias candidates, preserving the runtime default first.

    中文：解析侧向夹取高度偏置候选，并保留运行时默认值为首选。

    Inputs / 输入:
        args.grasp_z_bias: normal core grasp z bias.
        args.side_grasp_z_bias_candidates: comma-separated fallback z biases.
        即默认高度偏置和逗号分隔的回退高度字符串。

    Outputs / 输出:
        Unique z bias values, ordered for probing.
        按尝试顺序排列的去重高度偏置。
    """

    biases = [float(args.grasp_z_bias)]
    for raw in str(args.side_grasp_z_bias_candidates).split(","):
        raw = raw.strip()
        if not raw:
            continue
        try:
            biases.append(float(raw))
        except ValueError:
            continue
    unique: list[float] = []
    for value in biases:
        if not any(abs(value - existing) < 1e-9 for existing in unique):
            unique.append(value)
    return unique or [float(args.grasp_z_bias)]


def parse_grasp_probe_params(args: argparse.Namespace) -> list[tuple[float, float]]:
    """Return compact (gap, z_bias) fallback pairs for easy-task side grasps.

    中文：组合紧凑的 ``(夹取间隙, 高度偏置)`` 回退参数，避免无意义的完整
    笛卡尔积搜索。

    Inputs / 输入:
        Runtime and side-grasp CLI parameters.
        运行时默认值及侧向夹取候选参数。

    Outputs / 输出:
        Ordered unique parameter pairs. The default pair is always first, then
        lower side-grasp heights are tried before narrowing the approach gap.
        有序且去重的参数对：先默认组合，再降低高度，最后缩小接近间隙。
    """

    gaps = parse_gap_candidates(args)
    z_biases = parse_z_bias_candidates(args)
    pairs: list[tuple[float, float]] = [(gaps[0], z_biases[0])]
    for z_bias in z_biases[1:]:
        pairs.append((gaps[0], z_bias))
    for z_bias in z_biases[1:] or z_biases[:1]:
        for gap in gaps[1:]:
            pairs.append((gap, z_bias))
    unique: list[tuple[float, float]] = []
    for gap, z_bias in pairs:
        if not any(abs(gap - old_gap) < 1e-9 and abs(z_bias - old_z) < 1e-9 for old_gap, old_z in unique):
            unique.append((gap, z_bias))
    return unique


class TemporaryGraspParams:
    """Temporarily override core grasp approach parameters.

    中文：在一次候选尝试期间临时覆盖核心夹取参数，并在退出上下文时恢复，
    防止某次回退参数泄漏到后续候选。

    Inputs / 输入:
        gap: candidate side-grasp clearance to use for one simulated attempt.
        z_bias: candidate side-grasp height bias to use for one attempt.
        单次尝试使用的夹取间隙与高度偏置。

    Outputs / 输出:
        Restores eval_shapes.GRASP_GAP and GRASP_Z_BIAS when the context exits.
        上下文结束后恢复原始全局夹取参数。
    """

    def __init__(self, gap: float, z_bias: float):
        """Store requested values and snapshot the previous values.

        中文：保存本次请求值，同时记录进入上下文前的原始参数以便恢复。
        """

        self.gap = float(gap)
        self.z_bias = float(z_bias)
        self.old_gap = float(eval_shapes.GRASP_GAP)
        self.old_z_bias = float(eval_shapes.GRASP_Z_BIAS)

    def __enter__(self):
        """Apply temporary values and return this context manager.

        中文：应用临时夹取参数，并返回当前上下文管理器。
        """

        eval_shapes.GRASP_GAP = self.gap
        eval_shapes.GRASP_Z_BIAS = self.z_bias
        return self

    def __exit__(self, exc_type, exc, tb):
        """Restore previous values even when the attempt raises an exception.

        中文：无论候选尝试是否抛出异常，都恢复进入前的参数；返回 ``False``
        让原异常继续向上传递。
        """

        eval_shapes.GRASP_GAP = self.old_gap
        eval_shapes.GRASP_Z_BIAS = self.old_z_bias
        return False
