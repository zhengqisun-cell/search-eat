"""Production wrist-camera next-best-view policy.

This module deliberately contains no MuJoCo motion commands. It combines three
observation objectives behind one small interface:

1. workspace/frontier exploration for globally unknown platform regions;
2. target discovery and surface-completion views;
3. observation of a provisional grasp-approach corridor before physical work.

The live interface exposes one implementation, ``safe_roadmap``. Historical
backends were moved to ``recycle/`` when this policy replaced them.

该模块不执行 MuJoCo 运动，只把三类观测目标封装在同一个小接口后：
全局未知工作区、目标发现/表面补全，以及物理动作前的临时抓取接近走廊。
运行接口只暴露 ``safe_roadmap``；被替换的历史后端已移入
``recycle/``，不再参与主流程。

Inputs / 输入:
    Fused RGB-D scan evidence and scalar policy thresholds. Object body poses,
    case names, and simulator truth are not accepted.

Outputs / 输出:
    A phase decision plus JSON-safe provisional path-safety evidence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Iterable

import numpy as np

import clutter_perception


class NBVPhase(str, Enum):
    """Named observation objectives shared by both backends.

    输入：无。输出：稳定、可记录的扫描阶段名称。
    """

    WORKSPACE = "workspace_exploration"
    TARGET_DISCOVERY = "target_discovery"
    TARGET_COMPLETION = "target_completion"
    PATH_SAFETY = "path_safety_observation"
    STOP = "stop_scanning"


@dataclass(frozen=True)
class PathCorridorEvidence:
    """Observation evidence for one possible horizontal target approach.

    Inputs / 输入:
        Direction name/vector and grid cells intersected by the provisional
        gripper approach envelope.
    Output / 输出:
        Immutable evidence used only for view selection and audit.
    """

    name: str
    direction_xy: tuple[float, float]
    candidate_cells: frozenset[int]
    fine_cells: frozenset[int]
    unknown_cells: frozenset[int]
    obstacle_cells: frozenset[int]
    unknown_ratio: float

    def to_json(self) -> dict[str, object]:
        """Return a JSON-safe audit record without changing planner state.

        输入：当前走廊证据。输出：可直接写入结果 JSON 的字典。
        """

        return {
            "name": self.name,
            "direction_xy": list(self.direction_xy),
            "candidate_cells": sorted(self.candidate_cells),
            "fine_cells": sorted(self.fine_cells),
            "unknown_cells": sorted(self.unknown_cells),
            "obstacle_cells": sorted(self.obstacle_cells),
            "unknown_ratio": float(self.unknown_ratio),
        }


@dataclass(frozen=True)
class PathSafetyEvidence:
    """Best observation-derived provisional grasp corridor.

    ``ready`` means the selected corridor is sufficiently explained by RGB-D;
    it does not claim that a final GraspNet or full-arm path is collision-free.

    ``ready`` 只表示 RGB-D 已经把候选接近走廊解释清楚，不等于最终
    GraspNet 抓取或整机械臂路径已通过碰撞检查。
    """

    enabled: bool
    ready: bool
    reason: str
    selected: PathCorridorEvidence | None
    corridors: tuple[PathCorridorEvidence, ...]

    @property
    def candidate_cells(self) -> frozenset[int]:
        """Return coarse cells that an informative camera candidate should see.

        输入：当前证据。输出：最优走廊对应的相机评分网格。
        """

        return frozenset() if self.selected is None else self.selected.candidate_cells

    def to_json(self) -> dict[str, object]:
        """Return a JSON-safe path-safety record.

        输入：当前证据。输出：包含最优走廊和所有候选的字典。
        """

        return {
            "enabled": bool(self.enabled),
            "ready": bool(self.ready),
            "reason": self.reason,
            "selected": None if self.selected is None else self.selected.to_json(),
            "corridors": [item.to_json() for item in self.corridors],
        }


@dataclass(frozen=True)
class NBVEvidence:
    """Small, simulator-truth-free input contract for one phase decision.

    Inputs / 输入:
        Coverage, target readiness, target uncertainty, blocker evidence, prior
        scan outcome, and optional provisional path evidence.
    Output / 输出:
        Immutable request consumed by an NBV backend.
    """

    coverage_met: bool
    target_ready: bool
    target_point_count: int
    unknown_surface_ratio: float
    has_grasp_blockers: bool
    uncertain_blockers: tuple[str, ...]
    active_view_index: int
    last_active_view_low_gain: bool
    max_unknown_surface_ratio: float
    path_safety: PathSafetyEvidence


@dataclass(frozen=True)
class NBVDecision:
    """Backend answer describing whether and why another view is required.

    输入：后端阶段判断。输出：扫描布尔值、阶段、原因和优先网格。
    """

    continue_scanning: bool
    phase: NBVPhase
    reason: str
    priority_cells: frozenset[int] = frozenset()

    def to_json(self) -> dict[str, object]:
        """Return the decision in JSON-safe form.

        输入：当前决策。输出：日志字典。
        """

        item = asdict(self)
        item["phase"] = self.phase.value
        item["priority_cells"] = sorted(self.priority_cells)
        return item


class SafeRoadmapNBVBackend:
    """Production policy paired with incremental verified-free exploration.

    The route seam may turn a
    far candidate blocked by unknown space or observed occupancy into a short,
    fully rechecked observation prefix. Each successful prefix becomes the
    current safe configuration for the next closed-loop decision.

    策略先解释工作区，再处理目标发现/补全和临时接近走廊。
    路线层可把被未知空间或已观测障碍挡住的远候选截成经过完整
    复检的安全观测前缀；成功短步会成为下一轮闭环规划的安全起点。
    """

    name = "safe_roadmap"

    def decide(self, evidence: NBVEvidence) -> NBVDecision:
        """Select workspace, target, or path observation in that order.

        Inputs / 输入:
            Observation-only ``NBVEvidence``.
        Output / 输出:
            One immutable phase decision. This method performs no motion.
            一个不可变阶段决策；本函数不执行机器人运动。
        """

        if not evidence.coverage_met:
            return NBVDecision(True, NBVPhase.WORKSPACE, "workspace_survey_incomplete")
        if not evidence.target_ready:
            return NBVDecision(True, NBVPhase.TARGET_DISCOVERY, "target_evidence_not_ready")
        if evidence.unknown_surface_ratio > evidence.max_unknown_surface_ratio:
            return NBVDecision(True, NBVPhase.TARGET_COMPLETION, "target_surface_uncertain")
        if evidence.has_grasp_blockers and (
            evidence.active_view_index == 0 or evidence.last_active_view_low_gain
        ):
            return NBVDecision(True, NBVPhase.TARGET_COMPLETION, "blocker_boundary_view")
        if evidence.uncertain_blockers:
            return NBVDecision(True, NBVPhase.TARGET_COMPLETION, "blocker_occupancy_uncertain")
        if evidence.path_safety.enabled and not evidence.path_safety.ready:
            return NBVDecision(
                True,
                NBVPhase.PATH_SAFETY,
                evidence.path_safety.reason,
                evidence.path_safety.candidate_cells,
            )
        return NBVDecision(False, NBVPhase.STOP, "safe_roadmap_observation_complete")


@dataclass(frozen=True)
class WorkspaceSurveyGate:
    """Explain why scanning may stop or transfer control to shadow clearing.

    ``full_coverage_met`` means the preferred observable-free-space coverage
    target was reached, the platform boundary is understood, and no remaining
    unknown region can contain the target unless it has already been assigned
    to a blocker shadow. ``semantic_target_ready`` records the
    lower-coverage handoff where the observed platform boundary is closed and
    RGB-D already provides sufficient target evidence. ``semantic_shadow_ready``
    is deliberately narrower: safe camera access is exhausted and RGB-D
    evidence attributes unresolved target-sized space to a named blocker
    shadow. Both semantic paths permit the workflow to continue; later target
    and workspace checks still decide whether clearing or grasping is allowed.

    ``full_coverage_met`` 表示已看见足够比例的可扫描自由台面、
    已理解平台边界，且剩余未知区不再能容纳目标（除非已归属于
    后续要处理的障碍阴影）。``semantic_target_ready``
    表示平台边界已由观测闭合，且 RGB-D 已提供足够目标证据，因此即使
    覆盖率略低于理想值也可交接。``semantic_shadow_ready`` 则表示安全
    相机路线已耗尽，且未解释空间已归因到具名障碍阴影。两者只
    允许工作流继续，后续的目标和工作区检查仍决定能否清障或抓取。
    """

    ready_for_physical_action: bool
    full_coverage_met: bool
    semantic_target_ready: bool
    semantic_shadow_ready: bool
    reason: str

    def to_json(self) -> dict[str, object]:
        """Return a stable JSON audit record. / 返回稳定的 JSON 审计记录。"""

        return asdict(self)


def evaluate_workspace_survey(
    *,
    coverage_ratio: float,
    successful_views: int,
    coverage_goal: float,
    minimum_views: int,
    semantic_coverage_floor: float,
    semantic_minimum_views: int,
    unresolved_target_regions: int,
    unattributed_target_regions: int,
    likely_occluders: Iterable[tuple[str, int]],
    blocked_open_frontier: bool,
    safe_candidates_exhausted: bool,
    platform_boundary_complete: bool = True,
    platform_boundary_inferred: bool = False,
    platform_boundary_inference_confidence: float = 0.0,
    platform_boundary_inference_min_confidence: float = 0.78,
    target_evidence_sufficient: bool = False,
    blocker_geometry_ready: bool = True,
) -> WorkspaceSurveyGate:
    """Evaluate the sole gate between online scanning and physical clearing.

    Inputs / 输入:
        RGB-D-derived observable-free-space coverage, successful view count, unresolved and
        unattributed target-sized region counts, blocker-shadow attribution,
        target-evidence readiness, safe-candidate exhaustion, and whether the
        OBBs of shadow-relevant blockers have converged.
        ``blocked_open_frontier`` remains audit evidence but is no longer
        required when no unattributed region remains.
    Output / 输出:
        A decision that distinguishes preferred coverage, target-evidence
        handoff, and blocker-shadow understanding. No simulator object pose or
        case name is accepted. / 区分“理想覆盖完成”、
        “目标证据足够”和“已理解阴影、可以清障”的决策。
    """

    inferred_boundary_accepted = bool(
        platform_boundary_inferred
        and float(platform_boundary_inference_confidence) + 1e-9
        >= float(platform_boundary_inference_min_confidence)
    )
    platform_boundary_understood = bool(
        platform_boundary_complete or inferred_boundary_accepted
    )
    preferred_coverage_met = bool(
        float(coverage_ratio) + 1e-9 >= float(coverage_goal)
        and platform_boundary_understood
    )
    target_hypotheses_resolved = bool(
        int(unresolved_target_regions) == 0
        and int(unattributed_target_regions) == 0
    )
    full_coverage_met = bool(
        preferred_coverage_met
        and target_hypotheses_resolved
        and bool(blocker_geometry_ready)
    )
    attributed_shadow = any(
        str(name).strip() and int(hypothesis_cells) > 0
        for name, hypothesis_cells in likely_occluders
    )
    semantic_base_ready = bool(
        float(coverage_ratio) + 1e-9 >= float(semantic_coverage_floor)
        and int(successful_views) >= int(semantic_minimum_views)
        and int(unattributed_target_regions) == 0
        and platform_boundary_understood
    )
    semantic_target_ready = bool(
        semantic_base_ready and bool(target_evidence_sufficient)
    )
    semantic_shadow_ready = bool(
        semantic_base_ready
        and int(unresolved_target_regions) > 0
        and attributed_shadow
        and bool(safe_candidates_exhausted)
        and bool(blocker_geometry_ready)
    )
    if full_coverage_met:
        reason = "free_space_coverage_resolved"
    elif semantic_target_ready:
        reason = "platform_boundary_target_understood"
    elif semantic_shadow_ready:
        reason = "blocker_shadow_understood"
    elif attributed_shadow and not bool(blocker_geometry_ready):
        reason = "blocker_geometry_unresolved"
    elif not platform_boundary_understood:
        reason = "platform_boundary_unresolved"
    else:
        reason = "dynamic_coverage_unreachable"
    return WorkspaceSurveyGate(
        ready_for_physical_action=bool(
            full_coverage_met or semantic_target_ready or semantic_shadow_ready
        ),
        full_coverage_met=full_coverage_met,
        semantic_target_ready=semantic_target_ready,
        semantic_shadow_ready=semantic_shadow_ready,
        reason=reason,
    )


def make_nbv_backend(name: str = "safe_roadmap") -> SafeRoadmapNBVBackend:
    """Return the sole production NBV implementation.

    Inputs / 输入:
        Must be ``safe_roadmap``. Historical names fail before scene motion.
    Output / 输出:
        A stateless backend instance. Unknown names fail before scene motion.
    """

    normalized = str(name).strip().lower()
    if normalized == "safe_roadmap":
        return SafeRoadmapNBVBackend()
    raise ValueError(f"unknown NBV backend: {name!r}")


def _corridor_cells(
    centers: np.ndarray,
    target_center_xy: np.ndarray,
    direction_xy: np.ndarray,
    inner_distance: float,
    outer_distance: float,
    half_width: float,
) -> frozenset[int]:
    """Rasterize one horizontal approach envelope onto arbitrary XY centers.

    Inputs / 输入:
        Grid centers, target center, unit approach direction, start/end radial
        distances, and half of the gripper-envelope width.
    Output / 输出:
        Cell ids inside the rectangular corridor. No state is modified.
    """

    points = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    center = np.asarray(target_center_xy, dtype=np.float64).reshape(2)
    direction = np.asarray(direction_xy, dtype=np.float64).reshape(2)
    direction /= max(float(np.linalg.norm(direction)), 1e-9)
    lateral_axis = np.array([-direction[1], direction[0]], dtype=np.float64)
    relative = points - center
    axial = relative @ direction
    lateral = np.abs(relative @ lateral_axis)
    mask = (
        (axial >= float(inner_distance))
        & (axial <= float(outer_distance))
        & (lateral <= float(half_width))
    )
    return frozenset(int(index) for index in np.flatnonzero(mask))


def build_provisional_path_safety(
    scan: dict[str, object],
    *,
    corridor_length: float,
    corridor_half_width: float,
    max_unknown_ratio: float,
) -> PathSafetyEvidence:
    """Estimate which side approach is best observed before grasp planning.

    Inputs / 输入:
        Fused RGB-D scan plus robot-derived corridor dimensions. The target
        center and size come from visible/planning target points; explained
        plane and obstacle cells come from RGB-D fusion.

    Outputs / 输出:
        Four axis-direction corridor audits and the corridor with the fewest
        observed obstacles, then the least unknown area. This is an observation
        objective, not a final grasp/path feasibility claim.

    算法先以已观测障碍网格数、再以未知比例排序四个水平接近走廊。
    它只用来决定“相机还应该看哪里”，不替代后续 IK 和整机械臂检查。
    """

    target_points = np.asarray(
        scan.get("planning_target_points", scan.get("target_points", np.empty((0, 3)))),
        dtype=np.float64,
    ).reshape(-1, 3)
    if len(target_points) < 3:
        return PathSafetyEvidence(False, False, "target_geometry_unavailable", None, ())

    lower = np.percentile(target_points, 5.0, axis=0)
    upper = np.percentile(target_points, 95.0, axis=0)
    center = 0.5 * (lower + upper)
    coarse_centers, _ = clutter_perception.workspace_grid()
    fine_centers, _ = clutter_perception.workplane_grid()
    accounted = {
        int(cell)
        for cell in scan.get(
            "accounted_workspace_cells",
            set(scan.get("observed_plane_cells", set()))
            | set(scan.get("confident_obstacle_footprint_cells", set())),
        )
    }
    obstacle_cells = {
        int(cell) for cell in scan.get("confident_obstacle_footprint_cells", set())
    }
    specs = (
        ("x_positive", np.array([1.0, 0.0], dtype=np.float64), 0),
        ("x_negative", np.array([-1.0, 0.0], dtype=np.float64), 0),
        ("y_positive", np.array([0.0, 1.0], dtype=np.float64), 1),
        ("y_negative", np.array([0.0, -1.0], dtype=np.float64), 1),
    )
    corridors: list[PathCorridorEvidence] = []
    for name, direction, axis in specs:
        inner = 0.5 * float(upper[axis] - lower[axis]) + 0.003
        outer = inner + max(float(corridor_length), 0.001)
        coarse = _corridor_cells(
            coarse_centers,
            center[:2],
            direction,
            inner,
            outer,
            corridor_half_width,
        )
        fine = _corridor_cells(
            fine_centers,
            center[:2],
            direction,
            inner,
            outer,
            corridor_half_width,
        )
        unknown = frozenset(set(fine) - accounted)
        occupied = frozenset(set(fine) & obstacle_cells)
        corridors.append(
            PathCorridorEvidence(
                name=name,
                direction_xy=(float(direction[0]), float(direction[1])),
                candidate_cells=coarse,
                fine_cells=fine,
                unknown_cells=unknown,
                obstacle_cells=occupied,
                unknown_ratio=float(len(unknown) / max(len(fine), 1)),
            )
        )
    selected = min(
        corridors,
        key=lambda item: (
            len(item.obstacle_cells),
            item.unknown_ratio,
            -len(item.fine_cells - item.unknown_cells - item.obstacle_cells),
            item.name,
        ),
    )
    ready = bool(selected.unknown_ratio <= float(max_unknown_ratio))
    return PathSafetyEvidence(
        True,
        ready,
        "path_corridor_explained" if ready else "path_corridor_contains_unknown_space",
        selected,
        tuple(corridors),
    )
