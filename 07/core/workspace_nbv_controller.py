"""Execute the closed-loop workspace next-best-view survey.

This module owns the orchestration that turns the geometric planner in
``workspace_nbv`` into a complete survey: plan a view, execute its verified
route, capture RGB-D, measure real gain, backtrack exhausted branches, and
decide whether the clearing stage may start.  It deliberately does not know
about the viewer, command-line parser, recording, pushing, or grasping.

本模块负责把 ``workspace_nbv`` 的几何规划器组织成完整闭环：规划视角、
执行已验证路线、采集 RGB-D、计算真实收益、回退耗尽分支，并判断能否转入
清障阶段。它不依赖 GUI、命令行解析、录制、推动或抓取实现。

Public input / 公开输入:
    ``WorkspaceNBVRuntime`` supplies the live robot/model state, accumulated
    RGB-D views, and four small workflow callbacks.
    ``WorkspaceNBVRequest`` supplies episode-local policy values.

Public output / 公开输出:
    ``run_workspace_survey()`` returns the existing JSON-safe environment
    survey dictionary consumed by ``workflow.py``.

Information boundary / 信息边界:
    Candidate generation and ranking consume fused RGB-D evidence and robot
    kinematics.  Simulator object poses are not accepted.  MuJoCo state is used
    only for robot kinematics and guarded route checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import time
from typing import Any, Callable, Mapping, MutableSequence, Sequence

import numpy as np

import active_view_planning
import clutter_perception
import config as cfg
import nbv_policy
import observed_path_safety
import workspace_nbv


__all__ = [
    "WorkspaceNBVRequest",
    "WorkspaceNBVRuntime",
    "build_route_planner",
    "close_route_planner",
    "route_planner_summary",
    "run_workspace_survey",
]


MoveSegment = Callable[[np.ndarray, str, bool], Any]
CaptureCandidate = Callable[[workspace_nbv.WorkspaceViewCandidate, int, int], None]
MarkViewFailed = Callable[[str, np.ndarray | None], None]
StageLogger = Callable[[str, Mapping[str, object]], None]


def build_route_planner(name: str):
    """Create one optional route backend without exposing it to workflow.

    Input / 输入:
        Stable CLI backend name: ``safe_roadmap`` or ``curobo``.
    Output / 输出:
        ``None`` for the built-in planner, otherwise an episode-owned adapter.
        cuRobo is imported lazily so the default path has no CUDA dependency.
        默认路径返回 ``None``；只有显式选择 cuRobo 时才延迟
        导入并创建单回合适配器。
    """

    backend = str(name)
    if backend == "safe_roadmap":
        return None
    if backend != "curobo":
        raise ValueError(f"unsupported NBV route planner: {backend}")
    module = importlib.import_module("curobo_nbv_route")
    return module.CuroboNBVRoutePlanner()


def route_planner_summary(planner, *, default_name: str) -> dict[str, object]:
    """Return JSON-safe backend telemetry through one generic interface.

    输入可选路线器和默认名称；输出不暴露具体后端类型的
    JSON 统计字典。
    """

    if planner is None:
        return {"name": str(default_name)}
    return dict(planner.to_json())


def close_route_planner(planner) -> None:
    """Release an optional backend; repeated no-backend calls are harmless.

    输入可选路线器；输出无。本函数统一释放单回合资源。
    """

    if planner is not None:
        planner.close()


@dataclass(frozen=True)
class WorkspaceNBVRequest:
    """Episode-local settings for one workspace survey.

    Inputs / 输入:
        scene_epoch: observed-scene revision used to reject stale geometry.
        min_target_points: target evidence threshold used by coverage state.
        scan_policy: workflow handoff policy, currently ``dynamic_only``.
        backend_name: stable backend name written to the audit.
        bootstrap_view_count: number of views captured before dynamic NBV.
        requested_max_views: optional CLI request that may raise, but never
            silently lower, the camera-specific workspace survey default.

        requested_max_views：可选的命令行上调值。它可增加工作区
            扫描次数，但不会悄悄降低相机对应的默认预算。

    Output / 输出:
        Immutable request consumed by ``run_workspace_survey``.
    """

    scene_epoch: int
    min_target_points: int
    scan_policy: str
    backend_name: str
    bootstrap_view_count: int
    requested_max_views: int = 0


@dataclass
class WorkspaceNBVRuntime:
    """Live dependencies required by the survey controller.

    Inputs / 输入:
        mujoco/model/data: robot kinematics and collision-query state.
        view_outputs: mutable accumulated RGB-D view records.
        visited_qposes/failed_qposes/failed_names: shared exploration memory.
        move_segment: execute one measured joint segment.  Its third argument
            requests the workflow's temporary proxy-collision context; the
            default configuration keeps both pad proxies enabled.
        capture_candidate: execute and capture one selected endpoint.
        mark_view_failed: suppress one failed name and optional qpose.
        log_stage: emit the existing structured stage log.
        fusion_cache: optional observation-session cache. When present, repeated
            route checks reuse fusion until ``capture_candidate`` appends a view.
        ``fusion_cache``：可选的观测会话缓存；候选采集新视角前，重复路线
            检查复用同一融合结果。

    Output / 输出:
        Mutable runtime adapter.  The controller updates only through the
        supplied lists and callbacks; it does not own simulation or UI state.
    """

    mujoco: Any
    model: Any
    data: Any
    view_outputs: MutableSequence[dict[str, object]]
    visited_qposes: MutableSequence[np.ndarray]
    failed_qposes: MutableSequence[np.ndarray]
    failed_names: set[str]
    move_segment: MoveSegment
    capture_candidate: CaptureCandidate
    mark_view_failed: MarkViewFailed
    log_stage: StageLogger
    coverage_memory: workspace_nbv.WorkspaceCoverageMemory | None = None
    fusion_cache: clutter_perception.ViewFusionCache | None = None
    route_planner: Any = None


@dataclass
class _SurveyBeliefSnapshot:
    """Own one fused belief and its route caches until another view arrives.

    Input / 输入:
        The append-only view-list revision and the exact fused scan/coverage
        objects derived from it. / 追加式视角列表版本及由它生成的精确扫描与
        覆盖对象。

    Output / 输出:
        One observation-owned belief reference shared by no-capture backtracking
        decisions. Only ``planning_session`` is lazily assigned. /
        在未新增采图的回溯决策间共享的一份观测信念引用；只有
        ``planning_session`` 会被延迟赋值。
    """

    revision: tuple[int, int]
    scan: dict[str, object]
    coverage: workspace_nbv.WorkspaceCoverageState
    planning_session: workspace_nbv.SafeCameraRoutePlanningSession | None = None


@dataclass
class _SurveyState:
    """Mutable bookkeeping kept private to one survey invocation.

    输入：无公开输入。输出：仅供本模块内部循环和审计使用的状态。
    """

    successful_names: list[str]
    decisions: list[dict[str, object]]
    blocked_view_occluders: dict[str, int]
    roadmap: workspace_nbv.WorkspaceRoadmapMemory
    low_gain_count: int = 0
    dynamic_index: int = 0
    stop_reason: str = "view_budget_exhausted"
    belief_snapshot: _SurveyBeliefSnapshot | None = None
    belief_cache_hits: int = 0
    completed_planning_sessions: int = 0
    planning_cache_totals: dict[str, int] = field(default_factory=dict)


_PLANNING_CACHE_COUNTERS = (
    "edge_cache_entries",
    "ik_cache_entries",
    "visibility_cache_entries",
    "edge_cache_hits",
    "ik_cache_hits",
    "visibility_cache_hits",
    "fk_evaluations",
    "pose_cache_hits",
    "index_builds",
    "queries",
    "obb_skips",
    "points_examined",
)


def _planning_cache_summary(
    state: _SurveyState,
    current: _SurveyBeliefSnapshot,
) -> dict[str, int]:
    """Aggregate cache evidence across observation-owned sessions.

    Input / 输入:
        Completed-session counters plus the current belief snapshot. /
        已完成会话计数和当前信念快照。
    Output / 输出:
        JSON-safe additive diagnostics. It never affects planning. /
        可写入 JSON 的累加诊断；绝不参与规划决策。
    """

    totals = dict(state.planning_cache_totals)
    current_session = current.planning_session
    if current_session is not None:
        current_evidence = current_session.to_json()
        for name in _PLANNING_CACHE_COUNTERS:
            totals[name] = totals.get(name, 0) + int(current_evidence.get(name, 0))
    totals["observation_sessions"] = int(
        state.completed_planning_sessions + (current_session is not None)
    )
    return totals


def _archive_planning_cache(
    state: _SurveyState,
    snapshot: _SurveyBeliefSnapshot,
) -> None:
    """Retain diagnostics, not mutable caches, when an observation expires.

    中文：新采图使旧观测失效时，只累加审计数字，不保留旧缓存对象。
    """

    session = snapshot.planning_session
    if session is None:
        return
    evidence = session.to_json()
    for name in _PLANNING_CACHE_COUNTERS:
        state.planning_cache_totals[name] = (
            state.planning_cache_totals.get(name, 0)
            + int(evidence.get(name, 0))
        )
    state.completed_planning_sessions += 1


def _shadow_blocker_geometry_status(
    scan: Mapping[str, object],
    coverage: object,
) -> dict[str, object]:
    """Audit whether every blocker carrying target-shadow value has stable geometry.

    Inputs / 输入:
        The fused RGB-D scan and its workspace coverage state. Only blockers
        already listed by ``likely_occluders`` are checked; simulator object
        truth is never used.
        输入融合 RGB-D 扫描及覆盖状态。仅检查已被阴影模型列入
        ``likely_occluders`` 的障碍，不读取仿真物体真值。

    Output / 输出:
        A compact JSON-safe record. ``ready`` is true when no high-value
        blocker shadow remains or every relevant OBB passes the existing
        convergence, surface-fit, and expansion gates.
        返回精简审计记录。没有高收益阴影障碍，或所有相关 OBB 均通过
        既有收敛、表面拟合和扩张约束时，``ready`` 为真。
    """

    ranked_blockers = [
        (str(raw_name).strip(), int(raw_cells))
        for raw_name, raw_cells in getattr(coverage, "likely_occluders", ())
        if str(raw_name).strip() and int(raw_cells) > 0
    ]
    maximum_cells = max((cells for _, cells in ranked_blockers), default=0)
    minimum_cells = max(
        int(cfg.NBV_SHADOW_GEOMETRY_MIN_HYPOTHESIS_CELLS),
        int(np.ceil(maximum_cells * float(cfg.NBV_SHADOW_GEOMETRY_MIN_RELATIVE_GAIN))),
    )
    high_value_blockers = [
        (name, cells) for name, cells in ranked_blockers if cells >= minimum_cells
    ]
    blocker_records: list[dict[str, object]] = []
    for name, cells in high_value_blockers:
        evidence = active_view_planning.blocker_geometry_evidence(
            dict(scan),
            name,
        )
        convergence_available = bool(
            evidence.get("obb_convergence_available", False)
        )
        failed_gates = {
            token
            for token in str(evidence.get("reason", "unknown")).split(",")
            if token
        }
        refinement_fallback_eligible = bool(
            not bool(evidence.get("sufficient", False))
            and failed_gates == {"obb_not_converged"}
            and int(evidence.get("source_views", 0))
            >= int(cfg.PREPUSH_BLOCKER_MIN_SOURCE_VIEWS)
            and bool(evidence.get("geometry_evidence_available", False))
            and bool(evidence.get("obb_surface_fit", False))
            and bool(evidence.get("obb_expansion_constrained", False))
            and not bool(evidence.get("geometry_anomalous", False))
            and float(evidence.get("raw_robust_extent_ratio", float("inf")))
            <= float(cfg.PREPUSH_BLOCKER_MAX_RAW_ROBUST_EXTENT_RATIO)
        )
        blocker_records.append(
            {
                "blocker": name,
                "hypothesis_cells": cells,
                "available": bool(evidence.get("available", False)),
                "sufficient": bool(evidence.get("sufficient", False)),
                "reason": str(evidence.get("reason", "unknown")),
                "source_views": int(evidence.get("source_views", 0)),
                "angular_span_deg": float(evidence.get("angular_span_deg", 0.0)),
                "obb_convergence_available": convergence_available,
                "obb_converged": (
                    bool(evidence.get("obb_converged", False))
                    if convergence_available
                    else None
                ),
                "obb_surface_fit": bool(evidence.get("obb_surface_fit", False)),
                "obb_expansion_constrained": bool(
                    evidence.get("obb_expansion_constrained", False)
                ),
                "obb_unconstrained_directions": list(
                    evidence.get("obb_unconstrained_directions", ())
                ),
                "obb_center_shift_ratio": evidence.get("obb_center_shift_ratio"),
                "obb_size_change_ratio": evidence.get("obb_size_change_ratio"),
                "obb_yaw_change_deg": evidence.get("obb_yaw_change_deg"),
                "geometry_anomalous": bool(
                    evidence.get("geometry_anomalous", False)
                ),
                "raw_robust_extent_ratio": evidence.get(
                    "raw_robust_extent_ratio"
                ),
                "refinement_fallback_eligible": refinement_fallback_eligible,
            }
        )

    unready = [
        str(item["blocker"])
        for item in blocker_records
        if not bool(item["sufficient"])
    ]
    fallback_ineligible = [
        str(item["blocker"])
        for item in blocker_records
        if not bool(item["sufficient"])
        and not bool(item["refinement_fallback_eligible"])
    ]
    return {
        "ready": not unready,
        # This fallback never bypasses an available refinement view. The survey
        # loop consumes it only after the shared safe-route planner proves that
        # no refinement route is executable. / 该回退不会跳过可执行补扫；只有
        # 共享安全路线规划器确认补扫不可达后，主循环才允许使用。
        "refinement_fallback_ready": bool(blocker_records)
        and not fallback_ineligible,
        "refinement_fallback_blockers": [
            str(item["blocker"])
            for item in blocker_records
            if not bool(item["sufficient"])
            and bool(item["refinement_fallback_eligible"])
        ],
        "reason": (
            "all_shadow_blocker_geometry_converged"
            if blocker_records and not unready
            else "no_shadow_blocker"
            if not blocker_records
            else "shadow_blocker_geometry_unresolved"
        ),
        "blockers": blocker_records,
        "unready_blockers": unready,
        "selection": {
            "minimum_hypothesis_cells": minimum_cells,
            "minimum_relative_gain": float(
                cfg.NBV_SHADOW_GEOMETRY_MIN_RELATIVE_GAIN
            ),
            "maximum_hypothesis_cells": maximum_cells,
        },
    }


def _shadow_geometry_progress(
    before: Mapping[str, object],
    after: Mapping[str, object],
) -> bool:
    """Distinguish new geometric evidence from repeated source-view names.

    Inputs are before/after blocker audits. Output is true for a changed OBB,
    newly supported directions or a completed gate. Without geometric evidence,
    source counts retain their compatibility meaning. No gate is relaxed.
    输入补扫前后审计；盒体变化、新方向获得支撑或门控通过才算几何进展。
    缺少几何证据时保留来源视角数的兼容判定，不放宽任何充分性门限。
    """

    old = {
        str(item.get("blocker", "")): item
        for item in before.get("blockers", [])
        if isinstance(item, Mapping)
    }
    for item in after.get("blockers", []):
        if not isinstance(item, Mapping):
            continue
        previous = old.get(str(item.get("blocker", "")), {})
        if bool(item.get("geometry_anomalous", False)):
            continue
        if bool(item.get("sufficient", False)) and not bool(
            previous.get("sufficient", False)
        ):
            return True
        if bool(item.get("obb_convergence_available", False)):
            if item.get("obb_converged") is False:
                return True
            if any(
                bool(item.get(gate, False)) and not bool(previous.get(gate, False))
                for gate in ("obb_converged", "obb_surface_fit", "obb_expansion_constrained")
            ):
                return True
            if set(item.get("obb_unconstrained_directions", ())) < set(
                previous.get("obb_unconstrained_directions", ())
            ):
                return True
        elif int(item.get("source_views", 0)) > int(previous.get("source_views", 0)):
            return True
    return False


def _plan_shadow_geometry_view(
    runtime: WorkspaceNBVRuntime,
    state: _SurveyState,
    scan: dict[str, object],
    coverage: workspace_nbv.WorkspaceCoverageState,
    shadow_geometry: Mapping[str, object],
    *,
    planning_session: workspace_nbv.SafeCameraRoutePlanningSession | None = None,
) -> workspace_nbv.WorkspaceViewDecision:
    """Plan one safe, informative view of the highest-value unresolved blocker.

    Inputs / 输入:
        Live robot state, fused RGB-D evidence, current coverage, and the
        unresolved shadow-blocker audit. Blockers retain the existing
        ``likely_occluders`` order, so lower-value shadows are considered only
        after every generated view of a higher tier is unavailable.
        输入实时机器人状态、融合 RGB-D、覆盖状态和未收敛障碍审计。障碍
        保持既有 ``likely_occluders`` 排序；高收益层全部不可用后才检查下一层。

    Output / 输出:
        The standard workspace decision type, ranked by the routed endpoint's
        3-D bearing novelty within the highest available shadow tier. A clipped
        route cannot inherit the unreachable goal's novelty. Motion and collision
        checking still use the shared implementation.
        返回标准决策类型；在最高可达阴影层内按实际路线终点的三维观测新颖度
        排序，截短路线不能继承未到达目标的收益，运动和碰撞检查仍复用既有实现。
    """

    started_at = time.perf_counter()
    rejected: list[dict[str, object]] = []
    candidates_tested = 0
    route_audits = 0
    failed_geometry_names = {
        str(name).split("__safe_prefix_", 1)[0]
        for name in runtime.failed_names
    }
    unready = {
        str(name) for name in shadow_geometry.get("unready_blockers", ())
    }
    if planning_session is None:
        session = workspace_nbv.SafeCameraRoutePlanningSession.create(
            runtime.mujoco,
            runtime.model,
            scan,
            coverage,
        )
    else:
        planning_session.validate(runtime.model, scan, coverage)
        session = planning_session
    route_edge_hits_before = int(session.cache_stats.get("route_edge", 0))

    def route_edge_hits() -> int:
        """Return cache hits produced by this refinement decision only.

        中文：返回本次几何补扫决策新增的路线边缓存命中数。
        """

        return max(
            0,
            int(session.cache_stats.get("route_edge", 0))
            - route_edge_hits_before,
        )

    for blocker_name, hypothesis_cells in coverage.likely_occluders:
        blocker_name = str(blocker_name)
        if blocker_name not in unready:
            continue
        generated = active_view_planning.blocker_geometry_refinement_candidates(
            runtime.mujoco,
            runtime.model,
            runtime.data,
            scan,
            blocker_name,
            [*runtime.visited_qposes, *runtime.failed_qposes],
        )
        if not generated:
            rejected.append(
                {
                    "blocker": blocker_name,
                    "hypothesis_cells": int(hypothesis_cells),
                    "reason": "no_reachable_geometry_refinement_candidate",
                }
            )
            continue
        safe_candidates: list[workspace_nbv.WorkspaceViewCandidate] = []
        for geometry_candidate in generated:
            candidates_tested += 1
            if geometry_candidate.name in failed_geometry_names:
                rejected.append(
                    {
                        "blocker": blocker_name,
                        "hypothesis_cells": int(hypothesis_cells),
                        "candidate": geometry_candidate.name,
                        "reason": "geometry_candidate_low_gain",
                    }
                )
                continue
            route = workspace_nbv.plan_safe_camera_route(
                runtime.mujoco,
                runtime.model,
                runtime.data,
                np.asarray(geometry_candidate.qpos, dtype=np.float64),
                scan,
                coverage,
                route_policy="safe_roadmap",
                endpoint_validator=lambda endpoint, name=blocker_name: (
                    active_view_planning.blocker_geometry_endpoint_reason(
                        runtime.mujoco,
                        runtime.model,
                        runtime.data,
                        scan,
                        name,
                        endpoint,
                    )
                ),
                verified_route_prefixes=state.roadmap.verified_backtrack_prefixes,
                planning_session=session,
                route_planner=runtime.route_planner,
            )
            route_audits += 1
            if not route.available:
                rejected.append(
                    {
                        "blocker": blocker_name,
                        "hypothesis_cells": int(hypothesis_cells),
                        "candidate": geometry_candidate.name,
                        "reason": "no_safe_geometry_refinement_route",
                        "route": route.to_json(),
                    }
                )
                continue
            current = np.asarray(runtime.data.qpos[:6], dtype=np.float64)
            effective_qpose = np.asarray(route.qposes[-1], dtype=np.float64)
            camera_id = runtime.mujoco.mj_name2id(
                runtime.model,
                runtime.mujoco.mjtObj.mjOBJ_CAMERA,
                "wrist_cam",
            )
            scratch = runtime.mujoco.MjData(runtime.model)
            active_view_planning.set_robot_only_state(
                runtime.mujoco,
                runtime.model,
                scratch,
                effective_qpose,
            )
            effective_camera_position = np.asarray(
                scratch.cam_xpos[camera_id],
                dtype=np.float64,
            ).copy()
            look_at = np.asarray(geometry_candidate.look_at, dtype=np.float64)
            ray = effective_camera_position - look_at
            ray /= max(float(np.linalg.norm(ray)), 1e-9)
            angular_novelty = float(geometry_candidate.angular_novelty)
            observed_angles = []
            for view in scan.get("views", ()):
                if blocker_name not in view.get("clutter_names", ()):
                    continue
                old_camera = np.asarray(view.get("camera_position", ()), dtype=np.float64)
                if old_camera.shape != (3,) or not np.all(np.isfinite(old_camera)):
                    continue
                old_ray = old_camera - look_at
                distance = float(np.linalg.norm(old_ray))
                if distance > 1e-9:
                    observed_angles.append(
                        float(np.arccos(np.clip(np.dot(ray, old_ray / distance), -1.0, 1.0)))
                    )
            if observed_angles:
                angular_novelty = min(observed_angles)
            selected_name = geometry_candidate.name
            if str(route.mode).startswith("safe_prefix["):
                progress = next(
                    (
                        float(item.get("route_progress", 0.0))
                        for item in route.warnings
                        if "route_progress" in item
                    ),
                    0.0,
                )
                selected_name = (
                    f"{geometry_candidate.name}__safe_prefix_"
                    f"{int(round(100.0 * progress)):02d}"
                )
            selected = workspace_nbv.WorkspaceViewCandidate(
                name=selected_name,
                qpos=effective_qpose,
                frontier_id=f"blocker_geometry:{blocker_name}",
                camera_position=effective_camera_position,
                look_at=look_at,
                score=angular_novelty,
                expected_gain=1.0,
                predicted_new_cells=frozenset(),
                predicted_frontier_cells=0,
                motion_cost=float(route.cost),
                position_error=float(geometry_candidate.position_error),
                angular_error=float(geometry_candidate.angular_error),
                camera_diversity=float(
                    min(1.0, angular_novelty / np.pi)
                ),
                joint_step_distance=float(
                    np.linalg.norm(effective_qpose[:5] - current[:5])
                ),
                route_qposes=tuple(
                    np.asarray(qpose, dtype=np.float64) for qpose in route.qposes
                ),
                route_mode=str(route.mode),
                route_cost=float(route.cost),
                route_warnings=tuple(route.warnings),
            )
            safe_candidates.append(selected)
        if safe_candidates:
            safe_candidates.sort(key=lambda item: (-item.score, item.route_cost, item.name))
            return workspace_nbv.WorkspaceViewDecision(
                selected=safe_candidates[0],
                candidates=tuple(safe_candidates),
                rejected=tuple(rejected),
                planning_time_s=float(time.perf_counter() - started_at),
                stop_reason="shadow_blocker_geometry_refinement_selected",
                cartesian_candidates_tested=candidates_tested,
                cartesian_route_audits=route_audits,
                route_cache_hits=route_edge_hits(),
                visibility_cache_hits=0,
            )
    return workspace_nbv.WorkspaceViewDecision(
        selected=None,
        candidates=(),
        rejected=tuple(rejected),
        planning_time_s=float(time.perf_counter() - started_at),
        stop_reason="no_safe_shadow_geometry_refinement_view",
        cartesian_candidates_tested=candidates_tested,
        cartesian_route_audits=route_audits,
        route_cache_hits=route_edge_hits(),
        visibility_cache_hits=0,
    )


def _view_supports_platform_edge(
    observed_cells: set[int],
    outside_cells: set[int],
    edge: Mapping[str, object],
    grid_centers: np.ndarray,
    resolution: float,
) -> bool:
    """Return whether one RGB-D view directly supports one final edge line.

    Inputs / 输入:
        observed_cells: platform-top cells measured in this view.
        outside_cells: cells measured beyond the platform in this view.
        edge: one final observed edge line from platform reconstruction.
        grid_centers/resolution: public exploration-grid geometry.

    Output / 输出:
        ``True`` only when this view contains nearby platform and outside
        evidence with overlapping tangential spans. This audit calculation
        never changes NBV ranking or stopping.

        只有同一视角同时看到边缘内侧台面和外侧非台面网格时才返回
        ``True``；它只用于结果审计，不参与 NBV 决策。
    """

    normal = np.asarray(edge.get("normal_xy", ()), dtype=np.float64).reshape(-1)
    if normal.size != 2 or not observed_cells or not outside_cells:
        return False
    norm = float(np.linalg.norm(normal))
    if norm <= 1e-9:
        return False
    normal = normal / norm
    offset = float(edge.get("offset", 0.0)) / norm
    tangent = np.array([-normal[1], normal[0]], dtype=np.float64)
    tolerance = max(float(resolution) * 1.75, 1e-6)

    observed_xy = grid_centers[
        np.fromiter(sorted(observed_cells), dtype=np.int64)
    ]
    outside_xy = grid_centers[
        np.fromiter(sorted(outside_cells), dtype=np.int64)
    ]
    observed_signed = observed_xy @ normal - offset
    outside_signed = outside_xy @ normal - offset
    observed_near = observed_xy[
        (observed_signed >= -2.25 * tolerance)
        & (observed_signed <= 0.75 * tolerance)
    ]
    outside_near = outside_xy[
        (outside_signed >= -0.75 * tolerance)
        & (outside_signed <= 2.25 * tolerance)
    ]
    if not len(observed_near) or not len(outside_near):
        return False
    observed_t = observed_near @ tangent
    outside_t = outside_near @ tangent
    return bool(
        min(float(observed_t.max()), float(outside_t.max()))
        + 2.0 * tolerance
        >= max(float(observed_t.min()), float(outside_t.min()))
    )


def _build_view_coverage_audit(
    view_outputs: Sequence[Mapping[str, object]],
    final_state: workspace_nbv.WorkspaceCoverageState,
) -> dict[str, object]:
    """Attribute measured platform cells and final edges to camera views.

    Inputs / 输入:
        view_outputs: exact RGB-D records captured during this survey.
        final_state: fused, observation-only workspace coverage state.

    Output / 输出:
        JSON-safe grid metadata, final belief cell sets, edge lines, and one
        record per captured view. Each record distinguishes newly resolved
        cells from cells already explained by older views and lists the final
        platform edges directly supported by that view.

        返回可直接写入 JSON 的网格、最终信念、边缘与逐视角归属。
        “新增”指该视角首次解释的网格，“重叠”指旧视角已解释的网格。
    """

    grid_centers, grid_shape = clutter_perception.workplane_grid()
    resolution = float(
        getattr(final_state, "resolution", cfg.WORKPLANE_GRID_RESOLUTION)
    )
    edge_lines = [
        dict(edge)
        for edge in getattr(final_state, "observed_platform_edge_lines", ())
    ]
    edge_ids = [f"E{index + 1}" for index in range(len(edge_lines))]
    seen_observed: set[int] = set()
    seen_resolved: set[int] = set()
    seen_edges: set[str] = set()
    records: list[dict[str, object]] = []

    for index, view in enumerate(view_outputs):
        evidence = view.get("platform_view_evidence")
        if evidence is None or not hasattr(evidence, "observed_cells"):
            continue
        observed = {int(cell) for cell in evidence.observed_cells}
        outside = {int(cell) for cell in evidence.outside_cells}
        resolved = {int(cell) for cell in evidence.resolved_cells}
        open_cells = {int(cell) for cell in evidence.open_cells}
        new_observed = observed - seen_observed
        repeated_observed = observed & seen_observed
        new_resolved = resolved - seen_resolved
        repeated_resolved = resolved & seen_resolved
        detected_edges = {
            edge_id
            for edge_id, edge in zip(edge_ids, edge_lines)
            if _view_supports_platform_edge(
                observed,
                outside,
                edge,
                grid_centers,
                resolution,
            )
        }
        new_edges = detected_edges - seen_edges
        repeated_edges = detected_edges & seen_edges
        resolved_count = len(resolved)
        records.append(
            {
                "index": int(index),
                "name": str(view.get("name", f"view_{index}")),
                "mode": str(view.get("mode", "unknown")),
                "view_reason": str(view.get("view_reason", "")),
                "camera_fovy": (
                    float(view["camera_fovy"])
                    if view.get("camera_fovy") is not None
                    else None
                ),
                "camera_position": (
                    np.asarray(view["camera_position"], dtype=np.float64)
                    .reshape(3)
                    .tolist()
                    if view.get("camera_position") is not None
                    else None
                ),
                "qpos": (
                    np.asarray(view["qpos"], dtype=np.float64).reshape(-1).tolist()
                    if view.get("qpos") is not None
                    else None
                ),
                "observed_cells": sorted(observed),
                "outside_cells": sorted(outside),
                "resolved_cells": sorted(resolved),
                "open_cells": sorted(open_cells),
                "new_observed_cells": sorted(new_observed),
                "repeated_observed_cells": sorted(repeated_observed),
                "new_resolved_cells": sorted(new_resolved),
                "repeated_resolved_cells": sorted(repeated_resolved),
                "resolved_overlap_ratio": (
                    float(len(repeated_resolved) / resolved_count)
                    if resolved_count
                    else 0.0
                ),
                "detected_edge_ids": sorted(detected_edges),
                "new_edge_ids": sorted(new_edges),
                "repeated_edge_ids": sorted(repeated_edges),
                "target_points": int(
                    len(np.asarray(view.get("target_points", ())))
                ),
                "clutter_names": sorted(
                    str(item.name) for item in view.get("clutter", ())
                ),
            }
        )
        seen_observed.update(observed)
        seen_resolved.update(resolved)
        seen_edges.update(detected_edges)

    return {
        "schema_version": 1,
        "camera_model": {
            "name": "RealSense D435 depth",
            "vertical_fov_degrees": float(cfg.RGBD_CAMERA_FOVY),
            "nominal_horizontal_fov_degrees": 87.0,
            "image_width": int(cfg.RGBD_WIDTH),
            "image_height": int(cfg.RGBD_HEIGHT),
        },
        "grid_shape": [int(grid_shape[0]), int(grid_shape[1])],
        "grid_resolution": resolution,
        "grid_x_range": [
            float(cfg.WORKPLANE_DISCOVERY_X_RANGE[0]),
            float(cfg.WORKPLANE_DISCOVERY_X_RANGE[1]),
        ],
        "grid_y_range": [
            float(cfg.WORKPLANE_DISCOVERY_Y_RANGE[0]),
            float(cfg.WORKPLANE_DISCOVERY_Y_RANGE[1]),
        ],
        "platform_plane_z": getattr(final_state, "platform_plane_z", None),
        "final_cells": {
            "platform_domain": sorted(
                getattr(final_state, "platform_domain_cells", ())
            ),
            "observed_platform": sorted(
                getattr(final_state, "observed_plane_cells", ())
            ),
            "obstacle_footprint": sorted(
                getattr(final_state, "obstacle_footprint_cells", ())
            ),
            "unknown": sorted(getattr(final_state, "unknown_cells", ())),
            "outside_platform": sorted(
                getattr(final_state, "outside_platform_cells", ())
            ),
            "unattributed_target_hypothesis": sorted(
                getattr(final_state, "unattributed_target_hypothesis_cells", ())
            ),
            "unverified_shadow": sorted(
                getattr(final_state, "unverified_shadow_hypothesis_cells", ())
            ),
            "resolved_shadow": sorted(
                getattr(final_state, "resolved_shadow_hypothesis_cells", ())
            ),
        },
        "edges": [
            {"id": edge_id, **edge}
            for edge_id, edge in zip(edge_ids, edge_lines)
        ],
        "views": records,
    }


def _merged_scan(
    runtime: WorkspaceNBVRuntime,
    request: WorkspaceNBVRequest,
) -> dict[str, object]:
    """Fuse current RGB-D views and attach the current scene revision.

    输入：运行时视角列表和场景 epoch。输出：本轮新生成的融合扫描字典。
    """

    scan = (
        runtime.fusion_cache.merged()
        if runtime.fusion_cache is not None
        else clutter_perception.merge_views(runtime.view_outputs)
    )
    if runtime.coverage_memory is not None:
        scan = runtime.coverage_memory.apply_to_scan(scan)
    # OBB convergence compares the newest observation with earlier per-view
    # geometry. Keep this private evidence in-process; JSON export removes it.
    # OBB 收敛需要比较最新观测与早期逐视角几何。该证据仅在
    # 进程内保留，写入 JSON 前会被现有边界移除。
    scan["_raw_view_outputs"] = tuple(runtime.view_outputs)
    scan["scene_epoch"] = int(request.scene_epoch)
    return scan


def _survey_belief(
    runtime: WorkspaceNBVRuntime,
    request: WorkspaceNBVRequest,
    state: _SurveyState,
) -> _SurveyBeliefSnapshot:
    """Return one observation-versioned scan, coverage, and planning session.

    English:
        The revision changes only when the append-only camera-view list changes.
        Robot motion and roadmap backtracking without a capture therefore reuse
        the exact belief objects and all pure IK/FK/visibility/edge audits. A new
        capture creates a fresh snapshot before any subsequent decision.

    中文：
        版本只在追加式相机视角列表变化时更新。没有采图的机器人运动和路线图
        回溯会复用完全相同的信念对象以及纯 IK、FK、可见性和路线边审计；
        新采图后，下一次决策前必定创建新快照。

    Input / 输入:
        Live survey runtime, immutable request, and private controller state. /
        实时普查运行时、不可变请求和控制器私有状态。
    Output / 输出:
        Current observation-owned belief snapshot / 当前观测拥有的信念快照。
    """

    revision = (
        len(runtime.view_outputs),
        id(runtime.view_outputs[-1]) if runtime.view_outputs else 0,
    )
    snapshot = state.belief_snapshot
    if snapshot is not None and snapshot.revision == revision:
        state.belief_cache_hits += 1
        return snapshot
    if snapshot is not None:
        _archive_planning_cache(state, snapshot)

    scan = _merged_scan(runtime, request)
    coverage = workspace_nbv.build_workspace_coverage(
        scan,
        scene_epoch=request.scene_epoch,
        min_target_points=request.min_target_points,
    )
    snapshot = _SurveyBeliefSnapshot(
        revision=revision,
        scan=scan,
        coverage=coverage,
    )
    state.belief_snapshot = snapshot
    return snapshot


def _belief_planning_session(
    runtime: WorkspaceNBVRuntime,
    belief: _SurveyBeliefSnapshot,
) -> workspace_nbv.SafeCameraRoutePlanningSession:
    """Lazily allocate the route cache only when a view must be planned.

    中文：仅在确实需要规划视角时创建路线缓存；已经满足退出条件的观测不会
    分配额外 MuJoCo 状态。
    """

    if belief.planning_session is None:
        belief.planning_session = (
            workspace_nbv.SafeCameraRoutePlanningSession.create(
                runtime.mujoco,
                runtime.model,
                belief.scan,
                belief.coverage,
            )
        )
    return belief.planning_session


def _backtrack_one_node(
    runtime: WorkspaceNBVRuntime,
    state: _SurveyState,
    audit: dict[str, object],
    *,
    next_action: str,
) -> bool:
    """Return over one verified roadmap edge with live motion guards.

    输入：运行时、路线图、审计字典和成功后的下一动作名称。
    输出：全部反向路点执行成功时返回 ``True``，并提交父节点状态。
    """

    if state.roadmap.parent is None:
        return False
    reverse_qposes = state.roadmap.reverse_edge_qposes
    audit.update(
        {
            "attempted": True,
            "path_safe": True,
            "safety_source": "verified_successful_edge",
            "reverse_waypoints": len(reverse_qposes),
        }
    )
    for waypoint_index, waypoint in enumerate(reverse_qposes):
        motion_result = runtime.move_segment(
            np.asarray(waypoint, dtype=np.float64),
            "workspace_nbv_backtrack",
            False,
        )
        audit.update(motion_result.to_log())
        if not motion_result.completed:
            audit.update(
                {
                    "succeeded": False,
                    "failed_waypoint": int(waypoint_index),
                    "contacts": list(motion_result.contacts),
                }
            )
            return False
    state.roadmap.commit_backtrack()
    audit.update({"succeeded": True, "contacts": []})
    runtime.log_stage(
        "workspace nbv backtrack",
        {
            "result": "returned_to_parent",
            "remaining_depth": len(state.roadmap.nodes),
            "next": next_action,
        },
    )
    return True


def _record_unavailable_candidate(
    runtime: WorkspaceNBVRuntime,
    state: _SurveyState,
    decision: workspace_nbv.WorkspaceViewDecision,
    decision_record: dict[str, object],
    coverage_state: workspace_nbv.WorkspaceCoverageState,
) -> bool:
    """Audit an exhausted candidate set and try one roadmap backtrack.

    输入：当前规划决策、覆盖状态和可修改的审计记录。
    输出：成功回退到仍可能有分支的父节点时返回 ``True``。
    """

    rejection_counts: dict[str, int] = {}
    for rejected in decision.rejected:
        reason = str(rejected.get("reason", "unknown"))
        rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
        blocker = str(rejected.get("blocker", "")).strip()
        if reason == "observed_occupancy_collision" and blocker not in {"", "-"}:
            state.blocked_view_occluders[blocker] = (
                state.blocked_view_occluders.get(blocker, 0) + 1
            )
    edge_supported = any(
        frontier.rgbd_edge_support_cells > 0
        for frontier in coverage_state.frontiers
    )
    blocked_open_frontier = bool(edge_supported and state.blocked_view_occluders)
    decision_record["rejection_counts"] = rejection_counts
    decision_record["blocked_open_frontier"] = blocked_open_frontier
    decision_record["view_blockers"] = sorted(
        state.blocked_view_occluders,
        key=lambda name: (-state.blocked_view_occluders[name], name),
    )
    runtime.log_stage(
        "workspace nbv unavailable",
        {
            "reason": (
                "open_frontier_blocked_by_observed_occupancy"
                if blocked_open_frontier
                else decision.stop_reason
            ),
            "tested": len(decision.rejected),
            "rejections": ",".join(
                f"{reason}:{count}"
                for reason, count in sorted(rejection_counts.items())
            )
            or "-",
            "view_blockers": ",".join(decision_record["view_blockers"]) or "-",
        },
    )
    backtrack_audit: dict[str, object] = {}
    decision_record["backtrack"] = backtrack_audit
    if _backtrack_one_node(
        runtime,
        state,
        backtrack_audit,
        next_action="try_next_branch",
    ):
        return True
    state.stop_reason = (
        "open_frontier_blocked_by_observed_occupancy"
        if blocked_open_frontier
        else decision.stop_reason
    )
    return False


def _execute_candidate_transit(
    runtime: WorkspaceNBVRuntime,
    request: WorkspaceNBVRequest,
    candidate: workspace_nbv.WorkspaceViewCandidate,
    decision_record: dict[str, object],
) -> tuple[bool, tuple[np.ndarray, ...]]:
    """Execute all route waypoints before the candidate endpoint.

    输入：候选视角及其审计记录。输出：路线是否成功及规范化路线 qpose。
    每段先以当前融合占用复核，再交给实测关节运动控制器执行。
    """

    route_qposes = tuple(
        np.asarray(item, dtype=np.float64)
        for item in (tuple(candidate.route_qposes) or (candidate.qpos,))
    )
    for route_index, transit_qpose in enumerate(route_qposes[:-1]):
        observed = _merged_scan(runtime, request)
        transit_check = observed_path_safety.check_observed_joint_path(
            runtime.mujoco,
            runtime.model,
            runtime.data,
            transit_qpose,
            observed.get("occupancies", {}).values(),
            ignored_robot_geoms=tuple(
                getattr(cfg, "GLOBAL_VIEW_IGNORED_PROXY_GEOMS", ())
            ),
        )
        if not transit_check.safe:
            decision_record["runtime_route_failure"] = {
                "waypoint": route_index,
                **transit_check.to_log(),
            }
            return False, route_qposes
        motion_result = runtime.move_segment(
            transit_qpose,
            "workspace_nbv_transit",
            True,
        )
        if not motion_result.completed:
            decision_record["runtime_route_failure"] = {
                "waypoint": route_index,
                "reason": motion_result.reason,
                "contacts": list(motion_result.contacts),
                **motion_result.to_log(),
            }
            return False, route_qposes
    return True, route_qposes


def _finalize_survey(
    runtime: WorkspaceNBVRuntime,
    request: WorkspaceNBVRequest,
    state: _SurveyState,
    *,
    survey_started_at: float,
    coverage_goal: float,
    minimum_views: int,
    recovery_records: Sequence[dict[str, object]],
) -> dict[str, object]:
    """Build the stable JSON audit and apply the scan-to-clearing gate.

    输入：最终融合证据、控制器状态和阈值。输出：兼容现有工作流的
    ``environment_survey`` 字典，不修改机器人或场景。
    """

    final_belief = _survey_belief(runtime, request, state)
    final_scan = final_belief.scan
    final_state = final_belief.coverage
    shadow_geometry = _shadow_blocker_geometry_status(final_scan, final_state)
    safe_candidates_exhausted = bool(
        not final_state.frontiers
        or state.stop_reason
        in {
            "open_frontier_blocked_by_observed_occupancy",
            "no_target_hypothesis_frontier",
            "no_safe_dynamic_candidate",
            "dynamic_coverage_unreachable",
            "supported_geometry_after_refinement_exhausted",
        }
    )
    refinement_fallback_used = bool(
        state.stop_reason == "supported_geometry_after_refinement_exhausted"
        and shadow_geometry.get("refinement_fallback_ready", False)
    )
    blocker_geometry_ready_for_handoff = bool(
        shadow_geometry["ready"] or refinement_fallback_used
    )
    survey_gate = nbv_policy.evaluate_workspace_survey(
        coverage_ratio=final_state.free_space_coverage_ratio,
        successful_views=final_state.successful_distinct_views,
        coverage_goal=coverage_goal,
        minimum_views=minimum_views,
        semantic_coverage_floor=float(cfg.NBV_SEMANTIC_SHADOW_COVERAGE_FLOOR),
        semantic_minimum_views=int(cfg.NBV_SEMANTIC_SHADOW_MIN_VIEWS),
        unresolved_target_regions=int(final_state.unresolved_target_regions),
        unattributed_target_regions=int(final_state.unattributed_target_regions),
        likely_occluders=final_state.likely_occluders,
        blocked_open_frontier=bool(state.blocked_view_occluders),
        safe_candidates_exhausted=safe_candidates_exhausted,
        platform_boundary_complete=bool(
            getattr(final_state, "platform_boundary_complete", True)
        ),
        platform_boundary_inferred=bool(
            getattr(final_state, "platform_boundary_inferred", False)
        ),
        platform_boundary_inference_confidence=float(
            getattr(
                final_state,
                "platform_boundary_inference_confidence",
                0.0,
            )
        ),
        platform_boundary_inference_min_confidence=float(
            cfg.PLATFORM_BOUNDARY_INFERENCE_MIN_CONFIDENCE
        ),
        target_evidence_sufficient=bool(
            final_state.target_detected
            and final_state.target_search_complete
            and final_state.target_search_reason == "target_evidence_sufficient"
        ),
        blocker_geometry_ready=blocker_geometry_ready_for_handoff,
    )
    stop_reason = state.stop_reason
    if survey_gate.ready_for_physical_action:
        stop_reason = survey_gate.reason
    elif request.scan_policy == "dynamic_only":
        stop_reason = survey_gate.reason
    elapsed = float(time.perf_counter() - survey_started_at)
    result = {
        "enabled": True,
        "mode": "dynamic_workspace_nbv",
        "completed": True,
        # Compatibility field: this means the survey may hand off safely.
        # 兼容字段：表示扫描证据已允许安全转入下一阶段。
        "coverage_met": survey_gate.ready_for_physical_action,
        "survey_ready": survey_gate.ready_for_physical_action,
        "full_coverage_met": survey_gate.full_coverage_met,
        "semantic_target_ready": survey_gate.semantic_target_ready,
        "semantic_shadow_ready": survey_gate.semantic_shadow_ready,
        "survey_gate_reason": survey_gate.reason,
        "coverage_ratio": final_state.accounted_coverage_ratio,
        "plane_coverage_ratio": final_state.plane_coverage_ratio,
        "free_space_coverage_ratio": final_state.free_space_coverage_ratio,
        "successful_views": final_state.successful_distinct_views,
        "successful_dynamic_views": len(state.successful_names),
        "minimum_dynamic_views": minimum_views,
        "attempted_views": len(state.decisions),
        "view_names": state.successful_names,
        "target_found": final_state.target_detected,
        "target_detected": final_state.target_detected,
        "target_search_complete": final_state.target_search_complete,
        "target_search_reason": final_state.target_search_reason,
        "target_hypothesis_regions": int(final_state.target_hypothesis_regions),
        "unresolved_target_regions": int(final_state.unresolved_target_regions),
        "unattributed_target_regions": int(final_state.unattributed_target_regions),
        "likely_occluders": [
            {"name": name, "hypothesis_cells": count}
            for name, count in final_state.likely_occluders
        ],
        "shadow_blocker_geometry": shadow_geometry,
        "blocker_geometry_ready_for_handoff": blocker_geometry_ready_for_handoff,
        "geometry_refinement_fallback_used": refinement_fallback_used,
        "blocked_open_frontier": bool(state.blocked_view_occluders),
        "safe_candidates_exhausted": safe_candidates_exhausted,
        "platform_boundary_complete": bool(
            getattr(final_state, "platform_boundary_complete", True)
        ),
        "platform_boundary_inferred": bool(
            getattr(final_state, "platform_boundary_inferred", False)
        ),
        "platform_boundary_inference_confidence": float(
            getattr(
                final_state,
                "platform_boundary_inference_confidence",
                0.0,
            )
        ),
        "platform_boundary_inference_threshold": float(
            cfg.PLATFORM_BOUNDARY_INFERENCE_MIN_CONFIDENCE
        ),
        "platform_domain_cells": len(
            getattr(final_state, "platform_domain_cells", ())
        ),
        "pending_platform_frontier_cells": len(
            getattr(final_state, "open_workplane_boundary_cells", ())
        ),
        "observed_platform_bounds_xy": getattr(
            final_state, "observed_platform_bounds_xy", None
        ),
        "inferred_platform_bounds_xy": getattr(
            final_state, "inferred_platform_bounds_xy", None
        ),
        "observed_platform_edge_sides": list(
            getattr(final_state, "observed_platform_edge_sides", ())
        ),
        "observed_platform_edge_count": len(
            getattr(final_state, "observed_platform_edge_lines", ())
        ),
        "observed_platform_edge_lines": list(
            getattr(final_state, "observed_platform_edge_lines", ())
        ),
        "view_coverage_audit": _build_view_coverage_audit(
            runtime.view_outputs,
            final_state,
        ),
        "inferred_platform_polygon_xy": getattr(
            final_state, "inferred_platform_polygon_xy", None
        ),
        "platform_boundary_missing_ratio": float(
            final_scan.get("platform_boundary_missing_ratio", 1.0)
        ),
        "platform_boundary_inference_reason": str(
            final_scan.get(
                "platform_boundary_inference_reason",
                "insufficient_evidence",
            )
        ),
        "platform_plane_z": getattr(final_state, "platform_plane_z", None),
        "view_blockers": sorted(
            state.blocked_view_occluders,
            key=lambda name: (-state.blocked_view_occluders[name], name),
        ),
        "stop_reason": stop_reason,
        "scene_epoch": int(request.scene_epoch),
        "decisions": state.decisions,
        "scan_policy": request.scan_policy,
        "nbv_backend": request.backend_name,
        "route_policy": "safe_roadmap",
        "route_planner": str(
            getattr(runtime.route_planner, "name", "safe_roadmap")
        ),
        "belief_snapshot_reuses": int(state.belief_cache_hits),
        "planning_cache": _planning_cache_summary(state, final_belief),
        "roadmap": state.roadmap.to_json(),
        "roadmap_recovery": list(recovery_records),
        "coverage_threshold": coverage_goal,
        "semantic_coverage_floor": float(cfg.NBV_SEMANTIC_SHADOW_COVERAGE_FLOOR),
        "coverage_reached_after_s": elapsed if survey_gate.full_coverage_met else None,
        "survey_ready_after_s": elapsed if survey_gate.ready_for_physical_action else None,
    }
    runtime.log_stage(
        "workspace nbv summary",
        {
            "accounted": f"{result['coverage_ratio']:.3f}",
            "plane": f"{result['plane_coverage_ratio']:.3f}",
            "free": f"{result['free_space_coverage_ratio']:.3f}",
            "target_found": final_state.target_detected,
            "target_regions": int(final_state.unresolved_target_regions),
            "search_reason": final_state.target_search_reason,
            "views": len(state.successful_names),
            "stop": stop_reason,
            "full_coverage": survey_gate.full_coverage_met,
            "target_ready": survey_gate.semantic_target_ready,
            "shadow_ready": survey_gate.semantic_shadow_ready,
            "blocker_geometry_ready": blocker_geometry_ready_for_handoff,
            "geometry_refinement_fallback": refinement_fallback_used,
            "unready_blockers": ",".join(
                str(name) for name in shadow_geometry["unready_blockers"]
            ) or "-",
            "platform_boundary": bool(
                getattr(final_state, "platform_boundary_complete", True)
            ),
            "platform_edges": len(
                getattr(final_state, "observed_platform_edge_lines", ())
            ),
            "platform_boundary_inferred": bool(
                getattr(final_state, "platform_boundary_inferred", False)
            ),
            "platform_inference_confidence": f"{float(getattr(final_state, 'platform_boundary_inference_confidence', 0.0)):.3f}",
            "platform_missing_ratio": f"{float(final_scan.get('platform_boundary_missing_ratio', 1.0)):.3f}",
            "platform_inference_reason": str(
                final_scan.get(
                    "platform_boundary_inference_reason",
                    "insufficient_evidence",
                )
            ),
            "platform_cells": len(
                getattr(final_state, "platform_domain_cells", ())
            ),
            "platform_frontier": len(
                getattr(final_state, "open_workplane_boundary_cells", ())
            ),
        },
    )
    return result


def run_workspace_survey(
    runtime: WorkspaceNBVRuntime,
    request: WorkspaceNBVRequest,
) -> dict[str, object]:
    """Run dynamic workspace NBV until coverage or semantic handoff is ready.

    Inputs / 输入:
        runtime: live robot state, accumulated observations, and execution
            callbacks supplied by ``workflow.py``.
        request: scene revision, target threshold, policy, backend, and initial
            view count for this episode.

    Outputs / 输出:
        JSON-safe survey audit with coverage, decisions, roadmap recovery,
        shadow evidence, and handoff status.  The function never calls a fixed
        ``env_*`` camera pose and never performs clearing or grasping.

    Side effects / 副作用:
        Executes guarded scan routes through callbacks and appends successful
        RGB-D captures to ``runtime.view_outputs``.
    """

    survey_started_at = time.perf_counter()
    roadmap = workspace_nbv.WorkspaceRoadmapMemory()
    roadmap.record(np.asarray(runtime.data.qpos[:6], dtype=np.float64))
    state = _SurveyState([], [], {}, roadmap)
    coverage_goal = float(cfg.GLOBAL_FREE_SPACE_COVERAGE_GOAL)
    minimum_views = max(1, int(cfg.GLOBAL_MIN_DISTINCT_VIEWS))
    max_views = _workspace_view_budget(
        float(cfg.ENVIRONMENT_SCAN_FOVY),
        requested_views=int(request.requested_max_views),
    )
    planning_attempt_limit = max(1, max_views) * 4

    while (
        len(state.successful_names) < max_views
        and state.dynamic_index < planning_attempt_limit
    ):
        belief_before = _survey_belief(runtime, request, state)
        merged_before = belief_before.scan
        coverage_before = belief_before.coverage
        shadow_geometry_before = _shadow_blocker_geometry_status(
            merged_before,
            coverage_before,
        )
        target_regions_resolved = bool(
            int(coverage_before.unresolved_target_regions) == 0
            and int(coverage_before.unattributed_target_regions) == 0
        )
        platform_boundary_understood = bool(
            getattr(coverage_before, "platform_boundary_complete", True)
            or getattr(coverage_before, "platform_boundary_inferred", False)
        )
        handoff_base_ready = bool(
            coverage_before.free_space_coverage_ratio >= coverage_goal
            and target_regions_resolved
            and platform_boundary_understood
        )
        if handoff_base_ready and bool(shadow_geometry_before["ready"]):
            state.stop_reason = "free_space_coverage_resolved"
            break
        geometry_refinement_required = bool(
            handoff_base_ready and not bool(shadow_geometry_before["ready"])
        )
        if geometry_refinement_required:
            runtime.log_stage(
                "workspace nbv geometry hold",
                {
                    "reason": shadow_geometry_before["reason"],
                    "unready_blockers": ",".join(
                        str(name)
                        for name in shadow_geometry_before["unready_blockers"]
                    ),
                    "remaining_view_budget": max(
                        0,
                        max_views - len(state.successful_names),
                    ),
                },
            )
        planning_session = _belief_planning_session(runtime, belief_before)
        if geometry_refinement_required:
            decision = _plan_shadow_geometry_view(
                runtime,
                state,
                merged_before,
                coverage_before,
                shadow_geometry_before,
                planning_session=planning_session,
            )
        else:
            decision = workspace_nbv.plan_next_workspace_view(
                runtime.mujoco,
                runtime.model,
                runtime.data,
                merged_before,
                coverage_before,
                [*runtime.visited_qposes, *runtime.failed_qposes],
                {str(view.get("name", "")) for view in runtime.view_outputs}
                | runtime.failed_names,
                route_policy="safe_roadmap",
                verified_route_prefixes=state.roadmap.verified_backtrack_prefixes,
                observed_qposes=runtime.visited_qposes,
                route_planner=runtime.route_planner,
                planning_session=planning_session,
            )
        decision_record = {
            "index": state.dynamic_index,
            "coverage_before": coverage_before.to_json(),
            "shadow_blocker_geometry_before": shadow_geometry_before,
            **decision.to_json(),
        }
        state.decisions.append(decision_record)
        state.roadmap.mark_attempted(
            [
                *([decision.selected.name] if decision.selected is not None else []),
                *[
                    str(item.get("name", ""))
                    for item in decision.rejected
                    if str(item.get("name", ""))
                ],
            ]
        )
        candidate = decision.selected
        if candidate is None:
            refinement_fallback_ready = bool(
                geometry_refinement_required
                and decision.stop_reason
                == "no_safe_shadow_geometry_refinement_view"
                and shadow_geometry_before.get(
                    "refinement_fallback_ready",
                    False,
                )
            )
            if refinement_fallback_ready:
                state.stop_reason = (
                    "supported_geometry_after_refinement_exhausted"
                )
                decision_record["geometry_refinement_fallback"] = {
                    "used": True,
                    "reason": state.stop_reason,
                    "blockers": list(
                        shadow_geometry_before.get(
                            "refinement_fallback_blockers",
                            (),
                        )
                    ),
                }
                runtime.log_stage(
                    "workspace nbv geometry fallback",
                    {
                        "reason": state.stop_reason,
                        "blockers": ",".join(
                            str(name)
                            for name in shadow_geometry_before.get(
                                "refinement_fallback_blockers",
                                (),
                            )
                        )
                        or "-",
                        "action": "handoff_with_supported_conservative_obb",
                    },
                )
                break
            if _record_unavailable_candidate(
                runtime,
                state,
                decision,
                decision_record,
                coverage_before,
            ):
                state.dynamic_index += 1
                continue
            break

        route_ok, route_qposes = _execute_candidate_transit(
            runtime,
            request,
            candidate,
            decision_record,
        )
        if not route_ok:
            runtime.mark_view_failed(candidate.name, candidate.qpos)
            state.dynamic_index += 1
            continue

        before_view_count = len(runtime.view_outputs)
        runtime.capture_candidate(
            candidate,
            request.bootstrap_view_count + state.dynamic_index,
            request.bootstrap_view_count + max_views,
        )
        belief_after = _survey_belief(runtime, request, state)
        merged_after = belief_after.scan
        coverage_after = belief_after.coverage
        shadow_geometry_after = _shadow_blocker_geometry_status(
            merged_after,
            coverage_after,
        )
        actual_gain = len(
            coverage_after.accounted_cells - coverage_before.accounted_cells
        )
        actual_search_gain = len(
            coverage_before.search_priority_cells
            - coverage_after.search_priority_cells
        )
        decision_record["actual_new_accounted_cells"] = int(actual_gain)
        decision_record["actual_resolved_target_hypotheses"] = int(actual_search_gain)
        decision_record["coverage_after"] = coverage_after.to_json()
        decision_record["shadow_blocker_geometry_after"] = shadow_geometry_after
        view_captured = len(runtime.view_outputs) > before_view_count
        if view_captured:
            state.successful_names.append(candidate.name)
            measured_endpoint = np.asarray(
                runtime.data.qpos[:6], dtype=np.float64
            ).copy()
            successful_edge = tuple(
                [item.copy() for item in route_qposes[:-1]] + [measured_endpoint]
            )
            state.roadmap.record(measured_endpoint, edge_qposes=successful_edge)
        runtime.log_stage(
            "workspace nbv",
            {
                "view": candidate.name,
                "frontier": candidate.frontier_id,
                "expected_gain": f"{candidate.expected_gain:.3f}",
                "actual_cells": actual_gain,
                "resolved_target_regions": actual_search_gain,
                "remaining_target_regions": len(coverage_after.search_priority_cells),
                "accounted": f"{coverage_after.accounted_coverage_ratio:.3f}",
                "free": f"{coverage_after.free_space_coverage_ratio:.3f}",
                "unknown": len(coverage_after.unknown_cells),
                "planning_s": f"{decision.planning_time_s:.3f}",
                "cartesian_tested": decision.cartesian_candidates_tested,
                "joint_tested": decision.joint_candidates_tested,
                "ik_cache_hits": int(getattr(decision, "ik_cache_hits", 0)),
                "route_cache_hits": int(getattr(decision, "route_cache_hits", 0)),
                "visibility_cache_hits": int(
                    getattr(decision, "visibility_cache_hits", 0)
                ),
                "route": candidate.route_mode,
                "route_cost": f"{candidate.route_cost:.3f}",
                "boundary_cells": candidate.predicted_boundary_cells,
                "camera_diversity": f"{candidate.camera_diversity:.3f}",
                "joint_step": f"{candidate.joint_step_distance:.3f}",
                "small_step_penalty": f"{candidate.small_step_penalty:.3f}",
                "captured": view_captured,
            },
        )
        if not view_captured:
            decision_record["execution_failed_before_capture"] = True
            state.dynamic_index += 1
            continue

        measured_gain = (
            actual_search_gain
            if bool(getattr(cfg, "TARGET_HYPOTHESIS_NBV_ENABLED", False))
            else actual_gain
        )
        if _shadow_geometry_progress(
            shadow_geometry_before,
            shadow_geometry_after,
        ):
            measured_gain = max(
                measured_gain,
                int(cfg.GLOBAL_VIEW_MIN_REAL_CELL_GAIN),
            )
        if measured_gain < int(cfg.GLOBAL_VIEW_MIN_REAL_CELL_GAIN):
            state.low_gain_count += 1
            runtime.mark_view_failed(candidate.name, None)
        else:
            state.low_gain_count = 0
        if state.low_gain_count >= int(cfg.GLOBAL_VIEW_LOW_GAIN_PATIENCE):
            low_gain_recovery: dict[str, object] = {
                "reason": "low_observed_gain_branch",
                "low_gain_count": int(state.low_gain_count),
            }
            decision_record["low_gain_recovery"] = low_gain_recovery
            recovered = _backtrack_one_node(
                runtime,
                state,
                low_gain_recovery,
                next_action="try_alternate_low_gain_branch",
            )
            state.low_gain_count = 0
            if recovered:
                state.dynamic_index += 1
                continue
        state.dynamic_index += 1

    # A successful survey hands off at its latest verified camera pose. Branch
    # exhaustion and low-gain recovery already backtrack edge by edge above;
    # repeating that operation here would turn HOME into a mandatory transit.
    # 成功普查在最新已验证相机姿态直接交接。候选耗尽和低收益分支已在上方
    # 按真实路线边回退；此处不再重复回到根节点，避免把 HOME 变成固定中转。
    recovery_records: list[dict[str, object]] = []

    return _finalize_survey(
        runtime,
        request,
        state,
        survey_started_at=survey_started_at,
        coverage_goal=coverage_goal,
        minimum_views=minimum_views,
        recovery_records=recovery_records,
    )


def _workspace_view_budget(
    vertical_fov_degrees: float,
    *,
    requested_views: int = 0,
) -> int:
    """Return the successful-view budget for the configured camera FOV.

    Wide-camera behavior remains frozen at ``GLOBAL_VIEW_MAX_VIEWS``. A
    D435-like narrow camera receives the independent twelve-view default. A
    positive episode request may raise that default, but cannot lower it.

    宽视场保持原预算；D435 类窄视场默认使用 12 次成功观察。
    回合级正数请求可以上调该默认值，但不能将它降低。
    """

    narrow_view = bool(
        float(vertical_fov_degrees)
        <= float(cfg.GLOBAL_VIEW_NARROW_FOVY_THRESHOLD)
    )
    camera_default = max(
        0,
        int(
            cfg.GLOBAL_VIEW_NARROW_MAX_VIEWS
            if narrow_view
            else cfg.GLOBAL_VIEW_MAX_VIEWS
        ),
    )
    return max(camera_default, max(0, int(requested_views)))
