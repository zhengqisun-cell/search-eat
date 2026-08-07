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

from dataclasses import dataclass
import time
from typing import Any, Callable, Mapping, MutableSequence, Sequence

import numpy as np

import clutter_perception
import config as cfg
import nbv_policy
import observed_path_safety
import workspace_nbv


__all__ = [
    "WorkspaceNBVRequest",
    "WorkspaceNBVRuntime",
    "run_workspace_survey",
]


MoveSegment = Callable[[np.ndarray, str, bool], Any]
CaptureCandidate = Callable[[workspace_nbv.WorkspaceViewCandidate, int, int], None]
MarkViewFailed = Callable[[str, np.ndarray | None], None]
StageLogger = Callable[[str, Mapping[str, object]], None]


@dataclass(frozen=True)
class WorkspaceNBVRequest:
    """Episode-local settings for one workspace survey.

    Inputs / 输入:
        scene_epoch: observed-scene revision used to reject stale geometry.
        min_target_points: target evidence threshold used by coverage state.
        scan_policy: workflow handoff policy, currently ``dynamic_only``.
        backend_name: stable backend name written to the audit.
        bootstrap_view_count: number of views captured before dynamic NBV.

    Output / 输出:
        Immutable request consumed by ``run_workspace_survey``.
    """

    scene_epoch: int
    min_target_points: int
    scan_policy: str
    backend_name: str
    bootstrap_view_count: int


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


def _merged_scan(
    runtime: WorkspaceNBVRuntime,
    request: WorkspaceNBVRequest,
) -> dict[str, object]:
    """Fuse current RGB-D views and attach the current scene revision.

    输入：运行时视角列表和场景 epoch。输出：本轮新生成的融合扫描字典。
    """

    scan = clutter_perception.merge_views(runtime.view_outputs)
    if runtime.coverage_memory is not None:
        scan = runtime.coverage_memory.apply_to_scan(scan)
    scan["scene_epoch"] = int(request.scene_epoch)
    return scan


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

    final_scan = _merged_scan(runtime, request)
    final_state = workspace_nbv.build_workspace_coverage(
        final_scan,
        scene_epoch=request.scene_epoch,
        min_target_points=request.min_target_points,
    )
    safe_candidates_exhausted = bool(
        not final_state.frontiers
        or state.stop_reason
        in {
            "open_frontier_blocked_by_observed_occupancy",
            "no_target_hypothesis_frontier",
            "no_safe_dynamic_candidate",
            "dynamic_coverage_unreachable",
        }
    )
    survey_gate = nbv_policy.evaluate_workspace_survey(
        coverage_ratio=final_state.accounted_coverage_ratio,
        successful_views=final_state.successful_distinct_views,
        coverage_goal=coverage_goal,
        minimum_views=minimum_views,
        semantic_coverage_floor=float(cfg.NBV_SEMANTIC_SHADOW_COVERAGE_FLOOR),
        semantic_minimum_views=int(cfg.NBV_SEMANTIC_SHADOW_MIN_VIEWS),
        unresolved_target_regions=len(final_state.search_priority_cells),
        unattributed_target_regions=int(final_state.unattributed_target_regions),
        likely_occluders=final_state.likely_occluders,
        blocked_open_frontier=bool(state.blocked_view_occluders),
        safe_candidates_exhausted=safe_candidates_exhausted,
    )
    stop_reason = state.stop_reason
    if survey_gate.ready_for_physical_action:
        stop_reason = survey_gate.reason
    elif request.scan_policy == "dynamic_only":
        stop_reason = "dynamic_coverage_unreachable"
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
        "semantic_shadow_ready": survey_gate.semantic_shadow_ready,
        "survey_gate_reason": survey_gate.reason,
        "coverage_ratio": final_state.accounted_coverage_ratio,
        "plane_coverage_ratio": final_state.plane_coverage_ratio,
        "successful_views": final_state.successful_distinct_views,
        "successful_dynamic_views": len(state.successful_names),
        "minimum_dynamic_views": minimum_views,
        "attempted_views": len(state.decisions),
        "view_names": state.successful_names,
        "target_found": final_state.target_detected,
        "target_detected": final_state.target_detected,
        "target_search_complete": final_state.target_search_complete,
        "target_search_reason": final_state.target_search_reason,
        "unresolved_target_regions": len(final_state.search_priority_cells),
        "unattributed_target_regions": int(final_state.unattributed_target_regions),
        "likely_occluders": [
            {"name": name, "hypothesis_cells": count}
            for name, count in final_state.likely_occluders
        ],
        "blocked_open_frontier": bool(state.blocked_view_occluders),
        "safe_candidates_exhausted": safe_candidates_exhausted,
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
            "coverage": f"{result['coverage_ratio']:.3f}",
            "plane": f"{result['plane_coverage_ratio']:.3f}",
            "target_found": final_state.target_detected,
            "target_regions": len(final_state.search_priority_cells),
            "search_reason": final_state.target_search_reason,
            "views": len(state.successful_names),
            "stop": stop_reason,
            "full_coverage": survey_gate.full_coverage_met,
            "shadow_ready": survey_gate.semantic_shadow_ready,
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
    coverage_goal = float(cfg.GLOBAL_ACCOUNTED_COVERAGE_GOAL)
    minimum_views = max(1, int(cfg.GLOBAL_MIN_DISTINCT_VIEWS))
    max_views = max(0, int(cfg.GLOBAL_VIEW_MAX_VIEWS))
    planning_attempt_limit = max(1, max_views) * 4

    while (
        len(state.successful_names) < max_views
        and state.dynamic_index < planning_attempt_limit
    ):
        merged_before = _merged_scan(runtime, request)
        coverage_before = workspace_nbv.build_workspace_coverage(
            merged_before,
            scene_epoch=request.scene_epoch,
            min_target_points=request.min_target_points,
        )
        if (
            coverage_before.accounted_coverage_ratio >= coverage_goal
            and coverage_before.successful_distinct_views >= minimum_views
        ):
            state.stop_reason = "accounted_coverage_reached"
            break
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
        )
        decision_record = {
            "index": state.dynamic_index,
            "coverage_before": coverage_before.to_json(),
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
        merged_after = _merged_scan(runtime, request)
        coverage_after = workspace_nbv.build_workspace_coverage(
            merged_after,
            scene_epoch=request.scene_epoch,
            min_target_points=request.min_target_points,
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
                "unknown": len(coverage_after.unknown_cells),
                "planning_s": f"{decision.planning_time_s:.3f}",
                "route": candidate.route_mode,
                "route_cost": f"{candidate.route_cost:.3f}",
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

    # Return edge by edge to the verified survey root before physical action.
    # 转入物理动作前，沿已验证边逐层回到扫描根节点。
    recovery_records: list[dict[str, object]] = []
    while state.roadmap.parent is not None:
        recovery_audit: dict[str, object] = {}
        recovery_records.append(recovery_audit)
        if not _backtrack_one_node(
            runtime,
            state,
            recovery_audit,
            next_action="handoff_to_next_stage",
        ):
            break

    return _finalize_survey(
        runtime,
        request,
        state,
        survey_started_at=survey_started_at,
        coverage_goal=coverage_goal,
        minimum_views=minimum_views,
        recovery_records=recovery_records,
    )
