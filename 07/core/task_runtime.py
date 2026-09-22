"""Execute one complete observation, clear, and grasp episode.

English:
    This module owns the high-level runtime loop. It composes dedicated CLI,
    scene, observation, task-state, clear-action, grasp, recording, and audit
    modules; those modules own their algorithms and persistent state.

中文：
    本模块拥有高层回合主循环，负责组合 CLI、场景、观测、任务状态、
    清障、抓取、录制和审计模块；具体算法和持久状态由各专用模块拥有。

Inputs / 输入:
    ``run_episode(argv)`` accepts the public CLI arguments documented by
    ``workflow.run`` and ``main.py``.

Outputs / 输出:
    Process exit status, stable stage logs, optional media, and optional JSON
    audit. Simulator truth remains restricted to offline result auditing.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
import os
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np


ROOT_07 = Path(__file__).resolve().parent.parent
CORE_DIR = ROOT_07 / "core"
SCENES_DIR = ROOT_07 / "scenes"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

import config as cfg  # noqa: E402
import active_view_planning  # noqa: E402
import clutter_perception  # noqa: E402
import blocker_action_policy  # noqa: E402
import blocker_relocation  # noqa: E402
import blocker_relocation_execution  # noqa: E402
import clear_action_coordinator  # noqa: E402
import task_supervisor  # noqa: E402
import task_logic as task_logic_module  # noqa: E402
import grasp_workflow as grasp_workflow_module  # noqa: E402
import clear_workflow as clear_workflow_module  # noqa: E402
import evaluate_grasp_shapes as eval_shapes  # noqa: E402
import graspnet_from_mujoco as bridge  # noqa: E402
import push_clearance  # noqa: E402
import observed_path_safety  # noqa: E402
import point_cloud_overlay  # noqa: E402
import robot_observation  # noqa: E402
import scan_motion  # noqa: E402
import workspace_nbv  # noqa: E402
import workspace_nbv_controller  # noqa: E402
import nbv_policy  # noqa: E402
import grasp_execution as shape_runner  # noqa: E402
from geometry_cloud import point_cloud  # noqa: E402
from graspnet_session import get_graspnet_session  # noqa: E402
from observed_occupancy import build_occupancy  # noqa: E402
from scenes.generate import CASES, build_case_xml, instantiate_case  # noqa: E402

from workflow_cli import (  # noqa: E402
    make_parser,
    parse_gap_candidates,
    parse_z_bias_candidates,
    parse_grasp_probe_params,
    TemporaryGraspParams,
)

from scene_runtime import (  # noqa: E402
    resolve_scene_xml,
    load_scene,
    configure_runtime_exploration_envelope,
    apply_observed_platform_geometry,
    clutter_geom_ids,
    clutter_body_positions,
)

from result_audit import (  # noqa: E402
    _json_safe,
    record_timing,
    episode_safety_summary,
)

from task_logic import (  # noqa: E402
    observed_target_summary,
    observed_target_summary_from_points,
    target_clear_geometry_ready,
    target_exposure_state,
    target_observation_ready,
    direct_grasp_opportunity_ready,
    bounded_grasp_corridor_clear_request,
    preserve_corridor_refinement_request,
    retain_stationary_corridor_request,
    stop_surface_recovery_without_clear,
    target_workspace_anchor_ready,
    target_completion_refinement_required,
    workspace_residual_refinement_required,
    target_search_context_required,
    observed_target_change,
    push_consumes_scene_action,
    clear_attempt_blockers,
    clear_completion_blockers,
    TemporalTransitionRejected,
    require_task_transition,
    authorize_clear_execution,
    record_clear_action_transition,
    scene_action_count,
    remember_zero_motion_push_edges,
    preserve_stationary_blockers_after_zero_motion,
    relocation_verification_metrics,
)

from observation_cycle import (  # noqa: E402
    select_target_revisit_views,
    translated_reacquisition_view_goal,
    target_points_for_revisit_views,
    prepare_target_revisit_verification,
    target_observation_retry_context,
    workspace_shadow_occluder_order,
    occluded_space_search_state,
    search_clear_occluder_order,
    available_clear_blockers,
    live_scene_overlay,
    perceive_easy_scene,
)

from result_audit import (  # noqa: E402
    episode_object_motion_summary,
    offline_observed_obb_audit,
    offline_platform_boundary_audit,
    print_summary,
)

from grasp_workflow import (  # noqa: E402
    candidate_signature,
    candidate_matches_failed,
    robot_clutter_contacts_from_info,
    severe_robot_clutter_contacts,
    clutter_motion_failures,
    apply_easy_task_constraints,
    choice_clutter_conflict,
    blocker_axis_penalty,
    geometric_axis_fallback_choices,
    attempt_candidate_with_easy_constraints,
    grasp_stability_rank_key,
    recoverable_graspnet_runtime_error,
)

from clear_workflow import (  # noqa: E402
    hidden_target_conservative_push_readiness,
    sparse_target_workspace_anchor,
    collision_geoms_disabled,
    verified_scan_return_route,
    verified_scan_start_anchor,
    select_local_clear_start_anchor,
    recover_to_home_from_observation,
    blocker_geometry_refinement_completed,
    make_blocker_geometry_refinement_request,
    execute_local_clear,
    interrupted_push_should_rescan,
    target_search_proxy_points,
    execute_blocker_relocation,
    blocker_with_verified_observed_obb,
    alternate_blocker_geometry_gate,
    clear_route_blocker_dependencies,
)

from task_logic import evaluate_clear_verification  # noqa: E402
from grasp_workflow import select_candidate_with_easy_constraints  # noqa: E402
from clear_workflow import execute_size_aware_clear  # noqa: E402


def run_episode(argv: Sequence[str] | None = None) -> int:
    """Run one complete scan-clear-grasp episode.

    中文：执行一个完整的“扫描 -> 必要时清障 -> 抓取 -> 全回合安全审计”
    easy-task 回合。这是 ``main.py`` 调用的顶层编排函数。

    Inputs / 输入:
        argv: optional CLI argument sequence. ``None`` reads ``sys.argv``.
        可选命令行参数序列；``None`` 表示读取 ``sys.argv``。

    Outputs / 输出:
        Process-style exit code: zero for a completed task, nonzero for a task
        failure, interruption, or runtime error handled by the workflow.
        进程式退出码：任务成功为 0，任务失败为 1，用户中断为 130。

    Program flow / 程序流程:
        1. Parse options, resolve/generate the scene, and initialize MuJoCo.
           解析参数、解析或生成场景，并初始化 MuJoCo。
        2. Initialize GUI or offscreen recording and episode audit state.
           初始化 GUI/离屏录制以及整回合审计状态。
        3. Scan and actively rescan until the target is usable or search clear is needed.
           扫描与主动补扫，直到目标可用或需要搜索清障。
        4. Generate, rank, and execute grasp candidates with bounded retries.
           生成、排序并在有限预算内执行抓取候选。
        5. If needed, push/relocate one blocker, remember the explored blocker,
           rescan, and replan from fresh geometry.
           必要时推动或搬移一个障碍，记录已探索障碍，再用新几何重扫与重规划。
        6. Audit the whole episode, write optional JSON/media, and return status.
           审计整个回合，写出可选 JSON/录像，并返回状态。
    """

    episode_started_at = time.perf_counter()
    timings: list[dict[str, object]] = []

    # Stage 1 / 阶段 1：解析运行参数，准备场景和 MuJoCo 状态。
    setup_started_at = time.perf_counter()
    args = make_parser().parse_args(argv)
    args.thinkgrasp_root = args.thinkgrasp_root.expanduser().resolve()
    args._nbv_route_planner_adapter = workspace_nbv_controller.build_route_planner(
        str(args.nbv_route_planner)
    )
    eval_shapes.apply_runtime_params(args)

    # Keep legacy geometric sampling reproducible even when the caller only
    # supplies an environment seed. The safe-roadmap PRM uses its own local,
    # request-derived Generator and is therefore independent of this stream.
    # 即使调用者只给出环境种子，也使旧几何采样保持可复现。
    # safe-roadmap PRM 使用独立的、由当前请求派生的 Generator。
    runtime_seed = (
        int(args.seed)
        if args.seed is not None
        else int(args.scene_seed) if args.scene_seed is not None else 0
    )
    np.random.seed(runtime_seed)
    args.runtime_seed = runtime_seed

    case_name, xml_path = resolve_scene_xml(args)
    mujoco = bridge.require_mujoco()
    Graspnet = None
    model, data = load_scene(mujoco, xml_path)
    platform_x, platform_y = configure_runtime_exploration_envelope()
    shape_runner.print_stage(
        "workspace exploration envelope",
        {
            "x": f"[{platform_x[0]:.3f},{platform_x[1]:.3f}]",
            "y": f"[{platform_y[0]:.3f},{platform_y[1]:.3f}]",
            "source": "robot_reach_calibration",
        },
    )
    args.preclose_extra_geom_ids = clutter_geom_ids(model)
    record_timing(
        timings,
        "scene_setup",
        setup_started_at,
        episode_started_at,
        case=case_name,
        randomized=bool(args.randomize_scene),
    )

    shape_runner.print_stage("observe", {"case": case_name, "perception": args.perception, "xml": xml_path.name})
    shape_runner.print_stage(
        "policy",
        {
            "selection": args.selection_mode,
            "probe": "disabled" if args.selection_mode == "geometric" else "physical_oracle",
            "truth": "offline_eval_only" if args.selection_mode == "geometric" else "oracle_debug",
            "nbv_route_planner": str(args.nbv_route_planner),
        },
    )
    # Stage 2 / 阶段 2：初始化可选 GUI 或离屏录制输出。
    viewer_cm = None
    viewer = None
    recorder = None
    ok = False
    info: dict[str, object] = {}
    interrupted = False
    temporal_goal = (
        task_supervisor.TaskGoal.WORKSPACE_SURVEY
        if bool(getattr(args, "stop_after_workspace_survey", False))
        else (
            task_supervisor.TaskGoal.TARGET_EXPOSED
            if bool(getattr(args, "stop_after_target_exposed", False))
            else task_supervisor.TaskGoal.STABLE_LIFT
        )
    )
    task_controller = task_supervisor.TemporalTaskSupervisor(goal=temporal_goal)
    viewer_setup_started_at = time.perf_counter()
    if args.record_path is not None:
        recorder = eval_shapes.OffscreenRecorder(
            mujoco,
            model,
            args.record_path.expanduser().resolve(),
            width=args.record_width,
            height=args.record_height,
            every=args.record_every,
            show_collision=args.show_collision,
            show_point_cloud=args.point_cloud_overlay,
            synchronize_sim_time=args.record_sim_time,
        )
        viewer = recorder
        recorder.update_stage(
            "viewer setup",
            {"case": case_name, "backend": "record", "collision_audit": "SIM display only"},
        )
        shape_runner.set_stage_listener(recorder.update_stage)
    elif not args.no_gui:
        import mujoco.viewer

        viewer_cm = mujoco.viewer.launch_passive(model, data)
        viewer = viewer_cm.__enter__()
        shape_runner.set_default_viewer_camera(mujoco, viewer)
        if args.show_collision:
            viewer.opt.geomgroup[3] = 1
    record_timing(
        timings,
        "viewer_setup",
        viewer_setup_started_at,
        episode_started_at,
        backend="record" if recorder is not None else ("gui" if viewer is not None else "none"),
    )

    try:
        # Stage 3 / 阶段 3：初始化整回合计数器与安全审计记录。
        all_pushes: list[dict[str, object]] = []
        all_relocations: list[dict[str, object]] = []
        failed_candidate_signatures: list[tuple[np.ndarray, np.ndarray]] = []
        grasp_attempts = 0
        episode_attempts: list[dict[str, object]] = []
        postclose_failures = 0
        choice = None
        poses: list[np.ndarray] = []
        scan: dict[str, object] = {}
        target_points = np.empty((0, 3), dtype=np.float64)
        visible_points = 0
        views: list[dict[str, object]] = []
        cloud = None
        # The task controller owns the only clear lifecycle instance.  The
        # local alias is an execution adapter, not an independent state owner.
        # 任务控制器拥有唯一清障生命周期实例；本地别名只是执行适配引用，
        # 不是第二个状态所有者。
        clear_coordinator = task_controller.clear
        blocker_refinement_attempts: dict[str, int] = {}
        blocker_refinement_history: list[dict[str, object]] = []
        blocker_refinement_records: dict[str, dict[str, object]] = {}
        offline_obb_audit_history: list[dict[str, object]] = []
        offline_platform_boundary_audit_history: list[dict[str, object]] = []
        reactive_active_rescans = 0
        search_clear_history: list[dict[str, object]] = []
        coverage_before_first_physical_action: float | None = None
        direct_grasp_attempted_epochs: set[int] = set()
        direct_grasp_history: list[dict[str, object]] = []
        target_completion_refined_epochs: set[int] = set()
        workspace_residual_refined_epochs: set[int] = set()
        # One single-use context retains unchanged RGB-D evidence after a
        # planning-only grasp failure or a contact-free geometry refinement.
        # The next survey recomputes readiness; real scene changes invalidate it.
        # 抓取纯规划失败或无接触几何补扫共用一个一次性观测上下文；
        # 下一轮重新判定就绪，真实场景变化后不复用旧几何。
        observation_retry_prior_scan: dict[str, object] | None = None
        observation_retry_revisit_views: list[dict[str, object]] = []
        grasp_corridor_short_clear_actions = 0
        grasp_corridor_short_clear_history: list[dict[str, object]] = []
        args.grasp_candidate_diagnostics_history = []

        max_cycles = max(1, int(args.max_scene_actions) + int(args.max_grasp_attempts) + 4)
        for cycle in range(max_cycles):
            # Stage 4 / 阶段 4：每轮都从最新 RGB-D 观测重建规划状态。
            args.failed_candidate_signatures = failed_candidate_signatures
            perception_started_at = time.perf_counter()
            pending_clear = clear_coordinator.pending
            active_refinement_request = clear_coordinator.take_refinement_request()
            require_task_transition(
                task_controller,
                task_supervisor.TaskEvent(
                    action=task_supervisor.TaskAction.OBSERVE,
                    cycle=cycle + 1,
                    scene_epoch=clear_coordinator.scene_epoch,
                    detail={
                        "purpose": (
                            "clear_verification"
                            if pending_clear is not None
                            else (
                                "geometry_refinement"
                                if active_refinement_request is not None
                                else "workspace_or_target_observation"
                            )
                        )
                    },
                )
            )
            retry_prior_scan = (
                observation_retry_prior_scan
                if pending_clear is None and active_refinement_request is None
                and observation_retry_prior_scan is not None
                and observation_retry_prior_scan.get("scene_epoch")
                == clear_coordinator.scene_epoch
                and "scan_motion_contacts" in observation_retry_prior_scan
                and not observation_retry_prior_scan.get("scan_motion_contacts")
                else None
            )
            retry_revisit_views = (
                list(observation_retry_revisit_views)
                if retry_prior_scan is not None
                else []
            )
            try:
                scan = perceive_easy_scene(
                    mujoco,
                    model,
                    data,
                    args,
                    viewer=viewer,
                    scene_epoch=clear_coordinator.scene_epoch,
                    revisit_views=(
                        pending_clear.get("target_revisit_views")
                        if pending_clear is not None
                        else retry_revisit_views
                    ),
                    reacquisition_hints=(
                        pending_clear.get("blocker_reacquisition_hints")
                        if pending_clear is not None
                        else None
                    ),
                    blocker_refinement_request=active_refinement_request,
                    stationary_prior_scan=(
                        pending_clear.get("stationary_prior_scan")
                        if pending_clear is not None
                        and not bool(pending_clear.get("scene_changed", True))
                        else retry_prior_scan
                    ),
                    coverage_memory=clear_coordinator.coverage_memory,
                    bootstrap_qpose=(
                        pending_clear.get("return_anchor_qpose")
                        if pending_clear is not None
                        else (
                            np.asarray(data.qpos[:6], dtype=np.float64).copy()
                            if retry_prior_scan is not None
                            else None
                        )
                    ),
                )
                if retry_prior_scan is not None:
                    # The context is intentionally single-use. The merged scan
                    # now owns the retained evidence and any fresh revisit.
                    # 该上下文只使用一次；融合后的新 scan 已经接管旧证据和新重访。
                    observation_retry_prior_scan = None
                    observation_retry_revisit_views = []
            except RuntimeError as exc:
                record_timing(
                    timings,
                    "perception",
                    perception_started_at,
                    episode_started_at,
                    cycle=cycle + 1,
                    outcome="error",
                )
                if pending_clear is not None:
                    info = {
                        "reason": "target_lost_after_clear",
                        "detail": str(exc),
                        "target_finger_contacts": 0,
                        "non_target_robot_contacts": [],
                        "non_target_motion_failures": [],
                        "pushes": all_pushes,
                    }
                    shape_runner.print_stage("failed", {"reason": info["reason"], "detail": str(exc)})
                    break
                raise
            record_timing(
                timings,
                "perception",
                perception_started_at,
                episode_started_at,
                cycle=cycle + 1,
                outcome="ok",
                visible_points=int(scan["visible_point_count"]),
                active_views=len(scan.get("active_view_debug", [])),
            )
            scan = clear_coordinator.observe_coverage(scan)
            if active_refinement_request is not None:
                # Cross-cycle intents are committed only after the coordinator's
                # coverage adapter has produced the observation consumed by the
                # task loop. This keeps one state owner and prevents a temporary
                # field restored inside perception from disappearing at the
                # perception-to-control boundary.
                # 跨周期意图只在协调器完成覆盖融合后提交给任务循环，避免
                # 感知内部恢复的临时字段在“感知 -> 控制”边界丢失。
                corridor_retained = retain_stationary_corridor_request(
                    dict(active_refinement_request.get("source_scan", {}) or {}),
                    scan,
                    explicit_request=dict(
                        active_refinement_request.get(
                            "grasp_corridor_clear_request",
                            {},
                        )
                        or {}
                    ),
                )
                refinement_audit = dict(
                    scan.get("blocker_geometry_refinement", {}) or {}
                )
                refinement_audit["grasp_corridor_request_retained"] = (
                    corridor_retained
                )
                scan["blocker_geometry_refinement"] = refinement_audit
            platform_geometry_ready = apply_observed_platform_geometry(scan)
            scan["observed_platform_geometry_applied"] = bool(
                platform_geometry_ready
            )
            if platform_geometry_ready:
                shape_runner.print_stage(
                    "observed platform geometry",
                    {
                        "x": list(cfg.PLATFORM_X_RANGE),
                        "y": list(cfg.PLATFORM_Y_RANGE),
                        "top_z": float(cfg.PLAT_TOP),
                        "source": (
                            "rgbd_platform_boundary"
                            if bool(scan.get("platform_boundary_complete", False))
                            else "rgbd_inferred_platform_boundary"
                        ),
                        "inference_confidence": (
                            f"{float(scan.get('platform_boundary_inference_confidence', 0.0)):.3f}"
                            if bool(scan.get("platform_boundary_inferred", False))
                            else "-"
                        ),
                    },
                )
            if scan.get("environment_survey"):
                survey_with_memory = dict(scan["environment_survey"])
                survey_with_memory["coverage_memory"] = (
                    clear_coordinator.coverage_memory.to_json()
                )
                scan["environment_survey"] = survey_with_memory
            refinement_record = dict(
                scan.get("blocker_geometry_refinement", {}) or {}
            )
            if refinement_record.get("requested", False):
                blocker_refinement_history.append(
                    {"cycle": cycle + 1, **refinement_record}
                )
                refinement_blocker = str(refinement_record.get("blocker", ""))
                if refinement_blocker:
                    blocker_refinement_records[refinement_blocker] = {
                        "cycle": cycle + 1,
                        "scene_epoch": clear_coordinator.scene_epoch,
                        **refinement_record,
                    }
            # Keep one verification record per blocker for the unchanged scene.
            # A later blocker's rescan must not erase an earlier rejection.
            # 当前场景内逐障碍保存补扫结果，后一个障碍的补扫
            # 不得覆盖前一个障碍的验证结论。
            scan["blocker_geometry_refinement_records"] = dict(
                blocker_refinement_records
            )
            offline_obb_audit_history.append(
                {
                    "cycle": cycle + 1,
                    "after_blocker_refinement": bool(
                        refinement_record.get("performed", False)
                    ),
                    **offline_observed_obb_audit(
                        mujoco,
                        model,
                        data,
                        scan,
                    ),
                }
            )
            offline_platform_boundary_audit_history.append(
                {
                    "cycle": cycle + 1,
                    **offline_platform_boundary_audit(
                        mujoco,
                        model,
                        data,
                        scan,
                    ),
                }
            )
            cloud = scan["cloud"]
            target_pose = scan["target_pose"]
            target_points = np.asarray(scan["target_points"], dtype=np.float64)
            planning_target_points = np.asarray(
                scan.get("planning_target_points", target_points),
                dtype=np.float64,
            )
            visible_points = int(scan["visible_point_count"])
            views = list(scan.get("views", []))
            target_evidence = target_observation_ready(scan, args)
            target_ready = bool(target_evidence["ready"])
            target_workspace_anchored = target_workspace_anchor_ready(scan, args)
            scan["grasp_ready_target_evidence"] = target_evidence
            survey = dict(scan.get("environment_survey", {}) or {})
            survey_ready = bool(
                survey.get("survey_ready", survey.get("coverage_met", False))
            )
            scan_failure_reason = str(scan.get("scan_failure_reason", "") or "")
            if scan_failure_reason not in {
                "dynamic_coverage_unreachable",
                "platform_boundary_unresolved",
            }:
                scan_failure_reason = ""
            pre_action_coverage = float(
                survey.get(
                    "free_space_coverage_ratio",
                    survey.get("coverage_ratio", 0.0),
                )
                or 0.0
            )
            post_scan_directive = task_controller.decide(
                task_supervisor.TaskEvidence(
                    point=task_supervisor.DecisionPoint.POST_SCAN,
                    cycle=cycle + 1,
                    scene_epoch=clear_coordinator.scene_epoch,
                    workspace_survey_requested=bool(
                        getattr(args, "stop_after_workspace_survey", False)
                    ),
                    workspace_survey_ready=survey_ready,
                    workspace_survey_reason=str(
                        scan_failure_reason
                        or survey.get("stop_reason")
                        or "workspace_survey_incomplete"
                    ),
                    clear_verification_pending=pending_clear is not None,
                    scan_failure_reason=scan_failure_reason,
                    survey_gate_required=(
                        args.workspace_scan_policy == "dynamic_only"
                    ),
                    survey_gate_ready=survey_ready,
                    observation_only_refinement_completed=bool(
                        refinement_record.get("requested", False)
                        and refinement_record.get("performed", False)
                    ),
                    detail={"coverage": pre_action_coverage},
                )
            )
            if (
                post_scan_directive.kind
                == task_supervisor.TaskDirectiveKind.COMPLETE_WORKSPACE_SURVEY
            ):
                # This diagnostic exit reuses the normal episode finalizer so
                # timing, RGB-D belief, and offline truth audits retain exactly
                # the same schema as a complete task. It changes no NBV policy.
                # 该诊断退出复用正常回合收尾，因而计时、RGB-D 信念与
                # 离线真值审计保持相同结构；它不修改 NBV 策略。
                ok = bool(post_scan_directive.detail.get("success", False))
                info = {
                    "reason": post_scan_directive.reason,
                    "environment_survey": survey,
                    "target_finger_contacts": 0,
                    "non_target_robot_contacts": [],
                    "non_target_motion_failures": [],
                    "pushes": all_pushes,
                    "relocations": all_relocations,
                }
                shape_runner.print_stage(
                    "workspace survey result",
                    {
                        "complete": survey_ready,
                        "coverage": f"{float(survey.get('free_space_coverage_ratio', 0.0)):.3f}",
                        "views": int(survey.get("successful_dynamic_views", 0)),
                        "stop": str(survey.get("stop_reason", "-")),
                    },
                )
                break
            if (
                post_scan_directive.kind
                == task_supervisor.TaskDirectiveKind.VERIFY_CLEAR
            ):
                verification = evaluate_clear_verification(
                    pending_clear,
                    scan,
                    args,
                )
                missing_blockers = list(verification.get("missing_blockers", []))
                shape_runner.print_stage(
                    "rescan after clear",
                    {
                        "action_id": pending_clear.action_id,
                        "intent": pending_clear.intent.value,
                        "kind": pending_clear.kind,
                        "blocker": pending_clear.blocker or "-",
                        "target_points": int(len(target_points)),
                        "clutter_seen": len(scan.get("clutter", [])),
                        "missing_blockers": ",".join(missing_blockers) or "-",
                        "accepted": bool(verification["accepted"]),
                    },
                )
                if missing_blockers or bool(
                    verification.get("needs_more_evidence", False)
                ):
                    # Perform one online-only verification survey before
                    # failing. This covers both a missing blocker and an
                    # ambiguous target identity without committing the action.
                    # 缺少必须障碍或目标身份仍不确定时，失败前只执行
                    # 一次在线验证扫描，期间不提交动作状态。
                    verification_args = argparse.Namespace(**vars(args))
                    verification_args.workspace_scan_policy = "dynamic_only"
                    verification_args.max_active_views = 1
                    # Reuse a pose and clouds only from a contact-free scan in
                    # this epoch; otherwise retain the guarded recovery entry.
                    # 同场景且全程无接触才复用姿态和点云；否则走原有受保护
                    # 恢复入口，不把中止后的贴障姿态当作安全锚点。
                    verification_prior_scan = (
                        scan
                        if scan.get("scene_epoch") == clear_coordinator.scene_epoch
                        and "scan_motion_contacts" in scan
                        and not scan.get("scan_motion_contacts")
                        else None
                    )
                    verification_scan = perceive_easy_scene(
                        mujoco,
                        model,
                        data,
                        verification_args,
                        viewer=viewer,
                        scene_epoch=clear_coordinator.scene_epoch,
                        revisit_views=pending_clear.get("target_revisit_views"),
                        reacquisition_hints=pending_clear.get("blocker_reacquisition_hints"),
                        stationary_prior_scan=verification_prior_scan,
                        coverage_memory=clear_coordinator.coverage_memory,
                        bootstrap_qpose=(
                            np.asarray(data.qpos[:6], dtype=np.float64).copy()
                            if verification_prior_scan is not None
                            else None
                        ),
                    )
                    verification = evaluate_clear_verification(
                        pending_clear,
                        verification_scan,
                        args,
                    )
                    verification["bounded_refinement_attempted"] = True
                    verification["reacquisition_audit"] = {
                        "initial": scan.get("post_clear_reacquisition", {}),
                        "retry": verification_scan.get("post_clear_reacquisition", {}),
                        "initial_scan_contacts": scan.get("scan_motion_contacts", []),
                        "retry_scan_contacts": verification_scan.get("scan_motion_contacts", []),
                    }
                    if bool(verification["accepted"]):
                        scan = verification_scan
                        cloud = scan["cloud"]
                        target_pose = scan["target_pose"]
                        views = list(scan.get("views", []))
                        target_points = np.asarray(scan["target_points"], dtype=np.float64)
                        planning_target_points = np.asarray(
                            scan.get("planning_target_points", target_points),
                            dtype=np.float64,
                        )
                        visible_points = int(scan["visible_point_count"])
                        target_evidence = target_observation_ready(scan, args)
                        target_ready = bool(target_evidence["ready"])
                        target_workspace_anchored = target_workspace_anchor_ready(scan, args)
                if bool(verification["accepted"]) and not pending_clear.scene_changed:
                    stationary_names = list(
                        pending_clear.get("stationary_blocker_names", []) or []
                    )
                    scan["clutter"] = preserve_stationary_blockers_after_zero_motion(
                        list(scan.get("clutter", [])),
                        list(pending_clear.get("stationary_blockers", []) or []),
                        stationary_names,
                    )
                directive = clear_coordinator.accept_verification(
                    {
                        "action_id": pending_clear.action_id,
                        "scene_epoch": clear_coordinator.scene_epoch,
                        "observed_blockers": verification.get("observed_blockers", []),
                        "accepted": bool(verification["accepted"]),
                        "reason": verification["reason"],
                    }
                )
                require_task_transition(
                    task_controller,
                    task_supervisor.TaskEvent(
                        action=task_supervisor.TaskAction.VERIFY_CLEAR,
                        cycle=cycle + 1,
                        scene_epoch=clear_coordinator.scene_epoch,
                        action_id=pending_clear.action_id,
                        detail={
                            "accepted": bool(verification["accepted"]),
                            "reason": str(verification["reason"]),
                            "directive": directive.kind.value,
                        },
                    )
                )
                if directive.kind != clear_action_coordinator.DirectiveKind.CONTINUE:
                    info = {
                        "reason": directive.reason,
                        "clear_verification": verification,
                        "target_finger_contacts": 0,
                        "non_target_robot_contacts": [],
                        "non_target_motion_failures": [],
                        "pushes": all_pushes,
                        "relocations": all_relocations,
                    }
                    shape_runner.print_stage("failed", {"reason": info["reason"]})
                    break
                reactive_active_rescans = 0
            if (
                post_scan_directive.kind == task_supervisor.TaskDirectiveKind.FAIL
                and post_scan_directive.reason
                in {"dynamic_coverage_unreachable", "platform_boundary_unresolved"}
            ):
                info = {
                    "reason": post_scan_directive.reason,
                    "environment_survey": survey,
                    "coverage_before_first_physical_action": (
                        coverage_before_first_physical_action
                    ),
                    "target_finger_contacts": 0,
                    "non_target_robot_contacts": [],
                    "non_target_motion_failures": [],
                    "pushes": all_pushes,
                    "relocations": all_relocations,
                    "zero_motion_recoveries": clear_coordinator.zero_motion_recoveries,
                }
                shape_runner.print_stage(
                    "failed",
                    {
                        "reason": info["reason"],
                        "accounted": f"{float(survey.get('coverage_ratio', 0.0)):.3f}",
                        "required": f"{float(cfg.GLOBAL_FREE_SPACE_COVERAGE_GOAL):.3f}",
                        "fixed_fallback": "forbidden",
                        "platform_boundary": bool(
                            survey.get("platform_boundary_complete", False)
                        ),
                    },
                )
                break
            if (
                post_scan_directive.kind
                == task_supervisor.TaskDirectiveKind.RETRY_OBSERVATION
                and post_scan_directive.reason
                == "survey_retry_after_geometry_refinement"
            ):
                observation_retry_prior_scan = (
                    scan
                    if scan.get("scene_epoch") == clear_coordinator.scene_epoch
                    and "scan_motion_contacts" in scan
                    and not scan.get("scan_motion_contacts")
                    else None
                )
                observation_retry_revisit_views = []
                shape_runner.print_stage(
                    "survey retry after geometry refinement",
                    {
                        "blocker": str(refinement_record.get("blocker", "-")),
                        "scene_epoch": clear_coordinator.scene_epoch,
                        "reason": post_scan_directive.reason,
                        "action": "dynamic_survey_before_next_physical_action",
                        "retained_raw_views": len(
                            (observation_retry_prior_scan or {}).get("_raw_view_outputs", ())
                        ),
                    },
                )
                continue
            if (
                post_scan_directive.kind == task_supervisor.TaskDirectiveKind.FAIL
                and post_scan_directive.reason == "physical_action_before_survey_gate"
            ):
                info = {
                    "reason": post_scan_directive.reason,
                    "coverage_before_first_physical_action": pre_action_coverage,
                    "environment_survey": survey,
                    "target_finger_contacts": 0,
                    "non_target_robot_contacts": [],
                    "non_target_motion_failures": [],
                    "pushes": all_pushes,
                    "relocations": all_relocations,
                }
                break
            if args.workspace_scan_policy == "dynamic_only":
                if coverage_before_first_physical_action is None:
                    coverage_before_first_physical_action = pre_action_coverage
            completion_intruders = (
                push_clearance.target_workspace_blockers(
                    planning_target_points,
                    list(scan.get("clutter", [])),
                    radius=float(getattr(cfg, "TARGET_WORKSPACE_RADIUS", 0.060)),
                )
                if bool(getattr(cfg, "TARGET_WORKSPACE_CLEAR_ENABLED", False))
                and target_workspace_anchored
                else []
            )
            target_refinement_required = target_completion_refinement_required(
                scan,
                args,
                completion_intruders,
                clear_coordinator.scene_epoch,
                target_completion_refined_epochs,
            )
            # Surface-only recovery gate / 仅表面证据恢复门：
            # Before the shadow-clear branch can request another physical
            # action, consult the same configured occupancy test used by
            # the later grasp-ready gate. This prevents incomplete surface
            # coverage from pushing an object that is already outside the
            # target workspace.
            # 在阴影清障分支请求新的物理动作前，先使用后续抓取
            # 就绪门同一套配置观测占用检查。
            surface_recovery_intruders = (
                push_clearance.target_workspace_blockers(
                    planning_target_points,
                    list(scan.get("clutter", [])),
                    radius=float(getattr(cfg, "TARGET_WORKSPACE_RADIUS", 0.060)),
                )
                if bool(getattr(cfg, "TARGET_WORKSPACE_CLEAR_ENABLED", False))
                and bool(target_evidence["point_ready"])
                and not bool(target_evidence["surface_ready"])
                else []
            )
            target_surface_unresolved = bool(
                getattr(cfg, "TARGET_WORKSPACE_CLEAR_ENABLED", False)
            ) and (
                stop_surface_recovery_without_clear(
                    scan,
                    args,
                    surface_recovery_intruders,
                )
            )

            space_search = dict(scan.get("space_search", {}))
            reveal_required = bool(space_search.get("reveal_required", False))
            target_search_required = bool(
                not target_workspace_anchored or reveal_required
            )
            action_count = clear_coordinator.action_budget_used

            # Target workspace gate / 目标工作区门控：目标已经由点云定位后，
            # 先清理以它为中心的机器人能力球，然后才允许计算和执行抓取。
            workspace_intruders = (
                push_clearance.target_workspace_blockers(
                    planning_target_points,
                    list(scan.get("clutter", [])),
                    radius=float(getattr(cfg, "TARGET_WORKSPACE_RADIUS", 0.060)),
                )
                if bool(getattr(cfg, "TARGET_WORKSPACE_CLEAR_ENABLED", False))
                else []
            )
            scan["grasp_ready_target_evidence"] = target_exposure_state(
                scan,
                args,
                workspace_intruders,
            )
            direct_grasp_probe_this_cycle = direct_grasp_opportunity_ready(
                scan,
                args,
                workspace_intruders,
                clear_coordinator.scene_epoch,
                direct_grasp_attempted_epochs,
            )
            workspace_clear_required = bool(
                workspace_intruders and not direct_grasp_probe_this_cycle
            )
            post_target_directive = task_controller.decide(
                task_supervisor.TaskEvidence(
                    point=task_supervisor.DecisionPoint.POST_TARGET_ANALYSIS,
                    cycle=cycle + 1,
                    scene_epoch=clear_coordinator.scene_epoch,
                    target_refinement_required=target_refinement_required,
                    target_surface_unresolved=target_surface_unresolved,
                    target_search_required=target_search_required,
                    target_search_enabled=bool(cfg.TARGET_SEARCH_CLEAR_ENABLED),
                    workspace_clear_required=workspace_clear_required,
                    target_exposure_requested=bool(args.stop_after_target_exposed),
                    clearing_enabled=not bool(args.disable_easy_clear),
                    max_scene_actions=int(args.max_scene_actions),
                    detail={
                        "workspace_blockers": [
                            item.name for item, _ in workspace_intruders
                        ],
                        "direct_grasp_probe": direct_grasp_probe_this_cycle,
                    },
                )
            )
            if (
                post_target_directive.kind
                == task_supervisor.TaskDirectiveKind.REFINE_TARGET
            ):
                target_completion_refined_epochs.add(clear_coordinator.scene_epoch)
                (
                    observation_retry_prior_scan,
                    observation_retry_revisit_views,
                ) = target_observation_retry_context(scan)
                shape_runner.print_stage(
                    "target completion refinement",
                    {
                        "scene_epoch": clear_coordinator.scene_epoch,
                        "target_points": int(len(target_points)),
                        "required_points": int(
                            getattr(cfg, "CLUTTER_GRASP_READY_TARGET_POINTS", 700)
                        ),
                        "workspace_blockers": "-",
                        "revisit_views": len(observation_retry_revisit_views),
                        "action_budget_cost": 0,
                    },
                )
                continue
            if (
                post_target_directive.kind == task_supervisor.TaskDirectiveKind.FAIL
                and post_target_directive.reason == "target_surface_unresolved"
            ):
                info = {
                    "reason": post_target_directive.reason,
                    "target_evidence": target_evidence,
                    "target_finger_contacts": 0,
                    "non_target_robot_contacts": [],
                    "non_target_motion_failures": [],
                    "pushes": all_pushes,
                    "relocations": all_relocations,
                }
                shape_runner.print_stage(
                    "failed",
                    {
                        "reason": info["reason"],
                        "target_points": int(target_evidence["visible_target_points"]),
                        "observed_surface_ratio": (
                            f"{float(target_evidence['observed_surface_ratio']):.3f}"
                        ),
                        "workspace_radius": (
                            f"{float(getattr(cfg, 'TARGET_WORKSPACE_RADIUS', 0.060)):.3f}"
                        ),
                        "workspace_blockers": "-",
                        "action": "stop_without_physical_clear",
                    },
                )
                break
            if (
                post_target_directive.kind == task_supervisor.TaskDirectiveKind.FAIL
                and post_target_directive.reason == "target_search_exhausted"
            ):
                info = {
                    "reason": post_target_directive.reason,
                    "target_finger_contacts": 0,
                    "non_target_robot_contacts": [],
                    "non_target_motion_failures": [],
                    "pushes": all_pushes,
                    "relocations": all_relocations,
                }
                shape_runner.print_stage(
                    "failed",
                    {"reason": info["reason"], "actions": f"{action_count}/{args.max_scene_actions}"},
                )
                break
            if (
                post_target_directive.kind
                == task_supervisor.TaskDirectiveKind.SEARCH_CLEAR
            ):
                # Occluded-space recovery / 遮挡空间恢复：安全补扫耗尽后，
                # 目标完全不可见或只有不可靠的稀疏点云时，先尝试揭露空间推动。
                shape_runner.print_stage(
                    "search clear",
                    {
                        "reason": (
                            str(space_search.get("reason", "occluded_space_unresolved_after_active_views"))
                            if reveal_required
                            else "target_hidden_after_active_views"
                        ),
                        "likely_occluders": ",".join(scan.get("likely_occluders", [])) or "-",
                        "actions": f"{action_count}/{args.max_scene_actions}",
                    },
                )
                observed_occluder_order = search_clear_occluder_order(scan, args)
                search_directive = clear_coordinator.plan_search(
                    {
                        "observed_order": observed_occluder_order,
                        "forced_name": getattr(
                            args, "force_search_clear_blocker", None
                        ),
                        "recovery_budget": int(
                            getattr(cfg, "ZERO_MOTION_RECOVERY_BUDGET", 2)
                        ),
                    }
                )
                if (
                    search_directive.kind
                    == clear_action_coordinator.DirectiveKind.REFRESH_ALTERNATES
                ):
                    shape_runner.print_stage(
                        "search exploration refresh",
                        {
                            "missing_unprocessed": ",".join(
                                search_directive.blocker_order
                            ),
                            "scene_epoch": clear_coordinator.scene_epoch,
                            "policy": "dynamic_only_once_then_revisit",
                        },
                    )
                    continue
                prioritized_occluders = list(search_directive.blocker_order)
                shape_runner.print_stage(
                    "search exploration memory",
                    {
                        "observed": ",".join(observed_occluder_order) or "-",
                        "prioritized": ",".join(prioritized_occluders) or "-",
                        "completed": ",".join(
                            f"{name}:{count}"
                            for name, count in sorted(
                                clear_coordinator.completed_counts.items()
                            )
                        )
                        or "-",
                        "forced": getattr(args, "force_search_clear_blocker", None) or "-",
                    },
                )
                clear_scan = dict(scan)
                clear_scan["likely_occluders"] = prioritized_occluders
                if not prioritized_occluders:
                    info = {
                        "reason": "zero_motion_recovery_budget_exhausted",
                        "zero_motion_recoveries": clear_coordinator.zero_motion_recoveries,
                        "target_finger_contacts": 0,
                        "non_target_robot_contacts": [],
                        "non_target_motion_failures": [],
                        "pushes": all_pushes,
                        "relocations": all_relocations,
                    }
                    break
                authorize_clear_execution(
                    task_controller,
                    intent=clear_action_coordinator.ClearIntent.TARGET_SEARCH,
                    blocker_names=prioritized_occluders,
                    cycle=cycle + 1,
                )
                clear_started_at = time.perf_counter()
                acted, clear_info = execute_size_aware_clear(
                    mujoco,
                    model,
                    data,
                    clear_scan,
                    args,
                    Graspnet,
                    preferred_blocker_names=prioritized_occluders or None,
                    prefer_push=True,
                    excluded_push_edges=(
                        clear_coordinator.zero_motion_push_edge_exclusions
                    ),
                    viewer=viewer,
                )
                record_timing(
                    timings,
                    "clear_action",
                    clear_started_at,
                    episode_started_at,
                    cycle=cycle + 1,
                    mode="target_search",
                    kind=str(clear_info.get("kind", "none")),
                    outcome="ok" if acted else str(clear_info.get("reason", "failed")),
                )
                all_pushes.extend(clear_info.get("pushes", []))
                all_relocations.extend(clear_info.get("relocations", []))
                attempted_blockers = clear_attempt_blockers(clear_info)
                refinement_request = (
                    make_blocker_geometry_refinement_request(
                        scan,
                        clear_info,
                        blocker_refinement_attempts,
                    )
                    if not acted
                    else None
                )
                search_clear_history.append(
                    {
                        "cycle": cycle + 1,
                        "kind": str(clear_info.get("kind", "search_push")),
                        "blockers": attempted_blockers,
                        "scene_changed": clear_action_coordinator.clear_result_changed_scene(
                            clear_info
                        ),
                        "observed_order": observed_occluder_order,
                        "prioritized_order": prioritized_occluders,
                        "selected_blocker": str(clear_info.get("blocker", "")),
                        "selected_hypothesis_cells": next(
                            (
                                int(item.get("hypothesis_cells", 0))
                                for item in scan.get("environment_survey", {}).get(
                                    "likely_occluders",
                                    [],
                                )
                                if str(item.get("name", ""))
                                == str(clear_info.get("blocker", ""))
                            ),
                            0,
                        ),
                    }
                )
                required_observed_blockers = [
                    str(name)
                    for name in clear_info.get("group_members", [])
                    if str(name)
                ]
                target_revisit_views, target_before = prepare_target_revisit_verification(
                    scan,
                    required_observed_blockers,
                )
                shape_runner.print_stage(
                    "post-search-clear revisit plan",
                    {
                        "views": ",".join(
                            str(view["source_view_name"]) for view in target_revisit_views
                        )
                        or "-",
                        "required_blockers": ",".join(required_observed_blockers) or "-",
                        "baseline_points": int(target_before.get("count", 0)),
                    },
                )
                transition = record_clear_action_transition(
                    task_controller,
                    intent=clear_action_coordinator.ClearIntent.TARGET_SEARCH,
                    pre_scan=scan,
                    acted=acted,
                    clear_info=clear_info,
                    target_before=target_before,
                    target_revisit_views=target_revisit_views,
                    required_observed_blockers=required_observed_blockers,
                    refinement_request=refinement_request,
                    cycle=cycle + 1,
                )
                if transition.kind == clear_action_coordinator.DirectiveKind.REFINE_BLOCKER:
                    refinement_blocker = str(transition.detail["blocker"])
                    refinement_attempt_key = str(
                        transition.detail.get(
                            "attempt_key",
                            f"{refinement_blocker}@epoch_{clear_coordinator.scene_epoch}",
                        )
                    )
                    blocker_refinement_attempts[refinement_attempt_key] = (
                        blocker_refinement_attempts.get(refinement_attempt_key, 0) + 1
                    )
                    continue
                if transition.kind == clear_action_coordinator.DirectiveKind.FAIL:
                    info = {
                        "reason": transition.reason,
                        "detail": clear_info.get("detail"),
                        "target_finger_contacts": 0,
                        "non_target_robot_contacts": [],
                        "non_target_motion_failures": [],
                        "pushes": all_pushes,
                        "relocations": all_relocations,
                    }
                    shape_runner.print_stage("failed", {"reason": info["reason"]})
                    break
                if bool(transition.detail.get("scene_changed", False)):
                    blocker_refinement_records.clear()
                shape_runner.print_stage(
                    "clear transition",
                    {
                        "action_id": transition.action_id,
                        "intent": "target_search",
                        "next": transition.kind.value,
                        "scene_epoch": clear_coordinator.scene_epoch,
                    },
                )
                continue
            if (
                post_target_directive.kind == task_supervisor.TaskDirectiveKind.FAIL
                and post_target_directive.reason == "scene_action_budget_exhausted"
            ):
                info = {
                    "reason": post_target_directive.reason,
                    "target_finger_contacts": 0,
                    "non_target_robot_contacts": [],
                    "non_target_motion_failures": [],
                    "pushes": all_pushes,
                    "relocations": all_relocations,
                }
                break
            if direct_grasp_probe_this_cycle:
                direct_grasp_attempted_epochs.add(clear_coordinator.scene_epoch)
                direct_grasp_history.append(
                    {
                        "cycle": cycle + 1,
                        "scene_epoch": clear_coordinator.scene_epoch,
                        "target_points": int(len(target_points)),
                        "workspace_blockers": [
                            item.name for item, _ in workspace_intruders
                        ],
                        "status": "candidate_generation_pending",
                    }
                )
                shape_runner.print_stage(
                    "direct grasp opportunity",
                    {
                        "scene_epoch": clear_coordinator.scene_epoch,
                        "target_points": int(len(target_points)),
                        "required_points": int(
                            scan["grasp_ready_target_evidence"].get(
                                "required_target_points",
                                getattr(cfg, "CLUTTER_GRASP_READY_TARGET_POINTS", 700),
                            )
                        ),
                        "workspace_gate": "bypassed_once",
                        "workspace_blockers": ",".join(
                            item.name for item, _ in workspace_intruders
                        ),
                        "safety_preflight": "unchanged",
                    },
                )
            if (
                post_target_directive.kind
                == task_supervisor.TaskDirectiveKind.CLEAR_TARGET_WORKSPACE
            ):
                action_count = clear_coordinator.action_budget_used
                intruder_names = [item.name for item, _ in workspace_intruders]
                intruder_names = clear_coordinator.available_blockers(
                    intruder_names,
                    recovery_budget=int(
                        getattr(cfg, "ZERO_MOTION_RECOVERY_BUDGET", 2)
                    ),
                )
                workspace_center = push_clearance.target_workspace_center(planning_target_points)
                shape_runner.print_stage(
                    "target workspace blocked",
                    {
                        "center": (
                            np.round(workspace_center, 4).tolist()
                            if workspace_center is not None
                            else "unavailable"
                        ),
                        "radius": f"{float(getattr(cfg, 'TARGET_WORKSPACE_RADIUS', 0.060)):.3f}",
                        "blockers": ",".join(intruder_names),
                        "distances": ",".join(f"{distance:.3f}" for _, distance in workspace_intruders),
                        "actions": f"{action_count}/{args.max_scene_actions}",
                        "next": (
                            "grasp_corridor_short_clear"
                            if scan.get("grasp_corridor_clear_request")
                            else "push_outside_workspace"
                        ),
                    },
                )
                if not intruder_names:
                    info = {
                        "reason": "zero_motion_recovery_budget_exhausted",
                        "zero_motion_recoveries": clear_coordinator.zero_motion_recoveries,
                        "workspace_radius": float(getattr(cfg, "TARGET_WORKSPACE_RADIUS", 0.060)),
                        "workspace_blockers": [item.name for item, _ in workspace_intruders],
                        "target_finger_contacts": 0,
                        "non_target_robot_contacts": [],
                        "non_target_motion_failures": [],
                        "pushes": all_pushes,
                        "relocations": all_relocations,
                    }
                    break
                workspace_radius = float(
                    getattr(cfg, "TARGET_WORKSPACE_RADIUS", 0.060)
                )
                if workspace_residual_refinement_required(
                    workspace_intruders,
                    workspace_radius=workspace_radius,
                    actions_used=action_count,
                    action_limit=int(args.max_scene_actions),
                    scene_epoch=clear_coordinator.scene_epoch,
                    attempted_epochs=workspace_residual_refined_epochs,
                ):
                    workspace_residual_refined_epochs.add(
                        clear_coordinator.scene_epoch
                    )
                    (
                        observation_retry_prior_scan,
                        observation_retry_revisit_views,
                    ) = target_observation_retry_context(
                        scan,
                        intruder_names,
                    )
                    residuals = [
                        max(0.0, workspace_radius - float(distance))
                        for _, distance in workspace_intruders
                    ]
                    shape_runner.print_stage(
                        "target workspace residual refinement",
                        {
                            "scene_epoch": clear_coordinator.scene_epoch,
                            "max_residual": f"{max(residuals, default=0.0):.4f}",
                            "margin": f"{float(getattr(cfg, 'TARGET_WORKSPACE_RESIDUAL_RESCAN_MARGIN', 0.0025)):.4f}",
                            "revisit_views": len(observation_retry_revisit_views),
                            "action_budget_cost": 0,
                        },
                    )
                    continue
                if args.disable_easy_clear or action_count >= int(args.max_scene_actions):
                    info = {
                        "reason": "target_workspace_not_clear",
                        "workspace_radius": float(getattr(cfg, "TARGET_WORKSPACE_RADIUS", 0.060)),
                        "workspace_blockers": intruder_names,
                        "target_finger_contacts": 0,
                        "non_target_robot_contacts": [],
                        "non_target_motion_failures": [],
                        "pushes": all_pushes,
                        "relocations": all_relocations,
                    }
                    break
                target_revisit_views, target_before = prepare_target_revisit_verification(scan)
                shape_runner.print_stage(
                    "post-clear revisit plan",
                    {
                        "views": ",".join(
                            str(view["source_view_name"]) for view in target_revisit_views
                        )
                        or "-",
                        "baseline_points": int(target_before.get("count", 0)),
                        "max_views": int(getattr(cfg, "POST_CLEAR_REVISIT_MAX_VIEWS", 3)),
                    },
                )
                authorize_clear_execution(
                    task_controller,
                    intent=clear_action_coordinator.ClearIntent.TARGET_WORKSPACE,
                    blocker_names=intruder_names,
                    cycle=cycle + 1,
                )
                clear_started_at = time.perf_counter()
                acted, clear_info = execute_size_aware_clear(
                    mujoco,
                    model,
                    data,
                    scan,
                    args,
                    Graspnet,
                    preferred_blocker_names=intruder_names,
                    prefer_push=bool(getattr(cfg, "TARGET_WORKSPACE_PUSH_FIRST", True)),
                    excluded_push_edges=(
                        clear_coordinator.zero_motion_push_edge_exclusions
                    ),
                    viewer=viewer,
                )
                record_timing(
                    timings,
                    "clear_action",
                    clear_started_at,
                    episode_started_at,
                    cycle=cycle + 1,
                    mode="target_workspace",
                    kind=str(clear_info.get("kind", "none")),
                    outcome="ok" if acted else str(clear_info.get("reason", "failed")),
                )
                all_pushes.extend(clear_info.get("pushes", []))
                all_relocations.extend(clear_info.get("relocations", []))
                refinement_request = (
                    make_blocker_geometry_refinement_request(
                        scan,
                        clear_info,
                        blocker_refinement_attempts,
                    )
                    if not acted
                    else None
                )
                transition = record_clear_action_transition(
                    task_controller,
                    intent=clear_action_coordinator.ClearIntent.TARGET_WORKSPACE,
                    pre_scan=scan,
                    acted=acted,
                    clear_info=clear_info,
                    target_before=target_before,
                    target_before_full=observed_target_summary(scan),
                    target_revisit_views=target_revisit_views,
                    refinement_request=refinement_request,
                    cycle=cycle + 1,
                )
                if transition.kind == clear_action_coordinator.DirectiveKind.REFINE_BLOCKER:
                    refinement_blocker = str(transition.detail["blocker"])
                    refinement_attempt_key = str(
                        transition.detail.get(
                            "attempt_key",
                            f"{refinement_blocker}@epoch_{clear_coordinator.scene_epoch}",
                        )
                    )
                    blocker_refinement_attempts[refinement_attempt_key] = (
                        blocker_refinement_attempts.get(refinement_attempt_key, 0) + 1
                    )
                    continue
                if transition.kind == clear_action_coordinator.DirectiveKind.FAIL:
                    info = {
                        "reason": transition.reason,
                        "detail": clear_info.get("detail"),
                        "workspace_radius": float(
                            getattr(cfg, "TARGET_WORKSPACE_RADIUS", 0.060)
                        ),
                        "workspace_blockers": intruder_names,
                        "target_finger_contacts": 0,
                        "non_target_robot_contacts": [],
                        "non_target_motion_failures": [],
                        "pushes": all_pushes,
                        "relocations": all_relocations,
                    }
                    break
                if bool(transition.detail.get("scene_changed", False)):
                    blocker_refinement_records.clear()
                reactive_active_rescans = 0
                continue
            if (
                post_target_directive.kind
                == task_supervisor.TaskDirectiveKind.COMPLETE_TARGET_EXPOSURE
            ):
                exposure = target_exposure_state(scan, args, workspace_intruders)
                shape_runner.print_stage(
                    "target exposure audit",
                    {
                        "exposed": exposure["exposed"],
                        "target_points": exposure["visible_target_points"],
                        "surface_ratio": f"{exposure['observed_surface_ratio']:.3f}",
                        "required_surface_ratio": f"{exposure['required_surface_ratio']:.3f}",
                        "workspace_clear": exposure["workspace_clear"],
                        "workspace_radius": f"{exposure['workspace_radius']:.3f}",
                        "reason": exposure["reason"],
                    },
                )
                ok = bool(exposure["exposed"])
                info = {
                    "reason": (
                        "grasp_ready"
                        if ok
                        else "target_exposure_incomplete"
                    ),
                    "exposure_only": True,
                    "target_exposure": exposure,
                    "target_finger_contacts": 0,
                    "non_target_robot_contacts": [],
                    "non_target_motion_failures": [],
                    "pushes": all_pushes,
                    "relocations": all_relocations,
                }
                break
            if (
                post_target_directive.kind
                != task_supervisor.TaskDirectiveKind.ASSESS_GRASP
            ):
                info = {
                    "reason": "unexpected_task_directive",
                    "directive": post_target_directive.kind.value,
                    "target_finger_contacts": 0,
                    "non_target_robot_contacts": [],
                    "non_target_motion_failures": [],
                    "pushes": all_pushes,
                    "relocations": all_relocations,
                }
                break
            if viewer is not None:
                eval_shapes.sync_viewer(
                    viewer,
                    mujoco,
                    lambda: shape_runner.observe_overlay(
                        target_points,
                        "compute candidates",
                        bridge.camera_frustum_world(mujoco, model, data),
                    ),
                    data,
                )
            shape_runner.print_stage(
                "compute candidates",
                {
                    "visible_points": visible_points,
                    "planning_points": int(len(planning_target_points)),
                    "pushes": len(all_pushes),
                },
            )
            require_task_transition(
                task_controller,
                task_supervisor.TaskEvent(
                    action=task_supervisor.TaskAction.ASSESS_GRASP,
                    cycle=cycle + 1,
                    scene_epoch=clear_coordinator.scene_epoch,
                    target_visible=bool(len(target_points)),
                    grasp_ready=bool(target_ready),
                    detail={
                        "visible_points": int(visible_points),
                        "planning_points": int(len(planning_target_points)),
                    },
                )
            )
            # Stage 5 / 阶段 5：从真实可见目标点云生成候选，再用规划点云
            # 进行 IK、占用通道和夹持稳定性排序。
            inference_started_at = time.perf_counter()
            model_loaded_this_cycle = Graspnet is None
            if Graspnet is None:
                _, Graspnet = bridge.load_thinkgrasp(args.thinkgrasp_root)
            graspnet_fallback_reason = None
            try:
                poses = shape_runner.graspnet_candidates(
                    Graspnet,
                    cloud,
                    target_pose,
                    args.thinkgrasp_root,
                )
            except RuntimeError as error:
                if not recoverable_graspnet_runtime_error(error):
                    raise
                poses = []
                graspnet_fallback_reason = "pointnet2_cpu_backend_unsupported"
                shape_runner.print_stage(
                    "graspnet fallback",
                    {
                        "reason": graspnet_fallback_reason,
                        "source": "target_cloud_axes",
                    },
                )
            record_timing(
                timings,
                "graspnet_inference",
                inference_started_at,
                episode_started_at,
                cycle=cycle + 1,
                model_loaded=model_loaded_this_cycle,
                generated_candidates=len(poses),
            )
            choice = None
            if not poses:
                info = {
                    "reason": graspnet_fallback_reason or "graspnet_produced_no_candidates",
                    "target_finger_contacts": 0,
                    "non_target_robot_contacts": [],
                    "non_target_motion_failures": [],
                    "pushes": all_pushes,
                }
                shape_runner.print_stage("warning", {"reason": info["reason"]})
                if (
                    not direct_grasp_probe_this_cycle
                    and args.selection_mode == "geometric"
                    and getattr(args, "geometric_axis_fallback", True)
                ):
                    choice = select_candidate_with_easy_constraints(
                        mujoco,
                        model,
                        data,
                        [],
                        planning_target_points,
                        scan,
                        args,
                    )
            else:
                shape_runner.print_stage(
                    "select best",
                    {"generated_candidates": len(poses), "search_candidates": args.search_candidates},
                )
                selection_started_at = time.perf_counter()
                choice = select_candidate_with_easy_constraints(mujoco, model, data, poses, planning_target_points, scan, args)
                record_timing(
                    timings,
                    "candidate_selection",
                    selection_started_at,
                    episode_started_at,
                    cycle=cycle + 1,
                    searched_candidates=(
                        len(poses)
                        if int(args.search_candidates) <= 0
                        else min(len(poses), int(args.search_candidates))
                    ),
                    selected="none" if choice is None else int(choice.index),
                )
            if direct_grasp_probe_this_cycle:
                direct_grasp_history[-1].update(
                    {
                        "graspnet_candidates": int(len(poses)),
                        "candidate_selected": choice is not None,
                        "candidate_index": (
                            None if choice is None else int(choice.index)
                        ),
                        "candidate_source": (
                            None
                            if choice is None
                            else str(getattr(choice, "source", "graspnet"))
                        ),
                        "graspnet_fallback_reason": graspnet_fallback_reason,
                    }
                )
            corridor_request: dict[str, object] = {}
            if choice is not None:
                # Grasp execution / 抓取执行：有界重试不稳定候选，并记录每次尝试
                # 的接触、障碍运动和抬升结果。
                print_summary(case_name, xml_path, args.perception, visible_points, len(poses), choice)
                context = (
                    shape_runner.overlay_context(case_name, args, visible_points, len(poses), choice, planning_target_points, cloud, views)
                    if args.enhanced_gui
                    else None
                )
                status_callback = shape_runner.print_stage if args.enhanced_gui else None
                attempt_started_at = time.perf_counter()
                require_task_transition(
                    task_controller,
                    task_supervisor.TaskEvent(
                        action=task_supervisor.TaskAction.EXECUTE_GRASP,
                        cycle=cycle + 1,
                        scene_epoch=clear_coordinator.scene_epoch,
                        target_visible=bool(len(target_points)),
                        grasp_ready=bool(target_ready),
                        detail={
                            "candidate": int(choice.index),
                            "source": str(getattr(choice, "source", "graspnet")),
                        },
                    )
                )
                ok, info = attempt_candidate_with_easy_constraints(
                    mujoco,
                    model,
                    data,
                    choice.pose,
                    planning_target_points,
                    args,
                    choice.jaw,
                    overlay_context=context,
                    status_callback=status_callback,
                    viewer=viewer,
                    hold_seconds=args.hold_seconds,
                    grasp_param_options=[
                        (
                            float(getattr(choice, "easy_grasp_gap", args.grasp_gap)),
                            float(getattr(choice, "easy_grasp_z_bias", args.grasp_z_bias)),
                        )
                    ],
                    allow_alternative_jaws=args.selection_mode != "geometric",
                    obstacle_occupancies=tuple(
                        item.occupancy
                        for item in scan.get("clutter", [])
                        if getattr(item, "occupancy", None) is not None
                    ),
                )
                require_task_transition(
                    task_controller,
                    task_supervisor.TaskEvent(
                        action=task_supervisor.TaskAction.VERIFY_LIFT,
                        cycle=cycle + 1,
                        scene_epoch=clear_coordinator.scene_epoch,
                        stable_lift=bool(
                            ok and str(info.get("reason", "")) == "stable_lift"
                        ),
                        detail={
                            "candidate": int(choice.index),
                            "success": bool(ok),
                            "reason": str(info.get("reason", "")),
                        },
                    )
                )
                attempt_wall_time = record_timing(
                    timings,
                    "grasp_attempt",
                    attempt_started_at,
                    episode_started_at,
                    cycle=cycle + 1,
                    attempt=grasp_attempts + 1,
                    candidate=int(choice.index),
                    outcome="success" if ok else str(info.get("reason", "failed")),
                )
                info["pushes"] = all_pushes
                info["relocations"] = all_relocations
                grasp_attempts += 1
                attempt_record = {
                    "attempt": grasp_attempts,
                    "candidate": int(choice.index),
                    "candidate_source": str(getattr(choice, "source", "graspnet")),
                    "success": bool(ok),
                    "reason": str(info.get("reason", "")),
                    "collision_stage": info.get("collision_stage"),
                    "preclose_contacts": list(info.get("preclose_contacts", []) or []),
                    "preclose_clutter_contacts": list(info.get("preclose_clutter_contacts", []) or []),
                    "close_contacts": list(info.get("close_contacts", []) or []),
                    "final_contacts": list(info.get("final_contacts", []) or []),
                    "non_target_robot_contacts": list(info.get("non_target_robot_contacts", []) or []),
                    "non_target_robot_contacts_all": list(info.get("non_target_robot_contacts_all", []) or []),
                    "tolerated_non_target_robot_contacts": list(
                        info.get("tolerated_non_target_robot_contacts", []) or []
                    ),
                    "non_target_motion_failures": list(info.get("non_target_motion_failures", []) or []),
                    "clutter_before_positions": dict(info.get("clutter_before_positions", {}) or {}),
                    "clutter_after_positions": dict(info.get("clutter_after_positions", {}) or {}),
                    "execution_clutter_events": list(info.get("execution_clutter_events", []) or []),
                    "execution_clutter_peak_motion": list(
                        info.get("execution_clutter_peak_motion", []) or []
                    ),
                    "target_finger_contacts": int(info.get("target_finger_contacts", 0) or 0),
                    "lift_delta": float(info.get("lift_delta", 0.0) or 0.0),
                    "required_lift": float(info.get("required_lift", 0.0) or 0.0),
                    "reached_close": "close_gripper_q" in info,
                    "preflight_reason": info.get("preflight_reason"),
                    "wall_time_s": float(attempt_wall_time),
                }
                episode_attempts.append(attempt_record)
                if direct_grasp_probe_this_cycle:
                    direct_grasp_history[-1].update(
                        {
                            "status": "success" if ok else "attempt_failed",
                            "reason": str(info.get("reason", "")),
                            "grasp_attempt": grasp_attempts,
                        }
                    )
                if attempt_record["non_target_robot_contacts_all"] or attempt_record["non_target_motion_failures"]:
                    shape_runner.print_stage(
                        "attempt safety audit",
                        {
                            "attempt": grasp_attempts,
                            "contacts": len(attempt_record["non_target_robot_contacts_all"]),
                            "motion": len(attempt_record["non_target_motion_failures"]),
                            "motion_detail": json.dumps(
                                attempt_record["non_target_motion_failures"],
                                separators=(",", ":"),
                            ),
                            "first_event": json.dumps(
                                attempt_record["execution_clutter_events"][:1],
                                separators=(",", ":"),
                            ),
                            "peak_stage": (
                                attempt_record["execution_clutter_peak_motion"][0].get("stage", "-")
                                if attempt_record["execution_clutter_peak_motion"]
                                else "-"
                            ),
                        },
                    )
                reason = str(info.get("reason", ""))
                if not ok:
                    shape_runner.print_stage(
                        "attempt failed",
                        {
                            "reason": info.get("reason"),
                            "non_target_contacts": len(info.get("non_target_robot_contacts", [])),
                            "non_target_motion": len(info.get("non_target_motion_failures", [])),
                            "lift_delta": f"{float(info.get('lift_delta', 0.0)):.4f}",
                            "required_lift": f"{float(info.get('required_lift', 0.0)):.4f}",
                            "min_z": f"{float(info.get('min_z', info.get('final_z', 0.0))):.4f}",
                        },
                    )
                if not ok and direct_grasp_probe_this_cycle:
                    shape_runner.print_stage(
                        "direct grasp opportunity result",
                        {
                            "outcome": "attempt_failed",
                            "reason": reason,
                            "next": "workspace_clear",
                        },
                    )
                if not ok and reason in {"dropped_or_not_lifted", "no_grasp_contact"}:
                    postclose_failures += 1
                if not ok and reason in {
                    "dropped_or_not_lifted",
                    "no_grasp_contact",
                    "preclose_collision",
                }:
                    failed_candidate_signatures.append(candidate_signature(choice))
            else:
                info = {
                    "reason": "no_candidate_satisfied_non_target_constraints",
                    "target_finger_contacts": 0,
                    "non_target_robot_contacts": [],
                    "non_target_motion_failures": [],
                    "pushes": all_pushes,
                }
                # Candidate rejection made no physical change. Both grasp
                # entry paths retain the same evidence; the next observation
                # validates its epoch and contact history before using it.
                # 候选被拒尚未产生物理动作；两种抓取入口共用旧观测，
                # 下一轮使用前统一检查场景 epoch 和接触记录。
                (
                    observation_retry_prior_scan,
                    observation_retry_revisit_views,
                ) = target_observation_retry_context(scan)
                if direct_grasp_probe_this_cycle:
                    latest_selection = (
                        args.grasp_candidate_diagnostics_history[-1]
                        if args.grasp_candidate_diagnostics_history
                        else {}
                    )
                    corridor_request = bounded_grasp_corridor_clear_request(
                        latest_selection,
                        grasp_corridor_short_clear_actions,
                    )
                    direct_grasp_history[-1].update(
                        {
                            "status": (
                                "grasp_corridor_clear_pending"
                                if corridor_request
                                else "no_safe_candidate"
                            ),
                            "reason": info["reason"],
                            "grasp_corridor_clear_request": corridor_request,
                        }
                    )
                    if corridor_request:
                        scan["grasp_corridor_clear_request"] = corridor_request
                        grasp_corridor_short_clear_actions += 1
                        grasp_corridor_short_clear_history.append(
                            {
                                "cycle": cycle + 1,
                                "scene_epoch": clear_coordinator.scene_epoch,
                                **corridor_request,
                                "status": "planning",
                            }
                        )
                        direct_grasp_probe_this_cycle = False
                        shape_runner.print_stage(
                            "grasp corridor clear",
                            {
                                "blocker": corridor_request.get("blocker", "-"),
                                "candidate": corridor_request.get(
                                    "candidate_index", "-"
                                ),
                                "blocking_geom": corridor_request.get(
                                    "blocking_geom", "-"
                                ),
                                "max_push": f"{float(getattr(cfg, 'GRASP_CORRIDOR_SHORT_CLEAR_MAX_PUSH', 0.025)):.3f}",
                                "next": "guarded_short_push_then_rescan",
                            },
                        )
                    else:
                        direct_grasp_history[-1].update(
                            {
                                "retained_target_points": int(len(target_points)),
                                "retry_revisit_views": [
                                    str(view.get("source_view_name", "unknown"))
                                    for view in observation_retry_revisit_views
                                ],
                                "stationary_evidence_retained": True,
                            }
                        )
                        shape_runner.print_stage(
                            "direct grasp opportunity result",
                            {
                                "outcome": "no_safe_candidate",
                                "reason": info["reason"],
                                "next": "revisit_target_views_then_workspace_clear",
                                "retained_target_points": int(len(target_points)),
                                "revisit_views": len(observation_retry_revisit_views),
                            },
                        )
            post_grasp_directive = task_controller.decide(
                task_supervisor.TaskEvidence(
                    point=task_supervisor.DecisionPoint.POST_GRASP,
                    cycle=cycle + 1,
                    scene_epoch=clear_coordinator.scene_epoch,
                    grasp_success=bool(ok),
                    direct_grasp_probe=bool(direct_grasp_probe_this_cycle),
                    corridor_clear_requested=bool(corridor_request),
                    clearing_enabled=not bool(args.disable_easy_clear),
                    max_scene_actions=int(args.max_scene_actions),
                    grasp_attempts=int(grasp_attempts),
                    max_grasp_attempts=int(args.max_grasp_attempts),
                    postclose_failures=int(postclose_failures),
                    max_postclose_failures=int(args.max_postclose_failures),
                    active_view_planning=bool(args.active_view_planning),
                    reactive_rescans=int(reactive_active_rescans),
                    grasp_corridor_present=bool(
                        scan.get("grasp_corridor_clear_request")
                    ),
                    non_target_interference=bool(
                        info.get("non_target_robot_contacts")
                        or info.get("non_target_motion_failures")
                    ),
                    failure_reason=str(info.get("reason", "grasp_failed")),
                )
            )
            if (
                post_grasp_directive.kind
                == task_supervisor.TaskDirectiveKind.COMPLETE_TASK
            ):
                break
            if (
                post_grasp_directive.kind
                == task_supervisor.TaskDirectiveKind.RETRY_GRASP
            ):
                shape_runner.print_stage(
                    "retry grasp candidate",
                    {
                        "reason": info.get("reason"),
                        "attempts": f"{grasp_attempts}/{args.max_grasp_attempts}",
                        "excluded_candidates": len(failed_candidate_signatures),
                    },
                )
                continue
            if (
                post_grasp_directive.kind
                == task_supervisor.TaskDirectiveKind.RETRY_OBSERVATION
            ):
                if post_grasp_directive.reason == "reactive_rescan_before_clear":
                    reactive_active_rescans += 1
                    shape_runner.print_stage(
                        "reactive active rescan",
                        {
                            "reason": info.get("reason"),
                            "attempt": reactive_active_rescans,
                            "action": "rescan_before_clear",
                            "stationary_context_pending": observation_retry_prior_scan is not None,
                        },
                    )
                continue
            if post_grasp_directive.kind == task_supervisor.TaskDirectiveKind.FAIL:
                shape_runner.print_stage(
                    "failed",
                    {"reason": info.get("reason"), "pushes": len(all_pushes)},
                )
                break
            if (
                post_grasp_directive.kind
                != task_supervisor.TaskDirectiveKind.REACTIVE_CLEAR
            ):
                info = {
                    "reason": "unexpected_task_directive",
                    "directive": post_grasp_directive.kind.value,
                    "target_finger_contacts": 0,
                    "non_target_robot_contacts": [],
                    "non_target_motion_failures": [],
                    "pushes": all_pushes,
                    "relocations": all_relocations,
                }
                break
            blockers = list(scan.get("grasp_blockers", []))
            corridor_blocker = str(
                dict(scan.get("grasp_corridor_clear_request", {}) or {}).get(
                    "blocker", ""
                )
            )
            if corridor_blocker:
                blockers = [
                    item
                    for item in scan.get("clutter", [])
                    if item.name == corridor_blocker
                ]
            # Stage 6 / 阶段 6：抓取仍不安全时，在场景动作预算内整理一个阻挡物，
            # 随后回到阶段 4 重新扫描，不沿用清障前的抓取候选。
            shape_runner.print_stage(
                "reactive clear",
                {
                    "reason": info.get("reason"),
                    "blocker": blockers[0].name if blockers else "-",
                    "actions": f"{clear_coordinator.action_budget_used}/{args.max_scene_actions}",
                },
            )
            target_revisit_views, target_before = prepare_target_revisit_verification(scan)
            shape_runner.print_stage(
                "post-clear revisit plan",
                {
                    "views": ",".join(
                        str(view["source_view_name"]) for view in target_revisit_views
                    )
                    or "-",
                    "baseline_points": int(target_before.get("count", 0)),
                    "max_views": int(getattr(cfg, "POST_CLEAR_REVISIT_MAX_VIEWS", 3)),
                },
            )
            action_count = clear_coordinator.action_budget_used
            if action_count >= int(args.max_scene_actions):
                info = {
                    "reason": "scene_action_budget_exhausted",
                    "target_finger_contacts": 0,
                    "non_target_robot_contacts": [],
                    "non_target_motion_failures": [],
                    "pushes": all_pushes,
                    "relocations": all_relocations,
                }
                break
            reactive_names = clear_coordinator.available_blockers(
                [item.name for item in blockers],
                recovery_budget=int(
                    getattr(cfg, "ZERO_MOTION_RECOVERY_BUDGET", 2)
                ),
            )
            if blockers and not reactive_names:
                info = {
                    "reason": "zero_motion_recovery_budget_exhausted",
                    "zero_motion_recoveries": clear_coordinator.zero_motion_recoveries,
                    "target_finger_contacts": 0,
                    "non_target_robot_contacts": [],
                    "non_target_motion_failures": [],
                    "pushes": all_pushes,
                    "relocations": all_relocations,
                }
                break
            authorize_clear_execution(
                task_controller,
                intent=clear_action_coordinator.ClearIntent.REACTIVE,
                blocker_names=reactive_names or [item.name for item in blockers],
                cycle=cycle + 1,
            )
            clear_started_at = time.perf_counter()
            acted, clear_info = execute_size_aware_clear(
                mujoco,
                model,
                data,
                scan,
                args,
                Graspnet,
                preferred_blocker_names=reactive_names or None,
                excluded_push_edges=(
                    clear_coordinator.zero_motion_push_edge_exclusions
                ),
                viewer=viewer,
            )
            if scan.get("grasp_corridor_clear_request") and grasp_corridor_short_clear_history:
                grasp_corridor_short_clear_history[-1].update(
                    {
                        "status": "executed" if acted else "unavailable",
                        "acted": bool(acted),
                        "result_reason": clear_info.get("reason"),
                        "result_kind": clear_info.get("kind"),
                        "result_strategy": clear_info.get("strategy"),
                        "planned_pushes": len(clear_info.get("pushes", [])),
                    }
                )
            record_timing(
                timings,
                "clear_action",
                clear_started_at,
                episode_started_at,
                cycle=cycle + 1,
                mode="reactive",
                kind=str(clear_info.get("kind", "none")),
                outcome="ok" if acted else str(clear_info.get("reason", "failed")),
            )
            all_pushes.extend(clear_info.get("pushes", []))
            all_relocations.extend(clear_info.get("relocations", []))
            refinement_request = (
                make_blocker_geometry_refinement_request(
                    scan,
                    clear_info,
                    blocker_refinement_attempts,
                )
                if not acted
                else None
            )
            transition = record_clear_action_transition(
                task_controller,
                intent=clear_action_coordinator.ClearIntent.REACTIVE,
                pre_scan=scan,
                acted=acted,
                clear_info=clear_info,
                target_before=target_before,
                target_before_full=observed_target_summary(scan),
                target_revisit_views=target_revisit_views,
                refinement_request=refinement_request,
                cycle=cycle + 1,
            )
            if transition.kind == clear_action_coordinator.DirectiveKind.REFINE_BLOCKER:
                refinement_blocker = str(transition.detail["blocker"])
                refinement_attempt_key = str(
                    transition.detail.get(
                        "attempt_key",
                        f"{refinement_blocker}@epoch_{clear_coordinator.scene_epoch}",
                    )
                )
                blocker_refinement_attempts[refinement_attempt_key] = (
                    blocker_refinement_attempts.get(refinement_attempt_key, 0) + 1
                )
                continue
            if transition.kind == clear_action_coordinator.DirectiveKind.FAIL:
                info = {
                    "reason": transition.reason,
                    "detail": clear_info.get("detail"),
                    "target_finger_contacts": 0,
                    "non_target_robot_contacts": [],
                    "non_target_motion_failures": [],
                    "pushes": all_pushes,
                    "relocations": all_relocations,
                }
                shape_runner.print_stage(
                    "failed",
                    {"reason": info["reason"], "pushes": len(all_pushes), "relocations": len(all_relocations)},
                )
                break
            if bool(transition.detail.get("scene_changed", False)):
                blocker_refinement_records.clear()
            reactive_active_rescans = 0
    except TemporalTransitionRejected as error:
        transition = error.transition
        ok = False
        info = {
            "reason": "temporal_transition_rejected",
            "temporal_violations": list(transition.violations),
            "temporal_previous_state": transition.previous_state.value,
            "temporal_current_state": transition.current_state.value,
            "target_finger_contacts": 0,
            "non_target_robot_contacts": [],
            "non_target_motion_failures": [],
            "pushes": all_pushes if "all_pushes" in locals() else [],
            "relocations": (
                all_relocations if "all_relocations" in locals() else []
            ),
        }
        shape_runner.print_stage(
            "failed",
            {
                "reason": info["reason"],
                "state": transition.previous_state.value,
                "violations": ",".join(transition.violations) or "unknown",
            },
        )
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted; closing viewer")
    finally:
        viewer_close_started_at = time.perf_counter()
        shape_runner.set_stage_listener(None)
        if viewer_cm is not None:
            try:
                viewer_cm.__exit__(None, None, None)
                # ``launch_passive`` owns a daemon GLFW thread. Let native
                # teardown finish before Python begins unloading shared
                # libraries; otherwise some Linux/GLFW combinations can
                # segfault after the episode has already completed.
                # 被动 viewer 的 GLFW 清理发生在后台线程。这里短暂等待原生
                # 清理结束，避免任务已经完成后在 Python 退出阶段段错误。
                time.sleep(float(cfg.GUI_CLOSE_SETTLE_SECONDS))
            except KeyboardInterrupt:
                interrupted = True
            except Exception as exc:
                print(f"viewer close warning: {exc}")
        elif recorder is not None:
            recorder.close()
            print(f"recorded media={recorder.path}")
        record_timing(
            timings,
            "viewer_close",
            viewer_close_started_at,
            episode_started_at,
            backend="record" if recorder is not None else ("gui" if viewer_cm is not None else "none"),
        )

    if interrupted:
        require_task_transition(
            task_controller,
            task_supervisor.TaskEvent(
                action=task_supervisor.TaskAction.TERMINATE_FAILURE,
                cycle=(cycle + 1) if "cycle" in locals() else 0,
                scene_epoch=(
                    clear_coordinator.scene_epoch
                    if "clear_coordinator" in locals()
                    else 0
                ),
                failure_reason="interrupted",
            )
        )
        record_timing(
            timings,
            "episode_total",
            episode_started_at,
            episode_started_at,
            outcome="interrupted",
        )
        return 130
    # Stage 7 / 阶段 7：对整个回合而非仅最后一次尝试执行非目标安全审计，
    # 然后写出机器可读 JSON 和稳定的终端摘要。
    safety = episode_safety_summary(episode_attempts if "episode_attempts" in locals() else [])
    info["episode_attempts"] = episode_attempts if "episode_attempts" in locals() else []
    info["search_exploration_memory"] = {
        "enabled": bool(getattr(cfg, "SEARCH_CLEAR_EXPLORATION_MEMORY_ENABLED", False)),
        "completed_counts": (
            dict(clear_coordinator.completed_counts)
            if "clear_coordinator" in locals()
            else {}
        ),
        "history": search_clear_history if "search_clear_history" in locals() else [],
    }
    info["clear_action_coordinator"] = (
        clear_coordinator.to_json()
        if "clear_coordinator" in locals()
        else {}
    )
    info["environment_survey"] = (
        dict(scan.get("environment_survey", {}) or {})
        if "scan" in locals()
        else {}
    )
    info["nbv_backend"] = (
        str(scan.get("nbv_backend", getattr(args, "nbv_backend", cfg.NBV_BACKEND)))
        if "scan" in locals()
        else str(getattr(args, "nbv_backend", cfg.NBV_BACKEND))
    )
    info["active_view_search"] = (
        dict(scan.get("active_view_search", {}) or {})
        if "scan" in locals()
        else {}
    )
    info["blocker_geometry_refinement"] = {
        "attempts": (
            {
                blocker_name: sum(
                    int(count)
                    for attempt_key, count in blocker_refinement_attempts.items()
                    if str(attempt_key).split("@epoch_", 1)[0] == blocker_name
                )
                for blocker_name in sorted(
                    {
                        str(attempt_key).split("@epoch_", 1)[0]
                        for attempt_key in blocker_refinement_attempts
                    }
                )
            }
            if "blocker_refinement_attempts" in locals()
            else {}
        ),
        "attempts_by_epoch": (
            dict(blocker_refinement_attempts)
            if "blocker_refinement_attempts" in locals()
            else {}
        ),
        "history": (
            blocker_refinement_history
            if "blocker_refinement_history" in locals()
            else []
        ),
    }
    info["offline_observed_obb_audit"] = (
        offline_obb_audit_history
        if "offline_obb_audit_history" in locals()
        else []
    )
    info["offline_platform_boundary_audit"] = (
        offline_platform_boundary_audit_history
        if "offline_platform_boundary_audit_history" in locals()
        else []
    )
    info["path_safety_observation"] = (
        dict(scan.get("path_safety_observation", {}) or {})
        if "scan" in locals()
        else {}
    )
    info["coverage_before_first_physical_action"] = (
        coverage_before_first_physical_action
        if "coverage_before_first_physical_action" in locals()
        else None
    )
    info["zero_motion_recoveries"] = (
        int(clear_coordinator.zero_motion_recoveries)
        if "clear_coordinator" in locals()
        else 0
    )
    info["clear_action_count"] = scene_action_count(
        all_pushes if "all_pushes" in locals() else [],
        all_relocations if "all_relocations" in locals() else [],
    )
    info["grasp_ready_evidence"] = (
        dict(scan.get("grasp_ready_target_evidence", {}) or {})
        if "scan" in locals()
        else {}
    )
    info["grasp_candidate_selection"] = {
        "history": (
            list(getattr(args, "grasp_candidate_diagnostics_history", []))
            if "args" in locals()
            else []
        )
    }
    info["direct_grasp_before_workspace_clear"] = {
        "enabled": bool(
            getattr(cfg, "DIRECT_GRASP_BEFORE_WORKSPACE_CLEAR_ENABLED", False)
        ),
        "history": (
            direct_grasp_history if "direct_grasp_history" in locals() else []
        ),
    }
    info["grasp_corridor_short_clear"] = {
        "enabled": bool(
            getattr(cfg, "GRASP_CORRIDOR_SHORT_CLEAR_ENABLED", False)
        ),
        "max_push": float(
            getattr(cfg, "GRASP_CORRIDOR_SHORT_CLEAR_MAX_PUSH", 0.025)
        ),
        "history": (
            grasp_corridor_short_clear_history
            if "grasp_corridor_short_clear_history" in locals()
            else []
        ),
    }
    info["episode_object_motion"] = episode_object_motion_summary(
        all_pushes if "all_pushes" in locals() else []
    )
    close_attempts = sum(bool(attempt.get("reached_close")) for attempt in info["episode_attempts"])
    info["episode_close_attempts"] = int(close_attempts)
    info["episode_non_target_robot_contacts"] = safety["non_target_robot_contacts"]
    info["episode_non_target_robot_contacts_all"] = safety["non_target_robot_contacts_all"]
    info["episode_non_target_motion_failures"] = safety["non_target_motion_failures"]
    info["episode_max_non_target_displacement"] = safety["max_non_target_displacement"]
    info["episode_max_non_target_lift"] = safety["max_non_target_lift"]
    if ok and (safety["non_target_robot_contacts"] or safety["non_target_motion_failures"]):
        info["raw_reason"] = info.get("reason")
        info["reason"] = "episode_non_target_contact_or_motion"
        ok = False
    if ok and not bool(info["episode_object_motion"]["motion_envelope_passed"]):
        # A task can reach geometric grasp readiness after a transient impact,
        # but it does not satisfy the smooth-clear contract. Preserve the raw
        # result for diagnosis and make the acceptance failure explicit.
        # 短暂冲击后任务可能仍达到几何上的可抓取状态，但它不符合
        # 平滑清障契约。保留原始结果供诊断，并明确标记验收失败。
        info["raw_reason"] = info.get("reason")
        info["reason"] = "object_motion_envelope_violation"
        ok = False
    if ok and bool(
        info["episode_object_motion"]["unplanned_contact_hard_failure"]
    ):
        # Exact object displacement is simulator-truth evidence. It may reject
        # final offline acceptance, but it must never interrupt the robot's
        # online retreat or choose a recovery action.
        # 物体精确位移是仿真真值证据：可以否决最终离线验收，但不得
        # 中断机械臂在线回撤，也不得用于选择恢复动作。
        info["raw_reason"] = info.get("reason")
        info["reason"] = "unplanned_contact_displacement_5mm_offline_audit"
        ok = False
    terminal_action = (
        task_supervisor.TaskAction.TERMINATE_SUCCESS
        if ok
        else task_supervisor.TaskAction.TERMINATE_FAILURE
    )
    require_task_transition(
        task_controller,
        task_supervisor.TaskEvent(
            action=terminal_action,
            cycle=(cycle + 1) if "cycle" in locals() else 0,
            scene_epoch=(
                clear_coordinator.scene_epoch
                if "clear_coordinator" in locals()
                else 0
            ),
            stable_lift=bool(
                ok and str(info.get("reason", "")) == "stable_lift"
            ),
            failure_reason=("" if ok else str(info.get("reason", "failed"))),
            detail={"final_reason": str(info.get("reason", ""))},
        )
    )
    info["temporal_task_supervisor"] = task_controller.snapshot()
    info["one_shot_grasp"] = bool(ok and close_attempts == 1)
    record_timing(
        timings,
        "episode_total",
        episode_started_at,
        episode_started_at,
        outcome="success" if ok else str(info.get("reason", "failed")),
    )
    info["timings"] = timings
    route_planner_adapter = getattr(args, "_nbv_route_planner_adapter", None)
    info["nbv_route_planner"] = workspace_nbv_controller.route_planner_summary(
        route_planner_adapter,
        default_name="safe_roadmap",
    )
    workspace_nbv_controller.close_route_planner(route_planner_adapter)
    if args.result_json is not None:
        result_path = args.result_json.expanduser().resolve()
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(
            json.dumps(
                _json_safe(
                    {
                        "case": case_name,
                        "xml": str(xml_path),
                        "success": bool(ok),
                        "result": info,
                    }
                ),
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        print(f"result json={result_path}")
    print(
        f"success={ok}, reason={info.get('reason')}, contacts={info.get('target_finger_contacts')}, "
        f"non_target_contacts={len(info.get('non_target_robot_contacts', []))}, "
        f"non_target_motion={len(info.get('non_target_motion_failures', []))}, "
        f"episode_non_target_contacts={len(info.get('episode_non_target_robot_contacts', []))}, "
        f"episode_non_target_motion={len(info.get('episode_non_target_motion_failures', []))}, "
        f"pushes={len(info.get('pushes', all_pushes if 'all_pushes' in locals() else []))}, "
        f"relocations={len(info.get('relocations', all_relocations if 'all_relocations' in locals() else []))}, "
        f"grasp_attempts={grasp_attempts if 'grasp_attempts' in locals() else 0}, "
        f"close_attempts={info.get('episode_close_attempts', 0)}, "
        f"one_shot_grasp={info.get('one_shot_grasp', False)}"
    )
    return 0 if ok else 1
