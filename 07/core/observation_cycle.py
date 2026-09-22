"""Observation-cycle orchestration for workspace and target belief updates.

中文：组织工作区扫描、目标阴影探索、障碍补扫和融合 belief 更新。

Inputs / 输入:
    MuJoCo robot state, runtime observation options, optional revisit/refinement
    requests, and persistent coverage memory.
    MuJoCo 机器人状态、运行时观测参数、可选重访/补扫请求和持久覆盖记忆。

Outputs / 输出:
    One merged observation dictionary containing only RGB-D-derived target,
    clutter, platform, occupancy, coverage, uncertainty, and route evidence.
    返回仅由 RGB-D 推导的目标、障碍、平台、占用、覆盖、不确定性和路线证据。
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from typing import Sequence

import numpy as np

import active_view_planning
import clear_action_coordinator
import clutter_perception
import config as cfg
import evaluate_grasp_shapes as eval_shapes
import graspnet_from_mujoco as bridge
import nbv_policy
import observed_path_safety
import point_cloud_overlay
import robot_observation
import scan_motion
import grasp_execution as shape_runner
import task_supervisor
import workspace_nbv
import workspace_nbv_controller
from scene_runtime import clutter_geom_ids
from task_logic import (
    observed_target_summary,
    observed_target_summary_from_points,
    target_clear_geometry_ready,
    target_observation_ready,
    target_search_context_required,
    target_workspace_anchor_ready,
)


def select_target_revisit_views(
    scan: dict[str, object],
    required_clutter_names: Sequence[str] = (),
) -> list[dict[str, object]]:
    """Select the key camera directions used for post-clear verification.

    中文：按目标点贡献从高到低选择少量关键视角，并保持关节姿态多样性。
    整体推动时还会补入能覆盖全部组成员的旧视角。这些视角只来自实际
    执行过的 RGB-D 扫描，不使用物体真值。

    Inputs / 输入:
        scan: merged scan with per-view point counts and recorded robot qposes.
        required_clutter_names: segmented blockers that must be re-observed
            after a coupled push.
        含逐视角点数和机器人关节姿态的融合扫描。
        ``required_clutter_names`` 是整体推动后必须重新观测的分割障碍名。

    Outputs / 输出:
        A JSON-safe revisit plan. Selection stops after reaching the configured
        target-point coverage or the view-count limit.
        可序列化的重访计划；达到目标点覆盖比例或数量上限后停止。
    """

    all_views = [
        dict(view)
        for view in scan.get("views", [])
        if view.get("qpos") is not None
    ]
    views = [view for view in all_views if int(view.get("visible_point_count", 0)) > 0]
    views.sort(key=lambda view: (-int(view["visible_point_count"]), str(view.get("name", ""))))
    total_points = max(int(len(np.asarray(scan.get("target_points", np.empty((0, 3)))))), 1)
    target_points = float(getattr(cfg, "POST_CLEAR_REVISIT_TARGET_POINT_RATIO", 0.80)) * total_points
    max_views = max(1, int(getattr(cfg, "POST_CLEAR_REVISIT_MAX_VIEWS", 3)))
    min_joint_distance = float(getattr(cfg, "POST_CLEAR_REVISIT_MIN_JOINT_DISTANCE", 0.10))
    selected: list[dict[str, object]] = []
    selected_qposes: list[np.ndarray] = []
    accounted_points = 0
    for view in views:
        qpos = np.asarray(view["qpos"], dtype=np.float64)
        if qpos.shape != (6,) or not np.all(np.isfinite(qpos)):
            continue
        if any(float(np.linalg.norm(qpos[:5] - old[:5])) < min_joint_distance for old in selected_qposes):
            continue
        selected.append(
            {
                "source_view_name": str(view.get("source_view_name", view.get("name", "unknown"))),
                "qpos": qpos.tolist(),
                "camera_position": np.asarray(
                    view.get("camera_position", np.empty(0)), dtype=np.float64
                ).tolist(),
                "camera_fovy": view.get("camera_fovy"),
                "visible_point_count": int(view["visible_point_count"]),
                "clutter_names": list(view.get("clutter_names", [])),
            }
        )
        selected_qposes.append(qpos)
        accounted_points += int(view["visible_point_count"])
        if len(selected) >= max_views or accounted_points >= target_points:
            break

    required = {str(name) for name in required_clutter_names if str(name)}
    covered = {
        str(name)
        for view in selected
        for name in view.get("clutter_names", [])
        if str(name) in required
    }
    while required - covered and len(selected) < max_views:
        missing = required - covered
        candidates = []
        for view in all_views:
            names = {str(name) for name in view.get("clutter_names", [])}
            newly_covered = names & missing
            if not newly_covered:
                continue
            qpos = np.asarray(view["qpos"], dtype=np.float64)
            if qpos.shape != (6,) or not np.all(np.isfinite(qpos)):
                continue
            if any(float(np.linalg.norm(qpos[:5] - old[:5])) < min_joint_distance for old in selected_qposes):
                continue
            candidates.append(
                (
                    -len(newly_covered),
                    -int(view.get("visible_point_count", 0)),
                    str(view.get("name", "")),
                    view,
                    qpos,
                )
            )
        if not candidates:
            break
        _, _, _, view, qpos = min(candidates, key=lambda item: item[:3])
        selected.append(
            {
                "source_view_name": str(view.get("source_view_name", view.get("name", "unknown"))),
                "qpos": qpos.tolist(),
                "camera_position": np.asarray(
                    view.get("camera_position", np.empty(0)), dtype=np.float64
                ).tolist(),
                "camera_fovy": view.get("camera_fovy"),
                "visible_point_count": int(view.get("visible_point_count", 0)),
                "clutter_names": list(view.get("clutter_names", [])),
            }
        )
        selected_qposes.append(qpos)
        covered.update(str(name) for name in view.get("clutter_names", []) if str(name) in required)
    return selected


def translated_reacquisition_view_goal(
    revisit_view: dict[str, object],
    hint: dict[str, object],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Move one known camera-object relation with a predicted pushed blocker.

    The old camera position and the observed OBB receive the same planned XY
    translation. This preserves the useful viewing direction while avoiding an
    unsafe assumption that the old joint pose still sees the moved object.

    中文：将旧相机位置与被推障碍的预测 OBB 同步平移，保留原有
    有效观测方向，但不假设旧关节位姿仍能看到移动后的物体。

    Inputs / 输入:
        A previously executed RGB-D view and a coordinator-owned low-confidence
        reacquisition hint. / 历史实际视角与低置信重捕提示。

    Output / 输出:
        Desired camera position and look-at point, or ``None`` for malformed or
        mismatched evidence. / 目标相机位置和朝向点，证据不完整时返回空。
    """

    blocker = str(hint.get("blocker", ""))
    if (
        str(hint.get("planning_use", "")) != "reacquisition_only"
        or blocker not in {str(name) for name in revisit_view.get("clutter_names", [])}
    ):
        return None
    camera = np.asarray(
        revisit_view.get("camera_position", np.empty(0)), dtype=np.float64
    ).reshape(-1)
    translation = np.asarray(
        hint.get("translation_xy", np.empty(0)), dtype=np.float64
    ).reshape(-1)
    predicted_center = np.asarray(
        hint.get("predicted_center", np.empty(0)), dtype=np.float64
    ).reshape(-1)
    if (
        camera.size < 3
        or translation.size < 2
        or predicted_center.size < 3
        or not np.all(np.isfinite(camera[:3]))
        or not np.all(np.isfinite(translation[:2]))
        or not np.all(np.isfinite(predicted_center[:3]))
    ):
        return None
    desired_camera = camera[:3].copy()
    desired_camera[:2] += translation[:2]
    return desired_camera, predicted_center[:3].copy()


def target_points_for_revisit_views(
    scan: dict[str, object],
    revisit_views: Sequence[dict[str, object]],
) -> np.ndarray:
    """Collect target points observed from the requested source directions.

    中文：从融合扫描中提取指定原始视角对应的目标点，供清障前后同条件比较。

    Inputs / 输入:
        scan: merged scan containing ``view_target_points``.
        revisit_views: output of ``select_target_revisit_views``.

    Outputs / 输出:
        Vertically stacked target points from matched source views, or an empty
        ``(0, 3)`` array when none were observed.
        匹配视角的目标点云；没有匹配观测时返回空数组。
    """

    per_view = scan.get("view_target_points", {})
    chunks = []
    for view in revisit_views:
        name = str(view.get("source_view_name", ""))
        points = np.asarray(per_view.get(name, np.empty((0, 3))), dtype=np.float64)
        if len(points):
            chunks.append(points)
    return np.vstack(chunks) if chunks else np.empty((0, 3), dtype=np.float64)


def prepare_target_revisit_verification(
    scan: dict[str, object],
    required_clutter_names: Sequence[str] = (),
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Prepare matched camera directions and their pre-clear target baseline.

    中文：生成清障后关键视角重访计划，并用这些视角自身的点云建立清障前
    基线。若旧扫描没有可重访元数据，则兼容回退到完整融合点云摘要。
    """

    revisit_plan = select_target_revisit_views(scan, required_clutter_names)
    matched_points = target_points_for_revisit_views(scan, revisit_plan)
    if len(matched_points) >= 3:
        return revisit_plan, observed_target_summary_from_points(matched_points)
    # Even a pre-clear scan with no target points may contain the only camera
    # direction that observed every coupled blocker. Keep that revisit plan for
    # post-push safety; the target baseline independently falls back to the full
    # scan summary. / 即使清障前完全没看到目标，也可能已有唯一能同时看到
    # 整体推成员的视角。保留该复核计划，目标基线则独立回退到完整扫描。
    return revisit_plan, observed_target_summary(scan)


def target_observation_retry_context(
    scan: dict[str, object],
    required_clutter_names: Sequence[str] = (),
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Build the sole stationary target-observation retry context.

    Inputs / 输入:
        One unchanged RGB-D scan and optional blockers that the retry should
        also re-observe.
    Output / 输出:
        The retained scan plus bounded, already executed revisit directions.
        保留的未变场景观测及有界的历史成功重访视角。
    """

    revisit_views, _ = prepare_target_revisit_verification(
        scan,
        required_clutter_names,
    )
    return scan, revisit_views


def workspace_shadow_occluder_order(scan: dict[str, object]) -> list[str]:
    """Rank observed blockers by unresolved target-sized shadow evidence.

    English:
        The workspace NBV stage already counts how many still-unexplained
        target-sized workplane cells are shadowed by each observed blocker.
        Reuse that observation-derived evidence for physical search order.
        Scene names and simulator object poses are never consulted.

    中文：
        工作空间 NBV 已统计每个已观测障碍后方仍有多少个可容纳目标的未知
        网格。这里直接复用该观测结果安排物理搜索顺序，不读取场景名称规则
        或 MuJoCo 物体位姿真值。
    """

    survey = scan.get("environment_survey", {})
    if not isinstance(survey, dict):
        return []

    # A fixed-view fallback may wrap the earlier dynamic-NBV audit. Prefer the
    # newest direct report, then use the dynamic report only to fill omissions.
    # 固定视角回退可能包裹动态 NBV 结果：优先采用最新报告，动态报告只补缺项。
    reports = [survey]
    dynamic = survey.get("dynamic")
    if isinstance(dynamic, dict):
        reports.append(dynamic)

    counts: dict[str, int] = {}
    view_blockers: list[str] = []
    for report in reports:
        records = report.get("likely_occluders", [])
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict):
                continue
            name = str(record.get("name", "")).strip()
            if not name:
                continue
            count = max(0, int(record.get("hypothesis_cells", 0)))
            counts.setdefault(name, count)
        for name in report.get("view_blockers", []):
            normalized = str(name).strip()
            if normalized and normalized not in view_blockers:
                view_blockers.append(normalized)

    ordered = sorted(counts, key=lambda name: (-counts[name], name))
    ordered.extend(name for name in view_blockers if name not in counts)
    return ordered


def occluded_space_search_state(
    scan: dict[str, object],
    args: argparse.Namespace,
) -> dict[str, object]:
    """Decide whether physical reveal is needed after active-view exhaustion.

    中文：区分“已看到少量目标点”和“遮挡物后方空间已探索”。
    只有在安全主动视角已耗尽、存在观测到的遮挡物，且目标证据仍不可靠
    时，才请求一次揭露空间的短推。

    Inputs / 输入:
        scan: merged RGB-D scan with target uncertainty and active-view audit.
        args: target-point and unknown-surface thresholds.
        融合 RGB-D 扫描以及点数、未知面门限。

    Outputs / 输出:
        JSON-safe decision containing ``reveal_required`` and its evidence.
        可序列化的决策、理由及证据；不读取 MuJoCo 物体位姿真值。
    """

    points = np.asarray(scan.get("target_points", np.empty((0, 3))), dtype=np.float64)
    point_count = int(len(points))
    minimum_points = int(args.min_target_points)
    reliable_points = max(
        minimum_points,
        int(getattr(cfg, "OCCLUDED_SPACE_MIN_RELIABLE_TARGET_POINTS", minimum_points)),
    )
    uncertainty = scan.get("target_uncertainty", {})
    unknown_ratio = float(uncertainty.get("unknown_surface_ratio", 1.0))
    unknown_limit = float(args.max_unknown_surface_ratio)
    active_audit = scan.get("active_view_search", {})
    active_exhausted = bool(active_audit.get("exhausted", False))

    occluder_names: list[str] = []
    target_missing = point_count < minimum_points
    # Sub-threshold target pixels are too weak to identify the direct blocker.
    # In that state, search larger unresolved shadows first using the global
    # workspace survey. / 目标点未达门限时，不用稀疏像素猜直接遮挡物；先按
    # 全局普查得到的未知阴影收益排序。
    if target_missing:
        occluder_names.extend(workspace_shadow_occluder_order(scan))
    raw_occluded_by = str(uncertainty.get("occluded_by") or "")
    occluder_names.extend(name.strip() for name in raw_occluded_by.split(",") if name.strip())
    occluder_names.extend(str(name) for name in scan.get("likely_occluders", []) if str(name))
    if not occluder_names and point_count < minimum_points:
        occluder_names.extend(str(item.name) for item in scan.get("clutter", []))
    occluder_names = list(dict.fromkeys(occluder_names))

    target_evidence_sparse = point_count < reliable_points
    unresolved_surface = unknown_ratio > unknown_limit
    workspace_anchor_ready = target_workspace_anchor_ready(scan, args)
    enabled = bool(getattr(cfg, "OCCLUDED_SPACE_REVEAL_ENABLED", False))
    reveal_required = bool(
        enabled
        and active_exhausted
        and occluder_names
        and not workspace_anchor_ready
        and (target_missing or (target_evidence_sparse and unresolved_surface))
    )
    if not enabled:
        reason = "feature_disabled"
    elif not active_exhausted:
        reason = "safe_view_search_not_exhausted"
    elif not occluder_names:
        reason = "no_observed_occluder"
    elif target_missing:
        reason = "target_missing_after_safe_views"
    elif target_evidence_sparse and unresolved_surface:
        reason = (
            "target_workspace_anchor_ready"
            if workspace_anchor_ready
            else "sparse_target_and_unresolved_occluded_space"
        )
    else:
        reason = "target_evidence_sufficient"
    return {
        "enabled": enabled,
        "reveal_required": reveal_required,
        "reason": reason,
        "target_points": point_count,
        "minimum_target_points": minimum_points,
        "reliable_target_points": reliable_points,
        "unknown_surface_ratio": unknown_ratio,
        "unknown_surface_limit": unknown_limit,
        "active_views_exhausted": active_exhausted,
        "target_workspace_anchor_ready": workspace_anchor_ready,
        "occluders": occluder_names,
    }


def search_clear_occluder_order(
    scan: dict[str, object],
    args: argparse.Namespace,
) -> list[str]:
    """Return the observation-derived blocker order for search clearing.

    English contract:
        Inputs are the latest fused scan and the public target-point threshold.
        When the target is already locatable, current grasp/workspace blockers
        take precedence over stale hidden-target hypotheses. Remaining
        occluders keep their NBV shadow order. Output contains unique observed
        names only and consumes no simulator object truth.

    中文契约：
        输入最新融合扫描和公开的目标点数门限。目标已可定位时，
        当前抓取/工作区阻挡物优先于已过时的“目标完全隐藏”假设；
        其余候选保持 NBV 阴影收益顺序。输出只包含已观测且去重的
        障碍名称，不读取仿真物体真值。
    """

    likely = [str(name) for name in scan.get("likely_occluders", []) if str(name)]
    shadow_ranked = workspace_shadow_occluder_order(scan)
    if target_clear_geometry_ready(scan, args):
        direct = [
            str(item.name)
            for item in scan.get("grasp_blockers", [])
            if str(getattr(item, "name", ""))
        ]
        return list(dict.fromkeys([*direct, *likely, *shadow_ranked]))
    return list(dict.fromkeys([*likely, *shadow_ranked]))


def available_clear_blockers(
    ordered_names: list[str],
    cooled_names: set[str],
    zero_motion_recoveries: int,
    recovery_budget: int = 2,
) -> list[str]:
    """Return blocker order without permitting a third zero-motion retry.

    Before the recovery budget is exhausted, cooled blockers remain at the end
    so another obstacle is attempted first. Once two stationary recoveries have
    occurred, only uncooled blockers remain eligible. The three real-clear
    action budget therefore remains independent from the recovery budget.

    恢复预算用完前，刚刚空推过的障碍排到最后，优先换其它障碍。
    已发生两次零位移恢复后，冷却障碍不再进入执行器，从而保证
    “最多两次恢复”是执行前约束，而不是第三次空推后才报错。
    """

    return clear_action_coordinator.available_clear_blockers(
        ordered_names,
        cooled_names,
        zero_motion_recoveries,
        recovery_budget,
    )


def live_scene_overlay(mujoco, model, data, points_getter, stage: str):
    """Create a live overlay callback for active easy-task scanning.

    中文：创建实时扫描叠加层回调，每次绘制时读取最新融合点云与相机视锥。

    Inputs / 输入:
        points_getter: callable returning the currently fused target points.
        stage: display label for MuJoCo viewer overlays.
        MuJoCo 状态、当前目标点云获取器和阶段标签。

    Outputs / 输出:
        Callback compatible with core viewer sync helpers.
        可供核心 viewer 同步函数调用的无参回调。
    """

    def _overlay():
        """Build one overlay from the latest live state.

        中文：从当前点云和相机位姿生成一帧叠加层描述。
        """

        points = points_getter()
        frustum = bridge.camera_frustum_world(mujoco, model, data)
        return shape_runner.observe_overlay(points, stage, frustum)

    return _overlay


def perceive_easy_scene(
    mujoco,
    model,
    data,
    args: argparse.Namespace,
    viewer=None,
    *,
    scene_epoch: int = 0,
    revisit_views: Sequence[dict[str, object]] | None = None,
    reacquisition_hints: Sequence[dict[str, object]] | None = None,
    blocker_refinement_request: dict[str, object] | None = None,
    stationary_prior_scan: dict[str, object] | None = None,
    coverage_memory: workspace_nbv.WorkspaceCoverageMemory | None = None,
    bootstrap_qpose: np.ndarray | None = None,
) -> dict[str, object]:
    """Scan an easy-task scene and fuse target plus clutter point clouds.

    中文：执行初始视角与动态主动补扫，融合目标和障碍点云，并构建规划占用
    及不确定性；这是后续抓取与清障共同使用的感知入口。

    Inputs / 输入:
        model/data: current MuJoCo scene state.
        args: observation-mode and minimum target point settings.
        viewer: optional MuJoCo viewer for visible scan motion.
        revisit_views: optional pre-clear camera directions to revisit before
            post-clear target-change verification.
        reacquisition_hints: low-confidence pushed-blocker predictions used only
            to aim a fresh verification view.
        blocker_refinement_request: optional one-shot request containing the
            previous static scan and the selected blocker name. It is accepted
            only after a planning-only clear failure.
        stationary_prior_scan: optional unchanged scan, from a zero-motion
            execution attempt or contact-free verification/geometry refinement
            in the same scene epoch. Its raw RGB-D views are fused with the next
            scan; readiness is recomputed and no geometry crosses a scene change.
        当前场景、观测参数，以及可选的可视化/录制对象。
        ``revisit_views`` 为清障前保存的关键相机方向。
        ``reacquisition_hints`` 是只用于引导新验证视角的低置信
        障碍位置预测，不作为规划几何。
        ``blocker_refinement_request`` 是纯规划失败后的一次性障碍几何
        补扫请求，包含未发生物理变化的上一次扫描和障碍名称。
        ``stationary_prior_scan`` 来自零位移动作，或同一场景内无接触的验证
        扫描及几何补扫；只融合仍有效的原始 RGB-D 视角并重算就绪条件，
        真实场景变化前的几何不得跨越推动复用。
        coverage_memory: persistent workplane coverage without point clouds or
            obstacle geometry. Moved-object swept cells have already been
            invalidated by the caller.
        ``coverage_memory``：不含点云和障碍几何的持久工作台覆盖记忆；
            调用方已将移动物体的局部扫掠网格标记为失效。

    Outputs / 输出:
        Merged scan dict containing target cloud, target points, target pose,
        clutter AABBs, object clouds, visible point count, and per-view records.
        融合扫描字典，包括目标点云、规划点云、障碍占用、可见点数、每视角
        记录和主动视角调试信息。
    """

    if args.perception != "rgbd":
        cloud, target_pose, target_points, visible_points, views = shape_runner.perceive_target(
            mujoco,
            model,
            data,
            args,
            viewer=viewer,
        )
        return {
            "cloud": cloud,
            "target_pose": target_pose,
            "target_points": target_points,
            "planning_target_points": target_points,
            "target_completion": {"enabled": False, "reason": "non_rgbd_perception"},
            "visible_point_count": visible_points,
            "views": views,
            "clutter": [],
            "object_clouds": [],
        }

    qposes = bridge.observation_qposes(model)
    if bootstrap_qpose is not None and qposes:
        anchor = np.asarray(bootstrap_qpose, dtype=np.float64).reshape(-1)
        if len(anchor) >= 6 and np.all(np.isfinite(anchor[:6])):
            # After a clear action the executor has already returned to this
            # verified observation pose. Capture there before considering any
            # new route; do not spend a HOME round trip merely to rescan.
            # 清障执行器已经返回该已验证观测位姿，先原地重扫，不为重扫
            # 额外往返 HOME。
            qposes[0] = ("clear_anchor", anchor[:6].copy())
    if (
        args.observation_mode == "single"
        or (
            bool(getattr(cfg, "GLOBAL_COVERAGE_NBV_ENABLED", False))
            and bool(args.active_view_planning)
        )
    ):
        qposes = qposes[:1]
    refinement_only = blocker_refinement_request is not None
    refinement_source_scan = dict(
        (blocker_refinement_request or {}).get("source_scan", {})
        or stationary_prior_scan
        or {}
    )
    fusion_cache = clutter_perception.ViewFusionCache(
        list(
            refinement_source_scan.get("_raw_view_outputs", ())
            if (refinement_only or stationary_prior_scan is not None)
            else ()
        )
    )
    view_outputs = fusion_cache.view_outputs

    def merge_current_views() -> dict[str, object]:
        """Fuse current RGB-D geometry and overlay persistent coverage only.

        输出仍只含本轮障碍点云和 OBB；历史记忆只补充已验证工作台网格。
        """

        merged = fusion_cache.merged()
        if coverage_memory is not None:
            merged = coverage_memory.apply_to_scan(merged)
        return merged
    # Every successful scan segment is reversible in joint space.  Retaining
    # its measured start pose lets clearing retrace geometry that was actually
    # executed, instead of guessing a new shortcut through the latest cloud.
    # 记录每段成功扫描运动的实测起点，清障前可按相反顺序返回，
    # 避免在新点云中猜测一条未经执行验证的捷径。
    verified_scan_segment_starts: list[np.ndarray] = []

    def verified_scan_route_prefixes() -> tuple[tuple[np.ndarray, ...], ...]:
        """Return exact reverse prefixes through successful scan segments.

        输入为本轮已成功运动段的实测起点；输出从当前姿态逐级返回历史
        安全节点的前缀。它只影响路线复用顺序，不放宽任何碰撞检查。
        """

        prefixes: list[tuple[np.ndarray, ...]] = []
        accumulated: list[np.ndarray] = []
        for start in reversed(verified_scan_segment_starts):
            value = np.asarray(start, dtype=np.float64).reshape(-1)[:6].copy()
            if accumulated and np.allclose(accumulated[-1], value, atol=1e-9):
                continue
            accumulated.append(value)
            prefixes.append(tuple(item.copy() for item in accumulated))
        return tuple(prefixes)
    latest_fused = point_cloud_overlay.LatestPointCloudProvider()
    if view_outputs:
        latest_fused.update(
            np.asarray(
                merge_current_views()["target_points"],
                dtype=np.float64,
            )
        )
    visited_qposes: list[np.ndarray] = [
        np.asarray(view["qpos"], dtype=np.float64).copy()
        for view in view_outputs
        if np.asarray(view.get("qpos", np.empty(0))).shape == (6,)
    ]
    active_debug_records: list[dict[str, object]] = []
    failed_active_view_names: set[str] = set()
    failed_active_view_qposes: list[np.ndarray] = []
    failed_active_view_faces: set[str] = set()
    failed_active_view_search_keys: set[tuple[str, str]] = set()
    last_active_view_low_gain = False
    active_view_search: dict[str, object] = {
        "enabled": bool(args.active_view_planning and args.observation_mode != "single"),
        "requested": False,
        "exhausted": False,
        "stop_reason": "not_needed",
        "selected_views": 0,
        "low_gain_views": 0,
    }
    nbv_backend = nbv_policy.make_nbv_backend(
        str(getattr(args, "nbv_backend", cfg.NBV_BACKEND))
    )
    scan_guard_geom_ids = set(eval_shapes.target_geom_ids(model)) | set(clutter_geom_ids(model))
    scan_proxy_names = tuple(getattr(cfg, "GLOBAL_VIEW_IGNORED_PROXY_GEOMS", ()))

    def mark_active_view_failed(
        name: str,
        qpose: np.ndarray | None = None,
    ) -> None:
        """Suppress both an executable view name and its planner family.

        中文：同时记录执行视角名和去掉 ``safe_prefix`` 后缀的规划候选名，
        并可选保存失败关节终点，防止不同 frontier 名称立即重试同一条
        物理路线。
        """

        failed_active_view_names.add(str(name))
        failed_active_view_names.add(scan_motion.candidate_family_name(str(name)))
        if qpose is None:
            return
        failed_qpose = np.asarray(qpose, dtype=np.float64).copy()
        if not any(
            float(np.linalg.norm(failed_qpose[:5] - previous[:5])) < 1e-4
            for previous in failed_active_view_qposes
        ):
            failed_active_view_qposes.append(failed_qpose)

    @contextmanager
    def scan_proxy_collisions_disabled():
        """Apply the explicit emergency scan-proxy collision rollback.

        The default ignore list is empty, so calibrated fingertip pad proxies
        remain collision-active in both NBV planning and scan execution. Names
        are accepted here only to preserve a narrow rollback path.

        默认忽略列表为空，因此经过标定的爪尖夹垫代理在 NBV 规划和扫描执行
        中始终参与碰撞。这里只保留一个显式、窄范围的紧急回退入口。
        """

        records: list[tuple[int, int, int]] = []
        for name in scan_proxy_names:
            try:
                geom_id = int(model.geom(name).id)
            except KeyError:
                continue
            records.append(
                (
                    geom_id,
                    int(model.geom_contype[geom_id]),
                    int(model.geom_conaffinity[geom_id]),
                )
            )
            model.geom_contype[geom_id] = 0
            model.geom_conaffinity[geom_id] = 0
        mujoco.mj_forward(model, data)
        try:
            yield
        finally:
            for geom_id, contype, conaffinity in records:
                model.geom_contype[geom_id] = contype
                model.geom_conaffinity[geom_id] = conaffinity
            mujoco.mj_forward(model, data)

    scan_motion_contacts: set[str] = set()

    def scan_motion_guard():
        """Stop scan motion when the robot first contacts an observed object.

        中文：扫描运动期间一旦机器人接触目标或障碍就停止该动作。这里使用
        MuJoCo contact 仅作为执行期安全联锁，不读取物体位姿用于规划。

        ``move_to`` and ``settle`` invoke guards without arguments.  The guard
        therefore closes over the live ``data`` object instead of accepting a
        state parameter.  A truth object pose is never read here; MuJoCo
        contact is used only as an execution-time safety interlock.
        """
        contacts = eval_shapes.robot_contacts_with_geoms(
            model,
            data,
            scan_guard_geom_ids,
            max_distance=0.0,
        )
        if scan_proxy_names:
            contacts = [
                contact
                for contact in contacts
                if not any(proxy_name in str(contact) for proxy_name in scan_proxy_names)
            ]
        # A later contact-free frame does not certify earlier geometry static.
        # 后续帧没有接触，也不能证明先前点云仍对应未移动的物体。
        scan_motion_contacts.update(str(contact) for contact in contacts)
        return contacts

    def move_verified_scan_segment(
        goal_qpose: np.ndarray,
        **move_kwargs,
    ):
        """Execute one scan segment and remember only a completed edge.

        English: the input is one joint-space goal plus the normal measured
        motion options. The output is ``ScanMotionResult``. A completed edge
        appends its measured start pose; failed or contact-aborted edges never
        enter the return route.

        中文：输入一个关节目标和常规扫描运动参数，输出
        ``ScanMotionResult``。只有完整执行成功的边才记录实测起点；
        碰撞或跟踪中止的边不会进入返程。
        """

        start_qpose = np.asarray(data.qpos[:6], dtype=np.float64).copy()
        goal = np.asarray(goal_qpose, dtype=np.float64)
        joint_distance = float(
            np.max(np.abs(goal[:6] - start_qpose), initial=0.0)
        )
        clearance_certified = False
        if (
            "tracking_limit" not in move_kwargs
            and view_outputs
            and joint_distance
            >= float(getattr(cfg, "GLOBAL_VIEW_FAST_MIN_JOINT_DISTANCE", 0.15))
        ):
            observed = merge_current_views()
            occupancies = tuple(observed.get("occupancies", {}).values())
            if occupancies:
                clearance_check = observed_path_safety.check_observed_joint_path(
                    mujoco,
                    model,
                    data,
                    goal,
                    occupancies,
                    total_margin=float(
                        getattr(cfg, "GLOBAL_VIEW_FAST_CLEARANCE_MARGIN", 0.020)
                    ),
                    ignored_robot_geoms=tuple(
                        getattr(cfg, "GLOBAL_VIEW_IGNORED_PROXY_GEOMS", ())
                    ),
                )
                clearance_certified = bool(clearance_check.safe)
        speed_profile, tracking_limit = scan_motion.select_scan_tracking_profile(
            joint_distance,
            clearance_certified,
        )
        move_kwargs.setdefault("tracking_limit", tracking_limit)
        move_kwargs.setdefault("speed_profile", speed_profile)
        result = scan_motion.move_to_measured(
            mujoco,
            model,
            data,
            goal,
            **move_kwargs,
        )
        if result.completed and float(
            np.max(np.abs(np.asarray(data.qpos[:6]) - start_qpose))
        ) > 1e-6:
            verified_scan_segment_starts.append(start_qpose)
        return result

    def complete_scan(scan: dict[str, object]) -> dict[str, object]:
        """Attach completion, blockers, and uncertainty to a merged scan.

        中文：为融合扫描结果添加对称补全点云、抓取阻挡物和目标
        表面不确定性。补全点云仅用于规划，真实可见点云仍保留在
        ``target_points`` 中。

        Inputs / 输入:
            scan: merged RGB-D scan containing observed target and clutter data.
            包含目标和障碍观测的融合 RGB-D 扫描字典。

        Outputs / 输出:
            The same scan dict enriched with planning and uncertainty fields.
            原地补充规划与不确定性字段后的扫描字典。
        """
        target_points = np.asarray(scan["target_points"], dtype=np.float64)
        if args.target_completion:
            planning_target_points, completion = clutter_perception.complete_target_cloud_symmetric(target_points)
        else:
            planning_target_points = target_points
            completion = {"enabled": False, "reason": "disabled_by_cli"}
        scan["planning_target_points"] = planning_target_points
        scan["target_completion"] = completion
        scan["grasp_blockers"] = clutter_perception.blockers_for_grasp(planning_target_points, list(scan["clutter"]))
        uncertainty = active_view_planning.target_surface_uncertainty(scan)
        scan["target_uncertainty"] = uncertainty
        # Private in-process evidence for a one-shot pre-push refinement. It is
        # reused only while the scene epoch is unchanged and is removed by the
        # normal JSON-safe result boundary.
        # 仅在场景 epoch 未变且纯规划失败时，于进程内复用原始视角。
        scan["_raw_view_outputs"] = tuple(view_outputs)
        return scan

    def write_active_debug(index: int, record: dict[str, object]) -> None:
        """Persist one JSON-safe active-view decision record when enabled.

        中文：启用调试目录时，将一次主动视角决策写入 JSON 文件。

        Inputs / 输入:
            index: zero-based active-view decision index.
            record: JSON-serializable decision and metric fields.
            主动视角序号及可序列化的决策、指标记录。

        Outputs / 输出:
            None. A file is written only when ``active_view_debug_dir`` exists.
            无返回值；仅在配置了调试目录时写文件。
        """
        debug_dir = getattr(args, "active_view_debug_dir", None)
        if debug_dir is None:
            return
        debug_dir = debug_dir.expanduser()
        debug_dir.mkdir(parents=True, exist_ok=True)
        path = debug_dir / f"active_view_{index:03d}.json"
        path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")

    def capture_view(
        name: str,
        q: np.ndarray,
        index: int,
        total: int,
        mode: str,
        reason: str,
        *,
        camera_fovy: float | None = None,
        source_view_name: str | None = None,
    ) -> tuple[int, int]:
        """Move to one scan pose, enforce guards, and capture RGB-D points.

        中文：执行一个扫描位姿，在运动前和运动中执行占用/碰撞安全
        检查，然后采集并融合该视角的 RGB-D 点云。

        Inputs / 输入:
            name/q: candidate view name and six-joint command.
            index/total: progress counters used in logs.
            mode/reason: bootstrap, environment, or active mode and rationale.
            camera_fovy: legacy requested vertical field of view. Every request
                is normalized to ``cfg.RGBD_CAMERA_FOVY`` so bootstrap, NBV,
                target search, refinement, and revisit scans share one D435
                camera model; the model value is restored after capture.
            source_view_name: original pre-clear view represented by a revisit.
            视角名称、六关节命令、进度信息、扫描模式和选择原因。

        Outputs / 输出:
            ``(target_point_count, clutter_object_count)`` for this view;
            ``(0, 0)`` when motion is rejected or collides.
            该视角的目标点数和障碍物数；运动被拒绝或发生碰撞时返回
            ``(0, 0)``。
        """
        shape_runner.print_stage(
            "observe",
            {"mode": mode, "view": name, "index": f"{index + 1}/{total}", "view_reason": reason},
        )
        overlay = live_scene_overlay(
            mujoco,
            model,
            data,
            latest_fused.get,
            "observe",
        )
        if cfg.ACTIVE_VIEW_PATH_OCCUPANCY_GUARD and view_outputs:
            observed = merge_current_views()
            path_check = observed_path_safety.check_observed_joint_path(
                mujoco,
                model,
                data,
                q,
                observed.get("occupancies", {}).values(),
                ignored_robot_geoms=tuple(
                    getattr(cfg, "GLOBAL_VIEW_IGNORED_PROXY_GEOMS", ())
                ),
            )
            if not path_check.safe:
                mark_active_view_failed(name, q)
                shape_runner.print_stage(
                    "observe rejected",
                    {
                        "mode": mode,
                        "view": name,
                        **path_check.to_log(),
                        "action": "skip_before_motion",
                    },
                )
                return 0, 0
        with scan_proxy_collisions_disabled():
            motion_result = move_verified_scan_segment(
                q,
                viewer=viewer,
                overlay=overlay,
                guard=scan_motion_guard,
                settle_steps=max(
                    args.observe_steps // (2 if not visited_qposes else 3),
                    1,
                ),
            )
        if not motion_result.completed:
            mark_active_view_failed(name, q)
            shape_runner.print_stage(
                "observe rejected",
                {
                    "mode": mode,
                    "view": name,
                    "reason": (
                        "active_view_path_collision"
                        if motion_result.contacts
                        else motion_result.reason
                    ),
                    "contacts": ";".join(motion_result.contacts) or "-",
                    **motion_result.to_log(),
                    "action": (
                        "measured_path_retrace"
                        if motion_result.recovery_attempted
                        else "stop_scan_route"
                    ),
                },
            )
            return 0, 0

        shape_runner.print_stage(
            "observe motion",
            {
                "mode": mode,
                "view": name,
                **motion_result.to_log(),
            },
        )

        camera_id = int(model.camera(clutter_perception.WRIST_CAMERA_NAME).id)
        original_fovy = float(model.cam_fovy[camera_id])
        # One physical wrist camera cannot change its lens between stages.
        # Normalize legacy per-view requests so old revisit records cannot
        # silently restore the former 128-degree survey lens.
        # 一台真实腕部相机不会在阶段之间更换镜头。这里统一旧的逐视角请求，
        # 防止历史重访记录悄悄恢复原来的 128 度环境扫描视场。
        effective_camera_fovy = float(cfg.RGBD_CAMERA_FOVY)
        model.cam_fovy[camera_id] = effective_camera_fovy
        try:
            out = clutter_perception.perceive_current_view(mujoco, model, data)
        finally:
            model.cam_fovy[camera_id] = original_fovy
        out["name"] = name
        out["source_view_name"] = source_view_name or name
        out["view_reason"] = reason
        out["mode"] = mode
        measured_view_qpose = np.asarray(data.qpos[:6], dtype=np.float64).copy()
        out["qpos"] = measured_view_qpose
        out["command_qpos"] = np.asarray(q, dtype=np.float64).copy()
        out["motion_tracking"] = motion_result.to_log()
        out["camera_fovy"] = effective_camera_fovy
        if camera_fovy is not None and not np.isclose(
            float(camera_fovy),
            effective_camera_fovy,
        ):
            out["requested_camera_fovy"] = float(camera_fovy)
            out["camera_fovy_normalized"] = True
        # The wrist-camera pose comes from robot kinematics after the guarded
        # motion. It is runtime-observable evidence, not object ground truth.
        # 守卫运动完成后记录由机器人运动学得到的腕部相机位姿。它属于在线
        # 可观测证据，不是物体真值。
        out["camera_position"] = np.asarray(
            data.cam_xpos[camera_id],
            dtype=np.float64,
        ).copy()
        fusion_cache.append(out)
        visited_qposes.append(measured_view_qpose.copy())
        merged = merge_current_views()
        latest_fused.update(
            np.asarray(merged["target_points"], dtype=np.float64)
        )
        if hasattr(viewer, "update_point_cloud"):
            viewer.update_point_cloud(
                merged,
                view_name=name,
                view_count=len(view_outputs),
            )
        eval_shapes.sync_viewer(
            viewer,
            mujoco,
            live_scene_overlay(
                mujoco,
                model,
                data,
                latest_fused.get,
                "observe",
            ),
            data,
        )
        shape_runner.print_stage(
            "observe result",
            {
                "mode": mode,
                "view": name,
                "points": int(len(np.asarray(out["target_points"]))),
                "clutter": len(out["clutter"]),
                "fused": int(len(latest_fused.get())),
            },
        )
        return int(len(np.asarray(out["target_points"]))), int(len(out["clutter"]))

    def run_blocker_geometry_refinement() -> dict[str, object]:
        """Capture up to two safe views around the requested blocker.

        Inputs / 输入:
            The closure consumes ``blocker_refinement_request`` and the retained
            raw RGB-D views from an unchanged scene epoch.
            从闭包中读取一次性补扫请求，以及场景未变时保留的原始 RGB-D
            视角。

        Outputs / 输出:
            A planning/execution audit with geometry evidence before and after
            the rescan. Every route uses the same whole-arm, pad, occupancy, and
            measured-motion guards as normal NBV.
            返回补扫前后几何证据及路线审计；所有路线复用普通 NBV 的
            整臂、pad、占用和实测运动守卫。
        """

        if not refinement_only:
            return {"requested": False, "performed": False, "reason": "not_requested"}
        blocker_name = str(
            (blocker_refinement_request or {}).get("blocker", "")
        ).strip()
        working_scan = complete_scan(merge_current_views())
        evidence_before = active_view_planning.blocker_geometry_evidence(
            working_scan,
            blocker_name,
        )
        report: dict[str, object] = {
            "requested": True,
            "performed": False,
            "blocker": blocker_name,
            "forced": bool(
                (blocker_refinement_request or {}).get("force_refinement", False)
            ),
            "trigger": str(
                (blocker_refinement_request or {}).get(
                    "trigger",
                    "planning_only_clear_failure",
                )
            ),
            "before": evidence_before,
            "candidate_routes": [],
            "captured_views": [],
        }
        if not blocker_name or not evidence_before.get("available", False):
            report["reason"] = "blocker_geometry_missing"
            report["after"] = evidence_before
            return report
        if (
            evidence_before.get("sufficient", False)
            and not bool(report["forced"])
        ):
            report["reason"] = "geometry_already_sufficient"
            report["after"] = evidence_before
            return report

        candidates = active_view_planning.blocker_geometry_refinement_candidates(
            mujoco,
            model,
            data,
            working_scan,
            blocker_name,
            visited_qposes,
        )
        report["candidates"] = [candidate.to_json() for candidate in candidates]
        max_views = max(
            0,
            int(getattr(cfg, "PREPUSH_BLOCKER_REFINEMENT_MAX_VIEWS", 2)),
        )
        captured = 0
        for candidate in candidates:
            if captured >= max_views:
                break
            route_state = workspace_nbv.build_workspace_coverage(
                working_scan,
                scene_epoch=scene_epoch,
                min_target_points=int(args.min_target_points),
            )
            route = workspace_nbv.plan_safe_camera_route(
                mujoco,
                model,
                data,
                np.asarray(candidate.qpos, dtype=np.float64),
                working_scan,
                route_state,
                route_policy="safe_roadmap",
                endpoint_validator=lambda endpoint, name=blocker_name: (
                    active_view_planning.blocker_geometry_endpoint_reason(
                        mujoco,
                        model,
                        data,
                        working_scan,
                        name,
                        endpoint,
                    )
                ),
                verified_route_prefixes=verified_scan_route_prefixes(),
                route_planner=getattr(args, "_nbv_route_planner_adapter", None),
            )
            route_record = {"candidate": candidate.to_json(), **route.to_json()}
            report["candidate_routes"].append(route_record)
            if not route.available:
                continue

            route_failed = False
            for route_index, transit_qpose in enumerate(route.qposes[:-1]):
                transit_check = observed_path_safety.check_observed_joint_path(
                    mujoco,
                    model,
                    data,
                    transit_qpose,
                    working_scan.get("occupancies", {}).values(),
                    ignored_robot_geoms=tuple(
                        getattr(cfg, "GLOBAL_VIEW_IGNORED_PROXY_GEOMS", ())
                    ),
                )
                if not transit_check.safe:
                    route_record["runtime_failure"] = {
                        "waypoint": route_index,
                        **transit_check.to_log(),
                    }
                    route_failed = True
                    break
                with scan_proxy_collisions_disabled():
                    motion_result = move_verified_scan_segment(
                        transit_qpose,
                        viewer=viewer,
                        overlay=live_scene_overlay(
                            mujoco,
                            model,
                            data,
                            latest_fused.get,
                            "blocker_geometry_refinement_transit",
                        ),
                        guard=scan_motion_guard,
                    )
                if not motion_result.completed:
                    route_record["runtime_failure"] = {
                        "waypoint": route_index,
                        "reason": motion_result.reason,
                        "contacts": list(motion_result.contacts),
                        **motion_result.to_log(),
                    }
                    route_failed = True
                    break
            if route_failed:
                continue

            endpoint = np.asarray(route.qposes[-1], dtype=np.float64)
            before_sources = int(
                active_view_planning.blocker_geometry_evidence(
                    working_scan,
                    blocker_name,
                ).get("source_views", 0)
            )
            capture_view(
                candidate.name,
                endpoint,
                captured,
                max_views,
                "blocker_geometry_refinement",
                "prepush_observed_geometry_incomplete",
            )
            working_scan = complete_scan(merge_current_views())
            evidence_after_view = active_view_planning.blocker_geometry_evidence(
                working_scan,
                blocker_name,
            )
            if int(evidence_after_view.get("source_views", 0)) <= before_sources:
                route_record["capture_outcome"] = "selected_blocker_not_observed"
                continue
            captured += 1
            report["captured_views"].append(candidate.name)
            route_record["capture_outcome"] = "geometry_evidence_added"
            if evidence_after_view.get("sufficient", False):
                break

        evidence_after = active_view_planning.blocker_geometry_evidence(
            working_scan,
            blocker_name,
        )
        report["performed"] = bool(captured)
        report["reason"] = (
            "geometry_refined"
            if captured
            else "no_safe_informative_refinement_view"
        )
        report["after"] = evidence_after
        shape_runner.print_stage(
            "prepush blocker refinement",
            {
                "blocker": blocker_name,
                "captured": captured,
                "source_views": (
                    f"{evidence_before.get('source_views', 0)}->"
                    f"{evidence_after.get('source_views', 0)}"
                ),
                "angular_span_deg": (
                    f"{float(evidence_before.get('angular_span_deg', 0.0)):.1f}->"
                    f"{float(evidence_after.get('angular_span_deg', 0.0)):.1f}"
                ),
                "extent_ratio": (
                    f"{float(evidence_before.get('raw_robust_extent_ratio', 0.0)):.3f}->"
                    f"{float(evidence_after.get('raw_robust_extent_ratio', 0.0)):.3f}"
                ),
                "sufficient": evidence_after.get("sufficient", False),
                "reason": report["reason"],
            },
        )
        return report

    blocker_refinement = run_blocker_geometry_refinement()
    if not refinement_only:
        for index, (name, q) in enumerate(qposes):
            capture_view(name, q, index, len(qposes), "bootstrap", "initial")

    revisit_plan = list(revisit_views or [])
    revisit_attempted: list[str] = []
    reacquisition_plan = list(reacquisition_hints or [])
    reacquisition_attempts: list[dict[str, object]] = []
    reacquired_blockers: set[str] = set()
    max_reacquisition_views = max(
        0, int(getattr(cfg, "POST_CLEAR_REACQUISITION_MAX_VIEWS", 2))
    )
    if revisit_plan and reacquisition_plan and max_reacquisition_views:
        camera_id = int(model.camera(clutter_perception.WRIST_CAMERA_NAME).id)
        for hint in reacquisition_plan[:max_reacquisition_views]:
            blocker = str(hint.get("blocker", ""))
            reference = next(
                (
                    record
                    for record in revisit_plan
                    if blocker
                    in {str(name) for name in record.get("clutter_names", [])}
                    and np.asarray(
                        record.get("camera_position", np.empty(0))
                    ).shape == (3,)
                ),
                None,
            )
            audit: dict[str, object] = {
                "blocker": blocker,
                "confidence": float(hint.get("confidence", 0.0) or 0.0),
                "uncertainty_radius": float(
                    hint.get("uncertainty_radius", 0.0) or 0.0
                ),
                "prediction_source": str(hint.get("prediction_source", "")),
                "attempted": False,
                "matched": False,
            }
            shape_runner.print_stage(
                "post-clear blocker prediction",
                {
                    "blocker": blocker or "-",
                    "predicted_center": np.round(
                        np.asarray(hint.get("predicted_center", []), dtype=np.float64),
                        4,
                    ).tolist(),
                    "translation": np.round(
                        np.asarray(hint.get("translation_xy", []), dtype=np.float64),
                        4,
                    ).tolist(),
                    "confidence": f"{audit['confidence']:.3f}",
                    "uncertainty": f"{audit['uncertainty_radius']:.3f}",
                    "use": "reacquisition_only",
                },
            )
            if reference is None:
                audit["reason"] = "no_previous_view_for_blocker"
                reacquisition_attempts.append(audit)
                continue
            goal = translated_reacquisition_view_goal(reference, hint)
            if goal is None:
                audit["reason"] = "invalid_reacquisition_hint"
                reacquisition_attempts.append(audit)
                continue
            desired_camera, look_at = goal
            reference_qpose = np.asarray(reference.get("qpos"), dtype=np.float64)
            seeds = [reference_qpose, np.asarray(data.qpos[:6], dtype=np.float64)]
            solutions = []
            for seed in seeds:
                if seed.shape != (6,) or not np.all(np.isfinite(seed)):
                    continue
                qpose, position_error, angular_error = active_view_planning.camera_pose_ik(
                    mujoco,
                    model,
                    data,
                    camera_id,
                    desired_camera,
                    look_at,
                    seed,
                )
                solutions.append((position_error + 0.08 * angular_error, qpose, position_error, angular_error))
            if not solutions:
                audit["reason"] = "reacquisition_ik_unavailable"
                reacquisition_attempts.append(audit)
                continue
            _, qpose, position_error, angular_error = min(
                solutions, key=lambda item: item[0]
            )
            audit.update(
                {
                    "source_view_name": str(reference.get("source_view_name", "")),
                    "desired_camera_position": desired_camera.tolist(),
                    "look_at": look_at.tolist(),
                    "ik_position_error": float(position_error),
                    "ik_angular_error": float(angular_error),
                    "ik_task": "camera_pose",
                }
            )
            if position_error > float(
                getattr(cfg, "POST_CLEAR_REACQUISITION_MAX_IK_POSITION_ERROR", 0.035)
            ) or angular_error > float(
                getattr(cfg, "POST_CLEAR_REACQUISITION_MAX_IK_ANGULAR_ERROR", 0.25)
            ):
                # The translated camera position is a preference, not a contact
                # waypoint. Reuse the existing gaze task before abandoning it.
                # 平移后的相机位置只是观察偏好，不是必须抵达的接触点；
                # 复用凝视求解器寻找附近视角，后续路线和接触守卫保持不变。
                gaze_solutions = []
                for seed in seeds:
                    if seed.shape != (6,) or not np.all(np.isfinite(seed)):
                        continue
                    gaze_q, gaze_error = active_view_planning.camera_look_at_ik(
                        mujoco, model, data, camera_id, look_at, seed,
                    )
                    if (
                        np.all(np.isfinite(gaze_q))
                        and np.isfinite(gaze_error)
                        and gaze_error <= float(
                            getattr(cfg, "POST_CLEAR_REACQUISITION_MAX_IK_ANGULAR_ERROR", 0.25)
                        )
                    ):
                        motion_cost = float(np.linalg.norm(gaze_q[:5] - data.qpos[:5]))
                        gaze_solutions.append((gaze_error + 0.02 * motion_cost, gaze_q, gaze_error))
                if not gaze_solutions:
                    audit["reason"] = "reacquisition_ik_error"
                    reacquisition_attempts.append(audit)
                    continue
                _, qpose, angular_error = min(gaze_solutions, key=lambda item: item[0])
                audit["full_pose_ik_position_error"] = audit["ik_position_error"]
                audit["full_pose_ik_angular_error"] = audit["ik_angular_error"]
                audit["ik_task"] = "look_at"
                audit["ik_position_error"] = None
                audit["ik_angular_error"] = float(angular_error)
            working_scan = complete_scan(merge_current_views())
            route_state = workspace_nbv.build_workspace_coverage(
                working_scan,
                scene_epoch=scene_epoch,
                min_target_points=int(args.min_target_points),
            )
            route = workspace_nbv.plan_safe_camera_route(
                mujoco,
                model,
                data,
                qpose,
                working_scan,
                route_state,
                route_policy="safe_roadmap",
                verified_route_prefixes=verified_scan_route_prefixes(),
                prefer_transit=True,
                route_planner=getattr(args, "_nbv_route_planner_adapter", None),
            )
            audit["safe_camera_route"] = route.to_json()
            audit["route_mode"] = route.mode
            if not route.available:
                audit["reason"] = "reacquisition_route_unavailable"
                reacquisition_attempts.append(audit)
                continue
            audit["attempted"] = True
            route_completed = True
            endpoint_view_start = len(view_outputs)
            for route_index, route_qpose in enumerate(route.qposes):
                is_endpoint = route_index == len(route.qposes) - 1
                if is_endpoint:
                    endpoint_view_start = len(view_outputs)
                    capture_view(
                        f"post_clear_reacquire_{blocker}",
                        route_qpose,
                        len(qposes) + len(reacquisition_attempts),
                        len(qposes) + len(reacquisition_plan) + len(revisit_plan),
                        "post_clear_reacquisition",
                        "predicted_moved_blocker",
                    )
                    route_completed = len(view_outputs) > endpoint_view_start
                else:
                    path_check = observed_path_safety.check_observed_joint_path(
                        mujoco,
                        model,
                        data,
                        route_qpose,
                        working_scan.get("occupancies", {}).values(),
                        ignored_robot_geoms=tuple(
                            getattr(cfg, "GLOBAL_VIEW_IGNORED_PROXY_GEOMS", ())
                        ),
                    )
                    if not path_check.safe:
                        route_completed = False
                        audit["runtime_route_failure"] = {
                            "waypoint": route_index,
                            **path_check.to_log(),
                        }
                        break
                    with scan_proxy_collisions_disabled():
                        motion_result = move_verified_scan_segment(
                            route_qpose,
                            viewer=viewer,
                            overlay=live_scene_overlay(
                                mujoco,
                                model,
                                data,
                                latest_fused.get,
                                "post_clear_reacquisition_transit",
                            ),
                            guard=scan_motion_guard,
                        )
                    if not motion_result.completed:
                        route_completed = False
                        audit["runtime_route_failure"] = {
                            "waypoint": route_index,
                            "reason": motion_result.reason,
                            "contacts": list(motion_result.contacts),
                            **motion_result.to_log(),
                        }
                        break
            observed_names = {
                str(item.name)
                for view in view_outputs[endpoint_view_start:]
                for item in view.get("clutter", [])
            }
            if blocker in observed_names:
                reacquired_blockers.add(blocker)
                audit["matched"] = True
                audit["reason"] = "blocker_reobserved"
            else:
                audit["reason"] = "blocker_not_in_fresh_view"
            reacquisition_attempts.append(audit)
            shape_runner.print_stage(
                "post-clear blocker reacquisition",
                {
                    "blocker": blocker or "-",
                    "attempted": audit["attempted"],
                    "matched": audit["matched"],
                    "reason": audit["reason"],
                    "route": audit.get("route_mode") or "-",
                    "ik_task": audit["ik_task"],
                    "ik_position_error": (
                        f"{position_error:.4f}" if audit["ik_task"] == "camera_pose" else "-"
                    ),
                    "full_pose_ik_position_error": f"{position_error:.4f}",
                    "ik_angular_error": f"{angular_error:.4f}",
                },
            )

    if revisit_plan:
        for revisit_index, record in enumerate(revisit_plan):
            source_name = str(record.get("source_view_name", "unknown"))
            qpos = np.asarray(record.get("qpos", np.empty(0)), dtype=np.float64)
            if qpos.shape != (6,) or not np.all(np.isfinite(qpos)):
                continue
            # HOME is already captured above. Other key directions are replayed
            # through the normal observed-occupancy and contact guards.
            # HOME 已在上方采集；其他关键方向仍通过正常占用与接触守卫执行。
            if any(float(np.linalg.norm(qpos[:5] - old[:5])) < 1e-6 for old in visited_qposes):
                continue
            record_blockers = {
                str(name) for name in record.get("clutter_names", []) if str(name)
            }
            if (
                int(record.get("visible_point_count", 0)) == 0
                and record_blockers
                and record_blockers.issubset(reacquired_blockers)
            ):
                continue
            revisit_attempted.append(source_name)
            capture_view(
                f"post_clear_revisit_{revisit_index:02d}_{source_name}",
                qpos,
                len(qposes) + revisit_index,
                len(qposes) + len(revisit_plan),
                "post_clear_revisit",
                "match_pre_clear_target_view",
                camera_fovy=(
                    float(record["camera_fovy"])
                    if record.get("camera_fovy") is not None
                    else None
                ),
                source_view_name=source_name,
            )

    environment_survey: dict[str, object] = dict(
        refinement_source_scan.get("environment_survey", {}) or {}
    ) or {
        "enabled": False,
        "completed": False,
        "coverage_met": False,
        "coverage_ratio": 0.0,
        "successful_views": 0,
        "attempted_views": 0,
        "view_names": [],
    }

    def predicted_environment_cells(q: np.ndarray) -> set[int]:
        """Predict platform coverage for one real wrist-camera pose.

        中文：使用机器人运动学和广角相机视锥预测候选位姿的平台
        网格覆盖。不渲染、不读取物体位姿真值。

        Inputs / 输入:
            q: six-joint candidate command.

        Outputs / 输出:
            Workspace cell ids inside the candidate camera frustum.
        """

        scratch = mujoco.MjData(model)
        camera_id = int(model.camera(clutter_perception.WRIST_CAMERA_NAME).id)
        original_fovy = float(model.cam_fovy[camera_id])
        model.cam_fovy[camera_id] = float(cfg.ENVIRONMENT_SCAN_FOVY)
        try:
            active_view_planning.set_robot_only_state(mujoco, model, scratch, q)
            return clutter_perception.camera_workspace_cells(mujoco, model, scratch)
        finally:
            model.cam_fovy[camera_id] = original_fovy

    def predicted_target_search_cells(q: np.ndarray) -> set[int]:
        """Predict fine unresolved target cells framed by one fallback pose.

        English contract / 英文契约:
            Purpose: Rank fixed fallback poses by the target-sized regions they
                can inspect, while retaining legacy broad coverage as a tie
                breaker.
            Inputs: six-joint candidate command.
            Output: Fine workplane-grid ids inside the candidate frustum.
            Side effects: temporarily changes scratch-state camera FOV only.

        中文契约：
            用途：按候选能够检查的目标尺寸未解决区域排序固定回退视角，并把
                旧广域覆盖作为次级平局规则。
            输入：六关节候选指令。
            输出：候选视锥内的细工作台网格编号。
            副作用：只临时修改独立 scratch 状态对应的相机 FOV。
        """

        scratch = mujoco.MjData(model)
        camera_id = int(model.camera(clutter_perception.WRIST_CAMERA_NAME).id)
        original_fovy = float(model.cam_fovy[camera_id])
        model.cam_fovy[camera_id] = float(cfg.ENVIRONMENT_SCAN_FOVY)
        try:
            active_view_planning.set_robot_only_state(mujoco, model, scratch, q)
            return clutter_perception.camera_workplane_cells(
                mujoco,
                model,
                scratch,
            )
        finally:
            model.cam_fovy[camera_id] = original_fovy

    def run_hidden_target_environment_survey() -> dict[str, object]:
        """Run a coverage-driven wide survey after bootstrap target loss.

        中文：常规启动扫描仍无法看到目标时，从广角基础与补充
        候选池中选择能增加平台覆盖的安全视角。覆盖率和多视角数
        同时达标才停止，以避免仅观测到大障碍的同一表面。

        Outputs / 输出:
            JSON-safe survey audit with coverage, attempts, and successful views.
        """

        total_cells = max(1, len(clutter_perception.workspace_grid()[0]))
        successful_names: list[str] = []
        attempted_names: list[str] = []
        minimum_views = max(1, int(cfg.ENVIRONMENT_SCAN_MIN_VIEWS))
        coverage_goal = float(cfg.WORKSPACE_SCAN_MIN_PLANE_COVERAGE)
        fixed_low_gain_count = 0

        def current_cells() -> set[int]:
            """Return currently explained workplane cell identifiers.

            中文：返回当前已经解释的工作台网格编号集合。
            """

            return {int(cell) for cell in merge_current_views().get("workspace_cells", set())}

        def coverage_ratio() -> float:
            """Return the current explained-cell fraction.

            中文：返回当前已解释网格占全部工作台网格的比例。
            """

            return float(len(current_cells()) / total_cells)

        def current_search_state() -> workspace_nbv.WorkspaceCoverageState:
            """Return the latest observation-only hidden-target search state.

            English contract / 英文契约:
                Purpose: Rebuild target-placement hypotheses after every fixed
                    fallback view.
                Inputs: captured ``view_outputs`` from the enclosing workflow.
                Output: Immutable measured workspace search state.
                Side effects: none.

            中文契约：
                用途：每个固定回退视角后重建目标位置假设。
                输入：外层工作流已经采集的 ``view_outputs``。
                输出：不可变的实测工作区搜索状态。
                副作用：无。
            """

            merged = merge_current_views()
            merged["scene_epoch"] = int(scene_epoch)
            return workspace_nbv.build_workspace_coverage(
                merged,
                scene_epoch=scene_epoch,
                min_target_points=int(args.min_target_points),
            )

        def search_complete() -> bool:
            """Tell whether fixed fallback may stop under the active policy.

            English contract / 英文契约:
                Purpose: Use target-hypothesis completion when enabled and the
                    legacy coverage/view thresholds otherwise.
                Inputs: current fused view closure.
                Output: Boolean stop condition.
                Side effects: none.

            中文契约：
                用途：启用目标假设图时按假设是否解决停止；关闭时保留旧覆盖率
                    和视角数门限。
                输入：当前融合视角闭包。
                输出：是否可以停止固定回退扫描。
                副作用：无。
            """

            if bool(getattr(cfg, "TARGET_HYPOTHESIS_NBV_ENABLED", False)):
                return current_search_state().target_search_complete
            return coverage_ratio() >= coverage_goal and len(successful_names) >= minimum_views

        def distinct(candidates: list[tuple[str, np.ndarray]]) -> list[tuple[str, np.ndarray]]:
            """Remove failed or joint-space duplicate fallback views.

            中文：移除已经失败或关节空间重复的回退视角。
            """

            return [
                (name, q)
                for name, q in candidates
                if name not in failed_active_view_names
                and not any(
                    float(np.linalg.norm(q[:5] - old[:5])) < 0.10
                    for old in (*visited_qposes, *failed_active_view_qposes)
                )
            ]

        def execute_pool(candidates: list[tuple[str, np.ndarray]], max_attempts: int | None = None) -> None:
            """Execute one bounded pool of ranked fallback observations.

            中文：按排名执行一组有界的回退观测候选。
            """

            nonlocal fixed_low_gain_count
            remaining = distinct(candidates)
            attempts = 0
            while remaining and (max_attempts is None or attempts < max_attempts):
                if (
                    search_complete()
                    or fixed_low_gain_count >= int(cfg.GLOBAL_VIEW_LOW_GAIN_PATIENCE)
                ):
                    break
                covered = current_cells()
                state_before = current_search_state()
                priority_before = set(state_before.search_priority_cells)
                ranked = sorted(
                    remaining,
                    key=lambda item: (
                        -len(predicted_target_search_cells(item[1]) & priority_before),
                        -len(predicted_environment_cells(item[1]) - covered),
                        float(np.linalg.norm(item[1][:5] - np.asarray(data.ctrl[:5], dtype=np.float64))),
                        item[0],
                    ),
                )
                name, q = ranked[0]
                remaining = [item for item in remaining if item[0] != name]
                attempted_names.append(name)
                before_count = len(view_outputs)
                view_points, view_clutter = capture_view(
                    name,
                    q,
                    len(qposes) + len(attempted_names) - 1,
                    len(qposes) + len(attempted_names) + len(remaining),
                    "environment",
                    "hidden_target_workspace_coverage",
                    camera_fovy=float(cfg.ENVIRONMENT_SCAN_FOVY),
                )
                attempts += 1
                if len(view_outputs) > before_count and (view_points > 0 or view_clutter > 0):
                    successful_names.append(name)
                progress_state = current_search_state()
                resolved_regions = len(
                    state_before.search_priority_cells - progress_state.search_priority_cells
                )
                if bool(getattr(cfg, "TARGET_HYPOTHESIS_NBV_ENABLED", False)):
                    if resolved_regions < int(cfg.GLOBAL_VIEW_MIN_REAL_CELL_GAIN):
                        fixed_low_gain_count += 1
                    else:
                        fixed_low_gain_count = 0
                shape_runner.print_stage(
                    "environment coverage",
                    {
                        "view": name,
                        "coverage": f"{coverage_ratio():.3f}",
                        "resolved_target_regions": resolved_regions,
                        "target_regions": len(progress_state.search_priority_cells),
                        "search_reason": progress_state.target_search_reason,
                        "low_gain_count": fixed_low_gain_count,
                        "successful_views": len(successful_names),
                        "required_views": minimum_views,
                    },
                )
                if search_complete():
                    break

        execute_pool(robot_observation.environment_qposes(model))
        if (
            not search_complete()
            and fixed_low_gain_count < int(cfg.GLOBAL_VIEW_LOW_GAIN_PATIENCE)
        ):
            execute_pool(
                robot_observation.environment_qposes(model, supplemental=True),
                max_attempts=max(0, int(cfg.WORKSPACE_SCAN_MAX_EXTRA_VIEWS)),
            )
        # Return to the common planning seed when the observed path is safe.
        # Otherwise the final wide-survey pose can make an otherwise reachable
        # next-best view look unsafe under direct joint interpolation.
        # 若观测占用允许，普查结束后回到统一规划起点，避免最后一个
        # 大偏角普查位姿使后续 NBV 的直线关节路径被误判为不可达。
        home_q = np.clip(
            np.asarray(robot_observation.HOME, dtype=np.float64),
            model.jnt_range[:6, 0],
            model.jnt_range[:6, 1],
        )
        observed = merge_current_views()
        home_path = observed_path_safety.check_observed_joint_path(
            mujoco,
            model,
            data,
            home_q,
            observed.get("occupancies", {}).values(),
        )
        returned_home = False
        home_motion = None
        if home_path.safe:
            home_motion = move_verified_scan_segment(
                home_q,
                viewer=viewer,
                overlay=live_scene_overlay(
                    mujoco,
                    model,
                    data,
                    latest_fused.get,
                    "observe",
                ),
                guard=scan_motion_guard,
            )
            returned_home = bool(home_motion.completed)
        shape_runner.print_stage(
            "environment recovery",
            {
                "target": "HOME",
                "path_safe": home_path.safe,
                "returned": returned_home,
                "reason": (
                    home_path.reason
                    if not home_path.safe
                    else ("ok" if returned_home else home_motion.reason)
                ),
                **({} if home_motion is None else home_motion.to_log()),
            },
        )
        final_search_state = current_search_state()
        hypothesis_enabled = bool(getattr(cfg, "TARGET_HYPOTHESIS_NBV_ENABLED", False))
        result = {
            "enabled": True,
            "completed": True,
            "coverage_met": (
                final_search_state.target_search_complete
                if hypothesis_enabled
                else bool(
                    coverage_ratio() >= coverage_goal
                    and len(successful_names) >= minimum_views
                )
            ),
            "coverage_ratio": coverage_ratio(),
            "target_search_complete": final_search_state.target_search_complete,
            "target_search_reason": final_search_state.target_search_reason,
            "unresolved_target_regions": len(final_search_state.search_priority_cells),
            "likely_occluders": [
                {"name": name, "hypothesis_cells": count}
                for name, count in final_search_state.likely_occluders
            ],
            "fixed_low_gain_count": fixed_low_gain_count,
            "stop_reason": (
                final_search_state.target_search_reason
                if final_search_state.target_search_complete
                else (
                    "fixed_view_low_gain"
                    if fixed_low_gain_count >= int(cfg.GLOBAL_VIEW_LOW_GAIN_PATIENCE)
                    else "fixed_candidate_pool_exhausted"
                )
            ),
            "successful_views": len(successful_names),
            "attempted_views": len(attempted_names),
            "view_names": successful_names,
            "returned_home": returned_home,
        }
        shape_runner.print_stage(
            "environment survey",
            {
                "coverage": f"{result['coverage_ratio']:.3f}",
                "coverage_met": result["coverage_met"],
                "target_regions": result["unresolved_target_regions"],
                "search_reason": result["target_search_reason"],
                "stop": result["stop_reason"],
                "successful_views": result["successful_views"],
                "attempted_views": result["attempted_views"],
            },
        )
        return result

    def run_global_coverage_nbv() -> dict[str, object]:
        """Run the extracted workspace-NBV controller through live adapters.

        Input / 输入:
            Current workflow observation buffers, MuJoCo robot state, and CLI
            policy values captured by this closure.

        Output / 输出:
            JSON-safe survey audit returned by the workspace NBV controller.
        """

        def move_nbv_segment(
            qpose: np.ndarray,
            stage: str,
            use_proxy_collision_context: bool,
        ):
            """Execute one controller-requested segment with workflow guards.

            输入：目标关节位姿、显示阶段和代理碰撞上下文开关。
            输出：实测扫描运动结果。
            """

            if use_proxy_collision_context:
                with scan_proxy_collisions_disabled():
                    return move_verified_scan_segment(
                        qpose,
                        viewer=viewer,
                        overlay=live_scene_overlay(
                            mujoco,
                            model,
                            data,
                            latest_fused.get,
                            stage,
                        ),
                        guard=scan_motion_guard,
                    )
            return move_verified_scan_segment(
                qpose,
                viewer=viewer,
                overlay=live_scene_overlay(
                    mujoco,
                    model,
                    data,
                    latest_fused.get,
                    stage,
                ),
                guard=scan_motion_guard,
            )

        def capture_nbv_candidate(
            candidate,
            index: int,
            total: int,
        ) -> None:
            """Capture one selected endpoint through the shared scan routine.

            输入：已选候选及进度序号。输出：无；成功时追加一个 RGB-D 视角。
            """

            capture_view(
                candidate.name,
                candidate.qpos,
                index,
                total,
                "workspace_nbv",
                f"frontier={candidate.frontier_id}",
                camera_fovy=float(cfg.ENVIRONMENT_SCAN_FOVY),
            )

        runtime = workspace_nbv_controller.WorkspaceNBVRuntime(
            mujoco=mujoco,
            model=model,
            data=data,
            view_outputs=view_outputs,
            visited_qposes=visited_qposes,
            failed_qposes=failed_active_view_qposes,
            failed_names=failed_active_view_names,
            move_segment=move_nbv_segment,
            capture_candidate=capture_nbv_candidate,
            mark_view_failed=mark_active_view_failed,
            log_stage=lambda stage, fields: shape_runner.print_stage(
                stage,
                dict(fields),
            ),
            coverage_memory=coverage_memory,
            fusion_cache=fusion_cache,
            route_planner=getattr(args, "_nbv_route_planner_adapter", None),
        )
        request = workspace_nbv_controller.WorkspaceNBVRequest(
            scene_epoch=int(scene_epoch),
            min_target_points=int(args.min_target_points),
            scan_policy=str(args.workspace_scan_policy),
            backend_name=str(nbv_backend.name),
            bootstrap_view_count=len(qposes),
            requested_max_views=int(args.max_active_views),
        )
        return workspace_nbv_controller.run_workspace_survey(runtime, request)

    scan = complete_scan(merge_current_views())
    scan["scene_epoch"] = int(scene_epoch)
    if (
        not refinement_only
        and
        bool(getattr(cfg, "HIDDEN_TARGET_ENVIRONMENT_SURVEY_ENABLED", False))
        and args.active_view_planning
        and args.observation_mode != "single"
        and (
            args.workspace_scan_policy == "dynamic_only"
            or nbv_backend.name == "safe_roadmap"
            or len(np.asarray(scan["target_points"], dtype=np.float64)) < int(args.min_target_points)
        )
    ):
        if bool(getattr(cfg, "GLOBAL_COVERAGE_NBV_ENABLED", False)):
            environment_survey = run_global_coverage_nbv()
        scan = complete_scan(merge_current_views())
        scan["scene_epoch"] = int(scene_epoch)
        if (
            args.workspace_scan_policy == "dynamic_only"
            and not bool(environment_survey.get("coverage_met", False))
        ):
            scan["environment_survey"] = environment_survey
            scan["scan_failure_reason"] = str(
                environment_survey.get(
                    "stop_reason", "dynamic_coverage_unreachable"
                )
            )
            # Keep the failure, but still finalize contact/revisit evidence and
            # the measured return route below. Missing metadata is not safety.
            # 保留扫描失败，但仍经统一收尾输出接触、重访和实测回撤路线；
            # 不能把缺失的记录解释为没有接触或没有重定位尝试。
    scan["environment_survey"] = environment_survey
    if (
        not refinement_only
        and not scan.get("scan_failure_reason")
        and not bool(getattr(args, "stop_after_workspace_survey", False))
        and args.active_view_planning
        and args.observation_mode != "single"
    ):
        for active_idx in range(max(0, int(args.max_active_views))):
            target_points = np.asarray(scan["target_points"], dtype=np.float64)
            target_evidence = target_observation_ready(scan, args)
            uncertain_names = set(str(name) for name in scan.get("occupancy_uncertain", []))
            if len(target_points) < args.min_target_points:
                relevant_blocker_names = {item.name for item in scan.get("clutter", [])}
            else:
                relevant_blocker_names = {item.name for item in scan.get("grasp_blockers", [])}
            uncertain_blockers = sorted(uncertain_names & relevant_blocker_names)
            uncertainty = scan.get("target_uncertainty", {})
            unknown_ratio = float(uncertainty.get("unknown_surface_ratio", 1.0))
            path_safety = nbv_policy.build_provisional_path_safety(
                scan,
                corridor_length=float(cfg.HYBRID_NBV_PATH_CORRIDOR_LENGTH),
                corridor_half_width=float(cfg.HYBRID_NBV_PATH_CORRIDOR_HALF_WIDTH),
                max_unknown_ratio=float(cfg.HYBRID_NBV_PATH_MAX_UNKNOWN_RATIO),
            )
            survey_coverage_met = bool(
                environment_survey.get("survey_ready", False)
            )
            phase_decision = nbv_backend.decide(
                nbv_policy.NBVEvidence(
                    coverage_met=survey_coverage_met,
                    target_ready=bool(target_evidence["ready"]),
                    target_point_count=int(len(target_points)),
                    unknown_surface_ratio=unknown_ratio,
                    has_grasp_blockers=bool(scan.get("grasp_blockers", [])),
                    uncertain_blockers=tuple(uncertain_blockers),
                    active_view_index=int(active_idx),
                    last_active_view_low_gain=bool(last_active_view_low_gain),
                    max_unknown_surface_ratio=float(args.max_unknown_surface_ratio),
                    path_safety=path_safety,
                )
            )
            active_view_search["backend"] = nbv_backend.name
            active_view_search["phase"] = phase_decision.phase.value
            active_view_search["phase_reason"] = phase_decision.reason
            active_view_search["path_safety"] = path_safety.to_json()
            if phase_decision.phase == nbv_policy.NBVPhase.WORKSPACE:
                active_view_search["exhausted"] = True
                active_view_search["stop_reason"] = "workspace_coverage_incomplete"
                break
            if not phase_decision.continue_scanning:
                active_view_search["stop_reason"] = phase_decision.reason
                break
            active_view_search["requested"] = True
            shadow_priority_state = workspace_nbv.build_workspace_coverage(
                scan,
                scene_epoch=scene_epoch,
                min_target_points=int(args.min_target_points),
            )
            candidates, uncertainty = active_view_planning.rank_active_view_candidates(
                mujoco,
                model,
                data,
                scan,
                visited_qposes,
                {str(view.get("name", "")) for view in view_outputs} | failed_active_view_names,
                failed_active_view_faces,
                # ``args.min_target_points`` confirms that the target exists;
                # it is not enough evidence to abandon blocker-shadow search.
                # Keep the active-view planner in shadow-aware mode until the
                # same real-point threshold used by the grasp-ready contract.
                # ``args.min_target_points`` 只确认目标已经出现，不足以结束
                # 障碍阴影探索；活动视角规划器应继续使用与抓取就绪契约
                # 相同的真实点数门槛。
                minimum_target_points=max(
                    int(args.min_target_points),
                    int(getattr(cfg, "CLUTTER_GRASP_READY_TARGET_POINTS", 700)),
                ),
                path_safety_cells=(
                    set(phase_decision.priority_cells)
                    if phase_decision.phase == nbv_policy.NBVPhase.PATH_SAFETY
                    else None
                ),
                shadow_priorities=shadow_priority_state.likely_occluders,
                failed_search_keys=failed_active_view_search_keys,
            )
            selection_min_gain = float(args.min_view_gain)
            target_search_mode = str(uncertainty.get("reason", "")).startswith("target_search_")
            if target_search_mode or not bool(target_evidence["point_ready"]):
                # Low estimated visibility is expected before the missing
                # target is found, and a nearly complete surface may still need
                # one distinct view to satisfy the real-point requirement.
                # Search must explore rather than interpreting the normal gain
                # floor as permission to stop.
                # 目标尚未找到，或表面已较完整但真实点数仍不足时，
                # 不让普通收益门槛提前结束补扫。
                selection_min_gain = 0.0
            eligible_candidates = [
                item for item in candidates if float(item.score) >= selection_min_gain
            ]
            candidate = None
            camera_route = None
            shadow_tier_audit: list[dict[str, object]] = []
            shadow_route_budget_exhausted = False
            shadow_route_planning_session = None
            if target_search_mode and nbv_backend.name == "safe_roadmap":
                # Shadow benefit is a hard blocker tier. Route cost and expected
                # visibility rank candidates only inside that tier. We move to
                # the next blocker only after every candidate in the current
                # tier has failed the shared whole-arm/pad route checker.
                # 阴影收益是障碍层级硬排序；路径代价只在层内排序。
                candidate_tiers = active_view_planning.target_search_candidate_tiers(
                    eligible_candidates
                )
                tiers_by_rank = {
                    int(items[0].shadow_priority_rank): items
                    for items in candidate_tiers
                    if items
                }
                shadow_route_planning_session = (
                    workspace_nbv.SafeCameraRoutePlanningSession.create(
                        mujoco,
                        model,
                        scan,
                        shadow_priority_state,
                    )
                )
                for priority_rank, (blocker_name, hypothesis_cells) in enumerate(
                    shadow_priority_state.likely_occluders
                ):
                    tier_candidates = tiers_by_rank.get(priority_rank, ())
                    if not tier_candidates:
                        suppressed_faces = sorted(
                            face
                            for blocker, face in failed_active_view_search_keys
                            if blocker == blocker_name
                        )
                        shadow_tier_audit.append(
                            {
                                "priority_rank": int(priority_rank),
                                "blocker": str(blocker_name),
                                "hypothesis_cells": int(hypothesis_cells),
                                "candidate_routes": [],
                                "suppressed_faces": suppressed_faces,
                                "outcome": (
                                    "all_candidates_suppressed"
                                    if suppressed_faces
                                    else "no_ranked_candidate"
                                ),
                            }
                        )
                        continue
                    tier_record: dict[str, object] = {
                        "priority_rank": int(priority_rank),
                        "blocker": str(blocker_name),
                        "hypothesis_cells": int(hypothesis_cells),
                        "candidate_routes": [],
                        "outcome": "all_routes_unavailable",
                    }
                    shadow_tier_audit.append(tier_record)
                    safe_route_choices: list[
                        tuple[float, float, str, object, object, dict[str, object]]
                    ] = []
                    safe_route_limit = max(
                        1,
                        int(getattr(cfg, "TARGET_SEARCH_SAFE_ROUTE_COMPARE_LIMIT", 4)),
                    )
                    route_attempt_limit = max(
                        1,
                        int(getattr(cfg, "TARGET_SEARCH_SAFE_ROUTE_ATTEMPT_LIMIT", 8)),
                    )
                    attempted_candidates = tuple(tier_candidates[:route_attempt_limit])
                    tier_record["candidate_count"] = len(tier_candidates)
                    tier_record["route_attempt_limit"] = route_attempt_limit
                    tier_record["route_attempt_count"] = 0
                    for item in attempted_candidates:
                        tier_record["route_attempt_count"] += 1
                        route = workspace_nbv.plan_safe_camera_route(
                            mujoco,
                            model,
                            data,
                            np.asarray(item.qpos, dtype=np.float64),
                            scan,
                            shadow_priority_state,
                            route_policy="safe_roadmap",
                            endpoint_validator=lambda endpoint, selected=item: (
                                active_view_planning.target_search_endpoint_reason(
                                    mujoco,
                                    model,
                                    data,
                                    scan,
                                    selected.blocker_name,
                                    endpoint,
                                )
                            ),
                            verified_route_prefixes=verified_scan_route_prefixes(),
                            planning_session=shadow_route_planning_session,
                            route_planner=getattr(
                                args,
                                "_nbv_route_planner_adapter",
                                None,
                            ),
                        )
                        route_record = {"candidate": item.name, **route.to_json()}
                        tier_record["candidate_routes"].append(route_record)
                        if route.available:
                            endpoint_metrics = active_view_planning.target_search_endpoint_metrics(
                                mujoco,
                                model,
                                data,
                                scan,
                                item.blocker_name,
                                np.asarray(route.qposes[-1], dtype=np.float64),
                            )
                            utility = float(endpoint_metrics["score"]) - float(
                                cfg.GLOBAL_VIEW_ROUTE_COST_WEIGHT
                            ) * float(route.cost)
                            route_record["endpoint_metrics"] = endpoint_metrics
                            route_record["selection_utility"] = utility
                            safe_route_choices.append(
                                (
                                    utility,
                                    float(endpoint_metrics["score"]),
                                    item.name,
                                    item,
                                    route,
                                    endpoint_metrics,
                                )
                            )
                            if len(safe_route_choices) >= safe_route_limit:
                                break
                            continue
                        mark_active_view_failed(item.name, item.qpos)
                    if safe_route_choices:
                        (
                            _,
                            _,
                            _,
                            candidate,
                            camera_route,
                            selected_endpoint_metrics,
                        ) = max(
                            safe_route_choices,
                            key=lambda choice: (
                                choice[0],
                                choice[1],
                                -float(choice[4].cost),
                                choice[2],
                            ),
                        )
                        tier_record["outcome"] = "selected_best_safe_route"
                        tier_record["selected_candidate"] = candidate.name
                        tier_record["selected_endpoint_metrics"] = selected_endpoint_metrics
                        break
                    if len(tier_candidates) > len(attempted_candidates):
                        tier_record["unattempted_candidate_count"] = (
                            len(tier_candidates) - len(attempted_candidates)
                        )
                        if not safe_route_choices:
                            # Preserve hard shadow ordering: an intentionally
                            # bounded top tier is handed back to the clear-action
                            # workflow instead of silently trying a lower-value
                            # blocker whose routes happened to be cheaper.
                            # 保留阴影硬排序：最高层达到确定性尝试预算后，
                            # 交回清障流程，而不是偷偷改试低收益障碍。
                            tier_record["outcome"] = "route_attempt_budget_exhausted"
                            shadow_route_budget_exhausted = True
                            break
                    if candidate is not None:
                        break
            else:
                candidate = eligible_candidates[0] if eligible_candidates else None
            debug = {
                **uncertainty,
                "candidates": [item.to_json() for item in candidates[:12]],
                "ranking_policy": (
                    "shadow_tier"
                    if target_search_mode and nbv_backend.name == "safe_roadmap"
                    else "heuristic"
                ),
                "min_gain": float(selection_min_gain),
                "failed_active_view_faces": sorted(failed_active_view_faces),
                "failed_target_search_keys": [
                    {"blocker": blocker, "face": face}
                    for blocker, face in sorted(failed_active_view_search_keys)
                ],
                "shadow_tier_audit": shadow_tier_audit,
                "shadow_route_planning_cache": (
                    shadow_route_planning_session.to_json()
                    if shadow_route_planning_session is not None
                    else None
                ),
                "shadow_route_budget_exhausted": shadow_route_budget_exhausted,
                "nbv_backend": nbv_backend.name,
                "nbv_phase": phase_decision.phase.value,
                "nbv_phase_reason": phase_decision.reason,
                "path_safety": path_safety.to_json(),
            }
            debug_record = {
                "scan_index": active_idx,
                "selected": None if candidate is None else candidate.to_json(),
                "selection": (
                    "shadow_tier_first_safe"
                    if candidate is not None and target_search_mode
                    else (
                        "heuristic_top1"
                        if candidate is not None
                        else "no_candidate_above_min_gain"
                    )
                ),
                "debug": debug,
            }
            active_debug_records.append(debug_record)
            write_active_debug(active_idx, debug_record)
            shape_runner.print_stage(
                "active view",
                {
                    "unknown_surface_ratio": f"{float(debug.get('unknown_surface_ratio', 1.0)):.3f}",
                    "occluded_by": debug.get("occluded_by") or "-",
                    "selected": candidate.name if candidate is not None else "-",
                    "gain": f"{candidate.expected_gain:.3f}" if candidate is not None else "0.000",
                    "los": f"{candidate.line_of_sight_score:.3f}" if candidate is not None else "0.000",
                    "surface": (
                        f"{candidate.expected_visible_surface_ratio:.3f}" if candidate is not None else "0.000"
                    ),
                    "geometry": candidate.occlusion_geometry if candidate is not None else "-",
                    "rank": (
                        candidate.shadow_priority_rank
                        if candidate is not None and target_search_mode
                        else (0 if candidate is not None else "-")
                    ),
                    "shadow_blocker": (
                        candidate.blocker_name if candidate is not None else "-"
                    ),
                    "hypothesis_cells": (
                        candidate.hypothesis_cells if candidate is not None else 0
                    ),
                    "policy": (
                        "shadow_tier" if target_search_mode else "heuristic"
                    ),
                    "backend": nbv_backend.name,
                    "phase": phase_decision.phase.value,
                    "reason": (
                        "shadow_tier_first_safe"
                        if candidate is not None and target_search_mode
                        else ("heuristic_top1" if candidate is not None else "no_gain")
                    ),
                    "path_overlap": (
                        f"{candidate.path_safety_overlap:.3f}"
                        if candidate is not None
                        else "0.000"
                    ),
                    "uncertain_blockers": ",".join(uncertain_blockers) or "-",
                },
            )
            if candidate is None:
                active_view_search["exhausted"] = True
                active_view_search["stop_reason"] = (
                    "target_search_route_attempt_budget_exhausted"
                    if shadow_route_budget_exhausted
                    else "no_safe_or_informative_view"
                )
                break
            execution_name = candidate.name
            execution_qpose = np.asarray(candidate.qpos, dtype=np.float64)
            if nbv_backend.name == "safe_roadmap":
                route_state = workspace_nbv.build_workspace_coverage(
                    scan,
                    scene_epoch=scene_epoch,
                    min_target_points=int(args.min_target_points),
                )
                if camera_route is None:
                    camera_route = workspace_nbv.plan_safe_camera_route(
                        mujoco,
                        model,
                        data,
                        execution_qpose,
                        scan,
                        route_state,
                        route_policy="safe_roadmap",
                        verified_route_prefixes=verified_scan_route_prefixes(),
                        route_planner=getattr(
                            args,
                            "_nbv_route_planner_adapter",
                            None,
                        ),
                    )
                debug_record["safe_camera_route"] = camera_route.to_json()
                write_active_debug(active_idx, debug_record)
                if not camera_route.available:
                    mark_active_view_failed(candidate.name, candidate.qpos)
                    if not target_search_mode:
                        failed_active_view_faces.add(candidate.face)
                    shape_runner.print_stage(
                        "active view route unavailable",
                        {
                            "view": candidate.name,
                            "rejections": len(camera_route.rejections),
                            "pad_rejections": sum(
                                1
                                for item in camera_route.rejections
                                if str(item.get("robot_geom", ""))
                                in {"fixed_pad_col", "moving_pad_col"}
                            ),
                            "action": "try_next_candidate",
                        },
                    )
                    continue
                route_failed = False
                for route_index, transit_qpose in enumerate(camera_route.qposes[:-1]):
                    transit_check = observed_path_safety.check_observed_joint_path(
                        mujoco,
                        model,
                        data,
                        transit_qpose,
                        scan.get("occupancies", {}).values(),
                        ignored_robot_geoms=tuple(
                            getattr(cfg, "GLOBAL_VIEW_IGNORED_PROXY_GEOMS", ())
                        ),
                    )
                    if not transit_check.safe:
                        route_failed = True
                        debug_record["runtime_route_failure"] = {
                            "waypoint": route_index,
                            **transit_check.to_log(),
                        }
                        break
                    with scan_proxy_collisions_disabled():
                        motion_result = move_verified_scan_segment(
                            transit_qpose,
                            viewer=viewer,
                            overlay=live_scene_overlay(
                                mujoco,
                                model,
                                data,
                                latest_fused.get,
                                "active_view_transit",
                            ),
                            guard=scan_motion_guard,
                        )
                    if not motion_result.completed:
                        route_failed = True
                        debug_record["runtime_route_failure"] = {
                            "waypoint": route_index,
                            "reason": motion_result.reason,
                            "contacts": list(motion_result.contacts),
                            **motion_result.to_log(),
                        }
                        break
                if route_failed:
                    write_active_debug(active_idx, debug_record)
                    mark_active_view_failed(candidate.name)
                    if target_search_mode:
                        failed_active_view_search_keys.add(
                            (candidate.blocker_name, candidate.face)
                        )
                    else:
                        failed_active_view_faces.add(candidate.face)
                    continue
                execution_qpose = np.asarray(camera_route.qposes[-1], dtype=np.float64)
                if str(camera_route.mode).startswith("safe_prefix["):
                    progress = float(
                        (camera_route.warnings or ({},))[0].get(
                            "route_progress",
                            0.0,
                        )
                    )
                    execution_name = (
                        f"{candidate.name}__safe_prefix_"
                        f"{int(round(100.0 * progress)):02d}"
                    )
            active_view_search["selected_views"] = int(active_view_search["selected_views"]) + 1
            view_points, view_clutter = capture_view(
                execution_name,
                execution_qpose,
                len(qposes) + active_idx,
                len(qposes) + int(args.max_active_views),
                "active",
                candidate.reason,
            )
            shadow_before = int(
                dict(shadow_priority_state.likely_occluders).get(
                    candidate.blocker_name,
                    0,
                )
            )
            scan = complete_scan(merge_current_views())
            scan["scene_epoch"] = int(scene_epoch)
            scan["environment_survey"] = environment_survey
            shadow_after_state = workspace_nbv.build_workspace_coverage(
                scan,
                scene_epoch=scene_epoch,
                min_target_points=int(args.min_target_points),
            )
            shadow_after = int(
                dict(shadow_after_state.likely_occluders).get(
                    candidate.blocker_name,
                    0,
                )
            )
            shadow_reduction = max(0, shadow_before - shadow_after)
            debug_record["shadow_observation"] = {
                "blocker": candidate.blocker_name or "-",
                "before_cells": shadow_before,
                "after_cells": shadow_after,
                "reduced_cells": shadow_reduction,
            }
            write_active_debug(active_idx, debug_record)
            last_active_view_low_gain = bool(
                shadow_reduction <= 0
                if target_search_mode
                else view_points < int(cfg.ACTIVE_VIEW_MIN_FACE_POINTS)
            )
            if last_active_view_low_gain:
                active_view_search["low_gain_views"] = int(active_view_search["low_gain_views"]) + 1
                mark_active_view_failed(execution_name, execution_qpose)
                if target_search_mode:
                    failed_active_view_search_keys.add(
                        (candidate.blocker_name, candidate.face)
                    )
                else:
                    failed_active_view_faces.add(candidate.face)
                shape_runner.print_stage(
                    "active view retry",
                    {
                        "reason": "low_observed_gain",
                        "view": candidate.name,
                        "suppressed_face": candidate.face,
                        "shadow_blocker": candidate.blocker_name or "-",
                        "shadow_reduction": shadow_reduction,
                        "points": view_points,
                        "clutter": view_clutter,
                    },
                )
                continue
        else:
            if bool(active_view_search["requested"]):
                active_view_search["exhausted"] = True
                active_view_search["stop_reason"] = "view_budget_exhausted"
    scan["active_view_debug"] = active_debug_records
    scan["active_view_search"] = (
        dict(refinement_source_scan.get("active_view_search", {}) or {})
        if refinement_only
        else active_view_search
    )
    scan["environment_survey"] = environment_survey
    scan["blocker_geometry_refinement"] = blocker_refinement
    scan["scan_motion_contacts"] = sorted(scan_motion_contacts)
    scan["verified_scan_terminal_qpose"] = np.asarray(
        data.qpos[:6], dtype=np.float64
    ).copy()
    scan["verified_scan_return_qposes"] = tuple(
        start.copy() for start in reversed(verified_scan_segment_starts)
    )
    final_path_safety = nbv_policy.build_provisional_path_safety(
        scan,
        corridor_length=float(cfg.HYBRID_NBV_PATH_CORRIDOR_LENGTH),
        corridor_half_width=float(cfg.HYBRID_NBV_PATH_CORRIDOR_HALF_WIDTH),
        max_unknown_ratio=float(cfg.HYBRID_NBV_PATH_MAX_UNKNOWN_RATIO),
    )
    scan["nbv_backend"] = nbv_backend.name
    scan["path_safety_observation"] = final_path_safety.to_json()
    matched_revisit_names = {
        str(view.get("source_view_name", ""))
        for view in view_outputs
        if str(view.get("source_view_name", ""))
        in {str(record.get("source_view_name", "")) for record in revisit_plan}
    }
    scan["post_clear_revisit"] = {
        "requested": [str(record.get("source_view_name", "")) for record in revisit_plan],
        "attempted": revisit_attempted,
        "matched": sorted(matched_revisit_names),
        "complete": bool(revisit_plan) and len(matched_revisit_names) == len(revisit_plan),
    }
    scan["post_clear_reacquisition"] = {
        "requested": [str(hint.get("blocker", "")) for hint in reacquisition_plan],
        "attempts": reacquisition_attempts,
        "matched": sorted(reacquired_blockers),
        "complete": bool(reacquisition_plan)
        and all(
            str(hint.get("blocker", "")) in reacquired_blockers
            for hint in reacquisition_plan
        ),
    }
    scan["post_clear_revisit_target_points"] = target_points_for_revisit_views(scan, revisit_plan)

    target_points = np.asarray(scan["target_points"], dtype=np.float64)
    space_search = occluded_space_search_state(scan, args)
    if target_search_context_required(scan, args, space_search):
        camera_id = int(model.camera(clutter_perception.WRIST_CAMERA_NAME).id)
        hypotheses = active_view_planning.target_search_hypotheses(scan, data.cam_xpos[camera_id])
        scan["target_search_hypotheses"] = hypotheses
        # ``space_search`` puts workspace-NBV shadow evidence first while the
        # target is still below the reliable point threshold, then appends any
        # sparse-target and geometric-shadow candidates.
        # 目标仍低于可靠点数门限时，先采用工作空间 NBV 的阴影网格排序，再
        # 补充稀疏目标证据和几何阴影候选。
        scan["likely_occluders"] = list(
            dict.fromkeys(
                [*space_search["occluders"], *(str(item["blocker"]) for item in hypotheses)]
            )
        )
        space_search["occluders"] = list(scan["likely_occluders"])
    scan["space_search"] = space_search
    if len(target_points) < args.min_target_points:
        scan["target_search_exhausted"] = True
        if "target_search_hypotheses" not in scan:
            camera_id = int(model.camera(clutter_perception.WRIST_CAMERA_NAME).id)
            hypotheses = active_view_planning.target_search_hypotheses(scan, data.cam_xpos[camera_id])
            scan["target_search_hypotheses"] = hypotheses
            scan["likely_occluders"] = list(dict.fromkeys(str(item["blocker"]) for item in hypotheses))
        shape_runner.print_stage(
            "scan incomplete",
            {
                "reason": "target_search_exhausted",
                "target_points": int(len(target_points)),
                "required": int(args.min_target_points),
                "clutter_seen": len(scan.get("clutter", [])),
                "likely_occluders": ",".join(scan["likely_occluders"]) or "-",
                "shadow_evidence": ",".join(
                    f"{item.get('name', '?')}:{int(item.get('hypothesis_cells', 0))}"
                    for item in scan.get("environment_survey", {}).get(
                        "likely_occluders", []
                    )
                    if isinstance(item, dict)
                )
                or "-",
                "action": "return_for_search_clear",
            },
        )
        return scan
    if space_search["reveal_required"]:
        shape_runner.print_stage(
            "occluded space unresolved",
            {
                "reason": space_search["reason"],
                "target_points": space_search["target_points"],
                "reliable_target_points": space_search["reliable_target_points"],
                "unknown_surface_ratio": f"{space_search['unknown_surface_ratio']:.3f}",
                "active_view_stop": active_view_search["stop_reason"],
                "likely_occluders": ",".join(scan["likely_occluders"]) or "-",
                "action": "return_for_target_reveal_push",
            },
        )
    shape_runner.print_stage(
        "scan summary",
        {
            "target_points": int(len(target_points)),
            "planning_points": int(len(np.asarray(scan["planning_target_points"]))),
            "completion": "on" if scan["target_completion"].get("enabled") else "off",
            "active_views": len(active_debug_records),
            "unknown_surface_ratio": f"{float(scan.get('target_uncertainty', {}).get('unknown_surface_ratio', 1.0)):.3f}",
            "occluded_by": scan.get("target_uncertainty", {}).get("occluded_by") or "-",
            "clutter_seen": len(scan["clutter"]),
            "grasp_blockers": len(scan["grasp_blockers"]),
            "blocker_names": ",".join(item.name for item in scan["grasp_blockers"]) or "-",
            "occupancy_uncertain": ",".join(scan.get("occupancy_uncertain", [])) or "-",
        },
    )
    completion = scan["target_completion"]
    if completion.get("enabled"):
        shape_runner.print_stage(
            "target completion",
            {
                "symmetry": completion.get("symmetry", "-"),
                "visible": completion.get("visible_points", "-"),
                "completed": completion.get("completed_points", "-"),
                "estimated_mins": np.round(np.asarray(completion["estimated_mins"]), 4).tolist(),
                "estimated_maxs": np.round(np.asarray(completion["estimated_maxs"]), 4).tolist(),
            },
        )
    for item in scan["grasp_blockers"]:
        shape_runner.print_stage(
            "blocker",
            {
                "name": item.name,
                "points": len(item.points),
                "mins": np.round(item.mins, 4).tolist(),
                "maxs": np.round(item.maxs, 4).tolist(),
                "raw_mins": np.round(item.raw_mins, 4).tolist() if item.raw_mins is not None else "-",
                "raw_maxs": np.round(item.raw_maxs, 4).tolist() if item.raw_maxs is not None else "-",
                "occupancy_confidence": f"{item.occupancy.confidence:.3f}" if item.occupancy is not None else "-",
                "center_spread": f"{item.occupancy.center_spread:.4f}" if item.occupancy is not None else "-",
                "center_spread_limit": f"{item.occupancy.center_spread_limit:.4f}" if item.occupancy is not None else "-",
                "center_spread_ratio": f"{item.occupancy.center_spread_ratio:.3f}" if item.occupancy is not None else "-",
            },
        )
    return scan
