"""Task evidence, temporal authorization, and clear verification.

中文：统一计算任务证据、授权时序转换，并验证一次清障事务的结果。

Inputs / 输入:
    Frozen RGB-D scan dictionaries, task budgets, supervisor events, and one
    pending clear transaction.
    冻结的 RGB-D 扫描字典、任务预算、监督器事件和一个待验证清障事务。

Outputs / 输出:
    Immutable-style evidence dictionaries or explicit supervisor/coordinator
    directives. This module never moves the robot or captures a camera frame.
    返回证据字典或明确的监督器/协调器指令；本模块不移动机器人，也不采图。
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence

import numpy as np

import clear_action_coordinator
import config as cfg
import task_supervisor


def observed_target_summary(scan: dict[str, object]) -> dict[str, object]:
    """Summarize the target from the latest observed point cloud.

    中文：仅从最新目标点云计算点数、AABB 和中心，不读取目标真值位姿。

    Inputs / 输入:
        scan: merged RGB-D scan returned by perceive_easy_scene.
        ``perceive_easy_scene`` 返回的融合扫描。

    Outputs / 输出:
        JSON-like summary with point count, AABB, and center. Empty scans are
        marked invalid so callers do not silently use unavailable information.
        点数、AABB、中心和有效标志；空点云明确标记为无效。
    """

    points = np.asarray(scan.get("target_points", np.empty((0, 3))), dtype=np.float64)
    if len(points) < 3:
        return {"valid": False, "count": int(len(points))}
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    sample_limit = max(
        3,
        int(getattr(cfg, "POST_CLEAR_TARGET_SUPPORT_MAX_SAMPLES", 96)),
    )
    order = np.lexsort((points[:, 1], points[:, 0]))
    sample_indices = order[
        np.linspace(0, len(order) - 1, min(sample_limit, len(order)), dtype=int)
    ]
    return {
        "valid": True,
        "count": int(len(points)),
        "mins": mins,
        "maxs": maxs,
        "center": (mins + maxs) / 2.0,
        "xy_samples": points[sample_indices, :2].copy(),
    }


def observed_target_summary_from_points(points: np.ndarray) -> dict[str, object]:
    """Build the normal observed-target summary from explicit points.

    中文：从显式目标点云构建标准目标观测摘要。

    Inputs / 输入:
        Finite target XYZ samples. / 有限的目标 XYZ 点。
    Outputs / 输出:
        The same summary schema produced for a merged scan.
        返回与融合扫描相同结构的目标摘要。
    """

    return observed_target_summary({"target_points": np.asarray(points, dtype=np.float64)})


def target_clear_geometry_ready(
    scan: dict[str, object],
    args: argparse.Namespace,
) -> bool:
    """Return whether observed target points safely anchor workspace clearing.

    This is intentionally weaker than grasp readiness: a partial target cloud
    may still need clearing and rescanning, but it can locate the conservative
    60 mm target workspace. Only a completely missing or sub-threshold target
    uses the shadow-only reveal planner.

    中文：判断真实可见目标点是否足以定位清障工作区。该条件比抓取就绪更宽松：
    部分点云仍需清障后重扫，但已能锚定保守的 60 mm 目标工作区；只有目标
    完全缺失或点数未达到基础门限时，才使用纯阴影揭露推动。
    """

    points = np.asarray(scan.get("target_points", np.empty((0, 3))), dtype=np.float64)
    required = max(3, int(getattr(args, "min_target_points", 3)))
    return bool(len(points) >= required)


def target_exposure_state(
    scan: dict[str, object],
    args: argparse.Namespace,
    workspace_intruders: list[tuple[object, float]],
) -> dict[str, object]:
    """Audit whether perception and clearing have fully exposed the target.

    English contract:
        Inputs are the fused robot-observed target cloud, its uncertainty
        estimate, the configured point/surface thresholds, and blockers found
        by the normal target-workspace check.
        Output is a JSON-safe exposure decision. No simulator object pose truth
        or grasp outcome is used.

    中文契约：
        输入为机器人融合得到的目标点云、不确定性、点数/表面比例门限，以及
        常规目标工作区检查发现的障碍。输出是可写入 JSON 的暴露判定；不使用
        仿真物体位姿真值，也不依赖抓取是否成功。
    """

    points = np.asarray(scan.get("target_points", np.empty((0, 3))), dtype=np.float64)
    visible_points = int(len(points))
    required_points = max(
        3,
        int(getattr(args, "min_target_points", 3)),
        int(getattr(cfg, "CLUTTER_GRASP_READY_TARGET_POINTS", 700)),
    )
    uncertainty = dict(scan.get("target_uncertainty", {}) or {})
    unknown_ratio = float(np.clip(uncertainty.get("unknown_surface_ratio", 1.0), 0.0, 1.0))
    observed_surface_ratio = float(1.0 - unknown_ratio)
    required_surface_ratio = float(
        np.clip(getattr(args, "min_exposure_surface_ratio", 0.70), 0.0, 1.0)
    )
    blocker_names = [str(item.name) for item, _ in workspace_intruders]
    point_ready = visible_points >= required_points
    surface_ready = observed_surface_ratio + 1e-9 >= required_surface_ratio
    workspace_clear = not blocker_names
    exposed = bool(point_ready and surface_ready and workspace_clear)
    if not point_ready:
        reason = "insufficient_target_points"
    elif not surface_ready:
        reason = "insufficient_observed_surface"
    elif not workspace_clear:
        reason = "target_workspace_blocked"
    else:
        reason = "target_exposed"
    return {
        "exposed": exposed,
        "reason": reason,
        "visible_target_points": visible_points,
        "required_target_points": required_points,
        "unknown_surface_ratio": unknown_ratio,
        "observed_surface_ratio": observed_surface_ratio,
        "required_surface_ratio": required_surface_ratio,
        "workspace_clear": workspace_clear,
        "workspace_radius": float(getattr(cfg, "TARGET_WORKSPACE_RADIUS", 0.060)),
        "workspace_blockers": blocker_names,
        "point_ready": point_ready,
        "surface_ready": surface_ready,
    }


def target_observation_ready(
    scan: dict[str, object],
    args: argparse.Namespace,
) -> dict[str, object]:
    """Return the point/surface evidence gate before target-workspace clearing.

    English: this deliberately ignores workspace blockers; it answers only
    whether the target has at least 700 real points and 70% observed surface.
    中文：这里只判断目标是否达到至少 700 个真实点和 70% 观测表面，不把
    工作区障碍混入该证据门槛。
    """

    state = target_exposure_state(scan, args, [])
    return {
        "ready": bool(state["point_ready"] and state["surface_ready"]),
        **state,
    }


def direct_grasp_opportunity_ready(
    scan: dict[str, object],
    args: argparse.Namespace,
    workspace_intruders: Sequence[tuple[object, float]],
    scene_epoch: int,
    attempted_epochs: set[int],
) -> bool:
    """Allow one direct GraspNet attempt before workspace clearing.

    Inputs / 输入:
        Current robot-observed scan, runtime arguments, observed workspace
        intruders, scene epoch, and epochs already attempted.
        当前机器人观测、运行参数、工作区障碍、场景 epoch 和已尝试 epoch。

    Output / 输出:
        ``True`` only when at least the reliable target point count is present,
        clutter still enters the conservative workspace sphere, and no direct
        attempt has been made for this unchanged scene. Exposure-only runs never
        load GraspNet through this branch.
        仅当目标点数达标、保守工作区仍被侵入，且当前场景尚未
        直接抓取时返回 ``True``。只验证暴露的运行不会加载 GraspNet。
    """

    if not bool(
        getattr(cfg, "DIRECT_GRASP_BEFORE_WORKSPACE_CLEAR_ENABLED", False)
    ):
        return False
    if bool(getattr(args, "stop_after_target_exposed", False)):
        return False
    if not workspace_intruders or int(scene_epoch) in attempted_epochs:
        return False
    return bool(target_observation_ready(scan, args)["point_ready"])


def bounded_grasp_corridor_clear_request(
    selection_diagnostics: Mapping[str, object],
    actions_used: int,
) -> dict[str, object] | None:
    """Return the one-shot short-clear intent exported by grasp preflight.

    Inputs / 输入:
        Latest candidate-selection diagnostics and the number of corridor
        actions already scheduled in this episode. / 最新候选筛选诊断和本回合
        已安排的通道短推动作数。
    Output / 输出:
        A JSON-safe request, or ``None`` when disabled, absent, or over budget.
        返回 JSON 安全请求；功能关闭、没有合格阻挡候选或预算用完时返回空。

    This helper owns only scheduling. The existing push planner remains the
    sole authority for distance, IK, platform, target, whole-arm collision,
    contact, and force safety. / 本函数只负责调度；距离、IK、平台、目标、
    整臂碰撞、接触和推力安全仍完全由既有推动规划器决定。
    """

    if not bool(getattr(cfg, "GRASP_CORRIDOR_SHORT_CLEAR_ENABLED", False)):
        return None
    budget = max(
        0,
        int(getattr(cfg, "GRASP_CORRIDOR_SHORT_CLEAR_MAX_ACTIONS", 1)),
    )
    if int(actions_used) >= budget:
        return None
    request = dict(
        selection_diagnostics.get("grasp_corridor_clear_request", {}) or {}
    )
    return request or None


def preserve_corridor_refinement_request(
    planning_diagnostics: Mapping[str, object],
) -> bool:
    """Return whether short-clear refinement must precede full-workspace fallback.

    English contract:
        A planning-only ``blocker_geometry_refinement_required`` result owns the
        next transition. Returning ``True`` prevents the caller from replacing
        it with an unrelated full-workspace plan before the coordinator can run
        its existing targeted RGB-D refinement. Other short-clear failures may
        still use the historical full-workspace fallback.

    中文契约：
        短清障若仅因障碍几何不确定而要求补扫，该请求必须先交给
        既有协调器，不得被后续的完整工作区回退覆盖。其他短清障
        规划失败仍可使用历史回退。
    """

    return str(planning_diagnostics.get("reason", "")) == (
        "blocker_geometry_refinement_required"
    )


def retain_stationary_corridor_request(
    source_scan: Mapping[str, object],
    refined_scan: dict[str, object],
    *,
    explicit_request: Mapping[str, object] | None = None,
) -> bool:
    """Carry one grasp-corridor intent across a planning-only refinement scan.

    English contract:
        The caller provides the unchanged source observation and the newly
        fused refinement scan. The coordinator-owned explicit request takes
        precedence over the source-scan compatibility fallback. This helper is
        used exclusively by the no-motion blocker-refinement path; physical
        scene changes never call it.

    中文契约：
        输入未发生物理变化的旧扫描和补扫后的新融合扫描。优先使用
        协调器显式保存的请求，旧扫描字段只作为兼容回退。本函数只用于
        纯规划失败后的障碍补扫，物体实际移动后不会调用。
    """

    request = dict(
        explicit_request
        or source_scan.get("grasp_corridor_clear_request", {})
        or {}
    )
    if not request:
        return False
    refined_scan["grasp_corridor_clear_request"] = request
    refined_scan["grasp_corridor_request_retained_after_refinement"] = True
    return True


def stop_surface_recovery_without_clear(
    scan: dict[str, object],
    args: argparse.Namespace,
    workspace_intruders: Sequence[tuple[object, float]],
) -> bool:
    """Stop physical clearing when only target surface evidence is incomplete.

    English: once enough real target points exist, an incomplete surface ratio
    alone must not trigger another push when the configured target workspace is
    already empty. The episode stops with an explicit diagnostic so a later
    observation-policy change can address the missing surface.

    中文：当真实目标点数已达标时，如果配置的目标工作区已经
    没有障碍，仅仅因表面覆盖不足不得再触发推动。
    系统会明确停在“表面证据未完成”状态，留给后续观测策略处理。
    """

    evidence = target_observation_ready(scan, args)
    return bool(
        evidence["point_ready"]
        and not evidence["surface_ready"]
        and not workspace_intruders
    )


def target_workspace_anchor_ready(
    scan: dict[str, object],
    args: argparse.Namespace,
) -> bool:
    """Return whether target points can anchor workspace-clear planning.

    English: a filtered, target-sized cloud can locate the configured
    target-centred workspace before the final 700-point/70%-surface grasp gate.
    This gate changes only push geometry from shadow reveal to workspace exit;
    it does not declare the target grasp-ready.

    中文：经过滤波且尺寸合理的目标点云，可在最终 700 点/70% 表面
    门槛之前定位目标工作区。该门控只把
    推动语义从“揭露阴影”切换为“退出工作区”，不会宣布可抓取。
    """

    points = np.asarray(
        scan.get("target_points", np.empty((0, 3))),
        dtype=np.float64,
    )
    required = max(
        int(getattr(args, "min_target_points", 3)),
        int(getattr(cfg, "TARGET_WORKSPACE_ANCHOR_MIN_POINTS", 200)),
    )
    if len(points) < required or not np.all(np.isfinite(points)):
        return False
    low, high = np.percentile(points[:, :2], (5.0, 95.0), axis=0)
    extent = high - low
    return bool(
        np.all(extent >= 0.0)
        and float(np.max(extent))
        <= float(getattr(cfg, "TARGET_WORKSPACE_ANCHOR_MAX_XY_EXTENT", 0.060))
    )


def target_completion_refinement_required(
    scan: dict[str, object],
    args: argparse.Namespace,
    workspace_intruders: Sequence[tuple[object, float]],
    scene_epoch: int,
    attempted_epochs: set[int],
) -> bool:
    """Request one observation-only target refinement before grasp planning.

    Inputs / 输入:
        Current RGB-D scan, target thresholds, observed workspace blockers,
        scene epoch, and epochs already refined.
    Output / 输出:
        ``True`` only when the target is locatable but not grasp-ready, its
        workspace is already clear, and this unchanged scene has not received
        its bounded refinement. No physical-action budget is consumed.

    中文：目标已可定位、工作区已空，但点数/表面证据仍不足时，
    对当前 scene epoch 最多请求一次纯观测补扫，不消耗物理动作预算。
    """

    return bool(
        int(scene_epoch) not in attempted_epochs
        and not workspace_intruders
        and target_workspace_anchor_ready(scan, args)
        and not target_observation_ready(scan, args)["ready"]
    )


def workspace_residual_refinement_required(
    workspace_intruders: Sequence[tuple[object, float]],
    *,
    workspace_radius: float,
    actions_used: int,
    action_limit: int,
    scene_epoch: int,
    attempted_epochs: set[int],
) -> bool:
    """Refine a near-threshold workspace result before budget failure.

    The input distances are observation-derived blocker distances from the
    existing workspace check. A refinement is allowed once per scene epoch,
    only after the physical budget is exhausted and every residual intrusion
    lies inside the configured 2.5 mm uncertainty band.

    中文：只在物理预算已用完，且所有剩余侵入都位于配置的
    2.5 mm 不确定带内时，对当前 scene epoch 执行一次纯观测复核。
    """

    if (
        not workspace_intruders
        or int(actions_used) < int(action_limit)
        or int(scene_epoch) in attempted_epochs
    ):
        return False
    residuals = [
        max(0.0, float(workspace_radius) - float(distance))
        for _, distance in workspace_intruders
    ]
    margin = float(
        getattr(cfg, "TARGET_WORKSPACE_RESIDUAL_RESCAN_MARGIN", 0.0025)
    )
    return bool(residuals and max(residuals) <= margin)


def target_search_context_required(
    scan: dict[str, object],
    args: argparse.Namespace,
    space_search: dict[str, object],
) -> bool:
    """Return whether the next clear action needs geometric shadow records.

    The clear loop may request target-search clearing whenever the target has
    not passed the shared point/surface gate, even when the narrower
    ``reveal_required`` flag is false. Keep the decision policy unchanged while
    ensuring that every such handoff supplies ``target_search_hypotheses``.

    当目标尚未通过统一的点数/表面门槛时，主循环仍可能进入目标搜索
    清障，即使更窄的 ``reveal_required`` 为假。本函数不改变决策，只保证
    该交接一定携带 ``target_search_hypotheses``。
    """

    return bool(space_search.get("reveal_required", False)) or not bool(
        target_observation_ready(scan, args)["ready"]
    )


def observed_target_change(before: dict[str, object], after: dict[str, object], args: argparse.Namespace) -> dict[str, object]:
    """Compare target compatibility using only rescanned target point clouds.

    中文：仅利用清障前后的重扫点云判断目标是否仍然兼容，防止清障时意外
    推走目标。

    Inputs / 输入:
        before/after: summaries from observed_target_summary.
        args: observed target compatibility thresholds.
        清障前后摘要及允许的中心偏移、点数保持率和重叠门限。

    Outputs / 输出:
        JSON-like record with center shift, point retention, AABB overlap, and
        an accepted flag. A larger center shift is acceptable when clearing an
        occluder reveals more target surface while preserving AABB overlap.
        中心偏移、点数比例、XY 重叠率和接受标志；若新表面被揭示且 AABB
        仍重叠，可接受较大的观测中心变化。
    """

    if not before.get("valid") or not after.get("valid"):
        return {
            "valid": False,
            "accepted": False,
            "center_shift": float("inf"),
            "point_ratio": 0.0,
            "xy_overlap_ratio": 0.0,
            "before_count": int(before.get("count", 0)),
            "after_count": int(after.get("count", 0)),
        }
    before_center = np.asarray(before["center"], dtype=np.float64)
    after_center = np.asarray(after["center"], dtype=np.float64)
    before_mins = np.asarray(before["mins"], dtype=np.float64)
    before_maxs = np.asarray(before["maxs"], dtype=np.float64)
    after_mins = np.asarray(after["mins"], dtype=np.float64)
    after_maxs = np.asarray(after["maxs"], dtype=np.float64)
    overlap_min = np.maximum(before_mins[:2], after_mins[:2])
    overlap_max = np.minimum(before_maxs[:2], after_maxs[:2])
    overlap_wh = np.maximum(overlap_max - overlap_min, 0.0)
    overlap_area = float(overlap_wh[0] * overlap_wh[1])
    before_area = float(np.prod(np.maximum(before_maxs[:2] - before_mins[:2], 1e-9)))
    after_area = float(np.prod(np.maximum(after_maxs[:2] - after_mins[:2], 1e-9)))
    xy_overlap_ratio = overlap_area / max(min(before_area, after_area), 1e-9)
    before_count = max(int(before.get("count", 0)), 1)
    after_count = int(after.get("count", 0))
    point_ratio = after_count / float(before_count)
    center_delta = after_center - before_center
    center_shift = float(np.linalg.norm(center_delta))
    xy_center_shift = float(np.linalg.norm(center_delta[:2]))
    z_center_shift = float(abs(center_delta[2]))
    min_points_ratio = 1.0 - float(getattr(cfg, "CLUTTER_LOCAL_CLEAR_MAX_TARGET_LOSS", 0.35))
    spatially_compatible = bool(
        center_shift <= float(args.max_observed_target_shift)
        or xy_overlap_ratio >= float(args.min_observed_target_overlap)
    )
    point_retention_ok = bool(point_ratio >= min_points_ratio and spatially_compatible)
    minimum_observed_points = max(3, int(getattr(args, "min_target_points", 3)))
    geometric_identity_ok = bool(
        after_count >= minimum_observed_points
        # Clearing changes which vertical face samples are visible, so the raw
        # point-cloud Z centre may move even when the supported object did not.
        # Identity therefore uses XY centre plus XY footprint overlap. The full
        # 3D and Z deltas remain in the audit, while live contact/motion guards
        # still reject a physically disturbed target.
        # 清障会改变可见的竖直表面，原始点云 Z 中心可能随之变化。几何身份
        # 因此使用 XY 中心与 XY 轮廓；完整三维和 Z 偏移仍写入审计，实时
        # 接触/运动守卫仍负责拒绝真正被扰动的目标。
        and xy_center_shift <= float(cfg.POST_CLEAR_GEOMETRIC_IDENTITY_MAX_SHIFT)
        and xy_overlap_ratio >= float(cfg.POST_CLEAR_GEOMETRIC_IDENTITY_MIN_XY_OVERLAP)
    )
    before_samples = np.asarray(
        before.get("xy_samples", np.empty((0, 2))),
        dtype=np.float64,
    ).reshape(-1, 2)
    after_samples = np.asarray(
        after.get("xy_samples", np.empty((0, 2))),
        dtype=np.float64,
    ).reshape(-1, 2)
    support_ratio = 0.0
    if len(before_samples) and len(after_samples):
        distances = np.linalg.norm(
            before_samples[:, None, :] - after_samples[None, :, :],
            axis=2,
        )
        support_ratio = float(
            np.mean(
                np.min(distances, axis=1)
                <= float(getattr(cfg, "POST_CLEAR_TARGET_SUPPORT_DISTANCE", 0.003))
            )
        )
    support_identity_ok = bool(
        support_ratio
        >= float(getattr(cfg, "POST_CLEAR_TARGET_SUPPORT_MIN_RATIO", 0.55))
    )
    accepted = bool(
        point_retention_ok or geometric_identity_ok or support_identity_ok
    )
    if point_retention_ok:
        acceptance_reason = "point_retention"
    elif geometric_identity_ok:
        acceptance_reason = "geometric_identity"
    elif support_identity_ok:
        acceptance_reason = "one_way_cloud_support"
    else:
        acceptance_reason = "target_change_rejected"
    return {
        "valid": True,
        "accepted": accepted,
        "acceptance_reason": acceptance_reason,
        "point_retention_ok": point_retention_ok,
        "geometric_identity_ok": geometric_identity_ok,
        "support_identity_ok": support_identity_ok,
        "one_way_support_ratio": support_ratio,
        "center_shift": center_shift,
        "xy_center_shift": xy_center_shift,
        "z_center_shift": z_center_shift,
        "point_ratio": point_ratio,
        "xy_overlap_ratio": xy_overlap_ratio,
        "before_count": int(before.get("count", 0)),
        "after_count": after_count,
    }


def push_consumes_scene_action(result: dict[str, object]) -> bool:
    """Return whether one push produced enough motion to consume budget.

    English contract / 英文契约:
        Input: one push-execution result containing observation-derived motion.
        Output: ``True`` for an effective scene-changing push; ``False`` for a
        safely logged zero/near-zero displacement attempt.
        Side effects: none.

    中文契约：
        输入：含观测位移的单次推动执行结果。
        输出：有效改变场景时返回 ``True``；安全记录但零/近零位移时返回
        ``False``。副作用：无。

    Missing displacement telemetry is charged conservatively. When telemetry is
    present, along-path, lateral, or vertical motion above the same 1 mm floor
    counts because any of them can stale the observed scene geometry.
    缺少位移遥测时保守扣除预算；遥测存在时，沿推动方向、横向或竖直方向
    任一超过同一个 1 mm 门限都算场景发生了变化。
    """

    return clear_action_coordinator.push_consumes_scene_action(result)


def clear_attempt_blockers(clear_info: dict[str, object]) -> list[str]:
    """Return the unique blockers named by one attempted clear action.

    English contract:
        Inputs: one structured clear-action result.
        Output: stable, duplicate-free blocker names involved in the attempt.
        Side effects: none. This function does not decide whether the attempt
        changed the scene or completed exploration.

    中文契约：
        输入：一次结构化清障结果。
        输出：本次尝试涉及的去重障碍名称，顺序稳定。
        副作用：无。本函数不判断场景是否变化，也不把
        “尝试过”冒充为“已完成探索”。
    """

    names = [
        *(
            str(name)
            for name in clear_info.get("group_members", [])
            if str(name)
        ),
        str(clear_info.get("blocker", "")),
    ]
    return [name for name in dict.fromkeys(names) if name]


def clear_completion_blockers(
    clear_info: dict[str, object],
    *,
    scene_changed: bool,
) -> list[str]:
    """Return blockers eligible for completion after RGB-D verification.

    A zero-motion recovery remains an attempt and cooldown event, never a
    completed shadow exploration. The caller still defers counter updates
    until the post-clear observation is accepted.

    零位移回复只是一次尝试和冷却事件，绝不代表阴影探索完成。
    调用方仍需等待清障后 RGB-D 验证通过才能更新计数。
    """

    return clear_action_coordinator.clear_completion_blockers(
        clear_info,
        scene_changed=scene_changed,
    )


class TemporalTransitionRejected(RuntimeError):
    """Stop execution when the task supervisor rejects an event.

    中文：任务监督器拒绝事件时立即停止执行，避免非法转换继续驱动物理动作。
    """

    def __init__(self, transition: task_supervisor.TemporalDirective) -> None:
        """Store the rejected transition for diagnostics. / 保存被拒转换用于诊断。"""

        self.transition = transition
        super().__init__(",".join(transition.violations) or "temporal_transition_rejected")


def require_task_transition(
    controller: task_supervisor.TemporalTaskSupervisor,
    event: task_supervisor.TaskEvent,
) -> task_supervisor.TemporalDirective:
    """Commit one legal event or stop before its associated side effect.

    中文：提交一个合法事件；若被拒绝，则在对应副作用发生前立即停止。
    """

    transition = controller.advance(event)
    if not transition.allowed:
        raise TemporalTransitionRejected(transition)
    return transition


def authorize_clear_execution(
    controller: task_supervisor.TemporalTaskSupervisor,
    *,
    intent: clear_action_coordinator.ClearIntent,
    blocker_names: Sequence[str],
    cycle: int,
) -> task_supervisor.TemporalDirective:
    """Authorize one physical clear before calling its executor.

    Inputs / 输入:
        Clear intent, observation-derived blocker names, and current cycle.
        清障意图、观测得到的障碍名称和当前周期。
    Output / 输出:
        The accepted ``EXECUTE_CLEAR`` transition. Rejection raises before any
        push or relocation starts. / 已接受的执行转换；拒绝时不会开始物理动作。
    """

    names = tuple(dict.fromkeys(str(name) for name in blocker_names if str(name)))
    coordinator = controller.clear
    if intent == clear_action_coordinator.ClearIntent.TARGET_SEARCH:
        require_task_transition(
            controller,
            task_supervisor.TaskEvent(
                action=task_supervisor.TaskAction.SEARCH_TARGET,
                cycle=int(cycle),
                scene_epoch=coordinator.scene_epoch,
                blocker_present=bool(names),
                detail={"intent": intent.value, "blockers": list(names)},
            ),
        )
    require_task_transition(
        controller,
        task_supervisor.TaskEvent(
            action=task_supervisor.TaskAction.SELECT_CLEAR,
            cycle=int(cycle),
            scene_epoch=coordinator.scene_epoch,
            blocker_present=bool(names),
            detail={"intent": intent.value, "blockers": list(names)},
        ),
    )
    return require_task_transition(
        controller,
        task_supervisor.TaskEvent(
            action=task_supervisor.TaskAction.EXECUTE_CLEAR,
            cycle=int(cycle),
            scene_epoch=coordinator.scene_epoch,
            blocker_present=bool(names),
            detail={"intent": intent.value, "blockers": list(names)},
        ),
    )


def record_clear_action_transition(
    controller: task_supervisor.TemporalTaskSupervisor,
    *,
    intent: clear_action_coordinator.ClearIntent,
    pre_scan: dict[str, object],
    acted: bool,
    clear_info: dict[str, object],
    target_before: dict[str, object],
    target_revisit_views: Sequence[dict[str, object]],
    required_observed_blockers: Sequence[str] = (),
    target_before_full: dict[str, object] | None = None,
    refinement_request: dict[str, object] | None = None,
    cycle: int = 0,
) -> clear_action_coordinator.ClearDirective:
    """Send every clear result through the single lifecycle interface.

    Inputs / 输入:
        Clear intent, pre-action RGB-D scan, existing executor result, and the
        observation evidence needed by the next-cycle verification.
        清障意图、动作前 RGB-D、执行器结果以及下一轮验证所需证据。

    Output / 输出:
        One coordinator directive. This adapter never mutates scene epoch,
        coverage, cooldown, or exploration counters itself.
        返回唯一协调指令；本适配函数不直接修改场景版本、覆盖或探索计数。
    """

    coordinator = controller.clear
    payload = dict(clear_info)
    payload["acted"] = bool(acted)
    payload["required_observed_blockers"] = list(required_observed_blockers)
    risk_pushes = [
        item
        for item in clear_info.get("pushes", []) or []
        if isinstance(item, dict) and bool(item.get("risk_mode", False))
    ]
    risk_postconditions = [
        item.get("risky_clear_postcondition", {})
        for item in risk_pushes
    ]
    risk_postcondition_passed = bool(risk_postconditions) and all(
        isinstance(item, dict) and bool(item.get("passed", False))
        for item in risk_postconditions
    )
    anchor_push = next(
        (
            item
            for item in reversed(list(clear_info.get("pushes", []) or []))
            if isinstance(item, dict) and item.get("return_anchor_qpose") is not None
        ),
        {},
    )
    payload["verification"] = {
        "target_before": target_before,
        "target_before_full": target_before_full,
        "target_revisit_views": list(target_revisit_views),
        "verify_target_change": intent != clear_action_coordinator.ClearIntent.TARGET_SEARCH,
        "risk_mode": bool(risk_pushes),
        "risky_clear_postcondition_passed": risk_postcondition_passed,
        "stationary_prior_scan": pre_scan,
        "stationary_blocker_names": [
            item.name for item in pre_scan.get("clutter", [])
        ],
        "stationary_blockers": list(pre_scan.get("clutter", [])),
        "return_anchor_qpose": anchor_push.get("return_anchor_qpose"),
        "return_anchor_mode": anchor_push.get("return_anchor_mode"),
    }
    if refinement_request is not None:
        payload["refinement_request"] = dict(refinement_request)
    if controller.state != task_supervisor.TaskState.EXECUTE_CLEAR:
        rejected = controller.advance(
            task_supervisor.TaskEvent(
                action=task_supervisor.TaskAction.CLEAR_RESULT,
                cycle=int(cycle),
                scene_epoch=coordinator.scene_epoch,
                blocker_present=bool(clear_attempt_blockers(payload)),
            )
        )
        raise TemporalTransitionRejected(rejected)
    directive = coordinator.record_execution(intent, pre_scan, payload)
    if directive.kind == clear_action_coordinator.DirectiveKind.VERIFY:
        require_task_transition(
            controller,
            task_supervisor.TaskEvent(
                action=task_supervisor.TaskAction.CLEAR_RESULT,
                cycle=int(cycle),
                scene_epoch=coordinator.scene_epoch,
                action_id=directive.action_id,
                blocker_present=bool(clear_attempt_blockers(payload)),
                scene_changed=bool(
                    directive.detail.get("scene_changed", False)
                ),
                detail={
                    "intent": intent.value,
                    "kind": str(payload.get("kind", "none")),
                    "reason": directive.reason,
                },
            )
        )
    elif directive.kind == clear_action_coordinator.DirectiveKind.REFINE_BLOCKER:
        require_task_transition(
            controller,
            task_supervisor.TaskEvent(
                action=task_supervisor.TaskAction.REFINE_GEOMETRY,
                cycle=int(cycle),
                scene_epoch=coordinator.scene_epoch,
                blocker_present=bool(clear_attempt_blockers(payload)),
                detail={
                    "intent": intent.value,
                    "reason": directive.reason,
                },
            )
        )
    return directive


def evaluate_clear_verification(
    pending: clear_action_coordinator.PendingClearAction,
    scan: dict[str, object],
    args: argparse.Namespace,
    *,
    target_change_fn=None,
) -> dict[str, object]:
    """Evaluate fresh RGB-D evidence for any clear intent in one place.

    Inputs / 输入:
        Immutable pending action, current fused scan, and public verification
        thresholds. / 不可变待验证动作、当前融合扫描和公开验证门限。
    Output / 输出:
        JSON-safe ``accepted`` decision with missing blockers, target change,
        and relocation metrics when applicable. / 统一验证结果。

        ``target_change_fn`` is an optional compatibility seam used by tests
        and adapters; normal callers use this module's canonical comparison.
        ``target_change_fn`` 是测试和适配器使用的可选兼容接口；正常调用
        使用本模块的标准目标变化比较函数。
    """

    if target_change_fn is None:
        target_change_fn = observed_target_change

    observed_blockers = {str(item.name) for item in scan.get("clutter", [])}
    missing_blockers = sorted(
        set(pending.required_observed_blockers) - observed_blockers
    )
    if missing_blockers:
        return {
            "accepted": False,
            "reason": "post_clear_group_member_unobserved",
            "missing_blockers": missing_blockers,
            "observed_blockers": sorted(observed_blockers),
        }

    result: dict[str, object] = {
        "accepted": True,
        "reason": "clear_verification_accepted",
        "needs_more_evidence": False,
        "missing_blockers": [],
        "observed_blockers": sorted(observed_blockers),
    }
    if bool(pending.get("verify_target_change", False)):
        revisit_plan = list(pending.get("target_revisit_views", []) or [])
        revisit_audit = dict(scan.get("post_clear_revisit", {}) or {})
        matched_points = np.asarray(
            scan.get("post_clear_revisit_target_points", np.empty((0, 3))),
            dtype=np.float64,
        )
        matched_complete = bool(revisit_plan) and bool(
            revisit_audit.get("complete", False)
        )
        if matched_complete and len(matched_points) >= 3:
            target_before = dict(pending["target_before"])
            target_after = observed_target_summary_from_points(matched_points)
            comparison_mode = "matched_key_views"
        else:
            target_before = dict(
                pending.get("target_before_full", pending["target_before"])
                or pending["target_before"]
            )
            target_after = observed_target_summary(scan)
            comparison_mode = "full_scan_fallback"
        change = target_change_fn(target_before, target_after, args)
        change["comparison_mode"] = comparison_mode
        change["revisit"] = revisit_audit
        result["target_change"] = change
        if not bool(change["accepted"]):
            if bool(pending.get("risk_mode", False)) and bool(
                pending.get("risky_clear_postcondition_passed", False)
            ):
                # Risk mode explicitly permits in-plane target translation and
                # yaw. A passed privileged postcondition proves that all task
                # objects remain upright and on the observed work plane, so the
                # fresh RGB-D model replaces the stale target geometry.
                # 风险模式明确允许目标在台面内平移和绕 Z 轴旋转。特权后验已
                # 证明全部任务物体未倾倒且未出台面，因此接受新 RGB-D 几何。
                change["accepted_under_risk_mode"] = True
                result["reason"] = "risky_clear_target_change_accepted"
            else:
                result.update(
                    accepted=False,
                    reason="local_clear_changed_target_observed",
                    needs_more_evidence=True,
                )

    if pending.kind in {"relocation", "search_relocation"}:
        blocker_name = pending.blocker
        expected = np.asarray(pending.placement_center, dtype=np.float64)
        observed = next(
            (
                item.center
                for item in scan.get("clutter", [])
                if item.name == blocker_name
            ),
            None,
        )
        placement = relocation_verification_metrics(expected, observed)
        result["placement"] = placement
        placement_error = float(placement["placement_error"])
        if not np.isfinite(placement_error) or placement_error > 0.030:
            result.update(
                accepted=False,
                reason="relocation_verification_failed",
            )
    return result


def scene_action_count(
    pushes: Sequence[dict[str, object]],
    relocations: Sequence[dict[str, object]],
) -> int:
    """Count effective pushes plus recorded relocation actions.

    English contract / 英文契约:
        Inputs: complete push-attempt and relocation audit lists.
        Output: scene-action budget consumed so far.
        Side effects: none.

    中文契约：
        输入：完整推动尝试列表和搬移审计列表。
        输出：目前已经消耗的场景动作预算。副作用：无。
    """

    return sum(push_consumes_scene_action(item) for item in pushes) + len(relocations)


def remember_zero_motion_push_edges(
    exclusions: dict[str, set[str]],
    clear_info: dict[str, object],
) -> list[dict[str, str]]:
    """Remember executed zero-motion routes until the scene epoch changes.

    A guarded interruption invalidates the attempted approach edge even when
    the obstacle stayed still. Keeping this small execution memory prevents a
    fresh RGB-D scan from selecting the identical bad route again; the planner
    remains free to try another observed face. Only blocker name and planner
    edge are retained, never stale object geometry.

    受守护中断的接近边即使没有推动障碍，也已被真实执行证明不可用。
    在 scene epoch 变化前仅保留“障碍名+规划边”，避免重扫后再走
    同一条坏路线；不保留过期点云或位姿。
    """

    return clear_action_coordinator.remember_zero_motion_push_edges(
        exclusions,
        clear_info,
    )


def preserve_stationary_blockers_after_zero_motion(
    current_clutter: Sequence[object],
    previous_clutter: Sequence[object],
    blocker_names: Sequence[str],
) -> list[object]:
    """Keep pre-action occupancy when execution proved the scene did not move.

    A post-recovery RGB-D view may miss a still-stationary blocker. For names
    involved in a zero-motion attempt, the previous observation remains valid
    and replaces the potentially partial new record. Other current clutter is
    retained unchanged. No simulator object pose is consumed.

    执行已证明场景没有移动时，保留动作前障碍占用。回撤后 RGB-D 可能漏看
    仍静止的障碍；对零位移尝试涉及的名称，之前的观测仍然有效，
    并替换可能不完整的新记录。其它当前障碍保持不变，不读取物体真值位姿。
    """

    names = {str(name) for name in blocker_names if str(name)}
    previous_by_name = {
        str(getattr(item, "name", "")): item
        for item in previous_clutter
        if str(getattr(item, "name", "")) in names
    }
    merged = [
        item
        for item in current_clutter
        if str(getattr(item, "name", "")) not in names
    ]
    merged.extend(previous_by_name[name] for name in sorted(previous_by_name))
    return merged


def relocation_verification_metrics(
    expected_center: np.ndarray,
    observed_center: np.ndarray | None,
) -> dict[str, object]:
    """Compare an XY placement plan with the rescanned object center.

    输入：规划物体中心和重扫点云中心；缺失观测传入 ``None``。
    输出：XY 放置误差与仅供诊断的 Z 中心差。XY 是执行器实际规划量。

    The robust cloud Z center changes when a top-only view becomes a side view,
    so it is not a stable placement coordinate. The robot plans XY relocation
    on a known support plane; Z remains logged without weakening the 30 mm XY
    acceptance threshold. No object pose truth is used.
    """

    if observed_center is None:
        return {
            "placement_error": float("inf"),
            "vertical_center_delta": float("inf"),
            "expected_center": np.asarray(expected_center, dtype=np.float64).tolist(),
            "observed_center": None,
            "xy_delta": [float("inf"), float("inf")],
        }
    expected = np.asarray(expected_center, dtype=np.float64)
    observed = np.asarray(observed_center, dtype=np.float64)
    xy_delta = observed[:2] - expected[:2]
    return {
        "placement_error": float(np.linalg.norm(observed[:2] - expected[:2])),
        "vertical_center_delta": float(abs(observed[2] - expected[2])),
        "expected_center": expected.tolist(),
        "observed_center": observed.tolist(),
        "xy_delta": xy_delta.tolist(),
    }
