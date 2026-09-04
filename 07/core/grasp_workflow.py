"""Grasp candidate generation, filtering, ranking, and guarded attempts.

中文：集中管理抓取候选生成、过滤、排序和受保护执行尝试。

Inputs / 输入:
    Fused target/clutter observations, GraspNet candidates, robot state, and
    public grasp constraints.
    融合目标/障碍观测、GraspNet 候选、机器人状态和公开抓取约束。

Outputs / 输出:
    A selected feasible candidate or explicit rejection diagnostics. Scene
    clearing and task-stage ownership remain outside this module.
    返回可执行候选或明确拒绝诊断；清障和任务阶段所有权不属于本模块。
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

import config as cfg
import evaluate_grasp_shapes as eval_shapes
import grasp_execution as shape_runner
import observed_path_safety
from scene_runtime import clutter_body_positions
from workflow_cli import TemporaryGraspParams, parse_grasp_probe_params


contact_penetration = observed_path_safety.contact_penetration


@dataclass(frozen=True)
class GraspSelectionDependencies:
    """Hold replaceable grasp-selection policies at the module boundary.

    English contract:
        Each callable is a pure candidate-generation or scoring dependency.
        The record lets the root workflow expose stable test/customization
        hooks without copying the selection algorithm.

    中文契约：
        每个可调用项都是抓取候选生成或评分依赖。该只读记录让根工作流
        保留稳定的测试/定制入口，而不需复制抓取选择算法。
    """

    geometric_axis_fallback_choices: Callable[..., list[object]]
    choice_clutter_conflict: Callable[..., tuple[bool, str | None]]
    blocker_axis_penalty: Callable[..., tuple[float, str | None]]


def candidate_signature(choice) -> tuple[np.ndarray, np.ndarray]:
    """Return the observation-space signature used to avoid repeated failures.

    中文：用抓取中心和归一化夹爪轴构造候选签名，避免重复执行相似失败姿态。

    Inputs / 输入:
        Ranked candidate choice / 已排序的夹取候选。

    Outputs / 输出:
        ``(center, normalized_jaw_axis)`` / ``(中心, 归一化夹爪轴)``。
    """

    center = np.asarray(choice.pose, dtype=np.float64)[:3]
    jaw = np.asarray(choice.jaw, dtype=np.float64)
    jaw = jaw / (np.linalg.norm(jaw) + 1e-9)
    return center, jaw


def candidate_matches_failed(choice, failed: list[tuple[np.ndarray, np.ndarray]]) -> bool:
    """Check whether a candidate is too similar to a previous failed attempt.

    中文：若候选中心距离不超过 15 mm 且夹爪方向差不超过 15 度，则视为
    已失败候选的重复项。

    Inputs / 输入:
        Current choice and failed signatures / 当前候选及失败签名列表。

    Outputs / 输出:
        ``True`` for a near-duplicate / 相似失败候选返回 ``True``。
    """

    center, jaw = candidate_signature(choice)
    angle_limit = np.deg2rad(15.0)
    for failed_center, failed_jaw in failed:
        center_close = float(np.linalg.norm(center - failed_center)) <= 0.015
        cosine = np.clip(abs(float(jaw @ failed_jaw)), -1.0, 1.0)
        if center_close and float(np.arccos(cosine)) <= angle_limit:
            return True
    return False


def robot_clutter_contacts_from_info(info: dict[str, object]) -> list[str]:
    """Extract robot-vs-clutter contacts from an attempt result.

    中文：从一次抓取执行结果中提取机器人与非目标障碍的接触记录。

    Inputs / 输入:
        info: result dictionary returned by evaluate_grasp_shapes.
        ``evaluate_grasp_shapes`` 返回的尝试结果字典。

    Outputs / 输出:
        Unique contact labels where a gripper body touched a clutter geom.
        夹爪车体接触障碍几何体的去重标签列表。
    """

    robot_markers = (":gripper", ":moving_jaw_so101_v1")
    contacts: list[str] = []
    for key in ("preclose_clutter_contacts", "close_contacts", "final_contacts"):
        for item in info.get(key, []) or []:
            text = str(item)
            if "clutter_" in text and any(marker in text for marker in robot_markers):
                contacts.append(text)
    return sorted(set(contacts))


def severe_robot_clutter_contacts(contacts: list[str], tolerance: float) -> list[str]:
    """Filter non-target contacts to contacts deeper than the allowed brush depth.

    中文：保留穿透深度超过允许轻微碰触阈值的机器人-障碍接触。

    Inputs / 输入:
        contacts: robot-vs-clutter contact labels.
        tolerance: allowed penetration depth in meters.
        接触标签列表和允许的穿透深度（米）。

    Outputs / 输出:
        Contact labels that should still count as benchmark violations.
        仍应计为测试违规的接触标签。
    """

    limit = max(0.0, float(tolerance))
    return [contact for contact in contacts if contact_penetration(contact) > limit]


def clutter_motion_failures(
    before: dict[str, np.ndarray],
    after: dict[str, np.ndarray],
    max_lift: float,
    max_displacement: float,
) -> list[dict[str, object]]:
    """Report non-target objects that were moved too much by a grasp.

    中文：比较抓取前后的位置快照，报告被过度带动的非目标物体。

    Inputs / 输入:
        before/after: clutter body position snapshots.
        max_lift/max_displacement: benchmark limits in meters.
        障碍车体在执行前后的位置快照，以及允许的最大抬升和位移。

    Outputs / 输出:
        JSON-like records for every clutter body exceeding either limit.
        每个超出任一阈值的障碍物 JSON 形式记录。
    """

    failures: list[dict[str, object]] = []
    for name, start in before.items():
        end = after.get(name)
        if end is None:
            continue
        delta = np.asarray(end) - np.asarray(start)
        lift = float(delta[2])
        displacement = float(np.linalg.norm(delta))
        if lift > max_lift or displacement > max_displacement:
            failures.append(
                {
                    "name": name,
                    "lift": lift,
                    "displacement": displacement,
                    "start": np.round(start, 5).tolist(),
                    "end": np.round(end, 5).tolist(),
                }
            )
    return failures


def apply_easy_task_constraints(
    model,
    data,
    ok: bool,
    info: dict[str, object],
    clutter_before: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> tuple[bool, dict[str, object]]:
    """Reject grasps that contact or carry non-target objects.

    中文：对原始抓取结果应用 easy-task 安全约束，拒绝与非目标障碍
    产生过深接触或过度带动的尝试。

    Inputs / 输入:
        ok/info: raw attempt result from core grasp execution.
        clutter_before: clutter positions before the candidate execution.
        args: easy-task scoring thresholds.
        原始成功标志与详情、执行前障碍位置、测试安全阈值。

    Outputs / 输出:
        Possibly updated (ok, info) pair for benchmark scoring.
        经非目标安全审计后的 ``(ok, info)``。
    """

    updated = dict(info)
    all_contacts = robot_clutter_contacts_from_info(updated)
    contacts = severe_robot_clutter_contacts(all_contacts, args.non_target_contact_tolerance)
    clutter_after = clutter_body_positions(model, data)
    motion = clutter_motion_failures(
        clutter_before,
        clutter_after,
        args.max_non_target_lift,
        args.max_non_target_displacement,
    )
    updated["non_target_robot_contacts"] = contacts
    updated["non_target_robot_contacts_all"] = all_contacts
    updated["tolerated_non_target_robot_contacts"] = [
        contact for contact in all_contacts if contact not in set(contacts)
    ]
    updated["non_target_motion_failures"] = motion
    updated["clutter_before_positions"] = {
        name: np.round(position, 6).tolist() for name, position in clutter_before.items()
    }
    updated["clutter_after_positions"] = {
        name: np.round(position, 6).tolist() for name, position in clutter_after.items()
    }
    if ok and not args.allow_non_target_contact and (contacts or motion):
        updated["raw_reason"] = updated.get("reason")
        updated["reason"] = "non_target_contact_or_motion"
        return False, updated
    return ok, updated


def choice_clutter_conflict(choice, target_points: np.ndarray, clutter: list[object]) -> tuple[bool, str]:
    """Approximate whether a grasp closes through a non-target object.

    中文：使用观测占用快速估计候选夹爪闭合通道是否穿过非目标物体。

    Inputs / 输入:
        choice: ranked GraspNet candidate with an engage point and jaw axis.
        target_points: fused target cloud used to estimate the target AABB.
        clutter: visible non-target AABBs from clutter_perception.
        已排序的抓取候选、融合目标点云和观测到的非目标占用。

    Outputs / 输出:
        (conflicts, reason). This is a fast pre-probe filter; physics probe
        remains the final authority.
        ``(是否冲突, 障碍名称)``。这是物理探测前的快速过滤，执行期
        安全联锁仍是最终判据。
    """

    if not clutter or len(target_points) < 3:
        return False, ""
    pts = np.asarray(target_points, dtype=np.float64)
    target_min = pts.min(axis=0)
    target_max = pts.max(axis=0)
    target_center = (target_min + target_max) / 2.0
    jaw = np.asarray(choice.jaw, dtype=np.float64)[:2]
    norm = float(np.linalg.norm(jaw))
    if norm <= 1e-9:
        return False, ""
    jaw = jaw / norm
    perp = np.array([-jaw[1], jaw[0]], dtype=np.float64)
    target_half_jaw = 0.5 * (abs(jaw[0]) * (target_max[0] - target_min[0]) + abs(jaw[1]) * (target_max[1] - target_min[1]))
    target_half_perp = 0.5 * (abs(perp[0]) * (target_max[0] - target_min[0]) + abs(perp[1]) * (target_max[1] - target_min[1]))
    z_min = target_min[2] - 0.01
    z_max = target_max[2] + 0.08
    for item in clutter:
        if item.maxs[2] < z_min or item.mins[2] > z_max:
            continue
        if cfg.ROBUST_OBJECT_OCCUPANCY and getattr(item, "occupancy", None) is not None:
            occupied = np.asarray(item.occupancy.voxel_points, dtype=np.float64)
            occupied = occupied[(occupied[:, 2] >= z_min) & (occupied[:, 2] <= z_max)]
            if len(occupied):
                relative = occupied[:, :2] - target_center[:2]
                along_points = np.abs(relative @ jaw)
                sideways_points = np.abs(relative @ perp)
                if np.any(
                    (along_points <= target_half_jaw + 0.010)
                    & (along_points >= sideways_points * 0.8)
                    & (sideways_points < target_half_perp - 0.002)
                ):
                    return True, item.name
                continue
        center = np.asarray(item.center, dtype=np.float64)
        half = np.asarray(item.half, dtype=np.float64)
        delta = center[:2] - target_center[:2]
        along = abs(float(delta @ jaw))
        sideways = abs(float(delta @ perp))
        clutter_half_jaw = abs(jaw[0]) * half[0] + abs(jaw[1]) * half[1]
        clutter_half_perp = abs(perp[0]) * half[0] + abs(perp[1]) * half[1]
        closes_through = along <= target_half_jaw + clutter_half_jaw + 0.010
        mostly_on_closing_axis = along >= sideways * 0.8
        # Probe allowance / 探测放行：若面对面接近只位于闭合方向侧边，允许
        # 其进入物理探测。真实的非目标接触仍会被联锁拒绝，这里只避免
        # 过度过滤侧面抓取。
        overlaps_width = sideways < target_half_perp + clutter_half_perp - 0.002
        if closes_through and mostly_on_closing_axis and overlaps_width:
            return True, item.name
    return False, ""


def blocker_axis_penalty(choice, target_points: np.ndarray, clutter: list[object]) -> tuple[float, str]:
    """Measure whether a candidate closes toward a visible blocker.

    中文：计算候选夹爪的闭合轴是否指向某个可见障碍，用于偏好对
    障碍扰动更小的抓取方向。

    Inputs / 输入:
        choice: ranked GraspNet candidate with a horizontal jaw axis.
        target_points: fused target cloud used to estimate the target center.
        clutter: visible non-target AABBs from the scan.
        抓取候选、融合目标点云和可见障碍占用。

    Outputs / 输出:
        (alignment, blocker_name). Alignment is in [0, 1]; 1 means the jaw axis
        is parallel to target-to-blocker, while 0 means it closes perpendicular
        to that blocker and is usually less disruptive.
        ``(对齐度, 障碍名称)``；1 表示闭合轴与目标-障碍方向平行，0 表示
        基本垂直。
    """

    if not clutter or len(target_points) < 3:
        return 0.0, ""
    pts = np.asarray(target_points, dtype=np.float64)
    target_center = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
    jaw = np.asarray(choice.jaw, dtype=np.float64)[:2]
    jaw_norm = float(np.linalg.norm(jaw))
    if jaw_norm <= 1e-9:
        return 0.0, ""
    jaw = jaw / jaw_norm
    best = 0.0
    best_name = ""
    for item in clutter:
        vec = np.asarray(item.center[:2], dtype=np.float64) - target_center[:2]
        dist = float(np.linalg.norm(vec))
        if dist <= 1e-9:
            continue
        direction = vec / dist
        alignment = abs(float(jaw @ direction))
        if alignment > best:
            best = alignment
            best_name = item.name
    return best, best_name


def geometric_axis_fallback_choices(
    mujoco,
    model,
    data,
    target_points: np.ndarray,
    args: argparse.Namespace,
    obstacle_occupancies=(),
) -> list[shape_runner.CandidateChoice]:
    """Build explicit x/y side-grasp candidates from the observed target cloud.

    中文：从观测目标点云构建明确的 X/Y 侧向抓取候选，作为 GraspNet
    候选不足时的几何回退。

    Inputs / 输入:
        target_points: fused target point cloud from the wrist RGB-D scan.
        args: runtime options controlling ranking and perception mode.
        MuJoCo 机器人状态、融合目标点云和运行参数。

    Outputs / 输出:
        CandidateChoice objects compatible with the normal easy-task ranking
        path. These are observation-limited geometric fallbacks: they use only
        the target cloud, the robot kinematic model, and pad proxy checks. They
        do not read MuJoCo object poses or run clone physics probes.
        与正常排序流程兼容的 ``CandidateChoice`` 列表。它们只使用观测点云、
        机器人运动学和夹持垫代理检查，不读取物体真值位姿。
    """

    pts = np.asarray(target_points, dtype=np.float64)
    if len(pts) < 3:
        return []
    fixed_site_id = model.site("fixed_pad").id
    gripper_body_id = model.body("gripper").id
    center = np.median(pts, axis=0)
    zlo, zhi = np.percentile(pts[:, 2], [5, 95])
    pose = np.array([center[0], center[1], (zlo + zhi) / 2.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    choices: list[shape_runner.CandidateChoice] = []
    axes = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([-1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, -1.0, 0.0], dtype=np.float64),
    )
    for offset, jaw in enumerate(axes):
        extent = eval_shapes.target_extent_from_cloud(pts, jaw)
        observed_center = np.asarray(extent["center"], dtype=np.float64)
        half = float(extent["half"])
        zlo = float(extent["z_low"])
        zhi = float(extent["z_high"])
        for param_index, (gap, z_bias) in enumerate(parse_grasp_probe_params(args)):
            engage = observed_center - jaw * (half + float(gap) + eval_shapes.PRECLOSE_CLEARANCE)
            engage[2] = float(max(cfg.PLAT_TOP + 0.004, (zlo + zhi) / 2.0 + float(z_bias)))
            approach = engage + np.array([0.0, 0.0, eval_shapes.APPROACH_DZ], dtype=np.float64)
            q_pre, pre_err, pre_rot = eval_shapes.ik_site_multiseed(
                mujoco,
                model,
                data,
                fixed_site_id,
                gripper_body_id,
                approach,
                jaw,
                eval_shapes.GRIP_OPEN,
                data.qpos[:6],
                float(args.max_geometric_pre_err),
            )
            q_grasp, grasp_err, grasp_rot = eval_shapes.ik_site_multiseed(
                mujoco,
                model,
                data,
                fixed_site_id,
                gripper_body_id,
                engage,
                jaw,
                eval_shapes.GRIP_OPEN,
                q_pre,
                float(args.max_geometric_grasp_err),
            )
            feasible = (
                pre_err <= float(args.max_geometric_pre_err)
                and pre_rot <= 0.40
                and grasp_err <= float(args.max_geometric_grasp_err)
                and grasp_rot <= 0.40
            )
            base_score = float(pre_err + grasp_err + 0.02 * (pre_rot + grasp_rot))
            pad_proxy = eval_shapes.pad_proxy_metrics(mujoco, model, data, q_grasp, pts, jaw)
            preflight = eval_shapes.grasp_preflight_metrics(
                mujoco,
                model,
                data,
                np.asarray(data.qpos[:6], dtype=np.float64),
                q_pre,
                q_grasp,
                pts,
                jaw,
                obstacle_occupancies,
                allow_approach_detour=bool(feasible),
            )
            path_metrics = preflight["path"]
            if cfg.ONE_SHOT_GRASP_PREFLIGHT:
                pad_proxy = preflight["closure"]
                feasible = bool(
                    feasible
                    and path_metrics["safe"]
                    and pad_proxy["closure_feasible"]
                )
            score = (
                base_score
                + float(pad_proxy["penalty"])
                + 0.010
                + 0.001 * offset
                + 0.0001 * param_index
            )
            choice = shape_runner.CandidateChoice(
                index=-(offset * 100 + param_index + 1),
                pose=pose.copy(),
                jaw=jaw.copy(),
                engage=engage,
                score=float(score),
                feasible=bool(feasible),
                pre_err=float(pre_err),
                pre_rot=float(pre_rot),
                grasp_err=float(grasp_err),
                grasp_rot=float(grasp_rot),
                base_score=base_score,
                center_penalty=0.0,
                z_penalty=0.0,
                center_distance=0.0,
                pad_proxy_contacts_fixed=int(pad_proxy["fixed_contacts"]),
                pad_proxy_contacts_moving=int(pad_proxy["moving_contacts"]),
                pad_proxy_penalty=float(pad_proxy["penalty"]),
                pad_proxy_entry_penalty=float(pad_proxy["entry_penalty"]),
                pad_proxy_column_like=bool(pad_proxy["column_like"]),
                side_center_penalty=float(pad_proxy["side_center_penalty"]),
                side_center_offset_norm=float(pad_proxy["side_center_offset_norm"]),
                preclose_path_safe=bool(path_metrics["safe"]),
                preclose_blocking_geom=str(path_metrics.get("blocking_geom", "")),
                preclose_blocking_obstacle=str(path_metrics.get("blocking_obstacle", "")),
                preclose_blocking_segment=str(path_metrics.get("segment", "")),
                preclose_route_mode=str(path_metrics.get("route_mode", "")),
                preclose_route_cost=float(path_metrics.get("route_cost", 0.0)),
                preclose_route_explored_nodes=int(
                    path_metrics.get("route_explored_nodes", 0)
                ),
                preclose_path_sample=int(path_metrics.get("sample", -1)),
                preclose_path_sample_count=int(path_metrics.get("sample_count", 0)),
                preclose_joint_fraction=(
                    None
                    if path_metrics.get("joint_fraction") is None
                    else float(path_metrics["joint_fraction"])
                ),
                preclose_minimum_signed_clearance=(
                    None
                    if path_metrics.get("minimum_signed_clearance") is None
                    else float(path_metrics["minimum_signed_clearance"])
                ),
                preclose_nominal_clearance=(
                    None
                    if path_metrics.get("nominal_clearance") is None
                    else float(path_metrics["nominal_clearance"])
                ),
                preclose_safety_margin=(
                    None
                    if path_metrics.get("safety_margin") is None
                    else float(path_metrics["safety_margin"])
                ),
                preclose_estimated_penetration=(
                    None
                    if path_metrics.get("estimated_penetration") is None
                    else float(path_metrics["estimated_penetration"])
                ),
                preclose_clearance_reference=str(
                    path_metrics.get("clearance_reference", "")
                ),
                closure_feasible=bool(pad_proxy.get("closure_feasible", True)),
                closure_q=float(pad_proxy.get("closure_q", 0.0)),
                closure_aperture=float(pad_proxy.get("closure_aperture", 0.0)),
                closure_width_error=float(pad_proxy.get("closure_width_error", 0.0)),
                predicted_target_shift=float(pad_proxy.get("predicted_target_shift", 0.0)),
            )
            choice.source = "geometric_axis_fallback"
            choice.easy_grasp_gap = float(gap)
            choice.easy_grasp_z_bias = float(z_bias)
            choices.append(choice)
    return choices


def attempt_candidate_with_easy_constraints(
    mujoco,
    model,
    source_data,
    pose: np.ndarray,
    target_points: np.ndarray,
    args: argparse.Namespace,
    preferred_jaw: np.ndarray | None,
    overlay_context: dict[str, object] | None = None,
    status_callback=None,
    viewer=None,
    hold_seconds: float = 0.0,
    grasp_param_options: list[tuple[float, float]] | None = None,
    allow_alternative_jaws: bool = True,
    obstacle_occupancies=(),
) -> tuple[bool, dict[str, object]]:
    """Execute one candidate and apply easy-task non-target constraints.

    中文：以指定的夹爪方向和抓取参数执行一个候选，然后应用 easy-task
    的非目标接触和位移约束。

    Inputs / 输入:
        source_data: current scene state. It is cloned for no-viewer probes and
            used directly when a viewer is showing the final action.
        pose/preferred_jaw: GraspNet candidate and selected jaw axis.
        当前场景状态、候选位姿、首选夹爪轴、观测目标点云、参数集及
        可选的可视化回调。无 viewer 时在克隆状态中探测，有 viewer 时在
        当前状态执行。

    Outputs / 输出:
        Success flag and result dictionary after benchmark constraint checks.
        通过基准安全约束处理后的成功标志和执行详情。
    """

    jaw_options: list[np.ndarray | None]
    if preferred_jaw is None or viewer is not None or not args.opposite_jaw_probe or not allow_alternative_jaws:
        jaw_options = [preferred_jaw]
    else:
        jaw = np.asarray(preferred_jaw, dtype=np.float64)
        jaw_options = [jaw, -jaw]

    def failure_rank(info: dict[str, object]) -> int:
        """Rank failed attempts so the most informative result is retained.

        中文：对失败尝试排序，优先保留已实际接近或接触物体的物理
        失败，而不是信息量较低的 IK 不可达重试。

        Inputs / 输入:
            info: one failed execution result dictionary.
            一次失败执行的详情字典。

        Outputs / 输出:
            Integer rank; a smaller value is more informative.
            整数排名，数值越小表示该失败越值得保留。
        """

        reason = str(info.get("reason", ""))
        if reason in {"non_target_contact", "non_target_motion"}:
            return 0
        if reason in {"dropped_or_not_lifted", "no_grasp_contact"}:
            return 1
        if reason in {"preclose_clutter_collision", "preclose_collision"}:
            return 2
        if reason in {"grasp_ik_failed", "pre_ik_failed", "bad_candidate_axis"}:
            return 4
        return 3

    params = grasp_param_options if grasp_param_options is not None else parse_grasp_probe_params(args)
    best_ok = False
    best_info: dict[str, object] | None = None
    best_rank = 999
    for jaw in jaw_options:
        for gap, z_bias in params:
            run_data = source_data if viewer is not None else eval_shapes.clone_data_state(mujoco, model, source_data)
            clutter_before = clutter_body_positions(model, run_data)
            with TemporaryGraspParams(float(gap), float(z_bias)):
                ok, info = eval_shapes._attempt_candidate_live(
                    mujoco,
                    model,
                    run_data,
                    pose,
                    target_points=target_points,
                    perception_mode=args.perception,
                    preferred_jaw=jaw,
                    overlay_context=overlay_context,
                    status_callback=status_callback,
                    viewer=viewer,
                    hold_seconds=hold_seconds,
                    latch_grasp=args.latch_grasp,
                    preclose_extra_geom_ids=args.preclose_extra_geom_ids,
                    preclose_extra_max_penetration=args.non_target_contact_tolerance,
                    obstacle_occupancies=obstacle_occupancies,
                )
            ok, info = apply_easy_task_constraints(model, run_data, ok, info, clutter_before, args)
            info["grasp_gap_used"] = float(gap)
            info["grasp_z_bias_used"] = float(z_bias)
            if jaw is not None:
                info["preferred_jaw_used"] = np.asarray(jaw, dtype=np.float64).tolist()
            if ok:
                return ok, info
            rank = failure_rank(info)
            if best_info is None or rank < best_rank:
                best_ok = ok
                best_info = info
                best_rank = rank
            if viewer is not None:
                break
    return best_ok, best_info or {"reason": "candidate_failed"}


def grasp_stability_rank_key(choice, axis_alignment: float, total_score: float) -> tuple[float, ...]:
    """Return the stability-first lexicographic key for a safe grasp choice.

    中文：生成以稳定性为首要目标的字典序排名键，依次考虑双侧支撑、
    侧面中心偏移、障碍方向、中心距离、IK 误差和总分。

    Inputs / 输入:
        choice: one feasible grasp candidate with pad-contact metrics.
        axis_alignment: jaw alignment with the nearest blocker direction.
        total_score: final scalar ranking score.
        抓取候选、夹爪轴与障碍方向的对齐度、最终标量得分。

    Outputs / 输出:
        Tuple suitable for ascending lexicographic sorting.
        可直接按升序进行字典序排序的元组。
    """

    has_fixed = int(choice.pad_proxy_contacts_fixed) > 0
    has_moving = int(choice.pad_proxy_contacts_moving) > 0
    support_tier = 0 if has_fixed and has_moving else (1 if has_fixed or has_moving else 2)
    return (
        float(support_tier),
        float(choice.side_center_offset_norm),
        float(axis_alignment),
        float(choice.center_distance),
        float(choice.pre_err + choice.grasp_err),
        float(total_score),
    )


def recoverable_graspnet_runtime_error(error: RuntimeError) -> bool:
    """Return whether existing geometric candidates may replace GraspNet.

    仅当 PointNet2 明确报告 CPU 后端不受支持时回退。其他模型、
    checkpoint 或输入错误仍向上抛出，避免隐藏真实故障。
    """

    message = str(error).lower()
    return "cpu not supported" in message and "sampling.cpp" in message


def default_grasp_selection_dependencies() -> GraspSelectionDependencies:
    """Return the canonical production dependencies for grasp selection.

    中文：返回抓取选择在正常运行时使用的唯一标准实现集合。
    """

    return GraspSelectionDependencies(
        geometric_axis_fallback_choices=geometric_axis_fallback_choices,
        choice_clutter_conflict=choice_clutter_conflict,
        blocker_axis_penalty=blocker_axis_penalty,
    )


def select_candidate_with_easy_constraints(
    mujoco,
    model,
    data,
    poses: list[np.ndarray],
    target_points: np.ndarray,
    scan: dict[str, object],
    args: argparse.Namespace,
    *,
    dependencies: GraspSelectionDependencies | None = None,
):
    """Rank GraspNet candidates with easy-task clutter constraints.

    中文：对 GraspNet 与观测几何回退候选进行统一排序，过滤不可达、
    重复失败、闭合通道穿过障碍或支撑不稳定的抓取。

    Inputs / 输入:
        poses: raw GraspNet candidate poses.
        target_points: fused target point cloud used for IK and ranking.
        MuJoCo 机器人状态、原始抓取位姿、融合目标点云、感知结果和运行参数。

    Outputs / 输出:
        In geometric mode, the best candidate allowed by scanned AABBs. In
        physical mode, the first clone-probed candidate that does not grip
        non-targets.
        几何模式返回观测占用允许的最佳候选；物理模式返回首个通过
        克隆探测且不抓到非目标物体的候选；无可用候选时返回 ``None``。
    """

    dependencies = dependencies or default_grasp_selection_dependencies()

    # GraspNet may be unavailable on a CPU-only PointNet2 runtime. In that
    # explicitly recoverable case ``poses`` is empty and the observation-only
    # axis fallback below is the primary candidate source. Do not call the
    # regular ranker with an empty list: it deliberately rejects empty
    # GraspNet output.
    #
    # GraspNet 在 CPU-only PointNet2 环境下可能不可用。此时 ``poses``
    # 为空，下面基于目标点云主轴的候选就是主候选源，因此不能先调用会对
    # 空输入报错的常规排序器。
    obstacle_occupancies = tuple(
        item.occupancy
        for item in scan.get("clutter", [])
        if getattr(item, "occupancy", None) is not None
    )
    ranked = (
        shape_runner.candidate_choices(
            mujoco,
            model,
            data,
            poses,
            target_points,
            args,
            obstacle_occupancies,
        )
        if poses
        else []
    )
    search_candidate_limit = int(getattr(args, "search_candidates", 0))
    evaluated_graspnet_candidates = (
        len(poses)
        if search_candidate_limit <= 0
        else min(len(poses), search_candidate_limit)
    )
    rankable_graspnet_candidates = len(ranked)
    diagnostics: dict[str, object] = {
        "generated_graspnet_candidates": len(poses),
        "evaluated_graspnet_candidates": evaluated_graspnet_candidates,
        "rankable_graspnet_candidates": rankable_graspnet_candidates,
        "unrankable_graspnet_candidates": max(
            evaluated_graspnet_candidates - rankable_graspnet_candidates,
            0,
        ),
        "geometric_fallback_candidates": 0,
        "retry_suppressed_candidates": 0,
        "ranked_candidates": 0,
        "safe_candidates": 0,
        "selected_candidate": None,
        "rejection_counts": {},
        "blocking_geom_counts": {},
        "blocking_obstacle_counts": {},
        "blocking_segment_counts": {},
        "route_mode_counts": {},
        "axis_hard_warning_candidates": 0,
        "grasp_corridor_clear_request": None,
        "rejection_details": [],
        "by_source": {},
    }

    def increment(bucket_name: str, value: object) -> None:
        """Increment one JSON-safe diagnostic counter / 累加一项诊断计数。"""

        key = str(value or "-")
        bucket = diagnostics[bucket_name]
        assert isinstance(bucket, dict)
        bucket[key] = int(bucket.get(key, 0)) + 1

    def publish(selected=None) -> None:
        """Append this selection audit without affecting candidate decisions.

        将本轮抓取候选审计写入运行参数，不参与候选排序。
        """

        diagnostics["ranked_candidates"] = len(ranked)
        diagnostics["selected_candidate"] = (
            None if selected is None else int(selected.index)
        )
        history = list(getattr(args, "grasp_candidate_diagnostics_history", []))
        history.append(dict(diagnostics))
        args.grasp_candidate_diagnostics_history = history

    def source_bucket(choice) -> dict[str, object]:
        """Return the per-source cross-tab / 返回该候选来源的交叉统计桶。"""

        source = str(getattr(choice, "source", "graspnet") or "graspnet")
        by_source = diagnostics["by_source"]
        assert isinstance(by_source, dict)
        return by_source.setdefault(
            source,
            {
                "candidates": 0,
                "safe_candidates": 0,
                "selected_candidate": None,
                "rejection_counts": {},
                "blocking_geom_counts": {},
                "blocking_segment_counts": {},
                "route_mode_counts": {},
                "axis_hard_warning_candidates": 0,
            },
        )

    def increment_source(choice, bucket_name: str, value: object) -> None:
        """Increment one per-source counter / 累加单个来源内的诊断计数。"""

        bucket = source_bucket(choice)[bucket_name]
        assert isinstance(bucket, dict)
        key = str(value or "-")
        bucket[key] = int(bucket.get(key, 0)) + 1
    if args.selection_mode == "geometric" and getattr(args, "geometric_axis_fallback", True):
        fallback = dependencies.geometric_axis_fallback_choices(
            mujoco,
            model,
            data,
            target_points,
            args,
            obstacle_occupancies,
        )
        if fallback:
            diagnostics["geometric_fallback_candidates"] = len(fallback)
            shape_runner.print_stage(
                "geometric fallback",
                {
                    "source": "target_cloud_axes",
                    "candidates": len(fallback),
                },
            )
            ranked = sorted([*ranked, *fallback], key=lambda choice: (not choice.feasible, choice.score))
    failed_signatures = list(getattr(args, "failed_candidate_signatures", []))
    if failed_signatures:
        retained = []
        for choice in ranked:
            if candidate_matches_failed(choice, failed_signatures):
                shape_runner.print_stage(
                    "candidate retry reject",
                    {"candidate": choice.index, "reason": "similar_to_failed_candidate"},
                )
            else:
                retained.append(choice)
        diagnostics["retry_suppressed_candidates"] = len(ranked) - len(retained)
        ranked = retained
    if not ranked:
        publish()
        return None
    if args.selection_mode == "ik":
        publish(ranked[0])
        return ranked[0]
    clutter = list(scan.get("clutter", []))
    observed_clutter_names = {str(item.name) for item in clutter}
    safe_ranked = []
    rejected = []
    for choice in ranked:
        source = source_bucket(choice)
        source["candidates"] = int(source["candidates"]) + 1
        increment(
            "route_mode_counts",
            getattr(choice, "preclose_route_mode", ""),
        )
        increment_source(
            choice,
            "route_mode_counts",
            getattr(choice, "preclose_route_mode", ""),
        )
        conflicts, blocker = dependencies.choice_clutter_conflict(
            choice,
            target_points,
            clutter,
        )
        axis_alignment, axis_blocker = dependencies.blocker_axis_penalty(
            choice,
            target_points,
            clutter,
        )
        hard_axis_blocked = bool(axis_alignment >= args.blocker_axis_hard_threshold and axis_blocker)
        if hard_axis_blocked:
            # Axis alignment is a ranking preference, not an independent
            # collision authority. The checked route and closure corridor own
            # hard safety decisions; keep this threshold as an audit signal.
            # 夹爪轴向只影响排序，不再单独否决已通过几何
            # 检查的候选。该门限仅保留为审计告警。
            diagnostics["axis_hard_warning_candidates"] = int(
                diagnostics["axis_hard_warning_candidates"]
            ) + 1
            source["axis_hard_warning_candidates"] = int(
                source["axis_hard_warning_candidates"]
            ) + 1
        pre_err_limit = float(args.max_geometric_pre_err)
        ik_too_rough = bool(
            float(choice.pre_err) > pre_err_limit
            or float(choice.grasp_err) > float(args.max_geometric_grasp_err)
        )
        preflight_blocked = bool(
            not getattr(choice, "preclose_path_safe", True)
            or not getattr(choice, "closure_feasible", True)
        )
        if conflicts or ik_too_rough or not choice.feasible or preflight_blocked:
            rejected.append(
                (choice, blocker or axis_blocker, axis_alignment, ik_too_rough, preflight_blocked)
            )
        else:
            source["safe_candidates"] = int(source["safe_candidates"]) + 1
            axis_penalty = args.blocker_axis_weight * axis_alignment
            total_score = choice.score + axis_penalty
            rank_key = grasp_stability_rank_key(choice, axis_alignment, total_score)
            support_tier = int(rank_key[0])
            # Stability-first ordering: bilateral support and side-face center
            # precede small IK/GraspNet score differences. All candidates in
            # this pool have already passed reachability and clutter guards.
            safe_ranked.append(
                (rank_key, total_score, axis_penalty, axis_alignment, axis_blocker, support_tier, choice)
            )
    corridor_candidates: list[tuple[float, dict[str, object]]] = []
    for choice, blocker, axis_alignment, ik_too_rough, preflight_blocked in rejected:
        if not getattr(choice, "preclose_path_safe", True):
            reject_reason = "target_cloud_in_preclose_path"
        elif not getattr(choice, "closure_feasible", True):
            reject_reason = "no_predicted_bilateral_closure"
        elif ik_too_rough or not choice.feasible:
            reject_reason = "ik_error_too_large"
        else:
            reject_reason = "clutter_in_gripper_closure"
        increment("rejection_counts", reject_reason)
        increment_source(choice, "rejection_counts", reject_reason)
        increment(
            "blocking_geom_counts",
            getattr(choice, "preclose_blocking_geom", ""),
        )
        increment_source(
            choice,
            "blocking_geom_counts",
            getattr(choice, "preclose_blocking_geom", ""),
        )
        increment(
            "blocking_obstacle_counts",
            getattr(choice, "preclose_blocking_obstacle", "") or blocker,
        )
        increment_source(
            choice,
            "blocking_segment_counts",
            getattr(choice, "preclose_blocking_segment", ""),
        )
        increment(
            "blocking_segment_counts",
            getattr(choice, "preclose_blocking_segment", ""),
        )
        blocking_obstacle = str(
            getattr(choice, "preclose_blocking_obstacle", "") or blocker or ""
        )
        rejection_detail = {
            "candidate": int(choice.index),
            "source": str(getattr(choice, "source", "graspnet") or "graspnet"),
            "reason": reject_reason,
            "blocking_obstacle": blocking_obstacle or "-",
            "blocking_geom": str(
                getattr(choice, "preclose_blocking_geom", "") or "-"
            ),
            "blocking_segment": str(
                getattr(choice, "preclose_blocking_segment", "") or "-"
            ),
            "path_sample": int(getattr(choice, "preclose_path_sample", -1)),
            "path_sample_count": int(
                getattr(choice, "preclose_path_sample_count", 0)
            ),
            "joint_fraction": getattr(choice, "preclose_joint_fraction", None),
            "minimum_signed_clearance": getattr(
                choice, "preclose_minimum_signed_clearance", None
            ),
            "nominal_clearance": getattr(
                choice, "preclose_nominal_clearance", None
            ),
            "safety_margin": getattr(choice, "preclose_safety_margin", None),
            "estimated_penetration": getattr(
                choice, "preclose_estimated_penetration", None
            ),
            "clearance_reference": str(
                getattr(choice, "preclose_clearance_reference", "") or "-"
            ),
            "pre_err": float(choice.pre_err),
            "grasp_err": float(choice.grasp_err),
            "ik_within_limits": not ik_too_rough,
            "closure_feasible": bool(
                getattr(choice, "closure_feasible", True)
            ),
        }
        rejection_details = diagnostics["rejection_details"]
        assert isinstance(rejection_details, list)
        rejection_details.append(rejection_detail)
        corridor_source = str(
            getattr(choice, "source", "graspnet") or "graspnet"
        )
        corridor_source_supported = corridor_source in {
            "graspnet",
            "geometric_axis_fallback",
        }
        corridor_eligible = bool(
            bool(getattr(cfg, "GRASP_CORRIDOR_SHORT_CLEAR_ENABLED", False))
            and corridor_source_supported
            and reject_reason == "target_cloud_in_preclose_path"
            and not ik_too_rough
            and bool(getattr(choice, "closure_feasible", True))
            and blocking_obstacle
            and blocking_obstacle != "platform"
            and blocking_obstacle in observed_clutter_names
        )
        rejection_detail["corridor_request_eligible"] = corridor_eligible
        rejection_detail["corridor_request_rejection"] = (
            None
            if corridor_eligible
            else "feature_disabled"
            if not bool(getattr(cfg, "GRASP_CORRIDOR_SHORT_CLEAR_ENABLED", False))
            else "unsupported_candidate_source"
            if not corridor_source_supported
            else "different_rejection_reason"
            if reject_reason != "target_cloud_in_preclose_path"
            else "ik_error_too_large"
            if ik_too_rough
            else "closure_infeasible"
            if not bool(getattr(choice, "closure_feasible", True))
            else "missing_observed_blocker"
        )
        if corridor_eligible:
            corridor_candidates.append(
                (
                    float(choice.score),
                    {
                        "blocker": blocking_obstacle,
                        "candidate_index": int(choice.index),
                        "candidate_source": corridor_source,
                        "blocking_geom": str(
                            getattr(choice, "preclose_blocking_geom", "") or "-"
                        ),
                        "blocking_segment": str(
                            getattr(choice, "preclose_blocking_segment", "") or "-"
                        ),
                        "engage_xy": np.asarray(choice.engage, dtype=float)[:2].tolist(),
                        "jaw_axis": np.asarray(choice.jaw, dtype=float)[:2].tolist(),
                        "candidate_score": float(choice.score),
                        "policy": "bounded_short_push_then_rescan",
                    },
                )
            )
        shape_runner.print_stage(
            "candidate quick reject",
            {
                "candidate": choice.index,
                "reason": reject_reason,
                "blocker": blocker,
                "robot_geom": getattr(choice, "preclose_blocking_geom", "") or "-",
                "blocker_axis": f"{axis_alignment:.3f}",
                "pre_err": f"{float(choice.pre_err):.4f}",
                "grasp_err": f"{float(choice.grasp_err):.4f}",
                "closure_error": f"{float(getattr(choice, 'closure_width_error', 0.0)):.4f}",
                "target_shift": f"{float(getattr(choice, 'predicted_target_shift', 0.0)):.4f}",
                "signed_clearance": (
                    "-"
                    if rejection_detail["minimum_signed_clearance"] is None
                    else f"{float(rejection_detail['minimum_signed_clearance']):.4f}"
                ),
                "safety_margin": (
                    "-"
                    if rejection_detail["safety_margin"] is None
                    else f"{float(rejection_detail['safety_margin']):.4f}"
                ),
                "penetration": (
                    "-"
                    if rejection_detail["estimated_penetration"] is None
                    else f"{float(rejection_detail['estimated_penetration']):.4f}"
                ),
                "clearance_reference": rejection_detail["clearance_reference"],
                "path_sample": (
                    f"{int(rejection_detail['path_sample']) + 1}/"
                    f"{int(rejection_detail['path_sample_count'])}"
                    if int(rejection_detail["path_sample"]) >= 0
                    else "-"
                ),
            },
        )
    if corridor_candidates:
        corridor_candidates.sort(key=lambda item: item[0])
        diagnostics["grasp_corridor_clear_request"] = corridor_candidates[0][1]
    safe_ranked.sort(key=lambda item: item[0])
    diagnostics["safe_candidates"] = len(safe_ranked)
    if args.selection_mode == "geometric":
        if not safe_ranked:
            publish()
            return None
        _, total_score, axis_penalty, axis_alignment, axis_blocker, support_tier, choice = safe_ranked[0]
        shape_runner.print_stage(
            "select geometric",
            {
                "candidate": choice.index,
                "score": f"{total_score:.4f}",
                "blocker_axis": f"{axis_alignment:.3f}",
                "axis_penalty": f"{axis_penalty:.4f}",
                "axis_blocker": axis_blocker or "-",
                "support_tier": support_tier,
                "side_center_offset": f"{float(choice.side_center_offset_norm):.3f}",
                "probe": "disabled",
                "source": getattr(choice, "source", "graspnet"),
            },
        )
        source_bucket(choice)["selected_candidate"] = int(choice.index)
        publish(choice)
        return choice

    ranked = [item[-1] for item in safe_ranked]
    for choice in ranked:
        axis_alignment, axis_blocker = dependencies.blocker_axis_penalty(
            choice,
            target_points,
            clutter,
        )
        axis_penalty = args.blocker_axis_weight * axis_alignment
        shape_runner.print_stage(
            "probe candidate",
            {
                "candidate": choice.index,
                "score": choice.score,
                "blocker_axis": f"{axis_alignment:.3f}",
                "axis_penalty": f"{axis_penalty:.4f}",
                "axis_blocker": axis_blocker or "-",
            },
        )
        ok, info = attempt_candidate_with_easy_constraints(
            mujoco,
            model,
            data,
            choice.pose,
            target_points,
            args,
            choice.jaw,
            hold_seconds=0.0,
            obstacle_occupancies=obstacle_occupancies,
        )
        shape_runner.print_stage(
            "probe result",
            {
                "candidate": choice.index,
                "success": ok,
                "reason": info.get("reason"),
                "contacts": info.get("target_finger_contacts"),
                "non_target_contacts": len(info.get("non_target_robot_contacts", [])),
                "non_target_motion": len(info.get("non_target_motion_failures", [])),
                "grasp_gap": info.get("grasp_gap_used", "-"),
                "grasp_z_bias": info.get("grasp_z_bias_used", "-"),
            },
        )
        if ok:
            if "preferred_jaw_used" in info:
                choice.jaw = np.asarray(info["preferred_jaw_used"], dtype=np.float64)
            if "grasp_gap_used" in info:
                choice.easy_grasp_gap = float(info["grasp_gap_used"])
            if "grasp_z_bias_used" in info:
                choice.easy_grasp_z_bias = float(info["grasp_z_bias_used"])
            if "engage" in info:
                choice.engage = np.asarray(info["engage"], dtype=np.float64)
            source_bucket(choice)["selected_candidate"] = int(choice.index)
            publish(choice)
            return choice
    publish()
    return None
