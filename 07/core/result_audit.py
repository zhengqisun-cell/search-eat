"""Stable result serialization, timing, and episode audit helpers.

中文：集中处理稳定的结果序列化、阶段计时和整回合安全汇总。

Inputs / 输入:
    Runtime records that have already been produced by perception or execution.
    感知或执行阶段已经产生的运行记录。

Outputs / 输出:
    JSON-safe values and append-only diagnostic summaries. The helpers do not
    choose actions or alter task state.
    返回 JSON 安全值和只追加的诊断汇总；不选择动作，也不修改任务状态。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

import numpy as np

import evaluate_grasp_shapes as eval_shapes
import grasp_execution as shape_runner
from scene_runtime import clutter_geom_ids


def _json_safe(value):
    """Convert nested NumPy/path values into JSON-compatible diagnostics.

    中文：递归把 NumPy 标量、数组和 ``Path`` 转为 JSON 可序列化值。

    Inputs / 输入:
        Arbitrarily nested diagnostic value / 任意嵌套的诊断值。

    Outputs / 输出:
        JSON-compatible equivalent / JSON 兼容的等价值。
    """

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def record_timing(
    records: list[dict[str, object]],
    stage: str,
    started_at: float,
    episode_started_at: float,
    **metadata: object,
) -> float:
    """Record and print one wall-clock workflow duration.

    中文：使用单调墙钟记录一个工作流阶段的耗时，同时输出稳定日志并
    将结构化记录附加到整个 episode 的计时列表。本函数只做诊断，不影响
    感知、规划、候选排序或控制决策。

    Inputs / 输入:
        records: mutable episode timing list.
        stage: stable stage identifier used by logs and JSON.
        started_at/episode_started_at: ``time.perf_counter()`` timestamps.
        metadata: optional cycle, outcome, or candidate counters.
        整回合记录列表、阶段名、阶段/回合起始时间和可选诊断元数据。

    Outputs / 输出:
        Elapsed stage duration in seconds.
        该阶段的墙钟耗时（秒）。
    """

    now = time.perf_counter()
    elapsed = max(0.0, float(now - started_at))
    episode_elapsed = max(0.0, float(now - episode_started_at))
    record: dict[str, object] = {
        "stage": str(stage),
        "elapsed_s": round(elapsed, 6),
        "episode_s": round(episode_elapsed, 6),
        **metadata,
    }
    records.append(record)
    shape_runner.print_stage(
        "timing",
        {
            "stage": stage,
            "elapsed_s": f"{elapsed:.3f}",
            "episode_s": f"{episode_elapsed:.3f}",
            **metadata,
        },
    )
    return elapsed


def episode_safety_summary(attempts: list[dict[str, object]]) -> dict[str, object]:
    """Aggregate non-target effects across every real grasp attempt.

    中文：汇总整段 episode 内所有真实夹取尝试造成的非目标接触与运动，避免
    后续成功掩盖早期的不安全行为。

    Inputs / 输入:
        attempts: Post-execution audit records. Planned push motion is not part
            of these snapshots.
        每次夹取后的审计记录；计划内推动不计入这些夹取快照。

    Outputs / 输出:
        Episode-level severe/all contacts, motion records, and maxima. A later
        successful grasp cannot erase an earlier unsafe attempt.
        episode 级严重/全部接触、运动记录和最大位移/抬升量。
    """

    severe_contacts: list[str] = []
    all_contacts: list[str] = []
    motions: list[dict[str, object]] = []
    for attempt in attempts:
        for contact in attempt.get("non_target_robot_contacts", []) or []:
            text = str(contact)
            if text not in severe_contacts:
                severe_contacts.append(text)
        for contact in attempt.get("non_target_robot_contacts_all", []) or []:
            text = str(contact)
            if text not in all_contacts:
                all_contacts.append(text)
        for motion in attempt.get("non_target_motion_failures", []) or []:
            record = dict(motion)
            record["attempt"] = int(attempt.get("attempt", 0))
            motions.append(record)
    return {
        "non_target_robot_contacts": severe_contacts,
        "non_target_robot_contacts_all": all_contacts,
        "non_target_motion_failures": motions,
        "max_non_target_displacement": max(
            (float(item.get("displacement", 0.0)) for item in motions),
            default=0.0,
        ),
        "max_non_target_lift": max(
            [0.0, *(float(item.get("lift", 0.0)) for item in motions)],
        ),
    }


# Offline geometry and final episode reports / 离线几何与最终回合报告

def episode_object_motion_summary(
    pushes: Sequence[dict[str, object]],
) -> dict[str, object]:
    """Aggregate per-push motion envelopes into one episode-level audit.

    English contract:
        Input: every push result produced during the episode.
        Output: per-entity maximum filtered speed/speed change, all violations,
        and all unplanned-contact recovery records.
        Side effects: none.

    中文契约：
        输入：本回合产生的所有推动结果。
        输出：每个实体的最大滤波速度/速度变化、全部越界事件，
        以及计划外接触和回撤记录。无副作用。
    """

    entities: dict[str, dict[str, float | int]] = {}
    violations: list[dict[str, object]] = []
    contacts: list[dict[str, object]] = []
    hard_contact_failure = False
    for push_index, push in enumerate(pushes):
        records = push.get("object_motion_entities", {})
        if isinstance(records, dict):
            for name, record in records.items():
                if not isinstance(record, dict):
                    continue
                current = entities.setdefault(
                    str(name),
                    {
                        "max_filtered_speed_m_s": 0.0,
                        "max_speed_change_m_s": 0.0,
                        "window_samples": 0,
                    },
                )
                current["max_filtered_speed_m_s"] = max(
                    float(current["max_filtered_speed_m_s"]),
                    float(record.get("max_filtered_speed_m_s", 0.0) or 0.0),
                )
                current["max_speed_change_m_s"] = max(
                    float(current["max_speed_change_m_s"]),
                    float(record.get("max_speed_change_m_s", 0.0) or 0.0),
                )
                current["window_samples"] = int(current["window_samples"]) + int(
                    record.get("window_samples", 0) or 0
                )
        for violation in push.get("object_motion_violations", []) or []:
            if isinstance(violation, dict):
                violations.append({"push_index": push_index, **violation})
        for event in push.get("unplanned_contact_events", []) or []:
            if not isinstance(event, dict):
                continue
            contacts.append({"push_index": push_index, **event})
            hard_contact_failure = hard_contact_failure or bool(
                event.get("hard_failure", False)
            )
    return {
        "entities": entities,
        "violations": violations,
        "unplanned_contacts": contacts,
        "motion_envelope_passed": not bool(violations),
        "unplanned_contact_hard_failure": hard_contact_failure,
    }


def offline_observed_obb_audit(
    mujoco,
    model,
    data,
    scan: dict[str, object],
) -> dict[str, object]:
    """Compare every observed task object estimate with simulator geometry.

    Inputs / 输入:
        The final observation and MuJoCo state. Simulator geom pose/size is read
        only here, after online perception has produced its OBB.
        输入最终观测与 MuJoCo 状态；仅在此离线审计边界读取 geom 的
        真实位姿和尺寸。

    Outputs / 输出:
        Per-object estimate/truth center, full XYZ size, yaw, and their errors.
        Every scene ``clutter_*`` geom and the target receive a record. An
        unseen object is retained with ``estimate_available=false`` instead of
        borrowing simulator truth as an estimate. Square XY footprints are
        flagged because yaw is geometrically ambiguous.
        逐物体返回估计/真值中心、XYZ 全尺寸、航向角及其误差。
        场景中每个 ``clutter_*`` 和目标都会有记录；未看见的物体
        显式记为 ``estimate_available=false``，不会用仿真真值伪装感知估计。
    """

    def wrapped_axis_error(first: float, second: float) -> float:
        """Return the unsigned yaw-axis difference modulo 180 degrees.

        中文：返回按 180 度轴对称折叠后的无符号航向误差。
        """

        difference = abs(first - second) % np.pi
        return float(min(difference, np.pi - difference))

    def truth_fields(geom_id: int) -> dict[str, object]:
        """Read one geom's simulator truth for offline audit only.

        中文：仅为离线评估读取一个 geom 的仿真中心、尺寸和方向。
        """

        truth_center = np.asarray(data.geom_xpos[geom_id], dtype=np.float64).copy()
        fields: dict[str, object] = {
            "geom_id": int(geom_id),
            "truth_center": truth_center.tolist(),
            "actual_center_xyz": truth_center.tolist(),
            "truth_usage": "offline_audit_only",
        }
        if int(model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_BOX):
            fields["geometry"] = "non_box_center_only"
            return fields
        truth_sizes = 2.0 * np.asarray(model.geom_size[geom_id], dtype=np.float64)
        truth_rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
        truth_yaw = float(np.arctan2(truth_rotation[1, 0], truth_rotation[0, 0]))
        fields.update(
            {
                "geometry": "box_obb",
                "truth_size_xyz": truth_sizes.tolist(),
                "actual_size_xyz": truth_sizes.tolist(),
                "truth_yaw_rad": truth_yaw,
                "truth_yaw_deg": float(np.rad2deg(truth_yaw)),
                "actual_yaw_rad": truth_yaw,
                "actual_yaw_deg": float(np.rad2deg(truth_yaw)),
            }
        )
        return fields

    def add_estimate_errors(
        record: dict[str, object],
        observed_center: np.ndarray,
        observed_sizes: np.ndarray | None,
        observed_yaw: float | None,
    ) -> None:
        """Attach estimate-minus-truth errors to one audit record.

        中文：把一个观测估计与真值的中心、尺寸和方向误差写入审计记录。
        """

        truth_center = np.asarray(record["truth_center"], dtype=np.float64)
        center_error = np.asarray(observed_center, dtype=np.float64) - truth_center
        record.update(
            {
                "estimate_available": True,
                "observed_center": np.asarray(observed_center, dtype=np.float64).tolist(),
                "estimated_center_xyz": np.asarray(observed_center, dtype=np.float64).tolist(),
                "center_error_xyz": center_error.tolist(),
                "center_error_norm": float(np.linalg.norm(center_error)),
                "center_error_xyz_mm": (1000.0 * center_error).tolist(),
                "center_error_norm_mm": float(1000.0 * np.linalg.norm(center_error)),
            }
        )
        if observed_sizes is None or "truth_size_xyz" not in record:
            return
        truth_sizes = np.asarray(record["truth_size_xyz"], dtype=np.float64)
        size_error = np.asarray(observed_sizes, dtype=np.float64) - truth_sizes
        record.update(
            {
                "observed_size_xyz": np.asarray(observed_sizes, dtype=np.float64).tolist(),
                "estimated_size_xyz": np.asarray(observed_sizes, dtype=np.float64).tolist(),
                "size_error_xyz": size_error.tolist(),
                "size_error_norm": float(np.linalg.norm(size_error)),
                "size_error_xyz_mm": (1000.0 * size_error).tolist(),
                "size_error_norm_mm": float(1000.0 * np.linalg.norm(size_error)),
            }
        )
        if observed_yaw is None:
            return
        truth_yaw = float(record["truth_yaw_rad"])
        yaw_error = wrapped_axis_error(float(observed_yaw), truth_yaw)
        truth_xy = truth_sizes[:2]
        square_ambiguous = bool(
            max(truth_xy) / max(min(truth_xy), 1e-9) < 1.10
        )
        record.update(
            {
                "observed_yaw_rad": float(observed_yaw),
                "observed_yaw_deg": float(np.rad2deg(observed_yaw)),
                "yaw_error_rad": yaw_error,
                "yaw_error_deg": float(np.rad2deg(yaw_error)),
                "yaw_observable": not square_ambiguous,
            }
        )

    records: dict[str, object] = {}
    observed_blockers = {
        str(getattr(blocker, "name", "")): blocker
        for blocker in scan.get("clutter", []) or []
    }
    for geom_id in sorted(clutter_geom_ids(model)):
        name = str(model.geom(geom_id).name)
        blocker = observed_blockers.get(name)
        occupancy = None if blocker is None else getattr(blocker, "occupancy", None)
        record = {
            "object_role": "obstacle",
            "object_name": name,
            "estimate_source": "fused_rgbd_observed_obb",
            **truth_fields(geom_id),
        }
        if occupancy is None:
            record.update(
                {
                    "estimate_available": False,
                    "estimate_reason": "object_not_observed_in_current_scan",
                }
            )
            records[name] = record
            continue
        observed_center = np.asarray(occupancy.center, dtype=np.float64)
        observed_xy_sizes = 2.0 * np.asarray(occupancy.obb_half_xy, dtype=np.float64)
        observed_z_size = float(np.ptp(np.asarray(occupancy.z_range, dtype=np.float64)))
        if record.get("geometry") != "box_obb":
            add_estimate_errors(record, observed_center, None, None)
            records[name] = record
            continue

        truth_sizes = np.asarray(record["truth_size_xyz"], dtype=np.float64)
        truth_yaw = float(record["truth_yaw_rad"])
        observed_axes = np.asarray(occupancy.obb_axes_xy, dtype=np.float64)
        assignments = []
        for observed_axis_index in (0, 1):
            observed_yaw = float(
                np.arctan2(
                    observed_axes[1, observed_axis_index],
                    observed_axes[0, observed_axis_index],
                )
            )
            xy_sizes = (
                observed_xy_sizes
                if observed_axis_index == 0
                else observed_xy_sizes[::-1]
            )
            size_error_xy = xy_sizes - truth_sizes[:2]
            yaw_error = wrapped_axis_error(observed_yaw, truth_yaw)
            assignments.append(
                (
                    float(np.linalg.norm(size_error_xy)) + 0.01 * yaw_error,
                    xy_sizes,
                    observed_yaw,
                    yaw_error,
                )
            )
        _, aligned_xy_sizes, observed_yaw, _ = min(
            assignments,
            key=lambda item: item[0],
        )
        observed_sizes = np.array(
            [aligned_xy_sizes[0], aligned_xy_sizes[1], observed_z_size],
            dtype=np.float64,
        )
        add_estimate_errors(record, observed_center, observed_sizes, observed_yaw)
        records[name] = record

    target_ids = list(eval_shapes.target_geom_ids(model))
    if target_ids:
        target_geom_id = next(
            (
                geom_id
                for geom_id in target_ids
                if str(model.geom(geom_id).name) == "target"
            ),
            target_ids[0],
        )
        target_record = {
            "object_role": "target",
            "object_name": "target",
            **truth_fields(int(target_geom_id)),
        }
        target_points = np.asarray(
            scan.get(
                "planning_target_points",
                scan.get("target_points", np.empty((0, 3))),
            ),
            dtype=np.float64,
        ).reshape(-1, 3)
        completion = dict(scan.get("target_completion", {}) or {})
        if completion.get("enabled") and all(
            key in completion for key in ("estimated_mins", "estimated_maxs")
        ):
            mins = np.asarray(completion["estimated_mins"], dtype=np.float64)
            maxs = np.asarray(completion["estimated_maxs"], dtype=np.float64)
            estimate_source = "target_symmetric_completion"
        elif len(target_points) >= 3:
            mins = np.percentile(target_points, 2.0, axis=0)
            maxs = np.percentile(target_points, 98.0, axis=0)
            estimate_source = "planning_target_points_robust_aabb"
        else:
            mins = maxs = None
            estimate_source = "target_points_unavailable"
        target_record.update(
            {
                "estimate_source": estimate_source,
                "estimate_point_count": int(len(target_points)),
            }
        )
        if mins is None or maxs is None:
            target_record.update(
                {
                    "estimate_available": False,
                    "estimate_reason": "insufficient_target_points",
                }
            )
        else:
            add_estimate_errors(
                target_record,
                0.5 * (mins + maxs),
                maxs - mins,
                0.0,
            )
        records["target"] = target_record
    return {
        "truth_usage": "offline_audit_only",
        "estimated_objects": sorted(
            name
            for name, record in records.items()
            if bool(record.get("estimate_available", False))
        ),
        "missing_estimates": sorted(
            name
            for name, record in records.items()
            if not bool(record.get("estimate_available", False))
        ),
        "objects": records,
    }


def offline_platform_boundary_audit(
    mujoco,
    model,
    data,
    scan: dict[str, object],
) -> dict[str, object]:
    """Compare the RGB-D platform hypothesis with simulator truth offline.

    Inputs / 输入:
        Final online scan plus MuJoCo model/state. The online scan has already
        produced its inferred boundary before any truth is read.
    Outputs / 输出:
        JSON-safe estimated/actual bounds, center and size errors, top-plane
        error, and XY rectangle IoU. Truth is audit-only and cannot affect NBV,
        clearing, grasping, or acceptance decisions.

    将 RGB-D 推测平台与仿真真值做离线对比。返回边界、中心、
    尺寸、顶面高度误差和 XY IoU；真值绝不参与在线决策。
    """

    try:
        geom_id = int(model.geom("platform").id)
    except Exception:
        return {
            "truth_usage": "offline_audit_only",
            "estimate_available": False,
            "reason": "platform_geom_missing",
        }
    if int(model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_BOX):
        return {
            "truth_usage": "offline_audit_only",
            "estimate_available": False,
            "reason": "platform_geom_not_box",
            "geom_id": geom_id,
        }

    center = np.asarray(data.geom_xpos[geom_id], dtype=np.float64)
    rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
    half_size = np.asarray(model.geom_size[geom_id], dtype=np.float64)
    local_corners = np.asarray(
        [
            [sx * half_size[0], sy * half_size[1], sz * half_size[2]]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )
    world_corners = center + local_corners @ rotation.T
    actual_lower = np.min(world_corners[:, :2], axis=0)
    actual_upper = np.max(world_corners[:, :2], axis=0)
    actual_center = 0.5 * (actual_lower + actual_upper)
    actual_size = actual_upper - actual_lower
    actual_top_z = float(np.max(world_corners[:, 2]))
    record: dict[str, object] = {
        "truth_usage": "offline_audit_only",
        "geom_id": geom_id,
        "boundary_directly_complete": bool(
            scan.get("platform_boundary_complete", False)
        ),
        "boundary_inferred_accepted": bool(
            scan.get("platform_boundary_inferred", False)
        ),
        "boundary_inference_confidence": float(
            scan.get("platform_boundary_inference_confidence", 0.0)
        ),
        "observed_edge_sides": list(
            scan.get("observed_platform_edge_sides", ())
        ),
        "actual_bounds_xy": [
            [float(actual_lower[0]), float(actual_upper[0])],
            [float(actual_lower[1]), float(actual_upper[1])],
        ],
        "actual_center_xy": actual_center.tolist(),
        "actual_size_xy": actual_size.tolist(),
        "actual_top_z": actual_top_z,
        "observed_closed_bounds_xy": scan.get("observed_platform_bounds_xy"),
        "inferred_hypothesis_bounds_xy": scan.get(
            "inferred_platform_bounds_xy"
        ),
    }
    direct_bounds = scan.get("observed_platform_bounds_xy")
    inferred_bounds = scan.get("inferred_platform_bounds_xy")
    if (
        bool(scan.get("platform_boundary_complete", False))
        and direct_bounds is not None
    ):
        selected_bounds = direct_bounds
        estimate_source = "rgbd_observed_closed_boundary"
    else:
        selected_bounds = inferred_bounds
        estimate_source = "rgbd_platform_boundary_inference"
    record["estimate_source"] = estimate_source
    if selected_bounds is None:
        record.update(
            {
                "estimate_available": False,
                "reason": "platform_bounds_estimate_unavailable",
            }
        )
        return record

    estimated = np.asarray(selected_bounds, dtype=np.float64).reshape(2, 2)
    estimated_lower = np.array(
        [estimated[0, 0], estimated[1, 0]], dtype=np.float64
    )
    estimated_upper = np.array(
        [estimated[0, 1], estimated[1, 1]], dtype=np.float64
    )
    estimated_center = 0.5 * (estimated_lower + estimated_upper)
    estimated_size = estimated_upper - estimated_lower
    lower_error = estimated_lower - actual_lower
    upper_error = estimated_upper - actual_upper
    center_error = estimated_center - actual_center
    size_error = estimated_size - actual_size
    intersection_size = np.maximum(
        0.0,
        np.minimum(estimated_upper, actual_upper)
        - np.maximum(estimated_lower, actual_lower),
    )
    intersection_area = float(np.prod(intersection_size))
    estimated_area = float(np.prod(np.maximum(estimated_size, 0.0)))
    actual_area = float(np.prod(actual_size))
    union_area = estimated_area + actual_area - intersection_area
    estimated_top_z = scan.get("platform_plane_z")
    record.update(
        {
            "estimate_available": True,
            "estimated_bounds_xy": estimated.tolist(),
            "estimated_center_xy": estimated_center.tolist(),
            "estimated_size_xy": estimated_size.tolist(),
            "lower_bound_error_xy_mm": (1000.0 * lower_error).tolist(),
            "upper_bound_error_xy_mm": (1000.0 * upper_error).tolist(),
            "center_error_xy_mm": (1000.0 * center_error).tolist(),
            "center_error_norm_mm": float(1000.0 * np.linalg.norm(center_error)),
            "size_error_xy_mm": (1000.0 * size_error).tolist(),
            "size_error_norm_mm": float(1000.0 * np.linalg.norm(size_error)),
            "bounds_iou_xy": (
                intersection_area / union_area if union_area > 1e-12 else 0.0
            ),
            "estimated_top_z": (
                None if estimated_top_z is None else float(estimated_top_z)
            ),
            "top_z_error_mm": (
                None
                if estimated_top_z is None
                else float(1000.0 * (float(estimated_top_z) - actual_top_z))
            ),
        }
    )
    return record


def print_summary(
    case_name: str,
    xml_path: Path,
    perception: str,
    visible_points: int,
    candidate_count: int,
    choice,
) -> None:
    """Print a compact, stable candidate summary before execution.

    中文：在真实执行抓取前，输出稳定、便于脚本解析的场景和候选摘要。

    Inputs / 输入:
        case_name/xml_path/perception: scene identity and perception mode.
        visible_points/candidate_count: observation and generation counts.
        choice: selected candidate with IK, support, and scoring metrics.
        场景名与 XML 路径、感知模式、可见点数、候选数和已选抓取。

    Outputs / 输出:
        None. Summary lines are written to standard output.
        无返回值；摘要行写入标准输出。
    """

    print(f"case={case_name}")
    print(f"xml={xml_path}")
    print(f"perception={perception}, visible_points={visible_points}, generated_candidates={candidate_count}")
    print(
        "selected "
        f"candidate={choice.index}, feasible={choice.feasible}, score={choice.score:.5f}, "
        f"source={getattr(choice, 'source', 'graspnet')}, "
        f"base={choice.base_score:.5f}, center_penalty={choice.center_penalty:.4f}, "
        f"pad_proxy={choice.pad_proxy_contacts_fixed}/{choice.pad_proxy_contacts_moving}, "
        f"pad_penalty={choice.pad_proxy_penalty:.4f}, "
        f"side_center_penalty={choice.side_center_penalty:.4f}, "
        f"side_center_offset={choice.side_center_offset_norm:.3f}, "
        f"entry_penalty={choice.pad_proxy_entry_penalty:.4f}, "
        f"preclose_safe={getattr(choice, 'preclose_path_safe', True)}, "
        f"closure_feasible={getattr(choice, 'closure_feasible', True)}, "
        f"closure_q={float(getattr(choice, 'closure_q', 0.0)):.4f}, "
        f"closure_aperture={float(getattr(choice, 'closure_aperture', 0.0)):.4f}, "
        f"predicted_target_shift={float(getattr(choice, 'predicted_target_shift', 0.0)):.4f}, "
        f"grasp_gap={float(getattr(choice, 'easy_grasp_gap', eval_shapes.GRASP_GAP)):.4f}, "
        f"grasp_z_bias={float(getattr(choice, 'easy_grasp_z_bias', eval_shapes.GRASP_Z_BIAS)):.4f}, "
        f"engage={np.round(choice.engage, 4).tolist()}, jaw={np.round(choice.jaw, 4).tolist()}, "
        f"pre_err={choice.pre_err:.4f}, grasp_err={choice.grasp_err:.4f}"
    )
