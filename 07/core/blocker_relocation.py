"""Observation-limited planning for picking and relocating grasp blockers.

Inputs:
    Robust blocker/target occupancies, other observed occupancies, robot state,
    and known platform bounds. Optional reachability callbacks may use robot
    kinematics, but object body/qpos truth is never accepted by this module.

Outputs:
    A :class:`RelocationPlan` describing blocker pickup geometry, a free on-
    platform placement, transit height, and planning diagnostics. Execution and
    RGB-D verification remain the caller's responsibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

import config as cfg
from observed_occupancy import ObservedOccupancy


@dataclass(frozen=True)
class RelocationPlan:
    blocker: str
    pickup_center: np.ndarray
    pickup_jaw: np.ndarray
    placement_center: np.ndarray
    translation: np.ndarray
    transit_z: float
    score: float
    diagnostics: dict[str, object] = field(default_factory=dict)


def support_anchored_pickup_height(occupancy: ObservedOccupancy) -> float:
    """Estimate a stable side-centre grasp height from observed support/top.

    English contract / 英文契约:
        Purpose: ``support_anchored_pickup_height`` implements the support anchored pickup height step.
        Inputs: ``occupancy``.
        Output: Returns ``float``.
        Flow: directly calls ``max``, ``float``, ``np.percentile``, ``np.clip``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``support_anchored_pickup_height`` 实现支撑`anchored``pickup``height`步骤。
        输入：``occupancy``。
        输出：返回 ``float``。
        流程：直接调用 ``max``、``float``、``np.percentile``、``np.clip``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    observed_top = max(
        float(occupancy.raw_maxs[2]),
        float(occupancy.robust_maxs[2]),
        float(np.percentile(occupancy.robust_points[:, 2], 95.0)),
    )
    height = max(observed_top - float(cfg.PLAT_TOP), 2.0 * float(occupancy.voxel_size))
    return float(
        np.clip(
            float(cfg.PLAT_TOP) + 0.5 * height + float(cfg.GRASP_Z_BIAS),
            float(cfg.PLAT_TOP) + float(occupancy.voxel_size),
            observed_top - float(occupancy.voxel_size),
        )
    )


def _polygon_axes(polygon: np.ndarray) -> list[np.ndarray]:
    """Implement the module's polygon axes operation.

    实现本模块的`polygon``axes`功能。

    English contract / 英文契约:
        Purpose: ``_polygon_axes`` implements the polygon axes step.
        Inputs: ``polygon``.
        Output: Returns ``list[np.ndarray]``.
        Flow: directly calls ``range``, ``len``, ``np.array``, ``float``, ``np.linalg.norm``, ``axes.append``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_polygon_axes`` 实现`polygon``axes`步骤。
        输入：``polygon``。
        输出：返回 ``list[np.ndarray]``。
        流程：直接调用 ``range``、``len``、``np.array``、``float``、``np.linalg.norm``、``axes.append``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    axes = []
    for index in range(len(polygon)):
        edge = polygon[(index + 1) % len(polygon)] - polygon[index]
        normal = np.array([-edge[1], edge[0]], dtype=np.float64)
        norm = float(np.linalg.norm(normal))
        if norm > 1e-9:
            axes.append(normal / norm)
    return axes


def polygons_intersect(a: np.ndarray, b: np.ndarray, margin: float = 0.0) -> bool:
    """Return whether two convex XY polygons overlap under a safety margin.

    English contract / 英文契约:
        Purpose: ``polygons_intersect`` implements the polygons intersect step.
        Inputs: ``a``, ``b``, ``margin``.
        Output: Returns ``bool``.
        Flow: directly calls ``np.asarray``, ``_polygon_axes``, ``float``, ``proj_a.max``, ``proj_b.min``, ``proj_b.max``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``polygons_intersect`` 实现`polygons``intersect`步骤。
        输入：``a``、``b``、``margin``。
        输出：返回 ``bool``。
        流程：直接调用 ``np.asarray``、``_polygon_axes``、``float``、``proj_a.max``、``proj_b.min``、``proj_b.max``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    poly_a = np.asarray(a, dtype=np.float64)
    poly_b = np.asarray(b, dtype=np.float64)
    for axis in [*_polygon_axes(poly_a), *_polygon_axes(poly_b)]:
        proj_a = poly_a @ axis
        proj_b = poly_b @ axis
        if float(proj_a.max()) + margin < float(proj_b.min()) or float(proj_b.max()) + margin < float(proj_a.min()):
            return False
    return True


def translated_polygon(occupancy: ObservedOccupancy, center_xy: np.ndarray) -> np.ndarray:
    """Implement the module's translated polygon operation.

    实现本模块的`translated``polygon`功能。

    English contract / 英文契约:
        Purpose: ``translated_polygon`` implements the translated polygon step.
        Inputs: ``occupancy``, ``center_xy``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.asarray``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``translated_polygon`` 实现`translated``polygon`步骤。
        输入：``occupancy``、``center_xy``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.asarray``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    delta = np.asarray(center_xy, dtype=np.float64)[:2] - occupancy.obb_center_xy
    return occupancy.obb_corners_xy + delta


def placement_is_free(
    blocker: ObservedOccupancy,
    center_xy: np.ndarray,
    target: ObservedOccupancy,
    others: Iterable[ObservedOccupancy],
    platform_bounds: tuple[tuple[float, float], tuple[float, float]],
    *,
    edge_margin: float = 0.012,
    target_margin: float = 0.035,
    object_margin: float = 0.012,
) -> bool:
    """Validate an on-platform OBB placement against observed occupancies.

    English contract / 英文契约:
        Purpose: ``placement_is_free`` implements the placement is free step.
        Inputs: ``blocker``, ``center_xy``, ``target``, ``others``, ``platform_bounds``, ``edge_margin``, ``target_margin``, ``object_margin``.
        Output: Returns ``bool``.
        Flow: directly calls ``translated_polygon``, ``np.any``, ``polygons_intersect``; contains 5 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``placement_is_free`` 实现`placement``is``free`步骤。
        输入：``blocker``、``center_xy``、``target``、``others``、``platform_bounds``、``edge_margin``、``target_margin``、``object_margin``。
        输出：返回 ``bool``。
        流程：直接调用 ``translated_polygon``、``np.any``、``polygons_intersect``；包含 5 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    polygon = translated_polygon(blocker, center_xy)
    x_range, y_range = platform_bounds
    if (
        np.any(polygon[:, 0] < x_range[0] + edge_margin)
        or np.any(polygon[:, 0] > x_range[1] - edge_margin)
        or np.any(polygon[:, 1] < y_range[0] + edge_margin)
        or np.any(polygon[:, 1] > y_range[1] - edge_margin)
    ):
        return False
    if polygons_intersect(polygon, target.obb_corners_xy, target_margin):
        return False
    for occupancy in others:
        if occupancy.name == blocker.name:
            continue
        if polygons_intersect(polygon, occupancy.obb_corners_xy, object_margin):
            return False
    return True


def _jaw_candidates(occupancy: ObservedOccupancy, candidate_jaws: Iterable[np.ndarray] | None) -> list[np.ndarray]:
    """Implement the module's jaw candidates operation.

    实现本模块的`jaw``candidates`功能。

    English contract / 英文契约:
        Purpose: ``_jaw_candidates`` implements the jaw candidates step.
        Inputs: ``occupancy``, ``candidate_jaws``.
        Output: Returns ``list[np.ndarray]``.
        Flow: directly calls ``np.asarray(jaw, dtype=np.float64).reshape``, ``np.asarray``, ``len``, ``np.linalg.norm``, ``np.array``, ``candidates.append``; contains 6 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_jaw_candidates`` 实现`jaw``candidates`步骤。
        输入：``occupancy``、``candidate_jaws``。
        输出：返回 ``list[np.ndarray]``。
        流程：直接调用 ``np.asarray(jaw, dtype=np.float64).reshape``、``np.asarray``、``len``、``np.linalg.norm``、``np.array``、``candidates.append``；包含 6 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    candidates: list[np.ndarray] = []
    for jaw in candidate_jaws or ():
        vector = np.asarray(jaw, dtype=np.float64).reshape(-1)
        if len(vector) < 2 or np.linalg.norm(vector[:2]) < 1e-9:
            continue
        normalized = np.array([vector[0], vector[1], 0.0], dtype=np.float64)
        normalized /= np.linalg.norm(normalized)
        candidates.append(normalized)
    axes = occupancy.obb_axes_xy
    widths = occupancy.obb_half_xy * 2.0
    for index in np.argsort(widths):
        axis = axes[:, int(index)]
        for degrees in getattr(cfg, "BLOCKER_RELOCATION_JAW_OFFSETS_DEG", (0, -15, 15, -30, 30)):
            theta = np.deg2rad(float(degrees))
            rotation = np.array(
                [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
                dtype=np.float64,
            )
            rotated = rotation @ axis
            candidates.extend(
                [
                    np.array([rotated[0], rotated[1], 0.0], dtype=np.float64),
                    np.array([-rotated[0], -rotated[1], 0.0], dtype=np.float64),
                ]
            )
    unique: list[np.ndarray] = []
    for jaw in candidates:
        # Signed jaw directions are distinct for an asymmetric gripper: +axis
        # and -axis place the fixed pad on opposite object faces and can have
        # very different reachability in clutter.
        # 对单侧定夹垫夹爪，正反 jaw 会从物体两侧接近，不得按
        # 无符号轴合并。
        if any(float(jaw[:2] @ other[:2]) > 0.985 for other in unique):
            continue
        unique.append(jaw)
    return unique


def plan_blocker_relocation(
    blocker_occupancy: ObservedOccupancy,
    target_occupancy: ObservedOccupancy,
    other_occupancies: Iterable[ObservedOccupancy],
    robot_state: np.ndarray,
    platform_bounds: tuple[tuple[float, float], tuple[float, float]],
    *,
    candidate_jaws: Iterable[np.ndarray] | None = None,
    reachability: Callable[[np.ndarray, np.ndarray, np.ndarray, float], tuple[bool, dict[str, object]]] | None = None,
    diagnostics: dict[str, object] | None = None,
    grid_step: float = 0.020,
    max_grasp_width: float = cfg.BLOCKER_MAX_GRASP_WIDTH,
) -> RelocationPlan | None:
    """Plan the nearest safe blocker pickup and on-platform placement.

    English contract / 英文契约:
        Purpose: ``plan_blocker_relocation`` implements the plan blocker relocation step.
        Inputs: ``blocker_occupancy``, ``target_occupancy``, ``other_occupancies``, ``robot_state``, ``platform_bounds``, ``candidate_jaws``, ``reachability``, ``diagnostics``, ``grid_step``, ``max_grasp_width``.
        Output: Returns ``RelocationPlan | None``.
        Flow: directly calls ``float``, ``len``, ``diagnostics.update``, ``max``, ``support_anchored_pickup_height``, ``getattr``; contains 13 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``plan_blocker_relocation`` 实现规划障碍搬移步骤。
        输入：``blocker_occupancy``、``target_occupancy``、``other_occupancies``、``robot_state``、``platform_bounds``、``candidate_jaws``、``reachability``、``diagnostics``、``grid_step``、``max_grasp_width``。
        输出：返回 ``RelocationPlan | None``。
        流程：直接调用 ``float``、``len``、``diagnostics.update``、``max``、``support_anchored_pickup_height``、``getattr``；包含 13 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    del robot_state  # Included in the public contract; kinematics use the callback.
    blocker = blocker_occupancy
    target = target_occupancy
    others = [item for item in other_occupancies if item.name not in {blocker.name, target.name}]
    if blocker.confidence < float(cfg.BLOCKER_RELOCATION_MIN_CONFIDENCE) or len(blocker.voxel_points) < 8:
        if diagnostics is not None:
            diagnostics.update({"reason": "insufficient_blocker_observation"})
        return None
    blocker_top = max(float(blocker.raw_maxs[2]), float(blocker.robust_maxs[2]))
    pickup_z = support_anchored_pickup_height(blocker)
    highest_other_z = max([target.robust_maxs[2], *[item.robust_maxs[2] for item in others]])
    carried_top_offset = max(blocker_top - pickup_z, 0.0)
    transit_z = float(
        max(
            pickup_z + float(getattr(cfg, "BLOCKER_RELOCATION_MIN_LIFT", 0.025)),
            float(highest_other_z)
            + float(getattr(cfg, "BLOCKER_RELOCATION_TOP_CLEARANCE", 0.015))
            - carried_top_offset,
        )
    )
    pickup_center = blocker.center.copy()
    pickup_center[2] = pickup_z
    x_range, y_range = platform_bounds
    xs = np.arange(x_range[0], x_range[1] + grid_step * 0.5, grid_step)
    ys = np.arange(y_range[0], y_range[1] + grid_step * 0.5, grid_step)
    placements = []
    for x in xs:
        for y in ys:
            center_xy = np.array([x, y], dtype=np.float64)
            if not placement_is_free(blocker, center_xy, target, others, platform_bounds):
                continue
            travel = float(np.linalg.norm(center_xy - blocker.obb_center_xy))
            target_distance = float(np.linalg.norm(center_xy - target.obb_center_xy))
            placements.append((travel, -target_distance, center_xy))
    placements.sort(key=lambda item: (item[0], item[1]))

    rejected: dict[str, int] = {"gripper_width": 0, "ik_or_path": 0}
    reachability_reasons: dict[str, int] = {}
    best_ik_errors: list[float] = []
    best: RelocationPlan | None = None
    jaws = _jaw_candidates(blocker, candidate_jaws)
    for jaw in jaws:
        local_axis = blocker.obb_axes_xy.T @ jaw[:2]
        grasp_width = float(2.0 * np.sum(np.abs(local_axis) * blocker.obb_half_xy))
        if grasp_width > float(max_grasp_width):
            rejected["gripper_width"] += 1
            continue
        for travel, _, center_xy in placements:
            # placement_center is the expected object center used by RGB-D
            # verification; the gripper itself only translates in XY.
            # placement_center 表示重扫验证使用的物体中心；夹爪搬运仅做 XY 平移。
            placement = np.array([center_xy[0], center_xy[1], blocker.center[2]], dtype=np.float64)
            translation = np.array(
                [
                    center_xy[0] - blocker.obb_center_xy[0],
                    center_xy[1] - blocker.obb_center_xy[1],
                    0.0,
                ],
                dtype=np.float64,
            )
            reachable = True
            details: dict[str, object] = {}
            if reachability is not None:
                reachable, details = reachability(pickup_center, placement, jaw, transit_z)
            if not reachable:
                rejected["ik_or_path"] += 1
                reason = str(details.get("failure_stage", details.get("path_reason", "ik_or_path")))
                reachability_reasons[reason] = reachability_reasons.get(reason, 0) + 1
                errors = [float(value) for value in details.get("ik_errors", [])]
                if errors and (not best_ik_errors or sum(errors) < sum(best_ik_errors)):
                    best_ik_errors = errors
                continue
            score = travel + 0.02 * grasp_width + float(details.get("ik_cost", 0.0))
            plan = RelocationPlan(
                blocker=blocker.name,
                pickup_center=pickup_center.copy(),
                pickup_jaw=jaw.copy(),
                placement_center=placement,
                translation=translation,
                transit_z=transit_z,
                score=float(score),
                diagnostics={
                    "grasp_width": grasp_width,
                    "travel": travel,
                    "grid_step": float(grid_step),
                    "pickup_z": pickup_z,
                    "carried_top_offset": carried_top_offset,
                    "top_clearance": float(getattr(cfg, "BLOCKER_RELOCATION_TOP_CLEARANCE", 0.015)),
                    "rejected": dict(rejected),
                    **details,
                },
            )
            if best is None or plan.score < best.score:
                best = plan
            break
    if diagnostics is not None:
        diagnostics.update(
            {
                "reason": "ok" if best is not None else "no_safe_pick_and_place",
                "placement_candidates": len(placements),
                "jaw_candidates": len(jaws),
                "rejected": dict(rejected),
                "reachability_reasons": reachability_reasons,
                "best_ik_errors": best_ik_errors,
                "transit_z": transit_z,
            }
        )
    return best
