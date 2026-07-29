"""Dynamic next-best-view planning for unexplored workplane regions.

Inputs / 输入:
    A merged RGB-D scan from ``clutter_perception.merge_views()``, current
    robot state, and previously executed scan qposes.
    输入为融合后的 RGB-D 扫描、机器人当前状态和已访问扫描姿态。

Outputs / 输出:
    ``WorkspaceCoverageState`` describes measured/accounted/unknown platform
    cells. ``plan_next_workspace_view()`` returns one online-generated camera
    action plus a JSON-safe audit. No case name, fixed env pose, object qpos, or
    simulator body pose is consumed.
    输出真实覆盖状态和一个在线生成的相机动作；不读取场景名或物体真值。

Program flow / 程序流程:
    measured plane cells -> unknown connected frontiers -> camera look-at specs
    -> coarse gain ordering -> robot-only IK -> frustum/voxel LOS
    -> observed-occupancy guard -> unknown-workplane hard guard -> best view.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Iterable

import numpy as np

import active_view_planning
import clutter_perception
import config as cfg
import observed_path_safety
import robot_observation


@dataclass(frozen=True)
class WorkspaceFrontier:
    """One connected unexplored region on the measured workplane grid."""

    frontier_id: str
    cells: frozenset[int]
    boundary_cells: frozenset[int]
    center_xy: np.ndarray
    known_side_direction: np.ndarray
    area: float

    def to_json(self) -> dict[str, object]:
        """Implement the module's to json operation.

        实现本模块的`to``json`功能。

        English contract / 英文契约:
            Purpose: ``WorkspaceFrontier.to_json`` implements the to json step.
            Inputs: ``self``.
            Output: Returns ``dict[str, object]``.
            Flow: directly calls ``len``, ``np.round(self.center_xy, 5).tolist``, ``np.round``, ``np.round(self.known_side_direction, 5).tolist``, ``float``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``WorkspaceFrontier.to_json`` 实现`to``json`步骤。
            输入：``self``。
            输出：返回 ``dict[str, object]``。
            流程：直接调用 ``len``、``np.round(self.center_xy, 5).tolist``、``np.round``、``np.round(self.known_side_direction, 5).tolist``、``float``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return {
            "frontier_id": self.frontier_id,
            "cell_count": len(self.cells),
            "boundary_cell_count": len(self.boundary_cells),
            "center_xy": np.round(self.center_xy, 5).tolist(),
            "known_side_direction": np.round(self.known_side_direction, 5).tolist(),
            "area": float(self.area),
        }


@dataclass(frozen=True)
class WorkspaceCoverageState:
    """Immutable coverage snapshot valid for one physical scene epoch."""

    scene_epoch: int
    resolution: float
    shape: tuple[int, int]
    observed_plane_cells: frozenset[int]
    obstacle_footprint_cells: frozenset[int]
    accounted_cells: frozenset[int]
    unknown_cells: frozenset[int]
    plane_coverage_ratio: float
    accounted_coverage_ratio: float
    frontiers: tuple[WorkspaceFrontier, ...]
    successful_distinct_views: int
    target_detected: bool = False
    target_hypothesis_cells: frozenset[int] = frozenset()
    unattributed_target_hypothesis_cells: frozenset[int] = frozenset()
    unverified_shadow_hypothesis_cells: frozenset[int] = frozenset()
    resolved_shadow_hypothesis_cells: frozenset[int] = frozenset()
    search_priority_cells: frozenset[int] = frozenset()
    likely_occluders: tuple[tuple[str, int], ...] = ()
    target_search_complete: bool = False
    target_search_reason: str = "legacy_coverage"

    def to_json(self) -> dict[str, object]:
        """Implement the module's to json operation.

        实现本模块的`to``json`功能。

        English contract / 英文契约:
            Purpose: ``WorkspaceCoverageState.to_json`` implements the to json step.
            Inputs: ``self``.
            Output: Returns ``dict[str, object]``.
            Flow: directly calls ``list``, ``len``, ``item.to_json``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``WorkspaceCoverageState.to_json`` 实现`to``json`步骤。
            输入：``self``。
            输出：返回 ``dict[str, object]``。
            流程：直接调用 ``list``、``len``、``item.to_json``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return {
            "scene_epoch": self.scene_epoch,
            "resolution": self.resolution,
            "shape": list(self.shape),
            "observed_plane_cells": len(self.observed_plane_cells),
            "obstacle_footprint_cells": len(self.obstacle_footprint_cells),
            "accounted_cells": len(self.accounted_cells),
            "unknown_cells": len(self.unknown_cells),
            "plane_coverage_ratio": self.plane_coverage_ratio,
            "accounted_coverage_ratio": self.accounted_coverage_ratio,
            "successful_distinct_views": self.successful_distinct_views,
            "target_detected": self.target_detected,
            "target_hypothesis_cells": len(self.target_hypothesis_cells),
            "unattributed_target_hypothesis_cells": len(
                self.unattributed_target_hypothesis_cells
            ),
            "unverified_shadow_hypothesis_cells": len(
                self.unverified_shadow_hypothesis_cells
            ),
            "resolved_shadow_hypothesis_cells": len(
                self.resolved_shadow_hypothesis_cells
            ),
            "search_priority_cells": len(self.search_priority_cells),
            "likely_occluders": [
                {"name": name, "hypothesis_cells": count}
                for name, count in self.likely_occluders
            ],
            "target_search_complete": self.target_search_complete,
            "target_search_reason": self.target_search_reason,
            "frontiers": [item.to_json() for item in self.frontiers],
        }


@dataclass(frozen=True)
class WorkspaceViewCandidate:
    """One dynamically generated, reachable, and guarded camera action."""

    name: str
    qpos: np.ndarray
    frontier_id: str
    camera_position: np.ndarray
    look_at: np.ndarray
    score: float
    expected_gain: float
    predicted_new_cells: frozenset[int]
    predicted_frontier_cells: int
    motion_cost: float
    position_error: float
    angular_error: float

    def to_json(self) -> dict[str, object]:
        """Implement the module's to json operation.

        实现本模块的`to``json`功能。

        English contract / 英文契约:
            Purpose: ``WorkspaceViewCandidate.to_json`` implements the to json step.
            Inputs: ``self``.
            Output: Returns ``dict[str, object]``.
            Flow: directly calls ``np.round(self.qpos, 5).tolist``, ``np.round``, ``np.round(self.camera_position, 5).tolist``, ``np.round(self.look_at, 5).tolist``, ``float``, ``len``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``WorkspaceViewCandidate.to_json`` 实现`to``json`步骤。
            输入：``self``。
            输出：返回 ``dict[str, object]``。
            流程：直接调用 ``np.round(self.qpos, 5).tolist``、``np.round``、``np.round(self.camera_position, 5).tolist``、``np.round(self.look_at, 5).tolist``、``float``、``len``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return {
            "name": self.name,
            "qpos": np.round(self.qpos, 5).tolist(),
            "frontier_id": self.frontier_id,
            "camera_position": np.round(self.camera_position, 5).tolist(),
            "look_at": np.round(self.look_at, 5).tolist(),
            "score": float(self.score),
            "expected_gain": float(self.expected_gain),
            "predicted_new_cells": len(self.predicted_new_cells),
            "predicted_frontier_cells": self.predicted_frontier_cells,
            "motion_cost": self.motion_cost,
            "position_error": self.position_error,
            "angular_error": self.angular_error,
        }


@dataclass(frozen=True)
class WorkspaceViewDecision:
    """Selected action and complete planner audit for one NBV iteration."""

    selected: WorkspaceViewCandidate | None
    candidates: tuple[WorkspaceViewCandidate, ...]
    rejected: tuple[dict[str, object], ...]
    planning_time_s: float
    stop_reason: str

    def to_json(self) -> dict[str, object]:
        """Implement the module's to json operation.

        实现本模块的`to``json`功能。

        English contract / 英文契约:
            Purpose: ``WorkspaceViewDecision.to_json`` implements the to json step.
            Inputs: ``self``.
            Output: Returns ``dict[str, object]``.
            Flow: directly calls ``self.selected.to_json``, ``item.to_json``, ``list``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``WorkspaceViewDecision.to_json`` 实现`to``json`步骤。
            输入：``self``。
            输出：返回 ``dict[str, object]``。
            流程：直接调用 ``self.selected.to_json``、``item.to_json``、``list``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return {
            "selected": None if self.selected is None else self.selected.to_json(),
            "candidates": [item.to_json() for item in self.candidates],
            "rejected": list(self.rejected),
            "planning_time_s": self.planning_time_s,
            "stop_reason": self.stop_reason,
        }


@dataclass(frozen=True)
class _VantageSpec:
    name: str
    frontier: WorkspaceFrontier
    camera_position: np.ndarray
    look_at: np.ndarray
    coarse_score: float


def _cell_neighbors(cell: int, shape: tuple[int, int]) -> tuple[int, ...]:
    """Implement the module's cell neighbors operation.

    实现本模块的`cell``neighbors`功能。

    English contract / 英文契约:
        Purpose: ``_cell_neighbors`` implements the cell neighbors step.
        Inputs: ``cell``, ``shape``.
        Output: Returns ``tuple[int, ...]``.
        Flow: directly calls ``divmod``, ``int``, ``result.append``, ``tuple``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_cell_neighbors`` 实现`cell``neighbors`步骤。
        输入：``cell``、``shape``。
        输出：返回 ``tuple[int, ...]``。
        流程：直接调用 ``divmod``、``int``、``result.append``、``tuple``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    rows, cols = shape
    y, x = divmod(int(cell), cols)
    result = []
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny, nx = y + dy, x + dx
        if 0 <= ny < rows and 0 <= nx < cols:
            result.append(ny * cols + nx)
    return tuple(result)


def _cell_centers(cells: Iterable[int], shape: tuple[int, int], resolution: float) -> np.ndarray:
    """Implement the module's cell centers operation.

    实现本模块的`cell``centers`功能。

    English contract / 英文契约:
        Purpose: ``_cell_centers`` implements the cell centers step.
        Inputs: ``cells``, ``shape``, ``resolution``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.asarray``, ``sorted``, ``set``, ``int``, ``len``, ``np.empty``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_cell_centers`` 实现`cell``centers`步骤。
        输入：``cells``、``shape``、``resolution``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.asarray``、``sorted``、``set``、``int``、``len``、``np.empty``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    ids = np.asarray(sorted(set(int(cell) for cell in cells)), dtype=np.int64)
    if len(ids) == 0:
        return np.empty((0, 2), dtype=np.float64)
    _, cols = shape
    y, x = np.divmod(ids, cols)
    return np.column_stack(
        [
            float(cfg.PLATFORM_X_RANGE[0]) + (x + 0.5) * resolution,
            float(cfg.PLATFORM_Y_RANGE[0]) + (y + 0.5) * resolution,
        ]
    )


def _target_fit_cells(
    free_unknown_cells: Iterable[int],
    shape: tuple[int, int],
    resolution: float,
    target_extent_xy: tuple[float, float],
) -> set[int]:
    """Return unknown center cells whose neighbourhood can contain the target.

    English contract / 英文契约:
        Purpose: Erode unexplained workplane space by the nominal target
            footprint so tiny slivers cannot keep global search alive.
        Inputs: unexplained cell ids, grid shape/resolution, and known minimum
            target footprint in XY.
        Output: Candidate target-center cell ids.
        Side effects: none.

    中文契约：
        用途：按目标的已知最小 XY 尺寸腐蚀未知区域，避免狭小缝隙被误判为
            仍能藏下目标。
        输入：未解释网格、网格形状与分辨率、目标最小 XY 尺寸。
        输出：仍可能作为目标中心的网格编号。
        副作用：无。
    """

    free = {int(cell) for cell in free_unknown_cells}
    rows, cols = shape
    half_x = max(0.0, float(target_extent_xy[0]) * 0.5)
    half_y = max(0.0, float(target_extent_xy[1]) * 0.5)
    radius_x = max(0, int(np.ceil(max(0.0, half_x - 0.5 * resolution) / resolution)))
    radius_y = max(0, int(np.ceil(max(0.0, half_y - 0.5 * resolution) / resolution)))
    candidates: set[int] = set()
    for cell in free:
        row, col = divmod(cell, cols)
        if (
            row - radius_y < 0
            or row + radius_y >= rows
            or col - radius_x < 0
            or col + radius_x >= cols
        ):
            continue
        footprint = {
            (row + dy) * cols + col + dx
            for dy in range(-radius_y, radius_y + 1)
            for dx in range(-radius_x, radius_x + 1)
        }
        if footprint <= free:
            candidates.add(cell)
    return candidates


def _point_in_occupancy_xy(
    point_xy: np.ndarray,
    occupancy,
    margin: float = 0.0,
) -> bool:
    """Test a workplane point against one observation-derived XY OBB.

    English contract / 英文契约:
        Purpose: Exclude observed object footprints from target placement
            without using simulator body poses.
        Inputs: world XY point, an ``ObservedOccupancy``-like record, and margin.
        Output: True when the point lies inside the expanded observed OBB.
        Side effects: none.

    中文契约：
        用途：只用观测 OBB 排除已经被物体占据的目标放置位置，不读取仿真
            物体位姿。
        输入：世界 XY 点、观测占用记录和膨胀余量。
        输出：点是否落在膨胀后的观测 OBB 内。
        副作用：无。
    """

    center = np.asarray(getattr(occupancy, "obb_center_xy"), dtype=np.float64)
    axes = np.asarray(getattr(occupancy, "obb_axes_xy"), dtype=np.float64)
    half = np.asarray(getattr(occupancy, "obb_half_xy"), dtype=np.float64) + float(margin)
    local = (np.asarray(point_xy, dtype=np.float64) - center) @ axes
    return bool(np.all(np.abs(local) <= half + 1e-9))


def _segment_intersects_occupancy_xy(
    start_xy: np.ndarray,
    end_xy: np.ndarray,
    occupancy,
    margin: float = 0.0,
) -> bool:
    """Test whether a camera-to-cell ray crosses an observed blocker OBB.

    English contract / 英文契约:
        Purpose: Attribute one unexplained workplane cell to a blocker shadow
            using only camera kinematics and RGB-D occupancy.
        Inputs: segment endpoints in world XY, occupancy OBB, and margin.
        Output: True when the finite segment intersects the expanded OBB.
        Side effects: none.

    中文契约：
        用途：仅用相机运动学与 RGB-D 障碍 OBB，判断相机到未知网格的射线
            是否穿过某个障碍，从而建立阴影归因。
        输入：世界 XY 线段端点、障碍 OBB 和余量。
        输出：有限线段是否与膨胀后的 OBB 相交。
        副作用：无。
    """

    center = np.asarray(getattr(occupancy, "obb_center_xy"), dtype=np.float64)
    axes = np.asarray(getattr(occupancy, "obb_axes_xy"), dtype=np.float64)
    half = np.asarray(getattr(occupancy, "obb_half_xy"), dtype=np.float64) + float(margin)
    start = (np.asarray(start_xy, dtype=np.float64) - center) @ axes
    end = (np.asarray(end_xy, dtype=np.float64) - center) @ axes
    direction = end - start
    lower = 0.0
    upper = 1.0
    for axis in range(2):
        if abs(float(direction[axis])) < 1e-12:
            if abs(float(start[axis])) > float(half[axis]):
                return False
            continue
        first = (-float(half[axis]) - float(start[axis])) / float(direction[axis])
        second = (float(half[axis]) - float(start[axis])) / float(direction[axis])
        enter, leave = sorted((first, second))
        lower = max(lower, enter)
        upper = min(upper, leave)
        if lower > upper:
            return False
    return upper >= 0.0 and lower <= 1.0


def _segment_shadowed_by_occupancy(
    start_xyz: np.ndarray,
    end_xyz: np.ndarray,
    occupancy,
    margin: float = 0.0,
) -> bool:
    """Test a 3D camera ray against observed blocker XY OBB and Z range.

    English contract / 英文契约:
        Purpose: Avoid falsely attributing a target region to a low blocker
            when the wrist camera ray actually passes above it.
        Inputs: camera/target-centre endpoints, observed occupancy, and margin.
        Output: True when the finite 3D segment intersects the expanded
            observation-derived blocker volume.
        Side effects: none.

    中文契约：
        用途：同时检查障碍 XY OBB 和观测 Z 范围，避免相机射线实际从低障碍
            上方越过时仍被错误归因为障碍阴影。
        输入：相机与目标中心高度端点、观测占用和余量。
        输出：有限三维线段是否穿过膨胀后的观测障碍体积。
        副作用：无。
    """

    center = np.asarray(getattr(occupancy, "obb_center_xy"), dtype=np.float64)
    axes = np.asarray(getattr(occupancy, "obb_axes_xy"), dtype=np.float64)
    half = np.asarray(getattr(occupancy, "obb_half_xy"), dtype=np.float64) + float(margin)
    z_range = np.asarray(getattr(occupancy, "z_range"), dtype=np.float64)
    start_world = np.asarray(start_xyz, dtype=np.float64)
    end_world = np.asarray(end_xyz, dtype=np.float64)
    start_xy = (start_world[:2] - center) @ axes
    end_xy = (end_world[:2] - center) @ axes
    start = np.array([start_xy[0], start_xy[1], start_world[2]], dtype=np.float64)
    end = np.array([end_xy[0], end_xy[1], end_world[2]], dtype=np.float64)
    lower_bounds = np.array(
        [-half[0], -half[1], float(np.min(z_range)) - float(margin)],
        dtype=np.float64,
    )
    upper_bounds = np.array(
        [half[0], half[1], float(np.max(z_range)) + float(margin)],
        dtype=np.float64,
    )
    direction = end - start
    lower = 0.0
    upper = 1.0
    for axis in range(3):
        if abs(float(direction[axis])) < 1e-12:
            if not lower_bounds[axis] <= start[axis] <= upper_bounds[axis]:
                return False
            continue
        first = (lower_bounds[axis] - start[axis]) / direction[axis]
        second = (upper_bounds[axis] - start[axis]) / direction[axis]
        enter, leave = sorted((float(first), float(second)))
        lower = max(lower, enter)
        upper = min(upper, leave)
        if lower > upper:
            return False
    return upper >= 0.0 and lower <= 1.0


def _target_hypothesis_evidence(
    scan: dict[str, object],
    unknown_cells: frozenset[int],
    shape: tuple[int, int],
    resolution: float,
) -> tuple[
    frozenset[int],
    frozenset[int],
    frozenset[int],
    frozenset[int],
    tuple[tuple[str, int], ...],
]:
    """Build target-placement cells and classify their blocker-shadow evidence.

    English contract / 英文契约:
        Purpose: Separate target-sized unknown regions into unexplained,
            blocker-attributed but under-observed, and resolved blocker shadows.
        Inputs: merged observation-only scan and measured unknown workplane grid.
        Output: hypothesis, unattributed, unverified-shadow, resolved-shadow
            cell sets plus blocker attribution counts.
        Side effects: none.

    中文契约：
        用途：把足以容纳目标的未知区域分成“没有障碍解释”“可能在障碍后但
            障碍证据不足”和“已由多视角障碍阴影解释”三类。
        输入：融合后的纯观测扫描和真实未知台面网格。
        输出：全部假设、未归因、待验证阴影、已解决阴影以及障碍解释计数。
        副作用：无。
    """

    occupancies = {
        str(name): occupancy
        for name, occupancy in scan.get("occupancies", {}).items()
        if str(name) != "target_body"
    }
    centers = _cell_centers(unknown_cells, shape, resolution)
    all_unknown = sorted(int(cell) for cell in unknown_cells)
    occupied_cells = {
        cell
        for cell, center in zip(all_unknown, centers, strict=True)
        if any(_point_in_occupancy_xy(center, occupancy) for occupancy in occupancies.values())
    }
    fit_cells = _target_fit_cells(
        set(unknown_cells) - occupied_cells,
        shape,
        resolution,
        tuple(float(value) for value in cfg.TARGET_HYPOTHESIS_MIN_EXTENT_XY),
    )
    views = [
        (
            np.asarray(view["camera_position"], dtype=np.float64),
            frozenset(int(item) for item in view.get("visible_workplane_cells", [])),
        )
        for view in scan.get("views", [])
        if view.get("camera_position") is not None
    ]
    min_views = max(1, int(cfg.TARGET_HYPOTHESIS_MIN_BLOCKER_VIEWS))
    ready_blockers = {
        name
        for name, occupancy in occupancies.items()
        if (
            len(getattr(occupancy, "source_views", ())) >= min_views
            and float(getattr(occupancy, "confidence", 0.0)) >= 0.5
        )
    }
    unattributed: set[int] = set()
    unverified: set[int] = set()
    resolved: set[int] = set()
    blocker_counts: dict[str, int] = {}
    fit_centers = _cell_centers(fit_cells, shape, resolution)
    target_center_z = float(cfg.PLAT_TOP) + 0.5 * float(
        cfg.TARGET_HYPOTHESIS_MIN_HEIGHT
    )
    for cell, center in zip(sorted(fit_cells), fit_centers, strict=True):
        relevant_views = [
            camera_position
            for camera_position, visible_cells in views
            if cell in visible_cells
        ]
        if not relevant_views:
            unattributed.add(cell)
            continue
        per_view_hits: list[set[str]] = []
        endpoint = np.array(
            [center[0], center[1], target_center_z],
            dtype=np.float64,
        )
        for camera_position in relevant_views:
            hits = {
                name
                for name, occupancy in occupancies.items()
                if _segment_shadowed_by_occupancy(
                    camera_position,
                    endpoint,
                    occupancy,
                    float(cfg.TARGET_HYPOTHESIS_SHADOW_MARGIN),
                )
            }
            per_view_hits.append(hits)
        if any(not hits for hits in per_view_hits):
            unattributed.add(cell)
            continue
        names = set().union(*per_view_hits)
        for name in names:
            blocker_counts[name] = blocker_counts.get(name, 0) + 1
        if all(bool(hits & ready_blockers) for hits in per_view_hits):
            resolved.add(cell)
        else:
            unverified.add(cell)
    likely = tuple(sorted(blocker_counts.items(), key=lambda item: (-item[1], item[0])))
    return (
        frozenset(fit_cells),
        frozenset(unattributed),
        frozenset(unverified),
        frozenset(resolved),
        likely,
    )


def build_workspace_frontiers(
    unknown_cells: Iterable[int],
    shape: tuple[int, int],
    resolution: float,
    accounted_cells: Iterable[int] = (),
) -> tuple[WorkspaceFrontier, ...]:
    """Build connected known/unknown boundaries without case-specific labels.

    English contract / 英文契约:
        Purpose: ``build_workspace_frontiers`` implements the build workspace frontiers step.
        Inputs: ``unknown_cells``, ``shape``, ``resolution``, ``accounted_cells``.
        Output: Returns ``tuple[WorkspaceFrontier, ...]``.
        Flow: directly calls ``int``, ``any``, ``_cell_neighbors``, ``min``, ``remaining.remove``, ``stack.pop``; contains 7 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``build_workspace_frontiers`` 实现建立工作区`frontiers`步骤。
        输入：``unknown_cells``、``shape``、``resolution``、``accounted_cells``。
        输出：返回 ``tuple[WorkspaceFrontier, ...]``。
        流程：直接调用 ``int``、``any``、``_cell_neighbors``、``min``、``remaining.remove``、``stack.pop``；包含 7 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    unknown = {int(cell) for cell in unknown_cells}
    accounted = {int(cell) for cell in accounted_cells}
    frontier_cells = {
        cell
        for cell in unknown
        if any(neighbor in accounted for neighbor in _cell_neighbors(cell, shape))
    }
    remaining = frontier_cells or unknown
    components: list[set[int]] = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        component = {seed}
        stack = [seed]
        while stack:
            current = stack.pop()
            for neighbor in _cell_neighbors(current, shape):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.add(neighbor)
                    stack.append(neighbor)
        if len(component) >= int(cfg.GLOBAL_FRONTIER_MIN_CELLS):
            components.append(component)
    components.sort(key=lambda cells: (-len(cells), min(cells)))
    frontiers = []
    for index, cells in enumerate(components):
        boundary = {
            cell
            for cell in cells
            if any(neighbor not in cells for neighbor in _cell_neighbors(cell, shape))
        }
        centers = _cell_centers(cells, shape, resolution)
        center_xy = np.mean(centers, axis=0)
        known_centers = _cell_centers(accounted, shape, resolution)
        if len(known_centers):
            nearest_known = known_centers[
                int(np.argmin(np.linalg.norm(known_centers - center_xy, axis=1)))
            ]
            known_direction = nearest_known - center_xy
            known_direction /= max(float(np.linalg.norm(known_direction)), 1e-9)
        else:
            known_direction = np.array([-1.0, 0.0], dtype=np.float64)
        frontiers.append(
            WorkspaceFrontier(
                frontier_id=f"frontier_{index:02d}",
                cells=frozenset(cells),
                boundary_cells=frozenset(boundary),
                center_xy=center_xy,
                known_side_direction=known_direction,
                area=float(len(cells) * resolution * resolution),
            )
        )
    return tuple(frontiers)


def build_workspace_coverage(
    scan: dict[str, object],
    *,
    scene_epoch: int = 0,
    min_target_points: int = cfg.MIN_TARGET_POINTS,
) -> WorkspaceCoverageState:
    """Build a coverage snapshot from measured RGB-D fields only.

    English contract / 英文契约:
        Purpose: ``build_workspace_coverage`` implements the build workspace coverage step.
        Inputs: ``scan``, ``scene_epoch``, ``min_target_points``.
        Output: Returns ``WorkspaceCoverageState``.
        Flow: directly calls ``clutter_perception.workplane_grid``, ``max``, ``frozenset``, ``int``, ``scan.get``, ``set``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``build_workspace_coverage`` 实现建立工作区`coverage`步骤。
        输入：``scan``、``scene_epoch``、``min_target_points``。
        输出：返回 ``WorkspaceCoverageState``。
        流程：直接调用 ``clutter_perception.workplane_grid``、``max``、``frozenset``、``int``、``scan.get``、``set``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    _, shape = clutter_perception.workplane_grid()
    total = max(1, shape[0] * shape[1])
    observed = frozenset(int(cell) for cell in scan.get("observed_plane_cells", set()))
    footprints = frozenset(
        int(cell) for cell in scan.get("confident_obstacle_footprint_cells", set())
    )
    accounted = observed | footprints
    unknown = frozenset(set(range(total)) - set(accounted))
    source_views = scan.get("coverage_source_views", {})
    successful_views = len(
        {
            str(view)
            for names in source_views.values()
            for view in names
        }
    )
    resolution = float(cfg.WORKPLANE_GRID_RESOLUTION)
    target_detected = len(
        np.asarray(scan.get("target_points", np.empty((0, 3))), dtype=np.float64)
    ) >= int(min_target_points)
    hypotheses: frozenset[int] = frozenset()
    unattributed: frozenset[int] = frozenset()
    unverified: frozenset[int] = frozenset()
    resolved: frozenset[int] = frozenset()
    likely_occluders: tuple[tuple[str, int], ...] = ()
    search_priority = unknown
    search_complete = target_detected
    search_reason = "target_evidence_sufficient" if target_detected else "legacy_coverage"
    if bool(getattr(cfg, "TARGET_HYPOTHESIS_NBV_ENABLED", False)) and not target_detected:
        (
            hypotheses,
            unattributed,
            unverified,
            resolved,
            likely_occluders,
        ) = _target_hypothesis_evidence(scan, unknown, shape, resolution)
        search_priority = frozenset(set(unattributed) | set(unverified))
        search_complete = not search_priority
        if search_complete and resolved:
            search_reason = "remaining_regions_attributed_to_observed_blockers"
        elif search_complete:
            search_reason = "no_target_sized_unknown_region"
        elif unattributed:
            search_reason = "unattributed_target_sized_region_remains"
        else:
            search_reason = "blocker_shadow_needs_more_views"
    frontier_cells = (
        search_priority
        if bool(getattr(cfg, "TARGET_HYPOTHESIS_NBV_ENABLED", False)) and not target_detected
        else unknown
    )
    return WorkspaceCoverageState(
        scene_epoch=int(scene_epoch),
        resolution=resolution,
        shape=shape,
        observed_plane_cells=observed,
        obstacle_footprint_cells=footprints,
        accounted_cells=frozenset(accounted),
        unknown_cells=unknown,
        plane_coverage_ratio=float(len(observed) / total),
        accounted_coverage_ratio=float(len(accounted) / total),
        frontiers=build_workspace_frontiers(
            frontier_cells,
            shape,
            resolution,
            accounted,
        ),
        successful_distinct_views=successful_views,
        target_detected=target_detected,
        target_hypothesis_cells=hypotheses,
        unattributed_target_hypothesis_cells=unattributed,
        unverified_shadow_hypothesis_cells=unverified,
        resolved_shadow_hypothesis_cells=resolved,
        search_priority_cells=frozenset(search_priority),
        likely_occluders=likely_occluders,
        target_search_complete=search_complete,
        target_search_reason=search_reason,
    )


def global_exploration_required(
    scan: dict[str, object],
    min_target_points: int,
    state: WorkspaceCoverageState | None = None,
) -> bool:
    """Skip global exploration when bootstrap already provides target evidence.

    English contract / 英文契约:
        Purpose: ``global_exploration_required`` implements the global exploration required step.
        Inputs: ``scan``, ``min_target_points``, optional measured ``state``.
        Output: Returns ``bool``.
        Flow: directly calls ``np.asarray``, ``scan.get``, ``np.empty``, ``len``, ``int``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``global_exploration_required`` 实现`global``exploration``required`步骤。
        输入：``scan``、``min_target_points``、可选实测 ``state``。
        输出：返回 ``bool``。
        流程：直接调用 ``np.asarray``、``scan.get``、``np.empty``、``len``、``int``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    points = np.asarray(scan.get("target_points", np.empty((0, 3))), dtype=np.float64)
    if len(points) >= int(min_target_points):
        return False
    if bool(getattr(cfg, "TARGET_HYPOTHESIS_NBV_ENABLED", False)) and state is not None:
        return not state.target_search_complete
    return True


def _vantage_specs(state: WorkspaceCoverageState) -> list[_VantageSpec]:
    """Generate camera positions from current frontier geometry, not named views.

    English contract / 英文契约:
        Purpose: ``_vantage_specs`` implements the vantage specs step.
        Inputs: ``state``.
        Output: Returns ``list[_VantageSpec]``.
        Flow: directly calls ``np.array``, ``np.mean``, ``max``, ``int``, ``float``, ``np.linalg.norm``; contains 4 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_vantage_specs`` 实现`vantage``specs`步骤。
        输入：``state``。
        输出：返回 ``list[_VantageSpec]``。
        流程：直接调用 ``np.array``、``np.mean``、``max``、``int``、``float``、``np.linalg.norm``；包含 4 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    work_center = np.array(
        [
            np.mean(cfg.PLATFORM_X_RANGE),
            np.mean(cfg.PLATFORM_Y_RANGE),
        ],
        dtype=np.float64,
    )
    specs: list[_VantageSpec] = []
    frontier_limit = max(1, int(cfg.GLOBAL_CANDIDATE_MAX_FRONTIERS))
    for frontier in state.frontiers[:frontier_limit]:
        radial = frontier.center_xy - work_center
        if float(np.linalg.norm(radial)) < 1e-6:
            radial = np.array([1.0, 0.0], dtype=np.float64)
        radial /= max(float(np.linalg.norm(radial)), 1e-9)
        tangent = np.array([-radial[1], radial[0]], dtype=np.float64)
        # First look from already observed free workplane toward the frontier.
        # The remaining side variants are still derived from this frontier.
        camera_directions = (
            frontier.known_side_direction,
            0.75 * frontier.known_side_direction + 0.25 * tangent,
            0.75 * frontier.known_side_direction - 0.25 * tangent,
            -radial,
        )
        look_at = np.array(
            [frontier.center_xy[0], frontier.center_xy[1], float(cfg.PLAT_TOP)],
            dtype=np.float64,
        )
        for direction_index, camera_direction in enumerate(camera_directions):
            camera_direction = camera_direction / max(
                float(np.linalg.norm(camera_direction)),
                1e-9,
            )
            distance = 0.075 if direction_index < 2 else 0.095
            xy = frontier.center_xy + camera_direction * distance
            xy[0] = np.clip(xy[0], cfg.PLATFORM_X_RANGE[0] - 0.03, cfg.PLATFORM_X_RANGE[1] + 0.03)
            xy[1] = np.clip(xy[1], cfg.PLATFORM_Y_RANGE[0] - 0.03, cfg.PLATFORM_Y_RANGE[1] + 0.03)
            for height_index, height in enumerate((0.225, 0.270)):
                camera_position = np.array([xy[0], xy[1], height], dtype=np.float64)
                coarse = float(len(frontier.cells)) + 0.2 * float(len(frontier.boundary_cells))
                specs.append(
                    _VantageSpec(
                        name=(
                            f"nbv_workspace_{frontier.frontier_id}"
                            f"_d{direction_index}_h{height_index}"
                        ),
                        frontier=frontier,
                        camera_position=camera_position,
                        look_at=look_at,
                        coarse_score=coarse - 0.05 * direction_index - 0.02 * height_index,
                    )
                )
    specs.sort(key=lambda item: (-item.coarse_score, item.name))
    return specs[: max(1, int(cfg.GLOBAL_CANDIDATE_MAX_IK))]


def _frontier_joint_candidates(
    model,
    state: WorkspaceCoverageState,
) -> list[tuple[str, WorkspaceFrontier, np.ndarray]]:
    """Generate reachable joint seeds whose pan is derived from each frontier.

    These are not an ordered scan script. The current frontier bearing sets pan,
    and the observed gain/safety checks decide whether any pose is executable.
    这些不是固定扫描序列：pan 由当前 frontier 方位计算，最终仍由实时覆盖
    收益和安全门控决定。

    English contract / 英文契约:
        Purpose: ``_frontier_joint_candidates`` implements the frontier joint candidates step.
        Inputs: ``model``, ``state``.
        Output: Returns ``list[tuple[str, WorkspaceFrontier, np.ndarray]]``.
        Flow: directly calls ``np.array``, ``max``, ``int``, ``float``, ``np.clip``, ``np.arctan2``; contains 3 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_frontier_joint_candidates`` 实现`frontier``joint``candidates`步骤。
        输入：``model``、``state``。
        输出：返回 ``list[tuple[str, WorkspaceFrontier, np.ndarray]]``。
        流程：直接调用 ``np.array``、``max``、``int``、``float``、``np.clip``、``np.arctan2``；包含 3 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    per_frontier: list[list[tuple[str, WorkspaceFrontier, np.ndarray]]] = []
    base_xy = np.array([cfg.PLATFORM_X_RANGE[0] - 0.10, 0.0], dtype=np.float64)
    postures = (
        (-0.12, -0.42, 0.02, 0.00),
        (-0.18, -0.05, -0.22, 0.00),
        (-0.25, -0.25, -0.15, 0.25),
        (-0.25, -0.25, -0.15, -0.25),
    )
    for frontier in state.frontiers[: max(1, int(cfg.GLOBAL_CANDIDATE_MAX_FRONTIERS))]:
        frontier_candidates: list[tuple[str, WorkspaceFrontier, np.ndarray]] = []
        delta = frontier.center_xy - base_xy
        center_pan = float(np.clip(-np.arctan2(delta[1], delta[0]), -1.0, 1.0))
        pan_values = (
            0.0,
            center_pan,
            float(np.clip(center_pan + np.sign(-center_pan or 1.0) * 0.22, -1.0, 1.0)),
        )
        for pan_index, pan_value in enumerate(pan_values):
            for posture_index, (shoulder, elbow, wrist, roll) in enumerate(postures):
                qpose = np.asarray(robot_observation.HOME, dtype=np.float64).copy()
                qpose[:5] += np.array(
                    [pan_value, shoulder, elbow, wrist, roll],
                    dtype=np.float64,
                )
                qpose = np.clip(qpose, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
                frontier_candidates.append(
                    (
                        (
                            f"nbv_workspace_{frontier.frontier_id}"
                            f"_bearing{pan_index}_posture{posture_index}"
                        ),
                        frontier,
                        qpose,
                    )
                )
        per_frontier.append(frontier_candidates)

    # Interleave frontier families before applying the global limit. Previously
    # all 12 slots could be consumed by the first frontier, so a single blocked
    # or poorly framed region prevented the planner from trying other unknown
    # regions. Candidate safety and scoring remain unchanged.
    # 在套用全局候选上限前按 frontier 轮询。旧实现可能让第一个未知区域
    # 占满 12 个槽位，导致它不可达时完全不检查其他未知区域；这里只改善
    # 候选覆盖，IK、未知空间路径和碰撞硬门控均保持不变。
    result: list[tuple[str, WorkspaceFrontier, np.ndarray]] = []
    candidate_limit = max(1, int(cfg.GLOBAL_CANDIDATE_MAX_IK))
    max_family_size = max((len(items) for items in per_frontier), default=0)
    for family_index in range(max_family_size):
        for frontier_candidates in per_frontier:
            if family_index < len(frontier_candidates):
                result.append(frontier_candidates[family_index])
                if len(result) >= candidate_limit:
                    return result
    return result


def _candidate_visible_cells(
    model,
    camera_id: int,
    camera_position: np.ndarray,
    camera_matrix: np.ndarray,
    state: WorkspaceCoverageState,
) -> set[int]:
    """Implement the module's candidate visible cells operation.

    实现本模块的候选`visible``cells`功能。

    English contract / 英文契约:
        Purpose: ``_candidate_visible_cells`` implements the candidate visible cells step.
        Inputs: ``model``, ``camera_id``, ``camera_position``, ``camera_matrix``, ``state``.
        Output: Returns ``set[int]``.
        Flow: directly calls ``clutter_perception.workplane_grid``, ``np.column_stack``, ``np.full``, ``len``, ``float``, ``np.deg2rad``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_candidate_visible_cells`` 实现候选`visible``cells`步骤。
        输入：``model``、``camera_id``、``camera_position``、``camera_matrix``、``state``。
        输出：返回 ``set[int]``。
        流程：直接调用 ``clutter_perception.workplane_grid``、``np.column_stack``、``np.full``、``len``、``float``、``np.deg2rad``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    centers, _ = clutter_perception.workplane_grid()
    points = np.column_stack(
        [centers, np.full(len(centers), float(cfg.PLAT_TOP), dtype=np.float64)]
    )
    local = (points - camera_position) @ camera_matrix
    depth = -local[:, 2]
    fovy = np.deg2rad(float(cfg.ENVIRONMENT_SCAN_FOVY))
    focal = 0.5 * cfg.RGBD_HEIGHT / np.tan(fovy / 2.0)
    x_px = local[:, 0] / np.maximum(depth, 1e-9) * focal + cfg.RGBD_WIDTH / 2.0
    y_px = -local[:, 1] / np.maximum(depth, 1e-9) * focal + cfg.RGBD_HEIGHT / 2.0
    mask = (
        (depth > 0.0)
        & (depth < 1.0)
        & (x_px >= 0.0)
        & (x_px < cfg.RGBD_WIDTH)
        & (y_px >= 0.0)
        & (y_px < cfg.RGBD_HEIGHT)
    )
    relevant = state.search_priority_cells or state.unknown_cells
    return {int(index) for index in np.flatnonzero(mask)} & set(relevant)


def _voxel_keys(scan: dict[str, object]) -> tuple[float, set[tuple[int, int, int]]]:
    """Implement the module's voxel keys operation.

    实现本模块的体素`keys`功能。

    English contract / 英文契约:
        Purpose: ``_voxel_keys`` implements the voxel keys step.
        Inputs: ``scan``.
        Output: Returns ``tuple[float, set[tuple[int, int, int]]]``.
        Flow: directly calls ``float``, ``set``, ``scan.get('occupancies', {}).items``, ``scan.get``, ``str``, ``np.asarray``; contains 3 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_voxel_keys`` 实现体素`keys`步骤。
        输入：``scan``。
        输出：返回 ``tuple[float, set[tuple[int, int, int]]]``。
        流程：直接调用 ``float``、``set``、``scan.get('occupancies', {}).items``、``scan.get``、``str``、``np.asarray``；包含 3 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    voxel_size = float(cfg.ACTIVE_VIEW_OCCLUSION_VOXEL_SIZE)
    keys: set[tuple[int, int, int]] = set()
    for name, occupancy in scan.get("occupancies", {}).items():
        if str(name) == "target_body":
            continue
        points = np.asarray(getattr(occupancy, "voxel_points", np.empty((0, 3))), dtype=np.float64)
        if len(points):
            indices = np.floor(points / voxel_size).astype(np.int64)
            keys.update((int(item[0]), int(item[1]), int(item[2])) for item in indices)
    return voxel_size, keys


def _ray_blocked(
    origin: np.ndarray,
    endpoint: np.ndarray,
    voxel_size: float,
    occupied: set[tuple[int, int, int]],
) -> bool:
    """Implement the module's ray blocked operation.

    实现本模块的`ray``blocked`功能。

    English contract / 英文契约:
        Purpose: ``_ray_blocked`` implements the ray blocked step.
        Inputs: ``origin``, ``endpoint``, ``voxel_size``, ``occupied``.
        Output: Returns ``bool``.
        Flow: directly calls ``np.asarray``, ``float``, ``np.linalg.norm``, ``max``, ``int``, ``np.ceil``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_ray_blocked`` 实现`ray``blocked`步骤。
        输入：``origin``、``endpoint``、``voxel_size``、``occupied``。
        输出：返回 ``bool``。
        流程：直接调用 ``np.asarray``、``float``、``np.linalg.norm``、``max``、``int``、``np.ceil``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    vector = np.asarray(endpoint, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    distance = float(np.linalg.norm(vector))
    if distance <= 1e-8 or not occupied:
        return False
    usable = max(0.0, distance - float(cfg.ACTIVE_VIEW_OCCLUSION_ENDPOINT_CLEARANCE))
    count = max(2, int(np.ceil(usable / max(voxel_size * 0.5, 1e-4))) + 1)
    fractions = np.linspace(0.0, usable / distance, count)
    points = np.asarray(origin, dtype=np.float64)[None, :] + fractions[:, None] * vector[None, :]
    return any(
        (int(key[0]), int(key[1]), int(key[2])) in occupied
        for key in np.floor(points / voxel_size).astype(np.int64)
    )


def _visible_after_los(
    camera_position: np.ndarray,
    cells: set[int],
    state: WorkspaceCoverageState,
    voxel_size: float,
    occupied: set[tuple[int, int, int]],
) -> set[int]:
    """Implement the module's visible after los operation.

    实现本模块的`visible``after``los`功能。

    English contract / 英文契约:
        Purpose: ``_visible_after_los`` implements the visible after los step.
        Inputs: ``camera_position``, ``cells``, ``state``, ``voxel_size``, ``occupied``.
        Output: Returns ``set[int]``.
        Flow: directly calls ``_cell_centers``, ``set``, ``zip``, ``sorted``, ``np.array``, ``float``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_visible_after_los`` 实现`visible``after``los`步骤。
        输入：``camera_position``、``cells``、``state``、``voxel_size``、``occupied``。
        输出：返回 ``set[int]``。
        流程：直接调用 ``_cell_centers``、``set``、``zip``、``sorted``、``np.array``、``float``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    centers = _cell_centers(cells, state.shape, state.resolution)
    result: set[int] = set()
    for cell, xy in zip(sorted(cells), centers, strict=True):
        endpoint = np.array([xy[0], xy[1], float(cfg.PLAT_TOP)], dtype=np.float64)
        if not _ray_blocked(camera_position, endpoint, voxel_size, occupied):
            result.add(int(cell))
    return result


def plan_next_workspace_view(
    mujoco,
    model,
    data,
    scan: dict[str, object],
    state: WorkspaceCoverageState,
    visited_qposes: list[np.ndarray],
    visited_names: set[str],
) -> WorkspaceViewDecision:
    """Generate, guard, and rank one online workspace NBV action.

    English contract / 英文契约:
        Purpose: ``plan_next_workspace_view`` implements the plan next workspace view step.
        Inputs: ``mujoco``, ``model``, ``data``, ``scan``, ``state``, ``visited_qposes``, ``visited_names``.
        Output: Returns ``WorkspaceViewDecision``.
        Flow: directly calls ``time.monotonic``, ``WorkspaceViewDecision``, ``mujoco.mj_name2id``, ``_voxel_keys``, ``max``, ``np.asarray``; contains 20 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``plan_next_workspace_view`` 实现规划`next`工作区视角步骤。
        输入：``mujoco``、``model``、``data``、``scan``、``state``、``visited_qposes``、``visited_names``。
        输出：返回 ``WorkspaceViewDecision``。
        流程：直接调用 ``time.monotonic``、``WorkspaceViewDecision``、``mujoco.mj_name2id``、``_voxel_keys``、``max``、``np.asarray``；包含 20 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    started = time.monotonic()
    rejected: list[dict[str, object]] = []
    ranked: list[WorkspaceViewCandidate] = []
    if not state.frontiers:
        return WorkspaceViewDecision(
            None,
            (),
            (),
            0.0,
            (
                state.target_search_reason
                if state.target_search_complete
                else "no_target_hypothesis_frontier"
            ),
        )
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
    if camera_id < 0:
        return WorkspaceViewDecision(None, (), (), 0.0, "wrist_camera_missing")
    voxel_size, occupied = _voxel_keys(scan)
    total_cells = max(
        1,
        len(state.search_priority_cells)
        if state.search_priority_cells
        else state.shape[0] * state.shape[1],
    )
    seeds = (
        np.asarray(data.qpos[:6], dtype=np.float64),
        np.asarray(robot_observation.HOME, dtype=np.float64),
    )
    for spec in _vantage_specs(state):
        if time.monotonic() - started > float(cfg.GLOBAL_VIEW_PLANNING_TIME_BUDGET):
            rejected.append({"name": spec.name, "reason": "planning_time_budget"})
            break
        if spec.name in visited_names:
            rejected.append({"name": spec.name, "reason": "visited_name"})
            continue
        solutions = [
            active_view_planning.camera_pose_ik(
                mujoco,
                model,
                data,
                camera_id,
                spec.camera_position,
                spec.look_at,
                seed,
                iters=180,
            )
            for seed in seeds
        ]
        qpose, position_error, angular_error = min(
            solutions,
            key=lambda item: float(item[1]) + 0.08 * float(item[2]),
        )
        if (
            position_error > float(cfg.GLOBAL_VIEW_IK_POSITION_ERROR)
            or angular_error > float(cfg.GLOBAL_VIEW_IK_ANGULAR_ERROR)
        ):
            rejected.append({"name": spec.name, "reason": "ik_error"})
            continue
        if any(
            float(np.linalg.norm(qpose[:5] - old[:5]))
            < float(cfg.GLOBAL_VIEW_REPEAT_JOINT_DISTANCE)
            for old in visited_qposes
        ):
            rejected.append({"name": spec.name, "reason": "repeat_qpose"})
            continue
        occupancy_check = observed_path_safety.check_observed_joint_path(
            mujoco,
            model,
            data,
            qpose,
            scan.get("occupancies", {}).values(),
        )
        if not occupancy_check.safe:
            rejected.append(
                {"name": spec.name, "reason": occupancy_check.reason, **occupancy_check.to_log()}
            )
            continue
        unknown_check = observed_path_safety.check_known_free_joint_path(
            mujoco,
            model,
            data,
            qpose,
            state.observed_plane_cells,
        )
        if not unknown_check.safe:
            rejected.append(
                {"name": spec.name, "reason": unknown_check.reason, **unknown_check.to_log()}
            )
            continue
        scratch = mujoco.MjData(model)
        active_view_planning.set_robot_only_state(mujoco, model, scratch, qpose)
        camera_position = scratch.cam_xpos[camera_id].copy()
        camera_matrix = scratch.cam_xmat[camera_id].reshape(3, 3).copy()
        frustum_cells = _candidate_visible_cells(
            model,
            camera_id,
            camera_position,
            camera_matrix,
            state,
        )
        visible_cells = _visible_after_los(
            camera_position,
            frustum_cells,
            state,
            voxel_size,
            occupied,
        )
        if not visible_cells:
            rejected.append({"name": spec.name, "reason": "no_visible_unknown_cells"})
            continue
        expected_gain = float(len(visible_cells) / total_cells)
        if expected_gain < float(cfg.GLOBAL_VIEW_MIN_EXPECTED_GAIN):
            rejected.append({"name": spec.name, "reason": "expected_gain_below_threshold"})
            continue
        frontier_visible = len(visible_cells & set(spec.frontier.cells))
        frontier_ratio = frontier_visible / max(1, len(spec.frontier.cells))
        motion_cost = float(
            np.linalg.norm(qpose[:5] - np.asarray(data.qpos[:5], dtype=np.float64))
            / max(np.sqrt(5.0) * np.pi, 1e-6)
        )
        diversity = min(
            [
                float(np.linalg.norm(qpose[:5] - old[:5])) / max(np.sqrt(5.0) * np.pi, 1e-6)
                for old in visited_qposes
            ]
            or [1.0]
        )
        score = (
            expected_gain
            + 0.25 * frontier_ratio
            + 0.10 * diversity
            - 0.15 * motion_cost
        )
        ranked.append(
            WorkspaceViewCandidate(
                name=spec.name,
                qpos=qpose,
                frontier_id=spec.frontier.frontier_id,
                camera_position=camera_position,
                look_at=spec.look_at,
                score=float(score),
                expected_gain=expected_gain,
                predicted_new_cells=frozenset(visible_cells),
                predicted_frontier_cells=frontier_visible,
                motion_cost=motion_cost,
                position_error=float(position_error),
                angular_error=float(angular_error),
            )
        )
    # A 5-DOF wrist camera cannot always realize an arbitrary Cartesian camera
    # pose while looking down at the platform. If that deep IK family yields no
    # safe action, evaluate a frontier-bearing joint family. It remains online:
    # frontier geometry chooses pan and real predicted coverage chooses the pose.
    if not ranked:
        for name, frontier, qpose in _frontier_joint_candidates(model, state):
            if time.monotonic() - started > float(cfg.GLOBAL_VIEW_PLANNING_TIME_BUDGET):
                rejected.append({"name": name, "reason": "planning_time_budget"})
                break
            if name in visited_names:
                continue
            if any(
                float(np.linalg.norm(qpose[:5] - old[:5]))
                < float(cfg.GLOBAL_VIEW_REPEAT_JOINT_DISTANCE)
                for old in visited_qposes
            ):
                rejected.append({"name": name, "reason": "repeat_qpose"})
                continue
            occupancy_check = observed_path_safety.check_observed_joint_path(
                mujoco,
                model,
                data,
                qpose,
                scan.get("occupancies", {}).values(),
            )
            if not occupancy_check.safe:
                rejected.append({"name": name, **occupancy_check.to_log()})
                continue
            unknown_check = observed_path_safety.check_known_free_joint_path(
                mujoco,
                model,
                data,
                qpose,
                state.observed_plane_cells,
            )
            if not unknown_check.safe:
                rejected.append({"name": name, **unknown_check.to_log()})
                continue
            scratch = mujoco.MjData(model)
            active_view_planning.set_robot_only_state(mujoco, model, scratch, qpose)
            camera_position = scratch.cam_xpos[camera_id].copy()
            camera_matrix = scratch.cam_xmat[camera_id].reshape(3, 3).copy()
            visible_cells = _visible_after_los(
                camera_position,
                _candidate_visible_cells(
                    model,
                    camera_id,
                    camera_position,
                    camera_matrix,
                    state,
                ),
                state,
                voxel_size,
                occupied,
            )
            frontier_visible = len(visible_cells & set(frontier.cells))
            if frontier_visible == 0:
                rejected.append({"name": name, "reason": "frontier_not_visible"})
                continue
            expected_gain = float(len(visible_cells) / total_cells)
            if expected_gain < float(cfg.GLOBAL_VIEW_MIN_EXPECTED_GAIN):
                rejected.append({"name": name, "reason": "expected_gain_below_threshold"})
                continue
            frontier_ratio = frontier_visible / max(1, len(frontier.cells))
            motion_cost = float(
                np.linalg.norm(qpose[:5] - np.asarray(data.qpos[:5], dtype=np.float64))
                / max(np.sqrt(5.0) * np.pi, 1e-6)
            )
            score = expected_gain + 0.25 * frontier_ratio - 0.15 * motion_cost
            ranked.append(
                WorkspaceViewCandidate(
                    name=name,
                    qpos=qpose,
                    frontier_id=frontier.frontier_id,
                    camera_position=camera_position,
                    look_at=np.array(
                        [frontier.center_xy[0], frontier.center_xy[1], float(cfg.PLAT_TOP)],
                        dtype=np.float64,
                    ),
                    score=float(score),
                    expected_gain=expected_gain,
                    predicted_new_cells=frozenset(visible_cells),
                    predicted_frontier_cells=frontier_visible,
                    motion_cost=motion_cost,
                    position_error=0.0,
                    angular_error=0.0,
                )
            )
    ranked.sort(key=lambda item: (-item.score, item.name))
    selected = ranked[0] if ranked else None
    elapsed = time.monotonic() - started
    return WorkspaceViewDecision(
        selected=selected,
        candidates=tuple(ranked),
        rejected=tuple(rejected),
        planning_time_s=float(elapsed),
        stop_reason="selected" if selected is not None else "no_safe_dynamic_candidate",
    )
