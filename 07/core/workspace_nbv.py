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

from dataclasses import dataclass, field, replace
import time
from typing import Callable, Iterable, Sequence

import numpy as np

import active_view_planning
import clutter_perception
import constrained_joint_planner
import config as cfg
import observed_path_safety
import robot_observation
import safe_workspace_exploration


@dataclass(frozen=True)
class WorkspaceFrontier:
    """One connected unexplored region on the measured workplane grid."""

    frontier_id: str
    cells: frozenset[int]
    boundary_cells: frozenset[int]
    center_xy: np.ndarray
    known_side_direction: np.ndarray
    area: float
    rgbd_edge_support_cells: int = 0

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
            "rgbd_edge_support_cells": int(self.rgbd_edge_support_cells),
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
    free_space_coverage_ratio: float
    frontiers: tuple[WorkspaceFrontier, ...]
    successful_distinct_views: int
    open_workplane_boundary_cells: frozenset[int] = frozenset()
    target_detected: bool = False
    target_hypothesis_cells: frozenset[int] = frozenset()
    target_hypothesis_regions: int = 0
    unattributed_target_hypothesis_cells: frozenset[int] = frozenset()
    unattributed_target_regions: int = 0
    unverified_shadow_hypothesis_cells: frozenset[int] = frozenset()
    resolved_shadow_hypothesis_cells: frozenset[int] = frozenset()
    search_priority_cells: frozenset[int] = frozenset()
    unresolved_target_regions: int = 0
    likely_occluders: tuple[tuple[str, int], ...] = ()
    target_search_complete: bool = False
    target_search_reason: str = "legacy_coverage"
    platform_domain_cells: frozenset[int] = frozenset()
    outside_platform_cells: frozenset[int] = frozenset()
    platform_boundary_complete: bool = False
    observed_platform_bounds_xy: tuple[
        tuple[float, float], tuple[float, float]
    ] | None = None
    platform_boundary_inferred: bool = False
    platform_boundary_inference_confidence: float = 0.0
    inferred_platform_bounds_xy: tuple[
        tuple[float, float], tuple[float, float]
    ] | None = None
    observed_platform_edge_sides: tuple[str, ...] = ()
    observed_platform_edge_lines: tuple[dict[str, object], ...] = ()
    inferred_platform_polygon_xy: tuple[tuple[float, float], ...] | None = None
    platform_plane_z: float | None = None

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
            "free_space_coverage_ratio": self.free_space_coverage_ratio,
            "successful_distinct_views": self.successful_distinct_views,
            "open_workplane_boundary_cells": len(
                self.open_workplane_boundary_cells
            ),
            "target_detected": self.target_detected,
            "target_hypothesis_cells": len(self.target_hypothesis_cells),
            "target_hypothesis_regions": int(self.target_hypothesis_regions),
            "unattributed_target_hypothesis_cells": len(
                self.unattributed_target_hypothesis_cells
            ),
            "unattributed_target_regions": int(self.unattributed_target_regions),
            "unverified_shadow_hypothesis_cells": len(
                self.unverified_shadow_hypothesis_cells
            ),
            "resolved_shadow_hypothesis_cells": len(
                self.resolved_shadow_hypothesis_cells
            ),
            "search_priority_cells": len(self.search_priority_cells),
            "unresolved_target_regions": int(self.unresolved_target_regions),
            "likely_occluders": [
                {"name": name, "hypothesis_cells": count}
                for name, count in self.likely_occluders
            ],
            "target_search_complete": self.target_search_complete,
            "target_search_reason": self.target_search_reason,
            "platform_domain_cells": len(self.platform_domain_cells),
            "outside_platform_cells": len(self.outside_platform_cells),
            "platform_boundary_complete": self.platform_boundary_complete,
            "platform_boundary_inferred": self.platform_boundary_inferred,
            "platform_boundary_inference_confidence": (
                self.platform_boundary_inference_confidence
            ),
            "observed_platform_bounds_xy": self.observed_platform_bounds_xy,
            "inferred_platform_bounds_xy": self.inferred_platform_bounds_xy,
            "observed_platform_edge_sides": list(
                self.observed_platform_edge_sides
            ),
            "observed_platform_edge_count": len(
                self.observed_platform_edge_lines
            ),
            "observed_platform_edge_lines": list(
                self.observed_platform_edge_lines
            ),
            "inferred_platform_polygon_xy": (
                None
                if self.inferred_platform_polygon_xy is None
                else [list(vertex) for vertex in self.inferred_platform_polygon_xy]
            ),
            "platform_plane_z": self.platform_plane_z,
            "frontiers": [item.to_json() for item in self.frontiers],
        }


@dataclass(frozen=True)
class WorkspaceCoverageMemory:
    """Persist observation coverage without retaining stale object geometry.

    English contract:
        ``observed_plane_cells`` are platform cells confirmed free by RGB-D.
        ``accounted_cells`` additionally include regions whose contents were
        explained by an observed obstacle.  A physical action removes only its
        local swept cells; current obstacle clouds and OBBs are never stored.

    中文契约：
        ``observed_plane_cells`` 保存 RGB-D 确认过的自由台面网格；
        ``accounted_cells`` 还包括曾由障碍占用解释的网格。物理动作只让
        局部扫掠区域失效；本结构绝不保存障碍点云或 OBB。
    """

    scene_epoch: int = 0
    observed_plane_cells: frozenset[int] = frozenset()
    accounted_cells: frozenset[int] = frozenset()
    open_boundary_cells: frozenset[int] = frozenset()
    source_view_names: frozenset[str] = frozenset()
    last_invalidated_cells: frozenset[int] = frozenset()
    platform_domain_cells: frozenset[int] = frozenset()
    outside_platform_cells: frozenset[int] = frozenset()
    platform_boundary_complete: bool = False
    observed_platform_bounds_xy: tuple[
        tuple[float, float], tuple[float, float]
    ] | None = None
    platform_boundary_inferred: bool = False
    platform_boundary_inference_confidence: float = 0.0
    inferred_platform_bounds_xy: tuple[
        tuple[float, float], tuple[float, float]
    ] | None = None
    observed_platform_edge_sides: tuple[str, ...] = ()
    observed_platform_edge_lines: tuple[dict[str, object], ...] = ()
    inferred_platform_polygon_xy: tuple[tuple[float, float], ...] | None = None
    platform_plane_z: float | None = None

    @staticmethod
    def _merge_platform_bounds(
        previous: tuple[tuple[float, float], tuple[float, float]] | None,
        current: object,
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """Accumulate static platform bounds without retaining object geometry.

        A scene-changing action can invalidate local free-space cells, but it
        cannot make an already observed part of the rigid platform disappear.
        Bounds therefore grow monotonically from RGB-D evidence until a new
        episode creates a fresh memory object.

        物理清障可以让局部自由空间证据失效，但不会让已观测到的刚性
        平台区域消失。因此平台边界只融合 RGB-D 历史并集，新回合
        依靠新的记忆对象重置。
        """

        if current is None:
            return previous
        bounds = np.asarray(current, dtype=float).reshape(2, 2)
        measured = (
            (float(bounds[0, 0]), float(bounds[0, 1])),
            (float(bounds[1, 0]), float(bounds[1, 1])),
        )
        if previous is None:
            return measured
        return (
            (
                min(float(previous[0][0]), measured[0][0]),
                max(float(previous[0][1]), measured[0][1]),
            ),
            (
                min(float(previous[1][0]), measured[1][0]),
                max(float(previous[1][1]), measured[1][1]),
            ),
        )

    def observe(
        self,
        scan: dict[str, object],
        *,
        scene_epoch: int,
    ) -> "WorkspaceCoverageMemory":
        """Merge newly measured coverage while ignoring object geometry.

        输入为当前融合扫描和场景版本。输出新的不可变覆盖记忆；无副作用。
        """

        observed = {
            int(cell) for cell in scan.get("observed_plane_cells", set())
        }
        current_accounted = {
            int(cell)
            for cell in scan.get(
                "accounted_workspace_cells",
                observed
                | {
                    int(cell)
                    for cell in scan.get(
                        "confident_obstacle_footprint_cells", set()
                    )
                },
            )
        }
        boundaries = {
            int(cell)
            for cell in scan.get("open_workplane_boundary_cells", set())
        }
        domain = {
            int(cell) for cell in scan.get("platform_domain_cells", set())
        }
        outside = {
            int(cell) for cell in scan.get("outside_platform_cells", set())
        }
        source_names = {
            str(name)
            for names in dict(scan.get("coverage_source_views", {}) or {}).values()
            for name in names
            if str(name)
        }
        source_names.update(
            str(name)
            for name in scan.get("persistent_coverage_view_names", ())
            if str(name)
        )
        return WorkspaceCoverageMemory(
            scene_epoch=int(scene_epoch),
            observed_plane_cells=frozenset(
                set(self.observed_plane_cells) | observed
            ),
            accounted_cells=frozenset(
                set(self.accounted_cells) | current_accounted
            ),
            # The fused platform map already carries all ordered camera views;
            # its pending frontier set is authoritative and may legitimately
            # shrink when a later view resolves an old image-edge continuation.
            # 融合平台地图已包含全部有序视角；后续视角确认边界后，
            # 旧的画面边缘 frontier 应允许消失。
            open_boundary_cells=frozenset(
                boundaries
                if scan.get("platform_domain_cells") is not None
                else set(self.open_boundary_cells) | boundaries
            ),
            source_view_names=frozenset(
                set(self.source_view_names) | source_names
            ),
            platform_domain_cells=frozenset(
                set(self.platform_domain_cells) | domain
            ),
            outside_platform_cells=frozenset(
                set(self.outside_platform_cells) | outside
            ),
            platform_boundary_complete=bool(
                self.platform_boundary_complete
                or scan.get(
                    "platform_boundary_complete",
                    "platform_domain_cells" not in scan,
                )
            ),
            observed_platform_bounds_xy=self._merge_platform_bounds(
                self.observed_platform_bounds_xy,
                scan.get("observed_platform_bounds_xy"),
            ),
            platform_boundary_inferred=bool(
                self.platform_boundary_inferred
                or scan.get("platform_boundary_inferred", False)
            ),
            platform_boundary_inference_confidence=max(
                float(self.platform_boundary_inference_confidence),
                float(scan.get("platform_boundary_inference_confidence", 0.0)),
            ),
            inferred_platform_bounds_xy=self._merge_platform_bounds(
                self.inferred_platform_bounds_xy,
                scan.get("inferred_platform_bounds_xy"),
            ),
            observed_platform_edge_sides=tuple(sorted(
                set(self.observed_platform_edge_sides)
                | {
                    str(side)
                    for side in scan.get("observed_platform_edge_sides", ())
                    if str(side)
                }
            )),
            # The current scan is already a fusion of all ordered platform
            # views. Keep its line model as one coherent polygon hypothesis;
            # combining individual line dictionaries here could duplicate or
            # mix superseded fits. / 当前扫描已融合全部有序视角，因此直接
            # 保存其整套边线模型，避免把新旧拟合结果混成重复边。
            observed_platform_edge_lines=tuple(
                dict(item)
                for item in scan.get(
                    "observed_platform_edge_lines",
                    self.observed_platform_edge_lines,
                )
            ),
            inferred_platform_polygon_xy=(
                tuple(
                    (float(vertex[0]), float(vertex[1]))
                    for vertex in scan["inferred_platform_polygon_xy"]
                )
                if scan.get("inferred_platform_polygon_xy") is not None
                else self.inferred_platform_polygon_xy
            ),
            platform_plane_z=(
                float(scan["platform_plane_z"])
                if scan.get("platform_plane_z") is not None
                else self.platform_plane_z
            ),
        )

    def invalidate(
        self,
        cells: Iterable[int],
        *,
        scene_epoch: int,
    ) -> "WorkspaceCoverageMemory":
        """Forget only cells touched by a measured scene-changing action.

        输入为局部失效网格和新场景版本。输出扣除这些网格后的覆盖记忆。
        """

        invalidated = frozenset(int(cell) for cell in cells)
        return WorkspaceCoverageMemory(
            scene_epoch=int(scene_epoch),
            observed_plane_cells=frozenset(
                set(self.observed_plane_cells) - set(invalidated)
            ),
            accounted_cells=frozenset(
                set(self.accounted_cells) - set(invalidated)
            ),
            open_boundary_cells=frozenset(
                set(self.open_boundary_cells) - set(invalidated)
            ),
            source_view_names=self.source_view_names,
            last_invalidated_cells=invalidated,
            platform_domain_cells=self.platform_domain_cells,
            outside_platform_cells=self.outside_platform_cells,
            platform_boundary_complete=self.platform_boundary_complete,
            observed_platform_bounds_xy=self.observed_platform_bounds_xy,
            platform_boundary_inferred=self.platform_boundary_inferred,
            platform_boundary_inference_confidence=(
                self.platform_boundary_inference_confidence
            ),
            inferred_platform_bounds_xy=self.inferred_platform_bounds_xy,
            observed_platform_edge_sides=self.observed_platform_edge_sides,
            observed_platform_edge_lines=self.observed_platform_edge_lines,
            inferred_platform_polygon_xy=self.inferred_platform_polygon_xy,
            platform_plane_z=self.platform_plane_z,
        )

    def apply_to_scan(self, scan: dict[str, object]) -> dict[str, object]:
        """Overlay retained coverage onto fresh geometry and return a copy.

        Current obstacle footprints remove overlapping remembered free cells,
        but remain accounted.  Occupancies, point clouds, and OBBs always come
        exclusively from ``scan``.

        当前障碍足迹会从历史自由台面中扣除，但仍算已解释区域。障碍点云、
        占用和 OBB 始终只来自本轮 ``scan``。
        """

        merged = dict(scan)
        current_observed = {
            int(cell) for cell in scan.get("observed_plane_cells", set())
        }
        current_footprints = {
            int(cell)
            for cell in scan.get("confident_obstacle_footprint_cells", set())
        }
        retained_free = set(self.observed_plane_cells) - current_footprints
        observed = current_observed | retained_free
        current_accounted = current_observed | current_footprints
        accounted = current_accounted | set(self.accounted_cells)
        domain = {
            int(cell) for cell in scan.get("platform_domain_cells", set())
        } | set(self.platform_domain_cells)
        if "platform_domain_cells" not in scan and not domain:
            centers, _ = clutter_perception.workplane_grid()
            domain = set(range(len(centers)))
        outside = {
            int(cell) for cell in scan.get("outside_platform_cells", set())
        } | set(self.outside_platform_cells)
        domain.difference_update(outside)
        observed.intersection_update(domain)
        accounted.intersection_update(domain)
        total = max(1, len(domain))
        merged["observed_plane_cells"] = observed
        current_open = {
            int(cell)
            for cell in scan.get("open_workplane_boundary_cells", set())
        }
        merged["open_workplane_boundary_cells"] = (
            current_open
            if scan.get("platform_domain_cells") is not None
            else current_open | set(self.open_boundary_cells)
        )
        merged["persistent_accounted_workspace_cells"] = set(
            self.accounted_cells
        )
        merged["accounted_workspace_cells"] = accounted
        merged["platform_domain_cells"] = domain
        merged["outside_platform_cells"] = outside
        merged["platform_boundary_complete"] = bool(
            self.platform_boundary_complete
            or scan.get(
                "platform_boundary_complete",
                "platform_domain_cells" not in scan,
            )
        )
        merged["observed_platform_bounds_xy"] = self._merge_platform_bounds(
            self.observed_platform_bounds_xy,
            scan.get("observed_platform_bounds_xy"),
        )
        merged["platform_boundary_inferred"] = bool(
            self.platform_boundary_inferred
            or scan.get("platform_boundary_inferred", False)
        )
        merged["platform_boundary_inference_confidence"] = max(
            float(self.platform_boundary_inference_confidence),
            float(scan.get("platform_boundary_inference_confidence", 0.0)),
        )
        merged["inferred_platform_bounds_xy"] = self._merge_platform_bounds(
            self.inferred_platform_bounds_xy,
            scan.get("inferred_platform_bounds_xy"),
        )
        merged["observed_platform_edge_sides"] = tuple(sorted(
            set(self.observed_platform_edge_sides)
            | {
                str(side)
                for side in scan.get("observed_platform_edge_sides", ())
                if str(side)
            }
        ))
        merged["observed_platform_edge_lines"] = tuple(
            dict(item)
            for item in scan.get(
                "observed_platform_edge_lines",
                self.observed_platform_edge_lines,
            )
        )
        merged["inferred_platform_polygon_xy"] = (
            tuple(
                (float(vertex[0]), float(vertex[1]))
                for vertex in scan["inferred_platform_polygon_xy"]
            )
            if scan.get("inferred_platform_polygon_xy") is not None
            else self.inferred_platform_polygon_xy
        )
        merged["platform_plane_z"] = (
            scan.get("platform_plane_z")
            if scan.get("platform_plane_z") is not None
            else self.platform_plane_z
        )
        merged["unknown_workspace_cells"] = domain - accounted
        merged["plane_coverage_ratio"] = float(len(observed) / total)
        merged["accounted_coverage_ratio"] = float(len(accounted) / total)
        merged["persistent_coverage_view_names"] = tuple(
            sorted(self.source_view_names)
        )
        merged["coverage_memory"] = self.to_json()
        return merged

    def to_json(self) -> dict[str, object]:
        """Return compact audit fields / 返回紧凑审计字段。"""

        return {
            "scene_epoch": int(self.scene_epoch),
            "observed_plane_cells": len(self.observed_plane_cells),
            "accounted_cells": len(self.accounted_cells),
            "open_boundary_cells": len(self.open_boundary_cells),
            "source_views": len(self.source_view_names),
            "last_invalidated_cells": len(self.last_invalidated_cells),
            "platform_domain_cells": len(self.platform_domain_cells),
            "outside_platform_cells": len(self.outside_platform_cells),
            "platform_boundary_complete": self.platform_boundary_complete,
            "platform_boundary_inferred": self.platform_boundary_inferred,
            "platform_boundary_inference_confidence": (
                self.platform_boundary_inference_confidence
            ),
            "observed_platform_bounds_xy": self.observed_platform_bounds_xy,
            "inferred_platform_bounds_xy": self.inferred_platform_bounds_xy,
            "observed_platform_edge_sides": list(
                self.observed_platform_edge_sides
            ),
            "observed_platform_edge_count": len(
                self.observed_platform_edge_lines
            ),
            "observed_platform_edge_lines": list(
                self.observed_platform_edge_lines
            ),
            "inferred_platform_polygon_xy": (
                None
                if self.inferred_platform_polygon_xy is None
                else [list(vertex) for vertex in self.inferred_platform_polygon_xy]
            ),
            "platform_plane_z": self.platform_plane_z,
        }


def clear_action_coverage_invalidation_cells(
    scan: dict[str, object],
    clear_info: dict[str, object],
    *,
    padding: float | None = None,
) -> frozenset[int]:
    """Rasterize moved-blocker old/new swept footprints onto the workplane.

    Inputs / 输入:
        ``scan`` is the pre-action observed geometry. ``clear_info`` contains
        measured push displacement or a relocation destination.  No simulator
        object pose is consumed.
    Output / 输出:
        Fine-grid cells that must be re-observed before they become trusted
        free space again. / 必须重新观测的局部工作台网格。
    """

    centers, _ = clutter_perception.workplane_grid()
    if len(centers) == 0:
        return frozenset()
    resolution = float(cfg.WORKPLANE_GRID_RESOLUTION)
    base_padding = resolution if padding is None else max(0.0, float(padding))
    blockers = {
        str(item.name): item for item in scan.get("clutter", [])
    }
    regions: list[tuple[np.ndarray, np.ndarray]] = []

    for result in clear_info.get("pushes", []):
        names = [
            str(name)
            for name in result.get("group_members", ())
            if str(name)
        ]
        if not names:
            name = str(result.get("blocker", clear_info.get("blocker", "")))
            names = [name] if name else []
        direction = np.asarray(
            result.get("direction", (0.0, 0.0)), dtype=np.float64
        ).reshape(-1)[:2]
        norm = float(np.linalg.norm(direction))
        if norm > 1e-9:
            direction = direction / norm
        else:
            direction = np.zeros(2, dtype=np.float64)
        travel = float(result.get("actual_push_distance", 0.0) or 0.0)
        shift = direction * travel
        margin = base_padding + abs(
            float(result.get("lateral_drift", 0.0) or 0.0)
        )
        for name in names:
            blocker = blockers.get(name)
            if blocker is None:
                continue
            old_mins = np.asarray(blocker.mins, dtype=np.float64)[:2]
            old_maxs = np.asarray(blocker.maxs, dtype=np.float64)[:2]
            regions.append(
                (
                    np.minimum(old_mins, old_mins + shift) - margin,
                    np.maximum(old_maxs, old_maxs + shift) + margin,
                )
            )

    if clear_info.get("relocations"):
        name = str(clear_info.get("blocker", ""))
        blocker = blockers.get(name)
        placement = np.asarray(
            clear_info.get("placement_center", np.empty(0)), dtype=np.float64
        ).reshape(-1)
        if blocker is not None:
            old_mins = np.asarray(blocker.mins, dtype=np.float64)[:2]
            old_maxs = np.asarray(blocker.maxs, dtype=np.float64)[:2]
            regions.append((old_mins - base_padding, old_maxs + base_padding))
            if len(placement) >= 2:
                half = 0.5 * (old_maxs - old_mins)
                regions.append(
                    (
                        placement[:2] - half - base_padding,
                        placement[:2] + half + base_padding,
                    )
                )

    invalidated: set[int] = set()
    for mins, maxs in regions:
        inside = np.all((centers >= mins) & (centers <= maxs), axis=1)
        invalidated.update(int(index) for index in np.flatnonzero(inside))
    return frozenset(invalidated)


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
    predicted_selected_frontier_cells: int = 0
    predicted_boundary_cells: int = 0
    camera_diversity: float = 0.0
    joint_step_distance: float = 0.0
    small_step_penalty: float = 0.0
    confirmed_edge_revisit_ratio: float = 0.0
    route_qposes: tuple[np.ndarray, ...] = ()
    route_mode: str = "direct"
    route_cost: float = 0.0
    route_warnings: tuple[dict[str, object], ...] = ()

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
            "predicted_selected_frontier_cells": (
                self.predicted_selected_frontier_cells
            ),
            "predicted_boundary_cells": self.predicted_boundary_cells,
            "camera_diversity": self.camera_diversity,
            "joint_step_distance": self.joint_step_distance,
            "small_step_penalty": self.small_step_penalty,
            "confirmed_edge_revisit_ratio": (
                self.confirmed_edge_revisit_ratio
            ),
            "motion_cost": self.motion_cost,
            "position_error": self.position_error,
            "angular_error": self.angular_error,
            "route_mode": self.route_mode,
            "route_cost": self.route_cost,
            "route_qposes": [
                np.round(qpose, 5).tolist() for qpose in self.route_qposes
            ],
            "route_warnings": list(self.route_warnings),
        }


def _narrow_view_score_adjustment(
    *,
    visible_cell_count: int,
    boundary_ratio: float,
    selected_frontier_ratio: float,
    camera_diversity: float,
    joint_step_distance: float,
    enabled: bool,
) -> tuple[float, float]:
    """Return the narrow-FOV rank bonus and small-step penalty.

    This pure helper makes the policy independently testable. It rewards
    absolute predicted coverage, unresolved-edge focus, and a camera ray that
    differs from prior observations. A short joint move is discouraged, not
    forbidden, so a uniquely valuable nearby view remains selectable.

    该纯函数返回窄视场排序增益和小步长惩罚。它奖励绝对新增覆盖、未闭合
    边界命中及不同于历史观察的相机视线；小幅移动只降分而不被硬拒绝。
    """

    if not enabled:
        return 0.0, 0.0
    absolute_gain = min(
        float(visible_cell_count)
        / max(float(cfg.GLOBAL_VIEW_NARROW_CELL_GAIN_REFERENCE), 1.0),
        1.0,
    )
    step_ratio = min(
        float(joint_step_distance)
        / max(float(cfg.GLOBAL_VIEW_NARROW_MIN_JOINT_STEP), 1e-6),
        1.0,
    )
    small_step_penalty = float(
        cfg.GLOBAL_VIEW_NARROW_SMALL_STEP_PENALTY
    ) * (1.0 - step_ratio)
    boundary_focus = 0.70 * float(boundary_ratio) + 0.30 * float(
        selected_frontier_ratio
    )
    adjustment = (
        float(cfg.GLOBAL_VIEW_NARROW_ABSOLUTE_GAIN_WEIGHT) * absolute_gain
        + float(cfg.GLOBAL_VIEW_NARROW_BOUNDARY_WEIGHT) * boundary_focus
        + float(cfg.GLOBAL_VIEW_NARROW_DIVERSITY_WEIGHT)
        * float(camera_diversity)
        - small_step_penalty
    )
    return float(adjustment), float(small_step_penalty)


@dataclass(frozen=True)
class WorkspaceViewDecision:
    """Selected action and complete planner audit for one NBV iteration."""

    selected: WorkspaceViewCandidate | None
    candidates: tuple[WorkspaceViewCandidate, ...]
    rejected: tuple[dict[str, object], ...]
    planning_time_s: float
    stop_reason: str
    cartesian_candidates_tested: int = 0
    joint_candidates_tested: int = 0
    cartesian_route_audits: int = 0
    joint_route_audits: int = 0
    ik_cache_hits: int = 0
    route_cache_hits: int = 0
    visibility_cache_hits: int = 0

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
            "cartesian_candidates_tested": self.cartesian_candidates_tested,
            "joint_candidates_tested": self.joint_candidates_tested,
            "cartesian_route_audits": self.cartesian_route_audits,
            "joint_route_audits": self.joint_route_audits,
            "ik_cache_hits": self.ik_cache_hits,
            "route_cache_hits": self.route_cache_hits,
            "visibility_cache_hits": self.visibility_cache_hits,
        }


@dataclass(frozen=True)
class SafeCameraRoute:
    """A fully checked route to a camera pose or safe observation prefix.

    Inputs / 输入:
        Selected route waypoints, route mode/cost, and complete rejection audit.
    Outputs / 输出:
        Immutable route evidence shared by workspace and target-directed NBV.

    路线中的每个路点和插值段都已经过整机械臂、两个 pad、已观测占用与
    已知自由台面检查。``qposes`` 为空表示没有安全动作。
    """

    qposes: tuple[np.ndarray, ...]
    mode: str | None
    cost: float
    rejections: tuple[dict[str, object], ...]
    warnings: tuple[dict[str, object], ...]

    @property
    def available(self) -> bool:
        """Return whether the planner produced an executable waypoint chain.

        Inputs / 输入:
            This immutable route record / 当前不可变路线记录。
        Outputs / 输出:
            ``True`` only when both route mode and qposes exist; no state is
            changed. / 仅当路线模式与关节路点同时存在时返回 ``True``；
            不修改任何状态。
        """

        return bool(self.qposes and self.mode)

    def to_json(self) -> dict[str, object]:
        """Return a JSON-safe route audit without changing planner state.

        Inputs / 输入:
            This route, its rejection audit, and warnings / 当前路线、拒绝审计
            与警告记录。
        Outputs / 输出:
            A serializable dictionary containing availability, mode, cost,
            qposes, rejections, and warnings. / 返回包含可用性、模式、代价、
            关节路点、拒绝项和警告的可序列化字典。
        """

        return {
            "available": self.available,
            "mode": self.mode,
            "cost": float(self.cost),
            "qposes": [np.round(qpose, 5).tolist() for qpose in self.qposes],
            "rejections": list(self.rejections),
            "warnings": list(self.warnings),
        }


@dataclass
class SafeCameraRoutePlanningSession:
    """Reuse immutable planning work for one frozen RGB-D observation.

    Inputs / 输入:
        One MuJoCo model, fused scan, workspace coverage state, and scene epoch.
    Outputs / 输出:
        An observation-local IK/FK/visibility workspace, edge-result cache, and
        cache counters. The session may span roadmap backtracking decisions only
        while the exact scan and coverage objects remain unchanged. It issues no
        robot command and must be discarded after a new RGB-D observation or
        scene-epoch change.

        输入同一次 RGB-D 决策使用的模型、融合扫描和工作区覆盖状态；输出
        可复用的 IK、FK、可见性、点索引和路线边缓存。只要扫描与覆盖对象
        完全不变，它可以跨路线图回溯决策复用；新观测或场景版本变化后必须
        丢弃。本结构不会发出机械臂指令。
    """

    scene_epoch: int
    model_identity: int
    scan_identity: int
    state_identity: int
    path_audit_workspace: observed_path_safety.PathAuditWorkspace
    edge_check_cache: dict[tuple[object, ...], object] = field(default_factory=dict)
    ik_cache: dict[
        tuple[float, ...],
        tuple[np.ndarray, float, float],
    ] = field(default_factory=dict)
    visibility_cache: dict[
        tuple[float, ...],
        tuple[np.ndarray, np.ndarray, tuple[str | None, ...], frozenset[int]],
    ] = field(default_factory=dict)
    cache_stats: dict[str, int] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        mujoco,
        model,
        scan: dict[str, object],
        state: WorkspaceCoverageState,
    ) -> "SafeCameraRoutePlanningSession":
        """Create one cache owner for a frozen observation decision.

        为一份冻结观测创建唯一缓存所有者；无机器人控制副作用。
        """

        scene_epoch = int(
            getattr(state, "scene_epoch", scan.get("scene_epoch", 0))
        )
        return cls(
            scene_epoch=scene_epoch,
            model_identity=id(model),
            scan_identity=id(scan),
            state_identity=id(state),
            path_audit_workspace=observed_path_safety.PathAuditWorkspace.create(
                mujoco,
                model,
                scene_epoch=scene_epoch,
            ),
        )

    def validate(
        self,
        model,
        scan: dict[str, object],
        state: WorkspaceCoverageState,
    ) -> None:
        """Reject accidental reuse after geometry or observation changes.

        若模型、扫描对象、覆盖状态或场景版本变化，则拒绝复用旧缓存。
        """

        if (
            id(model) != self.model_identity
            or id(scan) != self.scan_identity
            or id(state) != self.state_identity
            or int(
                getattr(state, "scene_epoch", scan.get("scene_epoch", 0))
            )
            != self.scene_epoch
        ):
            raise ValueError("safe camera route session belongs to another decision")

    def to_json(self) -> dict[str, object]:
        """Return cache evidence without exposing mutable cache contents.

        返回可序列化的缓存统计，不暴露可变缓存内容。
        """

        return {
            "scene_epoch": int(self.scene_epoch),
            "edge_cache_entries": len(self.edge_check_cache),
            "ik_cache_entries": len(self.ik_cache),
            "visibility_cache_entries": len(self.visibility_cache),
            "edge_cache_hits": int(self.cache_stats.get("route_edge", 0)),
            "ik_cache_hits": int(self.cache_stats.get("ik", 0)),
            "visibility_cache_hits": int(
                self.cache_stats.get("visibility", 0)
            ),
            "fk_evaluations": int(self.path_audit_workspace.fk_evaluations),
            "pose_cache_hits": int(self.path_audit_workspace.pose_cache_hits),
            **self.path_audit_workspace.point_query_stats(),
        }


@dataclass
class WorkspaceRoadmapNode:
    """One verified observation node in the bounded roadmap. / 已验证路网节点。"""

    node_id: int
    qpose: np.ndarray
    parent_id: int | None
    edge_qposes: tuple[np.ndarray, ...] = ()
    attempted_signatures: set[str] = field(default_factory=set)

    def to_json(self) -> dict[str, object]:
        """Return the node and tried branches as JSON-safe audit evidence.

        返回可序列化的节点、父节点与已尝试分支审计证据。
        """

        return {
            "node_id": int(self.node_id),
            "parent_id": self.parent_id,
            "qpose": np.round(self.qpose, 5).tolist(),
            "edge_qposes": [
                np.round(qpose, 5).tolist() for qpose in self.edge_qposes
            ],
            "attempted_signatures": sorted(self.attempted_signatures),
        }


@dataclass
class WorkspaceRoadmapMemory:
    """Remember the verified scan-node chain for bounded backtracking.

    Inputs / 输入:
        Joint poses are recorded only after a guarded camera motion succeeds.
        只记录通过运动守卫并成功采集的关节姿态。

    Outputs / 输出:
        ``parent`` exposes the previous verified node. ``commit_backtrack``
        removes the dead-end node only after the return motion succeeds.
        ``parent`` 返回上一个已验证节点；只有实际回退成功后，
        ``commit_backtrack`` 才会移除死路节点。

    The memory stores robot-observable joint states only. It contains no scene
    name or object-pose truth and deliberately does not alter candidate scores.
    记忆只保存机器人可观测关节状态，不含场景名和物体位姿真值，
    也不修改候选评分。
    """

    nodes: list[np.ndarray] = field(default_factory=list)
    graph_nodes: list[WorkspaceRoadmapNode] = field(default_factory=list)
    active_node_ids: list[int] = field(default_factory=list)
    backtrack_count: int = 0

    def record(
        self,
        qpose: np.ndarray,
        *,
        edge_qposes: Sequence[np.ndarray] = (),
    ) -> None:
        """Append one node and the exact successful route from its parent.

        记录一个成功节点，以及父节点到它的真实成功路点。
        """

        value = np.asarray(qpose, dtype=np.float64).reshape(-1)[:6].copy()
        if self.nodes and np.allclose(self.nodes[-1], value, atol=1e-9):
            return
        parent_id = self.active_node_ids[-1] if self.active_node_ids else None
        node_id = len(self.graph_nodes)
        self.graph_nodes.append(
            WorkspaceRoadmapNode(
                node_id=node_id,
                qpose=value.copy(),
                parent_id=parent_id,
                edge_qposes=tuple(
                    np.asarray(item, dtype=np.float64).reshape(-1)[:6].copy()
                    for item in edge_qposes
                ),
            )
        )
        self.nodes.append(value)
        self.active_node_ids.append(node_id)

    def mark_attempted(self, signatures: Iterable[str]) -> None:
        """Record candidate branches tried from the current safe node.

        记录当前安全节点已尝试的候选分支，便于回退后审计不同分支，
        不改变候选的几何或安全性。
        """

        if not self.active_node_ids:
            return
        node = self.graph_nodes[self.active_node_ids[-1]]
        node.attempted_signatures.update(str(item) for item in signatures if str(item))

    @property
    def parent(self) -> np.ndarray | None:
        """Return the previous verified node without changing memory / 查看父节点。"""

        if len(self.nodes) < 2:
            return None
        return self.nodes[-2].copy()

    @property
    def reverse_edge_qposes(self) -> tuple[np.ndarray, ...]:
        """Return the last verified edge in reverse execution order.

        返回最后一条已成功边的逆向执行路点。这不重新插值成直线。
        """

        if len(self.active_node_ids) < 2:
            return ()
        node = self.graph_nodes[self.active_node_ids[-1]]
        parent = self.graph_nodes[self.active_node_ids[-2]].qpose.copy()
        forward = tuple(np.asarray(item, dtype=np.float64).copy() for item in node.edge_qposes)
        if not forward:
            return (parent,)
        intermediate = list(reversed(forward[:-1]))
        if not intermediate or not np.allclose(intermediate[-1], parent, atol=1e-9):
            intermediate.append(parent)
        return tuple(intermediate)

    @property
    def verified_backtrack_prefixes(self) -> tuple[tuple[np.ndarray, ...], ...]:
        """Return exact successful backtracks to every active ancestor.

        Each prefix follows already executed roadmap edges in reverse order.
        The route planner may append a new candidate edge to one of these
        prefixes, so nearby verified nodes are tried before HOME or a dynamic
        high transit. / 每条前缀都严格倒放已经成功执行的路线边；规划器可在
        某个历史安全节点后接一条新候选边，因此会先复用相邻安全节点，再
        考虑 HOME 或动态高位中转。
        """

        if len(self.active_node_ids) < 2:
            return ()
        prefixes: list[tuple[np.ndarray, ...]] = []
        accumulated: list[np.ndarray] = []
        for depth in range(len(self.active_node_ids) - 1, 0, -1):
            node = self.graph_nodes[self.active_node_ids[depth]]
            parent = self.graph_nodes[self.active_node_ids[depth - 1]].qpose.copy()
            forward = tuple(
                np.asarray(item, dtype=np.float64).copy()
                for item in node.edge_qposes
            )
            edge_reverse = list(reversed(forward[:-1])) if forward else []
            if not edge_reverse or not np.allclose(edge_reverse[-1], parent, atol=1e-9):
                edge_reverse.append(parent)
            accumulated.extend(edge_reverse)
            prefixes.append(tuple(item.copy() for item in accumulated))
        return tuple(prefixes)

    def commit_backtrack(self) -> None:
        """Remove one dead end after a verified return / 回退成功后移除死路。"""

        if len(self.nodes) < 2:
            raise RuntimeError("workspace roadmap has no parent node")
        self.nodes.pop()
        self.active_node_ids.pop()
        self.backtrack_count += 1

    def to_json(self) -> dict[str, object]:
        """Return compact, JSON-safe roadmap evidence / 返回精简路线图审计。"""

        return {
            "depth": len(self.nodes),
            "backtrack_count": self.backtrack_count,
            "nodes": [np.round(qpose, 5).tolist() for qpose in self.nodes],
            "active_node_ids": list(self.active_node_ids),
            "graph_nodes": [node.to_json() for node in self.graph_nodes],
        }


@dataclass(frozen=True)
class _VantageSpec:
    name: str
    frontier: WorkspaceFrontier
    camera_position: np.ndarray
    look_at: np.ndarray
    coarse_score: float


@dataclass(frozen=True)
class _WorkspaceRouteProposal:
    """Cheap endpoint evidence awaiting an exact whole-arm route audit.

    Inputs / 输入:
        Candidate identity, frontier, endpoint qpose, intended look-at point,
        IK errors, edge-continuation permission, and a route-free score.
    Output / 输出:
        Immutable proposal used only to allocate deterministic audit work. A
        proposal is never executable until the existing exact route guard passes.

    该结构仅保存廉价终点证据，用于分配确定性路线审计工作。只有
    通过既有整机精确路线守卫后，候选才可执行。
    """

    source: str
    name: str
    frontier: WorkspaceFrontier
    qpose: np.ndarray
    look_at: np.ndarray
    position_error: float
    angular_error: float
    allow_edge_continuation: bool
    preliminary_score: float
    endpoint_reason: str | None


def _shortlist_workspace_route_proposals(
    proposals: Sequence[_WorkspaceRouteProposal],
    budget: int,
) -> tuple[_WorkspaceRouteProposal, ...]:
    """Return the deterministic endpoint shortlist for exact route auditing.

    Informative endpoints rank before endpoint-invalid fallbacks. The latter are
    retained because a collision-limited safe prefix can still end at a useful
    camera pose. Inputs are not mutated.

    优先审计终点本身有信息收益的候选。终点无效的候选仍作为后备，
    因为其碰撞前安全前缀仍可能形成有价值的观察位姿。
    """

    limit = max(0, int(budget))
    ordered = sorted(
        proposals,
        key=lambda item: (
            item.endpoint_reason is not None,
            -float(item.preliminary_score),
            item.name,
        ),
    )
    return tuple(ordered[:limit])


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
            float(cfg.WORKPLANE_DISCOVERY_X_RANGE[0]) + (x + 0.5) * resolution,
            float(cfg.WORKPLANE_DISCOVERY_Y_RANGE[0]) + (y + 0.5) * resolution,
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
    open_boundary_cells: Iterable[int] = (),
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
    geometric_frontier_cells = {
        cell
        for cell in unknown
        if any(neighbor in accounted for neighbor in _cell_neighbors(cell, shape))
    }
    open_cells = {int(cell) for cell in open_boundary_cells}
    rgbd_frontier_cells = unknown & open_cells
    # Prefer the narrow unknown strip that RGB-D rays say continues beyond the
    # current frame. Falling back to the whole unknown component made its
    # centroid drift toward the platform centre and could aim the camera above
    # empty air instead of across the visible platform edge.
    # 优先使用 RGB-D 边缘射线外推得到的窄条未知区。若直接使用
    # 整块未知平台，其中心会偏向平台中央，容易让相机朝空中抬头。
    frontier_cells = geometric_frontier_cells | rgbd_frontier_cells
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
    open_neighbors = {
        neighbor
        for cell in open_cells
        for neighbor in _cell_neighbors(cell, shape)
    }
    for cells in components:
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
                frontier_id="pending",
                cells=frozenset(cells),
                boundary_cells=frozenset(boundary),
                center_xy=center_xy,
                known_side_direction=known_direction,
                area=float(len(cells) * resolution * resolution),
                rgbd_edge_support_cells=len(
                    (cells & open_cells) | (boundary & open_neighbors)
                ),
            )
        )
    frontiers.sort(
        key=lambda item: (
            -int(item.rgbd_edge_support_cells),
            -len(item.cells),
            min(item.cells),
        )
    )
    return tuple(
        WorkspaceFrontier(
            frontier_id=f"frontier_{index:02d}",
            cells=item.cells,
            boundary_cells=item.boundary_cells,
            center_xy=item.center_xy,
            known_side_direction=item.known_side_direction,
            area=item.area,
            rgbd_edge_support_cells=item.rgbd_edge_support_cells,
        )
        for index, item in enumerate(frontiers)
    )


def _confirmed_edge_revisit_ratio(
    cells: Iterable[int],
    *,
    shape: tuple[int, int],
    resolution: float,
    edge_lines: Sequence[dict[str, object]],
) -> float:
    """Measure how much a frontier repeats already fitted platform edges.

    Each edge line comes only from RGB-D support-to-outside transitions. A cell
    within one and a half grid widths of any confirmed line counts as a revisit.
    The result is a soft ranking signal, never a safety rejection.

    边线只来自 RGB-D 的“平台支撑到平台外部”局部转换。距离任一已确认
    直线不超过 1.5 个网格的 frontier 单元算重复观察；该比例只用于排序，
    不会成为安全硬拒绝条件。
    """

    selected = {int(cell) for cell in cells}
    if not selected or not edge_lines:
        return 0.0
    centers = _cell_centers(selected, shape, resolution)
    repeated = np.zeros(len(centers), dtype=bool)
    tolerance = 1.5 * max(float(resolution), 1e-6)
    for item in edge_lines:
        normal = np.asarray(item.get("normal_xy", ()), dtype=np.float64).reshape(-1)
        if len(normal) != 2 or float(np.linalg.norm(normal)) <= 1e-9:
            continue
        normal = normal / float(np.linalg.norm(normal))
        offset = float(item.get("offset", 0.0)) / max(
            float(np.linalg.norm(np.asarray(item.get("normal_xy"), dtype=np.float64))),
            1e-9,
        )
        repeated |= np.abs(centers @ normal - offset) <= tolerance
    return float(np.mean(repeated))


def _prioritize_unconfirmed_edge_frontiers(
    frontiers: Sequence[WorkspaceFrontier],
    *,
    shape: tuple[int, int],
    resolution: float,
    edge_lines: Sequence[dict[str, object]],
) -> tuple[WorkspaceFrontier, ...]:
    """Place frontiers away from confirmed polygon edges first.

    The original frontier order is the deterministic tie-breaker. IDs are
    reassigned after sorting so logs continue to describe planning order.

    优先排列不贴近已确认多边形边的 frontier；原顺序用于稳定破同分，
    排序后重编编号，使日志中的 frontier 编号仍代表实际规划顺序。
    """

    ranked = sorted(
        enumerate(frontiers),
        key=lambda pair: (
            _confirmed_edge_revisit_ratio(
                pair[1].cells | pair[1].boundary_cells,
                shape=shape,
                resolution=resolution,
                edge_lines=edge_lines,
            ),
            pair[0],
        ),
    )
    return tuple(
        WorkspaceFrontier(
            frontier_id=f"frontier_{index:02d}",
            cells=item.cells,
            boundary_cells=item.boundary_cells,
            center_xy=item.center_xy,
            known_side_direction=item.known_side_direction,
            area=item.area,
            rgbd_edge_support_cells=item.rgbd_edge_support_cells,
        )
        for index, (_, item) in enumerate(ranked)
    )


def count_connected_regions(
    cells: Iterable[int],
    shape: tuple[int, int],
) -> int:
    """Count four-connected workplane regions. / 统计四连通工作区块。

    Inputs / 输入:
        Linear workplane-cell indices and the grid shape.
        工作区网格编号及网格尺寸。
    Outputs / 输出:
        Number of disconnected regions. This converts the cell-level target
        hypothesis evidence into the region-level survey contract.
        不相连区域数，用于将单元格证据转成扫描交接所需的区域语义。
    """

    remaining = {int(cell) for cell in cells}
    region_count = 0
    while remaining:
        region_count += 1
        stack = [remaining.pop()]
        while stack:
            current = stack.pop()
            for neighbor in _cell_neighbors(current, shape):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
    return region_count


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
    domain = frozenset(
        int(cell) for cell in scan.get("platform_domain_cells", set())
    )
    if "platform_domain_cells" not in scan:
        domain = frozenset(range(shape[0] * shape[1]))
    outside = frozenset(
        int(cell) for cell in scan.get("outside_platform_cells", set())
    )
    total = max(1, len(domain))
    observed = frozenset(int(cell) for cell in scan.get("observed_plane_cells", set()))
    open_boundary = frozenset(
        int(cell) for cell in scan.get("open_workplane_boundary_cells", set())
    )
    footprints = frozenset(
        int(cell) for cell in scan.get("confident_obstacle_footprint_cells", set())
    )
    persistent_accounted = frozenset(
        int(cell)
        for cell in scan.get("persistent_accounted_workspace_cells", set())
    )
    accounted = frozenset(
        (set(observed) | set(footprints) | set(persistent_accounted))
        & set(domain)
    )
    unknown = frozenset(set(domain) - set(accounted))
    free_domain = set(domain) - set(footprints)
    observed_free = set(observed) & free_domain
    free_space_coverage_ratio = (
        1.0
        if not free_domain
        else float(len(observed_free) / len(free_domain))
    )
    source_views = scan.get("coverage_source_views", {})
    successful_views = len(
        {
            str(view)
            for names in source_views.values()
            for view in names
        }
        | {
            str(view)
            for view in scan.get("persistent_coverage_view_names", ())
            if str(view)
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
    target_guided_frontier = bool(
        getattr(cfg, "TARGET_HYPOTHESIS_NBV_ENABLED", False)
        and not target_detected
    )
    frontier_cells = set(search_priority if target_guided_frontier else unknown)
    boundary_ready = bool(
        scan.get("platform_boundary_complete", False)
        or scan.get("platform_boundary_inferred", False)
    )
    if not boundary_ready:
        # Candidate generation must receive the same missing-edge evidence as
        # candidate scoring. Otherwise target-sized hypotheses can create one
        # central frontier while an unresolved platform edge is visible only to
        # the scorer, too late to generate an edge-directed camera target.
        # 候选生成与候选评分必须共享缺边证据；否则目标假设可能只生成中央
        # frontier，而开放平台边直到评分阶段才出现，已经来不及生成定向视角。
        frontier_cells.update(open_boundary)
    # Target-sized hypotheses can fragment below the minimum frontier size
    # while a broad, genuinely unobserved platform region still remains. Use
    # that live unknown grid as the online fallback regardless of the current
    # coverage ratio; no named or fixed observation pose is introduced.
    # 目标尺寸假设可能碎成小于最小 frontier 的区块，但平台上仍有
    # 大片真实未观测区。无论当前覆盖率多少，都改用该实时未知
    # 网格继续在线探索，不引入具名或固定视角。
    frontiers = build_workspace_frontiers(
        frontier_cells,
        shape,
        resolution,
        accounted,
        open_boundary,
    )
    if target_guided_frontier and not frontiers and unknown:
        frontiers = build_workspace_frontiers(
            unknown,
            shape,
            resolution,
            accounted,
            open_boundary,
        )
    edge_lines = tuple(
        dict(item) for item in scan.get("observed_platform_edge_lines", ())
    )
    if edge_lines and not bool(
        scan.get("platform_boundary_complete", False)
        or scan.get("platform_boundary_inferred", False)
    ):
        frontiers = _prioritize_unconfirmed_edge_frontiers(
            frontiers,
            shape=shape,
            resolution=resolution,
            edge_lines=edge_lines,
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
        free_space_coverage_ratio=free_space_coverage_ratio,
        frontiers=frontiers,
        successful_distinct_views=successful_views,
        open_workplane_boundary_cells=open_boundary,
        target_detected=target_detected,
        target_hypothesis_cells=hypotheses,
        target_hypothesis_regions=count_connected_regions(hypotheses, shape),
        unattributed_target_hypothesis_cells=unattributed,
        unattributed_target_regions=count_connected_regions(unattributed, shape),
        unverified_shadow_hypothesis_cells=unverified,
        resolved_shadow_hypothesis_cells=resolved,
        search_priority_cells=frozenset(search_priority),
        unresolved_target_regions=count_connected_regions(search_priority, shape),
        likely_occluders=likely_occluders,
        target_search_complete=search_complete,
        target_search_reason=search_reason,
        platform_domain_cells=domain,
        outside_platform_cells=outside,
        platform_boundary_complete=bool(
            scan.get(
                "platform_boundary_complete",
                "platform_domain_cells" not in scan,
            )
        ),
        observed_platform_bounds_xy=scan.get("observed_platform_bounds_xy"),
        platform_boundary_inferred=bool(
            scan.get("platform_boundary_inferred", False)
        ),
        platform_boundary_inference_confidence=float(
            scan.get("platform_boundary_inference_confidence", 0.0)
        ),
        inferred_platform_bounds_xy=scan.get("inferred_platform_bounds_xy"),
        observed_platform_edge_sides=tuple(
            str(side)
            for side in scan.get("observed_platform_edge_sides", ())
            if str(side)
        ),
        observed_platform_edge_lines=edge_lines,
        inferred_platform_polygon_xy=(
            tuple(
                (float(vertex[0]), float(vertex[1]))
                for vertex in scan["inferred_platform_polygon_xy"]
            )
            if scan.get("inferred_platform_polygon_xy") is not None
            else None
        ),
        platform_plane_z=(
            float(scan["platform_plane_z"])
            if scan.get("platform_plane_z") is not None
            else None
        ),
    )


def global_exploration_required(
    scan: dict[str, object],
    min_target_points: int,
    state: WorkspaceCoverageState | None = None,
    *,
    accounted_coverage_goal: float | None = None,
    minimum_distinct_views: int = 1,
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

    if accounted_coverage_goal is not None and state is not None:
        return not bool(
            state.free_space_coverage_ratio >= float(accounted_coverage_goal)
            and int(state.unresolved_target_regions) == 0
            and int(state.unattributed_target_regions) == 0
            and bool(
                getattr(state, "platform_boundary_complete", True)
                or getattr(state, "platform_boundary_inferred", False)
            )
        )
    points = np.asarray(scan.get("target_points", np.empty((0, 3))), dtype=np.float64)
    if len(points) >= int(min_target_points):
        return False
    if bool(getattr(cfg, "TARGET_HYPOTHESIS_NBV_ENABLED", False)) and state is not None:
        return not state.target_search_complete
    return True


def _dynamic_high_transit_qpose(model, target_qpose: np.ndarray) -> np.ndarray:
    """Build an online high transit whose pan follows the selected frontier.

    English: HOME supplies a stable arm shape, the selected camera candidate
    supplies pan, and configured joint offsets lift the arm above the observed
    workplane. This is a transit only and is never captured as a scan view.

    中文：以 HOME 作为稳定臂形，以当前候选的 pan 指向对应 frontier，再用
    配置偏移抬高机械臂。它只用于中转，不会被当作扫描视角采集。
    """

    target = np.asarray(target_qpose, dtype=np.float64).reshape(-1)[:6]
    transit = np.asarray(robot_observation.HOME, dtype=np.float64).copy()
    transit[0] = target[0]
    transit[1:4] = np.asarray(
        cfg.GLOBAL_VIEW_DYNAMIC_HIGH_ARM_POSTURE,
        dtype=np.float64,
    )
    transit[4] = target[4]
    return np.clip(transit, model.jnt_range[:6, 0], model.jnt_range[:6, 1])


def _workspace_route_candidates(
    model,
    current_qpose: np.ndarray,
    target_qpose: np.ndarray,
    *,
    verified_route_prefixes: Sequence[Sequence[np.ndarray]] = (),
    prefer_transit: bool = False,
) -> tuple[tuple[str, tuple[np.ndarray, ...]], ...]:
    """Return direct, high-transit, and bounded collision-detour routes.

    The original four routes remain first. If their joint interpolation sweeps
    a fingertip or link through observed occupancy, deterministic symmetric
    detours stage pan, elbow, wrist, and roll around the occupied volume. Every
    returned segment still passes the same whole-arm collision checks.

    原有四类路线保持优先。若关节插值会让爪尖或连杆扫过观测占用，则追加
    少量确定性、对称的关节绕行点，让 pan、肘、腕和滚转绕过占用。所有返回
    路段仍必须通过同一套整机碰撞检查。
    """

    target = np.asarray(target_qpose, dtype=np.float64).reshape(-1)[:6]
    current = np.asarray(current_qpose, dtype=np.float64).reshape(-1)[:6]
    home = np.asarray(robot_observation.HOME, dtype=np.float64).copy()
    current_high = _dynamic_high_transit_qpose(model, current)
    home_high = _dynamic_high_transit_qpose(model, home)
    target_high = _dynamic_high_transit_qpose(model, target)
    routes: list[tuple[str, tuple[np.ndarray, ...]]] = [("direct", (target,))]
    for index, raw_prefix in enumerate(verified_route_prefixes):
        prefix = tuple(
            np.asarray(item, dtype=np.float64).reshape(-1)[:6].copy()
            for item in raw_prefix
        )
        if not prefix:
            continue
        routes.append((f"via_verified_node_{index}", (*prefix, target)))
    # Dynamic-high and HOME routes are recoveries, not routine transit. They
    # are considered only after direct motion and exact verified-node reuse.
    # 动态高位与 HOME 都是恢复路线，不再作为相邻视角间的日常中转。
    routes.extend(
        [
            ("via_dynamic_high", (current_high, target_high, target)),
            ("via_home", (home, target)),
            (
                "via_home_dynamic_high",
                (home, home_high, target_high, target),
            ),
        ]
    )
    # These are geometry-independent joint detours, not scene-specific poses.
    # Small symmetric pan/roll offsets move the asymmetric gripper around an
    # observed blocker while a folded elbow keeps the fingertip above it. The
    # route selector accepts a detour only after auditing every interpolated
    # robot geom, including both fingertip pad proxies.
    # 这些是与场景名称无关的关节绕行，不是预设观察位姿。小幅对称 pan/roll
    # 偏移让非对称夹爪绕开障碍，收肘使爪尖保持较高；只有整条插值路线（包括
    # 两个 pad）通过碰撞检查后，路线选择器才会接受它。
    detour_offsets = (
        (-0.30, 0.00, -0.25, 0.20, -0.60),
        (-0.30, 0.00, -0.25, 0.20, 0.60),
        (-0.30, 0.00, -0.25, 0.40, -0.60),
        (-0.30, 0.00, -0.25, 0.40, 0.60),
        (0.30, 0.00, -0.25, 0.20, 0.60),
        (0.30, 0.00, -0.25, 0.20, -0.60),
        (0.30, 0.00, -0.25, 0.40, 0.60),
        (0.30, 0.00, -0.25, 0.40, -0.60),
    )
    for index, offsets in enumerate(detour_offsets):
        detour = target.copy()
        detour[:5] += np.asarray(offsets, dtype=np.float64)
        detour = np.clip(detour, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
        routes.append(
            (
                f"via_dynamic_high_detour_{index}",
                (current_high, target_high, detour, target),
            )
        )
        routes.append(
            (
                f"via_home_dynamic_high_detour_{index}",
                (home, home_high, target_high, detour, target),
            )
        )
    if prefer_transit and len(routes) > 1:
        # A low-confidence reacquisition target identifies where to look, not
        # free space. Try previously verified or high-transit chains before a
        # direct interpolation that may cross the moved object's new pose.
        # 低置信重捕目标只说明“看哪里”，不证明直线路径为空。
        # 因此先尝试已验证节点或高位中转，直达放在最后。
        routes = [*routes[1:], routes[0]]
    return tuple(routes)


def _route_cost(current_qpose: np.ndarray, route_qposes: tuple[np.ndarray, ...]) -> float:
    """Return normalized joint length for a complete routed camera motion.

    返回一条完整相机中转路线的归一化关节路径长度。
    """

    chain = (np.asarray(current_qpose, dtype=np.float64),) + tuple(route_qposes)
    distance = sum(
        float(np.linalg.norm(goal[:5] - start[:5]))
        for start, goal in zip(chain, chain[1:])
    )
    return distance / max(np.sqrt(5.0) * np.pi, 1e-6)


def _combine_segment_path_checks(
    chain: Sequence[np.ndarray],
    check_segment: Callable[[np.ndarray, np.ndarray, bool], observed_path_safety.ObservedPathCheck],
    check_full_chain: Callable[[], observed_path_safety.ObservedPathCheck],
    *,
    sample_step: float,
    allow_start_margin_escape: bool,
) -> observed_path_safety.ObservedPathCheck:
    """Compose cached edge checks into one chain result without changing safety.

    Inputs / 输入:
        A joint chain, a cache-backed single-edge checker, an unchanged full
        chain fallback, sampling step, and start-margin escape policy.
        输入关节路线、带缓存的单边检查器、原整链回退检查器、采样步长和
        起点余量退出策略。

    Outputs / 输出:
        The first rejection remapped to full-chain progress, or one clear
        result. If the first edge ends inside an allowed positive-clearance
        escape envelope, the original whole-chain checker decides whether a
        later edge completes the escape. / 返回映射到整条路线进度的首个
        拒绝，或安全结果。若第一段结束时仍处于允许的正净空退出包络，
        则交还原整链检查器判断后续路线能否完成退出。
    """

    qposes = tuple(np.asarray(qpose, dtype=np.float64) for qpose in chain)
    if len(qposes) < 2:
        return observed_path_safety.ObservedPathCheck(safe=True, sample_count=0)
    segment_counts = tuple(
        max(
            int(
                np.ceil(
                    float(np.max(np.abs(goal - start)))
                    / max(float(sample_step), 1e-4)
                )
            ),
            1,
        )
        + 1
        for start, goal in zip(qposes, qposes[1:])
    )
    total_samples = sum(segment_counts) - max(len(segment_counts) - 1, 0)
    completed_samples = 0
    for segment_index, (start, goal) in enumerate(zip(qposes, qposes[1:])):
        result = check_segment(start, goal, segment_index == 0)
        if not result.safe:
            unresolved_start_escape = bool(
                segment_index == 0
                and allow_start_margin_escape
                and result.reason == "observed_occupancy_collision"
                and result.minimum_signed_clearance is not None
                and float(result.minimum_signed_clearance) > 0.0
            )
            if unresolved_start_escape:
                return check_full_chain()
            local_index = int(result.sample_index or 0)
            global_index = completed_samples + (
                local_index if segment_index == 0 else max(local_index - 1, 0)
            )
            return replace(
                result,
                sample_index=global_index,
                sample_count=total_samples,
                joint_fraction=float(global_index)
                / float(max(total_samples - 1, 1)),
            )
        completed_samples += int(segment_counts[segment_index]) - (
            1 if segment_index else 0
        )
    return observed_path_safety.ObservedPathCheck(
        safe=True,
        sample_count=total_samples,
    )


def _select_safe_workspace_route(
    mujoco,
    model,
    data,
    target_qpose: np.ndarray,
    scan: dict[str, object],
    state: WorkspaceCoverageState,
    *,
    route_policy: str = "compatibility",
    endpoint_validator: Callable[[np.ndarray], str | None] | None = None,
    edge_check_cache: dict[tuple[object, ...], object] | None = None,
    cache_stats: dict[str, int] | None = None,
    path_audit_workspace: observed_path_safety.PathAuditWorkspace | None = None,
    verified_route_prefixes: Sequence[Sequence[np.ndarray]] = (),
    prefer_transit: bool = False,
    route_planner=None,
    preplanned_route_result=None,
) -> tuple[
    tuple[np.ndarray, ...] | None,
    str | None,
    float,
    list[dict[str, object]],
    tuple[dict[str, object], ...],
]:
    """Audit direct and generic transit routes and return the first safe one.

    All segments use full-arm observed-occupancy, fixed-workcell, and unknown-
    workplane checks. In ``receding_horizon`` mode, a route ending in unknown
    space is shortened to a strictly safe observation prefix; compatibility
    mode retains the established guarded-descent exception.
    所有路段都检查整条机械臂、固定工作台、观测占用和未知台面。经过标定的
    爪尖夹垫代理默认参与检查；忽略列表只作为显式紧急回退开关保留。
    """

    if route_policy not in {"compatibility", "receding_horizon", "safe_roadmap"}:
        raise ValueError(f"unknown workspace route policy: {route_policy!r}")
    current = np.asarray(data.qpos[:6], dtype=np.float64).copy()
    ignored = tuple(getattr(cfg, "GLOBAL_VIEW_IGNORED_PROXY_GEOMS", ()))
    rejections: list[dict[str, object]] = []
    audit_workspace = path_audit_workspace
    scene_cache_context = (
        "workspace_nbv",
        int(getattr(state, "scene_epoch", 0)),
        id(scan),
        id(state),
    )

    def cached_chain_check(
        kind: str,
        chain: tuple[np.ndarray, ...],
    ):
        """Cache identical route-edge audits inside one NBV decision.

        English: input is one explicit joint chain and check kind; output is
        the unchanged observed-path result. The caller owns the observation-local
        cache, so no entry survives a new RGB-D observation.
        中文：输入显式关节链和检查类型，输出原观测路径结果。缓存由
        当前冻结观测持有，新 RGB-D 观测后不保留任何条目。
        """

        cache = edge_check_cache
        key = (
            kind,
            *(
                float(item)
                for qpose in chain
                for item in np.round(
                    np.asarray(qpose, dtype=np.float64), 8
                ).reshape(-1)
            ),
        )
        if cache is not None and key in cache:
            if cache_stats is not None:
                cache_stats["route_edge"] = cache_stats.get("route_edge", 0) + 1
            return cache[key]
        def observed_check(
            checked_chain: tuple[np.ndarray, ...],
            *,
            allow_escape: bool,
        ):
            """Audit one occupancy-aware chain segment / 审计一段占用感知关节链。"""

            return observed_path_safety.check_observed_qpose_chain(
                mujoco,
                model,
                checked_chain,
                scan.get("occupancies", {}).values(),
                margin=float(cfg.GLOBAL_VIEW_PATH_OCCUPANCY_MARGIN),
                ignored_robot_geoms=ignored,
                audit_workspace=audit_workspace,
                cache_namespace=scene_cache_context,
                allow_start_margin_escape=allow_escape,
                start_margin_escape_max_debt=float(
                    cfg.GLOBAL_VIEW_START_MARGIN_ESCAPE_MAX_DEBT
                ),
            )

        if kind == "occupancy":
            def check_segment(
                start: np.ndarray,
                goal: np.ndarray,
                first: bool,
            ):
                """Reuse one occupancy segment result / 复用一段占用检查结果。"""

                segment_key = (
                    "occupancy_segment",
                    bool(first),
                    *(
                        float(item)
                        for qpose in (start, goal)
                        for item in np.round(qpose, 8).reshape(-1)
                    ),
                )
                if cache is not None and segment_key in cache:
                    if cache_stats is not None:
                        cache_stats["route_edge"] = (
                            cache_stats.get("route_edge", 0) + 1
                        )
                    return cache[segment_key]
                segment_result = observed_check(
                    (start, goal),
                    allow_escape=bool(first),
                )
                if cache is not None:
                    cache[segment_key] = segment_result
                return segment_result

            result = _combine_segment_path_checks(
                chain,
                check_segment,
                lambda: observed_check(chain, allow_escape=True),
                sample_step=float(cfg.ACTIVE_VIEW_PATH_SAMPLE_STEP),
                allow_start_margin_escape=True,
            )
        else:
            root_qpose = np.asarray(chain[0], dtype=np.float64)

            def check_known_segment(
                start: np.ndarray,
                goal: np.ndarray,
                _first: bool,
            ):
                """Reuse one known-free segment result / 复用一段已知自由空间检查结果。"""

                segment_key = (
                    "known_segment",
                    *(
                        float(item)
                        for qpose in (root_qpose, start, goal)
                        for item in np.round(qpose, 8).reshape(-1)
                    ),
                )
                if cache is not None and segment_key in cache:
                    if cache_stats is not None:
                        cache_stats["route_edge"] = (
                            cache_stats.get("route_edge", 0) + 1
                        )
                    return cache[segment_key]
                segment_result = observed_path_safety.check_known_free_qpose_chain(
                    mujoco,
                    model,
                    (start, goal),
                    state.observed_plane_cells,
                    safe_z=float(cfg.GLOBAL_VIEW_DYNAMIC_UNKNOWN_PATH_SAFE_Z),
                    ignored_robot_geoms=ignored,
                    audit_workspace=audit_workspace,
                    cache_namespace=scene_cache_context,
                    route_start_qpose=root_qpose,
                )
                if cache is not None:
                    cache[segment_key] = segment_result
                return segment_result

            result = _combine_segment_path_checks(
                chain,
                check_known_segment,
                lambda: observed_path_safety.check_known_free_qpose_chain(
                    mujoco,
                    model,
                    chain,
                    state.observed_plane_cells,
                    safe_z=float(cfg.GLOBAL_VIEW_DYNAMIC_UNKNOWN_PATH_SAFE_Z),
                    ignored_robot_geoms=ignored,
                    audit_workspace=audit_workspace,
                    cache_namespace=scene_cache_context,
                    route_start_qpose=root_qpose,
                ),
                sample_step=float(cfg.ACTIVE_VIEW_PATH_SAMPLE_STEP),
                allow_start_margin_escape=False,
            )
        if cache is not None:
            cache[key] = result
        return result

    def endpoint_is_informative(
        route_mode: str,
        route_qposes: tuple[np.ndarray, ...],
    ) -> bool:
        """Apply camera framing/gain semantics before accepting a safe route.

        在接受安全路线前验证终点取景和信息收益。
        """

        if endpoint_validator is None:
            return True
        reason = endpoint_validator(np.asarray(route_qposes[-1], dtype=np.float64))
        if reason is None:
            return True
        rejections.append(
            {
                "route_mode": route_mode,
                "reason": str(reason),
                "stage": "route_endpoint_validation",
            }
        )
        return False

    planner_warnings: tuple[dict[str, object], ...] = ()
    if route_planner is None:
        route_candidates = tuple(
            _workspace_route_candidates(
                model,
                current,
                target_qpose,
                verified_route_prefixes=verified_route_prefixes,
                prefer_transit=prefer_transit,
            )
        )
    else:
        planner_result = (
            preplanned_route_result
            if preplanned_route_result is not None
            else route_planner.plan(
                current,
                target_qpose,
                scan,
                state,
                tuple(getattr(state, "search_priority_cells", ())),
            )
        )
        planner_record = planner_result.to_log()
        if not planner_result.success:
            rejections.append(
                {
                    "route_mode": str(getattr(route_planner, "name", "external")),
                    "reason": "route_planner_unavailable",
                    "stage": "route_generation",
                    **planner_record,
                }
            )
            return None, None, float("inf"), rejections, ()
        planner_warnings = (
            {
                "reason": "external_route_planner",
                **planner_record,
            },
        )
        route_candidates = (
            (
                str(getattr(route_planner, "name", "external")),
                tuple(np.asarray(item, dtype=np.float64) for item in planner_result.qposes),
            ),
        )

    for route_mode, route_qposes in route_candidates:
        chain = (current,) + route_qposes
        occupancy_check = cached_chain_check("occupancy", chain)
        if not occupancy_check.safe:
            rejections.append(
                {"route_mode": route_mode, **occupancy_check.to_log()}
            )
            if route_policy == "safe_roadmap":
                prefix = safe_workspace_exploration.build_safe_route_prefix(
                    chain,
                    occupancy_check,
                    accepted_reasons=("observed_occupancy_collision",),
                )
                if prefix is not None:
                    for gaze_mode, prefix_qposes in (
                        safe_workspace_exploration.gaze_aligned_prefix_variants(
                            prefix,
                            target_qpose,
                        )
                    ):
                        prefix_chain = (current,) + prefix_qposes
                        prefix_occupancy = cached_chain_check(
                            "occupancy", prefix_chain
                        )
                        prefix_known = cached_chain_check("known", prefix_chain)
                        if not prefix_occupancy.safe or not prefix_known.safe:
                            failed = (
                                prefix_occupancy
                                if not prefix_occupancy.safe
                                else prefix_known
                            )
                            rejections.append(
                                {
                                    "route_mode": (
                                        f"safe_prefix[{route_mode}:{gaze_mode}]"
                                    ),
                                    **failed.to_log(),
                                }
                            )
                            continue
                        warning = {
                            "route_mode": route_mode,
                            "gaze_mode": gaze_mode,
                            "roadmap_expansion": True,
                            **prefix.to_log(),
                        }
                        prefix_mode = f"safe_prefix[{route_mode}:{gaze_mode}]"
                        if not endpoint_is_informative(prefix_mode, prefix_qposes):
                            continue
                        return (
                            prefix_qposes,
                            prefix_mode,
                            _route_cost(current, prefix_qposes),
                            rejections,
                            planner_warnings + (warning,),
                        )
            continue
        unknown_check = cached_chain_check("known", chain)
        if not unknown_check.safe:
            if route_policy in {"receding_horizon", "safe_roadmap"}:
                rejections.append(
                    {"route_mode": route_mode, **unknown_check.to_log()}
                )
                prefix = safe_workspace_exploration.build_safe_route_prefix(
                    chain,
                    unknown_check,
                    accepted_reasons=("unknown_workplane_path",),
                )
                if prefix is None:
                    continue
                for gaze_mode, prefix_qposes in (
                    safe_workspace_exploration.gaze_aligned_prefix_variants(
                        prefix,
                        target_qpose,
                    )
                ):
                    prefix_chain = (current,) + prefix_qposes
                    prefix_occupancy = cached_chain_check(
                        "occupancy", prefix_chain
                    )
                    prefix_known = cached_chain_check("known", prefix_chain)
                    if not prefix_occupancy.safe or not prefix_known.safe:
                        failed = (
                            prefix_occupancy
                            if not prefix_occupancy.safe
                            else prefix_known
                        )
                        rejections.append(
                            {
                                "route_mode": (
                                    f"safe_prefix[{route_mode}:{gaze_mode}]"
                                ),
                                **failed.to_log(),
                            }
                        )
                        continue
                    warning = {
                        "route_mode": route_mode,
                        "gaze_mode": gaze_mode,
                        **prefix.to_log(),
                    }
                    prefix_mode = f"safe_prefix[{route_mode}:{gaze_mode}]"
                    if not endpoint_is_informative(prefix_mode, prefix_qposes):
                        continue
                    return (
                        prefix_qposes,
                        prefix_mode,
                        _route_cost(current, prefix_qposes),
                        rejections,
                        planner_warnings + (warning,),
                    )
                # ``safe_roadmap`` and ``receding_horizon`` may advance only
                # to a fully checked prefix.  Falling through to the legacy
                # guarded descent would move a pad into unobserved space and
                # make runtime contact, rather than RGB-D evidence, discover
                # the obstacle.
                # ``safe_roadmap`` 和 ``receding_horizon`` 只能前进到完整
                # 通过检查的安全前缀。若继续落入旧的受守护下降，
                # pad 会进入未观测空间，变成靠真实接触发现障碍。
                continue
            exploratory_geoms = {
                str(name)
                for name in getattr(
                    cfg,
                    "GLOBAL_VIEW_EXPLORATORY_DESCENT_GEOMS",
                    (),
                )
            }
            high_route = bool(
                route_mode in {"via_dynamic_high", "via_home_dynamic_high"}
                or route_mode.startswith("via_dynamic_high_detour_")
                or route_mode.startswith("via_home_dynamic_high_detour_")
            )
            exploratory_descent = bool(
                unknown_check.reason == "unknown_workplane_path"
                and str(unknown_check.robot_geom) in exploratory_geoms
                and float(unknown_check.joint_fraction or 0.0)
                >= float(cfg.GLOBAL_VIEW_EXPLORATORY_DESCENT_MIN_FRACTION)
                and high_route
            )
            if not exploratory_descent:
                rejections.append(
                    {"route_mode": route_mode, **unknown_check.to_log()}
                )
                continue
            warning = {
                "route_mode": route_mode,
                "reason": "guarded_unknown_descent",
                "runtime_contact_guard": True,
                **unknown_check.to_log(),
            }
            warning["reason"] = "guarded_unknown_descent"
            if not endpoint_is_informative(route_mode, route_qposes):
                continue
            return (
                route_qposes,
                route_mode,
                _route_cost(current, route_qposes),
                rejections,
                planner_warnings + (warning,),
            )
        if not endpoint_is_informative(route_mode, route_qposes):
            continue
        return (
            route_qposes,
            route_mode,
            _route_cost(current, route_qposes),
            rejections,
            planner_warnings,
        )
    return None, None, float("inf"), rejections, ()


def plan_safe_camera_route(
    mujoco,
    model,
    data,
    target_qpose: np.ndarray,
    scan: dict[str, object],
    state: WorkspaceCoverageState,
    *,
    route_policy: str,
    endpoint_validator: Callable[[np.ndarray], str | None] | None = None,
    verified_route_prefixes: Sequence[Sequence[np.ndarray]] = (),
    prefer_transit: bool = False,
    planning_session: SafeCameraRoutePlanningSession | None = None,
    route_planner=None,
) -> SafeCameraRoute:
    """Plan one observation-backed whole-arm route through the shared seam.

    Inputs / 输入:
        Current robot state, a desired camera joint pose, fused RGB-D scan,
        workspace coverage, and an explicit route policy.
    Outputs / 输出:
        ``SafeCameraRoute``. No MuJoCo command is issued by this function. An
        optional observation-local planning session reuses exact audit results
        without changing route order or collision semantics. The caller must
        replace that session after every new RGB-D capture.
        输出安全相机路线且不发出 MuJoCo 指令。可选的观测级规划会话仅复用
        完全相同的审计结果；每次新增 RGB-D 采图后，调用方必须更换会话。

    Workspace-frontier and target-directed NBV call this same interface, so a
    target view cannot bypass the pad and known-free checks used by the global
    survey. 工作区与目标导向 NBV 共用此接口，目标视角不能绕过全局扫描使用
    的 pad、整机占用和已知自由空间检查。
    """

    session = planning_session or SafeCameraRoutePlanningSession.create(
        mujoco,
        model,
        scan,
        state,
    )
    session.validate(model, scan, state)
    qposes, mode, cost, rejections, warnings = _select_safe_workspace_route(
        mujoco,
        model,
        data,
        target_qpose,
        scan,
        state,
        route_policy=route_policy,
        endpoint_validator=endpoint_validator,
        edge_check_cache=session.edge_check_cache,
        cache_stats=session.cache_stats,
        path_audit_workspace=session.path_audit_workspace,
        verified_route_prefixes=verified_route_prefixes,
        prefer_transit=prefer_transit,
        route_planner=route_planner,
    )
    return SafeCameraRoute(
        qposes=tuple(qposes or ()),
        mode=mode,
        cost=float(cost),
        rejections=tuple(rejections),
        warnings=tuple(warnings),
    )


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
                edge_support = float(frontier.rgbd_edge_support_cells)
                coarse = (
                    float(len(frontier.cells))
                    + 0.2 * float(len(frontier.boundary_cells))
                    + float(cfg.GLOBAL_VIEW_EDGE_CONTINUATION_SCORE_WEIGHT) * edge_support
                )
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
    # Keep the wrist camera pitched toward the workplane. The previous negative
    # shoulder/elbow offsets raised the arm but rotated the optical axis above
    # the platform, so candidates gained a few edge cells while looking at air.
    # 保持腕部相机朝向台面。旧的负肩/肘偏移虽然抬高了机械臂，却会把主光轴
    # 转到平台上方，形成“画面边缘有少量台面、中心在看空气”的假收益。
    # Generic camera-bearing posture basis. These are not an ordered scan list:
    # frontier geometry still chooses pan and predicted RGB-D gain ranks every
    # resulting pose. Negative shoulder / positive elbow postures keep the root
    # above clutter; the old all-positive family lowered it through obstacles.
    # 通用相机臂形基底，不是固定扫描顺序。frontier 决定 pan，实时预测收益
    # 决定最终视角。负肩/正肘组合让夹爪根部保持在障碍上方；旧的全正偏移
    # 会使根部下降并扫过障碍。
    postures = (
        (-0.25, 0.47, 0.20, 1.20),
        (-0.25, 0.47, 0.20, -1.20),
        (-0.15, 0.18, -0.03, 0.00),
        (-0.25, 0.45, -0.55, 0.00),
        (-0.55, 0.65, -0.75, 0.00),
        (-0.50, 0.80, -0.85, 0.00),
        (-0.20, 0.35, -0.35, 0.35),
        (-0.20, 0.35, -0.35, -0.35),
        (-0.35, 0.55, -0.65, 0.75),
        (-0.35, 0.55, -0.65, -0.75),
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
        # Interleave bearing before exhausting posture variants. With the old
        # pan-outer ordering, the global candidate cap admitted only pan=0 and
        # silently discarded the actual frontier-bearing poses.
        # 先覆盖不同方位，再扩展臂形。旧的 pan 外层循环会让候选上限全部被
        # pan=0 占满，真正朝向 frontier 的姿态反而从未进入安全检查。
        for posture_index, (shoulder, elbow, wrist, roll) in enumerate(postures):
            for pan_index, pan_value in enumerate(pan_values):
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


def _frontier_tangent_look_targets(
    frontier: WorkspaceFrontier,
) -> tuple[tuple[str, np.ndarray], ...]:
    """Return centre and side-looking targets derived from one live frontier.

    The two side targets move along the frontier tangent, not toward a named
    scene location. They let a wrist camera inspect a platform continuation
    from either side of an observed blocker while preserving the same online
    occupancy, visibility, whole-arm, fingertip and pad checks.

    中文：返回 frontier 中心及其左右切向观察点。所有点只由当前 RGB-D
    frontier 计算，用于从障碍两侧查看平台延续区，不是预设扫描姿态。
    """

    known = np.asarray(frontier.known_side_direction, dtype=np.float64)
    known /= max(float(np.linalg.norm(known)), 1e-9)
    tangent = np.array([-known[1], known[0]], dtype=np.float64)
    offset = max(2.0 * float(frontier.area / max(len(frontier.cells), 1)) ** 0.5, 0.020)
    return (
        ("center", np.asarray(frontier.center_xy, dtype=np.float64)),
        ("tangent_left", np.asarray(frontier.center_xy, dtype=np.float64) + tangent * offset),
        ("tangent_right", np.asarray(frontier.center_xy, dtype=np.float64) - tangent * offset),
    )


def _observation_constrained_joint_candidates(
    mujoco,
    model,
    data,
    camera_id: int,
    state: WorkspaceCoverageState,
    *,
    anchor_qposes: Sequence[np.ndarray] = (),
) -> list[tuple[str, WorkspaceFrontier, np.ndarray]]:
    """Sample a 5-DOF wrist-camera observation manifold in joint space.

    Inputs / 输入:
        Current robot state, unresolved RGB-D frontiers, and optional endpoints
        of previously executed safe scan routes. Object-pose truth and case
        names are never read.
        当前机器人状态、未解释 RGB-D frontier，以及可选的历史已验证
        安全扫描节点。不读取物体位姿真值或场景名称。

    Outputs / 输出:
        Deterministic candidate qposes. Each pose aligns the camera optical axis
        toward one live frontier while leaving camera position and roll to the
        five-joint kinematics. The caller must still check image value, complete
        arm/pad collision, known-free motion, and route feasibility.
        可复现的关节候选。每个候选只将相机光轴对准实时 frontier，
        相机位置和绕光轴旋转交给五自由度运动学决定。调用者仍须
        检查图像收益、整机/夹垫碰撞、已知自由空间与完整路线。

    The seed family is deliberately small: centre, pan alternatives, wrist-roll
    alternatives, and two coupled arm-shape alternatives. Look-at IK constrains
    only optical-axis direction; it does not impose a generally infeasible 6-D
    camera pose on SO-101.

    种子组故意保持小型：原位、pan 两侧、腕部 roll 两侧，以及两个
    联动臂形。look-at IK 只约束光轴方向，不会向 SO-101 强加通常
    不可达的完整 6D 相机位姿。
    """

    current = np.asarray(data.qpos[:6], dtype=np.float64).copy()
    maximum_anchors = max(1, int(cfg.GLOBAL_VIEW_OBSERVATION_JOINT_MAX_ANCHORS))
    anchors: list[np.ndarray] = []
    for raw_anchor in (current, *anchor_qposes):
        anchor = np.asarray(raw_anchor, dtype=np.float64).reshape(-1)[:6].copy()
        if any(np.allclose(anchor[:5], old[:5], atol=1e-5) for old in anchors):
            continue
        anchors.append(anchor)
        if len(anchors) >= maximum_anchors:
            break

    step = max(float(cfg.GLOBAL_VIEW_OBSERVATION_JOINT_SEED_STEP), 1e-3)
    radius = max(float(cfg.GLOBAL_VIEW_OBSERVATION_JOINT_RADIUS), step)
    seed_directions = (
        np.zeros(5, dtype=np.float64),
        np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([-1.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, 0.0, 0.0, -1.0]),
        np.array([0.0, 0.55, -0.75, 0.55, 0.0]),
        np.array([0.0, -0.55, 0.75, -0.55, 0.0]),
    )
    lower = np.asarray(model.jnt_range[:6, 0], dtype=np.float64)
    upper = np.asarray(model.jnt_range[:6, 1], dtype=np.float64)
    frontiers = state.frontiers[: max(1, int(cfg.GLOBAL_CANDIDATE_MAX_FRONTIERS))]
    candidates: list[tuple[str, WorkspaceFrontier, np.ndarray]] = []
    for anchor_index, anchor in enumerate(anchors):
        anchor_signature = "_".join(
            f"{int(round(value * 10.0)):+03d}" for value in anchor[:5]
        )
        for frontier in frontiers:
            look_at = np.array(
                [frontier.center_xy[0], frontier.center_xy[1], float(cfg.PLAT_TOP)],
                dtype=np.float64,
            )
            for seed_index, direction in enumerate(seed_directions):
                seed = anchor.copy()
                seed[:5] += step * direction
                seed = np.clip(seed, lower, upper)
                refined, _ = active_view_planning.camera_look_at_ik(
                    mujoco,
                    model,
                    data,
                    int(camera_id),
                    look_at,
                    seed,
                    iters=36,
                )
                delta = np.asarray(refined, dtype=np.float64) - anchor
                maximum_delta = float(np.max(np.abs(delta[:5])))
                if maximum_delta > radius:
                    delta[:5] *= radius / maximum_delta
                delta[5] = 0.0
                qpose = np.clip(anchor + delta, lower, upper)
                if np.allclose(qpose[:5], anchor[:5], atol=1e-6):
                    continue
                candidates.append(
                    (
                        (
                            f"nbv_workspace_{frontier.frontier_id}"
                            f"_observation_joint_a{anchor_index}_s{seed_index}"
                            f"_node_{anchor_signature}"
                        ),
                        frontier,
                        qpose,
                    )
                )
    unique, _ = _deduplicate_joint_candidates(candidates)
    return unique


def _deduplicate_joint_candidates(
    candidates: list[tuple[str, WorkspaceFrontier, np.ndarray]],
    *,
    resolution: float = 1e-4,
) -> tuple[list[tuple[str, WorkspaceFrontier, np.ndarray]], int]:
    """Keep the first candidate for each effective five-joint pose.

    Inputs / 输入:
        Ordered candidate records and the joint-space signature resolution.
    Output / 输出:
        Stable unique candidates and the number removed before route checks.
        稳定去重后的候选及进入路线检查前删除的重复数量。
    """

    step = max(float(resolution), 1e-9)
    seen: set[tuple[int, ...]] = set()
    unique: list[tuple[str, WorkspaceFrontier, np.ndarray]] = []
    for item in candidates:
        qpose = np.asarray(item[2], dtype=np.float64)
        signature = tuple(np.rint(qpose[:5] / step).astype(np.int64).tolist())
        if signature in seen:
            continue
        seen.add(signature)
        unique.append(item)
    return unique, len(candidates) - len(unique)


def _local_roadmap_joint_candidates(
    model,
    data,
    state: WorkspaceCoverageState,
    *,
    mujoco=None,
    camera_id: int | None = None,
) -> list[tuple[str, WorkspaceFrontier, np.ndarray]]:
    """Expand the currently verified-safe configuration by one local step.

    Inputs / 输入:
        Current measured robot qpose and live RGB-D frontier state. Optional
        MuJoCo/camera handles enable a bounded frontier look-at correction.
    Outputs / 输出:
        Deterministic neighbouring qposes paired with the frontier they may
        explain. The caller still performs whole-arm/pad collision, known-free,
        framing, line-of-sight, and information-gain checks.

    This is the sensor-roadmap expansion step: it samples a small coordinate
    basis around the current safe node instead of inventing another distant
    camera endpoint. It contains no case names or object-pose truth.

    这是传感路线图的局部扩展：围绕当前安全节点沿关节坐标基小步采样，而
    不是再生成一个遥远终点。可选的 MuJoCo/相机句柄用于让五个
    关节朝实时 frontier 联动；函数不读取场景名或物体位姿真值。
    """

    current = np.asarray(data.qpos[:6], dtype=np.float64).copy()
    configured_steps = tuple(
        float(step)
        for step in getattr(
            cfg,
            "SAFE_ROADMAP_LOCAL_JOINT_STEPS",
            (cfg.SAFE_ROADMAP_LOCAL_JOINT_STEP,),
        )
        if float(step) > 0.0
    )
    joint_steps = configured_steps or (max(float(cfg.SAFE_ROADMAP_LOCAL_JOINT_STEP), 1e-3),)
    roll_ratio = float(cfg.SAFE_ROADMAP_LOCAL_ROLL_STEP) / max(
        float(cfg.SAFE_ROADMAP_LOCAL_JOINT_STEP),
        1e-3,
    )

    # Each scale receives the same deterministic basis. Families are interleaved
    # below, so the global cap cannot silently keep only the smallest or largest
    # step. ``align_frontier`` entries couple pan/shoulder/elbow/wrist and then
    # replace pan with a bounded turn toward the live frontier bearing.
    # 每个尺度使用同一组可复现基向量，再轮询合并，避免全局上限只留下
    # 某一种步长。带 ``align_frontier`` 的样本联动 pan/肩/肘/腕，
    # pan 还会被当前 frontier 的实时方位限幅修正。
    seed_values = np.rint(current[:5] * 1000.0).astype(np.int64)
    seed = int(np.bitwise_xor.reduce(seed_values.astype(np.uint64))) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    random_basis: list[np.ndarray] = []
    for _ in range(max(0, int(cfg.SAFE_ROADMAP_LOCAL_COMBINATION_SAMPLES))):
        raw = rng.uniform(-1.0, 1.0, size=5)
        raw /= max(float(np.max(np.abs(raw))), 1e-9)
        random_basis.append(raw)

    per_scale: dict[float, dict[str, list[tuple[np.ndarray, bool, float]]]] = {}
    for regular_step in joint_steps:
        roll_step = regular_step * roll_ratio
        coordinate_family: list[tuple[np.ndarray, bool, float]] = []
        for joint_index in range(5):
            step = roll_step if joint_index == 4 else regular_step
            for sign in (-1.0, 1.0):
                delta = np.zeros(6, dtype=np.float64)
                delta[joint_index] = sign * step
                coordinate_family.append((delta, False, regular_step))
        coupled_family: list[tuple[np.ndarray, bool, float]] = []
        for shoulder_sign in (-1.0, 1.0):
            for roll_sign in (-1.0, 1.0):
                delta = np.zeros(6, dtype=np.float64)
                delta[1:4] = regular_step * np.array(
                    [0.35 * shoulder_sign, -0.45 * shoulder_sign, 0.55 * shoulder_sign],
                    dtype=np.float64,
                )
                delta[4] = roll_sign * 0.35 * roll_step
                coupled_family.append((delta, True, regular_step))
        random_family: list[tuple[np.ndarray, bool, float]] = []
        for raw in random_basis:
            delta = np.zeros(6, dtype=np.float64)
            delta[:4] = raw[:4] * regular_step
            delta[4] = raw[4] * roll_step
            random_family.append((delta, False, regular_step))
        per_scale[regular_step] = {
            "coordinate": coordinate_family,
            "coupled": coupled_family,
            "random": random_family,
        }

    # Preserve the proven 0.10-rad coordinate/diagonal neighbourhood first,
    # then reserve explicit slots for the new short and medium scales plus
    # frontier-aligned coupled motion.  A simple round-robin placed only
    # coordinate/coupled samples inside the 24-candidate cap and accidentally
    # removed the useful deterministic diagonal family.
    # 先保留已验证的 0.10 rad 单关节与对角线邻域，再为新的
    # 短、中步长及 frontier 联动候选预留位置。旧的简单轮询
    # 会让 24 个候选全被单关节/联动占满，反而丢掉有用的对角线。
    largest_step = max(per_scale)
    directions: list[tuple[np.ndarray, bool, float]] = []
    directions.extend(per_scale[largest_step]["coordinate"])
    directions.extend(per_scale[largest_step]["random"][:8])
    directions.extend(per_scale[largest_step]["coupled"][:2])
    for regular_step in sorted(per_scale):
        if regular_step == largest_step:
            continue
        directions.extend(per_scale[regular_step]["coordinate"][:1])
        directions.extend(per_scale[regular_step]["coupled"][:1])
    directions.extend(per_scale[largest_step]["random"][8:])
    directions.extend(per_scale[largest_step]["coupled"][2:])
    for regular_step in sorted(per_scale):
        if regular_step == largest_step:
            continue
        directions.extend(per_scale[regular_step]["random"])
        directions.extend(per_scale[regular_step]["coordinate"][1:])
        directions.extend(per_scale[regular_step]["coupled"][1:])

    candidates: list[tuple[str, WorkspaceFrontier, np.ndarray]] = []
    tangent_candidates: list[tuple[str, WorkspaceFrontier, np.ndarray]] = []
    frontiers = state.frontiers[: max(1, int(cfg.GLOBAL_CANDIDATE_MAX_FRONTIERS))]
    node_signature = "_".join(
        f"{int(round(value * 10.0)):+03d}" for value in current[:5]
    )
    if mujoco is not None and camera_id is not None and int(camera_id) >= 0:
        # Correct the camera gaze with the real wrist-camera Jacobian, then
        # clamp the coupled five-joint result to each local roadmap radius.
        # The normal occupancy and route checks remain authoritative.
        # 用真实腕部相机 Jacobian 校正视线，再把五关节联动结果
        # 限制在每个局部路网半径内；占用和路线守卫仍是最终依据。
        ordered_steps = sorted(joint_steps, reverse=True)
        largest_gaze_step = ordered_steps[0]
        for regular_step in ordered_steps:
            for frontier in frontiers:
                look_targets = _frontier_tangent_look_targets(frontier)
                if regular_step != largest_gaze_step:
                    look_targets = look_targets[:1]
                for look_mode, look_xy in look_targets:
                    look_at = np.array(
                        [look_xy[0], look_xy[1], float(cfg.PLAT_TOP)],
                        dtype=np.float64,
                    )
                    refined, _ = active_view_planning.camera_look_at_ik(
                        mujoco,
                        model,
                        data,
                        int(camera_id),
                        look_at,
                        current,
                        iters=36,
                    )
                    delta = np.asarray(refined, dtype=np.float64) - current
                    maximum = float(np.max(np.abs(delta[:5])))
                    if maximum <= 1e-9:
                        continue
                    delta[:5] *= min(1.0, regular_step / maximum)
                    delta[5] = 0.0
                    qpose = np.clip(
                        current + delta,
                        model.jnt_range[:6, 0],
                        model.jnt_range[:6, 1],
                    )
                    destination = (
                        (
                            (
                                f"nbv_workspace_{frontier.frontier_id}"
                                f"_roadmap_local_gaze_{look_mode}_step_"
                                f"{int(round(1000.0 * regular_step)):03d}"
                                f"_node_{node_signature}"
                            ),
                            frontier,
                            qpose,
                        )
                    )
                    if look_mode.startswith("tangent_"):
                        tangent_candidates.append(destination)
                    else:
                        candidates.append(destination)
    base_xy = np.array([cfg.PLATFORM_X_RANGE[0] - 0.10, 0.0], dtype=np.float64)
    for direction_index, (delta, align_frontier, regular_step) in enumerate(directions):
        for frontier in frontiers:
            qpose = current + delta
            if align_frontier:
                bearing = frontier.center_xy - base_xy
                desired_pan = float(
                    np.clip(-np.arctan2(bearing[1], bearing[0]), -1.0, 1.0)
                )
                qpose[0] = current[0] + float(
                    np.clip(desired_pan - current[0], -regular_step, regular_step)
                )
            qpose = np.clip(qpose, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
            if np.allclose(qpose[:5], current[:5], atol=1e-9):
                continue
            candidates.append(
                (
                    (
                            f"nbv_workspace_{frontier.frontier_id}"
                            f"_roadmap_local_{direction_index:02d}"
                            f"_step_{int(round(1000.0 * regular_step)):03d}"
                            f"_node_{node_signature}"
                    ),
                    frontier,
                    qpose,
                )
            )
    # ``direction`` is the outer loop, so candidates are already interleaved
    # across frontiers and one large frontier cannot consume the entire budget.
    # ``direction`` 位于外层，天然在不同 frontier 间轮询，最大 frontier
    # 不会独占全部检查预算。
    normal_limit = max(1, int(cfg.GLOBAL_CANDIDATE_MAX_IK))
    normal, _ = _deduplicate_joint_candidates(candidates)
    tangents, _ = _deduplicate_joint_candidates(tangent_candidates)
    tangent_limit = 2 * max(1, len(frontiers))
    return [*normal[:normal_limit], *tangents[:tangent_limit]]


def _workspace_view_priority_cells(state: WorkspaceCoverageState) -> set[int]:
    """Return cells that may contribute to the next workspace observation.

    Target-sized unknown regions remain important, but they must not hide an
    unfinished platform edge from the global survey. Once the platform boundary
    is complete or conservatively inferred, ranking returns to the original
    target-guided priority set.

    目标尺寸未知区仍是重要收益，但在平台边界未闭合时不能遮蔽开放边界。
    边界完整或已可靠推测后，排序恢复原有的目标导向优先集合。
    """

    relevant = set(state.search_priority_cells)
    boundary_ready = bool(
        state.platform_boundary_complete or state.platform_boundary_inferred
    )
    if not boundary_ready:
        relevant.update(state.open_workplane_boundary_cells)
    return relevant or set(state.unknown_cells)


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
    return {
        int(index) for index in np.flatnonzero(mask)
    } & _workspace_view_priority_cells(state)


def _repeat_distance_for_candidate(name: str) -> float:
    """Return the view-history distance appropriate for one candidate family.

    Inputs / 输入:
        Candidate name, including the encoded local-roadmap step when present.
        候选名称；局部路网名称中包含步长编码。
    Outputs / 输出:
        Joint-space distance below which the endpoint is considered a repeat.
        低于该关节空间距离时将终点视为重复。

    Local roadmap nodes are intermediate exploration states, so their repeat
    gate must be smaller than their own 0.04/0.07-rad expansion.  Completed
    camera views still use the normal global gate everywhere else.
    局部路网节点是探索中间态，其重复门限必须小于自身
    0.04/0.07 rad 步长；其他完整视角仍使用全局门限。
    """

    default = float(cfg.GLOBAL_VIEW_REPEAT_JOINT_DISTANCE)
    marker = "_roadmap_local_"
    step_marker = "_step_"
    if marker not in name or step_marker not in name:
        return default
    encoded = name.split(step_marker, 1)[1].split("_", 1)[0]
    try:
        step = float(int(encoded)) / 1000.0
    except ValueError:
        return default
    return min(default, max(0.5 * step, 1e-3))


def workspace_view_framing_reason(
    camera_position: np.ndarray,
    camera_matrix: np.ndarray,
    frontier_xy: np.ndarray,
) -> str | None:
    """Reject workspace views whose useful geometry sits only at image edges.

    English contract:
        Inputs: measured candidate camera pose and the selected frontier centre.
        Output: ``None`` when the camera optical axis reaches the platform and
        the frontier projects into the central image region; otherwise a stable
        rejection reason. Side effects: none.

    中文契约：
        输入：候选相机的实际位姿与当前未知区域中心。
        输出：主光轴落在平台附近且未知区域位于画面中央时返回 ``None``；
        否则返回稳定的拒绝原因。副作用：无。

    MuJoCo cameras look along local ``-Z``. This check uses the solved camera
    orientation rather than the requested look-at pose, so IK orientation error
    cannot turn an apparently useful candidate into an upward-looking scan.

    MuJoCo 相机沿局部 ``-Z`` 观察。本检查使用 IK 解算后的真实相机姿态，
    而不是请求的 look-at，因此姿态误差不能让候选悄悄抬头看空气。
    """

    position = np.asarray(camera_position, dtype=np.float64)
    rotation = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    frontier = np.asarray(frontier_xy, dtype=np.float64)
    optical_axis = -rotation[:, 2]
    minimum_downward = max(
        float(cfg.GLOBAL_VIEW_MIN_DOWNWARD_AXIS_COMPONENT),
        0.0,
    )
    if float(optical_axis[2]) > -minimum_downward:
        return "optical_axis_not_downward"

    plane_delta = float(cfg.PLAT_TOP) - float(position[2])
    distance = plane_delta / float(optical_axis[2])
    if distance <= 0.0:
        return "optical_axis_misses_workplane"
    axis_hit = position + distance * optical_axis
    margin = max(float(cfg.GLOBAL_VIEW_PLATFORM_FRAMING_MARGIN), 0.0)
    if not (
        float(cfg.PLATFORM_X_RANGE[0]) - margin
        <= float(axis_hit[0])
        <= float(cfg.PLATFORM_X_RANGE[1]) + margin
        and float(cfg.PLATFORM_Y_RANGE[0]) - margin
        <= float(axis_hit[1])
        <= float(cfg.PLATFORM_Y_RANGE[1]) + margin
    ):
        return "optical_axis_misses_platform"

    frontier_world = np.array(
        [float(frontier[0]), float(frontier[1]), float(cfg.PLAT_TOP)],
        dtype=np.float64,
    )
    local = (frontier_world - position) @ rotation
    depth = -float(local[2])
    if depth <= 1e-6:
        return "frontier_behind_camera"
    fovy = np.deg2rad(float(cfg.ENVIRONMENT_SCAN_FOVY))
    focal = 0.5 * float(cfg.RGBD_HEIGHT) / np.tan(fovy / 2.0)
    x_px = float(local[0]) / depth * focal + float(cfg.RGBD_WIDTH) / 2.0
    y_px = -float(local[1]) / depth * focal + float(cfg.RGBD_HEIGHT) / 2.0
    x_offset = abs(x_px - float(cfg.RGBD_WIDTH) / 2.0) / max(
        float(cfg.RGBD_WIDTH) / 2.0,
        1.0,
    )
    y_offset = abs(y_px - float(cfg.RGBD_HEIGHT) / 2.0) / max(
        float(cfg.RGBD_HEIGHT) / 2.0,
        1.0,
    )
    maximum_offset = float(cfg.GLOBAL_VIEW_FRONTIER_MAX_NORMALIZED_IMAGE_OFFSET)
    if max(x_offset, y_offset) > maximum_offset:
        return "frontier_outside_central_image"
    return None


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
    *,
    route_policy: str = "compatibility",
    verified_route_prefixes: Sequence[Sequence[np.ndarray]] = (),
    observed_qposes: Sequence[np.ndarray] | None = None,
    route_planner=None,
    planning_session: SafeCameraRoutePlanningSession | None = None,
) -> WorkspaceViewDecision:
    """Generate, guard, and rank one online workspace NBV action.

    ``planning_session`` may be reused only while ``scan`` and ``state`` are
    the same observation-owned objects. It removes repeated pure planning work
    during no-capture roadmap backtracking and never changes the candidate set,
    ranking, route policy, or collision rules. 新 RGB-D 采图后必须更换会话；
    该参数只删除无采图回溯中的重复纯计算，不改变候选、排序或安全规则。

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
    watchdog_seconds = max(
        float(cfg.GLOBAL_VIEW_PLANNING_WATCHDOG_SECONDS),
        0.0,
    )
    cartesian_candidate_budget = max(
        int(cfg.GLOBAL_VIEW_CARTESIAN_CANDIDATE_BUDGET),
        0,
    )
    joint_candidate_budget = max(
        int(cfg.GLOBAL_VIEW_JOINT_CANDIDATE_BUDGET),
        0,
    )
    cartesian_route_audit_budget = max(
        int(cfg.GLOBAL_VIEW_CARTESIAN_ROUTE_AUDIT_BUDGET),
        0,
    )
    joint_route_audit_budget = max(
        int(cfg.GLOBAL_VIEW_JOINT_ROUTE_AUDIT_BUDGET),
        0,
    )
    watchdog_triggered = False
    cartesian_candidates_tested = 0
    joint_candidates_tested = 0
    cartesian_route_audits = 0
    joint_route_audits = 0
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
    total_cells = max(1, len(_workspace_view_priority_cells(state)))
    seeds = (
        np.asarray(data.qpos[:6], dtype=np.float64),
        np.asarray(robot_observation.HOME, dtype=np.float64),
    )
    # IK, FK/visibility, point-index, and route-edge caches may span roadmap
    # backtracking only when the caller retains the exact scan/state objects.
    # Route-result ranking remains decision-local because the measured start
    # qpose and verified roadmap prefixes may change between decisions.
    # 只有调用方保留完全相同的扫描和覆盖对象时，IK、FK/可见性、点索引和
    # 路线边缓存才可跨回溯复用。路线结果排名仍属于单次决策，因为实测起点
    # 和已验证路线前缀可能变化。
    if planning_session is not None:
        planning_session.validate(model, scan, state)
        ik_cache = planning_session.ik_cache
        visibility_cache = planning_session.visibility_cache
        route_edge_cache = planning_session.edge_check_cache
        path_audit_workspace = planning_session.path_audit_workspace
    else:
        ik_cache = {}
        visibility_cache = {}
        route_edge_cache = {}
        path_audit_workspace = observed_path_safety.PathAuditWorkspace.create(
            mujoco,
            model,
            scene_epoch=int(state.scene_epoch),
        )
    route_cache: dict[
        tuple[object, ...],
        tuple[
            tuple[np.ndarray, ...] | None,
            str | None,
            float,
            list[dict[str, object]],
            tuple[dict[str, object], ...],
        ],
    ] = {}
    cache_hits = {"ik": 0, "route": 0, "visibility": 0}

    def vector_key(*values: np.ndarray) -> tuple[float, ...]:
        """Build a stable per-decision key from floating-point vectors.

        English: inputs are numeric vectors; output is a rounded immutable key.
        中文：输入数值向量，输出经舍入后的不可变键，无副作用。
        """

        return tuple(
            float(item)
            for value in values
            for item in np.round(np.asarray(value, dtype=np.float64), 8).reshape(-1)
        )

    def cached_camera_pose_ik(
        camera_position: np.ndarray,
        look_at: np.ndarray,
        seed: np.ndarray,
    ) -> tuple[np.ndarray, float, float]:
        """Return one IK result without solving an identical task twice.

        输入相机位置、注视点和种子关节；输出与原 IK 完全相同的结果。
        """

        key = vector_key(camera_position, look_at, seed)
        if key in ik_cache:
            cache_hits["ik"] += 1
            return ik_cache[key]
        result = active_view_planning.camera_pose_ik(
            mujoco,
            model,
            data,
            camera_id,
            camera_position,
            look_at,
            seed,
            iters=180,
        )
        ik_cache[key] = result
        return result

    def cached_visibility(
        qpose: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, tuple[str | None, ...], frozenset[int]]:
        """Cache FK, framing, frustum, and LOS for one endpoint qpose.

        输入候选终点关节位姿；输出相机位姿、各 frontier 取景结果和
        LOS 后可见网格。只读当前次决策的占用状态。
        """

        key = vector_key(qpose)
        if key in visibility_cache:
            cache_hits["visibility"] += 1
            return visibility_cache[key]
        scratch = path_audit_workspace.forward_pose(mujoco, model, qpose)
        camera_position = scratch.cam_xpos[camera_id].copy()
        camera_matrix = scratch.cam_xmat[camera_id].reshape(3, 3).copy()
        framing_reasons = tuple(
            workspace_view_framing_reason(
                camera_position,
                camera_matrix,
                item.center_xy,
            )
            for item in state.frontiers
        )
        visible_cells = frozenset(
            _visible_after_los(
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
        )
        result = (camera_position, camera_matrix, framing_reasons, visible_cells)
        visibility_cache[key] = result
        return result

    # Failed route endpoints remain useful for repeat suppression, but camera
    # diversity must be measured only against viewpoints that actually produced
    # RGB-D evidence.  The controller therefore supplies successful observation
    # qposes separately; compatibility callers fall back to ``visited_qposes``.
    # 失败端点仍用于抑制重复路线，但相机发散度只应和真正采集过 RGB-D 的
    # 视角比较。控制器会单独传入成功观察姿态，旧调用则回退到 visited_qposes。
    observation_history = tuple(
        np.asarray(qpose, dtype=np.float64)
        for qpose in (
            visited_qposes if observed_qposes is None else observed_qposes
        )
    )
    observed_camera_signatures: list[tuple[np.ndarray, np.ndarray]] = []
    for old_qpose in observation_history:
        old_pose = path_audit_workspace.forward_pose(mujoco, model, old_qpose)
        old_position = old_pose.cam_xpos[camera_id].copy()
        old_matrix = old_pose.cam_xmat[camera_id].reshape(3, 3).copy()
        old_axis = -np.asarray(old_matrix, dtype=np.float64).reshape(3, 3)[:, 2]
        old_axis /= max(float(np.linalg.norm(old_axis)), 1e-9)
        observed_camera_signatures.append((old_position, old_axis))

    narrow_view = bool(
        float(cfg.ENVIRONMENT_SCAN_FOVY)
        <= float(cfg.GLOBAL_VIEW_NARROW_FOVY_THRESHOLD)
    )
    all_frontier_cells = {
        cell for item in state.frontiers for cell in item.cells
    }

    def score_candidate(
        *,
        qpose: np.ndarray,
        camera_position: np.ndarray,
        camera_matrix: np.ndarray,
        visible_cells: frozenset[int],
        frontier: WorkspaceFrontier,
        route_cost: float,
        edge_support_ratio: float = 0.0,
    ) -> tuple[float, dict[str, float | int]]:
        """Score one safe endpoint with shared wide/narrow-view semantics.

        Inputs are already safety-checked endpoint geometry and predicted LOS
        cells.  The output contains the scalar rank plus JSON-ready evidence;
        this function never changes IK, collision, or route feasibility.

        输入均为已通过安全检查的终点几何和预测可见网格。输出为统一分数及
        可审计证据；本函数不改变 IK、碰撞或路线可行性。
        """

        expected_gain = float(len(visible_cells) / total_cells)
        frontier_visible = len(visible_cells & all_frontier_cells)
        selected_frontier_visible = len(visible_cells & frontier.cells)
        boundary_visible = len(visible_cells & frontier.boundary_cells)
        frontier_ratio = frontier_visible / max(1, len(all_frontier_cells))
        selected_frontier_ratio = selected_frontier_visible / max(
            1, len(frontier.cells)
        )
        boundary_ratio = boundary_visible / max(1, len(frontier.boundary_cells))
        confirmed_edge_revisit_ratio = _confirmed_edge_revisit_ratio(
            frontier.cells | frontier.boundary_cells,
            shape=state.shape,
            resolution=state.resolution,
            edge_lines=state.observed_platform_edge_lines,
        )
        current_qpose = np.asarray(data.qpos[:5], dtype=np.float64)
        joint_step_distance = float(np.linalg.norm(qpose[:5] - current_qpose))
        motion_cost = joint_step_distance / max(np.sqrt(5.0) * np.pi, 1e-6)
        history_joint_diversity = min(
            [
                float(np.linalg.norm(qpose[:5] - old[:5]))
                / max(np.sqrt(5.0) * np.pi, 1e-6)
                for old in observation_history
            ]
            or [1.0]
        )
        axis = -np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)[:, 2]
        axis /= max(float(np.linalg.norm(axis)), 1e-9)
        if observed_camera_signatures:
            position_diversity = min(
                float(np.linalg.norm(camera_position - old_position))
                for old_position, _ in observed_camera_signatures
            ) / max(
                float(cfg.GLOBAL_VIEW_NARROW_POSITION_DIVERSITY_REFERENCE),
                1e-6,
            )
            axis_diversity = min(
                float(
                    np.arccos(
                        np.clip(float(np.dot(axis, old_axis)), -1.0, 1.0)
                    )
                )
                for _, old_axis in observed_camera_signatures
            ) / max(
                np.deg2rad(float(cfg.GLOBAL_VIEW_NARROW_AXIS_DIVERSITY_DEGREES)),
                1e-6,
            )
            camera_diversity = 0.5 * min(position_diversity, 1.0) + 0.5 * min(
                axis_diversity, 1.0
            )
        else:
            camera_diversity = 1.0

        score = (
            expected_gain
            + 0.25 * frontier_ratio
            + 0.10 * history_joint_diversity
            + float(cfg.GLOBAL_VIEW_EDGE_CONTINUATION_SCORE_WEIGHT)
            * edge_support_ratio
            - 0.15 * motion_cost
            - float(cfg.GLOBAL_VIEW_ROUTE_COST_WEIGHT) * route_cost
            - float(cfg.GLOBAL_VIEW_CONFIRMED_EDGE_REVISIT_WEIGHT)
            * confirmed_edge_revisit_ratio
        )
        narrow_adjustment, small_step_penalty = _narrow_view_score_adjustment(
            visible_cell_count=len(visible_cells),
            boundary_ratio=boundary_ratio,
            selected_frontier_ratio=selected_frontier_ratio,
            camera_diversity=camera_diversity,
            joint_step_distance=joint_step_distance,
            enabled=narrow_view,
        )
        score += narrow_adjustment
        return float(score), {
            "expected_gain": expected_gain,
            "frontier_visible": frontier_visible,
            "selected_frontier_visible": selected_frontier_visible,
            "boundary_visible": boundary_visible,
            "motion_cost": motion_cost,
            "camera_diversity": camera_diversity,
            "joint_step_distance": joint_step_distance,
            "small_step_penalty": small_step_penalty,
            "confirmed_edge_revisit_ratio": confirmed_edge_revisit_ratio,
        }

    def workspace_endpoint_reason(
        qpose: np.ndarray,
        frontier: WorkspaceFrontier,
        *,
        allow_edge_continuation: bool,
    ) -> str | None:
        """Reject safe route endpoints that do not provide a useful image.

        安全路径不等于有用视角；这里在路由层返回前同时验证取景、
        frontier 可见性和正预期收益。
        """

        camera_position, camera_matrix, framing_reasons, visible_cells = (
            cached_visibility(qpose)
        )
        framing_reason = (
            None
            if any(reason is None for reason in framing_reasons)
            else workspace_view_framing_reason(
                camera_position,
                camera_matrix,
                frontier.center_xy,
            )
        )
        all_frontier_cells = {
            cell for item in state.frontiers for cell in item.cells
        }
        frontier_visible = len(visible_cells & all_frontier_cells)
        edge_step = bool(
            allow_edge_continuation
            and framing_reason == "optical_axis_misses_platform"
            and frontier.rgbd_edge_support_cells > 0
            and frontier_visible > 0
        )
        if framing_reason is not None and not edge_step:
            return framing_reason
        expected_gain = float(len(visible_cells) / total_cells)
        if expected_gain < float(cfg.GLOBAL_VIEW_MIN_EXPECTED_GAIN):
            return "expected_gain_below_threshold"
        return None

    def cached_safe_route(
        qpose: np.ndarray,
        frontier: WorkspaceFrontier,
        *,
        allow_edge_continuation: bool,
        preplanned_route_result=None,
    ):
        """Return a complete route audit cached within this decision only.

        输入终点、frontier 和边缘延续语义；输出原路线选择器的完整结果。
        """

        key = (
            route_policy,
            frontier.frontier_id,
            bool(allow_edge_continuation),
            *vector_key(np.asarray(data.qpos[:6], dtype=np.float64), qpose),
        )
        if key in route_cache:
            cache_hits["route"] += 1
            return route_cache[key]
        result = _select_safe_workspace_route(
            mujoco,
            model,
            data,
            qpose,
            scan,
            state,
            route_policy=route_policy,
            endpoint_validator=lambda endpoint: workspace_endpoint_reason(
                endpoint,
                frontier,
                allow_edge_continuation=allow_edge_continuation,
            ),
            edge_check_cache=route_edge_cache,
            cache_stats=cache_hits,
            path_audit_workspace=path_audit_workspace,
            verified_route_prefixes=verified_route_prefixes,
            route_planner=route_planner,
            preplanned_route_result=preplanned_route_result,
        )
        route_cache[key] = result
        return result

    def make_route_proposal(
        *,
        source: str,
        name: str,
        frontier: WorkspaceFrontier,
        qpose: np.ndarray,
        look_at: np.ndarray,
        position_error: float,
        angular_error: float,
        allow_edge_continuation: bool,
    ) -> _WorkspaceRouteProposal:
        """Build cheap endpoint evidence before any swept-route audit.

        Inputs are one IK-valid endpoint and its live RGB-D frontier. The output
        uses FK/frustum/LOS plus direct joint length only; it cannot authorize
        motion. 输入为一个 IK 可行终点及实时 frontier；输出只用
        FK/视锥/LOS 和直达关节长度排序，不具备动作授权能力。
        """

        camera_position, camera_matrix, _, visible_cells = cached_visibility(qpose)
        approximate_route_cost = _route_cost(
            np.asarray(data.qpos[:6], dtype=np.float64),
            (np.asarray(qpose, dtype=np.float64),),
        )
        edge_support_ratio = (
            float(frontier.rgbd_edge_support_cells)
            / max(1.0, float(len(frontier.boundary_cells)))
            if source == "joint"
            else 0.0
        )
        preliminary_score, _ = score_candidate(
            qpose=qpose,
            camera_position=camera_position,
            camera_matrix=camera_matrix,
            visible_cells=visible_cells,
            frontier=frontier,
            route_cost=approximate_route_cost,
            edge_support_ratio=edge_support_ratio,
        )
        return _WorkspaceRouteProposal(
            source=source,
            name=name,
            frontier=frontier,
            qpose=np.asarray(qpose, dtype=np.float64),
            look_at=np.asarray(look_at, dtype=np.float64),
            position_error=float(position_error),
            angular_error=float(angular_error),
            allow_edge_continuation=bool(allow_edge_continuation),
            preliminary_score=float(preliminary_score),
            endpoint_reason=workspace_endpoint_reason(
                qpose,
                frontier,
                allow_edge_continuation=allow_edge_continuation,
            ),
        )

    def audit_route_proposal(
        proposal: _WorkspaceRouteProposal,
        preplanned_route_result=None,
    ) -> None:
        """Run the unchanged exact route guard and append one safe candidate.

        输入短名单候选；仅当既有整机、pad、占用和已知自由空间
        检查全部通过时，才向 ``ranked`` 追加可执行视角。
        """

        nonlocal cartesian_route_audits, joint_route_audits
        if proposal.source == "cartesian":
            cartesian_route_audits += 1
        else:
            joint_route_audits += 1
        route_qposes, route_mode, route_cost, route_rejections, route_warnings = (
            cached_safe_route(
                proposal.qpose,
                proposal.frontier,
                allow_edge_continuation=proposal.allow_edge_continuation,
                preplanned_route_result=preplanned_route_result,
            )
        )
        rejected.extend(
            {
                "name": proposal.name,
                "qpos": np.round(proposal.qpose, 5).tolist(),
                **record,
            }
            for record in route_rejections
        )
        if route_qposes is None or route_mode is None:
            return
        effective_qpose = np.asarray(route_qposes[-1], dtype=np.float64)
        repeat_distance = (
            float(cfg.GLOBAL_VIEW_REPEAT_JOINT_DISTANCE)
            if proposal.source == "cartesian"
            else _repeat_distance_for_candidate(proposal.name)
        )
        if any(
            float(np.linalg.norm(effective_qpose[:5] - old[:5])) < repeat_distance
            for old in visited_qposes
        ):
            rejected.append({"name": proposal.name, "reason": "repeat_safe_prefix"})
            return
        candidate_name = proposal.name
        if route_mode.startswith("safe_prefix["):
            progress = next(
                (
                    float(record.get("route_progress", 0.0))
                    for record in route_warnings
                    if "route_progress" in record
                ),
                0.0,
            )
            candidate_name = (
                f"{proposal.name}__safe_prefix_{int(round(100.0 * progress)):02d}"
            )
        camera_position, camera_matrix, framing_reasons, visible_cells = (
            cached_visibility(effective_qpose)
        )
        framing_reason = (
            None
            if any(reason is None for reason in framing_reasons)
            else workspace_view_framing_reason(
                camera_position,
                camera_matrix,
                proposal.frontier.center_xy,
            )
        )
        frontier_visible = len(visible_cells & all_frontier_cells)
        local_edge_step = bool(
            proposal.allow_edge_continuation
            and framing_reason == "optical_axis_misses_platform"
            and proposal.frontier.rgbd_edge_support_cells > 0
            and frontier_visible > 0
        )
        if framing_reason is not None and not local_edge_step:
            rejected.append({"name": proposal.name, "reason": framing_reason})
            return
        expected_gain = float(len(visible_cells) / total_cells)
        if expected_gain < float(cfg.GLOBAL_VIEW_MIN_EXPECTED_GAIN):
            rejected.append(
                {"name": proposal.name, "reason": "expected_gain_below_threshold"}
            )
            return
        edge_support_ratio = (
            float(proposal.frontier.rgbd_edge_support_cells)
            / max(1.0, float(len(proposal.frontier.boundary_cells)))
            if proposal.source == "joint"
            else 0.0
        )
        score, score_evidence = score_candidate(
            qpose=effective_qpose,
            camera_position=camera_position,
            camera_matrix=camera_matrix,
            visible_cells=visible_cells,
            frontier=proposal.frontier,
            route_cost=route_cost,
            edge_support_ratio=edge_support_ratio,
        )
        if local_edge_step:
            route_warnings = tuple(route_warnings) + (
                {
                    "reason": "rgbd_edge_guided_local_step",
                    "framing_exception": framing_reason,
                    "rgbd_edge_support_cells": int(
                        proposal.frontier.rgbd_edge_support_cells
                    ),
                    "predicted_frontier_cells": int(frontier_visible),
                },
            )
        ranked.append(
            WorkspaceViewCandidate(
                name=candidate_name,
                qpos=effective_qpose,
                frontier_id=proposal.frontier.frontier_id,
                camera_position=camera_position,
                look_at=proposal.look_at,
                score=float(score),
                expected_gain=expected_gain,
                predicted_new_cells=frozenset(visible_cells),
                predicted_frontier_cells=int(score_evidence["frontier_visible"]),
                predicted_selected_frontier_cells=int(
                    score_evidence["selected_frontier_visible"]
                ),
                predicted_boundary_cells=int(score_evidence["boundary_visible"]),
                camera_diversity=float(score_evidence["camera_diversity"]),
                joint_step_distance=float(score_evidence["joint_step_distance"]),
                small_step_penalty=float(score_evidence["small_step_penalty"]),
                confirmed_edge_revisit_ratio=float(
                    score_evidence["confirmed_edge_revisit_ratio"]
                ),
                motion_cost=float(score_evidence["motion_cost"]),
                position_error=proposal.position_error,
                angular_error=proposal.angular_error,
                route_qposes=route_qposes,
                route_mode=route_mode,
                route_cost=route_cost,
                route_warnings=route_warnings,
            )
        )

    def audit_shortlist(
        proposals: Sequence[_WorkspaceRouteProposal],
        budget: int,
    ) -> None:
        """Audit a bounded shortlist and log every deferred endpoint.

        输入已评分候选和确定性工作预算；输出写入既有排名/拒绝审计。
        """

        shortlist = _shortlist_workspace_route_proposals(proposals, budget)
        audited_ids = {id(item) for item in shortlist}
        for proposal in proposals:
            if id(proposal) in audited_ids:
                continue
            rejected.append(
                {
                    "name": proposal.name,
                    "reason": "route_audit_budget",
                    "stage": "pre_route_shortlist",
                    "source": proposal.source,
                    "preliminary_score": proposal.preliminary_score,
                    "endpoint_reason": proposal.endpoint_reason,
                }
            )
        preplanned_results = None
        if route_planner is not None and hasattr(route_planner, "plan_many"):
            preplanned_results = route_planner.plan_many(
                np.asarray(data.qpos[:6], dtype=np.float64),
                tuple(proposal.qpose for proposal in shortlist),
                scan,
                state,
                tuple(
                    sorted(
                        {
                            int(cell)
                            for proposal in shortlist
                            for cell in proposal.frontier.cells
                        }
                    )
                ),
            )
            if len(preplanned_results) != len(shortlist):
                raise RuntimeError(
                    "external NBV route planner returned the wrong batch size"
                )
        for index, proposal in enumerate(shortlist):
            audit_route_proposal(
                proposal,
                None if preplanned_results is None else preplanned_results[index],
            )

    cartesian_proposals: list[_WorkspaceRouteProposal] = []
    cartesian_specs = _vantage_specs(state)
    for candidate_index, spec in enumerate(cartesian_specs):
        if candidate_index >= cartesian_candidate_budget:
            rejected.append(
                {"name": spec.name, "reason": "cartesian_candidate_budget"}
            )
            break
        if watchdog_seconds and time.monotonic() - started > watchdog_seconds:
            rejected.append({"name": spec.name, "reason": "planning_watchdog_timeout"})
            watchdog_triggered = True
            break
        cartesian_candidates_tested += 1
        if spec.name in visited_names:
            rejected.append({"name": spec.name, "reason": "visited_name"})
            continue
        solutions = [
            cached_camera_pose_ik(spec.camera_position, spec.look_at, seed)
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
        cartesian_proposals.append(
            make_route_proposal(
                source="cartesian",
                name=spec.name,
                frontier=spec.frontier,
                qpose=qpose,
                look_at=spec.look_at,
                position_error=position_error,
                angular_error=angular_error,
                allow_edge_continuation=False,
            )
        )
    if not watchdog_triggered:
        audit_shortlist(cartesian_proposals, cartesian_route_audit_budget)
    # A 5-DOF wrist camera cannot always realize an arbitrary Cartesian camera
    # pose while looking down at the platform. If that deep IK family yields no
    # safe action, evaluate a frontier-bearing joint family. It remains online:
    # frontier geometry chooses pan and real predicted coverage chooses the pose.
    if not watchdog_triggered and (route_policy == "safe_roadmap" or not ranked):
        joint_candidates: list[tuple[str, WorkspaceFrontier, np.ndarray]] = []
        tangent_joint_candidates: list[
            tuple[str, WorkspaceFrontier, np.ndarray]
        ] = []
        if route_policy == "safe_roadmap":
            # First sample the observation manifold around the current and
            # previously verified safe nodes. FK image checks are cheap, so
            # only their best useful endpoints consume expensive route audits.
            # 先在当前与历史已验证安全节点附近采样观察流形。FK 图像
            # 检查较便宜，只让其中高价值终点消耗昂贵路线审计。
            verified_anchors = tuple(
                np.asarray(prefix[-1], dtype=np.float64)
                for prefix in verified_route_prefixes
                if prefix
            )
            observation_candidates = _observation_constrained_joint_candidates(
                mujoco,
                model,
                data,
                camera_id,
                state,
                anchor_qposes=verified_anchors,
            )
            observation_ranked: list[
                tuple[float, str, WorkspaceFrontier, np.ndarray]
            ] = []
            for name, frontier, qpose in observation_candidates:
                if any(
                    float(np.linalg.norm(qpose[:5] - old[:5]))
                    < float(cfg.GLOBAL_VIEW_REPEAT_JOINT_DISTANCE)
                    for old in visited_qposes
                ):
                    rejected.append(
                        {
                            "name": name,
                            "reason": "repeat_qpose",
                            "stage": "observation_endpoint_prefilter",
                        }
                    )
                    continue
                endpoint_reason = workspace_endpoint_reason(
                    qpose,
                    frontier,
                    allow_edge_continuation=False,
                )
                if endpoint_reason is not None:
                    rejected.append(
                        {
                            "name": name,
                            "reason": endpoint_reason,
                            "stage": "observation_endpoint_prefilter",
                        }
                    )
                    continue
                camera_position, camera_matrix, _, visible_cells = cached_visibility(
                    qpose
                )
                endpoint_score, _ = score_candidate(
                    qpose=qpose,
                    camera_position=camera_position,
                    camera_matrix=camera_matrix,
                    visible_cells=visible_cells,
                    frontier=frontier,
                    route_cost=0.0,
                )
                observation_ranked.append(
                    (float(endpoint_score), name, frontier, qpose)
                )
            observation_ranked.sort(key=lambda item: (-item[0], item[1]))
            observation_limit = max(
                0,
                int(cfg.GLOBAL_VIEW_OBSERVATION_JOINT_ROUTE_BUDGET),
            )
            joint_candidates.extend(
                (name, frontier, qpose)
                for _, name, frontier, qpose in observation_ranked[
                    :observation_limit
                ]
            )
            local_candidates = _local_roadmap_joint_candidates(
                model,
                data,
                state,
                mujoco=mujoco,
                camera_id=camera_id,
            )
            joint_candidates.extend(
                item
                for item in local_candidates
                if "_gaze_tangent_" not in item[0]
            )
            tangent_joint_candidates.extend(
                item
                for item in local_candidates
                if "_gaze_tangent_" in item[0]
            )
        joint_candidates.extend(_frontier_joint_candidates(model, state))
        joint_candidates.extend(tangent_joint_candidates)
        # Tangent views are an explicit fallback after the historical work
        # budget, so they receive a small independent deterministic allowance.
        # 切向视角仅在原有候选后兜底，使用独立的小型确定性预算。
        joint_candidate_budget += len(tangent_joint_candidates)
        joint_candidates, duplicate_joint_candidates = _deduplicate_joint_candidates(
            joint_candidates
        )
        if duplicate_joint_candidates:
            rejected.append(
                {
                    "name": "joint_candidate_set",
                    "reason": "duplicate_candidate_qpose",
                    "count": duplicate_joint_candidates,
                    "stage": "pre_route_deduplication",
                }
            )
        joint_proposals: list[_WorkspaceRouteProposal] = []
        for candidate_index, (name, frontier, qpose) in enumerate(joint_candidates):
            if candidate_index >= joint_candidate_budget:
                rejected.append({"name": name, "reason": "joint_candidate_budget"})
                break
            if watchdog_seconds and time.monotonic() - started > watchdog_seconds:
                rejected.append({"name": name, "reason": "planning_watchdog_timeout"})
                watchdog_triggered = True
                break
            joint_candidates_tested += 1
            if name in visited_names:
                continue
            repeat_distance = _repeat_distance_for_candidate(name)
            if any(
                float(np.linalg.norm(qpose[:5] - old[:5]))
                < repeat_distance
                for old in visited_qposes
            ):
                rejected.append({"name": name, "reason": "repeat_qpose"})
                continue
            joint_proposals.append(
                make_route_proposal(
                    source="joint",
                    name=name,
                    frontier=frontier,
                    qpose=qpose,
                    look_at=np.array(
                        [
                            frontier.center_xy[0],
                            frontier.center_xy[1],
                            float(cfg.PLAT_TOP),
                        ],
                        dtype=np.float64,
                    ),
                    position_error=0.0,
                    angular_error=0.0,
                    allow_edge_continuation=(
                        route_policy == "safe_roadmap"
                        and "_roadmap_local_" in name
                    ),
                )
            )
        if not watchdog_triggered:
            audit_shortlist(joint_proposals, joint_route_audit_budget)
    elapsed = time.monotonic() - started
    if planning_session is not None:
        for cache_name in ("ik", "visibility", "route_edge"):
            planning_session.cache_stats[cache_name] = (
                planning_session.cache_stats.get(cache_name, 0)
                + cache_hits.get(cache_name, 0)
            )
    if watchdog_triggered:
        # A watchdog is an abnormal planner failure, not a smaller work budget.
        # Never rank a machine-speed-dependent prefix of the candidate set.
        # 看门狗是异常失败，不是缩小版工作预算；禁止用受机器
        # 速度影响的半截候选集作出视角决策。
        return WorkspaceViewDecision(
            selected=None,
            candidates=(),
            rejected=tuple(rejected),
            planning_time_s=float(elapsed),
            stop_reason="planning_watchdog_timeout",
            cartesian_candidates_tested=cartesian_candidates_tested,
            joint_candidates_tested=joint_candidates_tested,
            cartesian_route_audits=cartesian_route_audits,
            joint_route_audits=joint_route_audits,
            ik_cache_hits=cache_hits["ik"],
            route_cache_hits=(
                cache_hits["route"] + cache_hits.get("route_edge", 0)
            ),
            visibility_cache_hits=cache_hits["visibility"],
        )
    normal_ranked = [
        item for item in ranked if "_gaze_tangent_" not in item.name
    ]
    if normal_ranked:
        ranked = normal_ranked
    ranked.sort(key=lambda item: (-item.score, item.name))
    selected = ranked[0] if ranked else None
    return WorkspaceViewDecision(
        selected=selected,
        candidates=tuple(ranked),
        rejected=tuple(rejected),
        planning_time_s=float(elapsed),
        stop_reason="selected" if selected is not None else "no_safe_dynamic_candidate",
        cartesian_candidates_tested=cartesian_candidates_tested,
        joint_candidates_tested=joint_candidates_tested,
        cartesian_route_audits=cartesian_route_audits,
        joint_route_audits=joint_route_audits,
        ik_cache_hits=cache_hits["ik"],
        route_cache_hits=(
            cache_hits["route"] + cache_hits.get("route_edge", 0)
        ),
        visibility_cache_hits=cache_hits["visibility"],
    )
