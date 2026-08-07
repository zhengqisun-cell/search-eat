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

from dataclasses import dataclass, field
import time
from typing import Callable, Iterable

import numpy as np

import active_view_planning
import clutter_perception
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
    frontiers: tuple[WorkspaceFrontier, ...]
    successful_distinct_views: int
    open_workplane_boundary_cells: frozenset[int] = frozenset()
    target_detected: bool = False
    target_hypothesis_cells: frozenset[int] = frozenset()
    unattributed_target_hypothesis_cells: frozenset[int] = frozenset()
    unattributed_target_regions: int = 0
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
            "open_workplane_boundary_cells": len(
                self.open_workplane_boundary_cells
            ),
            "target_detected": self.target_detected,
            "target_hypothesis_cells": len(self.target_hypothesis_cells),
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
            "likely_occluders": [
                {"name": name, "hypothesis_cells": count}
                for name, count in self.likely_occluders
            ],
            "target_search_complete": self.target_search_complete,
            "target_search_reason": self.target_search_reason,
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
            open_boundary_cells=frozenset(
                set(self.open_boundary_cells) | boundaries
            ),
            source_view_names=frozenset(
                set(self.source_view_names) | source_names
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
        centers, _ = clutter_perception.workplane_grid()
        total = max(1, len(centers))
        merged["observed_plane_cells"] = observed
        merged["open_workplane_boundary_cells"] = (
            {
                int(cell)
                for cell in scan.get("open_workplane_boundary_cells", set())
            }
            | set(self.open_boundary_cells)
        )
        merged["persistent_accounted_workspace_cells"] = set(
            self.accounted_cells
        )
        merged["accounted_workspace_cells"] = accounted
        merged["unknown_workspace_cells"] = set(range(total)) - accounted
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
    total = max(1, shape[0] * shape[1])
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
    accounted = observed | footprints | persistent_accounted
    unknown = frozenset(set(range(total)) - set(accounted))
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
    frontier_cells = search_priority if target_guided_frontier else unknown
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
        frontiers=frontiers,
        successful_distinct_views=successful_views,
        open_workplane_boundary_cells=open_boundary,
        target_detected=target_detected,
        target_hypothesis_cells=hypotheses,
        unattributed_target_hypothesis_cells=unattributed,
        unattributed_target_regions=count_connected_regions(unattributed, shape),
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
            state.accounted_coverage_ratio >= float(accounted_coverage_goal)
            and state.successful_distinct_views >= int(minimum_distinct_views)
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
    routes: list[tuple[str, tuple[np.ndarray, ...]]] = [
        ("direct", (target,)),
        ("via_home", (home, target)),
        ("via_dynamic_high", (current_high, target_high, target)),
        (
            "via_home_dynamic_high",
            (home, home_high, target_high, target),
        ),
    ]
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


def _bounded_joint_route_search(
    model,
    start_qpose: np.ndarray,
    goal_qpose: np.ndarray,
    edge_is_safe: Callable[[np.ndarray, np.ndarray], bool],
    *,
    max_nodes: int = 180,
    max_step: float = 0.22,
) -> tuple[np.ndarray, ...] | None:
    """Search a short collision-free joint route without scene templates.

    English contract:
        Inputs are the current/goal six-joint poses, robot joint limits, and an
        observation-backed edge predicate. A deterministic goal-biased RRT
        explores only joint space; it never reads a case name or object pose.
        Output is a shortcut waypoint chain including start and goal, or
        ``None``. The function itself has no simulator side effects.

    中文契约：
        输入当前/目标六关节姿态、关节限位和由观测支撑的边安全
        函数。确定性、目标偏置的 RRT 只在关节空间搜索，不读取场景
        名或物体位姿。输出包含起点和终点的简化路点链，失败则
        返回 ``None``。函数本身不修改模拟器状态。
    """

    start = np.asarray(start_qpose, dtype=np.float64).reshape(-1)[:6].copy()
    goal = np.asarray(goal_qpose, dtype=np.float64).reshape(-1)[:6].copy()
    if edge_is_safe(start, goal):
        return (start, goal)

    lower = np.asarray(model.jnt_range[:5, 0], dtype=np.float64)
    upper = np.asarray(model.jnt_range[:5, 1], dtype=np.float64)
    # Derive the RNG seed from the request itself so repeated runs make the
    # same route decision without exposing scenario identity to the planner.
    # 从本次起终姿态生成随机种子，使同一请求可复现，且不引入场景身份。
    seed_values = np.rint(np.concatenate((start[:5], goal[:5])) * 1000.0).astype(np.int64)
    seed = int(np.bitwise_xor.reduce(seed_values.astype(np.uint64))) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    nodes: list[np.ndarray] = [start]
    parents: list[int] = [-1]

    for iteration in range(max(1, int(max_nodes))):
        if iteration % 8 == 0:
            sample = goal.copy()
        else:
            sample = goal.copy()
            sample[:5] = rng.uniform(lower, upper)
        distances = np.asarray(
            [np.linalg.norm(node[:5] - sample[:5]) for node in nodes],
            dtype=np.float64,
        )
        parent_index = int(np.argmin(distances))
        parent = nodes[parent_index]
        delta = sample - parent
        length = float(np.linalg.norm(delta[:5]))
        candidate = sample.copy()
        if length > float(max_step):
            candidate = parent + delta * (float(max_step) / length)
        candidate[:5] = np.clip(candidate[:5], lower, upper)
        candidate[5] = start[5]
        if not edge_is_safe(parent, candidate):
            continue
        nodes.append(candidate)
        parents.append(parent_index)
        new_index = len(nodes) - 1
        if (
            float(np.linalg.norm(candidate[:5] - goal[:5])) > 0.30
            or not edge_is_safe(candidate, goal)
        ):
            continue
        nodes.append(goal)
        parents.append(new_index)
        cursor = len(nodes) - 1
        reverse_path: list[np.ndarray] = []
        while cursor >= 0:
            reverse_path.append(nodes[cursor])
            cursor = parents[cursor]
        path = list(reversed(reverse_path))

        # Greedily remove unnecessary RRT vertices while retaining the same
        # collision predicate on every replacement edge.
        # 贪心删除不必要的 RRT 节点，每条替换边仍执行同一碰撞检查。
        shortcut = [path[0]]
        source = 0
        while source < len(path) - 1:
            destination = len(path) - 1
            while (
                destination > source + 1
                and not edge_is_safe(path[source], path[destination])
            ):
                destination -= 1
            shortcut.append(path[destination])
            source = destination
        return tuple(np.asarray(item, dtype=np.float64).copy() for item in shortcut)
    return None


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

    for route_mode, route_qposes in _workspace_route_candidates(
        model,
        current,
        target_qpose,
    ):
        chain = (current,) + route_qposes
        occupancy_check = observed_path_safety.check_observed_qpose_chain(
            mujoco,
            model,
            chain,
            scan.get("occupancies", {}).values(),
            margin=float(cfg.GLOBAL_VIEW_PATH_OCCUPANCY_MARGIN),
            ignored_robot_geoms=ignored,
        )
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
                        prefix_occupancy = observed_path_safety.check_observed_qpose_chain(
                            mujoco,
                            model,
                            prefix_chain,
                            scan.get("occupancies", {}).values(),
                            margin=float(cfg.GLOBAL_VIEW_PATH_OCCUPANCY_MARGIN),
                            ignored_robot_geoms=ignored,
                        )
                        prefix_known = observed_path_safety.check_known_free_qpose_chain(
                            mujoco,
                            model,
                            prefix_chain,
                            state.observed_plane_cells,
                            safe_z=float(cfg.GLOBAL_VIEW_DYNAMIC_UNKNOWN_PATH_SAFE_Z),
                            ignored_robot_geoms=ignored,
                        )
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
                            (warning,),
                        )
            continue
        unknown_check = observed_path_safety.check_known_free_qpose_chain(
            mujoco,
            model,
            chain,
            state.observed_plane_cells,
            safe_z=float(cfg.GLOBAL_VIEW_DYNAMIC_UNKNOWN_PATH_SAFE_Z),
            ignored_robot_geoms=ignored,
        )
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
                    prefix_occupancy = (
                        observed_path_safety.check_observed_qpose_chain(
                            mujoco,
                            model,
                            prefix_chain,
                            scan.get("occupancies", {}).values(),
                            margin=float(cfg.GLOBAL_VIEW_PATH_OCCUPANCY_MARGIN),
                            ignored_robot_geoms=ignored,
                        )
                    )
                    prefix_known = (
                        observed_path_safety.check_known_free_qpose_chain(
                            mujoco,
                            model,
                            prefix_chain,
                            state.observed_plane_cells,
                            safe_z=float(
                                cfg.GLOBAL_VIEW_DYNAMIC_UNKNOWN_PATH_SAFE_Z
                            ),
                            ignored_robot_geoms=ignored,
                        )
                    )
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
                        (warning,),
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
                (warning,),
            )
        if not endpoint_is_informative(route_mode, route_qposes):
            continue
        return (
            route_qposes,
            route_mode,
            _route_cost(current, route_qposes),
            rejections,
            (),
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
) -> SafeCameraRoute:
    """Plan one observation-backed whole-arm route through the shared seam.

    Inputs / 输入:
        Current robot state, a desired camera joint pose, fused RGB-D scan,
        workspace coverage, and an explicit route policy.
    Outputs / 输出:
        ``SafeCameraRoute``. No MuJoCo command is issued by this function.

    Workspace-frontier and target-directed NBV call this same interface, so a
    target view cannot bypass the pad and known-free checks used by the global
    survey. 工作区与目标导向 NBV 共用此接口，目标视角不能绕过全局扫描使用
    的 pad、整机占用和已知自由空间检查。
    """

    qposes, mode, cost, rejections, warnings = _select_safe_workspace_route(
        mujoco,
        model,
        data,
        target_qpose,
        scan,
        state,
        route_policy=route_policy,
        endpoint_validator=endpoint_validator,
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
        for regular_step in sorted(joint_steps, reverse=True):
            for frontier in frontiers:
                look_at = np.array(
                    [
                        frontier.center_xy[0],
                        frontier.center_xy[1],
                        float(cfg.PLAT_TOP),
                    ],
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
                candidates.append(
                    (
                        (
                            f"nbv_workspace_{frontier.frontier_id}"
                            f"_roadmap_local_gaze_step_"
                            f"{int(round(1000.0 * regular_step)):03d}"
                            f"_node_{node_signature}"
                        ),
                        frontier,
                        qpose,
                    )
                )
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
    return candidates[: max(1, int(cfg.GLOBAL_CANDIDATE_MAX_IK))]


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
    planning_budget = float(cfg.GLOBAL_VIEW_PLANNING_TIME_BUDGET)
    cartesian_budget = planning_budget * float(
        np.clip(cfg.GLOBAL_VIEW_CARTESIAN_BUDGET_FRACTION, 0.0, 1.0)
    )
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

        scratch = mujoco.MjData(model)
        active_view_planning.set_robot_only_state(mujoco, model, scratch, qpose)
        camera_position = scratch.cam_xpos[camera_id].copy()
        camera_matrix = scratch.cam_xmat[camera_id].reshape(3, 3).copy()
        framing_reasons = [
            workspace_view_framing_reason(
                camera_position,
                camera_matrix,
                item.center_xy,
            )
            for item in state.frontiers
        ]
        framing_reason = (
            None
            if any(reason is None for reason in framing_reasons)
            else workspace_view_framing_reason(
                camera_position,
                camera_matrix,
                frontier.center_xy,
            )
        )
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

    for spec in _vantage_specs(state):
        if time.monotonic() - started > cartesian_budget:
            rejected.append({"name": spec.name, "reason": "cartesian_family_budget"})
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
        route_qposes, route_mode, route_cost, route_rejections, route_warnings = (
            _select_safe_workspace_route(
                mujoco,
                model,
                data,
                qpose,
                scan,
                state,
                route_policy=route_policy,
                endpoint_validator=lambda endpoint, frontier=spec.frontier: (
                    workspace_endpoint_reason(
                        endpoint,
                        frontier,
                        allow_edge_continuation=False,
                    )
                ),
            )
        )
        rejected.extend(
            {
                "name": spec.name,
                "qpos": np.round(qpose, 5).tolist(),
                **record,
            }
            for record in route_rejections
        )
        if route_qposes is None or route_mode is None:
            continue
        effective_qpose = np.asarray(route_qposes[-1], dtype=np.float64)
        if any(
            float(np.linalg.norm(effective_qpose[:5] - old[:5]))
            < float(cfg.GLOBAL_VIEW_REPEAT_JOINT_DISTANCE)
            for old in visited_qposes
        ):
            rejected.append({"name": spec.name, "reason": "repeat_safe_prefix"})
            continue
        candidate_name = spec.name
        if route_mode.startswith("safe_prefix["):
            progress = float(route_warnings[0].get("route_progress", 0.0))
            candidate_name = f"{spec.name}__safe_prefix_{int(round(100.0 * progress)):02d}"
        scratch = mujoco.MjData(model)
        active_view_planning.set_robot_only_state(
            mujoco, model, scratch, effective_qpose
        )
        camera_position = scratch.cam_xpos[camera_id].copy()
        camera_matrix = scratch.cam_xmat[camera_id].reshape(3, 3).copy()
        framing_reasons = [
            workspace_view_framing_reason(
                camera_position,
                camera_matrix,
                item.center_xy,
            )
            for item in state.frontiers
        ]
        framing_reason = (
            None
            if any(reason is None for reason in framing_reasons)
            else workspace_view_framing_reason(
                camera_position,
                camera_matrix,
                spec.frontier.center_xy,
            )
        )
        if framing_reason is not None:
            rejected.append({"name": spec.name, "reason": framing_reason})
            continue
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
        frontier_visible = len(
            visible_cells
            & {cell for item in state.frontiers for cell in item.cells}
        )
        frontier_ratio = frontier_visible / max(
            1,
            len({cell for item in state.frontiers for cell in item.cells}),
        )
        motion_cost = float(
            np.linalg.norm(
                effective_qpose[:5] - np.asarray(data.qpos[:5], dtype=np.float64)
            )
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
            - float(cfg.GLOBAL_VIEW_ROUTE_COST_WEIGHT) * route_cost
        )
        ranked.append(
            WorkspaceViewCandidate(
                name=candidate_name,
                qpos=effective_qpose,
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
                route_qposes=route_qposes,
                route_mode=route_mode,
                route_cost=route_cost,
                route_warnings=route_warnings,
            )
        )
    # A 5-DOF wrist camera cannot always realize an arbitrary Cartesian camera
    # pose while looking down at the platform. If that deep IK family yields no
    # safe action, evaluate a frontier-bearing joint family. It remains online:
    # frontier geometry chooses pan and real predicted coverage chooses the pose.
    if route_policy == "safe_roadmap" or not ranked:
        joint_candidates: list[tuple[str, WorkspaceFrontier, np.ndarray]] = []
        if route_policy == "safe_roadmap":
            joint_candidates.extend(
                _local_roadmap_joint_candidates(
                    model,
                    data,
                    state,
                    mujoco=mujoco,
                    camera_id=camera_id,
                )
            )
        joint_candidates.extend(_frontier_joint_candidates(model, state))
        for name, frontier, qpose in joint_candidates:
            if time.monotonic() - started > planning_budget:
                rejected.append({"name": name, "reason": "planning_time_budget"})
                break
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
            route_qposes, route_mode, route_cost, route_rejections, route_warnings = (
                _select_safe_workspace_route(
                    mujoco,
                    model,
                    data,
                    qpose,
                    scan,
                    state,
                    route_policy=route_policy,
                    endpoint_validator=lambda endpoint, item=frontier, local=(
                        route_policy == "safe_roadmap" and "_roadmap_local_" in name
                    ): workspace_endpoint_reason(
                        endpoint,
                        item,
                        allow_edge_continuation=local,
                    ),
                )
            )
            rejected.extend(
                {
                    "name": name,
                    "qpos": np.round(qpose, 5).tolist(),
                    **record,
                }
                for record in route_rejections
            )
            if route_qposes is None or route_mode is None:
                continue
            effective_qpose = np.asarray(route_qposes[-1], dtype=np.float64)
            if any(
                float(np.linalg.norm(effective_qpose[:5] - old[:5]))
                < repeat_distance
                for old in visited_qposes
            ):
                rejected.append({"name": name, "reason": "repeat_safe_prefix"})
                continue
            candidate_name = name
            if route_mode.startswith("safe_prefix["):
                progress = float(route_warnings[0].get("route_progress", 0.0))
                candidate_name = (
                    f"{name}__safe_prefix_{int(round(100.0 * progress)):02d}"
                )
            scratch = mujoco.MjData(model)
            active_view_planning.set_robot_only_state(
                mujoco, model, scratch, effective_qpose
            )
            camera_position = scratch.cam_xpos[camera_id].copy()
            camera_matrix = scratch.cam_xmat[camera_id].reshape(3, 3).copy()
            framing_reasons = [
                workspace_view_framing_reason(
                    camera_position,
                    camera_matrix,
                    item.center_xy,
                )
                for item in state.frontiers
            ]
            framing_reason = (
                None
                if any(reason is None for reason in framing_reasons)
                else workspace_view_framing_reason(
                    camera_position,
                    camera_matrix,
                    frontier.center_xy,
                )
            )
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
            frontier_visible = len(
                visible_cells
                & {cell for item in state.frontiers for cell in item.cells}
            )
            local_edge_step = bool(
                route_policy == "safe_roadmap"
                and "_roadmap_local_" in name
                and framing_reason == "optical_axis_misses_platform"
                and frontier.rgbd_edge_support_cells > 0
                and frontier_visible > 0
            )
            if framing_reason is not None and not local_edge_step:
                rejected.append({"name": name, "reason": framing_reason})
                continue
            expected_gain = float(len(visible_cells) / total_cells)
            if expected_gain < float(cfg.GLOBAL_VIEW_MIN_EXPECTED_GAIN):
                rejected.append({"name": name, "reason": "expected_gain_below_threshold"})
                continue
            frontier_ratio = frontier_visible / max(
                1,
                len({cell for item in state.frontiers for cell in item.cells}),
            )
            motion_cost = float(
                np.linalg.norm(
                    effective_qpose[:5]
                    - np.asarray(data.qpos[:5], dtype=np.float64)
                )
                / max(np.sqrt(5.0) * np.pi, 1e-6)
            )
            edge_support_ratio = float(frontier.rgbd_edge_support_cells) / max(
                1.0,
                float(len(frontier.boundary_cells)),
            )
            score = (
                expected_gain
                + 0.25 * frontier_ratio
                + float(cfg.GLOBAL_VIEW_EDGE_CONTINUATION_SCORE_WEIGHT)
                * edge_support_ratio
                - 0.15 * motion_cost
                - float(cfg.GLOBAL_VIEW_ROUTE_COST_WEIGHT) * route_cost
            )
            if local_edge_step:
                route_warnings = tuple(route_warnings) + (
                    {
                        "reason": "rgbd_edge_guided_local_step",
                        "framing_exception": framing_reason,
                        "rgbd_edge_support_cells": int(
                            frontier.rgbd_edge_support_cells
                        ),
                        "predicted_frontier_cells": int(frontier_visible),
                    },
                )
            ranked.append(
                WorkspaceViewCandidate(
                    name=candidate_name,
                    qpos=effective_qpose,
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
                    route_qposes=route_qposes,
                    route_mode=route_mode,
                    route_cost=route_cost,
                    route_warnings=route_warnings,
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
