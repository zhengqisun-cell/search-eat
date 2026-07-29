"""Observation-driven geometry and planning for guarded clutter pushes.

Inputs / 输入:
    RGB-D-derived clutter occupancy, target point clouds, robot kinematics,
    platform bounds, and safety configuration.

Outputs / 输出:
    ``PushPlan`` records describing a safe candidate motion, or ``None`` with
    optional diagnostics when no observed-safe candidate exists. This module
    plans only; it never advances MuJoCo simulation state.

Information boundary / 信息边界:
    Runtime planning uses robot-observable geometry and kinematics only.
    MuJoCo object pose truth is not a planning input.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import blocker_action_policy
import config as cfg
import evaluate_grasp_shapes as eval_shapes
import observed_path_safety
from clutter_perception import ClutterAABB
from observed_occupancy import corridor_intersects, translated_occupancy_on_platform, voxel_downsample


PLAT_TOP = cfg.PLAT_TOP
PLATFORM_X = (0.13, 0.33)
PLATFORM_Y = (-0.27, 0.27)
PUSH_GRIP_CLOSED = -0.1
FINGER_OFFSET = 0.065
HORIZ_REACH = 0.40


# Data contracts / 数据契约


@dataclass
class PushPlan:
    blocker: str
    contact: np.ndarray
    end: np.ndarray
    direction: np.ndarray
    edge: str
    height: float
    theta: float
    pre: np.ndarray
    above_pre: np.ndarray
    affected_region: tuple[np.ndarray, np.ndarray]
    blocked_edges: dict[str, str]
    strategy: str = "local_clear"
    shove_distance: float | None = None
    approach_gap: float | None = None
    approach_lift: float | None = None
    waypoint_errors: tuple[float, float, float, float] | None = None
    stop_projection: float | None = None
    contact_site: str = "gripperframe"
    blocker_height_estimate: float | None = None
    incremental: bool = False
    clearance_gap_before: float | None = None
    clearance_gap_after: float | None = None
    grip_target: float | None = None
    lateral_offset: float = 0.0
    pad_contact_gap: float = 0.0
    workspace_radius: float | None = None
    workspace_planning_radius: float | None = None
    workspace_distance_before: float | None = None
    workspace_distance_after: float | None = None
    workspace_required_travel: float | None = None
    lag_bound: float | None = None
    lag_mode: str = "stationary_worst_case"
    group_members: tuple[str, ...] = ()
    direct_contact_blocker: str | None = None
    joint_waypoints: tuple[np.ndarray, ...] | None = None
    transit_waypoints: tuple[np.ndarray, ...] = ()
    transit_waypoint_errors: tuple[float, ...] = ()
    contact_mode: str = "single_pad"
    distance_limit: float | None = None
    geometry_path_samples: int | None = None
    long_stroke: bool = False
    endpoint_unload_waypoints: tuple[np.ndarray, ...] = ()
    endpoint_unload_waypoint_errors: tuple[float, ...] = ()


@dataclass(frozen=True)
class _LocalClearCandidate:
    """One fully checked local-clear option before final plan construction.

    Inputs / 输入:
        Named values produced by IK, geometry, workspace, and bounded-lag
        checks for one contact trajectory.
    Output / 输出:
        An immutable planning record. It replaces the former positional tuple
        so ranking code cannot silently confuse clearance and workspace fields.
    """

    max_ik_error: float
    shove_distance: float
    direction_index: int
    approach_gap: float
    approach_lift: float
    edge: str
    direction: np.ndarray
    contact: np.ndarray
    end: np.ndarray
    theta: float
    corridor: tuple[np.ndarray, np.ndarray]
    waypoint_errors: tuple[float, ...]
    lateral_offset: float
    grip_target: float
    incremental: bool
    clearance_gap_before: float
    clearance_gap_after: float
    workspace_distance_before: float | None
    workspace_distance_after: float | None
    workspace_required_travel: float | None
    joint_waypoints: tuple[np.ndarray, ...]
    transit_waypoints: tuple[np.ndarray, ...]
    transit_waypoint_errors: tuple[float, ...]
    contact_mode: str
    endpoint_unload_waypoints: tuple[np.ndarray, ...]
    endpoint_unload_waypoint_errors: tuple[float, ...]

    @property
    def incremental_progress(self) -> float:
        """Return workspace progress when available, otherwise gap progress.

        English contract / 英文契约:
            Purpose: ``_LocalClearCandidate.incremental_progress`` implements the incremental progress step.
            Inputs: ``self``.
            Output: Returns ``float``.
            Flow: directly calls no direct calls; contains 1 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``_LocalClearCandidate.incremental_progress`` 实现`incremental``progress`步骤。
            输入：``self``。
            输出：返回 ``float``。
            流程：直接调用 无直接调用；包含 1 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """

        if self.workspace_distance_before is not None and self.workspace_distance_after is not None:
            return self.workspace_distance_after - self.workspace_distance_before
        return self.clearance_gap_after - self.clearance_gap_before

    def full_rank(self) -> tuple[float, float, int, float, float]:
        """Prefer accurate, short, early-direction full-clear candidates.

        English contract / 英文契约:
            Purpose: ``_LocalClearCandidate.full_rank`` implements the full rank step.
            Inputs: ``self``.
            Output: Returns ``tuple[float, float, int, float, float]``.
            Flow: directly calls no direct calls; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``_LocalClearCandidate.full_rank`` 实现`full`排序步骤。
            输入：``self``。
            输出：返回 ``tuple[float, float, int, float, float]``。
            流程：直接调用 无直接调用；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """

        return (
            self.max_ik_error,
            self.shove_distance,
            self.direction_index,
            self.approach_gap,
            self.approach_lift,
        )

    def incremental_rank(self) -> tuple[float, float, float, float, int, float, float]:
        """Prefer the most useful partial clear before motion economy.

        English contract / 英文契约:
            Purpose: ``_LocalClearCandidate.incremental_rank`` implements the incremental rank step.
            Inputs: ``self``.
            Output: Returns ``tuple[float, float, float, float, int, float, float]``.
            Flow: directly calls ``abs``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``_LocalClearCandidate.incremental_rank`` 实现`incremental`排序步骤。
            输入：``self``。
            输出：返回 ``tuple[float, float, float, float, int, float, float]``。
            流程：直接调用 ``abs``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """

        return (
            -self.incremental_progress,
            self.max_ik_error,
            abs(self.lateral_offset),
            self.shove_distance,
            self.direction_index,
            self.approach_gap,
            self.approach_lift,
        )


@dataclass(frozen=True)
class AdjacentPushGroup:
    """Observation-only pair that may be translated by one guarded push.

    Inputs / 输入:
        contact: taller blocker selected as the only intended robot contact.
        passive: adjacent blocker moved only through object-object contact.
        gap: observed XY footprint gap in metres.
        transfer_direction: unit XY direction from ``contact`` to ``passive``.

    Output / 输出:
        The planner uses this record to preserve contact order and audit the
        group decision. It contains no MuJoCo body pose or friction truth.
        规划器用该记录固定接触顺序并记录决策；不包含 MuJoCo 物体位姿或摩擦真值。
    """

    contact: ClutterAABB
    passive: ClutterAABB
    gap: float
    transfer_direction: np.ndarray

    @property
    def members(self) -> tuple[ClutterAABB, ClutterAABB]:
        """Implement the module's members operation.

        实现本模块的`members`功能。

        English contract / 英文契约:
            Purpose: ``AdjacentPushGroup.members`` implements the members step.
            Inputs: ``self``.
            Output: Returns ``tuple[ClutterAABB, ClutterAABB]``.
            Flow: directly calls no direct calls; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``AdjacentPushGroup.members`` 实现`members`步骤。
            输入：``self``。
            输出：返回 ``tuple[ClutterAABB, ClutterAABB]``。
            流程：直接调用 无直接调用；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return (self.contact, self.passive)

    @property
    def names(self) -> tuple[str, str]:
        """Implement the module's names operation.

        实现本模块的`names`功能。

        English contract / 英文契约:
            Purpose: ``AdjacentPushGroup.names`` implements the names step.
            Inputs: ``self``.
            Output: Returns ``tuple[str, str]``.
            Flow: directly calls no direct calls; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``AdjacentPushGroup.names`` 实现`names`步骤。
            输入：``self``。
            输出：返回 ``tuple[str, str]``。
            流程：直接调用 无直接调用；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return (self.contact.name, self.passive.name)


# Observation readiness and robust geometry / 观测可信度与稳健几何


def _target_xy(points: np.ndarray) -> np.ndarray | None:
    """Implement the module's target xy operation.

    实现本模块的目标`xy`功能。

    English contract / 英文契约:
        Purpose: ``_target_xy`` implements the target xy step.
        Inputs: ``points``.
        Output: Returns ``np.ndarray | None``.
        Flow: directly calls ``len``, ``np.asarray``, ``np.median``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_target_xy`` 实现目标`xy`步骤。
        输入：``points``。
        输出：返回 ``np.ndarray | None``。
        流程：直接调用 ``len``、``np.asarray``、``np.median``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    if len(points) < 3:
        return None
    pts = np.asarray(points, dtype=float)
    return np.median(pts[:, :2], axis=0)


def _target_aabb(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Implement the module's target aabb operation.

    实现本模块的目标`aabb`功能。

    English contract / 英文契约:
        Purpose: ``_target_aabb`` implements the target aabb step.
        Inputs: ``points``.
        Output: Returns ``tuple[np.ndarray, np.ndarray] | None``.
        Flow: directly calls ``len``, ``np.asarray``, ``pts.min``, ``pts.max``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_target_aabb`` 实现目标`aabb`步骤。
        输入：``points``。
        输出：返回 ``tuple[np.ndarray, np.ndarray] | None``。
        流程：直接调用 ``len``、``np.asarray``、``pts.min``、``pts.max``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    if len(points) < 3:
        return None
    pts = np.asarray(points, dtype=float)
    return pts.min(axis=0), pts.max(axis=0)


def blocker_push_readiness(blocker: ClutterAABB) -> tuple[bool, str]:
    """Return whether observation quality is sufficient for a physical push.

    Inputs:
        blocker: segmented obstacle with optional observation-only occupancy.

    Output:
        ``(ready, reason)``.  No simulator body pose or geometry truth is read.

    English contract / 英文契约:
        Purpose: ``blocker_push_readiness`` implements the blocker push readiness step.
        Inputs: ``blocker``.
        Output: Returns ``tuple[bool, str]``.
        Flow: directly calls ``getattr``; contains 3 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``blocker_push_readiness`` 实现障碍推动`readiness`步骤。
        输入：``blocker``。
        输出：返回 ``tuple[bool, str]``。
        流程：直接调用 ``getattr``；包含 3 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    if not getattr(cfg, "CLUTTER_PUSH_REQUIRE_CONFIDENT_OCCUPANCY", True):
        return True, "confidence_gate_disabled"
    occupancy = blocker.occupancy
    if occupancy is None:
        return False, "occupancy_missing"
    if occupancy.uncertain:
        return False, "occupancy_uncertain"
    return True, "occupancy_confident"


def conservative_push_proxy(blocker: ClutterAABB) -> ClutterAABB:
    """Return a bounded survey proxy for an uncertain observed blocker.

    中文：为多视角中心不一致的已观测障碍构建保守推动代理。
    Z 使用全部分割 RGB-D 点与平台支撑面；XY 使用稳健边界加有限体素余量，
    避免单个离群点或相邻实例串扰把障碍错误扩张进目标工作区。该过程不读取
    MuJoCo 物体位姿。

    Inputs / 输入:
        blocker: segmented obstacle with a non-empty observation occupancy.

    Outputs / 输出:
        A ``ClutterAABB`` whose XY planning envelope is bounded around the
        robust observed footprint, whose Z range retains raw support/top
        evidence, and whose ``planning_geometry`` records the survey fallback.

    Raises / 失败:
        ValueError when no observation occupancy or raw points are available.

    English contract / 英文契约:
        Purpose: ``conservative_push_proxy`` implements the conservative push proxy step.
        Inputs: ``blocker``.
        Output: Returns ``ClutterAABB``.
        Flow: directly calls ``len``, ``ValueError``, ``np.asarray``, ``np.minimum``, ``raw_points.min``, ``np.maximum``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``conservative_push_proxy`` 实现`conservative`推动`proxy`步骤。
        输入：``blocker``。
        输出：返回 ``ClutterAABB``。
        流程：直接调用 ``len``、``ValueError``、``np.asarray``、``np.minimum``、``raw_points.min``、``np.maximum``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    occupancy = blocker.occupancy
    if occupancy is None or len(occupancy.raw_points) == 0:
        raise ValueError(f"raw observed occupancy unavailable for {blocker.name}")
    raw_points = np.asarray(occupancy.raw_points, dtype=np.float64)
    raw_mins = np.minimum(
        raw_points.min(axis=0),
        np.asarray(blocker.raw_mins if blocker.raw_mins is not None else blocker.mins, dtype=np.float64),
    )
    raw_maxs = np.maximum(
        raw_points.max(axis=0),
        np.asarray(blocker.raw_maxs if blocker.raw_maxs is not None else blocker.maxs, dtype=np.float64),
    )
    raw_mins[2] = min(float(raw_mins[2]), float(PLAT_TOP))
    voxel_size = float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004))
    xy_margin = max(
        0.0,
        float(
            getattr(
                cfg,
                "TARGET_SEARCH_CONSERVATIVE_XY_MARGIN_VOXELS",
                2.0,
            )
        )
        * voxel_size,
    )
    robust_mins = np.asarray(occupancy.robust_mins, dtype=np.float64)
    robust_maxs = np.asarray(occupancy.robust_maxs, dtype=np.float64)
    bounded_mins = raw_mins.copy()
    bounded_maxs = raw_maxs.copy()
    bounded_xy_enabled = bool(
        getattr(cfg, "TARGET_SEARCH_BOUNDED_CONSERVATIVE_XY", True)
    )
    if bounded_xy_enabled:
        bounded_mins[:2] = np.maximum(
            raw_mins[:2],
            robust_mins[:2] - xy_margin,
        )
        bounded_maxs[:2] = np.minimum(
            raw_maxs[:2],
            robust_maxs[:2] + xy_margin,
        )
    inside_xy = np.all(
        (raw_points[:, :2] >= bounded_mins[:2] - 1e-9)
        & (raw_points[:, :2] <= bounded_maxs[:2] + 1e-9),
        axis=1,
    )
    bounded_points = raw_points[inside_xy]
    if len(bounded_points) == 0:
        raise ValueError(f"bounded observed occupancy unavailable for {blocker.name}")
    raw_voxels, _ = voxel_downsample(
        bounded_points,
        voxel_size,
    )
    return ClutterAABB(
        name=blocker.name,
        geom_id=blocker.geom_id,
        # Keep raw-envelope planning separate from the original uncertain OBB,
        # while retaining downsampled raw RGB-D points for robot-root guards.
        # 规划用 raw envelope，几何守卫仍使用原始 RGB-D 的体素点。
        points=raw_voxels,
        mins=bounded_mins,
        maxs=bounded_maxs,
        occupancy=None,
        raw_mins=bounded_mins.copy(),
        raw_maxs=bounded_maxs.copy(),
        planning_geometry="conservative_raw_bounds",
    )


def blocker_push_contact_height(blocker: ClutterAABB) -> tuple[float, float]:
    """Estimate a low side-contact height from support and observed top surface.

    The robust Z thickness can collapse to one voxel when only the top face is
    visible.  For supported clutter, the platform is a robot-known workspace
    surface, so the observed top and support plane provide a conservative height
    estimate without consulting MuJoCo body pose or geom size.

    Output:
        ``(contact_z, estimated_object_height)`` in world metres.

    English contract / 英文契约:
        Purpose: ``blocker_push_contact_height`` implements the blocker push contact height step.
        Inputs: ``blocker``.
        Output: Returns ``tuple[float, float]``.
        Flow: directly calls ``getattr``, ``float``, ``min``, ``np.asarray``, ``len``, ``np.percentile``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``blocker_push_contact_height`` 实现障碍推动接触`height`步骤。
        输入：``blocker``。
        输出：返回 ``tuple[float, float]``。
        流程：直接调用 ``getattr``、``float``、``min``、``np.asarray``、``len``、``np.percentile``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    if not getattr(cfg, "CLUTTER_PUSH_SUPPORT_ANCHORED_HEIGHT", True):
        half_height = float(blocker.half[2])
        return PLAT_TOP + min(half_height, cfg.CLUTTER_CONTACT_HEIGHT_CAP), 2.0 * half_height

    occupancy = blocker.occupancy
    raw_maxs = blocker.raw_maxs if blocker.raw_maxs is not None else blocker.maxs
    raw_observed_top = float(np.asarray(raw_maxs)[2])
    if occupancy is not None and len(occupancy.raw_points):
        observed_top = float(np.percentile(np.asarray(occupancy.raw_points)[:, 2], 95.0))
        observed_top = max(observed_top, float(occupancy.robust_maxs[2]), raw_observed_top)
        voxel_size = float(occupancy.voxel_size)
    else:
        observed_top = raw_observed_top
        voxel_size = float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004))
    estimated_height = max(observed_top - PLAT_TOP, 2.0 * voxel_size)
    desired_offset = float(
        getattr(cfg, "CLUTTER_PUSH_CONTACT_HEIGHT_FRACTION", 0.5)
    ) * estimated_height
    lower = min(
        float(getattr(cfg, "CLUTTER_PUSH_CONTACT_HEIGHT_MIN", 0.012)),
        0.5 * estimated_height,
    )
    upper = min(
        float(getattr(cfg, "CLUTTER_PUSH_CONTACT_HEIGHT_MAX", 0.050)),
        max(estimated_height - voxel_size, voxel_size),
    )
    contact_offset = float(np.clip(desired_offset, min(lower, upper), upper))
    contact_z = PLAT_TOP + contact_offset
    return float(contact_z), float(estimated_height)


def _xy_aabb_gap(a_mins: np.ndarray, a_maxs: np.ndarray, b_mins: np.ndarray, b_maxs: np.ndarray) -> float:
    """Implement the module's xy aabb gap operation.

    实现本模块的`xy``aabb``gap`功能。

    English contract / 英文契约:
        Purpose: ``_xy_aabb_gap`` implements the xy aabb gap step.
        Inputs: ``a_mins``, ``a_maxs``, ``b_mins``, ``b_maxs``.
        Output: Returns ``float``.
        Flow: directly calls ``max``, ``float``, ``np.hypot``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_xy_aabb_gap`` 实现`xy``aabb``gap`步骤。
        输入：``a_mins``、``a_maxs``、``b_mins``、``b_maxs``。
        输出：返回 ``float``。
        流程：直接调用 ``max``、``float``、``np.hypot``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    dx = max(float(a_mins[0] - b_maxs[0]), float(b_mins[0] - a_maxs[0]), 0.0)
    dy = max(float(a_mins[1] - b_maxs[1]), float(b_mins[1] - a_maxs[1]), 0.0)
    return float(np.hypot(dx, dy))


def select_adjacent_large_push_group(
    blockers: list[ClutterAABB],
    clutter: list[ClutterAABB],
) -> AdjacentPushGroup | None:
    """Select an adjacent large pair and make the taller member the contact.

    Inputs / 输入:
        blockers: objects currently implicated in target occlusion/workspace use.
        clutter: every object reconstructed from segmented RGB-D points.

    Output / 输出:
        The closest eligible pair, or ``None``. At least one pair member must be
        implicated. Both members must be classified as large from observed OBB,
        raw vertical extent and the known support plane. The higher observed
        support height always wins the contact role; names break exact ties.
        返回最近的可推动障碍对；至少一个成员必须与当前遮挡/工作区有关。两个成员
        都必须由观测占用判定为大型障碍，且始终选择观测支撑高度更高者作为接触点。

    English contract / 英文契约:
        Purpose: ``select_adjacent_large_push_group`` implements the select adjacent large push group step.
        Inputs: ``blockers``, ``clutter``.
        Output: Returns ``AdjacentPushGroup | None``.
        Flow: directly calls ``bool``, ``getattr``, ``float``, ``sorted``, ``enumerate``, ``blocker_action_policy.assess_blocker_action``; contains 10 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``select_adjacent_large_push_group`` 实现选择`adjacent``large`推动`group`步骤。
        输入：``blockers``、``clutter``。
        输出：返回 ``AdjacentPushGroup | None``。
        流程：直接调用 ``bool``、``getattr``、``float``、``sorted``、``enumerate``、``blocker_action_policy.assess_blocker_action``；包含 10 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    if not bool(getattr(cfg, "ADJACENT_GROUP_PUSH_ENABLED", False)):
        return None
    implicated = {item.name for item in blockers}
    if not implicated:
        return None
    maximum_gap = float(getattr(cfg, "ADJACENT_GROUP_PUSH_MAX_GAP", 0.018))
    candidates: list[tuple[tuple[object, ...], AdjacentPushGroup]] = []
    unique = {item.name: item for item in clutter}
    objects = [unique[name] for name in sorted(unique)]
    for left_index, left in enumerate(objects):
        for right in objects[left_index + 1 :]:
            if left.name not in implicated and right.name not in implicated:
                continue
            if left.occupancy is None or right.occupancy is None:
                continue
            left_assessment = blocker_action_policy.assess_blocker_action(left.occupancy)
            right_assessment = blocker_action_policy.assess_blocker_action(right.occupancy)
            if left_assessment.small or right_assessment.small:
                continue
            robust_gap = _xy_aabb_gap(left.mins, left.maxs, right.mins, right.maxs)
            # Robust percentile bounds contract each visible surface. Compensate
            # by one occupancy voxel per object before deciding adjacency; raw
            # extrema are intentionally not used because a single depth outlier
            # could create a false group. / 稳健分位边界会让每个可见表面内缩，
            # 因此每个物体补偿一个体素；不使用易受离群深度点影响的 raw 极值。
            resolution = float(left.occupancy.voxel_size + right.occupancy.voxel_size)
            gap = max(float(robust_gap) - resolution, 0.0)
            if gap > maximum_gap + 1e-9:
                continue
            left_height = float(left_assessment.support_height)
            right_height = float(right_assessment.support_height)
            height_ratio = min(left_height, right_height) / max(left_height, right_height, 1e-9)
            if height_ratio + 1e-9 < float(
                getattr(cfg, "ADJACENT_GROUP_PUSH_MIN_HEIGHT_RATIO", 0.50)
            ):
                continue
            contact, passive = (
                (left, right)
                if (left_height, left.name) >= (right_height, right.name)
                else (right, left)
            )
            transfer = _unit(passive.center[:2] - contact.center[:2])
            if transfer is None:
                continue
            group = AdjacentPushGroup(contact, passive, float(gap), transfer)
            # Prefer the closest pair, then pairs whose two members are already
            # implicated. Remaining terms only make ties deterministic.
            # 优先最近且两个成员都被判定相关的障碍对，其余字段仅用于确定性消歧。
            key = (
                float(gap),
                0 if left.name in implicated and right.name in implicated else 1,
                -max(left_height, right_height),
                group.names,
            )
            candidates.append((key, group))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def _prepared_group_members(
    blocker: ClutterAABB,
    group_members: tuple[ClutterAABB, ...] | None,
    allow_conservative_uncertain: bool,
) -> tuple[list[ClutterAABB] | None, str | None]:
    """Return unique planning members, conservatively proxying surveyed clouds.

    中文：返回去重后的整体推动成员。只有已完成环境普查时，才允许将不确定
    占用替换为保守 raw-bounds 代理；其他缺失或不确定成员会使整组规划失败。

    English contract / 英文契约:
        Purpose: ``_prepared_group_members`` implements the prepared group members step.
        Inputs: ``blocker``, ``group_members``, ``allow_conservative_uncertain``.
        Output: Returns ``tuple[list[ClutterAABB] | None, str | None]``.
        Flow: directly calls ``members.setdefault``, ``sorted``, ``blocker_push_readiness``, ``prepared.append``, ``conservative_push_proxy``; contains 5 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_prepared_group_members`` 实现`prepared``group``members`步骤。
        输入：``blocker``、``group_members``、``allow_conservative_uncertain``。
        输出：返回 ``tuple[list[ClutterAABB] | None, str | None]``。
        流程：直接调用 ``members.setdefault``、``sorted``、``blocker_push_readiness``、``prepared.append``、``conservative_push_proxy``；包含 5 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    members = {blocker.name: blocker}
    for item in group_members or ():
        members.setdefault(item.name, item)
    prepared: list[ClutterAABB] = []
    for name in sorted(members, key=lambda value: (value != blocker.name, value)):
        item = members[name]
        ready, reason = blocker_push_readiness(item)
        if ready:
            prepared.append(item)
            continue
        if allow_conservative_uncertain and reason == "occupancy_uncertain":
            try:
                prepared.append(conservative_push_proxy(item))
                continue
            except ValueError:
                return None, f"group_raw_observation_missing:{name}"
        if (
            allow_conservative_uncertain
            and reason == "occupancy_missing"
            and item.planning_geometry == "conservative_raw_bounds"
            and len(item.points) > 0
            and item.raw_mins is not None
            and item.raw_maxs is not None
        ):
            # The top-level planner may already have converted the direct
            # contact blocker. Accept only that explicitly marked, complete
            # proxy; an arbitrary occupancy-missing object remains unsafe.
            # 顶层规划器可能已经转换了直接接触障碍。这里只接受带明确标记且
            # raw 几何完整的代理；普通 occupancy 缺失仍然必须拒绝。
            prepared.append(item)
            continue
        return None, f"group_{reason}:{name}"
    return prepared, None


def _group_direction_is_transmissive(
    direction: np.ndarray,
    contact: ClutterAABB,
    members: list[ClutterAABB],
) -> bool:
    """Require the pusher to drive the contact member into the passive group.

    English contract / 英文契约:
        Purpose: ``_group_direction_is_transmissive`` implements the group direction is transmissive step.
        Inputs: ``direction``, ``contact``, ``members``.
        Output: Returns ``bool``.
        Flow: directly calls ``_unit``, ``np.mean``, ``float``, ``getattr``, ``bool``, ``np.asarray``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_group_direction_is_transmissive`` 实现`group`方向`is``transmissive`步骤。
        输入：``direction``、``contact``、``members``。
        输出：返回 ``bool``。
        流程：直接调用 ``_unit``、``np.mean``、``float``、``getattr``、``bool``、``np.asarray``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    passive = [item.center[:2] for item in members if item.name != contact.name]
    if not passive:
        return True
    transfer = _unit(np.mean(passive, axis=0) - contact.center[:2])
    if transfer is None:
        return False
    threshold = float(getattr(cfg, "ADJACENT_GROUP_PUSH_MIN_DIRECTION_COS", 0.50))
    return bool(float(np.asarray(direction, dtype=float)[:2] @ transfer) >= threshold)


def adjacent_group_direction_candidates(transfer_direction: np.ndarray) -> list[np.ndarray]:
    """Return a deterministic search cone around the observed force line.

    Inputs / 输入:
        transfer_direction: observed XY direction from the taller contact
            blocker towards the passive blocker.
        从较高直接接触障碍指向被动障碍的观测 XY 方向。

    Outputs / 输出:
        Unit directions ordered centre-out. The caller still enforces force
        transmission, target, platform, IK, and full robot-geometry guards.
        从中心向两侧展开的单位方向；调用者仍执行传力、目标、
        平台、IK 和完整机器人几何守卫。

    English contract / 英文契约:
        Purpose: ``adjacent_group_direction_candidates`` implements the adjacent group direction candidates step.
        Inputs: ``transfer_direction``.
        Output: Returns ``list[np.ndarray]``.
        Flow: directly calls ``_unit``, ``tuple``, ``float``, ``getattr``, ``np.deg2rad``, ``np.array``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``adjacent_group_direction_candidates`` 实现`adjacent``group`方向`candidates`步骤。
        输入：``transfer_direction``。
        输出：返回 ``list[np.ndarray]``。
        流程：直接调用 ``_unit``、``tuple``、``float``、``getattr``、``np.deg2rad``、``np.array``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    transfer = _unit(transfer_direction)
    if transfer is None:
        return []
    offsets = tuple(
        float(value)
        for value in getattr(
            cfg,
            "ADJACENT_GROUP_PUSH_DIRECTION_OFFSETS_DEG",
            (0.0, -15.0, 15.0, -30.0, 30.0, -45.0, 45.0),
        )
    )
    candidates: list[np.ndarray] = []
    for degrees in offsets:
        theta = np.deg2rad(degrees)
        rotation = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
            dtype=np.float64,
        )
        candidates.append(rotation @ transfer)
    return _unique_dirs(candidates, cosine_threshold=0.999)


def _translated_aabb_on_platform(blocker: ClutterAABB, translation_xy: np.ndarray, margin: float | None = None) -> bool:
    """Implement the module's translated aabb on platform operation.

    实现本模块的`translated``aabb``on``platform`功能。

    English contract / 英文契约:
        Purpose: ``_translated_aabb_on_platform`` implements the translated aabb on platform step.
        Inputs: ``blocker``, ``translation_xy``, ``margin``.
        Output: Returns ``bool``.
        Flow: directly calls ``translated_occupancy_on_platform``, ``np.asarray``, ``bool``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_translated_aabb_on_platform`` 实现`translated``aabb``on``platform`步骤。
        输入：``blocker``、``translation_xy``、``margin``。
        输出：返回 ``bool``。
        流程：直接调用 ``translated_occupancy_on_platform``、``np.asarray``、``bool``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    margin = cfg.CLUTTER_PLATFORM_KEEP_MARGIN if margin is None else margin
    if cfg.ROBUST_OBJECT_OCCUPANCY and blocker.occupancy is not None:
        return translated_occupancy_on_platform(
            blocker.occupancy,
            translation_xy,
            PLATFORM_X,
            PLATFORM_Y,
            margin,
        )
    moved_min = blocker.mins[:2] + np.asarray(translation_xy, dtype=float)[:2]
    moved_max = blocker.maxs[:2] + np.asarray(translation_xy, dtype=float)[:2]
    return bool(
        moved_min[0] >= PLATFORM_X[0] + margin
        and moved_max[0] <= PLATFORM_X[1] - margin
        and moved_min[1] >= PLATFORM_Y[0] + margin
        and moved_max[1] <= PLATFORM_Y[1] - margin
    )


def _max_platform_travel(blocker: ClutterAABB, direction: np.ndarray, margin: float | None = None) -> float:
    """Implement the module's max platform travel operation.

    实现本模块的`max``platform``travel`功能。

    English contract / 英文契约:
        Purpose: ``_max_platform_travel`` implements the max platform travel step.
        Inputs: ``blocker``, ``direction``, ``margin``.
        Output: Returns ``float``.
        Flow: directly calls ``np.asarray``, ``corners.min``, ``corners.max``, ``limits.append``, ``max``, ``float``; contains 6 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_max_platform_travel`` 实现`max``platform``travel`步骤。
        输入：``blocker``、``direction``、``margin``。
        输出：返回 ``float``。
        流程：直接调用 ``np.asarray``、``corners.min``、``corners.max``、``limits.append``、``max``、``float``；包含 6 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    margin = cfg.CLUTTER_PLATFORM_KEEP_MARGIN if margin is None else margin
    dv = np.asarray(direction, dtype=float)[:2]
    limits = []
    if cfg.ROBUST_OBJECT_OCCUPANCY and blocker.occupancy is not None:
        corners = blocker.occupancy.obb_corners_xy
        mins = corners.min(axis=0)
        maxs = corners.max(axis=0)
    else:
        mins = blocker.mins[:2]
        maxs = blocker.maxs[:2]
    if dv[0] > 1e-9:
        limits.append((PLATFORM_X[1] - margin - maxs[0]) / dv[0])
    elif dv[0] < -1e-9:
        limits.append((PLATFORM_X[0] + margin - mins[0]) / dv[0])
    if dv[1] > 1e-9:
        limits.append((PLATFORM_Y[1] - margin - maxs[1]) / dv[1])
    elif dv[1] < -1e-9:
        limits.append((PLATFORM_Y[0] + margin - mins[1]) / dv[1])
    if not limits:
        return 0.0
    return max(0.0, float(min(limits)))


# Target workspace clearance / 目标工作区清理几何


def target_workspace_center(target_points: np.ndarray) -> np.ndarray | None:
    """Estimate the target centre from observation-derived planning points.

    Inputs / 输入:
        ``target_points`` is the visible or symmetrically completed target cloud.
        It must not contain simulator body-position truth.
        ``target_points`` 是可见或对称补全的目标点云，不得包含仿真物体位姿真值。

    Outputs / 输出:
        Robust 5/95-percentile box centre, or ``None`` for insufficient data.
        5/95 分位数包围盒中心；点云不足时返回 ``None``。

    English contract / 英文契约:
        Purpose: ``target_workspace_center`` implements the target workspace center step.
        Inputs: ``target_points``.
        Output: Returns ``np.ndarray | None``.
        Flow: directly calls ``np.asarray(target_points, dtype=float).reshape``, ``np.asarray``, ``np.all``, ``np.isfinite``, ``len``, ``np.percentile``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``target_workspace_center`` 实现目标工作区`center`步骤。
        输入：``target_points``。
        输出：返回 ``np.ndarray | None``。
        流程：直接调用 ``np.asarray(target_points, dtype=float).reshape``、``np.asarray``、``np.all``、``np.isfinite``、``len``、``np.percentile``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    points = np.asarray(target_points, dtype=float).reshape(-1, 3)
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 3:
        return None
    low, high = np.percentile(points, [5.0, 95.0], axis=0)
    return (low + high) * 0.5


def blocker_workspace_distance(
    blocker: ClutterAABB,
    target_center: np.ndarray,
    translation_xy: np.ndarray | None = None,
) -> float:
    """Return the shortest 3-D distance from target centre to observed blocker.

    The XY footprint uses the observation-only PCA OBB when available. Its Z
    interval is conservatively anchored to the known platform support plane so
    a thin visible top layer cannot make a tall obstacle appear harmless.

    优先使用观测点云 PCA-OBB 计算 XY 距离，Z 范围保守地锚定到已知
    平台支撑面，避免“只看到顶部薄层”时把高障碍误判为已清除。

    English contract / 英文契约:
        Purpose: ``blocker_workspace_distance`` implements the blocker workspace distance step.
        Inputs: ``blocker``, ``target_center``, ``translation_xy``.
        Output: Returns ``float``.
        Flow: directly calls ``np.asarray(target_center, dtype=float).reshape``, ``np.asarray``, ``np.zeros``, ``getattr``, ``np.maximum``, ``np.abs``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``blocker_workspace_distance`` 实现障碍工作区距离步骤。
        输入：``blocker``、``target_center``、``translation_xy``。
        输出：返回 ``float``。
        流程：直接调用 ``np.asarray(target_center, dtype=float).reshape``、``np.asarray``、``np.zeros``、``getattr``、``np.maximum``、``np.abs``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    point = np.asarray(target_center, dtype=float).reshape(3)
    translation = np.zeros(2, dtype=float)
    if translation_xy is not None:
        translation = np.asarray(translation_xy, dtype=float)[:2]
    occupancy = blocker.occupancy if getattr(cfg, "ROBUST_OBJECT_OCCUPANCY", True) else None
    if occupancy is not None:
        local = (point[:2] - (occupancy.obb_center_xy + translation)) @ occupancy.obb_axes_xy
        xy_excess = np.maximum(np.abs(local) - occupancy.obb_half_xy, 0.0)
        raw_top = float(np.asarray(blocker.raw_maxs if blocker.raw_maxs is not None else blocker.maxs)[2])
        z_min = min(float(occupancy.z_range[0]), float(PLAT_TOP))
        z_max = max(float(occupancy.z_range[1]), raw_top)
    else:
        moved_min = np.asarray(blocker.mins, dtype=float).copy()
        moved_max = np.asarray(blocker.maxs, dtype=float).copy()
        moved_min[:2] += translation
        moved_max[:2] += translation
        xy_excess = np.maximum(np.maximum(moved_min[:2] - point[:2], point[:2] - moved_max[:2]), 0.0)
        z_min = min(float(moved_min[2]), float(PLAT_TOP))
        z_max = float(moved_max[2])
    z_excess = max(z_min - float(point[2]), float(point[2]) - z_max, 0.0)
    return float(np.linalg.norm(np.r_[xy_excess, z_excess]))


def target_workspace_blockers(
    target_points: np.ndarray,
    clutter: list[ClutterAABB],
    radius: float | None = None,
) -> list[tuple[ClutterAABB, float]]:
    """List observed blockers intruding into the target-centred work sphere.

    Output entries are ``(blocker, distance_to_occupancy)`` sorted from deepest
    intrusion to shallowest. / 输出为 ``(障碍, 目标中心到占用的距离)``，
    按侵入深度从大到小排序。

    English contract / 英文契约:
        Purpose: ``target_workspace_blockers`` implements the target workspace blockers step.
        Inputs: ``target_points``, ``clutter``, ``radius``.
        Output: Returns ``list[tuple[ClutterAABB, float]]``.
        Flow: directly calls ``target_workspace_center``, ``float``, ``getattr``, ``blocker_workspace_distance``, ``intruders.sort``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``target_workspace_blockers`` 实现目标工作区`blockers`步骤。
        输入：``target_points``、``clutter``、``radius``。
        输出：返回 ``list[tuple[ClutterAABB, float]]``。
        流程：直接调用 ``target_workspace_center``、``float``、``getattr``、``blocker_workspace_distance``、``intruders.sort``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    center = target_workspace_center(target_points)
    if center is None:
        return []
    work_radius = float(
        getattr(cfg, "TARGET_WORKSPACE_RADIUS", 0.060) if radius is None else radius
    )
    intruders = [
        (item, blocker_workspace_distance(item, center))
        for item in clutter
    ]
    intruders = [item for item in intruders if item[1] < work_radius - 1e-9]
    intruders.sort(key=lambda item: (item[1], item[0].name))
    return intruders


def required_workspace_exit_distance(
    blocker: ClutterAABB,
    target_center: np.ndarray,
    direction: np.ndarray,
    radius: float | None = None,
    max_travel: float | None = None,
) -> float | None:
    """Find the minimum monotonic XY translation that exits the work sphere.

    The search uses only observed occupancy and known platform bounds. ``None``
    means that this direction moves toward the target, cannot clear the sphere
    before reaching the platform guard, or offers no measurable progress.

    该搜索只使用观测占用和已知平台边界。返回 ``None`` 表示该方向会先
    靠近目标、在到达平台安全边界前无法清空，或没有可测的距离改善。

    English contract / 英文契约:
        Purpose: ``required_workspace_exit_distance`` implements the required workspace exit distance step.
        Inputs: ``blocker``, ``target_center``, ``direction``, ``radius``, ``max_travel``.
        Output: Returns ``float | None``.
        Flow: directly calls ``_unit``, ``float``, ``getattr``, ``blocker_workspace_distance``, ``_max_platform_travel``, ``min``; contains 8 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``required_workspace_exit_distance`` 实现`required`工作区`exit`距离步骤。
        输入：``blocker``、``target_center``、``direction``、``radius``、``max_travel``。
        输出：返回 ``float | None``。
        流程：直接调用 ``_unit``、``float``、``getattr``、``blocker_workspace_distance``、``_max_platform_travel``、``min``；包含 8 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    dv = _unit(direction)
    if dv is None:
        return None
    work_radius = float(
        getattr(cfg, "TARGET_WORKSPACE_RADIUS", 0.060) if radius is None else radius
    )
    before = blocker_workspace_distance(blocker, target_center)
    if before >= work_radius:
        return 0.0
    available = _max_platform_travel(blocker, dv) if max_travel is None else float(max_travel)
    if available <= 1e-6:
        return None
    step = min(float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004)) * 0.5, 0.002)
    samples = np.linspace(0.0, available, max(3, int(np.ceil(available / step)) + 1))
    previous = before
    low = 0.0
    for travel in samples[1:]:
        distance = blocker_workspace_distance(blocker, target_center, dv * float(travel))
        if distance + 1e-6 < previous:
            return None
        if distance >= work_radius:
            high = float(travel)
            for _ in range(18):
                mid = (low + high) * 0.5
                if blocker_workspace_distance(blocker, target_center, dv * mid) >= work_radius:
                    high = mid
                else:
                    low = mid
            return float(high)
        previous = distance
        low = float(travel)
    return None


def required_group_workspace_exit_distance(
    members: list[ClutterAABB],
    target_center: np.ndarray,
    direction: np.ndarray,
    radius: float,
) -> float | None:
    """Find a safe common translation that clears every group member.

    Unlike the single-blocker helper, a coupled pair may move laterally past the
    target before both members clear the work sphere. This search permits that
    non-monotonic distance only while every sampled observed occupancy preserves
    ``ADJACENT_GROUP_PUSH_MIN_TARGET_GAP``. Platform bounds and the final work
    sphere remain hard constraints.

    与单障碍不同，整组可能需要先横向经过目标附近再完全退出工作区。该搜索允许
    距离非单调变化，但每个采样点都必须保持最小目标间隙，且终点和平台边界仍是
    硬约束。输入和判断均来自观测占用，不使用物体真值。

    English contract / 英文契约:
        Purpose: ``required_group_workspace_exit_distance`` implements the required group workspace exit distance step.
        Inputs: ``members``, ``target_center``, ``direction``, ``radius``.
        Output: Returns ``float | None``.
        Flow: directly calls ``_unit``, ``min``, ``_max_platform_travel``, ``float``, ``getattr``, ``np.linspace``; contains 7 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``required_group_workspace_exit_distance`` 实现`required``group`工作区`exit`距离步骤。
        输入：``members``、``target_center``、``direction``、``radius``。
        输出：返回 ``float | None``。
        流程：直接调用 ``_unit``、``min``、``_max_platform_travel``、``float``、``getattr``、``np.linspace``；包含 7 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    dv = _unit(direction)
    if dv is None or not members:
        return None
    available = min(_max_platform_travel(item, dv) for item in members)
    if available <= 1e-6:
        return None
    minimum_gap = float(getattr(cfg, "ADJACENT_GROUP_PUSH_MIN_TARGET_GAP", 0.006))
    step = min(float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004)) * 0.5, 0.002)
    samples = np.linspace(0.0, available, max(3, int(np.ceil(available / step)) + 1))
    previous_travel = 0.0
    for travel in samples:
        distances = [
            blocker_workspace_distance(item, target_center, dv * float(travel))
            for item in members
        ]
        if min(distances) < minimum_gap - 1e-9:
            return None
        if all(distance >= float(radius) for distance in distances):
            low = previous_travel
            high = float(travel)
            for _ in range(18):
                mid = (low + high) * 0.5
                mid_distances = [
                    blocker_workspace_distance(item, target_center, dv * mid)
                    for item in members
                ]
                if all(distance >= float(radius) for distance in mid_distances):
                    high = mid
                else:
                    low = mid
            return float(high)
        previous_travel = float(travel)
    return None


def workspace_push_planning_radius(blocker: ClutterAABB, nominal_radius: float) -> float:
    """Add an observation-derived endpoint buffer to the nominal work radius.

    The buffer is half the cross-view occupancy-centre spread plus one voxel,
    capped by robot configuration. / 余量由跨视角占用中心离散度的
    一半加一个体素得到，并受机器人配置上限限制。

    English contract / 英文契约:
        Purpose: ``workspace_push_planning_radius`` implements the workspace push planning radius step.
        Inputs: ``blocker``, ``nominal_radius``.
        Output: Returns ``float``.
        Flow: directly calls ``float``, ``getattr``, ``min``, ``max``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``workspace_push_planning_radius`` 实现工作区推动规划`radius`步骤。
        输入：``blocker``、``nominal_radius``。
        输出：返回 ``float``。
        流程：直接调用 ``float``、``getattr``、``min``、``max``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    occupancy = blocker.occupancy
    if occupancy is None:
        return float(nominal_radius)
    cap = float(getattr(cfg, "TARGET_WORKSPACE_UNCERTAINTY_BUFFER_MAX", 0.015))
    buffer = min(
        cap,
        0.5 * max(float(occupancy.center_spread), 0.0) + float(occupancy.voxel_size),
    )
    return float(nominal_radius) + max(buffer, 0.0)


# Candidate directions and contact placement / 候选方向与接触点


def _unit(vec: np.ndarray) -> np.ndarray | None:
    """Implement the module's unit operation.

    实现本模块的`unit`功能。

    English contract / 英文契约:
        Purpose: ``_unit`` implements the unit step.
        Inputs: ``vec``.
        Output: Returns ``np.ndarray | None``.
        Flow: directly calls ``np.asarray``, ``float``, ``np.linalg.norm``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_unit`` 实现`unit`步骤。
        输入：``vec``。
        输出：返回 ``np.ndarray | None``。
        流程：直接调用 ``np.asarray``、``float``、``np.linalg.norm``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    arr = np.asarray(vec, dtype=float)
    norm = float(np.linalg.norm(arr[:2]))
    if norm <= 1e-9:
        return None
    return arr[:2] / norm


def _unique_dirs(
    candidates: list[np.ndarray],
    cosine_threshold: float = 0.97,
) -> list[np.ndarray]:
    """Normalize and deduplicate directions at a configurable angular scale.

    中文：对方向归一化并按余弦阈值去重。普通推动保留原有
    0.97 阈值；双障碍方向锥可使用更细的角度分辨率。

    English contract / 英文契约:
        Purpose: ``_unique_dirs`` implements the unique dirs step.
        Inputs: ``candidates``, ``cosine_threshold``.
        Output: Returns ``list[np.ndarray]``.
        Flow: directly calls ``_unit``, ``any``, ``float``, ``np.dot``, ``dirs.append``; contains 3 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_unique_dirs`` 实现`unique``dirs`步骤。
        输入：``candidates``、``cosine_threshold``。
        输出：返回 ``list[np.ndarray]``。
        流程：直接调用 ``_unit``、``any``、``float``、``np.dot``、``dirs.append``；包含 3 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    dirs: list[np.ndarray] = []
    for vec in candidates:
        direction = _unit(vec)
        if direction is None:
            continue
        if any(
            float(np.dot(direction, existing)) > float(cosine_threshold)
            for existing in dirs
        ):
            continue
        dirs.append(direction)
    return dirs


def reveal_direction_candidates(away_direction: np.ndarray) -> list[np.ndarray]:
    """Return an ordered camera-facing direction cone for reveal pushes.

    Inputs / 输入:
        away_direction: observed camera-to-blocker XY direction. ``+away`` is
            the possible target shadow and is never returned.
        由相机指向遮挡物的观测 XY 方向；``+away`` 对应可能的目标阴影。

    Outputs / 输出:
        Unit XY directions ordered centre-out from ``-away``. Every direction
        remains in the opposite half-plane, so expanding reachability does not
        permit pushing into the hidden target region.
        从 ``-away`` 向两侧展开的单位方向，全部位于遮挡阴影的反向半平面。

    English contract / 英文契约:
        Purpose: ``reveal_direction_candidates`` implements the reveal direction candidates step.
        Inputs: ``away_direction``.
        Output: Returns ``list[np.ndarray]``.
        Flow: directly calls ``_unit``, ``max``, ``float``, ``getattr``, ``min``, ``np.arange``; contains 4 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``reveal_direction_candidates`` 实现`reveal`方向`candidates`步骤。
        输入：``away_direction``。
        输出：返回 ``list[np.ndarray]``。
        流程：直接调用 ``_unit``、``max``、``float``、``getattr``、``min``、``np.arange``；包含 4 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    away = _unit(away_direction)
    if away is None:
        return []
    base = -away
    step = max(float(getattr(cfg, "BLOCKER_REVEAL_DIRECTION_STEP_DEG", 15.0)), 1.0)
    maximum = min(max(float(getattr(cfg, "BLOCKER_REVEAL_DIRECTION_MAX_DEG", 75.0)), 0.0), 89.0)
    angles = [0.0]
    for magnitude in np.arange(step, maximum + 0.5 * step, step):
        angles.extend([-float(magnitude), float(magnitude)])
    candidates = []
    for degrees in angles:
        theta = np.deg2rad(degrees)
        rotation = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
            dtype=np.float64,
        )
        direction = rotation @ base
        if float(direction @ away) < -1e-6:
            candidates.append(direction)
    return _unique_dirs(candidates)


def reveal_contact_heights(blocker: ClutterAABB) -> tuple[list[float], float]:
    """Return conservative side-contact heights from observed support geometry.

    中文：根据支撑平面和观测顶面生成多个接触高度，不读取物体真值位姿。
    高度仍受现有推动上下限和顶面体素余量约束。

    English contract / 英文契约:
        Purpose: ``reveal_contact_heights`` implements the reveal contact heights step.
        Inputs: ``blocker``.
        Output: Returns ``tuple[list[float], float]``.
        Flow: directly calls ``blocker_push_contact_height``, ``float``, ``getattr``, ``min``, ``max``, ``np.clip``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``reveal_contact_heights`` 实现`reveal`接触`heights`步骤。
        输入：``blocker``。
        输出：返回 ``tuple[list[float], float]``。
        流程：直接调用 ``blocker_push_contact_height``、``float``、``getattr``、``min``、``max``、``np.clip``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    _, estimated_height = blocker_push_contact_height(blocker)
    voxel_size = (
        float(blocker.occupancy.voxel_size)
        if blocker.occupancy is not None
        else float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004))
    )
    lower = min(
        float(getattr(cfg, "CLUTTER_PUSH_CONTACT_HEIGHT_MIN", 0.012)),
        0.5 * estimated_height,
    )
    upper = min(
        float(getattr(cfg, "CLUTTER_PUSH_CONTACT_HEIGHT_MAX", 0.050)),
        max(estimated_height - voxel_size, voxel_size),
    )
    heights: list[float] = []
    for fraction in getattr(cfg, "BLOCKER_REVEAL_CONTACT_HEIGHT_FRACTIONS", (0.50, 0.35, 0.65)):
        offset = float(np.clip(float(fraction) * estimated_height, min(lower, upper), upper))
        height = PLAT_TOP + offset
        if not any(abs(height - existing) < 1e-5 for existing in heights):
            heights.append(float(height))
    return heights, float(estimated_height)


def _segment_distance_xy(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Implement the module's segment distance xy operation.

    实现本模块的`segment`距离`xy`功能。

    English contract / 英文契约:
        Purpose: ``_segment_distance_xy`` implements the segment distance xy step.
        Inputs: ``point``, ``a``, ``b``.
        Output: Returns ``float``.
        Flow: directly calls ``float``, ``np.linalg.norm``, ``max``, ``min``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_segment_distance_xy`` 实现`segment`距离`xy`步骤。
        输入：``point``、``a``、``b``。
        输出：返回 ``float``。
        流程：直接调用 ``float``、``np.linalg.norm``、``max``、``min``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    ab = b - a
    denom = float(ab @ ab)
    if denom <= 1e-12:
        return float(np.linalg.norm(point - a))
    t = max(0.0, min(1.0, float(((point - a) @ ab) / denom)))
    return float(np.linalg.norm(point - (a + t * ab)))


def _gf_for_fingertip(ft: np.ndarray, z: float, push_dir: np.ndarray, theta: float) -> np.ndarray:
    """Implement the module's gf for fingertip operation.

    实现本模块的`gf``for``fingertip`功能。

    English contract / 英文契约:
        Purpose: ``_gf_for_fingertip`` implements the gf for fingertip step.
        Inputs: ``ft``, ``z``, ``push_dir``, ``theta``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.sin``, ``np.array``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_gf_for_fingertip`` 实现`gf``for``fingertip`步骤。
        输入：``ft``、``z``、``push_dir``、``theta``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.sin``、``np.array``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    s = FINGER_OFFSET * np.sin(theta)
    return np.array([ft[0] + push_dir[0] * s, ft[1] + push_dir[1] * s, z], dtype=float)


def _push_position_site_name(
    model,
    contact_mode: str | None = None,
) -> str:
    """Return the site whose world position is controlled during a push.

    English contract / 英文契约:
        Purpose: ``_push_position_site_name`` implements the push position site name step.
        Inputs: ``model``.
        Output: Returns ``str``.
        Flow: directly calls ``str``, ``getattr``, ``model.site``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_push_position_site_name`` 实现推动`position``site``name`步骤。
        输入：``model``。
        输出：返回 ``str``。
        流程：直接调用 ``str``、``getattr``、``model.site``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    requested = str(
        getattr(cfg, "CLUTTER_PUSH_ROOT_CONTACT_SITE", "fixed_root_push")
        if mode == "fixed_root"
        else getattr(cfg, "CLUTTER_PUSH_CONTACT_SITE", "fixed_pad")
    )
    if getattr(cfg, "CLUTTER_PUSH_USE_FIXED_PAD_TCP", True):
        try:
            model.site(requested)
            return requested
        except KeyError:
            pass
    return "gripperframe"


def push_contact_mode() -> str:
    """Return the configured straight-push contact profile.

    English contract / 英文契约:
        Input: ``CLUTTER_PUSH_CONTACT_MODE`` from configuration.
        Output: normalized ``fixed_pad`` or ``fixed_root``.
        Failure behavior: unknown values fail closed to ``fixed_pad``.

    中文契约：
        输入：配置中的 ``CLUTTER_PUSH_CONTACT_MODE``。
        输出：规范化后的 ``fixed_pad`` 或 ``fixed_root``。
        失败行为：未知值安全回退为 ``fixed_pad``。

    Output / 输出:
        ``fixed_root`` selects the broad fixed-jaw root. ``fixed_pad`` restores
        the legacy fingertip-pad profile. Unknown values fail closed to
        ``fixed_pad`` so an invalid configuration never legalizes root contact.

        ``fixed_root`` 使用固定夹爪根部宽推面；``fixed_pad`` 恢复旧垫片。
        未知配置按 ``fixed_pad`` 安全回退，不会意外放宽根部碰撞。
    """

    mode = str(getattr(cfg, "CLUTTER_PUSH_CONTACT_MODE", "fixed_pad")).strip().lower()
    return mode if mode in {"fixed_pad", "fixed_root"} else "fixed_pad"


def scale_aware_push_contact_mode(
    blocker: ClutterAABB,
    member_count: int,
    estimated_height: float,
) -> str:
    """Select pad or root contact from observed blocker dimensions.

    English contract / 英文契约:
        Inputs: RGB-D-derived blocker bounds, group size, and estimated height.
        Output: ``fixed_pad`` for a compact single blocker, otherwise the
        configured broad-contact fallback.
        Side effects: none; simulator object truth is not read.

    中文契约：
        输入：RGB-D 障碍边界、组内数量和估计高度。
        输出：紧凑单障碍使用 ``fixed_pad``，否则返回配置的宽面接触模式。
        副作用：无，不读取仿真物体真值。

    A compact single blocker can be contacted near the centre of one side by
    ``fixed_pad``. Coupled blockers and blockers exceeding either scale limit
    retain the configured broad-root profile. Inputs come only from segmented
    RGB-D occupancy; scene names and MuJoCo object truth are not used.

    紧凑单障碍可由 ``fixed_pad`` 在侧面中心附近推动；成组障碍以及超过任一
    尺度门限的障碍继续使用配置的根部宽面。输入仅来自 RGB-D 分割占用，不
    使用场景名称或 MuJoCo 物体真值。
    """

    fallback = push_contact_mode()
    if not bool(getattr(cfg, "CLUTTER_PUSH_SCALE_AWARE_CONTACT", False)):
        return fallback
    if int(member_count) != 1:
        return fallback
    extent = np.maximum(
        np.asarray(blocker.maxs, dtype=np.float64)
        - np.asarray(blocker.mins, dtype=np.float64),
        0.0,
    )
    planar_extent = float(np.max(extent[:2]))
    compact = bool(
        float(estimated_height)
        <= float(getattr(cfg, "CLUTTER_PUSH_PAD_MAX_HEIGHT", 0.080)) + 1e-9
        and planar_extent
        <= float(getattr(cfg, "CLUTTER_PUSH_PAD_MAX_PLANAR_EXTENT", 0.065))
        + 1e-9
    )
    return "fixed_pad" if compact else fallback


def adjacent_group_push_distance_limit(
    member_count: int,
    contact_mode: str,
) -> float:
    """Return the guarded distance ceiling for one coupled-blocker push.

    English contract / 英文契约:
        Inputs: observed group member count and selected contact mode.
        Output: one Cartesian push-distance ceiling in metres.
        Side effects: none.

    中文契约：
        输入：观测组成员数量和选定接触模式。
        输出：单位为米的一次笛卡尔推动距离上限。
        副作用：无。

    Inputs / 输入:
        ``member_count`` is the number of observed blockers translated as one
        group. ``contact_mode`` is the planned robot contact surface.

    Output / 输出:
        The legacy short-segment ceiling unless a multi-blocker, broad-root
        push explicitly qualifies for long-stroke planning. Setting
        ``ADJACENT_GROUP_PUSH_LONG_STROKE_ENABLED`` to ``False`` restores the
        old 50 mm behavior without changing code.

        默认返回旧短行程上限；只有多障碍、根部宽面推动且长行程开关启用时，
        才返回长行程安全上限。关闭开关即可恢复原 50 mm 行为。
    """

    short_limit = float(getattr(cfg, "ADJACENT_GROUP_PUSH_MAX_SEGMENT", 0.050))
    if (
        int(member_count) > 1
        and str(contact_mode) == "fixed_root"
        and bool(getattr(cfg, "ADJACENT_GROUP_PUSH_LONG_STROKE_ENABLED", False))
    ):
        return max(
            short_limit,
            float(getattr(cfg, "ADJACENT_GROUP_PUSH_LONG_STROKE_MAX", short_limit)),
        )
    return short_limit


def planned_push_geometry_samples(
    travel: float,
    member_count: int,
    contact_mode: str,
) -> int:
    """Choose collision-audit density from the planned Cartesian travel.

    English contract / 英文契约:
        Inputs: planned travel, group size, and selected contact mode.
        Output: total number of full-path geometry audit samples.
        Side effects: none.

    中文契约：
        输入：规划行程、组内数量和选定接触模式。
        输出：完整路径几何审计的总采样数量。
        副作用：无。

    Short and legacy pushes keep the existing sample count. A qualified
    long-stroke root push adds samples so adjacent checks are no farther apart
    than ``ADJACENT_GROUP_PUSH_LONG_STROKE_SAMPLE_STEP``.

    短推动保持原采样数；符合条件的根部宽面长推按笛卡尔位移自动加密，
    相邻安全检查的间距不超过配置的长行程采样步长。
    """

    base = max(int(getattr(cfg, "CLUTTER_PUSH_GEOMETRY_SAMPLES", 7)), 2)
    short_limit = float(getattr(cfg, "ADJACENT_GROUP_PUSH_MAX_SEGMENT", 0.050))
    long_stroke = (
        float(travel) > short_limit + 1e-9
        and int(member_count) > 1
        and str(contact_mode) == "fixed_root"
        and bool(getattr(cfg, "ADJACENT_GROUP_PUSH_LONG_STROKE_ENABLED", False))
    )
    if not long_stroke:
        return base
    step = max(
        float(
            getattr(
                cfg,
                "ADJACENT_GROUP_PUSH_LONG_STROKE_SAMPLE_STEP",
                getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004),
            )
        ),
        1e-4,
    )
    return max(base, int(np.ceil(max(float(travel), 0.0) / step)) + 1)


def _planned_push_segment_count(
    travel: float,
    member_count: int,
    contact_mode: str,
) -> int:
    """Return the number of Cartesian IK segments for a straight push.

    English contract / 英文契约:
        Inputs: planned travel, group size, and selected contact mode.
        Output: at least one deterministic straight-line IK segment.
        Side effects: none.

    中文契约：
        输入：规划行程、组内数量和选定接触模式。
        输出：至少一个确定性的直线 IK 分段。
        副作用：无。
    """

    short_limit = float(getattr(cfg, "ADJACENT_GROUP_PUSH_MAX_SEGMENT", 0.050))
    if not (
        float(travel) > short_limit + 1e-9
        and int(member_count) > 1
        and str(contact_mode) == "fixed_root"
        and bool(getattr(cfg, "ADJACENT_GROUP_PUSH_LONG_STROKE_ENABLED", False))
    ):
        return 1
    step = max(
        float(
            getattr(
                cfg,
                "ADJACENT_GROUP_PUSH_LONG_STROKE_WAYPOINT_STEP",
                0.025,
            )
        ),
        1e-4,
    )
    return max(1, int(np.ceil(max(float(travel), 0.0) / step)))


def _push_geometry_samples_per_segment(
    travel: float,
    member_count: int,
    contact_mode: str,
) -> int:
    """Convert the total path audit requirement to a per-segment count.

    English contract / 英文契约:
        Inputs: planned travel, group size, and selected contact mode.
        Output: at least two geometry samples per IK segment.
        Side effects: none.

    中文契约：
        输入：规划行程、组内数量和选定接触模式。
        输出：每个 IK 分段至少两个几何采样点。
        副作用：无。
    """

    total_samples = planned_push_geometry_samples(
        travel,
        member_count,
        contact_mode,
    )
    segments = _planned_push_segment_count(
        travel,
        member_count,
        contact_mode,
    )
    return max(2, int(np.ceil((total_samples - 1) / segments)) + 1)


def push_contact_geom_names(contact_mode: str | None = None) -> tuple[str, ...]:
    """Return robot collision geoms intentionally allowed to push.

    English contract / 英文契约:
        Input: optional normalized contact mode.
        Output: robot collision-geometry names authorized to load the blocker.
        Side effects: none.

    中文契约：
        输入：可选的规范化接触模式。
        输出：获准对障碍施力的机器人碰撞几何名称。
        副作用：无。

    输入为可选接触模式；输出仅包含该模式明确指定的机器人受力几何名称。
    """

    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    if mode == "fixed_root":
        return tuple(
            getattr(
                cfg,
                "CLUTTER_PUSH_ROOT_ALLOWED_CONTACT_GEOMS",
                ("fixed_root_col",),
            )
        )
    return tuple(
        getattr(
            cfg,
            "CLUTTER_PUSH_ALLOWED_CONTACT_GEOMS",
            ("fixed_pad_col", "moving_pad_col"),
        )
    )


def push_forbidden_contact_geom_names(
    contact_mode: str | None = None,
) -> tuple[str, ...]:
    """Return gripper geoms forbidden for the selected push profile.

    English contract / 英文契约:
        Input: optional normalized contact mode.
        Output: gripper collision-geometry names kept under the hard guard.
        Side effects: none.

    中文契约：
        输入：可选的规范化接触模式。
        输出：继续受硬碰撞守卫保护的夹爪碰撞几何名称。
        副作用：无。

    根部模式只允许固定根部；两个垫片和活动根部仍属于硬碰撞守卫。
    """

    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    if mode == "fixed_root":
        return tuple(
            getattr(
                cfg,
                "CLUTTER_PUSH_ROOT_FORBIDDEN_CONTACT_GEOMS",
                ("fixed_pad_col", "moving_pad_col", "moving_root_col"),
            )
        )
    return tuple(
        getattr(
            cfg,
            "CLUTTER_PUSH_FORBIDDEN_CONTACT_GEOMS",
            ("fixed_root_col", "moving_root_col"),
        )
    )


def _push_contact_gap(contact_mode: str | None = None) -> float:
    """Return TCP-centre standoff for the selected physical pushing face.

    English contract / 英文契约:
        Input: optional normalized contact mode.
        Output: contact-site standoff from the observed blocker face in metres.
        Side effects: none.

    中文契约：
        输入：可选的规范化接触模式。
        输出：接触位点到观测障碍表面的偏置距离，单位为米。
        副作用：无。

    接触几何中心位于物体表面外侧“几何半厚度 + 预接触间隙”的位置。
    """

    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    if mode == "fixed_root":
        half_depth = float(getattr(cfg, "CLUTTER_PUSH_ROOT_HALF_DEPTH", 0.006))
        face_gap = float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_FACE_GAP", 0.008))
        return half_depth + face_gap
    return float(getattr(cfg, "CLUTTER_PUSH_PAD_CONTACT_GAP", 0.0))


def _push_position_target(
    model,
    fingertip_xy: np.ndarray,
    z: float,
    push_dir: np.ndarray,
    theta: float,
    contact_mode: str | None = None,
) -> np.ndarray:
    """Return the IK position target for the selected pushing contact site.

    English contract / 英文契约:
        Purpose: ``_push_position_target`` implements the push position target step.
        Inputs: ``model``, ``fingertip_xy``, ``z``, ``push_dir``, ``theta``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``_push_position_site_name``, ``_gf_for_fingertip``, ``np.array``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_push_position_target`` 实现推动`position`目标步骤。
        输入：``model``、``fingertip_xy``、``z``、``push_dir``、``theta``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``_push_position_site_name``、``_gf_for_fingertip``、``np.array``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    if _push_position_site_name(model, contact_mode) == "gripperframe":
        return _gf_for_fingertip(fingertip_xy, z, push_dir, theta)
    return np.array([fingertip_xy[0], fingertip_xy[1], z], dtype=float)


def _push_stop_projection(
    model,
    end: np.ndarray,
    direction: np.ndarray,
    theta: float,
    contact_mode: str | None = None,
) -> float:
    """Return the selected contact site's planned terminal projection.

    English contract / 英文契约:
        Purpose: ``_push_stop_projection`` implements the push stop projection step.
        Inputs: ``model``, ``end``, ``direction``, ``theta``.
        Output: Returns ``float``.
        Flow: directly calls ``_push_position_site_name``, ``np.sin``, ``float``, ``np.dot``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_push_stop_projection`` 实现推动`stop``projection`步骤。
        输入：``model``、``end``、``direction``、``theta``。
        输出：返回 ``float``。
        流程：直接调用 ``_push_position_site_name``、``np.sin``、``float``、``np.dot``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    if _push_position_site_name(model, contact_mode) == "gripperframe":
        end = end + direction * (FINGER_OFFSET * np.sin(theta))
    return float(np.dot(end, direction))


def _push_grip_target() -> float:
    """Return the configured jaw opening for pad-only pushing.

    English contract / 英文契约:
        Purpose: ``_push_grip_target`` implements the push grip target step.
        Inputs: none.
        Output: Returns ``float``.
        Flow: directly calls ``bool``, ``getattr``, ``float``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_push_grip_target`` 实现推动`grip`目标步骤。
        输入：无。
        输出：返回 ``float``。
        流程：直接调用 ``bool``、``getattr``、``float``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    if not bool(getattr(cfg, "CLUTTER_PUSH_CENTERED_GRIP", True)):
        return float(getattr(cfg, "CLUTTER_PUSH_LEGACY_GRIP_TARGET", 0.60))
    return float(getattr(cfg, "CLUTTER_PUSH_GRIP_TARGET", PUSH_GRIP_CLOSED))


def _push_lateral_offsets(blocker: ClutterAABB, direction: np.ndarray) -> tuple[float, ...]:
    """Generate object-relative fixed-pad offsets across the upstream side.

    The centered option is tried first. Edge options place the pad just beyond
    the observed side extent so its face still overlaps the blocker while the
    thicker jaw roots remain outside the observed occupancy.

    English contract / 英文契约:
        Purpose: ``_push_lateral_offsets`` implements the push lateral offsets step.
        Inputs: ``blocker``, ``direction``.
        Output: Returns ``tuple[float, ...]``.
        Flow: directly calls ``getattr``, ``np.asarray``, ``np.array``, ``float``, ``abs``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_push_lateral_offsets`` 实现推动`lateral``offsets`步骤。
        输入：``blocker``、``direction``。
        输出：返回 ``tuple[float, ...]``。
        流程：直接调用 ``getattr``、``np.asarray``、``np.array``、``float``、``abs``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    if not getattr(cfg, "CLUTTER_PUSH_EDGE_CONTACT_ENABLED", True):
        return (0.0,)
    direction = np.asarray(direction, dtype=float)[:2]
    lateral = np.array([direction[1], -direction[0]], dtype=float)
    half = blocker.half[:2]
    lateral_radius = float(abs(lateral[0]) * half[0] + abs(lateral[1]) * half[1])
    offset = lateral_radius + float(getattr(cfg, "CLUTTER_PUSH_EDGE_CONTACT_OVERHANG", 0.003))
    # 中心点的夹爪根部可能压入宽障碍，而完整边缘点又可能超出机械臂可达区。
    # 先加入半边宽候选，在保持垫片接触的同时给夹爪根部让出空间。
    half_offset = 0.5 * offset
    return (0.0, -half_offset, half_offset, -offset, offset)


def _pad_contact_target(
    surface_xy: np.ndarray,
    direction: np.ndarray,
    contact_mode: str | None = None,
) -> np.ndarray:
    """Offset the configured contact-centre upstream of an observed surface.

    English contract / 英文契约:
        Purpose: ``_pad_contact_target`` implements the pad contact target step.
        Inputs: ``surface_xy``, ``direction``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``float``, ``getattr``, ``np.asarray``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_pad_contact_target`` 实现`pad`接触目标步骤。
        输入：``surface_xy``、``direction``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``float``、``getattr``、``np.asarray``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    gap = _push_contact_gap(contact_mode)
    return np.asarray(surface_xy, dtype=float)[:2] - np.asarray(direction, dtype=float)[:2] * gap


def _commanded_pad_travel(object_travel: float) -> float:
    """Convert planned object travel into pad travel including free standoff.

    English contract / 英文契约:
        Purpose: ``_commanded_pad_travel`` implements the commanded pad travel step.
        Inputs: ``object_travel``.
        Output: Returns ``float``.
        Flow: directly calls ``bool``, ``getattr``, ``float``, ``max``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_commanded_pad_travel`` 实现`commanded``pad``travel`步骤。
        输入：``object_travel``。
        输出：返回 ``float``。
        流程：直接调用 ``bool``、``getattr``、``float``、``max``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    # 规划输出的是物块位移；夹爪还要先跨过尚未接触物块的面间隙。
    compensation = 0.0
    if bool(getattr(cfg, "CLUTTER_PUSH_COMPENSATE_PRECONTACT_GAP", True)):
        compensation = float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_FACE_GAP", 0.0))
    return max(float(object_travel), 0.0) + compensation


def _observed_upstream_surface(blocker: ClutterAABB, direction: np.ndarray) -> np.ndarray:
    """Return a near-side surface point from the outer observed point cloud.

    Robust bounds remain appropriate for corridor and platform planning, but a
    5th-percentile bound can lie inside a physical face. For pre-contact
    placement we use a low projected percentile of segmented RGB-D points,
    retaining resistance to isolated depth outliers without consulting object
    pose or simulator geometry truth.

    English contract / 英文契约:
        Purpose: ``_observed_upstream_surface`` implements the observed upstream surface step.
        Inputs: ``blocker``, ``direction``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.asarray``, ``np.linalg.norm``, ``len``, ``float``, ``getattr``, ``np.percentile``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_observed_upstream_surface`` 实现`observed``upstream``surface`步骤。
        输入：``blocker``、``direction``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.asarray``、``np.linalg.norm``、``len``、``float``、``getattr``、``np.percentile``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    direction = np.asarray(direction, dtype=float)[:2]
    direction = direction / (np.linalg.norm(direction) + 1e-9)
    center = np.asarray(blocker.center, dtype=float)[:2]
    occupancy = blocker.occupancy
    if occupancy is not None and len(occupancy.raw_points):
        projections = np.asarray(occupancy.raw_points, dtype=float)[:, :2] @ direction
        percentile = float(getattr(cfg, "CLUTTER_PUSH_SURFACE_PERCENTILE", 1.0))
        near_projection = float(np.percentile(projections, percentile))
    else:
        raw_mins = np.asarray(blocker.raw_mins if blocker.raw_mins is not None else blocker.mins, dtype=float)
        raw_maxs = np.asarray(blocker.raw_maxs if blocker.raw_maxs is not None else blocker.maxs, dtype=float)
        raw_center = 0.5 * (raw_mins[:2] + raw_maxs[:2])
        raw_half = 0.5 * (raw_maxs[:2] - raw_mins[:2])
        near_projection = float(raw_center @ direction - np.abs(direction) @ raw_half)
    return center + direction * (near_projection - float(center @ direction))


def _platform_push_edges(center: np.ndarray) -> tuple[tuple[str, np.ndarray, np.ndarray], ...]:
    """Implement the module's platform push edges operation.

    实现本模块的`platform`推动`edges`功能。

    English contract / 英文契约:
        Purpose: ``_platform_push_edges`` implements the platform push edges step.
        Inputs: ``center``.
        Output: Returns ``tuple[tuple[str, np.ndarray, np.ndarray], ...]``.
        Flow: directly calls ``np.array``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_platform_push_edges`` 实现`platform`推动`edges`步骤。
        输入：``center``。
        输出：返回 ``tuple[tuple[str, np.ndarray, np.ndarray], ...]``。
        流程：直接调用 ``np.array``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    return (
        ("+x", np.array([1.0, 0.0]), np.array([PLATFORM_X[1], center[1]])),
        ("-x", np.array([-1.0, 0.0]), np.array([PLATFORM_X[0], center[1]])),
        ("+y", np.array([0.0, 1.0]), np.array([center[0], PLATFORM_Y[1]])),
        ("-y", np.array([0.0, -1.0]), np.array([center[0], PLATFORM_Y[0]])),
    )


def _push_corridor(
    blocker: ClutterAABB,
    pre: np.ndarray,
    contact: np.ndarray,
    end: np.ndarray,
    height: float,
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Implement the module's push corridor operation.

    实现本模块的推动通道功能。

    English contract / 英文契约:
        Purpose: ``_push_corridor`` implements the push corridor step.
        Inputs: ``blocker``, ``pre``, ``contact``, ``end``, ``height``, ``radius``.
        Output: Returns ``tuple[np.ndarray, np.ndarray]``.
        Flow: directly calls ``np.array``, ``max``, ``path_points.min``, ``path_points.max``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_push_corridor`` 实现推动通道步骤。
        输入：``blocker``、``pre``、``contact``、``end``、``height``、``radius``。
        输出：返回 ``tuple[np.ndarray, np.ndarray]``。
        流程：直接调用 ``np.array``、``max``、``path_points.min``、``path_points.max``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    path_points = np.array(
        [
            [pre[0], pre[1], height],
            [contact[0], contact[1], height],
            [end[0], end[1], height],
            blocker.mins,
            blocker.maxs,
        ],
        dtype=float,
    )
    xy_pad = max(cfg.CLUTTER_APPROACH_GAP * 0.5, radius * 0.5, 0.015)
    pad = np.array([xy_pad, xy_pad, 0.04], dtype=float)
    return path_points.min(axis=0) - pad, path_points.max(axis=0) + pad


def _corridor_blocker_name(
    pre: np.ndarray,
    contact: np.ndarray,
    end: np.ndarray,
    height: float,
    radius: float,
    blocker_name: str,
    clutter: list[ClutterAABB] | None,
    ignored_names: set[str] | None = None,
) -> str | None:
    """Implement the module's corridor blocker name operation.

    实现本模块的通道障碍`name`功能。

    English contract / 英文契约:
        Purpose: ``_corridor_blocker_name`` implements the corridor blocker name step.
        Inputs: ``pre``, ``contact``, ``end``, ``height``, ``radius``, ``blocker_name``, ``clutter``, ``ignored_names``.
        Output: Returns ``str | None``.
        Flow: directly calls ``max``, ``set``, ``corridor_intersects``, ``_segment_intersects_rect``; contains 7 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_corridor_blocker_name`` 实现通道障碍`name`步骤。
        输入：``pre``、``contact``、``end``、``height``、``radius``、``blocker_name``、``clutter``、``ignored_names``。
        输出：返回 ``str | None``。
        流程：直接调用 ``max``、``set``、``corridor_intersects``、``_segment_intersects_rect``；包含 7 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    z_min = PLAT_TOP - 0.01
    z_max = height + 0.08
    pad = max(radius * 0.5, 0.012)
    ignored = {blocker_name, *(ignored_names or set())}
    for item in clutter or []:
        if item.name in ignored:
            continue
        if item.maxs[2] < z_min or item.mins[2] > z_max:
            continue
        if cfg.ROBUST_OBJECT_OCCUPANCY and item.occupancy is not None:
            if corridor_intersects(item.occupancy, pre, contact, pad, z_min, z_max):
                return item.name
            if corridor_intersects(item.occupancy, contact, end, pad, z_min, z_max):
                return item.name
            continue
        rect_min = item.mins[:2] - pad
        rect_max = item.maxs[:2] + pad
        if _segment_intersects_rect(pre, contact, rect_min, rect_max) or _segment_intersects_rect(contact, end, rect_min, rect_max):
            return item.name
    return None


def _segment_intersects_rect(a: np.ndarray, b: np.ndarray, rect_min: np.ndarray, rect_max: np.ndarray) -> bool:
    """Implement the module's segment intersects rect operation.

    实现本模块的`segment``intersects``rect`功能。

    English contract / 英文契约:
        Purpose: ``_segment_intersects_rect`` implements the segment intersects rect step.
        Inputs: ``a``, ``b``, ``rect_min``, ``rect_max``.
        Output: Returns ``bool``.
        Flow: directly calls ``np.asarray``, ``range``, ``abs``, ``float``, ``max``, ``min``; contains 5 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_segment_intersects_rect`` 实现`segment``intersects``rect`步骤。
        输入：``a``、``b``、``rect_min``、``rect_max``。
        输出：返回 ``bool``。
        流程：直接调用 ``np.asarray``、``range``、``abs``、``float``、``max``、``min``；包含 5 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    a = np.asarray(a[:2], dtype=float)
    b = np.asarray(b[:2], dtype=float)
    d = b - a
    t0 = 0.0
    t1 = 1.0
    for axis in range(2):
        if abs(float(d[axis])) < 1e-12:
            if a[axis] < rect_min[axis] or a[axis] > rect_max[axis]:
                return False
            continue
        inv = 1.0 / float(d[axis])
        near = float((rect_min[axis] - a[axis]) * inv)
        far = float((rect_max[axis] - a[axis]) * inv)
        if near > far:
            near, far = far, near
        t0 = max(t0, near)
        t1 = min(t1, far)
        if t0 > t1:
            return False
    return True


# IK and observed path safety / 逆运动学与观测路径安全


def ik_push_pose(
    mujoco,
    model,
    pos: np.ndarray,
    push_dir: np.ndarray,
    theta: float,
    seed: np.ndarray,
    iters: int = 500,
    lam: float = 0.1,
    w_rot: float | None = None,
    grip_target: float | None = None,
    jaw_side_sign: float | None = None,
    contact_mode: str | None = None,
) -> tuple[np.ndarray, float]:
    """Solve one push pose, optionally fixing the gripper's mirrored jaw side.

    ``jaw_side_sign`` is ``+1`` or ``-1`` relative to the push-perpendicular
    axis. ``None`` preserves the legacy nearest-side behavior.
    中文：``jaw_side_sign`` 显式选择夹爪横轴的两个镜像姿态；
    ``None`` 完全保留原有就近侧行为。

    English contract / 英文契约:
        Purpose: ``ik_push_pose`` implements the ik push pose step.
        Inputs: ``mujoco``, ``model``, ``pos``, ``push_dir``, ``theta``, ``seed``, ``iters``, ``lam``, ``w_rot``, ``grip_target``, ``jaw_side_sign``, ``contact_mode``.
        Output: Returns ``tuple[np.ndarray, float]``.
        Flow: directly calls ``model.site``, ``_push_position_site_name``, ``mujoco.MjData``, ``np.asarray(seed, dtype=float).copy``, ``np.asarray``, ``_push_grip_target``; contains 3 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``ik_push_pose`` 实现逆运动学推动`pose`步骤。
        输入：``mujoco``、``model``、``pos``、``push_dir``、``theta``、``seed``、``iters``、``lam``、``w_rot``、``grip_target``、``jaw_side_sign``、``contact_mode``。
        输出：返回 ``tuple[np.ndarray, float]``。
        流程：直接调用 ``model.site``、``_push_position_site_name``、``mujoco.MjData``、``np.asarray(seed, dtype=float).copy``、``np.asarray``、``_push_grip_target``；包含 3 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    selected_contact_mode = (
        push_contact_mode() if contact_mode is None else str(contact_mode)
    )
    root_face_mode = selected_contact_mode == "fixed_root"
    position_site_id = model.site(
        _push_position_site_name(model, selected_contact_mode)
    ).id
    # ``gripperframe`` has a local 90-degree calibration rotation, so its X
    # axis is not the broad root box's face normal.  In root-push mode the TCP
    # site inherits the fixed-jaw body's frame and therefore provides both the
    # correct position Jacobian and the correct face-normal rotation Jacobian.
    # ``gripperframe`` 带有额外的 90 度标定旋转，其 X 轴并不是根部宽推面的
    # 法向。根部推动时必须使用继承固定夹爪连杆坐标系的 TCP site，同时计算
    # 位置和姿态雅可比，才能让规划方向与真实碰撞盒受力面一致。
    orientation_site_id = (
        position_site_id if root_face_mode else model.site("gripperframe").id
    )
    scratch = mujoco.MjData(model)
    q = np.asarray(seed, dtype=float).copy()
    grip_target = _push_grip_target() if grip_target is None else float(grip_target)
    w_rot = float(
        getattr(cfg, "CLUTTER_PUSH_ROTATION_WEIGHT", 0.10)
        if w_rot is None
        else w_rot
    )
    q[5] = grip_target
    push_dir = np.asarray(push_dir, dtype=float)
    push_dir = push_dir / (np.linalg.norm(push_dir) + 1e-9)
    pd = np.array([push_dir[0], push_dir[1], 0.0], dtype=float)
    perp = np.array([push_dir[1], -push_dir[0], 0.0], dtype=float)
    tx = (
        pd
        if root_face_mode
        else np.sin(theta) * pd
        + np.cos(theta) * np.array([0.0, 0.0, -1.0])
    )
    for _ in range(iters):
        scratch.qpos[:6] = q
        scratch.ctrl[:6] = q
        mujoco.mj_forward(model, scratch)
        current_position = np.asarray(
            scratch.site_xpos[position_site_id], dtype=float
        )
        ep = np.asarray(pos, dtype=float) - current_position
        rot = scratch.site_xmat[orientation_site_id].reshape(3, 3)
        if jaw_side_sign is None:
            tz = perp if np.dot(rot[:, 2], perp) >= 0 else -perp
        else:
            tz = (1.0 if float(jaw_side_sign) >= 0.0 else -1.0) * perp
        if root_face_mode:
            # Five-dimensional contact task: position contributes three
            # constraints and root-face normal alignment contributes two.
            # Rotation around the pushing normal is intentionally free.
            # 五维接触任务：根部 TCP 位置提供三个约束，宽推面法向对齐
            # 提供两个约束；绕推动法向的滚转角不作硬性要求。
            root_normal = tx if np.dot(rot[:, 0], tx) >= 0.0 else -tx
            er = np.cross(rot[:, 0], root_normal)
        else:
            er = 0.5 * (np.cross(rot[:, 0], tx) + np.cross(rot[:, 2], tz))
        if np.linalg.norm(ep) < 8e-4 and np.linalg.norm(er) < 0.03:
            break
        jp = np.zeros((3, model.nv))
        jr = np.zeros((3, model.nv))
        unused_rot = np.zeros((3, model.nv))
        unused_pos = np.zeros((3, model.nv))
        mujoco.mj_jacSite(
            model, scratch, jp, unused_rot, position_site_id
        )
        mujoco.mj_jacSite(model, scratch, unused_pos, jr, orientation_site_id)
        controlled_dofs = 5 if root_face_mode else 6
        jac = np.vstack(
            [
                jp[:, :controlled_dofs],
                w_rot * jr[:, :controlled_dofs],
            ]
        )
        err = np.concatenate([ep, w_rot * er])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + lam * np.eye(6), err)
        q[:controlled_dofs] = np.clip(
            q[:controlled_dofs] + dq,
            model.jnt_range[:controlled_dofs, 0],
            model.jnt_range[:controlled_dofs, 1],
        )
        # Jaw opening is a contact-design variable, not an IK degree of
        # freedom. Keep the physical tip span fixed while solving arm pose.
        # 夹爪开度属于接触设计参数，不应被机械臂 IK 当作自由度修改。
        q[5] = grip_target
    scratch.qpos[:6] = q
    scratch.ctrl[:6] = q
    mujoco.mj_forward(model, scratch)
    q[5] = grip_target
    final_position = np.asarray(
        scratch.site_xpos[position_site_id], dtype=float
    )
    return q, float(np.linalg.norm(np.asarray(pos, dtype=float) - final_position))


def ik_position_pose(
    mujoco,
    model,
    pos: np.ndarray,
    seed: np.ndarray,
    iters: int = 300,
    lam: float = 0.1,
    grip_target: float | None = None,
) -> tuple[np.ndarray, float]:
    """Solve position-only IK for a raised push stand-off.

    Inputs:
        pos: world-space gripperframe target. Orientation is intentionally free
            at this high clearance waypoint; the low push waypoints establish the
            actual pusher orientation.
        seed: current robot joint seed.

    Output:
        Joint vector with the configured pushing jaw opening and final position
        error.

    English contract / 英文契约:
        Purpose: ``ik_position_pose`` implements the ik position pose step.
        Inputs: ``mujoco``, ``model``, ``pos``, ``seed``, ``iters``, ``lam``, ``grip_target``.
        Output: Returns ``tuple[np.ndarray, float]``.
        Flow: directly calls ``model.site``, ``mujoco.MjData``, ``np.asarray(seed, dtype=float).copy``, ``np.asarray``, ``_push_grip_target``, ``float``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``ik_position_pose`` 实现逆运动学`position``pose`步骤。
        输入：``mujoco``、``model``、``pos``、``seed``、``iters``、``lam``、``grip_target``。
        输出：返回 ``tuple[np.ndarray, float]``。
        流程：直接调用 ``model.site``、``mujoco.MjData``、``np.asarray(seed, dtype=float).copy``、``np.asarray``、``_push_grip_target``、``float``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    site_id = model.site("gripperframe").id
    scratch = mujoco.MjData(model)
    q = np.asarray(seed, dtype=float).copy()
    grip_target = _push_grip_target() if grip_target is None else float(grip_target)
    q[5] = grip_target
    for _ in range(iters):
        scratch.qpos[:6] = q
        scratch.ctrl[:6] = q
        mujoco.mj_forward(model, scratch)
        current_position = np.asarray(scratch.site_xpos[site_id], dtype=float)
        err = np.asarray(pos, dtype=float) - current_position
        if np.linalg.norm(err) < 8e-4:
            break
        jac = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, scratch, jac, None, site_id)
        jpos = jac[:, :6]
        dq = jpos.T @ np.linalg.solve(jpos @ jpos.T + lam * np.eye(3), err)
        q = np.clip(q + dq, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
        q[5] = grip_target
    scratch.qpos[:6] = q
    scratch.ctrl[:6] = q
    mujoco.mj_forward(model, scratch)
    final_position = np.asarray(scratch.site_xpos[site_id], dtype=float)
    return q, float(np.linalg.norm(np.asarray(pos, dtype=float) - final_position))


def solve_push_waypoints(
    mujoco,
    model,
    above_pre: np.ndarray,
    pre: np.ndarray,
    contact: np.ndarray,
    end: np.ndarray,
    height: float,
    direction: np.ndarray,
    theta: float,
    seed_q: np.ndarray,
    iters: int = 500,
    grip_target: float | None = None,
    jaw_side_sign: float | None = None,
    push_waypoint_step: float | None = None,
    contact_mode: str | None = None,
) -> tuple[list[np.ndarray], tuple[float, ...]]:
    """Solve IK for the complete push approach and contact path.

    Inputs:
        above_pre: 3D raised stand-off point behind the blocker.
        pre/contact/end: XY points for low stand-off, first contact, and push end.
        height/direction/theta: low push geometry.
        seed_q: current arm control seed.

    Output:
        Joint waypoints ``[above_pre, pre, contact, ...push]`` and their
        position errors. With ``push_waypoint_step`` unset, ``...push`` contains
        only the endpoint and the legacy four-waypoint contract is preserved.
        A positive step subdivides only the contact-to-end straight line.

        返回 ``[above_pre, pre, contact, ...push]`` 及各点误差。未设置
        ``push_waypoint_step`` 时仍保持旧四路点契约；正数步长只细分
        接触点到终点的直线路径，不改变高位接近流程。

    English contract / 英文契约:
        Purpose: ``solve_push_waypoints`` implements the solve push waypoints step.
        Inputs: ``mujoco``, ``model``, ``above_pre``, ``pre``, ``contact``, ``end``, ``height``, ``direction``, ``theta``, ``seed_q``, ``iters``, ``grip_target``, ``jaw_side_sign``, ``push_waypoint_step``, ``contact_mode``.
        Output: Returns ``tuple[list[np.ndarray], tuple[float, float, float, float]]``.
        Flow: directly calls ``ik_position_pose``, ``np.asarray``, ``np.array``, ``ik_push_pose``, ``_push_position_target``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``solve_push_waypoints`` 实现求解推动`waypoints`步骤。
        输入：``mujoco``、``model``、``above_pre``、``pre``、``contact``、``end``、``height``、``direction``、``theta``、``seed_q``、``iters``、``grip_target``、``jaw_side_sign``、``push_waypoint_step``、``contact_mode``。
        输出：返回 ``tuple[list[np.ndarray], tuple[float, float, float, float]]``。
        流程：直接调用 ``ik_position_pose``、``np.asarray``、``np.array``、``ik_push_pose``、``_push_position_target``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    q_above, err_above = ik_position_pose(
        mujoco,
        model,
        np.asarray(above_pre, dtype=float),
        seed_q,
        iters=iters,
        grip_target=grip_target,
    )
    pre_target = np.array([pre[0], pre[1], height], dtype=float)
    q_pre, err_pre = ik_push_pose(
        mujoco,
        model,
        pre_target,
        direction,
        theta,
        q_above,
        iters=iters,
        grip_target=grip_target,
        jaw_side_sign=jaw_side_sign,
        contact_mode=contact_mode,
    )
    q_contact, err_contact = ik_push_pose(
        mujoco,
        model,
        _push_position_target(
            model,
            contact,
            height,
            direction,
            theta,
            contact_mode,
        ),
        direction,
        theta,
        q_pre,
        iters=iters,
        grip_target=grip_target,
        jaw_side_sign=jaw_side_sign,
        contact_mode=contact_mode,
    )
    push_distance = float(
        np.linalg.norm(
            np.asarray(end, dtype=float)[:2]
            - np.asarray(contact, dtype=float)[:2]
        )
    )
    push_segments = (
        1
        if push_waypoint_step is None
        else max(
            1,
            int(
                np.ceil(
                    push_distance / max(float(push_waypoint_step), 1e-4)
                )
            ),
        )
    )
    push_waypoints: list[np.ndarray] = []
    push_errors: list[float] = []
    waypoint_seed = q_contact
    for fraction in np.linspace(0.0, 1.0, push_segments + 1)[1:]:
        point = (
            np.asarray(contact, dtype=float)
            + (np.asarray(end, dtype=float) - np.asarray(contact, dtype=float))
            * float(fraction)
        )
        target = _push_position_target(
            model,
            point,
            height,
            direction,
            theta,
            contact_mode,
        )
        q_push, err_push = ik_push_pose(
            mujoco,
            model,
            target,
            direction,
            theta,
            waypoint_seed,
            iters=iters,
            grip_target=grip_target,
            jaw_side_sign=jaw_side_sign,
            contact_mode=contact_mode,
        )
        push_waypoints.append(q_push)
        push_errors.append(float(err_push))
        waypoint_seed = q_push
    return (
        [q_above, q_pre, q_contact, *push_waypoints],
        (float(err_above), float(err_pre), float(err_contact), *push_errors),
    )


def solve_endpoint_unload_waypoints(
    mujoco,
    model,
    contact: np.ndarray,
    end: np.ndarray,
    height: float,
    direction: np.ndarray,
    theta: float,
    q_end: np.ndarray,
    *,
    grip_target: float,
    contact_mode: str | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[float, float]]:
    """Solve a short endpoint-local reverse and vertical release.

    English contract / 英文契约:
        Inputs: observed push geometry, final push joint pose, fixed jaw target,
        and selected contact mode.
        Output: two endpoint-local joint waypoints and their IK errors.
        Failure behavior: invalid direction raises ``ValueError``; excessive IK
        error is rejected by the caller.

    中文契约：
        输入：观测推动几何、推动终点关节姿态、固定夹爪目标和接触模式。
        输出：两个终点局部关节路点及其 IK 误差。
        失败行为：方向无效时抛出 ``ValueError``；IK 误差超限由调用方拒绝。

    Inputs / 输入:
        The observation-derived contact/end geometry, push orientation, final
        push joint pose, and fixed jaw opening.

    Outputs / 输出:
        ``((q_release, q_lift), (release_error, lift_error))``. ``q_release``
        reverses only the configured local distance from the push endpoint;
        ``q_lift`` raises the same endpoint-local pose without returning toward
        the original target workspace.

        返回局部反向卸力位姿和局部抬升位姿，以及各自 IK 误差。该路径不读取
        物体真值，也不会退回原始推动接触点。

    Failure semantics / 失败语义:
        The caller rejects the push candidate when either IK error exceeds the
        normal push IK threshold or the complete unload/retreat path fails its
        target/platform geometry audit.
    """

    push_direction = _unit(np.asarray(direction, dtype=np.float64)[:2])
    if push_direction is None:
        raise ValueError("endpoint unload requires a non-zero push direction")
    push_distance = float(
        np.linalg.norm(
            np.asarray(end, dtype=np.float64)[:2]
            - np.asarray(contact, dtype=np.float64)[:2]
        )
    )
    reverse_distance = min(
        push_distance,
        max(
            0.0,
            float(
                getattr(
                    cfg,
                    "ADJACENT_GROUP_ENDPOINT_UNLOAD_REVERSE_DISTANCE",
                    0.006,
                )
            ),
        ),
    )
    release_xy = (
        np.asarray(end, dtype=np.float64)[:2]
        - push_direction * reverse_distance
    )
    release_target = np.array(
        [release_xy[0], release_xy[1], float(height)],
        dtype=np.float64,
    )
    q_release, release_error = ik_push_pose(
        mujoco,
        model,
        release_target,
        push_direction,
        float(theta),
        np.asarray(q_end, dtype=np.float64),
        iters=300,
        grip_target=float(grip_target),
        contact_mode=contact_mode,
    )
    lift_target = release_target.copy()
    lift_target[2] += max(
        0.0,
        float(getattr(cfg, "ADJACENT_GROUP_ENDPOINT_UNLOAD_LIFT", 0.045)),
    )
    q_lift, lift_error = ik_push_pose(
        mujoco,
        model,
        lift_target,
        push_direction,
        float(theta),
        q_release,
        iters=400,
        grip_target=float(grip_target),
        contact_mode=contact_mode,
    )
    return (
        (
            np.asarray(q_release, dtype=np.float64).copy(),
            np.asarray(q_lift, dtype=np.float64).copy(),
        ),
        (float(release_error), float(lift_error)),
    )


def endpoint_unload_path_reason(
    mujoco,
    model,
    q_end: np.ndarray,
    unload_waypoints: tuple[np.ndarray, ...],
    target_points: np.ndarray | None,
) -> str | None:
    """Audit endpoint unload and strict HOME retreat against target/platform.

    English contract / 英文契约:
        Inputs: final push pose, unload waypoints, observed target cloud, and
        robot/platform geometry.
        Output: ``None`` when the entire path is safe, otherwise a stable reason
        string identifying the rejected phase.
        Side effects: none; checks run in scratch MuJoCo data.

    中文契约：
        输入：推动终点姿态、卸力路点、观测目标点云以及机器人/平台几何。
        输出：全路径安全时返回 ``None``，否则返回标明失败阶段的稳定原因。
        副作用：无，检查只在临时 MuJoCo 数据中执行。

    The check uses robot FK, the observed target cloud, and the known platform.
    It does not read object qpos. Live execution contact guards remain
    responsible for perception error and passive-blocker motion.

    中文：使用机器人正运动学、观测目标点云和已知平台，检查终点局部卸力、
    局部抬升以及返回 HOME 的完整路径。不读取物体 qpos；执行期接触守卫继续
    处理感知误差和被动障碍运动。
    """

    if not unload_waypoints:
        return "endpoint_unload:waypoints_missing"
    chain = [
        np.asarray(q_end, dtype=np.float64),
        *[
            np.asarray(q, dtype=np.float64)
            for q in unload_waypoints
        ],
        np.asarray(eval_shapes.HOME, dtype=np.float64),
    ]
    samples = max(
        2,
        int(
            getattr(
                cfg,
                "ADJACENT_GROUP_ENDPOINT_UNLOAD_PATH_SAMPLES",
                9,
            )
        ),
    )
    probe = mujoco.MjData(model)
    phase_names = ("local_reverse", "local_lift", "home_retreat")
    for phase, start_q, goal_q in zip(phase_names, chain, chain[1:]):
        for fraction in np.linspace(0.0, 1.0, samples):
            q = start_q + (goal_q - start_q) * float(fraction)
            platform_reason = _robot_platform_contact_reason(
                mujoco,
                model,
                q,
                probe=probe,
            )
            if platform_reason is not None:
                return f"endpoint_unload:{platform_reason}:{phase}"
            target_reason = _target_push_contact_reason(
                mujoco,
                model,
                q,
                target_points,
                probe=probe,
            )
            if target_reason is not None:
                return f"endpoint_unload:{target_reason}:{phase}"
    return None


def push_ik_seed_candidates(model, preferred: np.ndarray) -> list[np.ndarray]:
    """Return deterministic robot-only starts for push-chain IK.

    Inputs / 输入:
        model: robot model providing the six controlled joint limits.
        preferred: current or caller-preferred six-joint state.

    Outputs / 输出:
        Unique clipped starts: preferred, HOME, joint midpoint, then shoulder
        and elbow perturbations. Object pose truth is never used.
        唯一且经限位裁剪的初值：当前位姿、HOME、关节中点，
        以及肩/肘关节正负微扰；不使用任何物体真值。

    English contract / 英文契约:
        Purpose: ``push_ik_seed_candidates`` implements the push ik seed candidates step.
        Inputs: ``model``, ``preferred``.
        Output: Returns ``list[np.ndarray]``.
        Flow: directly calls ``np.asarray``, ``np.clip``, ``np.deg2rad``, ``float``, ``getattr``, ``preferred.copy``; contains 4 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``push_ik_seed_candidates`` 实现推动逆运动学`seed``candidates`步骤。
        输入：``model``、``preferred``。
        输出：返回 ``list[np.ndarray]``。
        流程：直接调用 ``np.asarray``、``np.clip``、``np.deg2rad``、``float``、``getattr``、``preferred.copy``；包含 4 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    lower = np.asarray(model.jnt_range[:6, 0], dtype=np.float64)
    upper = np.asarray(model.jnt_range[:6, 1], dtype=np.float64)
    preferred = np.clip(np.asarray(preferred, dtype=np.float64)[:6], lower, upper)
    home = np.clip(np.asarray(cfg.HOME, dtype=np.float64), lower, upper)
    midpoint = (lower + upper) * 0.5
    delta = np.deg2rad(float(getattr(cfg, "IK_MULTI_SEED_PERTURBATION_DEG", 15.0)))
    seeds = [preferred, home, midpoint]
    for joint_index in (1, 2):
        for sign in (-1.0, 1.0):
            perturbed = preferred.copy()
            perturbed[joint_index] += sign * delta
            seeds.append(np.clip(perturbed, lower, upper))
    unique: list[np.ndarray] = []
    for seed in seeds:
        candidate = np.clip(np.asarray(seed, dtype=np.float64), lower, upper)
        if any(np.linalg.norm(candidate[:5] - existing[:5]) < 1e-6 for existing in unique):
            continue
        unique.append(candidate)
    return unique


def _reveal_search_variants(model, seed_q: np.ndarray) -> list[tuple[float, float, float, float, int, int]]:
    """Build a breadth-first parameter schedule for reveal-push IK.

    Each tuple contains ``lateral_fraction, height_fraction, approach_gap,
    approach_lift, tilt_degrees, seed_index``. One-factor alternatives are
    tested before combinations, so the fixed IK budget is shared across all
    useful dimensions instead of being consumed by one pose family.

    English contract / 英文契约:
        Purpose: ``_reveal_search_variants`` implements the reveal search variants step.
        Inputs: ``model``, ``seed_q``.
        Output: Returns ``list[tuple[float, float, float, float, int, int]]``.
        Flow: directly calls ``tuple``, ``float``, ``getattr``, ``_approach_gaps``, ``int``, ``push_ik_seed_candidates``; contains 6 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_reveal_search_variants`` 实现`reveal``search``variants`步骤。
        输入：``model``、``seed_q``。
        输出：返回 ``list[tuple[float, float, float, float, int, int]]``。
        流程：直接调用 ``tuple``、``float``、``getattr``、``_approach_gaps``、``int``、``push_ik_seed_candidates``；包含 6 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    lateral = tuple(float(value) for value in getattr(cfg, "BLOCKER_REVEAL_LATERAL_FRACTIONS", (0.0,)))
    heights = tuple(float(value) for value in getattr(cfg, "BLOCKER_REVEAL_CONTACT_HEIGHT_FRACTIONS", (0.5,)))
    gaps = _approach_gaps()
    lifts = tuple(float(value) for value in getattr(cfg, "CLUTTER_APPROACH_LIFT_OPTIONS", (cfg.CLUTTER_APPROACH_LIFT,)))
    tilts = tuple(int(value) for value in getattr(cfg, "BLOCKER_REVEAL_TILT_DEGREES", (0, 30, 60, 90)))
    seeds = push_ik_seed_candidates(model, seed_q)
    indexed = []
    for li, lateral_fraction in enumerate(lateral):
        for hi, height_fraction in enumerate(heights):
            for gi, gap in enumerate(gaps):
                for ai, lift in enumerate(lifts):
                    for ti, tilt in enumerate(tilts):
                        for si in range(len(seeds)):
                            indices = (li, hi, ti, gi, ai, si)
                            changed = sum(index != 0 for index in indices)
                            # Contact geometry, wrist orientation and stand-off
                            # variations precede extra IK starts at equal depth.
                            first_changed = next(
                                (index for index, value in enumerate(indices) if value != 0),
                                -1,
                            )
                            indexed.append(
                                (
                                    changed,
                                    first_changed,
                                    sum(indices),
                                    indices,
                                    lateral_fraction,
                                    height_fraction,
                                    float(gap),
                                    float(lift),
                                    int(tilt),
                                    int(si),
                                )
                            )
    indexed.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return [item[4:] for item in indexed]


def _push_forbidden_contact_geom_ids(
    model,
    contact_mode: str | None = None,
) -> set[int]:
    """Return gripper geoms that must never be the planned pushing surface.

    English contract / 英文契约:
        Purpose: ``_push_forbidden_contact_geom_ids`` implements the push forbidden contact geom ids step.
        Inputs: ``model``.
        Output: Returns ``set[int]``.
        Flow: directly calls ``set``, ``getattr``, ``int``, ``range``, ``model.geom``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_push_forbidden_contact_geom_ids`` 实现推动`forbidden`接触`geom``ids`步骤。
        输入：``model``。
        输出：返回 ``set[int]``。
        流程：直接调用 ``set``、``getattr``、``int``、``range``、``model.geom``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    names = set(push_forbidden_contact_geom_names(contact_mode))
    return {
        int(geom_id)
        for geom_id in range(model.ngeom)
        if model.geom(geom_id).name in names and int(model.geom_contype[geom_id]) != 0
    }


def _solid_blocker_guard_points(
    blocker: ClutterAABB,
    voxel_size: float,
) -> np.ndarray:
    """Fill the observation-derived blocker volume for root-clearance checks.

    English contract / 英文契约:
        Inputs: one observation-derived blocker proxy and voxel resolution.
        Output: dense 3-D guard samples spanning its conservative solid volume.
        Side effects: none.

    中文契约：
        输入：一个由观测建立的障碍代理和体素分辨率。
        输出：覆盖其保守实体体积的稠密三维守卫采样点。
        副作用：无。

    Inputs / 输入:
        ``blocker`` is an RGB-D-derived occupancy proxy. ``voxel_size`` controls
        guard resolution.
        ``blocker`` 是由 RGB-D 点云建立的障碍占用代理；``voxel_size`` 控制
        守卫采样分辨率。

    Output / 输出:
        Dense voxel centres filling the observed XY OBB (or conservative raw
        bounds) from the robot-known support plane to the observed top.
        返回填充实体体积的体素中心：XY 使用观测 OBB（不可用时使用保守 raw
        bounds），Z 从机器人已知的平台支撑面延伸到观测顶面。

    Information boundary / 信息边界:
        No MuJoCo object pose, geom size, mass, or friction is read. This is a
        conservative completion used only to prevent jaw-root intrusion.
        不读取 MuJoCo 物体位姿、几何尺寸、质量或摩擦；该保守补全只用于防止
        夹爪根部钻入障碍内部。
    """

    step = max(float(voxel_size), 1e-4)
    occupancy = blocker.occupancy
    raw_mins = np.asarray(
        blocker.raw_mins if blocker.raw_mins is not None else blocker.mins,
        dtype=np.float64,
    )
    raw_maxs = np.asarray(
        blocker.raw_maxs if blocker.raw_maxs is not None else blocker.maxs,
        dtype=np.float64,
    )
    z_min = min(float(PLAT_TOP), float(raw_mins[2]))
    z_max = max(float(raw_maxs[2]), z_min + step)
    z_values = np.arange(z_min, z_max + 0.5 * step, step, dtype=np.float64)

    if occupancy is not None:
        half = np.maximum(np.asarray(occupancy.obb_half_xy, dtype=np.float64), step)
        x_values = np.arange(-half[0], half[0] + 0.5 * step, step, dtype=np.float64)
        y_values = np.arange(-half[1], half[1] + 0.5 * step, step, dtype=np.float64)
        local_x, local_y, grid_z = np.meshgrid(
            x_values,
            y_values,
            z_values,
            indexing="ij",
        )
        local_xy = np.column_stack([local_x.ravel(), local_y.ravel()])
        world_xy = (
            np.asarray(occupancy.obb_center_xy, dtype=np.float64)
            + local_xy @ np.asarray(occupancy.obb_axes_xy, dtype=np.float64).T
        )
        return np.column_stack([world_xy, grid_z.ravel()])

    mins_xy = np.minimum(raw_mins[:2], raw_maxs[:2])
    maxs_xy = np.maximum(raw_mins[:2], raw_maxs[:2])
    x_values = np.arange(mins_xy[0], maxs_xy[0] + 0.5 * step, step, dtype=np.float64)
    y_values = np.arange(mins_xy[1], maxs_xy[1] + 0.5 * step, step, dtype=np.float64)
    grid_x, grid_y, grid_z = np.meshgrid(
        x_values,
        y_values,
        z_values,
        indexing="ij",
    )
    return np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])


def _forbidden_push_contact_reason(
    mujoco,
    model,
    q: np.ndarray,
    blocker: ClutterAABB,
    translation_xy: np.ndarray,
    probe=None,
    fixed_root_graze_tolerance: float = 0.0,
    root_clearance_margin: float = 0.0,
    contact_mode: str | None = None,
) -> str | None:
    """Check jaw-root clearance against observation-derived blocker occupancy.

    Inputs are a robot joint pose, the segmented blocker occupancy, and the
    blocker translation expected at that point in the shove.  Only robot FK and
    RGB-D voxels are used; simulator object pose and collision truth are not.

    English contract / 英文契约:
        Purpose: ``_forbidden_push_contact_reason`` implements the forbidden push contact reason step.
        Inputs: ``mujoco``, ``model``, ``q``, ``blocker``, ``translation_xy``, ``probe``, ``fixed_root_graze_tolerance``, ``root_clearance_margin``.
        Output: Returns ``str | None``.
        Flow: directly calls ``getattr``, ``len``, ``np.asarray(occupancy.voxel_points, dtype=np.float64).copy``, ``np.asarray``, ``np.asarray(blocker.points, dtype=np.float64).reshape(-1, 3).copy``, ``np.asarray(blocker.points, dtype=np.float64).reshape``; contains 7 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_forbidden_push_contact_reason`` 实现`forbidden`推动接触`reason`步骤。
        输入：``mujoco``、``model``、``q``、``blocker``、``translation_xy``、``probe``、``fixed_root_graze_tolerance``、``root_clearance_margin``。
        输出：返回 ``str | None``。
        流程：直接调用 ``getattr``、``len``、``np.asarray(occupancy.voxel_points, dtype=np.float64).copy``、``np.asarray``、``np.asarray(blocker.points, dtype=np.float64).reshape(-1, 3).copy``、``np.asarray(blocker.points, dtype=np.float64).reshape``；包含 7 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    if not getattr(cfg, "CLUTTER_PUSH_GEOMETRY_GUARD", True):
        return None
    occupancy = blocker.occupancy
    if occupancy is not None and len(occupancy.voxel_points):
        points = np.asarray(occupancy.voxel_points, dtype=np.float64).copy()
    else:
        # Survey-gated conservative proxies intentionally omit the uncertain
        # PCA-OBB but carry raw RGB-D voxels in ``blocker.points``.
        # 保守代理故意不使用不可信 OBB，但不得因此绕过机器人根部避碰。
        points = np.asarray(blocker.points, dtype=np.float64).reshape(-1, 3).copy()
        if not len(points):
            return "push_geometry:occupancy_missing"
    voxel_size = (
        float(occupancy.voxel_size)
        if occupancy is not None
        else float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004))
    )
    if float(root_clearance_margin) > 0.0:
        # A surface-only cloud can leave large empty gaps through the object
        # interior. Dual-tip root safety therefore checks a conservative solid
        # completion while the intended pads remain exempt.
        # 表面点云内部存在空洞；双爪尖根部安全检查改用保守实体补全，而预期
        # 接触的两个夹垫仍不属于禁止几何。
        points = _solid_blocker_guard_points(blocker, voxel_size)
    points[:, :2] += np.asarray(translation_xy, dtype=np.float64)[:2]
    probe = mujoco.MjData(model) if probe is None else probe
    probe.qpos[:6] = np.asarray(q, dtype=np.float64)[:6]
    probe.qvel[:] = 0.0
    mujoco.mj_forward(model, probe)
    margin = float(getattr(cfg, "CLUTTER_PUSH_GEOMETRY_MARGIN", 0.001))
    margin += 0.5 * voxel_size
    for geom_id in _push_forbidden_contact_geom_ids(model, contact_mode):
        geom_name = model.geom(geom_id).name
        geom_margin = margin + (
            max(float(root_clearance_margin), 0.0)
            if geom_name in {"fixed_root_col", "moving_root_col"}
            else 0.0
        )
        touches_guard = observed_path_safety._points_touch_geom(
            mujoco,
            int(model.geom_type[geom_id]),
            model.geom_size[geom_id],
            probe.geom_xpos[geom_id],
            probe.geom_xmat[geom_id].reshape(3, 3),
            float(model.geom_rbound[geom_id]),
            points,
            geom_margin,
        )
        if not touches_guard:
            continue
        tolerance = max(float(fixed_root_graze_tolerance), 0.0)
        if geom_name == "fixed_root_col" and tolerance > 0.0:
            # The normal guard includes voxel uncertainty plus a safety margin.
            # For the explicitly controlled group-push brush, reject only when
            # observed points penetrate the root's shrunken primitive by more
            # than the configured cap. / 通用守卫含体素不确定性
            # 与安全膨胀；受控轻擦仅在观测点深入缩小后的根部几何
            # 超过阈值时拒绝。
            deep_overlap = observed_path_safety._points_touch_geom(
                mujoco,
                int(model.geom_type[geom_id]),
                model.geom_size[geom_id],
                probe.geom_xpos[geom_id],
                probe.geom_xmat[geom_id].reshape(3, 3),
                float(model.geom_rbound[geom_id]),
                points,
                -tolerance,
            )
            if not deep_overlap:
                continue
        return f"push_geometry:{geom_name}"
    return None


def _robot_platform_contact_reason(
    mujoco,
    model,
    q: np.ndarray,
    probe=None,
) -> str | None:
    """Reject a push pose where any robot collision geom touches the platform.

    English contract / 英文契约:
        Inputs: MuJoCo kinematics, robot model, one candidate joint pose, and an
        optional scratch data object.
        Output: ``None`` when clear, otherwise the colliding robot-geometry name.
        Side effects: only the supplied scratch data is updated.

    中文契约：
        输入：MuJoCo 运动学、机器人模型、候选关节姿态和可选临时数据。
        输出：无碰撞时返回 ``None``，否则返回碰撞机器人几何名称。
        副作用：只更新传入的临时数据。

    Inputs / 输入:
        Robot model and one planned arm pose.  The platform is fixed workspace
        geometry; no movable-object pose is read.
        机器人模型与一个规划关节姿态。平台属于固定工作区几何，不读取任何
        可动物体位姿。

    Output / 输出:
        ``None`` when platform clearance is positive, otherwise the colliding
        robot geometry name.
        平台净空为正时返回 ``None``，否则返回发生碰撞的机器人几何名称。
    """

    try:
        platform_id = int(model.geom("platform").id)
    except KeyError:
        return None
    robot_ids = set(observed_path_safety.robot_collision_geom_ids(model))
    if not robot_ids:
        return None
    probe = mujoco.MjData(model) if probe is None else probe
    probe.qpos[:6] = np.asarray(q, dtype=np.float64)[:6]
    probe.qvel[:] = 0.0
    mujoco.mj_forward(model, probe)
    for contact_index in range(probe.ncon):
        contact = probe.contact[contact_index]
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        if geom1 == platform_id and geom2 in robot_ids:
            return f"platform_geometry:{model.geom(geom2).name}"
        if geom2 == platform_id and geom1 in robot_ids:
            return f"platform_geometry:{model.geom(geom1).name}"
    return None


def _target_push_contact_reason(
    mujoco,
    model,
    q: np.ndarray,
    target_points: np.ndarray | None,
    probe=None,
) -> str | None:
    """Reject any robot geometry entering the observation-derived target cloud.

    Pads may intentionally touch the blocker, but no part of the robot may use
    the target as a pushing support. / 夹垫可以有意接触当前障碍，但机器人
    任何几何都不得把目标当作推动支点。

    English contract / 英文契约:
        Purpose: ``_target_push_contact_reason`` implements the target push contact reason step.
        Inputs: ``mujoco``, ``model``, ``q``, ``target_points``, ``probe``.
        Output: Returns ``str | None``.
        Flow: directly calls ``np.asarray(target_points, dtype=np.float64).reshape``, ``np.asarray``, ``len``, ``mujoco.MjData``, ``mujoco.mj_forward``, ``float``; contains 4 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_target_push_contact_reason`` 实现目标推动接触`reason`步骤。
        输入：``mujoco``、``model``、``q``、``target_points``、``probe``。
        输出：返回 ``str | None``。
        流程：直接调用 ``np.asarray(target_points, dtype=np.float64).reshape``、``np.asarray``、``len``、``mujoco.MjData``、``mujoco.mj_forward``、``float``；包含 4 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    if target_points is None:
        return None
    points = np.asarray(target_points, dtype=np.float64).reshape(-1, 3)
    if len(points) < 3:
        return None
    probe = mujoco.MjData(model) if probe is None else probe
    probe.qpos[:6] = np.asarray(q, dtype=np.float64)[:6]
    probe.qvel[:] = 0.0
    mujoco.mj_forward(model, probe)
    margin = float(getattr(cfg, "CLUTTER_PUSH_TARGET_GEOMETRY_MARGIN", 0.002))
    for geom_id in observed_path_safety.robot_collision_geom_ids(model):
        if observed_path_safety._points_touch_geom(
            mujoco,
            int(model.geom_type[geom_id]),
            model.geom_size[geom_id],
            probe.geom_xpos[geom_id],
            probe.geom_xmat[geom_id].reshape(3, 3),
            float(model.geom_rbound[geom_id]),
            points,
            margin,
        ):
            return f"target_geometry:{model.geom(geom_id).name or f'geom{geom_id}'}"
    return None


def bounded_push_lag_limit(
    blocker: ClutterAABB,
    shove_distance: float,
) -> tuple[float | None, str]:
    """Return an observation-derived maximum blocker lag behind the pad.

    Inputs / 输入:
        blocker: segmented RGB-D occupancy used by the push planner.
        shove_distance: planned blocker translation in metres.

    Outputs / 输出:
        ``(lag_metres, mode)``. A finite distance enables the bounded envelope.
        ``None`` preserves the stationary-plus-ideal worst-case guard when the
        feature is disabled or the observation is uncertain/unstable.

    The bound uses occupancy confidence and support stability only. Object pose,
    mass, friction, contact truth, and MuJoCo body state are not consumed.

    中文：仅根据观测占用置信度和支撑稳定性估计障碍最多落后夹垫多少。
    返回 ``None`` 时保留原来的“障碍可能全程静止”守卫；不读取仿真物体
    位姿、质量、摩擦或接触真值。

    English contract / 英文契约:
        Purpose: ``bounded_push_lag_limit`` implements the bounded push lag limit step.
        Inputs: ``blocker``, ``shove_distance``.
        Output: Returns ``tuple[float | None, str]``.
        Flow: directly calls ``max``, ``float``, ``bool``, ``getattr``, ``blocker_action_policy.assess_blocker_action``, ``np.clip``; contains 6 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``bounded_push_lag_limit`` 实现`bounded`推动`lag``limit`步骤。
        输入：``blocker``、``shove_distance``。
        输出：返回 ``tuple[float | None, str]``。
        流程：直接调用 ``max``、``float``、``bool``、``getattr``、``blocker_action_policy.assess_blocker_action``、``np.clip``；包含 6 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    planned = max(float(shove_distance), 0.0)
    if planned <= 1e-9:
        return 0.0, "zero_travel"
    if not bool(getattr(cfg, "CLUTTER_PUSH_BOUNDED_LAG_ENABLED", False)):
        return None, "feature_disabled"
    occupancy = blocker.occupancy
    if occupancy is None:
        return None, "occupancy_unavailable"
    if bool(occupancy.uncertain):
        return None, "occupancy_uncertain"
    minimum_confidence = float(
        getattr(cfg, "CLUTTER_PUSH_BOUNDED_LAG_MIN_CONFIDENCE", 0.80)
    )
    confidence = float(occupancy.confidence)
    if confidence < minimum_confidence:
        return None, "occupancy_low_confidence"
    assessment = blocker_action_policy.assess_blocker_action(occupancy)
    if not bool(assessment.push_stable):
        return None, "support_unstable"

    minimum = max(
        0.0,
        float(getattr(cfg, "CLUTTER_PUSH_BOUNDED_LAG_MIN_DISTANCE", 0.008)),
    )
    maximum = max(
        minimum,
        float(getattr(cfg, "CLUTTER_PUSH_BOUNDED_LAG_MAX_DISTANCE", 0.018)),
    )
    confidence_quality = float(
        np.clip(
            (confidence - minimum_confidence) / max(1.0 - minimum_confidence, 1e-6),
            0.0,
            1.0,
        )
    )
    stability_floor = float(getattr(cfg, "BLOCKER_PUSH_STABILITY_MIN", 0.45))
    support_quality = float(
        np.clip(
            (float(assessment.support_ratio) - stability_floor)
            / max(1.0 - stability_floor, 1e-6),
            0.0,
            1.0,
        )
    )
    quality = 0.65 * confidence_quality + 0.35 * support_quality
    lag = maximum - quality * (maximum - minimum)
    return min(planned, float(lag)), "bounded_observed"


def shove_lag_translations(
    translation: np.ndarray,
    fraction: float,
    lag_bound: float | None,
) -> tuple[np.ndarray, ...]:
    """Return blocker translations spanning the plausible friction-lag envelope.

    A finite bound checks multiple positions from ``pad_progress - lag`` to the
    ideal pad-following pose. ``None`` exactly preserves the legacy stationary
    and ideal endpoint checks.

    中文：有限滞后时，在“夹垫进度减最大滞后”与理想随动位置之间均匀采样；
    ``None`` 时精确保留旧版的静止位置与理想位置双端检查。

    English contract / 英文契约:
        Purpose: ``shove_lag_translations`` implements the shove lag translations step.
        Inputs: ``translation``, ``fraction``, ``lag_bound``.
        Output: Returns ``tuple[np.ndarray, ...]``.
        Flow: directly calls ``np.asarray``, ``float``, ``np.clip``, ``np.zeros``, ``np.linalg.norm``, ``max``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``shove_lag_translations`` 实现`shove``lag``translations`步骤。
        输入：``translation``、``fraction``、``lag_bound``。
        输出：返回 ``tuple[np.ndarray, ...]``。
        流程：直接调用 ``np.asarray``、``float``、``np.clip``、``np.zeros``、``np.linalg.norm``、``max``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    total = np.asarray(translation, dtype=float)[:2]
    fraction = float(np.clip(fraction, 0.0, 1.0))
    ideal = total * fraction
    if lag_bound is None:
        return (np.zeros(2, dtype=float), ideal)
    distance = float(np.linalg.norm(total))
    if distance <= 1e-9:
        return (np.zeros(2, dtype=float),)
    progress = distance * fraction
    lower_progress = max(0.0, progress - max(float(lag_bound), 0.0))
    sample_count = max(
        2,
        int(getattr(cfg, "CLUTTER_PUSH_BOUNDED_LAG_SAMPLES", 4)),
    )
    direction = total / distance
    samples = np.linspace(lower_progress, progress, sample_count)
    return tuple(direction * float(value) for value in np.unique(np.round(samples, 12)))


def push_geometry_path_reason(
    mujoco,
    model,
    blocker: ClutterAABB,
    waypoints: list[np.ndarray],
    contact: np.ndarray,
    end: np.ndarray,
    target_points: np.ndarray | None = None,
    theta: float | None = None,
    jaw_side_sign: float | None = None,
    fixed_root_graze_tolerance: float = 0.0,
    lag_bound_override: float | None = None,
    approach_start_q: np.ndarray | None = None,
    sample_count_override: int | None = None,
    root_clearance_margin: float = 0.0,
    approach_transit_waypoints: tuple[np.ndarray, ...] = (),
    contact_mode: str | None = None,
) -> str | None:
    """Reject a push path entering observed blocker roots or target occupancy.

    The approach assumes a stationary blocker.  During the contact-to-end
    segment the observed occupancy is translated by the planned shove fraction,
    preventing the terminal pose from being checked against a stale object
    location.  Pads are intentionally not in the forbidden geometry set.

    English contract / 英文契约:
        Purpose: ``push_geometry_path_reason`` implements the push geometry path reason step.
        Inputs: ``mujoco``, ``model``, ``blocker``, ``waypoints``, ``contact``, ``end``, ``target_points``, ``theta``, ``jaw_side_sign``, ``fixed_root_graze_tolerance``, ``lag_bound_override``, ``approach_start_q``, ``sample_count_override``, ``root_clearance_margin``, ``approach_transit_waypoints``.
        Output: Returns ``str | None``.
        Flow: directly calls ``getattr``, ``len``, ``np.asarray``, ``_unit``, ``np.array``, ``np.sin``; contains 14 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``push_geometry_path_reason`` 实现推动几何路径`reason`步骤。
        输入：``mujoco``、``model``、``blocker``、``waypoints``、``contact``、``end``、``target_points``、``theta``、``jaw_side_sign``、``fixed_root_graze_tolerance``、``lag_bound_override``、``approach_start_q``、``sample_count_override``、``root_clearance_margin``、``approach_transit_waypoints``。
        输出：返回 ``str | None``。
        流程：直接调用 ``getattr``、``len``、``np.asarray``、``_unit``、``np.array``、``np.sin``；包含 14 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    if not getattr(cfg, "CLUTTER_PUSH_GEOMETRY_GUARD", True):
        return None
    if len(waypoints) < 4:
        return "push_geometry:invalid_waypoints"
    converted_waypoints = [np.asarray(q, dtype=float) for q in waypoints]
    q_above, q_pre, q_contact = converted_waypoints[:3]
    push_waypoints = converted_waypoints[3:]
    q_end = push_waypoints[-1]
    direction = _unit(np.asarray(end, dtype=float)[:2] - np.asarray(contact, dtype=float)[:2])
    if theta is not None and direction is not None:
        # IK uses a soft orientation term, but execution requires hard alignment
        # of the two axes that define the pushing pad frame.
        # IK 姿态项是软目标，但执行前夹垫推动坐标系的两条关键轴必须硬性对齐。
        push3 = np.array([direction[0], direction[1], 0.0], dtype=float)
        perpendicular = np.array([direction[1], -direction[0], 0.0], dtype=float)
        selected_contact_mode = (
            push_contact_mode() if contact_mode is None else str(contact_mode)
        )
        root_face_mode = selected_contact_mode == "fixed_root"
        desired_x = (
            push3
            if root_face_mode
            else np.sin(float(theta)) * push3
            + np.cos(float(theta)) * np.array([0.0, 0.0, -1.0], dtype=float)
        )
        minimum_alignment = float(getattr(cfg, "CLUTTER_PUSH_MIN_AXIS_ALIGNMENT", 0.97))
        # Audit the same physical frame that IK controlled. ``gripperframe``
        # carries a local calibration rotation and cannot represent the
        # fixed-root box normal. / 守卫必须复核 IK 实际控制的物理坐标系；
        # ``gripperframe`` 带局部标定旋转，不能代表固定根部碰撞盒的法向。
        orientation_site_id = model.site(
            _push_position_site_name(model, selected_contact_mode)
            if root_face_mode
            else "gripperframe"
        ).id
        orientation_probe = mujoco.MjData(model)
        orientation_waypoints = [
            ("pre", q_pre),
            ("contact", q_contact),
            *[
                (f"shove_{index}", q)
                for index, q in enumerate(push_waypoints, start=1)
            ],
        ]
        for phase, q in orientation_waypoints:
            orientation_probe.qpos[:6] = q[:6]
            orientation_probe.qvel[:] = 0.0
            mujoco.mj_forward(model, orientation_probe)
            rotation = orientation_probe.site_xmat[orientation_site_id].reshape(3, 3)
            x_alignment = float(np.dot(rotation[:, 0], desired_x))
            signed_z_alignment = float(np.dot(rotation[:, 2], perpendicular))
            z_alignment = (
                abs(signed_z_alignment)
                if jaw_side_sign is None
                else signed_z_alignment
                * (1.0 if float(jaw_side_sign) >= 0.0 else -1.0)
            )
            if (
                (abs(x_alignment) if root_face_mode else x_alignment)
                < minimum_alignment
            ) or (
                not root_face_mode and z_alignment < minimum_alignment
            ):
                return f"push_orientation:{phase}"
    sample_count = max(
        int(
            getattr(cfg, "CLUTTER_PUSH_GEOMETRY_SAMPLES", 7)
            if sample_count_override is None
            else sample_count_override
        ),
        2,
    )
    zero = np.zeros(2, dtype=float)
    probe = mujoco.MjData(model)
    approach_segments = []
    if approach_start_q is not None:
        approach_chain = [
            np.asarray(approach_start_q, dtype=float),
            *[
                np.asarray(q, dtype=float)
                for q in approach_transit_waypoints
            ],
            q_above,
        ]
        for index, (start_q, goal_q) in enumerate(
            zip(approach_chain, approach_chain[1:])
        ):
            phase = (
                "start_to_above"
                if len(approach_chain) == 2
                else f"transit_{index}"
            )
            approach_segments.append((phase, start_q, goal_q))
    approach_segments.extend(
        [
            ("above_to_pre", q_above, q_pre),
            ("pre_to_contact", q_pre, q_contact),
        ]
    )
    for phase, start_q, goal_q in approach_segments:
        for fraction in np.linspace(0.0, 1.0, sample_count):
            q = start_q + (goal_q - start_q) * float(fraction)
            platform_reason = _robot_platform_contact_reason(
                mujoco,
                model,
                q,
                probe=probe,
            )
            if platform_reason is not None:
                return f"{platform_reason}:{phase}"
            target_reason = _target_push_contact_reason(
                mujoco, model, q, target_points, probe=probe
            )
            if target_reason is not None:
                return f"{target_reason}:{phase}"
            reason = _forbidden_push_contact_reason(
                mujoco,
                model,
                q,
                blocker,
                zero,
                probe=probe,
                fixed_root_graze_tolerance=fixed_root_graze_tolerance,
                root_clearance_margin=root_clearance_margin,
                contact_mode=contact_mode,
            )
            if reason is not None:
                return f"{reason}:{phase}"
    translation = np.asarray(end, dtype=float)[:2] - np.asarray(contact, dtype=float)[:2]
    if lag_bound_override is None:
        lag_bound, _ = bounded_push_lag_limit(
            blocker, float(np.linalg.norm(translation))
        )
    else:
        lag_bound = max(float(lag_bound_override), 0.0)
    push_chain = [q_contact, *push_waypoints]
    push_segment_count = len(push_chain) - 1
    for segment_index, (start_q, goal_q) in enumerate(
        zip(push_chain, push_chain[1:])
    ):
        for local_fraction in np.linspace(0.0, 1.0, sample_count):
            q = start_q + (goal_q - start_q) * float(local_fraction)
            fraction = (
                float(segment_index) + float(local_fraction)
            ) / float(push_segment_count)
            platform_reason = _robot_platform_contact_reason(
                mujoco,
                model,
                q,
                probe=probe,
            )
            if platform_reason is not None:
                return f"{platform_reason}:shove"
            target_reason = _target_push_contact_reason(
                mujoco, model, q, target_points, probe=probe
            )
            if target_reason is not None:
                return f"{target_reason}:shove"
            # A confident, support-stable observation uses a bounded lag
            # interval. Uncertain occupancy keeps the legacy stationary-plus-
            # ideal guard. / 高置信稳定障碍检查有限滞后区间；不确定障碍保留
            # 旧版的静止位置与理想随动位置守卫。
            translations = shove_lag_translations(
                translation,
                fraction,
                lag_bound,
            )
            for blocker_translation in translations:
                reason = _forbidden_push_contact_reason(
                    mujoco,
                    model,
                    q,
                    blocker,
                    blocker_translation,
                    probe=probe,
                    fixed_root_graze_tolerance=fixed_root_graze_tolerance,
                    root_clearance_margin=root_clearance_margin,
                    contact_mode=contact_mode,
                )
                if reason is not None:
                    return f"{reason}:shove_lag_guard"
    return None


def _approach_gaps() -> tuple[float, ...]:
    """Return low approach gaps without duplicating lift-only variants.

    English contract / 英文契约:
        Purpose: ``_approach_gaps`` implements the approach gaps step.
        Inputs: none.
        Output: Returns ``tuple[float, ...]``.
        Flow: directly calls ``tuple``, ``float``, ``getattr``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_approach_gaps`` 实现接近`gaps`步骤。
        输入：无。
        输出：返回 ``tuple[float, ...]``。
        流程：直接调用 ``tuple``、``float``、``getattr``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    return tuple(float(v) for v in getattr(cfg, "CLUTTER_APPROACH_GAP_OPTIONS", (cfg.CLUTTER_APPROACH_GAP,)))


def incremental_clearance_allowed(
    gap_before: float,
    gap_after: float,
    shove_distance: float,
) -> tuple[bool, str]:
    """Check whether a short push makes enough safe progress to justify a rescan.

    Inputs are observation-derived XY gaps and the planned shove distance.
    Output is ``(allowed, reason)``. This helper does not use simulator object
    pose truth and does not relax IK, platform, or collision constraints.

    English contract / 英文契约:
        Purpose: ``incremental_clearance_allowed`` implements the incremental clearance allowed step.
        Inputs: ``gap_before``, ``gap_after``, ``shove_distance``.
        Output: Returns ``tuple[bool, str]``.
        Flow: directly calls ``getattr``, ``float``; contains 3 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``incremental_clearance_allowed`` 实现`incremental`净空`allowed`步骤。
        输入：``gap_before``、``gap_after``、``shove_distance``。
        输出：返回 ``tuple[bool, str]``。
        流程：直接调用 ``getattr``、``float``；包含 3 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    if not getattr(cfg, "CLUTTER_LOCAL_CLEAR_INCREMENTAL", True):
        return False, "incremental_disabled"
    max_shove = float(getattr(cfg, "CLUTTER_LOCAL_CLEAR_INCREMENTAL_MAX_SHOVE", 0.05))
    if float(shove_distance) > max_shove + 1e-9:
        return False, "incremental_shove_too_long"
    min_progress = float(getattr(cfg, "CLUTTER_LOCAL_CLEAR_MIN_GAP_PROGRESS", 0.012))
    if float(gap_after) - float(gap_before) < min_progress:
        return False, "insufficient_gap_progress"
    return True, "incremental_progress"


# Local target-workspace clearing / 目标工作区局部清障


def plan_local_clear_push(
    mujoco,
    model,
    blocker: ClutterAABB,
    target_points: np.ndarray,
    seed_q: np.ndarray,
    clutter: list[ClutterAABB] | None = None,
    target_keepout: float | None = None,
    grasp_clearance: float | None = None,
    engage_xy: np.ndarray | None = None,
    jaw_axis: np.ndarray | None = None,
    avoid_clutter: bool = True,
    exclude_edges: set[str] | None = None,
    diagnostics: dict[str, object] | None = None,
    allow_conservative_uncertain: bool = False,
    group_members: tuple[ClutterAABB, ...] | None = None,
) -> PushPlan | None:
    """Plan the smallest short push that clears a blocker from the grasp area.

    Inputs:
        blocker: visible clutter AABB to nudge.
        target_points: current target cloud; used for target keepout and clear distance.
        seed_q: current robot joint seed for the push IK.
        clutter: other visible clutter AABBs for simplified corridor avoidance.
        engage_xy/jaw_axis: optional grasp-candidate context for direction ranking.
        allow_conservative_uncertain: permit the caller's survey-gated raw-bounds
            fallback for an originally hidden target scene.
        group_members: optional adjacent large blockers translated together;
            ``blocker`` remains the only intended robot contact.
            可选的相邻大型障碍组；``blocker`` 仍是唯一预期机械臂接触对象。

    Output:
        A PushPlan tagged with strategy="local_clear", or None if every short
        shove is unsafe, unreachable, or still leaves the blocker too close.
        exclude_edges supports guarded reactive retries after a real approach
        collision. diagnostics receives observation/kinematics-only rejection
        reasons and never contains simulator object truth.

    English contract / 英文契约:
        Purpose: ``plan_local_clear_push`` implements the plan local clear push step.
        Inputs: ``mujoco``, ``model``, ``blocker``, ``target_points``, ``seed_q``, ``clutter``, ``target_keepout``, ``grasp_clearance``, ``engage_xy``, ``jaw_axis``, ``avoid_clutter``, ``exclude_edges``, ``diagnostics``, ``allow_conservative_uncertain``, ``group_members``.
        Output: Returns ``PushPlan | None``.
        Flow: directly calls ``getattr``, ``blocker_push_readiness``, ``conservative_push_proxy``, ``diagnostics.update``, ``_target_aabb``, ``_target_xy``; contains 62 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``plan_local_clear_push`` 实现规划局部清障推动步骤。
        输入：``mujoco``、``model``、``blocker``、``target_points``、``seed_q``、``clutter``、``target_keepout``、``grasp_clearance``、``engage_xy``、``jaw_axis``、``avoid_clutter``、``exclude_edges``、``diagnostics``、``allow_conservative_uncertain``、``group_members``。
        输出：返回 ``PushPlan | None``。
        流程：直接调用 ``getattr``、``blocker_push_readiness``、``conservative_push_proxy``、``diagnostics.update``、``_target_aabb``、``_target_xy``；包含 62 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    if not getattr(cfg, "CLUTTER_LOCAL_CLEAR_ENABLED", True):
        return None
    uncertainty_source_blocker = blocker
    ready, readiness_reason = blocker_push_readiness(blocker)
    conservative_proxy_used = False
    if not ready:
        if allow_conservative_uncertain and readiness_reason == "occupancy_uncertain":
            try:
                blocker = conservative_push_proxy(blocker)
                conservative_proxy_used = True
            except ValueError:
                if diagnostics is not None:
                    diagnostics.update({"blocker": blocker.name, "reason": "raw_observation_missing"})
                return None
            if diagnostics is not None:
                diagnostics.update(
                    {
                        "blocker": blocker.name,
                        "observation_mode": "conservative_raw_bounds",
                        "readiness_override": "hidden_target_environment_survey_completed",
                    }
                )
        else:
            if diagnostics is not None:
                diagnostics.update({"blocker": blocker.name, "reason": readiness_reason})
            return None
    target_box = _target_aabb(target_points)
    target_xy = _target_xy(target_points)
    if target_box is None or target_xy is None:
        return None
    target_min, target_max = target_box
    target_keepout = cfg.CLUTTER_LOCAL_CLEAR_KEEP_OUT if target_keepout is None else target_keepout
    clear_gap = cfg.CLUTTER_GRASP_CLEARANCE if grasp_clearance is None else grasp_clearance
    clear_gap = max(float(clear_gap), float(target_keepout))
    center = blocker.center
    half = blocker.half
    pz, estimated_height = blocker_push_contact_height(blocker)
    if conservative_proxy_used:
        # The raw envelope can describe a tall blocker whose jaw roots collide
        # at the usual mid-height contact. Lift the pad modestly, while keeping
        # it below the observed top by one voxel. / 保守代理可能是高障碍；
        # 夹垫略微上移以绕开根部，但始终低于观测顶面一个体素。
        fraction = float(getattr(cfg, "TARGET_SEARCH_CONSERVATIVE_PUSH_CONTACT_FRACTION", 0.60))
        maximum = float(getattr(cfg, "TARGET_SEARCH_CONSERVATIVE_PUSH_CONTACT_MAX", 0.065))
        voxel = float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004))
        elevated_offset = min(fraction * estimated_height, maximum, max(estimated_height - voxel, 0.0))
        pz = max(float(pz), float(PLAT_TOP + elevated_offset))

    push_group, group_reason = _prepared_group_members(
        blocker,
        group_members,
        allow_conservative_uncertain,
    )
    if push_group is None:
        if diagnostics is not None:
            diagnostics.update({"blocker": blocker.name, "reason": group_reason})
        return None
    group_names = tuple(item.name for item in push_group)
    contact_profile = scale_aware_push_contact_mode(
        blocker,
        len(push_group),
        estimated_height,
    )
    root_push = contact_profile == "fixed_root"
    if root_push:
        voxel = (
            float(blocker.occupancy.voxel_size)
            if blocker.occupancy is not None
            else float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004))
        )
        root_floor_offset = float(
            getattr(
                cfg,
                "CLUTTER_PUSH_ROOT_MIN_HEIGHT_ABOVE_SUPPORT",
                0.068,
            )
        )
        root_top_offset = max(float(estimated_height) - voxel, 0.0)
        if root_floor_offset > root_top_offset:
            if diagnostics is not None:
                diagnostics.update(
                    {
                        "blocker": blocker.name,
                        "reason": "root_contact_surface_too_short",
                        "root_min_height": float(PLAT_TOP + root_floor_offset),
                        "observed_top_height": float(PLAT_TOP + root_top_offset),
                    }
                )
            return None
        pz = max(float(pz), float(PLAT_TOP + root_floor_offset))
    passive_centers = [item.center[:2] for item in push_group if item.name != blocker.name]
    transfer_direction = (
        _unit(np.mean(passive_centers, axis=0) - blocker.center[:2])
        if passive_centers
        else None
    )
    if len(push_group) > 1 and root_push:
        # Centre the broad root face near the observed side-face centre.  This
        # lowers planar yaw sensitivity without demanding an infeasible fixed
        # vertical fingertip pose from the five-DOF arm.
        # 宽根部推面靠近观测侧面中心受力，降低平面偏航敏感性，同时不要求
        # 五自由度机械臂保持不可实现的竖直双爪尖姿态。
        group_fraction = float(
            getattr(cfg, "ADJACENT_GROUP_PUSH_CONTACT_HEIGHT_FRACTION", 0.55)
        )
        group_maximum = float(
            getattr(cfg, "ADJACENT_GROUP_PUSH_CONTACT_HEIGHT_MAX", 0.065)
        )
        root_offset = max(
            root_floor_offset,
            min(
            group_fraction * estimated_height,
            group_maximum,
            max(estimated_height - float(cfg.OCCUPANCY_VOXEL_SIZE), 0.0),
            ),
        )
        pz = float(PLAT_TOP + root_offset)
    elif len(push_group) > 1:
        # The fixed pad sits below thicker jaw-root geometry. A tall contact
        # member therefore needs a higher side contact so the roots clear its
        # observed upper side. Keep the pad below the observed top by one voxel;
        # this is still a pad-only push and does not legalize root contact.
        # 固定夹垫上方是更厚的夹爪根部。整体推动高障碍时提高侧面接触点，
        # 但至少低于观测顶面一个体素；根部接触仍然不合法。
        voxel = (
            float(blocker.occupancy.voxel_size)
            if blocker.occupancy is not None
            else float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004))
        )
        group_fraction = float(
            getattr(cfg, "ADJACENT_GROUP_PUSH_CONTACT_HEIGHT_FRACTION", 0.65)
        )
        group_maximum = float(
            getattr(cfg, "ADJACENT_GROUP_PUSH_CONTACT_HEIGHT_MAX", 0.070)
        )
        group_offset = min(
            group_fraction * estimated_height,
            group_maximum,
            max(estimated_height - voxel, voxel),
        )
        pz = max(float(pz), float(PLAT_TOP + group_offset))

    away = _unit(center[:2] - target_xy)
    direction_candidates = []
    if transfer_direction is not None:
        # Stability-first group mode owns the complete XY direction set.
        # Do not append target-away, tangent, jaw-axis, or world-axis fans:
        # even a small accepted deviation can shear a touching pair apart.
        # 稳定优先的整组模式独占全部 XY 方向；不再追加远离目标、切向、
        # 夹爪轴或世界轴候选，避免微小斜向分量剪开紧贴障碍。
        direction_candidates.extend(adjacent_group_direction_candidates(transfer_direction))
    else:
        direction_candidates.append(center[:2] - target_xy)
        if away is not None:
            tangent = np.array([away[1], -away[0]], dtype=float)
            # Workspace-exit fan / 退出工作区方向扇：除了直接远离目标，
            # 同时尝试两侧斜推。目标与障碍紧贴时，正对目标的推面往往
            # 放不下夹垫；大于 1 的权重会生成以侧向为主、仍少量远离目标
            # 的方向。18 mm 目标保护距离与完整几何守卫均不放宽。
            for tangent_weight in (0.35, 0.70, 1.00, 1.50, 2.00, 3.00):
                direction_candidates.extend(
                    [away + tangent_weight * tangent, away - tangent_weight * tangent]
                )
            direction_candidates.extend([tangent, -tangent])
        if engage_xy is not None:
            direction_candidates.append(center[:2] - np.asarray(engage_xy, dtype=float)[:2])
        if jaw_axis is not None:
            jaw = _unit(np.asarray(jaw_axis, dtype=float)[:2])
            if jaw is not None:
                direction_candidates.extend(
                    [jaw, -jaw, np.array([jaw[1], -jaw[0]]), np.array([-jaw[1], jaw[0]])]
                )
        direction_candidates.extend(
            [
                center[:2],
                np.array([0.0, 1.0]),
                np.array([0.0, -1.0]),
                np.array([1.0, 0.0]),
                np.array([-1.0, 0.0]),
            ]
        )
    directions = _unique_dirs(
        direction_candidates,
        cosine_threshold=0.995 if len(push_group) > 1 else 0.97,
    )
    if len(push_group) > 1:
        directions = [
            direction
            for direction in directions
            if _group_direction_is_transmissive(direction, blocker, push_group)
        ]
    excluded = set(exclude_edges or set())
    blocked_edges: dict[str, str] = {}
    direction_diagnostics: dict[str, dict[str, object]] = {}
    rejection_counts: dict[str, dict[str, int]] = {}
    feasible_ik_attempts: list[dict[str, object]] = []
    best_ik_by_edge: dict[str, dict[str, object]] = {}

    def note_rejection(edge: str, reason: str) -> None:
        """累计每条候选边的拒绝原因，避免最后一次失败覆盖真实瓶颈。

        English contract / 英文契约:
            Purpose: ``plan_local_clear_push.note_rejection`` implements the note rejection step.
            Inputs: ``edge``, ``reason``.
            Output: Returns ``None``.
            Flow: directly calls ``rejection_counts.setdefault``, ``per_edge.get``; contains 0 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``plan_local_clear_push.note_rejection`` 实现`note``rejection`步骤。
            输入：``edge``、``reason``。
            输出：返回 ``None``。
            流程：直接调用 ``rejection_counts.setdefault``、``per_edge.get``；包含 0 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """

        per_edge = rejection_counts.setdefault(edge, {})
        per_edge[reason] = per_edge.get(reason, 0) + 1
    full_candidates: list[_LocalClearCandidate] = []
    incremental_candidates: list[_LocalClearCandidate] = []
    initial_gap = min(
        _xy_aabb_gap(item.mins, item.maxs, target_min, target_max)
        for item in push_group
    )
    workspace_enabled = bool(getattr(cfg, "TARGET_WORKSPACE_CLEAR_ENABLED", False))
    workspace_center = target_workspace_center(target_points)
    workspace_radius = float(getattr(cfg, "TARGET_WORKSPACE_RADIUS", 0.060))
    # Conservative raw-bounds proxies intentionally remove the unreliable OBB,
    # but endpoint uncertainty still comes from the original multi-view centre
    # spread. / raw-bounds 代理不使用不可信 OBB，但推动终点
    # 仍必须保留原多视角中心离散度导出的不确定性缓冲。
    workspace_planning_radius = max(
        workspace_push_planning_radius(
            uncertainty_source_blocker if item.name == blocker.name else item,
            workspace_radius,
        )
        for item in push_group
    )
    workspace_before = (
        min(blocker_workspace_distance(item, workspace_center) for item in push_group)
        if workspace_enabled and workspace_center is not None
        else None
    )
    required_by_direction: dict[int, float | None] = {}
    max_segment: float | None = None
    if workspace_enabled and workspace_center is not None:
        for direction_index, direction in enumerate(directions):
            if len(push_group) > 1:
                required_by_direction[direction_index] = required_group_workspace_exit_distance(
                    push_group,
                    workspace_center,
                    direction,
                    workspace_planning_radius,
                )
            else:
                required_by_direction[direction_index] = required_workspace_exit_distance(
                    blocker,
                    workspace_center,
                    direction,
                    radius=workspace_planning_radius,
                )
        max_segment = float(
            adjacent_group_push_distance_limit(len(push_group), contact_profile)
            if len(push_group) > 1
            else getattr(cfg, "TARGET_WORKSPACE_MAX_PUSH_SEGMENT", 0.080)
        )
        min_travel = float(getattr(cfg, "CLUTTER_MIN_PUSH_TRAVEL", 0.012))
        shoves = sorted(
            {
                min(max(float(required), min_travel), max_segment)
                for required in required_by_direction.values()
                if required is not None and required > 1e-6
            }
        )
        # Record workspace geometry before entering the IK loop. Previously,
        # when every direction returned ``None``, ``shoves`` was empty and the
        # planner returned an unexplained no-plan result with no blocked edge.
        # 在进入 IK 前记录工作区几何。旧逻辑在所有方向均返回 None 时，
        # shoves 为空，最终日志既没有 IK 也没有明确的拒绝原因。
        for direction_index, direction in enumerate(directions):
            edge = f"local_{direction_index}"
            required = required_by_direction.get(direction_index)
            direction_diagnostics[edge] = {
                "direction": np.asarray(direction, dtype=float).tolist(),
                "workspace_required_travel": (
                    None if required is None else float(required)
                ),
            }
            if required is None:
                blocked_edges[edge] = "workspace_exit_unavailable"
                note_rejection(edge, "workspace_exit_unavailable")
    else:
        shoves = [
            float(shove)
            for shove in getattr(cfg, "CLUTTER_LOCAL_CLEAR_SHOVES", (0.035, 0.05, 0.07, 0.11, 0.16))
            if float(shove)
            <= float(getattr(cfg, "CLUTTER_LOCAL_CLEAR_SINGLE_SHOVE_MAX", 0.035)) + 1e-9
        ]
    for shove in shoves:
        for direction_index, dv in enumerate(directions):
            edge = f"local_{direction_index}"
            if edge in excluded:
                blocked_edges[edge] = "excluded_after_guard_failure"
                note_rejection(edge, "excluded_after_guard_failure")
                continue
            workspace_required = required_by_direction.get(direction_index)
            if workspace_enabled and workspace_required is None:
                blocked_edges[edge] = "workspace_exit_unavailable"
                note_rejection(edge, "workspace_exit_unavailable")
                continue
            if workspace_enabled and workspace_required is not None:
                # Each direction owns one geometry-derived command distance.
                # Do not cross every direction with every other direction's
                # distance: that creates quadratic IK work without adding a
                # physically distinct plan.
                # 每个方向只验证由自身几何推导出的位移，不与其他方向的
                # 位移做笛卡尔组合，避免没有新物理含义的平方级 IK 开销。
                direction_shove = min(
                    max(float(workspace_required), min_travel),
                    max_segment,
                )
                if abs(float(shove) - direction_shove) > 1e-7:
                    continue
            grip_target = _push_grip_target()
            radius = float(abs(dv[0]) * half[0] + abs(dv[1]) * half[1])
            surface_contact = _observed_upstream_surface(blocker, dv)
            base_contact = _pad_contact_target(
                surface_contact,
                dv,
                contact_profile,
            )
            translation = dv * float(shove)
            platform_ok = all(
                _translated_aabb_on_platform(item, translation)
                for item in push_group
            )
            if edge not in direction_diagnostics:
                if blocker.occupancy is not None:
                    moved_corners = blocker.occupancy.translated_corners_xy(translation)
                else:
                    moved_corners = np.array(
                        [blocker.mins[:2] + translation, blocker.maxs[:2] + translation],
                        dtype=float,
                    )
                # 只记录观测占用的移动后边界，便于判断某个方位为何被平台守卫拒绝。
                direction_diagnostics[edge] = {
                    "direction": np.asarray(dv, dtype=float).tolist(),
                    "translated_xy_min": np.min(moved_corners, axis=0).tolist(),
                    "translated_xy_max": np.max(moved_corners, axis=0).tolist(),
                    "platform_ok": bool(platform_ok),
                }
            else:
                if blocker.occupancy is not None:
                    moved_corners = blocker.occupancy.translated_corners_xy(translation)
                else:
                    moved_corners = np.array(
                        [blocker.mins[:2] + translation, blocker.maxs[:2] + translation],
                        dtype=float,
                    )
                direction_diagnostics[edge].update(
                    {
                        "translated_xy_min": np.min(moved_corners, axis=0).tolist(),
                        "translated_xy_max": np.max(moved_corners, axis=0).tolist(),
                        "platform_ok": bool(platform_ok),
                    }
                )
            if not platform_ok:
                blocked_edges[edge] = "platform_keepout"
                note_rejection(edge, "platform_keepout")
                continue
            moved_gaps = []
            for item in push_group:
                moved_min = item.mins.copy()
                moved_max = item.maxs.copy()
                moved_min[:2] += translation
                moved_max[:2] += translation
                moved_gaps.append(_xy_aabb_gap(moved_min, moved_max, target_min, target_max))
            moved_gap = min(moved_gaps)
            if workspace_enabled and workspace_center is not None and workspace_before is not None:
                workspace_after = min(
                    blocker_workspace_distance(item, workspace_center, translation)
                    for item in push_group
                )
                incremental = workspace_after < workspace_planning_radius
                if incremental:
                    min_progress = float(getattr(cfg, "TARGET_WORKSPACE_MIN_PROGRESS", 0.004))
                    # A coupled pair can require one safe lateral segment before
                    # the nearest member starts leaving the work sphere. The
                    # complete direction was already proven to preserve target
                    # gap and reach an on-platform clear endpoint, so accept the
                    # bounded segment and close the loop with a fresh RGB-D scan.
                    # 整组第一段可能只是让高障碍横向越过目标，最近距离暂不增加。
                    # 只要完整方向已证明安全可清空，就允许配置限定的分段并立即重扫。
                    group_transport = len(push_group) > 1 and workspace_required is not None
                    if not group_transport and workspace_after - workspace_before < min_progress:
                        blocked_edges[edge] = "insufficient_workspace_progress"
                        note_rejection(edge, "insufficient_workspace_progress")
                        continue
            else:
                workspace_after = None
                incremental = moved_gap < clear_gap
                if incremental:
                    allowed, progress_reason = incremental_clearance_allowed(initial_gap, moved_gap, float(shove))
                    if not allowed:
                        blocked_edges[edge] = (
                            "still_near_target"
                            if progress_reason == "incremental_disabled"
                            else progress_reason
                        )
                        note_rejection(edge, blocked_edges[edge])
                        continue
            best_edge_reason = "ik_unreachable"
            lateral_axis = np.array([dv[1], -dv[0]], dtype=float)
            # A broad root push stays centred on the observed contact face.
            # The smaller fixed-pad mode may still search lateral alternatives.
            # 宽根部直推保持在观测受力面中心；小障碍的定爪模式仍可搜索横向候选。
            lateral_offsets = (
                (0.0,)
                if root_push
                else _push_lateral_offsets(blocker, dv)
            )
            approach_gaps = (
                _approach_gaps()
                if len(push_group) == 1
                else (0.035, 0.050)
            )
            approach_lifts = tuple(
                float(value)
                for value in getattr(
                    cfg,
                    "CLUTTER_APPROACH_LIFT_OPTIONS",
                    (cfg.CLUTTER_APPROACH_LIFT,),
                )
            )
            if len(push_group) > 1:
                approach_lifts = approach_lifts[:2]
            # Keep coupled-body translation close to its observed force line,
            # but search more wrist pitches so reachability does not force a
            # shearing XY direction. / 整组平移贴近观测传力线，同时增加腕部
            # 俯仰候选，避免仅因 IK 不可达而改选产生剪切的 XY 推动方向。
            tilt_degrees = (
                (90,)
                if root_push
                else (
                    (0, 15, 30, 45, 60, 75, 90)
                    if len(push_group) == 1
                    else (0, 15, 30, 45)
                )
            )
            ik_seeds = (
                push_ik_seed_candidates(model, seed_q)
                if len(push_group) > 1
                else [np.asarray(seed_q, dtype=np.float64)]
            )
            jaw_side_signs: tuple[float | None, ...] = (
                (None,)
                if root_push
                else ((1.0, -1.0) if len(push_group) > 1 else (None,))
            )
            ik_variants = [
                (seed_index, ik_seed, jaw_side_sign)
                for jaw_side_sign in jaw_side_signs
                for seed_index, ik_seed in enumerate(ik_seeds)
            ]
            for lateral_offset in lateral_offsets:
                contact = base_contact + lateral_axis * float(lateral_offset)
                end = contact + dv * _commanded_pad_travel(float(shove))
                target_distance = _segment_distance_xy(target_xy, contact, end)
                if target_distance < target_keepout:
                    best_edge_reason = "target_keepout"
                    note_rejection(edge, "target_keepout")
                    continue
                for gap in approach_gaps:
                    pre = contact - dv * gap
                    corridor = _push_corridor(blocker, pre, contact, end, pz, radius)
                    if avoid_clutter:
                        corridor_blocker = _corridor_blocker_name(
                            pre,
                            contact,
                            end,
                            pz,
                            radius,
                            blocker.name,
                            clutter,
                            ignored_names=set(group_names),
                        )
                        if corridor_blocker is not None:
                            best_edge_reason = f"clutter:{corridor_blocker}"
                            note_rejection(edge, best_edge_reason)
                            continue
                    for approach_lift in approach_lifts:
                        above_pre = np.array([pre[0], pre[1], pz + approach_lift], dtype=float)
                        for deg in tilt_degrees:
                            theta = np.deg2rad(deg)
                            for seed_index, ik_seed, jaw_side_sign in ik_variants:
                                transit_offsets = (0.0,)
                                for transit_offset in transit_offsets:
                                    transit_waypoints: tuple[np.ndarray, ...] = ()
                                    transit_errors: tuple[float, ...] = ()
                                    waypoint_seed = ik_seed
                                    waypoints, errors = solve_push_waypoints(
                                        mujoco,
                                        model,
                                        above_pre,
                                        pre,
                                        contact,
                                        end,
                                        pz,
                                        dv,
                                        theta,
                                        waypoint_seed,
                                        iters=220,
                                        grip_target=grip_target,
                                        jaw_side_sign=jaw_side_sign,
                                        contact_mode=contact_profile,
                                        push_waypoint_step=(
                                            float(
                                                getattr(
                                                    cfg,
                                                    "ADJACENT_GROUP_PUSH_LONG_STROKE_WAYPOINT_STEP",
                                                    0.025,
                                                )
                                            )
                                            if _planned_push_segment_count(
                                                float(shove),
                                                len(push_group),
                                                contact_profile,
                                            )
                                            > 1
                                            else None
                                        ),
                                    )
                                    endpoint_unload_waypoints: tuple[
                                        np.ndarray, ...
                                    ] = ()
                                    endpoint_unload_errors: tuple[float, ...] = ()
                                    if (
                                        root_push
                                        and len(push_group) > 1
                                        and bool(
                                            getattr(
                                                cfg,
                                                "ADJACENT_GROUP_ENDPOINT_UNLOAD_ENABLED",
                                                True,
                                            )
                                        )
                                    ):
                                        (
                                            endpoint_unload_waypoints,
                                            endpoint_unload_errors,
                                        ) = solve_endpoint_unload_waypoints(
                                            mujoco,
                                            model,
                                            contact,
                                            end,
                                            pz,
                                            dv,
                                            theta,
                                            waypoints[-1],
                                            grip_target=grip_target,
                                            contact_mode=contact_profile,
                                        )
                                    max_err = max(
                                        *[float(err) for err in errors],
                                        *transit_errors,
                                        *endpoint_unload_errors,
                                    )
                                    best_record = best_ik_by_edge.get(edge)
                                    if best_record is None or max_err < float(
                                        best_record["max_error"]
                                    ):
                                        best_ik_by_edge[edge] = {
                                            "max_error": float(max_err),
                                            "waypoint_errors": [
                                                float(err) for err in errors
                                            ],
                                            "lateral_offset": float(lateral_offset),
                                            "approach_gap": float(gap),
                                            "approach_lift": float(approach_lift),
                                            "theta_deg": int(deg),
                                            "ik_seed_index": int(seed_index),
                                            "jaw_side_sign": jaw_side_sign,
                                            "contact_height": float(pz),
                                            "shove_distance": float(shove),
                                            "transit_offset": float(transit_offset),
                                            "transit_errors": list(transit_errors),
                                            "endpoint_unload_errors": list(
                                                endpoint_unload_errors
                                            ),
                                        }
                                    if max_err > getattr(
                                        cfg,
                                        "CLUTTER_PUSH_IK_MAX_ERR",
                                        0.008,
                                    ):
                                        note_rejection(edge, "ik_unreachable")
                                        continue
                                    geometry_reason = push_geometry_path_reason(
                                        mujoco,
                                        model,
                                        blocker,
                                        waypoints,
                                        contact,
                                        end,
                                        target_points=target_points,
                                        theta=theta,
                                        jaw_side_sign=jaw_side_sign,
                                        fixed_root_graze_tolerance=(
                                            float(
                                                getattr(
                                                    cfg,
                                                    "ADJACENT_GROUP_PUSH_ROOT_GRAZE_TOLERANCE",
                                                    0.0,
                                                )
                                            )
                                            if len(push_group) > 1
                                            else 0.0
                                        ),
                                        lag_bound_override=(
                                            float(
                                                getattr(
                                                    cfg,
                                                    "ADJACENT_GROUP_PUSH_MAX_UNCONFIRMED_TRAVEL",
                                                    0.004,
                                                )
                                            )
                                            if len(push_group) > 1
                                            else None
                                        ),
                                        approach_start_q=seed_q,
                                        sample_count_override=(
                                            _push_geometry_samples_per_segment(
                                                float(shove),
                                                len(push_group),
                                                contact_profile,
                                            )
                                            if root_push and len(push_group) > 1
                                            else None
                                        ),
                                        root_clearance_margin=0.0,
                                        approach_transit_waypoints=transit_waypoints,
                                        contact_mode=contact_profile,
                                    )
                                    if (
                                        geometry_reason is None
                                        and endpoint_unload_waypoints
                                    ):
                                        geometry_reason = endpoint_unload_path_reason(
                                            mujoco,
                                            model,
                                            waypoints[-1],
                                            endpoint_unload_waypoints,
                                            target_points,
                                        )
                                    if len(feasible_ik_attempts) < 24:
                                        # 记录通过 IK 的候选，明确其随后是否被几何守卫拒绝。
                                        feasible_ik_attempts.append(
                                            {
                                                "edge": edge,
                                                "direction": np.asarray(
                                                    dv,
                                                    dtype=float,
                                                ).tolist(),
                                                "lateral_offset": float(lateral_offset),
                                                "approach_gap": float(gap),
                                                "approach_lift": float(approach_lift),
                                                "theta_deg": int(deg),
                                                "ik_seed_index": int(seed_index),
                                                "jaw_side_sign": jaw_side_sign,
                                                "max_ik_error": float(max_err),
                                                "target_distance": float(target_distance),
                                                "geometry_reason": geometry_reason,
                                                "transit_offset": float(transit_offset),
                                                "transit_errors": list(transit_errors),
                                                "endpoint_unload_errors": list(
                                                    endpoint_unload_errors
                                                ),
                                            }
                                        )
                                    if geometry_reason is not None:
                                        best_edge_reason = geometry_reason
                                        note_rejection(edge, geometry_reason)
                                        continue
                                    candidate = _LocalClearCandidate(
                                        max_ik_error=max_err,
                                        shove_distance=float(shove),
                                        direction_index=direction_index,
                                        approach_gap=gap,
                                        approach_lift=approach_lift,
                                        edge=edge,
                                        direction=dv,
                                        contact=contact,
                                        end=end,
                                        theta=theta,
                                        corridor=corridor,
                                        waypoint_errors=errors,
                                        lateral_offset=float(lateral_offset),
                                        grip_target=grip_target,
                                        incremental=incremental,
                                        clearance_gap_before=initial_gap,
                                        clearance_gap_after=moved_gap,
                                        workspace_distance_before=workspace_before,
                                        workspace_distance_after=workspace_after,
                                        workspace_required_travel=workspace_required,
                                        joint_waypoints=tuple(
                                            np.asarray(q, dtype=np.float64).copy()
                                            for q in waypoints
                                        ),
                                        transit_waypoints=transit_waypoints,
                                        transit_waypoint_errors=transit_errors,
                                        contact_mode=contact_profile,
                                        endpoint_unload_waypoints=tuple(
                                            np.asarray(q, dtype=np.float64).copy()
                                            for q in endpoint_unload_waypoints
                                        ),
                                        endpoint_unload_waypoint_errors=tuple(
                                            float(error)
                                            for error in endpoint_unload_errors
                                        ),
                                    )
                                    if incremental:
                                        incremental_candidates.append(candidate)
                                    else:
                                        full_candidates.append(candidate)
                                    best_edge_reason = ""
                                    break
                                if not best_edge_reason:
                                    break
                            if not best_edge_reason:
                                break
                        if not best_edge_reason:
                            break
                    if not best_edge_reason:
                        break
                if not best_edge_reason:
                    break
            if best_edge_reason:
                # Report the dominant rejection instead of whichever lateral
                # offset happened to run last. The latter could overwrite many
                # IK or geometry failures with one final target_keepout result.
                # 记录该方向出现次数最多的拒绝主因，避免最后一个侧向
                # offset 用单次 target_keepout 覆盖前面的 IK/几何证据。
                counts = rejection_counts.get(edge, {})
                blocked_edges[edge] = (
                    max(counts.items(), key=lambda item: (item[1], item[0]))[0]
                    if counts
                    else best_edge_reason
                )
        if full_candidates:
            break
    candidates = full_candidates or incremental_candidates
    if not candidates:
        if diagnostics is not None:
            diagnostics.update(
                {
                    "blocker": blocker.name,
                    "reason": (
                        "workspace_exit_unavailable"
                        if workspace_enabled
                        and directions
                        and all(
                            required is None
                            for required in required_by_direction.values()
                        )
                        else "no_safe_push_candidate"
                    ),
                    "candidate_directions": len(directions),
                    "excluded_edges": sorted(excluded),
                    "blocked_edges": dict(blocked_edges),
                    "direction_details": direction_diagnostics,
                    "rejection_counts": rejection_counts,
                    "feasible_ik_attempts": feasible_ik_attempts,
                    "best_ik_by_edge": best_ik_by_edge,
                }
            )
        return None
    if full_candidates:
        candidates.sort(key=_LocalClearCandidate.full_rank)
    else:
        candidates.sort(key=_LocalClearCandidate.incremental_rank)
    selected = candidates[0]
    shove = selected.shove_distance
    approach_gap = selected.approach_gap
    approach_lift = selected.approach_lift
    edge = selected.edge
    direction = selected.direction
    contact = selected.contact
    end = selected.end
    theta = selected.theta
    corridor = selected.corridor
    errors = selected.waypoint_errors
    lateral_offset = selected.lateral_offset
    grip_target = selected.grip_target
    incremental = selected.incremental
    gap_before = selected.clearance_gap_before
    gap_after = selected.clearance_gap_after
    selected_workspace_before = selected.workspace_distance_before
    selected_workspace_after = selected.workspace_distance_after
    selected_workspace_required = selected.workspace_required_travel
    planned_waypoints = selected.joint_waypoints
    planned_transit_waypoints = selected.transit_waypoints
    planned_transit_errors = selected.transit_waypoint_errors
    contact_mode = selected.contact_mode
    endpoint_unload_waypoints = selected.endpoint_unload_waypoints
    endpoint_unload_errors = selected.endpoint_unload_waypoint_errors
    pre = contact - direction * approach_gap
    if len(push_group) > 1:
        lag_bound = float(
            getattr(cfg, "ADJACENT_GROUP_PUSH_MAX_UNCONFIRMED_TRAVEL", 0.004)
        )
        lag_mode = "group_effort_confirmed"
    else:
        lag_bound, lag_mode = bounded_push_lag_limit(blocker, float(shove))
    pad = np.array([max(target_keepout, 0.01), max(target_keepout, 0.01), 0.04], dtype=float)
    affected_region = (corridor[0] - pad, corridor[1] + pad)
    blocked_summary = {name: reason for name, reason in blocked_edges.items() if name != edge}
    if diagnostics is not None:
        diagnostics.update(
            {
                "blocker": blocker.name,
                "candidate_directions": len(directions),
                "excluded_edges": sorted(excluded),
                "selected_edge": edge,
                "blocked_edges": dict(blocked_summary),
                "direction_details": direction_diagnostics,
                "rejection_counts": rejection_counts,
                "feasible_ik_attempts": feasible_ik_attempts,
                "best_ik_by_edge": best_ik_by_edge,
                "contact_site": _push_position_site_name(model, contact_mode),
                "contact_mode": contact_mode,
                "transit_waypoints": len(planned_transit_waypoints),
                "transit_waypoint_errors": list(planned_transit_errors),
                "endpoint_unload_waypoints": len(endpoint_unload_waypoints),
                "endpoint_unload_waypoint_errors": list(endpoint_unload_errors),
                "contact_height": float(pz),
                "blocker_height_estimate": float(estimated_height),
                "incremental": bool(incremental),
                "clearance_gap_before": float(gap_before),
                "clearance_gap_after": float(gap_after),
                "grip_target": float(grip_target),
                "lateral_offset": float(lateral_offset),
                "pad_contact_gap": _push_contact_gap(contact_mode),
                "workspace_radius": workspace_radius if workspace_enabled else None,
                "workspace_planning_radius": workspace_planning_radius if workspace_enabled else None,
                "workspace_distance_before": selected_workspace_before,
                "workspace_distance_after": selected_workspace_after,
                "workspace_required_travel": selected_workspace_required,
                "distance_limit": (
                    float(max_segment) if max_segment is not None else None
                ),
                "long_stroke": bool(
                    len(push_group) > 1
                    and contact_mode == "fixed_root"
                    and float(shove)
                    > float(getattr(cfg, "ADJACENT_GROUP_PUSH_MAX_SEGMENT", 0.050))
                    + 1e-9
                ),
                "geometry_path_samples": planned_push_geometry_samples(
                    float(shove),
                    len(push_group),
                    contact_mode,
                ),
                "lag_bound": lag_bound,
                "lag_mode": lag_mode,
                "group_members": list(group_names),
                "direct_contact_blocker": blocker.name,
                "group_transfer_direction": (
                    transfer_direction.tolist() if transfer_direction is not None else None
                ),
            }
        )
    return PushPlan(
        blocker=blocker.name,
        contact=contact,
        end=end,
        direction=direction,
        edge=edge,
        height=pz,
        theta=float(theta),
        pre=pre,
        above_pre=np.array([pre[0], pre[1], pz + approach_lift]),
        affected_region=affected_region,
        blocked_edges=blocked_summary,
        strategy="adjacent_group_clear" if len(push_group) > 1 else "local_clear",
        shove_distance=shove,
        approach_gap=approach_gap,
        approach_lift=approach_lift,
        waypoint_errors=tuple(float(err) for err in errors),
        stop_projection=_push_stop_projection(
            model,
            end,
            direction,
            theta,
            contact_mode,
        ),
        contact_site=_push_position_site_name(model, contact_mode),
        blocker_height_estimate=float(estimated_height),
        incremental=bool(incremental),
        clearance_gap_before=float(gap_before),
        clearance_gap_after=float(gap_after),
        grip_target=float(grip_target),
        lateral_offset=float(lateral_offset),
        pad_contact_gap=_push_contact_gap(contact_mode),
        workspace_radius=workspace_radius if workspace_enabled else None,
        workspace_planning_radius=workspace_planning_radius if workspace_enabled else None,
        workspace_distance_before=selected_workspace_before,
        workspace_distance_after=selected_workspace_after,
        workspace_required_travel=selected_workspace_required,
        lag_bound=lag_bound,
        lag_mode=lag_mode,
        group_members=group_names,
        direct_contact_blocker=blocker.name,
        joint_waypoints=planned_waypoints,
        transit_waypoints=planned_transit_waypoints,
        transit_waypoint_errors=planned_transit_errors,
        contact_mode=contact_mode,
        endpoint_unload_waypoints=endpoint_unload_waypoints,
        endpoint_unload_waypoint_errors=endpoint_unload_errors,
        distance_limit=(float(max_segment) if max_segment is not None else None),
        geometry_path_samples=planned_push_geometry_samples(
            float(shove),
            len(push_group),
            contact_mode,
        ),
        long_stroke=bool(
            len(push_group) > 1
            and contact_mode == "fixed_root"
            and float(shove)
            > float(getattr(cfg, "ADJACENT_GROUP_PUSH_MAX_SEGMENT", 0.050))
            + 1e-9
        ),
    )


# Hidden-target reveal planning / 隐藏目标揭露规划


def _segment_overlaps_search_region(
    start: np.ndarray,
    end: np.ndarray,
    region: tuple[np.ndarray, np.ndarray],
    radius: float,
) -> bool:
    """Conservatively test an XY swept segment against a possible target box.

    English contract / 英文契约:
        Purpose: ``_segment_overlaps_search_region`` implements the segment overlaps search region step.
        Inputs: ``start``, ``end``, ``region``, ``radius``.
        Output: Returns ``bool``.
        Flow: directly calls ``np.asarray``, ``np.linspace``, ``bool``, ``np.any``, ``np.all``, ``float``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_segment_overlaps_search_region`` 实现`segment``overlaps``search``region`步骤。
        输入：``start``、``end``、``region``、``radius``。
        输出：返回 ``bool``。
        流程：直接调用 ``np.asarray``、``np.linspace``、``bool``、``np.any``、``np.all``、``float``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    mins, maxs = (np.asarray(value, dtype=np.float64) for value in region)
    samples = np.linspace(np.asarray(start, dtype=np.float64)[:2], np.asarray(end, dtype=np.float64)[:2], 25)
    return bool(
        np.any(
            np.all(
                (samples >= mins[:2] - float(radius))
                & (samples <= maxs[:2] + float(radius)),
                axis=1,
            )
        )
    )


def push_retreats_from_search_shadows(
    direction: np.ndarray,
    shove_distance: float,
    hypotheses: list[dict[str, object]],
) -> bool:
    """Return whether a blocker translation retreats from every shadow axis.

    The search cells are oriented along each camera-to-blocker ``away`` axis,
    but their stored min/max bounds are world-axis AABBs. Testing an angled
    push against those AABBs produces false intersections. A safe reveal push
    must instead reduce its projection along every native shadow axis by at
    least one observation voxel.

    搜索阴影沿相机到障碍的 ``away`` 轴生成，存储的 min/max 只是世界坐标
    AABB。斜向推动不应用该 AABB 粗判定；必须在每个阴影的原生径向轴上
    后退至少一个观测体素。

    English contract / 英文契约:
        Purpose: ``push_retreats_from_search_shadows`` implements the push retreats from search shadows step.
        Inputs: ``direction``, ``shove_distance``, ``hypotheses``.
        Output: Returns ``bool``.
        Flow: directly calls ``_unit``, ``max``, ``float``, ``getattr``, ``np.asarray``, ``hypothesis.get``; contains 4 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``push_retreats_from_search_shadows`` 实现推动`retreats``from``search``shadows`步骤。
        输入：``direction``、``shove_distance``、``hypotheses``。
        输出：返回 ``bool``。
        流程：直接调用 ``_unit``、``max``、``float``、``getattr``、``np.asarray``、``hypothesis.get``；包含 4 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    dv = _unit(direction)
    if dv is None:
        return False
    minimum_retreat = max(float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004)), 0.004)
    for hypothesis in hypotheses:
        away = _unit(np.asarray(hypothesis.get("away_direction"), dtype=np.float64))
        if away is None:
            return False
        radial_retreat = -float(dv @ away) * float(shove_distance)
        if radial_retreat < minimum_retreat:
            return False
    return True


def plan_target_reveal_push(
    mujoco,
    model,
    blocker: ClutterAABB,
    seed_q: np.ndarray,
    search_hypotheses: list[dict[str, object]],
    *,
    clutter: list[ClutterAABB] | None = None,
    avoid_clutter: bool = True,
    diagnostics: dict[str, object] | None = None,
    allow_conservative_uncertain: bool = False,
    group_members: tuple[ClutterAABB, ...] | None = None,
) -> PushPlan | None:
    """Plan a short push that reveals, rather than enters, an occlusion shadow.

    Inputs:
        blocker: observed occluder selected by the size-aware action policy.
        search_hypotheses: point-cloud-derived shadow cells from
            ``active_view_planning.target_search_hypotheses``.
        seed_q/clutter: robot IK seed and other observed obstacles.
        allow_conservative_uncertain: hidden-target-only permission to replace
            an uncertain OBB with conservative raw observation bounds.
        group_members: optional adjacent large blockers moved as one group;
            the named ``blocker`` remains the only intended robot contact.
            可选的相邻大型障碍组；机械臂仍只应接触 ``blocker``。

    Output:
        A guarded ``search_reveal_push`` plan, or ``None`` when all lateral or
        camera-facing motions are unsafe. No target pose is assumed.

    English contract / 英文契约:
        Purpose: ``plan_target_reveal_push`` implements the plan target reveal push step.
        Inputs: ``mujoco``, ``model``, ``blocker``, ``seed_q``, ``search_hypotheses``, ``clutter``, ``avoid_clutter``, ``diagnostics``, ``allow_conservative_uncertain``, ``group_members``.
        Output: Returns ``PushPlan | None``.
        Flow: directly calls ``blocker_push_readiness``, ``conservative_push_proxy``, ``diagnostics.update``, ``_prepared_group_members``, ``tuple``, ``_unit``; contains 29 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``plan_target_reveal_push`` 实现规划目标`reveal`推动步骤。
        输入：``mujoco``、``model``、``blocker``、``seed_q``、``search_hypotheses``、``clutter``、``avoid_clutter``、``diagnostics``、``allow_conservative_uncertain``、``group_members``。
        输出：返回 ``PushPlan | None``。
        流程：直接调用 ``blocker_push_readiness``、``conservative_push_proxy``、``diagnostics.update``、``_prepared_group_members``、``tuple``、``_unit``；包含 29 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    ready, readiness_reason = blocker_push_readiness(blocker)
    if not ready:
        if allow_conservative_uncertain and readiness_reason == "occupancy_uncertain":
            try:
                blocker = conservative_push_proxy(blocker)
            except ValueError:
                if diagnostics is not None:
                    diagnostics.update({"blocker": blocker.name, "reason": "raw_observation_missing"})
                return None
            if diagnostics is not None:
                diagnostics.update(
                    {
                        "blocker": blocker.name,
                        "observation_mode": "conservative_raw_bounds",
                        "readiness_override": "hidden_target_environment_survey_exhausted",
                    }
                )
        else:
            if diagnostics is not None:
                diagnostics.update({"blocker": blocker.name, "reason": readiness_reason})
            return None

    push_group, group_reason = _prepared_group_members(
        blocker,
        group_members,
        allow_conservative_uncertain,
    )
    if push_group is None:
        if diagnostics is not None:
            diagnostics.update({"blocker": blocker.name, "reason": group_reason})
        return None
    group_names = tuple(item.name for item in push_group)
    passive_centers = [item.center[:2] for item in push_group if item.name != blocker.name]
    transfer_direction = (
        _unit(np.mean(passive_centers, axis=0) - blocker.center[:2])
        if passive_centers
        else None
    )

    relevant = [item for item in search_hypotheses if str(item.get("blocker")) in group_names]
    if not relevant:
        if diagnostics is not None:
            diagnostics.update({"blocker": blocker.name, "reason": "missing_search_shadow"})
        return None

    away_vectors = [np.asarray(item.get("away_direction"), dtype=np.float64)[:2] for item in relevant]
    away = _unit(np.mean(away_vectors, axis=0))
    if away is None:
        return None
    # Never push into +away: that is precisely the region where the unseen
    # target may be standing. The cone expands reachability around -away while
    # remaining entirely inside the camera-facing safe half-plane.
    # 不允许沿 +away 推动，该方向是隐藏目标可能所在的阴影区。
    # 方向锥只在 -away 周围的朝相机安全半平面内扩展。
    directions = (
        adjacent_group_direction_candidates(transfer_direction)
        if transfer_direction is not None
        else reveal_direction_candidates(away)
    )
    if len(push_group) > 1:
        directions = [
            direction
            for direction in directions
            if _group_direction_is_transmissive(direction, blocker, push_group)
        ]
    half = blocker.half
    contact_heights, estimated_height = reveal_contact_heights(blocker)
    configured_height_fractions = tuple(
        float(value)
        for value in getattr(cfg, "BLOCKER_REVEAL_CONTACT_HEIGHT_FRACTIONS", (0.50, 0.35, 0.65))
    )
    height_by_fraction = {
        fraction: contact_heights[min(index, len(contact_heights) - 1)]
        for index, fraction in enumerate(configured_height_fractions)
    }
    ik_seeds = push_ik_seed_candidates(model, seed_q)
    variants = _reveal_search_variants(model, seed_q)
    max_ik_configurations = int(getattr(cfg, "BLOCKER_REVEAL_MAX_IK_CONFIGURATIONS", 192))
    max_feasible = int(getattr(cfg, "BLOCKER_REVEAL_MAX_FEASIBLE_CANDIDATES", 8))
    tested_ik_configurations = 0
    blocked_edges: dict[str, str] = {}
    rejection_counts: dict[str, dict[str, int]] = {}
    candidates: list[dict[str, object]] = []

    def reject(edge: str, reason: str) -> None:
        """Implement the module's reject operation.

        实现本模块的`reject`功能。

        English contract / 英文契约:
            Purpose: ``plan_target_reveal_push.reject`` implements the reject step.
            Inputs: ``edge``, ``reason``.
            Output: Returns ``None``.
            Flow: directly calls ``rejection_counts.setdefault``, ``counts.get``; contains 0 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``plan_target_reveal_push.reject`` 实现`reject`步骤。
            输入：``edge``、``reason``。
            输出：返回 ``None``。
            流程：直接调用 ``rejection_counts.setdefault``、``counts.get``；包含 0 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """
        blocked_edges[edge] = reason
        counts = rejection_counts.setdefault(edge, {})
        counts[reason] = counts.get(reason, 0) + 1

    shove_schedule = (
        getattr(cfg, "ADJACENT_GROUP_PUSH_SHOVES", (0.050, 0.080))
        if len(push_group) > 1
        else getattr(cfg, "BLOCKER_REVEAL_SHOVES", (0.035, 0.050))
    )
    for shove in tuple(float(value) for value in shove_schedule):
        for lateral_fraction, height_fraction, gap, lift, degrees, seed_index in variants:
            for direction_index, dv in enumerate(directions):
                if tested_ik_configurations >= max_ik_configurations or len(candidates) >= max_feasible:
                    break
                edge = f"reveal_{direction_index}"
                translation = dv * shove
                if not all(
                    _translated_aabb_on_platform(item, translation)
                    for item in push_group
                ):
                    reject(edge, "platform_keepout")
                    continue
                radius = float(abs(dv[0]) * half[0] + abs(dv[1]) * half[1])
                lateral_axis = np.array([dv[1], -dv[0]], dtype=np.float64)
                lateral_radius = float(abs(lateral_axis[0]) * half[0] + abs(lateral_axis[1]) * half[1])
                lateral_offset = float(lateral_fraction) * lateral_radius
                if abs(float(lateral_fraction)) >= 1.0 - 1e-9:
                    lateral_offset += np.sign(float(lateral_fraction)) * float(
                        getattr(cfg, "CLUTTER_PUSH_EDGE_CONTACT_OVERHANG", 0.003)
                    )
                surface_contact = _observed_upstream_surface(blocker, dv) + lateral_axis * lateral_offset
                contact = _pad_contact_target(surface_contact, dv)
                end = contact + dv * _commanded_pad_travel(shove)
                if not push_retreats_from_search_shadows(dv, shove, relevant):
                    reject(edge, "possible_target_shadow")
                    continue
                pz = float(height_by_fraction.get(float(height_fraction), contact_heights[0]))
                pre = contact - dv * float(gap)
                corridor = _push_corridor(blocker, pre, contact, end, pz, radius)
                if avoid_clutter:
                    other = _corridor_blocker_name(
                        pre,
                        contact,
                        end,
                        pz,
                        radius,
                        blocker.name,
                        clutter,
                        ignored_names=set(group_names),
                    )
                    if other is not None:
                        reject(edge, f"clutter:{other}")
                        continue
                above_pre = np.array([pre[0], pre[1], pz + float(lift)], dtype=np.float64)
                theta = np.deg2rad(float(degrees))
                tested_ik_configurations += 1
                waypoints, errors = solve_push_waypoints(
                    mujoco,
                    model,
                    above_pre,
                    pre,
                    contact,
                    end,
                    pz,
                    dv,
                    theta,
                    ik_seeds[int(seed_index)],
                    iters=220,
                )
                max_error = max(float(error) for error in errors)
                if max_error > float(cfg.CLUTTER_PUSH_IK_MAX_ERR):
                    reject(edge, "ik_unreachable")
                    continue
                geometry_reason = push_geometry_path_reason(
                    mujoco,
                    model,
                    blocker,
                    waypoints,
                    contact,
                    end,
                    theta=theta,
                    fixed_root_graze_tolerance=(
                        float(
                            getattr(
                                cfg,
                                "ADJACENT_GROUP_PUSH_ROOT_GRAZE_TOLERANCE",
                                0.0,
                            )
                        )
                        if len(push_group) > 1
                        else 0.0
                    ),
                )
                if geometry_reason is not None:
                    reject(edge, geometry_reason)
                    continue
                joint_travel = float(
                    np.linalg.norm(waypoints[0][:5] - np.asarray(seed_q, dtype=np.float64)[:5])
                    + sum(
                        np.linalg.norm(current[:5] - previous[:5])
                        for previous, current in zip(waypoints, waypoints[1:])
                    )
                )
                reveal_score = float(
                    shove
                    * (
                        0.70 * max(0.0, -float(dv @ away))
                        + 0.30 * abs(float(dv[0] * away[1] - dv[1] * away[0]))
                    )
                )
                candidates.append(
                    {
                        "shove": float(shove),
                        "direction_index": int(direction_index),
                        "max_error": float(max_error),
                        "gap": float(gap),
                        "lift": float(lift),
                        "edge": edge,
                        "direction": dv,
                        "contact": contact,
                        "end": end,
                        "theta": float(theta),
                        "corridor": corridor,
                        "errors": errors,
                        "height": pz,
                        "lateral_offset": lateral_offset,
                        "seed_index": int(seed_index),
                        "joint_travel": joint_travel,
                        "reveal_score": reveal_score,
                    }
                )
            if tested_ik_configurations >= max_ik_configurations or len(candidates) >= max_feasible:
                break
        if candidates:
            break
    if not candidates:
        if diagnostics is not None:
            diagnostics.update(
                {
                    "blocker": blocker.name,
                    "candidate_directions": len(directions),
                    "tested_ik_configurations": tested_ik_configurations,
                    "blocked_edges": dict(blocked_edges),
                    "rejection_counts": rejection_counts,
                }
            )
        return None

    candidates.sort(
        key=lambda item: (
            item["shove"],
            -item["reveal_score"],
            item["max_error"],
            item["joint_travel"],
            abs(item["lateral_offset"]),
        )
    )
    selected = candidates[0]
    shove = float(selected["shove"])
    gap = float(selected["gap"])
    lift = float(selected["lift"])
    edge = str(selected["edge"])
    direction = np.asarray(selected["direction"], dtype=np.float64)
    contact = np.asarray(selected["contact"], dtype=np.float64)
    end = np.asarray(selected["end"], dtype=np.float64)
    theta = float(selected["theta"])
    corridor = selected["corridor"]
    errors = selected["errors"]
    pz = float(selected["height"])
    pre = contact - direction * gap
    lag_bound, lag_mode = bounded_push_lag_limit(blocker, float(shove))
    if diagnostics is not None:
        diagnostics.update(
            {
                "blocker": blocker.name,
                "candidate_directions": len(directions),
                "tested_ik_configurations": tested_ik_configurations,
                "feasible_candidates": len(candidates),
                "selected_edge": edge,
                "blocked_edges": dict(blocked_edges),
                "rejection_counts": rejection_counts,
                "contact_site": _push_position_site_name(model),
                "contact_height": float(pz),
                "blocker_height_estimate": float(estimated_height),
                "lateral_offset": float(selected["lateral_offset"]),
                "ik_seed_index": int(selected["seed_index"]),
                "joint_travel": float(selected["joint_travel"]),
                "reveal_score": float(selected["reveal_score"]),
                "direction": direction.tolist(),
                "lag_bound": lag_bound,
                "lag_mode": lag_mode,
                "group_members": list(group_names),
                "direct_contact_blocker": blocker.name,
                "group_transfer_direction": (
                    transfer_direction.tolist() if transfer_direction is not None else None
                ),
            }
        )
    return PushPlan(
        blocker=blocker.name,
        contact=contact,
        end=end,
        direction=direction,
        edge=edge,
        height=pz,
        theta=float(theta),
        pre=pre,
        above_pre=np.array([pre[0], pre[1], pz + lift], dtype=np.float64),
        affected_region=(corridor[0] - 0.01, corridor[1] + 0.01),
        blocked_edges={name: reason for name, reason in blocked_edges.items() if name != edge},
        strategy="adjacent_group_reveal" if len(push_group) > 1 else "search_reveal_push",
        shove_distance=float(shove),
        approach_gap=float(gap),
        approach_lift=float(lift),
        waypoint_errors=tuple(float(error) for error in errors),
        stop_projection=_push_stop_projection(model, end, direction, theta),
        contact_site=_push_position_site_name(model),
        blocker_height_estimate=float(estimated_height),
        lateral_offset=float(selected["lateral_offset"]),
        lag_bound=lag_bound,
        lag_mode=lag_mode,
        group_members=group_names,
        direct_contact_blocker=blocker.name,
    )
