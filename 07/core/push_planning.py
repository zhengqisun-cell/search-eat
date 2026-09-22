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
    MuJoCo object pose truth is not a planning input. Privileged simulator
    feedback is confined to execution-time contact confirmation and observed
    post-contact object motion.
    在线规划仅使用机器人可观测几何与运动学，MuJoCo 物体位姿真值不是
    规划输入。仿真特权反馈仅用于执行时确认接触，以及观测接触后物体的运动。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

import blocker_action_policy
import constrained_joint_planner
import config as cfg
import evaluate_grasp_shapes as eval_shapes
import observed_path_safety
from clutter_perception import ClutterAABB, xy_aabb_gap
from observed_occupancy import (
    ObservedOccupancy,
    build_occupancy,
    corridor_intersects,
    translated_occupancy_on_platform,
    voxel_downsample,
)


PLAT_TOP = cfg.PLAT_TOP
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
    support_half_width: float | None = None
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
    high_approach_mode: str = "position_only"
    ik_seed_index: int = 0
    ik_seed_wrist_roll: float = 0.0
    solution_wrist_roll: float = 0.0
    # Explicit fallback only after normal safe planning is exhausted.
    # 仅在普通安全规划耗尽后使用的显式风险回退标签。
    risk_mode: bool = False
    # The verified observation pose from which this plan was generated. The
    # executor returns to this same pose after contact release; HOME remains a
    # fallback when no valid anchor is supplied. / 本计划的已验证观测起点。
    # 卸力后执行器返回同一姿态；未提供有效锚点时才回退到 HOME。
    start_anchor_qpose: np.ndarray | None = None
    start_anchor_mode: str = "home_fallback"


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
    observed_clearance: float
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
    contact_height: float
    endpoint_unload_waypoints: tuple[np.ndarray, ...]
    endpoint_unload_waypoint_errors: tuple[float, ...]
    ik_seed_index: int
    ik_seed_wrist_roll: float
    solution_wrist_roll: float
    high_approach_mode: str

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

    def full_rank(self) -> tuple[int, float, float, float, int, float, float]:
        """Prefer safe-clearance postures before small IK residuals.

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
            0 if self.high_approach_mode == "position_only" else 1,
            -self.observed_clearance,
            self.max_ik_error,
            self.shove_distance,
            self.direction_index,
            self.approach_gap,
            self.approach_lift,
        )

    def incremental_rank(self) -> tuple[int, float, float, float, float, float, int, float, float]:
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
            0 if self.high_approach_mode == "position_only" else 1,
            -self.incremental_progress,
            -self.observed_clearance,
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
    """Return robust observation-derived target bounds for coarse push gates.

    返回用于推动粗筛的稳健观测目标边界。

    English contract / 英文契约:
        Purpose: reject non-finite samples and use the configured low/high
        percentiles so isolated RGB-D outliers cannot inflate target keepout.
        Inputs: ``points``.
        Output: Returns ``tuple[np.ndarray, np.ndarray] | None``.
        Flow: filters finite XYZ rows, validates the percentile pair, and
        computes one robust axis-aligned box.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：过滤非有限点并使用配置分位数，避免孤立 RGB-D 离群点放大
        目标保护距离。
        输入：``points``。
        输出：返回 ``tuple[np.ndarray, np.ndarray] | None``。
        流程：过滤有限 XYZ 点、校验分位数，并计算一个稳健轴对齐包围盒。
        副作用：未检测到直接外部状态写入。
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 3:
        return None
    low_percentile, high_percentile = (
        float(value) for value in getattr(cfg, "TARGET_BOX_PERCENTILES", (5.0, 95.0))
    )
    if not (0.0 <= low_percentile < high_percentile <= 100.0):
        low_percentile, high_percentile = 5.0, 95.0
    low, high = np.percentile(
        pts,
        [low_percentile, high_percentile],
        axis=0,
    )
    return np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)


def effective_target_keepout(
    target_min: np.ndarray,
    target_max: np.ndarray,
    configured_floor: float | None = None,
) -> float:
    """Return a target-size-aware coarse keepout for a push centreline.

    Inputs / 输入:
        target_min, target_max: observation-derived target bounds.
        configured_floor: optional absolute lower bound; defaults to
            ``CLUTTER_LOCAL_CLEAR_KEEP_OUT``.
        ``target_min``、``target_max``：由目标点云得到的边界。
        ``configured_floor``：可选绝对下限，默认读取
            ``CLUTTER_LOCAL_CLEAR_KEEP_OUT``。

    Output / 输出:
        The larger of the configured floor and the maximum observed XY
        half-size plus a small perception margin. This is only the inexpensive
        centreline gate; ``push_geometry_path_reason`` still checks the full
        robot swept geometry against target points.
        返回“配置下限”与“目标最大 XY 半尺寸加感知余量”中的较大值。
        这里只做推动中心线粗筛；随后 ``push_geometry_path_reason`` 仍会用
        目标点云检查完整机器人扫掠几何。
    """

    lower = np.asarray(target_min, dtype=np.float64).reshape(3)
    upper = np.asarray(target_max, dtype=np.float64).reshape(3)
    floor = float(
        getattr(cfg, "CLUTTER_LOCAL_CLEAR_KEEP_OUT", 0.010)
        if configured_floor is None
        else configured_floor
    )
    margin = max(
        0.0,
        float(getattr(cfg, "CLUTTER_LOCAL_CLEAR_TARGET_HALF_MARGIN", 0.002)),
    )
    half_xy = 0.5 * np.maximum(upper[:2] - lower[:2], 0.0)
    return max(floor, float(np.max(half_xy)) + margin)


def coarse_target_push_line_rejected(
    target_xy: np.ndarray,
    target_max_z: float,
    contact: np.ndarray,
    end: np.ndarray,
    contact_z: float,
    target_keepout: float,
) -> bool:
    """Return whether the cheap target push-line gate must reject a candidate.

    This is only a coarse pre-IK filter. A close XY line is rejected at low
    contact heights. When the selected contact site is clearly above the
    observation-derived target top, the decision is deferred to
    ``push_geometry_path_reason()``, which checks every robot collision geom
    along the complete approach and shove. Height never directly certifies a
    path as safe.

    Inputs / 输入:
        target_xy: observation-derived target centre in the platform plane.
        target_max_z: observed/completed target top in world coordinates.
        contact/end: selected contact-site segment in the platform plane.
        contact_z: selected pushing contact-site height.
        target_keepout: target-size-aware XY centreline threshold.

    Output / 输出:
        ``True`` only when the candidate must be rejected before IK. ``False``
        means either the XY line is already clear or the mandatory 3-D guard
        must make the final decision.

    中文：
        这只是 IK 前的廉价粗筛。低位且 XY 过近时立即拒绝；接触位点明显
        高于由观测点云得到的目标顶面时，仅把最终判断延后给
        ``push_geometry_path_reason()``。后者会沿完整接近和推动路径检查
        所有机器人碰撞几何；高度本身从不等于安全通过。

    Rollback / 回退:
        Set ``CLUTTER_PUSH_HEIGHT_AWARE_TARGET_KEEP_OUT=False`` to restore the
        previous unconditional two-dimensional rejection.
    """

    distance = _segment_distance_xy(
        np.asarray(target_xy, dtype=np.float64)[:2],
        np.asarray(contact, dtype=np.float64)[:2],
        np.asarray(end, dtype=np.float64)[:2],
    )
    if distance >= float(target_keepout):
        return False
    if not bool(
        getattr(cfg, "CLUTTER_PUSH_HEIGHT_AWARE_TARGET_KEEP_OUT", True)
    ):
        return True
    vertical_margin = max(
        0.0,
        float(getattr(cfg, "CLUTTER_PUSH_TARGET_VERTICAL_MARGIN", 0.005)),
    )
    return float(contact_z) <= float(target_max_z) + vertical_margin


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


def _is_complete_conservative_push_proxy(blocker: ClutterAABB) -> bool:
    """Return whether ``blocker`` is this module's complete raw-bounds proxy.

    English contract:
        Only :func:`conservative_push_proxy` may create this marker. A valid
        proxy deliberately has no ``ObservedOccupancy`` because its bounded
        raw envelope replaces the uncertain OBB for planning, but it must keep
        non-empty voxel points and finite raw bounds. This predicate lets
        recursive root/pad planning recognize that internal state without
        accepting an arbitrary occupancy-missing obstacle.

    中文契约：
        只有 :func:`conservative_push_proxy` 会创建这个标记。有效代理刻意
        不携带 ``ObservedOccupancy``，因为规划改用有界 raw 包络；但它必须
        保留非空体素点和有限原始边界。该判断只让爪根/爪尖递归规划识别
        模块自己生成的完整代理，不会放行普通的占用缺失障碍。
    """

    if blocker.planning_geometry != "conservative_raw_bounds":
        return False
    if blocker.occupancy is not None or len(blocker.points) == 0:
        return False
    if blocker.raw_mins is None or blocker.raw_maxs is None:
        return False
    raw_mins = np.asarray(blocker.raw_mins, dtype=np.float64)
    raw_maxs = np.asarray(blocker.raw_maxs, dtype=np.float64)
    return bool(
        raw_mins.shape == (3,)
        and raw_maxs.shape == (3,)
        and np.all(np.isfinite(raw_mins))
        and np.all(np.isfinite(raw_maxs))
        and np.all(raw_maxs >= raw_mins)
    )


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


def blocker_support_half_width(
    blocker: ClutterAABB,
    push_direction: np.ndarray,
) -> float:
    """Return observed support half-width along one horizontal push direction.

    The OBB is preferred because it follows the observed object's yaw. AABB
    half extents are the conservative fallback when robust occupancy is not
    available. No simulator body pose or geom size is read.

    中文：返回障碍在指定水平推动方向上的观测支撑半宽。优先使用能
    跟随物体偏航的 OBB；缺少可靠占用时回退到 AABB。不读取仿真物体位姿
    或 geom 尺寸真值。
    """

    direction = np.asarray(push_direction, dtype=np.float64)[:2]
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-9:
        return float(max(np.min(blocker.half[:2]), 0.0))
    direction = direction / norm
    occupancy = blocker.occupancy
    if occupancy is not None:
        axes = np.asarray(occupancy.obb_axes_xy, dtype=np.float64)
        half = np.asarray(occupancy.obb_half_xy, dtype=np.float64)
        if axes.shape == (2, 2) and half.shape == (2,):
            local_direction = axes.T @ direction
            return float(np.sum(np.abs(local_direction) * np.maximum(half, 0.0)))
    return float(np.sum(np.abs(direction) * np.maximum(blocker.half[:2], 0.0)))


def adaptive_fixed_pad_contact_height(
    blocker: ClutterAABB,
    push_direction: np.ndarray,
    estimated_height: float,
    fallback_contact_z: float,
) -> float:
    """Choose a low, direction-aware fixed-pad contact height.

    Inputs are observation-derived blocker geometry, the candidate push
    direction, support-to-top height, and the legacy contact height. The output
    never raises the legacy height and remains bounded by platform clearance
    and the observed top. Disabling the feature returns the fallback exactly.

    中文：根据观测障碍几何和候选推动方向，为 fixed-pad 选择低位
    接触高度。结果不会高于旧高度，且受平台净空下限和观测顶面约束；
    关闭特性开关时原样返回旧高度。
    """

    if not bool(getattr(cfg, "CLUTTER_PUSH_ADAPTIVE_LOW_PAD_HEIGHT", False)):
        return float(fallback_contact_z)
    height = max(float(estimated_height), 0.0)
    voxel_size = (
        float(blocker.occupancy.voxel_size)
        if blocker.occupancy is not None
        else float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004))
    )
    lower = min(
        float(getattr(cfg, "CLUTTER_PUSH_CONTACT_HEIGHT_MIN", 0.012)),
        0.5 * height,
    )
    upper = min(
        float(getattr(cfg, "CLUTTER_PUSH_CONTACT_HEIGHT_MAX", 0.050)),
        max(height - voxel_size, voxel_size),
    )
    support_half = blocker_support_half_width(blocker, push_direction)
    stability_height = min(
        float(getattr(cfg, "CLUTTER_PUSH_LOW_PAD_SUPPORT_HALF_RATIO", 0.85))
        * support_half,
        float(getattr(cfg, "CLUTTER_PUSH_LOW_PAD_MAX_HEIGHT_FRACTION", 0.45))
        * height,
    )
    # A very low fingertip site can place the thicker physical jaw root inside
    # a tall blocker before contact. Keep the root above the observed top; the
    # full swept-geometry guard still verifies the actual candidate posture.
    # 爪尖过低时，更粗的夹爪根部可能在接触前插入高障碍。因此先用观测
    # 顶面给出根部净空下限，之后仍由完整扫掠几何守卫验证真实姿态。
    root_clearance_height = max(
        height
        - float(
            getattr(
                cfg,
                "CLUTTER_PUSH_PAD_TO_ROOT_VERTICAL_SEPARATION",
                0.055,
            )
        )
        + float(getattr(cfg, "CLUTTER_PUSH_PAD_ROOT_TOP_CLEARANCE", 0.008)),
        0.0,
    )
    desired_height = max(stability_height, root_clearance_height)
    contact_offset = float(
        np.clip(desired_height, min(lower, upper), upper)
    )
    adaptive_z = float(PLAT_TOP + contact_offset)
    return float(min(float(fallback_contact_z), adaptive_z))


def overhead_approach_lift_options(
    blocker: ClutterAABB,
    contact_height: float,
    configured_options: tuple[float, ...] | list[float],
) -> tuple[float, ...]:
    """Return staging lifts that clear the observed raw blocker top.

    Inputs / 输入:
        RGB-D blocker bounds, planned contact height, and configured lifts.
        RGB-D 障碍边界、计划接触高度和配置抬升候选。
    Output / 输出:
        Ordered candidates whose staging TCP clears ``raw_maxs[2]`` plus a
        pusher/uncertainty margin. If none is high enough, returns the exact
        minimum. Disabling the feature returns the original tuple unchanged.
        能让高位 TCP 越过 ``raw_maxs[2]`` 并保留推面/观测余量的有序
        候选；若都不够高，返回精确最低值。关闭特性时原样返回。
    Side effects / 副作用:
        None; no MuJoCo pose or scene identity is read.
        无；不读取 MuJoCo 位姿或场景标识。
    """

    options = tuple(float(value) for value in configured_options)
    if not bool(getattr(cfg, "CLUTTER_PUSH_ADAPTIVE_OVERHEAD_CLEARANCE", True)):
        return options
    raw_maxs = np.asarray(
        blocker.raw_maxs if blocker.raw_maxs is not None else blocker.maxs,
        dtype=np.float64,
    )
    minimum = max(
        float(raw_maxs[2])
        - float(contact_height)
        + float(getattr(cfg, "CLUTTER_PUSH_OVERHEAD_TOP_CLEARANCE", 0.020)),
        0.0,
    )
    safe = tuple(value for value in options if value + 1e-9 >= minimum)
    return safe if safe else (minimum,)


def fixed_root_contact_height(
    base_contact_z: float,
    estimated_height: float,
    voxel_size: float,
) -> float:
    """Return one observation-derived TCP height for a single root push.

    Inputs / 输入:
        ``base_contact_z`` from :func:`blocker_push_contact_height`, observed
        support-to-top ``estimated_height``, and occupancy ``voxel_size``.

    Output / 输出:
        World-frame root contact Z. It is never below the fixed-root platform
        clearance floor or above one voxel below the observed top.

    The helper deliberately returns one deterministic height. It expands the
    kinematic posture for tall blockers without multiplying every direction by
    a height-search loop. Setting
    ``CLUTTER_PUSH_ROOT_ADAPTIVE_CONTACT_HEIGHT=False`` restores the former
    fixed-floor behaviour.

    中文：根据 RGB-D 观测到的障碍高度，为单障碍根部直推返回
    一个确定的世界坐标 Z。结果不低于爪尖清空所需的物理下限，
    也不高于“观测顶面减一个体素”。该函数不读取 MuJoCo 物体真值。

    English contract / 英文契约:
        Purpose: choose one bounded fixed-root contact height from observed
        blocker geometry.
        Inputs: base contact Z, observed object height, and voxel size.
        Output: deterministic world-frame contact Z.
        Side effects: none; no simulator object truth is read.

    中文契约：
        用途：根据观测障碍几何选择一个有界的固定根部接触高度。
        输入：基础接触 Z、观测物体高度和体素尺寸。
        输出：确定性世界坐标接触 Z。
        副作用：无；不读取仿真物体真值。
    """

    height = max(float(estimated_height), 0.0)
    voxel = max(float(voxel_size), 0.0)
    root_floor = max(
        float(getattr(cfg, "CLUTTER_PUSH_ROOT_MIN_HEIGHT_ABOVE_SUPPORT", 0.068)),
        0.0,
    )
    root_top = max(height - voxel, 0.0)
    contact_offset = min(root_floor, root_top)
    if bool(getattr(cfg, "CLUTTER_PUSH_ROOT_ADAPTIVE_CONTACT_HEIGHT", False)):
        adaptive_offset = min(
            float(getattr(cfg, "CLUTTER_PUSH_ROOT_CONTACT_HEIGHT_FRACTION", 0.75))
            * height,
            float(getattr(cfg, "CLUTTER_PUSH_ROOT_CONTACT_HEIGHT_MAX", 0.080)),
            root_top,
        )
        contact_offset = max(contact_offset, adaptive_offset)
    return float(max(float(base_contact_z), PLAT_TOP + contact_offset))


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
            robust_gap = xy_aabb_gap(
                left.mins,
                left.maxs,
                right.mins,
                right.maxs,
            )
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
        if allow_conservative_uncertain and _is_complete_conservative_push_proxy(item):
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
            cfg.PLATFORM_X_RANGE,
            cfg.PLATFORM_Y_RANGE,
            margin,
        )
    moved_min = blocker.mins[:2] + np.asarray(translation_xy, dtype=float)[:2]
    moved_max = blocker.maxs[:2] + np.asarray(translation_xy, dtype=float)[:2]
    return bool(
        moved_min[0] >= cfg.PLATFORM_X_RANGE[0] + margin
        and moved_max[0] <= cfg.PLATFORM_X_RANGE[1] - margin
        and moved_min[1] >= cfg.PLATFORM_Y_RANGE[0] + margin
        and moved_max[1] <= cfg.PLATFORM_Y_RANGE[1] - margin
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
        limits.append((cfg.PLATFORM_X_RANGE[1] - margin - maxs[0]) / dv[0])
    elif dv[0] < -1e-9:
        limits.append((cfg.PLATFORM_X_RANGE[0] + margin - mins[0]) / dv[0])
    if dv[1] > 1e-9:
        limits.append((cfg.PLATFORM_Y_RANGE[1] - margin - maxs[1]) / dv[1])
    elif dv[1] < -1e-9:
        limits.append((cfg.PLATFORM_Y_RANGE[0] + margin - mins[1]) / dv[1])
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
    target_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    target_margin: float | None = None,
    diagnostics: dict[str, object] | None = None,
) -> float | None:
    """Find the minimum monotonic XY translation that exits the work sphere.

    The search uses only observed occupancy and known platform bounds. With
    ``target_bounds``, a direction may first approach and then pass the target:
    the complete translated blocker OBB must avoid the target box and its final
    pose must clear the workspace. Without bounds, the historical monotonic
    distance rule remains for compatibility.

    该搜索只使用观测占用和已知平台边界。提供 ``target_bounds`` 时，
    允许障碍先靠近再从目标侧面经过；整段平移 OBB 必须避开目标盒，
    且终点必须退出工作区。未提供边界时保留历史单调距离规则。

    English contract / 英文契约:
        Purpose: ``required_workspace_exit_distance`` implements the required workspace exit distance step.
        Inputs: ``blocker``, ``target_center``, ``direction``, ``radius``, ``max_travel``, ``target_bounds``, ``target_margin``, ``diagnostics``.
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
        if diagnostics is not None:
            diagnostics.update({"reason": "invalid_direction"})
        return None
    work_radius = float(
        getattr(cfg, "TARGET_WORKSPACE_RADIUS", 0.060) if radius is None else radius
    )
    before = blocker_workspace_distance(blocker, target_center)
    if before >= work_radius:
        if diagnostics is not None:
            diagnostics.update(
                {
                    "reason": "already_outside_workspace",
                    "required_travel": 0.0,
                    "minimum_workspace_distance": float(before),
                    "nonmonotonic": False,
                }
            )
        return 0.0
    available = _max_platform_travel(blocker, dv) if max_travel is None else float(max_travel)
    if available <= 1e-6:
        if diagnostics is not None:
            diagnostics.update({"reason": "insufficient_platform_travel"})
        return None
    step = min(float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004)) * 0.5, 0.002)
    samples = np.linspace(0.0, available, max(3, int(np.ceil(available / step)) + 1))
    previous = before
    minimum_distance = before
    minimum_distance_travel = 0.0
    low = 0.0
    for travel in samples[1:]:
        distance = blocker_workspace_distance(blocker, target_center, dv * float(travel))
        if distance < minimum_distance:
            minimum_distance = float(distance)
            minimum_distance_travel = float(travel)
        if target_bounds is None and distance + 1e-6 < previous:
            if diagnostics is not None:
                diagnostics.update(
                    {
                        "reason": "moves_toward_target_without_swept_geometry",
                        "minimum_workspace_distance": float(minimum_distance),
                        "minimum_distance_travel": float(minimum_distance_travel),
                        "nonmonotonic": True,
                    }
                )
            return None
        if distance >= work_radius:
            high = float(travel)
            for _ in range(18):
                mid = (low + high) * 0.5
                if blocker_workspace_distance(blocker, target_center, dv * mid) >= work_radius:
                    high = mid
                else:
                    low = mid
            required = float(high)
            swept_collision = bool(
                target_bounds is not None
                and translated_blocker_obb_sweep_intersects_target(
                    blocker,
                    target_bounds,
                    dv,
                    required,
                    margin=target_margin,
                )
            )
            if diagnostics is not None:
                diagnostics.update(
                    {
                        "reason": (
                            "target_swept_obb_collision"
                            if swept_collision
                            else "workspace_exit_found"
                        ),
                        "required_travel": required,
                        "minimum_workspace_distance": float(minimum_distance),
                        "minimum_distance_travel": float(minimum_distance_travel),
                        "nonmonotonic": bool(minimum_distance < before - 1e-6),
                        "target_swept_obb_collision": swept_collision,
                    }
                )
            return None if swept_collision else required
        previous = distance
        low = float(travel)
    if diagnostics is not None:
        diagnostics.update(
            {
                "reason": "workspace_exit_not_reached",
                "minimum_workspace_distance": float(minimum_distance),
                "minimum_distance_travel": float(minimum_distance_travel),
                "nonmonotonic": bool(minimum_distance < before - 1e-6),
            }
        )
    return None


def translated_blocker_obb_sweep_intersects_target(
    blocker: ClutterAABB,
    target_bounds: tuple[np.ndarray, np.ndarray],
    direction: np.ndarray,
    travel: float,
    *,
    margin: float | None = None,
) -> bool:
    """Continuously test a translated observed blocker OBB against target AABB.

    The XY test uses swept separating-axis intervals, so it checks the complete
    continuous translation rather than a finite set of poses. Z is static for
    a planar push. Inputs are observation-derived geometry only.

    使用扫掠分离轴时间区间，连续检查观测障碍 OBB 的整段 XY 平移
    是否与目标 AABB 相交；平面推动中 Z 不变。本函数只使用感知几何。
    """

    dv = _unit(direction)
    distance = max(float(travel), 0.0)
    if dv is None or distance <= 0.0:
        return False
    target_min, target_max = (
        np.asarray(value, dtype=np.float64).reshape(3)
        for value in target_bounds
    )
    clearance = max(
        0.0,
        float(
            getattr(cfg, "CLUTTER_PUSH_TARGET_GEOMETRY_MARGIN", 0.001)
            if margin is None
            else margin
        ),
    )
    occupancy = blocker.occupancy
    if occupancy is not None:
        blocker_center_xy = np.asarray(occupancy.obb_center_xy, dtype=np.float64)
        blocker_axes = np.asarray(occupancy.obb_axes_xy, dtype=np.float64).reshape(2, 2)
        blocker_half = np.asarray(occupancy.obb_half_xy, dtype=np.float64).reshape(2)
        blocker_z_min = min(float(occupancy.z_range[0]), float(blocker.mins[2]))
        blocker_z_max = max(float(occupancy.z_range[1]), float(blocker.maxs[2]))
    else:
        blocker_min = np.asarray(blocker.mins, dtype=np.float64)
        blocker_max = np.asarray(blocker.maxs, dtype=np.float64)
        blocker_center_xy = 0.5 * (blocker_min[:2] + blocker_max[:2])
        blocker_axes = np.eye(2, dtype=np.float64)
        blocker_half = 0.5 * (blocker_max[:2] - blocker_min[:2])
        blocker_z_min = float(blocker_min[2])
        blocker_z_max = float(blocker_max[2])
    if (
        blocker_z_max + clearance < float(target_min[2])
        or float(target_max[2]) + clearance < blocker_z_min
    ):
        return False

    target_center_xy = 0.5 * (target_min[:2] + target_max[:2])
    target_half = 0.5 * np.maximum(target_max[:2] - target_min[:2], 0.0)
    interval_start = 0.0
    interval_end = distance
    axes = [blocker_axes[:, 0], blocker_axes[:, 1], np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    relative_center = blocker_center_xy - target_center_xy
    for raw_axis in axes:
        axis = _unit(raw_axis)
        if axis is None:
            continue
        blocker_radius = float(
            np.sum(np.abs(blocker_axes.T @ axis) * blocker_half)
        )
        target_radius = float(np.sum(np.abs(axis) * target_half))
        overlap_limit = blocker_radius + target_radius + clearance
        initial_projection = float(relative_center @ axis)
        projected_speed = float(dv @ axis)
        if abs(projected_speed) <= 1e-12:
            if abs(initial_projection) > overlap_limit:
                return False
            continue
        first = (-overlap_limit - initial_projection) / projected_speed
        second = (overlap_limit - initial_projection) / projected_speed
        axis_start, axis_end = sorted((float(first), float(second)))
        interval_start = max(interval_start, axis_start)
        interval_end = min(interval_end, axis_end)
        if interval_start > interval_end + 1e-12:
            return False
    return interval_start <= interval_end + 1e-12


def bounded_grasp_corridor_travel(
    required_travel: float | None,
    minimum_travel: float,
    maximum_travel: float,
) -> float | None:
    """Return a positive, bounded nudge for a verified blocked grasp corridor.

    English contract:
        ``required_travel`` is the observed distance needed to move the blocker
        outside the candidate's target keepout. Zero does not mean that no
        action is needed when grasp preflight has already proved that the full
        gripper sweep is blocked; it means only that the blocker is outside the
        smaller target-centre keepout. In that case return the existing minimum
        calibrated shove. ``None`` remains unavailable, and the result stays
        within the short-clear budget.

    中文契约：
        ``required_travel`` 是根据观测几何计算的、将障碍移出候选
        目标保护区的距离。当抓取预检已证明完整夹爪扫掠通道
        被挡住时，零只表示障碍在较小的目标中心保护区之外，
        不表示无需动作；此时返回既有标定的最小推动距离。
        ``None`` 仍表示该方向不可用，结果不超过短清障上限。
    """

    if required_travel is None:
        return None
    minimum = max(float(minimum_travel), 0.0)
    maximum = max(float(maximum_travel), 0.0)
    if maximum + 1e-9 < minimum:
        return None
    return min(max(float(required_travel), minimum), maximum)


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


def blocker_observation_uncertainty_buffer(blocker: ClutterAABB) -> float:
    """Return the bounded XY safety envelope implied by RGB-D disagreement.

    Inputs / 输入:
        A blocker whose optional ``ObservedOccupancy`` was fused from RGB-D
        views. / 一个可带有多视角 RGB-D 占用记录的障碍。

    Output / 输出:
        Non-negative metres added to safety checks. The nominal OBB remains the
        source of contact points; this value only expands guards.
        返回加入安全判断的非负米制余量；接触点仍由名义 OBB 决定。

    The formula is intentionally shared with workspace-exit planning so the
    platform guard and target-workspace guard cannot disagree about how much
    observation uncertainty exists. Conservative raw-bound proxies have no
    occupancy and therefore need no second inflation.
    该公式与目标工作区退出规划共用，避免平台守卫与工作区守卫各自定义
    不一致的不确定性。保守原始边界代理已经扩张，不再重复加余量。
    """

    occupancy = blocker.occupancy
    if occupancy is None:
        return 0.0
    cap = float(getattr(cfg, "TARGET_WORKSPACE_UNCERTAINTY_BUFFER_MAX", 0.015))
    return max(
        0.0,
        min(
            cap,
            0.5 * max(float(occupancy.center_spread), 0.0)
            + float(occupancy.voxel_size),
        ),
    )


def push_platform_safety_gate(
    members: list[ClutterAABB] | tuple[ClutterAABB, ...],
    translation_xy: np.ndarray,
) -> dict[str, object]:
    """Check nominal and forward-uncertain platform containment once.

    Inputs / 输入:
        Moving blocker(s) and their planned common XY translation.
        待推动障碍及其共同的 XY 规划位移。

    Output / 输出:
        ``nominal_ok`` reports the historical endpoint OBB check.
        ``envelope_ok`` extends that endpoint only *forward* along the planned
        translation by the observation-derived uncertainty. The transverse
        footprint remains the measured occupancy: a continuing straight push
        must not reinterpret unchanged lateral occupancy as a new edge risk.
        Platform rectangles are convex, so a supported start and a safe
        forward endpoint cover the newly swept segment.

        ``nominal_ok`` 是原有终点 OBB 判断；``envelope_ok`` 只把观测不确定性
        沿规划推动方向加在终点前方。横向保持实际观测占用，避免继续
        直推时把已经存在的横向占用重新判成越界。平台矩形为凸集，
        已支撑的起点和安全的前向终点足以覆盖新增扫掠段。
    """

    translation = np.asarray(translation_xy, dtype=float)[:2]
    travel = float(np.linalg.norm(translation))
    direction = translation / travel if travel > 1e-9 else None
    moving = tuple(members)
    base_margin = float(getattr(cfg, "CLUTTER_PLATFORM_KEEP_MARGIN", 0.010))
    buffers = {
        item.name: blocker_observation_uncertainty_buffer(item)
        for item in moving
    }
    # A straight push cannot worsen clearance on an unchanged transverse axis.
    # Keep the configured margin only on axes with commanded motion; on the
    # other axis require actual platform support without inventing a new edge
    # violation. This also keeps the nominal and uncertainty checks consistent.
    # 直推不会恶化未发生位移的横向净空：运动轴保留配置余量，
    # 横向轴只要求物体仍被平台支撑，避免把已存在的边缘状态误判为新风险。
    axis_margins = np.array(
        [
            base_margin
            if direction is None or abs(float(direction[axis])) > 1e-9
            else 0.0
            for axis in range(2)
        ],
        dtype=float,
    )

    def endpoint_on_platform(item: ClutterAABB, forward_extra: float = 0.0) -> bool:
        """Check one endpoint with motion-axis-specific platform margins.

        使用按运动轴分配的平台余量，检查单个障碍的推动终点。
        """

        if cfg.ROBUST_OBJECT_OCCUPANCY and item.occupancy is not None:
            corners = np.asarray(item.occupancy.obb_corners_xy, dtype=float)
        else:
            corners = np.array(
                [
                    [item.mins[0], item.mins[1]],
                    [item.mins[0], item.maxs[1]],
                    [item.maxs[0], item.mins[1]],
                    [item.maxs[0], item.maxs[1]],
                ],
                dtype=float,
            )
        endpoint = corners + translation
        if direction is not None and forward_extra > 0.0:
            endpoint = np.vstack(
                [endpoint, endpoint + direction * float(forward_extra)]
            )
        mins = np.min(endpoint, axis=0)
        maxs = np.max(endpoint, axis=0)
        return bool(
            mins[0] >= cfg.PLATFORM_X_RANGE[0] + axis_margins[0]
            and maxs[0] <= cfg.PLATFORM_X_RANGE[1] - axis_margins[0]
            and mins[1] >= cfg.PLATFORM_Y_RANGE[0] + axis_margins[1]
            and maxs[1] <= cfg.PLATFORM_Y_RANGE[1] - axis_margins[1]
        )

    nominal_ok = bool(
        moving and all(endpoint_on_platform(item) for item in moving)
    )

    def forward_envelope_on_platform(item: ClutterAABB) -> bool:
        """Check the nominal endpoint plus its forward uncertainty tail.

        检查名义推动终点以及沿推动方向延伸的不确定性尾段。
        """

        if direction is None:
            return _translated_aabb_on_platform(
                item,
                translation,
                base_margin + buffers[item.name],
            )
        return endpoint_on_platform(item, buffers[item.name])

    envelope_ok = bool(
        nominal_ok and all(forward_envelope_on_platform(item) for item in moving)
    )
    return {
        "nominal_ok": nominal_ok,
        "envelope_ok": envelope_ok,
        "base_margin": base_margin,
        "axis_margins": axis_margins.tolist(),
        "uncertainty_buffers": buffers,
        "uncertainty_model": (
            "forward_longitudinal_only"
            if direction is not None
            else "stationary_isotropic"
        ),
        "transverse_uncertainty_buffer": 0.0,
        "max_uncertainty_buffer": max(buffers.values(), default=0.0),
    }


def first_geometry_refinement_signal(
    diagnostics_by_blocker: dict[str, dict[str, object]],
) -> dict[str, object] | None:
    """Return the first planner-owned request for better observed geometry.

    Inputs / 输入:
        Per-blocker diagnostics produced by the existing push planners.
        现有推动规划器产生的逐障碍诊断。

    Output / 输出:
        The original diagnostic mapping, or ``None``. This keeps workflow code
        from reinterpreting individual rejection counters and provides one
        boundary between planning evidence and the existing rescan coordinator.
        返回原始诊断映射或 ``None``；workflow 不再自行解释每个拒绝计数，
        规划证据与现有补扫协调器之间只有这一处接口。
    """

    return next(
        (
            detail
            for detail in diagnostics_by_blocker.values()
            if str(detail.get("reason", ""))
            == "blocker_geometry_refinement_required"
        ),
        None,
    )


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

    return float(nominal_radius) + blocker_observation_uncertainty_buffer(blocker)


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


def observed_side_face_normals(blocker: ClutterAABB) -> list[np.ndarray]:
    """Return the four admissible straight-push directions of one blocker.

    Inputs / 输入:
        An RGB-D-derived blocker occupancy. A confident PCA-OBB contributes
        its two horizontal axes; uncertain or missing occupancy falls back to
        the robot-known world X/Y axes.
        RGB-D 障碍占用。可信 PCA-OBB 提供两条水平主轴；占用不确定或缺失时
        保守使用机器人已知的世界 X/Y 轴。
    Output / 输出:
        Four normalized ``+axis/-axis`` side-face normals. Every returned
        direction is perpendicular to an observed side face, so the planner
        cannot create a diagonal contact trajectory relative to that face.
        四个归一化的侧面法向；后续规划不会相对该推面产生斜推轨迹。
    Side effects / 副作用:
        None. No MuJoCo body pose or object truth is read.
        无；不读取 MuJoCo 物体位姿或其他真值。
    """

    occupancy = blocker.occupancy
    if occupancy is not None and not bool(occupancy.uncertain):
        axes = np.asarray(occupancy.obb_axes_xy, dtype=np.float64).reshape(2, 2)
    else:
        axes = np.eye(2, dtype=np.float64)
    candidates: list[np.ndarray] = []
    for axis_index in range(2):
        axis = _unit(axes[:, axis_index])
        if axis is None:
            continue
        candidates.extend((axis, -axis))
    return _unique_dirs(candidates, cosine_threshold=0.999)


def straight_reveal_direction_candidates(
    blocker: ClutterAABB,
    away_direction: np.ndarray,
) -> list[np.ndarray]:
    """Return every straight side-face push, ordered by likely reveal value.

    Inputs / 输入:
        Observed blocker geometry and the camera-to-shadow ``away`` axis.
        观测障碍几何与“相机指向阴影”的 ``away`` 轴。
    Output / 输出:
        All four observed OBB face normals. Camera-facing directions are tried
        first, but no direction is removed here; the continuous swept-OBB
        shadow test performs the actual target-risk rejection later.
        返回观测 OBB 的全部四个侧面法向。朝相机方向优先，但此处
        不删除任何方向；后续由连续 OBB 扫掠与阴影相交检查真正判断目标风险。
    Side effects / 副作用:
        None; all inputs are observation-derived.
        无；所有输入均来自观测。
    """

    away = _unit(away_direction)
    if away is None:
        return []
    candidates = observed_side_face_normals(blocker)
    candidates.sort(
        key=lambda direction: (
            float(direction @ away),
            -_max_platform_travel(blocker, direction),
        )
    )
    return candidates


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
    if mode == "fixed_root":
        requested = str(
            getattr(cfg, "CLUTTER_PUSH_ROOT_CONTACT_SITE", "fixed_root_push")
        )
    elif mode == "fixed_finger":
        requested = str(
            getattr(cfg, "CLUTTER_PUSH_FINGER_CONTACT_SITE", "fixed_finger_push")
        )
    else:
        requested = str(getattr(cfg, "CLUTTER_PUSH_CONTACT_SITE", "fixed_pad"))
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
        Output: normalized ``fixed_pad``, ``fixed_finger`` or ``fixed_root``.
        Failure behavior: unknown values fail closed to ``fixed_pad``.

    中文契约：
        输入：配置中的 ``CLUTTER_PUSH_CONTACT_MODE``。
        输出：规范化后的 ``fixed_pad``、``fixed_finger`` 或
        ``fixed_root``。
        失败行为：未知值安全回退为 ``fixed_pad``。

    Output / 输出:
        ``fixed_root`` selects the broad fixed-jaw root. ``fixed_pad`` restores
        the legacy fingertip-pad profile. Unknown values fail closed to
        ``fixed_pad`` so an invalid configuration never legalizes root contact.

        ``fixed_root`` 使用固定夹爪根部宽推面；``fixed_pad`` 恢复旧垫片。
        未知配置按 ``fixed_pad`` 安全回退，不会意外放宽根部碰撞。
    """

    mode = str(getattr(cfg, "CLUTTER_PUSH_CONTACT_MODE", "fixed_pad")).strip().lower()
    return mode if mode in {"fixed_pad", "fixed_finger", "fixed_root"} else "fixed_pad"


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


def alternate_contact_fallback_mode(
    contact_mode: str,
    member_count: int,
    contact_mode_override: str | None,
) -> str | None:
    """Return the one-shot alternate pusher for a failed single-blocker plan.

    English contract:
        Inputs are the primary contact mode, observed group size, and internal
        retry override. Output is the opposite guarded contact mode, or
        ``None`` when fallback is disabled, grouped, or already retried.
        This function only selects a mode; the caller must regenerate and
        revalidate the complete plan.

    中文契约：
        输入首选接触模式、观测障碍组大小和内部重试标记。输出受守卫的
        另一种接触模式；若回退被禁用、障碍成组或已经重试，则返回
        ``None``。本函数只选模式，调用者必须完整重建并重新验证轨迹。
    """

    if int(member_count) != 1 or contact_mode_override is not None:
        return None
    mode = str(contact_mode)
    if mode == "fixed_root" and bool(
        getattr(cfg, "CLUTTER_PUSH_ROOT_TO_PAD_FALLBACK", False)
    ):
        return "fixed_pad"
    if mode == "fixed_pad" and bool(
        getattr(cfg, "CLUTTER_PUSH_PAD_TO_ROOT_FALLBACK", False)
    ):
        return "fixed_root"
    return None


def joint_push_contact_modes(
    preferred_mode: str,
    member_count: int,
) -> tuple[str, ...]:
    """Return contact modes that must complete planning before selection.

    English contract:
        Inputs are the observation-derived preferred mode and blocker-group
        size. A single blocker returns the preferred mode, the enabled physical
        finger-shaft candidate, and the previous alternate mode. A coupled
        group keeps its calibrated root-only policy.
        This function only enumerates modes and never relaxes a safety guard.

    中文契约：
        输入由观测尺寸得到的首选接触模式和障碍组大小。单障碍返回首选模式
        、已启用的实体爪指中段候选及既有备选；相邻障碍组继续
        使用既有的爪根策略。本函数只
        枚举候选，不放宽任何安全检查。
    """

    preferred = (
        str(preferred_mode)
        if str(preferred_mode) in {"fixed_root", "fixed_finger", "fixed_pad"}
        else push_contact_mode()
    )
    if int(member_count) != 1:
        return (preferred,)
    alternate = alternate_contact_fallback_mode(preferred, 1, None)
    modes = [preferred]
    if bool(getattr(cfg, "CLUTTER_PUSH_FINGER_CONTACT_CANDIDATE", False)):
        modes.append("fixed_finger")
    if alternate is not None:
        modes.append(alternate)
    return tuple(dict.fromkeys(modes))


def _complete_push_plan_rank(
    plan: PushPlan,
    plan_diagnostics: dict[str, object],
    preferred_mode: str,
    estimated_height: float,
    seed_q: np.ndarray,
) -> tuple[float | int | str, ...]:
    """Rank fully guarded push plans by clearance and contact stability.

    English contract:
        Every input plan has already passed IK, whole-arm swept collision,
        platform, target, blocker, and retreat checks. A pad plan whose root is
        predicted to contact first is ranked behind a complete non-risky plan.
        Larger measured clearance, lower contact leverage, and smaller lateral
        offset then favor stable face-centred pushes. The scale-aware mode is
        only a deterministic tie-breaker.

    中文契约：
        输入计划均已通过 IK、整机扫掠、平台、目标、障碍和回撤检查。若预测
        夹垫方案会由爪根先接触，则它排在完整可行的无风险方案之后。之后再按
        实测净空、接触高度和横向偏移选择稳定正面推动；尺寸规则只作平局裁决。
    """

    root_precontact_risk = bool(
        plan_diagnostics.get("auxiliary_root_precontact_risk", False)
    )
    clearance = float(plan_diagnostics.get("observed_posture_clearance", 0.0))
    if not np.isfinite(clearance):
        clearance = 0.0
    height_scale = max(float(estimated_height), 1e-6)
    leverage_ratio = max(float(plan.height) - float(PLAT_TOP), 0.0) / height_scale
    errors = tuple(float(value) for value in (plan.waypoint_errors or ()))
    max_ik_error = max(errors, default=float("inf"))
    waypoints = tuple(plan.joint_waypoints or ())
    previous = np.asarray(seed_q, dtype=np.float64)[:5]
    joint_travel = 0.0
    for waypoint in waypoints:
        current = np.asarray(waypoint, dtype=np.float64)[:5]
        joint_travel += float(np.linalg.norm(current - previous))
        previous = current
    return (
        1 if root_precontact_risk else 0,
        1 if bool(plan.incremental) else 0,
        -clearance,
        leverage_ratio,
        abs(float(plan.lateral_offset)),
        0 if str(plan.contact_mode) == str(preferred_mode) else 1,
        max_ik_error,
        joint_travel,
        float(plan.shove_distance or 0.0),
        str(plan.contact_mode),
    )


def select_joint_push_contact_plan(
    planner: Callable[[str, dict[str, object]], PushPlan | None],
    preferred_mode: str,
    member_count: int,
    estimated_height: float,
    seed_q: np.ndarray,
    diagnostics: dict[str, object] | None,
) -> PushPlan | None:
    """Plan every enabled contact mode and select one complete safe plan.

    ``planner`` is the internal single-mode adapter. Each call regenerates the
    complete geometry, IK, swept path, and retreat checks for that contact mode.
    The returned diagnostics retain a compact audit of every attempted mode.

    ``planner`` 是内部单模式适配器。每次调用都会按该接触模式重新生成完整
    几何、IK、扫掠路径和回撤检查。输出诊断保留每种模式的紧凑审计记录。
    """

    modes = joint_push_contact_modes(preferred_mode, member_count)
    attempts: list[
        tuple[str, PushPlan | None, dict[str, object], tuple[float | int | str, ...] | None]
    ] = []
    for mode in modes:
        mode_diagnostics: dict[str, object] = {}
        plan = planner(mode, mode_diagnostics)
        rank = (
            _complete_push_plan_rank(
                plan,
                mode_diagnostics,
                preferred_mode,
                estimated_height,
                seed_q,
            )
            if plan is not None
            else None
        )
        attempts.append((mode, plan, mode_diagnostics, rank))

    feasible = [attempt for attempt in attempts if attempt[1] is not None]
    selected = min(feasible, key=lambda attempt: attempt[3]) if feasible else None
    selected_diagnostics = (
        selected[2]
        if selected is not None
        else next(
            (
                attempt[2]
                for attempt in attempts
                if attempt[0] == str(preferred_mode)
            ),
            attempts[0][2],
        )
    )
    if diagnostics is not None:
        diagnostics.update(selected_diagnostics)
        diagnostics["joint_contact_selection"] = {
            "policy": "complete_plan_clearance_stability",
            "preferred_mode": str(preferred_mode),
            "tested_modes": list(modes),
            "selected_mode": selected[0] if selected is not None else None,
            "attempts": [
                {
                    "contact_mode": mode,
                    "outcome": "feasible" if plan is not None else "unavailable",
                    "reason": mode_diagnostics.get("reason"),
                    "tested_ik_configurations": int(
                        mode_diagnostics.get("tested_ik_configurations", 0)
                    ),
                    "observed_posture_clearance": mode_diagnostics.get(
                        "observed_posture_clearance"
                    ),
                    "auxiliary_root_precontact_risk": mode_diagnostics.get(
                        "auxiliary_root_precontact_risk"
                    ),
                    "root_first_contact_fraction": mode_diagnostics.get(
                        "root_first_contact_fraction"
                    ),
                    "pad_first_contact_fraction": mode_diagnostics.get(
                        "pad_first_contact_fraction"
                    ),
                    "root_contact_lead_fraction": mode_diagnostics.get(
                        "root_contact_lead_fraction"
                    ),
                    "rank": list(rank) if rank is not None else None,
                    "failure_summary": (
                        summarize_push_planning_failure(mode_diagnostics)
                        if plan is None
                        else None
                    ),
                }
                for mode, plan, mode_diagnostics, rank in attempts
            ],
        }
    return selected[1] if selected is not None else None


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
    selected_contact_mode = (
        push_contact_mode() if contact_mode is None else str(contact_mode)
    )
    if (
        int(member_count) > 1
        and selected_contact_mode == "fixed_root"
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
    group_push = int(member_count) > 1
    threshold = float(
        getattr(
            cfg,
            "ADJACENT_GROUP_PUSH_MAX_SEGMENT"
            if group_push
            else "CLUTTER_PUSH_SINGLE_ROOT_LONG_STROKE_THRESHOLD",
            0.050,
        )
    )
    long_stroke = bool(
        float(travel) > threshold + 1e-9
        and str(contact_mode) == "fixed_root"
        and (
            bool(getattr(cfg, "ADJACENT_GROUP_PUSH_LONG_STROKE_ENABLED", False))
            if group_push
            else bool(
                getattr(
                    cfg,
                    "CLUTTER_PUSH_SINGLE_ROOT_LONG_STROKE_ENABLED",
                    True,
                )
            )
        )
    )
    if not long_stroke:
        return base
    step = max(
        float(
            getattr(
                cfg,
                "ADJACENT_GROUP_PUSH_LONG_STROKE_SAMPLE_STEP"
                if group_push
                else "CLUTTER_PUSH_SINGLE_ROOT_LONG_STROKE_SAMPLE_STEP",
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

    group_push = int(member_count) > 1
    threshold = float(
        getattr(
            cfg,
            "ADJACENT_GROUP_PUSH_MAX_SEGMENT"
            if group_push
            else "CLUTTER_PUSH_SINGLE_ROOT_LONG_STROKE_THRESHOLD",
            0.050,
        )
    )
    enabled = bool(
        getattr(cfg, "ADJACENT_GROUP_PUSH_LONG_STROKE_ENABLED", False)
        if group_push
        else getattr(
            cfg,
            "CLUTTER_PUSH_SINGLE_ROOT_LONG_STROKE_ENABLED",
            True,
        )
    )
    if not (
        float(travel) > threshold + 1e-9
        and str(contact_mode) == "fixed_root"
        and enabled
    ):
        return 1
    step = max(
        float(
            getattr(
                cfg,
                "ADJACENT_GROUP_PUSH_LONG_STROKE_WAYPOINT_STEP"
                if group_push
                else "CLUTTER_PUSH_SINGLE_ROOT_LONG_STROKE_WAYPOINT_STEP",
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
        configured = tuple(
            getattr(
                cfg,
                "CLUTTER_PUSH_ROOT_ALLOWED_CONTACT_GEOMS",
                ("fixed_root_col",),
            )
        )
        if bool(getattr(cfg, "CLUTTER_PUSH_ROOT_CONTACT_ASSEMBLY", False)):
            return tuple(dict.fromkeys((*configured, "moving_root_col")))
        return ("fixed_root_col",)
    if mode == "fixed_finger":
        return tuple(
            getattr(
                cfg,
                "CLUTTER_PUSH_FINGER_ALLOWED_CONTACT_GEOMS",
                ("fixed_finger_col", "moving_finger_col"),
            )
        )
    return tuple(
        getattr(
            cfg,
            "CLUTTER_PUSH_ALLOWED_CONTACT_GEOMS",
            ("fixed_pad_col", "moving_pad_col"),
        )
    )


def direct_blocker_planning_contact_geom_names(
    contact_mode: str | None = None,
) -> tuple[str, ...]:
    """Return direct-blocker geoms omitted from observation collision vetoes.

    The physical pusher always comes from :func:`push_contact_geom_names`.
    Fixed-root actions may additionally omit the two nonphysical pad proxies
    against the selected blocker only. Target, platform, unrelated clutter,
    links, wrist, and the passive root remain guarded.

    返回对当前直接障碍不参与观测碰撞否决的几何名。真实推面始终
    由 :func:`push_contact_geom_names` 给出；根部推动只额外忽略两个非实体
    夹垫代理，且只针对当前障碍。其他守卫不变。
    """

    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    names = list(push_contact_geom_names(mode))
    if mode == "fixed_root" and bool(
        getattr(cfg, "CLUTTER_PUSH_FIXED_ROOT_PAD_PROXIES_NONPHYSICAL", False)
    ):
        names.extend(("fixed_pad_col", "moving_pad_col"))
    return tuple(dict.fromkeys(names))


def auxiliary_root_planning_contact_geom_names(
    blocker: ClutterAABB,
    contact_mode: str | None,
    group_member_count: int,
) -> tuple[str, ...]:
    """Return observed-contact geoms deferred to guarded execution.

    Inputs / 输入:
        The observation-derived blocker envelope, selected push mode, and
        number of jointly moved blockers.

    Output / 输出:
        Both jaw-root proxy names only for an enabled large single-blocker
        ``fixed_pad`` fallback; otherwise an empty tuple.

    Semantics / 语义:
        These names are exempt only inside the existing planned-contact
        position envelope. This does not authorize contact in free-space
        approach. Exact runtime contact and selected-blocker motion must still
        satisfy the executor's auxiliary-contact guard.
        这些几何只在既有计划接触位置包络内交给执行期守卫；
        自由空间接近仍禁止接触。执行期仍必须同时确认真实接触
        和当前障碍已开始移动。
    """

    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    observed_height = max(float(blocker.maxs[2] - PLAT_TOP), 0.0)
    if (
        bool(getattr(cfg, "CLUTTER_PUSH_AUXILIARY_ROOT_CONTACT_ENABLED", False))
        and mode == "fixed_pad"
        and int(group_member_count) == 1
        and observed_height
        > float(getattr(cfg, "CLUTTER_PUSH_PAD_MAX_HEIGHT", 0.070))
    ):
        return ("fixed_root_col", "moving_root_col")
    return ()


def auxiliary_finger_planning_contact_geom_names(
    contact_mode: str | None,
    group_member_count: int,
) -> tuple[str, ...]:
    """Return finger contacts deferred to the bounded runtime guard.

    English: inputs are contact mode and moved blocker count; output is the two
    physical finger geom names only for an enabled, closed, single-blocker
    fixed-root or fixed-pad push. The caller may defer these names only after a
    verified collision-free low stand-off begins moving toward the selected
    blocker. Runtime still enforces penetration and motion confirmation. Side
    effects: none.

    中文：输入接触模式和共同移动障碍数；仅在已启用的单障碍闭爪
    fixed-root 或 fixed-pad 推动中返回两个真实爪指 geom。只有从
    已验证无碰的低位起点开始向当前障碍运动后，调用者才能延后
    这两个爪指的接触判定；执行期仍强制侵入和移动确认。
    """

    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    if (
        bool(
            getattr(cfg, "CLUTTER_PUSH_AUXILIARY_FINGER_CONTACT_ENABLED", False)
        )
        and mode in {"fixed_root", "fixed_pad"}
        and int(group_member_count) == 1
    ):
        return ("fixed_finger_col", "moving_finger_col")
    return ()


def nonphysical_pad_proxy_names(
    contact_mode: str | None = None,
) -> tuple[str, ...]:
    """Return pad proxies omitted globally during fixed-root path planning.

    Platform clearance intentionally does not use this list: that guard keeps
    a calibrated physical fingertip envelope. Object guards may omit these
    named localization boxes because the execution wrapper disables the same
    MuJoCo contacts for the action.

    返回根部推动规划中全局忽略的夹垫定位代理。平台守卫不使用该
    列表，仍保留标定的真实指尖包络；物体守卫则与执行期临时关闭
    同名 MuJoCo 接触的行为保持一致。
    """

    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    if mode == "fixed_root" and bool(
        getattr(cfg, "CLUTTER_PUSH_FIXED_ROOT_PAD_PROXIES_NONPHYSICAL", False)
    ):
        return ("fixed_pad_col", "moving_pad_col")
    return ()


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

    禁止集合始终排除当前已声明的受力几何，避免同一爪根同时进入
    “计划接触”和“禁止接触”两个互斥集合。
    """

    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    if mode == "fixed_root":
        forbidden = tuple(
            getattr(
                cfg,
                "CLUTTER_PUSH_ROOT_FORBIDDEN_CONTACT_GEOMS",
                ("fixed_pad_col", "moving_pad_col", "moving_root_col"),
            )
        )
        planned = set(push_contact_geom_names(mode))
        return tuple(name for name in forbidden if name not in planned)
    if mode == "fixed_finger":
        forbidden = tuple(
            getattr(
                cfg,
                "CLUTTER_PUSH_FINGER_FORBIDDEN_CONTACT_GEOMS",
                (
                    "fixed_root_col",
                    "moving_root_col",
                    "fixed_pad_col",
                    "moving_pad_col",
                ),
            )
        )
        planned = set(push_contact_geom_names(mode))
        return tuple(name for name in forbidden if name not in planned)
    return tuple(
        getattr(
            cfg,
            "CLUTTER_PUSH_FORBIDDEN_CONTACT_GEOMS",
            ("fixed_root_col", "moving_root_col"),
        )
    )


def moving_root_shove_graze_tolerance(
    contact_mode: str | None = None,
    group_member_count: int = 1,
) -> float:
    """Return the bounded passive moving-root tolerance for one shove.

    The moving root remains a forbidden planning geometry and never becomes a
    pushing surface. A non-zero result only authorizes shallow contact with the
    selected blocker during a single-blocker ``fixed_root`` shove. Group pushes
    stay strict because coupled-object motion is less predictable.

    English contract / 英文契约:
        Inputs: selected contact mode and number of blockers moved together.
        Output: maximum permitted moving-root penetration in metres.
        Side effects: none.

    中文契约：
        输入：当前接触模式和一起推动的障碍数量。
        输出：活动根部可容许的最大侵入深度，单位为米。
        副作用：无。活动根部仍是禁止规划几何，不会变成计划推面；只有单障碍
        ``fixed_root`` 推动可获得非零浅擦碰容差，成组推动继续保持严格。
    """

    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    if (
        mode != "fixed_root"
        or int(group_member_count) != 1
        or bool(getattr(cfg, "CLUTTER_PUSH_ROOT_CONTACT_ASSEMBLY", False))
        or not bool(
            getattr(cfg, "CLUTTER_PUSH_MOVING_ROOT_GRAZE_ENABLED", False)
        )
    ):
        return 0.0
    return max(
        float(
            getattr(
                cfg,
                "CLUTTER_PUSH_MOVING_ROOT_GRAZE_TOLERANCE",
                0.0,
            )
        ),
        0.0,
    )


def direct_blocker_runtime_guarded_bodies(
    contact_mode: str | None,
    group_member_count: int,
    phase: str,
) -> tuple[str, ...]:
    """Return direct-blocker contacts deferred to the runtime guard.

    English contract / 英文契约:
        Inputs: push contact mode, moved-member count, and path phase.
        Output: robot body names whose exact penetration is checked at runtime.
        Side effects: none.

    中文契约：
        输入：推动接触模式、一起移动的障碍数量和路径阶段。
        输出：由执行期守卫精确检查侵入深度的机器人 body 名称。
        副作用：无。

    The observation planner uses conservative mesh AABBs and therefore cannot
    measure physical penetration reliably. For a single-blocker ``fixed_root``
    motion, wrist and jaw-mesh overlap from ``pre_to_contact`` onward is
    delegated to exact execution contacts. The wrist keeps its configured
    2 mm limit; unnamed fixed/moving-jaw meshes retain zero contact tolerance.
    观测规划器使用保守网格 AABB，无法可靠测量真实穿透。单障碍
    ``fixed_root`` 动作从 ``pre_to_contact`` 开始，把手腕和夹爪网格重叠交给
    执行期精确接触判断；手腕保留配置的 2 mm 上限，未命名的固定/活动夹爪
    网格仍是零接触容差。
    """

    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    if (
        mode == "fixed_finger"
        and int(group_member_count) == 1
        and str(phase) in {"transit", "pre_to_contact", "shove", "retreat"}
    ):
        # The calibrated fixed-finger proxy and the original fixed-jaw
        # collision mesh share the same physical ``gripper`` body. Observation
        # AABBs cannot separate their shallow contact reliably, so only this
        # selected-blocker contact envelope is delegated to exact execution.
        # 标定爪指代理与原固定夹爪碰撞网格属于同一实体
        # ``gripper``。观测 AABB 难以稳定区分两者的浅接触，
        # 因此仅在当前障碍的计划接触包络内交给执行期精确守卫。
        return ("gripper",)
    if (
        mode == "fixed_pad"
        and int(group_member_count) == 1
        and str(phase) in {"pre_to_contact", "shove", "retreat"}
        and bool(
            getattr(cfg, "CLUTTER_PUSH_AUXILIARY_ROOT_CONTACT_ENABLED", False)
        )
    ):
        # Named root boxes are handled by the explicit contact allow-list.
        # Unnamed collision meshes on these two bodies represent the same jaw
        # root assembly and are delegated to the exact guarded controller.
        # 具名爪根 box 由显式接触白名单处理；这两个 body 上的
        # 无名碰撞 mesh 属于同一夹爪根部总成，交给执行器
        # 使用真实接触和障碍运动做精确守卫。
        return ("gripper", "moving_jaw_so101_v1")
    if (
        mode != "fixed_root"
        or int(group_member_count) != 1
        or str(phase) not in {"pre_to_contact", "shove", "retreat"}
        or not bool(getattr(cfg, "CLUTTER_PUSH_WRIST_GRAZE_ENABLED", False))
    ):
        return ()
    tolerance = max(
        float(getattr(cfg, "CLUTTER_PUSH_WRIST_GRAZE_TOLERANCE", 0.0)), 0.0
    )
    if tolerance <= 0.0:
        return ()
    return ("wrist", "gripper", "moving_jaw_so101_v1")


def postcontact_root_contact_allowed(
    contact_mode: str | None = None,
    group_member_count: int = 1,
) -> bool:
    """Return whether both jaw roots may touch the selected blocker in shove.

    This temporary allowance is deliberately narrow: it starts only after the
    planned fixed-root contact pose and applies only to one directly pushed
    blocker.  It does not authorize root contact during approach, with the
    target, with unrelated clutter, or while moving an adjacent group.

    中文：返回推动阶段是否允许两个夹爪根部接触当前障碍。该临时许可只在
    计划的固定根部接触位姿之后生效，并且只适用于一个直接推动的障碍；接近
    阶段、目标、其它障碍和成组推动均不获得该许可。
    """

    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    return bool(
        mode == "fixed_root"
        and int(group_member_count) == 1
        and getattr(
            cfg,
            "CLUTTER_PUSH_POSTCONTACT_ROOT_CONTACT_RELAXED",
            False,
        )
    )


def postcontact_pad_proxy_contact_ignored(
    contact_mode: str | None = None,
    group_member_count: int = 1,
) -> bool:
    """Return whether pad proxies are ignored against the selected blocker.

    The proxies remain active for grasp contact and telemetry. This policy only
    removes them from the selected blocker's post-contact fixed-root shove
    decision; approach, target, platform, unrelated clutter, and group pushes
    keep their existing guards.

    中文：返回推动期是否忽略夹垫代理与当前障碍的接触。代理仍参与夹取接触
    和遥测；这里只把它们从单障碍固定根部推动的接触后判定中移除，接近阶段、
    目标、平台、其它障碍及成组推动保持原守卫。
    """

    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    return bool(
        mode == "fixed_root"
        and int(group_member_count) == 1
        and getattr(
            cfg,
            "CLUTTER_PUSH_POSTCONTACT_PAD_PROXY_CONTACT_IGNORED",
            False,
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
        return half_depth + face_gap + _push_contact_standoff(mode)
    if mode == "fixed_finger":
        half_depth = float(
            getattr(cfg, "CLUTTER_PUSH_FINGER_HALF_DEPTH", 0.008)
        )
        face_gap = float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_FACE_GAP", 0.008))
        return half_depth + face_gap
    return float(getattr(cfg, "CLUTTER_PUSH_PAD_CONTACT_GAP", 0.0))


def _push_contact_standoff(contact_mode: str | None = None) -> float:
    """Return the extra upstream RGB-D margin for one contact profile.

    The same margin is added to commanded travel, so only the guarded
    precontact pose changes and the planned final endpoint stays fixed.
    / 返回接触面相对 RGB-D 边界的额外上游余量。指令行程会同量补偿，
    因此只改变受守卫的预接触位姿，不改变规划终点。
    """

    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    if mode != "fixed_root":
        return 0.0
    return max(
        float(getattr(cfg, "CLUTTER_PUSH_ROOT_OBSERVED_STANDOFF", 0.0)),
        0.0,
    )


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


def _push_grip_target(contact_mode: str | None = None) -> float:
    """Return the configured jaw opening for the selected pushing surface.

    English contract / 英文契约:
        Purpose: ``_push_grip_target`` implements the push grip target step.
        Inputs: optional ``fixed_pad`` or ``fixed_root`` contact mode.
        Output: Returns ``float``.
        Flow: directly calls ``bool``, ``getattr``, ``float``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_push_grip_target`` 实现推动`grip`目标步骤。
        输入：可选的 ``fixed_pad`` 或 ``fixed_root`` 接触模式。
        输出：返回 ``float``。
        流程：直接调用 ``bool``、``getattr``、``float``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    if not bool(getattr(cfg, "CLUTTER_PUSH_CENTERED_GRIP", True)):
        return float(getattr(cfg, "CLUTTER_PUSH_LEGACY_GRIP_TARGET", 0.60))
    if str(contact_mode) == "fixed_root":
        return float(getattr(cfg, "CLUTTER_PUSH_ROOT_GRIP_TARGET", 0.0))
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


def _commanded_pad_travel(
    object_travel: float,
    contact_mode: str | None = None,
) -> float:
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
    return (
        max(float(object_travel), 0.0)
        + compensation
        + _push_contact_standoff(contact_mode)
    )


def _observed_upstream_surface(blocker: ClutterAABB, direction: np.ndarray) -> np.ndarray:
    """Return the centre-line intersection with the observed near side.

    A projected point-cloud minimum usually belongs to a corner. Moving the
    object centre to that scalar projection can therefore create a point beside
    the object rather than on its face. Confident occupancies use the ray from
    the OBB centre opposite the push direction and intersect it with the OBB.
    Missing/uncertain occupancies use the same construction on robust or raw
    axis-aligned bounds. No simulator pose or object geometry is consumed.

    点云沿推动轴的最小投影通常来自棱角。若只把这个标量投影套到物体中心
    线上，得到的点可能位于物体轮廓外。可信占用改为从 OBB 中心沿推动反方向
    发射射线并与 OBB 侧面求交；占用缺失或不确定时对 AABB 做同样计算。

    English contract / 英文契约:
        Purpose: ``_observed_upstream_surface`` implements the observed upstream surface step.
        Inputs: ``blocker``, ``direction``.
        Output: Returns ``np.ndarray``.
        Flow: normalizes the direction and intersects a centre ray with an OBB or AABB.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_observed_upstream_surface`` 实现`observed``upstream``surface`步骤。
        输入：``blocker``、``direction``。
        输出：返回 ``np.ndarray``。
        流程：归一化方向，再计算中心射线与 OBB 或 AABB 近侧面的交点。
        副作用：未检测到直接外部状态写入。
    """

    direction = np.asarray(direction, dtype=float)[:2]
    direction = direction / (np.linalg.norm(direction) + 1e-9)
    occupancy = blocker.occupancy
    if occupancy is not None and not bool(occupancy.uncertain):
        axes = np.asarray(occupancy.obb_axes_xy, dtype=float).reshape(2, 2)
        raw_xy = np.asarray(occupancy.raw_points, dtype=float)[:, :2]
        percentile = float(
            np.clip(getattr(cfg, "CLUTTER_PUSH_SURFACE_PERCENTILE", 1.0), 0.0, 49.0)
        )
        if len(raw_xy):
            local = raw_xy @ axes
            local_mins = np.percentile(local, percentile, axis=0)
            local_maxs = np.percentile(local, 100.0 - percentile, axis=0)
            local_center = 0.5 * (local_mins + local_maxs)
            center = axes @ local_center
            half = 0.5 * (local_maxs - local_mins)
        else:
            center = np.asarray(occupancy.obb_center_xy, dtype=float).reshape(2)
            half = np.asarray(occupancy.obb_half_xy, dtype=float).reshape(2)
        half = np.maximum(
            half,
            float(getattr(occupancy, "voxel_size", cfg.OCCUPANCY_VOXEL_SIZE)) * 0.5,
        )
        local_direction = axes.T @ direction
        valid = np.abs(local_direction) > 1e-9
        ray_distances = half[valid] / np.abs(local_direction[valid])
        if len(ray_distances):
            return center - direction * float(np.min(ray_distances))

    bounds_mins = np.asarray(
        blocker.raw_mins if blocker.raw_mins is not None else blocker.mins,
        dtype=float,
    )[:2]
    bounds_maxs = np.asarray(
        blocker.raw_maxs if blocker.raw_maxs is not None else blocker.maxs,
        dtype=float,
    )[:2]
    center = 0.5 * (bounds_mins + bounds_maxs)
    half = np.maximum(0.5 * (bounds_maxs - bounds_mins), 1e-6)
    valid = np.abs(direction) > 1e-9
    ray_distances = half[valid] / np.abs(direction[valid])
    return center - direction * float(np.min(ray_distances))


def face_first_push_directions(
    blocker: ClutterAABB,
    target_xy: np.ndarray,
    target_keepout: float,
    contact_mode: str | None = None,
    *,
    target_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    contact_height: float | None = None,
    target_top: float | None = None,
    diagnostics: dict[str, object] | None = None,
) -> list[np.ndarray]:
    """Rank observed side-face normals that admit a target-safe approach.

    This module is a geometric shortlist, not a safety verdict. It enumerates
    the four side faces of a confident observed OBB (world axes for uncertain
    occupancy), rejects a face when reaching it crosses the target keepout, and
    rejects directions with no platform travel. When target bounds are present,
    an initially approaching direction is retained for the later continuous
    blocker-OBB sweep and workspace-exit check. The caller still performs
    clutter-corridor, IK, robot swept-geometry, effort, and execution checks.

    Inputs / 输入:
        blocker: observation-derived obstacle occupancy.
        target_xy: robust target-cloud centre in the platform plane.
        target_keepout: effective target-size-aware centreline threshold.
        contact_mode: selected fixed-pad or fixed-root pushing surface.
        target_bounds: optional observation-derived target XYZ bounds. Their
            presence defers direction projection to the swept OBB guard.
        contact_height/target_top: optional observed Z geometry. When the
            contact is above the target, a close XY approach is deferred to
            the mandatory full 3-D swept-geometry guard instead of being
            rejected by this coarse 2-D shortlist.
        diagnostics: optional audit record for every accepted or rejected face.
            This is observation-only and does not alter ranking or filtering.
        ``blocker``：由 RGB-D 建立的障碍占用。
        ``target_xy``：目标点云在平台平面的稳健中心。
        ``target_keepout``：随目标尺寸变化的有效中心线保护距离。
        ``contact_mode``：选定的夹垫或夹爪根部推面。
        ``contact_height/target_top``：可选的观测 Z 几何。高位接触
            允许近距离 XY 候选继续进入必须通过的三维整机扫掠守卫。
        ``diagnostics``：可选的逐面审计记录；只增加日志，不改变筛选。

    Output / 输出:
        Unit push directions ordered by increasing approach risk and available
        platform travel. An empty list means no face passed this coarse gate;
        the legacy direction fan may still be evaluated by the caller.
        返回按接近风险和平台可用行程排序的单位推动方向。空列表仅表示没有
        侧面通过本层粗筛；调用者仍可尝试旧方向扇。
    """

    target = np.asarray(target_xy, dtype=np.float64).reshape(2)
    occupancy = blocker.occupancy
    if occupancy is not None and not bool(occupancy.uncertain):
        axes = np.asarray(occupancy.obb_axes_xy, dtype=np.float64).reshape(2, 2)
    else:
        axes = np.eye(2, dtype=np.float64)
    center = np.asarray(
        occupancy.obb_center_xy if occupancy is not None else blocker.center[:2],
        dtype=np.float64,
    )
    approach_gap = min(
        float(value)
        for value in getattr(
            cfg,
            "CLUTTER_APPROACH_GAP_OPTIONS",
            (cfg.CLUTTER_APPROACH_GAP,),
        )
    )
    minimum_travel = float(getattr(cfg, "CLUTTER_MIN_PUSH_TRAVEL", 0.012))
    ranked: list[tuple[tuple[float, float, float, int, int], np.ndarray]] = []
    neutral_tolerance = max(
        float(
            getattr(
                cfg,
                "CLUTTER_PUSH_NEUTRAL_DIRECTION_TOLERANCE",
                0.0,
            )
        ),
        0.0,
    )
    snap_degrees = max(
        float(getattr(cfg, "CLUTTER_PUSH_FACE_AXIS_SNAP_DEGREES", 0.0)),
        0.0,
    )
    snap_cosine = float(np.cos(np.deg2rad(snap_degrees)))
    face_evaluations: list[dict[str, object]] = []
    for axis_index in range(2):
        axis = _unit(axes[:, axis_index])
        if axis is None:
            face_evaluations.append(
                {
                    "axis_index": int(axis_index),
                    "reason": "invalid_obb_axis",
                    "accepted": False,
                }
            )
            continue
        if snap_degrees > 0.0:
            cardinal_index = int(np.argmax(np.abs(axis)))
            cardinal = np.zeros(2, dtype=np.float64)
            cardinal[cardinal_index] = float(np.sign(axis[cardinal_index]) or 1.0)
            if float(axis @ cardinal) >= snap_cosine:
                axis = cardinal
        for sign_index, sign in enumerate((1.0, -1.0)):
            direction = axis * sign
            target_away_progress = float(direction @ (center - target))
            face_record: dict[str, object] = {
                "axis_index": int(axis_index),
                "sign_index": int(sign_index),
                "direction": np.asarray(direction, dtype=float).tolist(),
                "target_away_progress": float(target_away_progress),
                "neutral_tolerance": float(neutral_tolerance),
                "accepted": False,
            }
            if (
                target_bounds is None
                and target_away_progress < -neutral_tolerance - 1e-9
            ):
                face_record["reason"] = "push_direction_toward_target"
                face_evaluations.append(face_record)
                continue
            if target_away_progress < -neutral_tolerance - 1e-9:
                face_record["direction_projection_deferred_to_swept_obb"] = True
            surface = _observed_upstream_surface(blocker, direction)
            contact = _pad_contact_target(surface, direction, contact_mode)
            pre = contact - direction * approach_gap
            approach_distance = _segment_distance_xy(target, pre, contact)
            face_record.update(
                {
                    "surface_xy": np.asarray(surface, dtype=float).tolist(),
                    "contact_xy": np.asarray(contact, dtype=float).tolist(),
                    "precontact_xy": np.asarray(pre, dtype=float).tolist(),
                    "approach_distance_to_target": float(approach_distance),
                    "target_keepout": float(target_keepout),
                }
            )
            close_xy_approach = approach_distance + 1e-9 < float(target_keepout)
            if close_xy_approach:
                height_aware = bool(
                    getattr(cfg, "CLUTTER_PUSH_HEIGHT_AWARE_TARGET_KEEP_OUT", True)
                )
                clears_target_top = bool(
                    height_aware
                    and contact_height is not None
                    and target_top is not None
                    and float(contact_height)
                    > float(target_top)
                    + float(getattr(cfg, "CLUTTER_PUSH_TARGET_VERTICAL_MARGIN", 0.005))
                )
                face_record.update(
                    {
                        "height_aware": bool(height_aware),
                        "contact_height": (
                            None if contact_height is None else float(contact_height)
                        ),
                        "target_top": None if target_top is None else float(target_top),
                        "clears_target_top": bool(clears_target_top),
                    }
                )
                if not clears_target_top:
                    face_record["reason"] = "approach_enters_target_keepout"
                    face_evaluations.append(face_record)
                    continue
            platform_travel = _max_platform_travel(blocker, direction)
            face_record.update(
                {
                    "platform_travel": float(platform_travel),
                    "minimum_platform_travel": float(minimum_travel),
                }
            )
            if platform_travel + 1e-9 < minimum_travel:
                face_record["reason"] = "insufficient_platform_travel"
                face_evaluations.append(face_record)
                continue
            rank = (
                -target_away_progress,
                -approach_distance,
                -platform_travel,
                axis_index,
                sign_index,
            )
            ranked.append((rank, direction))
            face_record.update({"reason": "accepted", "accepted": True})
            face_evaluations.append(face_record)
    ranked.sort(key=lambda item: item[0])
    selected = _unique_dirs(
        [direction for _, direction in ranked],
        cosine_threshold=0.999,
    )
    if diagnostics is not None:
        rejection_counts: dict[str, int] = {}
        for face in face_evaluations:
            reason = str(face.get("reason", "unknown"))
            if reason != "accepted":
                rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
        diagnostics.update(
            {
                "mode": "observed_obb_side_faces",
                "evaluated_faces": len(face_evaluations),
                "accepted_faces": len(selected),
                "rejected_faces": max(len(face_evaluations) - len(selected), 0),
                "rejection_counts": rejection_counts,
                "face_evaluations": face_evaluations,
            }
        )
    return selected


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
    """Solve one push pose with a five-dimensional contact task.

    Both ``fixed_root`` and ``fixed_pad`` preserve contact XYZ and align the
    selected physical face-normal axis with the push direction. Rotation about
    that normal is deliberately unobserved by the task. ``jaw_side_sign`` is
    retained only for interface compatibility; deterministic wrist-roll seeds
    now explore the free rotation without turning it into a hard constraint.

    ``fixed_root`` 和 ``fixed_pad`` 都保留接触点 XYZ，并将真实受力面法向
    与推动方向对齐；绕该法向的转角不参与硬约束。
    ``jaw_side_sign`` 仅为保持旧接口而保留，自由转角由确定性腕滚转
    初值探索，不再被误写成硬姿态约束。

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
    # Both named contact sites inherit the frame of their real collision geom.
    # Auditing that frame avoids the calibrated ``gripperframe`` rotation from
    # silently converting a pad-face normal into a second, unrelated axis goal.
    # 两个接触 site 都继承对应真实碰撞体的坐标系。直接控制该
    # 坐标系，可避免 ``gripperframe`` 的标定旋转把夹垫法向误变成
    # 第二条无关的姿态约束。
    orientation_site_id = position_site_id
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
    # ``fixed_root_push`` and ``fixed_pad`` both use local X as the physical
    # face-normal axis in the calibrated model. ``theta`` remains in the public
    # interface because position-target helpers and old plans carry it, but it
    # no longer adds an impossible roll constraint to fixed-pad IK.
    # 标定模型中 ``fixed_root_push`` 与 ``fixed_pad`` 都以局部 X 轴表示
    # 受力面法向。``theta`` 仍保留在公开接口中，但不再给夹垫 IK
    # 增加五自由度机械臂无法同时满足的滚转约束。
    face_normal_target = pd
    for _ in range(iters):
        scratch.qpos[:6] = q
        scratch.ctrl[:6] = q
        mujoco.mj_forward(model, scratch)
        current_position = np.asarray(
            scratch.site_xpos[position_site_id], dtype=float
        )
        ep = np.asarray(pos, dtype=float) - current_position
        rot = scratch.site_xmat[orientation_site_id].reshape(3, 3)
        # A box face has two equivalent normal signs. Select the one nearest the
        # current posture, align that axis, and leave rotation around it free.
        # This is exactly 3 positional + 2 directional constraints.
        # 盒形推面有两个等价的法向符号。选择与当前姿态更近的符号，
        # 只对齐该轴，并释放绕轴转角；整个任务恰好是 3 个位置约束
        # 加 2 个方向约束。
        signed_normal = (
            face_normal_target
            if np.dot(rot[:, 0], face_normal_target) >= 0.0
            else -face_normal_target
        )
        er = np.cross(rot[:, 0], signed_normal)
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
        controlled_dofs = 5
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


def _authoritative_push_waypoint_errors(
    mujoco: object,
    model: object,
    waypoints: list[np.ndarray],
    targets: list[np.ndarray],
    *,
    contact_mode: str,
    high_approach_mode: str,
) -> tuple[float, ...]:
    """Measure the selected physical site at every returned joint waypoint.

    Inputs / 输入:
        ``waypoints`` and ``targets`` are ordered as raised approach,
        pre-contact/staging, contact, and shove points. ``contact_mode`` selects
        the real pushing site. / ``waypoints`` 与 ``targets`` 依次表示高位接近、
        预接触或转向、接触及推动点；``contact_mode`` 选择真实受力 site。

    Output / 输出:
        One Cartesian position error per waypoint, recomputed with MuJoCo
        forward kinematics. / 使用 MuJoCo 正运动学重新计算的一一对应位置误差。

    This helper is deliberately separate from IK generation so tests can stub
    only the physics audit without weakening the production contract.
    该函数与 IK 生成分离，使单元测试只替换物理复核层，而生产路径始终保留
    最终关节向量的权威误差检查。
    """

    error_data = mujoco.MjData(model)
    push_site_id = model.site(_push_position_site_name(model, contact_mode)).id
    gripperframe_site_id = model.site("gripperframe").id
    errors: list[float] = []
    for index, (q, target) in enumerate(zip(waypoints, targets)):
        site_id = (
            push_site_id
            if index > 0 or str(high_approach_mode).strip().lower() == "push_aligned"
            else gripperframe_site_id
        )
        error_data.qpos[:6] = np.asarray(q, dtype=float)
        error_data.ctrl[:6] = np.asarray(q, dtype=float)
        mujoco.mj_forward(model, error_data)
        errors.append(
            float(
                np.linalg.norm(
                    np.asarray(target, dtype=float)
                    - np.asarray(error_data.site_xpos[site_id], dtype=float)
                )
            )
        )
    return tuple(errors)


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
    high_approach_mode: str = "position_only",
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
        ``high_approach_mode='push_aligned'`` aligns the selected pusher at the
        raised stand-off; ``position_only`` preserves the legacy free-orientation
        high pose followed by the low collinear pre-contact point.
        ``contact_overhead`` first reaches the contact point's raised stand-off
        with free orientation, holds that safe pose for the pre-contact slot,
        then transitions toward the aligned contact posture. The existing swept
        geometry guard validates the complete descent. The returned waypoint
        count and ordering remain unchanged.

        ``contact_overhead`` 先以自由姿态到达接触点正上方，在预接触路点
        保持该安全姿态，再逐渐过渡到对齐的接触姿态。完整下降仍由扫掠几何
        守卫验证，返回路点数量和顺序保持不变。

        返回 ``[above_pre, pre, contact, ...push]`` 及各点误差。未设置
        ``push_waypoint_step`` 时仍保持旧四路点契约；正数步长只细分
        接触点到终点的直线路径，不改变高位接近流程。

    English contract / 英文契约:
        Purpose: ``solve_push_waypoints`` implements the solve push waypoints step.
        Inputs: ``mujoco``, ``model``, ``above_pre``, ``pre``, ``contact``, ``end``, ``height``, ``direction``, ``theta``, ``seed_q``, ``iters``, ``grip_target``, ``jaw_side_sign``, ``push_waypoint_step``, ``contact_mode``, ``high_approach_mode``.
        Output: Returns joint waypoints and one position-error value per waypoint.
        Flow: directly calls ``ik_position_pose``, ``np.asarray``, ``np.array``, ``ik_push_pose``, ``_push_position_target``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``solve_push_waypoints`` 实现求解推动`waypoints`步骤。
        输入：``mujoco``、``model``、``above_pre``、``pre``、``contact``、``end``、``height``、``direction``、``theta``、``seed_q``、``iters``、``grip_target``、``jaw_side_sign``、``push_waypoint_step``、``contact_mode``、``high_approach_mode``。
        输出：返回关节路点，以及与每个路点一一对应的位置误差。
        流程：直接调用 ``ik_position_pose``、``np.asarray``、``np.array``、``ik_push_pose``、``_push_position_target``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    normalized_high_mode = str(high_approach_mode).strip().lower()
    if normalized_high_mode == "push_aligned":
        above_target = _push_position_target(
            model,
            np.asarray(above_pre, dtype=float)[:2],
            float(np.asarray(above_pre, dtype=float)[2]),
            direction,
            theta,
            contact_mode,
        )
        q_above, err_above = ik_push_pose(
            mujoco,
            model,
            above_target,
            direction,
            theta,
            seed_q,
            iters=iters,
            grip_target=grip_target,
            jaw_side_sign=jaw_side_sign,
            contact_mode=contact_mode,
        )
    else:
        q_above, err_above = ik_position_pose(
            mujoco,
            model,
            np.asarray(above_pre, dtype=float),
            seed_q,
            iters=iters,
            grip_target=grip_target,
        )
    if normalized_high_mode == "contact_overhead":
        # Stage the final push frame while the selected contact site is still
        # raised above the blocker. The five-DOF arm may not hit this high pose
        # exactly, so its position error is handled by a separate non-contact
        # gate; the full q_above -> q_pre -> q_contact sweep remains mandatory.
        # 先在障碍上方形成最终推面朝向。五自由度机械臂不一定能精确命中该
        # 高位姿态，因此它使用独立的“非接触转向”误差门；但从准确上方点经
        # 转向点下降到接触点的整段关节扫掠检查仍不可跳过。
        pre_target = _push_position_target(
            model,
            np.asarray(above_pre, dtype=float)[:2],
            float(np.asarray(above_pre, dtype=float)[2]),
            direction,
            theta,
            contact_mode,
        )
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
    else:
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
    contact_target = _push_position_target(
        model,
        contact,
        height,
        direction,
        theta,
        contact_mode,
    )
    q_contact, err_contact = ik_push_pose(
        mujoco,
        model,
        contact_target,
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
    push_targets: list[np.ndarray] = []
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
        push_targets.append(np.asarray(target, dtype=float))
        waypoint_seed = q_push

    # Recompute every positional error from the exact joint vectors returned
    # to the caller. This is the authoritative contract: cached/intermediate IK
    # residuals must never allow a waypoint whose selected physical site is far
    # from its target. The high free-orientation waypoint remains defined on
    # gripperframe; all aligned waypoints use the selected pushing site.
    # 使用最终返回的关节向量重新计算所有位置误差。缓存或中间 IK 残差不能让
    # 实际推面远离目标的路点通过。自由姿态高位点仍以 gripperframe 为准，
    # 其余对齐路点都以所选物理推面 site 为准。
    authoritative_errors = _authoritative_push_waypoint_errors(
        mujoco,
        model,
        [q_above, q_pre, q_contact, *push_waypoints],
        [
            np.asarray(above_pre, dtype=float),
            np.asarray(pre_target, dtype=float),
            np.asarray(contact_target, dtype=float),
            *push_targets,
        ],
        contact_mode=contact_mode,
        high_approach_mode=normalized_high_mode,
    )
    return (
        [q_above, q_pre, q_contact, *push_waypoints],
        authoritative_errors,
    )


def push_waypoint_errors_acceptable(
    errors: tuple[float, ...] | list[float],
    high_approach_mode: str,
    *,
    extra_errors: tuple[float, ...] | list[float] = (),
    endpoint_unload_errors: tuple[float, ...] | list[float] = (),
) -> tuple[bool, float, float]:
    """Apply stage-aware IK accuracy gates to one push waypoint chain.

    Inputs / 输入:
        ``errors`` follows ``[above, pre_or_stage, contact, ...shove]``.
        ``extra_errors`` contains optional strict transit errors;
        ``endpoint_unload_errors`` contains guarded release-path errors.
        ``errors`` 顺序为 ``[上方点, 预接触或转向点, 接触点, ...推动点]``；
        ``extra_errors`` 可包含严格的额外过渡误差；
        ``endpoint_unload_errors`` 包含受守卫卸力路径误差。

    Outputs / 输出:
        ``(accepted, decision_error, staging_error)``. ``contact_overhead``
        bounds its raised orientation stage. ``constrained_region`` replaces
        both generated approach waypoints with a collision-planned route, so
        only contact and shove errors participate in its IK decision.
        返回 ``(是否通过, 严格路点最大误差, 非接触区域误差)``。
        ``contact_overhead`` 只放宽高位转向点；``constrained_region``
        会用整路线规划结果替换两个生成的接近路点，因此其 IK 决策
        只检查接触与推动路点，二者始终使用严格门限。

    Side effects / 副作用:
        None. Geometry and collision acceptance are deliberately not decided
        here; callers must still run the complete swept-path guard.
        无。本函数不判断碰撞，调用方仍必须执行完整扫掠路径守卫。
    """

    values = tuple(float(value) for value in errors)
    extras = tuple(float(value) for value in extra_errors)
    unload_errors = tuple(float(value) for value in endpoint_unload_errors)
    if not values or not all(
        np.isfinite(value) for value in (*values, *extras, *unload_errors)
    ):
        return False, float("inf"), float("inf")
    normalized_mode = str(high_approach_mode).strip().lower()
    staging_error = (
        values[1]
        if normalized_mode == "contact_overhead" and len(values) >= 2
        else 0.0
    )
    strict_values = (
        (*values[2:], *extras)
        if normalized_mode == "constrained_region" and len(values) >= 3
        else (
            (values[0], *values[2:], *extras)
            if normalized_mode == "contact_overhead" and len(values) >= 3
            else (*values, *extras)
        )
    )
    decision_error = max(strict_values, default=0.0)
    strict_limit = float(getattr(cfg, "CLUTTER_PUSH_IK_MAX_ERR", 0.008))
    unload_limit = float(
        getattr(cfg, "CLUTTER_PUSH_ENDPOINT_UNLOAD_IK_MAX_ERR", strict_limit)
    )
    staging_limit = float(
        getattr(cfg, "CLUTTER_PUSH_OVERHEAD_STAGE_MAX_ERR", strict_limit)
    )
    accepted = bool(
        decision_error <= strict_limit + 1e-12
        and staging_error <= staging_limit + 1e-12
        and max(unload_errors, default=0.0) <= unload_limit + 1e-12
    )
    reported_decision_error = max(
        (decision_error, *unload_errors),
        default=decision_error,
    )
    return accepted, float(reported_decision_error), float(staging_error)


def summarize_push_planning_failure(
    diagnostics: dict[str, object],
) -> dict[str, object]:
    """Turn nested push-planner evidence into one directly readable failure.

    Inputs / 输入:
        ``diagnostics`` is the unchanged audit dictionary returned by
        :func:`plan_local_clear_push` or :func:`plan_target_reveal_push`.
        Alternate-contact attempts may place the authoritative first-attempt
        evidence under ``primary_rejection_details``.

        ``diagnostics`` 是局部清障或目标揭露推动规划器返回的原始审计字典；
        若执行过替代接触尝试，主接触模式的权威证据可能位于
        ``primary_rejection_details`` 下。

    Outputs / 输出:
        A compact JSON-safe record with one entry per direction: tested IK
        count, IK-only failures, post-IK geometry failures, best Cartesian
        residual, worst waypoint, and the configured strict limit. The helper
        only summarizes existing evidence and never changes planning.

        返回可直接写入 JSON 的逐方向摘要，包括 IK 测试数、纯 IK 失败数、
        IK 通过后的几何失败、最佳笛卡尔残差、最差路点及严格门限。本函数只
        汇总已有证据，不参与候选排序或安全判定。
    """

    primary = diagnostics.get("primary_rejection_details")
    evidence = primary if isinstance(primary, dict) else diagnostics
    rejection_counts = evidence.get("rejection_counts", {})
    if not isinstance(rejection_counts, dict):
        rejection_counts = {}
    best_by_edge = evidence.get("best_ik_by_edge", {})
    if not isinstance(best_by_edge, dict):
        best_by_edge = {}
    blocked_edges = evidence.get("blocked_edges", {})
    if not isinstance(blocked_edges, dict):
        blocked_edges = {}
    attempts_by_edge = evidence.get("ik_attempts_by_direction", {})
    if not isinstance(attempts_by_edge, dict):
        attempts_by_edge = {}

    strict_limit = float(getattr(cfg, "CLUTTER_PUSH_IK_MAX_ERR", 0.010))
    edge_names = sorted(
        set(rejection_counts)
        | set(best_by_edge)
        | set(blocked_edges)
        | set(attempts_by_edge)
    )
    edges: list[dict[str, object]] = []
    summary_parts: list[str] = []
    for edge in edge_names:
        raw_counts = rejection_counts.get(edge, {})
        counts = (
            {str(reason): int(count) for reason, count in raw_counts.items()}
            if isinstance(raw_counts, dict)
            else {}
        )
        # Budget exhaustion describes combinations intentionally skipped before
        # IK. It must not inflate the reported number of solved candidates.
        # 预算耗尽表示候选在 IK 前被有意跳过，不能冒充已执行的 IK 次数。
        outcome_counts = {
            reason: count
            for reason, count in counts.items()
            if reason != "direction_candidate_budget_exhausted"
        }
        tested = int(
            attempts_by_edge.get(edge, sum(outcome_counts.values())) or 0
        )
        ik_rejected = int(
            sum(
                count
                for reason, count in outcome_counts.items()
                if reason.split(":", 1)[0] == "ik_unreachable"
            )
        )
        post_ik_counts = {
            reason: count
            for reason, count in outcome_counts.items()
            if reason.split(":", 1)[0] != "ik_unreachable"
        }
        post_ik_rejected = int(sum(post_ik_counts.values()))

        best_raw = best_by_edge.get(edge, {})
        best = best_raw if isinstance(best_raw, dict) else {}
        waypoint_errors = [
            float(value) for value in best.get("waypoint_errors", [])
        ]
        worst_index = (
            int(np.argmax(np.asarray(waypoint_errors, dtype=float)))
            if waypoint_errors
            else None
        )
        if worst_index is None:
            worst_stage = None
            worst_error = None
        else:
            stage_names = ("above", "pre_or_stage", "contact")
            worst_stage = (
                stage_names[worst_index]
                if worst_index < len(stage_names)
                else f"push_{worst_index - 2}"
            )
            worst_error = float(waypoint_errors[worst_index])
        decision_error = (
            None
            if best.get("max_error") is None
            else float(best["max_error"])
        )
        decision_passed = (
            None
            if decision_error is None
            else bool(decision_error <= strict_limit + 1e-12)
        )
        if post_ik_rejected:
            terminal_reason = "ik_passed_but_geometry_rejected"
        elif ik_rejected and ik_rejected == tested:
            terminal_reason = "all_candidates_failed_ik_accuracy"
        else:
            terminal_reason = str(blocked_edges.get(edge, "candidate_rejected"))

        edge_record = {
            "edge": str(edge),
            "terminal_reason": terminal_reason,
            "blocked_edge_reason": blocked_edges.get(edge),
            "tested_configurations": tested,
            "ik_rejected": ik_rejected,
            "post_ik_rejected": post_ik_rejected,
            "post_ik_rejection_counts": post_ik_counts,
            "best_decision_error": decision_error,
            "best_decision_error_mm": (
                None if decision_error is None else decision_error * 1000.0
            ),
            "strict_ik_limit": strict_limit,
            "strict_ik_limit_mm": strict_limit * 1000.0,
            "best_ik_position_gate_passed": decision_passed,
            "worst_raw_waypoint": worst_stage,
            "worst_raw_waypoint_error": worst_error,
            "worst_raw_waypoint_error_mm": (
                None if worst_error is None else worst_error * 1000.0
            ),
            "waypoint_errors": waypoint_errors,
            "high_approach_mode": best.get("high_approach_mode"),
            "constrained_goal_guard_reason": best.get(
                "constrained_goal_guard_reason"
            ),
        }
        edges.append(edge_record)

        decision_text = (
            "best_ik=-"
            if decision_error is None
            else (
                f"best_ik={decision_error * 1000.0:.2f}mm"
                f"/{strict_limit * 1000.0:.2f}mm"
            )
        )
        geometry_text = (
            "-"
            if not post_ik_counts
            else ",".join(
                f"{reason}={count}"
                for reason, count in sorted(post_ik_counts.items())
            )
        )
        summary_parts.append(
            f"{edge}:tested={tested},ik_rejected={ik_rejected},"
            f"post_ik_rejected={post_ik_rejected},{decision_text},"
            f"post_ik_reasons={geometry_text}"
        )

    fallback_reason = diagnostics.get("fallback_reason")
    summary = "; ".join(summary_parts) or str(
        evidence.get("reason", diagnostics.get("reason", "no_detailed_evidence"))
    )
    if fallback_reason:
        summary += f"; fallback={fallback_reason}"
    return {
        "reason": evidence.get("reason", diagnostics.get("reason")),
        "contact_mode": diagnostics.get(
            "primary_contact_mode", evidence.get("contact_mode")
        ),
        "tested_ik_configurations": int(
            evidence.get("tested_ik_configurations", 0) or 0
        ),
        "strict_ik_limit": strict_limit,
        "strict_ik_limit_mm": strict_limit * 1000.0,
        "edges": edges,
        "fallback_contact_mode": diagnostics.get("fallback_contact_mode"),
        "fallback_reason": fallback_reason,
        "fallback_outcome": diagnostics.get("fallback_outcome"),
        "summary": summary,
    }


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
    *,
    contact_mode: str | None = None,
    target_occupancy: ObservedOccupancy | None = None,
    diagnostics: dict[str, object] | None = None,
) -> str | None:
    """Audit endpoint unload and strict HOME retreat against target/platform.

    English contract / 英文契约:
        Inputs: final push pose, unload waypoints, observed target cloud,
        robot/platform geometry, and an optional diagnostics mapping.
        Output: ``None`` when the entire path is safe, otherwise a stable reason
        string identifying the rejected phase.
        Side effects: checks run in scratch MuJoCo data; on rejection only,
        the optional diagnostics mapping receives measurement evidence.

    中文契约：
        输入：推动终点姿态、卸力路点、观测目标点云、机器人/平台几何，
        以及可选诊断字典。
        输出：全路径安全时返回 ``None``，否则返回标明失败阶段的稳定原因。
        副作用：检查只在临时 MuJoCo 数据中执行；仅在拒绝时向
        可选诊断字典写入测量证据。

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
        for sample_index, fraction in enumerate(np.linspace(0.0, 1.0, samples)):
            q = start_q + (goal_q - start_q) * float(fraction)
            platform_reason = _robot_platform_contact_reason(
                mujoco,
                model,
                q,
                probe=probe,
                ignored_robot_geom_names=(),
                pad_graze_tolerance=float(
                    getattr(
                        cfg,
                        "CLUTTER_PUSH_PAD_PLATFORM_GRAZE_TOLERANCE",
                        0.0,
                    )
                ),
                robot_graze_tolerance=float(
                    getattr(
                        cfg,
                        "CLUTTER_PUSH_ROBOT_PLATFORM_GRAZE_TOLERANCE",
                        0.0,
                    )
                ),
            )
            if platform_reason is not None:
                return f"endpoint_unload:{platform_reason}:{phase}"
            target_diagnostics: dict[str, object] = {}
            target_reason = _target_push_contact_reason(
                mujoco,
                model,
                q,
                target_points,
                probe=probe,
                ignored_robot_geom_names=(),
                target_occupancy=target_occupancy,
                diagnostics=target_diagnostics,
            )
            if target_reason is not None:
                _record_target_path_rejection(
                    diagnostics,
                    target_diagnostics,
                    phase=f"endpoint_unload_{phase}",
                    path_fraction=float(fraction),
                    sample_index=sample_index,
                    sample_count=samples,
                )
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


def _normal_aligned_roll_seed_candidates(
    model,
    preferred: np.ndarray,
    *,
    enabled: bool,
    offsets_degrees: tuple[float, ...],
    base_count: int,
) -> list[np.ndarray]:
    """Return deterministic starts for one normal-aligned 5-D contact task.

    Inputs / 输入:
        Robot joint limits, a preferred state, an enable flag, wrist-roll
        offsets in degrees, and the number of deterministic base IK states.
    Output / 输出:
        Unique joint-limited seeds. Only the wrist-roll coordinate differs
        within each base-state family. No scene or object truth is used.
    Failure behavior / 失败行为:
        Disabled or empty configurations return the clipped preferred state.

    输入为机器人关节限位、首选姿态、开关、腕滚转角偏移和
    基础 IK 初值数量。输出为经限位裁剪且去重的初值；同一基础
    姿态内只改变腕滚转，不读取场景或物体真值。关闭或配置为空时
    返回经限位裁剪的首选姿态。
    """

    lower = np.asarray(model.jnt_range[:6, 0], dtype=np.float64)
    upper = np.asarray(model.jnt_range[:6, 1], dtype=np.float64)
    preferred = np.clip(
        np.asarray(preferred, dtype=np.float64)[:6],
        lower,
        upper,
    )
    if not bool(enabled):
        return [preferred]
    offsets = tuple(float(value) for value in offsets_degrees) or (0.0,)
    base_count = max(int(base_count), 1)
    base_seeds = push_ik_seed_candidates(model, preferred)[:base_count]
    seeds: list[np.ndarray] = []
    for base in base_seeds:
        for offset_degrees in offsets:
            candidate = base.copy()
            candidate[4] = np.clip(
                base[4] + np.deg2rad(offset_degrees),
                lower[4],
                upper[4],
            )
            if any(
                np.linalg.norm(candidate[:5] - existing[:5]) < 1e-6
                for existing in seeds
            ):
                continue
            seeds.append(candidate)
    return seeds or [preferred]


def fixed_root_roll_seed_candidates(
    model,
    preferred: np.ndarray,
) -> list[np.ndarray]:
    """Return deterministic free-roll starts for fixed-root 5-D contact.

    输入机器人模型与首选姿态；输出使用爪根配置的确定性自由
    滚转初值。该包装只读配置，无外部副作用。
    """

    return _normal_aligned_roll_seed_candidates(
        model,
        preferred,
        enabled=bool(
            getattr(cfg, "CLUTTER_PUSH_ROOT_ROLL_SEARCH_ENABLED", False)
        ),
        offsets_degrees=tuple(
            float(value)
            for value in getattr(
                cfg,
                "CLUTTER_PUSH_ROOT_ROLL_SEED_DEGREES",
                (0.0,),
            )
        ),
        base_count=int(getattr(cfg, "CLUTTER_PUSH_ROOT_BASE_SEEDS", 2)),
    )


def fixed_pad_roll_seed_candidates(
    model,
    preferred: np.ndarray,
) -> list[np.ndarray]:
    """Return deterministic free-roll starts for fixed-pad 5-D contact.

    Inputs are the robot model and preferred state. Output contains only
    robot-state seeds and never scene truth. The dedicated switch and seed list
    make this behavior independently reversible from fixed-root pushing.

    输入机器人模型与首选姿态；输出仅包含机器人状态初值，不使用
    场景真值。独立开关和角度表使夹垫搜索可以单独回退，不影响爪根。
    """

    return _normal_aligned_roll_seed_candidates(
        model,
        preferred,
        enabled=bool(
            getattr(cfg, "CLUTTER_PUSH_FIXED_PAD_ROLL_SEARCH_ENABLED", False)
        ),
        offsets_degrees=tuple(
            float(value)
            for value in getattr(
                cfg,
                "CLUTTER_PUSH_FIXED_PAD_ROLL_SEED_DEGREES",
                (0.0,),
            )
        ),
        base_count=int(getattr(cfg, "CLUTTER_PUSH_FIXED_PAD_BASE_SEEDS", 1)),
    )


def observed_push_posture_clearance(
    mujoco,
    model,
    qposes: tuple[np.ndarray, ...],
    target_points: np.ndarray | None,
    clutter: list[ClutterAABB],
    direct_blocker_name: str,
    contact_mode: str,
) -> float:
    """Score a geometry-valid push posture by observed obstacle clearance.

    Inputs / 输入:
        Robot model, pre/contact joint poses, RGB-D target points, observed
        clutter occupancies, the intended blocker, and selected contact mode.
    Output / 输出:
        A deterministic clearance score in metres; larger is better. The score
        is the minimum point-to-robot bounding-sphere separation after omitting
        only the declared pusher/direct-blocker contact pair.
    Safety semantics / 安全语义:
        This function ranks candidates only. It cannot approve a route and is
        called only after the existing exact whole-arm swept collision guard.
        Target, the other finger, both roots, links, platform checks, and every
        unrelated blocker remain unchanged in that guard.

    该函数输入预接触/接触关节姿态、RGB-D 目标点、障碍占用和预期
    接触障碍名；输出米为单位的确定性净空分数，越大越好。它只在
    既有整机扫掠碰撞检查通过后排序，不能单独放行路线；仅排除
    “声明的夹垫-直接障碍”接触对，其余两爪、爪根、连杆、目标、平台
    和其他障碍的硬安全检查一律不变。
    """

    sources: list[tuple[str, np.ndarray]] = []
    target = np.asarray(
        np.empty((0, 3), dtype=np.float64)
        if target_points is None
        else target_points,
        dtype=np.float64,
    ).reshape(-1, 3)
    if len(target):
        sources.append(("target", target))
    for item in clutter:
        occupancy = item.occupancy
        points = (
            np.asarray(occupancy.voxel_points, dtype=np.float64).reshape(-1, 3)
            if occupancy is not None and len(occupancy.voxel_points)
            else np.asarray(item.points, dtype=np.float64).reshape(-1, 3)
        )
        if len(points):
            sources.append((str(item.name), points))
    if not sources or not qposes:
        return 0.0

    # Deterministic bounded sampling keeps this secondary rank inexpensive.
    # It does not affect the exact guard, which already examined full occupancy.
    # 确定性有界采样只用于降低次级排序成本；上游精确守卫已检查完整占用。
    sampled_sources: list[tuple[str, np.ndarray]] = []
    for name, points in sources:
        if len(points) > 256:
            indices = np.linspace(0, len(points) - 1, 256, dtype=int)
            points = points[indices]
        sampled_sources.append((name, points))

    allowed_direct_names = set(
        direct_blocker_planning_contact_geom_names(str(contact_mode))
    )
    robot_geom_ids = observed_path_safety.robot_collision_geom_ids(model)
    probe = mujoco.MjData(model)
    best = float("inf")
    for qpose in qposes:
        probe.qpos[:6] = np.asarray(qpose, dtype=np.float64)[:6]
        probe.qvel[:] = 0.0
        mujoco.mj_forward(model, probe)
        for source_name, points in sampled_sources:
            for geom_id in robot_geom_ids:
                geom_name = model.geom(geom_id).name or f"geom{geom_id}"
                if (
                    source_name == str(direct_blocker_name)
                    and geom_name in allowed_direct_names
                ):
                    continue
                centre = np.asarray(probe.geom_xpos[geom_id], dtype=np.float64)
                separation = float(
                    np.min(np.linalg.norm(points - centre, axis=1))
                    - float(model.geom_rbound[geom_id])
                )
                best = min(best, separation)
    return float(best if np.isfinite(best) else 0.0)


def auxiliary_root_precontact_risk(
    mujoco,
    model,
    blocker: ClutterAABB,
    q_pre: np.ndarray,
    q_contact: np.ndarray,
    contact_mode: str,
    group_member_count: int,
    *,
    sample_count: int = 17,
) -> dict[str, object]:
    """Measure whether a jaw root reaches a blocker before the push pad.

    Inputs / 输入:
        The robot model, one RGB-D-derived blocker proxy, the precontact and
        intended-contact joint states, contact mode, and moved-blocker count.
    Output / 输出:
        Diagnostic-only contact fractions and a ``risk`` boolean. A fraction of
        zero is the start of precontact and one is the intended contact pose.
    Safety and information boundary / 安全与信息边界:
        The calculation samples the observation-derived solid blocker proxy and
        robot collision geoms. It does not read MuJoCo object pose truth and
        cannot approve a route or relax the execution guard.

    该函数沿预接触轨迹采样，分别记录爪根和夹垫首次进入名义接触的
    轨迹比例。它只为已通过完整安全规划的候选提供排序证据，不会
    代替碰撞检查，也不会放宽执行期 `3 mm / 3°` 中止条件。
    """

    root_names = auxiliary_root_planning_contact_geom_names(
        blocker,
        contact_mode,
        group_member_count,
    )
    if not root_names:
        return {
            "applicable": False,
            "risk": False,
            "root_first_contact_fraction": None,
            "pad_first_contact_fraction": None,
            "root_contact_lead_fraction": None,
        }

    pad_names = push_contact_geom_names(contact_mode)
    voxel_size = float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004))
    points = _solid_blocker_guard_points(blocker, voxel_size)
    if len(points) > 512:
        indices = np.linspace(0, len(points) - 1, 512, dtype=int)
        points = points[indices]
    if len(points) == 0:
        return {
            "applicable": True,
            "risk": False,
            "root_first_contact_fraction": None,
            "pad_first_contact_fraction": None,
            "root_contact_lead_fraction": None,
            "reason": "blocker_points_unavailable",
        }

    geom_groups: dict[str, tuple[int, ...]] = {}
    for label, names in (("root", root_names), ("pad", pad_names)):
        geom_ids: list[int] = []
        for name in names:
            try:
                geom_ids.append(int(model.geom(name).id))
            except KeyError:
                continue
        geom_groups[label] = tuple(geom_ids)

    samples = max(int(sample_count), 2)
    fractions = np.linspace(0.0, 1.0, samples)
    start = np.asarray(q_pre, dtype=np.float64)[:6]
    finish = np.asarray(q_contact, dtype=np.float64)[:6]
    probe = mujoco.MjData(model)
    first_contact: dict[str, float | None] = {"root": None, "pad": None}
    minimum_clearance: dict[str, float | None] = {"root": None, "pad": None}
    terminal_clearance: dict[str, float | None] = {"root": None, "pad": None}
    for fraction in fractions:
        probe.qpos[:6] = start + float(fraction) * (finish - start)
        probe.qvel[:] = 0.0
        mujoco.mj_forward(model, probe)
        for label, geom_ids in geom_groups.items():
            clearances = [
                observed_path_safety._minimum_point_geom_signed_clearance(
                    mujoco,
                    int(model.geom_type[geom_id]),
                    model.geom_size[geom_id],
                    probe.geom_xpos[geom_id],
                    probe.geom_xmat[geom_id].reshape(3, 3),
                    float(model.geom_rbound[geom_id]),
                    points,
                    model.geom_aabb[geom_id],
                )
                for geom_id in geom_ids
            ]
            finite = [
                float(value)
                for value in clearances
                if value is not None and np.isfinite(value)
            ]
            if not finite:
                continue
            clearance = min(finite)
            old_minimum = minimum_clearance[label]
            minimum_clearance[label] = (
                clearance
                if old_minimum is None
                else min(float(old_minimum), clearance)
            )
            terminal_clearance[label] = clearance
            if first_contact[label] is None and clearance <= 0.0:
                first_contact[label] = float(fraction)

    root_fraction = first_contact["root"]
    pad_fraction = first_contact["pad"]
    root_lead = (
        float(pad_fraction) - float(root_fraction)
        if root_fraction is not None and pad_fraction is not None
        else None
    )
    # Require a full sample interval before changing the mode order. Nearly
    # simultaneous sampled contact remains under the runtime guard.
    # 至少早一个完整采样段才改变接触模式排序；近似同时接触仍由执行期守卫。
    step = 1.0 / float(samples - 1)
    risk = bool(
        root_fraction is not None
        and (
            pad_fraction is None
            or float(root_fraction) <= float(pad_fraction) - step + 1e-9
        )
    )
    return {
        "applicable": True,
        "risk": risk,
        "root_first_contact_fraction": root_fraction,
        "pad_first_contact_fraction": pad_fraction,
        "root_contact_lead_fraction": root_lead,
        "root_minimum_signed_clearance": minimum_clearance["root"],
        "pad_minimum_signed_clearance": minimum_clearance["pad"],
        "root_terminal_signed_clearance": terminal_clearance["root"],
        "pad_terminal_signed_clearance": terminal_clearance["pad"],
        "sample_count": samples,
        "source": "observed_solid_blocker_proxy",
    }


def _reveal_search_variants(
    model,
    seed_q: np.ndarray,
    seed_count: int | None = None,
) -> list[tuple[float, float, float, float, int, int]]:
    """Build a breadth-first parameter schedule for reveal-push IK.

    Each tuple contains ``lateral_fraction, height_fraction, approach_gap,
    approach_lift, tilt_degrees, seed_index``. One-factor alternatives are
    tested before combinations, so the fixed IK budget is shared across all
    useful dimensions instead of being consumed by one pose family.

    English contract / 英文契约:
        Purpose: ``_reveal_search_variants`` implements the reveal search variants step.
        Inputs: ``model``, ``seed_q``, optional explicit ``seed_count``.
        Output: Returns ``list[tuple[float, float, float, float, int, int]]``.
        Flow: builds a breadth-first product of contact geometry and the
        caller's available deterministic IK starts.
        Side effects: none.

    中文契约：
        用途：``_reveal_search_variants`` 实现`reveal``search``variants`步骤。
        输入：``model``、``seed_q``，以及可选的显式 ``seed_count``。
        输出：返回 ``list[tuple[float, float, float, float, int, int]]``。
        流程：按广度优先顺序组合接触几何与调用方提供的确定性 IK 初值数量。
        副作用：无。
    """

    lateral = tuple(float(value) for value in getattr(cfg, "BLOCKER_REVEAL_LATERAL_FRACTIONS", (0.0,)))
    heights = tuple(float(value) for value in getattr(cfg, "BLOCKER_REVEAL_CONTACT_HEIGHT_FRACTIONS", (0.5,)))
    gaps = _approach_gaps()
    lifts = tuple(float(value) for value in getattr(cfg, "CLUTTER_APPROACH_LIFT_OPTIONS", (cfg.CLUTTER_APPROACH_LIFT,)))
    tilts = tuple(int(value) for value in getattr(cfg, "BLOCKER_REVEAL_TILT_DEGREES", (0, 30, 60, 90)))
    available_seed_count = (
        len(push_ik_seed_candidates(model, seed_q))
        if seed_count is None
        else max(int(seed_count), 1)
    )
    indexed = []
    for li, lateral_fraction in enumerate(lateral):
        for hi, height_fraction in enumerate(heights):
            for gi, gap in enumerate(gaps):
                for ai, lift in enumerate(lifts):
                    for ti, tilt in enumerate(tilts):
                        for si in range(available_seed_count):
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


def _box_observed_penetration_depth(
    mujoco,
    model,
    probe,
    geom_id: int,
    points: np.ndarray,
) -> float | None:
    """Estimate how deeply observed points enter one box collision proxy.

    English contract:
        Inputs: an FK-updated MuJoCo data object, one robot geom id, and
        observation-derived world points.
        Output: maximum point-to-box penetration in metres, ``0`` when no point
        is inside, or ``None`` for non-box geoms.
        Side effects: none.

    中文契约：
        输入：已完成正运动学更新的 MuJoCo data、一个机器人几何 id
        和由观测得到的世界坐标点。
        输出：点云进入 box 代理的最大深度（米）；没有点在内部时
        返回 ``0``，非 box 几何返回 ``None``。
        副作用：无。该值只用于解释候选被拒原因，不改变门限。
    """

    if int(model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_BOX):
        return None
    samples = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not len(samples):
        return 0.0
    rotation = probe.geom_xmat[geom_id].reshape(3, 3)
    local = (samples - probe.geom_xpos[geom_id]) @ rotation
    clearance = np.asarray(model.geom_size[geom_id], dtype=np.float64) - np.abs(local)
    inside = np.all(clearance >= 0.0, axis=1)
    if not np.any(inside):
        return 0.0
    return float(np.max(np.min(clearance[inside], axis=1)))


def _forbidden_push_contact_reason(
    mujoco,
    model,
    q: np.ndarray,
    blocker: ClutterAABB,
    translation_xy: np.ndarray,
    probe=None,
    fixed_root_graze_tolerance: float = 0.0,
    moving_root_graze_tolerance: float = 0.0,
    root_clearance_margin: float = 0.0,
    contact_mode: str | None = None,
    allowed_contact_geom_names: tuple[str, ...] = (),
    whole_robot: bool = False,
    solid_completion: bool = False,
    observation_penetration_tolerance: float = 0.0,
    controlled_body_penetrations: dict[str, float] | None = None,
    runtime_guarded_bodies: tuple[str, ...] = (),
    diagnostics: dict[str, object] | None = None,
) -> str | None:
    """Check robot clearance against observation-derived blocker occupancy.

    Inputs are a robot joint pose, the segmented blocker occupancy, and the
    blocker translation expected at that point in the shove.  Only robot FK and
    RGB-D voxels are used; simulator object pose and collision truth are not.

    English contract / 英文契约:
        Purpose: ``_forbidden_push_contact_reason`` implements the forbidden push contact reason step.
        Inputs: robot FK, observed blocker points, contact allow-list, optional
        solid completion, and bounded observation/body penetration tolerances.
        Output: Returns ``str | None`` and optionally fills rejection details.
        Flow: directly calls ``getattr``, ``len``, ``np.asarray(occupancy.voxel_points, dtype=np.float64).copy``, ``np.asarray``, ``np.asarray(blocker.points, dtype=np.float64).reshape(-1, 3).copy``, ``np.asarray(blocker.points, dtype=np.float64).reshape``; contains 7 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_forbidden_push_contact_reason`` 实现`forbidden`推动接触`reason`步骤。
        输入：机器人正运动学、观测障碍点、接触白名单、可选实体补全，
        以及有界的观测/机器人部件侵入容差。
        输出：返回 ``str | None``，并可选填入拒绝详情。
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
    if float(root_clearance_margin) > 0.0 or solid_completion:
        # A surface-only cloud can leave large empty gaps through the object
        # interior. Dual-tip root safety therefore checks a conservative solid
        # completion while the intended pads remain exempt.
        # 表面点云内部存在空洞；双爪尖根部安全检查改用保守实体补全，而预期
        # 接触的两个夹垫仍不属于禁止几何。
        points = _solid_blocker_guard_points(blocker, voxel_size)
    translation = np.asarray(translation_xy, dtype=np.float64)[:2]
    points[:, :2] += translation
    pad_guard_points = points
    selected_contact_mode = (
        push_contact_mode() if contact_mode is None else str(contact_mode)
    )
    if (
        bool(
            getattr(
                cfg,
                "CLUTTER_PUSH_STRICT_PAD_SOLID_COMPLETION",
                False,
            )
        )
        and selected_contact_mode == "fixed_root"
        and occupancy is not None
        and not bool(getattr(occupancy, "uncertain", True))
    ):
        # Complete only the volume queried by the passive pad proxies. Applying
        # this volume to every robot geom recreates the globally conservative
        # direct-blocker completion that was previously rejected.
        # 只为非受力夹垫查询补全障碍体积；若将它套用到整个机器人，
        # 就会重新引入之前已撤销的过度保守直接障碍补全。
        pad_guard_points = _solid_blocker_guard_points(blocker, voxel_size)
        pad_guard_points[:, :2] += translation
    probe = mujoco.MjData(model) if probe is None else probe
    probe.qpos[:6] = np.asarray(q, dtype=np.float64)[:6]
    probe.qvel[:] = 0.0
    mujoco.mj_forward(model, probe)
    margin = float(getattr(cfg, "CLUTTER_PUSH_GEOMETRY_MARGIN", 0.001))
    margin += 0.5 * voxel_size
    allowed_names = {str(name) for name in allowed_contact_geom_names}
    body_tolerances = {
        str(name): max(float(tolerance), 0.0)
        for name, tolerance in (controlled_body_penetrations or {}).items()
    }
    deferred_bodies = {str(name) for name in runtime_guarded_bodies}
    guarded_geom_ids = (
        observed_path_safety.robot_collision_geom_ids(model)
        if whole_robot
        else _push_forbidden_contact_geom_ids(model, contact_mode)
    )
    for geom_id in guarded_geom_ids:
        raw_geom_name = model.geom(geom_id).name
        body_id = int(model.geom_bodyid[geom_id])
        body_name = model.body(body_id).name or f"body{body_id}"
        if raw_geom_name:
            geom_name = raw_geom_name
        else:
            geom_name = f"geom{geom_id}:{body_name}"
        if geom_name in allowed_names:
            continue
        strict_pad_clearance = _fixed_root_pad_needs_planning_clearance(
            geom_name,
            contact_mode,
        )
        geom_points = (
            pad_guard_points
            if strict_pad_clearance
            else points
        )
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
            geom_points,
            geom_margin,
            model.geom_aabb[geom_id],
        )
        if not touches_guard:
            continue
        if (
            body_name in deferred_bodies
            and not raw_geom_name
            and not strict_pad_clearance
        ):
            # The coarse observation/AABB test only classifies this as a
            # possible controlled contact for an unnamed mesh. Named proxies,
            # especially the passive moving root, remain planning-time hard
            # guards even when they share the same body.
            # 粗粒度观测/AABB 只会把无名 mesh 归为可能的受控接触；即使共享
            # 同一 body，具名代理（尤其活动爪根）仍是规划期硬守卫。
            continue
        # The broad test above includes occupancy expansion and catches possible
        # contact. For the directly manipulated blocker, reject only when the
        # observed surface remains inside a shrunken robot primitive after the
        # configured perception and controlled-contact bands are removed.
        # 上面的宽松包络用于发现“可能接触”。对于当前直接推动的障碍，只有
        # 观测表面在扣除感知误差带和受控接触带后仍深入机器人几何，才算硬拒绝。
        observation_surface_tolerance = max(
            float(observation_penetration_tolerance),
            0.5 * float(voxel_size),
        ) if float(observation_penetration_tolerance) > 0.0 else 0.0
        penetration_tolerance = _push_geom_observation_tolerance(
            geom_name,
            contact_mode,
            observation_surface_tolerance,
        )
        if geom_name == "fixed_root_col":
            penetration_tolerance += max(float(fixed_root_graze_tolerance), 0.0)
        if geom_name == "moving_root_col":
            penetration_tolerance += max(float(moving_root_graze_tolerance), 0.0)
        penetration_tolerance += body_tolerances.get(body_name, 0.0)
        if penetration_tolerance > 0.0:
            deep_overlap = observed_path_safety._points_touch_geom(
                mujoco,
                int(model.geom_type[geom_id]),
                model.geom_size[geom_id],
                probe.geom_xpos[geom_id],
                probe.geom_xmat[geom_id].reshape(3, 3),
                float(model.geom_rbound[geom_id]),
                geom_points,
                -penetration_tolerance,
                model.geom_aabb[geom_id],
            )
            if not deep_overlap:
                continue
        if diagnostics is not None:
            diagnostics.update(
                {
                    "robot_geom": str(geom_name),
                    "robot_body": str(body_name),
                    "allowed_penetration_m": float(penetration_tolerance),
                    "observed_penetration_m": _box_observed_penetration_depth(
                        mujoco,
                        model,
                        probe,
                        int(geom_id),
                        geom_points,
                    ),
                }
            )
        return f"push_geometry:{geom_name}"
    return None


def _push_geom_observation_tolerance(
    geom_name: str,
    contact_mode: str | None,
    configured_tolerance: float,
) -> float:
    """Return the RGB-D surface-error band for one robot geometry.

    English contract:
        Inputs: robot geom name, selected push contact mode, and the configured
        direct-blocker observation tolerance in metres.
        Output: a non-negative per-geom tolerance in metres.
        Side effects: none.

    A fixed-root push is supposed to load the blocker with ``fixed_root_col``.
    The fixed pusher and passive moving root may both use the RGB-D surface
    uncertainty band. The moving root's separate controlled-contact allowance
    is added by the caller, so observation error and physical penetration are
    not confused. Pads, wrist, and remaining arm geometry stay strict. The
    post-contact allow-list is handled separately.

    中文契约：
        输入：机器人几何名、当前推动接触模式和直接障碍观测容差。
        输出：该几何允许的非负容差，单位为米。
        副作用：无。

    固定爪根推动的计划受力面是 ``fixed_root_col``。固定受力面和被动的
    ``moving_root_col`` 都可使用 RGB-D 表面误差带；活动爪根另外允许的
    受控浅接触由调用者独立叠加，因此不会把观测误差误写成真实穿透。
    夹垫、手腕和其余机械臂几何仍保持严格，接触后白名单也独立处理。
    """

    tolerance = max(float(configured_tolerance), 0.0)
    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    if mode == "fixed_root":
        return (
            tolerance
            if str(geom_name) in {"fixed_root_col", "moving_root_col"}
            else 0.0
        )
    return tolerance


def _fixed_root_pad_needs_planning_clearance(
    geom_name: str,
    contact_mode: str | None,
) -> bool:
    """Return whether a pad proxy must bypass body-level runtime deferral.

    English contract:
        Inputs: robot geom name and selected contact mode.
        Output: ``True`` only for fixed-root pad proxies while strict approach
        clearance is enabled.
        Side effects: none.

    中文契约：
        输入：机器人碰撞几何名称和当前推动接触模式。
        输出：仅当固定爪根推动的夹垫启用严格接近净空时返回 ``True``。
        副作用：无。

    Runtime deferral is expressed by robot body because unnamed meshes have no
    stable geom label. ``fixed_pad_col`` shares the ``gripper`` body with those
    meshes, so this helper prevents the named pad from being accidentally
    deferred together with the whole body.

    执行期延迟守卫按 body 表达，因为无名网格没有稳定名称；但
    ``fixed_pad_col`` 与这些网格共用 ``gripper`` body。本函数把有明确名称的
    夹垫从整 body 延迟中单独取出，避免它再次绕过规划期净空检查。
    """

    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    return bool(
        mode == "fixed_root"
        and str(geom_name) in {"fixed_pad_col", "moving_pad_col"}
        and getattr(
            cfg,
            "CLUTTER_PUSH_STRICT_PAD_APPROACH_CLEARANCE",
            False,
        )
    )


def _observed_clutter_for_path(
    blocker: ClutterAABB,
    clutter: list[ClutterAABB] | None,
) -> list[ClutterAABB]:
    """Return unique observed blockers that the full robot must avoid.

    English contract / 英文契约:
        Purpose: build one deterministic, deduplicated obstacle list for the
        full-robot path guard.
        Inputs: selected blocker and optional current clutter list.
        Output: unique blockers keyed by observation identity.
        Side effects: none.

    中文契约：
        用途：为整机路径守卫构建确定、去重的障碍列表。
        输入：当前障碍与可选最新障碍列表。
        输出：按观测身份去重的障碍列表。
        副作用：无。

    Inputs / 输入:
        The directly manipulated blocker and the latest RGB-D clutter list.
        直接操作的障碍与最新 RGB-D 障碍列表。

    Output / 输出:
        A stable, name-deduplicated list containing the selected blocker even
        when the caller omitted it from ``clutter``.
        按名称去重的稳定列表；即使调用者漏传，也一定包含当前障碍。
    """

    unique: dict[str, ClutterAABB] = {str(blocker.name): blocker}
    for item in clutter or []:
        unique.setdefault(str(item.name), item)
    return list(unique.values())


def _robot_platform_contact_reason(
    mujoco,
    model,
    q: np.ndarray,
    probe=None,
    ignored_robot_geom_names: tuple[str, ...] = (),
    clearance_margin: float = 0.0,
    pad_graze_tolerance: float = 0.0,
    robot_graze_tolerance: float = 0.0,
    diagnostics: dict[str, object] | None = None,
) -> str | None:
    """Reject a push pose where any robot collision geom touches the platform.

    English contract / 英文契约:
        Inputs: MuJoCo kinematics, robot model, one candidate joint pose, and an
        optional scratch data object, names of nonphysical proxies omitted for
        this action, a planning-only vertical clearance margin, bounded
        pad/platform graze tolerances, and an optional rejection audit sink.
        Output: ``None`` when clear, otherwise the colliding robot-geometry name.
        Side effects: only the supplied scratch data is updated.

    中文契约：
        输入：MuJoCo 运动学、机器人模型、候选关节姿态、可选临时数据，
        本动作不存在的非物理代理名，仅用于规划的竖直净空余量，
        以及夹垫和爪根可接受的平台浅擦容差；可选诊断字典
        仅在拒绝时写入净空、侵入和超限量。
        输出：无碰撞时返回 ``None``，否则返回碰撞机器人几何名称。
        副作用：只更新传入的临时数据。

    Inputs / 输入:
        Robot model and one planned arm pose.  The platform is fixed workspace
        geometry; no movable-object pose is read.
        机器人模型与一个规划关节姿态。平台属于固定工作区几何，不读取任何
        可动物体位姿。

    Output / 输出:
        ``None`` when platform clearance exceeds ``clearance_margin``, otherwise
        the colliding robot geometry name.
        平台净空超过 ``clearance_margin`` 时返回 ``None``，否则返回发生碰撞
        的机器人几何名称。
    """

    try:
        platform_id = int(model.geom("platform").id)
    except KeyError:
        return None
    robot_ids = set(observed_path_safety.robot_collision_geom_ids(model))
    ignored_names = {str(name) for name in ignored_robot_geom_names}
    robot_ids = {
        geom_id
        for geom_id in robot_ids
        if model.geom(geom_id).name not in ignored_names
    }
    if not robot_ids:
        return None
    probe = mujoco.MjData(model) if probe is None else probe
    probe.qpos[:6] = np.asarray(q, dtype=np.float64)[:6]
    probe.qvel[:] = 0.0
    mujoco.mj_forward(model, probe)

    # The compact pad geoms are local contact proxies, not the full physical
    # fingertip envelope. Preserve the original calibrated fingertip footprint
    # for platform clearance so shrinking a proxy cannot legalize a real
    # finger-through-table pose. The vertical support radius of an oriented box
    # is sum(abs(world_z dot local_axis_i) * half_extent_i).
    # 紧凑 pad geom 只表示局部接触片，不是完整物理指尖。平台守卫继续使用
    # 原标定指尖包络，避免“缩小接触代理”意外放行真实手指穿桌。旋转盒在世界
    # Z 方向的支撑半径为各局部轴 Z 投影绝对值与半尺寸乘积之和。
    fingertip_half_extents = {
        "fixed_pad_col": np.array([0.00175, 0.0060, 0.00625]),
        "moving_pad_col": np.array([0.00175, 0.0070, 0.00625]),
    }
    required_clearance = max(float(clearance_margin), 0.0)
    allowed_pad_graze = max(float(pad_graze_tolerance), 0.0)

    def reject_platform_contact(
        geom_name: str,
        signed_clearance: float,
        graze_tolerance: float,
        source: str,
        *,
        lowest_point: float | None = None,
        contact_distance: float | None = None,
    ) -> str:
        """Record one rejected platform relation without changing its verdict.

        ``signed_clearance`` is positive above the platform and negative inside
        it. The audit reports both physical penetration and the amount by which
        the configured acceptance boundary was missed. / ``signed_clearance``
        在台面上方为正、进入台面为负；日志同时记录真实侵入量
        和超出当前放行边界的量。
        """

        tolerance = max(float(graze_tolerance), 0.0)
        signed = float(signed_clearance)
        penetration = max(0.0, -signed)
        accepted_boundary = -tolerance if tolerance > 0.0 else required_clearance
        audit: dict[str, object] = {
            "robot_geom": str(geom_name),
            "measurement_source": str(source),
            "minimum_signed_clearance": signed,
            "nominal_clearance": signed,
            "planning_clearance_margin": float(required_clearance),
            "graze_tolerance": tolerance,
            "accepted_signed_clearance": float(accepted_boundary),
            "estimated_penetration": penetration,
            "tolerance_excess": max(0.0, penetration - tolerance),
            "threshold_shortfall": max(0.0, accepted_boundary - signed),
            "platform_top": float(PLAT_TOP),
            "qpos": np.asarray(q, dtype=np.float64)[:6].tolist(),
        }
        if lowest_point is not None:
            audit["lowest_point"] = float(lowest_point)
        if contact_distance is not None:
            audit["contact_distance"] = float(contact_distance)
        if diagnostics is not None:
            diagnostics["platform_clearance"] = audit
        return f"platform_geometry:{geom_name}"

    for geom_name, half_extents in fingertip_half_extents.items():
        if geom_name in ignored_names:
            continue
        try:
            geom_id = int(model.geom(geom_name).id)
        except KeyError:
            continue
        rotation = probe.geom_xmat[geom_id].reshape(3, 3)
        vertical_radius = float(
            np.sum(np.abs(rotation[2, :]) * half_extents)
        )
        lowest_point = float(probe.geom_xpos[geom_id][2]) - vertical_radius
        # A pad may skim the platform inside its planning-clearance band, but
        # it may never enter deeper than the explicit bounded tolerance.
        # 夹垫可进入规划净空带并轻擦台面，但不得超过明确的侵入上限。
        minimum_height = float(PLAT_TOP) - allowed_pad_graze
        if lowest_point < minimum_height - 1e-12:
            return reject_platform_contact(
                geom_name,
                lowest_point - float(PLAT_TOP),
                allowed_pad_graze,
                "calibrated_fingertip_envelope",
                lowest_point=lowest_point,
            )
        if allowed_pad_graze <= 0.0 and lowest_point <= (
            float(PLAT_TOP) + required_clearance
        ):
            return reject_platform_contact(
                geom_name,
                lowest_point - float(PLAT_TOP),
                allowed_pad_graze,
                "calibrated_fingertip_envelope",
                lowest_point=lowest_point,
            )

    allowed_root_graze = max(float(robot_graze_tolerance), 0.0)
    for contact_index in range(probe.ncon):
        contact = probe.contact[contact_index]
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        if geom1 == platform_id and geom2 in robot_ids:
            contact_distance = float(contact.dist)
            if (
                model.geom(geom2).name in fingertip_half_extents
                and max(0.0, -contact_distance) <= allowed_pad_graze
            ):
                continue
            if (
                model.geom(geom2).name in {"fixed_root_col", "moving_root_col"}
                and max(0.0, -contact_distance) <= allowed_root_graze
            ):
                continue
            geom_name = str(model.geom(geom2).name)
            tolerance = (
                allowed_pad_graze
                if geom_name in fingertip_half_extents
                else allowed_root_graze
                if geom_name in {"fixed_root_col", "moving_root_col"}
                else 0.0
            )
            return reject_platform_contact(
                geom_name,
                contact_distance,
                tolerance,
                "mujoco_contact_distance",
                contact_distance=contact_distance,
            )
        if geom2 == platform_id and geom1 in robot_ids:
            contact_distance = float(contact.dist)
            if (
                model.geom(geom1).name in fingertip_half_extents
                and max(0.0, -contact_distance) <= allowed_pad_graze
            ):
                continue
            if (
                model.geom(geom1).name in {"fixed_root_col", "moving_root_col"}
                and max(0.0, -contact_distance) <= allowed_root_graze
            ):
                continue
            geom_name = str(model.geom(geom1).name)
            tolerance = (
                allowed_pad_graze
                if geom_name in fingertip_half_extents
                else allowed_root_graze
                if geom_name in {"fixed_root_col", "moving_root_col"}
                else 0.0
            )
            return reject_platform_contact(
                geom_name,
                contact_distance,
                tolerance,
                "mujoco_contact_distance",
                contact_distance=contact_distance,
            )
    return None


def _target_push_contact_reason(
    mujoco,
    model,
    q: np.ndarray,
    target_points: np.ndarray | None,
    probe=None,
    ignored_robot_geom_names: tuple[str, ...] = (),
    target_occupancy: ObservedOccupancy | None = None,
    diagnostics: dict[str, object] | None = None,
) -> str | None:
    """Reject any robot geometry entering the observation-derived target cloud.

    Pads may intentionally touch the blocker, but no part of the robot may use
    the target as a pushing support. / 夹垫可以有意接触当前障碍，但机器人
    任何几何都不得把目标当作推动支点。

    English contract / 英文契约:
        Purpose: ``_target_push_contact_reason`` implements the target push contact reason step.
        Inputs: ``mujoco``, ``model``, ``q``, observed target geometry,
        optional scratch ``probe``, and optional ``diagnostics`` output.
        Output: Returns ``str | None``.
        Flow: directly calls ``np.asarray(target_points, dtype=np.float64).reshape``, ``np.asarray``, ``len``, ``mujoco.MjData``, ``mujoco.mj_forward``, ``float``; contains 4 decision/iteration nodes.
        Side effects: updates scratch FK state and, on rejection only, writes
        measurement evidence to ``diagnostics`` when supplied.

    中文契约：
        用途：``_target_push_contact_reason`` 实现目标推动接触`reason`步骤。
        输入：``mujoco``、``model``、``q``、观测目标几何、可选临时
        ``probe`` 和可选诊断输出。
        输出：返回 ``str | None``。
        流程：直接调用 ``np.asarray(target_points, dtype=np.float64).reshape``、``np.asarray``、``len``、``mujoco.MjData``、``mujoco.mj_forward``、``float``；包含 4 个判断或循环节点。
        副作用：更新临时正运动学状态；仅在拒绝时向已提供的
        ``diagnostics`` 写入测量证据。
    """

    if target_points is None and target_occupancy is None:
        return None
    points = (
        np.empty((0, 3), dtype=np.float64)
        if target_points is None
        else np.asarray(target_points, dtype=np.float64).reshape(-1, 3)
    )
    probe = mujoco.MjData(model) if probe is None else probe
    probe.qpos[:6] = np.asarray(q, dtype=np.float64)[:6]
    probe.qvel[:] = 0.0
    mujoco.mj_forward(model, probe)
    margin = float(getattr(cfg, "CLUTTER_PUSH_TARGET_GEOMETRY_MARGIN", 0.002))
    ignored_names = {str(name) for name in ignored_robot_geom_names}
    if len(points) >= 3:
        for geom_id in observed_path_safety.robot_collision_geom_ids(model):
            if model.geom(geom_id).name in ignored_names:
                continue
            if observed_path_safety._points_touch_geom(
                mujoco,
                int(model.geom_type[geom_id]),
                model.geom_size[geom_id],
                probe.geom_xpos[geom_id],
                probe.geom_xmat[geom_id].reshape(3, 3),
                float(model.geom_rbound[geom_id]),
                points,
                margin,
                model.geom_aabb[geom_id],
            ):
                geom_name = model.geom(geom_id).name or f"geom{geom_id}"
                signed = observed_path_safety._minimum_point_geom_signed_clearance(
                    mujoco,
                    int(model.geom_type[geom_id]),
                    model.geom_size[geom_id],
                    probe.geom_xpos[geom_id],
                    probe.geom_xmat[geom_id].reshape(3, 3),
                    float(model.geom_rbound[geom_id]),
                    points,
                    model.geom_aabb[geom_id],
                )
                clearance = observed_path_safety._clearance_fields(signed, margin)
                if diagnostics is not None:
                    diagnostics["target_clearance"] = {
                        "measurement_source": "observed_target_points",
                        "robot_geom": str(geom_name),
                        "target_point_count": int(len(points)),
                        **clearance,
                        "threshold_shortfall": (
                            None
                            if signed is None
                            else max(0.0, margin - float(signed))
                        ),
                        "qpos": np.asarray(q, dtype=np.float64)[:6].tolist(),
                    }
                return f"target_geometry:{geom_name}"
    if target_occupancy is not None:
        occupancy_check = observed_path_safety.check_gripper_envelope_against_occupancy(
            model,
            probe,
            target_occupancy,
            margin=0.0,
            # ``CLUTTER_PUSH_TARGET_GEOMETRY_MARGIN`` is the end-to-end target
            # clearance contract.  Passing it as ``total_margin`` prevents the
            # generic occupancy helper from silently replacing the configured
            # 1 mm clearance with half of a 4 mm voxel (2 mm).
            # ``CLUTTER_PUSH_TARGET_GEOMETRY_MARGIN`` 是目标总净空契约。
            # 通过 ``total_margin`` 显式传入，可避免通用占用检查把已配置
            # 的 1 mm 总净空悄悄替换成半个 4 mm 体素（2 mm）。
            total_margin=margin,
            allowed_robot_geoms=ignored_names,
        )
        if not occupancy_check.safe:
            if diagnostics is not None:
                signed = occupancy_check.minimum_signed_clearance
                safety_margin = occupancy_check.safety_margin
                diagnostics["target_clearance"] = {
                    "measurement_source": "observed_target_occupancy",
                    "robot_geom": occupancy_check.robot_geom or "gripper",
                    "occupancy_name": str(target_occupancy.name),
                    "occupancy_voxel_size": float(target_occupancy.voxel_size),
                    "minimum_signed_clearance": signed,
                    "nominal_clearance": occupancy_check.nominal_clearance,
                    "safety_margin": safety_margin,
                    "estimated_penetration": occupancy_check.estimated_penetration,
                    "threshold_shortfall": (
                        None
                        if signed is None or safety_margin is None
                        else max(0.0, float(safety_margin) - float(signed))
                    ),
                    "qpos": np.asarray(q, dtype=np.float64)[:6].tolist(),
                }
            return f"target_occupancy:{occupancy_check.robot_geom or 'gripper'}"
    return None


def _record_target_path_rejection(
    diagnostics: dict[str, object] | None,
    target_diagnostics: dict[str, object],
    *,
    phase: str,
    path_fraction: float,
    sample_index: int,
    sample_count: int,
    **extra: object,
) -> None:
    """Attach path location to one target-clearance rejection audit.

    English: only copies measurements into the caller's diagnostics mapping;
    collision verdicts and planner state are unchanged.

    中文：只把目标净空测量与路径位置写入调用者诊断字典；
    碰撞结论和规划器状态均不改变。
    """

    if diagnostics is None:
        return
    diagnostics.update(target_diagnostics)
    diagnostics.update(
        {
            "phase": str(phase),
            "path_fraction": float(path_fraction),
            "path_sample_index": int(sample_index),
            "path_sample_count": int(sample_count),
            "path_sample": f"{int(sample_index) + 1}/{int(sample_count)}",
            **extra,
        }
    )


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
        feature is disabled or the observation is unavailable/uncertain.

    With startup coupling enabled, the finite value is the maximum pusher travel
    allowed before blocker motion must be confirmed. After that transition the
    blocker follows the pusher without accumulating lag. The legacy confidence-
    weighted lag model remains available behind the rollback switch.

    中文：启用启动同步开关时，有限值表示“必须确认障碍开始移动”
    之前允许的最大推动器行程。越过该状态切换后，障碍与推动器同步
    跟随，不再累积滞后。关闭开关可恢复旧的置信度加权滞后模型。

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
    if bool(getattr(cfg, "CLUTTER_PUSH_STARTUP_COUPLING_ENABLED", False)):
        startup_travel = max(
            0.0,
            float(getattr(cfg, "CLUTTER_PUSH_MAX_UNCONFIRMED_TRAVEL", 0.003)),
        )
        return min(planned, startup_travel), "startup_then_coupled"
    assessment = blocker_action_policy.assess_blocker_action(occupancy)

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
    mode = "bounded_observed" if assessment.push_stable else "bounded_observed_low_support"
    return min(planned, float(lag)), mode


def shove_lag_translations(
    translation: np.ndarray,
    fraction: float,
    lag_bound: float | None,
) -> tuple[np.ndarray, ...]:
    """Return blocker translations spanning the plausible friction-lag envelope.

    With startup coupling enabled, the finite bound is an unconfirmed-startup
    distance: before it, the blocker may lie anywhere from stationary to the
    pusher-following pose; after it, only the coupled pose is valid because the
    executor stops if motion was not confirmed. ``None`` preserves the legacy
    stationary and ideal endpoint checks.

    中文：启动同步开关开启时，启动窗口内检查“障碍静止到已随动”
    的可能位置；超过窗口后只检查同步跟随位置，因为执行器会在未确认
    移动时提前停止。``None`` 保留旧版静止与理想位置双端检查。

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
    if (
        bool(getattr(cfg, "CLUTTER_PUSH_STARTUP_COUPLING_ENABLED", False))
        and progress > max(float(lag_bound), 0.0) + 1e-9
    ):
        return (ideal,)
    lower_progress = max(0.0, progress - max(float(lag_bound), 0.0))
    sample_count = max(
        2,
        int(getattr(cfg, "CLUTTER_PUSH_BOUNDED_LAG_SAMPLES", 4)),
    )
    direction = total / distance
    samples = np.linspace(lower_progress, progress, sample_count)
    return tuple(direction * float(value) for value in np.unique(np.round(samples, 12)))


def _push_orientation_audit_waypoints(
    q_pre: np.ndarray,
    q_contact: np.ndarray,
    push_waypoints: list[np.ndarray],
    *,
    require_pre_orientation: bool,
) -> list[tuple[str, np.ndarray]]:
    """Return the physical-contact phases that require hard push alignment.

    ``contact_overhead`` may omit only the raised, non-contact orientation
    staging pose. Contact and every shove pose always remain in the result.
    / ``contact_overhead`` 只能省略高位、尚未接触物体的转向姿态；接触点和
    每一个推动姿态始终保留在硬朝向审计中。
    """

    return [
        *([("pre", q_pre)] if require_pre_orientation else []),
        ("contact", q_contact),
        *[
            (f"shove_{index}", q)
            for index, q in enumerate(push_waypoints, start=1)
        ],
    ]


def _adaptive_precontact_required_standoff(
    mujoco,
    model,
    probe,
    contact_site_id: int,
    direction: np.ndarray,
    contact_geom_names: tuple[str, ...],
) -> tuple[float, float, str | None]:
    """Derive stand-off from the selected pushing assembly's forward reach.

    Inputs / 输入:
        FK state at the solved contact pose, pushing-site id, horizontal push
        direction, and the contact/auxiliary geoms that may touch the selected
        blocker during pre-contact.

    Output / 输出:
        ``(required_standoff, forward_overhang, limiting_geom)`` in metres.
        The requirement equals the furthest assembly overhang plus the configured
        contact-free run. Boxes use their exact directional support radius;
        other geom types conservatively use ``geom_rbound``.

        返回“所需退距、总成最大前伸量、决定该前伸量的几何体”，单位为米。
        盒体使用沿推动方向的精确支撑半径，其它几何体保守使用
        ``geom_rbound``。

    Side effects / 副作用:
        None; ``probe`` is read at its existing contact FK state.
        无；只读取 ``probe`` 当前的接触姿态正运动学结果。
    """

    raw_direction = np.asarray(direction, dtype=np.float64).reshape(-1)
    horizontal_direction = (
        _unit(raw_direction[:2]) if len(raw_direction) >= 2 else None
    )
    free_run = max(
        float(
            getattr(
                cfg,
                "CLUTTER_PUSH_LOW_PRECONTACT_MIN_FREE_RUN",
                0.010,
            )
        ),
        0.0,
    )
    if horizontal_direction is None:
        return free_run, 0.0, None
    direction3 = np.array(
        [horizontal_direction[0], horizontal_direction[1], 0.0],
        dtype=np.float64,
    )
    site_position = np.asarray(
        probe.site_xpos[int(contact_site_id)],
        dtype=np.float64,
    )
    maximum_overhang = 0.0
    limiting_geom = None
    box_type = int(mujoco.mjtGeom.mjGEOM_BOX)
    for geom_name in tuple(dict.fromkeys(contact_geom_names)):
        try:
            geom_id = int(model.geom(str(geom_name)).id)
        except KeyError:
            continue
        rotation = np.asarray(
            probe.geom_xmat[geom_id],
            dtype=np.float64,
        ).reshape(3, 3)
        if int(model.geom_type[geom_id]) == box_type:
            local_direction = rotation.T @ direction3
            support_radius = float(
                np.sum(
                    np.abs(local_direction)
                    * np.asarray(model.geom_size[geom_id], dtype=np.float64)[:3]
                )
            )
        else:
            support_radius = float(model.geom_rbound[geom_id])
        centre_progress = float(
            np.dot(
                np.asarray(probe.geom_xpos[geom_id], dtype=np.float64)
                - site_position,
                direction3,
            )
        )
        forward_overhang = max(centre_progress + support_radius, 0.0)
        if forward_overhang > maximum_overhang:
            maximum_overhang = forward_overhang
            limiting_geom = str(geom_name)
    return free_run + maximum_overhang, maximum_overhang, limiting_geom


def _low_precontact_free_run_reason(
    pre_position: np.ndarray,
    contact_position: np.ndarray,
    direction: np.ndarray,
    *,
    minimum_standoff: float | None = None,
    forward_overhang: float = 0.0,
    limiting_geom: str | None = None,
    diagnostics: dict[str, object] | None = None,
) -> str | None:
    """Validate the solved low stand-off before guarded contact.

    Inputs / 输入:
        FK positions of the selected pushing site at ``q_pre`` and
        ``q_contact``, plus the planned horizontal push direction.

    Output / 输出:
        ``None`` when the solved stand-off is approximately contact-height and
        far enough behind contact to provide a free horizontal run. Otherwise
        returns a stable rejection reason and records metric diagnostics.

        当求解后的低位起点与接触点基本同高，且沿推动反方向
        保留足够的无接触运行距离时返回 ``None``；否则返回稳定的
        拒绝原因，并写入距离诊断。

    Side effects / 副作用:
        Only the optional diagnostics dictionary is updated.
        仅可选的诊断字典会被更新。
    """

    pre = np.asarray(pre_position, dtype=np.float64).reshape(3)
    contact = np.asarray(contact_position, dtype=np.float64).reshape(3)
    raw_direction = np.asarray(
        () if direction is None else direction,
        dtype=np.float64,
    ).reshape(-1)
    horizontal_direction = (
        _unit(raw_direction[:2]) if len(raw_direction) >= 2 else None
    )
    if horizontal_direction is None:
        return "precontact_direction_invalid"
    delta_xy = contact[:2] - pre[:2]
    standoff = float(np.dot(delta_xy, horizontal_direction))
    lateral_error = float(
        np.linalg.norm(delta_xy - horizontal_direction * standoff)
    )
    height_delta = abs(float(contact[2] - pre[2]))
    required_standoff = max(
        float(
            getattr(
                cfg,
                "CLUTTER_PUSH_LOW_PRECONTACT_MIN_FREE_RUN",
                0.010,
            )
            if minimum_standoff is None
            else minimum_standoff
        ),
        0.0,
    )
    maximum_height_delta = max(
        float(
            getattr(
                cfg,
                "CLUTTER_PUSH_LOW_PRECONTACT_MAX_HEIGHT_DELTA",
                0.012,
            )
        ),
        0.0,
    )
    if diagnostics is not None:
        diagnostics.update(
            {
                "precontact_actual_standoff": standoff,
                "precontact_actual_lateral_error": lateral_error,
                "precontact_actual_height_delta": height_delta,
                "precontact_required_standoff": required_standoff,
                "precontact_assembly_forward_overhang": max(
                    float(forward_overhang),
                    0.0,
                ),
                "precontact_standoff_limiting_geom": limiting_geom,
                "precontact_max_height_delta": maximum_height_delta,
            }
        )
    if height_delta > maximum_height_delta + 1e-12:
        return "precontact_start_height_mismatch"
    if standoff < required_standoff - 1e-12:
        return "precontact_start_too_close"
    return None


def push_geometry_path_reason(
    mujoco,
    model,
    blocker: ClutterAABB,
    waypoints: list[np.ndarray],
    contact: np.ndarray,
    end: np.ndarray,
    target_points: np.ndarray | None = None,
    target_occupancy: ObservedOccupancy | None = None,
    theta: float | None = None,
    jaw_side_sign: float | None = None,
    fixed_root_graze_tolerance: float = 0.0,
    moving_root_graze_tolerance: float = 0.0,
    lag_bound_override: float | None = None,
    approach_start_q: np.ndarray | None = None,
    sample_count_override: int | None = None,
    root_clearance_margin: float = 0.0,
    approach_transit_waypoints: tuple[np.ndarray, ...] = (),
    contact_mode: str | None = None,
    require_pre_orientation: bool = True,
    require_low_precontact_free_run: bool = False,
    allow_postcontact_root_contact: bool = False,
    ignore_postcontact_pad_proxy_contact: bool = False,
    clutter: list[ClutterAABB] | None = None,
    moving_blockers: tuple[ClutterAABB, ...] = (),
    retreat_waypoints: tuple[np.ndarray, ...] = (),
    diagnostics: dict[str, object] | None = None,
) -> str | None:
    """Reject a push path where any robot part enters observed occupancy.

    The approach assumes a stationary blocker.  During the contact-to-end
    segment, moving-blocker occupancies are translated by the planned shove
    fraction, preventing terminal and retreat poses from being checked against
    stale locations. Only the configured pushing surface may touch the directly
    selected blocker; every other robot-link/object pair remains forbidden.

    接近阶段假定障碍静止；推动阶段按规划进度平移受影响障碍的
    观测占用，回撤也使用移动后的位置。只有配置的直接推面可接触
    被选障碍；上臂、前臂、手腕、夹爪其他部位与所有障碍仍是硬拒绝。

    English contract / 英文契约:
        Purpose: ``push_geometry_path_reason`` implements the push geometry path reason step.
        Inputs: ``mujoco``, ``model``, ``blocker``, ``waypoints``, ``contact``, ``end``, ``target_points``, ``theta``, ``jaw_side_sign``, ``fixed_root_graze_tolerance``, ``moving_root_graze_tolerance``, ``lag_bound_override``, ``approach_start_q``, ``sample_count_override``, ``root_clearance_margin``, ``approach_transit_waypoints``, ``contact_mode``, ``require_pre_orientation``, ``require_low_precontact_free_run``, ``allow_postcontact_root_contact``, ``ignore_postcontact_pad_proxy_contact``.
        Output: Returns ``str | None``.
        Flow: directly calls ``getattr``, ``len``, ``np.asarray``, ``_unit``, ``np.array``, ``np.sin``; contains 14 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``push_geometry_path_reason`` 实现推动几何路径`reason`步骤。
        输入：``mujoco``、``model``、``blocker``、``waypoints``、``contact``、``end``、``target_points``、``theta``、``jaw_side_sign``、``fixed_root_graze_tolerance``、``moving_root_graze_tolerance``、``lag_bound_override``、``approach_start_q``、``sample_count_override``、``root_clearance_margin``、``approach_transit_waypoints``、``contact_mode``、``require_pre_orientation``、``require_low_precontact_free_run``、``allow_postcontact_root_contact``、``ignore_postcontact_pad_proxy_contact``。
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
        # IK uses a soft face-normal term; execution independently audits that
        # same physical axis. Roll around the normal is intentionally absent
        # from this hard gate for both five-dimensional contact modes.
        # IK 使用软法向目标，执行前再独立复核同一条物理受力轴。
        # 两种五维接触模式都不将绕法向的滚转重新加入硬门控。
        push3 = np.array([direction[0], direction[1], 0.0], dtype=float)
        selected_contact_mode = (
            push_contact_mode() if contact_mode is None else str(contact_mode)
        )
        minimum_alignment = float(getattr(cfg, "CLUTTER_PUSH_MIN_AXIS_ALIGNMENT", 0.97))
        # Audit the selected contact site's calibrated local-X face normal.
        # This matches ``ik_push_pose`` for both root and pad pushes.
        # 复核当前接触 site 经标定的局部 X 受力面法向，与
        # ``ik_push_pose`` 在爪根和夹垫模式中使用的坐标系完全一致。
        orientation_site_id = model.site(
            _push_position_site_name(model, selected_contact_mode)
        ).id
        orientation_probe = mujoco.MjData(model)
        orientation_waypoints = _push_orientation_audit_waypoints(
            q_pre,
            q_contact,
            push_waypoints,
            require_pre_orientation=require_pre_orientation,
        )
        for phase, q in orientation_waypoints:
            orientation_probe.qpos[:6] = q[:6]
            orientation_probe.qvel[:] = 0.0
            mujoco.mj_forward(model, orientation_probe)
            rotation = orientation_probe.site_xmat[orientation_site_id].reshape(3, 3)
            normal_alignment = abs(float(np.dot(rotation[:, 0], push3)))
            if normal_alignment < minimum_alignment:
                return f"push_orientation:{phase}"
    sample_count = max(
        int(
            getattr(cfg, "CLUTTER_PUSH_GEOMETRY_SAMPLES", 7)
            if sample_count_override is None
            else sample_count_override
        ),
        2,
    )
    platform_planning_clearance = max(
        float(
            getattr(
                cfg,
                "CLUTTER_PUSH_PLATFORM_PLANNING_CLEARANCE",
                0.0,
            )
        ),
        0.0,
    )
    pad_platform_graze_tolerance = max(
        float(
            getattr(
                cfg,
                "CLUTTER_PUSH_PAD_PLATFORM_GRAZE_TOLERANCE",
                0.0,
            )
        ),
        0.0,
    )
    zero = np.zeros(2, dtype=float)
    probe = mujoco.MjData(model)
    observed_clutter = _observed_clutter_for_path(blocker, clutter)
    moving_names = {
        str(item.name) for item in (moving_blockers or (blocker,))
    }
    group_member_count = max(len(moving_names), 1)
    direct_observation_tolerance = max(
        float(
            getattr(
                cfg,
                "CLUTTER_PUSH_DIRECT_OBSERVED_PENETRATION_TOLERANCE",
                0.0,
            )
        ),
        0.0,
    )
    intended_contact_names = direct_blocker_planning_contact_geom_names(
        contact_mode
    )
    auxiliary_contact_names = auxiliary_root_planning_contact_geom_names(
        blocker,
        contact_mode,
        group_member_count,
    )
    auxiliary_finger_names = auxiliary_finger_planning_contact_geom_names(
        contact_mode,
        group_member_count,
    )
    ignored_pad_proxy_names = nonphysical_pad_proxy_names(contact_mode)
    contact_site_id = model.site(
        _push_position_site_name(model, contact_mode)
    ).id
    probe.qpos[:6] = q_contact[:6]
    probe.qvel[:] = 0.0
    mujoco.mj_forward(model, probe)
    planned_contact_position = np.asarray(
        probe.site_xpos[contact_site_id],
        dtype=float,
    ).copy()
    if require_low_precontact_free_run:
        (
            required_standoff,
            assembly_forward_overhang,
            standoff_limiting_geom,
        ) = _adaptive_precontact_required_standoff(
            mujoco,
            model,
            probe,
            contact_site_id,
            direction,
            (
                *intended_contact_names,
                *auxiliary_contact_names,
                *auxiliary_finger_names,
            ),
        )
        probe.qpos[:6] = q_pre[:6]
        probe.qvel[:] = 0.0
        mujoco.mj_forward(model, probe)
        precontact_reason = _low_precontact_free_run_reason(
            np.asarray(probe.site_xpos[contact_site_id], dtype=float),
            planned_contact_position,
            direction,
            minimum_standoff=required_standoff,
            forward_overhang=assembly_forward_overhang,
            limiting_geom=standoff_limiting_geom,
            diagnostics=diagnostics,
        )
        if precontact_reason is not None:
            return f"push_geometry:{precontact_reason}"
    planned_contact_tolerance = max(
        float(
            getattr(
                cfg,
                "CLUTTER_PUSH_PLANNED_CONTACT_POSITION_TOLERANCE",
                0.012,
            )
        ),
        0.0,
    )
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
        approach_sample_count = _push_approach_geometry_sample_count(
            start_q,
            goal_q,
            sample_count,
            contact_mode,
        )
        for sample_index, fraction in enumerate(
            np.linspace(0.0, 1.0, approach_sample_count)
        ):
            q = start_q + (goal_q - start_q) * float(fraction)
            probe.qpos[:6] = q[:6]
            probe.qvel[:] = 0.0
            mujoco.mj_forward(model, probe)
            contact_position_error = float(
                np.linalg.norm(
                    np.asarray(probe.site_xpos[contact_site_id], dtype=float)
                    - planned_contact_position
                )
            )
            inside_planned_contact_envelope = bool(
                phase == "pre_to_contact"
                and (
                    contact_position_error <= planned_contact_tolerance + 1e-12
                    or str(contact_mode) == "fixed_finger"
                )
            )
            # The low stand-off itself is strictly collision-free. Once motion
            # leaves that verified point, either physical finger may become the
            # first member of the selected pushing assembly to touch the direct
            # blocker. Exact 2 mm penetration and blocker-motion checks remain
            # owned by the precontact execution guard.
            # 低位起点本身必须完全无碰。离开该已验证起点后，两个真实爪指
            # 中的任意一个可能比名义推面更早接触当前障碍；精确的 2 mm
            # 侵入和障碍运动检查仍由 precontact 执行守卫负责。
            inside_guarded_precontact_corridor = bool(
                phase == "pre_to_contact" and sample_index > 0
            )
            platform_reason = _robot_platform_contact_reason(
                mujoco,
                model,
                q,
                probe=probe,
                ignored_robot_geom_names=(),
                clearance_margin=platform_planning_clearance,
                pad_graze_tolerance=pad_platform_graze_tolerance,
                robot_graze_tolerance=float(
                    getattr(
                        cfg,
                        "CLUTTER_PUSH_ROBOT_PLATFORM_GRAZE_TOLERANCE",
                        0.0,
                    )
                ),
                diagnostics=diagnostics,
            )
            if platform_reason is not None:
                if diagnostics is not None:
                    diagnostics.update(
                        {
                            "phase": str(phase),
                            "path_fraction": float(fraction),
                            "path_sample_count": int(approach_sample_count),
                        }
                    )
                return f"{platform_reason}:{phase}"
            target_diagnostics: dict[str, object] = {}
            target_reason = _target_push_contact_reason(
                mujoco,
                model,
                q,
                target_points,
                probe=probe,
                ignored_robot_geom_names=(),
                target_occupancy=target_occupancy,
                diagnostics=target_diagnostics,
            )
            if target_reason is not None:
                _record_target_path_rejection(
                    diagnostics,
                    target_diagnostics,
                    phase=str(phase),
                    path_fraction=float(fraction),
                    sample_index=sample_index,
                    sample_count=approach_sample_count,
                )
                return f"{target_reason}:{phase}"
            for observed_blocker in observed_clutter:
                is_direct = observed_blocker.name == blocker.name
                contact_diagnostics: dict[str, object] = {}
                reason = _forbidden_push_contact_reason(
                    mujoco,
                    model,
                    q,
                    observed_blocker,
                    zero,
                    probe=probe,
                    fixed_root_graze_tolerance=(
                        max(
                            fixed_root_graze_tolerance,
                            float(
                                getattr(
                                    cfg,
                                    "CLUTTER_PUSH_EXECUTION_PRECONTACT_ROOT_TOLERANCE",
                                    0.0,
                                )
                            )
                            if (
                                is_direct
                                and str(contact_mode) == "fixed_pad"
                                and group_member_count == 1
                                and phase == "pre_to_contact"
                            )
                            else 0.0,
                        )
                        if is_direct
                        else 0.0
                    ),
                    moving_root_graze_tolerance=(
                        float(
                            getattr(
                                cfg,
                                "CLUTTER_PUSH_EXECUTION_PRECONTACT_ROOT_TOLERANCE",
                                0.0,
                            )
                        )
                        if (
                            is_direct
                            and str(contact_mode) in {"fixed_root", "fixed_pad"}
                            and group_member_count == 1
                            and phase == "pre_to_contact"
                        )
                        else 0.0
                    ),
                    root_clearance_margin=(
                        root_clearance_margin if is_direct else 0.0
                    ),
                    contact_mode=contact_mode,
                    allowed_contact_geom_names=(
                        tuple(
                            dict.fromkeys(
                                (
                                    *(
                                        intended_contact_names
                                        if inside_planned_contact_envelope
                                        else ignored_pad_proxy_names
                                    ),
                                    *(
                                        auxiliary_contact_names
                                        if phase == "pre_to_contact"
                                        else ()
                                    ),
                                    *(
                                        auxiliary_finger_names
                                        if inside_guarded_precontact_corridor
                                        else ()
                                    ),
                                )
                            )
                        )
                        if is_direct
                        else ()
                    ),
                    whole_robot=True,
                    solid_completion=not is_direct,
                    observation_penetration_tolerance=(
                        direct_observation_tolerance
                        if is_direct and inside_planned_contact_envelope
                        else 0.0
                    ),
                    controlled_body_penetrations=(
                        None
                    ),
                    runtime_guarded_bodies=(
                        direct_blocker_runtime_guarded_bodies(
                            contact_mode, group_member_count, phase
                        ) if is_direct else ()
                    ),
                    diagnostics=contact_diagnostics,
                )
                if reason is not None:
                    if diagnostics is not None:
                        diagnostics.update(
                            {
                                **contact_diagnostics,
                                "phase": str(phase),
                                "blocker": str(observed_blocker.name),
                                "path_fraction": float(fraction),
                                "planned_contact_position_error": contact_position_error,
                                "planned_contact_position_tolerance": planned_contact_tolerance,
                            }
                        )
                    return f"{reason}:{observed_blocker.name}:{phase}"
    translation = np.asarray(end, dtype=float)[:2] - np.asarray(contact, dtype=float)[:2]
    if lag_bound_override is None:
        lag_bound, _ = bounded_push_lag_limit(
            blocker, float(np.linalg.norm(translation))
        )
    else:
        lag_bound = max(float(lag_bound_override), 0.0)
    push_chain = [q_contact, *push_waypoints]
    push_segment_count = len(push_chain) - 1
    postcontact_allowed_names = []
    # A tall single-blocker pad fallback may transmit load through the same
    # jaw-root assembly after the pad makes first contact. Static observed
    # geometry cannot decide whether that load is coupled to real blocker
    # motion, so the selected-blocker pair is deferred to the execution guard
    # throughout shove and unload. Every other object pair remains forbidden.
    # 高大单障碍的爪尖回退在首次接触后可能继续通过爪根总成传力。
    # 静态观测几何无法判断这种载荷是否与障碍真实运动耦合，因此仅把
    # “当前障碍-根部总成”交给执行期守卫；其他物体对仍严格禁止。
    postcontact_allowed_names.extend(auxiliary_contact_names)
    postcontact_allowed_names.extend(auxiliary_finger_names)
    if allow_postcontact_root_contact:
        postcontact_allowed_names.extend(("fixed_root_col", "moving_root_col"))
    if ignore_postcontact_pad_proxy_contact:
        postcontact_allowed_names.extend(("fixed_pad_col", "moving_pad_col"))
    for segment_index, (start_q, goal_q) in enumerate(
        zip(push_chain, push_chain[1:])
    ):
        for sample_index, local_fraction in enumerate(
            np.linspace(0.0, 1.0, sample_count)
        ):
            q = start_q + (goal_q - start_q) * float(local_fraction)
            fraction = (
                float(segment_index) + float(local_fraction)
            ) / float(push_segment_count)
            platform_reason = _robot_platform_contact_reason(
                mujoco,
                model,
                q,
                probe=probe,
                ignored_robot_geom_names=(),
                clearance_margin=platform_planning_clearance,
                pad_graze_tolerance=pad_platform_graze_tolerance,
                robot_graze_tolerance=float(
                    getattr(
                        cfg,
                        "CLUTTER_PUSH_ROBOT_PLATFORM_GRAZE_TOLERANCE",
                        0.0,
                    )
                ),
                diagnostics=diagnostics,
            )
            if platform_reason is not None:
                if diagnostics is not None:
                    diagnostics.update(
                        {
                            "phase": "shove",
                            "path_fraction": float(fraction),
                            "segment_fraction": float(local_fraction),
                            "segment_index": int(segment_index),
                        }
                    )
                return f"{platform_reason}:shove"
            target_diagnostics = {}
            target_reason = _target_push_contact_reason(
                mujoco,
                model,
                q,
                target_points,
                probe=probe,
                ignored_robot_geom_names=(),
                target_occupancy=target_occupancy,
                diagnostics=target_diagnostics,
            )
            if target_reason is not None:
                _record_target_path_rejection(
                    diagnostics,
                    target_diagnostics,
                    phase="shove",
                    path_fraction=float(fraction),
                    sample_index=sample_index,
                    sample_count=sample_count,
                    segment_fraction=float(local_fraction),
                    segment_index=int(segment_index),
                )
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
            for observed_blocker in observed_clutter:
                is_direct = observed_blocker.name == blocker.name
                object_translations = (
                    translations
                    if observed_blocker.name in moving_names
                    else (zero,)
                )
                for blocker_translation in object_translations:
                    reason = _forbidden_push_contact_reason(
                        mujoco,
                        model,
                        q,
                        observed_blocker,
                        blocker_translation,
                        probe=probe,
                        fixed_root_graze_tolerance=(
                            fixed_root_graze_tolerance if is_direct else 0.0
                        ),
                        moving_root_graze_tolerance=(
                            moving_root_graze_tolerance if is_direct else 0.0
                        ),
                        root_clearance_margin=(
                            root_clearance_margin if is_direct else 0.0
                        ),
                        contact_mode=contact_mode,
                        allowed_contact_geom_names=(
                            tuple(
                                dict.fromkeys(
                                    (*intended_contact_names, *postcontact_allowed_names)
                                )
                            )
                            if is_direct
                            else ()
                        ),
                        whole_robot=True,
                        solid_completion=not is_direct,
                        observation_penetration_tolerance=(
                            direct_observation_tolerance if is_direct else 0.0
                        ),
                    controlled_body_penetrations=(
                            None
                        ),
                        runtime_guarded_bodies=(
                            direct_blocker_runtime_guarded_bodies(
                                contact_mode, group_member_count, "shove"
                            ) if is_direct else ()
                        ),
                    )
                    if reason is not None:
                        return (
                            f"{reason}:{observed_blocker.name}:shove_lag_guard"
                        )

    # Retreat is planned against the final observed occupancy, not the stale
    # pre-push location. The intended pushing surface remains a bounded
    # exception while unloading; every other robot part is guarded.
    # 回撤必须使用推动后占用，不能继续检查旧位置。卸力时仅豁免计划推面，
    # 其他机器人部件仍对所有障碍执行硬避碰。
    if retreat_waypoints:
        retreat_chain = [q_end, *[np.asarray(q, dtype=float) for q in retreat_waypoints]]
        final_translation = np.asarray(translation, dtype=float)
        for start_q, goal_q in zip(retreat_chain, retreat_chain[1:]):
            for sample_index, fraction in enumerate(
                np.linspace(0.0, 1.0, sample_count)
            ):
                q = start_q + (goal_q - start_q) * float(fraction)
                platform_reason = _robot_platform_contact_reason(
                    mujoco,
                    model,
                    q,
                    probe=probe,
                    ignored_robot_geom_names=(),
                    clearance_margin=platform_planning_clearance,
                    pad_graze_tolerance=pad_platform_graze_tolerance,
                    diagnostics=diagnostics,
                )
                if platform_reason is not None:
                    if diagnostics is not None:
                        diagnostics.update(
                            {
                                "phase": "retreat",
                                "path_fraction": float(fraction),
                                "path_sample_count": int(sample_count),
                            }
                        )
                    return f"{platform_reason}:retreat"
                target_diagnostics = {}
                target_reason = _target_push_contact_reason(
                    mujoco,
                    model,
                    q,
                    target_points,
                    probe=probe,
                    ignored_robot_geom_names=(),
                    target_occupancy=target_occupancy,
                    diagnostics=target_diagnostics,
                )
                if target_reason is not None:
                    _record_target_path_rejection(
                        diagnostics,
                        target_diagnostics,
                        phase="retreat",
                        path_fraction=float(fraction),
                        sample_index=sample_index,
                        sample_count=sample_count,
                    )
                    return f"{target_reason}:retreat"
                for observed_blocker in observed_clutter:
                    is_direct = observed_blocker.name == blocker.name
                    object_translation = (
                        final_translation
                        if observed_blocker.name in moving_names
                        else zero
                    )
                    reason = _forbidden_push_contact_reason(
                        mujoco,
                        model,
                        q,
                        observed_blocker,
                        object_translation,
                        probe=probe,
                        moving_root_graze_tolerance=(
                            moving_root_graze_tolerance if is_direct else 0.0
                        ),
                        contact_mode=contact_mode,
                        allowed_contact_geom_names=(
                            tuple(
                                dict.fromkeys(
                                    (*intended_contact_names, *postcontact_allowed_names)
                                )
                            )
                            if is_direct
                            else ignored_pad_proxy_names
                        ),
                        whole_robot=True,
                        solid_completion=not is_direct,
                        observation_penetration_tolerance=(
                            direct_observation_tolerance if is_direct else 0.0
                        ),
                        controlled_body_penetrations=(
                            None
                        ),
                        runtime_guarded_bodies=(
                            direct_blocker_runtime_guarded_bodies(
                                contact_mode, group_member_count, "retreat"
                            ) if is_direct else ()
                        ),
                    )
                    if reason is not None:
                        return f"{reason}:{observed_blocker.name}:retreat"
    return None


def _push_approach_geometry_sample_count(
    start_q: np.ndarray,
    goal_q: np.ndarray,
    base_count: int,
    contact_mode: str | None,
) -> int:
    """Return a joint-distance-aware sample count for one approach segment.

    English contract:
        Inputs: segment endpoints, legacy sample count, and push contact mode.
        Output: at least two interpolation samples, including both endpoints.
        Side effects: none.

    Every contact mode uses adaptive densification because a fixed-pad fallback
    can also sweep through the platform between sparse samples. The generic
    maximum joint step controls all modes; when disabled, the legacy fixed-root
    setting remains available as a rollback path.

    中文契约：
        输入：一段接近路径的起止关节、旧采样数和接触模式。
        输出：包含两端点且不少于 2 的插值采样数。
        副作用：无。

    所有接触模式都做自适应加密，因为爪尖回退路径也可能在稀疏采样点之间
    扫过平台。通用最大关节步长控制全部模式；关闭它后，旧版固定爪根专用
    配置仍可作为回退入口。
    """

    count = max(int(base_count), 2)
    mode = push_contact_mode() if contact_mode is None else str(contact_mode)
    max_joint_step = max(
        float(
            getattr(
                cfg,
                "CLUTTER_PUSH_APPROACH_MAX_JOINT_STEP",
                0.0,
            )
        ),
        0.0,
    )
    if max_joint_step <= 0.0 and mode == "fixed_root":
        max_joint_step = max(
            float(
                getattr(
                    cfg,
                    "CLUTTER_PUSH_ROOT_APPROACH_MAX_JOINT_STEP",
                    0.0,
                )
            ),
            0.0,
        )
    if max_joint_step <= 0.0:
        return count
    start = np.asarray(start_q, dtype=np.float64).reshape(-1)
    goal = np.asarray(goal_q, dtype=np.float64).reshape(-1)
    controlled = min(len(start), len(goal), 5)
    if controlled <= 0:
        return count
    maximum_delta = float(np.max(np.abs(goal[:controlled] - start[:controlled])))
    required = int(np.ceil(maximum_delta / max_joint_step)) + 1
    return max(count, required)


def guarded_push_approach_edge_reason(
    mujoco,
    model,
    start_q: np.ndarray,
    goal_q: np.ndarray,
    blocker: ClutterAABB,
    *,
    target_points: np.ndarray | None,
    target_occupancy: ObservedOccupancy | None,
    clutter: list[ClutterAABB] | None,
    contact_mode: str,
    planned_contact_q: np.ndarray,
    group_member_count: int = 1,
    allow_terminal_contact_assembly: bool = False,
    require_low_precontact_free_run: bool = False,
    diagnostics: dict[str, object] | None = None,
) -> str | None:
    """Validate one approach edge through the bounded contact transition.

    Inputs / 输入:
        One joint-space edge, the selected blocker, current RGB-D target and
        clutter geometry, planned contact profile, and strictly solved terminal
        contact qpose. Object pose truth is not consumed.

    Output / 输出:
        ``None`` when every adaptively sampled whole-robot pose clears the
        platform, target, and observed blockers. The declared pusher may touch
        the selected blocker only after its physical site enters the existing
        planned-contact envelope.
        所有自适应采样的整机姿态均避开平台、目标和已观测障碍时
        返回 ``None``。只有当物理推面进入既有计划接触包络后，
        才允许它接触当前障碍。

    Side effects / 副作用:
        Only a fresh MuJoCo scratch data object is updated for FK queries. The
        optional diagnostics dictionary is written only for a rejected edge.
        仅更新新建的 MuJoCo 临时数据对象以查询正运动学；可选诊断
        字典只在路径被拒绝时写入。
    """

    base_count = max(int(getattr(cfg, "CLUTTER_PUSH_GEOMETRY_SAMPLES", 7)), 2)
    sample_count = _push_approach_geometry_sample_count(
        start_q,
        goal_q,
        base_count,
        contact_mode,
    )
    platform_clearance = max(
        float(getattr(cfg, "CLUTTER_PUSH_PLATFORM_PLANNING_CLEARANCE", 0.0)),
        0.0,
    )
    pad_platform_graze_tolerance = max(
        float(
            getattr(
                cfg,
                "CLUTTER_PUSH_PAD_PLATFORM_GRAZE_TOLERANCE",
                0.0,
            )
        ),
        0.0,
    )
    direct_observation_tolerance = max(
        float(
            getattr(
                cfg,
                "CLUTTER_PUSH_DIRECT_OBSERVED_PENETRATION_TOLERANCE",
                0.0,
            )
        ),
        0.0,
    )
    ignored_pad_proxy_names = nonphysical_pad_proxy_names(contact_mode)
    intended_contact_names = direct_blocker_planning_contact_geom_names(
        contact_mode
    )
    auxiliary_finger_names = auxiliary_finger_planning_contact_geom_names(
        contact_mode,
        max(int(group_member_count), 1),
    )
    auxiliary_contact_names = auxiliary_root_planning_contact_geom_names(
        blocker,
        contact_mode,
        max(int(group_member_count), 1),
    )
    observed_clutter = _observed_clutter_for_path(blocker, clutter)
    zero = np.zeros(2, dtype=np.float64)
    probe = mujoco.MjData(model)
    contact_site_id = model.site(
        _push_position_site_name(model, contact_mode)
    ).id
    probe.qpos[:6] = np.asarray(planned_contact_q, dtype=np.float64)[:6]
    probe.qvel[:] = 0.0
    mujoco.mj_forward(model, probe)
    planned_contact_position = np.asarray(
        probe.site_xpos[contact_site_id],
        dtype=np.float64,
    ).copy()
    contact_tolerance = max(
        float(
            getattr(
                cfg,
                "CLUTTER_PUSH_PLANNED_CONTACT_POSITION_TOLERANCE",
                0.012,
            )
        ),
        0.0,
    )
    start = np.asarray(start_q, dtype=np.float64)
    goal = np.asarray(goal_q, dtype=np.float64)
    zero_length_edge = bool(np.linalg.norm(goal[:5] - start[:5]) <= 1e-9)
    if require_low_precontact_free_run and zero_length_edge:
        probe.qpos[:6] = start[:6]
        probe.qvel[:] = 0.0
        mujoco.mj_forward(model, probe)
        precontact_position = np.asarray(
            probe.site_xpos[contact_site_id],
            dtype=np.float64,
        ).copy()
        push_direction = _unit(
            np.asarray(planned_contact_position, dtype=np.float64)[:2]
            - precontact_position[:2]
        )
        probe.qpos[:6] = np.asarray(planned_contact_q, dtype=np.float64)[:6]
        probe.qvel[:] = 0.0
        mujoco.mj_forward(model, probe)
        (
            required_standoff,
            assembly_forward_overhang,
            standoff_limiting_geom,
        ) = _adaptive_precontact_required_standoff(
            mujoco,
            model,
            probe,
            contact_site_id,
            push_direction,
            (
                *intended_contact_names,
                *auxiliary_contact_names,
                *auxiliary_finger_names,
            ),
        )
        free_run_reason = _low_precontact_free_run_reason(
            precontact_position,
            planned_contact_position,
            push_direction,
            minimum_standoff=required_standoff,
            forward_overhang=assembly_forward_overhang,
            limiting_geom=standoff_limiting_geom,
            diagnostics=diagnostics,
        )
        if free_run_reason is not None:
            if diagnostics is not None:
                diagnostics["phase"] = "constrained_precontact_goal"
            return f"push_geometry:{free_run_reason}"

    for sample_index, fraction in enumerate(np.linspace(0.0, 1.0, sample_count)):
        q = start + (goal - start) * float(fraction)
        probe.qpos[:6] = q[:6]
        probe.qvel[:] = 0.0
        mujoco.mj_forward(model, probe)
        inside_contact_envelope = bool(
            np.linalg.norm(
                np.asarray(probe.site_xpos[contact_site_id], dtype=np.float64)
                - planned_contact_position
            )
            <= contact_tolerance + 1e-12
            or (
                allow_terminal_contact_assembly
                and str(contact_mode) == "fixed_finger"
                and (zero_length_edge or float(fraction) >= 1.0 - 1e-12)
            )
        )
        platform_reason = _robot_platform_contact_reason(
            mujoco,
            model,
            q,
            probe=probe,
            ignored_robot_geom_names=(),
            clearance_margin=platform_clearance,
            pad_graze_tolerance=pad_platform_graze_tolerance,
            robot_graze_tolerance=float(
                getattr(
                    cfg,
                    "CLUTTER_PUSH_ROBOT_PLATFORM_GRAZE_TOLERANCE",
                    0.0,
                )
            ),
            diagnostics=diagnostics,
        )
        if platform_reason is not None:
            if diagnostics is not None:
                diagnostics.update(
                    {
                        "phase": "constrained_approach_edge",
                        "path_fraction": float(fraction),
                        "path_sample_count": int(sample_count),
                    }
                )
            return platform_reason
        target_diagnostics: dict[str, object] = {}
        target_reason = _target_push_contact_reason(
            mujoco,
            model,
            q,
            target_points,
            probe=probe,
            ignored_robot_geom_names=(),
            target_occupancy=target_occupancy,
            diagnostics=target_diagnostics,
        )
        if target_reason is not None:
            _record_target_path_rejection(
                diagnostics,
                target_diagnostics,
                phase="constrained_approach_edge",
                path_fraction=float(fraction),
                sample_index=sample_index,
                sample_count=sample_count,
            )
            return target_reason
        for observed_blocker in observed_clutter:
            is_direct = observed_blocker.name == blocker.name
            reason = _forbidden_push_contact_reason(
                mujoco,
                model,
                q,
                observed_blocker,
                zero,
                probe=probe,
                fixed_root_graze_tolerance=(
                    float(
                        getattr(
                            cfg,
                            "CLUTTER_PUSH_EXECUTION_PRECONTACT_ROOT_TOLERANCE",
                            0.0,
                        )
                    )
                    if (
                        is_direct
                        and inside_contact_envelope
                        and str(contact_mode) == "fixed_pad"
                    )
                    else 0.0
                ),
                moving_root_graze_tolerance=(
                    float(
                        getattr(
                            cfg,
                            "CLUTTER_PUSH_EXECUTION_PRECONTACT_ROOT_TOLERANCE",
                            0.0,
                        )
                    )
                    if (
                        is_direct
                        and inside_contact_envelope
                        and str(contact_mode) in {"fixed_root", "fixed_pad"}
                    )
                    else 0.0
                ),
                contact_mode=contact_mode,
                allowed_contact_geom_names=(
                    (
                        tuple(
                            dict.fromkeys(
                                (*intended_contact_names, *auxiliary_finger_names)
                            )
                        )
                        if inside_contact_envelope
                        else ignored_pad_proxy_names
                    )
                    if is_direct
                    else ()
                ),
                whole_robot=True,
                solid_completion=not is_direct,
                observation_penetration_tolerance=(
                    direct_observation_tolerance
                    if is_direct and inside_contact_envelope
                    else 0.0
                ),
                runtime_guarded_bodies=(
                    direct_blocker_runtime_guarded_bodies(
                        contact_mode,
                        max(int(group_member_count), 1),
                        "transit",
                    )
                    if is_direct and inside_contact_envelope
                    else ()
                ),
            )
            if reason is not None:
                return f"{reason}:{observed_blocker.name}"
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


def local_clear_approach_options(
    group_member_count: int,
    *,
    position_only: bool = False,
) -> tuple[tuple[float, str], ...]:
    """Return ordered local-clear approach geometries.

    Inputs / 输入:
        group_member_count: number of observed blockers translated together.
        ``group_member_count``：本次共同移动的观测障碍数量。
        position_only: keep only the already validated collinear position-IK
            approach. This changes approach geometry, not collision or force
            limits. ``position_only``：只保留已验证的共线位置 IK 接近路径；
            它不放宽碰撞、推力或跟踪门限。

    Output / 输出:
        ``(gap, solve_mode)`` pairs. Existing exact collinear gaps are always
        first. A single blocker may then use the bounded ``constrained_region``
        fallback; coupled-object pushes retain their established force line.
        返回 ``(间距, 求解模式)``。精确共线路径始终排在前面；单障碍
        随后可使用有界 ``constrained_region`` 回退，成组推动不变。

    Rollback / 回退:
        Set ``CLUTTER_LOCAL_CLEAR_APPROACH_MODES`` to ``("linear_pre",)``.
    """

    modes = tuple(
        str(value).strip().lower()
        for value in getattr(
            cfg,
            "CLUTTER_LOCAL_CLEAR_APPROACH_MODES",
            ("linear_pre",),
        )
    )
    if position_only:
        modes = tuple(
            mode
            for mode in modes
            if mode in {"linear_pre", "constrained_region"}
        )
    options: list[tuple[float, str]] = []
    if "linear_pre" in modes:
        gaps = (
            _approach_gaps()
            if int(group_member_count) == 1
            else (0.035, 0.050)
        )
        options.extend((float(gap), "position_only") for gap in gaps)
    if (
        "constrained_region" in modes
        and int(group_member_count) == 1
        and bool(
            getattr(cfg, "CLUTTER_PUSH_CONSTRAINED_APPROACH_ENABLED", False)
        )
    ):
        options.extend(
            (float(gap), "constrained_region") for gap in _approach_gaps()
        )
    if "contact_overhead" in modes and int(group_member_count) == 1:
        options.append((0.0, "contact_overhead"))
    return tuple(options) or tuple(
        (float(gap), "position_only")
        for gap in (
            _approach_gaps()
            if int(group_member_count) == 1
            else (0.035, 0.050)
        )
    )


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
    position_only_approach: bool = False,
    geometry_refinement_completed: bool = False,
    grasp_corridor_clear: bool = False,
    _fixed_pad_contact_height_override: float | None = None,
    _contact_mode_override: str | None = None,
    _constrained_direct_sweep: bool = True,
    risk_mode: bool = False,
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
        position_only_approach: require the stable collinear position-IK
            approach while leaving endpoint, collision and force checks intact.
            要求稳定的共线位置 IK 接近；终点、碰撞和推力检查保持不变。
        geometry_refinement_completed: the selected blocker already received a
            successful geometry refinement in the current scene epoch. A later
            route-level observation-margin rejection must then reject only that
            route instead of requesting the same rescan again.
            当前 scene epoch 内该障碍已完成有效几何补扫；后续的
            路线级观测余量不足只淘汰该路线，不得重复请求补扫。
        grasp_corridor_clear: plan one bounded push that opens a blocked grasp
            corridor, followed by mandatory RGB-D rescan and grasp replanning.
            The target-sized radius and maximum segment replace only the full
            workspace exit objective; every safety check remains unchanged.
            规划一次用于打开受阻抓取通道的有界短推，之后必须 RGB-D 重扫
            并重新规划抓取。它只替换完整工作区退出目标，不改变安全检查。
        _fixed_pad_contact_height_override: internal feasibility retry height.
            Callers should leave this unset; it prevents recursive low-height
            retries after the adaptive candidate set proves unreachable.
            内部可行性重试高度；外部调用者应保持为空。
        _contact_mode_override: internal single-mode adapter used by the joint
            root/pad selector. Public callers must leave it unset; each mode
            rebuilds and validates its own complete geometry and IK plan.
            联合爪根/爪尖选择器使用的内部单模式适配参数；外部调用者必须留空，
            每种模式都会独立重建并验证完整几何与 IK 计划。
        _constrained_direct_sweep: internal fair-search phase. It gives every
            IK-feasible constrained goal one direct-edge check before any goal
            may consume the bounded detour search. Public callers leave it true.
            内部公平搜索阶段：在任一目标消耗绕行预算前，先让每个
            通过 IK 的约束目标获得一次直达边检查。外部调用者保持默认值。
        risk_mode: explicit fallback used only after normal planning fails.
            It keeps IK, robot/platform feasibility and relaxes target/other
            clutter clearance. / 仅在普通规划失败后使用的显式风险回退；
            保留 IK、机械臂与平台可行性，放宽目标及其它障碍净空。

    Output:
        A PushPlan tagged with strategy="local_clear", or None if every short
        shove is unsafe, unreachable, or still leaves the blocker too close.
        exclude_edges supports guarded reactive retries after a real approach
        collision. diagnostics receives observation/kinematics-only rejection
        reasons and never contains simulator object truth.

    English contract / 英文契约:
        Purpose: ``plan_local_clear_push`` implements the plan local clear push step.
        Inputs: ``mujoco``, ``model``, ``blocker``, ``target_points``, ``seed_q``, ``clutter``, ``target_keepout``, ``grasp_clearance``, ``engage_xy``, ``jaw_axis``, ``avoid_clutter``, ``exclude_edges``, ``diagnostics``, ``allow_conservative_uncertain``, ``group_members``, ``position_only_approach``.
        Output: Returns ``PushPlan | None``.
        Flow: directly calls ``getattr``, ``blocker_push_readiness``, ``conservative_push_proxy``, ``diagnostics.update``, ``_target_aabb``, ``_target_xy``; contains 62 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``plan_local_clear_push`` 实现规划局部清障推动步骤。
        输入：``mujoco``、``model``、``blocker``、``target_points``、``seed_q``、``clutter``、``target_keepout``、``grasp_clearance``、``engage_xy``、``jaw_axis``、``avoid_clutter``、``exclude_edges``、``diagnostics``、``allow_conservative_uncertain``、``group_members``、``position_only_approach``。
        输出：返回 ``PushPlan | None``。
        流程：直接调用 ``getattr``、``blocker_push_readiness``、``conservative_push_proxy``、``diagnostics.update``、``_target_aabb``、``_target_xy``；包含 62 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    if not getattr(cfg, "CLUTTER_LOCAL_CLEAR_ENABLED", True):
        return None
    constrained_edge_checks = 0
    constrained_edge_cache: dict[tuple[object, ...], bool] = {}
    constrained_budget_reason: str | None = None
    constrained_direct_deferred = 0

    def constrained_budget_available() -> bool:
        """Return whether another expensive swept-edge check is allowed.

        返回本次清障尝试是否还允许一次昂贵的整机边扫掠检查。
        """

        nonlocal constrained_budget_reason
        if constrained_edge_checks >= int(
            getattr(
                cfg,
                "CLUTTER_PUSH_CONSTRAINED_APPROACH_EDGE_CHECK_BUDGET",
                160,
            )
        ):
            constrained_budget_reason = "edge_check_budget"
            return False
        return True

    uncertainty_source_blocker = blocker
    ready, readiness_reason = blocker_push_readiness(blocker)
    conservative_proxy_used = bool(
        allow_conservative_uncertain
        and _is_complete_conservative_push_proxy(blocker)
    )
    if conservative_proxy_used:
        # Joint root/pad selection recursively calls this planner with the
        # already validated proxy. It must not be mistaken for a fresh object
        # whose occupancy disappeared between stages.
        # 爪根/爪尖联合选择会用已验证代理递归调用本规划器；此时不得把
        # 它误判成跨阶段丢失占用的新障碍。
        ready = True
        readiness_reason = "prevalidated_conservative_raw_bounds"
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
    # Sparse RGB-D samples can leave the target interior empty even though a
    # gripper root crosses its physical volume. Build one observation-derived
    # OBB support prism to complement point-wise collision tests. This consumes
    # the same planning cloud and never reads object qpos truth.
    # 稀疏 RGB-D 点可能只落在目标外表面，使爪根穿过目标内部时
    # 仍没有“碰到某个点”。这里用同一规划点云建立 OBB 支撑棱柱
    # 补充逐点检查，不读取物体 qpos 真值。
    try:
        target_guard_occupancy = build_occupancy(
            "target",
            np.asarray(target_points, dtype=np.float64),
            voxel_size=float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004)),
            center_spread_limit=float(
                getattr(cfg, "OCCUPANCY_CENTER_SPREAD_LIMIT", 0.015)
            ),
            center_spread_relative_limit=float(
                getattr(cfg, "OCCUPANCY_CENTER_SPREAD_RELATIVE_LIMIT", 0.85)
            ),
            min_points=3,
        )
    except ValueError:
        target_guard_occupancy = None
    # Risky fallback still uses the observed target to define the desired
    # workspace exit, but task-object clearance no longer rejects the route.
    # 风险回退仍用目标观测确定清障终点，但目标和其它障碍净空不再拒绝路线。
    route_target_points = (
        np.empty((0, 3), dtype=np.float64) if risk_mode else target_points
    )
    route_target_occupancy = None if risk_mode else target_guard_occupancy
    route_clutter = [blocker] if risk_mode else clutter
    target_min, target_max = target_box
    finite_target_points = np.asarray(target_points, dtype=np.float64).reshape(-1, 3)
    finite_target_points = finite_target_points[
        np.all(np.isfinite(finite_target_points), axis=1)
    ]
    raw_target_min = np.min(finite_target_points, axis=0)
    raw_target_max = np.max(finite_target_points, axis=0)
    target_keepout = effective_target_keepout(
        target_min,
        target_max,
        target_keepout,
    )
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
    preferred_contact_profile = scale_aware_push_contact_mode(
        blocker,
        len(push_group),
        estimated_height,
    )
    if (
        _contact_mode_override is None
        and len(joint_push_contact_modes(preferred_contact_profile, len(push_group))) > 1
    ):
        def plan_contact_mode(
            mode: str,
            mode_diagnostics: dict[str, object],
        ) -> PushPlan | None:
            """Run the complete local planner for one pusher geometry.

            使用一种受力几何运行完整局部清障规划，并返回独立诊断。
            """

            return plan_local_clear_push(
                mujoco,
                model,
                blocker,
                target_points,
                seed_q,
                clutter=clutter,
                target_keepout=target_keepout,
                grasp_clearance=clear_gap,
                engage_xy=engage_xy,
                jaw_axis=jaw_axis,
                avoid_clutter=avoid_clutter,
                exclude_edges=exclude_edges,
                diagnostics=mode_diagnostics,
                allow_conservative_uncertain=allow_conservative_uncertain,
                group_members=group_members,
                position_only_approach=position_only_approach,
                geometry_refinement_completed=geometry_refinement_completed,
                grasp_corridor_clear=grasp_corridor_clear,
                _fixed_pad_contact_height_override=(
                    _fixed_pad_contact_height_override
                ),
                _contact_mode_override=mode,
                _constrained_direct_sweep=_constrained_direct_sweep,
                risk_mode=risk_mode,
            )

        return select_joint_push_contact_plan(
            plan_contact_mode,
            preferred_contact_profile,
            len(push_group),
            estimated_height,
            seed_q,
            diagnostics,
        )
    contact_profile = (
        str(_contact_mode_override)
        if str(_contact_mode_override) in {"fixed_pad", "fixed_finger", "fixed_root"}
        else preferred_contact_profile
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
            root_details = {
                "reason": "root_contact_surface_too_short",
                "root_min_height": float(PLAT_TOP + root_floor_offset),
                "observed_top_height": float(PLAT_TOP + root_top_offset),
            }
            if diagnostics is not None:
                diagnostics.update(
                    {
                        "blocker": blocker.name,
                        **root_details,
                    }
                )
            return None
        if len(push_group) == 1:
            pz = fixed_root_contact_height(
                pz,
                estimated_height,
                voxel,
            )
        else:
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
    straight_push_only = bool(
        getattr(cfg, "CLUTTER_STRAIGHT_PUSH_ONLY", False)
    )
    direction_candidates = []
    face_first_directions: list[np.ndarray] = []
    direction_generation_diagnostics: dict[str, object] = {
        "straight_push_only": bool(straight_push_only),
        "contact_mode": str(contact_profile),
        "group_size": len(push_group),
        "target_bounds_source": "robust_percentiles",
        "target_bound_percentiles": [
            float(value)
            for value in getattr(cfg, "TARGET_BOX_PERCENTILES", (5.0, 95.0))
        ],
        "target_point_count": int(len(finite_target_points)),
        "target_raw_mins": raw_target_min.tolist(),
        "target_raw_maxs": raw_target_max.tolist(),
        "target_robust_mins": np.asarray(target_min, dtype=float).tolist(),
        "target_robust_maxs": np.asarray(target_max, dtype=float).tolist(),
    }
    if transfer_direction is not None:
        # Stability-first group mode owns the complete XY direction set.
        # Do not append target-away, tangent, jaw-axis, or world-axis fans:
        # even a small accepted deviation can shear a touching pair apart.
        # 稳定优先的整组模式独占全部 XY 方向；不再追加远离目标、切向、
        # 夹爪轴或世界轴候选，避免微小斜向分量剪开紧贴障碍。
        direction_candidates.extend(
            [
                direction
                for direction in observed_side_face_normals(blocker)
                if straight_push_only
                and _group_direction_is_transmissive(
                    direction,
                    blocker,
                    push_group,
                )
            ]
            if straight_push_only
            else adjacent_group_direction_candidates(transfer_direction)
        )
    else:
        if straight_push_only or bool(
            getattr(cfg, "CLUTTER_FACE_FIRST_PUSH_ENABLED", False)
        ):
            face_first_directions = face_first_push_directions(
                blocker,
                target_xy,
                target_keepout,
                contact_profile,
                target_bounds=(target_min, target_max),
                contact_height=pz,
                target_top=float(target_max[2]),
                diagnostics=direction_generation_diagnostics,
            )
        if straight_push_only:
            direction_candidates.extend(face_first_directions)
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
    if len(push_group) > 1:
        directions = _unique_dirs(direction_candidates, cosine_threshold=0.995)
    elif straight_push_only:
        directions = _unique_dirs(direction_candidates, cosine_threshold=0.999)
    else:
        # Preserve the legacy fan exactly, then prepend genuinely distinct
        # observed-face normals. The former implementation deduplicated the
        # combined list at cos=0.97, so a face normal could replace a useful
        # 5-10 degree legacy diagonal and regress an already solved scene.
        # 先完整保留旧方向扇，再把真正不同的观测侧面法向放到前面。旧实现
        # 对合并列表使用 cos=0.97 去重，会让侧面法向替换掉相差 5-10 度、
        # 但可能恰好可达的旧斜向候选，导致已通过场景退化。
        legacy_directions = _unique_dirs(
            direction_candidates,
            cosine_threshold=0.97,
        )
        distinct_faces = [
            face
            for face in _unique_dirs(face_first_directions, cosine_threshold=0.999)
            if all(
                float(np.asarray(face, dtype=float)[:2] @ legacy[:2]) < 0.999
                for legacy in legacy_directions
            )
        ]
        directions = [*distinct_faces, *legacy_directions]
    if len(push_group) > 1:
        directions = [
            direction
            for direction in directions
            if _group_direction_is_transmissive(direction, blocker, push_group)
        ]

    def is_face_first_direction(direction: np.ndarray) -> bool:
        """Return whether this deduplicated direction came from an OBB face.

        判断去重后的推动方向是否来自障碍 OBB 的正面法向。
        """

        return any(
            float(np.asarray(direction, dtype=float)[:2] @ face[:2]) >= 0.999
            for face in face_first_directions
        )

    excluded = set(exclude_edges or set())
    blocked_edges: dict[str, str] = {}
    direction_diagnostics: dict[str, dict[str, object]] = {}
    rejection_counts: dict[str, dict[str, int]] = {}
    feasible_ik_attempts: list[dict[str, object]] = []
    best_ik_by_edge: dict[str, dict[str, object]] = {}
    tested_ik_configurations = 0
    max_ik_per_direction = max(
        1,
        int(getattr(cfg, "CLUTTER_PUSH_MAX_IK_PER_DIRECTION", 24)),
    )
    direction_ik_counts: dict[int, int] = {
        int(index): 0 for index in range(len(directions))
    }
    platform_rejection_samples: list[dict[str, object]] = []
    platform_rejection_total = 0
    target_rejection_samples: list[dict[str, object]] = []
    target_rejection_total = 0

    def note_platform_rejection(
        edge: str,
        context: str,
        audit: dict[str, object],
        **candidate: object,
    ) -> None:
        """Keep a bounded audit of platform rejects for this planning call.

        Input / 输入:
            Candidate edge, planner context, one geometry diagnostic mapping,
            and compact candidate identifiers.
            候选边、规划上下文、一份几何诊断和精简候选标识。
        Output / 输出:
            No return value. At most 64 complete samples are retained while
            the total rejection count remains exact.
            无返回值。最多保留 64 条完整样本，总拒绝数仍精确累计。
        """

        nonlocal platform_rejection_total
        platform = audit.get("platform_clearance")
        if not isinstance(platform, dict):
            return
        platform_rejection_total += 1
        if len(platform_rejection_samples) >= 64:
            return
        platform_rejection_samples.append(
            {
                "edge": str(edge),
                "context": str(context),
                **{
                    key: value
                    for key, value in audit.items()
                    if key != "platform_clearance"
                },
                **platform,
                **candidate,
            }
        )

    def platform_rejection_summary() -> dict[str, object]:
        """Summarize recorded penetration depths without affecting ranking.

        汇总已记录的平台侵入深度，不参与候选排序或安全判定。
        """

        if not platform_rejection_samples:
            return {
                "total": int(platform_rejection_total),
                "recorded": 0,
                "by_robot_geom": {},
            }
        by_geom: dict[str, dict[str, object]] = {}
        for sample in platform_rejection_samples:
            geom_name = str(sample.get("robot_geom", "unknown"))
            penetration = float(sample.get("estimated_penetration", 0.0))
            excess = float(sample.get("tolerance_excess", 0.0))
            bucket = by_geom.setdefault(
                geom_name,
                {
                    "count": 0,
                    "min_penetration": penetration,
                    "max_penetration": penetration,
                    "max_tolerance_excess": excess,
                },
            )
            bucket["count"] = int(bucket["count"]) + 1
            bucket["min_penetration"] = min(
                float(bucket["min_penetration"]), penetration
            )
            bucket["max_penetration"] = max(
                float(bucket["max_penetration"]), penetration
            )
            bucket["max_tolerance_excess"] = max(
                float(bucket["max_tolerance_excess"]), excess
            )
        return {
            "total": int(platform_rejection_total),
            "recorded": len(platform_rejection_samples),
            "min_penetration": min(
                float(sample.get("estimated_penetration", 0.0))
                for sample in platform_rejection_samples
            ),
            "max_penetration": max(
                float(sample.get("estimated_penetration", 0.0))
                for sample in platform_rejection_samples
            ),
            "max_tolerance_excess": max(
                float(sample.get("tolerance_excess", 0.0))
                for sample in platform_rejection_samples
            ),
            "by_robot_geom": by_geom,
        }

    def note_target_rejection(
        edge: str,
        context: str,
        audit: dict[str, object],
        **candidate: object,
    ) -> None:
        """Keep bounded target-clearance evidence without changing ranking.

        保留有界的目标净空证据，不改变候选排名或安全结论。
        """

        nonlocal target_rejection_total
        target_clearance = audit.get("target_clearance")
        if not isinstance(target_clearance, dict):
            return
        target_rejection_total += 1
        if len(target_rejection_samples) >= 128:
            return
        target_rejection_samples.append(
            {
                "edge": str(edge),
                "context": str(context),
                **{
                    key: value
                    for key, value in audit.items()
                    if key != "target_clearance"
                },
                **target_clearance,
                **candidate,
            }
        )

    def target_rejection_summary() -> dict[str, object]:
        """Summarize whether target rejects are margin-only or penetration.

        汇总目标拒绝是仅命中安全余量，还是确实发生名义穿入。
        """

        if not target_rejection_samples:
            return {
                "total": int(target_rejection_total),
                "recorded": 0,
                "by_robot_geom": {},
            }
        by_geom: dict[str, dict[str, object]] = {}
        for sample in target_rejection_samples:
            geom_name = str(sample.get("robot_geom", "unknown"))
            source = str(sample.get("measurement_source", "unknown"))
            key = f"{source}:{geom_name}"
            signed_value = sample.get("minimum_signed_clearance")
            signed = float(signed_value) if signed_value is not None else 0.0
            penetration_value = sample.get("estimated_penetration")
            penetration = (
                float(penetration_value) if penetration_value is not None else 0.0
            )
            bucket = by_geom.setdefault(
                key,
                {
                    "count": 0,
                    "margin_only_count": 0,
                    "penetration_count": 0,
                    "min_signed_clearance": signed,
                    "max_signed_clearance": signed,
                    "max_penetration": penetration,
                },
            )
            bucket["count"] = int(bucket["count"]) + 1
            bucket["margin_only_count"] = int(bucket["margin_only_count"]) + int(
                signed >= 0.0
            )
            bucket["penetration_count"] = int(bucket["penetration_count"]) + int(
                signed < 0.0
            )
            bucket["min_signed_clearance"] = min(
                float(bucket["min_signed_clearance"]), signed
            )
            bucket["max_signed_clearance"] = max(
                float(bucket["max_signed_clearance"]), signed
            )
            bucket["max_penetration"] = max(
                float(bucket["max_penetration"]), penetration
            )
        signed_values = [
            float(sample["minimum_signed_clearance"])
            for sample in target_rejection_samples
            if sample.get("minimum_signed_clearance") is not None
        ]
        return {
            "total": int(target_rejection_total),
            "recorded": len(target_rejection_samples),
            "margin_only_count": sum(value >= 0.0 for value in signed_values),
            "penetration_count": sum(value < 0.0 for value in signed_values),
            "min_signed_clearance": min(signed_values) if signed_values else None,
            "max_signed_clearance": max(signed_values) if signed_values else None,
            "by_robot_geom": by_geom,
        }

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
        xy_aabb_gap(
            item.mins,
            item.maxs,
            target_min,
            target_max,
        )
        for item in push_group
    )
    workspace_enabled = bool(getattr(cfg, "TARGET_WORKSPACE_CLEAR_ENABLED", False))
    workspace_center = target_workspace_center(target_points)
    workspace_radius = (
        float(target_keepout)
        if grasp_corridor_clear
        else float(getattr(cfg, "TARGET_WORKSPACE_RADIUS", 0.060))
    )
    # Conservative raw-bounds proxies intentionally remove the unreliable OBB,
    # but endpoint uncertainty still comes from the original multi-view centre
    # spread. / raw-bounds 代理不使用不可信 OBB，但推动终点
    # 仍必须保留原多视角中心离散度导出的不确定性缓冲。
    workspace_planning_radius = (
        workspace_radius
        if grasp_corridor_clear
        else max(
            workspace_push_planning_radius(
                uncertainty_source_blocker if item.name == blocker.name else item,
                workspace_radius,
            )
            for item in push_group
        )
    )
    workspace_before = (
        min(blocker_workspace_distance(item, workspace_center) for item in push_group)
        if workspace_enabled and workspace_center is not None
        else None
    )
    required_by_direction: dict[int, float | None] = {}
    raw_required_by_direction: dict[int, float | None] = {}
    workspace_exit_mode_by_direction: dict[int, str] = {}
    workspace_exit_diagnostics_by_direction: dict[int, dict[str, object]] = {}
    max_segment: float | None = None
    if workspace_enabled and workspace_center is not None:
        for direction_index, direction in enumerate(directions):
            exit_diagnostics: dict[str, object] = {}
            if len(push_group) > 1:
                required = required_group_workspace_exit_distance(
                    push_group,
                    workspace_center,
                    direction,
                    workspace_planning_radius,
                )
            else:
                required = required_workspace_exit_distance(
                    blocker,
                    workspace_center,
                    direction,
                    radius=workspace_planning_radius,
                    target_bounds=(target_min, target_max),
                    diagnostics=exit_diagnostics,
                )
            raw_required = required
            raw_exit_diagnostics = dict(exit_diagnostics)
            exit_mode = "uncertainty_inflated"
            if (
                required is None
                and workspace_planning_radius > workspace_radius + 1e-9
                and bool(
                    getattr(
                        cfg,
                        "TARGET_WORKSPACE_NOMINAL_EXIT_FALLBACK",
                        False,
                    )
                )
            ):
                nominal_margin = max(
                    float(
                        getattr(
                            cfg,
                            "TARGET_WORKSPACE_NOMINAL_EXIT_MARGIN",
                            0.0,
                        )
                    ),
                    0.0,
                )
                verified_nominal_radius = min(
                    workspace_planning_radius,
                    workspace_radius + nominal_margin,
                )
                if len(push_group) > 1:
                    required = required_group_workspace_exit_distance(
                        push_group,
                        workspace_center,
                        direction,
                        verified_nominal_radius,
                    )
                else:
                    exit_diagnostics = {}
                    required = required_workspace_exit_distance(
                        blocker,
                        workspace_center,
                        direction,
                        radius=verified_nominal_radius,
                        target_bounds=(target_min, target_max),
                        diagnostics=exit_diagnostics,
                    )
                if required is None and nominal_margin > 0.0:
                    if len(push_group) > 1:
                        required = required_group_workspace_exit_distance(
                            push_group,
                            workspace_center,
                            direction,
                            workspace_radius,
                        )
                    else:
                        exit_diagnostics = {}
                        required = required_workspace_exit_distance(
                            blocker,
                            workspace_center,
                            direction,
                            radius=workspace_radius,
                            target_bounds=(target_min, target_max),
                            diagnostics=exit_diagnostics,
                        )
                    if required is not None:
                        exit_mode = "nominal_exact_then_rescan"
                if required is not None:
                    if exit_mode != "nominal_exact_then_rescan":
                        exit_mode = "nominal_margin_then_rescan"
            if grasp_corridor_clear:
                required = bounded_grasp_corridor_travel(
                    required,
                    float(getattr(cfg, "CLUTTER_MIN_PUSH_TRAVEL", 0.012)),
                    float(
                        getattr(
                            cfg,
                            "GRASP_CORRIDOR_SHORT_CLEAR_MAX_PUSH",
                            0.025,
                        )
                    ),
                )
                if required is not None:
                    exit_mode = (
                        "grasp_corridor_minimum_nudge"
                        if raw_required is not None
                        and float(raw_required)
                        < float(getattr(cfg, "CLUTTER_MIN_PUSH_TRAVEL", 0.012))
                        - 1e-9
                        else "grasp_corridor_geometry"
                    )
            raw_required_by_direction[direction_index] = raw_required
            required_by_direction[direction_index] = required
            workspace_exit_mode_by_direction[direction_index] = exit_mode
            workspace_exit_diagnostics_by_direction[direction_index] = {
                "raw": raw_exit_diagnostics,
                "selected": dict(exit_diagnostics),
            }
        max_segment = float(
            getattr(cfg, "GRASP_CORRIDOR_SHORT_CLEAR_MAX_PUSH", 0.025)
            if grasp_corridor_clear
            else adjacent_group_push_distance_limit(len(push_group), contact_profile)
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
            platform_travel = _max_platform_travel(blocker, direction)
            distance_at_platform_end = blocker_workspace_distance(
                blocker,
                workspace_center,
                np.asarray(direction, dtype=float)[:2] * platform_travel,
            )
            direction_diagnostics[edge] = {
                "direction": np.asarray(direction, dtype=float).tolist(),
                "generation": (
                    "accessible_observed_face"
                    if is_face_first_direction(direction)
                    else "legacy_direction_fan"
                ),
                "workspace_required_travel": (
                    None if required is None else float(required)
                ),
                "workspace_raw_required_travel": (
                    None
                    if raw_required_by_direction.get(direction_index) is None
                    else float(raw_required_by_direction[direction_index])
                ),
                "workspace_distance_before": float(workspace_before),
                "workspace_distance_at_platform_end": float(distance_at_platform_end),
                "workspace_planning_radius": float(workspace_planning_radius),
                "workspace_exit_mode": workspace_exit_mode_by_direction.get(
                    direction_index,
                    "uncertainty_inflated",
                ),
                "platform_travel_available": float(platform_travel),
                "workspace_exit_diagnostics": dict(
                    workspace_exit_diagnostics_by_direction.get(
                        direction_index,
                        {},
                    )
                ),
            }
            if required is None:
                exit_reason = str(
                    workspace_exit_diagnostics_by_direction.get(
                        direction_index,
                        {},
                    ).get("selected", {}).get(
                        "reason",
                        "workspace_exit_unavailable",
                    )
                )
                blocked_edges[edge] = exit_reason
                note_rejection(edge, exit_reason)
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
            direction_pz = (
                float(_fixed_pad_contact_height_override)
                if _fixed_pad_contact_height_override is not None
                else adaptive_fixed_pad_contact_height(
                    blocker,
                    dv,
                    estimated_height,
                    pz,
                )
                if (
                    contact_profile in {"fixed_pad", "fixed_finger"}
                    and len(push_group) == 1
                    and not conservative_proxy_used
                )
                else float(pz)
            )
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
            grip_target = _push_grip_target(contact_profile)
            radius = float(abs(dv[0]) * half[0] + abs(dv[1]) * half[1])
            surface_contact = _observed_upstream_surface(blocker, dv)
            base_contact = _pad_contact_target(
                surface_contact,
                dv,
                contact_profile,
            )
            translation = dv * float(shove)
            platform_gate = push_platform_safety_gate(push_group, translation)
            platform_ok = bool(platform_gate["nominal_ok"])
            platform_envelope_ok = bool(platform_gate["envelope_ok"])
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
                    "platform_envelope_ok": bool(platform_envelope_ok),
                    "platform_base_margin": float(platform_gate["base_margin"]),
                    "observation_uncertainty_buffers": dict(
                        platform_gate["uncertainty_buffers"]
                    ),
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
                        "platform_envelope_ok": bool(platform_envelope_ok),
                        "platform_base_margin": float(platform_gate["base_margin"]),
                        "observation_uncertainty_buffers": dict(
                            platform_gate["uncertainty_buffers"]
                        ),
                    }
                )
            if not platform_ok:
                blocked_edges[edge] = "platform_keepout"
                note_rejection(edge, "platform_keepout")
                continue
            if not platform_envelope_ok:
                blocked_edges[edge] = "observation_margin_requires_refinement"
                note_rejection(edge, "observation_margin_requires_refinement")
                continue
            moved_gaps = []
            for item in push_group:
                moved_min = item.mins.copy()
                moved_max = item.maxs.copy()
                moved_min[:2] += translation
                moved_max[:2] += translation
                moved_gaps.append(
                    xy_aabb_gap(
                        moved_min,
                        moved_max,
                        target_min,
                        target_max,
                    )
                )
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
            approach_options = local_clear_approach_options(
                len(push_group),
                position_only=position_only_approach,
            )
            configured_approach_lifts = tuple(
                float(value)
                for value in getattr(
                    cfg,
                    "CLUTTER_APPROACH_LIFT_OPTIONS",
                    (cfg.CLUTTER_APPROACH_LIFT,),
                )
            )
            approach_lifts = overhead_approach_lift_options(
                blocker,
                direction_pz,
                configured_approach_lifts,
            )
            if len(push_group) > 1:
                approach_lifts = approach_lifts[:2]
            # Keep coupled-body translation close to its observed force line,
            # but search more wrist pitches so reachability does not force a
            # shearing XY direction. / 整组平移贴近观测传力线，同时增加腕部
            # 俯仰候选，避免仅因 IK 不可达而改选产生剪切的 XY 推动方向。
            face_first_direction = is_face_first_direction(dv)
            tilt_degrees = (
                (90,)
                if root_push
                else (
                    tuple(
                        int(value)
                        for value in getattr(
                            cfg,
                            "CLUTTER_FACE_FIRST_TILT_DEGREES",
                            (0, 45, 90),
                        )
                    )
                    if face_first_direction
                    else (
                        (0, 15, 30, 45, 60, 75, 90)
                        if len(push_group) == 1
                        else (0, 15, 30, 45)
                    )
                )
            )
            if len(push_group) > 1:
                ik_seeds = push_ik_seed_candidates(model, seed_q)
            elif root_push:
                ik_seeds = fixed_root_roll_seed_candidates(
                    model,
                    seed_q,
                )
            elif contact_profile in {"fixed_pad", "fixed_finger"}:
                ik_seeds = fixed_pad_roll_seed_candidates(
                    model,
                    seed_q,
                )
            elif face_first_direction:
                seed_limit = max(
                    1,
                    int(getattr(cfg, "CLUTTER_FACE_FIRST_IK_SEEDS", 1)),
                )
                ik_seeds = push_ik_seed_candidates(model, seed_q)[:seed_limit]
            else:
                ik_seeds = [np.asarray(seed_q, dtype=np.float64)]
            # Both supported contact modes are 5-D normal-alignment tasks.
            # Free roll is explored by explicit wrist-roll seeds, not by a
            # second hard jaw-side orientation goal.
            # 两种接触模式都是五维法向对齐任务。自由滚转由显式
            # 腕滚转初值探索，不再建立第二个硬夹爪侧向姿态目标。
            jaw_side_signs: tuple[float | None, ...] = (None,)
            ik_variants = [
                (seed_index, ik_seed, jaw_side_sign)
                for jaw_side_sign in jaw_side_signs
                for seed_index, ik_seed in enumerate(ik_seeds)
            ]
            for lateral_offset in lateral_offsets:
                contact = base_contact + lateral_axis * float(lateral_offset)
                end = contact + dv * _commanded_pad_travel(
                    float(shove),
                    contact_profile,
                )
                target_distance = _segment_distance_xy(target_xy, contact, end)
                coarse_target_rejected = bool(
                    not risk_mode
                    and coarse_target_push_line_rejected(
                        target_xy,
                        float(target_max[2]),
                        contact,
                        end,
                        float(direction_pz),
                        float(target_keepout),
                    )
                )
                if coarse_target_rejected:
                    best_edge_reason = "target_keepout"
                    note_rejection(edge, "target_keepout")
                    continue
                if target_distance < target_keepout:
                    # This is not a safety approval. It records that the low-cost
                    # 2-D gate deferred a high contact to the mandatory full 3-D
                    # robot-versus-target swept-geometry check below.
                    # 这不是安全放行，只记录二维粗筛已把高位候选延后给下方
                    # 强制执行的整机-目标三维扫掠几何检查。
                    direction_diagnostics[edge][
                        "target_keepout_deferred_to_3d"
                    ] = True
                for gap, high_approach_mode in approach_options:
                    pre = contact - dv * gap
                    corridor = _push_corridor(
                        blocker,
                        pre,
                        contact,
                        end,
                        direction_pz,
                        radius,
                    )
                    if avoid_clutter and not risk_mode:
                        corridor_blocker = _corridor_blocker_name(
                            pre,
                            contact,
                            end,
                            direction_pz,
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
                        above_pre = np.array(
                            [pre[0], pre[1], direction_pz + approach_lift],
                            dtype=float,
                        )
                        for deg in tilt_degrees:
                            theta = np.deg2rad(deg)
                            fixed_pad_roll_candidate_found = False
                            for seed_index, ik_seed, jaw_side_sign in ik_variants:
                                transit_offsets = (0.0,)
                                for transit_offset in transit_offsets:
                                    transit_waypoints: tuple[np.ndarray, ...] = ()
                                    transit_errors: tuple[float, ...] = ()
                                    waypoint_seed = ik_seed
                                    if (
                                        direction_ik_counts[direction_index]
                                        >= max_ik_per_direction
                                    ):
                                        best_edge_reason = (
                                            "direction_candidate_budget_exhausted"
                                        )
                                        note_rejection(edge, best_edge_reason)
                                        continue
                                    direction_ik_counts[direction_index] += 1
                                    tested_ik_configurations += 1
                                    waypoints, errors = solve_push_waypoints(
                                        mujoco,
                                        model,
                                        above_pre,
                                        pre,
                                        contact,
                                        end,
                                        direction_pz,
                                        dv,
                                        theta,
                                        waypoint_seed,
                                        iters=220,
                                        grip_target=grip_target,
                                        jaw_side_sign=jaw_side_sign,
                                        contact_mode=contact_profile,
                                        high_approach_mode=high_approach_mode,
                                        push_waypoint_step=(
                                            float(
                                                getattr(
                                                    cfg,
                                                "ADJACENT_GROUP_PUSH_LONG_STROKE_WAYPOINT_STEP"
                                                if len(push_group) > 1
                                                else "CLUTTER_PUSH_SINGLE_ROOT_LONG_STROKE_WAYPOINT_STEP",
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
                                            direction_pz,
                                            dv,
                                            theta,
                                            waypoints[-1],
                                            grip_target=grip_target,
                                            contact_mode=contact_profile,
                                        )
                                    raw_max_err = max(
                                        *[float(err) for err in errors],
                                        *transit_errors,
                                        *endpoint_unload_errors,
                                    )
                                    (
                                        ik_accepted,
                                        max_err,
                                        staging_error,
                                    ) = push_waypoint_errors_acceptable(
                                        errors,
                                        high_approach_mode,
                                        extra_errors=transit_errors,
                                        endpoint_unload_errors=endpoint_unload_errors,
                                    )
                                    best_record = best_ik_by_edge.get(edge)
                                    if best_record is None or max_err < float(
                                        best_record["max_error"]
                                    ):
                                        best_ik_by_edge[edge] = {
                                            "max_error": float(max_err),
                                            "raw_max_error": float(raw_max_err),
                                            "staging_error": float(staging_error),
                                            "waypoint_errors": [
                                                float(err) for err in errors
                                            ],
                                            "lateral_offset": float(lateral_offset),
                                            "approach_gap": float(gap),
                                            "high_approach_mode": high_approach_mode,
                                            "approach_lift": float(approach_lift),
                                            "theta_deg": int(deg),
                                            "ik_seed_index": int(seed_index),
                                            "ik_seed_wrist_roll": float(
                                                ik_seed[4]
                                            ),
                                            "solution_wrist_roll": float(
                                                waypoints[-1][4]
                                            ),
                                            "jaw_side_sign": jaw_side_sign,
                                            "contact_height": float(direction_pz),
                                            "shove_distance": float(shove),
                                            "transit_offset": float(transit_offset),
                                            "transit_errors": list(transit_errors),
                                            "endpoint_unload_errors": list(
                                                endpoint_unload_errors
                                            ),
                                        }
                                    if not ik_accepted:
                                        note_rejection(edge, "ik_unreachable")
                                        continue
                                    constrained_route = None
                                    if high_approach_mode == "constrained_region":
                                        if not constrained_budget_available():
                                            best_edge_reason = (
                                                "approach_planning_budget_exhausted:"
                                                f"{constrained_budget_reason}"
                                            )
                                            note_rejection(edge, best_edge_reason)
                                            continue
                                        constrained_goal_diagnostics: dict[
                                            str, object
                                        ] = {}
                                        constrained_goal_reason = (
                                            guarded_push_approach_edge_reason(
                                                mujoco,
                                                model,
                                                waypoints[1],
                                                waypoints[1],
                                                blocker,
                                                target_points=route_target_points,
                                                target_occupancy=route_target_occupancy,
                                                clutter=route_clutter,
                                                contact_mode=contact_profile,
                                                planned_contact_q=waypoints[2],
                                                group_member_count=len(push_group),
                                                allow_terminal_contact_assembly=(
                                                    contact_profile == "fixed_finger"
                                                ),
                                                require_low_precontact_free_run=True,
                                                diagnostics=(
                                                    constrained_goal_diagnostics
                                                ),
                                            )
                                        )
                                        edge_record = best_ik_by_edge.get(edge)
                                        if edge_record is not None:
                                            edge_record[
                                                "constrained_goal_guard_reason"
                                            ] = constrained_goal_reason
                                            if constrained_goal_diagnostics:
                                                edge_record[
                                                    "constrained_goal_guard_diagnostics"
                                                ] = dict(
                                                    constrained_goal_diagnostics
                                                )
                                        if constrained_goal_reason is not None:
                                            note_target_rejection(
                                                edge,
                                                "constrained_goal",
                                                constrained_goal_diagnostics,
                                                approach_gap=float(gap),
                                                approach_lift=float(approach_lift),
                                                theta_deg=int(deg),
                                                ik_seed_index=int(seed_index),
                                                contact_mode=str(contact_profile),
                                            )
                                            note_platform_rejection(
                                                edge,
                                                "constrained_goal",
                                                constrained_goal_diagnostics,
                                                approach_gap=float(gap),
                                                approach_lift=float(approach_lift),
                                                theta_deg=int(deg),
                                                ik_seed_index=int(seed_index),
                                                contact_mode=str(contact_profile),
                                            )
                                            reason = (
                                                "constrained_goal_invalid:"
                                                f"{constrained_goal_reason}"
                                            )
                                            best_edge_reason = reason
                                            note_rejection(edge, reason)
                                            continue
                                        planned_contact_key = tuple(
                                            np.rint(
                                                np.asarray(waypoints[2], dtype=float)[:5]
                                                * 10000.0
                                            ).astype(int)
                                        )

                                        def constrained_edge_is_safe(
                                            start_q: np.ndarray,
                                            goal_q: np.ndarray,
                                        ) -> bool:
                                            """Cache one scene-local swept edge under a shared budget.

                                            在共享预算下缓存一条当前场景的整机扫掠边。
                                            """

                                            nonlocal constrained_edge_checks
                                            start_key = tuple(
                                                np.rint(
                                                    np.asarray(start_q, dtype=float)[:5]
                                                    * 10000.0
                                                ).astype(int)
                                            )
                                            goal_key = tuple(
                                                np.rint(
                                                    np.asarray(goal_q, dtype=float)[:5]
                                                    * 10000.0
                                                ).astype(int)
                                            )
                                            key = (
                                                blocker.name,
                                                contact_profile,
                                                planned_contact_key,
                                                start_key,
                                                goal_key,
                                            )
                                            cached = constrained_edge_cache.get(key)
                                            if cached is not None:
                                                return cached
                                            if not constrained_budget_available():
                                                return False
                                            constrained_edge_checks += 1
                                            edge_diagnostics: dict[str, object] = {}
                                            edge_guard_reason = (
                                                guarded_push_approach_edge_reason(
                                                    mujoco,
                                                    model,
                                                    start_q,
                                                    goal_q,
                                                    blocker,
                                                    target_points=route_target_points,
                                                    target_occupancy=route_target_occupancy,
                                                    clutter=route_clutter,
                                                    contact_mode=contact_profile,
                                                    planned_contact_q=waypoints[2],
                                                    group_member_count=len(push_group),
                                                    diagnostics=edge_diagnostics,
                                                )
                                            )
                                            safe = edge_guard_reason is None
                                            if not safe:
                                                note_target_rejection(
                                                    edge,
                                                    "constrained_route_edge",
                                                    edge_diagnostics,
                                                    approach_gap=float(gap),
                                                    approach_lift=float(approach_lift),
                                                    theta_deg=int(deg),
                                                    ik_seed_index=int(seed_index),
                                                    contact_mode=str(contact_profile),
                                                )
                                                note_platform_rejection(
                                                    edge,
                                                    "constrained_route_edge",
                                                    edge_diagnostics,
                                                    approach_gap=float(gap),
                                                    approach_lift=float(approach_lift),
                                                    theta_deg=int(deg),
                                                    ik_seed_index=int(seed_index),
                                                    contact_mode=str(contact_profile),
                                                )
                                            constrained_edge_cache[key] = safe
                                            return safe

                                        constrained_route = (
                                            constrained_joint_planner.plan_bounded_joint_route(
                                                model,
                                                seed_q,
                                                (waypoints[1],),
                                                constrained_edge_is_safe,
                                                max_nodes=int(
                                                    getattr(
                                                        cfg,
                                                        "CLUTTER_PUSH_CONSTRAINED_APPROACH_MAX_NODES",
                                                        120,
                                                    )
                                                ),
                                                max_step=float(
                                                    getattr(
                                                        cfg,
                                                        "CLUTTER_PUSH_CONSTRAINED_APPROACH_MAX_STEP",
                                                        0.20,
                                                    )
                                                ),
                                                direct_only=bool(
                                                    _constrained_direct_sweep
                                                ),
                                            )
                                        )
                                        if constrained_route is None:
                                            if (
                                                _constrained_direct_sweep
                                                and constrained_budget_reason is None
                                            ):
                                                constrained_direct_deferred += 1
                                                best_edge_reason = (
                                                    "constrained_route_deferred_for_fair_sweep"
                                                )
                                                note_rejection(edge, best_edge_reason)
                                                continue
                                            best_edge_reason = (
                                                "approach_planning_budget_exhausted:"
                                                f"{constrained_budget_reason}"
                                                if constrained_budget_reason
                                                else "constrained_route_unavailable"
                                            )
                                            note_rejection(
                                                edge,
                                                best_edge_reason,
                                            )
                                            continue
                                        route_qposes = constrained_route.qposes
                                        # The global planner ends at the last
                                        # collision-free precontact state. The
                                        # existing guarded controller owns the
                                        # final local contact transition.
                                        # 全局规划结束于最后一个无碰预接触状态；
                                        # 最后的局部接触过渡由既有低速守卫控制器负责。
                                        route_pre = (
                                            route_qposes[-1]
                                            if len(route_qposes) >= 1
                                            else np.asarray(seed_q, dtype=np.float64)
                                        )
                                        route_above = (
                                            route_qposes[-2]
                                            if len(route_qposes) >= 2
                                            else np.asarray(seed_q, dtype=np.float64)
                                        )
                                        transit_waypoints = tuple(
                                            np.asarray(q, dtype=np.float64).copy()
                                            for q in route_qposes[1:-2]
                                        )
                                        transit_errors = tuple(
                                            0.0 for _ in transit_waypoints
                                        )
                                        waypoints = [
                                            np.asarray(
                                                route_above,
                                                dtype=np.float64,
                                            ).copy(),
                                            np.asarray(
                                                route_pre,
                                                dtype=np.float64,
                                            ).copy(),
                                            np.asarray(
                                                waypoints[2],
                                                dtype=np.float64,
                                            ).copy(),
                                            *waypoints[3:],
                                        ]
                                        errors = (
                                            0.0,
                                            0.0,
                                            *tuple(float(value) for value in errors[2:]),
                                        )
                                        edge_record = best_ik_by_edge.get(edge)
                                        if edge_record is not None:
                                            edge_record.update(
                                                {
                                                    "constrained_route_direct": bool(
                                                        constrained_route.direct
                                                    ),
                                                    "constrained_route_nodes": len(
                                                        constrained_route.qposes
                                                    ),
                                                    "constrained_route_explored_nodes": int(
                                                        constrained_route.explored_nodes
                                                    ),
                                                    "constrained_route_cost": float(
                                                        constrained_route.route_cost
                                                    ),
                                                    "terminal_contact_error": float(
                                                        errors[2]
                                                    ),
                                                }
                                            )
                                    geometry_diagnostics: dict[str, object] = {}
                                    geometry_reason = push_geometry_path_reason(
                                        mujoco,
                                        model,
                                        blocker,
                                        waypoints,
                                        contact,
                                        end,
                                        target_points=route_target_points,
                                        target_occupancy=route_target_occupancy,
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
                                        moving_root_graze_tolerance=(
                                            moving_root_shove_graze_tolerance(
                                                contact_profile,
                                                len(push_group),
                                            )
                                        ),
                                        allow_postcontact_root_contact=(
                                            postcontact_root_contact_allowed(
                                                contact_profile,
                                                len(push_group),
                                            )
                                        ),
                                        ignore_postcontact_pad_proxy_contact=(
                                            postcontact_pad_proxy_contact_ignored(
                                                contact_profile,
                                                len(push_group),
                                            )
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
                                        require_pre_orientation=(
                                            high_approach_mode
                                            not in {
                                                "contact_overhead",
                                                "constrained_region",
                                            }
                                        ),
                                        require_low_precontact_free_run=(
                                            high_approach_mode != "contact_overhead"
                                        ),
                                        clutter=route_clutter,
                                        moving_blockers=tuple(push_group),
                                        retreat_waypoints=(
                                            tuple(endpoint_unload_waypoints)
                                            + tuple(reversed(transit_waypoints))
                                            + (np.asarray(eval_shapes.HOME, dtype=float),)
                                            if endpoint_unload_waypoints
                                            else (
                                                waypoints[2],
                                                waypoints[1],
                                                waypoints[0],
                                                *tuple(reversed(transit_waypoints)),
                                                np.asarray(eval_shapes.HOME, dtype=float),
                                            )
                                        ),
                                        diagnostics=geometry_diagnostics,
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
                                            route_target_points,
                                            contact_mode=contact_profile,
                                            target_occupancy=route_target_occupancy,
                                            diagnostics=geometry_diagnostics,
                                        )
                                    if geometry_reason is not None:
                                        note_target_rejection(
                                            edge,
                                            "complete_push_path",
                                            geometry_diagnostics,
                                            approach_gap=float(gap),
                                            approach_lift=float(approach_lift),
                                            theta_deg=int(deg),
                                            ik_seed_index=int(seed_index),
                                            contact_mode=str(contact_profile),
                                        )
                                        note_platform_rejection(
                                            edge,
                                            "complete_push_path",
                                            geometry_diagnostics,
                                            approach_gap=float(gap),
                                            approach_lift=float(approach_lift),
                                            theta_deg=int(deg),
                                            ik_seed_index=int(seed_index),
                                            contact_mode=str(contact_profile),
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
                                                "high_approach_mode": high_approach_mode,
                                                "approach_lift": float(approach_lift),
                                                "theta_deg": int(deg),
                                                "ik_seed_index": int(seed_index),
                                                "ik_seed_wrist_roll": float(
                                                    ik_seed[4]
                                                ),
                                                "solution_wrist_roll": float(
                                                    waypoints[-1][4]
                                                ),
                                                "jaw_side_sign": jaw_side_sign,
                                                "max_ik_error": float(max_err),
                                                "raw_max_ik_error": float(
                                                    raw_max_err
                                                ),
                                                "staging_error": float(
                                                    staging_error
                                                ),
                                                "target_distance": float(target_distance),
                                                "geometry_reason": geometry_reason,
                                                "geometry_diagnostics": dict(
                                                    geometry_diagnostics
                                                ),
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
                                    observed_clearance = (
                                        observed_push_posture_clearance(
                                            mujoco,
                                            model,
                                            (
                                                np.asarray(
                                                    waypoints[1],
                                                    dtype=np.float64,
                                                ),
                                                np.asarray(
                                                    waypoints[2],
                                                    dtype=np.float64,
                                                ),
                                            ),
                                            target_points,
                                            clutter,
                                            blocker.name,
                                            contact_profile,
                                        )
                                    )
                                    candidate = _LocalClearCandidate(
                                        max_ik_error=max_err,
                                        observed_clearance=observed_clearance,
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
                                        contact_height=float(direction_pz),
                                        endpoint_unload_waypoints=tuple(
                                            np.asarray(q, dtype=np.float64).copy()
                                            for q in endpoint_unload_waypoints
                                        ),
                                        endpoint_unload_waypoint_errors=tuple(
                                            float(error)
                                            for error in endpoint_unload_errors
                                        ),
                                        ik_seed_index=int(seed_index),
                                        ik_seed_wrist_roll=float(ik_seed[4]),
                                        solution_wrist_roll=float(
                                            waypoints[-1][4]
                                        ),
                                        high_approach_mode=high_approach_mode,
                                    )
                                    if incremental:
                                        incremental_candidates.append(candidate)
                                    else:
                                        full_candidates.append(candidate)
                                    if contact_profile in {"fixed_pad", "fixed_finger"}:
                                        # Evaluate every free-roll seed for this
                                        # geometry, then rank the already-safe
                                        # postures by observed clearance.
                                        # 当前几何下继续检查所有自由滚转初值，
                                        # 再在全部通过安全守卫的姿态中按观测净空排序。
                                        fixed_pad_roll_candidate_found = True
                                        best_edge_reason = "fixed_pad_roll_search"
                                    else:
                                        best_edge_reason = ""
                                        break
                                if not best_edge_reason:
                                    break
                            if fixed_pad_roll_candidate_found:
                                best_edge_reason = ""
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
        if _constrained_direct_sweep and constrained_direct_deferred > 0:
            # First give every IK-feasible goal its inexpensive direct-edge
            # check. Only if none succeeds do we replay the deterministic
            # candidates with the original bounded detour search enabled.
            # 先让每个通过 IK 的目标获得一次低成本直达边检查；
            # 确认全部不可直达后，才重放同一批候选并启用原有绕行搜索。
            detour_diagnostics: dict[str, object] = {}
            detour_plan = plan_local_clear_push(
                mujoco,
                model,
                blocker,
                target_points,
                seed_q,
                clutter=clutter,
                target_keepout=target_keepout,
                grasp_clearance=clear_gap,
                engage_xy=engage_xy,
                jaw_axis=jaw_axis,
                avoid_clutter=avoid_clutter,
                exclude_edges=exclude_edges,
                diagnostics=detour_diagnostics,
                allow_conservative_uncertain=allow_conservative_uncertain,
                group_members=group_members,
                position_only_approach=position_only_approach,
                geometry_refinement_completed=geometry_refinement_completed,
                grasp_corridor_clear=grasp_corridor_clear,
                _fixed_pad_contact_height_override=(
                    _fixed_pad_contact_height_override
                ),
                _contact_mode_override=_contact_mode_override,
                _constrained_direct_sweep=False,
                risk_mode=risk_mode,
            )
            if diagnostics is not None:
                diagnostics.update(detour_diagnostics)
                diagnostics["constrained_direct_sweep"] = {
                    "checked_candidates": int(constrained_direct_deferred),
                    "direct_solution": False,
                    "fallback": "bounded_detour_replay",
                }
            return detour_plan
        low_observation_margin = any(
            counts.get("observation_margin_requires_refinement", 0) > 0
            for counts in rejection_counts.values()
        )
        request_geometry_refinement = bool(
            low_observation_margin and not geometry_refinement_completed
        )
        root_rejection_details = {
            "reason": (
                "blocker_geometry_refinement_required"
                if request_geometry_refinement
                else "no_face_first_direction"
                if straight_push_only and not directions
                else "workspace_exit_unavailable"
                if workspace_enabled
                and directions
                and all(
                    required is None
                    for required in required_by_direction.values()
                )
                else "no_safe_push_candidate"
            ),
            "candidate_directions": len(directions),
            "direction_generation": direction_generation_diagnostics,
            "tested_ik_configurations": int(tested_ik_configurations),
            "ik_budget_policy": "per_direction_fair_cap",
            "max_ik_per_direction": int(max_ik_per_direction),
            "ik_attempts_by_direction": {
                f"local_{index}": int(count)
                for index, count in sorted(direction_ik_counts.items())
            },
            "risk_mode": bool(risk_mode),
            "excluded_edges": sorted(excluded),
            "blocked_edges": dict(blocked_edges),
            "direction_details": direction_diagnostics,
            "rejection_counts": rejection_counts,
            "feasible_ik_attempts": feasible_ik_attempts,
            "best_ik_by_edge": best_ik_by_edge,
            "platform_rejection_summary": platform_rejection_summary(),
            "platform_rejection_samples": platform_rejection_samples,
            "target_rejection_summary": target_rejection_summary(),
            "target_rejection_samples": target_rejection_samples,
            "constrained_approach_edge_checks": int(constrained_edge_checks),
            "constrained_approach_budget_reason": constrained_budget_reason,
            "force_geometry_refinement": request_geometry_refinement,
            "geometry_refinement_trigger": (
                "push_route_observation_margin"
                if request_geometry_refinement
                else None
            ),
            "geometry_refinement_completed": bool(
                geometry_refinement_completed
            ),
        }
        if request_geometry_refinement:
            if diagnostics is not None:
                diagnostics.update(
                    {
                        "blocker": blocker.name,
                        **root_rejection_details,
                    }
                )
            return None
        adaptive_fallback_allowed = (
            bool(
                getattr(
                    cfg,
                    "CLUTTER_PUSH_ADAPTIVE_LOW_PAD_FEASIBILITY_FALLBACK",
                    True,
                )
            )
            and bool(getattr(cfg, "CLUTTER_PUSH_ADAPTIVE_LOW_PAD_HEIGHT", False))
            and contact_profile in {"fixed_pad", "fixed_finger"}
            and len(push_group) == 1
            and not conservative_proxy_used
            and _fixed_pad_contact_height_override is None
            and any(
                adaptive_fixed_pad_contact_height(
                    blocker,
                    direction,
                    estimated_height,
                    pz,
                )
                < float(pz) - 1e-6
                for direction in directions
            )
        )
        if adaptive_fallback_allowed:
            fallback_diagnostics: dict[str, object] = {}
            fallback_plan = plan_local_clear_push(
                mujoco,
                model,
                blocker,
                target_points,
                seed_q,
                clutter=clutter,
                target_keepout=target_keepout,
                grasp_clearance=clear_gap,
                engage_xy=engage_xy,
                jaw_axis=jaw_axis,
                avoid_clutter=avoid_clutter,
                exclude_edges=exclude_edges,
                diagnostics=fallback_diagnostics,
                allow_conservative_uncertain=False,
                group_members=group_members,
                position_only_approach=position_only_approach,
                geometry_refinement_completed=geometry_refinement_completed,
                grasp_corridor_clear=grasp_corridor_clear,
                _fixed_pad_contact_height_override=float(pz),
                _contact_mode_override=_contact_mode_override,
                # A lower contact height creates a fresh goal set. Give that
                # set its own fair direct sweep even when this fallback was
                # reached from the higher set's detour replay.
                # 低位接触高度会生成一组新目标；即使它来自
                # 高位候选的绕行回放，也必须重新获得公平直达检查。
                _constrained_direct_sweep=True,
                risk_mode=risk_mode,
            )
            if diagnostics is not None:
                diagnostics.update(fallback_diagnostics)
                diagnostics["adaptive_low_height_fallback"] = True
                diagnostics["adaptive_low_rejection_counts"] = rejection_counts
                diagnostics["adaptive_low_best_ik_by_edge"] = best_ik_by_edge
            return fallback_plan
        if diagnostics is not None:
            diagnostics.update(
                {
                    "blocker": blocker.name,
                    **root_rejection_details,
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
    pz = float(selected.contact_height)
    endpoint_unload_waypoints = selected.endpoint_unload_waypoints
    endpoint_unload_errors = selected.endpoint_unload_waypoint_errors
    selected_ik_seed_index = selected.ik_seed_index
    selected_ik_seed_wrist_roll = selected.ik_seed_wrist_roll
    selected_solution_wrist_roll = selected.solution_wrist_roll
    selected_high_approach_mode = selected.high_approach_mode
    selected_observed_clearance = selected.observed_clearance
    root_precontact = auxiliary_root_precontact_risk(
        mujoco,
        model,
        blocker,
        np.asarray(planned_waypoints[1], dtype=np.float64),
        np.asarray(planned_waypoints[2], dtype=np.float64),
        contact_mode,
        len(push_group),
    )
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
                "direction_generation": direction_generation_diagnostics,
                "tested_ik_configurations": int(tested_ik_configurations),
                "ik_budget_policy": "per_direction_fair_cap",
                "max_ik_per_direction": int(max_ik_per_direction),
                "ik_attempts_by_direction": {
                    f"local_{index}": int(count)
                    for index, count in sorted(direction_ik_counts.items())
                },
                "risk_mode": bool(risk_mode),
                "excluded_edges": sorted(excluded),
                "selected_edge": edge,
                "blocked_edges": dict(blocked_summary),
                "direction_details": direction_diagnostics,
                "rejection_counts": rejection_counts,
                "feasible_ik_attempts": feasible_ik_attempts,
                "best_ik_by_edge": best_ik_by_edge,
                "platform_rejection_summary": platform_rejection_summary(),
                "platform_rejection_samples": platform_rejection_samples,
                "target_rejection_summary": target_rejection_summary(),
                "target_rejection_samples": target_rejection_samples,
                "constrained_approach_edge_checks": int(constrained_edge_checks),
                "constrained_approach_budget_reason": constrained_budget_reason,
                "constrained_direct_sweep": {
                    "enabled": bool(_constrained_direct_sweep),
                    "checked_candidates": int(
                        constrained_direct_deferred
                        + int(bool(_constrained_direct_sweep))
                    ),
                    "direct_solution": bool(_constrained_direct_sweep),
                    "fallback": None,
                },
                "contact_site": _push_position_site_name(model, contact_mode),
                "contact_mode": contact_mode,
                "ik_seed_index": int(selected_ik_seed_index),
                "ik_seed_wrist_roll": float(selected_ik_seed_wrist_roll),
                "solution_wrist_roll": float(selected_solution_wrist_roll),
                "observed_posture_clearance": float(
                    selected_observed_clearance
                ),
                "auxiliary_root_precontact_risk": bool(
                    root_precontact["risk"]
                ),
                "root_first_contact_fraction": root_precontact[
                    "root_first_contact_fraction"
                ],
                "pad_first_contact_fraction": root_precontact[
                    "pad_first_contact_fraction"
                ],
                "root_contact_lead_fraction": root_precontact[
                    "root_contact_lead_fraction"
                ],
                "root_precontact_diagnostics": root_precontact,
                "high_approach_mode": selected_high_approach_mode,
                "transit_waypoints": len(planned_transit_waypoints),
                "transit_waypoint_errors": list(planned_transit_errors),
                "endpoint_unload_waypoints": len(endpoint_unload_waypoints),
                "endpoint_unload_waypoint_errors": list(endpoint_unload_errors),
                "contact_height": float(pz),
                "contact_height_above_support": float(pz - PLAT_TOP),
                "support_half_width": float(
                    blocker_support_half_width(blocker, direction)
                ),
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
        strategy=(
            "grasp_corridor_clear"
            if grasp_corridor_clear
            else "adjacent_group_clear"
            if len(push_group) > 1
            else "local_clear"
        ),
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
        support_half_width=float(
            blocker_support_half_width(blocker, direction)
        ),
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
        high_approach_mode=selected_high_approach_mode,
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
        ik_seed_index=int(selected_ik_seed_index),
        ik_seed_wrist_roll=float(selected_ik_seed_wrist_roll),
        solution_wrist_roll=float(selected_solution_wrist_roll),
        risk_mode=bool(risk_mode),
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


def push_sweep_avoids_search_shadows(
    blocker: ClutterAABB,
    direction: np.ndarray,
    shove_distance: float,
    hypotheses: list[dict[str, object]],
) -> bool:
    """Check the full translated blocker OBB against oriented target shadows.

    Inputs / 输入:
        ``blocker`` is the RGB-D-derived obstacle OBB; ``direction`` and
        ``shove_distance`` define its planned planar translation; ``hypotheses``
        are the oriented shadow cells generated from observed occluders.
        ``blocker`` 是 RGB-D 估计的障碍 OBB；``direction`` 和
        ``shove_distance`` 定义平面平移；``hypotheses`` 是观测生成的定向阴影单元。
    Output / 输出:
        ``True`` only when the continuously swept OBB avoids every possible
        target-shadow cell. This permits safe lateral face pushes while still
        rejecting motion that actually enters a hidden-target region.
        仅当连续扫掠 OBB 避开所有目标可能阴影时返回 ``True``。
        因此可放行安全的侧向正推，仍拒绝真正进入隐藏目标区的路线。
    Side effects / 副作用:
        None. The test uses observation-derived geometry only.
        无；仅使用观测几何。
    """

    dv = _unit(direction)
    distance = max(float(shove_distance), 0.0)
    if dv is None or distance <= 0.0:
        return False
    occupancy = blocker.occupancy
    if occupancy is not None:
        blocker_center = np.asarray(occupancy.obb_center_xy, dtype=np.float64).reshape(2)
        blocker_axes = np.asarray(occupancy.obb_axes_xy, dtype=np.float64).reshape(2, 2)
        blocker_half = np.asarray(occupancy.obb_half_xy, dtype=np.float64).reshape(2)
    else:
        blocker_min = np.asarray(blocker.mins, dtype=np.float64).reshape(3)
        blocker_max = np.asarray(blocker.maxs, dtype=np.float64).reshape(3)
        blocker_center = 0.5 * (blocker_min[:2] + blocker_max[:2])
        blocker_axes = np.eye(2, dtype=np.float64)
        blocker_half = 0.5 * np.maximum(blocker_max[:2] - blocker_min[:2], 0.0)
    margin = max(float(getattr(cfg, "CLUTTER_PUSH_TARGET_GEOMETRY_MARGIN", 0.001)), 0.0)

    for hypothesis in hypotheses:
        away = _unit(np.asarray(hypothesis.get("away_direction"), dtype=np.float64))
        tangent = _unit(np.asarray(hypothesis.get("tangent_direction"), dtype=np.float64))
        shadow_center_3d = np.asarray(hypothesis.get("center"), dtype=np.float64)
        near = float(hypothesis.get("shadow_near", np.nan))
        far = float(hypothesis.get("shadow_far", np.nan))
        tangent_half = float(hypothesis.get("tangent_half_extent", np.nan))
        if (
            away is None
            or tangent is None
            or shadow_center_3d.shape != (3,)
            or not np.all(np.isfinite(shadow_center_3d))
            or not np.isfinite(near)
            or not np.isfinite(far)
            or not np.isfinite(tangent_half)
            or far <= near
        ):
            return False
        shadow_center = shadow_center_3d[:2]
        shadow_axes = np.column_stack((away, tangent))
        shadow_half = np.array(
            [0.5 * (far - near), 0.56 * (tangent_half + 0.030)],
            dtype=np.float64,
        )

        # Continuous separating-axis intervals give the exact collision result
        # for one translating OBB and one stationary OBB without path sampling.
        # 连续分离轴时间区间可精确检查平移 OBB，无需对路径逐点采样。
        overlap_start = 0.0
        overlap_end = distance
        relative_center = blocker_center - shadow_center
        for raw_axis in (
            blocker_axes[:, 0],
            blocker_axes[:, 1],
            shadow_axes[:, 0],
            shadow_axes[:, 1],
        ):
            axis = _unit(raw_axis)
            if axis is None:
                return False
            blocker_radius = float(np.sum(np.abs(blocker_axes.T @ axis) * blocker_half))
            shadow_radius = float(np.sum(np.abs(shadow_axes.T @ axis) * shadow_half))
            overlap_limit = blocker_radius + shadow_radius + margin
            initial_projection = float(relative_center @ axis)
            projected_speed = float(dv @ axis)
            if abs(projected_speed) <= 1e-12:
                if abs(initial_projection) > overlap_limit:
                    overlap_start = 1.0
                    overlap_end = 0.0
                    break
                continue
            first = (-overlap_limit - initial_projection) / projected_speed
            second = (overlap_limit - initial_projection) / projected_speed
            axis_start, axis_end = sorted((float(first), float(second)))
            overlap_start = max(overlap_start, axis_start)
            overlap_end = min(overlap_end, axis_end)
            if overlap_start > overlap_end:
                break
        if overlap_start <= overlap_end:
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
    _contact_mode_override: str | None = None,
    risk_mode: bool = False,
    geometry_refinement_completed: bool = False,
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
        _contact_mode_override: internal single-mode adapter used by the joint
            root/pad selector. Public callers must leave it unset so both
            contact geometries can be planned and compared uniformly. / 联合
            爪根/爪尖选择器使用的内部单模式参数；外部调用者必须留空。
        risk_mode: explicit second-tier fallback. It keeps IK and platform
            containment while relaxing shadow and neighbouring-object
            clearance. / 显式第二层回退；保留 IK 与平台范围，放宽阴影和
            邻近物体净空。
        geometry_refinement_completed: sufficient targeted RGB-D refinement
            already completed in this scene epoch. Suppresses duplicate rescan
            requests, never platform or collision rejection. / 本场景中已完成
            且充分的定向补扫；仅抑制重复申请，不放宽平台或碰撞检查。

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

    conservative_proxy_used = bool(
        allow_conservative_uncertain
        and _is_complete_conservative_push_proxy(blocker)
    )
    ready, readiness_reason = blocker_push_readiness(blocker)
    if conservative_proxy_used:
        # Joint root/pad selection recursively re-enters this planner with the
        # already validated proxy. Preserve the conservative-mode semantics
        # instead of treating its intentionally absent occupancy as data loss.
        # 爪根/爪尖联合选择会用已验证代理递归进入本规划器；
        # 代理中有意缺少的 occupancy 不得被误判为数据丢失。
        ready = True
        readiness_reason = "prevalidated_conservative_raw_bounds"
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
    straight_push_only = bool(
        getattr(cfg, "CLUTTER_STRAIGHT_PUSH_ONLY", False)
    )
    if straight_push_only:
        directions = straight_reveal_direction_candidates(blocker, away)
        if transfer_direction is not None:
            directions = [
                direction
                for direction in directions
                if _group_direction_is_transmissive(
                    direction,
                    blocker,
                    push_group,
                )
            ]
    else:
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
    preferred_contact_profile = scale_aware_push_contact_mode(
        blocker,
        len(push_group),
        estimated_height,
    )
    if (
        _contact_mode_override is None
        and len(joint_push_contact_modes(preferred_contact_profile, len(push_group))) > 1
    ):
        def plan_contact_mode(
            mode: str,
            mode_diagnostics: dict[str, object],
        ) -> PushPlan | None:
            """Run the complete reveal planner for one pusher geometry.

            使用一种受力几何运行完整揭露推动规划，并返回独立诊断。
            """

            return plan_target_reveal_push(
                mujoco,
                model,
                blocker,
                seed_q,
                search_hypotheses,
                clutter=clutter,
                avoid_clutter=avoid_clutter,
                diagnostics=mode_diagnostics,
                allow_conservative_uncertain=allow_conservative_uncertain,
                group_members=group_members,
                _contact_mode_override=mode,
                risk_mode=risk_mode,
                geometry_refinement_completed=geometry_refinement_completed,
            )

        return select_joint_push_contact_plan(
            plan_contact_mode,
            preferred_contact_profile,
            len(push_group),
            estimated_height,
            seed_q,
            diagnostics,
        )
    contact_profile = (
        str(_contact_mode_override)
        if str(_contact_mode_override) in {"fixed_pad", "fixed_finger", "fixed_root"}
        else preferred_contact_profile
    )

    if contact_profile == "fixed_root":
        voxel = (
            float(blocker.occupancy.voxel_size)
            if blocker.occupancy is not None
            else float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004))
        )
        root_floor = float(
            PLAT_TOP
            + float(
                getattr(
                    cfg,
                    "CLUTTER_PUSH_ROOT_MIN_HEIGHT_ABOVE_SUPPORT",
                    0.068,
                )
            )
        )
        root_ceiling = float(PLAT_TOP + max(estimated_height - voxel, 0.0))
        if root_floor > root_ceiling:
            root_details = {
                "reason": "root_contact_surface_too_short",
                "contact_mode": contact_profile,
                "root_min_height": root_floor,
                "observed_top_height": root_ceiling,
            }
            if diagnostics is not None:
                diagnostics.update(
                    {
                        "blocker": blocker.name,
                        **root_details,
                    }
                )
            return None
        contact_heights = [
            float(np.clip(height, root_floor, root_ceiling))
            for height in contact_heights
        ]
    configured_height_fractions = tuple(
        float(value)
        for value in getattr(cfg, "BLOCKER_REVEAL_CONTACT_HEIGHT_FRACTIONS", (0.50, 0.35, 0.65))
    )
    height_by_fraction = {
        fraction: contact_heights[min(index, len(contact_heights) - 1)]
        for index, fraction in enumerate(configured_height_fractions)
    }
    ik_seeds = (
        fixed_root_roll_seed_candidates(model, seed_q)
        if contact_profile == "fixed_root" and len(push_group) == 1
        else fixed_pad_roll_seed_candidates(model, seed_q)
        if contact_profile in {"fixed_pad", "fixed_finger"} and len(push_group) == 1
        else push_ik_seed_candidates(model, seed_q)
    )
    variants = _reveal_search_variants(
        model,
        seed_q,
        seed_count=len(ik_seeds),
    )
    high_approach_modes = tuple(
        str(value)
        for value in getattr(
            cfg,
            "BLOCKER_REVEAL_HIGH_APPROACH_MODES",
            ("push_aligned", "position_only"),
        )
        if str(value) in {"push_aligned", "position_only"}
    ) or ("position_only",)
    max_ik_configurations = int(getattr(cfg, "BLOCKER_REVEAL_MAX_IK_CONFIGURATIONS", 192))
    max_ik_per_direction = min(
        max_ik_configurations,
        max(1, int(getattr(cfg, "CLUTTER_PUSH_MAX_IK_PER_DIRECTION", 24))),
    )
    max_feasible = int(getattr(cfg, "BLOCKER_REVEAL_MAX_FEASIBLE_CANDIDATES", 8))
    grip_target = _push_grip_target(contact_profile)
    tested_ik_configurations = 0
    direction_ik_counts: dict[int, int] = {
        int(index): 0 for index in range(len(directions))
    }
    blocked_edges: dict[str, str] = {}
    rejection_counts: dict[str, dict[str, int]] = {}
    platform_gates: dict[str, dict[str, object]] = {}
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
                if len(candidates) >= max_feasible:
                    break
                edge = f"reveal_{direction_index}"
                translation = dv * shove
                platform_gate = push_platform_safety_gate(push_group, translation)
                platform_gates[edge] = {
                    "shove_distance": float(shove),
                    **platform_gate,
                }
                if not bool(platform_gate["nominal_ok"]):
                    reject(edge, "platform_keepout")
                    continue
                if not risk_mode and not bool(platform_gate["envelope_ok"]):
                    reject(edge, "observation_margin_requires_refinement")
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
                contact = _pad_contact_target(
                    surface_contact,
                    dv,
                    contact_profile,
                )
                end = contact + dv * _commanded_pad_travel(
                    shove,
                    contact_profile,
                )
                if (
                    not risk_mode
                    and not push_sweep_avoids_search_shadows(
                        blocker,
                        dv,
                        shove,
                        relevant,
                    )
                ):
                    reject(edge, "possible_target_shadow")
                    continue
                pz = float(height_by_fraction.get(float(height_fraction), contact_heights[0]))
                if (
                    contact_profile in {"fixed_pad", "fixed_finger"}
                    and len(push_group) == 1
                    and not conservative_proxy_used
                ):
                    pz = adaptive_fixed_pad_contact_height(
                        blocker,
                        dv,
                        estimated_height,
                        pz,
                    )
                pre = contact - dv * float(gap)
                corridor = _push_corridor(blocker, pre, contact, end, pz, radius)
                if avoid_clutter and not risk_mode:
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
                for high_approach_mode in high_approach_modes:
                    if (
                        direction_ik_counts[direction_index]
                        >= max_ik_per_direction
                        or len(candidates) >= max_feasible
                    ):
                        break
                    direction_ik_counts[direction_index] += 1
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
                        grip_target=grip_target,
                        contact_mode=contact_profile,
                        high_approach_mode=high_approach_mode,
                    )
                    max_error = max(float(error) for error in errors)
                    if max_error > float(cfg.CLUTTER_PUSH_IK_MAX_ERR):
                        reject(edge, f"ik_unreachable:{high_approach_mode}")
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
                        moving_root_graze_tolerance=(
                            moving_root_shove_graze_tolerance(
                                contact_profile,
                                len(push_group),
                            )
                        ),
                        allow_postcontact_root_contact=(
                            postcontact_root_contact_allowed(
                                contact_profile,
                                len(push_group),
                            )
                        ),
                        ignore_postcontact_pad_proxy_contact=(
                            postcontact_pad_proxy_contact_ignored(
                                contact_profile,
                                len(push_group),
                            )
                        ),
                        # ``seed_q`` is the verified scan anchor used by the
                        # executor. Include anchor -> above in the same
                        # whole-arm sweep check as the remaining push path.
                        # ``seed_q`` 是执行器实际使用的已验证扫描锚点；
                        # 将锚点到高位接近点的路径也纳入整机扫掠检查。
                        approach_start_q=seed_q,
                        contact_mode=contact_profile,
                        require_low_precontact_free_run=True,
                        clutter=([blocker] if risk_mode else clutter),
                        moving_blockers=tuple(push_group),
                        retreat_waypoints=(
                            waypoints[2],
                            waypoints[1],
                            waypoints[0],
                            # Execution returns to the same verified anchor,
                            # not necessarily HOME. Audit that exact route.
                            # 执行后返回同一已验证锚点，而不一定是 HOME。
                            np.asarray(seed_q, dtype=float),
                        ),
                    )
                    if geometry_reason is not None:
                        reject(
                            edge,
                            f"{geometry_reason}:{high_approach_mode}",
                        )
                        continue
                    observed_clearance = observed_push_posture_clearance(
                        mujoco,
                        model,
                        (
                            np.asarray(waypoints[1], dtype=np.float64),
                            np.asarray(waypoints[2], dtype=np.float64),
                        ),
                        None,
                        clutter,
                        blocker.name,
                        contact_profile,
                    )
                    joint_travel = float(
                        np.linalg.norm(
                            waypoints[0][:5]
                            - np.asarray(seed_q, dtype=np.float64)[:5]
                        )
                        + sum(
                            np.linalg.norm(current[:5] - previous[:5])
                            for previous, current in zip(
                                waypoints,
                                waypoints[1:],
                            )
                        )
                    )
                    reveal_score = float(
                        shove
                        * (
                            0.70 * max(0.0, -float(dv @ away))
                            + 0.30
                            * abs(
                                float(
                                    dv[0] * away[1]
                                    - dv[1] * away[0]
                                )
                            )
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
                            "ik_seed_wrist_roll": float(
                                ik_seeds[int(seed_index)][4]
                            ),
                            "solution_wrist_roll": float(waypoints[-1][4]),
                            "joint_travel": joint_travel,
                            "observed_clearance": float(observed_clearance),
                            "reveal_score": reveal_score,
                            "high_approach_mode": high_approach_mode,
                            "contact_mode": contact_profile,
                            "joint_waypoints": tuple(
                                np.asarray(q, dtype=np.float64).copy()
                                for q in waypoints
                            ),
                        }
                    )
            if len(candidates) >= max_feasible:
                break
        if candidates:
            break
    if not candidates:
        low_observation_margin = any(
            counts.get("observation_margin_requires_refinement", 0) > 0
            for counts in rejection_counts.values()
        )
        request_geometry_refinement = bool(
            low_observation_margin and not geometry_refinement_completed
        )
        root_rejection_details = {
            "reason": (
                "blocker_geometry_refinement_required"
                if request_geometry_refinement
                else "no_safe_reveal_push_candidate"
            ),
            "candidate_directions": len(directions),
            "tested_ik_configurations": tested_ik_configurations,
            "ik_budget_policy": "per_direction_fair_cap",
            "max_ik_per_direction": int(max_ik_per_direction),
            "ik_attempts_by_direction": {
                f"reveal_{index}": int(count)
                for index, count in sorted(direction_ik_counts.items())
            },
            "risk_mode": bool(risk_mode),
            "blocked_edges": dict(blocked_edges),
            "rejection_counts": rejection_counts,
            "platform_gates": platform_gates,
            "force_geometry_refinement": request_geometry_refinement,
            "geometry_refinement_trigger": (
                "push_route_observation_margin"
                if request_geometry_refinement
                else None
            ),
            "geometry_refinement_completed": bool(geometry_refinement_completed),
        }
        if diagnostics is not None:
            diagnostics.update(
                {
                    "blocker": blocker.name,
                    **root_rejection_details,
                }
            )
        return None

    candidates.sort(
        key=lambda item: (
            item["shove"],
            -item["reveal_score"],
            0 if item["high_approach_mode"] == "push_aligned" else 1,
            -item["observed_clearance"],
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
    root_precontact = auxiliary_root_precontact_risk(
        mujoco,
        model,
        blocker,
        np.asarray(selected["joint_waypoints"][1], dtype=np.float64),
        np.asarray(selected["joint_waypoints"][2], dtype=np.float64),
        str(selected["contact_mode"]),
        len(push_group),
    )
    if diagnostics is not None:
        diagnostics.update(
            {
                "blocker": blocker.name,
                "candidate_directions": len(directions),
                "tested_ik_configurations": tested_ik_configurations,
                "ik_budget_policy": "per_direction_fair_cap",
                "max_ik_per_direction": int(max_ik_per_direction),
                "ik_attempts_by_direction": {
                    f"reveal_{index}": int(count)
                    for index, count in sorted(direction_ik_counts.items())
                },
                "risk_mode": bool(risk_mode),
                "feasible_candidates": len(candidates),
                "selected_edge": edge,
                "blocked_edges": dict(blocked_edges),
                "rejection_counts": rejection_counts,
                "platform_gates": platform_gates,
                "contact_site": _push_position_site_name(
                    model,
                    contact_profile,
                ),
                "contact_mode": str(selected["contact_mode"]),
                "high_approach_mode": str(selected["high_approach_mode"]),
                "contact_height": float(pz),
                "contact_height_above_support": float(pz - PLAT_TOP),
                "support_half_width": float(
                    blocker_support_half_width(blocker, direction)
                ),
                "blocker_height_estimate": float(estimated_height),
                "lateral_offset": float(selected["lateral_offset"]),
                "ik_seed_index": int(selected["seed_index"]),
                "ik_seed_wrist_roll": float(
                    selected["ik_seed_wrist_roll"]
                ),
                "solution_wrist_roll": float(
                    selected["solution_wrist_roll"]
                ),
                "observed_posture_clearance": float(
                    selected["observed_clearance"]
                ),
                "auxiliary_root_precontact_risk": bool(
                    root_precontact["risk"]
                ),
                "root_first_contact_fraction": root_precontact[
                    "root_first_contact_fraction"
                ],
                "pad_first_contact_fraction": root_precontact[
                    "pad_first_contact_fraction"
                ],
                "root_contact_lead_fraction": root_precontact[
                    "root_contact_lead_fraction"
                ],
                "root_precontact_diagnostics": root_precontact,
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
        stop_projection=_push_stop_projection(
            model,
            end,
            direction,
            theta,
            contact_profile,
        ),
        contact_site=_push_position_site_name(model, contact_profile),
        blocker_height_estimate=float(estimated_height),
        support_half_width=float(
            blocker_support_half_width(blocker, direction)
        ),
        grip_target=grip_target,
        lateral_offset=float(selected["lateral_offset"]),
        pad_contact_gap=_push_contact_gap(contact_profile),
        lag_bound=lag_bound,
        lag_mode=lag_mode,
        group_members=group_names,
        direct_contact_blocker=blocker.name,
        joint_waypoints=tuple(selected["joint_waypoints"]),
        contact_mode=contact_profile,
        high_approach_mode=str(selected["high_approach_mode"]),
        ik_seed_index=int(selected["seed_index"]),
        ik_seed_wrist_roll=float(selected["ik_seed_wrist_roll"]),
        solution_wrist_roll=float(selected["solution_wrist_roll"]),
        risk_mode=bool(risk_mode),
    )
