"""Push clutter away from the target before grasping."""

from __future__ import annotations

from dataclasses import dataclass, field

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
    strategy: str = "edge_clear"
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
        return (self.contact, self.passive)

    @property
    def names(self) -> tuple[str, str]:
        return (self.contact.name, self.passive.name)


def push_progress_metrics(
    direction: np.ndarray,
    planned_distance: float,
    blocker_start: np.ndarray,
    blocker_current: np.ndarray,
    pad_start_projection: float | None,
    pad_current_projection: float,
) -> dict[str, float]:
    """Compute display-only push progress from an execution snapshot.

    Inputs are the planned XY direction/distance, the blocker's start/current
    world position, and fixed-pad projections. Blocker pose is simulator truth
    and must only be used for recording or offline audit, never planning.
    """

    push_dir = np.asarray(direction, dtype=float)[:2]
    push_dir /= np.linalg.norm(push_dir) + 1e-9
    delta = np.asarray(blocker_current, dtype=float) - np.asarray(blocker_start, dtype=float)
    along = float(delta[:2] @ push_dir)
    lateral_vector = delta[:2] - along * push_dir
    planned = max(float(planned_distance), 0.0)
    pad_advance = 0.0 if pad_start_projection is None else float(pad_current_projection - pad_start_projection)
    return {
        "planned_distance": planned,
        "actual_push_distance": along,
        "lateral_drift": float(np.linalg.norm(lateral_vector)),
        "vertical_drift": float(delta[2]),
        "remaining_distance": planned - along,
        "distance_error": along - planned,
        "completion_ratio": along / planned if planned > 1e-9 else 0.0,
        "pad_advance": pad_advance,
    }


@dataclass
class PushExecutionTelemetry:
    """Read-only live telemetry used by recordings and execution summaries.

    The class reads simulator blocker pose solely for video/audit output. None
    of its values are fed back into the push planner, path controller, or stop
    conditions.
    """

    model: object
    data: object
    plan: PushPlan
    blocker_geom_id: int
    base_overlay: object = None
    sample_callback: object = None
    phase: str = "planning"
    status: str = "running"
    stop_reason: str = "running"
    motion_state: str = "unobserved"
    force: float = 0.0
    force_peak: float = 0.0
    effort_max: float = 0.0
    effort_target: float | None = None
    pad_start_projection: float | None = None
    pad_advance_peak: float = 0.0

    def __post_init__(self) -> None:
        self.blocker_body_id = int(self.model.geom_bodyid[int(self.blocker_geom_id)])
        self.blocker_start = np.asarray(self.data.xpos[self.blocker_body_id], dtype=float).copy()
        self.site_id = int(self.model.site(self.plan.contact_site).id)
        direction = np.asarray(self.plan.direction, dtype=float)[:2]
        self.direction = direction / (np.linalg.norm(direction) + 1e-9)
        self.planned_distance = float(
            self.plan.shove_distance
            if self.plan.shove_distance is not None
            else np.linalg.norm(np.asarray(self.plan.end)[:2] - np.asarray(self.plan.contact)[:2])
        )

    def begin_phase(self, phase: str) -> None:
        if phase == self.phase:
            return
        self.phase = str(phase)
        if phase == "push" and self.pad_start_projection is None:
            self.pad_start_projection = self._pad_projection()

    def _pad_projection(self) -> float:
        site_xy = np.asarray(self.data.site_xpos[self.site_id], dtype=float)[:2]
        return float(site_xy @ self.direction)

    def metrics(self) -> dict[str, float]:
        metrics = push_progress_metrics(
            self.direction,
            self.planned_distance,
            self.blocker_start,
            np.asarray(self.data.xpos[self.blocker_body_id], dtype=float),
            self.pad_start_projection,
            self._pad_projection(),
        )
        if self.phase == "retreat":
            metrics["pad_advance"] = self.pad_advance_peak
        return metrics

    def observe(self, mujoco, phase: str) -> None:
        self.begin_phase(phase)
        self.force = float(felt_force(mujoco, self.model, self.data, self.blocker_geom_id))
        self.force_peak = max(self.force_peak, self.force)
        _, self.effort_max = motor_effort_proxy(self.data)
        self.pad_advance_peak = max(self.pad_advance_peak, self.metrics()["pad_advance"])
        if self.sample_callback is not None:
            self.sample_callback(self)

    def set_outcome(self, result: dict[str, object]) -> None:
        self.status = str(result.get("status", "unknown"))
        self.stop_reason = str(result.get("stop_reason", "path_complete"))
        self.motion_state = str(result.get("motion_state", self.motion_state))

    def status_lines(self) -> list[str]:
        metrics = self.metrics()
        return [
            f"PUSH TELEMETRY | phase={self.phase.upper()}",
            f"planned={1000.0 * metrics['planned_distance']:.1f} mm  pad={1000.0 * metrics['pad_advance']:.1f} mm",
            f"SIM measured={1000.0 * metrics['actual_push_distance']:.1f} mm  remain={1000.0 * metrics['remaining_distance']:.1f} mm",
            f"lateral={1000.0 * metrics['lateral_drift']:.1f} mm  vertical={1000.0 * metrics['vertical_drift']:.1f} mm",
            f"completion={100.0 * metrics['completion_ratio']:.1f}%  force={self.force:.2f}/{self.force_peak:.2f} N",
            (
                f"effort={self.effort_max:.2f}/{self.effort_target:.2f}  motion={self.motion_state}"
                if self.effort_target is not None
                else f"effort={self.effort_max:.2f}  motion={self.motion_state}"
            ),
            f"status={self.status}  stop={self.stop_reason}",
        ]

    def overlay(self) -> dict[str, object]:
        source = self.base_overlay() if callable(self.base_overlay) else self.base_overlay
        info = dict(eval_shapes._overlay_dict(source))
        info["stage"] = self.phase
        info["status_lines"] = [*info.get("status_lines", []), *self.status_lines()]
        return info

    def summary(self) -> dict[str, float | str]:
        metrics = self.metrics()
        return {
            **metrics,
            "telemetry_source": "mujoco_truth_offline_audit",
            "telemetry_phase": self.phase,
            "telemetry_force_peak": self.force_peak,
            "telemetry_pad_advance_peak": self.pad_advance_peak,
        }


def _target_xy(points: np.ndarray) -> np.ndarray | None:
    if len(points) < 3:
        return None
    pts = np.asarray(points, dtype=float)
    return np.median(pts[:, :2], axis=0)


def _target_aabb(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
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
    """Return a raw-bounds planning proxy for an uncertain observed blocker.

    中文：为多视角中心不一致的已观测障碍构建保守推动代理。
    代理使用全部分割 RGB-D 点的原始边界，不将不可靠的 PCA-OBB
    当作物体真实几何，也不读取 MuJoCo 物体位姿。

    Inputs / 输入:
        blocker: segmented obstacle with a non-empty observation occupancy.

    Outputs / 输出:
        A ``ClutterAABB`` whose planning bounds and points are the conservative
        raw observation envelope and whose occupancy is deliberately unset.

    Raises / 失败:
        ValueError when no observation occupancy or raw points are available.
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
    raw_voxels, _ = voxel_downsample(
        raw_points,
        float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004)),
    )
    return ClutterAABB(
        name=blocker.name,
        geom_id=blocker.geom_id,
        # Keep raw-envelope planning separate from the original uncertain OBB,
        # while retaining downsampled raw RGB-D points for robot-root guards.
        # 规划用 raw envelope，几何守卫仍使用原始 RGB-D 的体素点。
        points=raw_voxels,
        mins=raw_mins,
        maxs=raw_maxs,
        occupancy=None,
        raw_mins=raw_mins.copy(),
        raw_maxs=raw_maxs.copy(),
    )


def blocker_push_contact_height(blocker: ClutterAABB) -> tuple[float, float]:
    """Estimate a low side-contact height from support and observed top surface.

    The robust Z thickness can collapse to one voxel when only the top face is
    visible.  For supported clutter, the platform is a robot-known workspace
    surface, so the observed top and support plane provide a conservative height
    estimate without consulting MuJoCo body pose or geom size.

    Output:
        ``(contact_z, estimated_object_height)`` in world metres.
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
        return None, f"group_{reason}:{name}"
    return prepared, None


def _group_direction_is_transmissive(
    direction: np.ndarray,
    contact: ClutterAABB,
    members: list[ClutterAABB],
) -> bool:
    """Require the pusher to drive the contact member into the passive group."""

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
    return _unique_dirs(candidates, cosine_threshold=0.995)


def _translated_aabb_on_platform(blocker: ClutterAABB, translation_xy: np.ndarray, margin: float | None = None) -> bool:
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


def target_workspace_center(target_points: np.ndarray) -> np.ndarray | None:
    """Estimate the target centre from observation-derived planning points.

    Inputs / 输入:
        ``target_points`` is the visible or symmetrically completed target cloud.
        It must not contain simulator body-position truth.
        ``target_points`` 是可见或对称补全的目标点云，不得包含仿真物体位姿真值。

    Outputs / 输出:
        Robust 5/95-percentile box centre, or ``None`` for insufficient data.
        5/95 分位数包围盒中心；点云不足时返回 ``None``。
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


def _unit(vec: np.ndarray) -> np.ndarray | None:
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
    ab = b - a
    denom = float(ab @ ab)
    if denom <= 1e-12:
        return float(np.linalg.norm(point - a))
    t = max(0.0, min(1.0, float(((point - a) @ ab) / denom)))
    return float(np.linalg.norm(point - (a + t * ab)))


def _gf_for_fingertip(ft: np.ndarray, z: float, push_dir: np.ndarray, theta: float) -> np.ndarray:
    s = FINGER_OFFSET * np.sin(theta)
    return np.array([ft[0] + push_dir[0] * s, ft[1] + push_dir[1] * s, z], dtype=float)


def _push_position_site_name(model) -> str:
    """Return the site whose world position is controlled during a push."""

    requested = str(getattr(cfg, "CLUTTER_PUSH_CONTACT_SITE", "fixed_pad"))
    if getattr(cfg, "CLUTTER_PUSH_USE_FIXED_PAD_TCP", True):
        try:
            model.site(requested)
            return requested
        except KeyError:
            pass
    return "gripperframe"


def _push_position_target(
    model,
    fingertip_xy: np.ndarray,
    z: float,
    push_dir: np.ndarray,
    theta: float,
) -> np.ndarray:
    """Return the IK position target for the selected pushing contact site."""

    if _push_position_site_name(model) == "gripperframe":
        return _gf_for_fingertip(fingertip_xy, z, push_dir, theta)
    return np.array([fingertip_xy[0], fingertip_xy[1], z], dtype=float)


def _push_stop_projection(model, end: np.ndarray, direction: np.ndarray, theta: float) -> float:
    """Return the selected contact site's planned terminal projection."""

    if _push_position_site_name(model) == "gripperframe":
        end = end + direction * (FINGER_OFFSET * np.sin(theta))
    return float(np.dot(end, direction))


def _push_grip_target() -> float:
    """Return the configured jaw opening for pad-only pushing."""

    if not bool(getattr(cfg, "CLUTTER_PUSH_CENTERED_GRIP", True)):
        return float(getattr(cfg, "CLUTTER_PUSH_LEGACY_GRIP_TARGET", 0.60))
    return float(getattr(cfg, "CLUTTER_PUSH_GRIP_TARGET", PUSH_GRIP_CLOSED))


def _push_lateral_offsets(blocker: ClutterAABB, direction: np.ndarray) -> tuple[float, ...]:
    """Generate object-relative fixed-pad offsets across the upstream side.

    The centered option is tried first. Edge options place the pad just beyond
    the observed side extent so its face still overlaps the blocker while the
    thicker jaw roots remain outside the observed occupancy.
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


def _pad_contact_target(surface_xy: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Offset the pad-centre target upstream of an observed object surface."""

    gap = float(getattr(cfg, "CLUTTER_PUSH_PAD_CONTACT_GAP", 0.0))
    return np.asarray(surface_xy, dtype=float)[:2] - np.asarray(direction, dtype=float)[:2] * gap


def _commanded_pad_travel(object_travel: float) -> float:
    """Convert planned object travel into pad travel including free standoff."""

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
    return (
        ("+x", np.array([1.0, 0.0]), np.array([PLATFORM_X[1], center[1]])),
        ("-x", np.array([-1.0, 0.0]), np.array([PLATFORM_X[0], center[1]])),
        ("+y", np.array([0.0, 1.0]), np.array([center[0], PLATFORM_Y[1]])),
        ("-y", np.array([0.0, -1.0]), np.array([center[0], PLATFORM_Y[0]])),
    )


def _aabb_intersects(mins: np.ndarray, maxs: np.ndarray, region: tuple[np.ndarray, np.ndarray]) -> bool:
    region_min, region_max = region
    return bool(np.all(np.asarray(maxs) >= region_min) and np.all(np.asarray(mins) <= region_max))


def _push_corridor(
    blocker: ClutterAABB,
    pre: np.ndarray,
    contact: np.ndarray,
    end: np.ndarray,
    height: float,
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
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
) -> tuple[np.ndarray, float]:
    """Solve one push pose, optionally fixing the gripper's mirrored jaw side.

    ``jaw_side_sign`` is ``+1`` or ``-1`` relative to the push-perpendicular
    axis. ``None`` preserves the legacy nearest-side behavior.
    中文：``jaw_side_sign`` 显式选择夹爪横轴的两个镜像姿态；
    ``None`` 完全保留原有就近侧行为。
    """

    orientation_site_id = model.site("gripperframe").id
    position_site_id = model.site(_push_position_site_name(model)).id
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
    tx = np.sin(theta) * pd + np.cos(theta) * np.array([0.0, 0.0, -1.0])
    for _ in range(iters):
        scratch.qpos[:6] = q
        scratch.ctrl[:6] = q
        mujoco.mj_forward(model, scratch)
        ep = np.asarray(pos, dtype=float) - scratch.site_xpos[position_site_id]
        rot = scratch.site_xmat[orientation_site_id].reshape(3, 3)
        if jaw_side_sign is None:
            tz = perp if np.dot(rot[:, 2], perp) >= 0 else -perp
        else:
            tz = (1.0 if float(jaw_side_sign) >= 0.0 else -1.0) * perp
        er = 0.5 * (np.cross(rot[:, 0], tx) + np.cross(rot[:, 2], tz))
        if np.linalg.norm(ep) < 8e-4 and np.linalg.norm(er) < 0.03:
            break
        jp = np.zeros((3, model.nv))
        jr = np.zeros((3, model.nv))
        unused_rot = np.zeros((3, model.nv))
        unused_pos = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, scratch, jp, unused_rot, position_site_id)
        mujoco.mj_jacSite(model, scratch, unused_pos, jr, orientation_site_id)
        jac = np.vstack([jp[:, :6], w_rot * jr[:, :6]])
        err = np.concatenate([ep, w_rot * er])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + lam * np.eye(6), err)
        q = np.clip(q + dq, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
    scratch.qpos[:6] = q
    scratch.ctrl[:6] = q
    mujoco.mj_forward(model, scratch)
    q[5] = grip_target
    return q, float(np.linalg.norm(np.asarray(pos, dtype=float) - scratch.site_xpos[position_site_id]))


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
        err = np.asarray(pos, dtype=float) - scratch.site_xpos[site_id]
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
    return q, float(np.linalg.norm(np.asarray(pos, dtype=float) - scratch.site_xpos[site_id]))


def _tilt_for(mujoco, model, ft: np.ndarray, push_dir: np.ndarray, z: float, seed: np.ndarray) -> tuple[float, float]:
    best = (np.deg2rad(90.0), 1e9)
    for deg in (0, 15, 30, 45, 60, 75, 90):
        theta = np.deg2rad(deg)
        target = _push_position_target(model, ft, z, push_dir, theta)
        _, err = ik_push_pose(mujoco, model, target, push_dir, theta, seed)
        if err < 6e-3:
            return theta, err
        if err < best[1]:
            best = (theta, err)
    return best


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
) -> tuple[list[np.ndarray], tuple[float, float, float, float]]:
    """Solve IK for the complete push approach and contact path.

    Inputs:
        above_pre: 3D raised stand-off point behind the blocker.
        pre/contact/end: XY points for low stand-off, first contact, and push end.
        height/direction/theta: low push geometry.
        seed_q: current arm control seed.

    Output:
        Four joint waypoints [above_pre, pre, contact, end] and their position
        errors. The raised point is a real IK target, matching the 05/06 push
        pattern: route high behind the object, descend behind it, then sweep.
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
    )
    q_contact, err_contact = ik_push_pose(
        mujoco,
        model,
        _push_position_target(model, contact, height, direction, theta),
        direction,
        theta,
        q_pre,
        iters=iters,
        grip_target=grip_target,
        jaw_side_sign=jaw_side_sign,
    )
    q_end, err_end = ik_push_pose(
        mujoco,
        model,
        _push_position_target(model, end, height, direction, theta),
        direction,
        theta,
        q_contact,
        iters=iters,
        grip_target=grip_target,
        jaw_side_sign=jaw_side_sign,
    )
    return [q_above, q_pre, q_contact, q_end], (err_above, err_pre, err_contact, err_end)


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


def _push_forbidden_contact_geom_ids(model) -> set[int]:
    """Return gripper geoms that must never be the planned pushing surface."""

    names = set(
        getattr(
            cfg,
            "CLUTTER_PUSH_FORBIDDEN_CONTACT_GEOMS",
            ("fixed_root_col", "moving_root_col"),
        )
    )
    return {
        int(geom_id)
        for geom_id in range(model.ngeom)
        if model.geom(geom_id).name in names and int(model.geom_contype[geom_id]) != 0
    }


def _forbidden_push_contact_reason(
    mujoco,
    model,
    q: np.ndarray,
    blocker: ClutterAABB,
    translation_xy: np.ndarray,
    probe=None,
    fixed_root_graze_tolerance: float = 0.0,
) -> str | None:
    """Check jaw-root clearance against observation-derived blocker occupancy.

    Inputs are a robot joint pose, the segmented blocker occupancy, and the
    blocker translation expected at that point in the shove.  Only robot FK and
    RGB-D voxels are used; simulator object pose and collision truth are not.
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
    points[:, :2] += np.asarray(translation_xy, dtype=np.float64)[:2]
    probe = mujoco.MjData(model) if probe is None else probe
    probe.qpos[:6] = np.asarray(q, dtype=np.float64)[:6]
    probe.qvel[:] = 0.0
    mujoco.mj_forward(model, probe)
    margin = float(getattr(cfg, "CLUTTER_PUSH_GEOMETRY_MARGIN", 0.001))
    voxel_size = (
        float(occupancy.voxel_size)
        if occupancy is not None
        else float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004))
    )
    margin += 0.5 * voxel_size
    for geom_id in _push_forbidden_contact_geom_ids(model):
        touches_guard = observed_path_safety._points_touch_geom(
            mujoco,
            int(model.geom_type[geom_id]),
            model.geom_size[geom_id],
            probe.geom_xpos[geom_id],
            probe.geom_xmat[geom_id].reshape(3, 3),
            float(model.geom_rbound[geom_id]),
            points,
            margin,
        )
        if not touches_guard:
            continue
        geom_name = model.geom(geom_id).name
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
) -> str | None:
    """Reject a push path entering observed blocker roots or target occupancy.

    The approach assumes a stationary blocker.  During the contact-to-end
    segment the observed occupancy is translated by the planned shove fraction,
    preventing the terminal pose from being checked against a stale object
    location.  Pads are intentionally not in the forbidden geometry set.
    """

    if not getattr(cfg, "CLUTTER_PUSH_GEOMETRY_GUARD", True):
        return None
    if len(waypoints) != 4:
        return "push_geometry:invalid_waypoints"
    q_above, q_pre, q_contact, q_end = [np.asarray(q, dtype=float) for q in waypoints]
    direction = _unit(np.asarray(end, dtype=float)[:2] - np.asarray(contact, dtype=float)[:2])
    if theta is not None and direction is not None:
        # IK uses a soft orientation term, but execution requires hard alignment
        # of the two axes that define the pushing pad frame.
        # IK 姿态项是软目标，但执行前夹垫推动坐标系的两条关键轴必须硬性对齐。
        push3 = np.array([direction[0], direction[1], 0.0], dtype=float)
        perpendicular = np.array([direction[1], -direction[0], 0.0], dtype=float)
        desired_x = np.sin(float(theta)) * push3 + np.cos(float(theta)) * np.array(
            [0.0, 0.0, -1.0], dtype=float
        )
        minimum_alignment = float(getattr(cfg, "CLUTTER_PUSH_MIN_AXIS_ALIGNMENT", 0.97))
        orientation_site_id = model.site("gripperframe").id
        orientation_probe = mujoco.MjData(model)
        for phase, q in (("pre", q_pre), ("contact", q_contact), ("end", q_end)):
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
            if x_alignment < minimum_alignment or z_alignment < minimum_alignment:
                return f"push_orientation:{phase}"
    sample_count = max(int(getattr(cfg, "CLUTTER_PUSH_GEOMETRY_SAMPLES", 7)), 2)
    zero = np.zeros(2, dtype=float)
    probe = mujoco.MjData(model)
    for phase, start_q, goal_q in (
        ("above_to_pre", q_above, q_pre),
        ("pre_to_contact", q_pre, q_contact),
    ):
        for fraction in np.linspace(0.0, 1.0, sample_count):
            q = start_q + (goal_q - start_q) * float(fraction)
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
    for fraction in np.linspace(0.0, 1.0, sample_count):
        q = q_contact + (q_end - q_contact) * float(fraction)
        target_reason = _target_push_contact_reason(
            mujoco, model, q, target_points, probe=probe
        )
        if target_reason is not None:
            return f"{target_reason}:shove"
        # A confident, support-stable observation uses a bounded lag interval.
        # Uncertain occupancy keeps the legacy stationary-plus-ideal guard.
        # 高置信稳定障碍检查有限滞后区间；不确定障碍保留旧版最坏情况守卫。
        translations = shove_lag_translations(translation, float(fraction), lag_bound)
        for blocker_translation in translations:
            reason = _forbidden_push_contact_reason(
                mujoco,
                model,
                q,
                blocker,
                blocker_translation,
                probe=probe,
                fixed_root_graze_tolerance=fixed_root_graze_tolerance,
            )
            if reason is not None:
                return f"{reason}:shove_lag_guard"
    return None


def _approach_options() -> tuple[tuple[float, float], ...]:
    """Return low-push approach gap/lift options in preferred order."""

    gaps = tuple(float(v) for v in getattr(cfg, "CLUTTER_APPROACH_GAP_OPTIONS", (cfg.CLUTTER_APPROACH_GAP,)))
    lifts = tuple(float(v) for v in getattr(cfg, "CLUTTER_APPROACH_LIFT_OPTIONS", (cfg.CLUTTER_APPROACH_LIFT,)))
    return tuple((gap, lift) for gap in gaps for lift in lifts)


def _approach_gaps() -> tuple[float, ...]:
    """Return low approach gaps without duplicating lift-only variants."""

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


def _default_approach_lift() -> float:
    """Return the preferred lift for the selected low push approach."""

    lifts = tuple(float(v) for v in getattr(cfg, "CLUTTER_APPROACH_LIFT_OPTIONS", (cfg.CLUTTER_APPROACH_LIFT,)))
    return lifts[0] if lifts else float(cfg.CLUTTER_APPROACH_LIFT)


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
    passive_centers = [item.center[:2] for item in push_group if item.name != blocker.name]
    transfer_direction = (
        _unit(np.mean(passive_centers, axis=0) - blocker.center[:2])
        if passive_centers
        else None
    )
    if len(push_group) > 1:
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
        direction_candidates.extend(adjacent_group_direction_candidates(transfer_direction))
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
            direction_candidates.extend([jaw, -jaw, np.array([jaw[1], -jaw[0]]), np.array([-jaw[1], jaw[0]])])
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
        """累计每条候选边的拒绝原因，避免最后一次失败覆盖真实瓶颈。"""

        per_edge = rejection_counts.setdefault(edge, {})
        per_edge[reason] = per_edge.get(reason, 0) + 1
    full_candidates = []
    incremental_candidates = []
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
            getattr(cfg, "ADJACENT_GROUP_PUSH_MAX_SEGMENT", 0.160)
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
            radius = float(abs(dv[0]) * half[0] + abs(dv[1]) * half[1])
            surface_contact = _observed_upstream_surface(blocker, dv)
            base_contact = _pad_contact_target(surface_contact, dv)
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
            lateral_offsets = _push_lateral_offsets(blocker, dv)
            approach_gaps = _approach_gaps() if len(push_group) == 1 else (0.035, 0.050)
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
            tilt_degrees = (0, 15, 30, 45, 60, 75, 90) if len(push_group) == 1 else (0, 15)
            ik_seeds = (
                push_ik_seed_candidates(model, seed_q)
                if len(push_group) > 1
                else [np.asarray(seed_q, dtype=np.float64)]
            )
            jaw_side_signs: tuple[float | None, ...] = (
                (1.0, -1.0) if len(push_group) > 1 else (None,)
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
                                    ik_seed,
                                    iters=220,
                                    grip_target=_push_grip_target(),
                                    jaw_side_sign=jaw_side_sign,
                                )
                                max_err = max(float(err) for err in errors)
                                best_record = best_ik_by_edge.get(edge)
                                if best_record is None or max_err < float(best_record["max_error"]):
                                    best_ik_by_edge[edge] = {
                                        "max_error": float(max_err),
                                        "waypoint_errors": [float(err) for err in errors],
                                        "lateral_offset": float(lateral_offset),
                                        "approach_gap": float(gap),
                                        "approach_lift": float(approach_lift),
                                        "theta_deg": int(deg),
                                        "ik_seed_index": int(seed_index),
                                        "jaw_side_sign": jaw_side_sign,
                                        "contact_height": float(pz),
                                        "shove_distance": float(shove),
                                    }
                                if max_err > getattr(cfg, "CLUTTER_PUSH_IK_MAX_ERR", 0.008):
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
                                )
                                if len(feasible_ik_attempts) < 24:
                                    # 记录通过 IK 的候选，明确其随后是否被几何守卫拒绝。
                                    feasible_ik_attempts.append(
                                        {
                                            "edge": edge,
                                            "direction": np.asarray(dv, dtype=float).tolist(),
                                            "lateral_offset": float(lateral_offset),
                                            "approach_gap": float(gap),
                                            "approach_lift": float(approach_lift),
                                            "theta_deg": int(deg),
                                            "ik_seed_index": int(seed_index),
                                            "jaw_side_sign": jaw_side_sign,
                                            "max_ik_error": float(max_err),
                                            "target_distance": float(target_distance),
                                            "geometry_reason": geometry_reason,
                                        }
                                    )
                                if geometry_reason is not None:
                                    best_edge_reason = geometry_reason
                                    note_rejection(edge, geometry_reason)
                                    continue
                                candidate = (
                                    max_err,
                                    float(shove),
                                    direction_index,
                                    gap,
                                    approach_lift,
                                    edge,
                                    dv,
                                    contact,
                                    end,
                                    theta,
                                    corridor,
                                    errors,
                                    float(lateral_offset),
                                    _push_grip_target(),
                                    incremental,
                                    initial_gap,
                                    moved_gap,
                                    workspace_before,
                                    workspace_after,
                                    workspace_required,
                                    tuple(np.asarray(q, dtype=np.float64).copy() for q in waypoints),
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
        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
    else:
        candidates.sort(
            key=lambda item: (
                -(
                    item[18] - item[17]
                    if item[17] is not None and item[18] is not None
                    else item[16] - item[15]
                ),
                item[0],
                abs(item[12]),
                item[1],
                item[2],
                item[3],
                item[4],
            )
        )
    (
        _, shove, _, approach_gap, approach_lift, edge, direction, contact,
        end, theta, corridor, errors, lateral_offset, grip_target, incremental,
        gap_before, gap_after, selected_workspace_before, selected_workspace_after,
        selected_workspace_required, planned_waypoints,
    ) = candidates[0]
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
                "contact_site": _push_position_site_name(model),
                "contact_height": float(pz),
                "blocker_height_estimate": float(estimated_height),
                "incremental": bool(incremental),
                "clearance_gap_before": float(gap_before),
                "clearance_gap_after": float(gap_after),
                "grip_target": float(grip_target),
                "lateral_offset": float(lateral_offset),
                "pad_contact_gap": float(getattr(cfg, "CLUTTER_PUSH_PAD_CONTACT_GAP", 0.0)),
                "workspace_radius": workspace_radius if workspace_enabled else None,
                "workspace_planning_radius": workspace_planning_radius if workspace_enabled else None,
                "workspace_distance_before": selected_workspace_before,
                "workspace_distance_after": selected_workspace_after,
                "workspace_required_travel": selected_workspace_required,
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
        stop_projection=_push_stop_projection(model, end, direction, theta),
        contact_site=_push_position_site_name(model),
        blocker_height_estimate=float(estimated_height),
        incremental=bool(incremental),
        clearance_gap_before=float(gap_before),
        clearance_gap_after=float(gap_after),
        grip_target=float(grip_target),
        lateral_offset=float(lateral_offset),
        pad_contact_gap=float(getattr(cfg, "CLUTTER_PUSH_PAD_CONTACT_GAP", 0.0)),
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
    )


def _segment_overlaps_search_region(
    start: np.ndarray,
    end: np.ndarray,
    region: tuple[np.ndarray, np.ndarray],
    radius: float,
) -> bool:
    """Conservatively test an XY swept segment against a possible target box."""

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
    directions = reveal_direction_candidates(away)
    if transfer_direction is not None:
        directions = _unique_dirs(
            adjacent_group_direction_candidates(transfer_direction) + directions,
            cosine_threshold=0.995,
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


def plan_push(
    mujoco,
    model,
    blocker: ClutterAABB,
    target_points: np.ndarray,
    seed_q: np.ndarray,
    exclude: set[str] | None = None,
    target_keepout: float | None = None,
    clutter: list[ClutterAABB] | None = None,
    avoid_clutter: bool = True,
) -> PushPlan | None:
    """Plan a low push for one blocker.

    Inputs:
        blocker: visible clutter AABB to clear.
        target_points: current target cloud; its median XY defines the hard keepout.
        seed_q: current arm joint seed.
        clutter: other visible clutter AABBs used for corridor avoidance.
        avoid_clutter: when true, reject push corridors crossing other clutter.

    Output:
        A PushPlan, or None when every platform-edge direction is unsafe or
        unreachable. The target keepout is always enforced.
    """
    ready, _ = blocker_push_readiness(blocker)
    if not ready:
        return None
    exclude = exclude or set()
    target_keepout = cfg.CLUTTER_CLEAR_RADIUS * 0.55 if target_keepout is None else target_keepout
    center = blocker.center
    half = blocker.half
    pz, estimated_height = blocker_push_contact_height(blocker)
    target_xy = _target_xy(target_points)
    candidates = []
    blocked_edges: dict[str, str] = {}
    for edge, dv, edge_xy in _platform_push_edges(center):
        if edge in exclude:
            continue
        radius = float(half[0] if abs(dv[0]) > 0 else half[1])
        surface_contact = _observed_upstream_surface(blocker, dv)
        contact = _pad_contact_target(surface_contact, dv)
        desired_end = edge_xy + dv * cfg.CLUTTER_END_OVERSHOOT - dv * radius
        desired_travel = max(0.0, float(np.dot(desired_end - contact, dv)))
        safe_travel = min(desired_travel, _max_platform_travel(blocker, dv))
        if safe_travel < cfg.CLUTTER_MIN_PUSH_TRAVEL:
            blocked_edges[edge] = "platform_keepout"
            continue
        end = contact + dv * safe_travel
        for _ in range(6):
            push_end = _push_position_target(model, end, pz, dv, np.pi / 2.0)
            if np.linalg.norm(push_end) <= HORIZ_REACH:
                break
            end = end - dv * 0.02
        if not _translated_aabb_on_platform(blocker, end - contact):
            blocked_edges[edge] = "platform_keepout"
            continue
        if target_xy is not None and _segment_distance_xy(target_xy, contact, end) < target_keepout:
            blocked_edges[edge] = "target_keepout"
            continue
        best_reason = "ik_unreachable"
        for gap in _approach_gaps():
            pre = contact - dv * gap
            corridor = _push_corridor(blocker, pre, contact, end, pz, radius)
            if avoid_clutter:
                corridor_blocker = _corridor_blocker_name(
                    pre, contact, end, pz, radius, blocker.name, clutter
                )
                if corridor_blocker is not None:
                    best_reason = f"clutter:{corridor_blocker}"
                    continue
            for lift in tuple(
                float(value)
                for value in getattr(
                    cfg,
                    "CLUTTER_APPROACH_LIFT_OPTIONS",
                    (cfg.CLUTTER_APPROACH_LIFT,),
                )
            ):
                above_pre = np.array([pre[0], pre[1], pz + lift], dtype=float)
                for degrees in (0, 15, 30, 45, 60, 75, 90):
                    theta = np.deg2rad(degrees)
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
                        seed_q,
                        iters=220,
                    )
                    max_error = max(float(error) for error in errors)
                    if max_error > float(cfg.CLUTTER_PUSH_IK_MAX_ERR):
                        continue
                    geometry_reason = push_geometry_path_reason(
                        mujoco, model, blocker, waypoints, contact, end, theta=theta
                    )
                    if geometry_reason is not None:
                        best_reason = geometry_reason
                        continue
                    edge_dist = float(np.linalg.norm(edge_xy - center[:2]))
                    candidates.append(
                        (
                            max_error,
                            round(theta, 2),
                            edge_dist,
                            gap,
                            lift,
                            edge,
                            dv,
                            contact,
                            end,
                            theta,
                            corridor,
                            errors,
                        )
                    )
                    best_reason = ""
                    break
                if not best_reason:
                    break
            if not best_reason:
                break
        if best_reason:
            blocked_edges[edge] = best_reason
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
    _, _, _, gap, lift, edge, direction, contact, end, theta, corridor, errors = candidates[0]
    pre = contact - direction * gap
    lag_bound, lag_mode = bounded_push_lag_limit(
        blocker,
        float(np.linalg.norm(np.asarray(end)[:2] - np.asarray(contact)[:2])),
    )
    pad = np.array([target_keepout, target_keepout, 0.05], dtype=float)
    affected_region = (corridor[0] - pad, corridor[1] + pad)
    return PushPlan(
        blocker=blocker.name,
        contact=contact,
        end=end,
        direction=direction,
        edge=edge,
        height=pz,
        theta=float(theta),
        pre=pre,
        above_pre=np.array([pre[0], pre[1], pz + lift]),
        affected_region=affected_region,
        blocked_edges=blocked_edges,
        strategy="edge_clear",
        approach_gap=float(gap),
        approach_lift=float(lift),
        waypoint_errors=tuple(float(error) for error in errors),
        stop_projection=_push_stop_projection(model, end, direction, theta),
        contact_site=_push_position_site_name(model),
        blocker_height_estimate=float(estimated_height),
        lag_bound=lag_bound,
        lag_mode=lag_mode,
    )


def _finger_geom_ids(model) -> set[int]:
    ids = set()
    for geom_id in range(model.ngeom):
        body_name = model.body(model.geom_bodyid[geom_id]).name
        if body_name in {"gripper", "moving_jaw_so101_v1"} and model.geom_contype[geom_id]:
            ids.add(int(geom_id))
    return ids


def _push_contact_geom_ids(model) -> set[int]:
    """Return collision geoms permitted to touch the blocker during a push."""

    names = set(getattr(cfg, "CLUTTER_PUSH_ALLOWED_CONTACT_GEOMS", ("fixed_pad_col", "moving_pad_col")))
    return {
        int(geom_id)
        for geom_id in range(model.ngeom)
        if model.geom(geom_id).name in names and model.geom_contype[geom_id]
    }


def _robot_geom_ids(model) -> set[int]:
    """Return collision geoms that belong to the robot body tree."""

    ids = set()
    for geom_id in range(model.ngeom):
        body_name = model.body(model.geom_bodyid[geom_id]).name
        geom_name = model.geom(geom_id).name
        if body_name.startswith(("target", "clutter_")) or geom_name.startswith(("target", "clutter_")):
            continue
        if body_name in {"world", "platform"} or geom_name == "platform":
            continue
        if model.geom_contype[geom_id]:
            ids.add(int(geom_id))
    return ids


def _push_guard_geom_ids(model) -> set[int]:
    """Return target and clutter geoms guarded during local-clear motion."""

    ids = set(eval_shapes.target_geom_ids(model))
    for geom_id in range(model.ngeom):
        if model.geom(geom_id).name.startswith("clutter_"):
            ids.add(int(geom_id))
    return ids


def _label(model, geom_id: int) -> str:
    body_name = model.body(model.geom_bodyid[geom_id]).name
    geom_name = model.geom(geom_id).name
    return f"{body_name}:{geom_name}"


def guarded_robot_contacts(
    model,
    data,
    guard_geom_ids: set[int] | list[int],
    allowed_geom_ids: set[int] | list[int] | None = None,
    tolerated_geom_ids: set[int] | list[int] | None = None,
    max_tolerated_penetration: float = 0.0,
    max_distance: float | None = None,
    allowed_robot_geom_ids: set[int] | list[int] | None = None,
    tolerated_robot_geom_ids: set[int] | list[int] | None = None,
) -> list[str]:
    """Report hard robot contacts with guarded observed-object geoms.

    allowed_geom_ids are unrestricted for the current phase. Geoms in
    tolerated_geom_ids are ignored only while penetration remains below
    max_tolerated_penetration; this supports guarded, shallow contact with the
    blocker being approached without weakening target/other-clutter safety.
    """

    guard_ids = {int(item) for item in guard_geom_ids}
    allowed_ids = {int(item) for item in (allowed_geom_ids or set())}
    tolerated_ids = {int(item) for item in (tolerated_geom_ids or set())}
    allowed_robot_ids = None if allowed_robot_geom_ids is None else {
        int(item) for item in allowed_robot_geom_ids
    }
    tolerated_robot_ids = None if tolerated_robot_geom_ids is None else {
        int(item) for item in tolerated_robot_geom_ids
    }
    robot_ids = _robot_geom_ids(model)
    threshold = 0.0 if max_distance is None else float(max_distance)
    details: list[str] = []
    for idx in range(data.ncon):
        contact = data.contact[idx]
        if float(contact.dist) > threshold:
            continue
        g1 = int(contact.geom1)
        g2 = int(contact.geom2)
        watched = None
        other = None
        if g1 in guard_ids and g2 in robot_ids:
            watched, other = g1, g2
        elif g2 in guard_ids and g1 in robot_ids:
            watched, other = g2, g1
        if watched is None:
            continue
        penetration = max(0.0, -float(contact.dist))
        if watched in allowed_ids and (allowed_robot_ids is None or other in allowed_robot_ids):
            continue
        if (
            watched in tolerated_ids
            and penetration <= float(max_tolerated_penetration)
            and (tolerated_robot_ids is None or other in tolerated_robot_ids)
        ):
            continue
        details.append(f"{_label(model, watched)}<->{_label(model, other)} dist={float(contact.dist):.6f}")
    return sorted(set(details))


def felt_force(mujoco, model, data, blocker_geom_id: int) -> float:
    fingers = _finger_geom_ids(model)
    buf = np.zeros(6)
    fmax = 0.0
    for idx in range(data.ncon):
        contact = data.contact[idx]
        g1 = int(contact.geom1)
        g2 = int(contact.geom2)
        if (g1 == blocker_geom_id and g2 in fingers) or (g2 == blocker_geom_id and g1 in fingers):
            mujoco.mj_contactForce(model, data, idx, buf)
            fmax = max(fmax, abs(float(buf[0])))
    return fmax


def motor_effort_proxy(data, arm_dofs: int = 5) -> tuple[float, float]:
    """Return robot-observable actuator effort proxies for push feedback.

    MuJoCo actuator force is the simulation counterpart of motor-current-based
    joint torque sensing. The output is ``(L2 norm, max absolute joint effort)``
    over arm joints only; object pose and contact truth are not read.
    """

    effort = np.asarray(data.actuator_force[:arm_dofs], dtype=float)
    return float(np.linalg.norm(effort)), float(np.max(np.abs(effort), initial=0.0))


def joint_tracking_error(data, arm_dofs: int = 5) -> tuple[float, float]:
    """Return L2 and max absolute position-control errors for arm joints."""

    error = np.asarray(data.ctrl[:arm_dofs], dtype=float) - np.asarray(data.qpos[:arm_dofs], dtype=float)
    return float(np.linalg.norm(error)), float(np.max(np.abs(error), initial=0.0))


def terminal_push_advance_cap(
    remaining: float,
    taper_distance: float,
    start_advance: float,
    minimum_advance: float,
) -> float:
    """Return a smooth command-step cap for the final push segment."""

    # smoothstep 保证进入减速区和到达终点时都没有推进步长突变。
    distance = max(float(taper_distance), 1e-9)
    ratio = float(np.clip(float(remaining) / distance, 0.0, 1.0))
    smooth = ratio * ratio * (3.0 - 2.0 * ratio)
    low = max(float(minimum_advance), 1e-6)
    high = max(float(start_advance), low)
    return low + (high - low) * smooth


def terminal_effort_envelope(
    sliding_effort: float,
    remaining: float,
    taper_distance: float,
    terminal_ratio: float,
) -> float:
    """Decrease allowable effort from sliding level to just below friction."""

    # 终点目标严格小于滑动阶段的努力量估计，避免撤离前继续推动物块。
    friction = max(float(sliding_effort), 1e-6)
    ratio = float(np.clip(float(remaining) / max(float(taper_distance), 1e-9), 0.0, 1.0))
    terminal = friction * float(np.clip(terminal_ratio, 0.0, 0.999))
    return terminal + (friction - terminal) * ratio


@dataclass
class EffortMotionObserver:
    """Infer push loading and sliding from robot actuator effort only.

    The observer calibrates a free-motion effort baseline before the planned
    contact zone, detects a relative loading peak, then marks sliding after the
    load falls for several samples while the pad keeps advancing. Object pose,
    velocity, and MuJoCo contact truth are not inputs.
    """

    contact_projection: float
    slow_distance: float = cfg.CLUTTER_PUSH_CONTACT_SLOW_DISTANCE
    loading_ratio: float = cfg.CLUTTER_PUSH_EFFORT_LOADING_RATIO
    loading_delta: float = cfg.CLUTTER_PUSH_EFFORT_LOADING_DELTA
    release_ratio: float = cfg.CLUTTER_PUSH_EFFORT_RELEASE_RATIO
    min_follow: float = cfg.CLUTTER_PUSH_EFFORT_MIN_FOLLOW
    release_samples: int = cfg.CLUTTER_PUSH_EFFORT_RELEASE_SAMPLES
    clear_ratio: float = cfg.CLUTTER_PUSH_EFFORT_CLEAR_RATIO
    low_resistance_progress: float = cfg.CLUTTER_PUSH_LOW_RESISTANCE_PROGRESS
    baseline_samples: list[float] = field(default_factory=list)
    baseline: float | None = None
    effort_peak: float = 0.0
    loading_projection: float | None = None
    release_count: int = 0
    sliding_effort_samples: list[float] = field(default_factory=list)
    state: str = "free"

    def in_contact_zone(self, projection: float) -> bool:
        return float(projection) >= float(self.contact_projection - self.slow_distance)

    def update(self, projection: float, effort_max: float) -> str:
        projection = float(projection)
        effort_max = float(effort_max)
        if not self.in_contact_zone(projection):
            self.baseline_samples.append(effort_max)
            self.baseline_samples = self.baseline_samples[-40:]
            return self.state
        if self.baseline is None:
            samples = self.baseline_samples[-20:]
            self.baseline = float(np.median(samples)) if samples else max(effort_max, 1e-6)
        if self.state == "free":
            loading_level = max(
                self.baseline * float(self.loading_ratio),
                self.baseline + float(self.loading_delta),
            )
            if effort_max >= loading_level:
                self.state = "loading"
                self.effort_peak = effort_max
                self.loading_projection = projection
            elif projection >= self.contact_projection + float(self.low_resistance_progress):
                # Reaching useful progress without crossing the static-load
                # threshold is itself evidence of a low-resistance slide. The
                # previous baseline*clear_ratio ceiling rejected real motion
                # whenever steady sliding current was modestly above no-load.
                # 接触区后已产生有效推进且电流始终未越过静摩擦加载门限，
                # 即可判定为低阻力滑动；不再要求滑动电流近似空载电流。
                self.state = "low_resistance_progress"
                self.sliding_effort_samples.append(effort_max)
            return self.state
        if self.state == "loading":
            self.effort_peak = max(self.effort_peak, effort_max)
            travelled = projection - float(self.loading_projection or projection)
            released = effort_max <= self.effort_peak * float(self.release_ratio)
            if travelled >= float(self.min_follow) and released:
                self.release_count += 1
            else:
                self.release_count = 0
            if self.release_count >= int(self.release_samples):
                self.state = "sliding"
        if self.state in {"sliding", "low_resistance_progress"}:
            self.sliding_effort_samples.append(effort_max)
            self.sliding_effort_samples = self.sliding_effort_samples[-30:]
        return self.state

    def sliding_effort_estimate(self, current_effort: float | None = None) -> float:
        """Estimate the effort needed to sustain sliding from robot signals."""

        if self.sliding_effort_samples:
            return float(np.median(self.sliding_effort_samples[-20:]))
        if self.effort_peak > 0.0:
            return float(self.effort_peak * self.release_ratio)
        if self.baseline is not None:
            return float(self.baseline * self.clear_ratio)
        return max(float(current_effort or 0.0), 1e-6)


def _step_with_viewer(
    mujoco,
    model,
    data,
    viewer=None,
    overlay=None,
    telemetry: PushExecutionTelemetry | None = None,
    phase: str = "path",
) -> bool:
    mujoco.mj_step(model, data)
    if telemetry is not None:
        telemetry.observe(mujoco, phase)
    return eval_shapes.sync_viewer(viewer, mujoco, overlay, data)


def run_joint_path(
    mujoco,
    model,
    data,
    waypoints: list[np.ndarray],
    blocker_geom_id: int,
    hold: int = 60,
    track_force: bool = False,
    step_size: float = 0.005,
    guard_geom_ids: set[int] | list[int] | None = None,
    allowed_contact_geom_ids: set[int] | list[int] | None = None,
    tolerated_contact_geom_ids: set[int] | list[int] | None = None,
    max_tolerated_penetration: float = 0.0,
    allowed_robot_contact_geom_ids: set[int] | list[int] | None = None,
    tolerated_robot_contact_geom_ids: set[int] | list[int] | None = None,
    stop_direction: np.ndarray | None = None,
    stop_projection: float | None = None,
    stop_site_name: str = "gripperframe",
    initial_advance: float = 1.0,
    min_advance: float | None = None,
    max_advance: float = 1.0,
    contact_advance: float | None = None,
    force_abort_threshold: float | None = None,
    effort_feedback: bool = False,
    contact_projection: float | None = None,
    motion_confirmation_distance: float | None = None,
    terminal_force_taper: bool = False,
    settle_tracking_max: float | None = None,
    settle_samples: int = 1,
    phase: str = "path",
    viewer=None,
    overlay=None,
    telemetry: PushExecutionTelemetry | None = None,
) -> dict[str, object]:
    fmax = 0.0
    if telemetry is not None:
        telemetry.begin_phase(phase)
    site_id = model.site(stop_site_name).id if stop_direction is not None and stop_projection is not None else None
    stop_dir = None if stop_direction is None else np.asarray(stop_direction, dtype=float)[:2]
    if stop_dir is not None:
        stop_dir = stop_dir / (np.linalg.norm(stop_dir) + 1e-9)
    effort_observer = None
    if effort_feedback and site_id is not None and contact_projection is not None:
        effort_observer = EffortMotionObserver(float(contact_projection))
    taper_enabled = bool(
        terminal_force_taper
        and effort_observer is not None
        and site_id is not None
        and stop_dir is not None
        and stop_projection is not None
        and getattr(cfg, "CLUTTER_PUSH_FORCE_TAPER_ENABLED", True)
    )
    taper_distance = float(getattr(cfg, "CLUTTER_PUSH_TERMINAL_TAPER_DISTANCE", 0.012))
    terminal_min_advance = float(getattr(cfg, "CLUTTER_PUSH_TERMINAL_MIN_ADVANCE", 0.02))
    contact_advance = float(
        getattr(cfg, "CLUTTER_PUSH_CONTACT_ADVANCE", 0.08)
        if contact_advance is None
        else contact_advance
    )
    force_abort_threshold = float(
        cfg.CLUTTER_FORCE_ABORT_THRESH
        if force_abort_threshold is None
        else force_abort_threshold
    )

    def terminal_release(stop_reason: str) -> dict[str, object]:
        """Relax position-control effort at the endpoint without object truth."""

        nonlocal fmax
        assert effort_observer is not None and site_id is not None and stop_dir is not None
        _, effort_now = motor_effort_proxy(data)
        sliding_effort = effort_observer.sliding_effort_estimate(effort_now)
        effort_target = sliding_effort * float(
            getattr(cfg, "CLUTTER_PUSH_TERMINAL_EFFORT_RATIO", 0.95)
        )
        if telemetry is not None:
            telemetry.effort_target = effort_target
            telemetry.stop_reason = "terminal_effort_release"
        blend = float(np.clip(getattr(cfg, "CLUTTER_PUSH_TERMINAL_RELEASE_BLEND", 0.55), 0.0, 1.0))
        stable_needed = max(int(getattr(cfg, "CLUTTER_PUSH_TERMINAL_STABLE_SAMPLES", 4)), 1)
        max_steps = max(int(getattr(cfg, "CLUTTER_PUSH_TERMINAL_RELEASE_STEPS", 40)), stable_needed)
        stable = 0
        release_steps = 0
        for release_steps in range(1, max_steps + 1):
            if effort_now > effort_target:
                data.ctrl[:5] = data.qpos[:5] + blend * (data.ctrl[:5] - data.qpos[:5])
                stable = 0
            if not _step_with_viewer(
                mujoco,
                model,
                data,
                viewer=viewer,
                overlay=overlay,
                telemetry=telemetry,
                phase=phase,
            ):
                return {"status": "viewer_closed", "force": fmax, "contacts": [], "phase": phase}
            force = felt_force(mujoco, model, data, blocker_geom_id)
            fmax = max(fmax, force)
            if force > force_abort_threshold:
                return {"status": "push_force_limit", "force": fmax, "contacts": [], "phase": phase}
            if guard_geom_ids is not None:
                contacts = guarded_robot_contacts(
                    model,
                    data,
                    guard_geom_ids,
                    allowed_contact_geom_ids,
                    tolerated_contact_geom_ids,
                    max_tolerated_penetration,
                    allowed_robot_geom_ids=allowed_robot_contact_geom_ids,
                    tolerated_robot_geom_ids=tolerated_robot_contact_geom_ids,
                )
                if contacts:
                    return {"status": f"{phase}_collision", "force": fmax, "contacts": contacts, "phase": phase}
            _, effort_now = motor_effort_proxy(data)
            if effort_now <= effort_target:
                stable += 1
                if stable >= stable_needed:
                    break
            else:
                stable = 0

        projection = float(np.asarray(data.site_xpos[site_id], dtype=float)[:2] @ stop_dir)
        position_error = float(stop_projection) - projection
        position_tolerance = float(
            getattr(cfg, "CLUTTER_PUSH_TERMINAL_POSITION_TOLERANCE", 0.0015)
        )
        if stable < stable_needed:
            status = "terminal_effort_not_released"
        elif abs(position_error) > position_tolerance:
            status = "terminal_position_drift"
        else:
            status = "ok"
        return {
            "status": status,
            "force": fmax,
            "contacts": [],
            "phase": phase,
            "stopped_early": False,
            "stop_reason": stop_reason if status == "ok" else status,
            "motion_state": effort_observer.state,
            "effort_baseline": effort_observer.baseline,
            "effort_peak": effort_observer.effort_peak,
            "sliding_effort_estimate": sliding_effort,
            "terminal_effort_target": effort_target,
            "terminal_effort_final": effort_now,
            "terminal_release_steps": release_steps,
            "terminal_position_error": position_error,
        }
    for waypoint in waypoints:
        cur = data.ctrl[:6].copy()
        tgt = np.asarray(waypoint, dtype=float)
        n = max(int(np.abs(tgt - cur).max() / step_size), 1)
        i = 0.0
        advance_floor = float(cfg.CLUTTER_MIN_ADVANCE if min_advance is None else min_advance)
        advance_ceiling = float(np.clip(max_advance, advance_floor, 1.0))
        advance = float(np.clip(initial_advance, advance_floor, advance_ceiling))
        while i < n:
            active_floor = advance_floor
            active_ceiling = advance_ceiling
            remaining = None
            if taper_enabled:
                # 只使用夹爪位姿和电机努力量闭环；物块真值仅写入离线遥测。
                projection = float(np.asarray(data.site_xpos[site_id], dtype=float)[:2] @ stop_dir)
                remaining = float(stop_projection) - projection
                if remaining <= taper_distance:
                    active_floor = min(active_floor, terminal_min_advance)
                    active_ceiling = min(
                        active_ceiling,
                        terminal_push_advance_cap(
                            remaining,
                            taper_distance,
                            initial_advance,
                            terminal_min_advance,
                        ),
                    )
                    advance = min(advance, active_ceiling)
            if effort_observer is not None:
                projection = float(np.asarray(data.site_xpos[site_id], dtype=float)[:2] @ stop_dir)
                if effort_observer.in_contact_zone(projection):
                    advance = min(advance, contact_advance, active_ceiling)
            i = min(i + advance, n)
            r = i / n
            smooth = r * r * (3.0 - 2.0 * r)
            data.ctrl[:6] = cur + (tgt - cur) * smooth
            if not _step_with_viewer(
                mujoco,
                model,
                data,
                viewer=viewer,
                overlay=overlay,
                telemetry=telemetry,
                phase=phase,
            ):
                return {"status": "viewer_closed", "force": fmax, "contacts": [], "phase": phase}
            force = felt_force(mujoco, model, data, blocker_geom_id)
            _, effort_max = motor_effort_proxy(data)
            if track_force:
                fmax = max(fmax, force)
                if force > force_abort_threshold:
                    return {
                        "status": "push_force_limit",
                        "force": fmax,
                        "contacts": [],
                        "phase": phase,
                    }
            if guard_geom_ids is not None:
                contacts = guarded_robot_contacts(
                    model,
                    data,
                    guard_geom_ids,
                    allowed_contact_geom_ids,
                    tolerated_contact_geom_ids,
                    max_tolerated_penetration,
                    allowed_robot_geom_ids=allowed_robot_contact_geom_ids,
                    tolerated_robot_geom_ids=tolerated_robot_contact_geom_ids,
                )
                if contacts:
                    return {"status": f"{phase}_collision", "force": fmax, "contacts": contacts, "phase": phase}
            if track_force and force > cfg.CLUTTER_FORCE_SLOW_THRESH:
                advance = max(advance * cfg.CLUTTER_SLOW_FACTOR, active_floor)
            else:
                advance = min(advance * cfg.CLUTTER_RECOVER_FACTOR, active_ceiling)
            if effort_observer is not None:
                projection = float(np.asarray(data.site_xpos[site_id], dtype=float)[:2] @ stop_dir)
                inferred_state = effort_observer.update(projection, effort_max)
                if telemetry is not None:
                    telemetry.motion_state = inferred_state
                if motion_confirmation_distance is not None:
                    confirmation_margin = float(
                        getattr(cfg, "CLUTTER_PUSH_BOUNDED_LAG_CONFIRMATION_MARGIN", 0.004)
                    )
                    confirmation_projection = (
                        float(effort_observer.contact_projection)
                        + max(float(motion_confirmation_distance), 0.0)
                        + max(confirmation_margin, 0.0)
                    )
                    if (
                        projection >= confirmation_projection
                        and inferred_state not in {"sliding", "low_resistance_progress"}
                    ):
                        return {
                            "status": "push_motion_unconfirmed",
                            "force": fmax,
                            "contacts": [],
                            "phase": phase,
                            "stopped_early": True,
                            "motion_state": inferred_state,
                            "effort_baseline": effort_observer.baseline,
                            "effort_peak": effort_observer.effort_peak,
                            "motion_confirmation_distance": float(
                                motion_confirmation_distance
                            ),
                        }
                if taper_enabled:
                    remaining = float(stop_projection) - projection
                    if remaining <= taper_distance:
                        sliding_effort = effort_observer.sliding_effort_estimate(effort_max)
                        effort_target = terminal_effort_envelope(
                            sliding_effort,
                            remaining,
                            taper_distance,
                            float(getattr(cfg, "CLUTTER_PUSH_TERMINAL_EFFORT_RATIO", 0.95)),
                        )
                        if telemetry is not None:
                            telemetry.effort_target = effort_target
                        if effort_max > effort_target:
                            advance = max(advance * cfg.CLUTTER_SLOW_FACTOR, terminal_min_advance)
                if (
                    inferred_state in {"sliding", "low_resistance_progress"}
                    and bool(getattr(cfg, "CLUTTER_PUSH_STOP_ON_MOTION_INFERENCE", False))
                ):
                    return {
                        "status": "ok",
                        "force": fmax,
                        "contacts": [],
                        "phase": phase,
                        "stopped_early": True,
                        "motion_state": inferred_state,
                        "effort_baseline": effort_observer.baseline,
                        "effort_peak": effort_observer.effort_peak,
                    }
            if site_id is not None and stop_dir is not None and stop_projection is not None:
                site_xy = np.asarray(data.site_xpos[site_id], dtype=float)[:2]
                if float(site_xy @ stop_dir) >= float(stop_projection):
                    if taper_enabled:
                        return terminal_release("planned_projection_effort_released")
                    return {
                        "status": "ok",
                        "force": fmax,
                        "contacts": [],
                        "phase": phase,
                        "stopped_early": False,
                        "stop_reason": "planned_projection",
                        "motion_state": effort_observer.state if effort_observer is not None else "unobserved",
                        "effort_baseline": effort_observer.baseline if effort_observer is not None else None,
                        "effort_peak": effort_observer.effort_peak if effort_observer is not None else None,
                    }
    if taper_enabled:
        projection = float(np.asarray(data.site_xpos[site_id], dtype=float)[:2] @ stop_dir)
        position_error = float(stop_projection) - projection
        position_tolerance = float(
            getattr(cfg, "CLUTTER_PUSH_TERMINAL_POSITION_TOLERANCE", 0.0015)
        )
        if abs(position_error) <= position_tolerance:
            return terminal_release("path_complete_effort_released")
        return {
            "status": "push_endpoint_shortfall" if position_error > 0.0 else "push_endpoint_overshoot",
            "force": fmax,
            "contacts": [],
            "phase": phase,
            "stopped_early": False,
            "stop_reason": "terminal_position_error",
            "motion_state": effort_observer.state,
            "effort_baseline": effort_observer.baseline,
            "effort_peak": effort_observer.effort_peak,
            "terminal_position_error": position_error,
        }
    settled_count = 0
    settled = settle_tracking_max is None
    for _ in range(hold):
        if not _step_with_viewer(
            mujoco,
            model,
            data,
            viewer=viewer,
            overlay=overlay,
            telemetry=telemetry,
            phase=phase,
        ):
            return {"status": "viewer_closed", "force": fmax, "contacts": [], "phase": phase}
        force = felt_force(mujoco, model, data, blocker_geom_id)
        if track_force:
            fmax = max(fmax, force)
            if force > force_abort_threshold:
                return {
                    "status": "push_force_limit",
                    "force": fmax,
                    "contacts": [],
                    "phase": phase,
                }
        if guard_geom_ids is not None:
            contacts = guarded_robot_contacts(
                model,
                data,
                guard_geom_ids,
                allowed_contact_geom_ids,
                tolerated_contact_geom_ids,
                max_tolerated_penetration,
                allowed_robot_geom_ids=allowed_robot_contact_geom_ids,
                tolerated_robot_geom_ids=tolerated_robot_contact_geom_ids,
            )
            if contacts:
                return {"status": f"{phase}_collision", "force": fmax, "contacts": contacts, "phase": phase}
        if settle_tracking_max is not None:
            _, tracking_max = joint_tracking_error(data)
            if tracking_max <= float(settle_tracking_max):
                settled_count += 1
                if settled_count >= max(int(settle_samples), 1):
                    settled = True
                    break
            else:
                settled_count = 0
    if not settled:
        return {
            "status": f"{phase}_unsettled",
            "force": fmax,
            "contacts": [],
            "phase": phase,
            "stopped_early": False,
        }
    return {
        "status": "ok",
        "force": fmax,
        "contacts": [],
        "phase": phase,
        "stopped_early": False,
        "motion_state": effort_observer.state if effort_observer is not None else "unobserved",
        "effort_baseline": effort_observer.baseline if effort_observer is not None else None,
        "effort_peak": effort_observer.effort_peak if effort_observer is not None else None,
    }


def execute_push_plan(
    mujoco,
    model,
    data,
    plan: PushPlan,
    blocker_geom_id: int,
    viewer=None,
    overlay=None,
    telemetry_callback=None,
) -> dict[str, object]:
    """Execute one guarded push and return planning plus measured audit data.

    ``telemetry_callback`` receives the read-only telemetry object after every
    simulation step. It is intended for CSV/video audit and cannot change the
    planner or stopping logic.
    """

    telemetry = PushExecutionTelemetry(
        model,
        data,
        plan,
        blocker_geom_id,
        base_overlay=overlay,
        sample_callback=telemetry_callback,
    )
    telemetry_overlay = telemetry.overlay
    if plan.joint_waypoints is not None:
        waypoints = [np.asarray(q, dtype=np.float64).copy() for q in plan.joint_waypoints]
        errors = tuple(float(value) for value in (plan.waypoint_errors or ()))
    else:
        seed = data.ctrl[:6].copy()
        waypoints, errors = solve_push_waypoints(
            mujoco,
            model,
            plan.above_pre,
            plan.pre,
            plan.contact,
            plan.end,
            plan.height,
            plan.direction,
            float(plan.theta),
            seed,
            grip_target=plan.grip_target,
        )
    q_above, q_pre, q_contact, q_end = waypoints
    max_err = max(float(err) for err in errors)
    if max_err > getattr(cfg, "CLUTTER_PUSH_IK_MAX_ERR", 0.008):
        telemetry.set_outcome({"status": "ik_unreachable", "stop_reason": "ik_unreachable"})
        return {
            "blocker": plan.blocker,
            "group_members": list(plan.group_members),
            "direct_contact_blocker": plan.direct_contact_blocker or plan.blocker,
            "edge": plan.edge,
            "strategy": plan.strategy,
            "shove_distance": plan.shove_distance,
            "direction": plan.direction.tolist(),
            "force": 0.0,
            "approach_force": 0.0,
            "push_force": 0.0,
            "status": "ik_unreachable",
            "contacts": [],
            "ik_errors": list(errors),
            "waypoint_errors": list(errors),
            "affected_region": [plan.affected_region[0].tolist(), plan.affected_region[1].tolist()],
            "blocked_edges": dict(plan.blocked_edges),
            **telemetry.summary(),
        }

    guard_ids = _push_guard_geom_ids(model)
    push_contact_ids = _push_contact_geom_ids(model)
    forbidden_push_contact_ids = _push_forbidden_contact_geom_ids(model)
    adjacent_group_push = len(plan.group_members) > 1
    fixed_root_contact_ids = {
        int(geom_id)
        for geom_id in forbidden_push_contact_ids
        if model.geom(geom_id).name == "fixed_root_col"
    }
    root_graze_tolerance = float(
        getattr(
            cfg,
            (
                "ADJACENT_GROUP_PUSH_ROOT_GRAZE_TOLERANCE"
                if adjacent_group_push
                else "CLUTTER_PUSH_ROOT_GRAZE_TOLERANCE"
            ),
            0.0,
        )
    )
    if not push_contact_ids:
        telemetry.set_outcome(
            {"status": "push_contact_geom_missing", "stop_reason": "push_contact_geom_missing"}
        )
        return {
            "blocker": plan.blocker,
            "group_members": list(plan.group_members),
            "direct_contact_blocker": plan.direct_contact_blocker or plan.blocker,
            "edge": plan.edge,
            "strategy": plan.strategy,
            "shove_distance": plan.shove_distance,
            "direction": plan.direction.tolist(),
            "force": 0.0,
            "approach_force": 0.0,
            "push_force": 0.0,
            "status": "push_contact_geom_missing",
            "contacts": [],
            "ik_errors": list(errors),
            "waypoint_errors": list(errors),
            "affected_region": [plan.affected_region[0].tolist(), plan.affected_region[1].tolist()],
            "blocked_edges": dict(plan.blocked_edges),
            **telemetry.summary(),
        }
    approach = run_joint_path(
        mujoco,
        model,
        data,
        [eval_shapes.HOME, q_above, q_pre],
        blocker_geom_id,
        hold=45,
        guard_geom_ids=guard_ids,
        tolerated_contact_geom_ids={int(blocker_geom_id)},
        tolerated_robot_contact_geom_ids=push_contact_ids,
        max_tolerated_penetration=float(
            getattr(cfg, "CLUTTER_APPROACH_BLOCKER_CONTACT_TOLERANCE", 0.0)
        ),
        phase="approach",
        viewer=viewer,
        overlay=telemetry_overlay,
        telemetry=telemetry,
    )
    if approach["status"] != "ok":
        telemetry.set_outcome(approach)
        return {
            "blocker": plan.blocker,
            "group_members": list(plan.group_members),
            "direct_contact_blocker": plan.direct_contact_blocker or plan.blocker,
            "edge": plan.edge,
            "strategy": plan.strategy,
            "shove_distance": plan.shove_distance,
            "direction": plan.direction.tolist(),
            "force": float(approach["force"]),
            "approach_force": float(approach["force"]),
            "push_force": 0.0,
            "status": approach["status"],
            "contacts": list(approach["contacts"]),
            "ik_errors": list(errors),
            "waypoint_errors": list(errors),
            "affected_region": [plan.affected_region[0].tolist(), plan.affected_region[1].tolist()],
            "blocked_edges": dict(plan.blocked_edges),
            **telemetry.summary(),
        }

    precontact = run_joint_path(
        mujoco,
        model,
        data,
        [q_contact],
        blocker_geom_id,
        hold=int(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_MAX_HOLD", 200)),
        track_force=True,
        step_size=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_STEP", 0.001)),
        guard_geom_ids=guard_ids,
        tolerated_contact_geom_ids=(
            {int(blocker_geom_id)} if adjacent_group_push else None
        ),
        tolerated_robot_contact_geom_ids=(
            fixed_root_contact_ids if adjacent_group_push else None
        ),
        max_tolerated_penetration=(
            root_graze_tolerance if adjacent_group_push else 0.0
        ),
        stop_direction=plan.direction,
        stop_projection=plan.stop_projection,
        stop_site_name=plan.contact_site,
        initial_advance=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_ADVANCE", 0.03)),
        min_advance=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_MIN_ADVANCE", 0.02)),
        max_advance=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_ADVANCE", 0.03)),
        settle_tracking_max=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_TRACKING_MAX", 0.003)),
        settle_samples=int(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_SETTLE_SAMPLES", 8)),
        phase="precontact",
        viewer=viewer,
        overlay=telemetry_overlay,
        telemetry=telemetry,
    )
    if precontact["status"] != "ok":
        telemetry.set_outcome(precontact)
        return {
            "blocker": plan.blocker,
            "group_members": list(plan.group_members),
            "direct_contact_blocker": plan.direct_contact_blocker or plan.blocker,
            "edge": plan.edge,
            "strategy": plan.strategy,
            "shove_distance": plan.shove_distance,
            "direction": plan.direction.tolist(),
            "force": max(float(approach["force"]), float(precontact["force"])),
            "approach_force": float(approach["force"]),
            "precontact_force": float(precontact["force"]),
            "push_force": 0.0,
            "status": precontact["status"],
            "contacts": list(precontact["contacts"]),
            "ik_errors": list(errors),
            "waypoint_errors": list(errors),
            "affected_region": [plan.affected_region[0].tolist(), plan.affected_region[1].tolist()],
            "blocked_edges": dict(plan.blocked_edges),
            **telemetry.summary(),
        }

    push = run_joint_path(
        mujoco,
        model,
        data,
        [q_end],
        blocker_geom_id,
        hold=140,
        track_force=True,
        step_size=cfg.CLUTTER_PUSH_STEP,
        guard_geom_ids=guard_ids,
        allowed_contact_geom_ids={int(blocker_geom_id)},
        allowed_robot_contact_geom_ids=push_contact_ids,
        # Group planning and execution share the same bounded fixed-root graze
        # cap against the selected blocker; the root is never the intended
        # pushing face. / 整组规划与执行对选中障碍共用同一
        # 固定根部轻擦上限，根部绝不是预期推面。
        tolerated_contact_geom_ids={int(blocker_geom_id)},
        tolerated_robot_contact_geom_ids=(
            fixed_root_contact_ids if adjacent_group_push else forbidden_push_contact_ids
        ),
        max_tolerated_penetration=root_graze_tolerance,
        stop_direction=plan.direction,
        stop_projection=plan.stop_projection,
        stop_site_name=plan.contact_site,
        initial_advance=float(
            getattr(
                cfg,
                "ADJACENT_GROUP_PUSH_START_ADVANCE"
                if adjacent_group_push
                else "CLUTTER_PUSH_START_ADVANCE",
                0.05 if adjacent_group_push else 0.15,
            )
        ),
        min_advance=float(
            getattr(
                cfg,
                "ADJACENT_GROUP_PUSH_MIN_ADVANCE"
                if adjacent_group_push
                else "CLUTTER_MIN_ADVANCE",
                0.02 if adjacent_group_push else cfg.CLUTTER_MIN_ADVANCE,
            )
        ),
        contact_advance=float(
            getattr(
                cfg,
                "ADJACENT_GROUP_PUSH_CONTACT_ADVANCE"
                if adjacent_group_push
                else "CLUTTER_PUSH_CONTACT_ADVANCE",
                0.03 if adjacent_group_push else cfg.CLUTTER_PUSH_CONTACT_ADVANCE,
            )
        ),
        force_abort_threshold=float(
            getattr(
                cfg,
                "ADJACENT_GROUP_PUSH_FORCE_ABORT_THRESHOLD"
                if adjacent_group_push
                else "CLUTTER_FORCE_ABORT_THRESH",
                12.0 if adjacent_group_push else cfg.CLUTTER_FORCE_ABORT_THRESH,
            )
        ),
        effort_feedback=True,
        terminal_force_taper=True,
        contact_projection=float(
            np.dot(plan.contact, plan.direction)
            + getattr(cfg, "CLUTTER_PUSH_PRECONTACT_FACE_GAP", 0.008)
        ),
        motion_confirmation_distance=plan.lag_bound,
        phase="push",
        viewer=viewer,
        overlay=telemetry_overlay,
        telemetry=telemetry,
    )
    fmax = max(float(approach["force"]), float(precontact["force"]), float(push["force"]))
    telemetry.set_outcome(push)
    run_joint_path(
        mujoco,
        model,
        data,
        [eval_shapes.HOME],
        blocker_geom_id,
        hold=30,
        phase="retreat",
        viewer=viewer,
        overlay=telemetry_overlay,
        telemetry=telemetry,
    )
    return {
        "blocker": plan.blocker,
        "group_members": list(plan.group_members),
        "direct_contact_blocker": plan.direct_contact_blocker or plan.blocker,
        "edge": plan.edge,
        "strategy": plan.strategy,
        "shove_distance": plan.shove_distance,
        "incremental": plan.incremental,
        "clearance_gap_before": plan.clearance_gap_before,
        "clearance_gap_after": plan.clearance_gap_after,
        "workspace_radius": plan.workspace_radius,
        "workspace_planning_radius": plan.workspace_planning_radius,
        "workspace_distance_before": plan.workspace_distance_before,
        "workspace_distance_after": plan.workspace_distance_after,
        "workspace_required_travel": plan.workspace_required_travel,
        "lag_bound": plan.lag_bound,
        "lag_mode": plan.lag_mode,
        "direction": plan.direction.tolist(),
        "force": fmax,
        "approach_force": float(approach["force"]),
        "precontact_force": float(precontact["force"]),
        "push_force": float(push["force"]),
        "status": push["status"],
        "contacts": list(push["contacts"]),
        "stopped_early": bool(push.get("stopped_early", False)),
        "stop_reason": push.get("stop_reason", "path_complete"),
        "motion_state": push.get("motion_state", "unobserved"),
        "effort_baseline": push.get("effort_baseline"),
        "effort_peak": push.get("effort_peak"),
        "sliding_effort_estimate": push.get("sliding_effort_estimate"),
        "terminal_effort_target": push.get("terminal_effort_target"),
        "terminal_effort_final": push.get("terminal_effort_final"),
        "terminal_release_steps": push.get("terminal_release_steps", 0),
        "terminal_position_error": push.get("terminal_position_error"),
        "ik_errors": list(errors),
        "waypoint_errors": list(errors),
        "affected_region": [plan.affected_region[0].tolist(), plan.affected_region[1].tolist()],
        "blocked_edges": dict(plan.blocked_edges),
        **telemetry.summary(),
    }
