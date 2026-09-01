"""Robust occupancy models built only from observed RGB-D point clouds.

Inputs:
    Fused or per-view object clouds in world coordinates. Callers may provide
    view centers and segmentation-derived object names, but no simulator body
    pose is required or consumed.

Outputs:
    :class:`ObservedOccupancy` records with voxel samples, robust bounds, an XY
    oriented bounding box, source-view consistency, and collision helpers.

The raw bounds are retained for diagnostics and rollback compatibility. Motion
planning should use ``robust_mins``, ``robust_maxs``, ``obb_corners_xy``, and
``voxel_points`` when robust occupancy is enabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.spatial import ConvexHull, QhullError


@dataclass(frozen=True)
class ObservedOccupancy:
    """Observation-limited spatial representation of one segmented object."""

    name: str
    raw_points: np.ndarray
    robust_points: np.ndarray
    voxel_points: np.ndarray
    voxel_indices: np.ndarray
    raw_mins: np.ndarray
    raw_maxs: np.ndarray
    robust_mins: np.ndarray
    robust_maxs: np.ndarray
    obb_center_xy: np.ndarray
    obb_axes_xy: np.ndarray
    obb_half_xy: np.ndarray
    z_range: np.ndarray
    source_views: tuple[str, ...]
    view_centers: np.ndarray
    center_spread: float
    center_spread_limit: float
    center_spread_ratio: float
    confidence: float
    uncertain: bool
    voxel_size: float

    @property
    def center(self) -> np.ndarray:
        """Implement the module's center operation.

        实现本模块的`center`功能。

        English contract / 英文契约:
            Purpose: ``ObservedOccupancy.center`` implements the center step.
            Inputs: ``self``.
            Output: Returns ``np.ndarray``.
            Flow: directly calls ``np.array``, ``float``, ``np.mean``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``ObservedOccupancy.center`` 实现`center`步骤。
            输入：``self``。
            输出：返回 ``np.ndarray``。
            流程：直接调用 ``np.array``、``float``、``np.mean``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return np.array(
            [self.obb_center_xy[0], self.obb_center_xy[1], float(np.mean(self.z_range))],
            dtype=np.float64,
        )

    @property
    def half(self) -> np.ndarray:
        """Implement the module's half operation.

        实现本模块的`half`功能。

        English contract / 英文契约:
            Purpose: ``ObservedOccupancy.half`` implements the half step.
            Inputs: ``self``.
            Output: Returns ``np.ndarray``.
            Flow: directly calls ``np.array``, ``max``, ``float``, ``np.ptp``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``ObservedOccupancy.half`` 实现`half`步骤。
            输入：``self``。
            输出：返回 ``np.ndarray``。
            流程：直接调用 ``np.array``、``max``、``float``、``np.ptp``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return np.array(
            [self.obb_half_xy[0], self.obb_half_xy[1], max(float(np.ptp(self.z_range)) * 0.5, 0.004)],
            dtype=np.float64,
        )

    @property
    def obb_corners_xy(self) -> np.ndarray:
        """Implement the module's obb corners xy operation.

        实现本模块的`obb``corners``xy`功能。

        English contract / 英文契约:
            Purpose: ``ObservedOccupancy.obb_corners_xy`` implements the obb corners xy step.
            Inputs: ``self``.
            Output: Returns ``np.ndarray``.
            Flow: directly calls ``np.array``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``ObservedOccupancy.obb_corners_xy`` 实现`obb``corners``xy`步骤。
            输入：``self``。
            输出：返回 ``np.ndarray``。
            流程：直接调用 ``np.array``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        signs = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]])
        local = signs * self.obb_half_xy
        return self.obb_center_xy + local @ self.obb_axes_xy.T

    def translated_corners_xy(self, translation_xy: np.ndarray) -> np.ndarray:
        """Implement the module's translated corners xy operation.

        实现本模块的`translated``corners``xy`功能。

        English contract / 英文契约:
            Purpose: ``ObservedOccupancy.translated_corners_xy`` implements the translated corners xy step.
            Inputs: ``self``, ``translation_xy``.
            Output: Returns ``np.ndarray``.
            Flow: directly calls ``np.asarray``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``ObservedOccupancy.translated_corners_xy`` 实现`translated``corners``xy`步骤。
            输入：``self``、``translation_xy``。
            输出：返回 ``np.ndarray``。
            流程：直接调用 ``np.asarray``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return self.obb_corners_xy + np.asarray(translation_xy, dtype=np.float64)[:2]


def _finite_points(points: np.ndarray) -> np.ndarray:
    """Implement the module's finite points operation.

    实现本模块的`finite`点云功能。

    English contract / 英文契约:
        Purpose: ``_finite_points`` implements the finite points step.
        Inputs: ``points``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.asarray(points, dtype=np.float64).reshape``, ``np.asarray``, ``np.all``, ``np.isfinite``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_finite_points`` 实现`finite`点云步骤。
        输入：``points``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.asarray(points, dtype=np.float64).reshape``、``np.asarray``、``np.all``、``np.isfinite``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return pts[np.all(np.isfinite(pts), axis=1)]


def voxel_downsample(points: np.ndarray, voxel_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Return one centroid and integer key for every occupied voxel.

    English contract / 英文契约:
        Purpose: ``voxel_downsample`` implements the voxel downsample step.
        Inputs: ``points``, ``voxel_size``.
        Output: Returns ``tuple[np.ndarray, np.ndarray]``.
        Flow: directly calls ``_finite_points``, ``len``, ``np.empty``, ``max``, ``float``, ``np.floor(pts / size).astype``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``voxel_downsample`` 实现体素`downsample`步骤。
        输入：``points``、``voxel_size``。
        输出：返回 ``tuple[np.ndarray, np.ndarray]``。
        流程：直接调用 ``_finite_points``、``len``、``np.empty``、``max``、``float``、``np.floor(pts / size).astype``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    pts = _finite_points(points)
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    size = max(float(voxel_size), 1e-6)
    keys = np.floor(pts / size).astype(np.int64)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    centroids = np.column_stack(
        [np.bincount(inverse, weights=pts[:, axis]) / counts for axis in range(3)]
    )
    return centroids.astype(np.float64), unique


def _xy_obb(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a minimum-area XY rectangle to observation voxels.

    为观测体素拟合最小面积 XY 旋转矩形。

    English contract / 英文契约:
        Inputs: robust observed points or occupied-voxel centroids.
        Output: world XY center, two column axes, and half extents. Candidate
        angles come from the observed convex hull; no object pose truth is used.
        Failure semantics: degenerate point sets fall back to world-aligned
        axes instead of producing an unstable PCA angle.

    中文契约：
        输入：稳健观测点或占用体素中心。
        输出：世界 XY 中心、两个列向量主轴和半尺寸。候选角度只来自
        观测凸包，不读取物体真值位姿。退化点集回退为世界轴对齐盒。
    """
    xy = np.asarray(points, dtype=np.float64)[:, :2]
    if len(xy) < 3 or float(np.linalg.norm(xy - np.median(xy, axis=0))) < 1e-9:
        axes = np.eye(2, dtype=np.float64)
        low, high = np.percentile(xy @ axes, [2.0, 98.0], axis=0)
    else:
        try:
            hull = xy[ConvexHull(xy).vertices]
            edges = np.roll(hull, -1, axis=0) - hull
            edge_lengths = np.linalg.norm(edges, axis=1)
            angles = np.arctan2(
                edges[edge_lengths > 1e-9, 1],
                edges[edge_lengths > 1e-9, 0],
            )
            angles = np.unique(np.round(np.mod(angles, np.pi / 2.0), 10))
        except QhullError:
            angles = np.empty(0, dtype=np.float64)
        if len(angles) == 0:
            axes = np.eye(2, dtype=np.float64)
            low, high = np.percentile(xy @ axes, [2.0, 98.0], axis=0)
        else:
            best: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
            for angle in angles:
                cosine, sine = float(np.cos(angle)), float(np.sin(angle))
                candidate_axes = np.array(
                    [[cosine, -sine], [sine, cosine]],
                    dtype=np.float64,
                )
                candidate_low, candidate_high = np.percentile(
                    xy @ candidate_axes,
                    [2.0, 98.0],
                    axis=0,
                )
                area = float(np.prod(candidate_high - candidate_low))
                if best is None or area < best[0]:
                    best = (area, candidate_axes, candidate_low, candidate_high)
            assert best is not None
            _, axes, low, high = best
    local_center = (low + high) * 0.5
    half = np.maximum((high - low) * 0.5, 0.004)
    # Keep axis 0 as the longer footprint direction for deterministic yaw and
    # downstream grasp/push semantics. / 确保第 0 轴始终是较长方向。
    if half[1] > half[0]:
        axes = axes[:, [1, 0]]
        axes[:, 1] *= -1.0
        local_center = local_center[[1, 0]]
        local_center[1] *= -1.0
        half = half[[1, 0]]
    world_center = axes @ local_center
    return world_center, axes, half


def build_occupancy(
    name: str,
    points: np.ndarray,
    *,
    source_views: Iterable[str] = (),
    view_centers: np.ndarray | None = None,
    voxel_size: float = 0.004,
    center_spread_limit: float = 0.015,
    center_spread_relative_limit: float = 0.85,
    min_points: int = 40,
    robust_low_percentile: float = 1.0,
    robust_high_percentile: float = 99.0,
    support_plane_z: float | None = None,
    support_anchor_voxels: float = 2.0,
) -> ObservedOccupancy:
    """Build a robust occupancy without consulting simulator object truth.

    English contract / 英文契约:
        Purpose: build one observation-only occupancy. Raw samples are first
        reduced to a global occupied-voxel union, so every spatial voxel gets
        one vote regardless of per-view pixel density. ``support_plane_z`` may
        anchor the lower Z bound only when measured points already reach it.
        Inputs: object points and source-view metadata, voxel/robust settings,
        and an optional observed support-plane height.
        Output: Returns ``ObservedOccupancy``.
        Flow: directly calls ``_finite_points``, ``len``, ``ValueError``, ``raw.min``, ``raw.max``, ``np.percentile``; contains 3 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：建立一个只依赖观测的占用。原始点先合并成全局占用体素
        并集，每个空间体素只投一票，不受某个视角像素密度影响。
        ``support_plane_z`` 只在点云已到达支撑面附近时锚定 Z 下界。
        输出：返回 ``ObservedOccupancy``。
        流程：直接调用 ``_finite_points``、``len``、``ValueError``、``raw.min``、``raw.max``、``np.percentile``；包含 3 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    raw = _finite_points(points)
    if len(raw) == 0:
        raise ValueError(f"cannot build occupancy for empty object {name!r}")
    raw_mins = raw.min(axis=0)
    raw_maxs = raw.max(axis=0)
    # Deduplicate all source views before robust statistics. A top-facing
    # surface can occupy many image pixels, but it must not receive more votes
    # than the same spatial voxels observed from an older side view.
    # 在稳健统计前对所有来源视角做全局体素去重。顶面可以占据很多
    # 图像像素，但不应因此拥有更多几何权重。
    all_voxels, _ = voxel_downsample(raw, voxel_size)
    statistics_points = all_voxels if len(all_voxels) >= 8 else raw
    low_percentile = float(np.clip(robust_low_percentile, 0.0, 49.0))
    high_percentile = float(np.clip(robust_high_percentile, 51.0, 100.0))
    low, high = np.percentile(
        statistics_points,
        [low_percentile, high_percentile],
        axis=0,
    )
    if support_plane_z is not None:
        support = float(support_plane_z)
        anchor_tolerance = max(
            float(support_anchor_voxels) * float(voxel_size),
            float(voxel_size),
        )
        support_was_observed = bool(
            float(raw_mins[2]) >= support - anchor_tolerance
            and float(raw_mins[2]) <= support + anchor_tolerance
        )
        if support_was_observed:
            low[2] = support
    inside = np.all((raw >= low) & (raw <= high), axis=1)
    robust = raw[inside]
    if len(robust) < max(8, min(int(min_points), len(raw)) // 2):
        robust = raw
        low, high = raw_mins, raw_maxs
    voxels, voxel_indices = voxel_downsample(robust, voxel_size)
    obb_center, obb_axes, obb_half = _xy_obb(voxels if len(voxels) >= 3 else robust)

    centers = np.asarray(view_centers if view_centers is not None else [], dtype=np.float64).reshape(-1, 3)
    if len(centers) >= 2:
        median_center = np.median(centers, axis=0)
        spread = float(np.max(np.linalg.norm(centers[:, :2] - median_center[:2], axis=1)))
    else:
        spread = 0.0
    object_radius_xy = max(float(np.linalg.norm(obb_half)), float(voxel_size))
    effective_spread_limit = max(
        float(center_spread_limit),
        float(center_spread_relative_limit) * object_radius_xy,
    )
    spread_ratio = spread / object_radius_xy
    point_confidence = min(1.0, len(raw) / max(float(min_points) * 5.0, 1.0))
    consistency = max(0.0, 1.0 - spread / max(effective_spread_limit * 2.0, 1e-6))
    confidence = float(0.7 * point_confidence + 0.3 * consistency)
    uncertain = bool(len(raw) < int(min_points) or spread > effective_spread_limit)
    return ObservedOccupancy(
        name=str(name),
        raw_points=raw,
        robust_points=robust,
        voxel_points=voxels,
        voxel_indices=voxel_indices,
        raw_mins=raw_mins,
        raw_maxs=raw_maxs,
        robust_mins=np.asarray(low, dtype=np.float64),
        robust_maxs=np.asarray(high, dtype=np.float64),
        obb_center_xy=obb_center,
        obb_axes_xy=obb_axes,
        obb_half_xy=obb_half,
        z_range=np.array([float(low[2]), float(high[2])], dtype=np.float64),
        source_views=tuple(sorted(set(str(view) for view in source_views))),
        view_centers=centers,
        center_spread=spread,
        center_spread_limit=effective_spread_limit,
        center_spread_ratio=spread_ratio,
        confidence=confidence,
        uncertain=uncertain,
        voxel_size=float(voxel_size),
    )


def build_observed_occupancy(
    object_clouds: Iterable[object],
    voxel_size: float = 0.004,
    center_spread_limit: float = 0.015,
    center_spread_relative_limit: float = 0.85,
    robust_low_percentile: float = 1.0,
    robust_high_percentile: float = 99.0,
    support_plane_z: float | None = None,
    support_anchor_voxels: float = 2.0,
) -> dict[str, ObservedOccupancy]:
    """Build occupancies from objects exposing name/points/source_views.

    English contract / 英文契约:
        Purpose: ``build_observed_occupancy`` implements the build observed occupancy step.
        Inputs: ``object_clouds``, ``voxel_size``, ``center_spread_limit``, ``center_spread_relative_limit``.
        Output: Returns ``dict[str, ObservedOccupancy]``.
        Flow: directly calls ``np.asarray``, ``getattr``, ``len``, ``str``, ``build_occupancy``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``build_observed_occupancy`` 实现建立`observed`占用步骤。
        输入：``object_clouds``、``voxel_size``、``center_spread_limit``、``center_spread_relative_limit``。
        输出：返回 ``dict[str, ObservedOccupancy]``。
        流程：直接调用 ``np.asarray``、``getattr``、``len``、``str``、``build_occupancy``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    result: dict[str, ObservedOccupancy] = {}
    for cloud in object_clouds:
        points = np.asarray(getattr(cloud, "points"), dtype=np.float64)
        if len(points) == 0:
            continue
        name = str(getattr(cloud, "name"))
        result[name] = build_occupancy(
            name,
            points,
            source_views=getattr(cloud, "source_views", ()),
            view_centers=getattr(cloud, "view_centers", None),
            voxel_size=voxel_size,
            center_spread_limit=center_spread_limit,
            center_spread_relative_limit=center_spread_relative_limit,
            robust_low_percentile=robust_low_percentile,
            robust_high_percentile=robust_high_percentile,
            support_plane_z=support_plane_z,
            support_anchor_voxels=support_anchor_voxels,
        )
    return result


def segment_distance_xy(points_xy: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Return vectorized point-to-segment distances in the platform plane.

    English contract / 英文契约:
        Purpose: ``segment_distance_xy`` implements the segment distance xy step.
        Inputs: ``points_xy``, ``start``, ``end``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.asarray(points_xy, dtype=np.float64).reshape``, ``np.asarray``, ``float``, ``np.linalg.norm``, ``np.clip``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``segment_distance_xy`` 实现`segment`距离`xy`步骤。
        输入：``points_xy``、``start``、``end``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.asarray(points_xy, dtype=np.float64).reshape``、``np.asarray``、``float``、``np.linalg.norm``、``np.clip``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    a = np.asarray(start, dtype=np.float64)[:2]
    b = np.asarray(end, dtype=np.float64)[:2]
    delta = b - a
    denom = float(delta @ delta)
    if denom <= 1e-12:
        return np.linalg.norm(points - a, axis=1)
    t = np.clip(((points - a) @ delta) / denom, 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * delta), axis=1)


def corridor_intersects(
    occupancy: ObservedOccupancy,
    start: np.ndarray,
    end: np.ndarray,
    radius: float,
    z_min: float,
    z_max: float,
) -> bool:
    """Check a swept cylindrical corridor against observed occupied voxels.

    English contract / 英文契约:
        Purpose: ``corridor_intersects`` implements the corridor intersects step.
        Inputs: ``occupancy``, ``start``, ``end``, ``radius``, ``z_min``, ``z_max``.
        Output: Returns ``bool``.
        Flow: directly calls ``len``, ``float``, ``np.any``, ``segment_distance_xy``, ``bool``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``corridor_intersects`` 实现通道`intersects`步骤。
        输入：``occupancy``、``start``、``end``、``radius``、``z_min``、``z_max``。
        输出：返回 ``bool``。
        流程：直接调用 ``len``、``float``、``np.any``、``segment_distance_xy``、``bool``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    points = occupancy.voxel_points
    if len(points) == 0:
        return False
    z_mask = (points[:, 2] >= float(z_min) - occupancy.voxel_size) & (
        points[:, 2] <= float(z_max) + occupancy.voxel_size
    )
    if not np.any(z_mask):
        return False
    distances = segment_distance_xy(points[z_mask, :2], start, end)
    return bool(np.any(distances <= float(radius) + occupancy.voxel_size * 0.5))


def point_sets_distance_xy(a: np.ndarray, b: np.ndarray, stop_below: float | None = None) -> float:
    """Return minimum XY distance using bounded chunks to avoid large matrices.

    English contract / 英文契约:
        Purpose: ``point_sets_distance_xy`` implements the point sets distance xy step.
        Inputs: ``a``, ``b``, ``stop_below``.
        Output: Returns ``float``.
        Flow: directly calls ``np.asarray(a, dtype=np.float64).reshape``, ``np.asarray``, ``np.asarray(b, dtype=np.float64).reshape``, ``len``, ``float``, ``range``; contains 3 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``point_sets_distance_xy`` 实现点`sets`距离`xy`步骤。
        输入：``a``、``b``、``stop_below``。
        输出：返回 ``float``。
        流程：直接调用 ``np.asarray(a, dtype=np.float64).reshape``、``np.asarray``、``np.asarray(b, dtype=np.float64).reshape``、``len``、``float``、``range``；包含 3 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    points_a = np.asarray(a, dtype=np.float64).reshape(-1, 3)
    points_b = np.asarray(b, dtype=np.float64).reshape(-1, 3)
    if len(points_a) == 0 or len(points_b) == 0:
        return float("inf")
    best = float("inf")
    for start in range(0, len(points_a), 256):
        chunk = points_a[start : start + 256, :2]
        distances = np.linalg.norm(chunk[:, None, :] - points_b[None, :, :2], axis=2)
        best = min(best, float(np.min(distances)))
        if stop_below is not None and best <= float(stop_below):
            break
    return best


def translated_occupancy_on_platform(
    occupancy: ObservedOccupancy,
    translation_xy: np.ndarray,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    margin: float,
) -> bool:
    """Check every translated OBB corner against the known platform bounds.

    English contract / 英文契约:
        Purpose: ``translated_occupancy_on_platform`` implements the translated occupancy on platform step.
        Inputs: ``occupancy``, ``translation_xy``, ``x_range``, ``y_range``, ``margin``.
        Output: Returns ``bool``.
        Flow: directly calls ``occupancy.translated_corners_xy``, ``bool``, ``np.all``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``translated_occupancy_on_platform`` 实现`translated`占用`on``platform`步骤。
        输入：``occupancy``、``translation_xy``、``x_range``、``y_range``、``margin``。
        输出：返回 ``bool``。
        流程：直接调用 ``occupancy.translated_corners_xy``、``bool``、``np.all``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    corners = occupancy.translated_corners_xy(translation_xy)
    return bool(
        np.all(corners[:, 0] >= x_range[0] + margin)
        and np.all(corners[:, 0] <= x_range[1] - margin)
        and np.all(corners[:, 1] >= y_range[0] + margin)
        and np.all(corners[:, 1] <= y_range[1] - margin)
    )
