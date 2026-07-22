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
        return np.array(
            [self.obb_center_xy[0], self.obb_center_xy[1], float(np.mean(self.z_range))],
            dtype=np.float64,
        )

    @property
    def half(self) -> np.ndarray:
        return np.array(
            [self.obb_half_xy[0], self.obb_half_xy[1], max(float(np.ptp(self.z_range)) * 0.5, 0.004)],
            dtype=np.float64,
        )

    @property
    def obb_corners_xy(self) -> np.ndarray:
        signs = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]])
        local = signs * self.obb_half_xy
        return self.obb_center_xy + local @ self.obb_axes_xy.T

    def translated_corners_xy(self, translation_xy: np.ndarray) -> np.ndarray:
        return self.obb_corners_xy + np.asarray(translation_xy, dtype=np.float64)[:2]


def _finite_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return pts[np.all(np.isfinite(pts), axis=1)]


def voxel_downsample(points: np.ndarray, voxel_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Return one centroid and integer key for every occupied voxel."""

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
    xy = np.asarray(points, dtype=np.float64)[:, :2]
    center = np.median(xy, axis=0)
    centered = xy - center
    if len(xy) < 3 or float(np.linalg.norm(centered)) < 1e-9:
        axes = np.eye(2, dtype=np.float64)
    else:
        covariance = np.cov(centered, rowvar=False)
        values, vectors = np.linalg.eigh(covariance)
        axes = vectors[:, np.argsort(values)[::-1]]
        if np.linalg.det(axes) < 0.0:
            axes[:, 1] *= -1.0
    projected = centered @ axes
    low, high = np.percentile(projected, [2.0, 98.0], axis=0)
    local_center = (low + high) * 0.5
    world_center = center + axes @ local_center
    half = np.maximum((high - low) * 0.5, 0.004)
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
) -> ObservedOccupancy:
    """Build a robust occupancy without consulting simulator object truth."""

    raw = _finite_points(points)
    if len(raw) == 0:
        raise ValueError(f"cannot build occupancy for empty object {name!r}")
    raw_mins = raw.min(axis=0)
    raw_maxs = raw.max(axis=0)
    low, high = np.percentile(raw, [5.0, 95.0], axis=0)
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
) -> dict[str, ObservedOccupancy]:
    """Build occupancies from objects exposing name/points/source_views."""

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
        )
    return result


def segment_distance_xy(points_xy: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Return vectorized point-to-segment distances in the platform plane."""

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
    """Check a swept cylindrical corridor against observed occupied voxels."""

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
    """Return minimum XY distance using bounded chunks to avoid large matrices."""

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
    """Check every translated OBB corner against the known platform bounds."""

    corners = occupancy.translated_corners_xy(translation_xy)
    return bool(
        np.all(corners[:, 0] >= x_range[0] + margin)
        and np.all(corners[:, 0] <= x_range[1] - margin)
        and np.all(corners[:, 1] >= y_range[0] + margin)
        and np.all(corners[:, 1] <= y_range[1] - margin)
    )
