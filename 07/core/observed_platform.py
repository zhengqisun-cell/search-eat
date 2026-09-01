"""Observation-only platform support and boundary reconstruction.

This module is the information seam between wrist-camera RGB-D perception and
workspace NBV.  It accepts per-pixel platform geom-id labels, depth-derived
world points, camera calibration/pose, and a robot-reachable exploration grid.
It never accepts the MuJoCo platform pose, size, orientation, or geom extent.

本模块是腕部 RGB-D 感知与工作区 NBV 之间的信息接口。输入只包含
平台 geom-id 像素、深度反投影世界点、相机位姿/标定和机械臂可达
探索网格；不接受 MuJoCo 平台位姿、尺寸、旋转或 geom 外形。

Public interface / 公开接口:
    ``observe_platform_view`` classifies one camera frame.
    ``merge_platform_views`` accumulates frames and returns a dynamic support
    domain, unresolved continuation frontiers, and boundary-closure evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class PlatformViewEvidence:
    """Platform evidence extracted from one aligned RGB-D/segmentation frame.

    ``observed_cells`` are directly supported platform-top cells.
    ``outside_cells`` are cells whose plane intersection is visible before a
    farther background/non-platform surface, so they are known not to belong to
    the platform top. ``open_cells`` continue platform rays beyond the image.

    ``observed_cells`` 是直接看见的平台顶面网格；``outside_cells``
    是已证实不属于平台顶面的网格；``open_cells`` 表示平台在画面
    边缘仍连续，必须继续向外探索。
    """

    plane_z: float
    platform_points: np.ndarray
    observed_cells: frozenset[int]
    outside_cells: frozenset[int]
    resolved_cells: frozenset[int]
    open_cells: frozenset[int]
    touches_image_edges: tuple[str, ...]

    def to_json(self) -> dict[str, object]:
        """Return compact audit fields. / 返回紧凑的审计字段。"""

        return {
            "plane_z": float(self.plane_z),
            "platform_points": int(len(self.platform_points)),
            "observed_cells": len(self.observed_cells),
            "outside_cells": len(self.outside_cells),
            "resolved_cells": len(self.resolved_cells),
            "open_cells": len(self.open_cells),
            "touches_image_edges": list(self.touches_image_edges),
        }


@dataclass(frozen=True)
class PlatformEdgeLine:
    """One observed polygon-edge support line reconstructed from RGB-D cells.

    ``normal_xy`` points away from observed platform support and ``offset``
    defines the inside half-space ``normal_xy dot p <= offset``. Disconnected
    but collinear edge fragments contribute to the same line.

    ``normal_xy`` 指向平台外部，平台内部满足 ``normal_xy dot p <= offset``；
    被障碍截断但共线的短边缘片段会合并到同一条直线证据中。
    """

    normal_xy: tuple[float, float]
    offset: float
    point_count: int
    span: float
    mean_residual: float

    def to_json(self) -> dict[str, object]:
        """Return JSON-safe line evidence / 返回可序列化直线证据。"""

        return {
            "normal_xy": list(self.normal_xy),
            "offset": float(self.offset),
            "point_count": int(self.point_count),
            "span": float(self.span),
            "mean_residual": float(self.mean_residual),
        }


@dataclass(frozen=True)
class ObservedPlatformMap:
    """Accumulated platform map reconstructed without platform geometry truth."""

    plane_z: float | None
    observed_cells: frozenset[int]
    outside_cells: frozenset[int]
    pending_open_cells: frozenset[int]
    domain_cells: frozenset[int]
    boundary_complete: bool
    bounds_xy: tuple[tuple[float, float], tuple[float, float]] | None
    source_views: tuple[str, ...]
    boundary_inferred: bool = False
    boundary_inference_confidence: float = 0.0
    inferred_bounds_xy: tuple[
        tuple[float, float], tuple[float, float]
    ] | None = None
    observed_edge_sides: tuple[str, ...] = ()
    observed_edge_lines: tuple[PlatformEdgeLine, ...] = ()
    inferred_polygon_xy: tuple[tuple[float, float], ...] | None = None
    boundary_missing_ratio: float = 1.0
    boundary_inference_reason: str = "insufficient_evidence"

    def to_json(self) -> dict[str, object]:
        """Return JSON-safe map evidence. / 返回可序列化的平台地图证据。"""

        return {
            "plane_z": None if self.plane_z is None else float(self.plane_z),
            "observed_cells": len(self.observed_cells),
            "outside_cells": len(self.outside_cells),
            "pending_open_cells": len(self.pending_open_cells),
            "domain_cells": len(self.domain_cells),
            "boundary_complete": bool(self.boundary_complete),
            "boundary_inferred": bool(self.boundary_inferred),
            "boundary_inference_confidence": float(
                self.boundary_inference_confidence
            ),
            "bounds_xy": (
                None
                if self.bounds_xy is None
                else [list(self.bounds_xy[0]), list(self.bounds_xy[1])]
            ),
            "inferred_bounds_xy": (
                None
                if self.inferred_bounds_xy is None
                else [
                    list(self.inferred_bounds_xy[0]),
                    list(self.inferred_bounds_xy[1]),
                ]
            ),
            "observed_edge_sides": list(self.observed_edge_sides),
            "observed_edge_count": len(self.observed_edge_lines),
            "observed_edge_lines": [
                item.to_json() for item in self.observed_edge_lines
            ],
            "inferred_polygon_xy": (
                None
                if self.inferred_polygon_xy is None
                else [list(vertex) for vertex in self.inferred_polygon_xy]
            ),
            "boundary_missing_ratio": float(self.boundary_missing_ratio),
            "boundary_inference_reason": self.boundary_inference_reason,
            "source_views": list(self.source_views),
        }


def _estimate_top_plane_z(points: np.ndarray, bin_size: float) -> float | None:
    """Estimate the dominant upper horizontal surface from platform-id points.

    Height bins avoid using a known platform height and reject most side-wall
    samples.  Ties prefer the higher bin because the supported workspace is the
    platform top. / 高度分箱会抑制平台侧壁点，且在票数相同时
    选更高的平面；整个过程不使用预设平台高度。
    """

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return None
    step = max(float(bin_size), 1e-4)
    bins = np.floor(pts[:, 2] / step + 0.5).astype(np.int64)
    values, counts = np.unique(bins, return_counts=True)
    peak = int(np.max(counts))
    selected = int(np.max(values[counts == peak]))
    members = pts[bins == selected, 2]
    return float(np.median(members)) if len(members) else float(selected * step)


def _cell_ids_from_xy(
    xy: np.ndarray,
    *,
    shape: tuple[int, int],
    resolution: float,
    origin_xy: tuple[float, float],
) -> set[int]:
    """Quantize world XY samples into the robot-reachable lattice.

    将世界坐标 XY 样本量化到机械臂可达探索网格。
    """

    points = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    rows, cols = shape
    if len(points) == 0 or rows <= 0 or cols <= 0:
        return set()
    ix = np.floor((points[:, 0] - float(origin_xy[0])) / resolution).astype(np.int64)
    iy = np.floor((points[:, 1] - float(origin_xy[1])) / resolution).astype(np.int64)
    valid = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
    return {int(row * cols + col) for row, col in zip(iy[valid], ix[valid], strict=True)}


def _open_edge_cells(
    platform_top_mask: np.ndarray,
    world: np.ndarray,
    *,
    shape: tuple[int, int],
    resolution: float,
    origin_xy: tuple[float, float],
    band_pixels: int,
    minimum_rays: int,
) -> tuple[set[int], tuple[str, ...]]:
    """Extrapolate platform pixels that continue through an image boundary.

    A platform-to-background transition inside the image is a measured physical
    edge and creates no continuation. Platform pixels reaching an image border
    create three one-cell frontier steps beyond that border.

    画面内的平台到背景跳变是真实边界，不会生成 frontier；只有平台
    点连续到画面边缘时，才沿该方向向外生成三层待探索网格。
    """

    mask = np.asarray(platform_top_mask, dtype=bool)
    points = np.asarray(world, dtype=np.float64)
    height, width = mask.shape
    band = min(max(1, int(band_pixels)), max(1, height // 2), max(1, width // 2))
    required = max(1, int(minimum_rays))
    projected: list[np.ndarray] = []
    touched: list[str] = []

    def extend(outer_points: np.ndarray, inner_points: np.ndarray) -> None:
        """Extend one image-edge ray into workplane cells. / 向外延伸一条画面边缘射线。"""

        if len(outer_points) == 0 or len(inner_points) == 0:
            return
        outer_center = np.mean(outer_points[:, :2], axis=0)
        inner_center = np.mean(inner_points[:, :2], axis=0)
        direction = outer_center - inner_center
        norm = float(np.linalg.norm(direction))
        if norm < 0.25 * resolution:
            return
        direction /= norm
        projected.extend(
            outer_center + direction * resolution * step for step in (1.0, 2.0, 3.0)
        )

    edge_specs = (
        ("top", mask[:band, :], mask[band : 2 * band, :], True),
        ("bottom", mask[-band:, :], mask[-2 * band : -band, :], True),
        ("left", mask[:, :band], mask[:, band : 2 * band], False),
        ("right", mask[:, -band:], mask[:, -2 * band : -band], False),
    )
    for name, outer, inner, horizontal in edge_specs:
        continuity = (
            np.any(outer, axis=0) & np.any(inner, axis=0)
            if horizontal
            else np.any(outer, axis=1) & np.any(inner, axis=1)
        )
        if int(np.count_nonzero(continuity)) < required:
            continue
        touched.append(name)
        for index in np.flatnonzero(continuity):
            if horizontal:
                outer_slice = slice(0, band) if name == "top" else slice(height - band, height)
                inner_slice = slice(band, 2 * band) if name == "top" else slice(height - 2 * band, height - band)
                extend(points[outer_slice, index][outer[:, index]], points[inner_slice, index][inner[:, index]])
            else:
                outer_slice = slice(0, band) if name == "left" else slice(width - band, width)
                inner_slice = slice(band, 2 * band) if name == "left" else slice(width - 2 * band, width - band)
                extend(points[index, outer_slice][outer[index, :]], points[index, inner_slice][inner[index, :]])
    cells = _cell_ids_from_xy(
        np.asarray(projected, dtype=np.float64).reshape(-1, 2),
        shape=shape,
        resolution=resolution,
        origin_xy=origin_xy,
    )
    return cells, tuple(touched)


def observe_platform_view(
    *,
    world: np.ndarray,
    valid_depth: np.ndarray,
    segmentation_geom_ids: np.ndarray,
    platform_geom_id: int,
    camera_position: np.ndarray,
    camera_matrix: np.ndarray,
    fovy_degrees: float,
    grid_centers_xy: np.ndarray,
    grid_shape: tuple[int, int],
    grid_resolution: float,
    grid_origin_xy: tuple[float, float],
    plane_bin_size: float,
    plane_tolerance: float,
    projection_depth_tolerance: float,
    edge_band_pixels: int,
    minimum_edge_rays: int,
    minimum_platform_points: int,
) -> PlatformViewEvidence | None:
    """Classify one frame using only camera data and the platform geom id.

    Failure semantics / 失败语义:
        Fewer than ``minimum_platform_points`` platform-id samples returns
        ``None`` and contributes no platform geometry.
        平台 geom-id 点数不足时返回 ``None``，不猜测平台几何。
    """

    points = np.asarray(world, dtype=np.float64)
    valid = np.asarray(valid_depth, dtype=bool)
    geom_ids = np.asarray(segmentation_geom_ids, dtype=np.int64)
    platform_pixels = valid & (geom_ids == int(platform_geom_id))
    platform_points = points[platform_pixels]
    if len(platform_points) < max(3, int(minimum_platform_points)):
        return None
    plane_z = _estimate_top_plane_z(platform_points, plane_bin_size)
    if plane_z is None:
        return None
    top_mask = platform_pixels & (np.abs(points[..., 2] - plane_z) <= plane_tolerance)
    top_points = points[top_mask]
    if len(top_points) < max(3, int(minimum_platform_points)):
        return None

    centers = np.asarray(grid_centers_xy, dtype=np.float64).reshape(-1, 2)
    plane_world = np.column_stack(
        [centers, np.full(len(centers), plane_z, dtype=np.float64)]
    )
    camera_position = np.asarray(camera_position, dtype=np.float64).reshape(3)
    camera_matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    local = (plane_world - camera_position) @ camera_matrix
    expected_depth = -local[:, 2]
    height, width = valid.shape
    fovy = np.deg2rad(float(fovy_degrees))
    focal = 0.5 * float(height) / np.tan(0.5 * fovy)
    x_px = local[:, 0] / np.maximum(expected_depth, 1e-9) * focal + 0.5 * width
    y_px = -local[:, 1] / np.maximum(expected_depth, 1e-9) * focal + 0.5 * height
    in_image = (
        (expected_depth > 0.0)
        & (x_px >= 0.0)
        & (x_px < width)
        & (y_px >= 0.0)
        & (y_px < height)
    )
    indices = np.flatnonzero(in_image)
    sample_x = np.clip(np.rint(x_px[indices]).astype(np.int64), 0, width - 1)
    sample_y = np.clip(np.rint(y_px[indices]).astype(np.int64), 0, height - 1)
    sampled_geom = geom_ids[sample_y, sample_x]
    sampled_valid = valid[sample_y, sample_x]
    sampled_world = points[sample_y, sample_x]
    sampled_local = (sampled_world - camera_position) @ camera_matrix
    sampled_depth = -sampled_local[:, 2]
    sampled_top = (
        sampled_valid
        & (sampled_geom == int(platform_geom_id))
        & (np.abs(sampled_world[:, 2] - plane_z) <= plane_tolerance)
    )
    # A background ray or a surface measurably behind the support-plane
    # intersection proves that the queried XY cell is outside the platform top.
    # A nearer non-platform hit is an occluder and remains unknown.
    background = sampled_geom < 0
    farther_surface = sampled_valid & (
        sampled_depth >= expected_depth[indices] + projection_depth_tolerance
    )
    sampled_outside = (~sampled_top) & (background | farther_surface)
    observed_cells = _cell_ids_from_xy(
        top_points[:, :2],
        shape=grid_shape,
        resolution=grid_resolution,
        origin_xy=grid_origin_xy,
    )
    outside_cells = {int(indices[index]) for index in np.flatnonzero(sampled_outside)}
    resolved_cells = set(observed_cells) | outside_cells
    open_cells, touched = _open_edge_cells(
        top_mask,
        points,
        shape=grid_shape,
        resolution=grid_resolution,
        origin_xy=grid_origin_xy,
        band_pixels=edge_band_pixels,
        minimum_rays=minimum_edge_rays,
    )
    open_cells.difference_update(resolved_cells)
    return PlatformViewEvidence(
        plane_z=float(plane_z),
        platform_points=np.asarray(top_points, dtype=np.float64),
        observed_cells=frozenset(observed_cells),
        outside_cells=frozenset(outside_cells - observed_cells),
        resolved_cells=frozenset(resolved_cells),
        open_cells=frozenset(open_cells),
        touches_image_edges=touched,
    )


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Return a dependency-free 2-D monotonic-chain hull.

    使用单调链算法返回二维凸包，不引入额外依赖。
    """

    unique = sorted({(float(x), float(y)) for x, y in np.asarray(points).reshape(-1, 2)})
    if len(unique) <= 2:
        return np.asarray(unique, dtype=np.float64)

    def cross(origin, first, second) -> float:
        """Return the signed 2-D turn. / 返回二维有向转向量。"""

        return (first[0] - origin[0]) * (second[1] - origin[1]) - (
            first[1] - origin[1]
        ) * (second[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Return a mask for points inside an observed convex boundary.

    返回查询点是否位于观测凸边界内的布尔掩码。
    """

    query = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    poly = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if len(poly) < 3:
        return np.zeros(len(query), dtype=bool)
    inside = np.zeros(len(query), dtype=bool)
    x, y = query[:, 0], query[:, 1]
    xj, yj = poly[-1]
    for xi, yi in poly:
        crossing = ((yi > y) != (yj > y)) & (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
        )
        inside ^= crossing
        xj, yj = xi, yi
    return inside


def _infer_axis_aligned_platform_bounds(
    *,
    support_cells: set[int],
    outside_cells: set[int],
    pending_open_cells: set[int],
    grid_centers_xy: np.ndarray,
    source_view_count: int,
    minimum_views: int,
    minimum_edge_cells: int,
) -> tuple[
    tuple[tuple[float, float], tuple[float, float]] | None,
    float,
    tuple[str, ...],
]:
    """Infer a conservative rectangular boundary from camera evidence only.

    Inputs / 输入:
        RGB-D confirmed support cells, confirmed outside cells, unresolved
        image-edge frontiers, grid centers, and evidence thresholds.
    Outputs / 输出:
        Conservative XY bounds, confidence in ``[0, 1]``, and the locally
        measured edge sides. Missing sides extend only as far as an unresolved
        RGB-D continuation frontier (when one exists), otherwise they remain at
        observed support extrema. The function never extrapolates toward a
        known platform size.

    The model deliberately supports only an axis-aligned rectangular
    hypothesis. Rotated or irregular platforms receive a low confidence and
    remain unresolved instead of being forced into this prior.

    本函数只建立轴对齐矩形假设。局部的“支撑网格-平台外网格”
    相邻转换作为真实边缘证据；缺失边最多延伸到 RGB-D 已发现但尚未
    看清的连续 frontier，否则只取已观测支撑极值，不会向预知平台
    尺寸外推。
    """

    centers = np.asarray(grid_centers_xy, dtype=np.float64).reshape(-1, 2)
    if len(support_cells) < 3 or len(centers) < 3:
        return None, 0.0, ()
    xs = np.unique(np.round(centers[:, 0], decimals=9))
    ys = np.unique(np.round(centers[:, 1], decimals=9))
    rows, cols = len(ys), len(xs)
    if rows * cols != len(centers) or rows < 2 or cols < 2:
        return None, 0.0, ()
    dx = float(np.median(np.diff(xs)))
    dy = float(np.median(np.diff(ys)))
    edge_positions: dict[str, list[float]] = {
        "left": [],
        "right": [],
        "bottom": [],
        "top": [],
    }
    outside = set(outside_cells)
    for cell in support_cells:
        if cell < 0 or cell >= len(centers):
            continue
        row, col = divmod(int(cell), cols)
        x, y = centers[int(cell)]
        if col > 0 and cell - 1 in outside:
            edge_positions["left"].append(float(x - 0.5 * dx))
        if col + 1 < cols and cell + 1 in outside:
            edge_positions["right"].append(float(x + 0.5 * dx))
        if row > 0 and cell - cols in outside:
            edge_positions["bottom"].append(float(y - 0.5 * dy))
        if row + 1 < rows and cell + cols in outside:
            edge_positions["top"].append(float(y + 0.5 * dy))

    required = max(1, int(minimum_edge_cells))
    known_sides = tuple(
        name
        for name in ("left", "right", "bottom", "top")
        if len(edge_positions[name]) >= required
    )
    hypothesis_cells = set(support_cells) | set(pending_open_cells)
    hypothesis_xy = centers[np.asarray(sorted(hypothesis_cells), dtype=np.int64)]
    hypothesis_bounds = (
        float(np.min(hypothesis_xy[:, 0]) - 0.5 * dx),
        float(np.max(hypothesis_xy[:, 0]) + 0.5 * dx),
        float(np.min(hypothesis_xy[:, 1]) - 0.5 * dy),
        float(np.max(hypothesis_xy[:, 1]) + 0.5 * dy),
    )
    inferred = (
        (
            (
                float(np.median(edge_positions["left"]))
                if "left" in known_sides
                else hypothesis_bounds[0]
            ),
            (
                float(np.median(edge_positions["right"]))
                if "right" in known_sides
                else hypothesis_bounds[1]
            ),
        ),
        (
            (
                float(np.median(edge_positions["bottom"]))
                if "bottom" in known_sides
                else hypothesis_bounds[2]
            ),
            (
                float(np.median(edge_positions["top"]))
                if "top" in known_sides
                else hypothesis_bounds[3]
            ),
        ),
    )
    if inferred[0][1] <= inferred[0][0] or inferred[1][1] <= inferred[1][0]:
        return None, 0.0, known_sides

    side_fraction = len(known_sides) / 4.0
    edge_strength = (
        float(
            np.mean(
                [
                    min(1.0, len(edge_positions[name]) / float(required))
                    for name in known_sides
                ]
            )
        )
        if known_sides
        else 0.0
    )
    view_strength = min(1.0, source_view_count / max(1.0, float(minimum_views)))
    open_ratio = len(pending_open_cells) / max(
        1.0, float(len(support_cells) + len(pending_open_cells))
    )
    confidence = float(
        np.clip(
            0.55 * side_fraction
            + 0.20 * edge_strength
            + 0.15 * view_strength
            + 0.10 * (1.0 - open_ratio),
            0.0,
            1.0,
        )
    )
    return inferred, confidence, known_sides


def _platform_transition_points(
    *,
    support_cells: set[int],
    outside_cells: set[int],
    grid_centers_xy: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return midpoints of local platform-support to outside transitions.

    Inputs / 输入:
        Platform support cells, camera-confirmed outside cells, and the regular
        exploration grid centers.
    Outputs / 输出:
        Unique XY transition samples and the grid resolution. Occluder cells
        are absent from ``outside_cells`` and therefore never create an edge.

    障碍像素不会进入 ``outside_cells``，因此障碍轮廓不会被误当成平台边。
    """

    centers = np.asarray(grid_centers_xy, dtype=np.float64).reshape(-1, 2)
    if len(centers) < 4:
        return np.empty((0, 2), dtype=np.float64), 0.0
    xs = np.unique(np.round(centers[:, 0], decimals=9))
    ys = np.unique(np.round(centers[:, 1], decimals=9))
    rows, cols = len(ys), len(xs)
    if rows * cols != len(centers) or rows < 2 or cols < 2:
        return np.empty((0, 2), dtype=np.float64), 0.0
    resolution = float(min(np.median(np.diff(xs)), np.median(np.diff(ys))))
    outside = set(int(cell) for cell in outside_cells)
    samples: list[np.ndarray] = []
    for cell in sorted(int(item) for item in support_cells):
        if cell < 0 or cell >= len(centers):
            continue
        row, col = divmod(cell, cols)
        neighbors = []
        if col > 0:
            neighbors.append(cell - 1)
        if col + 1 < cols:
            neighbors.append(cell + 1)
        if row > 0:
            neighbors.append(cell - cols)
        if row + 1 < rows:
            neighbors.append(cell + cols)
        for neighbor in neighbors:
            if neighbor in outside:
                samples.append(0.5 * (centers[cell] + centers[neighbor]))
    if not samples:
        return np.empty((0, 2), dtype=np.float64), resolution
    unique = np.unique(np.round(np.asarray(samples), decimals=9), axis=0)
    return np.asarray(unique, dtype=np.float64), resolution


def _fit_edge_line(
    points: np.ndarray,
    support_center: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray, float, float]:
    """Fit and outward-orient one line from deterministic inlier samples.

    输出外法向、偏移、切向、跨度和平均残差。
    """

    samples = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    center = np.mean(samples, axis=0)
    _, _, vh = np.linalg.svd(samples - center, full_matrices=False)
    tangent = np.asarray(vh[0], dtype=np.float64)
    tangent /= max(float(np.linalg.norm(tangent)), 1e-9)
    normal = np.array([tangent[1], -tangent[0]], dtype=np.float64)
    offset = float(np.median(samples @ normal))
    if float(np.dot(normal, support_center)) > offset:
        normal *= -1.0
        offset *= -1.0
    projections = samples @ tangent
    span = float(np.max(projections) - np.min(projections))
    residual = float(np.mean(np.abs(samples @ normal - offset)))
    return normal, offset, tangent, span, residual


def _extract_platform_edge_lines(
    *,
    transition_points: np.ndarray,
    support_points: np.ndarray,
    resolution: float,
    minimum_edge_points: int,
    maximum_edges: int = 10,
) -> tuple[PlatformEdgeLine, ...]:
    """Merge short collinear transition fragments into polygon edge lines.

    A deterministic local-pair consensus search replaces random RANSAC. Local
    pairs propose tangents; all transition samples vote for each full line, so
    two fragments separated by an occluder still reinforce one hypothesis.

    使用确定性的局部点对一致性搜索。局部点对提出方向，全部过渡点共同
    投票，因此被障碍隔开的两段共线边缘仍会合并。
    """

    points = np.asarray(transition_points, dtype=np.float64).reshape(-1, 2)
    support = np.asarray(support_points, dtype=np.float64).reshape(-1, 2)
    required = max(2, int(minimum_edge_points))
    if len(points) < required or len(support) == 0 or resolution <= 0.0:
        return ()
    support_center = np.median(support, axis=0)
    tolerance = 0.55 * float(resolution)
    remaining = np.arange(len(points), dtype=np.int64)
    lines: list[PlatformEdgeLine] = []
    while len(remaining) >= required and len(lines) < max(3, int(maximum_edges)):
        active = points[remaining]
        pair_candidates: set[tuple[int, int]] = set()
        distances = np.linalg.norm(active[:, None, :] - active[None, :, :], axis=2)
        for local_i in range(len(active)):
            nearest = np.argsort(distances[local_i])[1:8]
            for local_j in nearest:
                if distances[local_i, local_j] >= 0.75 * resolution:
                    pair_candidates.add(tuple(sorted((int(local_i), int(local_j)))))
        best: tuple[tuple[int, float, int, int], np.ndarray] | None = None
        for local_i, local_j in sorted(pair_candidates):
            delta = active[local_j] - active[local_i]
            length = float(np.linalg.norm(delta))
            if length < 0.75 * resolution:
                continue
            tangent = delta / length
            normal = np.array([tangent[1], -tangent[0]], dtype=np.float64)
            offset = float(np.dot(normal, active[local_i]))
            residuals = np.abs(active @ normal - offset)
            inliers = np.flatnonzero(residuals <= tolerance)
            if len(inliers) < required:
                continue
            span = float(np.ptp(active[inliers] @ tangent))
            if span < 0.75 * resolution * max(1, required - 1):
                continue
            key = (len(inliers), span, -local_i, -local_j)
            if best is None or key > best[0]:
                best = (key, inliers)
        if best is None:
            break
        inliers = best[1]
        line_points = active[inliers]
        normal, offset, _, span, residual = _fit_edge_line(
            line_points,
            support_center,
        )
        lines.append(
            PlatformEdgeLine(
                normal_xy=(float(normal[0]), float(normal[1])),
                offset=float(offset),
                point_count=int(len(inliers)),
                span=float(span),
                mean_residual=float(residual),
            )
        )
        # A transition sample near a polygon corner can be within the broad
        # consensus tolerance of two legitimate edges. Remove only samples
        # tightly supported by the final fitted line, so the neighbouring edge
        # still retains its short fragment. / 多边形角点附近的样本可能同时
        # 落入两条真实边的宽松一致性带；这里只移除紧贴最终拟合线的样本，
        # 保留它对相邻边的证据。
        fitted_residuals = np.abs(active @ normal - offset)
        consumed = fitted_residuals <= 0.25 * float(resolution)
        if int(np.count_nonzero(consumed)) < required:
            consumed = np.zeros(len(active), dtype=bool)
            consumed[inliers] = True
        keep = ~consumed
        remaining = remaining[keep]

    # Keep one strongest line when numerical stair steps produce near-duplicate
    # normal/offset hypotheses for the same physical polygon edge.
    # 网格台阶可能为同一物理边产生近似直线；这里只保留证据最强的一条。
    deduplicated: list[PlatformEdgeLine] = []
    for line in sorted(lines, key=lambda item: (-item.point_count, -item.span)):
        normal = np.asarray(line.normal_xy, dtype=np.float64)
        duplicate = False
        for old in deduplicated:
            old_normal = np.asarray(old.normal_xy, dtype=np.float64)
            if (
                float(np.dot(normal, old_normal)) >= np.cos(np.deg2rad(10.0))
                and abs(float(line.offset) - float(old.offset))
                <= 1.25 * resolution
            ):
                duplicate = True
                break
        if not duplicate:
            deduplicated.append(line)
    deduplicated.sort(
        key=lambda item: float(np.arctan2(item.normal_xy[1], item.normal_xy[0]))
    )
    return tuple(deduplicated)


def _closed_polygon_from_edge_lines(
    edge_lines: Sequence[PlatformEdgeLine],
    *,
    support_points: np.ndarray,
    resolution: float,
) -> tuple[tuple[float, float], ...] | None:
    """Intersect ordered observed half-planes into one closed convex polygon.

    Missing or mutually inconsistent edges return ``None``. This is the key
    guard that prevents one accurate edge from inventing the rest of a table.

    缺边或互相矛盾的直线返回 ``None``，防止根据一条准确边缘虚构整个平台。
    """

    lines = tuple(edge_lines)
    if len(lines) < 3:
        return None
    vertices: list[np.ndarray] = []
    tolerance = 1.5 * max(float(resolution), 1e-6)
    for index, first in enumerate(lines):
        second = lines[(index + 1) % len(lines)]
        matrix = np.asarray([first.normal_xy, second.normal_xy], dtype=np.float64)
        determinant = float(np.linalg.det(matrix))
        if abs(determinant) < np.sin(np.deg2rad(12.0)):
            return None
        vertex = np.linalg.solve(
            matrix,
            np.array([first.offset, second.offset], dtype=np.float64),
        )
        if any(
            float(np.dot(np.asarray(line.normal_xy), vertex))
            > float(line.offset) + tolerance
            for line in lines
        ):
            return None
        vertices.append(vertex)
    polygon = np.asarray(vertices, dtype=np.float64)
    if len(polygon) < 3:
        return None
    area = 0.5 * abs(
        float(
            np.dot(polygon[:, 0], np.roll(polygon[:, 1], -1))
            - np.dot(polygon[:, 1], np.roll(polygon[:, 0], -1))
        )
    )
    if area < 4.0 * resolution * resolution:
        return None
    support = np.asarray(support_points, dtype=np.float64).reshape(-1, 2)
    if len(support):
        inside = _points_in_polygon(support, polygon)
        near_boundary = np.ones(len(support), dtype=bool)
        for line in lines:
            near_boundary &= (
                support @ np.asarray(line.normal_xy, dtype=np.float64)
                <= float(line.offset) + tolerance
            )
        if float(np.mean(inside | near_boundary)) < 0.98:
            return None
    return tuple((float(point[0]), float(point[1])) for point in polygon)


def _select_consistent_edge_polygon(
    edge_lines: Sequence[PlatformEdgeLine],
    *,
    support_points: np.ndarray,
    transition_points: np.ndarray,
    resolution: float,
) -> tuple[
    tuple[tuple[float, float], ...] | None,
    tuple[PlatformEdgeLine, ...],
]:
    """Select the largest line subset consistent with all observed evidence.

    A few boundary samples can accidentally align across two real edges. The
    resulting false line usually cuts away other measured transition points.
    We therefore test deterministic line subsets from most edges to fewest and
    retain the strongest subset whose polygon contains both platform support
    and every measured edge transition within grid tolerance.

    少量边缘点可能偶然跨两条真实边共线，产生会切掉其它边缘观测的假直线。
    本函数按边数从多到少检查确定性子集，保留同时容纳平台支撑和全部实测
    边缘转换点的最强闭合多边形。
    """

    lines = tuple(edge_lines)
    if len(lines) < 3:
        return None, lines
    validation = np.vstack(
        [
            np.asarray(support_points, dtype=np.float64).reshape(-1, 2),
            np.asarray(transition_points, dtype=np.float64).reshape(-1, 2),
        ]
    )
    for edge_count in range(len(lines), 2, -1):
        accepted: list[
            tuple[
                tuple[float, float, float],
                tuple[tuple[float, float], ...],
                tuple[PlatformEdgeLine, ...],
            ]
        ] = []
        for indices in combinations(range(len(lines)), edge_count):
            subset = tuple(lines[index] for index in indices)
            polygon = _closed_polygon_from_edge_lines(
                subset,
                support_points=validation,
                resolution=resolution,
            )
            if polygon is None:
                continue
            strength = float(sum(line.point_count for line in subset))
            residual = float(sum(line.mean_residual for line in subset))
            span = float(sum(line.span for line in subset))
            accepted.append(((strength, -residual, span), polygon, subset))
        if accepted:
            _, polygon, subset = max(accepted, key=lambda item: item[0])
            return polygon, subset
    return None, lines


def _infer_convex_platform_polygon(
    *,
    support_cells: set[int],
    outside_cells: set[int],
    grid_centers_xy: np.ndarray,
    source_view_count: int,
    minimum_views: int,
    minimum_edge_points: int,
) -> tuple[
    tuple[tuple[float, float], ...] | None,
    float,
    tuple[PlatformEdgeLine, ...],
]:
    """Infer a convex polygon when every physical edge has a short RGB-D trace.

    输入平台支撑/外部网格与多视角数；输出闭合凸多边形、置信度及逐边直线。
    """

    centers = np.asarray(grid_centers_xy, dtype=np.float64).reshape(-1, 2)
    valid_support = sorted(
        cell for cell in support_cells if 0 <= int(cell) < len(centers)
    )
    if len(valid_support) < 3:
        return None, 0.0, ()
    transition_points, resolution = _platform_transition_points(
        support_cells=set(valid_support),
        outside_cells=outside_cells,
        grid_centers_xy=centers,
    )
    support_points = centers[np.asarray(valid_support, dtype=np.int64)]
    edge_lines = _extract_platform_edge_lines(
        transition_points=transition_points,
        support_points=support_points,
        resolution=resolution,
        minimum_edge_points=minimum_edge_points,
    )
    polygon, selected_lines = _select_consistent_edge_polygon(
        edge_lines,
        support_points=support_points,
        transition_points=transition_points,
        resolution=resolution,
    )
    if polygon is None:
        return None, 0.0, edge_lines
    edge_lines = selected_lines
    required = max(2, int(minimum_edge_points))
    line_strength = float(
        np.mean(
            [min(1.0, line.point_count / float(required)) for line in edge_lines]
        )
    )
    residual_strength = float(
        np.mean(
            [
                max(0.0, 1.0 - line.mean_residual / max(resolution, 1e-6))
                for line in edge_lines
            ]
        )
    )
    view_strength = min(
        1.0,
        float(source_view_count) / max(1.0, float(minimum_views)),
    )
    confidence = float(
        np.clip(
            0.40 * line_strength
            + 0.25 * residual_strength
            + 0.20 * view_strength
            + 0.15,
            0.0,
            1.0,
        )
    )
    return polygon, confidence, edge_lines


def _edge_lines_are_axis_aligned(
    edge_lines: Sequence[PlatformEdgeLine],
    *,
    tolerance_degrees: float = 10.0,
) -> bool:
    """Return whether four fitted edge normals match the world XY axes.

    This prevents a rotated polygon from being mistaken for the legacy
    axis-aligned rectangle merely because it has transitions on four cardinal
    grid-neighbour directions. / 防止旋转多边形仅因网格四邻域均有跳变，
    就被旧矩形逻辑误判为轴对齐平台。
    """

    if len(edge_lines) != 4:
        return False
    threshold = float(np.cos(np.deg2rad(max(0.0, tolerance_degrees))))
    return all(
        max(abs(float(line.normal_xy[0])), abs(float(line.normal_xy[1])))
        >= threshold
        for line in edge_lines
    )


def merge_platform_views(
    view_records: Sequence[tuple[str, PlatformViewEvidence]],
    *,
    grid_centers_xy: np.ndarray,
    support_cells: Iterable[int] = (),
    minimum_views: int = 1,
    inference_enabled: bool = False,
    inference_minimum_views: int = 3,
    inference_minimum_edge_cells: int = 3,
    inference_minimum_confidence: float = 0.78,
    inference_near_complete_minimum_views: int = 2,
    inference_near_complete_max_open_ratio: float = 0.10,
) -> ObservedPlatformMap:
    """Fuse ordered per-view evidence and decide whether the boundary is closed.

    Earlier open-frontier cells disappear only when a later frame explicitly
    resolves them as platform or outside. Current support is rasterized through
    a convex hull, which supports a rotated rectangular platform and other
    convex worktops without accepting their true pose or dimensions.

    早期视角的开放 frontier 只有在后续视角明确看到“平台或平台外”时才会
    被消除。当前支撑域使用凸包网格化，可表达旋转矩形或其他凸平台，
    不需要读取其真实位姿与尺寸。
    """

    observed: set[int] = set()
    outside: set[int] = set()
    pending_open: set[int] = set()
    plane_values: list[float] = []
    source_names: list[str] = []
    for name, evidence in view_records:
        source_names.append(str(name))
        plane_values.append(float(evidence.plane_z))
        resolved = set(evidence.resolved_cells)
        pending_open.difference_update(resolved)
        observed.update(evidence.observed_cells)
        outside.update(evidence.outside_cells)
        outside.difference_update(observed)
        pending_open.update(set(evidence.open_cells) - resolved - outside)
        # A frontier generated at the current image edge may already have been
        # resolved by an earlier camera view. Resolve against the accumulated
        # map, not only the current frame, or old evidence is accidentally
        # reintroduced as a new frontier.
        # 当前画面边缘生成的 frontier 可能已被早期视角看清；
        # 必须用全局累积地图抵消，否则会把旧问题重新当成未知。
        pending_open.difference_update(observed | outside)

    centers = np.asarray(grid_centers_xy, dtype=np.float64).reshape(-1, 2)
    support = set(observed) | {int(cell) for cell in support_cells}
    inferred_bounds, inference_confidence, observed_edge_sides = (
        _infer_axis_aligned_platform_bounds(
            support_cells=support,
            outside_cells=outside,
            pending_open_cells=pending_open,
            grid_centers_xy=centers,
            source_view_count=len(set(source_names)),
            minimum_views=inference_minimum_views,
            minimum_edge_cells=inference_minimum_edge_cells,
        )
    )
    inferred_polygon, polygon_confidence, observed_edge_lines = (
        _infer_convex_platform_polygon(
            support_cells=support,
            outside_cells=outside,
            grid_centers_xy=centers,
            source_view_count=len(set(source_names)),
            minimum_views=inference_minimum_views,
            minimum_edge_points=inference_minimum_edge_cells,
        )
    )
    # Merely seeing unrelated background on all four cardinal sides does not
    # close the platform boundary: a hidden platform strip may still lie
    # between that background and the observed support. Closure requires local
    # support-to-outside transitions on all four sides.
    # 四个方向看到背景并不等于平台边界闭合；背景与已见支撑之间仍可能藏着
    # 一条平台。只有四边都出现局部“平台支撑 -> 平台外”转换才可直接闭合。
    measured_rectangular_boundary = bool(
        len(observed_edge_sides) == 4
        and (
            inferred_polygon is None
            or _edge_lines_are_axis_aligned(observed_edge_lines)
        )
    )
    polygon_inference_accepted = bool(
        bool(inference_enabled)
        and inferred_polygon is not None
        and len(set(source_names)) >= max(1, int(inference_minimum_views))
        and polygon_confidence + 1e-9 >= float(inference_minimum_confidence)
    )
    if measured_rectangular_boundary or polygon_inference_accepted:
        pending_open.clear()
    seed = support | pending_open
    domain = set(seed)
    if len(seed) >= 3:
        hull = _convex_hull(centers[np.asarray(sorted(seed), dtype=np.int64)])
        if len(hull) >= 3:
            domain.update(int(index) for index in np.flatnonzero(_points_in_polygon(centers, hull)))
    # A three- or four-sided RGB-D rectangle hypothesis defines where platform
    # may exist, not where it has already been observed. Rasterize its interior
    # into the domain so occluded cells remain explicit ``unknown`` cells.
    # 三边或四边的 RGB-D 矩形假设只定义“平台可能存在的区域”，不代表这些
    # 网格已经扫描。将内部加入 domain 后，被遮挡部分会正确保留为 unknown。
    if inferred_bounds is not None and len(observed_edge_sides) >= 3:
        inside_inferred = (
            (centers[:, 0] >= float(inferred_bounds[0][0]) - 1e-9)
            & (centers[:, 0] <= float(inferred_bounds[0][1]) + 1e-9)
            & (centers[:, 1] >= float(inferred_bounds[1][0]) - 1e-9)
            & (centers[:, 1] <= float(inferred_bounds[1][1]) + 1e-9)
        )
        domain.update(int(index) for index in np.flatnonzero(inside_inferred))
    if inferred_polygon is not None and (
        measured_rectangular_boundary or polygon_inference_accepted
    ):
        polygon_xy = np.asarray(inferred_polygon, dtype=np.float64)
        domain.update(
            int(index)
            for index in np.flatnonzero(_points_in_polygon(centers, polygon_xy))
        )
    domain.difference_update(outside)
    pending_open.intersection_update(domain | set(seed))
    bounds = None
    if domain:
        domain_points = centers[np.asarray(sorted(domain), dtype=np.int64)]
        bounds = (
            (float(np.min(domain_points[:, 0])), float(np.max(domain_points[:, 0]))),
            (float(np.min(domain_points[:, 1])), float(np.max(domain_points[:, 1]))),
        )
    boundary_complete = bool(
        len(observed) > 0
        and len(set(source_names)) >= max(1, int(minimum_views))
        and measured_rectangular_boundary
    )
    inference_has_enough_views = bool(
        len(set(source_names)) >= max(1, int(inference_minimum_views))
        or len(observed_edge_sides) == 4
    )
    # Compare unresolved frontier cells with the full observation-derived
    # platform hypothesis, including the interpolated convex interior. Using
    # only raw support pixels would exaggerate a short missing edge.
    # 缺口比例以观测推导的整个平台域为分母（包含凸包内部），
    # 避免只用稀疏原始支撑点时夸大少量边界缺口。
    boundary_missing_ratio = len(pending_open) / max(1.0, float(len(domain)))
    near_complete = bool(
        len(observed_edge_sides) >= 3
        and len(set(source_names))
        >= max(1, int(inference_near_complete_minimum_views))
        and boundary_missing_ratio
        <= float(inference_near_complete_max_open_ratio) + 1e-9
    )
    inference_has_enough_views = bool(
        inference_has_enough_views or near_complete
    )
    rectangular_boundary_inferred = bool(
        bool(inference_enabled)
        and not boundary_complete
        and inferred_bounds is not None
        and len(observed_edge_sides) >= 3
        and inference_has_enough_views
        and inference_confidence + 1e-9 >= float(inference_minimum_confidence)
    )
    boundary_inferred = bool(
        not boundary_complete
        and (rectangular_boundary_inferred or polygon_inference_accepted)
    )
    if polygon_inference_accepted:
        polygon_xy = np.asarray(inferred_polygon, dtype=np.float64)
        inferred_bounds = (
            (
                float(np.min(polygon_xy[:, 0])),
                float(np.max(polygon_xy[:, 0])),
            ),
            (
                float(np.min(polygon_xy[:, 1])),
                float(np.max(polygon_xy[:, 1])),
            ),
        )
        inference_confidence = polygon_confidence
    if boundary_complete:
        inference_reason = "direct_boundary_complete"
    elif polygon_inference_accepted:
        inference_reason = "multi_edge_polygon_inference"
    elif rectangular_boundary_inferred and near_complete:
        inference_reason = "near_complete_boundary_filled"
    elif rectangular_boundary_inferred:
        inference_reason = "multi_view_conservative_inference"
    elif inferred_bounds is None:
        inference_reason = "bounds_hypothesis_unavailable"
    elif len(observed_edge_sides) < 3:
        inference_reason = "insufficient_observed_edges"
    elif not inference_has_enough_views:
        inference_reason = "insufficient_independent_views"
    elif inference_confidence + 1e-9 < float(inference_minimum_confidence):
        inference_reason = "inference_confidence_below_threshold"
    else:
        inference_reason = "boundary_inference_rejected"
    return ObservedPlatformMap(
        plane_z=(float(np.median(plane_values)) if plane_values else None),
        observed_cells=frozenset(observed),
        outside_cells=frozenset(outside),
        pending_open_cells=frozenset(pending_open),
        domain_cells=frozenset(domain),
        boundary_complete=boundary_complete,
        bounds_xy=bounds,
        source_views=tuple(dict.fromkeys(source_names)),
        boundary_inferred=boundary_inferred,
        boundary_inference_confidence=inference_confidence,
        inferred_bounds_xy=inferred_bounds,
        observed_edge_sides=observed_edge_sides,
        observed_edge_lines=observed_edge_lines,
        inferred_polygon_xy=inferred_polygon,
        boundary_missing_ratio=boundary_missing_ratio,
        boundary_inference_reason=inference_reason,
    )
