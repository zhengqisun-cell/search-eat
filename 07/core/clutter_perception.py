"""RGB-D and segmentation perception for cluttered 07 scenes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import config as cfg
from geometry_cloud import point_cloud
from observed_occupancy import ObservedOccupancy, build_observed_occupancy, voxel_downsample, point_sets_distance_xy
from rgbd_perception import camera_points, magenta_target_mask


PLAT_TOP = cfg.PLAT_TOP
WRIST_CAMERA_NAME = "wrist_cam"


@dataclass
class ClutterAABB:
    name: str
    geom_id: int
    points: np.ndarray
    mins: np.ndarray
    maxs: np.ndarray
    occupancy: ObservedOccupancy | None = None
    raw_mins: np.ndarray | None = None
    raw_maxs: np.ndarray | None = None

    @property
    def center(self) -> np.ndarray:
        return (self.mins + self.maxs) / 2.0

    @property
    def half(self) -> np.ndarray:
        return np.maximum((self.maxs - self.mins) / 2.0, 0.004)


@dataclass
class ObjectCloud:
    """Visible point cloud for one object observed by wrist RGB-D scans.

    Inputs:
        name: stable object id, such as target_body or clutter_03.
        points/colors: fused visible surface samples in world coordinates.
        source_views: observation view names that contributed points.

    Output:
        Consumers use mins/maxs/point_count for planning and debug summaries.
    """

    name: str
    geom_id: int | None
    points: np.ndarray
    colors: np.ndarray | None
    mins: np.ndarray
    maxs: np.ndarray
    source_views: tuple[str, ...]
    is_target: bool = False
    view_centers: np.ndarray | None = None
    occupancy: ObservedOccupancy | None = None

    @property
    def point_count(self) -> int:
        return int(len(self.points))


def blocker_name_from_geom(name: str) -> str:
    if not name.startswith("clutter_"):
        return name
    parts = name.split("_")
    if len(parts) >= 2 and parts[1].isdigit():
        return "_".join(parts[:2])
    return name


def _clutter_geom_ids(model) -> dict[int, str]:
    ids: dict[int, str] = {}
    for geom_id in range(model.ngeom):
        name = model.geom(geom_id).name
        if name.startswith("clutter_"):
            ids[int(geom_id)] = blocker_name_from_geom(name)
    return ids


def _object_cloud(
    name: str,
    geom_id: int | None,
    points: np.ndarray,
    colors: np.ndarray | None = None,
    source_views: tuple[str, ...] = (),
    is_target: bool = False,
    view_centers: np.ndarray | None = None,
) -> ObjectCloud | None:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return None
    cols = None if colors is None else np.asarray(colors, dtype=np.float64)
    return ObjectCloud(
        name=name,
        geom_id=geom_id,
        points=pts,
        colors=cols,
        mins=pts.min(axis=0),
        maxs=pts.max(axis=0),
        source_views=source_views,
        is_target=is_target,
        view_centers=view_centers,
    )


def workspace_grid(
    x_range: tuple[float, float] = cfg.PLATFORM_X_RANGE,
    y_range: tuple[float, float] = cfg.PLATFORM_Y_RANGE,
    resolution: float = cfg.WORKSPACE_SCAN_GRID_RESOLUTION,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Return XY cell centers covering the platform scan area."""

    xs = np.arange(x_range[0] + resolution * 0.5, x_range[1], resolution, dtype=np.float64)
    ys = np.arange(y_range[0] + resolution * 0.5, y_range[1], resolution, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
    return np.column_stack([grid_x.ravel(), grid_y.ravel()]), (len(ys), len(xs))


def _points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    if len(polygon) < 3 or len(points) == 0:
        return np.zeros(len(points), dtype=bool)
    inside = np.zeros(len(points), dtype=bool)
    x = points[:, 0]
    y = points[:, 1]
    xj, yj = polygon[-1]
    for xi, yi in polygon:
        crosses = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi)
        inside ^= crosses
        xj, yj = xi, yi
    return inside


def camera_workspace_cells(
    mujoco,
    model,
    data,
    camera_name: str = "wrist_cam",
    width: int = cfg.RGBD_WIDTH,
    height: int = cfg.RGBD_HEIGHT,
    plane_z: float = PLAT_TOP,
    far: float = 1.0,
) -> set[int]:
    """Return platform grid cell ids inside the wrist-camera frustum footprint."""

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise SystemExit(f"Camera not found in scene: {camera_name}")
    fovy = np.deg2rad(float(model.cam_fovy[cam_id]))
    focal = 0.5 * height / np.tan(fovy / 2.0)
    cam_pos = data.cam_xpos[cam_id].copy()
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3).copy()
    centers, _ = workspace_grid()
    world = np.column_stack([centers, np.full(len(centers), plane_z, dtype=np.float64)])
    local = (world - cam_pos) @ cam_mat
    depth = -local[:, 2]
    x_px = (local[:, 0] / np.maximum(depth, 1e-9)) * focal + width / 2.0
    y_px = -(local[:, 1] / np.maximum(depth, 1e-9)) * focal + height / 2.0
    mask = (depth > 0.0) & (depth <= far) & (x_px >= 0.0) & (x_px < width) & (y_px >= 0.0) & (y_px < height)
    return {int(idx) for idx in np.flatnonzero(mask)}


def render_wrist_rgbd_segmentation(
    mujoco,
    model,
    data,
    camera_name: str = "wrist_cam",
    width: int = cfg.RGBD_WIDTH,
    height: int = cfg.RGBD_HEIGHT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 0, 0, 0, 0, 0]
    rgb_renderer = mujoco.Renderer(model, height, width)
    depth_renderer = mujoco.Renderer(model, height, width)
    seg_renderer = mujoco.Renderer(model, height, width)
    depth_renderer.enable_depth_rendering()
    seg_renderer.enable_segmentation_rendering()
    try:
        rgb_renderer.update_scene(data, camera=camera_name, scene_option=opt)
        rgb = rgb_renderer.render().copy()
        depth_renderer.update_scene(data, camera=camera_name, scene_option=opt)
        depth = depth_renderer.render().copy()
        seg_renderer.update_scene(data, camera=camera_name, scene_option=opt)
        seg = seg_renderer.render().copy()
    finally:
        rgb_renderer.close()
        depth_renderer.close()
        seg_renderer.close()
    return rgb, depth, seg


def perceive_current_view(
    mujoco,
    model,
    data,
    camera_name: str = "wrist_cam",
    width: int = cfg.RGBD_WIDTH,
    height: int = cfg.RGBD_HEIGHT,
    min_z: float = PLAT_TOP - 0.01,
) -> dict[str, object]:
    rgb, depth, seg = render_wrist_rgbd_segmentation(mujoco, model, data, camera_name, width, height)
    world = camera_points(mujoco, model, data, rgb, depth, camera_name)
    valid = (depth > 0.04) & (depth < 1.0) & (world[:, :, 2] > min_z)

    target_mask = magenta_target_mask(rgb) & valid
    target_points = world[target_mask]
    target_colors = rgb[target_mask].astype(np.float64) / 255.0
    object_clouds = []
    target_cloud = _object_cloud("target_body", None, target_points, target_colors, is_target=True)
    if target_cloud is not None:
        object_clouds.append(target_cloud)

    by_blocker: dict[str, list[np.ndarray]] = {}
    blocker_geom_id: dict[str, int] = {}
    for geom_id, blocker_name in _clutter_geom_ids(model).items():
        mask = valid & (seg[..., 0] == geom_id)
        if int(mask.sum()) < cfg.CLUTTER_MIN_BLOCKER_POINTS:
            continue
        by_blocker.setdefault(blocker_name, []).append(world[mask])
        blocker_geom_id.setdefault(blocker_name, geom_id)

    clutter = []
    for blocker_name, chunks in by_blocker.items():
        pts = np.vstack(chunks)
        clutter.append(
            ClutterAABB(
                name=blocker_name,
                geom_id=blocker_geom_id[blocker_name],
                points=pts,
                mins=pts.min(axis=0),
                maxs=pts.max(axis=0),
            )
        )
        cloud = _object_cloud(blocker_name, blocker_geom_id[blocker_name], pts, None)
        if cloud is not None:
            object_clouds.append(cloud)

    return {
        "target_points": target_points,
        "target_colors": target_colors,
        "target_mask": target_mask,
        "rgb": rgb,
        "depth": depth,
        "segmentation": seg,
        "clutter": clutter,
        "object_clouds": object_clouds,
        "workspace_cells": camera_workspace_cells(mujoco, model, data, camera_name, width, height),
    }


def aabb_intersects(mins: np.ndarray, maxs: np.ndarray, region: tuple[np.ndarray, np.ndarray]) -> bool:
    region_min, region_max = region
    return bool(np.all(np.asarray(maxs) >= region_min) and np.all(np.asarray(mins) <= region_max))


def merge_views(view_outputs: list[dict[str, object]]) -> dict[str, object]:
    target_chunks = [np.asarray(view["target_points"], dtype=np.float64) for view in view_outputs]
    color_chunks = [np.asarray(view["target_colors"], dtype=np.float64) for view in view_outputs]
    target_points = np.vstack([pts for pts in target_chunks if len(pts)]) if any(len(pts) for pts in target_chunks) else np.empty((0, 3), dtype=np.float64)
    target_colors = np.vstack([cols for cols in color_chunks if len(cols)]) if any(len(cols) for cols in color_chunks) else np.empty((0, 3), dtype=np.float64)

    clutter_points: dict[str, list[np.ndarray]] = {}
    clutter_geom_ids: dict[str, int] = {}
    object_points: dict[str, list[np.ndarray]] = {}
    object_colors: dict[str, list[np.ndarray]] = {}
    object_geom_ids: dict[str, int | None] = {}
    object_is_target: dict[str, bool] = {}
    object_source_views: dict[str, set[str]] = {}
    object_view_centers: dict[str, list[np.ndarray]] = {}
    workspace_cells: set[int] = set()
    for view in view_outputs:
        view_name = str(view.get("name", "unknown"))
        workspace_cells.update(int(cell) for cell in view.get("workspace_cells", set()))
        target_view_points = np.asarray(view["target_points"], dtype=np.float64)
        if len(target_view_points):
            object_points.setdefault("target_body", []).append(target_view_points)
            object_colors.setdefault("target_body", []).append(np.asarray(view["target_colors"], dtype=np.float64))
            object_geom_ids.setdefault("target_body", None)
            object_is_target["target_body"] = True
            object_source_views.setdefault("target_body", set()).add(view_name)
            object_view_centers.setdefault("target_body", []).append(np.median(target_view_points, axis=0))
        for item in view["clutter"]:
            assert isinstance(item, ClutterAABB)
            clutter_points.setdefault(item.name, []).append(item.points)
            clutter_geom_ids.setdefault(item.name, item.geom_id)
            object_points.setdefault(item.name, []).append(item.points)
            object_geom_ids.setdefault(item.name, item.geom_id)
            object_is_target[item.name] = False
            object_source_views.setdefault(item.name, set()).add(view_name)
            object_view_centers.setdefault(item.name, []).append(np.median(item.points, axis=0))

    object_clouds = []
    for name, chunks in object_points.items():
        pts = np.vstack(chunks)
        colors = None
        if name in object_colors:
            colors = np.vstack(object_colors[name])
        cloud = _object_cloud(
            name,
            object_geom_ids.get(name),
            pts,
            colors,
            tuple(sorted(object_source_views.get(name, set()))),
            object_is_target.get(name, False),
            np.asarray(object_view_centers.get(name, []), dtype=np.float64),
        )
        if cloud is not None:
            object_clouds.append(cloud)

    occupancies = build_observed_occupancy(
        object_clouds,
        voxel_size=cfg.OCCUPANCY_VOXEL_SIZE,
        center_spread_limit=cfg.OCCUPANCY_CENTER_SPREAD_LIMIT,
        center_spread_relative_limit=cfg.OCCUPANCY_CENTER_SPREAD_RELATIVE_LIMIT,
    )
    for object_cloud in object_clouds:
        object_cloud.occupancy = occupancies.get(object_cloud.name)

    clutter = []
    for name, chunks in clutter_points.items():
        pts = np.vstack(chunks)
        occupancy = occupancies.get(name)
        raw_mins = pts.min(axis=0)
        raw_maxs = pts.max(axis=0)
        use_robust = bool(cfg.ROBUST_OBJECT_OCCUPANCY and occupancy is not None)
        clutter.append(
            ClutterAABB(
                name=name,
                geom_id=clutter_geom_ids[name],
                points=occupancy.voxel_points if use_robust else pts,
                mins=occupancy.robust_mins if use_robust else raw_mins,
                maxs=occupancy.robust_maxs if use_robust else raw_maxs,
                occupancy=occupancy,
                raw_mins=raw_mins,
                raw_maxs=raw_maxs,
            )
        )

    cloud = point_cloud(target_points, target_colors)
    target_pose = np.eye(4, dtype=np.float64)
    if len(target_points):
        target_pose[:3, 3] = np.median(target_points, axis=0)

    return {
        "cloud": cloud,
        "target_pose": target_pose,
        "target_points": target_points,
        "visible_point_count": int(len(target_points)),
        "clutter": sorted(clutter, key=lambda item: item.name),
        "object_clouds": sorted(object_clouds, key=lambda item: (not item.is_target, item.name)),
        "occupancies": occupancies,
        "occupancy_uncertain": sorted(name for name, item in occupancies.items() if item.uncertain),
        "workspace_cells": workspace_cells,
        "views": [
            {
                "name": view.get("name", f"view_{idx}"),
                "visible_point_count": int(len(np.asarray(view["target_points"]))),
                "clutter_count": len(view["clutter"]),
            }
            for idx, view in enumerate(view_outputs)
        ],
    }


def complete_target_cloud_symmetric(
    points: np.ndarray,
    min_extent: tuple[float, float, float] | np.ndarray = cfg.TARGET_SYMMETRIC_COMPLETION_MIN_EXTENT,
    grid: tuple[int, int, int] = cfg.TARGET_SYMMETRIC_COMPLETION_GRID,
    z_anchor: float = cfg.TARGET_SYMMETRIC_COMPLETION_Z_ANCHOR,
) -> tuple[np.ndarray, dict[str, object]]:
    """Estimate a full symmetric target cloud from visible target points.

    Inputs:
        points: visible target point cloud from wrist RGB-D scans.
        min_extent: conservative minimum object size in XYZ. The deterministic
            easy-task target is a cube, so this defaults to the known benchmark
            cube size rather than any simulator pose.
        grid: sample counts for the synthetic completed cuboid.
        z_anchor: support plane used for bottom anchoring.

    Output:
        `(planning_points, metadata)`. `planning_points` contains the visible
        points plus a symmetric cuboid sample. Metadata records the estimated
        center/AABB so logs and downstream tools can explain the assumption.

    Notes:
        This is an observation-limited approximation, not ground truth. It is
        intended for conservative avoidance and pushing decisions when only
        part of the target is visible. GraspNet should still consume the raw
        visible target cloud.
    """

    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return pts, {"enabled": False, "reason": "target_cloud_too_small"}

    min_extent_arr = np.asarray(min_extent, dtype=np.float64)
    if min_extent_arr.shape != (3,):
        min_extent_arr = np.array(cfg.TARGET_SYMMETRIC_COMPLETION_MIN_EXTENT, dtype=np.float64)
    lo = np.percentile(pts, 5.0, axis=0)
    hi = np.percentile(pts, 95.0, axis=0)
    visible_extent = np.maximum(hi - lo, 1e-6)
    extent = np.maximum(visible_extent, min_extent_arr)

    center = np.median(pts, axis=0)
    center[:2] = (lo[:2] + hi[:2]) / 2.0
    bottom = min(float(z_anchor), float(lo[2]))
    center[2] = bottom + extent[2] / 2.0

    mins = center - extent / 2.0
    maxs = center + extent / 2.0
    mins[2] = bottom
    maxs[2] = bottom + extent[2]

    nx, ny, nz = (max(2, int(v)) for v in grid)
    xs = np.linspace(mins[0], maxs[0], nx)
    ys = np.linspace(mins[1], maxs[1], ny)
    zs = np.linspace(mins[2], maxs[2], nz)
    mesh = np.array(np.meshgrid(xs, ys, zs, indexing="xy"))
    completed = mesh.reshape(3, -1).T
    planning_points = np.vstack([pts, completed])
    metadata = {
        "enabled": True,
        "visible_points": int(len(pts)),
        "completed_points": int(len(completed)),
        "planning_points": int(len(planning_points)),
        "visible_mins": lo.tolist(),
        "visible_maxs": hi.tolist(),
        "estimated_mins": mins.tolist(),
        "estimated_maxs": maxs.tolist(),
        "estimated_extent": (maxs - mins).tolist(),
        "symmetry": "axis_aligned_box",
    }
    return planning_points, metadata


def target_aabb(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if len(points) < 3:
        return None
    pts = np.asarray(points, dtype=np.float64)
    return pts.min(axis=0), pts.max(axis=0)


def xy_aabb_gap(
    a_mins: np.ndarray,
    a_maxs: np.ndarray,
    b_mins: np.ndarray,
    b_maxs: np.ndarray,
) -> float:
    dx = max(float(a_mins[0] - b_maxs[0]), float(b_mins[0] - a_maxs[0]), 0.0)
    dy = max(float(a_mins[1] - b_maxs[1]), float(b_mins[1] - a_maxs[1]), 0.0)
    return float(np.hypot(dx, dy))


def blockers_for_grasp(
    target_points: np.ndarray,
    clutter: list[ClutterAABB],
    clearance: float = cfg.CLUTTER_GRASP_CLEARANCE,
) -> list[ClutterAABB]:
    box = target_aabb(target_points)
    if box is None:
        return []
    target_min, target_max = box
    target_voxels, _ = voxel_downsample(np.asarray(target_points, dtype=np.float64), cfg.OCCUPANCY_VOXEL_SIZE)
    close_blockers: list[ClutterAABB] = []
    for item in clutter:
        z_relevant = bool(item.maxs[2] >= target_min[2] - 0.005 and item.mins[2] <= target_max[2] + 0.06)
        if not z_relevant:
            continue
        if cfg.ROBUST_OBJECT_OCCUPANCY and item.occupancy is not None:
            distance = point_sets_distance_xy(
                target_voxels,
                item.occupancy.voxel_points,
                stop_below=clearance,
            )
        else:
            distance = xy_aabb_gap(item.mins, item.maxs, target_min, target_max)
        if distance <= clearance:
            close_blockers.append(item)
    return sorted(
        close_blockers,
        key=lambda item: point_sets_distance_xy(target_voxels, item.occupancy.voxel_points)
        if cfg.ROBUST_OBJECT_OCCUPANCY and item.occupancy is not None
        else xy_aabb_gap(item.mins, item.maxs, target_min, target_max),
    )


def blockers_near_target(
    target_points: np.ndarray,
    clutter: list[ClutterAABB],
    radius: float = cfg.CLUTTER_CLEAR_RADIUS,
) -> list[ClutterAABB]:
    box = target_aabb(target_points)
    if box is None:
        return []
    target_min, target_max = box
    inflated_min = target_min - np.array([radius, radius, 0.01])
    inflated_max = target_max + np.array([radius, radius, 0.08])
    target_center = (target_min + target_max) / 2.0
    blockers = []
    for item in clutter:
        intersects = bool(np.all(item.maxs >= inflated_min) and np.all(item.mins <= inflated_max))
        center_close = bool(np.linalg.norm(item.center[:2] - target_center[:2]) <= radius)
        if intersects or center_close:
            blockers.append(item)
    return sorted(blockers, key=lambda item: np.linalg.norm(item.center[:2] - target_center[:2]))
