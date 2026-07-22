"""Geometry-derived point cloud helpers."""

from __future__ import annotations

import numpy as np


def point_cloud(points: np.ndarray, colors: np.ndarray | None = None):
    import open3d as o3d  # type: ignore

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    if colors is None:
        colors = np.repeat(np.array([[0.90, 0.10, 0.85]]), len(points), axis=0)
    cloud.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    return cloud


def sample_box_surface(center: np.ndarray, rot: np.ndarray, half: np.ndarray, count: int) -> np.ndarray:
    per_face = max(count // 6, 1)
    faces = []
    grids = [
        (0, half[0]),
        (0, -half[0]),
        (1, half[1]),
        (1, -half[1]),
        (2, half[2]),
        (2, -half[2]),
    ]
    for axis, value in grids:
        pts = np.random.uniform(-half, half, size=(per_face, 3))
        pts[:, axis] = value
        faces.append(pts)
    local = np.vstack(faces)
    return center + local @ rot.T


def sample_sphere_surface(center: np.ndarray, radius: float, count: int) -> np.ndarray:
    v = np.random.normal(size=(count, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    return center + radius * v


def sample_ellipsoid_surface(center: np.ndarray, rot: np.ndarray, size: np.ndarray, count: int) -> np.ndarray:
    v = np.random.normal(size=(count, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    local = v * np.asarray(size[:3], dtype=float)
    return center + local @ rot.T


def sample_cylinder_surface(center: np.ndarray, rot: np.ndarray, size: np.ndarray, count: int) -> np.ndarray:
    radius, half_height = float(size[0]), float(size[1])
    side_count = max(int(count * 0.65), 1)
    cap_count = max((count - side_count) // 2, 1)

    theta = np.random.uniform(0.0, 2.0 * np.pi, side_count)
    z = np.random.uniform(-half_height, half_height, side_count)
    side = np.column_stack([radius * np.cos(theta), radius * np.sin(theta), z])

    caps = []
    for cap_z in (-half_height, half_height):
        r = radius * np.sqrt(np.random.uniform(0.0, 1.0, cap_count))
        t = np.random.uniform(0.0, 2.0 * np.pi, cap_count)
        caps.append(np.column_stack([r * np.cos(t), r * np.sin(t), np.full(cap_count, cap_z)]))

    local = np.vstack([side, *caps])
    return center + local @ rot.T


def sample_capsule_surface(center: np.ndarray, rot: np.ndarray, size: np.ndarray, count: int) -> np.ndarray:
    radius, half_height = float(size[0]), float(size[1])
    side_count = max(int(count * 0.45), 1)
    cap_count = max((count - side_count) // 2, 1)

    theta = np.random.uniform(0.0, 2.0 * np.pi, side_count)
    z = np.random.uniform(-half_height, half_height, side_count)
    side = np.column_stack([radius * np.cos(theta), radius * np.sin(theta), z])

    caps = []
    for cap_z, sign in ((half_height, 1.0), (-half_height, -1.0)):
        v = np.random.normal(size=(cap_count, 3))
        v[:, 2] = sign * np.abs(v[:, 2])
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        caps.append(v * radius + np.array([0.0, 0.0, cap_z]))

    local = np.vstack([side, *caps])
    return center + local @ rot.T


def _geom_ids_for_name(mujoco, model, name: str) -> list[int]:
    if name != "target":
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid < 0:
            raise SystemExit(f"Geom not found in scene: {name}")
        return [gid]

    ids = []
    for geom_id in range(model.ngeom):
        geom_name = model.geom(geom_id).name
        if geom_name == "target" or geom_name.startswith("target_"):
            ids.append(geom_id)
    if not ids:
        raise SystemExit("Geom not found in scene: target")
    return ids


def scene_point_cloud(mujoco, model, data, geom_names: list[str], points_per_geom: int):
    all_points = []
    all_colors = []
    colors = {
        "target": np.array([0.90, 0.10, 0.85]),
        "ob_a": np.array([0.85, 0.15, 0.15]),
        "ob_b": np.array([0.20, 0.75, 0.25]),
        "ob_c": np.array([0.10, 0.70, 0.70]),
    }

    for name in geom_names:
        geom_ids = _geom_ids_for_name(mujoco, model, name)
        count_per_part = max(points_per_geom // len(geom_ids), 1)
        for gid in geom_ids:
            geom_name = model.geom(gid).name or name
            color_name = "target" if geom_name == "target" or geom_name.startswith("target_") else geom_name
            center = data.geom_xpos[gid].copy()
            rot = data.geom_xmat[gid].reshape(3, 3).copy()
            geom_type = model.geom_type[gid]
            size = model.geom_size[gid].copy()
            if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
                pts = sample_box_surface(center, rot, size, count_per_part)
            elif geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
                pts = sample_sphere_surface(center, float(size[0]), count_per_part)
            elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
                pts = sample_cylinder_surface(center, rot, size, count_per_part)
            elif geom_type == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                pts = sample_ellipsoid_surface(center, rot, size, count_per_part)
            elif geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
                pts = sample_capsule_surface(center, rot, size, count_per_part)
            else:
                raise SystemExit(f"Unsupported target geom type for sampling: {geom_name}")
            all_points.append(pts)
            all_colors.append(np.repeat(colors.get(color_name, np.array([0.7, 0.7, 0.7]))[None, :], len(pts), axis=0))

    return point_cloud(np.vstack(all_points), np.vstack(all_colors))
