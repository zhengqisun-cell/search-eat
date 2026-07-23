"""Geometry-derived point cloud helpers."""

from __future__ import annotations

import numpy as np


def point_cloud(points: np.ndarray, colors: np.ndarray | None = None):
    """Implement the module's point cloud operation.

    实现本模块的点`cloud`功能。

    English contract / 英文契约:
        Purpose: ``point_cloud`` implements the point cloud step.
        Inputs: ``points``, ``colors``.
        Output: Returns explicit-path values shaped as: referenced runtime value.
        Flow: directly calls ``o3d.geometry.PointCloud``, ``o3d.utility.Vector3dVector``, ``np.asarray``, ``np.repeat``, ``np.array``, ``len``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``point_cloud`` 实现点`cloud`步骤。
        输入：``points``、``colors``。
        输出：返回显式路径产生的值，形式为：运行时引用值。
        流程：直接调用 ``o3d.geometry.PointCloud``、``o3d.utility.Vector3dVector``、``np.asarray``、``np.repeat``、``np.array``、``len``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    import open3d as o3d  # type: ignore

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    if colors is None:
        colors = np.repeat(np.array([[0.90, 0.10, 0.85]]), len(points), axis=0)
    cloud.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    return cloud


def sample_box_surface(center: np.ndarray, rot: np.ndarray, half: np.ndarray, count: int) -> np.ndarray:
    """Implement the module's sample box surface operation.

    实现本模块的`sample``box``surface`功能。

    English contract / 英文契约:
        Purpose: ``sample_box_surface`` implements the sample box surface step.
        Inputs: ``center``, ``rot``, ``half``, ``count``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``max``, ``np.random.uniform``, ``faces.append``, ``np.vstack``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``sample_box_surface`` 实现`sample``box``surface`步骤。
        输入：``center``、``rot``、``half``、``count``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``max``、``np.random.uniform``、``faces.append``、``np.vstack``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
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
    """Implement the module's sample sphere surface operation.

    实现本模块的`sample``sphere``surface`功能。

    English contract / 英文契约:
        Purpose: ``sample_sphere_surface`` implements the sample sphere surface step.
        Inputs: ``center``, ``radius``, ``count``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.random.normal``, ``np.linalg.norm``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``sample_sphere_surface`` 实现`sample``sphere``surface`步骤。
        输入：``center``、``radius``、``count``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.random.normal``、``np.linalg.norm``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    v = np.random.normal(size=(count, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    return center + radius * v


def sample_ellipsoid_surface(center: np.ndarray, rot: np.ndarray, size: np.ndarray, count: int) -> np.ndarray:
    """Implement the module's sample ellipsoid surface operation.

    实现本模块的`sample``ellipsoid``surface`功能。

    English contract / 英文契约:
        Purpose: ``sample_ellipsoid_surface`` implements the sample ellipsoid surface step.
        Inputs: ``center``, ``rot``, ``size``, ``count``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.random.normal``, ``np.linalg.norm``, ``np.asarray``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``sample_ellipsoid_surface`` 实现`sample``ellipsoid``surface`步骤。
        输入：``center``、``rot``、``size``、``count``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.random.normal``、``np.linalg.norm``、``np.asarray``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    v = np.random.normal(size=(count, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    local = v * np.asarray(size[:3], dtype=float)
    return center + local @ rot.T


def sample_cylinder_surface(center: np.ndarray, rot: np.ndarray, size: np.ndarray, count: int) -> np.ndarray:
    """Implement the module's sample cylinder surface operation.

    实现本模块的`sample``cylinder``surface`功能。

    English contract / 英文契约:
        Purpose: ``sample_cylinder_surface`` implements the sample cylinder surface step.
        Inputs: ``center``, ``rot``, ``size``, ``count``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``float``, ``max``, ``int``, ``np.random.uniform``, ``np.column_stack``, ``np.cos``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``sample_cylinder_surface`` 实现`sample``cylinder``surface`步骤。
        输入：``center``、``rot``、``size``、``count``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``float``、``max``、``int``、``np.random.uniform``、``np.column_stack``、``np.cos``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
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
    """Implement the module's sample capsule surface operation.

    实现本模块的`sample``capsule``surface`功能。

    English contract / 英文契约:
        Purpose: ``sample_capsule_surface`` implements the sample capsule surface step.
        Inputs: ``center``, ``rot``, ``size``, ``count``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``float``, ``max``, ``int``, ``np.random.uniform``, ``np.column_stack``, ``np.cos``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``sample_capsule_surface`` 实现`sample``capsule``surface`步骤。
        输入：``center``、``rot``、``size``、``count``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``float``、``max``、``int``、``np.random.uniform``、``np.column_stack``、``np.cos``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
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
    """Implement the module's geom ids for name operation.

    实现本模块的`geom``ids``for``name`功能。

    English contract / 英文契约:
        Purpose: ``_geom_ids_for_name`` implements the geom ids for name step.
        Inputs: ``mujoco``, ``model``, ``name``.
        Output: Returns ``list[int]``.
        Flow: directly calls ``mujoco.mj_name2id``, ``SystemExit``, ``range``, ``model.geom``, ``geom_name.startswith``, ``ids.append``; contains 5 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_geom_ids_for_name`` 实现`geom``ids``for``name`步骤。
        输入：``mujoco``、``model``、``name``。
        输出：返回 ``list[int]``。
        流程：直接调用 ``mujoco.mj_name2id``、``SystemExit``、``range``、``model.geom``、``geom_name.startswith``、``ids.append``；包含 5 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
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
    """Implement the module's scene point cloud operation.

    实现本模块的`scene`点`cloud`功能。

    English contract / 英文契约:
        Purpose: ``scene_point_cloud`` implements the scene point cloud step.
        Inputs: ``mujoco``, ``model``, ``data``, ``geom_names``, ``points_per_geom``.
        Output: Returns explicit-path values shaped as: called-function result.
        Flow: directly calls ``np.array``, ``_geom_ids_for_name``, ``max``, ``len``, ``model.geom``, ``geom_name.startswith``; contains 7 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``scene_point_cloud`` 实现`scene`点`cloud`步骤。
        输入：``mujoco``、``model``、``data``、``geom_names``、``points_per_geom``。
        输出：返回显式路径产生的值，形式为：函数调用结果。
        流程：直接调用 ``np.array``、``_geom_ids_for_name``、``max``、``len``、``model.geom``、``geom_name.startswith``；包含 7 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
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
