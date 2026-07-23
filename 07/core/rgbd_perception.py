"""Wrist-camera RGB-D perception helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import config as cfg
from geometry_cloud import point_cloud
from robot_observation import observation_qposes


PLAT_TOP = cfg.PLAT_TOP
RGBD_WIDTH = cfg.RGBD_WIDTH
RGBD_HEIGHT = cfg.RGBD_HEIGHT


def camera_points(mujoco, model, data, rgb: np.ndarray, depth: np.ndarray, camera_name: str) -> np.ndarray:
    """Implement the module's camera points operation.

    实现本模块的相机点云功能。

    English contract / 英文契约:
        Purpose: ``camera_points`` implements the camera points step.
        Inputs: ``mujoco``, ``model``, ``data``, ``rgb``, ``depth``, ``camera_name``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``mujoco.mj_name2id``, ``SystemExit``, ``np.deg2rad``, ``float``, ``np.tan``, ``data.cam_xpos[cam_id].copy``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``camera_points`` 实现相机点云步骤。
        输入：``mujoco``、``model``、``data``、``rgb``、``depth``、``camera_name``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``mujoco.mj_name2id``、``SystemExit``、``np.deg2rad``、``float``、``np.tan``、``data.cam_xpos[cam_id].copy``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise SystemExit(f"Camera not found in scene: {camera_name}")
    fovy = np.deg2rad(float(model.cam_fovy[cam_id]))
    height, width = depth.shape
    focal = 0.5 * height / np.tan(fovy / 2)
    cam_pos = data.cam_xpos[cam_id].copy()
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3).copy()
    ys, xs = np.mgrid[0:height, 0:width]
    x_cam = (xs - width / 2) / focal * depth
    y_cam = -(ys - height / 2) / focal * depth
    return cam_pos + np.stack([x_cam, y_cam, -depth], axis=-1) @ cam_mat.T


def camera_frustum_world(
    mujoco,
    model,
    data,
    camera_name: str = "wrist_cam",
    width: int = RGBD_WIDTH,
    height: int = RGBD_HEIGHT,
    far: float = cfg.FRUSTUM_FAR,
) -> dict[str, np.ndarray]:
    """Implement the module's camera frustum world operation.

    实现本模块的相机视锥`world`功能。

    English contract / 英文契约:
        Purpose: ``camera_frustum_world`` implements the camera frustum world step.
        Inputs: ``mujoco``, ``model``, ``data``, ``camera_name``, ``width``, ``height``, ``far``.
        Output: Returns ``dict[str, np.ndarray]``.
        Flow: directly calls ``mujoco.mj_name2id``, ``SystemExit``, ``np.deg2rad``, ``float``, ``np.tan``, ``np.array``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``camera_frustum_world`` 实现相机视锥`world`步骤。
        输入：``mujoco``、``model``、``data``、``camera_name``、``width``、``height``、``far``。
        输出：返回 ``dict[str, np.ndarray]``。
        流程：直接调用 ``mujoco.mj_name2id``、``SystemExit``、``np.deg2rad``、``float``、``np.tan``、``np.array``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise SystemExit(f"Camera not found in scene: {camera_name}")
    fovy = np.deg2rad(float(model.cam_fovy[cam_id]))
    half_h = float(far) * np.tan(fovy / 2.0)
    half_w = half_h * (float(width) / float(height))
    local = np.array(
        [
            [-half_w, -half_h, -float(far)],
            [half_w, -half_h, -float(far)],
            [half_w, half_h, -float(far)],
            [-half_w, half_h, -float(far)],
        ],
        dtype=float,
    )
    cam_pos = data.cam_xpos[cam_id].copy()
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3).copy()
    return {"origin": cam_pos, "corners": cam_pos + local @ cam_mat.T}


def render_wrist_rgbd(
    mujoco,
    model,
    data,
    camera_name: str = "wrist_cam",
    width: int = RGBD_WIDTH,
    height: int = RGBD_HEIGHT,
) -> tuple[np.ndarray, np.ndarray]:
    """Implement the module's render wrist rgbd operation.

    实现本模块的渲染`wrist``rgbd`功能。

    English contract / 英文契约:
        Purpose: ``render_wrist_rgbd`` implements the render wrist rgbd step.
        Inputs: ``mujoco``, ``model``, ``data``, ``camera_name``, ``width``, ``height``.
        Output: Returns ``tuple[np.ndarray, np.ndarray]``.
        Flow: directly calls ``mujoco.MjvOption``, ``mujoco.Renderer``, ``depth_renderer.enable_depth_rendering``, ``rgb_renderer.update_scene``, ``rgb_renderer.render().copy``, ``rgb_renderer.render``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``render_wrist_rgbd`` 实现渲染`wrist``rgbd`步骤。
        输入：``mujoco``、``model``、``data``、``camera_name``、``width``、``height``。
        输出：返回 ``tuple[np.ndarray, np.ndarray]``。
        流程：直接调用 ``mujoco.MjvOption``、``mujoco.Renderer``、``depth_renderer.enable_depth_rendering``、``rgb_renderer.update_scene``、``rgb_renderer.render().copy``、``rgb_renderer.render``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 0, 0, 0, 0, 0]
    rgb_renderer = mujoco.Renderer(model, height, width)
    depth_renderer = mujoco.Renderer(model, height, width)
    depth_renderer.enable_depth_rendering()
    try:
        rgb_renderer.update_scene(data, camera=camera_name, scene_option=opt)
        rgb = rgb_renderer.render().copy()
        depth_renderer.update_scene(data, camera=camera_name, scene_option=opt)
        depth = depth_renderer.render().copy()
    finally:
        rgb_renderer.close()
        depth_renderer.close()
    return rgb, depth


def magenta_target_mask(rgb: np.ndarray) -> np.ndarray:
    """Implement the module's magenta target mask operation.

    实现本模块的`magenta`目标`mask`功能。

    English contract / 英文契约:
        Purpose: ``magenta_target_mask`` implements the magenta target mask step.
        Inputs: ``rgb``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``rgb[:, :, 0].astype``, ``rgb[:, :, 1].astype``, ``rgb[:, :, 2].astype``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``magenta_target_mask`` 实现`magenta`目标`mask`步骤。
        输入：``rgb``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``rgb[:, :, 0].astype``、``rgb[:, :, 1].astype``、``rgb[:, :, 2].astype``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    r = rgb[:, :, 0].astype(int)
    g = rgb[:, :, 1].astype(int)
    b = rgb[:, :, 2].astype(int)
    return (r > 150) & (g < 110) & (b > 150)


def rgbd_target_point_cloud(
    mujoco,
    model,
    data,
    camera_name: str = "wrist_cam",
    width: int = RGBD_WIDTH,
    height: int = RGBD_HEIGHT,
    min_z: float = PLAT_TOP - 0.01,
) -> dict[str, object]:
    """Implement the module's rgbd target point cloud operation.

    实现本模块的`rgbd`目标点`cloud`功能。

    English contract / 英文契约:
        Purpose: ``rgbd_target_point_cloud`` implements the rgbd target point cloud step.
        Inputs: ``mujoco``, ``model``, ``data``, ``camera_name``, ``width``, ``height``, ``min_z``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``render_wrist_rgbd``, ``camera_points``, ``magenta_target_mask``, ``rgb[mask].astype``, ``len``, ``point_cloud``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``rgbd_target_point_cloud`` 实现`rgbd`目标点`cloud`步骤。
        输入：``mujoco``、``model``、``data``、``camera_name``、``width``、``height``、``min_z``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``render_wrist_rgbd``、``camera_points``、``magenta_target_mask``、``rgb[mask].astype``、``len``、``point_cloud``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    rgb, depth = render_wrist_rgbd(mujoco, model, data, camera_name, width, height)
    world = camera_points(mujoco, model, data, rgb, depth, camera_name)
    valid = (depth > 0.04) & (depth < 1.0) & (world[:, :, 2] > min_z)
    mask = magenta_target_mask(rgb) & valid
    points = world[mask]
    colors = rgb[mask].astype(np.float64) / 255.0
    cloud = point_cloud(points, colors) if len(points) else point_cloud(np.empty((0, 3)), np.empty((0, 3)))
    return {
        "cloud": cloud,
        "points": points,
        "colors": colors,
        "rgb": rgb,
        "depth": depth,
        "mask": mask,
        "visible_point_count": int(len(points)),
        "view_count": 1,
        "views": [{"name": camera_name, "visible_point_count": int(len(points))}],
    }


def rgbd_target_point_cloud_multiview(
    mujoco,
    model,
    data,
    qposes: list[tuple[str, np.ndarray]] | None = None,
    camera_name: str = "wrist_cam",
    width: int = RGBD_WIDTH,
    height: int = RGBD_HEIGHT,
    min_z: float = PLAT_TOP - 0.01,
) -> dict[str, object]:
    """Implement the module's rgbd target point cloud multiview operation.

    实现本模块的`rgbd`目标点`cloud``multiview`功能。

    English contract / 英文契约:
        Purpose: ``rgbd_target_point_cloud_multiview`` implements the rgbd target point cloud multiview step.
        Inputs: ``mujoco``, ``model``, ``data``, ``qposes``, ``camera_name``, ``width``, ``height``, ``min_z``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``observation_qposes``, ``data.qpos.copy``, ``data.qvel.copy``, ``data.ctrl.copy``, ``mujoco.mj_forward``, ``rgbd_target_point_cloud``; contains 4 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``rgbd_target_point_cloud_multiview`` 实现`rgbd`目标点`cloud``multiview`步骤。
        输入：``mujoco``、``model``、``data``、``qposes``、``camera_name``、``width``、``height``、``min_z``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``observation_qposes``、``data.qpos.copy``、``data.qvel.copy``、``data.ctrl.copy``、``mujoco.mj_forward``、``rgbd_target_point_cloud``；包含 4 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    qposes = qposes or observation_qposes(model)
    qpos0 = data.qpos.copy()
    qvel0 = data.qvel.copy()
    ctrl0 = data.ctrl.copy()
    all_points = []
    all_colors = []
    views = []
    first_rgb = None
    first_depth = None
    first_mask = None
    try:
        for name, q in qposes:
            data.qpos[:6] = q
            data.ctrl[:6] = q
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            out = rgbd_target_point_cloud(mujoco, model, data, camera_name, width, height, min_z)
            points = np.asarray(out["points"], dtype=np.float64)
            colors = np.asarray(out["colors"], dtype=np.float64)
            if first_rgb is None:
                first_rgb = np.asarray(out["rgb"])
                first_depth = np.asarray(out["depth"])
                first_mask = np.asarray(out["mask"])
            if len(points):
                all_points.append(points)
                all_colors.append(colors)
            views.append({"name": name, "visible_point_count": int(len(points))})
    finally:
        data.qpos[:] = qpos0
        data.qvel[:] = qvel0
        data.ctrl[:] = ctrl0
        mujoco.mj_forward(model, data)

    points = np.vstack(all_points) if all_points else np.empty((0, 3), dtype=np.float64)
    colors = np.vstack(all_colors) if all_colors else np.empty((0, 3), dtype=np.float64)
    cloud = point_cloud(points, colors)
    return {
        "cloud": cloud,
        "points": points,
        "colors": colors,
        "rgb": first_rgb,
        "depth": first_depth,
        "mask": first_mask,
        "visible_point_count": int(len(points)),
        "view_count": len(qposes),
        "views": views,
    }


def rgbd_scene_point_cloud(
    mujoco,
    model,
    data,
    camera_name: str = "wrist_cam",
    width: int = RGBD_WIDTH,
    height: int = RGBD_HEIGHT,
    min_z: float = PLAT_TOP - 0.01,
):
    """Implement the module's rgbd scene point cloud operation.

    实现本模块的`rgbd``scene`点`cloud`功能。

    English contract / 英文契约:
        Purpose: ``rgbd_scene_point_cloud`` implements the rgbd scene point cloud step.
        Inputs: ``mujoco``, ``model``, ``data``, ``camera_name``, ``width``, ``height``, ``min_z``.
        Output: Returns explicit-path values shaped as: called-function result.
        Flow: directly calls ``render_wrist_rgbd``, ``camera_points``, ``point_cloud``, ``rgb[valid].astype``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``rgbd_scene_point_cloud`` 实现`rgbd``scene`点`cloud`步骤。
        输入：``mujoco``、``model``、``data``、``camera_name``、``width``、``height``、``min_z``。
        输出：返回显式路径产生的值，形式为：函数调用结果。
        流程：直接调用 ``render_wrist_rgbd``、``camera_points``、``point_cloud``、``rgb[valid].astype``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    rgb, depth = render_wrist_rgbd(mujoco, model, data, camera_name, width, height)
    world = camera_points(mujoco, model, data, rgb, depth, camera_name)
    valid = (depth > 0.04) & (depth < 1.0) & (world[:, :, 2] > min_z)
    return point_cloud(world[valid], rgb[valid].astype(np.float64) / 255.0)


def save_perception_preview(path: Path, rgb: np.ndarray, mask: np.ndarray, points: np.ndarray) -> None:
    """Implement the module's save perception preview operation.

    实现本模块的`save``perception``preview`功能。

    English contract / 英文契约:
        Purpose: ``save_perception_preview`` implements the save perception preview step.
        Inputs: ``path``, ``rgb``, ``mask``, ``points``.
        Output: Returns ``None``.
        Flow: directly calls ``matplotlib.use``, ``path.parent.mkdir``, ``plt.figure``, ``fig.add_subplot``, ``ax0.imshow``, ``ax0.set_title``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``save_perception_preview`` 实现`save``perception``preview`步骤。
        输入：``path``、``rgb``、``mask``、``points``。
        输出：返回 ``None``。
        流程：直接调用 ``matplotlib.use``、``path.parent.mkdir``、``plt.figure``、``fig.add_subplot``、``ax0.imshow``、``ax0.set_title``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(9, 3.2))
    ax0 = fig.add_subplot(131)
    ax0.imshow(rgb)
    ax0.set_title("wrist RGB")
    ax0.axis("off")
    ax1 = fig.add_subplot(132)
    ax1.imshow(mask, cmap="gray")
    ax1.set_title(f"target mask: {int(mask.sum())} px")
    ax1.axis("off")
    ax2 = fig.add_subplot(133, projection="3d")
    if len(points):
        ax2.scatter(points[:, 0], points[:, 1], points[:, 2], s=2, c="#d719c7", alpha=0.5)
        ax2.set_box_aspect((1, 1, 0.7))
    ax2.set_title("target cloud")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    ax2.set_zlabel("z")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
