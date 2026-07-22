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
    rgb, depth = render_wrist_rgbd(mujoco, model, data, camera_name, width, height)
    world = camera_points(mujoco, model, data, rgb, depth, camera_name)
    valid = (depth > 0.04) & (depth < 1.0) & (world[:, :, 2] > min_z)
    return point_cloud(world[valid], rgb[valid].astype(np.float64) / 255.0)


def save_perception_preview(path: Path, rgb: np.ndarray, mask: np.ndarray, points: np.ndarray) -> None:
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
