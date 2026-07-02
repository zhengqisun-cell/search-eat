"""Prototype: feed the 07 MuJoCo scene geometry into local GraspNet.

This is intentionally a perception/planning bridge, not a full robot controller:
it loads 07/model/grasp_scene.xml, samples object surface points, runs the
local GraspNet wrapper, and saves candidate target grasp poses.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

import config as cfg
import graspnet_local


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_GRASPNET_ROOT = graspnet_local.DEFAULT_GRASPNET_ROOT
DEFAULT_GRASPNET_CHECKPOINT = graspnet_local.DEFAULT_CHECKPOINT
DEFAULT_XML = SCRIPT_DIR / "model" / "grasp_scene.xml"
PLAT_TOP = cfg.PLAT_TOP
RGBD_WIDTH = cfg.RGBD_WIDTH
RGBD_HEIGHT = cfg.RGBD_HEIGHT
HOME = np.array(cfg.HOME, dtype=float)
OBSERVATION_OFFSETS = {name: np.array(offset, dtype=float) for name, offset in cfg.OBSERVATION_OFFSETS.items()}


def require_mujoco():
    try:
        import mujoco  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "This prototype needs mujoco in the GraspSight-07 Python env.\n"
            "Install it with:\n"
            "  /home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python -m pip install mujoco\n"
        ) from exc
    return mujoco


def load_graspnet(root: Path = DEFAULT_GRASPNET_ROOT, checkpoint_path: Path = DEFAULT_GRASPNET_CHECKPOINT):
    if not root.exists():
        raise SystemExit(f"GraspNet baseline root not found: {root}")
    if not checkpoint_path.exists():
        raise SystemExit(f"GraspNet checkpoint not found: {checkpoint_path}")

    import open3d as o3d  # type: ignore

    def make_graspnet():
        return graspnet_local.Graspnet(root=root, checkpoint_path=checkpoint_path)

    return o3d, make_graspnet


def set_home_and_settle(mujoco, model, data, steps: int = 300) -> None:
    """Put the 07 wrist camera in the same nominal observation pose as evaluation."""
    nq = min(6, model.nq, len(HOME))
    nu = min(6, model.nu, len(HOME))
    data.qpos[:nq] = HOME[:nq]
    if nu:
        data.ctrl[:nu] = HOME[:nu]
    mujoco.mj_forward(model, data)
    for _ in range(steps):
        if nu:
            data.ctrl[:nu] = HOME[:nu]
        mujoco.mj_step(model, data)


def observation_qposes(model, names: list[str] | None = None) -> list[tuple[str, np.ndarray]]:
    names = names or list(OBSERVATION_OFFSETS)
    qposes = []
    for name in names:
        if name not in OBSERVATION_OFFSETS:
            raise ValueError(f"unknown observation pose: {name}")
        q = HOME + OBSERVATION_OFFSETS[name]
        q = np.clip(q, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
        qposes.append((name, q))
    return qposes


def sample_box_surface(center: np.ndarray, rot: np.ndarray, half: np.ndarray, count: int) -> np.ndarray:
    """Sample points on a MuJoCo box geom surface in world coordinates."""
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


def sample_ellipsoid_surface(center: np.ndarray, rot: np.ndarray, radii: np.ndarray, count: int) -> np.ndarray:
    """Sample an ellipsoid surface by scaling unit-sphere directions."""
    v = np.random.normal(size=(count, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    local = v * np.asarray(radii, dtype=float)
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
    """Sample a z-axis capsule with radius size[0] and cylindrical half-length size[1]."""
    radius, half_length = float(size[0]), float(size[1])
    cyl_count = max(int(count * 0.45), 1)
    hemi_count = max((count - cyl_count) // 2, 1)

    theta = np.random.uniform(0.0, 2.0 * np.pi, cyl_count)
    z = np.random.uniform(-half_length, half_length, cyl_count)
    cyl = np.column_stack([radius * np.cos(theta), radius * np.sin(theta), z])

    caps = []
    for sign in (-1.0, 1.0):
        v = np.random.normal(size=(hemi_count, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        v[:, 2] = sign * np.abs(v[:, 2])
        cap = radius * v
        cap[:, 2] += sign * half_length
        caps.append(cap)

    local = np.vstack([cyl, *caps])
    return center + local @ rot.T


def scene_point_cloud(mujoco, model, data, geom_names: list[str], points_per_geom: int):
    import open3d as o3d  # type: ignore

    all_points = []
    all_colors = []
    colors = {
        "target": np.array([0.90, 0.10, 0.85]),
        "ob_a": np.array([0.85, 0.15, 0.15]),
        "ob_b": np.array([0.20, 0.75, 0.25]),
        "ob_c": np.array([0.10, 0.70, 0.70]),
    }

    for name in geom_names:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid < 0:
            raise SystemExit(f"Geom not found in scene: {name}")

        center = data.geom_xpos[gid].copy()
        rot = data.geom_xmat[gid].reshape(3, 3).copy()
        geom_type = model.geom_type[gid]
        size = model.geom_size[gid].copy()
        if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            pts = sample_box_surface(center, rot, size, points_per_geom)
        elif geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
            pts = sample_sphere_surface(center, float(size[0]), points_per_geom)
        elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            pts = sample_cylinder_surface(center, rot, size, points_per_geom)
        elif geom_type == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            pts = sample_ellipsoid_surface(center, rot, size, points_per_geom)
        elif geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
            pts = sample_capsule_surface(center, rot, size, points_per_geom)
        else:
            raise SystemExit(f"Unsupported target geom type for sampling: {name}")
        all_points.append(pts)
        all_colors.append(np.repeat(colors.get(name, np.array([0.7, 0.7, 0.7]))[None, :], len(pts), axis=0))

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.vstack(all_points).astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(np.vstack(all_colors).astype(np.float64))
    return cloud


def _point_cloud(points: np.ndarray, colors: np.ndarray | None = None):
    import open3d as o3d  # type: ignore

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    if colors is None:
        colors = np.repeat(np.array([[0.90, 0.10, 0.85]]), len(points), axis=0)
    cloud.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    return cloud


def _camera_points(mujoco, model, data, rgb: np.ndarray, depth: np.ndarray, camera_name: str) -> np.ndarray:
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
    """Return the wrist camera origin and far-plane corners in world frame."""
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


class WristRgbdRenderer:
    """Reusable wrist-camera renderer.

    Creating and destroying MuJoCo GL contexts repeatedly is fragile when a live
    viewer is also open, especially on Wayland. Keep one RGB renderer and one
    depth renderer for a whole observation pass.
    """

    def __init__(self, mujoco, model, width: int = RGBD_WIDTH, height: int = RGBD_HEIGHT):
        self.mujoco = mujoco
        self.width = int(width)
        self.height = int(height)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = [1, 0, 0, 0, 0, 0]
        self.rgb_renderer = mujoco.Renderer(model, self.height, self.width)
        self.depth_renderer = mujoco.Renderer(model, self.height, self.width)
        self.depth_renderer.enable_depth_rendering()

    def render(self, data, camera_name: str = "wrist_cam") -> tuple[np.ndarray, np.ndarray]:
        self.rgb_renderer.update_scene(data, camera=camera_name, scene_option=self.opt)
        rgb = self.rgb_renderer.render().copy()
        self.depth_renderer.update_scene(data, camera=camera_name, scene_option=self.opt)
        depth = self.depth_renderer.render().copy()
        return rgb, depth

    def close(self) -> None:
        self.rgb_renderer.close()
        self.depth_renderer.close()


def render_wrist_rgbd(
    mujoco,
    model,
    data,
    camera_name: str = "wrist_cam",
    width: int = RGBD_WIDTH,
    height: int = RGBD_HEIGHT,
    renderer: WristRgbdRenderer | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render wrist camera RGB-D with non-scene visual groups hidden."""
    if renderer is not None:
        return renderer.render(data, camera_name)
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
    renderer: WristRgbdRenderer | None = None,
) -> dict[str, object]:
    rgb, depth = render_wrist_rgbd(mujoco, model, data, camera_name, width, height, renderer=renderer)
    world = _camera_points(mujoco, model, data, rgb, depth, camera_name)
    valid = (depth > 0.04) & (depth < 1.0) & (world[:, :, 2] > min_z)
    mask = magenta_target_mask(rgb) & valid
    points = world[mask]
    colors = rgb[mask].astype(np.float64) / 255.0
    cloud = _point_cloud(points, colors) if len(points) else _point_cloud(np.empty((0, 3)), np.empty((0, 3)))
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
    renderer: WristRgbdRenderer | None = None,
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
            out = rgbd_target_point_cloud(mujoco, model, data, camera_name, width, height, min_z, renderer=renderer)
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
    cloud = _point_cloud(points, colors) if len(points) else _point_cloud(points, colors)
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
    renderer: WristRgbdRenderer | None = None,
):
    rgb, depth = render_wrist_rgbd(mujoco, model, data, camera_name, width, height, renderer=renderer)
    world = _camera_points(mujoco, model, data, rgb, depth, camera_name)
    valid = (depth > 0.04) & (depth < 1.0) & (world[:, :, 2] > min_z)
    return _point_cloud(world[valid], rgb[valid].astype(np.float64) / 255.0)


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


def body_pose(mujoco, model, data, body_name: str) -> np.ndarray:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        raise SystemExit(f"Body not found in scene: {body_name}")
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = data.xmat[bid].reshape(3, 3)
    pose[:3, 3] = data.xpos[bid]
    return pose


def write_candidates(path: Path, poses: list[np.ndarray], object_pose: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "frame": "mujoco_world",
        "pose_format": "x y z qx qy qz qw",
        "target_object_pose": object_pose.tolist(),
        "candidate_count": len(poses),
        "candidates": [pose.tolist() for pose in poses],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_preview(path: Path, cloud, poses: list[np.ndarray], max_poses: int = 20) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = np.asarray(cloud.points)
    cols = np.asarray(cloud.colors)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    if len(pts):
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=cols, s=2, alpha=0.35)

    for pose in poses[:max_poses]:
        pose = np.asarray(pose)
        origin = pose[:3]
        ax.scatter(origin[0], origin[1], origin[2], c="black", s=14)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(f"Grasp candidates: {len(poses)}")
    ax.view_init(elev=28, azim=-55)
    ax.set_box_aspect((1, 1, 0.7))
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--graspnet-root", type=Path, default=Path(os.environ.get("GRASPNET_ROOT", DEFAULT_GRASPNET_ROOT)))
    parser.add_argument(
        "--graspnet-checkpoint",
        type=Path,
        default=Path(os.environ.get("GRASPNET_CHECKPOINT", DEFAULT_GRASPNET_CHECKPOINT)),
    )
    parser.add_argument("--points-per-geom", type=int, default=6000)
    parser.add_argument("--perception", choices=("rgbd", "privileged"), default="rgbd")
    parser.add_argument("--min-target-points", type=int, default=80)
    parser.add_argument(
        "--cloud",
        choices=("target", "scene"),
        default="target",
        help="Use only the target cloud, or include obstacles for stricter scene collision filtering.",
    )
    parser.add_argument("--output", type=Path, default=SCRIPT_DIR / "results" / "grasp_candidates.json")
    parser.add_argument("--save-preview", type=Path, default=None)
    parser.add_argument("--save-perception-preview", type=Path, default=None)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()
    output_path = args.output.resolve()
    preview_path = args.save_preview.resolve() if args.save_preview is not None else None
    perception_preview_path = args.save_perception_preview.resolve() if args.save_perception_preview is not None else None

    mujoco = require_mujoco()
    o3d, Graspnet = load_graspnet(args.graspnet_root.resolve(), args.graspnet_checkpoint.resolve())

    xml = args.xml.resolve()
    model_dir = xml.parent
    old_cwd = Path.cwd()
    try:
        os.chdir(model_dir)
        model = mujoco.MjModel.from_xml_path(str(xml))
        data = mujoco.MjData(model)
        set_home_and_settle(mujoco, model, data)
    finally:
        os.chdir(old_cwd)

    if args.perception == "rgbd":
        perceived = rgbd_target_point_cloud(mujoco, model, data)
        points = np.asarray(perceived["points"], dtype=np.float64)
        if perception_preview_path is not None:
            save_perception_preview(
                perception_preview_path,
                np.asarray(perceived["rgb"]),
                np.asarray(perceived["mask"]),
                points,
            )
            print(f"Perception preview saved: {perception_preview_path}")
        if len(points) < args.min_target_points:
            raise SystemExit(f"Only {len(points)} target RGB-D points found; need at least {args.min_target_points}.")
        cloud = perceived["cloud"]
        target_pose = np.eye(4, dtype=np.float64)
        target_pose[:3, 3] = np.median(points, axis=0)
    else:
        geom_names = ["target"] if args.cloud == "target" else ["target", "ob_a", "ob_b", "ob_c"]
        cloud = scene_point_cloud(mujoco, model, data, geom_names=geom_names, points_per_geom=args.points_per_geom)
        target_pose = body_pose(mujoco, model, data, "target_body")

    graspnet = Graspnet()
    poses, _, remain_gg = graspnet.grasp_detection(cloud, {"target": target_pose})
    write_candidates(output_path, poses, target_pose)

    print(f"Generated {len(poses)} target grasp candidates")
    print(f"Saved: {output_path}")
    if preview_path is not None:
        save_preview(preview_path, cloud, poses)
        print(f"Preview saved: {preview_path}")
    for idx, pose in enumerate(poses[:5]):
        print(f"[{idx}] {np.array2string(np.asarray(pose), precision=5, suppress_small=True)}")

    if args.visualize:
        o3d.visualization.draw_geometries([cloud, *remain_gg[:50]])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
