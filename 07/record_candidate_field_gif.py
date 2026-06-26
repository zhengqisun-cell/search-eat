"""Record a rotating GIF with every GraspNet candidate drawn in the MuJoCo scene."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import evaluate_grasp_shapes as eval_shapes
import graspnet_from_mujoco as bridge


SCRIPT_DIR = Path(__file__).resolve().parent


def add_candidate_overlay(mujoco, scene, poses: list[np.ndarray], highlight: int) -> None:
    colors = {
        "all": np.array([0.10, 0.95, 0.25, 0.38]),
        "highlight": np.array([1.0, 0.12, 0.05, 0.95]),
        "approach": np.array([0.15, 0.40, 1.0, 0.85]),
    }
    ident = np.eye(3).reshape(-1)
    for idx, pose in enumerate(poses):
        pose = np.asarray(pose, dtype=float)
        axes = eval_shapes.candidate_jaw_axes(pose)
        if not axes:
            continue
        point = pose[:3]
        jaw = axes[0] / (np.linalg.norm(axes[0]) + 1e-9)
        is_highlight = idx < highlight
        radius = 0.0028 if is_highlight else 0.0012
        half_len = 0.045 if is_highlight else 0.026
        rgba = colors["highlight"] if is_highlight else colors["all"]

        if scene.ngeom + 2 >= scene.maxgeom:
            return
        mujoco.mjv_connector(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            radius,
            point - half_len * jaw,
            point + half_len * jaw,
        )
        scene.geoms[scene.ngeom].rgba[:] = rgba
        scene.ngeom += 1

        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius * 1.8, radius * 1.8, radius * 1.8]),
            point,
            ident,
            rgba,
        )
        scene.ngeom += 1

        if is_highlight and scene.ngeom < scene.maxgeom:
            mujoco.mjv_connector(
                scene.geoms[scene.ngeom],
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                radius * 0.75,
                point,
                point + np.array([0.0, 0.0, eval_shapes.APPROACH_DZ]),
            )
            scene.geoms[scene.ngeom].rgba[:] = colors["approach"]
            scene.ngeom += 1


def label_frame(frame: np.ndarray, text: str) -> Image.Image:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    draw.rectangle((12, 10, 520, 58), fill=(0, 0, 0, 130))
    draw.text((24, 22), text, fill=(255, 255, 255, 255))
    return image


def settle_scene(mujoco, model, data) -> None:
    data.qpos[:6] = eval_shapes.HOME
    data.ctrl[:6] = eval_shapes.HOME
    mujoco.mj_forward(model, data)
    eval_shapes.settle(mujoco, model, data)


def compute_candidates(mujoco, Graspnet, model, data, args) -> tuple[list[np.ndarray], int]:
    if args.perception == "rgbd":
        perceived = bridge.rgbd_target_point_cloud(mujoco, model, data)
        points = np.asarray(perceived["points"], dtype=np.float64)
        visible = int(len(points))
        if visible < args.min_target_points:
            raise RuntimeError(f"only {visible} RGB-D target points found")
        cloud = perceived["cloud"]
        target_pose = np.eye(4, dtype=np.float64)
        target_pose[:3, 3] = np.median(points, axis=0)
    else:
        cloud = bridge.scene_point_cloud(mujoco, model, data, ["target"], args.points_per_geom)
        target_pose = bridge.body_pose(mujoco, model, data, "target_body")
        visible = len(np.asarray(cloud.points))

    graspnet = Graspnet()
    poses, _, _ = graspnet.grasp_detection(cloud, {"target": target_pose})
    return [np.asarray(pose, dtype=float) for pose in poses], visible


def render_shape(mujoco, Graspnet, shape: str, args) -> list[Image.Image]:
    xml_path = eval_shapes.make_shape_xml(shape, eval_shapes.SHAPES[shape], SCRIPT_DIR / "model")
    old_cwd = Path.cwd()
    try:
        os.chdir(xml_path.parent)
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)
        settle_scene(mujoco, model, data)
    finally:
        os.chdir(old_cwd)

    poses, visible = compute_candidates(mujoco, Graspnet, model, data, args)
    draw_poses = poses if args.max_draw_candidates <= 0 else poses[: args.max_draw_candidates]
    print(f"{shape}: visible_points={visible}, candidates={len(poses)}, drawn={len(draw_poses)}")

    renderer = mujoco.Renderer(model, args.height, args.width, max_geom=max(10000, len(draw_poses) * 3 + 2000))
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0.29, 0.0, 0.075]
    camera.distance = args.distance
    camera.elevation = args.elevation
    opt = mujoco.MjvOption()

    frames = []
    try:
        for idx in range(args.frames_per_shape):
            camera.azimuth = args.azimuth_start + args.azimuth_sweep * idx / max(args.frames_per_shape - 1, 1)
            renderer.update_scene(data, camera=camera, scene_option=opt)
            add_candidate_overlay(mujoco, renderer.scene, draw_poses, args.highlight)
            frame = renderer.render().copy()
            label = f"{shape} | candidates {len(poses)} | drawn {len(draw_poses)} | RGB-D points {visible}"
            frames.append(label_frame(frame, label))
    finally:
        renderer.close()
    return frames


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graspnet-root", type=Path, default=Path(os.environ.get("GRASPNET_ROOT", bridge.DEFAULT_GRASPNET_ROOT)))
    parser.add_argument(
        "--graspnet-checkpoint",
        type=Path,
        default=Path(os.environ.get("GRASPNET_CHECKPOINT", bridge.DEFAULT_GRASPNET_CHECKPOINT)),
    )
    parser.add_argument("--perception", choices=("rgbd", "privileged"), default="rgbd")
    parser.add_argument("--min-target-points", type=int, default=80)
    parser.add_argument("--points-per-geom", type=int, default=2000)
    parser.add_argument("--shapes", nargs="+", choices=sorted(eval_shapes.SHAPES), default=list(eval_shapes.SHAPES))
    parser.add_argument("--output", type=Path, default=SCRIPT_DIR / "results" / "candidate_field_rgbd_all_shapes.gif")
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--frames-per-shape", type=int, default=18)
    parser.add_argument("--duration-ms", type=int, default=90)
    parser.add_argument("--highlight", type=int, default=12)
    parser.add_argument("--max-draw-candidates", type=int, default=0, help="0 means draw every generated candidate.")
    parser.add_argument("--distance", type=float, default=0.74)
    parser.add_argument("--elevation", type=float, default=-28.0)
    parser.add_argument("--azimuth-start", type=float, default=80.0)
    parser.add_argument("--azimuth-sweep", type=float, default=110.0)
    args = parser.parse_args()
    args.graspnet_root = args.graspnet_root.resolve()
    args.graspnet_checkpoint = args.graspnet_checkpoint.resolve()
    args.output = args.output.resolve()

    mujoco = bridge.require_mujoco()
    _, Graspnet = bridge.load_graspnet(args.graspnet_root, args.graspnet_checkpoint)

    all_frames: list[Image.Image] = []
    for shape in args.shapes:
        all_frames.extend(render_shape(mujoco, Graspnet, shape, args))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    all_frames[0].save(
        args.output,
        save_all=True,
        append_images=all_frames[1:],
        duration=args.duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
