"""Bridge MuJoCo perception into ThinkGrasp's GraspNet."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from dependencies import load_thinkgrasp, require_mujoco
from geometry_cloud import (
    point_cloud as _point_cloud,
    sample_box_surface,
    sample_cylinder_surface,
    sample_sphere_surface,
    scene_point_cloud,
)
from grasp_io import body_pose
from project_paths import DEFAULT_THINKGRASP_ROOT
from rgbd_perception import (
    camera_frustum_world,
    camera_points as _camera_points,
    magenta_target_mask,
    render_wrist_rgbd,
    rgbd_scene_point_cloud,
    rgbd_target_point_cloud,
    rgbd_target_point_cloud_multiview,
    save_perception_preview,
)
from robot_observation import HOME, OBSERVATION_OFFSETS, observation_qposes, set_home_and_settle


def _load_scene(mujoco, xml: Path):
    model_dir = xml.parent
    old_cwd = Path.cwd()
    try:
        os.chdir(model_dir)
        model = mujoco.MjModel.from_xml_path(str(xml))
        data = mujoco.MjData(model)
        set_home_and_settle(mujoco, model, data)
    finally:
        os.chdir(old_cwd)
    return model, data


def _target_cloud_from_args(mujoco, model, data, args):
    if args.perception == "rgbd":
        perceived = rgbd_target_point_cloud(mujoco, model, data)
        points = np.asarray(perceived["points"], dtype=np.float64)
        if args.save_perception_preview is not None:
            save_perception_preview(
                args.save_perception_preview.resolve(),
                np.asarray(perceived["rgb"]),
                np.asarray(perceived["mask"]),
                points,
            )
            print(f"Perception preview saved: {args.save_perception_preview.resolve()}")
        if len(points) < args.min_target_points:
            raise SystemExit(f"Only {len(points)} target RGB-D points found; need at least {args.min_target_points}.")
        cloud = perceived["cloud"]
        target_pose = np.eye(4, dtype=np.float64)
        target_pose[:3, 3] = np.median(points, axis=0)
        return cloud, target_pose

    geom_names = ["target"] if args.cloud == "target" else ["target", "ob_a", "ob_b", "ob_c"]
    cloud = scene_point_cloud(mujoco, model, data, geom_names=geom_names, points_per_geom=args.points_per_geom)
    target_pose = body_pose(mujoco, model, data, "target_body")
    return cloud, target_pose


def run_graspnet(Graspnet, cloud, target_pose: np.ndarray, thinkgrasp_root: Path):
    old_cwd = Path.cwd()
    try:
        os.chdir(thinkgrasp_root)
        graspnet = Graspnet()
        poses, _, remain_gg = graspnet.grasp_detection(cloud, {"target": target_pose})
    finally:
        os.chdir(old_cwd)
    return poses, remain_gg
