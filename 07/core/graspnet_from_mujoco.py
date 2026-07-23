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
    """Implement the module's load scene operation.

    实现本模块的加载`scene`功能。

    English contract / 英文契约:
        Purpose: ``_load_scene`` implements the load scene step.
        Inputs: ``mujoco``, ``xml``.
        Output: Returns explicit-path values shaped as: tuple.
        Flow: directly calls ``Path.cwd``, ``os.chdir``, ``mujoco.MjModel.from_xml_path``, ``str``, ``mujoco.MjData``, ``set_home_and_settle``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_load_scene`` 实现加载`scene`步骤。
        输入：``mujoco``、``xml``。
        输出：返回显式路径产生的值，形式为：元组。
        流程：直接调用 ``Path.cwd``、``os.chdir``、``mujoco.MjModel.from_xml_path``、``str``、``mujoco.MjData``、``set_home_and_settle``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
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
    """Implement the module's target cloud from args operation.

    实现本模块的目标`cloud``from``args`功能。

    English contract / 英文契约:
        Purpose: ``_target_cloud_from_args`` implements the target cloud from args step.
        Inputs: ``mujoco``, ``model``, ``data``, ``args``.
        Output: Returns explicit-path values shaped as: tuple.
        Flow: directly calls ``rgbd_target_point_cloud``, ``np.asarray``, ``save_perception_preview``, ``args.save_perception_preview.resolve``, ``print``, ``len``; contains 3 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_target_cloud_from_args`` 实现目标`cloud``from``args`步骤。
        输入：``mujoco``、``model``、``data``、``args``。
        输出：返回显式路径产生的值，形式为：元组。
        流程：直接调用 ``rgbd_target_point_cloud``、``np.asarray``、``save_perception_preview``、``args.save_perception_preview.resolve``、``print``、``len``；包含 3 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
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
    """Implement the module's run graspnet operation.

    实现本模块的`run``graspnet`功能。

    English contract / 英文契约:
        Purpose: ``run_graspnet`` implements the run graspnet step.
        Inputs: ``Graspnet``, ``cloud``, ``target_pose``, ``thinkgrasp_root``.
        Output: Returns explicit-path values shaped as: tuple.
        Flow: directly calls ``Path.cwd``, ``os.chdir``, ``Graspnet``, ``graspnet.grasp_detection``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``run_graspnet`` 实现`run``graspnet`步骤。
        输入：``Graspnet``、``cloud``、``target_pose``、``thinkgrasp_root``。
        输出：返回显式路径产生的值，形式为：元组。
        流程：直接调用 ``Path.cwd``、``os.chdir``、``Graspnet``、``graspnet.grasp_detection``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    old_cwd = Path.cwd()
    try:
        os.chdir(thinkgrasp_root)
        graspnet = Graspnet()
        poses, _, remain_gg = graspnet.grasp_detection(cloud, {"target": target_pose})
    finally:
        os.chdir(old_cwd)
    return poses, remain_gg
