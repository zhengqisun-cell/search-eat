"""Public bridge between the 07 workflow and perception/GraspNet helpers.

This module intentionally contains no executable workflow. It keeps the small
set of historical import names used by ``workflow.py`` and
``grasp_execution.py`` while their implementations live in focused modules.

本模块只提供 07 工作流与感知/GraspNet 辅助函数之间的公共导入外观，不再
包含独立执行流程。这样可保留现有调用名，同时让真实实现留在职责明确的模块中。

Inputs / 输入:
    MuJoCo model/data, observation joint poses, and RGB-D point clouds supplied
    to the re-exported helpers.
Outputs / 输出:
    Imported helper functions and constants; importing this module has no
    simulation or file-writing side effects.
"""

from dependencies import load_thinkgrasp, require_mujoco
from geometry_cloud import point_cloud as _point_cloud
from geometry_cloud import scene_point_cloud
from grasp_io import body_pose
from project_paths import DEFAULT_THINKGRASP_ROOT
from rgbd_perception import camera_frustum_world, rgbd_target_point_cloud
from robot_observation import observation_qposes


__all__ = [
    "DEFAULT_THINKGRASP_ROOT",
    "_point_cloud",
    "body_pose",
    "camera_frustum_world",
    "load_thinkgrasp",
    "observation_qposes",
    "require_mujoco",
    "rgbd_target_point_cloud",
    "scene_point_cloud",
]
