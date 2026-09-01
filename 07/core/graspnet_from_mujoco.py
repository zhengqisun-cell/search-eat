"""Public bridge between the 07 workflow and perception/GraspNet helpers.

This module intentionally contains no executable workflow. It owns the small
GraspNet runtime seam used by ``workflow.py`` and ``grasp_execution.py``:
dependency loading, target-body pose conversion, and re-exported RGB-D helpers.

本模块只提供 07 工作流与感知/GraspNet 之间的小型运行时接口：
加载依赖、转换目标位姿，并转发 RGB-D 辅助函数；不包含独立执行流程。

Inputs / 输入:
    MuJoCo model/data, observation joint poses, and RGB-D point clouds supplied
    to the re-exported helpers.
Outputs / 输出:
    Helper results and constants; importing this module has no simulation or
    file-writing side effects. Dependency loading occurs only when requested.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from geometry_cloud import point_cloud as _point_cloud
from geometry_cloud import scene_point_cloud
from rgbd_perception import camera_frustum_world, rgbd_target_point_cloud
from robot_observation import observation_qposes


DEFAULT_THINKGRASP_ROOT = Path(
    os.environ.get("THINKGRASP_ROOT", "/home/zhengqi-sun/桌面/ThinkGrasp-git")
)


def require_mujoco():
    """Load MuJoCo or fail with the project-specific install guidance.

    English contract:
        Input: none.
        Output: imported ``mujoco`` module.
        Failure: ``SystemExit`` with an actionable install command.
        Side effects: imports one runtime dependency on demand.

    中文契约：
        输入：无。
        输出：已导入的 ``mujoco`` 模块。
        失败：抛出带有可执行安装命令的 ``SystemExit``。
        副作用：仅在调用时导入运行时依赖。
    """

    try:
        import mujoco  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "This prototype needs mujoco in the same Python env as ThinkGrasp.\n"
            "Install it with:\n"
            "  /home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python -m pip install mujoco\n"
        ) from exc
    return mujoco


def load_thinkgrasp(root: Path):
    """Load Open3D and GraspNet from one explicit ThinkGrasp checkout.

    English contract:
        Input: existing ThinkGrasp repository root.
        Output: ``(open3d, Graspnet)`` imports.
        Failure: ``SystemExit`` when the root does not exist.
        Side effects: prepends the requested checkout to ``sys.path``.

    中文契约：
        输入：已存在的 ThinkGrasp 仓库根目录。
        输出：``(open3d, Graspnet)`` 导入对象。
        失败：目录不存在时抛出 ``SystemExit``。
        副作用：将指定仓库加到 ``sys.path`` 最前面。
    """

    if not root.exists():
        raise SystemExit(f"ThinkGrasp root not found: {root}")
    sys.path.insert(0, str(root))

    import open3d as o3d  # type: ignore
    from grasp_detetor import Graspnet  # type: ignore

    return o3d, Graspnet


def body_pose(mujoco, model, data, body_name: str) -> np.ndarray:
    """Return one MuJoCo body pose as a 4x4 world transform.

    English contract:
        Inputs: MuJoCo API, loaded model/data, and a body name.
        Output: 4x4 homogeneous world transform used by GraspNet diagnostics.
        Failure: ``SystemExit`` when the body is absent.
        Side effects: none.

    中文契约：
        输入：MuJoCo 接口、已加载的 model/data 和物体名。
        输出：GraspNet 诊断使用的 4x4 世界坐标齐次变换。
        失败：物体不存在时抛出 ``SystemExit``。
        副作用：无。
    """

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise SystemExit(f"Body not found in scene: {body_name}")
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = data.xmat[body_id].reshape(3, 3)
    pose[:3, 3] = data.xpos[body_id]
    return pose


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
