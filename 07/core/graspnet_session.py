"""Process-local ThinkGrasp/GraspNet inference session.

Inputs:
    The ThinkGrasp ``Graspnet`` class, a repository root, a point cloud, and an
    observation-derived target pose.

Outputs:
    Grasp pose arrays from the unchanged ThinkGrasp model. The checkpoint is
    loaded once per process when caching is enabled.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


class GraspNetSession:
    """Own one loaded GraspNet instance for all inference calls in an episode."""

    def __init__(self, graspnet_class, thinkgrasp_root: Path):
        """Implement the module's init operation.

        实现本模块的`init`功能。

        English contract / 英文契约:
            Purpose: ``GraspNetSession.__init__`` implements the init step.
            Inputs: ``self``, ``graspnet_class``, ``thinkgrasp_root``.
            Output: Returns ``None``.
            Flow: directly calls ``Path(thinkgrasp_root).expanduser().resolve``, ``Path(thinkgrasp_root).expanduser``, ``Path``, ``Path.cwd``, ``os.chdir``, ``graspnet_class``; contains 1 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``GraspNetSession.__init__`` 实现`init`步骤。
            输入：``self``、``graspnet_class``、``thinkgrasp_root``。
            输出：返回 ``None``。
            流程：直接调用 ``Path(thinkgrasp_root).expanduser().resolve``、``Path(thinkgrasp_root).expanduser``、``Path``、``Path.cwd``、``os.chdir``、``graspnet_class``；包含 1 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """
        self.thinkgrasp_root = Path(thinkgrasp_root).expanduser().resolve()
        old_cwd = Path.cwd()
        try:
            os.chdir(self.thinkgrasp_root)
            self.model = graspnet_class()
        finally:
            os.chdir(old_cwd)
        self.inference_calls = 0

    def detect(self, cloud, target_pose: np.ndarray) -> list[np.ndarray]:
        """Implement the module's detect operation.

        实现本模块的`detect`功能。

        English contract / 英文契约:
            Purpose: ``GraspNetSession.detect`` implements the detect step.
            Inputs: ``self``, ``cloud``, ``target_pose``.
            Output: Returns ``list[np.ndarray]``.
            Flow: directly calls ``Path.cwd``, ``os.chdir``, ``self.model.grasp_detection``, ``np.asarray``; contains 1 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``GraspNetSession.detect`` 实现`detect`步骤。
            输入：``self``、``cloud``、``target_pose``。
            输出：返回 ``list[np.ndarray]``。
            流程：直接调用 ``Path.cwd``、``os.chdir``、``self.model.grasp_detection``、``np.asarray``；包含 1 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """
        old_cwd = Path.cwd()
        try:
            os.chdir(self.thinkgrasp_root)
            poses, _, _ = self.model.grasp_detection(cloud, {"target": target_pose})
        finally:
            os.chdir(old_cwd)
        self.inference_calls += 1
        return [np.asarray(pose, dtype=float) for pose in poses]


_SESSIONS: dict[tuple[int, str], GraspNetSession] = {}


def get_graspnet_session(graspnet_class, thinkgrasp_root: Path, enabled: bool = True) -> GraspNetSession:
    """Return a cached session, or a fresh one when rollback mode is requested.

    English contract / 英文契约:
        Purpose: ``get_graspnet_session`` implements the get graspnet session step.
        Inputs: ``graspnet_class``, ``thinkgrasp_root``, ``enabled``.
        Output: Returns ``GraspNetSession``.
        Flow: directly calls ``str``, ``Path(thinkgrasp_root).expanduser().resolve``, ``Path(thinkgrasp_root).expanduser``, ``Path``, ``GraspNetSession``, ``id``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``get_graspnet_session`` 实现`get``graspnet`会话步骤。
        输入：``graspnet_class``、``thinkgrasp_root``、``enabled``。
        输出：返回 ``GraspNetSession``。
        流程：直接调用 ``str``、``Path(thinkgrasp_root).expanduser().resolve``、``Path(thinkgrasp_root).expanduser``、``Path``、``GraspNetSession``、``id``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    root = str(Path(thinkgrasp_root).expanduser().resolve())
    if not enabled:
        return GraspNetSession(graspnet_class, Path(root))
    key = (id(graspnet_class), root)
    if key not in _SESSIONS:
        _SESSIONS[key] = GraspNetSession(graspnet_class, Path(root))
    return _SESSIONS[key]
