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
        self.thinkgrasp_root = Path(thinkgrasp_root).expanduser().resolve()
        old_cwd = Path.cwd()
        try:
            os.chdir(self.thinkgrasp_root)
            self.model = graspnet_class()
        finally:
            os.chdir(old_cwd)
        self.inference_calls = 0

    def detect(self, cloud, target_pose: np.ndarray) -> list[np.ndarray]:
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
    """Return a cached session, or a fresh one when rollback mode is requested."""

    root = str(Path(thinkgrasp_root).expanduser().resolve())
    if not enabled:
        return GraspNetSession(graspnet_class, Path(root))
    key = (id(graspnet_class), root)
    if key not in _SESSIONS:
        _SESSIONS[key] = GraspNetSession(graspnet_class, Path(root))
    return _SESSIONS[key]
