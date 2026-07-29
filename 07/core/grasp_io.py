"""Small pose conversion helpers shared by grasp modules.

抓取模块共享的小型位姿转换辅助函数。
"""

from __future__ import annotations

import numpy as np


def body_pose(mujoco, model, data, body_name: str) -> np.ndarray:
    """Return one MuJoCo body pose as a 4x4 world transform.

    English contract / 英文契约:
        Purpose: convert an existing body transform into the matrix format used
        by GraspNet adapters and offline diagnostics.
        Inputs: MuJoCo API, loaded model/data, and a body name.
        Output: a 4x4 homogeneous world transform.
        Side effects: none; missing bodies raise ``SystemExit``.

    中文契约：
        用途：把已有的物体位姿转换为 GraspNet 适配器和离线诊断使用的矩阵。
        输入：MuJoCo API、已加载的模型/数据和物体名称。
        输出：4x4 世界坐标齐次变换矩阵。
        副作用：无；找不到物体时抛出 ``SystemExit``。
    """

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise SystemExit(f"Body not found in scene: {body_name}")
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = data.xmat[body_id].reshape(3, 3)
    pose[:3, 3] = data.xpos[body_id]
    return pose


__all__ = ["body_pose"]
