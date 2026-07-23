"""Grasp candidate serialization and preview helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def body_pose(mujoco, model, data, body_name: str) -> np.ndarray:
    """Implement the module's body pose operation.

    实现本模块的`body``pose`功能。

    English contract / 英文契约:
        Purpose: ``body_pose`` implements the body pose step.
        Inputs: ``mujoco``, ``model``, ``data``, ``body_name``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``mujoco.mj_name2id``, ``SystemExit``, ``np.eye``, ``data.xmat[bid].reshape``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``body_pose`` 实现`body``pose`步骤。
        输入：``mujoco``、``model``、``data``、``body_name``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``mujoco.mj_name2id``、``SystemExit``、``np.eye``、``data.xmat[bid].reshape``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        raise SystemExit(f"Body not found in scene: {body_name}")
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = data.xmat[bid].reshape(3, 3)
    pose[:3, 3] = data.xpos[bid]
    return pose


def write_candidates(path: Path, poses: list[np.ndarray], object_pose: np.ndarray) -> None:
    """Implement the module's write candidates operation.

    实现本模块的`write``candidates`功能。

    English contract / 英文契约:
        Purpose: ``write_candidates`` implements the write candidates step.
        Inputs: ``path``, ``poses``, ``object_pose``.
        Output: Returns ``None``.
        Flow: directly calls ``path.parent.mkdir``, ``object_pose.tolist``, ``len``, ``pose.tolist``, ``path.write_text``, ``json.dumps``; contains 0 decision/iteration nodes.
        Side effects: may perform file or serialization I/O.

    中文契约：
        用途：``write_candidates`` 实现`write``candidates`步骤。
        输入：``path``、``poses``、``object_pose``。
        输出：返回 ``None``。
        流程：直接调用 ``path.parent.mkdir``、``object_pose.tolist``、``len``、``pose.tolist``、``path.write_text``、``json.dumps``；包含 0 个判断或循环节点。
        副作用：可能执行文件或序列化 I/O。
    """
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
    """Implement the module's save preview operation.

    实现本模块的`save``preview`功能。

    English contract / 英文契约:
        Purpose: ``save_preview`` implements the save preview step.
        Inputs: ``path``, ``cloud``, ``poses``, ``max_poses``.
        Output: Returns ``None``.
        Flow: directly calls ``matplotlib.use``, ``np.asarray``, ``path.parent.mkdir``, ``plt.figure``, ``fig.add_subplot``, ``len``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``save_preview`` 实现`save``preview`步骤。
        输入：``path``、``cloud``、``poses``、``max_poses``。
        输出：返回 ``None``。
        流程：直接调用 ``matplotlib.use``、``np.asarray``、``path.parent.mkdir``、``plt.figure``、``fig.add_subplot``、``len``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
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
