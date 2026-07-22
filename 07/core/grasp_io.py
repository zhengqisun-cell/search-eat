"""Grasp candidate serialization and preview helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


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
