"""Runtime dependency loading for MuJoCo and ThinkGrasp."""

from __future__ import annotations

import sys
from pathlib import Path


def require_mujoco():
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
    if not root.exists():
        raise SystemExit(f"ThinkGrasp root not found: {root}")
    sys.path.insert(0, str(root))

    import open3d as o3d  # type: ignore
    from grasp_detetor import Graspnet  # type: ignore

    return o3d, Graspnet
