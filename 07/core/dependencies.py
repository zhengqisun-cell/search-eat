"""Runtime dependency loading for MuJoCo and ThinkGrasp."""

from __future__ import annotations

import sys
from pathlib import Path


def require_mujoco():
    """Implement the module's require mujoco operation.

    实现本模块的`require``mujoco`功能。

    English contract / 英文契约:
        Purpose: ``require_mujoco`` implements the require mujoco step.
        Inputs: none.
        Output: Returns explicit-path values shaped as: referenced runtime value.
        Flow: directly calls ``SystemExit``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``require_mujoco`` 实现`require``mujoco`步骤。
        输入：无。
        输出：返回显式路径产生的值，形式为：运行时引用值。
        流程：直接调用 ``SystemExit``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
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
    """Implement the module's load thinkgrasp operation.

    实现本模块的加载`thinkgrasp`功能。

    English contract / 英文契约:
        Purpose: ``load_thinkgrasp`` implements the load thinkgrasp step.
        Inputs: ``root``.
        Output: Returns explicit-path values shaped as: tuple.
        Flow: directly calls ``root.exists``, ``SystemExit``, ``sys.path.insert``, ``str``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``load_thinkgrasp`` 实现加载`thinkgrasp`步骤。
        输入：``root``。
        输出：返回显式路径产生的值，形式为：元组。
        流程：直接调用 ``root.exists``、``SystemExit``、``sys.path.insert``、``str``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    if not root.exists():
        raise SystemExit(f"ThinkGrasp root not found: {root}")
    sys.path.insert(0, str(root))

    import open3d as o3d  # type: ignore
    from grasp_detetor import Graspnet  # type: ignore

    return o3d, Graspnet
