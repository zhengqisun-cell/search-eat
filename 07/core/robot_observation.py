"""Robot observation poses and settling helpers."""

from __future__ import annotations

import numpy as np

import config as cfg


HOME = np.array(cfg.HOME, dtype=float)
OBSERVATION_OFFSETS = {
    name: np.array(offset, dtype=float)
    for name, offset in cfg.OBSERVATION_OFFSETS.items()
}
ENVIRONMENT_OBSERVATION_OFFSETS = {
    name: np.array(offset, dtype=float)
    for name, offset in cfg.ENVIRONMENT_OBSERVATION_OFFSETS.items()
}
ENVIRONMENT_SUPPLEMENTAL_OFFSETS = {
    name: np.array(offset, dtype=float)
    for name, offset in cfg.ENVIRONMENT_SUPPLEMENTAL_OFFSETS.items()
}


def set_home_and_settle(mujoco, model, data, steps: int = 300) -> None:
    """Put the wrist camera in the nominal observation pose.

    English contract / 英文契约:
        Purpose: ``set_home_and_settle`` implements the set home and settle step.
        Inputs: ``mujoco``, ``model``, ``data``, ``steps``.
        Output: Returns ``None``.
        Flow: directly calls ``min``, ``len``, ``mujoco.mj_forward``, ``range``, ``mujoco.mj_step``; contains 3 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``set_home_and_settle`` 实现`set``home``and``settle`步骤。
        输入：``mujoco``、``model``、``data``、``steps``。
        输出：返回 ``None``。
        流程：直接调用 ``min``、``len``、``mujoco.mj_forward``、``range``、``mujoco.mj_step``；包含 3 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    nq = min(6, model.nq, len(HOME))
    nu = min(6, model.nu, len(HOME))
    data.qpos[:nq] = HOME[:nq]
    if nu:
        data.ctrl[:nu] = HOME[:nu]
    mujoco.mj_forward(model, data)
    for _ in range(steps):
        if nu:
            data.ctrl[:nu] = HOME[:nu]
        mujoco.mj_step(model, data)


def _offset_qposes(
    model,
    offsets: dict[str, np.ndarray],
    names: list[str] | None = None,
) -> list[tuple[str, np.ndarray]]:
    """Convert named HOME offsets into clipped six-joint commands.

    中文：将相对 ``HOME`` 的具名偏移转换为经关节限位裁剪的
    六关节指令。

    Inputs / 输入:
        model: loaded MuJoCo model exposing the first six joint ranges.
        offsets: mapping from view name to a six-value HOME offset.
        names: optional ordered subset of the mapping.

    Outputs / 输出:
        Ordered ``(name, qpos)`` scan commands.

    English contract / 英文契约:
        Purpose: ``_offset_qposes`` implements the offset qposes step.
        Inputs: ``model``, ``offsets``, ``names``.
        Output: Returns ``list[tuple[str, np.ndarray]]``.
        Flow: directly calls ``list``, ``ValueError``, ``np.clip``, ``qposes.append``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_offset_qposes`` 实现`offset``qposes`步骤。
        输入：``model``、``offsets``、``names``。
        输出：返回 ``list[tuple[str, np.ndarray]]``。
        流程：直接调用 ``list``、``ValueError``、``np.clip``、``qposes.append``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    names = names or list(offsets)
    qposes = []
    for name in names:
        if name not in offsets:
            raise ValueError(f"unknown observation pose: {name}")
        q = HOME + offsets[name]
        q = np.clip(q, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
        qposes.append((name, q))
    return qposes


def observation_qposes(model, names: list[str] | None = None) -> list[tuple[str, np.ndarray]]:
    """Return the normal target-focused bootstrap scan poses.

    中文：返回常规的目标导向启动扫描位姿。

    English contract / 英文契约:
        Purpose: ``observation_qposes`` implements the observation qposes step.
        Inputs: ``model``, ``names``.
        Output: Returns ``list[tuple[str, np.ndarray]]``.
        Flow: directly calls ``_offset_qposes``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``observation_qposes`` 实现`observation``qposes`步骤。
        输入：``model``、``names``。
        输出：返回 ``list[tuple[str, np.ndarray]]``。
        流程：直接调用 ``_offset_qposes``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    return _offset_qposes(model, OBSERVATION_OFFSETS, names)


def environment_qposes(model, *, supplemental: bool = False) -> list[tuple[str, np.ndarray]]:
    """Return wide-survey or supplemental wrist-camera pose candidates.

    中文：返回广角环境普查候选位姿；``supplemental=True`` 时返回
    平台覆盖不足时使用的补充候选。本函数只生成候选，实际执行前
    仍必须通过观测占用路径守卫。

    Inputs / 输入:
        model: loaded MuJoCo robot model.
        supplemental: select the supplemental candidate pool when true.

    Outputs / 输出:
        Ordered named six-joint candidate commands.

    English contract / 英文契约:
        Purpose: ``environment_qposes`` implements the environment qposes step.
        Inputs: ``model``, ``supplemental``.
        Output: Returns ``list[tuple[str, np.ndarray]]``.
        Flow: directly calls ``_offset_qposes``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``environment_qposes`` 实现`environment``qposes`步骤。
        输入：``model``、``supplemental``。
        输出：返回 ``list[tuple[str, np.ndarray]]``。
        流程：直接调用 ``_offset_qposes``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    offsets = ENVIRONMENT_SUPPLEMENTAL_OFFSETS if supplemental else ENVIRONMENT_OBSERVATION_OFFSETS
    return _offset_qposes(model, offsets)
