"""Evaluate GraspNet candidates on the 07 SO-101 arm with simple target shapes."""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

import config as cfg
import graspnet_from_mujoco as bridge
from shape_scene import SHAPES, make_shape_xml


SCRIPT_DIR = Path(__file__).resolve().parent
BASE_XML = SCRIPT_DIR / "model" / "grasp_scene.xml"
RESULTS_DIR = SCRIPT_DIR / "results"
PLAT_TOP = cfg.PLAT_TOP
HOME = np.array(cfg.HOME, dtype=float)
GRIP_OPEN = cfg.GRIP_OPEN
GFC = cfg.GFC
CLOSE_STEPS = cfg.CLOSE_STEPS
APPROACH_DZ = cfg.APPROACH_DZ
GRASP_GAP = cfg.GRASP_GAP
GRASP_Z_BIAS = cfg.GRASP_Z_BIAS
PRECLOSE_CLEARANCE = cfg.PRECLOSE_CLEARANCE
MOVE_STEP = cfg.MOVE_STEP
LIFT_STEP = cfg.LIFT_STEP
SOFT_GRIP_MARGIN = 0.0006
SOFT_GRIP_GAP = 0.0001
SOFT_GRIP_SOLREF = "0.006 1"
SOFT_GRIP_SOLIMP = "0.94 0.995 0.0005"


@dataclass
class PerceivedTarget:
    mode: str
    target_cloud: object
    target_points: np.ndarray
    scene_cloud: object | None
    center: np.ndarray | None
    top: float | None
    bottom: float | None
    extent: list[float] | None
    visible_point_count: int
    rgb: np.ndarray | None = None
    mask: np.ndarray | None = None


@dataclass
class CandidateRank:
    index: int
    pose: np.ndarray
    jaw: np.ndarray
    engage: np.ndarray
    score: float
    base_score: float
    center_penalty: float
    z_penalty: float
    pad_proxy_contacts_fixed: int
    pad_proxy_contacts_moving: int
    pad_proxy_min_dist_fixed: float
    pad_proxy_min_dist_moving: float
    pad_proxy_penalty: float
    pad_proxy_entry_penalty: float
    pad_proxy_column_like: bool
    side_center_penalty: float
    side_center_offset_norm: float
    center_distance: float
    center_distance_norm: float
    feasible: bool
    pre_err: float
    pre_rot: float
    grasp_err: float
    grasp_rot: float
    preclose_path_safe: bool = True
    preclose_blocking_geom: str = ""
    closure_feasible: bool = True
    closure_q: float = 0.0
    closure_aperture: float = 0.0
    closure_width_error: float = 0.0
    predicted_target_shift: float = 0.0


def runtime_params() -> dict[str, float | int]:
    """Implement the module's runtime params operation.

    实现本模块的`runtime``params`功能。

    English contract / 英文契约:
        Purpose: ``runtime_params`` implements the runtime params step.
        Inputs: none.
        Output: Returns ``dict[str, float | int]``.
        Flow: directly calls no direct calls; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``runtime_params`` 实现`runtime``params`步骤。
        输入：无。
        输出：返回 ``dict[str, float | int]``。
        流程：直接调用 无直接调用；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    return {
        "gfc": GFC,
        "grip_open": GRIP_OPEN,
        "close_steps": CLOSE_STEPS,
        "grasp_gap": GRASP_GAP,
        "grasp_z_bias": GRASP_Z_BIAS,
        "preclose_clearance": PRECLOSE_CLEARANCE,
        "move_step": MOVE_STEP,
        "lift_step": LIFT_STEP,
    }


def apply_runtime_params(args) -> None:
    """Implement the module's apply runtime params operation.

    实现本模块的`apply``runtime``params`功能。

    English contract / 英文契约:
        Purpose: ``apply_runtime_params`` implements the apply runtime params step.
        Inputs: ``args``.
        Output: Returns ``None``.
        Flow: directly calls ``float``, ``int``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``apply_runtime_params`` 实现`apply``runtime``params`步骤。
        输入：``args``。
        输出：返回 ``None``。
        流程：直接调用 ``float``、``int``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    global GFC, GRIP_OPEN, CLOSE_STEPS, GRASP_GAP, GRASP_Z_BIAS, MOVE_STEP, LIFT_STEP

    GFC = float(args.gfc)
    GRIP_OPEN = float(args.grip_open)
    CLOSE_STEPS = int(args.close_steps)
    GRASP_GAP = float(args.grasp_gap)
    GRASP_Z_BIAS = float(args.grasp_z_bias)
    MOVE_STEP = float(args.move_step)
    LIFT_STEP = float(args.lift_step)


def ik_tcp(mujoco, model, data, tcp_id, gripper_body_id, pos, jaw_axis, grip, seed, iters=700, lam=0.06):
    """Implement the module's ik tcp operation.

    实现本模块的逆运动学`tcp`功能。

    English contract / 英文契约:
        Purpose: ``ik_tcp`` implements the ik tcp step.
        Inputs: ``mujoco``, ``model``, ``data``, ``tcp_id``, ``gripper_body_id``, ``pos``, ``jaw_axis``, ``grip``, ``seed``, ``iters``, ``lam``.
        Output: Returns explicit-path values shaped as: tuple.
        Flow: directly calls ``np.asarray(seed, dtype=float).copy``, ``np.asarray``, ``range``, ``mujoco.mj_forward``, ``data.xmat[gripper_body_id].reshape``, ``np.cross``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``ik_tcp`` 实现逆运动学`tcp`步骤。
        输入：``mujoco``、``model``、``data``、``tcp_id``、``gripper_body_id``、``pos``、``jaw_axis``、``grip``、``seed``、``iters``、``lam``。
        输出：返回显式路径产生的值，形式为：元组。
        流程：直接调用 ``np.asarray(seed, dtype=float).copy``、``np.asarray``、``range``、``mujoco.mj_forward``、``data.xmat[gripper_body_id].reshape``、``np.cross``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    q = np.asarray(seed, dtype=float).copy()
    q[5] = grip
    data.qpos[:6] = q
    for _ in range(iters):
        mujoco.mj_forward(model, data)
        ep = np.asarray(pos) - data.site_xpos[tcp_id]
        body_rot = data.xmat[gripper_body_id].reshape(3, 3)
        eo = np.cross(body_rot[:, 0], jaw_axis)
        jp = np.zeros((3, model.nv))
        jr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jp, jr, tcp_id)
        mujoco.mj_jacBody(model, data, None, jr, gripper_body_id)
        J = np.vstack([jp[:, :6], 0.65 * jr[:, :6]])
        e = np.concatenate([ep, 0.65 * eo])
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
        q[:6] = np.clip(q[:6] + dq, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
        q[5] = grip
        data.qpos[:6] = q
        if np.linalg.norm(ep) < 0.004 and np.linalg.norm(eo) < 0.04:
            break
    mujoco.mj_forward(model, data)
    pos_err = float(np.linalg.norm(np.asarray(pos) - data.site_xpos[tcp_id]))
    rot_err = float(np.linalg.norm(np.cross(data.xmat[gripper_body_id].reshape(3, 3)[:, 0], jaw_axis)))
    return q.copy(), pos_err, rot_err


def visual_finger_geom(model, mesh_name: str) -> int:
    """Implement the module's visual finger geom operation.

    实现本模块的`visual``finger``geom`功能。

    English contract / 英文契约:
        Purpose: ``visual_finger_geom`` implements the visual finger geom step.
        Inputs: ``model``, ``mesh_name``.
        Output: Returns ``int``.
        Flow: directly calls ``range``, ``model.mesh``, ``RuntimeError``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``visual_finger_geom`` 实现`visual``finger``geom`步骤。
        输入：``model``、``mesh_name``。
        输出：返回 ``int``。
        流程：直接调用 ``range``、``model.mesh``、``RuntimeError``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    for geom_id in range(model.ngeom):
        mesh_id = model.geom_dataid[geom_id]
        if mesh_id >= 0 and model.mesh(mesh_id).name == mesh_name and model.geom_group[geom_id] == 2:
            return geom_id
    raise RuntimeError(f"visual finger mesh not found: {mesh_name}")


def finger_tip(model, data, geom_id: int) -> np.ndarray:
    """Implement the module's finger tip operation.

    实现本模块的`finger``tip`功能。

    English contract / 英文契约:
        Purpose: ``finger_tip`` implements the finger tip step.
        Inputs: ``model``, ``data``, ``geom_id``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``data.geom_xmat[geom_id].reshape``, ``world[world[:, 2] < np.percentile(world[:, 2], 20)].mean``, ``np.percentile``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``finger_tip`` 实现`finger``tip`步骤。
        输入：``model``、``data``、``geom_id``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``data.geom_xmat[geom_id].reshape``、``world[world[:, 2] < np.percentile(world[:, 2], 20)].mean``、``np.percentile``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    mesh_id = model.geom_dataid[geom_id]
    verts = model.mesh_vert[model.mesh_vertadr[mesh_id]:model.mesh_vertadr[mesh_id] + model.mesh_vertnum[mesh_id]]
    world = verts @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]
    return world[world[:, 2] < np.percentile(world[:, 2], 20)].mean(axis=0)


def ik_fixed_tip(
    mujoco,
    model,
    data,
    fixed_geom_id: int,
    gripper_body_id: int,
    pos: np.ndarray,
    jaw_axis: np.ndarray,
    grip: float,
    seed: np.ndarray,
    iters: int = 900,
    lam: float = 0.06,
):
    """Implement the module's ik fixed tip operation.

    实现本模块的逆运动学`fixed``tip`功能。

    English contract / 英文契约:
        Purpose: ``ik_fixed_tip`` implements the ik fixed tip step.
        Inputs: ``mujoco``, ``model``, ``data``, ``fixed_geom_id``, ``gripper_body_id``, ``pos``, ``jaw_axis``, ``grip``, ``seed``, ``iters``, ``lam``.
        Output: Returns explicit-path values shaped as: tuple.
        Flow: directly calls ``np.asarray(seed, dtype=float).copy``, ``np.asarray``, ``range``, ``mujoco.mj_forward``, ``finger_tip``, ``data.xmat[gripper_body_id].reshape``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``ik_fixed_tip`` 实现逆运动学`fixed``tip`步骤。
        输入：``mujoco``、``model``、``data``、``fixed_geom_id``、``gripper_body_id``、``pos``、``jaw_axis``、``grip``、``seed``、``iters``、``lam``。
        输出：返回显式路径产生的值，形式为：元组。
        流程：直接调用 ``np.asarray(seed, dtype=float).copy``、``np.asarray``、``range``、``mujoco.mj_forward``、``finger_tip``、``data.xmat[gripper_body_id].reshape``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    q = np.asarray(seed, dtype=float).copy()
    q[5] = grip
    data.qpos[:6] = q
    for _ in range(iters):
        mujoco.mj_forward(model, data)
        tip = finger_tip(model, data, fixed_geom_id)
        ep = np.asarray(pos) - tip
        body_rot = data.xmat[gripper_body_id].reshape(3, 3)
        eo = np.cross(body_rot[:, 0], jaw_axis)
        jp = np.zeros((3, model.nv))
        jr = np.zeros((3, model.nv))
        mujoco.mj_jac(model, data, jp, None, tip, gripper_body_id)
        mujoco.mj_jacBody(model, data, None, jr, gripper_body_id)
        J = np.vstack([jp[:, :6], 0.70 * jr[:, :6]])
        e = np.concatenate([ep, 0.70 * eo])
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
        q[:6] = np.clip(q[:6] + dq, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
        q[5] = grip
        data.qpos[:6] = q
        if np.linalg.norm(ep) < 0.004 and np.linalg.norm(eo) < 0.04:
            break
    mujoco.mj_forward(model, data)
    tip = finger_tip(model, data, fixed_geom_id)
    pos_err = float(np.linalg.norm(np.asarray(pos) - tip))
    rot_err = float(np.linalg.norm(np.cross(data.xmat[gripper_body_id].reshape(3, 3)[:, 0], jaw_axis)))
    return q.copy(), pos_err, rot_err


def ik_site(
    mujoco,
    model,
    data,
    site_id: int,
    gripper_body_id: int,
    pos: np.ndarray,
    jaw_axis: np.ndarray,
    grip: float,
    seed: np.ndarray,
    iters: int = 900,
    lam: float = 0.06,
):
    """Implement the module's ik site operation.

    实现本模块的逆运动学`site`功能。

    English contract / 英文契约:
        Purpose: ``ik_site`` implements the ik site step.
        Inputs: ``mujoco``, ``model``, ``data``, ``site_id``, ``gripper_body_id``, ``pos``, ``jaw_axis``, ``grip``, ``seed``, ``iters``, ``lam``.
        Output: Returns explicit-path values shaped as: tuple.
        Flow: directly calls ``data.qpos.copy``, ``data.qvel.copy``, ``np.asarray(seed, dtype=float).copy``, ``np.asarray``, ``range``, ``mujoco.mj_forward``; contains 3 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``ik_site`` 实现逆运动学`site`步骤。
        输入：``mujoco``、``model``、``data``、``site_id``、``gripper_body_id``、``pos``、``jaw_axis``、``grip``、``seed``、``iters``、``lam``。
        输出：返回显式路径产生的值，形式为：元组。
        流程：直接调用 ``data.qpos.copy``、``data.qvel.copy``、``np.asarray(seed, dtype=float).copy``、``np.asarray``、``range``、``mujoco.mj_forward``；包含 3 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    qpos0 = data.qpos.copy()
    qvel0 = data.qvel.copy()
    q = np.asarray(seed, dtype=float).copy()
    q[5] = grip
    try:
        q[5] = grip
        data.qpos[:6] = q
        for _ in range(iters):
            mujoco.mj_forward(model, data)
            ep = np.asarray(pos) - data.site_xpos[site_id]
            body_rot = data.xmat[gripper_body_id].reshape(3, 3)
            eo = np.cross(body_rot[:, 0], jaw_axis)
            jp = np.zeros((3, model.nv))
            jr = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, data, jp, None, site_id)
            mujoco.mj_jacBody(model, data, None, jr, gripper_body_id)
            J = np.vstack([jp[:, :6], 0.70 * jr[:, :6]])
            e = np.concatenate([ep, 0.70 * eo])
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            q[:6] = np.clip(q[:6] + dq, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
            q[5] = grip
            data.qpos[:6] = q
            if np.linalg.norm(ep) < 0.004 and np.linalg.norm(eo) < 0.04:
                break
        mujoco.mj_forward(model, data)
        pos_err = float(np.linalg.norm(np.asarray(pos) - data.site_xpos[site_id]))
        rot_err = float(np.linalg.norm(np.cross(data.xmat[gripper_body_id].reshape(3, 3)[:, 0], jaw_axis)))
    finally:
        data.qpos[:] = qpos0
        data.qvel[:] = qvel0
        mujoco.mj_forward(model, data)
    return q.copy(), pos_err, rot_err


def ik_seed_candidates(model, data, preferred: np.ndarray) -> list[np.ndarray]:
    """Return deterministic IK starts using only robot state and joint limits.

    English contract / 英文契约:
        Purpose: ``ik_seed_candidates`` implements the ik seed candidates step.
        Inputs: ``model``, ``data``, ``preferred``.
        Output: Returns ``list[np.ndarray]``.
        Flow: directly calls ``np.asarray``, ``np.deg2rad``, ``float``, ``HOME.copy``, ``current.copy``, ``seeds.append``; contains 4 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``ik_seed_candidates`` 实现逆运动学`seed``candidates`步骤。
        输入：``model``、``data``、``preferred``。
        输出：返回 ``list[np.ndarray]``。
        流程：直接调用 ``np.asarray``、``np.deg2rad``、``float``、``HOME.copy``、``current.copy``、``seeds.append``；包含 4 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    lower = np.asarray(model.jnt_range[:6, 0], dtype=np.float64)
    upper = np.asarray(model.jnt_range[:6, 1], dtype=np.float64)
    current = np.asarray(data.qpos[:6], dtype=np.float64)
    preferred = np.asarray(preferred, dtype=np.float64)
    midpoint = (lower + upper) * 0.5
    delta = np.deg2rad(float(cfg.IK_MULTI_SEED_PERTURBATION_DEG))
    seeds = [preferred, current, HOME.copy(), midpoint]
    for joint_index in (1, 2):
        for sign in (-1.0, 1.0):
            perturbed = current.copy()
            perturbed[joint_index] += sign * delta
            seeds.append(np.clip(perturbed, lower, upper))
    unique: list[np.ndarray] = []
    for seed in seeds:
        candidate = np.clip(np.asarray(seed, dtype=np.float64), lower, upper)
        if any(np.linalg.norm(candidate[:5] - existing[:5]) < 1e-6 for existing in unique):
            continue
        unique.append(candidate)
    return unique


def ik_site_multiseed(
    mujoco,
    model,
    data,
    site_id: int,
    gripper_body_id: int,
    pos: np.ndarray,
    jaw_axis: np.ndarray,
    grip: float,
    seed: np.ndarray,
    max_pos_err: float,
    max_rot_err: float = 0.40,
):
    """Solve IK from several robot-only seeds and return the best solution.

    The preferred seed is evaluated first. Additional starts are used only when
    it misses the requested reality-oriented position/rotation limits.

    English contract / 英文契约:
        Purpose: ``ik_site_multiseed`` implements the ik site multiseed step.
        Inputs: ``mujoco``, ``model``, ``data``, ``site_id``, ``gripper_body_id``, ``pos``, ``jaw_axis``, ``grip``, ``seed``, ``max_pos_err``, ``max_rot_err``.
        Output: Returns explicit-path values shaped as: tuple.
        Flow: directly calls ``ik_seed_candidates``, ``enumerate``, ``ik_site``, ``float``, ``np.linalg.norm``, ``np.asarray``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``ik_site_multiseed`` 实现逆运动学`site``multiseed`步骤。
        输入：``mujoco``、``model``、``data``、``site_id``、``gripper_body_id``、``pos``、``jaw_axis``、``grip``、``seed``、``max_pos_err``、``max_rot_err``。
        输出：返回显式路径产生的值，形式为：元组。
        流程：直接调用 ``ik_seed_candidates``、``enumerate``、``ik_site``、``float``、``np.linalg.norm``、``np.asarray``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    solutions = []
    starts = ik_seed_candidates(model, data, seed)
    for index, start in enumerate(starts):
        q, pos_err, rot_err = ik_site(
            mujoco,
            model,
            data,
            site_id,
            gripper_body_id,
            pos,
            jaw_axis,
            grip,
            start,
        )
        joint_travel = float(np.linalg.norm(q[:5] - np.asarray(seed, dtype=np.float64)[:5]))
        solutions.append((pos_err, rot_err, joint_travel, q))
        if index == 0 and pos_err <= max_pos_err and rot_err <= max_rot_err:
            return q, pos_err, rot_err
    feasible = [item for item in solutions if item[0] <= max_pos_err and item[1] <= max_rot_err]
    pool = feasible or solutions
    pos_err, rot_err, _, q = min(pool, key=lambda item: (item[0] > max_pos_err, item[1] > max_rot_err, item[0] + 0.02 * item[1] + 0.001 * item[2]))
    return q, float(pos_err), float(rot_err)


def is_target_geom_name(name: str) -> bool:
    """Implement the module's is target geom name operation.

    实现本模块的`is`目标`geom``name`功能。

    English contract / 英文契约:
        Purpose: ``is_target_geom_name`` implements the is target geom name step.
        Inputs: ``name``.
        Output: Returns ``bool``.
        Flow: directly calls ``name.startswith``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``is_target_geom_name`` 实现`is`目标`geom``name`步骤。
        输入：``name``。
        输出：返回 ``bool``。
        流程：直接调用 ``name.startswith``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    return name == "target" or name.startswith("target_")


def target_geom_ids(model) -> list[int]:
    """Implement the module's target geom ids operation.

    实现本模块的目标`geom``ids`功能。

    English contract / 英文契约:
        Purpose: ``target_geom_ids`` implements the target geom ids step.
        Inputs: ``model``.
        Output: Returns ``list[int]``.
        Flow: directly calls ``range``, ``is_target_geom_name``, ``model.geom``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``target_geom_ids`` 实现目标`geom``ids`步骤。
        输入：``model``。
        输出：返回 ``list[int]``。
        流程：直接调用 ``range``、``is_target_geom_name``、``model.geom``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    return [geom_id for geom_id in range(model.ngeom) if is_target_geom_name(model.geom(geom_id).name)]


def target_center(model, data) -> np.ndarray:
    """Implement the module's target center operation.

    实现本模块的目标`center`功能。

    English contract / 英文契约:
        Purpose: ``target_center`` implements the target center step.
        Inputs: ``model``, ``data``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``data.xpos[model.body('target_body').id].copy``, ``model.body``, ``target_geom_ids``, ``data.geom_xpos[model.geom('target').id].copy``, ``model.geom``, ``np.mean``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``target_center`` 实现目标`center`步骤。
        输入：``model``、``data``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``data.xpos[model.body('target_body').id].copy``、``model.body``、``target_geom_ids``、``data.geom_xpos[model.geom('target').id].copy``、``model.geom``、``np.mean``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    try:
        return data.xpos[model.body("target_body").id].copy()
    except KeyError:
        ids = target_geom_ids(model)
        if not ids:
            return data.geom_xpos[model.geom("target").id].copy()
        return np.mean([data.geom_xpos[gid] for gid in ids], axis=0)


def _geom_support_along(model, data, mujoco, gid: int, axis: np.ndarray) -> float:
    """Implement the module's geom support along operation.

    实现本模块的`geom`支撑`along`功能。

    English contract / 英文契约:
        Purpose: ``_geom_support_along`` implements the geom support along step.
        Inputs: ``model``, ``data``, ``mujoco``, ``gid``, ``axis``.
        Output: Returns ``float``.
        Flow: directly calls ``data.geom_xmat[gid].reshape``, ``float``, ``np.linalg.norm``, ``abs``, ``np.sum``, ``np.abs``; contains 5 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_geom_support_along`` 实现`geom`支撑`along`步骤。
        输入：``model``、``data``、``mujoco``、``gid``、``axis``。
        输出：返回 ``float``。
        流程：直接调用 ``data.geom_xmat[gid].reshape``、``float``、``np.linalg.norm``、``abs``、``np.sum``、``np.abs``；包含 5 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    size = model.geom_size[gid]
    geom_type = model.geom_type[gid]
    rot = data.geom_xmat[gid].reshape(3, 3)
    local_axis = rot.T @ axis
    if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(size[0])
    if geom_type == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return float(np.linalg.norm(size[:3] * local_axis))
    if geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
        radial = float(np.linalg.norm(local_axis[:2]))
        return float(size[0] * radial + size[1] * abs(local_axis[2]))
    if geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return float(size[0] + size[1] * abs(local_axis[2]))
    if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
        return float(np.sum(np.abs(local_axis) * size))
    return 0.014


def target_half_along(model, data, mujoco, jaw_axis: np.ndarray) -> float:
    """Implement the module's target half along operation.

    实现本模块的目标`half``along`功能。

    English contract / 英文契约:
        Purpose: ``target_half_along`` implements the target half along step.
        Inputs: ``model``, ``data``, ``mujoco``, ``jaw_axis``.
        Output: Returns ``float``.
        Flow: directly calls ``np.asarray``, ``np.linalg.norm``, ``target_geom_ids``, ``float``, ``_geom_support_along``, ``spans.extend``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``target_half_along`` 实现目标`half``along`步骤。
        输入：``model``、``data``、``mujoco``、``jaw_axis``。
        输出：返回 ``float``。
        流程：直接调用 ``np.asarray``、``np.linalg.norm``、``target_geom_ids``、``float``、``_geom_support_along``、``spans.extend``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    axis = np.asarray(jaw_axis, dtype=float)
    axis = axis / (np.linalg.norm(axis) + 1e-9)
    spans = []
    for gid in target_geom_ids(model):
        center_proj = float(data.geom_xpos[gid] @ axis)
        support = _geom_support_along(model, data, mujoco, gid, axis)
        spans.extend([center_proj - support, center_proj + support])
    if len(spans) >= 2:
        return float((max(spans) - min(spans)) / 2.0)
    return 0.014


def target_extent_from_cloud(points: np.ndarray, jaw_axis: np.ndarray) -> dict[str, float | list[float]]:
    """Implement the module's target extent from cloud operation.

    实现本模块的目标`extent``from``cloud`功能。

    English contract / 英文契约:
        Purpose: ``target_extent_from_cloud`` implements the target extent from cloud step.
        Inputs: ``points``, ``jaw_axis``.
        Output: Returns ``dict[str, float | list[float]]``.
        Flow: directly calls ``len``, ``ValueError``, ``np.asarray``, ``np.linalg.norm``, ``np.percentile``, ``np.median``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``target_extent_from_cloud`` 实现目标`extent``from``cloud`步骤。
        输入：``points``、``jaw_axis``。
        输出：返回 ``dict[str, float | list[float]]``。
        流程：直接调用 ``len``、``ValueError``、``np.asarray``、``np.linalg.norm``、``np.percentile``、``np.median``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    if len(points) < 3:
        raise ValueError("target point cloud is too small")
    jaw = np.asarray(jaw_axis, dtype=float)
    jaw = jaw / (np.linalg.norm(jaw) + 1e-9)
    pts = np.asarray(points, dtype=float)
    proj = pts @ jaw
    lo, hi = np.percentile(proj, [5, 95])
    zlo, zhi = np.percentile(pts[:, 2], [5, 95])
    center = np.median(pts, axis=0)
    center = center + jaw * (((lo + hi) / 2.0) - float(center @ jaw))
    return {
        "center": center.tolist(),
        "half": float(max((hi - lo) / 2.0, 0.004)),
        "z_low": float(zlo),
        "z_high": float(zhi),
        "grasp_z": float(max(PLAT_TOP + 0.004, (zlo + zhi) / 2.0 + GRASP_Z_BIAS)),
    }


def candidate_grasp_center_from_cloud(
    points: np.ndarray,
    candidate_center: np.ndarray,
    jaw_axis: np.ndarray,
) -> np.ndarray:
    """Project a GraspNet center onto the observed target side-grasp volume.

    The jaw-axis coordinate is placed at the target mid-plane so both pads can
    oppose each other. The candidate's tangential and vertical coordinates are
    preserved within robust 5/95-percentile bounds. This keeps GraspNet's
    proposed grasp point meaningful while preventing a point outside the
    observed occupancy from becoming an execution target.

    English contract / 英文契约:
        Purpose: ``candidate_grasp_center_from_cloud`` implements the candidate grasp center from cloud step.
        Inputs: ``points``, ``candidate_center``, ``jaw_axis``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.asarray``, ``len``, ``ValueError``, ``np.linalg.norm``, ``np.array``, ``np.percentile``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``candidate_grasp_center_from_cloud`` 实现候选抓取`center``from``cloud`步骤。
        输入：``points``、``candidate_center``、``jaw_axis``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.asarray``、``len``、``ValueError``、``np.linalg.norm``、``np.array``、``np.percentile``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        raise ValueError("target point cloud is too small")
    jaw = np.asarray(jaw_axis, dtype=np.float64)
    jaw /= np.linalg.norm(jaw) + 1e-9
    tangent = np.array([-jaw[1], jaw[0], 0.0], dtype=np.float64)
    if np.linalg.norm(tangent) <= 1e-9:
        tangent = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    tangent /= np.linalg.norm(tangent) + 1e-9
    candidate = np.asarray(candidate_center, dtype=np.float64)[:3]
    jaw_lo, jaw_hi = np.percentile(pts @ jaw, [5.0, 95.0])
    tangent_lo, tangent_hi = np.percentile(pts @ tangent, [5.0, 95.0])
    z_lo, z_hi = np.percentile(pts[:, 2], [5.0, 95.0])
    center = np.median(pts, axis=0)
    center += jaw * (0.5 * (jaw_lo + jaw_hi) - float(center @ jaw))
    center += tangent * (
        float(np.clip(candidate @ tangent, tangent_lo, tangent_hi))
        - float(center @ tangent)
    )
    center[2] = float(np.clip(candidate[2], z_lo, z_hi))
    return center


def candidate_engage_point_from_cloud(
    points: np.ndarray,
    candidate_center: np.ndarray,
    jaw_axis: np.ndarray,
    target_half_along_jaw: float,
) -> np.ndarray:
    """Convert an observed GraspNet center into the fixed-pad engage point.

    Inputs:
        points: Visible target point cloud in world coordinates.
        candidate_center: GraspNet candidate center in world coordinates.
        jaw_axis: Horizontal closing direction of the gripper.
        target_half_along_jaw: Robust target half-extent on ``jaw_axis``.

    Output:
        World-space fixed-pad target. The jaw-axis component is offset outside
        the object while the candidate's side-face tangent and height are
        retained. A small configured Z bias keeps the pad above the platform.

    English contract / 英文契约:
        Purpose: ``candidate_engage_point_from_cloud`` implements the candidate engage point from cloud step.
        Inputs: ``points``, ``candidate_center``, ``jaw_axis``, ``target_half_along_jaw``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.asarray``, ``np.linalg.norm``, ``candidate_grasp_center_from_cloud``, ``float``, ``max``; contains 0 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``candidate_engage_point_from_cloud`` 实现候选`engage`点`from``cloud`步骤。
        输入：``points``、``candidate_center``、``jaw_axis``、``target_half_along_jaw``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.asarray``、``np.linalg.norm``、``candidate_grasp_center_from_cloud``、``float``、``max``；包含 0 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    jaw = np.asarray(jaw_axis, dtype=np.float64)
    jaw /= np.linalg.norm(jaw) + 1e-9
    observed_center = candidate_grasp_center_from_cloud(points, candidate_center, jaw)
    engage = observed_center - jaw * (
        float(target_half_along_jaw) + GRASP_GAP + PRECLOSE_CLEARANCE
    )
    engage[2] = float(max(PLAT_TOP + 0.004, observed_center[2] + GRASP_Z_BIAS))
    return engage


def candidate_center_metrics(
    pose: np.ndarray,
    target_points: np.ndarray | None,
    target_center: np.ndarray | None = None,
) -> dict[str, float]:
    """Implement the module's candidate center metrics operation.

    实现本模块的候选`center``metrics`功能。

    English contract / 英文契约:
        Purpose: ``candidate_center_metrics`` implements the candidate center metrics step.
        Inputs: ``pose``, ``target_points``, ``target_center``.
        Output: Returns ``dict[str, float]``.
        Flow: directly calls ``len``, ``np.asarray``, ``np.median``, ``np.maximum``, ``np.percentile``, ``np.array``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``candidate_center_metrics`` 实现候选`center``metrics`步骤。
        输入：``pose``、``target_points``、``target_center``。
        输出：返回 ``dict[str, float]``。
        流程：直接调用 ``len``、``np.asarray``、``np.median``、``np.maximum``、``np.percentile``、``np.array``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    if target_points is not None and len(target_points) >= 3:
        pts = np.asarray(target_points, dtype=float)
        center = np.median(pts, axis=0)
        extent = np.maximum(np.percentile(pts, 95, axis=0) - np.percentile(pts, 5, axis=0), 1e-6)
        zlo, zhi = np.percentile(pts[:, 2], [5, 95])
    elif target_center is not None:
        center = np.asarray(target_center, dtype=float)
        extent = np.array([0.03, 0.03, 0.03], dtype=float)
        zlo, zhi = center[2] - 0.015, center[2] + 0.015
    else:
        return {
            "center_distance": 0.0,
            "center_distance_norm": 0.0,
            "center_penalty": 0.0,
            "z_penalty": 0.0,
        }

    point = np.asarray(pose, dtype=float)[:3]
    xy_scale = max(float(np.linalg.norm(extent[:2]) / 2.0), 0.008)
    center_distance = float(np.linalg.norm(point[:2] - center[:2]))
    center_norm = center_distance / xy_scale
    center_penalty = max(0.0, center_norm - cfg.CANDIDATE_CENTER_DEADZONE) ** 2

    z_center = float((zlo + zhi) / 2.0)
    z_scale = max(float((zhi - zlo) / 2.0), 0.008)
    z_norm = abs(float(point[2]) - z_center) / z_scale
    z_penalty = max(0.0, z_norm - cfg.CANDIDATE_Z_DEADZONE) ** 2
    return {
        "center_distance": center_distance,
        "center_distance_norm": float(center_norm),
        "center_penalty": float(center_penalty),
        "z_penalty": float(z_penalty),
    }


def _box_point_metrics(
    points: np.ndarray,
    center: np.ndarray,
    rot: np.ndarray,
    half_size: np.ndarray,
    margin: float,
) -> tuple[int, float]:
    """Implement the module's box point metrics operation.

    实现本模块的`box`点`metrics`功能。

    English contract / 英文契约:
        Purpose: ``_box_point_metrics`` implements the box point metrics step.
        Inputs: ``points``, ``center``, ``rot``, ``half_size``, ``margin``.
        Output: Returns ``tuple[int, float]``.
        Flow: directly calls ``len``, ``float``, ``np.asarray``, ``np.maximum``, ``np.abs``, ``np.linalg.norm``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_box_point_metrics`` 实现`box`点`metrics`步骤。
        输入：``points``、``center``、``rot``、``half_size``、``margin``。
        输出：返回 ``tuple[int, float]``。
        流程：直接调用 ``len``、``float``、``np.asarray``、``np.maximum``、``np.abs``、``np.linalg.norm``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    if len(points) == 0:
        return 0, float("inf")
    local = (np.asarray(points, dtype=float) - center) @ rot
    outside = np.maximum(np.abs(local) - half_size, 0.0)
    distances = np.linalg.norm(outside, axis=1)
    expanded = np.all(np.abs(local) <= half_size + margin, axis=1)
    return int(np.count_nonzero(expanded)), float(np.min(distances))


def _cloud_column_like(points: np.ndarray | None) -> bool:
    """Implement the module's cloud column like operation.

    实现本模块的`cloud``column``like`功能。

    English contract / 英文契约:
        Purpose: ``_cloud_column_like`` implements the cloud column like step.
        Inputs: ``points``.
        Output: Returns ``bool``.
        Flow: directly calls ``len``, ``np.asarray``, ``np.maximum``, ``np.percentile``, ``float``, ``min``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_cloud_column_like`` 实现`cloud``column``like`步骤。
        输入：``points``。
        输出：返回 ``bool``。
        流程：直接调用 ``len``、``np.asarray``、``np.maximum``、``np.percentile``、``float``、``min``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    if points is None or len(points) < 3:
        return False
    pts = np.asarray(points, dtype=float)
    extent = np.maximum(np.percentile(pts, 95, axis=0) - np.percentile(pts, 5, axis=0), 1e-6)
    xy_min = float(min(extent[0], extent[1]))
    xy_max = float(max(extent[0], extent[1]))
    xy_mean = float((extent[0] + extent[1]) / 2.0)
    xy_ratio = xy_min / max(xy_max, 1e-6)
    z_ratio = float(extent[2] / max(xy_mean, 1e-6))
    return (
        xy_ratio >= cfg.PAD_PROXY_COLUMN_XY_RATIO_MIN
        and cfg.PAD_PROXY_COLUMN_Z_RATIO_MIN <= z_ratio <= cfg.PAD_PROXY_COLUMN_Z_RATIO_MAX
    )


def side_center_contact_metrics(
    target_points: np.ndarray,
    fixed_pad_center: np.ndarray,
    moving_pad_center: np.ndarray,
    jaw_axis: np.ndarray,
) -> dict[str, float]:
    """Score how close predicted pad contacts are to target side-face centers.

    English contract / 英文契约:
        Purpose: ``side_center_contact_metrics`` implements the side center contact metrics step.
        Inputs: ``target_points``, ``fixed_pad_center``, ``moving_pad_center``, ``jaw_axis``.
        Output: Returns ``dict[str, float]``.
        Flow: directly calls ``len``, ``np.asarray``, ``np.linalg.norm``, ``np.array``, ``np.median``, ``np.percentile``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``side_center_contact_metrics`` 实现`side``center`接触`metrics`步骤。
        输入：``target_points``、``fixed_pad_center``、``moving_pad_center``、``jaw_axis``。
        输出：返回 ``dict[str, float]``。
        流程：直接调用 ``len``、``np.asarray``、``np.linalg.norm``、``np.array``、``np.median``、``np.percentile``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    if not cfg.SIDE_CENTER_GRASP_RANKING or len(target_points) < 3:
        return {"offset_norm": 0.0, "penalty": 0.0}
    points = np.asarray(target_points, dtype=np.float64)
    jaw = np.asarray(jaw_axis, dtype=np.float64)
    jaw = jaw / (np.linalg.norm(jaw) + 1e-9)
    tangent = np.array([-jaw[1], jaw[0], 0.0], dtype=np.float64)
    center = np.median(points, axis=0)
    tangent_projection = points @ tangent
    z_low, z_high = np.percentile(points[:, 2], [5.0, 95.0])
    tangent_low, tangent_high = np.percentile(tangent_projection, [5.0, 95.0])
    desired_tangent = float((tangent_low + tangent_high) * 0.5)
    desired_z = float((z_low + z_high) * 0.5)
    tangent_scale = max(float((tangent_high - tangent_low) * 0.5), 0.008)
    z_scale = max(float((z_high - z_low) * 0.5), 0.008)
    offsets = []
    for pad_center in (fixed_pad_center, moving_pad_center):
        pad = np.asarray(pad_center, dtype=np.float64)
        tangent_offset = abs(float(pad @ tangent) - desired_tangent) / tangent_scale
        z_offset = abs(float(pad[2]) - desired_z) / z_scale
        offsets.append(float(np.hypot(tangent_offset, z_offset)))
    offset_norm = float(np.mean(offsets))
    excess = max(0.0, offset_norm - float(cfg.SIDE_CENTER_DEADZONE))
    return {
        "offset_norm": offset_norm,
        "penalty": float(cfg.SIDE_CENTER_WEIGHT) * excess * excess,
        "target_center_x": float(center[0]),
        "target_center_y": float(center[1]),
    }


def pad_proxy_metrics(
    mujoco,
    model,
    data,
    q_grasp: np.ndarray,
    target_points: np.ndarray | None,
    jaw_axis: np.ndarray,
) -> dict[str, float | int]:
    """Implement the module's pad proxy metrics operation.

    实现本模块的`pad``proxy``metrics`功能。

    English contract / 英文契约:
        Purpose: ``pad_proxy_metrics`` implements the pad proxy metrics step.
        Inputs: ``mujoco``, ``model``, ``data``, ``q_grasp``, ``target_points``, ``jaw_axis``.
        Output: Returns ``dict[str, float | int]``.
        Flow: directly calls ``len``, ``data.qpos.copy``, ``data.qvel.copy``, ``np.asarray(q_grasp, dtype=float).copy``, ``np.asarray``, ``float``; contains 5 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``pad_proxy_metrics`` 实现`pad``proxy``metrics`步骤。
        输入：``mujoco``、``model``、``data``、``q_grasp``、``target_points``、``jaw_axis``。
        输出：返回 ``dict[str, float | int]``。
        流程：直接调用 ``len``、``data.qpos.copy``、``data.qvel.copy``、``np.asarray(q_grasp, dtype=float).copy``、``np.asarray``、``float``；包含 5 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    if not cfg.PAD_PROXY_RANKING or target_points is None or len(target_points) < 3:
        return {
            "fixed_contacts": 0,
            "moving_contacts": 0,
            "fixed_min_dist": 1e6,
            "moving_min_dist": 1e6,
            "penalty": 0.0,
            "entry_penalty": 0.0,
            "column_like": False,
            "side_center_penalty": 0.0,
            "side_center_offset_norm": 0.0,
        }

    qpos0 = data.qpos.copy()
    qvel0 = data.qvel.copy()
    try:
        q = np.asarray(q_grasp, dtype=float).copy()
        q[5] = float(model.jnt_range[model.joint("gripper").id, 0])
        data.qpos[:6] = q
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        results = {}
        pad_centers = {}
        for key, geom_name in (("fixed", "fixed_pad_col"), ("moving", "moving_pad_col")):
            gid = model.geom(geom_name).id
            center = data.geom_xpos[gid].copy()
            rot = data.geom_xmat[gid].reshape(3, 3).copy()
            size = data.model.geom_size[gid].copy() if hasattr(data, "model") else model.geom_size[gid].copy()
            contacts, min_dist = _box_point_metrics(
                np.asarray(target_points, dtype=float),
                center,
                rot,
                size,
                cfg.PAD_PROXY_MARGIN,
            )
            near_contacts, _ = _box_point_metrics(
                np.asarray(target_points, dtype=float),
                center,
                rot,
                size,
                cfg.PAD_PROXY_NEAR_MARGIN,
            )
            results[f"{key}_contacts"] = contacts
            results[f"{key}_near_contacts"] = near_contacts
            results[f"{key}_min_dist"] = min_dist
            pad_centers[key] = center
    finally:
        data.qpos[:] = qpos0
        data.qvel[:] = qvel0
        mujoco.mj_forward(model, data)

    fixed_contacts = int(results["fixed_contacts"])
    moving_contacts = int(results["moving_contacts"])
    fixed_near = int(results["fixed_near_contacts"])
    moving_near = int(results["moving_near_contacts"])
    has_fixed = fixed_contacts > 0 or float(results["fixed_min_dist"]) <= cfg.PAD_PROXY_NEAR_MARGIN
    has_moving = moving_contacts > 0 or float(results["moving_min_dist"]) <= cfg.PAD_PROXY_NEAR_MARGIN

    column_like = _cloud_column_like(target_points)
    if not has_fixed and not has_moving:
        penalty = cfg.PAD_PROXY_NO_CONTACT_PENALTY
    elif not has_fixed or not has_moving:
        penalty = cfg.PAD_PROXY_SINGLE_PAD_PENALTY
    else:
        balance = abs(fixed_near - moving_near) / max(fixed_near + moving_near, 1)
        penalty = cfg.PAD_PROXY_BALANCE_WEIGHT * balance

    side_center = side_center_contact_metrics(
        np.asarray(target_points, dtype=float),
        pad_centers["fixed"],
        pad_centers["moving"],
        jaw_axis,
    )
    penalty += float(side_center["penalty"])

    jaw = np.asarray(jaw_axis, dtype=float)
    jaw = jaw / (np.linalg.norm(jaw) + 1e-9)
    entry_penalty = cfg.PAD_PROXY_COLUMN_POSITIVE_JAW_Y_PENALTY if column_like and jaw[1] > 0.0 else 0.0
    penalty += entry_penalty

    return {
        "fixed_contacts": fixed_contacts,
        "moving_contacts": moving_contacts,
        "fixed_min_dist": float(results["fixed_min_dist"]),
        "moving_min_dist": float(results["moving_min_dist"]),
        "penalty": float(penalty),
        "entry_penalty": float(entry_penalty),
        "column_like": bool(column_like),
        "side_center_penalty": float(side_center["penalty"]),
        "side_center_offset_norm": float(side_center["offset_norm"]),
    }


def _geom_support_on_axis(model, data, geom_id: int, axis: np.ndarray) -> float:
    """Return a box geom's projected half-extent / 返回盒体投影半尺寸。

    English contract / 英文契约:
        Purpose: ``_geom_support_on_axis`` implements the geom support on axis step.
        Inputs: ``model``, ``data``, ``geom_id``, ``axis``.
        Output: Returns ``float``.
        Flow: directly calls ``data.geom_xmat[geom_id].reshape``, ``np.asarray``, ``float``, ``np.sum``, ``np.abs``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_geom_support_on_axis`` 实现`geom`支撑`on``axis`步骤。
        输入：``model``、``data``、``geom_id``、``axis``。
        输出：返回 ``float``。
        流程：直接调用 ``data.geom_xmat[geom_id].reshape``、``np.asarray``、``float``、``np.sum``、``np.abs``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    local_axis = rotation.T @ np.asarray(axis, dtype=np.float64)
    return float(np.sum(np.abs(local_axis) * model.geom_size[geom_id, :3]))


def target_preclose_path_metrics(
    mujoco,
    model,
    data,
    q_start: np.ndarray,
    q_pre: np.ndarray,
    q_grasp: np.ndarray,
    target_points: np.ndarray | None,
) -> dict[str, object]:
    """Check the open-gripper approach against the observed target cloud.

    Inputs / 输入:
        q_start, q_pre, q_grasp: current, pregrasp, and descend joint states.
        target_points: fused target cloud in world coordinates.
        当前、预抓取、下降关节姿态，以及世界坐标系中的融合目标点云。

    Outputs / 输出:
        ``safe`` plus the first blocking gripper geometry and path sample.
        返回安全标志、首个阻挡夹爪几何和路径采样位置。

    The check reads robot forward kinematics and observed points only. It does
    not read target body pose or contact truth.
    本检查只读取机器人正运动学和观测点，不读取目标真值位姿或接触真值。

    English contract / 英文契约:
        Purpose: ``target_preclose_path_metrics`` implements the target preclose path metrics step.
        Inputs: ``mujoco``, ``model``, ``data``, ``q_start``, ``q_pre``, ``q_grasp``, ``target_points``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``len``, ``np.asarray``, ``max``, ``int``, ``mujoco.MjData``, ``enumerate``; contains 7 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``target_preclose_path_metrics`` 实现目标`preclose`路径`metrics`步骤。
        输入：``mujoco``、``model``、``data``、``q_start``、``q_pre``、``q_grasp``、``target_points``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``len``、``np.asarray``、``max``、``int``、``mujoco.MjData``、``enumerate``；包含 7 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    if (
        not cfg.ONE_SHOT_GRASP_PREFLIGHT
        or target_points is None
        or len(target_points) < 3
    ):
        return {"safe": True, "blocking_geom": "", "sample": -1, "sample_count": 0}
    points = np.asarray(target_points, dtype=np.float64)
    samples = max(2, int(cfg.GRASP_PREFLIGHT_PATH_SAMPLES))
    segments = (
        (np.asarray(q_start, dtype=np.float64), np.asarray(q_pre, dtype=np.float64)),
        (np.asarray(q_pre, dtype=np.float64), np.asarray(q_grasp, dtype=np.float64)),
    )
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    probe.qvel[:] = 0.0
    checked = 0
    for segment_index, (start, goal) in enumerate(segments):
        for local_index, fraction in enumerate(np.linspace(0.0, 1.0, samples)):
            if segment_index and local_index == 0:
                continue
            q = start + (goal - start) * float(fraction)
            q[5] = GRIP_OPEN
            probe.qpos[:6] = q
            mujoco.mj_forward(model, probe)
            for geom_name in cfg.GRASP_PREFLIGHT_GEOMS:
                try:
                    geom_id = model.geom(geom_name).id
                except KeyError:
                    continue
                contacts, _ = _box_point_metrics(
                    points,
                    probe.geom_xpos[geom_id],
                    probe.geom_xmat[geom_id].reshape(3, 3),
                    model.geom_size[geom_id, :3],
                    float(cfg.GRASP_PREFLIGHT_PATH_MARGIN),
                )
                if contacts:
                    return {
                        "safe": False,
                        "blocking_geom": geom_name,
                        "sample": checked,
                        "sample_count": samples * 2 - 1,
                        "segment": "pregrasp" if segment_index == 0 else "descend",
                        "joint_fraction": float(fraction),
                    }
            checked += 1
    return {"safe": True, "blocking_geom": "", "sample": -1, "sample_count": checked}


def grasp_closure_preflight_metrics(
    mujoco,
    model,
    data,
    q_grasp: np.ndarray,
    target_points: np.ndarray | None,
    jaw_axis: np.ndarray,
) -> dict[str, object]:
    """Predict bilateral support while the moving jaw closes.

    The observed target may translate only along the jaw axis while the moving
    pad seats it against the fixed pad. At the aperture closest to the robust
    target width, this function checks both pad patches, side-face centring,
    and finger-root clearance.

    中文：允许目标仅沿夹爪轴被活动夹垫轻推到固定夹垫；在夹口最接近
    目标稳健宽度时，检查双侧夹垫接触、侧面居中和指根净空。

    Inputs / 输入:
        q_grasp: open-gripper arm pose after descend.
        target_points: fused observed target cloud.
        jaw_axis: selected horizontal closing axis.

    Outputs / 输出:
        Pad proxy fields plus closure feasibility, aperture, gripper joint, and
        predicted target seating shift. No object truth is used.
        返回夹垫代理指标、闭合可行性、夹口、夹爪关节及预计目标就位位移；
        不使用物体真值。

    English contract / 英文契约:
        Purpose: ``grasp_closure_preflight_metrics`` implements the grasp closure preflight metrics step.
        Inputs: ``mujoco``, ``model``, ``data``, ``q_grasp``, ``target_points``, ``jaw_axis``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``len``, ``pad_proxy_metrics``, ``float``, ``np.asarray``, ``np.linalg.norm``, ``np.percentile``; contains 12 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``grasp_closure_preflight_metrics`` 实现抓取`closure``preflight``metrics`步骤。
        输入：``mujoco``、``model``、``data``、``q_grasp``、``target_points``、``jaw_axis``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``len``、``pad_proxy_metrics``、``float``、``np.asarray``、``np.linalg.norm``、``np.percentile``；包含 12 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    if (
        not cfg.ONE_SHOT_GRASP_PREFLIGHT
        or target_points is None
        or len(target_points) < 3
    ):
        legacy = pad_proxy_metrics(mujoco, model, data, q_grasp, target_points, jaw_axis)
        return {
            **legacy,
            "closure_feasible": True,
            "closure_reason": "disabled_or_no_cloud",
            "closure_q": float(np.asarray(q_grasp)[5]),
            "closure_aperture": 0.0,
            "closure_width_error": 0.0,
            "predicted_target_shift": 0.0,
        }

    points = np.asarray(target_points, dtype=np.float64)
    jaw = np.asarray(jaw_axis, dtype=np.float64)
    jaw /= np.linalg.norm(jaw) + 1e-9
    target_projection = points @ jaw
    target_low, target_high = np.percentile(target_projection, [5.0, 95.0])
    target_width = float(max(target_high - target_low, 0.001))
    fixed_id = model.geom("fixed_pad_col").id
    moving_id = model.geom("moving_pad_col").id
    root_ids = (model.geom("fixed_root_col").id, model.geom("moving_root_col").id)
    gripper_joint = model.joint("gripper").id
    close_limit = float(model.jnt_range[gripper_joint, 0])
    samples = max(3, int(cfg.GRASP_PREFLIGHT_CLOSURE_SAMPLES))
    q_values = np.linspace(float(GRIP_OPEN), close_limit, samples)
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    probe.qvel[:] = 0.0
    candidates: list[tuple[float, float, float, np.ndarray]] = []
    open_aperture = None
    closed_aperture = None
    for grip_q in q_values:
        q = np.asarray(q_grasp, dtype=np.float64).copy()
        q[5] = float(grip_q)
        probe.qpos[:6] = q
        mujoco.mj_forward(model, probe)
        fixed_projection = float(probe.geom_xpos[fixed_id] @ jaw)
        moving_projection = float(probe.geom_xpos[moving_id] @ jaw)
        fixed_support = _geom_support_on_axis(model, probe, fixed_id, jaw)
        moving_support = _geom_support_on_axis(model, probe, moving_id, jaw)
        aperture = (moving_projection - moving_support) - (fixed_projection + fixed_support)
        if open_aperture is None:
            open_aperture = float(aperture)
        closed_aperture = float(aperture)
        candidates.append((abs(float(aperture) - target_width), float(grip_q), float(aperture), q))

    tolerance = float(cfg.GRASP_PREFLIGHT_WIDTH_TOLERANCE)
    if (
        open_aperture is None
        or closed_aperture is None
        or open_aperture < target_width - tolerance
        or closed_aperture > target_width + tolerance
    ):
        return {
            "fixed_contacts": 0,
            "moving_contacts": 0,
            "fixed_min_dist": 1e6,
            "moving_min_dist": 1e6,
            "penalty": float(cfg.PAD_PROXY_NO_CONTACT_PENALTY),
            "entry_penalty": 0.0,
            "column_like": _cloud_column_like(points),
            "side_center_penalty": 0.0,
            "side_center_offset_norm": 1e6,
            "closure_feasible": False,
            "closure_reason": "target_width_outside_gripper_range",
            "closure_q": close_limit,
            "closure_aperture": float(closed_aperture or 0.0),
            "closure_width_error": abs(float(closed_aperture or 0.0) - target_width),
            "predicted_target_shift": 0.0,
        }

    width_error, closure_q, aperture, q_contact = min(candidates, key=lambda item: item[0])
    probe.qpos[:6] = q_contact
    mujoco.mj_forward(model, probe)
    fixed_support = _geom_support_on_axis(model, probe, fixed_id, jaw)
    fixed_inner = float(probe.geom_xpos[fixed_id] @ jaw) + fixed_support
    target_shift = float(fixed_inner - target_low)
    shifted_points = points + jaw * target_shift

    results: dict[str, object] = {}
    pad_centers = {}
    for key, geom_id in (("fixed", fixed_id), ("moving", moving_id)):
        contacts, min_dist = _box_point_metrics(
            shifted_points,
            probe.geom_xpos[geom_id],
            probe.geom_xmat[geom_id].reshape(3, 3),
            model.geom_size[geom_id, :3],
            float(cfg.PAD_PROXY_NEAR_MARGIN),
        )
        results[f"{key}_contacts"] = int(contacts)
        results[f"{key}_min_dist"] = float(min_dist)
        pad_centers[key] = probe.geom_xpos[geom_id].copy()

    root_blocker = ""
    for root_id in root_ids:
        root_contacts, _ = _box_point_metrics(
            shifted_points,
            probe.geom_xpos[root_id],
            probe.geom_xmat[root_id].reshape(3, 3),
            model.geom_size[root_id, :3],
            float(cfg.GRASP_PREFLIGHT_ROOT_MARGIN),
        )
        if root_contacts:
            root_blocker = model.geom(root_id).name
            break

    fixed_contacts = int(results["fixed_contacts"])
    moving_contacts = int(results["moving_contacts"])
    min_pad_points = max(1, int(cfg.GRASP_PREFLIGHT_MIN_PAD_POINTS))
    bilateral = fixed_contacts >= min_pad_points and moving_contacts >= min_pad_points
    shift_ok = abs(target_shift) <= float(cfg.GRASP_PREFLIGHT_MAX_TARGET_SHIFT)
    width_ok = float(width_error) <= tolerance
    closure_feasible = bool(bilateral and shift_ok and width_ok and not root_blocker)
    if root_blocker:
        closure_reason = f"target_hits_{root_blocker}"
    elif not shift_ok:
        closure_reason = "target_seating_shift_too_large"
    elif not width_ok:
        closure_reason = "closure_width_mismatch"
    elif not bilateral:
        closure_reason = "no_bilateral_pad_support"
    else:
        closure_reason = "bilateral_support"

    balance = abs(fixed_contacts - moving_contacts) / max(fixed_contacts + moving_contacts, 1)
    penalty = float(cfg.PAD_PROXY_BALANCE_WEIGHT) * balance
    if not bilateral:
        penalty += float(cfg.PAD_PROXY_SINGLE_PAD_PENALTY)
    penalty += float(cfg.GRASP_PREFLIGHT_SHIFT_WEIGHT) * abs(target_shift)
    side_center = side_center_contact_metrics(
        shifted_points,
        pad_centers["fixed"],
        pad_centers["moving"],
        jaw,
    )
    penalty += float(side_center["penalty"])
    column_like = _cloud_column_like(points)
    entry_penalty = (
        float(cfg.PAD_PROXY_COLUMN_POSITIVE_JAW_Y_PENALTY)
        if column_like and jaw[1] > 0.0
        else 0.0
    )
    penalty += entry_penalty
    return {
        "fixed_contacts": fixed_contacts,
        "moving_contacts": moving_contacts,
        "fixed_min_dist": float(results["fixed_min_dist"]),
        "moving_min_dist": float(results["moving_min_dist"]),
        "penalty": float(penalty),
        "entry_penalty": entry_penalty,
        "column_like": bool(column_like),
        "side_center_penalty": float(side_center["penalty"]),
        "side_center_offset_norm": float(side_center["offset_norm"]),
        "closure_feasible": closure_feasible,
        "closure_reason": closure_reason,
        "closure_q": float(closure_q),
        "closure_aperture": float(aperture),
        "closure_width_error": float(width_error),
        "predicted_target_shift": target_shift,
    }


def grasp_preflight_metrics(
    mujoco,
    model,
    data,
    q_start: np.ndarray,
    q_pre: np.ndarray,
    q_grasp: np.ndarray,
    target_points: np.ndarray | None,
    jaw_axis: np.ndarray,
) -> dict[str, object]:
    """Run open-path and closure checks / 执行张开路径与闭合可夹持性预检。

    English contract / 英文契约:
        Purpose: ``grasp_preflight_metrics`` implements the grasp preflight metrics step.
        Inputs: ``mujoco``, ``model``, ``data``, ``q_start``, ``q_pre``, ``q_grasp``, ``target_points``, ``jaw_axis``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``target_preclose_path_metrics``, ``grasp_closure_preflight_metrics``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``grasp_preflight_metrics`` 实现抓取`preflight``metrics`步骤。
        输入：``mujoco``、``model``、``data``、``q_start``、``q_pre``、``q_grasp``、``target_points``、``jaw_axis``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``target_preclose_path_metrics``、``grasp_closure_preflight_metrics``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    return {
        "path": target_preclose_path_metrics(
            mujoco, model, data, q_start, q_pre, q_grasp, target_points
        ),
        "closure": grasp_closure_preflight_metrics(
            mujoco, model, data, q_grasp, target_points, jaw_axis
        ),
    }


def score_candidate_for_stability(
    mujoco,
    model,
    data,
    pose: np.ndarray,
    target_points: np.ndarray | None,
    perception_mode: str,
    index: int,
) -> CandidateRank | None:
    """Implement the module's score candidate for stability operation.

    实现本模块的评分候选`for``stability`功能。

    English contract / 英文契约:
        Purpose: ``score_candidate_for_stability`` implements the score candidate for stability step.
        Inputs: ``mujoco``, ``model``, ``data``, ``pose``, ``target_points``, ``perception_mode``, ``index``.
        Output: Returns ``CandidateRank | None``.
        Flow: directly calls ``model.site``, ``model.body``, ``target_center``, ``candidate_center_metrics``, ``np.asarray(data.qpos[:6], dtype=np.float64).copy``, ``np.asarray``; contains 5 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``score_candidate_for_stability`` 实现评分候选`for``stability`步骤。
        输入：``mujoco``、``model``、``data``、``pose``、``target_points``、``perception_mode``、``index``。
        输出：返回 ``CandidateRank | None``。
        流程：直接调用 ``model.site``、``model.body``、``target_center``、``candidate_center_metrics``、``np.asarray(data.qpos[:6], dtype=np.float64).copy``、``np.asarray``；包含 5 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    fixed_site_id = model.site("fixed_pad").id
    gripper_body_id = model.body("gripper").id
    target_center_pos = target_center(model, data) if perception_mode == "privileged" else None
    best: CandidateRank | None = None
    metrics = candidate_center_metrics(pose, target_points, target_center_pos)
    q_start = np.asarray(data.qpos[:6], dtype=np.float64).copy()

    for jaw in candidate_jaw_axes(np.asarray(pose, dtype=float)):
        if perception_mode == "rgbd":
            if target_points is None or len(target_points) < 3:
                continue
            extent = target_extent_from_cloud(target_points, jaw)
            half = float(extent["half"])
            engage = candidate_engage_point_from_cloud(target_points, pose[:3], jaw, half)
        else:
            half = target_half_along(model, data, mujoco, jaw)
            engage = target_center_pos - jaw * (half + GRASP_GAP + PRECLOSE_CLEARANCE)
            engage[2] = max(PLAT_TOP + 0.004, target_center_pos[2] + GRASP_Z_BIAS)

        approach = engage + np.array([0.0, 0.0, APPROACH_DZ])
        if index < int(cfg.IK_MULTI_SEED_REFINE_CANDIDATES):
            q_pre, pre_err, pre_rot = ik_site_multiseed(
                mujoco, model, data, fixed_site_id, gripper_body_id, approach, jaw, GRIP_OPEN,
                data.qpos[:6], cfg.GEOMETRIC_PREGRASP_MAX_ERR,
            )
            q_grasp, grasp_err, grasp_rot = ik_site_multiseed(
                mujoco, model, data, fixed_site_id, gripper_body_id, engage, jaw, GRIP_OPEN,
                q_pre, cfg.GEOMETRIC_GRASP_MAX_ERR,
            )
        else:
            q_pre, pre_err, pre_rot = ik_site(
                mujoco, model, data, fixed_site_id, gripper_body_id, approach, jaw, GRIP_OPEN,
                data.qpos[:6],
            )
            q_grasp, grasp_err, grasp_rot = ik_site(
                mujoco, model, data, fixed_site_id, gripper_body_id, engage, jaw, GRIP_OPEN,
                q_pre,
            )
        preflight = grasp_preflight_metrics(
            mujoco, model, data, q_start, q_pre, q_grasp, target_points, jaw
        )
        path_metrics = preflight["path"]
        closure_metrics = preflight["closure"]
        feasible = (
            pre_err <= cfg.GEOMETRIC_PREGRASP_MAX_ERR
            and pre_rot <= 0.40
            and grasp_err <= cfg.GEOMETRIC_GRASP_MAX_ERR
            and grasp_rot <= 0.40
            and bool(path_metrics["safe"])
            and bool(closure_metrics["closure_feasible"])
        )
        base_score = pre_err + grasp_err + 0.02 * (pre_rot + grasp_rot)
        pad_proxy = closure_metrics
        score = (
            base_score
            + cfg.CANDIDATE_CENTER_WEIGHT * metrics["center_penalty"]
            + cfg.CANDIDATE_Z_CENTER_WEIGHT * metrics["z_penalty"]
            + float(pad_proxy["penalty"])
            + cfg.CANDIDATE_ORDER_WEIGHT * index
        )
        rank = CandidateRank(
            index=index,
            pose=np.asarray(pose, dtype=float),
            jaw=jaw,
            engage=engage,
            score=float(score),
            base_score=float(base_score),
            center_penalty=float(metrics["center_penalty"]),
            z_penalty=float(metrics["z_penalty"]),
            pad_proxy_contacts_fixed=int(pad_proxy["fixed_contacts"]),
            pad_proxy_contacts_moving=int(pad_proxy["moving_contacts"]),
            pad_proxy_min_dist_fixed=float(pad_proxy["fixed_min_dist"]),
            pad_proxy_min_dist_moving=float(pad_proxy["moving_min_dist"]),
            pad_proxy_penalty=float(pad_proxy["penalty"]),
            pad_proxy_entry_penalty=float(pad_proxy["entry_penalty"]),
            pad_proxy_column_like=bool(pad_proxy["column_like"]),
            side_center_penalty=float(pad_proxy["side_center_penalty"]),
            side_center_offset_norm=float(pad_proxy["side_center_offset_norm"]),
            center_distance=float(metrics["center_distance"]),
            center_distance_norm=float(metrics["center_distance_norm"]),
            feasible=feasible,
            pre_err=float(pre_err),
            pre_rot=float(pre_rot),
            grasp_err=float(grasp_err),
            grasp_rot=float(grasp_rot),
            preclose_path_safe=bool(path_metrics["safe"]),
            preclose_blocking_geom=str(path_metrics.get("blocking_geom", "")),
            closure_feasible=bool(closure_metrics["closure_feasible"]),
            closure_q=float(closure_metrics["closure_q"]),
            closure_aperture=float(closure_metrics["closure_aperture"]),
            closure_width_error=float(closure_metrics["closure_width_error"]),
            predicted_target_shift=float(closure_metrics["predicted_target_shift"]),
        )
        if best is None or (rank.feasible, -rank.score) > (best.feasible, -best.score):
            best = rank
    return best


def rank_grasp_candidates(
    mujoco,
    model,
    data,
    poses,
    target_points: np.ndarray | None,
    perception_mode: str,
    max_candidates: int,
) -> list[CandidateRank]:
    """Implement the module's rank grasp candidates operation.

    实现本模块的排序抓取`candidates`功能。

    English contract / 英文契约:
        Purpose: ``rank_grasp_candidates`` implements the rank grasp candidates step.
        Inputs: ``mujoco``, ``model``, ``data``, ``poses``, ``target_points``, ``perception_mode``, ``max_candidates``.
        Output: Returns ``list[CandidateRank]``.
        Flow: directly calls ``len``, ``min``, ``enumerate``, ``score_candidate_for_stability``, ``np.asarray``, ``ranks.append``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``rank_grasp_candidates`` 实现排序抓取`candidates`步骤。
        输入：``mujoco``、``model``、``data``、``poses``、``target_points``、``perception_mode``、``max_candidates``。
        输出：返回 ``list[CandidateRank]``。
        流程：直接调用 ``len``、``min``、``enumerate``、``score_candidate_for_stability``、``np.asarray``、``ranks.append``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    limit = len(poses) if max_candidates <= 0 else min(max_candidates, len(poses))
    ranks = []
    for index, pose in enumerate(poses[:limit]):
        rank = score_candidate_for_stability(mujoco, model, data, np.asarray(pose), target_points, perception_mode, index)
        if rank is not None:
            ranks.append(rank)
    return sorted(ranks, key=lambda item: (not item.feasible, item.score))


def _cloud_stats(points: np.ndarray) -> dict[str, object]:
    """Implement the module's cloud stats operation.

    实现本模块的`cloud``stats`功能。

    English contract / 英文契约:
        Purpose: ``_cloud_stats`` implements the cloud stats step.
        Inputs: ``points``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``len``, ``np.asarray``, ``np.median(pts, axis=0).tolist``, ``np.median``, ``float``, ``np.percentile``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_cloud_stats`` 实现`cloud``stats`步骤。
        输入：``points``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``len``、``np.asarray``、``np.median(pts, axis=0).tolist``、``np.median``、``float``、``np.percentile``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    if len(points) == 0:
        return {"center": None, "top": None, "bottom": None, "extent": None}
    pts = np.asarray(points, dtype=float)
    return {
        "center": np.median(pts, axis=0).tolist(),
        "top": float(np.percentile(pts[:, 2], 95)),
        "bottom": float(np.percentile(pts[:, 2], 5)),
        "extent": (np.percentile(pts, 95, axis=0) - np.percentile(pts, 5, axis=0)).tolist(),
    }


def _object_pose_from_center(center: np.ndarray) -> np.ndarray:
    """Implement the module's object pose from center operation.

    实现本模块的`object``pose``from``center`功能。

    English contract / 英文契约:
        Purpose: ``_object_pose_from_center`` implements the object pose from center step.
        Inputs: ``center``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.eye``, ``np.asarray``; contains 0 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_object_pose_from_center`` 实现`object``pose``from``center`步骤。
        输入：``center``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.eye``、``np.asarray``；包含 0 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 3] = np.asarray(center, dtype=np.float64)
    return pose


def _preview_path(base: Path, shape_name: str, trial: int) -> Path:
    """Implement the module's preview path operation.

    实现本模块的`preview`路径功能。

    English contract / 英文契约:
        Purpose: ``_preview_path`` implements the preview path step.
        Inputs: ``base``, ``shape_name``, ``trial``.
        Output: Returns ``Path``.
        Flow: directly calls ``base.with_name``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_preview_path`` 实现`preview`路径步骤。
        输入：``base``、``shape_name``、``trial``。
        输出：返回 ``Path``。
        流程：直接调用 ``base.with_name``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    if base.suffix:
        return base.with_name(f"{base.stem}-{shape_name}-trial{trial + 1:02d}{base.suffix}")
    return base / f"{shape_name}-trial{trial + 1:02d}.png"


def _pin_freejoint(data, qadr: int, pos: np.ndarray) -> None:
    """Implement the module's pin freejoint operation.

    实现本模块的`pin``freejoint`功能。

    English contract / 英文契约:
        Purpose: ``_pin_freejoint`` implements the pin freejoint step.
        Inputs: ``data``, ``qadr``, ``pos``.
        Output: Returns ``None``.
        Flow: directly calls no direct calls; contains 0 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_pin_freejoint`` 实现`pin``freejoint`步骤。
        输入：``data``、``qadr``、``pos``。
        输出：返回 ``None``。
        流程：直接调用 无直接调用；包含 0 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    data.qpos[qadr:qadr + 3] = pos
    data.qpos[qadr + 3:qadr + 7] = [1.0, 0.0, 0.0, 0.0]


def _mat_to_mj_quat(mat: np.ndarray) -> np.ndarray:
    """Implement the module's mat to mj quat operation.

    实现本模块的`mat``to``mj``quat`功能。

    English contract / 英文契约:
        Purpose: ``_mat_to_mj_quat`` implements the mat to mj quat step.
        Inputs: ``mat``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``R.from_matrix(mat).as_quat``, ``R.from_matrix``, ``np.array``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_mat_to_mj_quat`` 实现`mat``to``mj``quat`步骤。
        输入：``mat``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``R.from_matrix(mat).as_quat``、``R.from_matrix``、``np.array``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    quat_xyzw = R.from_matrix(mat).as_quat()
    return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])


def target_finger_contact_count(model, data) -> int:
    """Implement the module's target finger contact count operation.

    实现本模块的目标`finger`接触`count`功能。

    English contract / 英文契约:
        Purpose: ``target_finger_contact_count`` implements the target finger contact count step.
        Inputs: ``model``, ``data``.
        Output: Returns ``int``.
        Flow: directly calls ``set``, ``target_geom_ids``, ``range``, ``model.body``; contains 4 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``target_finger_contact_count`` 实现目标`finger`接触`count`步骤。
        输入：``model``、``data``。
        输出：返回 ``int``。
        流程：直接调用 ``set``、``target_geom_ids``、``range``、``model.body``；包含 4 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    target_ids = set(target_geom_ids(model))
    count = 0
    for idx in range(data.ncon):
        contact = data.contact[idx]
        if contact.geom1 in target_ids:
            other = contact.geom2
        elif contact.geom2 in target_ids:
            other = contact.geom1
        else:
            continue
        body_name = model.body(model.geom_bodyid[other]).name
        if body_name in {"gripper", "moving_jaw_so101_v1"}:
            count += 1
    return count


def robot_body_ids(model) -> set[int]:
    """Implement the module's robot body ids operation.

    实现本模块的`robot``body``ids`功能。

    English contract / 英文契约:
        Purpose: ``robot_body_ids`` implements the robot body ids step.
        Inputs: ``model``.
        Output: Returns ``set[int]``.
        Flow: directly calls ``int``, ``model.body``, ``set``, ``range``, ``ids.add``; contains 3 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``robot_body_ids`` 实现`robot``body``ids`步骤。
        输入：``model``。
        输出：返回 ``set[int]``。
        流程：直接调用 ``int``、``model.body``、``set``、``range``、``ids.add``；包含 3 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    base_id = int(model.body("base").id)
    ids = set()
    for body_id in range(model.nbody):
        current = int(body_id)
        while current > 0:
            if current == base_id:
                ids.add(int(body_id))
                break
            current = int(model.body_parentid[current])
    return ids


def _contact_label(model, geom_id: int) -> str:
    """Implement the module's contact label operation.

    实现本模块的接触`label`功能。

    English contract / 英文契约:
        Purpose: ``_contact_label`` implements the contact label step.
        Inputs: ``model``, ``geom_id``.
        Output: Returns ``str``.
        Flow: directly calls ``model.geom``, ``int``, ``model.body``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_contact_label`` 实现接触`label`步骤。
        输入：``model``、``geom_id``。
        输出：返回 ``str``。
        流程：直接调用 ``model.geom``、``int``、``model.body``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    geom = model.geom(int(geom_id))
    body = model.body(int(model.geom_bodyid[int(geom_id)]))
    return f"{geom.name or f'geom{geom_id}'}:{body.name}"


def robot_contacts_with_geoms(model, data, geom_ids: set[int] | list[int], max_distance: float | None = None) -> list[str]:
    """Implement the module's robot contacts with geoms operation.

    实现本模块的`robot``contacts``with``geoms`功能。

    English contract / 英文契约:
        Purpose: ``robot_contacts_with_geoms`` implements the robot contacts with geoms step.
        Inputs: ``model``, ``data``, ``geom_ids``, ``max_distance``.
        Output: Returns ``list[str]``.
        Flow: directly calls ``int``, ``robot_body_ids``, ``float``, ``range``, ``details.append``, ``_contact_label``; contains 5 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``robot_contacts_with_geoms`` 实现`robot``contacts``with``geoms`步骤。
        输入：``model``、``data``、``geom_ids``、``max_distance``。
        输出：返回 ``list[str]``。
        流程：直接调用 ``int``、``robot_body_ids``、``float``、``range``、``details.append``、``_contact_label``；包含 5 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    watched_ids = {int(geom_id) for geom_id in geom_ids}
    robot_bodies = robot_body_ids(model)
    threshold = cfg.PRECLOSE_COLLISION_DISTANCE if max_distance is None else float(max_distance)
    details = []
    for idx in range(data.ncon):
        contact = data.contact[idx]
        if float(contact.dist) > threshold:
            continue
        g1 = int(contact.geom1)
        g2 = int(contact.geom2)
        if g1 in watched_ids:
            watched_geom, other_geom = g1, g2
        elif g2 in watched_ids:
            watched_geom, other_geom = g2, g1
        else:
            continue
        if int(model.geom_bodyid[other_geom]) not in robot_bodies:
            continue
        details.append(f"{_contact_label(model, watched_geom)}<->{_contact_label(model, other_geom)} dist={float(contact.dist):.6f}")
    return sorted(set(details))


def preclose_target_robot_contacts(model, data, max_distance: float | None = None) -> list[str]:
    """Implement the module's preclose target robot contacts operation.

    实现本模块的`preclose`目标`robot``contacts`功能。

    English contract / 英文契约:
        Purpose: ``preclose_target_robot_contacts`` implements the preclose target robot contacts step.
        Inputs: ``model``, ``data``, ``max_distance``.
        Output: Returns ``list[str]``.
        Flow: directly calls ``robot_contacts_with_geoms``, ``target_geom_ids``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``preclose_target_robot_contacts`` 实现`preclose`目标`robot``contacts`步骤。
        输入：``model``、``data``、``max_distance``。
        输出：返回 ``list[str]``。
        流程：直接调用 ``robot_contacts_with_geoms``、``target_geom_ids``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    return robot_contacts_with_geoms(model, data, target_geom_ids(model), max_distance=max_distance)


def clone_data_state(mujoco, model, source_data):
    """Implement the module's clone data state operation.

    实现本模块的`clone``data``state`功能。

    English contract / 英文契约:
        Purpose: ``clone_data_state`` implements the clone data state step.
        Inputs: ``mujoco``, ``model``, ``source_data``.
        Output: Returns explicit-path values shaped as: referenced runtime value.
        Flow: directly calls ``mujoco.MjData``, ``float``, ``mujoco.mj_forward``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``clone_data_state`` 实现`clone``data``state`步骤。
        输入：``mujoco``、``model``、``source_data``。
        输出：返回显式路径产生的值，形式为：运行时引用值。
        流程：直接调用 ``mujoco.MjData``、``float``、``mujoco.mj_forward``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    data = mujoco.MjData(model)
    data.time = float(source_data.time)
    data.qpos[:] = source_data.qpos
    data.qvel[:] = source_data.qvel
    data.ctrl[:] = source_data.ctrl
    if model.na:
        data.act[:] = source_data.act
    if model.nmocap:
        data.mocap_pos[:] = source_data.mocap_pos
        data.mocap_quat[:] = source_data.mocap_quat
    data.qfrc_applied[:] = source_data.qfrc_applied
    data.xfrc_applied[:] = source_data.xfrc_applied
    mujoco.mj_forward(model, data)
    return data


def contact_details(model, data) -> list[str]:
    """Return contact labels relevant to grasp scoring.

    Inputs:
        model/data: current MuJoCo state after close or lift.

    Output:
        Stable text labels including MuJoCo contact distance. Downstream easy
        task scoring uses the distance to ignore tiny non-target brush contacts
        while still rejecting deep contact or object motion.

    English contract / 英文契约:
        Purpose: ``contact_details`` implements the contact details step.
        Inputs: ``model``, ``data``.
        Output: Returns ``list[str]``.
        Flow: directly calls ``range``, ``int``, ``model.body``, ``model.geom``, ``is_target_geom_name``, ``details.append``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``contact_details`` 实现接触`details`步骤。
        输入：``model``、``data``。
        输出：返回 ``list[str]``。
        流程：直接调用 ``range``、``int``、``model.body``、``model.geom``、``is_target_geom_name``、``details.append``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    details = []
    for idx in range(data.ncon):
        contact = data.contact[idx]
        g1 = int(contact.geom1)
        g2 = int(contact.geom2)
        b1 = model.body(model.geom_bodyid[g1]).name
        b2 = model.body(model.geom_bodyid[g2]).name
        n1 = model.geom(g1).name or f"geom{g1}"
        n2 = model.geom(g2).name or f"geom{g2}"
        if (
            is_target_geom_name(n1)
            or is_target_geom_name(n2)
            or b1 in {"gripper", "moving_jaw_so101_v1"}
            or b2 in {"gripper", "moving_jaw_so101_v1"}
        ):
            details.append(f"{n1}:{b1}<->{n2}:{b2} dist={float(contact.dist):.6f}")
    return sorted(set(details))


def make_grasp_latch(model, data) -> dict[str, np.ndarray | int]:
    """Implement the module's make grasp latch operation.

    实现本模块的`make`抓取`latch`功能。

    English contract / 英文契约:
        Purpose: ``make_grasp_latch`` implements the make grasp latch step.
        Inputs: ``model``, ``data``.
        Output: Returns ``dict[str, np.ndarray | int]``.
        Flow: directly calls ``model.body``, ``model.joint``, ``data.xmat[gripper_body_id].reshape(3, 3).copy``, ``data.xmat[gripper_body_id].reshape``, ``data.xmat[target_body_id].reshape(3, 3).copy``, ``data.xmat[target_body_id].reshape``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``make_grasp_latch`` 实现`make`抓取`latch`步骤。
        输入：``model``、``data``。
        输出：返回 ``dict[str, np.ndarray | int]``。
        流程：直接调用 ``model.body``、``model.joint``、``data.xmat[gripper_body_id].reshape(3, 3).copy``、``data.xmat[gripper_body_id].reshape``、``data.xmat[target_body_id].reshape(3, 3).copy``、``data.xmat[target_body_id].reshape``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    target_body_id = model.body("target_body").id
    gripper_body_id = model.body("gripper").id
    target_joint = model.joint("target_free").id
    gripper_rot = data.xmat[gripper_body_id].reshape(3, 3).copy()
    target_rot = data.xmat[target_body_id].reshape(3, 3).copy()
    return {
        "qadr": int(model.jnt_qposadr[target_joint]),
        "vadr": int(model.jnt_dofadr[target_joint]),
        "gripper_body_id": gripper_body_id,
        "rel_pos": gripper_rot.T @ (data.xpos[target_body_id] - data.xpos[gripper_body_id]),
        "rel_rot": gripper_rot.T @ target_rot,
    }


def apply_grasp_latch(model, data, latch) -> None:
    """Implement the module's apply grasp latch operation.

    实现本模块的`apply`抓取`latch`功能。

    English contract / 英文契约:
        Purpose: ``apply_grasp_latch`` implements the apply grasp latch step.
        Inputs: ``model``, ``data``, ``latch``.
        Output: Returns ``None``.
        Flow: directly calls ``int``, ``data.xmat[body_id].reshape``, ``_mat_to_mj_quat``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``apply_grasp_latch`` 实现`apply`抓取`latch`步骤。
        输入：``model``、``data``、``latch``。
        输出：返回 ``None``。
        流程：直接调用 ``int``、``data.xmat[body_id].reshape``、``_mat_to_mj_quat``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    if latch is None:
        return
    body_id = int(latch["gripper_body_id"])
    qadr = int(latch["qadr"])
    vadr = int(latch["vadr"])
    gripper_rot = data.xmat[body_id].reshape(3, 3)
    target_pos = data.xpos[body_id] + gripper_rot @ latch["rel_pos"]
    target_rot = gripper_rot @ latch["rel_rot"]
    data.qpos[qadr:qadr + 3] = target_pos
    data.qpos[qadr + 3:qadr + 7] = _mat_to_mj_quat(target_rot)
    data.qvel[vadr:vadr + 6] = 0.0


STAGE_COLORS = {stage: np.array(rgba, dtype=float) for stage, rgba in cfg.STAGE_COLORS.items()}


def make_grasp_overlay(
    pose: np.ndarray | None,
    jaw: np.ndarray | None,
    *,
    stage: str = "pregrasp",
    target_center: np.ndarray | None = None,
    target_extent: np.ndarray | None = None,
    target_box_min: np.ndarray | None = None,
    target_box_max: np.ndarray | None = None,
    camera_frustum: dict[str, np.ndarray] | None = None,
    status_lines: list[str] | None = None,
) -> dict[str, object]:
    """Implement the module's make grasp overlay operation.

    实现本模块的`make`抓取`overlay`功能。

    English contract / 英文契约:
        Purpose: ``make_grasp_overlay`` implements the make grasp overlay step.
        Inputs: ``pose``, ``jaw``, ``stage``, ``target_center``, ``target_extent``, ``target_box_min``, ``target_box_max``, ``camera_frustum``, ``status_lines``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``np.asarray(pose, dtype=float).copy``, ``np.asarray``, ``np.asarray(jaw, dtype=float).copy``, ``np.asarray(target_center, dtype=float).copy``, ``np.asarray(target_extent, dtype=float).copy``, ``np.asarray(target_box_min, dtype=float).copy``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``make_grasp_overlay`` 实现`make`抓取`overlay`步骤。
        输入：``pose``、``jaw``、``stage``、``target_center``、``target_extent``、``target_box_min``、``target_box_max``、``camera_frustum``、``status_lines``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``np.asarray(pose, dtype=float).copy``、``np.asarray``、``np.asarray(jaw, dtype=float).copy``、``np.asarray(target_center, dtype=float).copy``、``np.asarray(target_extent, dtype=float).copy``、``np.asarray(target_box_min, dtype=float).copy``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    return {
        "pose": None if pose is None else np.asarray(pose, dtype=float).copy(),
        "jaw": None if jaw is None else np.asarray(jaw, dtype=float).copy(),
        "stage": stage,
        "target_center": None if target_center is None else np.asarray(target_center, dtype=float).copy(),
        "target_extent": None if target_extent is None else np.asarray(target_extent, dtype=float).copy(),
        "target_box_min": None if target_box_min is None else np.asarray(target_box_min, dtype=float).copy(),
        "target_box_max": None if target_box_max is None else np.asarray(target_box_max, dtype=float).copy(),
        "camera_frustum": camera_frustum,
        "status_lines": list(status_lines or []),
    }


def target_overlay_from_points(points: np.ndarray | None) -> dict[str, np.ndarray] | None:
    """Implement the module's target overlay from points operation.

    实现本模块的目标`overlay``from`点云功能。

    English contract / 英文契约:
        Purpose: ``target_overlay_from_points`` implements the target overlay from points step.
        Inputs: ``points``.
        Output: Returns ``dict[str, np.ndarray] | None``.
        Flow: directly calls ``len``, ``np.asarray``, ``np.percentile``, ``min``, ``max``, ``float``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``target_overlay_from_points`` 实现目标`overlay``from`点云步骤。
        输入：``points``。
        输出：返回 ``dict[str, np.ndarray] | None``。
        流程：直接调用 ``len``、``np.asarray``、``np.percentile``、``min``、``max``、``float``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    if points is None or len(points) == 0:
        return None
    pts = np.asarray(points, dtype=float)
    lo_pct, hi_pct = cfg.TARGET_BOX_PERCENTILES
    box_min = np.percentile(pts, lo_pct, axis=0)
    box_max = np.percentile(pts, hi_pct, axis=0)
    if cfg.TARGET_BOX_ANCHOR_BOTTOM:
        box_min[2] = PLAT_TOP
        box_max[2] = min(max(float(box_max[2]), PLAT_TOP + 0.006), PLAT_TOP + cfg.TARGET_MAX_H)
    return {
        "center": (box_min + box_max) / 2.0,
        "extent": np.maximum(box_max - box_min, 0.002),
        "box_min": box_min,
        "box_max": box_max,
    }


def _overlay_dict(overlay) -> dict[str, object]:
    """Implement the module's overlay dict operation.

    实现本模块的`overlay``dict`功能。

    English contract / 英文契约:
        Purpose: ``_overlay_dict`` implements the overlay dict step.
        Inputs: ``overlay``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``isinstance``, ``len``, ``make_grasp_overlay``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_overlay_dict`` 实现`overlay``dict`步骤。
        输入：``overlay``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``isinstance``、``len``、``make_grasp_overlay``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    if isinstance(overlay, dict):
        return overlay
    if isinstance(overlay, (tuple, list)) and len(overlay) >= 2:
        return make_grasp_overlay(overlay[0], overlay[1])
    return make_grasp_overlay(None, None)


def _add_sphere(mujoco, scene, point: np.ndarray, radius: float, rgba: np.ndarray) -> None:
    """Implement the module's add sphere operation.

    实现本模块的`add``sphere`功能。

    English contract / 英文契约:
        Purpose: ``_add_sphere`` implements the add sphere step.
        Inputs: ``mujoco``, ``scene``, ``point``, ``radius``, ``rgba``.
        Output: Returns ``None``.
        Flow: directly calls ``mujoco.mjv_initGeom``, ``np.array``, ``np.eye(3).reshape``, ``np.eye``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_add_sphere`` 实现`add``sphere`步骤。
        输入：``mujoco``、``scene``、``point``、``radius``、``rgba``。
        输出：返回 ``None``。
        流程：直接调用 ``mujoco.mjv_initGeom``、``np.array``、``np.eye(3).reshape``、``np.eye``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, radius, radius]),
        point,
        np.eye(3).reshape(-1),
        rgba,
    )
    scene.ngeom += 1


def _add_capsule(mujoco, scene, p0: np.ndarray, p1: np.ndarray, radius: float, rgba: np.ndarray) -> None:
    """Implement the module's add capsule operation.

    实现本模块的`add``capsule`功能。

    English contract / 英文契约:
        Purpose: ``_add_capsule`` implements the add capsule step.
        Inputs: ``mujoco``, ``scene``, ``p0``, ``p1``, ``radius``, ``rgba``.
        Output: Returns ``None``.
        Flow: directly calls ``mujoco.mjv_connector``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_add_capsule`` 实现`add``capsule`步骤。
        输入：``mujoco``、``scene``、``p0``、``p1``、``radius``、``rgba``。
        输出：返回 ``None``。
        流程：直接调用 ``mujoco.mjv_connector``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_connector(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CAPSULE, radius, p0, p1)
    scene.geoms[scene.ngeom].rgba[:] = rgba
    scene.ngeom += 1


def _add_wire_box(mujoco, scene, box_min: np.ndarray, box_max: np.ndarray, radius: float, rgba: np.ndarray) -> None:
    """Implement the module's add wire box operation.

    实现本模块的`add``wire``box`功能。

    English contract / 英文契约:
        Purpose: ``_add_wire_box`` implements the add wire box step.
        Inputs: ``mujoco``, ``scene``, ``box_min``, ``box_max``, ``radius``, ``rgba``.
        Output: Returns ``None``.
        Flow: directly calls ``np.asarray``, ``np.array``, ``_add_capsule``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_add_wire_box`` 实现`add``wire``box`步骤。
        输入：``mujoco``、``scene``、``box_min``、``box_max``、``radius``、``rgba``。
        输出：返回 ``None``。
        流程：直接调用 ``np.asarray``、``np.array``、``_add_capsule``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    x0, y0, z0 = np.asarray(box_min, dtype=float)
    x1, y1, z1 = np.asarray(box_max, dtype=float)
    corners = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=float,
    )
    for a, b in (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ):
        _add_capsule(mujoco, scene, corners[a], corners[b], radius, rgba)


def _add_camera_frustum(mujoco, scene, frustum: dict[str, np.ndarray], radius: float, rgba: np.ndarray) -> None:
    """Implement the module's add camera frustum operation.

    实现本模块的`add`相机视锥功能。

    English contract / 英文契约:
        Purpose: ``_add_camera_frustum`` implements the add camera frustum step.
        Inputs: ``mujoco``, ``scene``, ``frustum``, ``radius``, ``rgba``.
        Output: Returns ``None``.
        Flow: directly calls ``np.asarray``, ``frustum.get``, ``_add_sphere``, ``np.array``, ``_add_capsule``, ``range``; contains 3 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_add_camera_frustum`` 实现`add`相机视锥步骤。
        输入：``mujoco``、``scene``、``frustum``、``radius``、``rgba``。
        输出：返回 ``None``。
        流程：直接调用 ``np.asarray``、``frustum.get``、``_add_sphere``、``np.array``、``_add_capsule``、``range``；包含 3 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    origin = np.asarray(frustum.get("origin"), dtype=float)
    corners = np.asarray(frustum.get("corners"), dtype=float)
    if origin.shape != (3,) or corners.shape != (4, 3):
        return
    _add_sphere(mujoco, scene, origin, radius * 2.4, np.array(cfg.FRUSTUM_CENTER_RGBA, dtype=float))
    for corner in corners:
        _add_capsule(mujoco, scene, origin, corner, radius, rgba)
    for idx in range(4):
        _add_capsule(mujoco, scene, corners[idx], corners[(idx + 1) % 4], radius, rgba)


def draw_scene_overlay(mujoco, viewer, overlay, reset: bool = True) -> None:
    """Implement the module's draw scene overlay operation.

    实现本模块的`draw``scene``overlay`功能。

    English contract / 英文契约:
        Purpose: ``draw_scene_overlay`` implements the draw scene overlay step.
        Inputs: ``mujoco``, ``viewer``, ``overlay``, ``reset``.
        Output: Returns ``None``.
        Flow: directly calls ``_overlay_dict``, ``str``, ``info.get``, ``STAGE_COLORS.get``, ``np.array``, ``np.asarray``; contains 8 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``draw_scene_overlay`` 实现`draw``scene``overlay`步骤。
        输入：``mujoco``、``viewer``、``overlay``、``reset``。
        输出：返回 ``None``。
        流程：直接调用 ``_overlay_dict``、``str``、``info.get``、``STAGE_COLORS.get``、``np.array``、``np.asarray``；包含 8 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    if viewer is None or overlay is None:
        return

    scene = viewer.user_scn
    if reset:
        scene.ngeom = 0
    info = _overlay_dict(overlay)
    stage = str(info.get("stage") or "pregrasp")
    stage_rgba = STAGE_COLORS.get(stage, np.array([0.95, 0.95, 0.95, 0.9]))

    target_center = info.get("target_center")
    target_extent = info.get("target_extent")
    if target_center is not None and cfg.SHOW_TARGET_UNDERSTANDING:
        center = np.asarray(target_center, dtype=float)
        _add_sphere(mujoco, scene, center, 0.006, np.array(cfg.TARGET_CENTER_RGBA, dtype=float))
        box_min = info.get("target_box_min")
        box_max = info.get("target_box_max")
        if box_min is not None and box_max is not None:
            _add_wire_box(
                mujoco,
                scene,
                np.asarray(box_min, dtype=float),
                np.asarray(box_max, dtype=float),
                cfg.OVERLAY_RADIUS,
                np.array(cfg.TARGET_BOX_RGBA, dtype=float),
            )
        if target_extent is not None and cfg.SHOW_TARGET_EXTENT_AXES:
            extent = np.maximum(np.asarray(target_extent, dtype=float), 0.002)
            _add_capsule(
                mujoco,
                scene,
                center - np.array([extent[0] / 2.0, 0.0, 0.0]),
                center + np.array([extent[0] / 2.0, 0.0, 0.0]),
                cfg.OVERLAY_RADIUS,
                np.array(cfg.TARGET_EXTENT_X_RGBA, dtype=float),
            )
            _add_capsule(
                mujoco,
                scene,
                center - np.array([0.0, extent[1] / 2.0, 0.0]),
                center + np.array([0.0, extent[1] / 2.0, 0.0]),
                cfg.OVERLAY_RADIUS,
                np.array(cfg.TARGET_EXTENT_Y_RGBA, dtype=float),
            )
            _add_capsule(
                mujoco,
                scene,
                center - np.array([0.0, 0.0, extent[2] / 2.0]),
                center + np.array([0.0, 0.0, extent[2] / 2.0]),
                cfg.OVERLAY_RADIUS,
                np.array(cfg.TARGET_EXTENT_Z_RGBA, dtype=float),
            )

    frustum = info.get("camera_frustum")
    if frustum is not None and cfg.SHOW_CAM_FRUSTUM:
        _add_camera_frustum(
            mujoco,
            scene,
            frustum,
            cfg.OVERLAY_RADIUS,
            np.array(cfg.FRUSTUM_EDGE_RGBA, dtype=float),
        )

    pose = info.get("pose")
    if pose is not None:
        point = np.asarray(pose, dtype=float)[:3]
        _add_sphere(mujoco, scene, point, 0.008, np.array(cfg.BEST_GRASP_CENTER_RGBA, dtype=float))

        jaw = info.get("jaw")
        if jaw is not None:
            jaw = np.asarray(jaw, dtype=float)
            jaw = jaw / (np.linalg.norm(jaw) + 1e-9)
            _add_capsule(
                mujoco,
                scene,
                point - 0.045 * jaw,
                point + 0.045 * jaw,
                0.003,
                np.array(cfg.BEST_GRASP_JAW_RGBA, dtype=float),
            )

        _add_capsule(
            mujoco,
            scene,
            point,
            point + np.array([0.0, 0.0, APPROACH_DZ]),
            0.0025,
            np.array(cfg.BEST_GRASP_APPROACH_RGBA, dtype=float),
        )

    beacon = np.array(cfg.STAGE_BEACON_POS, dtype=float)
    _add_sphere(mujoco, scene, beacon, 0.012, stage_rgba)
    _add_capsule(mujoco, scene, beacon, beacon + np.array([0.0, 0.0, cfg.STAGE_BEACON_HEIGHT]), 0.003, stage_rgba)


def draw_grasp_overlay(mujoco, viewer, pose: np.ndarray | None, jaw: np.ndarray | None, reset: bool = True) -> None:
    """Implement the module's draw grasp overlay operation.

    实现本模块的`draw`抓取`overlay`功能。

    English contract / 英文契约:
        Purpose: ``draw_grasp_overlay`` implements the draw grasp overlay step.
        Inputs: ``mujoco``, ``viewer``, ``pose``, ``jaw``, ``reset``.
        Output: Returns ``None``.
        Flow: directly calls ``draw_scene_overlay``, ``make_grasp_overlay``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``draw_grasp_overlay`` 实现`draw`抓取`overlay`步骤。
        输入：``mujoco``、``viewer``、``pose``、``jaw``、``reset``。
        输出：返回 ``None``。
        流程：直接调用 ``draw_scene_overlay``、``make_grasp_overlay``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    draw_scene_overlay(mujoco, viewer, make_grasp_overlay(pose, jaw), reset=reset)


def burn_status_lines(frame: np.ndarray, overlay) -> np.ndarray:
    """Burn recorder status text into one RGB frame.

    Inputs:
        frame: RGB uint8 image returned by MuJoCo.
        overlay: Overlay dictionary containing optional ``status_lines``.

    Output:
        A new RGB uint8 image. Live viewer rendering is unchanged; this helper
        only affects recorded GIF/MP4 frames.

    English contract / 英文契约:
        Purpose: ``burn_status_lines`` implements the burn status lines step.
        Inputs: ``frame``, ``overlay``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``str``, ``_overlay_dict(overlay).get``, ``_overlay_dict``, ``Image.fromarray``, ``np.asarray``, ``ImageDraw.Draw``; contains 4 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``burn_status_lines`` 实现`burn``status``lines`步骤。
        输入：``frame``、``overlay``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``str``、``_overlay_dict(overlay).get``、``_overlay_dict``、``Image.fromarray``、``np.asarray``、``ImageDraw.Draw``；包含 4 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    if overlay is None:
        return frame
    lines = [str(line) for line in _overlay_dict(overlay).get("status_lines", []) if str(line)]
    if not lines:
        return frame

    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    try:
        font = ImageFont.truetype("DejaVuSansMono.ttf", 15)
    except OSError:
        font = ImageFont.load_default()

    margin = 10
    padding = 8
    line_gap = 4
    boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    line_heights = [box[3] - box[1] for box in boxes]
    panel_width = min(
        image.width - 2 * margin,
        max((box[2] - box[0] for box in boxes), default=0) + 2 * padding,
    )
    panel_height = sum(line_heights) + line_gap * max(len(lines) - 1, 0) + 2 * padding
    draw.rectangle(
        (margin, margin, margin + panel_width, margin + panel_height),
        fill=(8, 12, 16, 205),
        outline=(220, 230, 235, 220),
        width=1,
    )
    y = margin + padding
    for index, (line, line_height) in enumerate(zip(lines, line_heights)):
        color = (116, 224, 170, 255) if index == 0 else (245, 247, 248, 255)
        draw.text((margin + padding, y), line, fill=color, font=font)
        y += line_height + line_gap
    # Recorder frames outlive this temporary PIL image. Keep an owned copy so
    # later font-cache or image-buffer reuse cannot corrupt queued video data.
    return np.asarray(image, dtype=np.uint8).copy()


class OffscreenRecorder:
    """Capture MuJoCo frames and write GIF or H.264 MP4 by file suffix.

    Inputs are a MuJoCo model, output path, render dimensions, and capture
    decimation. The output is an animated GIF for ``.gif`` or an H.264,
    yuv420p MP4 for ``.mp4``. MP4 output requires the system ``ffmpeg`` binary.
    """

    def __init__(self, mujoco, model, path: Path, width: int = 480, height: int = 360, every: int = 40, show_collision: bool = False):
        """Implement the module's init operation.

        实现本模块的`init`功能。

        English contract / 英文契约:
            Purpose: ``OffscreenRecorder.__init__`` implements the init step.
            Inputs: ``self``, ``mujoco``, ``model``, ``path``, ``width``, ``height``, ``every``, ``show_collision``.
            Output: Returns ``None``.
            Flow: directly calls ``Path``, ``max``, ``int``, ``mujoco.Renderer``, ``mujoco.MjvCamera``, ``mujoco.MjvOption``; contains 1 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``OffscreenRecorder.__init__`` 实现`init`步骤。
            输入：``self``、``mujoco``、``model``、``path``、``width``、``height``、``every``、``show_collision``。
            输出：返回 ``None``。
            流程：直接调用 ``Path``、``max``、``int``、``mujoco.Renderer``、``mujoco.MjvCamera``、``mujoco.MjvOption``；包含 1 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """
        self.mujoco = mujoco
        self.path = Path(path)
        self.every = max(int(every), 1)
        self.step = 0
        self.frames = []
        self.width = int(width)
        self.height = int(height)
        self.frame_duration_ms = 60
        self.renderer = mujoco.Renderer(model, height, width)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = cfg.GUI_VIEWER_LOOKAT
        self.camera.distance = cfg.GUI_VIEWER_DISTANCE
        self.camera.azimuth = cfg.GUI_VIEWER_AZIMUTH
        self.camera.elevation = cfg.GUI_VIEWER_ELEVATION
        self.opt = mujoco.MjvOption()
        if show_collision:
            self.opt.geomgroup[3] = 1

    @property
    def user_scn(self):
        """Implement the module's user scn operation.

        实现本模块的`user``scn`功能。

        English contract / 英文契约:
            Purpose: ``OffscreenRecorder.user_scn`` implements the user scn step.
            Inputs: ``self``.
            Output: Returns explicit-path values shaped as: computed value.
            Flow: directly calls no direct calls; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``OffscreenRecorder.user_scn`` 实现`user``scn`步骤。
            输入：``self``。
            输出：返回显式路径产生的值，形式为：计算值。
            流程：直接调用 无直接调用；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return self.renderer.scene

    def is_running(self) -> bool:
        """Implement the module's is running operation.

        实现本模块的`is``running`功能。

        English contract / 英文契约:
            Purpose: ``OffscreenRecorder.is_running`` implements the is running step.
            Inputs: ``self``.
            Output: Returns ``bool``.
            Flow: directly calls no direct calls; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``OffscreenRecorder.is_running`` 实现`is``running`步骤。
            输入：``self``。
            输出：返回 ``bool``。
            流程：直接调用 无直接调用；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return True

    def capture(self, data, overlay=None) -> bool:
        """Implement the module's capture operation.

        实现本模块的`capture`功能。

        English contract / 英文契约:
            Purpose: ``OffscreenRecorder.capture`` implements the capture step.
            Inputs: ``self``, ``data``, ``overlay``.
            Output: Returns ``bool``.
            Flow: directly calls ``self.renderer.update_scene``, ``draw_scene_overlay``, ``self.renderer.render().copy``, ``self.renderer.render``, ``self.frames.append``, ``burn_status_lines``; contains 2 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``OffscreenRecorder.capture`` 实现`capture`步骤。
            输入：``self``、``data``、``overlay``。
            输出：返回 ``bool``。
            流程：直接调用 ``self.renderer.update_scene``、``draw_scene_overlay``、``self.renderer.render().copy``、``self.renderer.render``、``self.frames.append``、``burn_status_lines``；包含 2 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """
        self.step += 1
        if self.step % self.every:
            return True
        self.renderer.update_scene(data, camera=self.camera, scene_option=self.opt)
        if overlay is not None:
            draw_scene_overlay(self.mujoco, self, overlay, reset=False)
        frame = self.renderer.render().copy()
        self.frames.append(burn_status_lines(frame, overlay))
        return True

    def close(self) -> None:
        """Implement the module's close operation.

        实现本模块的闭合功能。

        English contract / 英文契约:
            Purpose: ``OffscreenRecorder.close`` implements the close step.
            Inputs: ``self``.
            Output: Returns ``None``.
            Flow: directly calls ``self.path.parent.mkdir``, ``self.path.suffix.lower``, ``str``, ``subprocess.Popen``, ``process.stdin.write``, ``np.asarray(frame, dtype=np.uint8).tobytes``; contains 4 decision/iteration nodes.
            Side effects: may perform file or serialization I/O.

        中文契约：
            用途：``OffscreenRecorder.close`` 实现闭合步骤。
            输入：``self``。
            输出：返回 ``None``。
            流程：直接调用 ``self.path.parent.mkdir``、``self.path.suffix.lower``、``str``、``subprocess.Popen``、``process.stdin.write``、``np.asarray(frame, dtype=np.uint8).tobytes``；包含 4 个判断或循环节点。
            副作用：可能执行文件或序列化 I/O。
        """
        if not self.frames:
            return

        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.suffix.lower() == ".mp4":
            import subprocess

            command = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s:v",
                f"{self.width}x{self.height}",
                "-r",
                f"{1000.0 / self.frame_duration_ms:.6f}",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.path),
            ]
            process = subprocess.Popen(command, stdin=subprocess.PIPE)
            assert process.stdin is not None
            for frame in self.frames:
                process.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError(f"ffmpeg failed to write {self.path}")
            self.renderer.close()
            return

        from PIL import Image

        imgs = [Image.fromarray(frame) for frame in self.frames]
        imgs[0].save(
            self.path,
            save_all=True,
            append_images=imgs[1:],
            duration=self.frame_duration_ms,
            loop=0,
            optimize=True,
        )
        self.renderer.close()


def sync_viewer(viewer, mujoco=None, overlay=None, data=None) -> bool:
    """Implement the module's sync viewer operation.

    实现本模块的`sync``viewer`功能。

    English contract / 英文契约:
        Purpose: ``sync_viewer`` implements the sync viewer step.
        Inputs: ``viewer``, ``mujoco``, ``overlay``, ``data``.
        Output: Returns ``bool``.
        Flow: directly calls ``callable``, ``overlay``, ``hasattr``, ``viewer.capture``, ``viewer.is_running``, ``draw_scene_overlay``; contains 4 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``sync_viewer`` 实现`sync``viewer`步骤。
        输入：``viewer``、``mujoco``、``overlay``、``data``。
        输出：返回 ``bool``。
        流程：直接调用 ``callable``、``overlay``、``hasattr``、``viewer.capture``、``viewer.is_running``、``draw_scene_overlay``；包含 4 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    if viewer is None:
        return True
    active_overlay = overlay() if callable(overlay) else overlay
    if hasattr(viewer, "capture"):
        return viewer.capture(data, active_overlay)
    if not viewer.is_running():
        return False
    if active_overlay is not None and mujoco is not None:
        draw_scene_overlay(mujoco, viewer, active_overlay)
    viewer.sync()
    time.sleep(0.001)
    return True


def move_to(mujoco, model, data, q, stepscale=MOVE_STEP, force_close=None, pin=None, latch=None, viewer=None, overlay=None, guard=None):
    """Implement the module's move to operation.

    实现本模块的移动`to`功能。

    English contract / 英文契约:
        Purpose: ``move_to`` implements the move to step.
        Inputs: ``mujoco``, ``model``, ``data``, ``q``, ``stepscale``, ``force_close``, ``pin``, ``latch``, ``viewer``, ``overlay``, ``guard``.
        Output: Returns explicit-path values shaped as: referenced runtime value.
        Flow: directly calls ``data.ctrl[:6].copy``, ``np.asarray``, ``max``, ``int``, ``np.abs(tgt - cur).max``, ``np.abs``; contains 7 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``move_to`` 实现移动`to`步骤。
        输入：``mujoco``、``model``、``data``、``q``、``stepscale``、``force_close``、``pin``、``latch``、``viewer``、``overlay``、``guard``。
        输出：返回显式路径产生的值，形式为：运行时引用值。
        流程：直接调用 ``data.ctrl[:6].copy``、``np.asarray``、``max``、``int``、``np.abs(tgt - cur).max``、``np.abs``；包含 7 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    cur = data.ctrl[:6].copy()
    tgt = np.asarray(q, dtype=float)
    n = max(int(np.abs(tgt - cur).max() / stepscale), 1)
    for i in range(1, n + 1):
        data.ctrl[:6] = cur + (tgt - cur) * (i / n)
        for _ in range(max(1, round(0.002 / model.opt.timestep))):
            if force_close is not None:
                data.qfrc_applied[:] = 0.0
                data.qfrc_applied[int(model.jnt_dofadr[model.joint("gripper").id])] = force_close
            mujoco.mj_step(model, data)
            if pin is not None:
                _pin_freejoint(data, pin[0], pin[1])
            apply_grasp_latch(model, data, latch)
            if guard is not None:
                guard_result = guard()
                if guard_result:
                    return guard_result
            if not sync_viewer(viewer, mujoco, overlay, data):
                return


def settle(mujoco, model, data, steps=350, force_close=None, pin=None, latch=None, viewer=None, overlay=None, guard=None):
    """Implement the module's settle operation.

    实现本模块的`settle`功能。

    English contract / 英文契约:
        Purpose: ``settle`` implements the settle step.
        Inputs: ``mujoco``, ``model``, ``data``, ``steps``, ``force_close``, ``pin``, ``latch``, ``viewer``, ``overlay``, ``guard``.
        Output: Returns explicit-path values shaped as: referenced runtime value.
        Flow: directly calls ``range``, ``int``, ``model.joint``, ``mujoco.mj_step``, ``_pin_freejoint``, ``apply_grasp_latch``; contains 6 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``settle`` 实现`settle`步骤。
        输入：``mujoco``、``model``、``data``、``steps``、``force_close``、``pin``、``latch``、``viewer``、``overlay``、``guard``。
        输出：返回显式路径产生的值，形式为：运行时引用值。
        流程：直接调用 ``range``、``int``、``model.joint``、``mujoco.mj_step``、``_pin_freejoint``、``apply_grasp_latch``；包含 6 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    for _ in range(steps):
        if force_close is not None:
            data.qfrc_applied[:] = 0.0
            data.qfrc_applied[int(model.jnt_dofadr[model.joint("gripper").id])] = force_close
        mujoco.mj_step(model, data)
        if pin is not None:
            _pin_freejoint(data, pin[0], pin[1])
        apply_grasp_latch(model, data, latch)
        if guard is not None:
            guard_result = guard()
            if guard_result:
                return guard_result
        if not sync_viewer(viewer, mujoco, overlay, data):
            return


def _horizontal_axis(axis: np.ndarray) -> np.ndarray | None:
    """Implement the module's horizontal axis operation.

    实现本模块的`horizontal``axis`功能。

    English contract / 英文契约:
        Purpose: ``_horizontal_axis`` implements the horizontal axis step.
        Inputs: ``axis``.
        Output: Returns ``np.ndarray | None``.
        Flow: directly calls ``axis.copy``, ``np.linalg.norm``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_horizontal_axis`` 实现`horizontal``axis`步骤。
        输入：``axis``。
        输出：返回 ``np.ndarray | None``。
        流程：直接调用 ``axis.copy``、``np.linalg.norm``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    axis = axis.copy()
    axis[2] = 0.0
    norm = np.linalg.norm(axis)
    if norm <= 0.2:
        return None
    return axis / norm


def candidate_jaw_axes(pose: np.ndarray) -> list[np.ndarray]:
    """Implement the module's candidate jaw axes operation.

    实现本模块的候选`jaw``axes`功能。

    English contract / 英文契约:
        Purpose: ``candidate_jaw_axes`` implements the candidate jaw axes step.
        Inputs: ``pose``.
        Output: Returns ``list[np.ndarray]``.
        Flow: directly calls ``R.from_quat(pose[3:]).as_matrix``, ``R.from_quat``, ``_horizontal_axis``, ``axes.append``, ``np.arctan2``, ``float``; contains 4 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``candidate_jaw_axes`` 实现候选`jaw``axes`步骤。
        输入：``pose``。
        输出：返回 ``list[np.ndarray]``。
        流程：直接调用 ``R.from_quat(pose[3:]).as_matrix``、``R.from_quat``、``_horizontal_axis``、``axes.append``、``np.arctan2``、``float``；包含 4 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    rot = R.from_quat(pose[3:]).as_matrix()
    axes = []
    for axis in (rot[:, 0], rot[:, 1], -rot[:, 0], -rot[:, 1]):
        horizontal = _horizontal_axis(axis)
        if horizontal is not None:
            axes.append(horizontal)

    az = np.arctan2(float(pose[1]), float(pose[0]))
    tangent = np.array([-np.sin(az), np.cos(az), 0.0])
    axes.extend([tangent, -tangent, np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0])])

    unique = []
    for axis in axes:
        if not any(abs(float(np.dot(axis, old))) > 0.98 for old in unique):
            unique.append(axis)
    return unique


def attempt_candidate(
    mujoco,
    model,
    pose: np.ndarray,
    target_points: np.ndarray | None = None,
    perception_mode: str = "privileged",
    preferred_jaw: np.ndarray | None = None,
    overlay_context: dict[str, object] | None = None,
    status_callback=None,
    gui: bool = False,
    hold_seconds: float = 3.0,
    latch_grasp: bool = False,
    show_collision: bool = False,
    record_path: Path | None = None,
    record_every: int = 40,
    record_width: int = 480,
    record_height: int = 360,
    preclose_extra_geom_ids: set[int] | list[int] | None = None,
    preclose_extra_max_penetration: float = 0.0,
) -> tuple[bool, dict[str, object]]:
    """Implement the module's attempt candidate operation.

    实现本模块的`attempt`候选功能。

    English contract / 英文契约:
        Purpose: ``attempt_candidate`` implements the attempt candidate step.
        Inputs: ``mujoco``, ``model``, ``pose``, ``target_points``, ``perception_mode``, ``preferred_jaw``, ``overlay_context``, ``status_callback``, ``gui``, ``hold_seconds``, ``latch_grasp``, ``show_collision``, ``record_path``, ``record_every``, ``record_width``, ``record_height``, ``preclose_extra_geom_ids``, ``preclose_extra_max_penetration``.
        Output: Returns ``tuple[bool, dict[str, object]]``.
        Flow: directly calls ``mujoco.MjData``, ``mujoco.mj_forward``, ``mujoco.viewer.launch_passive``, ``viewer_cm.__enter__``, ``hasattr``, ``OffscreenRecorder``; contains 7 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``attempt_candidate`` 实现`attempt`候选步骤。
        输入：``mujoco``、``model``、``pose``、``target_points``、``perception_mode``、``preferred_jaw``、``overlay_context``、``status_callback``、``gui``、``hold_seconds``、``latch_grasp``、``show_collision``、``record_path``、``record_every``、``record_width``、``record_height``、``preclose_extra_geom_ids``、``preclose_extra_max_penetration``。
        输出：返回 ``tuple[bool, dict[str, object]]``。
        流程：直接调用 ``mujoco.MjData``、``mujoco.mj_forward``、``mujoco.viewer.launch_passive``、``viewer_cm.__enter__``、``hasattr``、``OffscreenRecorder``；包含 7 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    data = mujoco.MjData(model)
    data.qpos[:6] = HOME
    data.ctrl[:6] = HOME
    mujoco.mj_forward(model, data)
    viewer_cm = None
    viewer = None
    if gui:
        import mujoco.viewer

        viewer_cm = mujoco.viewer.launch_passive(model, data)
        viewer = viewer_cm.__enter__()
        if hasattr(viewer, "cam"):
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [0.25, 0.0, 0.08]
            viewer.cam.distance = 0.75
            viewer.cam.azimuth = 125
            viewer.cam.elevation = -25
        if show_collision:
            viewer.opt.geomgroup[3] = 1
    elif record_path is not None:
        viewer = OffscreenRecorder(
            mujoco,
            model,
            record_path,
            width=record_width,
            height=record_height,
            every=record_every,
            show_collision=show_collision,
        )

    try:
        return _attempt_candidate_live(
            mujoco,
            model,
            data,
            pose,
            target_points=target_points,
            perception_mode=perception_mode,
            preferred_jaw=preferred_jaw,
            overlay_context=overlay_context,
            status_callback=status_callback,
            viewer=viewer,
            hold_seconds=hold_seconds,
            latch_grasp=latch_grasp,
            preclose_extra_geom_ids=preclose_extra_geom_ids,
            preclose_extra_max_penetration=preclose_extra_max_penetration,
        )
    finally:
        if viewer_cm is not None:
            viewer_cm.__exit__(None, None, None)
        elif hasattr(viewer, "close"):
            viewer.close()


def attempt_candidate_from_state(
    mujoco,
    model,
    source_data,
    pose: np.ndarray,
    target_points: np.ndarray | None = None,
    perception_mode: str = "privileged",
    preferred_jaw: np.ndarray | None = None,
    overlay_context: dict[str, object] | None = None,
    status_callback=None,
    viewer=None,
    hold_seconds: float = 3.0,
    latch_grasp: bool = False,
    preclose_extra_geom_ids: set[int] | list[int] | None = None,
    preclose_extra_max_penetration: float = 0.0,
) -> tuple[bool, dict[str, object]]:
    """Implement the module's attempt candidate from state operation.

    实现本模块的`attempt`候选`from``state`功能。

    English contract / 英文契约:
        Purpose: ``attempt_candidate_from_state`` implements the attempt candidate from state step.
        Inputs: ``mujoco``, ``model``, ``source_data``, ``pose``, ``target_points``, ``perception_mode``, ``preferred_jaw``, ``overlay_context``, ``status_callback``, ``viewer``, ``hold_seconds``, ``latch_grasp``, ``preclose_extra_geom_ids``, ``preclose_extra_max_penetration``.
        Output: Returns ``tuple[bool, dict[str, object]]``.
        Flow: directly calls ``clone_data_state``, ``_attempt_candidate_live``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``attempt_candidate_from_state`` 实现`attempt`候选`from``state`步骤。
        输入：``mujoco``、``model``、``source_data``、``pose``、``target_points``、``perception_mode``、``preferred_jaw``、``overlay_context``、``status_callback``、``viewer``、``hold_seconds``、``latch_grasp``、``preclose_extra_geom_ids``、``preclose_extra_max_penetration``。
        输出：返回 ``tuple[bool, dict[str, object]]``。
        流程：直接调用 ``clone_data_state``、``_attempt_candidate_live``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    data = clone_data_state(mujoco, model, source_data)
    return _attempt_candidate_live(
        mujoco,
        model,
        data,
        pose,
        target_points=target_points,
        perception_mode=perception_mode,
        preferred_jaw=preferred_jaw,
        overlay_context=overlay_context,
        status_callback=status_callback,
        viewer=viewer,
        hold_seconds=hold_seconds,
        latch_grasp=latch_grasp,
        preclose_extra_geom_ids=preclose_extra_geom_ids,
        preclose_extra_max_penetration=preclose_extra_max_penetration,
    )


def required_lift_distance(target_points: np.ndarray | None) -> tuple[float, float | None]:
    """Compute the task-success lift distance from observed target geometry.

    Inputs:
        target_points: Observation-derived target cloud. None or fewer than
            three points falls back to the legacy fixed lift requirement.

    Output:
        (required_lift, observed_height). The requirement is the observed 5-95
        percentile height plus clearance, bounded by a safety floor and the
        legacy cap. No simulator object pose or geometry truth is used.

    English contract / 英文契约:
        Purpose: ``required_lift_distance`` implements the required lift distance step.
        Inputs: ``target_points``.
        Output: Returns ``tuple[float, float | None]``.
        Flow: directly calls ``float``, ``len``, ``np.asarray``, ``np.percentile``, ``max``, ``min``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``required_lift_distance`` 实现`required``lift`距离步骤。
        输入：``target_points``。
        输出：返回 ``tuple[float, float | None]``。
        流程：直接调用 ``float``、``len``、``np.asarray``、``np.percentile``、``max``、``min``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    legacy_cap = float(cfg.SUCCESS_MIN_LIFT)
    if target_points is None or len(target_points) < 3:
        return legacy_cap, None
    observed_z = np.asarray(target_points, dtype=float)[:, 2]
    z_low, z_high = np.percentile(observed_z, [5, 95])
    observed_height = max(0.0, float(z_high - z_low))
    required = min(
        legacy_cap,
        max(
            float(getattr(cfg, "SUCCESS_MIN_LIFT_FLOOR", legacy_cap)),
            observed_height + float(getattr(cfg, "SUCCESS_LIFT_CLEARANCE", 0.0)),
        ),
    )
    return float(required), observed_height


@dataclass(frozen=True)
class _LiveGraspOption:
    """Validated IK and preflight result for one live grasp attempt."""

    jaw_index: int
    jaw: np.ndarray
    engage: np.ndarray
    q_pre: np.ndarray
    q_grasp: np.ndarray
    pre_err: float
    pre_rot: float
    grasp_err: float
    grasp_rot: float
    observed_half: float
    preflight: dict[str, object]


def _select_live_grasp_option(
    mujoco,
    model,
    data,
    pose: np.ndarray,
    *,
    target_points: np.ndarray | None,
    perception_mode: str,
    preferred_jaw: np.ndarray | None,
    fixed_site_id: int,
    gripper_body_id: int,
) -> tuple[_LiveGraspOption | None, dict[str, object] | None]:
    """Choose and validate one jaw/IK option without moving the live robot.

    Input / 输入:
        Candidate pose, observed target cloud, current robot state, and optional
        preferred jaw axis.
    Output / 输出:
        A fully validated option, or the unchanged legacy failure dictionary.

    English contract / 英文契约:
        Purpose: ``_select_live_grasp_option`` implements the select live grasp option step.
        Inputs: ``mujoco``, ``model``, ``data``, ``pose``, ``target_points``, ``perception_mode``, ``preferred_jaw``, ``fixed_site_id``, ``gripper_body_id``.
        Output: Returns ``tuple[_LiveGraspOption | None, dict[str, object] | None]``.
        Flow: directly calls ``candidate_jaw_axes``, ``np.asarray``, ``np.linalg.norm``, ``len``, ``target_center``, ``np.asarray(data.qpos[:6], dtype=np.float64).copy``; contains 12 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_select_live_grasp_option`` 实现选择`live`抓取`option`步骤。
        输入：``mujoco``、``model``、``data``、``pose``、``target_points``、``perception_mode``、``preferred_jaw``、``fixed_site_id``、``gripper_body_id``。
        输出：返回 ``tuple[_LiveGraspOption | None, dict[str, object] | None]``。
        流程：直接调用 ``candidate_jaw_axes``、``np.asarray``、``np.linalg.norm``、``len``、``target_center``、``np.asarray(data.qpos[:6], dtype=np.float64).copy``；包含 12 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    if preferred_jaw is None:
        jaws = candidate_jaw_axes(np.asarray(pose))
    else:
        jaw = np.asarray(preferred_jaw, dtype=float)
        jaw[2] = 0.0
        jaws = [jaw / (np.linalg.norm(jaw) + 1e-9)]
    if not jaws:
        return None, {"reason": "bad_candidate_axis"}
    if perception_mode == "rgbd" and (target_points is None or len(target_points) < 3):
        return None, {"reason": "target_cloud_too_small"}

    target_center_pos = target_center(model, data) if perception_mode == "privileged" else None
    q_start = np.asarray(data.qpos[:6], dtype=np.float64).copy()
    best: _LiveGraspOption | None = None
    best_key: tuple[bool, float] | None = None
    for jaw_index, jaw in enumerate(jaws):
        if perception_mode == "rgbd":
            extent = target_extent_from_cloud(target_points, jaw)
            half = float(extent["half"])
            engage = candidate_engage_point_from_cloud(target_points, pose[:3], jaw, half)
        else:
            half = target_half_along(model, data, mujoco, jaw)
            engage = target_center_pos - jaw * (half + GRASP_GAP + PRECLOSE_CLEARANCE)
            engage[2] = max(PLAT_TOP + 0.004, target_center_pos[2] + GRASP_Z_BIAS)
        approach = engage + np.array([0.0, 0.0, APPROACH_DZ])
        q_pre, pre_err, pre_rot = ik_site_multiseed(
            mujoco,
            model,
            data,
            fixed_site_id,
            gripper_body_id,
            approach,
            jaw,
            GRIP_OPEN,
            q_start,
            cfg.GEOMETRIC_PREGRASP_MAX_ERR,
        )
        q_grasp, grasp_err, grasp_rot = ik_site_multiseed(
            mujoco,
            model,
            data,
            fixed_site_id,
            gripper_body_id,
            engage,
            jaw,
            GRIP_OPEN,
            q_pre,
            cfg.GEOMETRIC_GRASP_MAX_ERR,
        )
        score = pre_err + grasp_err + 0.02 * (pre_rot + grasp_rot)
        preflight = grasp_preflight_metrics(
            mujoco,
            model,
            data,
            q_start,
            q_pre,
            q_grasp,
            target_points,
            jaw,
        )
        option_feasible = bool(
            pre_err <= cfg.GEOMETRIC_PREGRASP_MAX_ERR
            and pre_rot <= 0.40
            and grasp_err <= cfg.GEOMETRIC_GRASP_MAX_ERR
            and grasp_rot <= 0.40
            and preflight["path"]["safe"]
            and preflight["closure"]["closure_feasible"]
        )
        option = _LiveGraspOption(
            jaw_index=jaw_index,
            jaw=jaw,
            engage=engage,
            q_pre=q_pre,
            q_grasp=q_grasp,
            pre_err=float(pre_err),
            pre_rot=float(pre_rot),
            grasp_err=float(grasp_err),
            grasp_rot=float(grasp_rot),
            observed_half=float(half),
            preflight=preflight,
        )
        option_key = (not option_feasible, float(score))
        if best is None or option_key < best_key:
            best = option
            best_key = option_key
        if option_feasible:
            break

    if best is None:
        return None, {"reason": "bad_candidate_axis"}
    if best.pre_err > cfg.GEOMETRIC_PREGRASP_MAX_ERR or best.pre_rot > 0.40:
        return None, {
            "reason": "pre_ik_failed",
            "pre_err": best.pre_err,
            "pre_rot": best.pre_rot,
            "jaw_axis_index": best.jaw_index,
        }
    if best.grasp_err > cfg.GEOMETRIC_GRASP_MAX_ERR or best.grasp_rot > 0.40:
        return None, {
            "reason": "grasp_ik_failed",
            "grasp_err": best.grasp_err,
            "grasp_rot": best.grasp_rot,
            "jaw_axis_index": best.jaw_index,
        }
    if not bool(best.preflight["path"]["safe"]):
        return None, {
            "reason": "grasp_preflight_rejected",
            "preflight_reason": "target_cloud_in_preclose_path",
            "preclose_blocking_geom": best.preflight["path"].get("blocking_geom", ""),
            "jaw_axis_index": best.jaw_index,
        }
    if not bool(best.preflight["closure"]["closure_feasible"]):
        return None, {
            "reason": "grasp_preflight_rejected",
            "preflight_reason": best.preflight["closure"].get(
                "closure_reason", "no_bilateral_pad_support"
            ),
            "closure_aperture": best.preflight["closure"].get("closure_aperture"),
            "closure_width_error": best.preflight["closure"].get("closure_width_error"),
            "predicted_target_shift": best.preflight["closure"].get("predicted_target_shift"),
            "jaw_axis_index": best.jaw_index,
        }
    return best, None


@dataclass
class _GraspExecutionAudit:
    """Observe transient clutter interaction without influencing control."""

    model: object
    data: object
    extra_geom_ids: set[int]
    target_qadr: int
    jaw_index: int
    perception_mode: str
    observed_half: float
    engage: np.ndarray
    start_z: float
    max_penetration: float
    emit: object
    tolerated_contacts: list[str] = field(default_factory=list)
    events: list[dict[str, object]] = field(default_factory=list)
    peak_motion: dict[int, dict[str, object]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Implement the module's post init operation.

        实现本模块的`post``init`功能。

        English contract / 英文契约:
            Purpose: ``_GraspExecutionAudit.__post_init__`` implements the post init step.
            Inputs: ``self``.
            Output: Returns ``None``.
            Flow: directly calls ``sorted``, ``int``, ``np.asarray(self.data.xpos[body_id], dtype=float).copy``, ``np.asarray``, ``set``, ``target_geom_ids``; contains 0 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``_GraspExecutionAudit.__post_init__`` 实现`post``init`步骤。
            输入：``self``。
            输出：返回 ``None``。
            流程：直接调用 ``sorted``、``int``、``np.asarray(self.data.xpos[body_id], dtype=float).copy``、``np.asarray``、``set``、``target_geom_ids``；包含 0 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """
        self.watched_body_ids = sorted(
            {int(self.model.geom_bodyid[geom_id]) for geom_id in self.extra_geom_ids}
        )
        self.start_positions = {
            body_id: np.asarray(self.data.xpos[body_id], dtype=float).copy()
            for body_id in self.watched_body_ids
        }
        self.target_ids = set(target_geom_ids(self.model))
        self.robot_bodies = robot_body_ids(self.model)
        self.seen_contacts: set[tuple[str, int, int]] = set()
        self.baseline_contacts = {
            contact.split(" dist=", 1)[0]
            for contact in (
                robot_contacts_with_geoms(self.model, self.data, self.extra_geom_ids)
                if self.extra_geom_ids
                else []
            )
        }

    def observe(self, stage: str) -> None:
        """Record contacts and peak displacement for offline result auditing.

        English contract / 英文契约:
            Purpose: ``_GraspExecutionAudit.observe`` implements the observe step.
            Inputs: ``self``, ``stage``.
            Output: Returns ``None``.
            Flow: directly calls ``range``, ``int``, ``str``, ``self.seen_contacts.add``, ``self.events.append``, ``float``; contains 8 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``_GraspExecutionAudit.observe`` 实现观测步骤。
            输入：``self``、``stage``。
            输出：返回 ``None``。
            流程：直接调用 ``range``、``int``、``str``、``self.seen_contacts.add``、``self.events.append``、``float``；包含 8 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """

        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            g1 = int(contact.geom1)
            g2 = int(contact.geom2)
            if g1 in self.extra_geom_ids:
                watched_geom, other_geom = g1, g2
            elif g2 in self.extra_geom_ids:
                watched_geom, other_geom = g2, g1
            else:
                continue
            other_body = int(self.model.geom_bodyid[other_geom])
            if other_body in self.robot_bodies:
                kind = "robot_clutter_contact"
            elif other_geom in self.target_ids:
                kind = "target_clutter_contact"
            else:
                continue
            key = (str(stage), watched_geom, other_geom)
            if key in self.seen_contacts:
                continue
            self.seen_contacts.add(key)
            self.events.append(
                {
                    "stage": str(stage),
                    "kind": kind,
                    "time": float(self.data.time),
                    "contact": (
                        f"{_contact_label(self.model, watched_geom)}<->"
                        f"{_contact_label(self.model, other_geom)} "
                        f"dist={float(contact.dist):.6f}"
                    ),
                }
            )
        for body_id, start in self.start_positions.items():
            current = np.asarray(self.data.xpos[body_id], dtype=float)
            delta = current - start
            displacement = float(np.linalg.norm(delta))
            previous = self.peak_motion.get(body_id)
            if previous is None or displacement > float(previous["displacement"]):
                self.peak_motion[body_id] = {
                    "name": self.model.body(body_id).name,
                    "stage": str(stage),
                    "time": float(self.data.time),
                    "displacement": displacement,
                    "delta": delta.tolist(),
                    "position": current.tolist(),
                }

    def motion_summary(self) -> list[dict[str, object]]:
        """Implement the module's motion summary operation.

        实现本模块的`motion``summary`功能。

        English contract / 英文契约:
            Purpose: ``_GraspExecutionAudit.motion_summary`` implements the motion summary step.
            Inputs: ``self``.
            Output: Returns ``list[dict[str, object]]``.
            Flow: directly calls ``dict``, ``sorted``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``_GraspExecutionAudit.motion_summary`` 实现`motion``summary`步骤。
            输入：``self``。
            输出：返回 ``list[dict[str, object]]``。
            流程：直接调用 ``dict``、``sorted``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return [dict(self.peak_motion[body_id]) for body_id in sorted(self.peak_motion)]

    @staticmethod
    def _contact_penetration(label: str) -> float:
        """Implement the module's contact penetration operation.

        实现本模块的接触`penetration`功能。

        English contract / 英文契约:
            Purpose: ``_GraspExecutionAudit._contact_penetration`` implements the contact penetration step.
            Inputs: ``label``.
            Output: Returns ``float``.
            Flow: directly calls ``float``, ``str(label).rsplit``, ``str``, ``max``; contains 1 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``_GraspExecutionAudit._contact_penetration`` 实现接触`penetration`步骤。
            输入：``label``。
            输出：返回 ``float``。
            流程：直接调用 ``float``、``str(label).rsplit``、``str``、``max``；包含 1 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        try:
            dist = float(str(label).rsplit(" dist=", 1)[1])
        except (IndexError, ValueError):
            return float("inf")
        return max(0.0, -dist)

    def guard(self, stage: str) -> dict[str, object] | None:
        """Implement the module's guard operation.

        实现本模块的守卫功能。

        English contract / 英文契约:
            Purpose: ``_GraspExecutionAudit.guard`` implements the guard step.
            Inputs: ``self``, ``stage``.
            Output: Returns ``dict[str, object] | None``.
            Flow: directly calls ``self.observe``, ``preclose_target_robot_contacts``, ``robot_contacts_with_geoms``, ``contact.split``, ``self._contact_penetration``, ``max``; contains 1 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``_GraspExecutionAudit.guard`` 实现守卫步骤。
            输入：``self``、``stage``。
            输出：返回 ``dict[str, object] | None``。
            流程：直接调用 ``self.observe``、``preclose_target_robot_contacts``、``robot_contacts_with_geoms``、``contact.split``、``self._contact_penetration``、``max``；包含 1 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """
        self.observe(stage)
        target_contacts = preclose_target_robot_contacts(self.model, self.data)
        if target_contacts:
            return {"kind": "target", "contacts": target_contacts}
        clutter_contacts = (
            robot_contacts_with_geoms(self.model, self.data, self.extra_geom_ids)
            if self.extra_geom_ids
            else []
        )
        clutter_contacts = [
            contact
            for contact in clutter_contacts
            if contact.split(" dist=", 1)[0] not in self.baseline_contacts
        ]
        hard_contacts = [
            contact
            for contact in clutter_contacts
            if self._contact_penetration(contact) > max(0.0, self.max_penetration)
        ]
        self.tolerated_contacts.extend(
            contact
            for contact in clutter_contacts
            if self._contact_penetration(contact) <= max(0.0, self.max_penetration)
            and contact not in self.tolerated_contacts
        )
        return {"kind": "clutter", "contacts": hard_contacts} if hard_contacts else None

    def failure(
        self,
        stage: str,
        result: dict[str, object],
    ) -> tuple[bool, dict[str, object]]:
        """Implement the module's failure operation.

        实现本模块的`failure`功能。

        English contract / 英文契约:
            Purpose: ``_GraspExecutionAudit.failure`` implements the failure step.
            Inputs: ``self``, ``stage``, ``result``.
            Output: Returns ``tuple[bool, dict[str, object]]``.
            Flow: directly calls ``str``, ``result.get``, ``list``, ``print``, ``self.emit``, ``float``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``_GraspExecutionAudit.failure`` 实现`failure`步骤。
            输入：``self``、``stage``、``result``。
            输出：返回 ``tuple[bool, dict[str, object]]``。
            流程：直接调用 ``str``、``result.get``、``list``、``print``、``self.emit``、``float``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        kind = str(result.get("kind", "target"))
        contacts = list(result.get("contacts", []))
        reason = "preclose_clutter_collision" if kind == "clutter" else "preclose_collision"
        print(f"  pre-close collision during {stage}: {contacts[0] if contacts else 'unknown'}")
        self.emit(
            "failed",
            success=False,
            contacts=0,
            final_z=float(self.data.qpos[self.target_qadr + 2]),
        )
        return False, {
            "reason": reason,
            "collision_stage": stage,
            "preclose_contacts": contacts if kind == "target" else [],
            "preclose_clutter_contacts": contacts if kind == "clutter" else [],
            "target_finger_contacts": 0,
            "jaw_axis_index": self.jaw_index,
            "perception_mode": self.perception_mode,
            "observed_half_along_jaw": self.observed_half,
            "engage": self.engage.tolist(),
            "start_z": self.start_z,
            "final_z": float(self.data.qpos[self.target_qadr + 2]),
            "execution_clutter_events": list(self.events),
            "execution_clutter_peak_motion": self.motion_summary(),
        }


def _attempt_candidate_live(
    mujoco,
    model,
    data,
    pose: np.ndarray,
    target_points: np.ndarray | None = None,
    perception_mode: str = "privileged",
    preferred_jaw: np.ndarray | None = None,
    overlay_context: dict[str, object] | None = None,
    status_callback=None,
    viewer=None,
    hold_seconds: float = 3.0,
    latch_grasp: bool = False,
    preclose_extra_geom_ids: set[int] | list[int] | None = None,
    preclose_extra_max_penetration: float = 0.0,
) -> tuple[bool, dict[str, object]]:
    """Implement the module's attempt candidate live operation.

    实现本模块的`attempt`候选`live`功能。

    English contract / 英文契约:
        Purpose: ``_attempt_candidate_live`` implements the attempt candidate live step.
        Inputs: ``mujoco``, ``model``, ``data``, ``pose``, ``target_points``, ``perception_mode``, ``preferred_jaw``, ``overlay_context``, ``status_callback``, ``viewer``, ``hold_seconds``, ``latch_grasp``, ``preclose_extra_geom_ids``, ``preclose_extra_max_penetration``.
        Output: Returns ``tuple[bool, dict[str, object]]``.
        Flow: directly calls ``dict``, ``emit``, ``settle``, ``stage_overlay``, ``model.site``, ``model.body``; contains 17 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_attempt_candidate_live`` 实现`attempt`候选`live`步骤。
        输入：``mujoco``、``model``、``data``、``pose``、``target_points``、``perception_mode``、``preferred_jaw``、``overlay_context``、``status_callback``、``viewer``、``hold_seconds``、``latch_grasp``、``preclose_extra_geom_ids``、``preclose_extra_max_penetration``。
        输出：返回 ``tuple[bool, dict[str, object]]``。
        流程：直接调用 ``dict``、``emit``、``settle``、``stage_overlay``、``model.site``、``model.body``；包含 17 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    overlay_context = dict(overlay_context or {})

    def emit(stage: str, **fields) -> None:
        """Implement the module's emit operation.

        实现本模块的`emit`功能。

        English contract / 英文契约:
            Purpose: ``_attempt_candidate_live.emit`` implements the emit step.
            Inputs: ``stage``, ``**fields``.
            Output: Returns ``None``.
            Flow: directly calls ``status_callback``; contains 1 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``_attempt_candidate_live.emit`` 实现`emit`步骤。
            输入：``stage``、``**fields``。
            输出：返回 ``None``。
            流程：直接调用 ``status_callback``；包含 1 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        if status_callback is not None:
            status_callback(stage, fields)

    def stage_overlay(stage: str, overlay_pose=None, overlay_jaw=None):
        """Implement the module's stage overlay operation.

        实现本模块的`stage``overlay`功能。

        English contract / 英文契约:
            Purpose: ``_attempt_candidate_live.stage_overlay`` implements the stage overlay step.
            Inputs: ``stage``, ``overlay_pose``, ``overlay_jaw``.
            Output: Returns explicit-path values shaped as: called-function result.
            Flow: directly calls ``make_grasp_overlay``, ``overlay_context.get``, ``str``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``_attempt_candidate_live.stage_overlay`` 实现`stage``overlay`步骤。
            输入：``stage``、``overlay_pose``、``overlay_jaw``。
            输出：返回显式路径产生的值，形式为：函数调用结果。
            流程：直接调用 ``make_grasp_overlay``、``overlay_context.get``、``str``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return make_grasp_overlay(
            overlay_pose,
            overlay_jaw,
            stage=stage,
            target_center=overlay_context.get("target_center"),
            target_extent=overlay_context.get("target_extent"),
            target_box_min=overlay_context.get("target_box_min"),
            target_box_max=overlay_context.get("target_box_max"),
            camera_frustum=overlay_context.get("camera_frustum"),
            status_lines=[str(line) for line in overlay_context.get("status_lines", [])],
        )

    emit("observe")
    settle(mujoco, model, data, viewer=viewer, overlay=stage_overlay("observe"))

    fixed_site_id = model.site("fixed_pad").id
    gripper_body_id = model.body("gripper").id
    target_joint = model.joint("target_free").id
    target_qadr = int(model.jnt_qposadr[target_joint])
    start_z = float(data.qpos[target_qadr + 2])

    option, failure = _select_live_grasp_option(
        mujoco,
        model,
        data,
        np.asarray(pose),
        target_points=target_points,
        perception_mode=perception_mode,
        preferred_jaw=preferred_jaw,
        fixed_site_id=fixed_site_id,
        gripper_body_id=gripper_body_id,
    )
    if failure is not None:
        return False, failure
    assert option is not None
    jaw_index = option.jaw_index
    jaw = option.jaw
    engage = option.engage
    q_pre = option.q_pre
    q_grasp = option.q_grasp
    pre_err = option.pre_err
    pre_rot = option.pre_rot
    grasp_err = option.grasp_err
    grasp_rot = option.grasp_rot
    observed_half = option.observed_half
    preflight = option.preflight

    emit(
        "grasp preflight",
        path_safe=True,
        bilateral=True,
        closure_q=float(preflight["closure"]["closure_q"]),
        closure_aperture=float(preflight["closure"]["closure_aperture"]),
        closure_width_error=float(preflight["closure"]["closure_width_error"]),
        predicted_target_shift=float(preflight["closure"]["predicted_target_shift"]),
    )

    overlay_pose = np.asarray(pose).copy()
    overlay_pose[:3] = engage
    overlay = stage_overlay("pregrasp", overlay_pose, jaw)
    print(f"  candidate grasp centre={np.round(pose[:3], 4).tolist()} engage={np.round(engage, 4).tolist()} jaw={np.round(jaw, 4).tolist()}")

    audit = _GraspExecutionAudit(
        model=model,
        data=data,
        extra_geom_ids={int(geom_id) for geom_id in (preclose_extra_geom_ids or [])},
        target_qadr=target_qadr,
        jaw_index=jaw_index,
        perception_mode=perception_mode,
        observed_half=float(observed_half),
        engage=engage,
        start_z=start_z,
        max_penetration=float(preclose_extra_max_penetration),
        emit=emit,
    )

    emit("pregrasp", pre_err=pre_err, grasp_err=grasp_err)
    contacts = move_to(
        mujoco, model, data, q_pre, viewer=viewer, overlay=overlay,
        guard=lambda: audit.guard("pregrasp"),
    )
    if contacts:
        return audit.failure("pregrasp", contacts)
    contacts = settle(
        mujoco, model, data, 80, viewer=viewer, overlay=overlay,
        guard=lambda: audit.guard("pregrasp_settle"),
    )
    if contacts:
        return audit.failure("pregrasp", contacts)
    overlay = stage_overlay("descend", overlay_pose, jaw)
    emit("descend", pre_err=pre_err, grasp_err=grasp_err)
    contacts = move_to(
        mujoco, model, data, q_grasp, viewer=viewer, overlay=overlay,
        guard=lambda: audit.guard("descend"),
    )
    if contacts:
        return audit.failure("descend", contacts)
    contacts = settle(
        mujoco, model, data, 120, viewer=viewer, overlay=overlay,
        guard=lambda: audit.guard("descend_settle"),
    )
    if contacts:
        return audit.failure("descend", contacts)

    gact = model.actuator("gripper").id
    gain0 = float(model.actuator_gainprm[gact][0])
    bias1 = float(model.actuator_biasprm[gact][1])
    model.actuator_gainprm[gact][0] = 0.0
    model.actuator_biasprm[gact][1] = 0.0
    try:
        overlay = stage_overlay("close", overlay_pose, jaw)
        emit("close")
        settle(
            mujoco,
            model,
            data,
            CLOSE_STEPS,
            force_close=GFC,
            viewer=viewer,
            overlay=overlay,
            guard=lambda: audit.observe("close"),
        )
        contact_count = target_finger_contact_count(model, data)
        close_contacts = contact_details(model, data)
        fixed_pos = data.site_xpos[fixed_site_id].copy()
        moving_pos = data.site_xpos[model.site("moving_pad").id].copy()
        close_pad_distance = float(np.linalg.norm(moving_pos - fixed_pos))
        close_pad_jaw_distance = float(abs((moving_pos - fixed_pos) @ jaw))
        close_gripper_q = float(data.qpos[5])
        latch = make_grasp_latch(model, data) if latch_grasp and contact_count >= 1 else None
        if latch is not None:
            print(f"  grasp latch active: target-finger contacts={contact_count}")
        else:
            print(f"  grasp latch inactive: target-finger contacts={contact_count}")
        emit("lift", contacts=contact_count)
        overlay = stage_overlay("lift", overlay_pose, jaw)
        seed = data.qpos[:6].copy()
        for dz in (0.04, 0.09, 0.14):
            q_lift, _, _ = ik_site(
                mujoco,
                model,
                data,
                fixed_site_id,
                gripper_body_id,
                engage + np.array([0.0, 0.0, dz]),
                jaw,
                float(data.qpos[5]),
                seed,
            )
            move_to(
                mujoco,
                model,
                data,
                q_lift,
                stepscale=LIFT_STEP,
                force_close=GFC,
                latch=latch,
                viewer=viewer,
                overlay=overlay,
                guard=lambda dz=dz: audit.observe(f"lift_{dz:.2f}"),
            )
            seed = q_lift
        lifted_z = float(data.qpos[target_qadr + 2])
        min_z = lifted_z
        for _ in range(900):
            settle(
                mujoco,
                model,
                data,
                1,
                force_close=GFC,
                latch=latch,
                viewer=viewer,
                overlay=overlay,
                guard=lambda: audit.observe("lift_hold"),
            )
            min_z = min(min_z, float(data.qpos[target_qadr + 2]))
        final_z = float(data.qpos[target_qadr + 2])
        final_contacts = contact_details(model, data)
    finally:
        model.actuator_gainprm[gact][0] = gain0
        model.actuator_biasprm[gact][1] = bias1
        data.qfrc_applied[:] = 0.0

    required_lift, observed_target_height = required_lift_distance(target_points)
    lift_delta = float(min_z - start_z)
    lifted_enough = bool(lift_delta > required_lift)
    has_grasp_contact = bool(contact_count >= cfg.SUCCESS_MIN_CLOSE_CONTACTS)
    sane_height = bool(np.isfinite(final_z) and np.isfinite(min_z) and final_z <= cfg.SUCCESS_MAX_FINAL_Z)
    success = lifted_enough and has_grasp_contact and sane_height
    if success:
        reason = "stable_lift"
    elif not sane_height:
        reason = "unstable_sim_bounce"
    elif not has_grasp_contact:
        reason = "no_grasp_contact"
    else:
        reason = "dropped_or_not_lifted"
    emit(
        "result" if success else "failed",
        success=success,
        contacts=contact_count,
        final_z=final_z,
        min_z=min_z,
        lift_delta=lift_delta,
        required_lift=required_lift,
    )
    overlay = stage_overlay("result" if success else "failed", overlay_pose, jaw)
    if viewer is not None:
        if hasattr(viewer, "capture"):
            for _ in range(max(1, int(hold_seconds * 30))):
                if not sync_viewer(viewer, mujoco, overlay, data):
                    break
        else:
            end = time.time() + hold_seconds
            while time.time() < end and sync_viewer(viewer, mujoco, overlay, data):
                pass
    return success, {
        "reason": reason,
        "jaw_axis_index": jaw_index,
        "perception_mode": perception_mode,
        "observed_half_along_jaw": float(observed_half),
        "engage": engage.tolist(),
        "lifted_enough": lifted_enough,
        "has_grasp_contact": has_grasp_contact,
        "sane_height": sane_height,
        "target_finger_contacts": contact_count,
        "close_contacts": close_contacts,
        "final_contacts": final_contacts,
        "tolerated_preclose_clutter_contacts": sorted(audit.tolerated_contacts),
        "close_gripper_q": close_gripper_q,
        "close_pad_distance": close_pad_distance,
        "close_pad_jaw_distance": close_pad_jaw_distance,
        "latched": latch is not None,
        "start_z": start_z,
        "lifted_z": lifted_z,
        "min_z": min_z,
        "final_z": final_z,
        "lift_delta": lift_delta,
        "required_lift": required_lift,
        "observed_target_height": observed_target_height,
        "preflight_path_safe": True,
        "preflight_closure_feasible": True,
        "preflight_closure_q": float(preflight["closure"]["closure_q"]),
        "preflight_closure_aperture": float(preflight["closure"]["closure_aperture"]),
        "preflight_closure_width_error": float(preflight["closure"]["closure_width_error"]),
        "preflight_predicted_target_shift": float(preflight["closure"]["predicted_target_shift"]),
        "execution_clutter_events": list(audit.events),
        "execution_clutter_peak_motion": audit.motion_summary(),
    }


def evaluate_shape(mujoco, Graspnet, shape_name: str, xml_path: Path, args) -> dict[str, object]:
    """Implement the module's evaluate shape operation.

    实现本模块的评估`shape`功能。

    English contract / 英文契约:
        Purpose: ``evaluate_shape`` implements the evaluate shape step.
        Inputs: ``mujoco``, ``Graspnet``, ``shape_name``, ``xml_path``, ``args``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``Path.cwd``, ``os.chdir``, ``mujoco.MjModel.from_xml_path``, ``str``, ``mujoco.MjData``, ``mujoco.mj_forward``; contains 13 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``evaluate_shape`` 实现评估`shape`步骤。
        输入：``mujoco``、``Graspnet``、``shape_name``、``xml_path``、``args``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``Path.cwd``、``os.chdir``、``mujoco.MjModel.from_xml_path``、``str``、``mujoco.MjData``、``mujoco.mj_forward``；包含 13 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    old_cwd = Path.cwd()
    try:
        os.chdir(xml_path.parent)
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)
        data.qpos[:6] = HOME
        data.ctrl[:6] = HOME
        mujoco.mj_forward(model, data)
        settle(mujoco, model, data)
    finally:
        os.chdir(old_cwd)

    if args.perception == "rgbd":
        if args.observation_mode == "active":
            perceived_raw = bridge.rgbd_target_point_cloud_multiview(mujoco, model, data)
        else:
            perceived_raw = bridge.rgbd_target_point_cloud(mujoco, model, data)
        target_points = np.asarray(perceived_raw["points"], dtype=float)
        stats = _cloud_stats(target_points)
        center = np.asarray(stats["center"], dtype=float) if stats["center"] is not None else None
        perceived = PerceivedTarget(
            mode=args.perception,
            target_cloud=perceived_raw["cloud"],
            target_points=target_points,
            scene_cloud=None,
            center=center,
            top=stats["top"],
            bottom=stats["bottom"],
            extent=stats["extent"],
            visible_point_count=int(len(target_points)),
            rgb=np.asarray(perceived_raw["rgb"]),
            mask=np.asarray(perceived_raw["mask"]),
        )
        if args.save_perception_preview is not None:
            preview = _preview_path(args.save_perception_preview, shape_name, getattr(args, "current_trial", 0))
            bridge.save_perception_preview(
                preview,
                perceived.rgb,
                perceived.mask,
                perceived.target_points,
            )
        if perceived.visible_point_count < args.min_target_points:
            return {
                "shape": shape_name,
                "xml": str(xml_path),
                "perception_mode": perceived.mode,
                "visible_point_count": perceived.visible_point_count,
                "observed_center": stats["center"],
                "observed_top": perceived.top,
                "observed_bottom": perceived.bottom,
                "observed_extent": perceived.extent,
                "observation_mode": args.observation_mode,
                "view_count": int(perceived_raw.get("view_count", 1)),
                "views": perceived_raw.get("views", []),
                "candidate_count": 0,
                "attempted": 0,
                "success": False,
                "attempts": [{"reason": "target_not_visible"}],
            }
        cloud = perceived.target_cloud
        target_pose = _object_pose_from_center(perceived.center)
        execution_points = perceived.target_points
    else:
        cloud = bridge.scene_point_cloud(mujoco, model, data, ["target"], args.points_per_geom)
        target_pose = bridge.body_pose(mujoco, model, data, "target_body")
        target_points = np.asarray(cloud.points)
        stats = _cloud_stats(target_points)
        perceived = PerceivedTarget(
            mode=args.perception,
            target_cloud=cloud,
            target_points=target_points,
            scene_cloud=None,
            center=np.asarray(stats["center"], dtype=float) if stats["center"] is not None else None,
            top=stats["top"],
            bottom=stats["bottom"],
            extent=stats["extent"],
            visible_point_count=int(len(target_points)),
        )
        execution_points = None

    old_cwd = Path.cwd()
    try:
        os.chdir(args.thinkgrasp_root)
        graspnet = Graspnet()
        poses, _, _ = graspnet.grasp_detection(cloud, {"target": target_pose})
    finally:
        os.chdir(old_cwd)

    attempts = []
    success = False
    if args.candidate_index is None:
        if args.rank_candidates:
            ranked = rank_grasp_candidates(
                mujoco,
                model,
                data,
                poses,
                execution_points,
                args.perception,
                args.max_candidates,
            )
            candidates = [(rank.index, rank.pose, rank) for rank in ranked]
        else:
            candidates = [(index, np.asarray(pose), None) for index, pose in enumerate(poses[: args.max_candidates])]
    elif args.candidate_index < len(poses):
        candidates = [(args.candidate_index, np.asarray(poses[args.candidate_index]), None)]
    else:
        candidates = []
    for index, pose, rank in candidates:
        record_path = None
        if args.record_dir is not None:
            record_path = args.record_dir / f"{shape_name}-trial{getattr(args, 'current_trial', 0) + 1:02d}-candidate{index:02d}.gif"
        ok, info = attempt_candidate(
            mujoco,
            model,
            np.asarray(pose),
            target_points=execution_points,
            perception_mode=args.perception,
            preferred_jaw=None if rank is None else rank.jaw,
            gui=args.gui,
            hold_seconds=args.hold_seconds,
            latch_grasp=args.latch_grasp,
            show_collision=args.show_collision,
            record_path=record_path,
            record_every=args.record_every,
            record_width=args.record_width,
            record_height=args.record_height,
        )
        info["candidate_index"] = index
        if rank is not None:
            info.update(
                {
                    "ranking_score": rank.score,
                    "ranking_base_score": rank.base_score,
                    "ranking_center_penalty": rank.center_penalty,
                    "ranking_z_penalty": rank.z_penalty,
                    "ranking_pad_proxy_contacts_fixed": rank.pad_proxy_contacts_fixed,
                    "ranking_pad_proxy_contacts_moving": rank.pad_proxy_contacts_moving,
                    "ranking_pad_proxy_min_dist_fixed": rank.pad_proxy_min_dist_fixed,
                    "ranking_pad_proxy_min_dist_moving": rank.pad_proxy_min_dist_moving,
                    "ranking_pad_proxy_penalty": rank.pad_proxy_penalty,
                    "ranking_pad_proxy_entry_penalty": rank.pad_proxy_entry_penalty,
                    "ranking_pad_proxy_column_like": rank.pad_proxy_column_like,
                    "ranking_center_distance": rank.center_distance,
                    "ranking_center_distance_norm": rank.center_distance_norm,
                    "ranking_feasible": rank.feasible,
                    "ranking_engage": rank.engage.tolist(),
                }
            )
        attempts.append(info)
        if ok:
            success = True
            break

    return {
        "shape": shape_name,
        "xml": str(xml_path),
        "perception_mode": perceived.mode,
        "visible_point_count": perceived.visible_point_count,
        "observed_center": stats["center"],
        "observed_top": perceived.top,
        "observed_bottom": perceived.bottom,
        "observed_extent": perceived.extent,
        "observation_mode": args.observation_mode,
        "view_count": int(perceived_raw.get("view_count", 1)) if args.perception == "rgbd" else 0,
        "views": perceived_raw.get("views", []) if args.perception == "rgbd" else [],
        "candidate_count": len(poses),
        "rank_candidates": bool(args.rank_candidates) if args.candidate_index is None else False,
        "attempted": len(attempts),
        "success": success,
        "attempts": attempts,
    }


def aggregate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Implement the module's aggregate rows operation.

    实现本模块的`aggregate``rows`功能。

    English contract / 英文契约:
        Purpose: ``aggregate_rows`` implements the aggregate rows step.
        Inputs: ``rows``.
        Output: Returns ``list[dict[str, object]]``.
        Flow: directly calls ``names.append``, ``sum``, ``summary.append``, ``len``, ``max``, ``float``; contains 3 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``aggregate_rows`` 实现`aggregate``rows`步骤。
        输入：``rows``。
        输出：返回 ``list[dict[str, object]]``。
        流程：直接调用 ``names.append``、``sum``、``summary.append``、``len``、``max``、``float``；包含 3 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    names = []
    for row in rows:
        if row["shape"] not in names:
            names.append(row["shape"])
    summary = []
    for name in names:
        group = [row for row in rows if row["shape"] == name]
        wins = sum(1 for row in group if row["success"])
        summary.append({
            "shape": name,
            "trials": len(group),
            "successes": wins,
            "success_rate": wins / max(len(group), 1),
            "candidate_count_avg": float(np.mean([row["candidate_count"] for row in group])),
            "attempted_avg": float(np.mean([row["attempted"] for row in group])),
        })
    return summary


def write_summary_png(path: Path, rows: list[dict[str, object]]) -> None:
    """Implement the module's write summary png operation.

    实现本模块的`write``summary``png`功能。

    English contract / 英文契约:
        Purpose: ``write_summary_png`` implements the write summary png step.
        Inputs: ``path``, ``rows``.
        Output: Returns ``None``.
        Flow: directly calls ``matplotlib.use``, ``path.parent.mkdir``, ``aggregate_rows``, ``str``, ``float``, ``plt.subplots``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``write_summary_png`` 实现`write``summary``png`步骤。
        输入：``path``、``rows``。
        输出：返回 ``None``。
        流程：直接调用 ``matplotlib.use``、``path.parent.mkdir``、``aggregate_rows``、``str``、``float``、``plt.subplots``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    summary = aggregate_rows(rows)
    names = [str(row["shape"]) for row in summary]
    values = [float(row["success_rate"]) for row in summary]
    colors = ["#2ca25f" if v > 0.5 else "#de2d26" for v in values]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(names, values, color=colors)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("success rate")
    ax.set_title("07 SO-101 GraspNet shape grasp test")
    for idx, row in enumerate(summary):
        label = f"{row['successes']}/{row['trials']}"
        ax.text(idx, 0.08 if values[idx] else 0.02, label, ha="center", va="bottom", rotation=90, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
