"""Shared GraspNet candidate preparation, ranking, and UI helpers.

Inputs:
    Observed target clouds, GraspNet poses, MuJoCo robot state, and runtime
    grasp parameters supplied by ``workflow.py``.

Outputs:
    Ranked ``CandidateChoice`` records, overlays, and stage diagnostics. This
    internal module is not a runnable program; root ``main.py`` is the only
    application entry point.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import config as cfg
import evaluate_grasp_shapes as eval_shapes
import graspnet_from_mujoco as bridge
from graspnet_session import GraspNetSession, get_graspnet_session


_STAGE_LISTENER = None


def set_stage_listener(listener):
    """Install the optional whole-episode stage listener used by video output.

    English contract / 英文契约:
        Purpose: connect terminal workflow events to an optional video-only
            status consumer.
        Inputs: ``listener`` is ``None`` or a callable accepting
            ``(stage, fields)``.
        Output: the previously installed listener for safe restoration.
        Side effects: replaces one process-local diagnostic callback; planning
            and execution data are not changed.

    中文契约：
        用途：把终端工作流事件连接到可选的录像状态消费者。
        输入：``listener`` 为 ``None``，或接收 ``(stage, fields)`` 的函数。
        输出：返回先前的监听器，便于结束时安全恢复。
        副作用：替换进程内的诊断回调，不修改规划或执行数据。
    """

    global _STAGE_LISTENER
    previous = _STAGE_LISTENER
    _STAGE_LISTENER = listener
    return previous


@dataclass
class CandidateChoice:
    index: int
    pose: np.ndarray
    jaw: np.ndarray
    engage: np.ndarray
    score: float
    feasible: bool
    pre_err: float
    pre_rot: float
    grasp_err: float
    grasp_rot: float
    base_score: float = 0.0
    center_penalty: float = 0.0
    z_penalty: float = 0.0
    center_distance: float = 0.0
    pad_proxy_contacts_fixed: int = 0
    pad_proxy_contacts_moving: int = 0
    pad_proxy_penalty: float = 0.0
    pad_proxy_entry_penalty: float = 0.0
    pad_proxy_column_like: bool = False
    side_center_penalty: float = 0.0
    side_center_offset_norm: float = 0.0
    preclose_path_safe: bool = True
    preclose_blocking_geom: str = ""
    preclose_blocking_obstacle: str = ""
    preclose_blocking_segment: str = ""
    preclose_route_mode: str = ""
    preclose_route_cost: float = 0.0
    preclose_route_explored_nodes: int = 0
    preclose_path_sample: int = -1
    preclose_path_sample_count: int = 0
    preclose_joint_fraction: float | None = None
    preclose_minimum_signed_clearance: float | None = None
    preclose_nominal_clearance: float | None = None
    preclose_safety_margin: float | None = None
    preclose_estimated_penetration: float | None = None
    preclose_clearance_reference: str = ""
    closure_feasible: bool = True
    closure_q: float = 0.0
    closure_aperture: float = 0.0
    closure_width_error: float = 0.0
    predicted_target_shift: float = 0.0


def settle_home(mujoco, model, data) -> None:
    """Implement the module's settle home operation.

    实现本模块的`settle``home`功能。

    English contract / 英文契约:
        Purpose: ``settle_home`` implements the settle home step.
        Inputs: ``mujoco``, ``model``, ``data``.
        Output: Returns ``None``.
        Flow: directly calls ``mujoco.mj_forward``, ``eval_shapes.settle``; contains 0 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``settle_home`` 实现`settle``home`步骤。
        输入：``mujoco``、``model``、``data``。
        输出：返回 ``None``。
        流程：直接调用 ``mujoco.mj_forward``、``eval_shapes.settle``；包含 0 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    data.qpos[:6] = eval_shapes.HOME
    data.ctrl[:6] = eval_shapes.HOME
    mujoco.mj_forward(model, data)
    eval_shapes.settle(mujoco, model, data)


def set_default_viewer_camera(mujoco, viewer) -> None:
    """Implement the module's set default viewer camera operation.

    实现本模块的`set``default``viewer`相机功能。

    English contract / 英文契约:
        Purpose: ``set_default_viewer_camera`` implements the set default viewer camera step.
        Inputs: ``mujoco``, ``viewer``.
        Output: Returns ``None``.
        Flow: directly calls ``hasattr``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``set_default_viewer_camera`` 实现`set``default``viewer`相机步骤。
        输入：``mujoco``、``viewer``。
        输出：返回 ``None``。
        流程：直接调用 ``hasattr``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    if viewer is None or not hasattr(viewer, "cam"):
        return
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = cfg.GUI_VIEWER_LOOKAT
    viewer.cam.distance = cfg.GUI_VIEWER_DISTANCE
    viewer.cam.azimuth = cfg.GUI_VIEWER_AZIMUTH
    viewer.cam.elevation = cfg.GUI_VIEWER_ELEVATION


def observe_overlay(points: np.ndarray | None, stage: str = "observe", frustum: dict[str, np.ndarray] | None = None):
    """Implement the module's observe overlay operation.

    实现本模块的观测`overlay`功能。

    English contract / 英文契约:
        Purpose: ``observe_overlay`` implements the observe overlay step.
        Inputs: ``points``, ``stage``, ``frustum``.
        Output: Returns explicit-path values shaped as: called-function result.
        Flow: directly calls ``eval_shapes.target_overlay_from_points``, ``eval_shapes.make_grasp_overlay``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``observe_overlay`` 实现观测`overlay`步骤。
        输入：``points``、``stage``、``frustum``。
        输出：返回显式路径产生的值，形式为：函数调用结果。
        流程：直接调用 ``eval_shapes.target_overlay_from_points``、``eval_shapes.make_grasp_overlay``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    target = eval_shapes.target_overlay_from_points(points)
    if target is None:
        return eval_shapes.make_grasp_overlay(None, None, stage=stage, camera_frustum=frustum)
    return eval_shapes.make_grasp_overlay(
        None,
        None,
        stage=stage,
        target_center=target["center"],
        target_extent=target["extent"],
        target_box_min=target["box_min"],
        target_box_max=target["box_max"],
        camera_frustum=frustum,
    )


def live_observe_overlay(mujoco, model, data, points_getter, stage: str = "observe"):
    """Implement the module's live observe overlay operation.

    实现本模块的`live`观测`overlay`功能。

    English contract / 英文契约:
        Purpose: ``live_observe_overlay`` implements the live observe overlay step.
        Inputs: ``mujoco``, ``model``, ``data``, ``points_getter``, ``stage``.
        Output: Returns explicit-path values shaped as: referenced runtime value.
        Flow: directly calls no direct calls; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``live_observe_overlay`` 实现`live`观测`overlay`步骤。
        输入：``mujoco``、``model``、``data``、``points_getter``、``stage``。
        输出：返回显式路径产生的值，形式为：运行时引用值。
        流程：直接调用 无直接调用；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    def _overlay():
        """Implement the module's overlay operation.

        实现本模块的`overlay`功能。

        English contract / 英文契约:
            Purpose: ``live_observe_overlay._overlay`` implements the overlay step.
            Inputs: none.
            Output: Returns explicit-path values shaped as: called-function result.
            Flow: directly calls ``points_getter``, ``bridge.camera_frustum_world``, ``observe_overlay``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``live_observe_overlay._overlay`` 实现`overlay`步骤。
            输入：无。
            输出：返回显式路径产生的值，形式为：函数调用结果。
            流程：直接调用 ``points_getter``、``bridge.camera_frustum_world``、``observe_overlay``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        points = points_getter()
        frustum = bridge.camera_frustum_world(mujoco, model, data)
        return observe_overlay(points, stage, frustum)

    return _overlay


def active_perceive_target(mujoco, model, data, args, viewer=None):
    """Implement the module's active perceive target operation.

    实现本模块的主动`perceive`目标功能。

    English contract / 英文契约:
        Purpose: ``active_perceive_target`` implements the active perceive target step.
        Inputs: ``mujoco``, ``model``, ``data``, ``args``, ``viewer``.
        Output: Returns explicit-path values shaped as: tuple.
        Flow: directly calls ``bridge.observation_qposes``, ``enumerate``, ``print_stage``, ``len``, ``live_observe_overlay``, ``mujoco.mj_forward``; contains 4 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``active_perceive_target`` 实现主动`perceive`目标步骤。
        输入：``mujoco``、``model``、``data``、``args``、``viewer``。
        输出：返回显式路径产生的值，形式为：元组。
        流程：直接调用 ``bridge.observation_qposes``、``enumerate``、``print_stage``、``len``、``live_observe_overlay``、``mujoco.mj_forward``；包含 4 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    qposes = bridge.observation_qposes(model)
    all_points = []
    all_colors = []
    views = []
    current_fused = None

    def fused_points():
        """Implement the module's fused points operation.

        实现本模块的`fused`点云功能。

        English contract / 英文契约:
            Purpose: ``active_perceive_target.fused_points`` implements the fused points step.
            Inputs: none.
            Output: Returns explicit-path values shaped as: referenced runtime value.
            Flow: directly calls no direct calls; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``active_perceive_target.fused_points`` 实现`fused`点云步骤。
            输入：无。
            输出：返回显式路径产生的值，形式为：运行时引用值。
            流程：直接调用 无直接调用；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return current_fused

    for index, (name, q) in enumerate(qposes):
        print_stage("observe", {"view": name, "index": f"{index + 1}/{len(qposes)}"})
        overlay = live_observe_overlay(mujoco, model, data, fused_points, "observe")
        if index == 0:
            data.qpos[:6] = q
            data.ctrl[:6] = q
            mujoco.mj_forward(model, data)
            eval_shapes.settle(mujoco, model, data, steps=max(args.observe_steps // 2, 1), viewer=viewer, overlay=overlay)
        else:
            eval_shapes.move_to(
                mujoco,
                model,
                data,
                q,
                viewer=viewer,
                overlay=overlay,
            )
            eval_shapes.settle(
                mujoco,
                model,
                data,
                steps=max(args.observe_steps // 3, 1),
                viewer=viewer,
                overlay=overlay,
            )
        out = bridge.rgbd_target_point_cloud(mujoco, model, data)
        points = np.asarray(out["points"], dtype=np.float64)
        colors = np.asarray(out["colors"], dtype=np.float64)
        views.append({"name": name, "visible_point_count": int(len(points))})
        if len(points):
            all_points.append(points)
            all_colors.append(colors)
        current_fused = np.vstack(all_points) if all_points else None
        eval_shapes.sync_viewer(
            viewer,
            mujoco,
            live_observe_overlay(mujoco, model, data, fused_points, "observe"),
            data,
        )
        print_stage("observe result", {"view": name, "points": len(points), "fused": 0 if current_fused is None else len(current_fused)})

    points = np.vstack(all_points) if all_points else np.empty((0, 3), dtype=np.float64)
    colors = np.vstack(all_colors) if all_colors else np.empty((0, 3), dtype=np.float64)
    cloud = bridge._point_cloud(points, colors)
    target_pose = np.eye(4, dtype=np.float64)
    if len(points):
        target_pose[:3, 3] = np.median(points, axis=0)
    return cloud, target_pose, points, int(len(points)), views


def perceive_target(mujoco, model, data, args, viewer=None):
    """Implement the module's perceive target operation.

    实现本模块的`perceive`目标功能。

    English contract / 英文契约:
        Purpose: ``perceive_target`` implements the perceive target step.
        Inputs: ``mujoco``, ``model``, ``data``, ``args``, ``viewer``.
        Output: Returns explicit-path values shaped as: tuple.
        Flow: directly calls ``active_perceive_target``, ``RuntimeError``, ``bridge.rgbd_target_point_cloud``, ``np.asarray``, ``len``, ``np.eye``; contains 4 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``perceive_target`` 实现`perceive`目标步骤。
        输入：``mujoco``、``model``、``data``、``args``、``viewer``。
        输出：返回显式路径产生的值，形式为：元组。
        流程：直接调用 ``active_perceive_target``、``RuntimeError``、``bridge.rgbd_target_point_cloud``、``np.asarray``、``len``、``np.eye``；包含 4 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    if args.perception == "rgbd":
        if args.observation_mode == "active":
            cloud, target_pose, points, visible, views = active_perceive_target(mujoco, model, data, args, viewer=viewer)
            if visible < args.min_target_points:
                raise RuntimeError(f"only {visible} fused RGB-D target points found; need {args.min_target_points}")
            return cloud, target_pose, points, visible, views
        perceived = bridge.rgbd_target_point_cloud(mujoco, model, data)
        points = np.asarray(perceived["points"], dtype=np.float64)
        if len(points) < args.min_target_points:
            raise RuntimeError(f"only {len(points)} RGB-D target points found; need {args.min_target_points}")
        cloud = perceived["cloud"]
        target_pose = np.eye(4, dtype=np.float64)
        target_pose[:3, 3] = np.median(points, axis=0)
        return cloud, target_pose, points, int(len(points)), perceived.get("views", [])

    cloud = bridge.scene_point_cloud(mujoco, model, data, ["target"], args.points_per_geom)
    target_pose = bridge.body_pose(mujoco, model, data, "target_body")
    return cloud, target_pose, None, len(np.asarray(cloud.points)), []


def graspnet_candidates(Graspnet, cloud, target_pose: np.ndarray, thinkgrasp_root: Path) -> list[np.ndarray]:
    """Run GraspNet using a caller session or the process-local cache.

    English contract / 英文契约:
        Purpose: ``graspnet_candidates`` implements the graspnet candidates step.
        Inputs: ``Graspnet``, ``cloud``, ``target_pose``, ``thinkgrasp_root``.
        Output: Returns ``list[np.ndarray]``.
        Flow: directly calls ``isinstance``, ``get_graspnet_session``, ``session.detect``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``graspnet_candidates`` 实现`graspnet``candidates`步骤。
        输入：``Graspnet``、``cloud``、``target_pose``、``thinkgrasp_root``。
        输出：返回 ``list[np.ndarray]``。
        流程：直接调用 ``isinstance``、``get_graspnet_session``、``session.detect``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    session = (
        Graspnet
        if isinstance(Graspnet, GraspNetSession)
        else get_graspnet_session(Graspnet, thinkgrasp_root, enabled=cfg.GRASPNET_SESSION_CACHE)
    )
    return session.detect(cloud, target_pose)


def score_candidate(
    mujoco,
    model,
    data,
    pose: np.ndarray,
    target_points: np.ndarray | None,
    perception: str,
    index: int,
    rank_stability: bool = True,
    obstacle_occupancies=(),
) -> CandidateChoice | None:
    """Implement the module's score candidate operation.

    实现本模块的评分候选功能。

    English contract / 英文契约:
        Purpose: ``score_candidate`` implements the score candidate step.
        Inputs: ``mujoco``, ``model``, ``data``, ``pose``, ``target_points``, ``perception``, ``index``, ``rank_stability``.
        Output: Returns ``CandidateChoice | None``.
        Flow: directly calls ``eval_shapes.score_candidate_for_stability``, ``CandidateChoice``, ``float``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``score_candidate`` 实现评分候选步骤。
        输入：``mujoco``、``model``、``data``、``pose``、``target_points``、``perception``、``index``、``rank_stability``。
        输出：返回 ``CandidateChoice | None``。
        流程：直接调用 ``eval_shapes.score_candidate_for_stability``、``CandidateChoice``、``float``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    rank = eval_shapes.score_candidate_for_stability(
        mujoco,
        model,
        data,
        pose,
        target_points,
        perception,
        index,
        obstacle_occupancies,
    )
    if rank is None:
        return None
    score = rank.score if rank_stability else rank.base_score + cfg.CANDIDATE_ORDER_WEIGHT * index
    return CandidateChoice(
        index=rank.index,
        pose=rank.pose,
        jaw=rank.jaw,
        engage=rank.engage,
        score=float(score),
        feasible=rank.feasible,
        pre_err=rank.pre_err,
        pre_rot=rank.pre_rot,
        grasp_err=rank.grasp_err,
        grasp_rot=rank.grasp_rot,
        base_score=rank.base_score,
        center_penalty=rank.center_penalty,
        z_penalty=rank.z_penalty,
        center_distance=rank.center_distance,
        pad_proxy_contacts_fixed=rank.pad_proxy_contacts_fixed,
        pad_proxy_contacts_moving=rank.pad_proxy_contacts_moving,
        pad_proxy_penalty=rank.pad_proxy_penalty,
        pad_proxy_entry_penalty=rank.pad_proxy_entry_penalty,
        pad_proxy_column_like=rank.pad_proxy_column_like,
        side_center_penalty=rank.side_center_penalty,
        side_center_offset_norm=rank.side_center_offset_norm,
        preclose_path_safe=rank.preclose_path_safe,
        preclose_blocking_geom=rank.preclose_blocking_geom,
        preclose_blocking_obstacle=rank.preclose_blocking_obstacle,
        preclose_blocking_segment=rank.preclose_blocking_segment,
        preclose_route_mode=rank.preclose_route_mode,
        preclose_route_cost=rank.preclose_route_cost,
        preclose_route_explored_nodes=rank.preclose_route_explored_nodes,
        preclose_path_sample=rank.preclose_path_sample,
        preclose_path_sample_count=rank.preclose_path_sample_count,
        preclose_joint_fraction=rank.preclose_joint_fraction,
        preclose_minimum_signed_clearance=rank.preclose_minimum_signed_clearance,
        preclose_nominal_clearance=rank.preclose_nominal_clearance,
        preclose_safety_margin=rank.preclose_safety_margin,
        preclose_estimated_penetration=rank.preclose_estimated_penetration,
        preclose_clearance_reference=rank.preclose_clearance_reference,
        closure_feasible=rank.closure_feasible,
        closure_q=rank.closure_q,
        closure_aperture=rank.closure_aperture,
        closure_width_error=rank.closure_width_error,
        predicted_target_shift=rank.predicted_target_shift,
    )


def candidate_choices(
    mujoco,
    model,
    data,
    poses: list[np.ndarray],
    target_points: np.ndarray | None,
    args,
    obstacle_occupancies=(),
) -> list[CandidateChoice]:
    """Implement the module's candidate choices operation.

    实现本模块的候选`choices`功能。

    English contract / 英文契约:
        Purpose: ``candidate_choices`` implements the candidate choices step.
        Inputs: ``mujoco``, ``model``, ``data``, ``poses``, ``target_points``, ``args``.
        Output: Returns ``list[CandidateChoice]``.
        Flow: directly calls ``len``, ``min``, ``enumerate``, ``score_candidate``, ``choices.append``, ``RuntimeError``; contains 3 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``candidate_choices`` 实现候选`choices`步骤。
        输入：``mujoco``、``model``、``data``、``poses``、``target_points``、``args``。
        输出：返回 ``list[CandidateChoice]``。
        流程：直接调用 ``len``、``min``、``enumerate``、``score_candidate``、``choices.append``、``RuntimeError``；包含 3 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    limit = len(poses) if args.search_candidates <= 0 else min(args.search_candidates, len(poses))
    choices = []
    for index, pose in enumerate(poses[:limit]):
        choice = score_candidate(
            mujoco,
            model,
            data,
            pose,
            target_points,
            args.perception,
            index,
            args.rank_candidates,
            obstacle_occupancies,
        )
        if choice is not None:
            choices.append(choice)
    if not choices:
        raise RuntimeError("no candidate has a usable horizontal jaw axis")
    return sorted(choices, key=lambda choice: (not choice.feasible, choice.score))


def overlay_context(shape: str, args, visible_points: int, candidate_count: int, choice: CandidateChoice, points: np.ndarray | None, cloud, views: list[dict[str, object]]) -> dict[str, object]:
    """Implement the module's overlay context operation.

    实现本模块的`overlay``context`功能。

    English contract / 英文契约:
        Purpose: ``overlay_context`` implements the overlay context step.
        Inputs: ``shape``, ``args``, ``visible_points``, ``candidate_count``, ``choice``, ``points``, ``cloud``, ``views``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``np.asarray``, ``eval_shapes.target_overlay_from_points``, ``', '.join``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``overlay_context`` 实现`overlay``context`步骤。
        输入：``shape``、``args``、``visible_points``、``candidate_count``、``choice``、``points``、``cloud``、``views``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``np.asarray``、``eval_shapes.target_overlay_from_points``、``', '.join``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    target_points = points if points is not None else np.asarray(cloud.points)
    target = eval_shapes.target_overlay_from_points(target_points)
    context: dict[str, object] = {
        "status_lines": [
            f"shape: {shape}",
            f"perception: {args.perception}",
            f"observation: {args.observation_mode}",
            f"visible RGB-D points: {visible_points}",
            f"generated candidates: {candidate_count}",
            f"selected candidate: {choice.index}",
            f"selection: {args.selection_mode}",
            f"IK score: {choice.score:.5f}",
            f"center penalty: {choice.center_penalty:.4f}",
            f"pad proxy: {choice.pad_proxy_contacts_fixed}/{choice.pad_proxy_contacts_moving}, penalty {choice.pad_proxy_penalty:.4f}",
            f"column-like: {choice.pad_proxy_column_like}, entry penalty {choice.pad_proxy_entry_penalty:.4f}",
            "views: " + ", ".join(f"{view['name']}={view['visible_point_count']}" for view in views),
        ]
    }
    if target is not None:
        context["target_center"] = target["center"]
        context["target_extent"] = target["extent"]
        context["target_box_min"] = target["box_min"]
        context["target_box_max"] = target["box_max"]
    return context


def print_stage(stage: str, fields: dict[str, object] | None = None) -> None:
    """Implement the module's print stage operation.

    实现本模块的`print``stage`功能。

    English contract / 英文契约:
        Purpose: ``print_stage`` implements the print stage step.
        Inputs: ``stage``, ``fields``.
        Output: Returns ``None``.
        Flow: directly calls ``fields.items``, ``isinstance``, ``parts.append``, ``', '.join``, ``print``; contains 3 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``print_stage`` 实现`print``stage`步骤。
        输入：``stage``、``fields``。
        输出：返回 ``None``。
        流程：直接调用 ``fields.items``、``isinstance``、``parts.append``、``', '.join``、``print``；包含 3 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    fields = fields or {}
    suffix = ""
    if fields:
        parts = []
        for key, value in fields.items():
            if isinstance(value, float):
                parts.append(f"{key}={value:.4f}")
            else:
                parts.append(f"{key}={value}")
        suffix = " | " + ", ".join(parts)
    print(f"[gui stage] {stage}{suffix}", flush=True)
    if _STAGE_LISTENER is not None:
        try:
            _STAGE_LISTENER(str(stage), dict(fields))
        except Exception as exc:
            # Video diagnostics are optional. A rendering/status failure must
            # not change robot behavior or invalidate an otherwise valid run.
            # 录像诊断属于可选功能，状态板失败不得改变机器人行为。
            print(f"[video status warning] {exc}", flush=True)
