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
    closure_feasible: bool = True
    closure_q: float = 0.0
    closure_aperture: float = 0.0
    closure_width_error: float = 0.0
    predicted_target_shift: float = 0.0


def settle_home(mujoco, model, data) -> None:
    data.qpos[:6] = eval_shapes.HOME
    data.ctrl[:6] = eval_shapes.HOME
    mujoco.mj_forward(model, data)
    eval_shapes.settle(mujoco, model, data)


def set_default_viewer_camera(mujoco, viewer) -> None:
    if viewer is None or not hasattr(viewer, "cam"):
        return
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = cfg.GUI_VIEWER_LOOKAT
    viewer.cam.distance = cfg.GUI_VIEWER_DISTANCE
    viewer.cam.azimuth = cfg.GUI_VIEWER_AZIMUTH
    viewer.cam.elevation = cfg.GUI_VIEWER_ELEVATION


def observe_overlay(points: np.ndarray | None, stage: str = "observe", frustum: dict[str, np.ndarray] | None = None):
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
    def _overlay():
        points = points_getter()
        frustum = bridge.camera_frustum_world(mujoco, model, data)
        return observe_overlay(points, stage, frustum)

    return _overlay


def active_perceive_target(mujoco, model, data, args, viewer=None):
    qposes = bridge.observation_qposes(model)
    all_points = []
    all_colors = []
    views = []
    current_fused = None

    def fused_points():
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
    """Run GraspNet using a caller session or the process-local cache."""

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
) -> CandidateChoice | None:
    rank = eval_shapes.score_candidate_for_stability(mujoco, model, data, pose, target_points, perception, index)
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
        closure_feasible=rank.closure_feasible,
        closure_q=rank.closure_q,
        closure_aperture=rank.closure_aperture,
        closure_width_error=rank.closure_width_error,
        predicted_target_shift=rank.predicted_target_shift,
    )


def select_best_candidate(mujoco, model, data, poses: list[np.ndarray], target_points: np.ndarray | None, args) -> CandidateChoice:
    limit = len(poses) if args.search_candidates <= 0 else min(args.search_candidates, len(poses))
    choices = []
    for index, pose in enumerate(poses[:limit]):
        choice = score_candidate(mujoco, model, data, pose, target_points, args.perception, index, args.rank_candidates)
        if choice is not None:
            choices.append(choice)
    if not choices:
        raise RuntimeError("no candidate has a usable horizontal jaw axis")

    feasible = [choice for choice in choices if choice.feasible]
    pool = feasible or choices
    return min(pool, key=lambda choice: choice.score)


def candidate_choices(mujoco, model, data, poses: list[np.ndarray], target_points: np.ndarray | None, args) -> list[CandidateChoice]:
    limit = len(poses) if args.search_candidates <= 0 else min(args.search_candidates, len(poses))
    choices = []
    for index, pose in enumerate(poses[:limit]):
        choice = score_candidate(mujoco, model, data, pose, target_points, args.perception, index, args.rank_candidates)
        if choice is not None:
            choices.append(choice)
    if not choices:
        raise RuntimeError("no candidate has a usable horizontal jaw axis")
    return sorted(choices, key=lambda choice: (not choice.feasible, choice.score))


def clutter_names_from_contacts(contacts: list[str] | tuple[str, ...]) -> set[str]:
    names = set()
    for contact in contacts:
        left = str(contact).split("<->", 1)[0]
        geom_name = left.split(":", 1)[0]
        if geom_name.startswith("clutter_"):
            parts = geom_name.split("_")
            if len(parts) >= 2 and parts[1].isdigit():
                names.add("_".join(parts[:2]))
            else:
                names.add(geom_name)
    return names


def select_candidate_with_physics(mujoco, model, data, poses: list[np.ndarray], target_points: np.ndarray | None, args) -> CandidateChoice:
    ranked = candidate_choices(mujoco, model, data, poses, target_points, args)
    if args.selection_mode == "ik":
        return ranked[0]

    fallback = ranked[0]
    probe_failures = []
    clutter_blockers = set()
    for choice in ranked:
        print_stage("probe candidate", {"candidate": choice.index, "score": choice.score})
        probe_source_data = getattr(args, "probe_source_data", None)
        preclose_extra_geom_ids = getattr(args, "preclose_extra_geom_ids", None)
        if probe_source_data is None:
            ok, info = eval_shapes.attempt_candidate(
                mujoco,
                model,
                choice.pose,
                target_points=target_points,
                perception_mode=args.perception,
                preferred_jaw=choice.jaw,
                gui=False,
                hold_seconds=0.0,
                latch_grasp=args.latch_grasp,
                show_collision=args.show_collision,
                preclose_extra_geom_ids=preclose_extra_geom_ids,
            )
        else:
            ok, info = eval_shapes.attempt_candidate_from_state(
                mujoco,
                model,
                probe_source_data,
                choice.pose,
                target_points=target_points,
                perception_mode=args.perception,
                preferred_jaw=choice.jaw,
                hold_seconds=0.0,
                latch_grasp=args.latch_grasp,
                preclose_extra_geom_ids=preclose_extra_geom_ids,
            )
        print_stage(
            "probe result",
            {
                "candidate": choice.index,
                "success": ok,
                "reason": info.get("reason"),
                "contacts": info.get("target_finger_contacts"),
                "clutter_contacts": len(info.get("preclose_clutter_contacts", [])),
            },
        )
        if ok:
            setattr(args, "last_probe_failures", probe_failures)
            setattr(args, "last_probe_clutter_blockers", sorted(clutter_blockers))
            return choice
        probe_failures.append({"candidate": choice.index, "reason": info.get("reason"), "info": info})
        clutter_blockers.update(clutter_names_from_contacts(info.get("preclose_clutter_contacts", [])))
    setattr(args, "last_probe_failures", probe_failures)
    setattr(args, "last_probe_clutter_blockers", sorted(clutter_blockers))
    if not getattr(args, "allow_probe_fallback", True):
        raise RuntimeError("no stable probe found")
    print_stage("probe fallback", {"candidate": fallback.index, "reason": "no stable probe found"})
    return fallback


def overlay_context(shape: str, args, visible_points: int, candidate_count: int, choice: CandidateChoice, points: np.ndarray | None, cloud, views: list[dict[str, object]]) -> dict[str, object]:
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
