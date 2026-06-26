"""Pick one random target shape, choose the best GraspNet candidate, and run it in GUI."""

from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import config as cfg
import evaluate_grasp_shapes as eval_shapes
import graspnet_from_mujoco as bridge


SCRIPT_DIR = Path(__file__).resolve().parent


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


def make_runtime_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graspnet-root", type=Path, default=Path(os.environ.get("GRASPNET_ROOT", bridge.DEFAULT_GRASPNET_ROOT)))
    parser.add_argument(
        "--graspnet-checkpoint",
        type=Path,
        default=Path(os.environ.get("GRASPNET_CHECKPOINT", bridge.DEFAULT_GRASPNET_CHECKPOINT)),
    )
    parser.add_argument("--shape", choices=["random", *sorted(eval_shapes.SHAPES)], default="random")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--perception", choices=("rgbd", "privileged"), default=cfg.PERCEPTION_MODE)
    parser.add_argument("--observation-mode", choices=("active", "single"), default=cfg.OBSERVATION_MODE)
    parser.add_argument("--min-target-points", type=int, default=cfg.MIN_TARGET_POINTS)
    parser.add_argument("--points-per-geom", type=int, default=2000)
    parser.add_argument("--search-candidates", type=int, default=cfg.SEARCH_CANDIDATES)
    parser.add_argument("--selection-mode", choices=("physical", "ik"), default=cfg.SELECTION_MODE)
    parser.add_argument("--rank-candidates", action="store_true", default=cfg.RANK_CANDIDATES_BY_STABILITY)
    parser.add_argument("--no-rank-candidates", action="store_false", dest="rank_candidates")
    parser.add_argument("--observe-steps", type=int, default=cfg.OBSERVE_STEPS)
    parser.add_argument("--hold-seconds", type=float, default=cfg.HOLD_SECONDS)
    parser.add_argument("--enhanced-gui", action="store_true", default=True, help="Show the enhanced MuJoCo overlay.")
    parser.add_argument("--basic-gui", action="store_false", dest="enhanced_gui", help="Use the older minimal overlay.")
    parser.add_argument("--show-collision", action="store_true")
    parser.add_argument("--latch-grasp", action="store_true")
    parser.add_argument("--no-gui", action="store_true", help="Run the selected candidate without opening MuJoCo GUI.")
    parser.add_argument("--gfc", type=float, default=eval_shapes.GFC)
    parser.add_argument("--grip-open", type=float, default=eval_shapes.GRIP_OPEN)
    parser.add_argument("--close-steps", type=int, default=eval_shapes.CLOSE_STEPS)
    parser.add_argument("--grasp-gap", type=float, default=eval_shapes.GRASP_GAP)
    parser.add_argument("--grasp-z-bias", type=float, default=eval_shapes.GRASP_Z_BIAS)
    parser.add_argument("--move-step", type=float, default=eval_shapes.MOVE_STEP)
    parser.add_argument("--lift-step", type=float, default=eval_shapes.LIFT_STEP)
    return parser


def choose_shape(args) -> str:
    rng = random.Random(args.seed)
    if args.shape != "random":
        return args.shape
    return rng.choice(list(eval_shapes.SHAPES))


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


def graspnet_candidates(Graspnet, cloud, target_pose: np.ndarray) -> list[np.ndarray]:
    graspnet = Graspnet()
    poses, _, _ = graspnet.grasp_detection(cloud, {"target": target_pose})
    return [np.asarray(pose, dtype=float) for pose in poses]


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


def select_candidate_with_physics(mujoco, model, data, poses: list[np.ndarray], target_points: np.ndarray | None, args) -> CandidateChoice:
    ranked = candidate_choices(mujoco, model, data, poses, target_points, args)
    if args.selection_mode == "ik":
        return ranked[0]

    fallback = ranked[0]
    for choice in ranked:
        print_stage("probe candidate", {"candidate": choice.index, "score": choice.score})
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
        )
        print_stage(
            "probe result",
            {
                "candidate": choice.index,
                "success": ok,
                "reason": info.get("reason"),
                "contacts": info.get("target_finger_contacts"),
            },
        )
        if ok:
            return choice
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


def main() -> int:
    parser = make_runtime_parser()
    args = parser.parse_args()
    args.graspnet_root = args.graspnet_root.resolve()
    args.graspnet_checkpoint = args.graspnet_checkpoint.resolve()
    eval_shapes.apply_runtime_params(args)

    if args.seed is not None:
        np.random.seed(args.seed)

    shape = choose_shape(args)
    mujoco = bridge.require_mujoco()
    _, Graspnet = bridge.load_graspnet(args.graspnet_root, args.graspnet_checkpoint)

    xml_path = eval_shapes.make_shape_xml(shape, eval_shapes.SHAPES[shape], SCRIPT_DIR / "model")
    old_cwd = Path.cwd()
    try:
        os.chdir(xml_path.parent)
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)
        settle_home(mujoco, model, data)
    finally:
        os.chdir(old_cwd)

    print_stage("observe", {"shape": shape, "perception": args.perception})
    viewer_cm = None
    viewer = None
    target_points = None
    if not args.no_gui:
        import mujoco.viewer

        viewer_cm = mujoco.viewer.launch_passive(model, data)
        viewer = viewer_cm.__enter__()
        set_default_viewer_camera(mujoco, viewer)
        if args.show_collision:
            viewer.opt.geomgroup[3] = 1

    try:
        cloud, target_pose, target_points, visible_points, views = perceive_target(mujoco, model, data, args, viewer=viewer)
        if viewer is not None:
            eval_shapes.sync_viewer(
                viewer,
                mujoco,
                lambda: observe_overlay(target_points, "compute candidates", bridge.camera_frustum_world(mujoco, model, data)),
                data,
            )
        print_stage("compute candidates", {"visible_points": visible_points})
        poses = graspnet_candidates(Graspnet, cloud, target_pose)
        if not poses:
            raise RuntimeError("GraspNet produced no candidates")

        print_stage("select best", {"generated_candidates": len(poses), "search_candidates": args.search_candidates})
        choice = select_candidate_with_physics(mujoco, model, data, poses, target_points, args)
        print(f"shape={shape}")
        print(f"perception={args.perception}, visible_points={visible_points}, generated_candidates={len(poses)}")
        print(
            "selected "
            f"candidate={choice.index}, feasible={choice.feasible}, score={choice.score:.5f}, "
            f"base={choice.base_score:.5f}, center_penalty={choice.center_penalty:.4f}, "
            f"pad_proxy={choice.pad_proxy_contacts_fixed}/{choice.pad_proxy_contacts_moving}, "
            f"pad_penalty={choice.pad_proxy_penalty:.4f}, "
            f"entry_penalty={choice.pad_proxy_entry_penalty:.4f}, "
            f"engage={np.round(choice.engage, 4).tolist()}, jaw={np.round(choice.jaw, 4).tolist()}, "
            f"pre_err={choice.pre_err:.4f}, grasp_err={choice.grasp_err:.4f}"
        )

        context = overlay_context(shape, args, visible_points, len(poses), choice, target_points, cloud, views) if args.enhanced_gui else None
        status_callback = print_stage if args.enhanced_gui else None
        if viewer is not None:
            ok, info = eval_shapes._attempt_candidate_live(
                mujoco,
                model,
                data,
                choice.pose,
                target_points=target_points,
                perception_mode=args.perception,
                preferred_jaw=choice.jaw,
                overlay_context=context,
                status_callback=status_callback,
                viewer=viewer,
                hold_seconds=args.hold_seconds,
                latch_grasp=args.latch_grasp,
            )
        else:
            ok, info = eval_shapes.attempt_candidate(
                mujoco,
                model,
                choice.pose,
                target_points=target_points,
                perception_mode=args.perception,
                preferred_jaw=choice.jaw,
                overlay_context=context,
                status_callback=status_callback,
                gui=False,
                hold_seconds=args.hold_seconds,
                latch_grasp=args.latch_grasp,
                show_collision=args.show_collision,
            )
    finally:
        if viewer_cm is not None:
            viewer_cm.__exit__(None, None, None)
    print(f"success={ok}, reason={info.get('reason')}, contacts={info.get('target_finger_contacts')}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
