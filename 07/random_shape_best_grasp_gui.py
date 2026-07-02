"""Pick one random target shape, choose the best GraspNet candidate, and run it in GUI."""

from __future__ import annotations

import argparse
import os
import random
import time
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
    gripper_rot: np.ndarray | None
    approach: np.ndarray | None
    binormal: np.ndarray | None
    pose_mode: str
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
    path_proxy_hits: int = 0
    path_proxy_min_dist: float = 0.0
    path_proxy_penalty: float = 0.0
    micro_inward_offset: float = 0.0
    micro_z_offset: float = 0.0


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
    parser.add_argument("--trials", type=int, default=1, help="Repeat the full observe/compute/grasp demo this many times.")
    parser.add_argument("--perception", choices=("rgbd", "privileged"), default=cfg.PERCEPTION_MODE)
    parser.add_argument("--observation-mode", choices=("active", "single"), default=cfg.OBSERVATION_MODE)
    parser.add_argument("--min-target-points", type=int, default=cfg.MIN_TARGET_POINTS)
    parser.add_argument("--points-per-geom", type=int, default=2000)
    parser.add_argument("--search-candidates", type=int, default=cfg.SEARCH_CANDIDATES)
    parser.add_argument("--selection-mode", choices=("physical", "ik"), default=cfg.SELECTION_MODE)
    parser.add_argument("--pose-mode", choices=("jaw_only", "full_pose"), default=cfg.POSE_MODE)
    parser.add_argument(
        "--target-position-preset",
        choices=("none", "center", "left-edge", "right-edge"),
        default="none",
        help="Convenience target placement preset for single-object edge tests.",
    )
    parser.add_argument("--rank-candidates", action="store_true", default=cfg.RANK_CANDIDATES_BY_STABILITY)
    parser.add_argument("--no-rank-candidates", action="store_false", dest="rank_candidates")
    parser.add_argument(
        "--use-target-obb",
        action="store_true",
        default=cfg.TARGET_VOLUME_GUIDES_EXECUTION,
        help="Use and draw the estimated target OBB. Off by default for raw GraspNet RGB-D testing.",
    )
    parser.add_argument(
        "--no-target-obb",
        action="store_false",
        dest="use_target_obb",
        help="Disable estimated OBB guidance and overlays.",
    )
    parser.add_argument("--observe-steps", type=int, default=cfg.OBSERVE_STEPS)
    parser.add_argument("--hold-seconds", type=float, default=cfg.HOLD_SECONDS)
    parser.add_argument("--enhanced-gui", action="store_true", default=True, help="Show the enhanced MuJoCo overlay.")
    parser.add_argument("--basic-gui", action="store_false", dest="enhanced_gui", help="Use the older minimal overlay.")
    parser.add_argument(
        "--understanding-window",
        action="store_true",
        default=cfg.SHOW_UNDERSTANDING_WINDOW,
        help="Open an Open3D companion window with the robot's RGB-D workspace understanding.",
    )
    parser.add_argument(
        "--no-understanding-window",
        action="store_false",
        dest="understanding_window",
        help="Disable the Open3D companion understanding window.",
    )
    parser.add_argument(
        "--test-understanding-window",
        action="store_true",
        help="Open only the Open3D understanding window with synthetic geometry, then exit.",
    )
    parser.add_argument("--show-collision", action="store_true")
    parser.add_argument(
        "--candidate-view-only",
        action="store_true",
        help="Stop after GraspNet inference and display candidates instead of selecting/executing a grasp.",
    )
    parser.add_argument(
        "--candidate-display-limit",
        type=int,
        default=0,
        help="Maximum number of candidate centers to draw in candidate-view mode; 0 means all that fit in the overlay.",
    )
    parser.add_argument(
        "--candidate-axis-limit",
        type=int,
        default=24,
        help="Draw full jaw/approach/binormal axes only for the first N displayed candidates.",
    )
    parser.add_argument(
        "--candidate-view-hold-seconds",
        type=float,
        default=0.0,
        help="How long to hold candidate-view GUI. 0 means keep it open until the window closes.",
    )
    parser.add_argument(
        "--compare-privileged-candidates",
        action="store_true",
        help="Also generate/rank candidates from complete MuJoCo target geometry for side-by-side diagnosis.",
    )
    parser.add_argument("--latch-grasp", action="store_true")
    parser.add_argument(
        "--pin-observation-objects",
        action="store_true",
        help="Debug only: keep freejoint objects fixed while moving through active observation poses.",
    )
    parser.add_argument(
        "--pin-execution-target",
        action="store_true",
        help="Debug only: keep the target fixed during approach/descend before closing.",
    )
    parser.add_argument(
        "--log-observation-drift",
        action="store_true",
        help="Print actual freejoint object displacement after each active observation view.",
    )
    parser.add_argument(
        "--log-obb-error",
        action="store_true",
        help="Print evaluation-only OBB yaw error against MuJoCo target pose after each observation view.",
    )
    parser.add_argument("--no-gui", action="store_true", help="Run the selected candidate without opening MuJoCo GUI.")
    parser.add_argument(
        "--gui-glfw-platform",
        choices=("x11", "wayland", "auto"),
        default="x11",
        help="GLFW platform for live GUI. x11 is more stable with MuJoCo + offscreen RGB-D on NVIDIA/Wayland.",
    )
    parser.add_argument("--robust-randomization", action="store_true", help="Randomize target initial pose and target physics.")
    parser.add_argument("--randomize-target-pose", action="store_true", help="Randomize target x/y/yaw at each trial.")
    parser.add_argument("--randomize-physics", action="store_true", help="Randomize target mass/friction at each trial.")
    parser.add_argument("--target-x-range", nargs=2, type=float, default=cfg.RANDOM_TARGET_X_RANGE)
    parser.add_argument("--target-y-range", nargs=2, type=float, default=cfg.RANDOM_TARGET_Y_RANGE)
    parser.add_argument("--target-yaw-deg-range", nargs=2, type=float, default=cfg.RANDOM_TARGET_YAW_DEG_RANGE)
    parser.add_argument("--target-mass-range", nargs=2, type=float, default=cfg.RANDOM_TARGET_MASS_RANGE)
    parser.add_argument("--target-friction-slide-range", nargs=2, type=float, default=cfg.RANDOM_TARGET_FRICTION_SLIDE_RANGE)
    parser.add_argument("--target-friction-torsion-range", nargs=2, type=float, default=cfg.RANDOM_TARGET_FRICTION_TORSION_RANGE)
    parser.add_argument("--target-friction-roll-range", nargs=2, type=float, default=cfg.RANDOM_TARGET_FRICTION_ROLL_RANGE)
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


class UnderstandingWindow:
    """Non-blocking Open3D view of what the RGB-D planner currently believes."""

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self.backend = None
        self.o3d = None
        self.viewer = None
        self.plt = None
        self.fig = None
        self.ax = None
        self._shown_once = False
        if not self.enabled:
            return
        try:
            import open3d as o3d  # type: ignore

            self.o3d = o3d
            self.viewer = o3d.visualization.Visualizer()
            ok = self.viewer.create_window(
                window_name="GraspSight-07 understanding",
                width=int(cfg.UNDERSTANDING_WINDOW_WIDTH),
                height=int(cfg.UNDERSTANDING_WINDOW_HEIGHT),
                visible=True,
            )
            if not ok:
                raise RuntimeError("Open3D create_window returned false")
            render = self.viewer.get_render_option()
            render.background_color = np.array([0.03, 0.035, 0.04])
            render.point_size = float(cfg.UNDERSTANDING_POINT_SIZE)
            self.backend = "open3d"
            print("[understanding] Open3D window created: GraspSight-07 understanding", flush=True)
        except Exception as exc:  # pragma: no cover - depends on desktop GL setup.
            print(f"[understanding] Open3D unavailable: {exc}", flush=True)
            self.o3d = None
            self.viewer = None
            self._init_matplotlib_fallback()

    def _init_matplotlib_fallback(self) -> None:
        try:
            import matplotlib

            backend = matplotlib.get_backend().lower()
            if "agg" in backend:
                for candidate in ("QtAgg", "TkAgg"):
                    try:
                        matplotlib.use(candidate, force=True)
                        break
                    except Exception:
                        pass
            import matplotlib.pyplot as plt

            plt.ion()
            self.plt = plt
            self.fig = plt.figure("GraspSight-07 understanding", figsize=(8.4, 6.4))
            self.ax = self.fig.add_subplot(111, projection="3d")
            self.backend = "matplotlib"
            self.enabled = True
            print("[understanding] Matplotlib fallback window created: GraspSight-07 understanding", flush=True)
        except Exception as exc:
            print(f"[understanding] disabled: {exc}", flush=True)
            self.enabled = False
            self.backend = None

    def close(self) -> None:
        if self.viewer is not None:
            try:
                self.viewer.destroy_window()
            except Exception:
                pass
        self.viewer = None
        if self.plt is not None and self.fig is not None:
            try:
                self.plt.close(self.fig)
            except Exception:
                pass
        self.fig = None
        self.ax = None

    def _line_set(self, points: np.ndarray, lines: list[tuple[int, int]], color: tuple[float, float, float]):
        line_set = self.o3d.geometry.LineSet()
        line_set.points = self.o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
        line_set.lines = self.o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32))
        colors = np.repeat(np.asarray(color, dtype=np.float64)[None, :], len(lines), axis=0)
        line_set.colors = self.o3d.utility.Vector3dVector(colors)
        return line_set

    def _box(self, box_min: np.ndarray, box_max: np.ndarray, color: tuple[float, float, float]):
        x0, y0, z0 = np.asarray(box_min, dtype=float)
        x1, y1, z1 = np.asarray(box_max, dtype=float)
        points = np.array(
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
        lines = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        return self._line_set(points, lines, color)

    def _obb(self, target: dict[str, np.ndarray], color: tuple[float, float, float]):
        center = np.asarray(target["box_center"], dtype=float)
        axes = np.asarray(target["box_axes"], dtype=float).reshape(3, 3)
        half = np.asarray(target["box_half"], dtype=float)
        corners = []
        for sx, sy, sz in ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)):
            corners.append(center + axes @ np.array([sx * half[0], sy * half[1], sz * half[2]], dtype=float))
        lines = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        return self._line_set(np.asarray(corners), lines, color)

    def _frustum(self, frustum: dict[str, np.ndarray], color: tuple[float, float, float]):
        origin = np.asarray(frustum.get("origin"), dtype=float)
        corners = np.asarray(frustum.get("corners"), dtype=float)
        if origin.shape != (3,) or corners.shape != (4, 3):
            return None
        points = np.vstack([origin[None, :], corners])
        lines = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
        return self._line_set(points, lines, color)

    def _sphere(self, center: np.ndarray, radius: float, color: tuple[float, float, float]):
        sphere = self.o3d.geometry.TriangleMesh.create_sphere(radius=float(radius), resolution=12)
        sphere.translate(np.asarray(center, dtype=float))
        sphere.paint_uniform_color(np.asarray(color, dtype=float))
        return sphere

    def update(
        self,
        *,
        stage: str,
        points: np.ndarray | None = None,
        colors: np.ndarray | None = None,
        frustums: list[dict[str, np.ndarray]] | None = None,
        choice: CandidateChoice | None = None,
    ) -> None:
        if not self.enabled:
            return
        if self.backend == "matplotlib":
            self._update_matplotlib(stage=stage, points=points, colors=colors, frustums=frustums, choice=choice)
            return
        if self.viewer is None:
            return
        geometries = [
            self.o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.06, origin=[0.0, 0.0, cfg.PLAT_TOP]),
            self._box(
                np.asarray(cfg.UNDERSTANDING_WORKSPACE_MIN, dtype=float),
                np.asarray(cfg.UNDERSTANDING_WORKSPACE_MAX, dtype=float),
                cfg.UNDERSTANDING_WORKSPACE_COLOR,
            ),
        ]
        pts = np.asarray(points, dtype=float) if points is not None else np.empty((0, 3), dtype=float)
        if len(pts):
            if len(pts) > int(cfg.UNDERSTANDING_MAX_POINTS):
                rng = np.random.default_rng(0)
                keep = rng.choice(len(pts), size=int(cfg.UNDERSTANDING_MAX_POINTS), replace=False)
                pts = pts[keep]
                if colors is not None and len(colors):
                    colors = np.asarray(colors, dtype=float)[keep]
            cloud = self.o3d.geometry.PointCloud()
            cloud.points = self.o3d.utility.Vector3dVector(pts.astype(np.float64))
            if colors is not None and len(colors):
                cloud.colors = self.o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
            else:
                cloud.paint_uniform_color([0.90, 0.10, 0.85])
            geometries.append(cloud)
            target = eval_shapes.target_overlay_from_points(pts) if cfg.TARGET_OBB_OVERLAY else None
            if target is not None:
                geometries.append(self._obb(target, cfg.UNDERSTANDING_OBB_COLOR))
                geometries.append(self._sphere(target["center"], 0.0055, cfg.UNDERSTANDING_CENTER_COLOR))
        for frustum in frustums or []:
            geom = self._frustum(frustum, cfg.UNDERSTANDING_CAMERA_FRUSTUM_COLOR)
            if geom is not None:
                geometries.append(geom)
        if choice is not None:
            center = np.asarray(choice.engage, dtype=float)
            jaw = np.asarray(choice.jaw, dtype=float)
            jaw = jaw / (np.linalg.norm(jaw) + 1e-9)
            geometries.append(self._sphere(center, 0.0065, cfg.UNDERSTANDING_CENTER_COLOR))
            geometries.append(
                self._line_set(
                    np.array([center - 0.055 * jaw, center + 0.055 * jaw]),
                    [(0, 1)],
                    cfg.UNDERSTANDING_JAW_COLOR,
                )
            )
            if choice.approach is not None:
                approach = np.asarray(choice.approach, dtype=float)
                approach = approach / (np.linalg.norm(approach) + 1e-9)
                geometries.append(
                    self._line_set(
                        np.array([center - 0.040 * approach, center + 0.040 * approach]),
                        [(0, 1)],
                        cfg.UNDERSTANDING_APPROACH_COLOR,
                    )
                )
            if choice.binormal is not None:
                binormal = np.asarray(choice.binormal, dtype=float)
                binormal = binormal / (np.linalg.norm(binormal) + 1e-9)
                geometries.append(
                    self._line_set(
                        np.array([center - 0.035 * binormal, center + 0.035 * binormal]),
                        [(0, 1)],
                        cfg.UNDERSTANDING_BINORMAL_COLOR,
                    )
                )
        self.viewer.clear_geometries()
        for geom in geometries:
            self.viewer.add_geometry(geom, reset_bounding_box=not self._shown_once)
        self._shown_once = True
        try:
            self.viewer.poll_events()
            self.viewer.update_renderer()
        except Exception as exc:
            print(f"[understanding] update failed at {stage}: {exc}", flush=True)
            self.enabled = False

    def spin(self, seconds: float) -> None:
        if not self.enabled:
            return
        if self.backend == "matplotlib":
            end = time.time() + float(seconds)
            while time.time() < end:
                if self.plt is not None:
                    self.plt.pause(0.03)
            return
        if self.viewer is None:
            return
        end = time.time() + float(seconds)
        while time.time() < end:
            if not self.viewer.poll_events():
                break
            self.viewer.update_renderer()
            time.sleep(0.03)

    def _mpl_plot_line(self, p0: np.ndarray, p1: np.ndarray, color: tuple[float, float, float], linewidth: float = 1.6) -> None:
        pts = np.vstack([p0, p1])
        self.ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, linewidth=linewidth)

    def _mpl_plot_box(self, box_min: np.ndarray, box_max: np.ndarray, color: tuple[float, float, float]) -> None:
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
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
            self._mpl_plot_line(corners[a], corners[b], color)

    def _mpl_plot_obb(self, target: dict[str, np.ndarray], color: tuple[float, float, float]) -> None:
        center = np.asarray(target["box_center"], dtype=float)
        axes = np.asarray(target["box_axes"], dtype=float).reshape(3, 3)
        half = np.asarray(target["box_half"], dtype=float)
        corners = []
        for sx, sy, sz in ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)):
            corners.append(center + axes @ np.array([sx * half[0], sy * half[1], sz * half[2]], dtype=float))
        corners = np.asarray(corners)
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
            self._mpl_plot_line(corners[a], corners[b], color, linewidth=2.0)

    def _mpl_plot_frustum(self, frustum: dict[str, np.ndarray], color: tuple[float, float, float]) -> None:
        origin = np.asarray(frustum.get("origin"), dtype=float)
        corners = np.asarray(frustum.get("corners"), dtype=float)
        if origin.shape != (3,) or corners.shape != (4, 3):
            return
        for corner in corners:
            self._mpl_plot_line(origin, corner, color, linewidth=1.1)
        for idx in range(4):
            self._mpl_plot_line(corners[idx], corners[(idx + 1) % 4], color, linewidth=1.1)

    def _update_matplotlib(
        self,
        *,
        stage: str,
        points: np.ndarray | None = None,
        colors: np.ndarray | None = None,
        frustums: list[dict[str, np.ndarray]] | None = None,
        choice: CandidateChoice | None = None,
    ) -> None:
        if self.ax is None or self.plt is None:
            return
        self.ax.clear()
        self.ax.set_title(f"GraspSight-07 understanding | {stage}")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.set_zlabel("z")
        workspace_min = np.asarray(cfg.UNDERSTANDING_WORKSPACE_MIN, dtype=float)
        workspace_max = np.asarray(cfg.UNDERSTANDING_WORKSPACE_MAX, dtype=float)
        self._mpl_plot_box(workspace_min, workspace_max, cfg.UNDERSTANDING_WORKSPACE_COLOR)
        self.ax.scatter([0.0], [0.0], [cfg.PLAT_TOP], c=[[1.0, 1.0, 1.0]], s=20)
        pts = np.asarray(points, dtype=float) if points is not None else np.empty((0, 3), dtype=float)
        if len(pts):
            if len(pts) > int(cfg.UNDERSTANDING_MAX_POINTS):
                rng = np.random.default_rng(0)
                keep = rng.choice(len(pts), size=int(cfg.UNDERSTANDING_MAX_POINTS), replace=False)
                pts = pts[keep]
                if colors is not None and len(colors):
                    colors = np.asarray(colors, dtype=float)[keep]
            c = np.asarray(colors, dtype=float) if colors is not None and len(colors) else np.repeat([[0.90, 0.10, 0.85]], len(pts), axis=0)
            self.ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=c, s=5, alpha=0.85, depthshade=False)
            target = eval_shapes.target_overlay_from_points(pts) if cfg.TARGET_OBB_OVERLAY else None
            if target is not None:
                self._mpl_plot_obb(target, cfg.UNDERSTANDING_OBB_COLOR)
                center = np.asarray(target["center"], dtype=float)
                self.ax.scatter([center[0]], [center[1]], [center[2]], c=[cfg.UNDERSTANDING_CENTER_COLOR], s=60)
        for frustum in frustums or []:
            self._mpl_plot_frustum(frustum, cfg.UNDERSTANDING_CAMERA_FRUSTUM_COLOR)
        if choice is not None:
            center = np.asarray(choice.engage, dtype=float)
            jaw = np.asarray(choice.jaw, dtype=float)
            jaw = jaw / (np.linalg.norm(jaw) + 1e-9)
            self.ax.scatter([center[0]], [center[1]], [center[2]], c=[cfg.UNDERSTANDING_CENTER_COLOR], s=80)
            self._mpl_plot_line(center - 0.055 * jaw, center + 0.055 * jaw, cfg.UNDERSTANDING_JAW_COLOR, linewidth=3.0)
            if choice.approach is not None:
                approach = np.asarray(choice.approach, dtype=float)
                approach = approach / (np.linalg.norm(approach) + 1e-9)
                self._mpl_plot_line(center - 0.040 * approach, center + 0.040 * approach, cfg.UNDERSTANDING_APPROACH_COLOR, linewidth=3.0)
            if choice.binormal is not None:
                binormal = np.asarray(choice.binormal, dtype=float)
                binormal = binormal / (np.linalg.norm(binormal) + 1e-9)
                self._mpl_plot_line(center - 0.035 * binormal, center + 0.035 * binormal, cfg.UNDERSTANDING_BINORMAL_COLOR, linewidth=3.0)
        self.ax.set_xlim(workspace_min[0] - 0.03, workspace_max[0] + 0.03)
        self.ax.set_ylim(workspace_min[1] - 0.03, workspace_max[1] + 0.03)
        self.ax.set_zlim(cfg.PLAT_TOP - 0.01, workspace_max[2] + 0.04)
        self.ax.view_init(elev=28, azim=-135)
        self.fig.canvas.draw_idle()
        self.plt.pause(0.001)


def observe_overlay(points: np.ndarray | None, stage: str = "observe", frustum: dict[str, np.ndarray] | None = None):
    if not cfg.TARGET_OBB_OVERLAY:
        return eval_shapes.make_grasp_overlay(None, None, stage=stage, camera_frustum=frustum)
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
        target_box_center=target["box_center"],
        target_box_axes=target["box_axes"],
        target_box_half=target["box_half"],
        camera_frustum=frustum,
    )


def live_observe_overlay(mujoco, model, data, points_getter, stage: str = "observe"):
    def _overlay():
        points = points_getter()
        frustum = bridge.camera_frustum_world(mujoco, model, data)
        return observe_overlay(points, stage, frustum)

    return _overlay


def freejoint_positions(mujoco, model, data) -> dict[str, np.ndarray]:
    positions = {}
    for joint_id in range(model.njnt):
        if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = model.joint(joint_id).name
        qadr = int(model.jnt_qposadr[joint_id])
        positions[name] = data.qpos[qadr:qadr + 3].copy()
    return positions


def freejoint_pins(mujoco, model, data) -> list[tuple[int, np.ndarray]]:
    pins = []
    for joint_id in range(model.njnt):
        if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        qadr = int(model.jnt_qposadr[joint_id])
        pins.append((qadr, data.qpos[qadr:qadr + 7].copy()))
    return pins


def log_observation_drift(mujoco, model, data, baseline: dict[str, np.ndarray], label: str) -> None:
    if not baseline:
        return
    current = freejoint_positions(mujoco, model, data)
    drift = {
        name: float(np.linalg.norm(current[name][:2] - pos[:2]))
        for name, pos in baseline.items()
        if name in current
    }
    target = drift.get("target_free", 0.0)
    max_name = max(drift, key=drift.get) if drift else "none"
    max_value = drift[max_name] if drift else 0.0
    print_stage(
        "observation drift",
        {
            "view": label,
            "target_xy": target,
            "max_joint": max_name,
            "max_xy": max_value,
        },
    )


def _axis_yaw(axis: np.ndarray) -> float:
    axis = np.asarray(axis, dtype=float)
    return float(np.arctan2(axis[1], axis[0]))


def _unsigned_axis_error(est: float, truth: float) -> float:
    return float(abs((est - truth + np.pi / 2.0) % np.pi - np.pi / 2.0))


def log_obb_error(mujoco, model, data, points: np.ndarray | None, label: str) -> None:
    if points is None or len(points) < 3:
        print_stage("obb error", {"view": label, "points": 0, "status": "too_few_points"})
        return
    try:
        gid = model.geom("target").id
    except Exception:
        return
    overlay = eval_shapes.target_overlay_from_points(points)
    if overlay is None:
        print_stage("obb error", {"view": label, "points": len(points), "status": "no_obb"})
        return
    axes = np.asarray(overlay["box_axes"], dtype=float).reshape(3, 3)
    true_rot = data.geom_xmat[gid].reshape(3, 3)
    obb_yaw = _axis_yaw(axes[:, 0])
    true_yaw = _axis_yaw(true_rot[:, 0])
    err = _unsigned_axis_error(obb_yaw, true_yaw)
    xy = np.asarray(points, dtype=float)[:, :2]
    cov = np.cov((xy - np.median(xy, axis=0)).T)
    vals = np.linalg.eigvalsh(cov)
    ratio = float(max(vals) / max(min(vals), 1e-12)) if np.all(np.isfinite(vals)) else 0.0
    print_stage(
        "obb error",
        {
            "view": label,
            "points": len(points),
            "true_yaw_deg": float(np.rad2deg(true_yaw)),
            "obb_yaw_deg": float(np.rad2deg(obb_yaw)),
            "err_deg": float(np.rad2deg(err)),
            "pca_ratio": ratio,
        },
    )


def active_perceive_target(mujoco, model, data, args, viewer=None, renderer=None, understanding: UnderstandingWindow | None = None):
    qposes = bridge.observation_qposes(model)
    all_points = []
    all_colors = []
    views = []
    current_fused = None
    current_colors = None
    frustums = []
    observation_pins = freejoint_pins(mujoco, model, data) if getattr(args, "pin_observation_objects", False) else None
    drift_baseline = freejoint_positions(mujoco, model, data) if getattr(args, "log_observation_drift", False) else {}

    def fused_points():
        return current_fused

    for index, (name, q) in enumerate(qposes):
        print_stage("observe", {"view": name, "index": f"{index + 1}/{len(qposes)}"})
        overlay = live_observe_overlay(mujoco, model, data, fused_points, "observe")
        if index == 0:
            data.qpos[:6] = q
            data.ctrl[:6] = q
            mujoco.mj_forward(model, data)
            eval_shapes.settle(
                mujoco,
                model,
                data,
                steps=max(args.observe_steps // 2, 1),
                pin=observation_pins,
                viewer=viewer,
                overlay=overlay,
            )
        else:
            eval_shapes.move_to(
                mujoco,
                model,
                data,
                q,
                pin=observation_pins,
                viewer=viewer,
                overlay=overlay,
            )
            eval_shapes.settle(
                mujoco,
                model,
                data,
                steps=max(args.observe_steps // 3, 1),
                pin=observation_pins,
                viewer=viewer,
                overlay=overlay,
            )
        out = bridge.rgbd_target_point_cloud(mujoco, model, data, renderer=renderer)
        points = np.asarray(out["points"], dtype=np.float64)
        colors = np.asarray(out["colors"], dtype=np.float64)
        frustum = bridge.camera_frustum_world(mujoco, model, data)
        frustums.append(frustum)
        views.append({"name": name, "visible_point_count": int(len(points)), "frustum": frustum})
        if len(points):
            all_points.append(points)
            all_colors.append(colors)
        current_fused = np.vstack(all_points) if all_points else None
        current_colors = np.vstack(all_colors) if all_colors else None
        if understanding is not None:
            understanding.update(stage="observe", points=current_fused, colors=current_colors, frustums=frustums)
        if drift_baseline:
            log_observation_drift(mujoco, model, data, drift_baseline, name)
        if getattr(args, "log_obb_error", False):
            log_obb_error(mujoco, model, data, current_fused, name)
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


def perceive_target(mujoco, model, data, args, viewer=None, understanding: UnderstandingWindow | None = None):
    renderer = None
    if args.perception == "rgbd":
        renderer = bridge.WristRgbdRenderer(mujoco, model)
    try:
        return _perceive_target_with_renderer(mujoco, model, data, args, viewer=viewer, renderer=renderer, understanding=understanding)
    finally:
        if renderer is not None:
            renderer.close()


def _perceive_target_with_renderer(mujoco, model, data, args, viewer=None, renderer=None, understanding: UnderstandingWindow | None = None):
    if args.perception == "rgbd":
        if args.observation_mode == "active":
            cloud, target_pose, points, visible, views = active_perceive_target(
                mujoco,
                model,
                data,
                args,
                viewer=viewer,
                renderer=renderer,
                understanding=understanding,
            )
            if visible < args.min_target_points:
                raise RuntimeError(f"only {visible} fused RGB-D target points found; need {args.min_target_points}")
            return cloud, target_pose, points, visible, views
        perceived = bridge.rgbd_target_point_cloud(mujoco, model, data, renderer=renderer)
        points = np.asarray(perceived["points"], dtype=np.float64)
        if len(points) < args.min_target_points:
            raise RuntimeError(f"only {len(points)} RGB-D target points found; need {args.min_target_points}")
        cloud = perceived["cloud"]
        target_pose = np.eye(4, dtype=np.float64)
        target_pose[:3, 3] = np.median(points, axis=0)
        if understanding is not None:
            understanding.update(
                stage="observe",
                points=points,
                colors=np.asarray(perceived.get("colors", np.empty((0, 3))), dtype=float),
                frustums=[bridge.camera_frustum_world(mujoco, model, data)],
            )
        return cloud, target_pose, points, int(len(points)), perceived.get("views", [])

    cloud = bridge.scene_point_cloud(mujoco, model, data, ["target"], args.points_per_geom)
    target_pose = bridge.body_pose(mujoco, model, data, "target_body")
    return cloud, target_pose, None, len(np.asarray(cloud.points)), []


def prepare_gui_gl_env(args) -> None:
    if args.no_gui:
        return
    if os.environ.get("MUJOCO_GL") in (None, "", "egl", "osmesa"):
        os.environ["MUJOCO_GL"] = "glfw"
    if args.gui_glfw_platform != "auto":
        os.environ["GLFW_PLATFORM"] = args.gui_glfw_platform


def launch_live_viewer(mujoco, model, data, args):
    import mujoco.viewer

    viewer_cm = mujoco.viewer.launch_passive(model, data)
    viewer = viewer_cm.__enter__()
    set_default_viewer_camera(mujoco, viewer)
    if args.show_collision:
        viewer.opt.geomgroup[3] = 1
    for _ in range(3):
        if not eval_shapes.sync_viewer(viewer, data=data):
            break
    return viewer_cm, viewer


def graspnet_candidates(graspnet_or_factory, cloud, target_pose: np.ndarray) -> list[np.ndarray]:
    graspnet = graspnet_or_factory() if not hasattr(graspnet_or_factory, "grasp_detection") else graspnet_or_factory
    poses, _, _ = graspnet.grasp_detection(cloud, {"target": target_pose})
    return [np.asarray(pose, dtype=float) for pose in poses]


def privileged_candidate_source(mujoco, model, data, args):
    cloud = bridge.scene_point_cloud(mujoco, model, data, ["target"], args.points_per_geom)
    target_pose = bridge.body_pose(mujoco, model, data, "target_body")
    points = np.asarray(cloud.points, dtype=float)
    return cloud, target_pose, points


def _choice_from_rank(rank: eval_shapes.CandidateRank, score: float) -> CandidateChoice:
    return CandidateChoice(
        index=rank.index,
        pose=rank.pose,
        jaw=rank.jaw,
        engage=rank.engage,
        gripper_rot=rank.gripper_rot,
        approach=rank.approach,
        binormal=rank.binormal,
        pose_mode=rank.pose_mode,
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
        path_proxy_hits=rank.path_proxy_hits,
        path_proxy_min_dist=rank.path_proxy_min_dist,
        path_proxy_penalty=rank.path_proxy_penalty,
        micro_inward_offset=rank.micro_inward_offset,
        micro_z_offset=rank.micro_z_offset,
    )


def score_candidate(
    mujoco,
    model,
    data,
    pose: np.ndarray,
    target_points: np.ndarray | None,
    perception: str,
    index: int,
    rank_stability: bool = True,
    pose_mode: str | None = None,
) -> CandidateChoice | None:
    rank = eval_shapes.score_candidate_for_stability(
        mujoco, model, data, pose, target_points, perception, index, pose_mode=pose_mode
    )
    if rank is None:
        return None
    score = rank.score if rank_stability else rank.base_score + cfg.CANDIDATE_ORDER_WEIGHT * index
    return _choice_from_rank(rank, float(score))


def select_best_candidate(mujoco, model, data, poses: list[np.ndarray], target_points: np.ndarray | None, args) -> CandidateChoice:
    limit = len(poses) if args.search_candidates <= 0 else min(args.search_candidates, len(poses))
    choices = []
    for index, pose in enumerate(poses[:limit]):
        choice = score_candidate(
            mujoco, model, data, pose, target_points, args.perception, index, args.rank_candidates, args.pose_mode
        )
        if choice is not None:
            choices.append(choice)
    if not choices:
        raise RuntimeError("no candidate has a usable horizontal jaw axis")

    feasible = [choice for choice in choices if choice.feasible]
    pool = feasible or choices
    return min(pool, key=lambda choice: choice.score)


def candidate_choices(
    mujoco,
    model,
    data,
    poses: list[np.ndarray],
    target_points: np.ndarray | None,
    args,
    *,
    perception_mode: str | None = None,
) -> list[CandidateChoice]:
    mode = str(perception_mode or args.perception)
    ranks = eval_shapes.rank_grasp_candidates(
        mujoco,
        model,
        data,
        poses,
        target_points,
        mode,
        args.search_candidates,
        pose_mode=args.pose_mode,
    )
    choices = []
    for rank in ranks:
        score = rank.score if args.rank_candidates else rank.base_score + cfg.CANDIDATE_ORDER_WEIGHT * rank.index
        choices.append(_choice_from_rank(rank, float(score)))
    if not choices:
        raise RuntimeError("no candidate has a usable horizontal jaw axis")
    return sorted(choices, key=lambda choice: (not choice.feasible, choice.score))


def select_candidate_with_physics(mujoco, model, data, poses: list[np.ndarray], target_points: np.ndarray | None, args) -> CandidateChoice:
    ranked = candidate_choices(mujoco, model, data, poses, target_points, args)
    if args.selection_mode == "ik":
        return ranked[0]

    fallback = ranked[0]
    qpos0 = data.qpos.copy()
    qvel0 = data.qvel.copy()
    ctrl0 = data.ctrl.copy()
    for choice in ranked:
        print_stage("probe candidate", {"candidate": choice.index, "score": choice.score})
        data.qpos[:] = qpos0
        data.qvel[:] = qvel0
        data.ctrl[:] = ctrl0
        mujoco.mj_forward(model, data)
        ok, info = eval_shapes._attempt_candidate_live(
            mujoco,
            model,
            data,
            choice.pose,
            target_points=target_points,
            perception_mode=args.perception,
            preferred_jaw=choice.jaw,
            preferred_engage=choice.engage,
            preferred_gripper_rot=choice.gripper_rot,
            pose_mode=args.pose_mode,
            hold_seconds=0.0,
            latch_grasp=args.latch_grasp,
            pin_execution_target=args.pin_execution_target,
        )
        data.qpos[:] = qpos0
        data.qvel[:] = qvel0
        data.ctrl[:] = ctrl0
        mujoco.mj_forward(model, data)
        print_stage(
            "probe result",
            {
                "candidate": choice.index,
                "success": ok,
                "reason": info.get("reason"),
                "contacts": info.get("target_finger_contacts"),
                "fixed_pad": info.get("target_fixed_pad_contacts"),
                "moving_pad": info.get("target_moving_pad_contacts"),
                "pregrasp_xy": info.get("pregrasp_target_xy", 0.0),
                "descend_xy": info.get("descend_target_xy", 0.0),
            },
        )
        if ok:
            return choice
    print_stage("probe fallback", {"candidate": fallback.index, "reason": "no stable probe found"})
    data.qpos[:] = qpos0
    data.qvel[:] = qvel0
    data.ctrl[:] = ctrl0
    mujoco.mj_forward(model, data)
    return fallback


def overlay_context(
    shape: str,
    args,
    visible_points: int,
    candidate_count: int,
    choice: CandidateChoice,
    points: np.ndarray | None,
    cloud,
    views: list[dict[str, object]],
    privileged_choice: CandidateChoice | None = None,
) -> dict[str, object]:
    target_points = points if points is not None else np.asarray(cloud.points)
    target = eval_shapes.target_overlay_from_points(target_points) if cfg.TARGET_OBB_OVERLAY else None
    context: dict[str, object] = {
        "status_lines": [
            f"shape: {shape}",
            f"perception: {args.perception}",
            f"observation: {args.observation_mode}",
            f"visible RGB-D points: {visible_points}",
            f"generated candidates: {candidate_count}",
            f"selected candidate: {choice.index}",
            f"selection: {args.selection_mode}",
            f"pose mode: {args.pose_mode}",
            f"pin observation: {args.pin_observation_objects}",
            f"pin execution: {args.pin_execution_target}",
            f"IK score: {choice.score:.5f}",
            f"center penalty: {choice.center_penalty:.4f}",
            f"pad proxy: {choice.pad_proxy_contacts_fixed}/{choice.pad_proxy_contacts_moving}, penalty {choice.pad_proxy_penalty:.4f}",
            f"path proxy: hits {choice.path_proxy_hits}, min {choice.path_proxy_min_dist:.4f}, penalty {choice.path_proxy_penalty:.4f}",
            f"micro offset: inward {choice.micro_inward_offset:.3f}, z {choice.micro_z_offset:.3f}",
            f"column-like: {choice.pad_proxy_column_like}, entry penalty {choice.pad_proxy_entry_penalty:.4f}",
            "views: " + ", ".join(f"{view['name']}={view['visible_point_count']}" for view in views),
        ]
    }
    if privileged_choice is not None:
        context["status_lines"].append(
            f"privileged best: {privileged_choice.index}, score {privileged_choice.score:.5f}"
        )
        context["candidate_poses"] = [
            {
                "index": privileged_choice.index,
                "pose": privileged_choice.pose,
                "score": privileged_choice.score,
                "feasible": privileged_choice.feasible,
                "source": "privileged",
                "draw_axes": True,
            }
        ]
    if target is not None:
        context["target_center"] = target["center"]
        context["target_extent"] = target["extent"]
        context["target_box_min"] = target["box_min"]
        context["target_box_max"] = target["box_max"]
        context["target_box_center"] = target["box_center"]
        context["target_box_axes"] = target["box_axes"]
        context["target_box_half"] = target["box_half"]
    if choice.approach is not None:
        context["approach"] = choice.approach
    if choice.binormal is not None:
        context["binormal"] = choice.binormal
    if choice.gripper_rot is not None:
        context["gripper_rot"] = choice.gripper_rot
    return context


def view_frustums(mujoco, model, data, views: list[dict[str, object]]) -> list[dict[str, np.ndarray]]:
    frustums = [view["frustum"] for view in views if isinstance(view.get("frustum"), dict)]
    if frustums:
        return frustums
    return [bridge.camera_frustum_world(mujoco, model, data)]


def candidate_view_items(choices: list[CandidateChoice], args, *, source: str = "rgbd") -> list[dict[str, object]]:
    limit = len(choices) if args.candidate_display_limit <= 0 else min(args.candidate_display_limit, len(choices))
    axis_limit = max(0, int(args.candidate_axis_limit))
    items = []
    for display_index, choice in enumerate(choices[:limit]):
        items.append(
            {
                "index": choice.index,
                "pose": choice.pose,
                "score": choice.score,
                "feasible": choice.feasible,
                "source": source,
                "draw_axes": display_index < axis_limit,
            }
        )
    return items


def candidate_view_items_from_poses(poses: list[np.ndarray], args, *, source: str = "rgbd") -> list[dict[str, object]]:
    limit = len(poses) if args.candidate_display_limit <= 0 else min(args.candidate_display_limit, len(poses))
    axis_limit = max(0, int(args.candidate_axis_limit))
    items = []
    for display_index, pose in enumerate(poses[:limit]):
        items.append(
            {
                "index": display_index,
                "pose": np.asarray(pose, dtype=float),
                "score": None,
                "feasible": False,
                "source": source,
                "draw_axes": display_index < axis_limit,
            }
        )
    return items


def candidate_view_overlay(
    points: np.ndarray | None,
    choices: list[CandidateChoice] | None,
    args,
    *,
    poses: list[np.ndarray] | None = None,
    privileged_choices: list[CandidateChoice] | None = None,
    privileged_poses: list[np.ndarray] | None = None,
    stage: str = "candidate view",
    frustum: dict[str, np.ndarray] | None = None,
):
    target = eval_shapes.target_overlay_from_points(points) if points is not None and cfg.TARGET_OBB_OVERLAY else None
    if choices is not None:
        items = candidate_view_items(choices, args, source="rgbd")
        total = len(choices)
        rgbd_displayed = len(items)
        feasible_count = sum(1 for choice in choices if choice.feasible)
        feasible_line = f"feasible: {feasible_count}/{total}"
    else:
        raw_poses = list(poses or [])
        items = candidate_view_items_from_poses(raw_poses, args, source="rgbd")
        total = len(raw_poses)
        rgbd_displayed = len(items)
        feasible_line = "feasible: not ranked"
    if privileged_choices is not None:
        privileged_items = candidate_view_items(privileged_choices, args, source="privileged")
        items.extend(privileged_items)
        feasible_priv = sum(1 for choice in privileged_choices if choice.feasible)
        privileged_line = f"privileged feasible: {feasible_priv}/{len(privileged_choices)}"
    elif privileged_poses is not None:
        privileged_items = candidate_view_items_from_poses(list(privileged_poses), args, source="privileged")
        items.extend(privileged_items)
        privileged_line = f"privileged displayed: {len(privileged_items)}/{len(privileged_poses)}"
    else:
        privileged_line = "privileged: off"
    status_lines = [
        "mode: candidate view only",
        f"rgbd displayed: {rgbd_displayed}/{total}",
        f"total drawn: {len(items)}",
        f"axes per source: {max(0, int(args.candidate_axis_limit))}",
        f"rgbd {feasible_line}",
        privileged_line,
        "execution: disabled",
    ]
    return eval_shapes.make_grasp_overlay(
        None,
        None,
        stage=stage,
        candidate_poses=items,
        target_center=None if target is None else target["center"],
        target_extent=None if target is None else target["extent"],
        target_box_min=None if target is None else target["box_min"],
        target_box_max=None if target is None else target["box_max"],
        target_box_center=None if target is None else target["box_center"],
        target_box_axes=None if target is None else target["box_axes"],
        target_box_half=None if target is None else target["box_half"],
        camera_frustum=frustum,
        status_lines=status_lines,
    )


def hold_candidate_view(mujoco, viewer, data, overlay, hold_seconds: float) -> None:
    if viewer is None:
        return
    if hold_seconds and hold_seconds > 0:
        end = time.time() + float(hold_seconds)
        while time.time() < end and eval_shapes.sync_viewer(viewer, mujoco, overlay, data):
            pass
        return
    while eval_shapes.sync_viewer(viewer, mujoco, overlay, data):
        time.sleep(0.03)


def _axis_angle_deg(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-9 or nb < 1e-9:
        return None
    dot = float(np.clip(abs((va @ vb) / (na * nb)), -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))


def print_candidate_comparison(actual: CandidateChoice, privileged: CandidateChoice | None) -> None:
    if privileged is None:
        print("privileged comparison: unavailable")
        return
    center_delta = float(np.linalg.norm(np.asarray(actual.pose[:3], dtype=float) - np.asarray(privileged.pose[:3], dtype=float)))
    engage_delta = float(np.linalg.norm(np.asarray(actual.engage, dtype=float) - np.asarray(privileged.engage, dtype=float)))
    jaw_angle = _axis_angle_deg(actual.jaw, privileged.jaw)
    approach_angle = _axis_angle_deg(actual.approach, privileged.approach)
    print(
        "candidate comparison: "
        f"rgbd_index={actual.index}, privileged_index={privileged.index}, "
        f"center_delta={center_delta:.4f}m, engage_delta={engage_delta:.4f}m, "
        f"jaw_angle={jaw_angle if jaw_angle is not None else float('nan'):.2f}deg, "
        f"approach_angle={approach_angle if approach_angle is not None else float('nan'):.2f}deg"
    )
    print(
        "privileged selected "
        f"candidate={privileged.index}, feasible={privileged.feasible}, score={privileged.score:.5f}, "
        f"engage={np.round(privileged.engage, 4).tolist()}, jaw={np.round(privileged.jaw, 4).tolist()}, "
        f"pre_err={privileged.pre_err:.4f}, grasp_err={privileged.grasp_err:.4f}"
    )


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


def trial_seed(args, trial_index: int) -> int:
    return int(args.base_seed + trial_index)


def apply_target_position_preset(args) -> None:
    preset = getattr(args, "target_position_preset", "none")
    if preset == "none":
        return
    y_by_preset = {
        "center": 0.0,
        "left-edge": 0.135,
        "right-edge": -0.135,
    }
    y = float(y_by_preset[preset])
    args.randomize_target_pose = True
    args.target_x_range = (0.30, 0.30)
    args.target_y_range = (y, y)


def make_trial_xml(shape: str, args, trial_index: int) -> tuple[Path, dict[str, object]]:
    seed = trial_seed(args, trial_index)
    rng = np.random.default_rng(seed)
    trial_setup = eval_shapes.sample_trial_setup(args, eval_shapes.SHAPES[shape], rng)
    randomized = bool(args.randomize_target_pose or args.randomize_physics)
    xml_stem = f"{shape}_gui_trial{trial_index + 1:03d}" if randomized or args.trials > 1 else shape
    xml_path = eval_shapes.make_shape_xml(
        shape,
        eval_shapes.SHAPES[shape],
        SCRIPT_DIR / "model",
        trial_setup=trial_setup,
        xml_stem=xml_stem,
    )
    return xml_path, trial_setup


def run_trial(mujoco, Graspnet, shape: str, args, trial_index: int) -> bool:
    xml_path, trial_setup = make_trial_xml(shape, args, trial_index)
    print_stage(
        "trial setup",
        {
            "trial": f"{trial_index + 1}/{args.trials}",
            "shape": shape,
            "seed": trial_seed(args, trial_index),
            "x": float(trial_setup["target_x"]),
            "y": float(trial_setup["target_y"]),
            "yaw_deg": float(trial_setup.get("target_yaw_deg", 0.0)),
        },
    )

    old_cwd = Path.cwd()
    try:
        os.chdir(xml_path.parent)
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)
        settle_home(mujoco, model, data)
    finally:
        os.chdir(old_cwd)

    print_stage("observe", {"trial": f"{trial_index + 1}/{args.trials}", "shape": shape, "perception": args.perception})
    viewer_cm = None
    viewer = None
    understanding = None
    target_points = None
    if not args.no_gui:
        if args.understanding_window:
            understanding = UnderstandingWindow(enabled=True)
            if understanding.enabled:
                understanding.update(stage="init")
        viewer_cm, viewer = launch_live_viewer(mujoco, model, data, args)

    try:
        cloud, target_pose, target_points, visible_points, views = perceive_target(
            mujoco,
            model,
            data,
            args,
            viewer=viewer,
            understanding=understanding,
        )
        if viewer is not None:
            eval_shapes.sync_viewer(
                viewer,
                mujoco,
                lambda: observe_overlay(target_points, "compute candidates", bridge.camera_frustum_world(mujoco, model, data)),
                data,
        )
        print_stage("compute candidates", {"trial": f"{trial_index + 1}/{args.trials}", "visible_points": visible_points})
        graspnet = Graspnet()
        poses = graspnet_candidates(graspnet, cloud, target_pose)
        if not poses:
            raise RuntimeError("GraspNet produced no candidates")
        privileged_poses = None
        privileged_points = None
        if args.compare_privileged_candidates:
            print_stage("compute privileged candidates", {"trial": f"{trial_index + 1}/{args.trials}"})
            privileged_cloud, privileged_target_pose, privileged_points = privileged_candidate_source(mujoco, model, data, args)
            privileged_poses = graspnet_candidates(graspnet, privileged_cloud, privileged_target_pose)
            print_stage(
                "privileged candidates",
                {
                    "trial": f"{trial_index + 1}/{args.trials}",
                    "generated": len(privileged_poses),
                    "points": len(privileged_points),
                },
            )
        if args.candidate_view_only:
            rgbd_choices = candidate_choices(mujoco, model, data, poses, target_points, args, perception_mode=args.perception)
            privileged_choices = None
            if args.compare_privileged_candidates and privileged_poses is not None:
                privileged_choices = candidate_choices(
                    mujoco,
                    model,
                    data,
                    privileged_poses,
                    privileged_points,
                    args,
                    perception_mode="privileged",
                )
                print_candidate_comparison(rgbd_choices[0], privileged_choices[0] if privileged_choices else None)
            print_stage(
                "candidate view",
                {
                    "trial": f"{trial_index + 1}/{args.trials}",
                    "generated_candidates": len(poses),
                    "privileged_candidates": 0 if privileged_poses is None else len(privileged_poses),
                    "display_limit": args.candidate_display_limit,
                    "axis_limit": args.candidate_axis_limit,
                },
            )
            overlay = candidate_view_overlay(
                target_points,
                None,
                args,
                poses=poses,
                privileged_poses=privileged_poses,
                stage="candidate view",
                frustum=bridge.camera_frustum_world(mujoco, model, data),
            )
            if understanding is not None:
                colors = np.asarray(cloud.colors, dtype=float) if hasattr(cloud, "colors") else None
                understanding.update(
                    stage="candidate view",
                    points=target_points,
                    colors=colors,
                    frustums=view_frustums(mujoco, model, data, views),
                )
            print(f"trial={trial_index + 1}/{args.trials}, shape={shape}")
            print(f"perception={args.perception}, visible_points={visible_points}, generated_candidates={len(poses)}")
            print(
                "candidate-view-only: "
                f"displayed={len(overlay.get('candidate_poses', []))}, "
                f"axes={min(len(overlay.get('candidate_poses', [])), max(0, int(args.candidate_axis_limit)))}, "
                "execution=disabled"
            )
            hold_candidate_view(mujoco, viewer, data, overlay, args.candidate_view_hold_seconds)
            ok = True
            info = {"reason": "candidate_view_only", "target_finger_contacts": None}
            return True

        print_stage(
            "select best",
            {
                "trial": f"{trial_index + 1}/{args.trials}",
                "generated_candidates": len(poses),
                "search_candidates": args.search_candidates,
            },
        )
        choice = select_candidate_with_physics(mujoco, model, data, poses, target_points, args)
        privileged_choice = None
        if args.compare_privileged_candidates and privileged_poses is not None:
            privileged_choices = candidate_choices(
                mujoco,
                model,
                data,
                privileged_poses,
                privileged_points,
                args,
                perception_mode="privileged",
            )
            privileged_choice = privileged_choices[0] if privileged_choices else None
            print_candidate_comparison(choice, privileged_choice)
        if understanding is not None:
            colors = np.asarray(cloud.colors, dtype=float) if hasattr(cloud, "colors") else None
            understanding.update(
                stage="select best",
                points=target_points,
                colors=colors,
                frustums=view_frustums(mujoco, model, data, views),
                choice=choice,
            )
        print(f"trial={trial_index + 1}/{args.trials}, shape={shape}")
        print(f"perception={args.perception}, visible_points={visible_points}, generated_candidates={len(poses)}")
        print(
            "selected "
            f"candidate={choice.index}, feasible={choice.feasible}, score={choice.score:.5f}, "
            f"pose_mode={choice.pose_mode}, "
            f"base={choice.base_score:.5f}, center_penalty={choice.center_penalty:.4f}, "
            f"pad_proxy={choice.pad_proxy_contacts_fixed}/{choice.pad_proxy_contacts_moving}, "
            f"pad_penalty={choice.pad_proxy_penalty:.4f}, "
            f"path_hits={choice.path_proxy_hits}, path_penalty={choice.path_proxy_penalty:.4f}, "
            f"entry_penalty={choice.pad_proxy_entry_penalty:.4f}, "
            f"engage={np.round(choice.engage, 4).tolist()}, jaw={np.round(choice.jaw, 4).tolist()}, "
            f"pre_err={choice.pre_err:.4f}, grasp_err={choice.grasp_err:.4f}"
        )

        context = (
            overlay_context(
                shape,
                args,
                visible_points,
                len(poses),
                choice,
                target_points,
                cloud,
                views,
                privileged_choice=privileged_choice,
            )
            if args.enhanced_gui
            else None
        )
        if context is not None:
            context["status_lines"] = [f"trial: {trial_index + 1}/{args.trials}", *context["status_lines"]]

        def status_callback(stage: str, fields: dict[str, object] | None = None) -> None:
            tagged = {"trial": f"{trial_index + 1}/{args.trials}"}
            if fields:
                tagged.update(fields)
            print_stage(stage, tagged)
            if understanding is not None:
                colors = np.asarray(cloud.colors, dtype=float) if hasattr(cloud, "colors") else None
                understanding.update(
                    stage=stage,
                    points=target_points,
                    colors=colors,
                    frustums=view_frustums(mujoco, model, data, views),
                    choice=choice,
                )

        if viewer is not None:
            ok, info = eval_shapes._attempt_candidate_live(
                mujoco,
                model,
                data,
                choice.pose,
                target_points=target_points,
                perception_mode=args.perception,
                preferred_jaw=choice.jaw,
                preferred_engage=choice.engage,
                preferred_gripper_rot=choice.gripper_rot,
                pose_mode=args.pose_mode,
                overlay_context=context,
                status_callback=status_callback if args.enhanced_gui else None,
                viewer=viewer,
                hold_seconds=args.hold_seconds,
                latch_grasp=args.latch_grasp,
                pin_execution_target=args.pin_execution_target,
            )
        else:
            ok, info = eval_shapes._attempt_candidate_live(
                mujoco,
                model,
                data,
                choice.pose,
                target_points=target_points,
                perception_mode=args.perception,
                preferred_jaw=choice.jaw,
                preferred_engage=choice.engage,
                preferred_gripper_rot=choice.gripper_rot,
                pose_mode=args.pose_mode,
                overlay_context=context,
                status_callback=status_callback if args.enhanced_gui else None,
                hold_seconds=args.hold_seconds,
                latch_grasp=args.latch_grasp,
                pin_execution_target=args.pin_execution_target,
            )
    finally:
        if viewer_cm is not None:
            viewer_cm.__exit__(None, None, None)
        if understanding is not None:
            understanding.close()

    print(
        f"trial={trial_index + 1}/{args.trials}, success={ok}, "
        f"reason={info.get('reason')}, contacts={info.get('target_finger_contacts')}, "
        f"fixed_pad={info.get('target_fixed_pad_contacts')}, "
        f"moving_pad={info.get('target_moving_pad_contacts')}"
    )
    return bool(ok)


def test_understanding_window() -> int:
    window = UnderstandingWindow(enabled=True)
    if not window.enabled:
        return 1
    xs = np.linspace(0.25, 0.35, 24)
    ys = np.linspace(-0.055, 0.055, 20)
    xx, yy = np.meshgrid(xs, ys)
    zz = cfg.PLAT_TOP + 0.025 + 0.010 * np.sin((xx - 0.30) * 70.0) * np.cos(yy * 60.0)
    points = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    colors = np.repeat(np.array([[0.90, 0.10, 0.85]], dtype=float), len(points), axis=0)
    frustum = {
        "origin": np.array([0.22, -0.12, 0.17], dtype=float),
        "corners": np.array(
            [
                [0.26, -0.06, 0.06],
                [0.36, -0.06, 0.06],
                [0.36, 0.06, 0.06],
                [0.26, 0.06, 0.06],
            ],
            dtype=float,
        ),
    }
    window.update(stage="test", points=points, colors=colors, frustums=[frustum])
    print("[understanding] test window will stay open for 8 seconds", flush=True)
    window.spin(8.0)
    window.close()
    return 0


def main() -> int:
    parser = make_runtime_parser()
    args = parser.parse_args()
    args.graspnet_root = args.graspnet_root.resolve()
    args.graspnet_checkpoint = args.graspnet_checkpoint.resolve()
    if args.gui_glfw_platform != "auto":
        os.environ["GLFW_PLATFORM"] = args.gui_glfw_platform
    if args.test_understanding_window:
        return test_understanding_window()
    if args.robust_randomization:
        args.randomize_target_pose = True
        args.randomize_physics = True
    apply_target_position_preset(args)
    if args.trials < 1:
        raise SystemExit("--trials must be >= 1")
    cfg.TARGET_VOLUME_GUIDES_EXECUTION = bool(args.use_target_obb)
    cfg.TARGET_OBB_OVERLAY = bool(args.use_target_obb)
    if args.seed is None:
        args.base_seed = random.SystemRandom().randrange(1, 2**31)
    else:
        args.base_seed = int(args.seed)
    eval_shapes.apply_runtime_params(args)
    prepare_gui_gl_env(args)

    np.random.seed(args.base_seed)

    shape = choose_shape(args)
    mujoco = bridge.require_mujoco()
    _, Graspnet = bridge.load_graspnet(args.graspnet_root, args.graspnet_checkpoint)

    print_stage(
        "demo start",
        {
            "shape": shape,
            "trials": args.trials,
            "base_seed": args.base_seed,
            "random_pose": args.randomize_target_pose,
            "random_physics": args.randomize_physics,
            "pose_mode": args.pose_mode,
            "position": args.target_position_preset,
            "pin_observation": args.pin_observation_objects,
            "pin_execution": args.pin_execution_target,
        },
    )
    results = []
    for trial_index in range(args.trials):
        ok = run_trial(mujoco, Graspnet, shape, args, trial_index)
        results.append(ok)
    successes = sum(1 for ok in results if ok)
    print_stage("demo summary", {"successes": successes, "trials": args.trials, "rate": successes / args.trials})
    if args.trials == 1:
        return 0 if results[0] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
