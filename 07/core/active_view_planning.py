"""Observation-limited next-best-view planning for easy-task scenes.

Inputs:
    Fused wrist RGB-D point clouds, target-completion metadata, visible clutter
    AABBs, and the robot kinematic model.

Outputs:
    Ranked dynamic observation qposes and uncertainty/debug records. The module
    does not read simulator object body poses or qpos for object truth; it only
    uses MuJoCo to evaluate robot camera frustum coverage for a candidate qpose.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np

import config as cfg
import clutter_perception
import robot_observation
from observed_occupancy import build_occupancy


FACE_SPECS = (
    ("x_min", 0, -1.0),
    ("x_max", 0, 1.0),
    ("y_min", 1, -1.0),
    ("y_max", 1, 1.0),
    ("z_min", 2, -1.0),
    ("z_max", 2, 1.0),
)


def set_robot_only_state(mujoco, model, scratch, qpose: np.ndarray) -> None:
    """Apply only robot joints to scratch data used by view planning.

    输入 / Input:
        Fresh/scratch ``MjData`` and a six-joint robot command.

    输出 / Output:
        Updated robot FK. Live free-joint object poses are never copied into
        planner scratch state.
        更新机器人 FK；不会把实时物体自由关节状态复制到规划器。

    English contract / 英文契约:
        Purpose: ``set_robot_only_state`` implements the set robot only state step.
        Inputs: ``mujoco``, ``model``, ``scratch``, ``qpose``.
        Output: Returns ``None``.
        Flow: directly calls ``np.asarray(qpose, dtype=np.float64).reshape``, ``np.asarray``, ``min``, ``len``, ``mujoco.mj_forward``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``set_robot_only_state`` 实现`set``robot``only``state`步骤。
        输入：``mujoco``、``model``、``scratch``、``qpose``。
        输出：返回 ``None``。
        流程：直接调用 ``np.asarray(qpose, dtype=np.float64).reshape``、``np.asarray``、``min``、``len``、``mujoco.mj_forward``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    q = np.asarray(qpose, dtype=np.float64).reshape(-1)
    nq = min(6, model.nq, len(q))
    nu = min(6, model.nu, len(q))
    scratch.qpos[:nq] = q[:nq]
    if nu:
        scratch.ctrl[:nu] = q[:nu]
    scratch.qvel[:] = 0.0
    mujoco.mj_forward(model, scratch)


@dataclass(frozen=True)
class ActiveViewCandidate:
    """One robot-generated scan candidate.

    Inputs:
        qpos: six-joint robot command for the wrist-camera scan.
        score/gain fields: planner ranking evidence derived from visible
            point-cloud gaps, frustum coverage, and blocker direction.

    Output:
        The easy-task runner moves to qpos and takes one RGB-D scan.
    """

    name: str
    qpos: np.ndarray
    score: float
    expected_gain: float
    face: str
    reason: str
    workspace_gain: float
    occlusion_gain: float
    repeat_penalty: float
    frustum_target_overlap: float
    frustum_boundary_overlap: float
    visibility_score: float
    target_surface_frustum_ratio: float
    line_of_sight_score: float
    expected_visible_surface_ratio: float
    occluded_sample_ratio: float
    path_safety_overlap: float
    occluding_blockers: tuple[str, ...]
    occlusion_geometry: str
    blocker_name: str = ""
    hypothesis_cells: int = 0
    shadow_priority_rank: int = 0
    within_blocker_score: float = 0.0

    def to_json(self) -> dict[str, object]:
        """Implement the module's to json operation.

        实现本模块的`to``json`功能。

        English contract / 英文契约:
            Purpose: ``ActiveViewCandidate.to_json`` implements the to json step.
            Inputs: ``self``.
            Output: Returns ``dict[str, object]``.
            Flow: directly calls ``asdict``, ``np.round(self.qpos, 5).tolist``, ``np.round``; contains 0 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``ActiveViewCandidate.to_json`` 实现`to``json`步骤。
            输入：``self``。
            输出：返回 ``dict[str, object]``。
            流程：直接调用 ``asdict``、``np.round(self.qpos, 5).tolist``、``np.round``；包含 0 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """
        item = asdict(self)
        item["qpos"] = np.round(self.qpos, 5).tolist()
        return item


@dataclass(frozen=True)
class BlockerGeometryViewCandidate:
    """One observation-derived view for refining a selected blocker.

    Inputs / 输入:
        ``qpos`` is a six-joint wrist-camera pose solved from the blocker's
        observed occupancy. ``camera_position`` and ``look_at`` are retained for
        audit only.
        ``qpos`` 是由障碍观测占用求解的六关节相机位姿；相机位置和
        视线目标仅用于审计。

    Output / 输出:
        A candidate that still requires the shared whole-arm/pad route checker
        before execution. / 执行前仍必须通过共享的整机械臂和 pad 路线检查。
    """

    name: str
    qpos: np.ndarray
    camera_position: np.ndarray
    look_at: np.ndarray
    position_error: float
    angular_error: float
    angular_novelty: float

    def to_json(self) -> dict[str, object]:
        """Return a JSON-safe planning audit. / 返回可写入 JSON 的规划审计。"""

        return {
            "name": self.name,
            "qpos": np.round(self.qpos, 5).tolist(),
            "camera_position": np.round(self.camera_position, 5).tolist(),
            "look_at": np.round(self.look_at, 5).tolist(),
            "position_error": float(self.position_error),
            "angular_error": float(self.angular_error),
            "angular_novelty": float(self.angular_novelty),
        }


def _completion_bounds(scan: dict[str, object], points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Implement the module's completion bounds operation.

    实现本模块的`completion``bounds`功能。

    English contract / 英文契约:
        Purpose: ``_completion_bounds`` implements the completion bounds step.
        Inputs: ``scan``, ``points``.
        Output: Returns ``tuple[np.ndarray, np.ndarray] | None``.
        Flow: directly calls ``scan.get``, ``isinstance``, ``completion.get``, ``np.asarray``, ``len``, ``points.min``; contains 3 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_completion_bounds`` 实现`completion``bounds`步骤。
        输入：``scan``、``points``。
        输出：返回 ``tuple[np.ndarray, np.ndarray] | None``。
        流程：直接调用 ``scan.get``、``isinstance``、``completion.get``、``np.asarray``、``len``、``points.min``；包含 3 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    completion = scan.get("target_completion", {})
    if isinstance(completion, dict) and completion.get("enabled"):
        try:
            return (
                np.asarray(completion["estimated_mins"], dtype=np.float64),
                np.asarray(completion["estimated_maxs"], dtype=np.float64),
            )
        except (KeyError, TypeError, ValueError):
            pass
    if len(points) < 3:
        return None
    return points.min(axis=0), points.max(axis=0)


def _face_coverage(points: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> list[dict[str, object]]:
    """Implement the module's face coverage operation.

    实现本模块的`face``coverage`功能。

    English contract / 英文契约:
        Purpose: ``_face_coverage`` implements the face coverage step.
        Inputs: ``points``, ``mins``, ``maxs``.
        Output: Returns ``list[dict[str, object]]``.
        Flow: directly calls ``np.maximum``, ``max``, ``float``, ``len``, ``np.abs``, ``int``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_face_coverage`` 实现`face``coverage`步骤。
        输入：``points``、``mins``、``maxs``。
        输出：返回 ``list[dict[str, object]]``。
        流程：直接调用 ``np.maximum``、``max``、``float``、``len``、``np.abs``、``int``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    extent = np.maximum(maxs - mins, 1e-6)
    expected_per_face = max(
        float(cfg.ACTIVE_VIEW_MIN_FACE_POINTS),
        float(len(points)) / 6.0 * float(cfg.ACTIVE_VIEW_FACE_MIN_COVERAGE),
    )
    records: list[dict[str, object]] = []
    for name, axis, sign in FACE_SPECS:
        face_value = maxs[axis] if sign > 0.0 else mins[axis]
        tol = max(0.004, 0.18 * float(extent[axis]))
        near = np.abs(points[:, axis] - face_value) <= tol
        count = int(np.count_nonzero(near))
        coverage = float(min(1.0, count / expected_per_face))
        normal = np.zeros(3, dtype=np.float64)
        normal[axis] = sign
        records.append(
            {
                "name": name,
                "axis": axis,
                "sign": sign,
                "normal": normal,
                "points": count,
                "coverage": coverage,
                "unknown": float(1.0 - coverage),
            }
        )
    return records


def target_surface_uncertainty(scan: dict[str, object]) -> dict[str, object]:
    """Estimate which completed target surfaces still lack observed points.

    Inputs:
        scan: merged scan dict from clutter_perception plus target completion.

    Output:
        JSON-like uncertainty summary. `unknown_surface_ratio` is high when the
        symmetric completed target has faces with little visible point support.

    English contract / 英文契约:
        Purpose: ``target_surface_uncertainty`` implements the target surface uncertainty step.
        Inputs: ``scan``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``np.asarray``, ``scan.get``, ``np.empty``, ``_completion_bounds``, ``len``, ``_face_coverage``; contains 3 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``target_surface_uncertainty`` 实现目标`surface``uncertainty`步骤。
        输入：``scan``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``np.asarray``、``scan.get``、``np.empty``、``_completion_bounds``、``len``、``_face_coverage``；包含 3 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    points = np.asarray(scan.get("target_points", np.empty((0, 3))), dtype=np.float64)
    bounds = _completion_bounds(scan, points)
    if bounds is None or len(points) < 3:
        return {
            "enabled": False,
            "reason": "target_cloud_too_small",
            "unknown_surface_ratio": 1.0,
            "faces": [],
            "unknown_faces": [],
            "target_center": None,
            "occluded_by": "",
        }

    mins, maxs = bounds
    faces = _face_coverage(points, mins, maxs)
    unknown_faces = sorted(
        [face for face in faces if float(face["unknown"]) > 0.0],
        key=lambda item: float(item["unknown"]),
        reverse=True,
    )
    unknown_ratio = float(np.mean([float(face["unknown"]) for face in faces]))
    center = (mins + maxs) / 2.0

    occluded_by = ""
    occlusion_distance = float("inf")
    for item in scan.get("clutter", []) or []:
        clutter_center = np.asarray(item.center, dtype=np.float64)
        dist = float(np.linalg.norm(clutter_center[:2] - center[:2]))
        if dist < occlusion_distance:
            occlusion_distance = dist
            occluded_by = str(item.name)

    return {
        "enabled": True,
        "estimated_mins": mins.tolist(),
        "estimated_maxs": maxs.tolist(),
        "target_center": center.tolist(),
        "unknown_surface_ratio": unknown_ratio,
        "faces": [
            {
                "name": str(face["name"]),
                "points": int(face["points"]),
                "coverage": float(face["coverage"]),
                "unknown": float(face["unknown"]),
            }
            for face in faces
        ],
        "unknown_faces": [str(face["name"]) for face in unknown_faces],
        "occluded_by": occluded_by,
        "occlusion_distance": occlusion_distance if np.isfinite(occlusion_distance) else None,
    }


def _candidate_directions(scan: dict[str, object], uncertainty: dict[str, object]) -> list[tuple[str, np.ndarray, float]]:
    """Implement the module's candidate directions operation.

    实现本模块的候选`directions`功能。

    English contract / 英文契约:
        Purpose: ``_candidate_directions`` implements the candidate directions step.
        Inputs: ``scan``, ``uncertainty``.
        Output: Returns ``list[tuple[str, np.ndarray, float]]``.
        Flow: directly calls ``str``, ``_face_coverage``, ``np.asarray``, ``scan.get``, ``np.empty``, ``uncertainty.get``; contains 9 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_candidate_directions`` 实现候选`directions`步骤。
        输入：``scan``、``uncertainty``。
        输出：返回 ``list[tuple[str, np.ndarray, float]]``。
        流程：直接调用 ``str``、``_face_coverage``、``np.asarray``、``scan.get``、``np.empty``、``uncertainty.get``；包含 9 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    faces_by_name = {str(face["name"]): face for face in _face_coverage(
        np.asarray(scan.get("target_points", np.empty((0, 3))), dtype=np.float64),
        np.asarray(uncertainty["estimated_mins"], dtype=np.float64),
        np.asarray(uncertainty["estimated_maxs"], dtype=np.float64),
    )}
    directions: list[tuple[str, np.ndarray, float]] = []
    for name in uncertainty.get("unknown_faces", [])[:4]:
        # Vertical fixed-joint templates do not position the camera relative
        # to the observed object. The bottom is hidden by the support plane;
        # the top is handled by camera-pose-IK over-blocker candidates below.
        if str(name) in {"z_min", "z_max"}:
            continue
        face = faces_by_name.get(str(name))
        if face is None:
            continue
        normal = np.asarray(face["normal"], dtype=np.float64)
        directions.append((str(name), normal, float(face["unknown"])))

    target_center = np.asarray(uncertainty.get("target_center"), dtype=np.float64)
    if target_center.shape == (3,):
        blockers = list(scan.get("grasp_blockers", []) or scan.get("clutter", []) or [])
        blockers.sort(
            key=lambda item: float(
                np.linalg.norm(np.asarray(item.center, dtype=np.float64)[:2] - target_center[:2])
            )
        )
        # Multiple occluders can surround the same target. Generate directions
        # around each nearby observed blocker instead of depending on list
        # order and committing to only the first object.
        for blocker in blockers[:3]:
            vec = np.asarray(blocker.center, dtype=np.float64) - target_center
            vec[2] = 0.0
            norm = float(np.linalg.norm(vec))
            if norm <= 1e-9:
                continue
            toward_blocker = vec / norm
            behind_blocker = -toward_blocker
            left = np.array([-toward_blocker[1], toward_blocker[0], 0.0])
            right = np.array([toward_blocker[1], -toward_blocker[0], 0.0])
            directions.append((f"occlusion_{blocker.name}", toward_blocker, 0.85))
            directions.append((f"occlusion_{blocker.name}_behind", behind_blocker, 0.78))
            directions.append((f"occlusion_{blocker.name}_behind_left", behind_blocker + 0.65 * left, 0.66))
            directions.append((f"occlusion_{blocker.name}_behind_right", behind_blocker + 0.65 * right, 0.66))
            directions.append((f"occlusion_{blocker.name}_left", left, 0.55))
            directions.append((f"occlusion_{blocker.name}_right", right, 0.55))

    unique: list[tuple[str, np.ndarray, float]] = []
    for name, direction, weight in directions:
        norm = float(np.linalg.norm(direction[:2]))
        if norm <= 1e-9 and abs(float(direction[2])) <= 1e-9:
            continue
        direction = direction / max(float(np.linalg.norm(direction)), 1e-9)
        if any(float(np.dot(direction, existing[1])) > 0.96 for existing in unique):
            continue
        unique.append((name, direction, weight))
    return unique


def _aabb_cells(mins: np.ndarray, maxs: np.ndarray, pad: float = 0.0) -> set[int]:
    """Return workspace cell ids overlapping an XY AABB.

    Inputs:
        mins/maxs: observation-derived AABB corners.
        pad: optional XY padding in meters.

    Output:
        Set of flat workspace-grid cell ids. This uses only derived scan
        geometry, not simulator object truth.

    English contract / 英文契约:
        Purpose: ``_aabb_cells`` implements the aabb cells step.
        Inputs: ``mins``, ``maxs``, ``pad``.
        Output: Returns ``set[int]``.
        Flow: directly calls ``clutter_perception.workspace_grid``, ``len``, ``set``, ``np.asarray``, ``int``, ``np.flatnonzero``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_aabb_cells`` 实现`aabb``cells`步骤。
        输入：``mins``、``maxs``、``pad``。
        输出：返回 ``set[int]``。
        流程：直接调用 ``clutter_perception.workspace_grid``、``len``、``set``、``np.asarray``、``int``、``np.flatnonzero``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    centers, _shape = clutter_perception.workspace_grid()
    if len(centers) == 0:
        return set()
    mins = np.asarray(mins, dtype=np.float64)
    maxs = np.asarray(maxs, dtype=np.float64)
    if mins.shape[0] < 2 or maxs.shape[0] < 2:
        return set()
    mask = (
        (centers[:, 0] >= mins[0] - pad)
        & (centers[:, 0] <= maxs[0] + pad)
        & (centers[:, 1] >= mins[1] - pad)
        & (centers[:, 1] <= maxs[1] + pad)
    )
    return {int(idx) for idx in np.flatnonzero(mask)}


def _target_visibility_cells(scan: dict[str, object], uncertainty: dict[str, object]) -> set[int]:
    """Return target-region cells that a useful active view should see.

    English contract / 英文契约:
        Purpose: ``_target_visibility_cells`` implements the target visibility cells step.
        Inputs: ``scan``, ``uncertainty``.
        Output: Returns ``set[int]``.
        Flow: directly calls ``np.asarray``, ``scan.get``, ``np.empty``, ``_completion_bounds``, ``set``, ``_aabb_cells``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_target_visibility_cells`` 实现目标可见性`cells`步骤。
        输入：``scan``、``uncertainty``。
        输出：返回 ``set[int]``。
        流程：直接调用 ``np.asarray``、``scan.get``、``np.empty``、``_completion_bounds``、``set``、``_aabb_cells``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    try:
        mins = np.asarray(uncertainty["estimated_mins"], dtype=np.float64)
        maxs = np.asarray(uncertainty["estimated_maxs"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        points = np.asarray(scan.get("target_points", np.empty((0, 3))), dtype=np.float64)
        bounds = _completion_bounds(scan, points)
        if bounds is None:
            return set()
        mins, maxs = bounds
    return _aabb_cells(mins, maxs, pad=0.012)


def _boundary_visibility_cells(scan: dict[str, object], uncertainty: dict[str, object]) -> set[int]:
    """Return target-clutter boundary cells for occlusion-oriented scans.

    English contract / 英文契约:
        Purpose: ``_boundary_visibility_cells`` implements the boundary visibility cells step.
        Inputs: ``scan``, ``uncertainty``.
        Output: Returns ``set[int]``.
        Flow: directly calls ``np.asarray``, ``set``, ``list``, ``scan.get``, ``getattr``, ``np.empty``; contains 5 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_boundary_visibility_cells`` 实现边界可见性`cells`步骤。
        输入：``scan``、``uncertainty``。
        输出：返回 ``set[int]``。
        流程：直接调用 ``np.asarray``、``set``、``list``、``scan.get``、``getattr``、``np.empty``；包含 5 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    try:
        target_mins = np.asarray(uncertainty["estimated_mins"], dtype=np.float64)
        target_maxs = np.asarray(uncertainty["estimated_maxs"], dtype=np.float64)
        target_center = np.asarray(uncertainty["target_center"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return set()
    if target_center.shape[0] < 2:
        return set()

    cells: set[int] = set()
    blockers = list(scan.get("grasp_blockers", []) or scan.get("clutter", []) or [])
    for blocker in blockers[:3]:
        bmins = np.asarray(getattr(blocker, "mins", np.empty(0)), dtype=np.float64)
        bmaxs = np.asarray(getattr(blocker, "maxs", np.empty(0)), dtype=np.float64)
        if bmins.shape[0] < 2 or bmaxs.shape[0] < 2:
            continue
        overlap_mins = np.maximum(target_mins[:2] - 0.02, bmins[:2] - 0.02)
        overlap_maxs = np.minimum(target_maxs[:2] + 0.02, bmaxs[:2] + 0.02)
        if np.all(overlap_mins <= overlap_maxs):
            mins = np.array([overlap_mins[0], overlap_mins[1], 0.0], dtype=np.float64)
            maxs = np.array([overlap_maxs[0], overlap_maxs[1], 0.0], dtype=np.float64)
            cells.update(_aabb_cells(mins, maxs, pad=0.01))
            continue
        bcenter = (bmins + bmaxs) / 2.0
        mins_xy = np.minimum(target_center[:2], bcenter[:2]) - 0.018
        maxs_xy = np.maximum(target_center[:2], bcenter[:2]) + 0.018
        mins = np.array([mins_xy[0], mins_xy[1], 0.0], dtype=np.float64)
        maxs = np.array([maxs_xy[0], maxs_xy[1], 0.0], dtype=np.float64)
        cells.update(_aabb_cells(mins, maxs, pad=0.0))
    return cells


def _overlap_ratio(visible_cells: set[int], required_cells: set[int]) -> float:
    """Return required-cell coverage by a candidate camera footprint.

    English contract / 英文契约:
        Purpose: ``_overlap_ratio`` implements the overlap ratio step.
        Inputs: ``visible_cells``, ``required_cells``.
        Output: Returns ``float``.
        Flow: directly calls ``float``, ``len``, ``max``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_overlap_ratio`` 实现`overlap``ratio`步骤。
        输入：``visible_cells``、``required_cells``。
        输出：返回 ``float``。
        流程：直接调用 ``float``、``len``、``max``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    if not required_cells:
        return 0.0
    return float(len(visible_cells & required_cells) / max(len(required_cells), 1))


def _target_surface_samples(uncertainty: dict[str, object], samples_per_axis: int = 3) -> np.ndarray:
    """Sample the estimated target AABB surface for visibility prediction.

    Inputs:
        uncertainty: observation-derived target bounds from
            target_surface_uncertainty().
        samples_per_axis: number of samples along each face axis.

    Output:
        Unique world-coordinate samples on all six estimated target faces.
        No simulator object pose or geometry truth is read.

    English contract / 英文契约:
        Purpose: ``_target_surface_samples`` implements the target surface samples step.
        Inputs: ``uncertainty``, ``samples_per_axis``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.asarray``, ``np.empty``, ``np.any``, ``max``, ``int``, ``np.linspace``; contains 6 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_target_surface_samples`` 实现目标`surface``samples`步骤。
        输入：``uncertainty``、``samples_per_axis``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.asarray``、``np.empty``、``np.any``、``max``、``int``、``np.linspace``；包含 6 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    try:
        mins = np.asarray(uncertainty["estimated_mins"], dtype=np.float64)
        maxs = np.asarray(uncertainty["estimated_maxs"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return np.empty((0, 3), dtype=np.float64)
    if mins.shape != (3,) or maxs.shape != (3,) or np.any(maxs <= mins):
        return np.empty((0, 3), dtype=np.float64)

    count = max(2, int(samples_per_axis))
    axes = [np.linspace(mins[axis], maxs[axis], count, dtype=np.float64) for axis in range(3)]
    samples: list[np.ndarray] = []
    for fixed_axis in range(3):
        free_axes = [axis for axis in range(3) if axis != fixed_axis]
        for fixed_value in (mins[fixed_axis], maxs[fixed_axis]):
            for first in axes[free_axes[0]]:
                for second in axes[free_axes[1]]:
                    point = np.empty(3, dtype=np.float64)
                    point[fixed_axis] = fixed_value
                    point[free_axes[0]] = first
                    point[free_axes[1]] = second
                    samples.append(point)
    return np.unique(np.round(np.asarray(samples, dtype=np.float64), 9), axis=0)


def _camera_frustum_mask(
    camera_position: np.ndarray,
    camera_matrix: np.ndarray,
    points: np.ndarray,
    fovy_degrees: float,
    width: int = cfg.RGBD_WIDTH,
    height: int = cfg.RGBD_HEIGHT,
    far: float = 1.0,
) -> np.ndarray:
    """Return which world points fall inside the candidate wrist-camera view.

    English contract / 英文契约:
        Purpose: ``_camera_frustum_mask`` implements the camera frustum mask step.
        Inputs: ``camera_position``, ``camera_matrix``, ``points``, ``fovy_degrees``, ``width``, ``height``, ``far``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.asarray``, ``len``, ``np.zeros``, ``np.asarray(camera_matrix, dtype=np.float64).reshape``, ``float``, ``np.tan``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_camera_frustum_mask`` 实现相机视锥`mask`步骤。
        输入：``camera_position``、``camera_matrix``、``points``、``fovy_degrees``、``width``、``height``、``far``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.asarray``、``len``、``np.zeros``、``np.asarray(camera_matrix, dtype=np.float64).reshape``、``float``、``np.tan``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        return np.zeros(0, dtype=bool)
    cam_pos = np.asarray(camera_position, dtype=np.float64)
    cam_mat = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    focal = 0.5 * float(height) / np.tan(np.deg2rad(float(fovy_degrees)) / 2.0)
    local = (points - cam_pos) @ cam_mat
    depth = -local[:, 2]
    x_px = (local[:, 0] / np.maximum(depth, 1e-9)) * focal + float(width) / 2.0
    y_px = -(local[:, 1] / np.maximum(depth, 1e-9)) * focal + float(height) / 2.0
    return (
        (depth > 0.0)
        & (depth <= float(far))
        & (x_px >= 0.0)
        & (x_px < float(width))
        & (y_px >= 0.0)
        & (y_px < float(height))
    )


def _segment_intersects_aabb(
    origin: np.ndarray,
    endpoint: np.ndarray,
    mins: np.ndarray,
    maxs: np.ndarray,
    margin: float = 0.0,
) -> bool:
    """Return whether an open camera-to-target segment enters an observed AABB.

    English contract / 英文契约:
        Purpose: ``_segment_intersects_aabb`` implements the segment intersects aabb step.
        Inputs: ``origin``, ``endpoint``, ``mins``, ``maxs``, ``margin``.
        Output: Returns ``bool``.
        Flow: directly calls ``np.asarray``, ``float``, ``range``, ``abs``, ``max``, ``min``; contains 5 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_segment_intersects_aabb`` 实现`segment``intersects``aabb`步骤。
        输入：``origin``、``endpoint``、``mins``、``maxs``、``margin``。
        输出：返回 ``bool``。
        流程：直接调用 ``np.asarray``、``float``、``range``、``abs``、``max``、``min``；包含 5 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    origin = np.asarray(origin, dtype=np.float64)
    endpoint = np.asarray(endpoint, dtype=np.float64)
    lower = np.asarray(mins, dtype=np.float64) - float(margin)
    upper = np.asarray(maxs, dtype=np.float64) + float(margin)
    direction = endpoint - origin
    enter = 0.0
    leave = 1.0
    for axis in range(3):
        if abs(float(direction[axis])) <= 1e-12:
            if origin[axis] < lower[axis] or origin[axis] > upper[axis]:
                return False
            continue
        first = float((lower[axis] - origin[axis]) / direction[axis])
        second = float((upper[axis] - origin[axis]) / direction[axis])
        if first > second:
            first, second = second, first
        enter = max(enter, first)
        leave = min(leave, second)
        if enter > leave:
            return False
    # Intersections at the target sample itself are not treated as blockers.
    return leave > 1e-6 and enter < 1.0 - 1e-6


@dataclass(frozen=True)
class VoxelOcclusionGrid:
    """Sparse obstacle occupancy reconstructed from observed point clouds.

    Inputs:
        voxel_size: world-space voxel edge length in meters.
        occupied: mapping from integer voxel coordinates to blocker names.

    Output:
        ray_blockers() reports which observed/completed obstacle surfaces
        intercept a camera-to-target ray. AABBs are not used as final occupancy.
    """

    voxel_size: float
    occupied: dict[tuple[int, int, int], frozenset[str]]

    def ray_blockers(
        self,
        origin: np.ndarray,
        endpoint: np.ndarray,
        allowed_names: set[str] | None = None,
    ) -> set[str]:
        """Return blocker names in voxels traversed by an open line segment.

        English contract / 英文契约:
            Purpose: ``VoxelOcclusionGrid.ray_blockers`` implements the ray blockers step.
            Inputs: ``self``, ``origin``, ``endpoint``, ``allowed_names``.
            Output: Returns ``set[str]``.
            Flow: directly calls ``np.asarray``, ``float``, ``np.linalg.norm``, ``getattr``, ``max``, ``set``; contains 4 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``VoxelOcclusionGrid.ray_blockers`` 实现`ray``blockers`步骤。
            输入：``self``、``origin``、``endpoint``、``allowed_names``。
            输出：返回 ``set[str]``。
            流程：直接调用 ``np.asarray``、``float``、``np.linalg.norm``、``getattr``、``max``、``set``；包含 4 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """

        start = np.asarray(origin, dtype=np.float64)
        end = np.asarray(endpoint, dtype=np.float64)
        vector = end - start
        distance = float(np.linalg.norm(vector))
        clearance = float(getattr(cfg, "ACTIVE_VIEW_OCCLUSION_ENDPOINT_CLEARANCE", 0.0))
        usable_distance = max(0.0, distance - clearance)
        if usable_distance <= 1e-9:
            return set()
        step = max(self.voxel_size * 0.5, 1e-4)
        count = max(2, int(np.ceil(usable_distance / step)) + 1)
        fractions = np.linspace(0.0, usable_distance / distance, count, endpoint=True)
        points = start[None, :] + fractions[:, None] * vector[None, :]
        indices = np.floor(points / self.voxel_size).astype(np.int64)
        hits: set[str] = set()
        for index in indices:
            names = self.occupied.get((int(index[0]), int(index[1]), int(index[2])))
            if not names:
                continue
            if allowed_names is None:
                hits.update(names)
            else:
                hits.update(name for name in names if name in allowed_names)
        return hits


def _symmetry_complete_obstacle_points(points: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    """Complete a partially observed obstacle cloud by axis reflection.

    Inputs:
        points: visible RGB-D obstacle samples.
        mins/maxs: bounds derived from those samples.

    Output:
        Visible samples plus reflections about the estimated object center.
        This is an observation-side symmetry assumption, not simulator truth.

    English contract / 英文契约:
        Purpose: ``_symmetry_complete_obstacle_points`` implements the symmetry complete obstacle points step.
        Inputs: ``points``, ``mins``, ``maxs``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.asarray``, ``len``, ``np.empty``, ``bool``, ``getattr``, ``range``; contains 4 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_symmetry_complete_obstacle_points`` 实现`symmetry``complete``obstacle`点云步骤。
        输入：``points``、``mins``、``maxs``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.asarray``、``len``、``np.empty``、``bool``、``getattr``、``range``；包含 4 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    visible = np.asarray(points, dtype=np.float64)
    if visible.ndim != 2 or visible.shape[1] != 3 or len(visible) == 0:
        return np.empty((0, 3), dtype=np.float64)
    if not bool(getattr(cfg, "ACTIVE_VIEW_OCCLUSION_SYMMETRIC_COMPLETION", True)):
        return visible
    center = (np.asarray(mins, dtype=np.float64) + np.asarray(maxs, dtype=np.float64)) / 2.0
    completed = [visible]
    for axis in range(3):
        reflected = []
        for cloud in completed:
            mirror = cloud.copy()
            mirror[:, axis] = 2.0 * center[axis] - mirror[:, axis]
            reflected.append(mirror)
        completed.extend(reflected)
    return np.vstack(completed)


def _build_voxel_occlusion_grid(blockers: Iterable[object]) -> VoxelOcclusionGrid:
    """Build sparse named occupancy from visible/completed clutter point clouds.

    English contract / 英文契约:
        Purpose: ``_build_voxel_occlusion_grid`` implements the build voxel occlusion grid step.
        Inputs: ``blockers``.
        Output: Returns ``VoxelOcclusionGrid``.
        Flow: directly calls ``float``, ``getattr``, ``ValueError``, ``max``, ``int``, ``range``; contains 6 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_build_voxel_occlusion_grid`` 实现建立体素`occlusion``grid`步骤。
        输入：``blockers``。
        输出：返回 ``VoxelOcclusionGrid``。
        流程：直接调用 ``float``、``getattr``、``ValueError``、``max``、``int``、``range``；包含 6 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    voxel_size = float(getattr(cfg, "ACTIVE_VIEW_OCCLUSION_VOXEL_SIZE", 0.005))
    if voxel_size <= 0.0:
        raise ValueError("ACTIVE_VIEW_OCCLUSION_VOXEL_SIZE must be positive")
    mutable: dict[tuple[int, int, int], set[str]] = {}
    dilation = max(0, int(getattr(cfg, "ACTIVE_VIEW_OCCLUSION_VOXEL_DILATION", 0)))
    offsets = [
        (dx, dy, dz)
        for dx in range(-dilation, dilation + 1)
        for dy in range(-dilation, dilation + 1)
        for dz in range(-dilation, dilation + 1)
    ]
    for blocker in blockers:
        points = np.asarray(getattr(blocker, "points", np.empty((0, 3))), dtype=np.float64)
        mins = np.asarray(getattr(blocker, "mins", np.empty(0)), dtype=np.float64)
        maxs = np.asarray(getattr(blocker, "maxs", np.empty(0)), dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            continue
        if mins.shape != (3,) or maxs.shape != (3,):
            mins = points.min(axis=0)
            maxs = points.max(axis=0)
        completed = _symmetry_complete_obstacle_points(points, mins, maxs)
        indices = np.unique(np.floor(completed / voxel_size).astype(np.int64), axis=0)
        name = str(getattr(blocker, "name", "unknown"))
        for index in indices:
            for dx, dy, dz in offsets:
                key = (int(index[0]) + dx, int(index[1]) + dy, int(index[2]) + dz)
                mutable.setdefault(key, set()).add(name)
    return VoxelOcclusionGrid(
        voxel_size=voxel_size,
        occupied={key: frozenset(names) for key, names in mutable.items()},
    )


def _candidate_target_visibility(
    camera_position: np.ndarray,
    camera_matrix: np.ndarray,
    fovy_degrees: float,
    target_samples: np.ndarray,
    blockers: Iterable[object],
    voxel_grid: VoxelOcclusionGrid | None = None,
) -> tuple[float, float, float, tuple[str, ...]]:
    """Estimate target-surface visibility using only camera and scan geometry.

    Outputs:
        frustum_ratio: target samples inside the camera frustum.
        line_of_sight_score: in-frustum samples not blocked by clutter AABBs.
        expected_visible_ratio: unblocked in-frustum samples over all samples.
        occluding_blockers: observed blocker names that intercept at least one
            camera-to-target sample ray.

    English contract / 英文契约:
        Purpose: ``_candidate_target_visibility`` implements the candidate target visibility step.
        Inputs: ``camera_position``, ``camera_matrix``, ``fovy_degrees``, ``target_samples``, ``blockers``, ``voxel_grid``.
        Output: Returns ``tuple[float, float, float, tuple[str, ...]]``.
        Flow: directly calls ``np.asarray``, ``len``, ``_camera_frustum_mask``, ``np.flatnonzero``, ``float``, ``getattr``; contains 10 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_candidate_target_visibility`` 实现候选目标可见性步骤。
        输入：``camera_position``、``camera_matrix``、``fovy_degrees``、``target_samples``、``blockers``、``voxel_grid``。
        输出：返回 ``tuple[float, float, float, tuple[str, ...]]``。
        流程：直接调用 ``np.asarray``、``len``、``_camera_frustum_mask``、``np.flatnonzero``、``float``、``getattr``；包含 10 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    samples = np.asarray(target_samples, dtype=np.float64)
    if len(samples) == 0:
        return 0.0, 0.0, 0.0, ()
    in_frustum = _camera_frustum_mask(camera_position, camera_matrix, samples, fovy_degrees)
    projected_indices = np.flatnonzero(in_frustum)
    frustum_ratio = float(len(projected_indices) / len(samples))
    if len(projected_indices) == 0:
        return frustum_ratio, 0.0, 0.0, ()

    margin = float(getattr(cfg, "ACTIVE_VIEW_OCCLUSION_AABB_MARGIN", 0.0))
    visible = 0
    occluding_names: set[str] = set()
    blocker_list = list(blockers)
    for index in projected_indices:
        sample = samples[int(index)]
        blocked = False
        broad_phase_names: set[str] = set()
        for blocker in blocker_list:
            mins = np.asarray(getattr(blocker, "mins", np.empty(0)), dtype=np.float64)
            maxs = np.asarray(getattr(blocker, "maxs", np.empty(0)), dtype=np.float64)
            if mins.shape != (3,) or maxs.shape != (3,):
                continue
            if _segment_intersects_aabb(camera_position, sample, mins, maxs, margin):
                broad_phase_names.add(str(getattr(blocker, "name", "unknown")))
        if broad_phase_names:
            if voxel_grid is None:
                hits = broad_phase_names
            else:
                hits = voxel_grid.ray_blockers(camera_position, sample, broad_phase_names)
            if hits:
                blocked = True
                occluding_names.update(hits)
        if not blocked:
            visible += 1
    line_of_sight_score = float(visible / len(projected_indices))
    expected_visible_ratio = float(visible / len(samples))
    return frustum_ratio, line_of_sight_score, expected_visible_ratio, tuple(sorted(occluding_names))


def _qposes_from_direction(model, label: str, direction: np.ndarray, weight: float) -> Iterable[tuple[str, np.ndarray, str, float]]:
    """Implement the module's qposes from direction operation.

    实现本模块的`qposes``from`方向功能。

    English contract / 英文契约:
        Purpose: ``_qposes_from_direction`` implements the qposes from direction step.
        Inputs: ``model``, ``label``, ``direction``, ``weight``.
        Output: Returns ``Iterable[tuple[str, np.ndarray, str, float]]``.
        Flow: directly calls ``robot_observation.HOME.copy``, ``np.asarray``, ``float``, ``np.linalg.norm``, ``np.array``, ``np.clip``; contains 4 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_qposes_from_direction`` 实现`qposes``from`方向步骤。
        输入：``model``、``label``、``direction``、``weight``。
        输出：返回 ``Iterable[tuple[str, np.ndarray, str, float]]``。
        流程：直接调用 ``robot_observation.HOME.copy``、``np.asarray``、``float``、``np.linalg.norm``、``np.array``、``np.clip``；包含 4 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    base = robot_observation.HOME.copy()
    direction = np.asarray(direction, dtype=np.float64)
    horizontal = direction[:2]
    hnorm = float(np.linalg.norm(horizontal))
    if hnorm > 1e-9:
        horizontal = horizontal / hnorm
    else:
        horizontal = np.array([0.0, 0.0], dtype=np.float64)

    pan = float(np.clip(1.10 * horizontal[1] + 0.25 * horizontal[0], -1.15, 1.15))
    front_lift = -0.24 - 0.12 * max(horizontal[0], 0.0)
    elbow = 0.40 + 0.18 * (1.0 - abs(horizontal[1]))
    wrist = -0.42 + 0.18 * horizontal[0]
    roll = float(np.clip(0.70 * horizontal[1] + 0.30 * horizontal[0], -1.05, 1.05))
    if str(label).startswith("occlusion_"):
        variants = (
            # Dynamic over-blocker view: pan/roll are still generated from the
            # observed occlusion direction, but the wrist camera is lifted and
            # pitched down to look past the visible blocker boundary.
            ("over", -0.31, 0.32, -0.35, 0.0, 0.18),
            ("side_high", 0.16, 0.12, -0.08, 0.25, 0.0),
            # Nearby high-side variants preserve exploration diversity after
            # line-of-sight filtering removes nominally different but fully
            # occluded behind-blocker poses.
            ("side_high_roll_left", 0.16, 0.12, -0.08, 0.55, -0.03),
            ("side_high_roll_right", 0.16, 0.12, -0.08, -0.10, -0.03),
            ("side_high_over", 0.24, 0.20, -0.16, 0.25, -0.02),
            ("side_low", 0.0, 0.0, 0.0, 0.0, 0.0),
            ("side_roll", -0.04, 0.22, -0.16, -0.25, 0.0),
        )
        if "_behind" in str(label):
            variants = (
                ("back_over", -0.34, 0.36, -0.38, 0.0, 0.22),
                ("back_high", -0.18, 0.28, -0.30, 0.18, 0.12),
                ("back_side", -0.08, 0.18, -0.22, -0.18, 0.04),
            )
    else:
        variants = (
            ("mid", 0.0, 0.0, 0.0, 0.0, 0.0),
            ("high", 0.16, 0.12, -0.08, 0.25, 0.0),
            ("roll", -0.04, 0.22, -0.16, -0.25, 0.0),
        )
    for suffix, lift_extra, elbow_extra, wrist_extra, roll_extra, weight_bonus in variants:
        q = base + np.array(
            [pan, front_lift + lift_extra, elbow + elbow_extra, wrist + wrist_extra, roll + roll_extra, 0.0],
            dtype=np.float64,
        )
        q = np.clip(q, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
        yield f"nbv_{label}_{suffix}", q, label, min(1.0, weight + weight_bonus)


def _box_surface_samples(mins: np.ndarray, maxs: np.ndarray, count: int = 3) -> np.ndarray:
    """Return sparse surface samples for an observation-derived search box.

    English contract / 英文契约:
        Purpose: ``_box_surface_samples`` implements the box surface samples step.
        Inputs: ``mins``, ``maxs``, ``count``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.asarray(mins, dtype=np.float64).tolist``, ``np.asarray``, ``np.asarray(maxs, dtype=np.float64).tolist``, ``_target_surface_samples``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_box_surface_samples`` 实现`box``surface``samples`步骤。
        输入：``mins``、``maxs``、``count``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.asarray(mins, dtype=np.float64).tolist``、``np.asarray``、``np.asarray(maxs, dtype=np.float64).tolist``、``_target_surface_samples``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    uncertainty = {
        "estimated_mins": np.asarray(mins, dtype=np.float64).tolist(),
        "estimated_maxs": np.asarray(maxs, dtype=np.float64).tolist(),
    }
    return _target_surface_samples(uncertainty, samples_per_axis=count)


def _projected_half_extent(half_extent: np.ndarray, direction: np.ndarray) -> float:
    """Project an axis-aligned XY half extent onto a unit direction.

    English contract / 英文契约:
        Purpose: ``_projected_half_extent`` implements the projected half extent step.
        Inputs: ``half_extent``, ``direction``.
        Output: Returns ``float``.
        Flow: directly calls ``np.asarray``, ``float``, ``abs``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_projected_half_extent`` 实现`projected``half``extent`步骤。
        输入：``half_extent``、``direction``。
        输出：返回 ``float``。
        流程：直接调用 ``np.asarray``、``float``、``abs``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    half = np.asarray(half_extent, dtype=np.float64)
    unit = np.asarray(direction, dtype=np.float64)
    return float(abs(unit[0]) * half[0] + abs(unit[1]) * half[1])


def known_target_vantage_specs(
    target_center: np.ndarray,
    blocker,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Generate over/side camera goals from observed target-blocker geometry.

    Inputs:
        target_center: center estimated from the visible/completed target cloud.
        blocker: observed clutter object exposing `name`, `mins`, and `maxs`.

    Output:
        `(suffix, camera_position, look_at)` records for camera-pose IK. Every
        position is derived from sensor AABBs and lies above or beside the
        blocker silhouette. No simulator body pose or target truth is read.

    English contract / 英文契约:
        Purpose: ``known_target_vantage_specs`` implements the known target vantage specs step.
        Inputs: ``target_center``, ``blocker``.
        Output: Returns ``list[tuple[str, np.ndarray, np.ndarray]]``.
        Flow: directly calls ``np.asarray``, ``getattr``, ``np.empty``, ``float``, ``np.linalg.norm``, ``np.array``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``known_target_vantage_specs`` 实现`known`目标`vantage``specs`步骤。
        输入：``target_center``、``blocker``。
        输出：返回 ``list[tuple[str, np.ndarray, np.ndarray]]``。
        流程：直接调用 ``np.asarray``、``getattr``、``np.empty``、``float``、``np.linalg.norm``、``np.array``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    target = np.asarray(target_center, dtype=np.float64)
    mins = np.asarray(getattr(blocker, "mins", np.empty(0)), dtype=np.float64)
    maxs = np.asarray(getattr(blocker, "maxs", np.empty(0)), dtype=np.float64)
    if target.shape != (3,) or mins.shape != (3,) or maxs.shape != (3,):
        return []
    center = (mins + maxs) / 2.0
    toward_target = target[:2] - center[:2]
    distance = float(np.linalg.norm(toward_target))
    if distance <= 1e-9:
        return []
    toward_target /= distance
    tangent = np.array([-toward_target[1], toward_target[0]], dtype=np.float64)
    half_xy = 0.5 * (maxs - mins)[:2]
    radial_half = _projected_half_extent(half_xy, toward_target)
    tangent_half = _projected_half_extent(half_xy, tangent)
    base_xy = center[:2] + toward_target * max(0.008, 0.40 * radial_half)
    over_z = max(float(maxs[2]) + 0.080, float(target[2]) + 0.105, 0.205)
    side_z = max(float(maxs[2]) + 0.055, float(target[2]) + 0.080, 0.185)
    side_offset = tangent_half + 0.050
    look_at = target.copy()
    return [
        ("over_target", np.array([base_xy[0], base_xy[1], over_z]), look_at),
        (
            "left_target",
            np.array([base_xy[0] + tangent[0] * side_offset, base_xy[1] + tangent[1] * side_offset, side_z]),
            look_at,
        ),
        (
            "right_target",
            np.array([base_xy[0] - tangent[0] * side_offset, base_xy[1] - tangent[1] * side_offset, side_z]),
            look_at,
        ),
    ]


def unobstructed_target_completion_specs(
    target_center: np.ndarray,
    camera_position: np.ndarray,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Generate distinct target views after surrounding clutter is cleared.

    Inputs / 输入:
        Target centre from fused RGB-D points and the current wrist-camera
        position from robot kinematics. No object pose truth is accepted.
        由 RGB-D 融合点估计的目标中心，以及机器人运动学给出的
        当前腕部相机位置。

    Outputs / 输出:
        Three ``(name, camera_position, look_at)`` candidates around the
        observed target. The shared IK and route guards decide executability.
        返回三个目标周围的候选视角；是否可执行仍由共享 IK 和
        整臂路线安全检查决定。
    """

    target = np.asarray(target_center, dtype=np.float64)
    camera = np.asarray(camera_position, dtype=np.float64)
    if target.shape != (3,) or camera.shape != (3,):
        return []
    radial = camera[:2] - target[:2]
    distance = float(np.linalg.norm(radial))
    if distance <= 1e-6:
        radial = np.array([-1.0, 0.0], dtype=np.float64)
        distance = 0.12
    else:
        radial /= distance
    tangent = np.array([-radial[1], radial[0]], dtype=np.float64)
    radius = float(np.clip(distance, 0.10, 0.18))
    side_offset = 0.045
    side_z = max(float(target[2]) + 0.105, 0.185)
    over_z = max(float(target[2]) + 0.145, 0.220)
    base_xy = target[:2] + radial * radius
    look_at = target.copy()
    return [
        (
            "completion_left",
            np.array(
                [
                    base_xy[0] + tangent[0] * side_offset,
                    base_xy[1] + tangent[1] * side_offset,
                    side_z,
                ],
                dtype=np.float64,
            ),
            look_at,
        ),
        (
            "completion_right",
            np.array(
                [
                    base_xy[0] - tangent[0] * side_offset,
                    base_xy[1] - tangent[1] * side_offset,
                    side_z,
                ],
                dtype=np.float64,
            ),
            look_at,
        ),
        (
            "completion_over",
            np.array(
                [
                    target[0] + radial[0] * 0.045,
                    target[1] + radial[1] * 0.045,
                    over_z,
                ],
                dtype=np.float64,
            ),
            look_at,
        ),
    ]


def _blocker_shadow_reference_camera(
    scan: dict[str, object],
    blocker_name: str,
    fallback_camera_position: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Return the stable RGB-D view that first established one blocker.

    Inputs / 输入:
        A fused scan, one public segmentation-derived blocker name, and a
        fallback wrist-camera position for legacy scans without view records.
        融合扫描、由分割得到的障碍名称，以及旧扫描缺少逐视角记录时使用的
        回退相机位置。

    Outputs / 输出:
        ``(camera_position, source_view_name)``. The reference depends on
        retained RGB-D provenance, not on where the robot happens to stop after
        the survey. / 返回相机位置和来源视角名；参考方向来自 RGB-D 历史，
        不依赖普查结束时机械臂恰好停留的位置。
    """

    blocker_name = str(blocker_name)
    raw_views = tuple(scan.get("_raw_view_outputs", ()) or ())
    for index, view in enumerate(raw_views):
        camera = np.asarray(view.get("camera_position", np.empty(0)), dtype=np.float64)
        if camera.shape != (3,) or not np.all(np.isfinite(camera)):
            continue
        for blocker in view.get("clutter", ()) or ():
            if str(getattr(blocker, "name", "")) == blocker_name:
                return camera.copy(), str(
                    view.get("source_view_name", view.get("name", f"view_{index}"))
                )

    for index, view in enumerate(scan.get("views", ()) or ()):
        if blocker_name not in {str(name) for name in view.get("clutter_names", ())}:
            continue
        camera = np.asarray(view.get("camera_position", np.empty(0)), dtype=np.float64)
        if camera.shape == (3,) and np.all(np.isfinite(camera)):
            return camera.copy(), str(
                view.get("source_view_name", view.get("name", f"view_{index}"))
            )

    fallback = np.asarray(fallback_camera_position, dtype=np.float64).reshape(-1)
    if len(fallback) < 3 or not np.all(np.isfinite(fallback[:3])):
        raise ValueError("target-search fallback camera must contain three finite values")
    return fallback[:3].copy(), "current_camera_fallback"


def target_search_hypotheses(
    scan: dict[str, object],
    camera_position: np.ndarray,
) -> list[dict[str, object]]:
    """Estimate a shadow volume behind each visible occluder.

    Inputs:
        scan: merged RGB-D scan with visible clutter clouds/AABBs and no usable
            target cloud.
        camera_position: current wrist-camera position from robot kinematics.

    Output:
        Three overlapping observation-derived search cells per blocker. The
        cells span the near/far shadow and left/center/right portions of the
        blocker silhouette. They express where an unseen target *could* be;
        they are not simulator target truth.

    English contract / 英文契约:
        Purpose: ``target_search_hypotheses`` implements the target search hypotheses step.
        Inputs: ``scan``, ``camera_position``.
        Output: Returns ``list[dict[str, object]]``.
        Flow: directly calls ``np.asarray``, ``float``, ``getattr``, ``scan.get``, ``np.empty``, ``np.linalg.norm``; contains 4 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``target_search_hypotheses`` 实现目标`search``hypotheses`步骤。
        输入：``scan``、``camera_position``。
        输出：返回 ``list[dict[str, object]]``。
        流程：直接调用 ``np.asarray``、``float``、``getattr``、``scan.get``、``np.empty``、``np.linalg.norm``；包含 4 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    records: list[dict[str, object]] = []
    platform_top = float(getattr(cfg, "PLAT_TOP", 0.05))
    for blocker in scan.get("clutter", []) or []:
        mins = np.asarray(getattr(blocker, "mins", np.empty(0)), dtype=np.float64)
        maxs = np.asarray(getattr(blocker, "maxs", np.empty(0)), dtype=np.float64)
        if mins.shape != (3,) or maxs.shape != (3,):
            continue
        center = (mins + maxs) / 2.0
        blocker_name = str(getattr(blocker, "name", "unknown"))
        camera, reference_view_name = _blocker_shadow_reference_camera(
            scan,
            blocker_name,
            camera_position,
        )
        away = center[:2] - camera[:2]
        norm = float(np.linalg.norm(away))
        if norm <= 1e-9:
            continue
        away /= norm
        tangent = np.array([-away[1], away[0]], dtype=np.float64)
        half_xy = 0.5 * (maxs - mins)[:2]
        radial_half = _projected_half_extent(half_xy, away)
        tangent_half = _projected_half_extent(half_xy, tangent)
        shadow_near = radial_half + 0.010
        shadow_far = radial_half + 0.095
        lateral_span = tangent_half + 0.030
        depth_center = 0.5 * (shadow_near + shadow_far)
        depth_half = 0.5 * (shadow_far - shadow_near)
        # Overlapping cells avoid committing to one privileged target center.
        # Their union is the full geometric shadow behind the observed blocker.
        for side_name, side_fraction in (("left", -0.62), ("center", 0.0), ("right", 0.62)):
            lateral_center = side_fraction * lateral_span
            lateral_half = 0.56 * lateral_span
            cell_center_xy = center[:2] + away * depth_center + tangent * lateral_center
            corners = np.asarray(
                [
                    center[:2] + away * depth + tangent * lateral
                    for depth in (depth_center - depth_half, depth_center + depth_half)
                    for lateral in (lateral_center - lateral_half, lateral_center + lateral_half)
                ],
                dtype=np.float64,
            )
            cell_mins = np.array([corners[:, 0].min(), corners[:, 1].min(), platform_top], dtype=np.float64)
            cell_maxs = np.array(
                [corners[:, 0].max(), corners[:, 1].max(), max(platform_top + 0.065, float(maxs[2]))],
                dtype=np.float64,
            )
            records.append(
                {
                    "blocker": blocker_name,
                    "hypothesis_id": f"{blocker_name}_shadow_{side_name}",
                    "center": np.array(
                        [cell_center_xy[0], cell_center_xy[1], 0.5 * (cell_mins[2] + cell_maxs[2])],
                        dtype=np.float64,
                    ),
                    "mins": cell_mins,
                    "maxs": cell_maxs,
                    "away_direction": np.array([away[0], away[1], 0.0], dtype=np.float64),
                    "tangent_direction": np.array([tangent[0], tangent[1], 0.0], dtype=np.float64),
                    "blocker_center": center.copy(),
                    "blocker_max_z": float(maxs[2]),
                    "radial_half_extent": float(radial_half),
                    "tangent_half_extent": float(tangent_half),
                    "viewpoint_side": float(np.sign(side_fraction)),
                    "shadow_near": float(shadow_near),
                    "shadow_far": float(shadow_far),
                    "reference_camera_position": camera.copy(),
                    "reference_view_name": reference_view_name,
                }
            )
    return records


def target_search_union_vantage(
    hypotheses: list[dict[str, object]],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build one overhead camera goal covering the observed occluder cluster.

    Inputs:
        hypotheses: shadow cells from :func:`target_search_hypotheses`. Each
            record contains only observed blocker geometry and camera-relative
            shadow directions.

    Output:
        `(camera_position, look_at)` spanning all unique blockers, or None when
        the records are incomplete. This candidate avoids guessing which one
        of several visible blockers hides the target.

    English contract / 英文契约:
        Purpose: ``target_search_union_vantage`` implements the target search union vantage step.
        Inputs: ``hypotheses``.
        Output: Returns ``tuple[np.ndarray, np.ndarray] | None``.
        Flow: directly calls ``unique.setdefault``, ``str``, ``item.get``, ``list``, ``unique.values``, ``np.vstack``; contains 4 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``target_search_union_vantage`` 实现目标`search``union``vantage`步骤。
        输入：``hypotheses``。
        输出：返回 ``tuple[np.ndarray, np.ndarray] | None``。
        流程：直接调用 ``unique.setdefault``、``str``、``item.get``、``list``、``unique.values``、``np.vstack``；包含 4 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    if not hypotheses:
        return None
    unique: dict[str, dict[str, object]] = {}
    for item in hypotheses:
        unique.setdefault(str(item.get("blocker", "unknown")), item)
    records = list(unique.values())
    try:
        blocker_centers = np.vstack([np.asarray(item["blocker_center"], dtype=np.float64) for item in records])
        directions = np.vstack([np.asarray(item["away_direction"], dtype=np.float64) for item in records])
        shadow_centers = np.vstack([np.asarray(item["center"], dtype=np.float64) for item in hypotheses])
        blocker_tops = [float(item["blocker_max_z"]) for item in records]
        radial_extents = [float(item["radial_half_extent"]) for item in records]
    except (KeyError, TypeError, ValueError):
        return None
    blocker_center = np.mean(blocker_centers, axis=0)
    away = np.mean(directions[:, :2], axis=0)
    norm = float(np.linalg.norm(away))
    if norm <= 1e-9:
        return None
    away /= norm
    camera_xy = blocker_center[:2] + away * max(0.008, 0.45 * max(radial_extents))
    camera_z = max(max(blocker_tops) + 0.090, 0.220)
    look_at = np.mean(shadow_centers, axis=0)
    return np.array([camera_xy[0], camera_xy[1], camera_z], dtype=np.float64), look_at


def camera_look_at_ik(
    mujoco,
    model,
    data,
    camera_id: int,
    look_at: np.ndarray,
    seed: np.ndarray,
    *,
    iters: int = 180,
    damping: float = 0.08,
) -> tuple[np.ndarray, float]:
    """Orient the wrist camera toward an observation-derived search point.

    Inputs:
        model/data: robot simulation state; object truth is never queried.
        camera_id: MuJoCo wrist-camera id.
        look_at: world point derived from visible point-cloud shadow geometry.
        seed: six-joint candidate generated from current robot kinematics.

    Output:
        Refined six-joint pose and final angular look-at error in radians. Only
        the five arm joints are optimized; the gripper command is preserved.

    English contract / 英文契约:
        Purpose: ``camera_look_at_ik`` implements the camera look at ik step.
        Inputs: ``mujoco``, ``model``, ``data``, ``camera_id``, ``look_at``, ``seed``, ``iters``, ``damping``.
        Output: Returns ``tuple[np.ndarray, float]``.
        Flow: directly calls ``mujoco.MjData``, ``np.asarray(seed, dtype=np.float64).copy``, ``np.asarray``, ``int``, ``range``, ``set_robot_only_state``; contains 3 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``camera_look_at_ik`` 实现相机`look``at`逆运动学步骤。
        输入：``mujoco``、``model``、``data``、``camera_id``、``look_at``、``seed``、``iters``、``damping``。
        输出：返回 ``tuple[np.ndarray, float]``。
        流程：直接调用 ``mujoco.MjData``、``np.asarray(seed, dtype=np.float64).copy``、``np.asarray``、``int``、``range``、``set_robot_only_state``；包含 3 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    scratch = mujoco.MjData(model)
    q = np.asarray(seed, dtype=np.float64).copy()
    target = np.asarray(look_at, dtype=np.float64)
    camera_body_id = int(model.cam_bodyid[camera_id])
    joint_min = np.asarray(model.jnt_range[:5, 0], dtype=np.float64)
    joint_max = np.asarray(model.jnt_range[:5, 1], dtype=np.float64)

    for _ in range(iters):
        set_robot_only_state(mujoco, model, scratch, q)
        camera_pos = scratch.cam_xpos[camera_id].copy()
        direction = target - camera_pos
        distance = float(np.linalg.norm(direction))
        if distance <= 1e-8:
            break
        desired = direction / distance
        camera_mat = scratch.cam_xmat[camera_id].reshape(3, 3)
        forward = -camera_mat[:, 2]
        error = np.cross(forward, desired)
        if float(np.linalg.norm(error)) < 0.015:
            break
        angular_jac = np.zeros((3, model.nv), dtype=np.float64)
        mujoco.mj_jacBody(model, scratch, None, angular_jac, camera_body_id)
        jac = angular_jac[:, :5]
        delta = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(3), error)
        q[:5] = np.clip(q[:5] + np.clip(delta, -0.12, 0.12), joint_min, joint_max)

    set_robot_only_state(mujoco, model, scratch, q)
    direction = target - scratch.cam_xpos[camera_id]
    direction /= max(float(np.linalg.norm(direction)), 1e-9)
    forward = -scratch.cam_xmat[camera_id].reshape(3, 3)[:, 2]
    angular_error = float(np.arccos(np.clip(np.dot(forward, direction), -1.0, 1.0)))
    return q, angular_error


def camera_pose_ik(
    mujoco,
    model,
    data,
    camera_id: int,
    camera_position: np.ndarray,
    look_at: np.ndarray,
    seed: np.ndarray,
    *,
    iters: int = 320,
    damping: float = 0.06,
    orientation_weight: float = 0.55,
) -> tuple[np.ndarray, float, float]:
    """Solve an observation-derived wrist-camera position and look direction.

    Inputs:
        camera_position: desired world position outside an observed occluder
            silhouette. It is computed from RGB-D clutter bounds, not object
            truth.
        look_at: center of one hidden-space shadow cell.
        seed: six-joint robot pose; the gripper joint remains unchanged.

    Output:
        Refined qpose, camera position error in metres, and angular look-at
        error in radians. Callers reject inaccurate or unsafe candidates.

    English contract / 英文契约:
        Purpose: ``camera_pose_ik`` implements the camera pose ik step.
        Inputs: ``mujoco``, ``model``, ``data``, ``camera_id``, ``camera_position``, ``look_at``, ``seed``, ``iters``, ``damping``, ``orientation_weight``.
        Output: Returns ``tuple[np.ndarray, float, float]``.
        Flow: directly calls ``mujoco.MjData``, ``np.asarray(seed, dtype=np.float64).copy``, ``np.asarray``, ``int``, ``range``, ``set_robot_only_state``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``camera_pose_ik`` 实现相机`pose`逆运动学步骤。
        输入：``mujoco``、``model``、``data``、``camera_id``、``camera_position``、``look_at``、``seed``、``iters``、``damping``、``orientation_weight``。
        输出：返回 ``tuple[np.ndarray, float, float]``。
        流程：直接调用 ``mujoco.MjData``、``np.asarray(seed, dtype=np.float64).copy``、``np.asarray``、``int``、``range``、``set_robot_only_state``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    scratch = mujoco.MjData(model)
    q = np.asarray(seed, dtype=np.float64).copy()
    desired_position = np.asarray(camera_position, dtype=np.float64)
    target = np.asarray(look_at, dtype=np.float64)
    camera_body_id = int(model.cam_bodyid[camera_id])
    joint_min = np.asarray(model.jnt_range[:5, 0], dtype=np.float64)
    joint_max = np.asarray(model.jnt_range[:5, 1], dtype=np.float64)

    for _ in range(iters):
        set_robot_only_state(mujoco, model, scratch, q)
        current_position = scratch.cam_xpos[camera_id].copy()
        position_error = desired_position - current_position
        direction = target - current_position
        direction /= max(float(np.linalg.norm(direction)), 1e-9)
        forward = -scratch.cam_xmat[camera_id].reshape(3, 3)[:, 2]
        angular_error_vector = np.cross(forward, direction)
        if float(np.linalg.norm(position_error)) < 0.003 and float(np.linalg.norm(angular_error_vector)) < 0.025:
            break
        position_jac = np.zeros((3, model.nv), dtype=np.float64)
        angular_jac = np.zeros((3, model.nv), dtype=np.float64)
        mujoco.mj_jac(
            model,
            scratch,
            position_jac,
            angular_jac,
            current_position,
            camera_body_id,
        )
        jac = np.vstack([position_jac[:, :5], orientation_weight * angular_jac[:, :5]])
        error = np.concatenate([position_error, orientation_weight * angular_error_vector])
        delta = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), error)
        q[:5] = np.clip(q[:5] + np.clip(delta, -0.10, 0.10), joint_min, joint_max)

    set_robot_only_state(mujoco, model, scratch, q)
    current_position = scratch.cam_xpos[camera_id].copy()
    direction = target - current_position
    direction /= max(float(np.linalg.norm(direction)), 1e-9)
    forward = -scratch.cam_xmat[camera_id].reshape(3, 3)[:, 2]
    position_error = float(np.linalg.norm(desired_position - current_position))
    angular_error = float(np.arccos(np.clip(np.dot(forward, direction), -1.0, 1.0)))
    return q, position_error, angular_error


def _blocker_view_geometry_records(
    scan: dict[str, object],
    blocker_name: str,
) -> list[dict[str, object]]:
    """Summarize one blocker's geometry independently in every RGB-D view.

    Inputs / 输入:
        The merged scan and a segmentation-derived blocker name. Raw view
        points remain in world coordinates and no simulator body pose is read.
        融合扫描与分割得到的障碍名称；只读世界坐标观测点，
        不读取仿真物体位姿真值。

    Outputs / 输出:
        One robust center, sorted XY footprint extent, vertical extent, major
        XY axis, and aspect ratio per source view. Sparse views are omitted.
        每个有效视角的稳健中心、XY 尺寸、高度、长轴和长宽比；
        过于稀疏的视角不参与一致性判断。
    """

    records: list[dict[str, object]] = []
    for view_index, view in enumerate(scan.get("_raw_view_outputs", []) or []):
        if not isinstance(view, dict):
            continue
        source_name = str(
            view.get("source_view_name", view.get("name", f"view_{view_index}"))
        )
        for item in view.get("clutter", []) or []:
            item_name = (
                str(item.get("name", ""))
                if isinstance(item, dict)
                else str(getattr(item, "name", ""))
            )
            if item_name != str(blocker_name):
                continue
            raw_points = (
                item.get("points", np.empty((0, 3)))
                if isinstance(item, dict)
                else getattr(item, "points", np.empty((0, 3)))
            )
            points = np.asarray(raw_points, dtype=np.float64).reshape(-1, 3)
            points = points[np.all(np.isfinite(points), axis=1)]
            if len(points) < 8:
                continue

            center = np.median(points, axis=0)
            centered_xy = points[:, :2] - center[:2]
            covariance = centered_xy.T @ centered_xy / max(len(points) - 1, 1)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            order = np.argsort(eigenvalues)[::-1]
            axes = eigenvectors[:, order]
            if float(np.linalg.det(axes)) < 0.0:
                axes[:, 1] *= -1.0
            local_xy = centered_xy @ axes
            low_xy, high_xy = np.percentile(local_xy, [2.0, 98.0], axis=0)
            extent_xy = np.maximum(
                high_xy - low_xy,
                float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004)),
            )
            if extent_xy[1] > extent_xy[0]:
                extent_xy = extent_xy[::-1]
                axes = axes[:, [1, 0]]
                axes[:, 1] *= -1.0
            low_z, high_z = np.percentile(points[:, 2], [2.0, 98.0])
            records.append(
                {
                    "source_view_name": source_name,
                    "center": center,
                    "extent_xy": np.asarray(extent_xy, dtype=np.float64),
                    "extent_z": max(
                        float(high_z - low_z),
                        float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004)),
                    ),
                    "major_axis_xy": np.asarray(axes[:, 0], dtype=np.float64),
                    "aspect_ratio": float(
                        extent_xy[0] / max(float(extent_xy[1]), 1e-9)
                    ),
                    "point_count": int(len(points)),
                    "points": points,
                }
            )
    return records


def _voxel_component_summary(occupancy) -> dict[str, object]:
    """Measure disconnected regions in one suspicious fused voxel cloud.

    The check uses a two-voxel Chebyshev neighborhood. It is intentionally
    called only after a cross-view span disagreement, so ordinary visibility
    gaps on a valid object do not add cost or reject geometry by themselves.
    检查使用两个体素的 Chebyshev 邻域，且只在跨视角跨度异常
    时执行；正常遮挡造成的表面空洞不会单独触发拒绝。
    """

    indices = np.asarray(occupancy.voxel_indices, dtype=np.int64).reshape(-1, 3)
    count = int(len(indices))
    if count == 0:
        return {
            "component_check_performed": True,
            "voxel_component_count": 0,
            "significant_component_count": 0,
            "largest_component_ratio": 0.0,
        }

    parent = list(range(count))

    def find(index: int) -> int:
        """Return the component root with path compression. / 返回连通分量根节点并压缩路径。"""

        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        """Merge two voxel components. / 合并两个体素连通分量。"""

        first_root, second_root = find(first), find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    by_key = {tuple(int(value) for value in key): index for index, key in enumerate(indices)}
    offsets = [
        (dx, dy, dz)
        for dx in range(-2, 3)
        for dy in range(-2, 3)
        for dz in range(-2, 3)
        if (dx, dy, dz) != (0, 0, 0)
    ]
    for index, key_array in enumerate(indices):
        key = tuple(int(value) for value in key_array)
        for offset in offsets:
            neighbor = by_key.get(
                (key[0] + offset[0], key[1] + offset[1], key[2] + offset[2])
            )
            if neighbor is not None and neighbor > index:
                union(index, neighbor)

    sizes: dict[int, int] = {}
    for index in range(count):
        root = find(index)
        sizes[root] = sizes.get(root, 0) + 1
    ordered_sizes = sorted(sizes.values(), reverse=True)
    significant_minimum = max(3, int(np.ceil(0.05 * count)))
    significant_count = sum(size >= significant_minimum for size in ordered_sizes)
    return {
        "component_check_performed": True,
        "voxel_component_count": int(len(ordered_sizes)),
        "significant_component_count": int(significant_count),
        "largest_component_ratio": float(ordered_sizes[0] / count),
    }


def _cumulative_obb_convergence(
    occupancy,
    view_records: Sequence[dict[str, object]],
) -> dict[str, object]:
    """Compare the fused OBB before and after the newest distinct observation.

    Inputs / 输入:
        Final observation-only occupancy and ordered per-view point records.
        最终纯观测占用和按拍摄顺序排列的逐视角点云。
    Outputs / 输出:
        Center, size, and identifiable-yaw changes caused by the newest view.
        返回最新视角加入前后 OBB 的中心、尺寸和可辨识方向变化。

    Repeated captures with the same source name replace older evidence. The
    comparison uses no fixed view-count target and no object truth.
    同名重拍只保留最新证据；判断不要求固定视角数，也不读取物体真值。
    """

    distinct: dict[str, dict[str, object]] = {}
    for record in view_records:
        distinct[str(record["source_view_name"])] = record
    records = list(distinct.values())
    base = {
        "obb_convergence_available": len(records) >= 2,
        "obb_converged": False,
        "obb_center_shift_m": None,
        "obb_center_shift_ratio": None,
        "obb_size_change_ratio": None,
        "obb_yaw_change_deg": None,
        "obb_yaw_change_observable": False,
    }
    if len(records) < 2:
        return base

    previous_points = np.vstack(
        [np.asarray(record["points"], dtype=np.float64) for record in records[:-1]]
    )
    previous = build_occupancy(
        str(occupancy.name),
        previous_points,
        source_views=[str(record["source_view_name"]) for record in records[:-1]],
        voxel_size=float(occupancy.voxel_size),
        min_points=8,
        support_plane_z=float(occupancy.z_range[0]),
    )
    current_center = np.asarray(occupancy.center, dtype=np.float64)
    previous_center = np.asarray(previous.center, dtype=np.float64)
    center_shift = float(np.linalg.norm(current_center - previous_center))
    footprint_radius = max(
        float(np.linalg.norm(np.asarray(occupancy.obb_half_xy, dtype=np.float64))),
        float(occupancy.voxel_size),
    )
    center_shift_ratio = center_shift / footprint_radius

    current_size = np.array(
        [
            2.0 * float(occupancy.obb_half_xy[0]),
            2.0 * float(occupancy.obb_half_xy[1]),
            float(np.ptp(occupancy.z_range)),
        ],
        dtype=np.float64,
    )
    previous_size = np.array(
        [
            2.0 * float(previous.obb_half_xy[0]),
            2.0 * float(previous.obb_half_xy[1]),
            float(np.ptp(previous.z_range)),
        ],
        dtype=np.float64,
    )
    size_change_ratio = float(
        np.max(
            np.abs(current_size - previous_size)
            / np.maximum(current_size, float(occupancy.voxel_size))
        )
    )

    minimum_axis_aspect = float(cfg.PREPUSH_BLOCKER_MIN_AXIS_ASPECT_RATIO)
    current_aspect = float(
        occupancy.obb_half_xy[0] / max(float(occupancy.obb_half_xy[1]), 1e-9)
    )
    previous_aspect = float(
        previous.obb_half_xy[0] / max(float(previous.obb_half_xy[1]), 1e-9)
    )
    yaw_observable = bool(
        current_aspect >= minimum_axis_aspect
        and previous_aspect >= minimum_axis_aspect
    )
    yaw_change = 0.0
    if yaw_observable:
        current_axis = np.asarray(occupancy.obb_axes_xy, dtype=np.float64)[:, 0]
        previous_axis = np.asarray(previous.obb_axes_xy, dtype=np.float64)[:, 0]
        cosine = float(np.clip(abs(np.dot(current_axis, previous_axis)), 0.0, 1.0))
        yaw_change = float(np.rad2deg(np.arccos(cosine)))

    converged = bool(
        center_shift_ratio <= float(cfg.PREPUSH_OBB_MAX_CENTER_SHIFT_RATIO)
        and size_change_ratio <= float(cfg.PREPUSH_OBB_MAX_SIZE_CHANGE_RATIO)
        and (
            not yaw_observable
            or yaw_change <= float(cfg.PREPUSH_OBB_MAX_YAW_CHANGE_DEG)
        )
    )
    return {
        **base,
        "obb_converged": converged,
        "obb_center_shift_m": center_shift,
        "obb_center_shift_ratio": float(center_shift_ratio),
        "obb_size_change_ratio": size_change_ratio,
        "obb_yaw_change_deg": yaw_change,
        "obb_yaw_change_observable": yaw_observable,
    }


def _obb_surface_fit(occupancy) -> dict[str, object]:
    """Measure how closely observed voxels lie on the six fitted OBB faces.

    Inputs / 输入:
        Fused occupancy voxels and its observation-derived OBB.
        融合占用体素及其纯观测 OBB。
    Outputs / 输出:
        Median/P90 nearest-face residual and supported-point ratio.
        返回点到最近盒面的中位/P90 残差及受表面支持的点比例。
    """

    points = np.asarray(occupancy.voxel_points, dtype=np.float64).reshape(-1, 3)
    base = {
        "obb_surface_fit_available": len(points) >= 8,
        "obb_surface_fit": False,
        "obb_surface_residual_median_m": None,
        "obb_surface_residual_p90_m": None,
        "obb_surface_support_ratio": 0.0,
    }
    if len(points) < 8:
        return base

    local_xy = (
        points[:, :2] - np.asarray(occupancy.obb_center_xy, dtype=np.float64)
    ) @ np.asarray(occupancy.obb_axes_xy, dtype=np.float64)
    half_xy = np.asarray(occupancy.obb_half_xy, dtype=np.float64)
    z_min, z_max = (float(value) for value in occupancy.z_range)
    distances = np.column_stack(
        [
            np.abs(local_xy[:, 0] + half_xy[0]),
            np.abs(local_xy[:, 0] - half_xy[0]),
            np.abs(local_xy[:, 1] + half_xy[1]),
            np.abs(local_xy[:, 1] - half_xy[1]),
            np.abs(points[:, 2] - z_min),
            np.abs(points[:, 2] - z_max),
        ]
    )
    residual = np.min(distances, axis=1)
    median = float(np.median(residual))
    p90 = float(np.percentile(residual, 90.0))
    voxel = max(float(occupancy.voxel_size), 1e-6)
    support_band = float(cfg.PREPUSH_OBB_SURFACE_BAND_VOXELS) * voxel
    support_ratio = float(np.mean(residual <= support_band))
    fitted = bool(
        p90 <= float(cfg.PREPUSH_OBB_MAX_SURFACE_P90_VOXELS) * voxel
        and support_ratio >= float(cfg.PREPUSH_OBB_MIN_SURFACE_SUPPORT_RATIO)
    )
    return {
        **base,
        "obb_surface_fit": fitted,
        "obb_surface_residual_median_m": median,
        "obb_surface_residual_p90_m": p90,
        "obb_surface_support_ratio": support_ratio,
    }


def _obb_expansion_support(occupancy) -> dict[str, object]:
    """Check whether measured face segments constrain all six OBB directions.

    A face is supported only when several boundary voxels span a meaningful
    part of a tangential dimension. Isolated extrema therefore cannot close an
    otherwise unseen side. / 只有多个边界体素覆盖足够长的切向范围时，
    才认为该方向已被表面约束；孤立极值点不能关闭未观测方向。
    """

    points = np.asarray(occupancy.voxel_points, dtype=np.float64).reshape(-1, 3)
    base = {
        "obb_expansion_support_available": len(points) >= 8,
        "obb_expansion_constrained": False,
        "obb_unconstrained_directions": [],
        "obb_face_support": {},
    }
    if len(points) < 8:
        return base

    local_xy = (
        points[:, :2] - np.asarray(occupancy.obb_center_xy, dtype=np.float64)
    ) @ np.asarray(occupancy.obb_axes_xy, dtype=np.float64)
    half_xy = np.asarray(occupancy.obb_half_xy, dtype=np.float64)
    z = points[:, 2]
    z_min, z_max = (float(value) for value in occupancy.z_range)
    z_extent = max(z_max - z_min, float(occupancy.voxel_size))
    voxel = max(float(occupancy.voxel_size), 1e-6)
    band = float(cfg.PREPUSH_OBB_SURFACE_BAND_VOXELS) * voxel
    minimum_points = int(cfg.PREPUSH_OBB_MIN_FACE_SUPPORT_POINTS)
    minimum_span = float(cfg.PREPUSH_OBB_MIN_FACE_SPAN_RATIO)

    support: dict[str, dict[str, object]] = {}
    for axis in (0, 1):
        tangent = 1 - axis
        tangent_extent = max(2.0 * float(half_xy[tangent]), voxel)
        opposing_faces_distinct = bool(2.0 * float(half_xy[axis]) > 2.0 * band)
        for sign, suffix in ((-1.0, "min"), (1.0, "max")):
            boundary = sign * float(half_xy[axis])
            mask = np.abs(local_xy[:, axis] - boundary) <= band
            count = int(np.count_nonzero(mask))
            tangent_ratio = (
                float(np.ptp(local_xy[mask, tangent])) / tangent_extent
                if count >= 2
                else 0.0
            )
            vertical_ratio = (
                float(np.ptp(z[mask])) / z_extent if count >= 2 else 0.0
            )
            name = f"axis_{axis}_{suffix}"
            support[name] = {
                "points": count,
                "tangent_span_ratio": tangent_ratio,
                "vertical_span_ratio": vertical_ratio,
                "opposing_faces_distinct": opposing_faces_distinct,
                "supported": bool(
                    opposing_faces_distinct
                    and count >= minimum_points
                    and max(tangent_ratio, vertical_ratio) >= minimum_span
                ),
            }

    # Raw segmented surface samples retain the support-edge points that robust
    # percentile clipping may remove by floating-point roundoff. They are used
    # only to prove a fitted Z face, never to refit or enlarge the OBB.
    # 原始分割表面保留稳健分位裁剪可能因浮点误差删除的支撑边缘点；
    # 此处只用于证明既有 Z 盒面，不会据此重新拟合或扩大 OBB。
    vertical_points = np.asarray(
        occupancy.raw_points,
        dtype=np.float64,
    ).reshape(-1, 3)
    vertical_local_xy = (
        vertical_points[:, :2]
        - np.asarray(occupancy.obb_center_xy, dtype=np.float64)
    ) @ np.asarray(occupancy.obb_axes_xy, dtype=np.float64)
    for boundary, name in ((z_min, "z_min"), (z_max, "z_max")):
        mask = np.abs(vertical_points[:, 2] - boundary) <= band
        count = int(np.count_nonzero(mask))
        span_ratios = [
            (
                float(np.ptp(vertical_local_xy[mask, axis]))
                / max(2.0 * float(half_xy[axis]), voxel)
                if count >= 2
                else 0.0
            )
            for axis in (0, 1)
        ]
        support[name] = {
            "points": count,
            "span_ratio_axis_0": span_ratios[0],
            "span_ratio_axis_1": span_ratios[1],
            "supported": bool(
                count >= minimum_points and max(span_ratios) >= minimum_span
            ),
        }

    unconstrained = [
        name for name, evidence in support.items() if not bool(evidence["supported"])
    ]
    return {
        **base,
        "obb_expansion_constrained": not unconstrained,
        "obb_unconstrained_directions": unconstrained,
        "obb_face_support": support,
    }


def _cross_view_geometry_consistency(
    occupancy,
    view_records: Sequence[dict[str, object]],
) -> dict[str, object]:
    """Compare fused OBB geometry with independently measured source views.

    A view count below two is reported as unavailable and is left to the
    existing source-view and angular-diversity gates. All ratios are normalized
    by observed object size; no object-category or simulator-size prior is used.
    少于两个有效视角时，由现有视角数和角度门控处理。所有比值
    都用观测到的物体尺寸归一化，不使用物体类别或仿真尺寸先验。
    """

    base = {
        "view_geometry_available": len(view_records) >= 2,
        "view_geometry_count": int(len(view_records)),
        "view_center_spread_m": 0.0,
        "view_center_spread_ratio": 0.0,
        "fused_to_view_extent_ratio": 1.0,
        "max_view_axis_deviation_deg": 0.0,
        "axis_consistency_views": 0,
        "component_check_performed": False,
        "voxel_component_count": None,
        "significant_component_count": None,
        "largest_component_ratio": None,
        "geometry_anomalous": False,
        "failed_gates": [],
        "diagnostic_warnings": [],
    }
    if len(view_records) < 2:
        return base

    centers = np.asarray([record["center"] for record in view_records], dtype=np.float64)
    median_center = np.median(centers, axis=0)
    center_spread = float(
        np.max(np.linalg.norm(centers[:, :2] - median_center[:2], axis=1))
    )
    view_extents_xy = np.asarray(
        [record["extent_xy"] for record in view_records], dtype=np.float64
    )
    view_radii = np.linalg.norm(view_extents_xy * 0.5, axis=1)
    median_radius = max(
        float(np.median(view_radii)),
        float(getattr(cfg, "OCCUPANCY_VOXEL_SIZE", 0.004)),
    )
    center_spread_ratio = center_spread / median_radius

    fused_xy = np.sort(2.0 * np.asarray(occupancy.obb_half_xy, dtype=np.float64))[::-1]
    largest_view_xy = np.maximum(
        np.max(view_extents_xy, axis=0),
        float(occupancy.voxel_size),
    )
    fused_z = max(float(np.ptp(occupancy.z_range)), float(occupancy.voxel_size))
    largest_view_z = max(
        max(float(record["extent_z"]) for record in view_records),
        float(occupancy.voxel_size),
    )
    fused_to_view_extent_ratio = float(
        max(np.max(fused_xy / largest_view_xy), fused_z / largest_view_z)
    )

    fused_aspect = float(fused_xy[0] / max(float(fused_xy[1]), 1e-9))
    minimum_axis_aspect = float(cfg.PREPUSH_BLOCKER_MIN_AXIS_ASPECT_RATIO)
    fused_axis = np.asarray(occupancy.obb_axes_xy, dtype=np.float64)[:, 0]
    axis_deviations = []
    if fused_aspect >= minimum_axis_aspect:
        for record in view_records:
            if float(record["aspect_ratio"]) < minimum_axis_aspect:
                continue
            axis = np.asarray(record["major_axis_xy"], dtype=np.float64)
            cosine = float(np.clip(abs(np.dot(fused_axis, axis)), 0.0, 1.0))
            axis_deviations.append(float(np.rad2deg(np.arccos(cosine))))
    max_axis_deviation = max(axis_deviations, default=0.0)

    center_consistent = center_spread_ratio <= float(
        cfg.PREPUSH_BLOCKER_MAX_VIEW_CENTER_SPREAD_RATIO
    )
    extent_consistent = fused_to_view_extent_ratio <= float(
        cfg.PREPUSH_BLOCKER_MAX_FUSED_VIEW_EXTENT_RATIO
    )
    axis_consistent = (
        len(axis_deviations) < 2
        or max_axis_deviation
        <= float(cfg.PREPUSH_BLOCKER_MAX_VIEW_AXIS_DEVIATION_DEG)
    )

    diagnostic_warnings: list[str] = []
    if not center_consistent:
        diagnostic_warnings.append("view_center_disagreement")
    component_summary = {
        "component_check_performed": False,
        "voxel_component_count": None,
        "significant_component_count": None,
        "largest_component_ratio": None,
    }
    if not extent_consistent:
        diagnostic_warnings.append("fused_view_extent_disagreement")
        component_summary = _voxel_component_summary(occupancy)
    failed_gates: list[str] = []
    if int(component_summary["significant_component_count"] or 0) > 1:
        failed_gates.append("disconnected_observed_geometry")
    if not axis_consistent:
        diagnostic_warnings.append("view_axis_disagreement")

    return {
        **base,
        "view_center_spread_m": center_spread,
        "view_center_spread_ratio": float(center_spread_ratio),
        "fused_to_view_extent_ratio": fused_to_view_extent_ratio,
        "max_view_axis_deviation_deg": float(max_axis_deviation),
        "axis_consistency_views": int(len(axis_deviations)),
        **component_summary,
        "geometry_anomalous": bool(failed_gates),
        "failed_gates": failed_gates,
        "diagnostic_warnings": diagnostic_warnings,
    }


def blocker_geometry_evidence(
    scan: dict[str, object],
    blocker_name: str,
) -> dict[str, object]:
    """Measure whether a blocker's RGB-D geometry has useful view diversity.

    Inputs / 输入:
        A merged observation-only scan and one segmentation-derived blocker
        name. Camera positions come from robot forward kinematics recorded at
        capture time; object pose truth is never read.
        输入为融合后的纯观测扫描和一个由分割得到的障碍名称。相机位置
        来自拍摄时的机器人正运动学，不读取物体真值。

    Outputs / 输出:
        Source-view count, view diversity, cross-view center/extent/axis
        consistency, and an on-demand connected-component audit when the fused
        span is suspicious. ``geometry_anomalous`` is a hard pre-push signal:
        callers must refine or reject instead of planning with that OBB.
        返回来源视角数、视角多样性、跨视角中心/尺寸/主轴一致性，
        并在融合跨度异常时执行连通区检查。``geometry_anomalous`` 是
        推动前硬信号：调用方必须先补扫或拒绝，不得直接使用该 OBB。
    """

    occupancy = dict(scan.get("occupancies", {}) or {}).get(str(blocker_name))
    if occupancy is None:
        return {
            "blocker": str(blocker_name),
            "available": False,
            "sufficient": False,
            "reason": "missing_observed_occupancy",
            "source_views": 0,
            "angular_span_rad": 0.0,
            "angular_span_deg": 0.0,
            "raw_robust_extent_ratio": float("inf"),
        }

    center = np.asarray(occupancy.center, dtype=np.float64)
    bearings: list[float] = []
    source_names: set[str] = set()
    for view in scan.get("views", []) or []:
        if str(blocker_name) not in {
            str(name) for name in view.get("clutter_names", [])
        }:
            continue
        camera = np.asarray(view.get("camera_position", np.empty(0)), dtype=np.float64)
        if camera.shape != (3,) or not np.all(np.isfinite(camera)):
            continue
        delta = camera[:2] - center[:2]
        if float(np.linalg.norm(delta)) <= 1e-6:
            continue
        bearings.append(float(np.arctan2(delta[1], delta[0])))
        source_names.add(str(view.get("source_view_name", view.get("name", "unknown"))))

    angular_span = 0.0
    for index, first in enumerate(bearings):
        for second in bearings[index + 1 :]:
            difference = abs(first - second) % (2.0 * np.pi)
            angular_span = max(angular_span, min(difference, 2.0 * np.pi - difference))

    raw_extent = np.maximum(
        np.asarray(occupancy.raw_maxs, dtype=np.float64)
        - np.asarray(occupancy.raw_mins, dtype=np.float64),
        float(occupancy.voxel_size),
    )
    robust_extent = np.maximum(
        np.asarray(occupancy.robust_maxs, dtype=np.float64)
        - np.asarray(occupancy.robust_mins, dtype=np.float64),
        float(occupancy.voxel_size),
    )
    extent_ratio = float(np.max(raw_extent / robust_extent))
    view_records = _blocker_view_geometry_records(scan, blocker_name)
    view_consistency = _cross_view_geometry_consistency(
        occupancy,
        view_records,
    )
    convergence = _cumulative_obb_convergence(occupancy, view_records)
    surface_fit = _obb_surface_fit(occupancy)
    expansion_support = _obb_expansion_support(occupancy)
    enough_views = len(source_names) >= int(cfg.PREPUSH_BLOCKER_MIN_SOURCE_VIEWS)
    enough_angle = angular_span >= np.deg2rad(
        float(cfg.PREPUSH_BLOCKER_MIN_ANGULAR_SPAN_DEG)
    )
    stable_extent = extent_ratio <= float(
        cfg.PREPUSH_BLOCKER_MAX_RAW_ROBUST_EXTENT_RATIO
    )
    geometry_anomalous = bool(view_consistency["geometry_anomalous"])
    geometry_evidence_available = bool(
        convergence["obb_convergence_available"]
        and surface_fit["obb_surface_fit_available"]
        and expansion_support["obb_expansion_support_available"]
    )
    geometry_sufficient = bool(
        geometry_evidence_available
        and convergence["obb_converged"]
        and surface_fit["obb_surface_fit"]
        and expansion_support["obb_expansion_constrained"]
    )
    legacy_geometry_sufficient = bool(
        enough_views and enough_angle and not occupancy.uncertain
    )
    sufficient = bool(
        stable_extent
        and not geometry_anomalous
        and (
            geometry_sufficient
            if geometry_evidence_available
            else legacy_geometry_sufficient
        )
    )
    failed_gates: list[str] = []
    diagnostic_warnings: list[str] = []
    if not enough_views:
        diagnostic_warnings.append("too_few_source_views")
    if not enough_angle:
        diagnostic_warnings.append("insufficient_angular_diversity")
    if not stable_extent:
        failed_gates.append("raw_robust_extent_disagreement")
    if geometry_evidence_available:
        if not convergence["obb_converged"]:
            failed_gates.append("obb_not_converged")
        if not surface_fit["obb_surface_fit"]:
            failed_gates.append("obb_surface_fit_insufficient")
        if not expansion_support["obb_expansion_constrained"]:
            directions = "+".join(
                str(item)
                for item in expansion_support["obb_unconstrained_directions"]
            )
            failed_gates.append(f"obb_unconstrained_expansion:{directions}")
    else:
        if not enough_views:
            failed_gates.append("too_few_source_views")
        if not enough_angle:
            failed_gates.append("insufficient_angular_diversity")
        if occupancy.uncertain:
            failed_gates.append("occupancy_uncertain")
    failed_gates.extend(str(item) for item in view_consistency["failed_gates"])
    return {
        "blocker": str(blocker_name),
        "available": True,
        "sufficient": sufficient,
        "reason": "sufficient" if sufficient else ",".join(failed_gates),
        "source_views": len(source_names),
        "source_view_names": sorted(source_names),
        "angular_span_rad": float(angular_span),
        "angular_span_deg": float(np.rad2deg(angular_span)),
        "raw_robust_extent_ratio": extent_ratio,
        "occupancy_confidence": float(occupancy.confidence),
        "occupancy_uncertain": bool(occupancy.uncertain),
        "occupancy_uncertainty_overridden": bool(
            occupancy.uncertain and geometry_sufficient
        ),
        "geometry_evidence_available": geometry_evidence_available,
        "geometry_sufficient": geometry_sufficient,
        "view_count_and_angle_diagnostic_only": geometry_evidence_available,
        **view_consistency,
        **convergence,
        **surface_fit,
        **expansion_support,
        "diagnostic_warnings": [
            *diagnostic_warnings,
            *(
                str(item)
                for item in view_consistency.get("diagnostic_warnings", [])
            ),
        ],
    }


def blocker_geometry_refinement_candidates(
    mujoco,
    model,
    data,
    scan: dict[str, object],
    blocker_name: str,
    visited_qposes: Sequence[np.ndarray] = (),
) -> list[BlockerGeometryViewCandidate]:
    """Generate reachable side/over views of one observed blocker.

    Inputs / 输入:
        Robot kinematics, the latest RGB-D scan, the selected blocker name, and
        already visited joint poses. Candidate camera goals are built from the
        observed OBB axes and bounds only.
        输入机器人运动学、最新 RGB-D 扫描、待推障碍名称和已访问关节
        位姿；相机目标只由观测 OBB 的轴和边界构造。

    Outputs / 输出:
        IK-feasible candidates sorted by angular novelty and IK error. They are
        not executable until the shared safe-route planner accepts them.
        返回按视角新颖度和 IK 误差排序的可达候选；共享安全路线规划器
        通过前不得执行。
    """

    occupancy = dict(scan.get("occupancies", {}) or {}).get(str(blocker_name))
    if occupancy is None:
        return []
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
    if camera_id < 0:
        return []

    center = np.asarray(occupancy.center, dtype=np.float64)
    look_at = center.copy()
    look_at[2] = float(
        occupancy.robust_mins[2]
        + 0.55 * (occupancy.robust_maxs[2] - occupancy.robust_mins[2])
    )
    observed_bearings: list[float] = []
    for view in scan.get("views", []) or []:
        if str(blocker_name) not in {
            str(name) for name in view.get("clutter_names", [])
        }:
            continue
        camera = np.asarray(view.get("camera_position", np.empty(0)), dtype=np.float64)
        if camera.shape == (3,):
            delta = camera[:2] - center[:2]
            if float(np.linalg.norm(delta)) > 1e-6:
                observed_bearings.append(float(np.arctan2(delta[1], delta[0])))

    axes = np.asarray(occupancy.obb_axes_xy, dtype=np.float64)
    directions = [axes[:, 0], -axes[:, 0], axes[:, 1], -axes[:, 1]]
    seeds = (
        np.asarray(robot_observation.HOME, dtype=np.float64),
        np.asarray(data.qpos[:6], dtype=np.float64),
    )
    candidates: list[BlockerGeometryViewCandidate] = []
    for direction_index, direction_xy in enumerate(directions):
        direction = np.asarray(direction_xy, dtype=np.float64)
        bearing = float(np.arctan2(direction[1], direction[0]))
        if observed_bearings:
            novelty = min(
                min(abs(bearing - old) % (2.0 * np.pi), 2.0 * np.pi - abs(bearing - old) % (2.0 * np.pi))
                for old in observed_bearings
            )
        else:
            novelty = np.pi
        projected_half = _projected_half_extent(occupancy.obb_half_xy, direction)
        goals = (
            (
                "side",
                center[:2] + direction * (projected_half + 0.060),
                max(float(occupancy.robust_maxs[2]) + 0.055, 0.185),
            ),
            (
                "over",
                center[:2] + direction * max(0.008, 0.45 * projected_half),
                max(float(occupancy.robust_maxs[2]) + 0.090, 0.220),
            ),
        )
        for mode, camera_xy, camera_z in goals:
            camera_position = np.array(
                [camera_xy[0], camera_xy[1], camera_z], dtype=np.float64
            )
            solutions = [
                camera_pose_ik(
                    mujoco,
                    model,
                    data,
                    camera_id,
                    camera_position,
                    look_at,
                    seed,
                )
                for seed in seeds
            ]
            qpose, position_error, angular_error = min(
                solutions,
                key=lambda item: float(item[1]) + 0.08 * float(item[2]),
            )
            if position_error > 0.035 or angular_error > 0.25:
                continue
            if any(
                float(np.linalg.norm(qpose[:5] - np.asarray(old)[:5]))
                < float(cfg.GLOBAL_VIEW_REPEAT_JOINT_DISTANCE)
                for old in visited_qposes
            ):
                continue
            if any(
                float(np.linalg.norm(qpose[:5] - item.qpos[:5])) < 0.05
                for item in candidates
            ):
                continue
            candidates.append(
                BlockerGeometryViewCandidate(
                    name=(
                        f"nbv_blocker_refine_{blocker_name}_"
                        f"axis_{direction_index}_{mode}"
                    ),
                    qpos=np.asarray(qpose, dtype=np.float64),
                    camera_position=camera_position,
                    look_at=look_at.copy(),
                    position_error=float(position_error),
                    angular_error=float(angular_error),
                    angular_novelty=float(novelty),
                )
            )
    candidates.sort(
        key=lambda item: (
            -float(item.angular_novelty),
            float(item.position_error) + 0.08 * float(item.angular_error),
            item.name,
        )
    )
    return candidates


def blocker_geometry_endpoint_reason(
    mujoco,
    model,
    data,
    scan: dict[str, object],
    blocker_name: str,
    qpose: np.ndarray,
) -> str | None:
    """Check that a routed endpoint can actually image the selected blocker.

    The check uses only observed blocker voxels, other observed occupancies, and
    robot FK. / 检查只使用障碍观测体素、其他观测占用和机器人正运动学。
    """

    occupancy = dict(scan.get("occupancies", {}) or {}).get(str(blocker_name))
    if occupancy is None:
        return "selected_blocker_occupancy_missing"
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
    if camera_id < 0:
        return "wrist_camera_missing"
    samples = np.asarray(occupancy.voxel_points, dtype=np.float64)
    if len(samples) > 256:
        sample_indices = np.linspace(0, len(samples) - 1, 256, dtype=int)
        samples = samples[sample_indices]
    scratch = mujoco.MjData(model)
    set_robot_only_state(mujoco, model, scratch, qpose)
    other_blockers = [
        blocker
        for blocker in scan.get("clutter", []) or []
        if str(getattr(blocker, "name", "")) != str(blocker_name)
    ]
    geometry = str(getattr(cfg, "ACTIVE_VIEW_OCCLUSION_GEOMETRY", "aabb")).lower()
    voxel_grid = _build_voxel_occlusion_grid(other_blockers) if geometry == "voxel" else None
    frustum_ratio, line_of_sight, visible_ratio, _ = _candidate_target_visibility(
        scratch.cam_xpos[camera_id].copy(),
        scratch.cam_xmat[camera_id].reshape(3, 3).copy(),
        float(model.cam_fovy[camera_id]),
        samples,
        other_blockers,
        voxel_grid,
    )
    if frustum_ratio < 0.10:
        return "selected_blocker_outside_frustum"
    if line_of_sight <= 0.0 or visible_ratio < 0.05:
        return "selected_blocker_not_visible"
    return None


def _rank_target_search_candidates(
    mujoco,
    model,
    data,
    scan: dict[str, object],
    visited_qposes: list[np.ndarray],
    visited_names: set[str],
    shadow_priorities: Sequence[tuple[str, int]] = (),
    failed_search_keys: set[tuple[str, str]] | None = None,
) -> tuple[list[ActiveViewCandidate], dict[str, object]]:
    """Rank dynamic views when the target has not yet been observed.

    The planner searches behind visible clutter using only sensor-derived
    geometry. It does not read target body pose, geom position, or qpos truth.

    English contract / 英文契约:
        Purpose: ``_rank_target_search_candidates`` implements the rank target search candidates step.
        Inputs: ``mujoco``, ``model``, ``data``, ``scan``, ``visited_qposes``, ``visited_names``.
        Output: Returns ``tuple[list[ActiveViewCandidate], dict[str, object]]``.
        Flow: directly calls ``mujoco.mj_name2id``, ``ValueError``, ``target_search_hypotheses``, ``','.join``, ``sorted``, ``str``; contains 12 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_rank_target_search_candidates`` 实现排序目标`search``candidates`步骤。
        输入：``mujoco``、``model``、``data``、``scan``、``visited_qposes``、``visited_names``。
        输出：返回 ``tuple[list[ActiveViewCandidate], dict[str, object]]``。
        流程：直接调用 ``mujoco.mj_name2id``、``ValueError``、``target_search_hypotheses``、``','.join``、``sorted``、``str``；包含 12 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
    if camera_id < 0:
        raise ValueError("active-view planner requires camera 'wrist_cam'")
    hypotheses = target_search_hypotheses(scan, data.cam_xpos[camera_id])
    failed_search_keys = failed_search_keys or set()
    priority_counts: dict[str, int] = {}
    for raw_name, raw_count in shadow_priorities:
        name = str(raw_name).strip()
        if name:
            priority_counts[name] = max(
                priority_counts.get(name, 0),
                max(0, int(raw_count)),
            )
    for hypothesis in hypotheses:
        priority_counts.setdefault(str(hypothesis["blocker"]), 0)
    ordered_priorities = tuple(
        sorted(priority_counts.items(), key=lambda item: (-item[1], item[0]))
    )
    priority_rank = {
        name: rank for rank, (name, _) in enumerate(ordered_priorities)
    }
    uncertainty = {
        "enabled": False,
        "reason": "target_search_behind_clutter" if hypotheses else "target_cloud_too_small",
        "unknown_surface_ratio": 1.0,
        "faces": [],
        "unknown_faces": [],
        "target_center": None,
        "occluded_by": ",".join(sorted({str(item["blocker"]) for item in hypotheses})),
        "shadow_priorities": [
            {
                "blocker": name,
                "hypothesis_cells": int(count),
                "priority_rank": int(priority_rank[name]),
            }
            for name, count in ordered_priorities
        ],
        "search_hypotheses": [
            {
                "blocker": str(item["blocker"]),
                "hypothesis_id": str(item["hypothesis_id"]),
                "mins": np.round(item["mins"], 5).tolist(),
                "maxs": np.round(item["maxs"], 5).tolist(),
            }
            for item in hypotheses
        ],
    }
    if not hypotheses:
        return [], uncertainty
    top_priority_blocker = ordered_priorities[0][0]

    target_samples = np.unique(
        np.round(np.vstack([_box_surface_samples(item["mins"], item["maxs"]) for item in hypotheses]), 9),
        axis=0,
    )
    target_cells: set[int] = set()
    for item in hypotheses:
        target_cells.update(_aabb_cells(item["mins"], item["maxs"], pad=0.012))
    blockers = list(scan.get("clutter", []) or [])
    occlusion_geometry = str(getattr(cfg, "ACTIVE_VIEW_OCCLUSION_GEOMETRY", "aabb")).lower()
    voxel_grid = _build_voxel_occlusion_grid(blockers) if occlusion_geometry == "voxel" else None
    current_cells = {int(cell) for cell in scan.get("workspace_cells", set())}
    total_cells = max(1, len(clutter_perception.workspace_grid()[0]))
    scratch = mujoco.MjData(model)
    ranked: list[ActiveViewCandidate] = []

    def add_search_candidate(
        name: str,
        q: np.ndarray,
        face: str,
        face_weight: float,
        look_at: np.ndarray,
        blocker_name: str,
        *,
        refine_look_at: bool = True,
    ) -> None:
        """Look at, score, and append one target-search pose.

        English contract / 英文契约:
            Purpose: ``_rank_target_search_candidates.add_search_candidate`` implements the add search candidate step.
            Inputs: ``name``, ``q``, ``face``, ``face_weight``, ``look_at``, ``refine_look_at``.
            Output: Returns ``None``.
            Flow: directly calls ``camera_look_at_ik``, ``any``, ``float``, ``np.linalg.norm``, ``set_robot_only_state``, ``clutter_perception.camera_workspace_cells``; contains 4 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``_rank_target_search_candidates.add_search_candidate`` 实现`add``search`候选步骤。
            输入：``name``、``q``、``face``、``face_weight``、``look_at``、``refine_look_at``。
            输出：返回 ``None``。
            流程：直接调用 ``camera_look_at_ik``、``any``、``float``、``np.linalg.norm``、``set_robot_only_state``、``clutter_perception.camera_workspace_cells``；包含 4 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """

        blocker_name = str(blocker_name)
        if name in visited_names or (blocker_name, str(face)) in failed_search_keys:
            return
        if refine_look_at:
            q, look_at_error = camera_look_at_ik(mujoco, model, data, camera_id, look_at, q)
        else:
            look_at_error = 0.0
        # A pose that cannot face the unknown region is not an informative
        # camera action, even if its nominal joint offset looked plausible.
        if look_at_error > 0.28:
            return
        if any(float(np.linalg.norm(q[:5] - old[:5])) < 0.10 for old in visited_qposes):
            return
        set_robot_only_state(mujoco, model, scratch, q)
        cells = clutter_perception.camera_workspace_cells(mujoco, model, scratch)
        workspace_gain = len(cells - current_cells) / total_cells
        target_overlap = _overlap_ratio(cells, target_cells)
        frustum_ratio, line_of_sight, visible_ratio, occluding = _candidate_target_visibility(
            scratch.cam_xpos[camera_id].copy(),
            scratch.cam_xmat[camera_id].reshape(3, 3).copy(),
            float(model.cam_fovy[camera_id]),
            target_samples,
            blockers,
            voxel_grid,
        )
        visibility = visible_ratio
        score = max(0.0, min(1.0, 0.82 * visibility + 0.12 * target_overlap + 0.06 * workspace_gain))
        ranked.append(
            ActiveViewCandidate(
                name=name,
                qpos=q,
                score=float(score),
                expected_gain=float(score),
                face=str(face),
                reason="target_search_behind_clutter",
                workspace_gain=float(workspace_gain),
                occlusion_gain=float(face_weight),
                repeat_penalty=0.0,
                frustum_target_overlap=float(target_overlap),
                frustum_boundary_overlap=float(target_overlap),
                visibility_score=float(visibility),
                target_surface_frustum_ratio=float(frustum_ratio),
                line_of_sight_score=float(line_of_sight),
                expected_visible_surface_ratio=float(visible_ratio),
                occluded_sample_ratio=float(max(0.0, frustum_ratio - visible_ratio)),
                path_safety_overlap=0.0,
                occluding_blockers=occluding,
                occlusion_geometry=occlusion_geometry,
                blocker_name=blocker_name,
                hypothesis_cells=int(priority_counts.get(blocker_name, 0)),
                shadow_priority_rank=int(
                    priority_rank.get(blocker_name, len(priority_rank))
                ),
                within_blocker_score=float(score),
            )
        )

    union_vantage = target_search_union_vantage(hypotheses)
    if union_vantage is not None:
        union_position, union_look_at = union_vantage
        union_seeds = (
            np.asarray(robot_observation.HOME, dtype=np.float64),
            np.asarray(data.qpos[:6], dtype=np.float64),
        )
        union_solutions = [
            camera_pose_ik(
                mujoco,
                model,
                data,
                camera_id,
                union_position,
                union_look_at,
                seed,
            )
            for seed in union_seeds
        ]
        union_q, position_error, angular_error = min(
            union_solutions,
            key=lambda item: float(item[1]) + 0.08 * float(item[2]),
        )
        if position_error <= 0.030 and angular_error <= 0.22:
            add_search_candidate(
                "nbv_target_search_union_over_shadow",
                union_q,
                "occlusion_search_union",
                1.0,
                union_look_at,
                top_priority_blocker,
                refine_look_at=False,
            )

    for hypothesis in hypotheses:
        hypothesis_id = str(hypothesis["hypothesis_id"])
        label = f"occlusion_search_{hypothesis_id}"
        direction = np.asarray(hypothesis["away_direction"], dtype=np.float64)
        look_at = np.asarray(hypothesis["center"], dtype=np.float64)

        # The center shadow cell also produces one overhead peek. Unlike the
        # joint-offset family, this candidate explicitly positions the camera
        # beyond the observed blocker top and looks down into the shadow. Its
        # position comes entirely from the observed blocker AABB.
        if float(hypothesis["viewpoint_side"]) == 0.0:
            blocker_center = np.asarray(hypothesis["blocker_center"], dtype=np.float64)
            overhead_xy = blocker_center[:2] + direction[:2] * (
                0.55 * float(hypothesis["radial_half_extent"])
            )
            overhead_position = np.array(
                [
                    overhead_xy[0],
                    overhead_xy[1],
                    max(float(hypothesis["blocker_max_z"]) + 0.085, 0.215),
                ],
                dtype=np.float64,
            )
            overhead_seeds = (
                np.asarray(robot_observation.HOME, dtype=np.float64),
                np.asarray(data.qpos[:6], dtype=np.float64),
            )
            overhead_solutions = [
                camera_pose_ik(
                    mujoco,
                    model,
                    data,
                    camera_id,
                    overhead_position,
                    look_at,
                    seed,
                )
                for seed in overhead_seeds
            ]
            overhead_q, position_error, angular_error = min(
                overhead_solutions,
                key=lambda item: float(item[1]) + 0.08 * float(item[2]),
            )
            if position_error <= 0.025 and angular_error <= 0.20:
                add_search_candidate(
                    f"nbv_target_search_{hypothesis['blocker']}_over_shadow",
                    overhead_q,
                    label,
                    1.0,
                    look_at,
                    str(hypothesis["blocker"]),
                    refine_look_at=False,
                )
        for name, q, face, face_weight in _qposes_from_direction(model, label, direction, 0.9):
            add_search_candidate(
                name,
                q,
                face,
                face_weight,
                look_at,
                str(hypothesis["blocker"]),
            )

        # Generic high/side search lattice centered on the observed occlusion
        # bearing. This is generated online from clutter geometry; it is not a
        # named case pose or a target-truth look-at command.
        horizontal = direction[:2] / max(float(np.linalg.norm(direction[:2])), 1e-9)
        center_pan = float(np.clip(1.10 * horizontal[1] + 0.25 * horizontal[0], -1.15, 1.15))
        for pan_idx, pan_offset in enumerate((-0.90, -0.60, -0.30, 0.0, 0.30, 0.60, 0.90)):
            for lift_idx, (shoulder_offset, elbow_offset, wrist_offset) in enumerate(
                ((-0.55, 0.65, -0.75), (-0.35, 0.48, -0.58), (-0.18, 0.32, -0.42))
            ):
                for roll_idx, roll_offset in enumerate((-0.50, 0.0, 0.50)):
                    q = robot_observation.HOME + np.array(
                        [center_pan + pan_offset, shoulder_offset, elbow_offset, wrist_offset, roll_offset, 0.0],
                        dtype=np.float64,
                    )
                    q = np.clip(q, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
                    add_search_candidate(
                        f"nbv_target_search_{hypothesis_id}_p{pan_idx}_h{lift_idx}_r{roll_idx}",
                        q,
                        label,
                        0.9,
                        look_at,
                        str(hypothesis["blocker"]),
                    )
    ranked.sort(
        key=lambda item: (
            int(item.shadow_priority_rank),
            -float(item.within_blocker_score),
            item.name,
        )
    )
    return ranked, uncertainty


def target_search_candidate_tiers(
    candidates: Iterable[ActiveViewCandidate],
) -> tuple[tuple[ActiveViewCandidate, ...], ...]:
    """Group target-search candidates by hard shadow priority.

    Inputs / 输入:
        Candidates carrying ``shadow_priority_rank`` and an intra-blocker score.
    Outputs / 输出:
        Priority-ordered tiers; geometry and route-independent view quality
        orders candidates only inside a tier. / 按阴影优先级分层，
        候选质量只在同一障碍层内排序。
    """

    grouped: dict[int, list[ActiveViewCandidate]] = {}
    for candidate in candidates:
        grouped.setdefault(int(candidate.shadow_priority_rank), []).append(candidate)
    return tuple(
        tuple(
            sorted(
                grouped[rank],
                key=lambda item: (-float(item.within_blocker_score), item.name),
            )
        )
        for rank in sorted(grouped)
    )


def target_search_endpoint_metrics(
    mujoco,
    model,
    data,
    scan: dict[str, object],
    blocker_name: str,
    qpose: np.ndarray,
) -> dict[str, object]:
    """Measure the selected shadow at the route's actual endpoint.

    Inputs / 输入:
        Fused RGB-D scan, the blocker selected by shadow priority, and the
        route endpoint qpose. / 融合 RGB-D、按阴影收益选中的障碍及路由终点。
    Outputs / 输出:
        JSON-safe metrics containing ``reason``, frustum/line-of-sight/visible
        ratios, and ``score``. Safe-prefix endpoints are measured directly;
        they never inherit the full candidate endpoint's optimistic score.
        返回可序列化的拒绝原因、视锥/视线/可见比例和分数；安全前缀按真实
        截断终点重新测量，不继承完整候选终点的乐观分数。

    The helper uses only observed blocker geometry and robot FK. It is used
    after safe-prefix routing because a collision-free shortened route may no
    longer point at the shadow that justified the original candidate.
    """

    blocker_name = str(blocker_name).strip()
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
    if camera_id < 0:
        return {
            "reason": "wrist_camera_missing",
            "frustum_ratio": 0.0,
            "line_of_sight_ratio": 0.0,
            "visible_ratio": 0.0,
            "score": 0.0,
        }
    hypotheses = [
        item
        for item in target_search_hypotheses(scan, data.cam_xpos[camera_id])
        if str(item["blocker"]) == blocker_name
    ]
    if not hypotheses:
        return {
            "reason": "selected_shadow_missing",
            "frustum_ratio": 0.0,
            "line_of_sight_ratio": 0.0,
            "visible_ratio": 0.0,
            "score": 0.0,
        }
    samples = np.unique(
        np.round(
            np.vstack(
                [_box_surface_samples(item["mins"], item["maxs"]) for item in hypotheses]
            ),
            9,
        ),
        axis=0,
    )
    blockers = list(scan.get("clutter", []) or [])
    geometry = str(getattr(cfg, "ACTIVE_VIEW_OCCLUSION_GEOMETRY", "aabb")).lower()
    voxel_grid = _build_voxel_occlusion_grid(blockers) if geometry == "voxel" else None
    scratch = mujoco.MjData(model)
    set_robot_only_state(mujoco, model, scratch, qpose)
    frustum_ratio, line_of_sight, visible_ratio, _ = _candidate_target_visibility(
        scratch.cam_xpos[camera_id].copy(),
        scratch.cam_xmat[camera_id].reshape(3, 3).copy(),
        float(model.cam_fovy[camera_id]),
        samples,
        blockers,
        voxel_grid,
    )
    min_frustum = float(cfg.ACTIVE_VIEW_MIN_SURFACE_FRUSTUM_RATIO)
    min_line_of_sight = float(cfg.ACTIVE_VIEW_MIN_LINE_OF_SIGHT_RATIO)
    reason = None
    if frustum_ratio < min_frustum:
        reason = "selected_shadow_outside_frustum"
    elif visible_ratio < min_frustum or line_of_sight < min_line_of_sight:
        reason = "selected_shadow_not_visible"
    return {
        "reason": reason,
        "frustum_ratio": float(frustum_ratio),
        "line_of_sight_ratio": float(line_of_sight),
        "visible_ratio": float(visible_ratio),
        "score": float(visible_ratio if reason is None else 0.0),
    }


def target_search_endpoint_reason(
    mujoco,
    model,
    data,
    scan: dict[str, object],
    blocker_name: str,
    qpose: np.ndarray,
) -> str | None:
    """Return the stable endpoint rejection reason used by route planning.

    Inputs / 输入:
        The shared MuJoCo robot state, fused RGB-D scan, selected blocker name,
        and actual route endpoint qpose. / 共享机器人状态、融合 RGB-D、
        所选障碍名称以及路线真实终点关节姿态。
    Outputs / 输出:
        ``None`` for a useful visible endpoint, otherwise a stable reason code.
        终点可见且有用时返回 ``None``，否则返回稳定的拒绝原因码。
    """

    return target_search_endpoint_metrics(
        mujoco,
        model,
        data,
        scan,
        blocker_name,
        qpose,
    )["reason"]


def rank_active_view_candidates(
    mujoco,
    model,
    data,
    scan: dict[str, object],
    visited_qposes: list[np.ndarray],
    visited_names: set[str] | None = None,
    failed_faces: set[str] | None = None,
    minimum_target_points: int | None = None,
    path_safety_cells: set[int] | frozenset[int] | None = None,
    shadow_priorities: Sequence[tuple[str, int]] = (),
    failed_search_keys: set[tuple[str, str]] | None = None,
) -> tuple[list[ActiveViewCandidate], dict[str, object]]:
    """Rank dynamic next-best-view candidates from the current scan.

    Inputs:
        scan: merged perception state with target completion.
        visited_qposes: qposes already used for this scan episode.
        failed_faces: candidate face families whose latest real scan produced
            too little target evidence. These families are suppressed for the
            remainder of the episode to avoid repeating equivalent zero-gain
            wrist poses.
        path_safety_cells: optional coarse workplane cells belonging to the
            currently preferred provisional grasp-approach corridor. An empty
            value exactly preserves the previous ranking.

    Output:
        Ranked candidates and an uncertainty summary suitable for logs/debug.

    English contract / 英文契约:
        Purpose: ``rank_active_view_candidates`` implements the rank active view candidates step.
        Inputs: ``mujoco``, ``model``, ``data``, ``scan``, ``visited_qposes``, ``visited_names``, ``failed_faces``.
        Output: Returns ``tuple[list[ActiveViewCandidate], dict[str, object]]``.
        A target cloud below ``minimum_target_points`` remains search evidence,
        not a reliable object model, so candidates continue to cover every
        observation-derived blocker shadow.
        Flow: directly calls ``target_surface_uncertainty``, ``uncertainty.get``, ``_rank_target_search_candidates``, ``set``, ``_candidate_directions``, ``str``; contains 13 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``rank_active_view_candidates`` 实现排序主动视角`candidates`步骤。
        输入：``mujoco``、``model``、``data``、``scan``、``visited_qposes``、``visited_names``、``failed_faces``。
        输出：返回 ``tuple[list[ActiveViewCandidate], dict[str, object]]``。
        目标点数低于 ``minimum_target_points`` 时只算搜索线索，不算
        可靠目标模型；候选视角仍会覆盖全部由观测推导的障碍阴影。
        ``path_safety_cells`` 是可选的临时抓取接近走廊网格；为空时
        严格保留旧排名。
        流程：直接调用 ``target_surface_uncertainty``、``uncertainty.get``、``_rank_target_search_candidates``、``set``、``_candidate_directions``、``str``；包含 13 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    target_points = np.asarray(
        scan.get("target_points", np.empty((0, 3))),
        dtype=np.float64,
    )
    reliable_minimum = max(
        int(
            getattr(cfg, "MIN_TARGET_POINTS", 80)
            if minimum_target_points is None
            else minimum_target_points
        ),
        1,
    )
    uncertainty = target_surface_uncertainty(scan)
    if len(target_points) < reliable_minimum or not uncertainty.get("enabled"):
        return _rank_target_search_candidates(
            mujoco,
            model,
            data,
            scan,
            visited_qposes,
            visited_names or set(),
            shadow_priorities,
            failed_search_keys,
        )

    failed_faces = failed_faces or set()
    directions = [
        item for item in _candidate_directions(scan, uncertainty)
        if str(item[0]) not in failed_faces
    ]
    current_cells = {int(cell) for cell in scan.get("workspace_cells", set())}
    total_cells = max(1, len(clutter_perception.workspace_grid()[0]))
    target_cells = _target_visibility_cells(scan, uncertainty)
    boundary_cells = _boundary_visibility_cells(scan, uncertainty)
    requested_path_cells = {int(cell) for cell in (path_safety_cells or set())}
    target_samples = _target_surface_samples(uncertainty)
    blockers = list(scan.get("grasp_blockers", []) or scan.get("clutter", []) or [])
    occlusion_geometry = str(getattr(cfg, "ACTIVE_VIEW_OCCLUSION_GEOMETRY", "aabb")).lower()
    if occlusion_geometry not in {"aabb", "voxel"}:
        raise ValueError("ACTIVE_VIEW_OCCLUSION_GEOMETRY must be 'aabb' or 'voxel'")
    voxel_grid = _build_voxel_occlusion_grid(blockers) if occlusion_geometry == "voxel" else None
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
    if camera_id < 0:
        raise ValueError("active-view planner requires camera 'wrist_cam'")
    scratch = mujoco.MjData(model)
    ranked: list[ActiveViewCandidate] = []
    visited_names = visited_names or set()

    def append_candidate(
        name: str,
        q: np.ndarray,
        face: str,
        face_weight: float,
        *,
        reason: str | None = None,
    ) -> None:
        """Score one kinematically generated known-target camera pose.

        English contract / 英文契约:
            Purpose: ``rank_active_view_candidates.append_candidate`` implements the append candidate step.
            Inputs: ``name``, ``q``, ``face``, ``face_weight``, ``reason``.
            Output: Returns ``None``.
            Flow: directly calls ``any``, ``float``, ``np.linalg.norm``, ``set_robot_only_state``, ``clutter_perception.camera_workspace_cells``, ``len``; contains 3 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``rank_active_view_candidates.append_candidate`` 实现`append`候选步骤。
            输入：``name``、``q``、``face``、``face_weight``、``reason``。
            输出：返回 ``None``。
            流程：直接调用 ``any``、``float``、``np.linalg.norm``、``set_robot_only_state``、``clutter_perception.camera_workspace_cells``、``len``；包含 3 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """

        if name in visited_names:
            return
        if any(float(np.linalg.norm(q[:5] - old[:5])) < 0.10 for old in visited_qposes):
            return
        repeat_penalty = 0.0
        set_robot_only_state(mujoco, model, scratch, q)
        cells = clutter_perception.camera_workspace_cells(mujoco, model, scratch)
        workspace_gain = len(cells - current_cells) / total_cells
        target_overlap = _overlap_ratio(cells, target_cells)
        boundary_overlap = _overlap_ratio(cells, boundary_cells)
        path_safety_overlap = _overlap_ratio(cells, requested_path_cells)
        surface_frustum_ratio, line_of_sight_score, visible_surface_ratio, occluding_blockers = (
            _candidate_target_visibility(
                scratch.cam_xpos[camera_id].copy(),
                scratch.cam_xmat[camera_id].reshape(3, 3).copy(),
                float(model.cam_fovy[camera_id]),
                target_samples,
                blockers,
                voxel_grid,
            )
        )
        if bool(getattr(cfg, "ACTIVE_VIEW_OCCLUSION_FILTER_ENABLED", True)):
            visible_enough = (
                surface_frustum_ratio >= float(cfg.ACTIVE_VIEW_MIN_SURFACE_FRUSTUM_RATIO)
                and line_of_sight_score >= float(cfg.ACTIVE_VIEW_MIN_LINE_OF_SIGHT_RATIO)
            )
            visibility_score = visible_surface_ratio if visible_enough else 0.0
        else:
            visibility_score = max(target_overlap, boundary_overlap)
        occlusion_gain = 0.25 if str(face).startswith("occlusion_") else 0.0
        uncertainty_gain = min(1.0, 0.75 * float(face_weight) + occlusion_gain + 0.10 * workspace_gain)
        path_weight = (
            float(getattr(cfg, "HYBRID_NBV_PATH_SCORE_WEIGHT", 0.0))
            if requested_path_cells
            else 0.0
        )
        expected_gain = max(
            0.0,
            min(
                1.0,
                uncertainty_gain * visibility_score
                + path_weight * path_safety_overlap
                - repeat_penalty,
            ),
        )
        ranked.append(
            ActiveViewCandidate(
                name=name,
                qpos=q,
                score=float(expected_gain),
                expected_gain=float(expected_gain),
                face=str(face),
                reason=reason or ("unknown_surface" if not str(face).startswith("occlusion_") else "occlusion_boundary"),
                workspace_gain=float(workspace_gain),
                occlusion_gain=float(occlusion_gain),
                repeat_penalty=float(repeat_penalty),
                frustum_target_overlap=float(target_overlap),
                frustum_boundary_overlap=float(boundary_overlap),
                visibility_score=float(visibility_score),
                target_surface_frustum_ratio=float(surface_frustum_ratio),
                line_of_sight_score=float(line_of_sight_score),
                expected_visible_surface_ratio=float(visible_surface_ratio),
                occluded_sample_ratio=float(max(0.0, surface_frustum_ratio - visible_surface_ratio)),
                path_safety_overlap=float(path_safety_overlap),
                occluding_blockers=occluding_blockers,
                occlusion_geometry=occlusion_geometry,
            )
        )

    surface_directions = [item for item in directions if not str(item[0]).startswith("occlusion_")]
    occlusion_template_directions = [item for item in directions if str(item[0]).startswith("occlusion_")]
    for label, direction, weight in surface_directions:
        for name, q, face, face_weight in _qposes_from_direction(model, label, direction, weight):
            append_candidate(name, q, face, face_weight)

    target_center = np.asarray(uncertainty.get("target_center"), dtype=np.float64)
    if target_center.shape == (3,):
        nearby_blockers = sorted(
            blockers,
            key=lambda item: float(np.linalg.norm(np.asarray(item.center)[:2] - target_center[:2])),
        )[:3]
        camera_pose_candidates_before = len(ranked)
        for blocker in nearby_blockers:
            blocker_name = str(getattr(blocker, "name", "unknown"))
            face = f"occlusion_{blocker_name}_camera_pose"
            if face in failed_faces:
                continue
            for suffix, camera_position, look_at in known_target_vantage_specs(target_center, blocker):
                seeds = (
                    np.asarray(robot_observation.HOME, dtype=np.float64),
                    np.asarray(data.qpos[:6], dtype=np.float64),
                )
                solutions = [
                    camera_pose_ik(mujoco, model, data, camera_id, camera_position, look_at, seed)
                    for seed in seeds
                ]
                q, position_error, angular_error = min(
                    solutions,
                    key=lambda item: float(item[1]) + 0.08 * float(item[2]),
                )
                if position_error > 0.030 or angular_error > 0.22:
                    continue
                append_candidate(
                    f"nbv_occlusion_{blocker_name}_{suffix}",
                    q,
                    face,
                    1.0,
                    reason="occlusion_camera_pose",
                )
        camera_pose_candidate_count = len(ranked) - camera_pose_candidates_before
        # The old joint-offset occlusion family remains a reachability fallback,
        # but it must not compete with camera poses explicitly aligned to the
        # observed target/blocker geometry.
        if camera_pose_candidate_count == 0:
            for label, direction, weight in occlusion_template_directions:
                for name, q, face, face_weight in _qposes_from_direction(model, label, direction, weight):
                    append_candidate(name, q, face, face_weight, reason="occlusion_joint_template_fallback")

        completion_minimum = max(
            reliable_minimum,
            int(getattr(cfg, "CLUTTER_GRASP_READY_TARGET_POINTS", reliable_minimum)),
        )
        if not nearby_blockers and len(target_points) < completion_minimum:
            current_camera_position = np.asarray(
                data.cam_xpos[camera_id],
                dtype=np.float64,
            ).copy()
            for suffix, camera_position, look_at in unobstructed_target_completion_specs(
                target_center,
                current_camera_position,
            ):
                seeds = (
                    np.asarray(data.qpos[:6], dtype=np.float64),
                    np.asarray(robot_observation.HOME, dtype=np.float64),
                )
                solutions = [
                    camera_pose_ik(
                        mujoco,
                        model,
                        data,
                        camera_id,
                        camera_position,
                        look_at,
                        seed,
                    )
                    for seed in seeds
                ]
                q, position_error, angular_error = min(
                    solutions,
                    key=lambda item: float(item[1]) + 0.08 * float(item[2]),
                )
                if position_error > 0.030 or angular_error > 0.22:
                    continue
                append_candidate(
                    f"nbv_target_{suffix}",
                    q,
                    f"target_{suffix}",
                    0.30,
                    reason="target_point_completion",
                )

    ranked.sort(key=lambda item: item.score, reverse=True)
    return ranked, uncertainty
