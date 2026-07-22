"""Pre-execution robot-path checks against observed RGB-D occupancy.

Inputs:
    A MuJoCo robot model/current state, a commanded six-joint goal, and
    :class:`observed_occupancy.ObservedOccupancy` objects reconstructed from
    segmented wrist-camera point clouds.

Outputs:
    :class:`ObservedPathCheck` describing whether the interpolated robot path is
    clear and, when blocked, which observed object and robot collision geom
    caused rejection.

Only robot forward kinematics are read from MuJoCo. Object body pose, qpos,
contact truth, mass, and friction are never used by this planner. The runtime
contact guard remains the final safety interlock for perception/model error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

import config as cfg
from observed_occupancy import ObservedOccupancy


@dataclass(frozen=True)
class ObservedPathCheck:
    safe: bool
    blocker: str | None = None
    robot_geom: str | None = None
    sample_index: int | None = None
    sample_count: int = 0
    joint_fraction: float | None = None
    reason: str = "clear"

    def to_log(self) -> dict[str, object]:
        return {
            "safe": self.safe,
            "blocker": self.blocker or "-",
            "robot_geom": self.robot_geom or "-",
            "sample": (
                f"{self.sample_index + 1}/{self.sample_count}"
                if self.sample_index is not None
                else "-"
            ),
            "joint_fraction": (
                round(float(self.joint_fraction), 3)
                if self.joint_fraction is not None
                else "-"
            ),
            "reason": self.reason,
        }


def robot_collision_geom_ids(model) -> list[int]:
    """Return collidable geoms in the robot base subtree."""

    try:
        base_id = int(model.body("base").id)
    except KeyError:
        return []
    robot_bodies: set[int] = set()
    for body_id in range(model.nbody):
        current = int(body_id)
        while current > 0:
            if current == base_id:
                robot_bodies.add(int(body_id))
                break
            current = int(model.body_parentid[current])
    return [
        int(geom_id)
        for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) in robot_bodies
        and int(model.geom_contype[geom_id]) != 0
    ]


def _points_touch_geom(
    mujoco,
    geom_type: int,
    size: np.ndarray,
    position: np.ndarray,
    rotation: np.ndarray,
    rbound: float,
    points: np.ndarray,
    margin: float,
) -> bool:
    """Test observed world points against one MuJoCo primitive geometry."""

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return False
    local = (pts - np.asarray(position, dtype=np.float64)) @ np.asarray(rotation, dtype=np.float64)
    kind = int(geom_type)
    if kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return bool(np.any(np.linalg.norm(local, axis=1) <= float(size[0]) + margin))
    if kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        radial = np.linalg.norm(local[:, :2], axis=1)
        z_excess = np.maximum(np.abs(local[:, 2]) - float(size[1]), 0.0)
        distance = np.hypot(radial, z_excess)
        return bool(np.any(distance <= float(size[0]) + margin))
    if kind == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        radial = np.linalg.norm(local[:, :2], axis=1)
        return bool(
            np.any(
                (radial <= float(size[0]) + margin)
                & (np.abs(local[:, 2]) <= float(size[1]) + margin)
            )
        )
    if kind == int(mujoco.mjtGeom.mjGEOM_BOX):
        return bool(np.any(np.all(np.abs(local) <= np.asarray(size[:3]) + margin, axis=1)))
    if kind == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        radii = np.maximum(np.asarray(size[:3], dtype=np.float64) + margin, 1e-6)
        return bool(np.any(np.sum((local / radii) ** 2, axis=1) <= 1.0))
    # Meshes and uncommon primitives use MuJoCo's conservative bounding radius.
    return bool(np.any(np.linalg.norm(local, axis=1) <= float(rbound) + margin))


def check_observed_joint_path(
    mujoco,
    model,
    data,
    goal_q: np.ndarray,
    occupancies: Iterable[ObservedOccupancy],
    *,
    sample_step: float = cfg.ACTIVE_VIEW_PATH_SAMPLE_STEP,
    margin: float = cfg.ACTIVE_VIEW_PATH_OCCUPANCY_MARGIN,
) -> ObservedPathCheck:
    """Check a joint-interpolated scan path against observed object voxels."""

    objects = [item for item in occupancies if len(item.voxel_points)]
    if not objects:
        return ObservedPathCheck(safe=True, sample_count=0)
    start = np.asarray(data.qpos[:6], dtype=np.float64).copy()
    goal = np.asarray(goal_q, dtype=np.float64).reshape(-1)[:6]
    count = max(int(np.ceil(float(np.max(np.abs(goal - start))) / max(float(sample_step), 1e-4))), 1) + 1
    fractions = np.linspace(0.0, 1.0, count)
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    probe.qvel[:] = 0.0
    if model.na:
        probe.act[:] = data.act
    geom_ids = robot_collision_geom_ids(model)
    for sample_index, fraction in enumerate(fractions):
        probe.qpos[:6] = start + (goal - start) * float(fraction)
        mujoco.mj_forward(model, probe)
        for geom_id in geom_ids:
            position = probe.geom_xpos[geom_id]
            rotation = probe.geom_xmat[geom_id].reshape(3, 3)
            for occupancy in objects:
                if _points_touch_geom(
                    mujoco,
                    int(model.geom_type[geom_id]),
                    model.geom_size[geom_id],
                    position,
                    rotation,
                    float(model.geom_rbound[geom_id]),
                    occupancy.voxel_points,
                    float(margin) + occupancy.voxel_size * 0.5,
                ):
                    geom_name = model.geom(geom_id).name or f"geom{geom_id}"
                    return ObservedPathCheck(
                        safe=False,
                        blocker=occupancy.name,
                        robot_geom=geom_name,
                        sample_index=sample_index,
                        sample_count=count,
                        joint_fraction=float(fraction),
                        reason="observed_occupancy_collision",
                    )
    return ObservedPathCheck(safe=True, sample_count=count)
