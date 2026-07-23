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
        """Implement the module's to log operation.

        实现本模块的`to``log`功能。

        English contract / 英文契约:
            Purpose: ``ObservedPathCheck.to_log`` implements the to log step.
            Inputs: ``self``.
            Output: Returns ``dict[str, object]``.
            Flow: directly calls ``round``, ``float``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``ObservedPathCheck.to_log`` 实现`to``log`步骤。
            输入：``self``。
            输出：返回 ``dict[str, object]``。
            流程：直接调用 ``round``、``float``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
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
    """Return collidable geoms in the robot base subtree.

    English contract / 英文契约:
        Purpose: ``robot_collision_geom_ids`` implements the robot collision geom ids step.
        Inputs: ``model``.
        Output: Returns ``list[int]``.
        Flow: directly calls ``int``, ``model.body``, ``set``, ``range``, ``robot_bodies.add``; contains 4 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``robot_collision_geom_ids`` 实现`robot`碰撞`geom``ids`步骤。
        输入：``model``。
        输出：返回 ``list[int]``。
        流程：直接调用 ``int``、``model.body``、``set``、``range``、``robot_bodies.add``；包含 4 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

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


def _set_robot_only_state(mujoco, model, probe, qpose: np.ndarray) -> None:
    """Update robot FK without copying live object free-joint state.

    English contract / 英文契约:
        Purpose: ``_set_robot_only_state`` implements the set robot only state step.
        Inputs: ``mujoco``, ``model``, ``probe``, ``qpose``.
        Output: Returns ``None``.
        Flow: directly calls ``np.asarray(qpose, dtype=np.float64).reshape``, ``np.asarray``, ``min``, ``len``, ``mujoco.mj_forward``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_set_robot_only_state`` 实现`set``robot``only``state`步骤。
        输入：``mujoco``、``model``、``probe``、``qpose``。
        输出：返回 ``None``。
        流程：直接调用 ``np.asarray(qpose, dtype=np.float64).reshape``、``np.asarray``、``min``、``len``、``mujoco.mj_forward``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    q = np.asarray(qpose, dtype=np.float64).reshape(-1)
    nq = min(6, model.nq, len(q))
    nu = min(6, model.nu, len(q))
    probe.qpos[:nq] = q[:nq]
    if nu:
        probe.ctrl[:nu] = q[:nu]
    probe.qvel[:] = 0.0
    mujoco.mj_forward(model, probe)


def _workplane_cell_id(position: np.ndarray) -> int | None:
    """Implement the module's workplane cell id operation.

    实现本模块的`workplane``cell``id`功能。

    English contract / 英文契约:
        Purpose: ``_workplane_cell_id`` implements the workplane cell id step.
        Inputs: ``position``.
        Output: Returns ``int | None``.
        Flow: directly calls ``float``, ``len``, ``np.arange``, ``int``, ``np.floor``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_workplane_cell_id`` 实现`workplane``cell``id`步骤。
        输入：``position``。
        输出：返回 ``int | None``。
        流程：直接调用 ``float``、``len``、``np.arange``、``int``、``np.floor``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    resolution = float(cfg.WORKPLANE_GRID_RESOLUTION)
    cols = len(np.arange(cfg.PLATFORM_X_RANGE[0] + resolution * 0.5, cfg.PLATFORM_X_RANGE[1], resolution))
    rows = len(np.arange(cfg.PLATFORM_Y_RANGE[0] + resolution * 0.5, cfg.PLATFORM_Y_RANGE[1], resolution))
    ix = int(np.floor((float(position[0]) - cfg.PLATFORM_X_RANGE[0]) / resolution))
    iy = int(np.floor((float(position[1]) - cfg.PLATFORM_Y_RANGE[0]) / resolution))
    if ix < 0 or ix >= cols or iy < 0 or iy >= rows:
        return None
    return iy * cols + ix


def check_known_free_joint_path(
    mujoco,
    model,
    data,
    goal_q: np.ndarray,
    known_free_cells: Iterable[int],
    *,
    sample_step: float = cfg.ACTIVE_VIEW_PATH_SAMPLE_STEP,
    safe_z: float = cfg.GLOBAL_VIEW_UNKNOWN_PATH_SAFE_Z,
) -> ObservedPathCheck:
    """Hard-reject low robot-geometry motion through unobserved workplane cells.

    输入 / Input:
        Current robot state, candidate command, and fine-grid cells supported by
        real bare-platform RGB-D points.

    输出 / Output:
        ``safe=False`` when a low robot-geometry center enters a workspace cell that has
        not been observed as free. This is a hard gate, not a score penalty.
        机器人低位几何经过未观测网格时直接拒绝，不允许用信息收益抵消。

    English contract / 英文契约:
        Purpose: ``check_known_free_joint_path`` implements the check known free joint path step.
        Inputs: ``mujoco``, ``model``, ``data``, ``goal_q``, ``known_free_cells``, ``sample_step``, ``safe_z``.
        Output: Returns ``ObservedPathCheck``.
        Flow: directly calls ``int``, ``ObservedPathCheck``, ``np.asarray(data.qpos[:6], dtype=np.float64).copy``, ``np.asarray``, ``np.asarray(goal_q, dtype=np.float64).reshape``, ``max``; contains 6 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``check_known_free_joint_path`` 实现检查`known``free``joint`路径步骤。
        输入：``mujoco``、``model``、``data``、``goal_q``、``known_free_cells``、``sample_step``、``safe_z``。
        输出：返回 ``ObservedPathCheck``。
        流程：直接调用 ``int``、``ObservedPathCheck``、``np.asarray(data.qpos[:6], dtype=np.float64).copy``、``np.asarray``、``np.asarray(goal_q, dtype=np.float64).reshape``、``max``；包含 6 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    known = {int(cell) for cell in known_free_cells}
    if not known:
        return ObservedPathCheck(safe=False, reason="no_known_free_workplane")
    start = np.asarray(data.qpos[:6], dtype=np.float64).copy()
    goal = np.asarray(goal_q, dtype=np.float64).reshape(-1)[:6]
    count = max(
        int(np.ceil(float(np.max(np.abs(goal - start))) / max(float(sample_step), 1e-4))),
        1,
    ) + 1
    fractions = np.linspace(0.0, 1.0, count)
    probe = mujoco.MjData(model)
    guarded_geom_ids = robot_collision_geom_ids(model)
    if not guarded_geom_ids:
        return ObservedPathCheck(safe=False, reason="scan_robot_geoms_missing")
    # The robot can self-occlude the workplane directly below its geoms at the
    # current, already occupied start state. Preserve those exact cells as a
    # bounded exception; newly entered unknown cells remain forbidden.
    # 当前机器人会遮住正下方台面，只豁免起点自身所在网格，不扩张到相邻未知区。
    _set_robot_only_state(mujoco, model, probe, start)
    start_robot_cells = {
        cell
        for geom_id in guarded_geom_ids
        for cell in [_workplane_cell_id(probe.geom_xpos[geom_id])]
        if cell is not None
    }
    for sample_index, fraction in enumerate(fractions):
        _set_robot_only_state(mujoco, model, probe, start + (goal - start) * float(fraction))
        for geom_id in guarded_geom_ids:
            position = probe.geom_xpos[geom_id]
            if float(position[2]) > float(safe_z):
                continue
            cell = _workplane_cell_id(position)
            if cell is not None and cell not in known and cell not in start_robot_cells:
                return ObservedPathCheck(
                    safe=False,
                    robot_geom=model.geom(geom_id).name or f"geom{geom_id}",
                    sample_index=sample_index,
                    sample_count=count,
                    joint_fraction=float(fraction),
                    reason="unknown_workplane_path",
                )
    return ObservedPathCheck(safe=True, sample_count=count)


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
    """Test observed world points against one MuJoCo primitive geometry.

    English contract / 英文契约:
        Purpose: ``_points_touch_geom`` implements the points touch geom step.
        Inputs: ``mujoco``, ``geom_type``, ``size``, ``position``, ``rotation``, ``rbound``, ``points``, ``margin``.
        Output: Returns ``bool``.
        Flow: directly calls ``np.asarray(points, dtype=np.float64).reshape``, ``np.asarray``, ``len``, ``int``, ``bool``, ``np.any``; contains 6 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_points_touch_geom`` 实现点云`touch``geom`步骤。
        输入：``mujoco``、``geom_type``、``size``、``position``、``rotation``、``rbound``、``points``、``margin``。
        输出：返回 ``bool``。
        流程：直接调用 ``np.asarray(points, dtype=np.float64).reshape``、``np.asarray``、``len``、``int``、``bool``、``np.any``；包含 6 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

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
    """Check a joint-interpolated scan path against observed object voxels.

    English contract / 英文契约:
        Purpose: ``check_observed_joint_path`` implements the check observed joint path step.
        Inputs: ``mujoco``, ``model``, ``data``, ``goal_q``, ``occupancies``, ``sample_step``, ``margin``.
        Output: Returns ``ObservedPathCheck``.
        Flow: directly calls ``len``, ``ObservedPathCheck``, ``np.asarray(data.qpos[:6], dtype=np.float64).copy``, ``np.asarray``, ``np.asarray(goal_q, dtype=np.float64).reshape``, ``max``; contains 5 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``check_observed_joint_path`` 实现检查`observed``joint`路径步骤。
        输入：``mujoco``、``model``、``data``、``goal_q``、``occupancies``、``sample_step``、``margin``。
        输出：返回 ``ObservedPathCheck``。
        流程：直接调用 ``len``、``ObservedPathCheck``、``np.asarray(data.qpos[:6], dtype=np.float64).copy``、``np.asarray``、``np.asarray(goal_q, dtype=np.float64).reshape``、``max``；包含 5 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    objects = [item for item in occupancies if len(item.voxel_points)]
    if not objects:
        return ObservedPathCheck(safe=True, sample_count=0)
    start = np.asarray(data.qpos[:6], dtype=np.float64).copy()
    goal = np.asarray(goal_q, dtype=np.float64).reshape(-1)[:6]
    count = max(int(np.ceil(float(np.max(np.abs(goal - start))) / max(float(sample_step), 1e-4))), 1) + 1
    fractions = np.linspace(0.0, 1.0, count)
    probe = mujoco.MjData(model)
    geom_ids = robot_collision_geom_ids(model)
    for sample_index, fraction in enumerate(fractions):
        _set_robot_only_state(mujoco, model, probe, start + (goal - start) * float(fraction))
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
