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
from typing import Iterable, Mapping, Sequence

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
    robot_z: float | None = None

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
            "robot_z": (
                round(float(self.robot_z), 4)
                if self.robot_z is not None
                else None
            ),
        }


def robot_collision_geom_ids(
    model,
    *,
    ignored_geom_names: Iterable[str] = (),
) -> list[int]:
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
    ignored = {str(name) for name in ignored_geom_names}
    return [
        int(geom_id)
        for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) in robot_bodies
        and int(model.geom_contype[geom_id]) != 0
        and (model.geom(geom_id).name or f"geom{geom_id}") not in ignored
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


def _dilate_workplane_cells(cells: Iterable[int], radius: int) -> set[int]:
    """Expand start-state self-occlusion by a bounded grid-cell radius.

    English: this permits the robot to rise out of the tiny platform patch it
    already occludes. Observed object occupancy remains independently guarded.
    中文：允许机器人从起始时已经被自身遮挡的一小块台面原地抬起；已观测
    障碍占用仍由独立硬门控保护。
    """

    resolution = float(cfg.WORKPLANE_GRID_RESOLUTION)
    cols = len(
        np.arange(
            cfg.PLATFORM_X_RANGE[0] + resolution * 0.5,
            cfg.PLATFORM_X_RANGE[1],
            resolution,
        )
    )
    rows = len(
        np.arange(
            cfg.PLATFORM_Y_RANGE[0] + resolution * 0.5,
            cfg.PLATFORM_Y_RANGE[1],
            resolution,
        )
    )
    expanded: set[int] = set()
    for cell in cells:
        iy, ix = divmod(int(cell), cols)
        for dy in range(-int(radius), int(radius) + 1):
            for dx in range(-int(radius), int(radius) + 1):
                nx, ny = ix + dx, iy + dy
                if 0 <= nx < cols and 0 <= ny < rows:
                    expanded.add(ny * cols + nx)
    return expanded


def check_known_free_joint_path(
    mujoco,
    model,
    data,
    goal_q: np.ndarray,
    known_free_cells: Iterable[int],
    *,
    sample_step: float = cfg.ACTIVE_VIEW_PATH_SAMPLE_STEP,
    safe_z: float = cfg.GLOBAL_VIEW_UNKNOWN_PATH_SAFE_Z,
    ignored_robot_geoms: Iterable[str] = (),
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

    start = np.asarray(data.qpos[:6], dtype=np.float64).copy()
    goal = np.asarray(goal_q, dtype=np.float64).reshape(-1)[:6]
    return check_known_free_qpose_chain(
        mujoco,
        model,
        (start, goal),
        known_free_cells,
        sample_step=sample_step,
        safe_z=safe_z,
        ignored_robot_geoms=ignored_robot_geoms,
    )


def check_known_free_qpose_chain(
    mujoco,
    model,
    qposes: Sequence[np.ndarray],
    known_free_cells: Iterable[int],
    *,
    sample_step: float = cfg.ACTIVE_VIEW_PATH_SAMPLE_STEP,
    safe_z: float = cfg.GLOBAL_VIEW_UNKNOWN_PATH_SAFE_Z,
    ignored_robot_geoms: Iterable[str] = (),
) -> ObservedPathCheck:
    """Check every segment of a routed scan motion over observed free space.

    English: unlike the legacy endpoint wrapper, this function audits the full
    current/HOME/high-transit/camera chain. Calibrated fingertip pad proxies are
    guarded by default with every arm, wrist, root, and finger geom; omission is
    reserved for an explicit emergency rollback.

    中文：检查当前位姿、HOME、动态高位中转和相机位姿组成的整条路线。经过
    标定的夹垫碰撞体属于爪尖占用，默认与真实连杆、手腕和夹爪根部一同受检；
    调用者只有在显式紧急回退时才可传入忽略列表。
    """

    known = {int(cell) for cell in known_free_cells}
    if not known:
        return ObservedPathCheck(safe=False, reason="no_known_free_workplane")
    chain = [np.asarray(q, dtype=np.float64).reshape(-1)[:6] for q in qposes]
    if len(chain) < 2:
        return ObservedPathCheck(safe=True, sample_count=0)
    segment_counts = [
        max(
            int(np.ceil(float(np.max(np.abs(goal - start))) / max(float(sample_step), 1e-4))),
            1,
        )
        + 1
        for start, goal in zip(chain, chain[1:])
    ]
    total = sum(segment_counts) - max(len(segment_counts) - 1, 0)
    probe = mujoco.MjData(model)
    guarded_geom_ids = robot_collision_geom_ids(
        model,
        ignored_geom_names=ignored_robot_geoms,
    )
    if not guarded_geom_ids:
        return ObservedPathCheck(safe=False, reason="scan_robot_geoms_missing")
    # The robot can self-occlude the workplane directly below its geoms at the
    # current, already occupied start state. Preserve those exact cells as a
    # bounded exception; newly entered unknown cells remain forbidden.
    # 当前机器人会遮住正下方台面，只豁免起点自身所在网格，不扩张到相邻未知区。
    _set_robot_only_state(mujoco, model, probe, chain[0])
    start_robot_cells = _dilate_workplane_cells({
        cell
        for geom_id in guarded_geom_ids
        for cell in [_workplane_cell_id(probe.geom_xpos[geom_id])]
        if cell is not None
    }, int(getattr(cfg, "GLOBAL_VIEW_START_EXIT_CELL_MARGIN", 0)))
    sample_index = 0
    for segment_index, (start, goal) in enumerate(zip(chain, chain[1:])):
        for local_index, fraction in enumerate(
            np.linspace(0.0, 1.0, segment_counts[segment_index])
        ):
            if segment_index and local_index == 0:
                continue
            _set_robot_only_state(
                mujoco,
                model,
                probe,
                start + (goal - start) * float(fraction),
            )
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
                        sample_count=total,
                        joint_fraction=float(sample_index) / float(max(total - 1, 1)),
                        reason="unknown_workplane_path",
                        robot_z=float(position[2]),
                    )
            sample_index += 1
    return ObservedPathCheck(safe=True, sample_count=total)


def _points_touch_geom(
    mujoco,
    geom_type: int,
    size: np.ndarray,
    position: np.ndarray,
    rotation: np.ndarray,
    rbound: float,
    points: np.ndarray,
    margin: float,
    local_aabb: np.ndarray | None = None,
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
    if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
        # MuJoCo exposes each collision mesh's local AABB. It is conservative
        # but substantially tighter than the old bounding sphere, which could
        # reject a clear wrist path merely because a point entered a corner of
        # that sphere. / MuJoCo 提供碰撞网格的局部 AABB；它仍是
        # 保守包络，但比外接球紧得多，不会因点仅进入球的角落就误杀手腕路径。
        if local_aabb is not None:
            aabb = np.asarray(local_aabb, dtype=np.float64).reshape(6)
            return bool(
                np.any(
                    np.all(
                        np.abs(local - aabb[:3]) <= aabb[3:] + margin,
                        axis=1,
                    )
                )
            )
        return bool(
            np.any(np.all(np.abs(local) <= np.asarray(size[:3]) + margin, axis=1))
        )
    # Uncommon primitives use MuJoCo's conservative bounding radius.
    return bool(np.any(np.linalg.norm(local, axis=1) <= float(rbound) + margin))


def check_robot_pose_against_points(
    mujoco,
    model,
    probe,
    obstacle_name: str,
    points: np.ndarray,
    *,
    margin: float = 0.0,
    voxel_size: float = 0.0,
    allowed_robot_geoms: Iterable[str] = (),
    robot_geom_ids: Sequence[int] | None = None,
) -> ObservedPathCheck:
    """Check every collidable robot part against one observed point set.

    English contract / 英文契约:
        Purpose: reject one FK pose when any non-authorized robot collision
        geometry overlaps one observation-derived obstacle point set.
        Inputs: robot/model FK, obstacle points, margins, and a narrow planned-
        contact allow-list.
        Output: :class:`ObservedPathCheck` naming the first robot/object pair.
        Side effects: none.

    中文契约：
        用途：当任一未授权机器人碰撞几何与观测障碍点集重叠时，
        拒绝该正运动学姿态。
        输入：机器人/模型正运动学、障碍点、安全边界与有限计划接触白名单。
        输出：指明首个机器人/物体组合的 :class:`ObservedPathCheck`。
        副作用：无。

    Inputs / 输入:
        ``probe`` must already contain the candidate robot FK. ``points`` are
        world-frame RGB-D/segmentation points for one obstacle. The optional
        allow-list is reserved for explicitly planned contact surfaces, such as
        the selected pushing pad touching the selected blocker.
        ``probe`` 需已包含候选机器人姿态的正运动学；``points`` 是一个
        障碍的世界坐标 RGB-D/分割点云。只有明确计划的接触面
        才能通过 ``allowed_robot_geoms`` 豁免。

    Outputs / 输出:
        ``safe=True`` when all robot collision geoms are clear; otherwise the
        first obstacle and robot-geometry pair that overlaps the observed
        occupancy. No object pose, contact pair, or MuJoCo object truth is read.
        整机所有可碰撞 geom 均安全时返回 ``safe=True``；否则返回首个
        发生重叠的障碍与机器人部件。不读取物体位姿或接触真值。

    Side effects / 副作用:
        None. The supplied scratch FK state is read only.
        无；只读取传入的临时正运动学状态。
    """

    observed = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(observed) == 0:
        return ObservedPathCheck(safe=True)
    allowed = {str(name) for name in allowed_robot_geoms}
    geom_ids = (
        robot_collision_geom_ids(model)
        if robot_geom_ids is None
        else [int(geom_id) for geom_id in robot_geom_ids]
    )
    effective_margin = float(margin) + max(float(voxel_size), 0.0) * 0.5
    for geom_id in geom_ids:
        geom_name = model.geom(geom_id).name or f"geom{geom_id}"
        if geom_name in allowed:
            continue
        if _points_touch_geom(
            mujoco,
            int(model.geom_type[geom_id]),
            model.geom_size[geom_id],
            probe.geom_xpos[geom_id],
            probe.geom_xmat[geom_id].reshape(3, 3),
            float(model.geom_rbound[geom_id]),
            observed,
            effective_margin,
            model.geom_aabb[geom_id],
        ):
            return ObservedPathCheck(
                safe=False,
                blocker=str(obstacle_name),
                robot_geom=geom_name,
                reason="observed_occupancy_collision",
            )
    return ObservedPathCheck(safe=True)


def check_gripper_envelope_against_occupancy(
    model,
    probe,
    occupancy: ObservedOccupancy,
    *,
    geom_names: Sequence[str] = (
        "fixed_pad_col",
        "moving_pad_col",
        "fixed_root_col",
        "moving_root_col",
    ),
    margin: float = 0.0,
    allowed_robot_geoms: Iterable[str] = (),
    robot_geom_ids: Sequence[int] | None = None,
) -> ObservedPathCheck:
    """Guard the gripper envelope against the observed OBB support prism.

    English contract:
        Inputs are robot FK and one RGB-D-derived occupancy. The occupancy XY
        OBB is extended vertically from the known platform support plane to the
        highest observed object point; no movable-object pose truth is read.
        Output names the first selected gripper geom whose calibrated bounding
        radius overlaps that prism, otherwise a clear result. This conservative
        prism closes unseen RGB-D back surfaces for pads and gripper roots.
        Planned-contact allow-lists remain honored. Side effects: none.

    中文契约：
        输入为机器人正运动学和一个 RGB-D 观测占用。将占用的 XY OBB 从已知
        平台支撑面延伸到物体最高观测点，不读取可动物体位姿真值。若所选夹爪
        几何的包围半径与该棱柱重叠，则返回首个几何名称，否则返回安全。
        这个保守棱柱为 pad 和爪根补全 RGB-D 看不到的背面。计划接触白名单
        仍然有效，无副作用。
    """

    required = (
        "obb_center_xy",
        "obb_axes_xy",
        "obb_half_xy",
        "raw_maxs",
        "robust_maxs",
        "voxel_size",
    )
    if any(not hasattr(occupancy, field) for field in required):
        return ObservedPathCheck(safe=True)
    allowed = {str(name) for name in allowed_robot_geoms}
    guarded_ids = set(
        robot_collision_geom_ids(model)
        if robot_geom_ids is None
        else [int(geom_id) for geom_id in robot_geom_ids]
    )
    effective_margin = float(margin) + max(float(occupancy.voxel_size), 0.0) * 0.5
    center_xy = np.asarray(occupancy.obb_center_xy, dtype=np.float64).reshape(2)
    axes_xy = np.asarray(occupancy.obb_axes_xy, dtype=np.float64).reshape(2, 2)
    half_xy = np.asarray(occupancy.obb_half_xy, dtype=np.float64).reshape(2)
    z_min = float(cfg.PLAT_TOP)
    z_max = max(
        float(np.asarray(occupancy.raw_maxs, dtype=np.float64)[2]),
        float(np.asarray(occupancy.robust_maxs, dtype=np.float64)[2]),
        z_min,
    )
    for geom_name in geom_names:
        try:
            geom_id = int(model.geom(geom_name).id)
        except KeyError:
            continue
        if geom_id not in guarded_ids or geom_name in allowed:
            continue
        position = np.asarray(probe.geom_xpos[geom_id], dtype=np.float64)
        if geom_name in {"fixed_root_col", "moving_root_col"}:
            # Root collision geoms are boxes. Project their eight true corners
            # into the occupancy OBB frame; a bounding sphere is so large that
            # it rejects valid HOME-adjacent routes on SO-101.
            # 爪根碰撞体是盒子：将真实八个角点投影到占用 OBB 坐标系。
            # 如果用过大的包围球，会把 SO-101 靠近 HOME 的合法路线全部误拒。
            half_size = np.asarray(model.geom_size[geom_id, :3], dtype=np.float64)
            signs = np.asarray(
                [
                    (sx, sy, sz)
                    for sx in (-1.0, 1.0)
                    for sy in (-1.0, 1.0)
                    for sz in (-1.0, 1.0)
                ],
                dtype=np.float64,
            )
            rotation = np.asarray(
                probe.geom_xmat[geom_id], dtype=np.float64
            ).reshape(3, 3)
            corners = position + (signs * half_size) @ rotation.T
            local_xy = (corners[:, :2] - center_xy) @ axes_xy
            local_mins = np.min(local_xy, axis=0)
            local_maxs = np.max(local_xy, axis=0)
            xy_overlap = bool(
                np.all(local_maxs >= -half_xy - effective_margin)
                and np.all(local_mins <= half_xy + effective_margin)
            )
            z_overlap = bool(
                float(np.max(corners[:, 2])) >= z_min - effective_margin
                and float(np.min(corners[:, 2])) <= z_max + effective_margin
            )
        else:
            local_xy = (position[:2] - center_xy) @ axes_xy
            radius = float(model.geom_rbound[geom_id]) + effective_margin
            xy_overlap = bool(np.all(np.abs(local_xy) <= half_xy + radius))
            z_overlap = bool(
                position[2] + radius >= z_min
                and position[2] - radius <= z_max
            )
        if xy_overlap and z_overlap:
            return ObservedPathCheck(
                safe=False,
                blocker=str(occupancy.name),
                robot_geom=geom_name,
                reason="observed_occupancy_collision",
            )
    return ObservedPathCheck(safe=True)


def check_fingertip_pads_against_occupancy(
    model,
    probe,
    occupancy: ObservedOccupancy,
    *,
    margin: float = 0.0,
    allowed_robot_geoms: Iterable[str] = (),
    robot_geom_ids: Sequence[int] | None = None,
) -> ObservedPathCheck:
    """Compatibility wrapper that checks only the two fingertip pads.

    兼容接口：只检查两个爪尖 pad；完整 NBV 路径使用上面的夹爪
    包络检查，同时保护 pad 和爪根。
    """

    return check_gripper_envelope_against_occupancy(
        model,
        probe,
        occupancy,
        geom_names=("fixed_pad_col", "moving_pad_col"),
        margin=margin,
        allowed_robot_geoms=allowed_robot_geoms,
        robot_geom_ids=robot_geom_ids,
    )


def check_robot_pose_against_known_environment(
    model,
    probe,
    *,
    robot_geom_ids: Sequence[int] | None = None,
) -> ObservedPathCheck:
    """Check all robot parts against fixed, robot-known workspace geometry.

    English contract / 英文契约:
        Purpose: reject a robot FK pose colliding with fixed known workcell
        geometry while ignoring movable-object truth.
        Inputs: model, forwarded scratch state, and optional robot geom IDs.
        Output: clear result or the first robot/platform pair.
        Side effects: none.

    中文契约：
        用途：拒绝与已知固定工作单元几何碰撞的机器人姿态，不使用可动物真值。
        输入：模型、已正向计算的临时状态和可选机器人 geom ID。
        输出：安全结果或首个机器人-平台组合。
        副作用：无。

    Inputs / 输入:
        A model and an already-forwarded robot-only scratch state. The current
        implementation checks the fixed platform geom; movable-object contacts
        are deliberately ignored because they are represented by RGB-D points.
        机器人模型与已完成正运动学的临时状态。当前检查固定平台；
        可动物体的接触不在此读取，而由 RGB-D 占用守卫处理。

    Output / 输出:
        The first robot/platform collision or a clear result. This uses known
        robot/workcell geometry and does not consume movable-object qpos or IDs.
        返回首个机器人-平台碰撞，或返回安全。只使用已知机器人/
        工作台几何，不消费可动物体 qpos 或身份真值。
    """

    try:
        platform_id = int(model.geom("platform").id)
    except KeyError:
        return ObservedPathCheck(safe=True)
    robot_ids = set(
        robot_collision_geom_ids(model)
        if robot_geom_ids is None
        else [int(geom_id) for geom_id in robot_geom_ids]
    )
    for contact_index in range(probe.ncon):
        contact = probe.contact[contact_index]
        first = int(contact.geom1)
        second = int(contact.geom2)
        robot_geom = (
            second
            if first == platform_id and second in robot_ids
            else first
            if second == platform_id and first in robot_ids
            else None
        )
        if robot_geom is None:
            continue
        geom_name = model.geom(robot_geom).name
        if not geom_name:
            body_id = int(model.geom_bodyid[robot_geom])
            body_name = model.body(body_id).name or f"body{body_id}"
            geom_name = f"geom{robot_geom}:{body_name}"
        return ObservedPathCheck(
            safe=False,
            blocker="platform",
            robot_geom=geom_name,
            reason="known_environment_collision",
        )
    return ObservedPathCheck(safe=True)


def check_observed_qpose_chain(
    mujoco,
    model,
    qposes: Sequence[np.ndarray],
    occupancies: Iterable[ObservedOccupancy],
    *,
    sample_step: float = cfg.ACTIVE_VIEW_PATH_SAMPLE_STEP,
    margin: float = cfg.ACTIVE_VIEW_PATH_OCCUPANCY_MARGIN,
    allowed_robot_geoms_by_occupancy: Mapping[str, Iterable[str]] | None = None,
    check_known_environment: bool = True,
    ignored_robot_geoms: Iterable[str] = (),
) -> ObservedPathCheck:
    """Audit an explicit multi-waypoint joint path with the whole robot.

    English contract / 英文契约:
        Purpose: interpolate and audit a complete joint-waypoint chain against
        fixed environment geometry and observed occupancies using every robot
        collision geom.
        Inputs: joint waypoints, occupancies, sampling/margin settings, and
        optional planned-contact allow-lists.
        Output: first collision with global path progress, or a clear result.
        Side effects: allocates and updates scratch MuJoCo FK state only.

    中文契约：
        用途：对完整关节路点链插值，并使用所有机器人碰撞 geom
        检查固定环境和观测占用。
        输入：关节路点、占用、采样/边界设置与可选计划接触白名单。
        输出：带全路径进度的首个碰撞，或全程安全结果。
        副作用：只分配并更新 MuJoCo 临时正运动学状态。

    Inputs / 输入:
        Two or more six-joint waypoints and static observation-derived object
        occupancies. Each joint segment is interpolated finely enough that arm,
        wrist, gripper-root, and fingertip motion are all checked.
        至少两个六关节路点，以及由观测建立的静态物体占用。每段关节
        路径都插值采样，因此上臂、前臂、手腕、夹爪根部和爪尖都会受检。

    Outputs / 输出:
        First observed collision with global sample progress, or a clear result.
        返回第一个观测碰撞及全路径采样进度，或返回全程安全。
    """

    chain = [np.asarray(q, dtype=np.float64).reshape(-1)[:6] for q in qposes]
    if len(chain) < 2:
        return ObservedPathCheck(safe=True, sample_count=0)
    objects = [item for item in occupancies if len(item.voxel_points)]
    if not objects and not check_known_environment:
        return ObservedPathCheck(safe=True, sample_count=0)
    allowed_map = {
        str(name): {str(geom) for geom in names}
        for name, names in (allowed_robot_geoms_by_occupancy or {}).items()
    }
    segment_counts = [
        max(
            int(
                np.ceil(
                    float(np.max(np.abs(goal - start)))
                    / max(float(sample_step), 1e-4)
                )
            ),
            1,
        )
        + 1
        for start, goal in zip(chain, chain[1:])
    ]
    total = sum(segment_counts) - max(len(segment_counts) - 1, 0)
    probe = mujoco.MjData(model)
    geom_ids = robot_collision_geom_ids(
        model,
        ignored_geom_names=ignored_robot_geoms,
    )
    sample_index = 0
    for segment_index, (start, goal) in enumerate(zip(chain, chain[1:])):
        for local_index, fraction in enumerate(
            np.linspace(0.0, 1.0, segment_counts[segment_index])
        ):
            if segment_index and local_index == 0:
                continue
            _set_robot_only_state(
                mujoco,
                model,
                probe,
                start + (goal - start) * float(fraction),
            )
            if check_known_environment:
                environment_result = check_robot_pose_against_known_environment(
                    model,
                    probe,
                    robot_geom_ids=geom_ids,
                )
                if not environment_result.safe:
                    return ObservedPathCheck(
                        safe=False,
                        blocker=environment_result.blocker,
                        robot_geom=environment_result.robot_geom,
                        sample_index=sample_index,
                        sample_count=total,
                        joint_fraction=(
                            float(sample_index) / float(max(total - 1, 1))
                        ),
                        reason=environment_result.reason,
                    )
            for occupancy in objects:
                pad_result = check_gripper_envelope_against_occupancy(
                    model,
                    probe,
                    occupancy,
                    margin=float(margin),
                    allowed_robot_geoms=allowed_map.get(occupancy.name, ()),
                    robot_geom_ids=geom_ids,
                )
                if not pad_result.safe:
                    return ObservedPathCheck(
                        safe=False,
                        blocker=pad_result.blocker,
                        robot_geom=pad_result.robot_geom,
                        sample_index=sample_index,
                        sample_count=total,
                        joint_fraction=(
                            float(sample_index) / float(max(total - 1, 1))
                        ),
                        reason=pad_result.reason,
                    )
                result = check_robot_pose_against_points(
                    mujoco,
                    model,
                    probe,
                    occupancy.name,
                    occupancy.voxel_points,
                    margin=float(margin),
                    voxel_size=float(occupancy.voxel_size),
                    allowed_robot_geoms=allowed_map.get(occupancy.name, ()),
                    robot_geom_ids=geom_ids,
                )
                if not result.safe:
                    return ObservedPathCheck(
                        safe=False,
                        blocker=result.blocker,
                        robot_geom=result.robot_geom,
                        sample_index=sample_index,
                        sample_count=total,
                        joint_fraction=(
                            float(sample_index) / float(max(total - 1, 1))
                        ),
                        reason=result.reason,
                    )
            sample_index += 1
    return ObservedPathCheck(safe=True, sample_count=total)


def check_observed_joint_path(
    mujoco,
    model,
    data,
    goal_q: np.ndarray,
    occupancies: Iterable[ObservedOccupancy],
    *,
    sample_step: float = cfg.ACTIVE_VIEW_PATH_SAMPLE_STEP,
    margin: float = cfg.ACTIVE_VIEW_PATH_OCCUPANCY_MARGIN,
    ignored_robot_geoms: Iterable[str] = (),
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

    start = np.asarray(data.qpos[:6], dtype=np.float64).copy()
    goal = np.asarray(goal_q, dtype=np.float64).reshape(-1)[:6]
    return check_observed_qpose_chain(
        mujoco,
        model,
        (start, goal),
        occupancies,
        sample_step=sample_step,
        margin=margin,
        ignored_robot_geoms=ignored_robot_geoms,
    )
