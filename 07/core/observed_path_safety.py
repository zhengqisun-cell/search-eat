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

from dataclasses import dataclass, field, replace
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

import config as cfg
from observed_occupancy import ObservedOccupancy
import robot_observation


def contact_penetration(label: str) -> float:
    """Return positive penetration depth encoded in a contact label.

    中文：解析接触标签中记录的正值穿透深度。

    Inputs / 输入:
        label: contact detail text, normally ending in ``dist=<value>``.
        接触详情文本，通常以 ``dist=<value>`` 结尾。

    Outputs / 输出:
        Penetration in meters. A missing or invalid distance returns infinity
        so legacy labels cannot silently bypass safety checks.
        以米为单位的穿透深度；距离缺失或无效时返回无穷大，防止旧标签
        静默绕过安全检查。
    """

    try:
        dist = float(str(label).rsplit(" dist=", 1)[1])
    except (IndexError, ValueError):
        return float("inf")
    return max(0.0, -dist)


@dataclass
class _ObservedPointIndex:
    """Conservatively narrow one occupancy before exact point tests.

    English contract:
        Build once from a frozen RGB-D occupancy. A sphere is first tested
        against an OBB that encloses every observed voxel. When they overlap,
        a KD-tree returns only points inside the sphere for the unchanged exact
        MuJoCo-primitive test. The OBB never decides that a collision exists.

    中文契约：
        对一份冻结的 RGB-D 占用只建立一次索引。先用能包住
        全部观测体素的 OBB 排除明显相离的机器人部件；若可能
        相交，再用 KD-tree 只取球形邻域内的点，交给原有精确
        MuJoCo 几何检查。OBB 不会直接判定碰撞。

    Inputs / 输入:
        World-frame observed voxel centres and an optional observed OBB axis.
    Outputs / 输出:
        A conservative local point subset for one robot-geometry bound sphere.
    """

    points: np.ndarray
    tree: cKDTree
    center_xy: np.ndarray
    axes_xy: np.ndarray
    half_xy: np.ndarray
    z_center: float
    z_half: float
    queries: int = 0
    obb_skips: int = 0
    points_examined: int = 0

    @classmethod
    def from_occupancy(cls, occupancy: ObservedOccupancy) -> "_ObservedPointIndex":
        """Build an exact-enclosing OBB and KD-tree from observed voxels.

        从观测体素构建能完整包住它们的 OBB 和 KD-tree。
        """

        points = np.asarray(
            occupancy.voxel_points,
            dtype=np.float64,
        ).reshape(-1, 3)
        points = points[np.all(np.isfinite(points), axis=1)]
        if len(points) == 0:
            return cls(
                points=points,
                tree=cKDTree(points),
                center_xy=np.zeros(2, dtype=np.float64),
                axes_xy=np.eye(2, dtype=np.float64),
                half_xy=np.zeros(2, dtype=np.float64),
                z_center=0.0,
                z_half=0.0,
            )
        axes = np.asarray(
            getattr(occupancy, "obb_axes_xy", np.eye(2)),
            dtype=np.float64,
        )
        if (
            axes.shape != (2, 2)
            or not np.all(np.isfinite(axes))
            or not np.allclose(axes.T @ axes, np.eye(2), atol=1e-5)
        ):
            axes = np.eye(2, dtype=np.float64)

        # Refit extents from every voxel rather than trusting robust OBB
        # percentiles. This keeps the broad phase conservative.
        # 用全部体素重算范围，不直接使用可能裁掉离群点的 robust OBB。
        local_xy = points[:, :2] @ axes
        local_mins = np.min(local_xy, axis=0)
        local_maxs = np.max(local_xy, axis=0)
        center_local = 0.5 * (local_mins + local_maxs)
        center_xy = center_local @ axes.T
        z_min = float(np.min(points[:, 2]))
        z_max = float(np.max(points[:, 2]))
        return cls(
            points=points,
            tree=cKDTree(points),
            center_xy=np.asarray(center_xy, dtype=np.float64),
            axes_xy=np.asarray(axes, dtype=np.float64),
            half_xy=0.5 * (local_maxs - local_mins),
            z_center=0.5 * (z_min + z_max),
            z_half=0.5 * (z_max - z_min),
        )

    def query_sphere(self, center: np.ndarray, radius: float) -> np.ndarray:
        """Return observed points that can intersect a conservative sphere.

        返回可能与保守外接球相交的局部观测点。
        """

        self.queries += 1
        world_center = np.asarray(center, dtype=np.float64).reshape(3)
        safe_radius = max(float(radius), 0.0)
        local_xy = (world_center[:2] - self.center_xy) @ self.axes_xy
        xy_excess = np.maximum(np.abs(local_xy) - self.half_xy, 0.0)
        z_excess = max(
            abs(float(world_center[2]) - self.z_center) - self.z_half,
            0.0,
        )
        separation = float(np.linalg.norm(np.array([*xy_excess, z_excess])))
        if separation > safe_radius + 1e-12:
            self.obb_skips += 1
            return self.points[:0]

        indices = self.tree.query_ball_point(world_center, safe_radius + 1e-12)
        self.points_examined += len(indices)
        if not indices:
            return self.points[:0]
        return self.points[np.asarray(indices, dtype=np.int64)]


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
    minimum_signed_clearance: float | None = None
    nominal_clearance: float | None = None
    safety_margin: float | None = None
    estimated_penetration: float | None = None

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
            "minimum_signed_clearance": (
                round(float(self.minimum_signed_clearance), 6)
                if self.minimum_signed_clearance is not None
                else None
            ),
            "nominal_clearance": (
                round(float(self.nominal_clearance), 6)
                if self.nominal_clearance is not None
                else None
            ),
            "safety_margin": (
                round(float(self.safety_margin), 6)
                if self.safety_margin is not None
                else None
            ),
            "estimated_penetration": (
                round(float(self.estimated_penetration), 6)
                if self.estimated_penetration is not None
                else None
            ),
        }


@dataclass
class PathAuditWorkspace:
    """Own one reusable FK state and pose cache for one scene epoch.

    English contract:
        Create one workspace at the start of an NBV decision and discard it
        before accepting a new RGB-D observation. ``evaluate_pose`` caches only
        immutable pose checks whose namespace contains every non-pose input.
        The scratch ``MjData`` never aliases the live controller state.

    中文契约：
        每次 NBV 决策创建一个工作区，新 RGB-D 观测到来前丢弃。
        ``evaluate_pose`` 仅缓存已把所有非位姿输入写入命名空间的
        不可变检查结果。内部 ``MjData`` 始终与实时控制状态隔离。

    Inputs / 输入:
        A MuJoCo model and the current monotonic ``scene_epoch``.
    Outputs / 输出:
        Cached local-pose :class:`ObservedPathCheck` values and audit counters.
    """

    scene_epoch: int
    model_identity: int
    probe: object
    pose_checks: dict[tuple[object, ...], ObservedPathCheck] = field(
        default_factory=dict
    )
    point_indices: dict[tuple[object, ...], _ObservedPointIndex] = field(
        default_factory=dict
    )
    fk_evaluations: int = 0
    pose_cache_hits: int = 0
    point_index_builds: int = 0

    @classmethod
    def create(cls, mujoco, model, *, scene_epoch: int) -> "PathAuditWorkspace":
        """Allocate the decision-owned FK state exactly once.

        为当前决策仅分配一次独立 FK 状态。
        """

        return cls(
            scene_epoch=int(scene_epoch),
            model_identity=id(model),
            probe=mujoco.MjData(model),
        )

    def forward_pose(self, mujoco, model, qpose: np.ndarray):
        """Update and return the owned FK state without touching live data.

        更新并返回内部 FK 状态，不修改实时模拟数据。
        """

        if id(model) != self.model_identity:
            raise ValueError("path audit workspace belongs to another model")
        robot_observation.set_robot_only_state(
            mujoco,
            model,
            self.probe,
            qpose,
        )
        self.fk_evaluations += 1
        return self.probe

    def point_index_for(self, occupancy: ObservedOccupancy) -> _ObservedPointIndex:
        """Return one decision-local spatial index for a frozen occupancy.

        English contract:
            The key includes occupancy and voxel-array identity, size and voxel
            resolution. A changed RGB-D observation therefore cannot reuse a
            stale point index even if the object name remains unchanged.

        中文契约：
            键中包含占用对象、体素数组的身份、长度和分辨率。
            因此 RGB-D 观测一旦更新，即使障碍名称不变，也不会
            复用过期索引。
        """

        points = np.asarray(occupancy.voxel_points)
        key = (
            id(occupancy),
            id(occupancy.voxel_points),
            int(len(points)),
            float(occupancy.voxel_size),
        )
        cached = self.point_indices.get(key)
        if cached is not None:
            return cached
        index = _ObservedPointIndex.from_occupancy(occupancy)
        self.point_indices[key] = index
        self.point_index_builds += 1
        return index

    def point_query_stats(self) -> dict[str, int]:
        """Summarize broad-phase work for diagnostics and regression tests.

        汇总 OBB 粗筛与局部点查询的工作量，供诊断和回归测试使用。
        """

        return {
            "index_builds": int(self.point_index_builds),
            "queries": int(sum(index.queries for index in self.point_indices.values())),
            "obb_skips": int(
                sum(index.obb_skips for index in self.point_indices.values())
            ),
            "points_examined": int(
                sum(index.points_examined for index in self.point_indices.values())
            ),
        }

    def evaluate_pose(
        self,
        mujoco,
        model,
        qpose: np.ndarray,
        *,
        namespace: tuple[object, ...],
        evaluator: Callable[[object], ObservedPathCheck],
    ) -> ObservedPathCheck:
        """Return one cached local-pose audit under a complete namespace.

        ``namespace`` must identify the check kind, occupancy/known-space
        revision, margins, ignored geoms, and planned-contact allowances.
        ``qpose`` is rounded only for a stable cache key; evaluation still uses
        the original full-precision pose.

        ``namespace`` 必须包含检查类型、占用/已知空间版本、边界、
        忽略 geom 和计划接触许可。仅缓存键会舍入 qpose，真实计算
        仍使用原始精度。
        """

        qpose_key = tuple(
            float(item)
            for item in np.round(
                np.asarray(qpose, dtype=np.float64).reshape(-1)[:6], 8
            )
        )
        key = (int(self.scene_epoch), *namespace, *qpose_key)
        cached = self.pose_checks.get(key)
        if cached is not None:
            self.pose_cache_hits += 1
            return cached
        result = evaluator(self.forward_pose(mujoco, model, qpose))
        self.pose_checks[key] = result
        return result


def _path_progress_result(
    result: ObservedPathCheck,
    *,
    sample_index: int,
    sample_count: int,
) -> ObservedPathCheck:
    """Attach chain-local progress to a cached local-pose rejection.

    给缓存的单位姿拒绝结果补上当前路线的进度信息。
    """

    return replace(
        result,
        sample_index=int(sample_index),
        sample_count=int(sample_count),
        joint_fraction=float(sample_index) / float(max(sample_count - 1, 1)),
    )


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
    cols = len(np.arange(cfg.WORKPLANE_DISCOVERY_X_RANGE[0] + resolution * 0.5, cfg.WORKPLANE_DISCOVERY_X_RANGE[1], resolution))
    rows = len(np.arange(cfg.WORKPLANE_DISCOVERY_Y_RANGE[0] + resolution * 0.5, cfg.WORKPLANE_DISCOVERY_Y_RANGE[1], resolution))
    ix = int(np.floor((float(position[0]) - cfg.WORKPLANE_DISCOVERY_X_RANGE[0]) / resolution))
    iy = int(np.floor((float(position[1]) - cfg.WORKPLANE_DISCOVERY_Y_RANGE[0]) / resolution))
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
            cfg.WORKPLANE_DISCOVERY_X_RANGE[0] + resolution * 0.5,
            cfg.WORKPLANE_DISCOVERY_X_RANGE[1],
            resolution,
        )
    )
    rows = len(
        np.arange(
            cfg.WORKPLANE_DISCOVERY_Y_RANGE[0] + resolution * 0.5,
            cfg.WORKPLANE_DISCOVERY_Y_RANGE[1],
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
    audit_workspace: PathAuditWorkspace | None = None,
    cache_namespace: tuple[object, ...] = (),
    route_start_qpose: np.ndarray | None = None,
) -> ObservedPathCheck:
    """Check every segment of a routed scan motion over observed free space.

    English: unlike the legacy endpoint wrapper, this function audits the full
    current/HOME/high-transit/camera chain. Calibrated fingertip pad proxies are
    guarded by default with every arm, wrist, root, and finger geom; omission is
    reserved for an explicit emergency rollback.

    ``route_start_qpose`` lets a caller audit cached route segments while
    retaining the original whole-route start-cell exception. It does not add
    any new free cells.

    中文：检查当前位姿、HOME、动态高位中转和相机位姿组成的整条路线。经过
    标定的夹垫碰撞体属于爪尖占用，默认与真实连杆、手腕和夹爪根部一同受检；
    调用者只有在显式紧急回退时才可传入忽略列表。``route_start_qpose``
    允许分段缓存继续使用整条路线最初的起点豁免，不会增加新自由网格。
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
    workspace = audit_workspace or PathAuditWorkspace.create(
        mujoco,
        model,
        scene_epoch=0,
    )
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
    root_qpose = (
        chain[0]
        if route_start_qpose is None
        else np.asarray(route_start_qpose, dtype=np.float64).reshape(-1)[:6]
    )
    probe = workspace.forward_pose(mujoco, model, root_qpose)
    start_robot_cells = _dilate_workplane_cells({
        cell
        for geom_id in guarded_geom_ids
        for cell in [_workplane_cell_id(probe.geom_xpos[geom_id])]
        if cell is not None
    }, int(getattr(cfg, "GLOBAL_VIEW_START_EXIT_CELL_MARGIN", 0)))
    pose_cache_namespace = (
        "known_free",
        *cache_namespace,
        float(safe_z),
        tuple(sorted(str(name) for name in ignored_robot_geoms)),
        frozenset(known),
        frozenset(start_robot_cells),
    )

    def evaluate_known_pose(current_probe) -> ObservedPathCheck:
        """Audit one already-forwarded pose against observed free cells.

        检查一个已完成正运动学的位姿是否仍位于已知自由空间。
        """

        for geom_id in guarded_geom_ids:
            position = current_probe.geom_xpos[geom_id]
            if float(position[2]) > float(safe_z):
                continue
            cell = _workplane_cell_id(position)
            if (
                cell is not None
                and cell not in known
                and cell not in start_robot_cells
            ):
                return ObservedPathCheck(
                    safe=False,
                    robot_geom=model.geom(geom_id).name or f"geom{geom_id}",
                    reason="unknown_workplane_path",
                    robot_z=float(position[2]),
                )
        return ObservedPathCheck(safe=True)

    sample_index = 0
    for segment_index, (start, goal) in enumerate(zip(chain, chain[1:])):
        for local_index, fraction in enumerate(
            np.linspace(0.0, 1.0, segment_counts[segment_index])
        ):
            if segment_index and local_index == 0:
                continue
            qpose = start + (goal - start) * float(fraction)

            result = workspace.evaluate_pose(
                mujoco,
                model,
                qpose,
                namespace=pose_cache_namespace,
                evaluator=evaluate_known_pose,
            )
            if not result.safe:
                return _path_progress_result(
                    result,
                    sample_index=sample_index,
                    sample_count=total,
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


def _minimum_point_geom_signed_clearance(
    mujoco,
    geom_type: int,
    size: np.ndarray,
    position: np.ndarray,
    rotation: np.ndarray,
    rbound: float,
    points: np.ndarray,
    local_aabb: np.ndarray | None = None,
) -> float | None:
    """Estimate nominal signed clearance from observed points to one geom.

    English: positive means a gap, zero means nominal contact, and negative
    means a point lies inside the robot primitive. The calculation intentionally
    excludes the safety margin and is diagnostic only; `_points_touch_geom`
    remains the sole collision authority.

    中文：正值表示名义间隙，零表示名义接触，负值表示观测点进入机器人
    碰撞体。这里不包含安全余量，仅用于诊断；碰撞判定仍完全由
    `_points_touch_geom` 负责。
    """

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return None
    local = (pts - np.asarray(position, dtype=np.float64)) @ np.asarray(
        rotation, dtype=np.float64
    )
    kind = int(geom_type)
    if kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        signed = np.linalg.norm(local, axis=1) - float(size[0])
    elif kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        radial = np.linalg.norm(local[:, :2], axis=1)
        z_excess = np.maximum(np.abs(local[:, 2]) - float(size[1]), 0.0)
        signed = np.hypot(radial, z_excess) - float(size[0])
    elif kind == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        # Max-norm clearance exactly matches the existing independently expanded
        # radial and axial thresholds. / 最大轴向差与现有径向、轴向分别扩张的
        # 判定保持一致。
        signed = np.maximum(
            np.linalg.norm(local[:, :2], axis=1) - float(size[0]),
            np.abs(local[:, 2]) - float(size[1]),
        )
    elif kind == int(mujoco.mjtGeom.mjGEOM_BOX):
        signed = np.max(np.abs(local) - np.asarray(size[:3]), axis=1)
    elif kind == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        radii = np.maximum(np.asarray(size[:3], dtype=np.float64), 1e-6)
        signed = (np.linalg.norm(local / radii, axis=1) - 1.0) * float(
            np.min(radii)
        )
    elif kind == int(mujoco.mjtGeom.mjGEOM_MESH) and local_aabb is not None:
        aabb = np.asarray(local_aabb, dtype=np.float64).reshape(6)
        signed = np.max(np.abs(local - aabb[:3]) - aabb[3:], axis=1)
    elif kind == int(mujoco.mjtGeom.mjGEOM_MESH):
        signed = np.max(np.abs(local) - np.asarray(size[:3]), axis=1)
    else:
        signed = np.linalg.norm(local, axis=1) - float(rbound)
    return float(np.min(signed))


def _clearance_fields(
    signed_clearance: float | None,
    safety_margin: float,
) -> dict[str, float | None]:
    """Convert a signed distance into JSON-safe audit fields.

    将带符号净空距离转换为可写入 JSON 的审计字段。
    """

    if signed_clearance is None:
        return {
            "minimum_signed_clearance": None,
            "nominal_clearance": None,
            "safety_margin": float(safety_margin),
            "estimated_penetration": None,
        }
    signed = float(signed_clearance)
    return {
        "minimum_signed_clearance": signed,
        "nominal_clearance": max(signed, 0.0),
        "safety_margin": float(safety_margin),
        "estimated_penetration": max(-signed, 0.0),
    }


def effective_observation_margin(
    margin: float,
    voxel_size: float,
    total_margin: float | None = None,
) -> float:
    """Resolve one observation clearance without double-counting voxels.

    English: ordinary callers expand by the explicit margin plus half a voxel.
    A caller with an explicit end-to-end clearance contract supplies
    ``total_margin``; that value replaces, rather than augments, both terms.

    中文：普通调用使用“显式余量 + 半体素”。拥有端到端总净空契约的调用方
    可传入 ``total_margin``；它会替代前两项，而不是继续叠加。
    """

    if total_margin is not None:
        return max(float(total_margin), 0.0)
    return float(margin) + max(float(voxel_size), 0.0) * 0.5


def check_robot_pose_against_points(
    mujoco,
    model,
    probe,
    obstacle_name: str,
    points: np.ndarray,
    *,
    margin: float = 0.0,
    voxel_size: float = 0.0,
    total_margin: float | None = None,
    allowed_robot_geoms: Iterable[str] = (),
    robot_geom_ids: Sequence[int] | None = None,
    point_index: _ObservedPointIndex | None = None,
) -> ObservedPathCheck:
    """Check every collidable robot part against one observed point set.

    English contract / 英文契约:
        Purpose: reject one FK pose when any non-authorized robot collision
        geometry overlaps one observation-derived obstacle point set.
        Inputs: robot/model FK, obstacle points, margins, a narrow planned-
        contact allow-list, and an optional decision-local spatial index.
        ``total_margin`` overrides the normal ``margin + voxel_size / 2``
        expansion when one caller owns an explicit total-clearance contract.
        Output: :class:`ObservedPathCheck` naming the first robot/object pair.
        Side effects: none.

    中文契约：
        用途：当任一未授权机器人碰撞几何与观测障碍点集重叠时，
        拒绝该正运动学姿态。
        输入：机器人/模型正运动学、障碍点、安全边界与有限计划接触白名单。
        当调用方明确拥有总净空契约时，``total_margin`` 会替代默认的
        ``margin + voxel_size / 2`` 扩张。
        输出：指明首个机器人/物体组合的 :class:`ObservedPathCheck`。
        副作用：无。

    Inputs / 输入:
        ``probe`` must already contain the candidate robot FK. ``points`` are
        world-frame RGB-D/segmentation points for one obstacle. The optional
        allow-list is reserved for explicitly planned contact surfaces, such as
        the selected pushing pad touching the selected blocker. ``point_index``
        changes only how many points reach the exact primitive test; it does
        not change that test or authorize a contact.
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
    effective_margin = effective_observation_margin(
        margin,
        voxel_size,
        total_margin,
    )
    for geom_id in geom_ids:
        geom_name = model.geom(geom_id).name or f"geom{geom_id}"
        if geom_name in allowed:
            continue
        local_points = observed
        if point_index is not None:
            # The exact expanded primitive fits inside its MuJoCo bounding
            # sphere plus sqrt(3) * margin. Querying this conservative sphere
            # cannot remove a point that the unchanged narrow phase accepts.
            # 扩张后的精确几何一定位于 MuJoCo 外接球加
            # sqrt(3) * margin 内，因此局部查询不会漏掉原检查
            # 本会接受的碰撞点。
            query_radius = float(model.geom_rbound[geom_id]) + np.sqrt(3.0) * max(
                effective_margin,
                0.0,
            )
            local_points = point_index.query_sphere(
                probe.geom_xpos[geom_id],
                query_radius,
            )
            if len(local_points) == 0:
                continue
        if _points_touch_geom(
            mujoco,
            int(model.geom_type[geom_id]),
            model.geom_size[geom_id],
            probe.geom_xpos[geom_id],
            probe.geom_xmat[geom_id].reshape(3, 3),
            float(model.geom_rbound[geom_id]),
            local_points,
            effective_margin,
            model.geom_aabb[geom_id],
        ):
            signed_clearance = _minimum_point_geom_signed_clearance(
                mujoco,
                int(model.geom_type[geom_id]),
                model.geom_size[geom_id],
                probe.geom_xpos[geom_id],
                probe.geom_xmat[geom_id].reshape(3, 3),
                float(model.geom_rbound[geom_id]),
                local_points,
                model.geom_aabb[geom_id],
            )
            return ObservedPathCheck(
                safe=False,
                blocker=str(obstacle_name),
                robot_geom=geom_name,
                reason="observed_occupancy_collision",
                **_clearance_fields(signed_clearance, effective_margin),
            )
    return ObservedPathCheck(safe=True)


def _obb_sat_signed_separation(
    center_a: np.ndarray,
    axes_a: np.ndarray,
    half_a: np.ndarray,
    center_b: np.ndarray,
    axes_b: np.ndarray,
    half_b: np.ndarray,
    *,
    safety_margin: float = 0.0,
) -> tuple[float, float]:
    """Return nominal and guarded separation of two oriented boxes.

    English contract:
        Inputs are two box centres, orthonormal column axes, half extents, and
        a non-negative isotropic observation margin around box B. The complete
        15-axis separating-axis set is evaluated: three face normals from each
        box and nine pairwise cross products. Output values are positive when
        a separating axis exists and non-positive when all tested projections
        overlap. The first value excludes the margin for diagnostics; the
        second includes it and is the collision authority. Side effects: none.

    中文契约：
        输入两个旋转盒的中心、列向量正交轴、半尺寸，以及仅加在 B 盒上的
        非负各向同性观测余量。检查完整 15 条分离轴：两盒各三条面法向和九条
        两两叉积轴。输出为正表示存在分离轴，非正表示所有投影都重叠。
        第一个值不含余量，只用于诊断；第二个值包含余量，决定碰撞结论。
        本函数无副作用。
    """

    center_a = np.asarray(center_a, dtype=np.float64).reshape(3)
    center_b = np.asarray(center_b, dtype=np.float64).reshape(3)
    axes_a = np.asarray(axes_a, dtype=np.float64).reshape(3, 3)
    axes_b = np.asarray(axes_b, dtype=np.float64).reshape(3, 3)
    half_a = np.maximum(np.asarray(half_a, dtype=np.float64).reshape(3), 0.0)
    half_b = np.maximum(np.asarray(half_b, dtype=np.float64).reshape(3), 0.0)
    isotropic_margin = max(float(safety_margin), 0.0)
    center_delta = center_b - center_a
    axes_a_rows = axes_a.T
    axes_b_rows = axes_b.T
    cross_axes = np.cross(
        axes_a_rows[:, None, :],
        axes_b_rows[None, :, :],
    ).reshape(-1, 3)
    candidate_axes = np.vstack((axes_a_rows, axes_b_rows, cross_axes))
    norms = np.linalg.norm(candidate_axes, axis=1)
    valid_axes = candidate_axes[norms > 1e-9]
    valid_norms = norms[norms > 1e-9]
    if len(valid_axes) == 0:
        return float("-inf"), float("-inf")
    unit_axes = valid_axes / valid_norms[:, None]
    center_projections = np.abs(unit_axes @ center_delta)
    radii_a = np.abs(unit_axes @ axes_a) @ half_a
    radii_b = np.abs(unit_axes @ axes_b) @ half_b
    nominal_separations = center_projections - radii_a - radii_b
    nominal = float(np.max(nominal_separations))
    # Minkowski dilation by a sphere adds exactly the configured margin to the
    # projected radius on every unit axis. Expanding every OBB half extent by
    # the same value would accidentally create up to sqrt(2) times the XY
    # margin on diagonal axes. / 用球形余量做 Minkowski 膨胀时，
    # 每条单位投影轴的半径只增加一次配置余量。若对 OBB 每个半尺寸
    # 都加同一数值，斜轴上会意外变成最高 sqrt(2) 倍的 XY 余量。
    return nominal, nominal - isotropic_margin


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
    total_margin: float | None = None,
    allowed_robot_geoms: Iterable[str] = (),
    robot_geom_ids: Sequence[int] | None = None,
) -> ObservedPathCheck:
    """Guard the gripper envelope against the observed OBB support prism.

    English contract:
        Inputs are robot FK and one RGB-D-derived occupancy. The occupancy XY
        OBB is extended vertically from the known platform support plane to the
        highest observed object point; no movable-object pose truth is read.
        Output names the first selected gripper geom whose collision box
        overlaps that prism under a complete separating-axis test, otherwise a
        clear result. This conservative prism closes unseen RGB-D back surfaces
        without treating overlap on only the target axes as physical contact.
        Planned-contact allow-lists remain honored. ``total_margin`` overrides
        the usual margin plus half-voxel expansion. Side effects: none.

    中文契约：
        输入为机器人正运动学和一个 RGB-D 观测占用。将占用的 XY OBB 从已知
        平台支撑面延伸到物体最高观测点，不读取可动物体位姿真值。使用完整
        分离轴检测判断所选夹爪碰撞盒是否与棱柱重叠；只在目标轴上投影
        重叠不再被当成真实接触。该棱柱仍为 pad 和爪根补全 RGB-D 看不到的
        背面。计划接触白名单
        仍然有效。``total_margin`` 可替代通常的显式余量加半体素扩张。
        本函数无副作用。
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
    effective_margin = effective_observation_margin(
        margin,
        occupancy.voxel_size,
        total_margin,
    )
    center_xy = np.asarray(occupancy.obb_center_xy, dtype=np.float64).reshape(2)
    axes_xy = np.asarray(occupancy.obb_axes_xy, dtype=np.float64).reshape(2, 2)
    half_xy = np.asarray(occupancy.obb_half_xy, dtype=np.float64).reshape(2)
    z_min = float(cfg.PLAT_TOP)
    z_max = max(
        float(np.asarray(occupancy.raw_maxs, dtype=np.float64)[2]),
        float(np.asarray(occupancy.robust_maxs, dtype=np.float64)[2]),
        z_min,
    )
    occupancy_center = np.array(
        [center_xy[0], center_xy[1], (z_min + z_max) * 0.5],
        dtype=np.float64,
    )
    occupancy_axes = np.eye(3, dtype=np.float64)
    occupancy_axes[:2, :2] = axes_xy
    occupancy_half = np.array(
        [half_xy[0], half_xy[1], (z_max - z_min) * 0.5],
        dtype=np.float64,
    )
    calibrated_box_geoms = {
        "fixed_pad_col",
        "moving_pad_col",
        "fixed_root_col",
        "moving_root_col",
    }
    for geom_name in geom_names:
        try:
            geom_id = int(model.geom(geom_name).id)
        except KeyError:
            continue
        if geom_id not in guarded_ids or geom_name in allowed:
            continue
        position = np.asarray(probe.geom_xpos[geom_id], dtype=np.float64)
        if geom_name in calibrated_box_geoms:
            # The four calibrated gripper proxies are MuJoCo boxes. A complete
            # SAT test is required: overlap on only the target OBB axes misses
            # separating axes supplied by a rotated finger or root box.
            # 四个标定夹爪代理都是 MuJoCo 盒。必须执行完整 SAT：
            # 只检查目标 OBB 的轴会漏掉旋转爪指或爪根自身提供的分离轴。
            half_size = np.asarray(model.geom_size[geom_id, :3], dtype=np.float64)
            rotation = np.asarray(
                probe.geom_xmat[geom_id], dtype=np.float64
            ).reshape(3, 3)
            signed_clearance, guarded_clearance = _obb_sat_signed_separation(
                position,
                rotation,
                half_size,
                occupancy_center,
                occupancy_axes,
                occupancy_half,
                safety_margin=effective_margin,
            )
            if guarded_clearance <= 1e-12:
                return ObservedPathCheck(
                    safe=False,
                    blocker=str(occupancy.name),
                    robot_geom=geom_name,
                    reason="observed_occupancy_collision",
                    **_clearance_fields(signed_clearance, effective_margin),
                )
            continue

        # Preserve the existing conservative sphere fallback for any caller-
        # supplied geometry outside the calibrated four-box gripper contract.
        # 调用者如果传入标定四盒之外的几何，仍保留原有保守包围球回退。
        local_xy = (position[:2] - center_xy) @ axes_xy
        nominal_radius = float(model.geom_rbound[geom_id])
        guarded_radius = nominal_radius + effective_margin
        xy_overlap = bool(np.all(np.abs(local_xy) <= half_xy + guarded_radius))
        z_overlap = bool(
            position[2] + guarded_radius >= z_min
            and position[2] - guarded_radius <= z_max
        )
        if xy_overlap and z_overlap:
            signed_axes = np.asarray(
                [
                    abs(local_xy[0]) - half_xy[0] - nominal_radius,
                    abs(local_xy[1]) - half_xy[1] - nominal_radius,
                    max(
                        position[2] - nominal_radius - z_max,
                        z_min - position[2] - nominal_radius,
                    ),
                ],
                dtype=np.float64,
            )
            positive = np.maximum(signed_axes, 0.0)
            signed_clearance = (
                float(np.linalg.norm(positive))
                if np.any(positive > 0.0)
                else float(np.max(signed_axes))
            )
            return ObservedPathCheck(
                safe=False,
                blocker=str(occupancy.name),
                robot_geom=geom_name,
                reason="observed_occupancy_collision",
                **_clearance_fields(signed_clearance, effective_margin),
            )
    return ObservedPathCheck(safe=True)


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
    total_margin: float | None = None,
    allowed_robot_geoms_by_occupancy: Mapping[str, Iterable[str]] | None = None,
    check_known_environment: bool = True,
    ignored_robot_geoms: Iterable[str] = (),
    audit_workspace: PathAuditWorkspace | None = None,
    cache_namespace: tuple[object, ...] = (),
    allow_start_margin_escape: bool = False,
    start_margin_escape_max_debt: float = 0.0,
) -> ObservedPathCheck:
    """Audit an explicit multi-waypoint joint path with the whole robot.

    English contract / 英文契约:
        Purpose: interpolate and audit a complete joint-waypoint chain against
        fixed environment geometry and observed occupancies using every robot
        collision geom.
        Inputs: joint waypoints, occupancies, sampling/margin settings, and
        optional planned-contact allow-lists. ``allow_start_margin_escape``
        permits only a positive-clearance start just inside the conservative
        margin to leave along monotonically improving clearance; the endpoint
        must regain the complete margin.
        Output: first collision with global path progress, or a clear result.
        Side effects: allocates and updates scratch MuJoCo FK state only.

    中文契约：
        用途：对完整关节路点链插值，并使用所有机器人碰撞 geom
        检查固定环境和观测占用。
        输入：关节路点、占用、采样/边界设置与可选计划接触白名单。
        ``total_margin`` 非空时表示最终总余量，不再叠加半个体素。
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
    workspace = audit_workspace or PathAuditWorkspace.create(
        mujoco,
        model,
        scene_epoch=0,
    )
    geom_ids = robot_collision_geom_ids(
        model,
        ignored_geom_names=ignored_robot_geoms,
    )
    point_indices = {
        id(occupancy): workspace.point_index_for(occupancy)
        for occupancy in objects
    }
    occupancy_signature = tuple(
        (
            str(occupancy.name),
            id(occupancy),
            id(occupancy.voxel_points),
            len(occupancy.voxel_points),
            float(occupancy.voxel_size),
        )
        for occupancy in objects
    )
    pose_cache_namespace = (
        "observed_occupancy",
        *cache_namespace,
        bool(check_known_environment),
        float(margin),
        None if total_margin is None else float(total_margin),
        tuple(sorted(str(name) for name in ignored_robot_geoms)),
        tuple(
            (name, tuple(sorted(geoms)))
            for name, geoms in sorted(allowed_map.items())
        ),
        bool(allow_start_margin_escape),
        float(start_margin_escape_max_debt),
        occupancy_signature,
    )

    def evaluate_observed_pose(current_probe) -> ObservedPathCheck:
        """Audit one already-forwarded pose against the frozen scene scan.

        检查一个已完成正运动学的位姿是否碰到当前冻结扫描占用。
        """

        if check_known_environment:
            environment_result = check_robot_pose_against_known_environment(
                model,
                current_probe,
                robot_geom_ids=geom_ids,
            )
            if not environment_result.safe:
                return environment_result
        for occupancy in objects:
            pad_result = check_gripper_envelope_against_occupancy(
                model,
                current_probe,
                occupancy,
                margin=float(margin),
                total_margin=total_margin,
                allowed_robot_geoms=allowed_map.get(occupancy.name, ()),
                robot_geom_ids=geom_ids,
            )
            if not pad_result.safe:
                return pad_result
            result = check_robot_pose_against_points(
                mujoco,
                model,
                current_probe,
                occupancy.name,
                occupancy.voxel_points,
                margin=float(margin),
                voxel_size=float(occupancy.voxel_size),
                total_margin=total_margin,
                allowed_robot_geoms=allowed_map.get(occupancy.name, ()),
                robot_geom_ids=geom_ids,
                point_index=point_indices[id(occupancy)],
            )
            if not result.safe:
                return result
        return ObservedPathCheck(safe=True)

    sample_index = 0
    start_escape_key: tuple[str | None, str | None] | None = None
    start_escape_clearance = float("-inf")
    unresolved_escape: ObservedPathCheck | None = None
    for segment_index, (start, goal) in enumerate(zip(chain, chain[1:])):
        for local_index, fraction in enumerate(
            np.linspace(0.0, 1.0, segment_counts[segment_index])
        ):
            if segment_index and local_index == 0:
                continue
            qpose = start + (goal - start) * float(fraction)

            result = workspace.evaluate_pose(
                mujoco,
                model,
                qpose,
                namespace=pose_cache_namespace,
                evaluator=evaluate_observed_pose,
            )
            if not result.safe:
                signed_clearance = result.minimum_signed_clearance
                safety_margin = result.safety_margin
                escape_key = (result.blocker, result.robot_geom)
                start_debt = (
                    float(safety_margin) - float(signed_clearance)
                    if signed_clearance is not None and safety_margin is not None
                    else float("inf")
                )
                if (
                    sample_index == 0
                    and bool(allow_start_margin_escape)
                    and result.reason == "observed_occupancy_collision"
                    and signed_clearance is not None
                    and float(signed_clearance) > 0.0
                    and start_debt
                    <= max(float(start_margin_escape_max_debt), 0.0) + 1e-12
                ):
                    start_escape_key = escape_key
                    start_escape_clearance = float(signed_clearance)
                    unresolved_escape = result
                    sample_index += 1
                    continue
                if (
                    start_escape_key is not None
                    and escape_key == start_escape_key
                    and signed_clearance is not None
                    and float(signed_clearance) + 1e-9
                    >= start_escape_clearance
                ):
                    start_escape_clearance = float(signed_clearance)
                    unresolved_escape = result
                    sample_index += 1
                    continue
                return _path_progress_result(
                    result,
                    sample_index=sample_index,
                    sample_count=total,
                )
            if start_escape_key is not None:
                start_escape_key = None
                unresolved_escape = None
            sample_index += 1
    if unresolved_escape is not None:
        return _path_progress_result(
            unresolved_escape,
            sample_index=max(sample_index - 1, 0),
            sample_count=total,
        )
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
    total_margin: float | None = None,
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
        total_margin=total_margin,
        ignored_robot_geoms=ignored_robot_geoms,
    )
