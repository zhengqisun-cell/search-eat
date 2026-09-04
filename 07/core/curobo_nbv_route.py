"""Optional cuRobo route planner for wrist-camera NBV motion.

Inputs / 输入:
    A current and goal six-joint SO-101 configuration plus the fused RGB-D
    ``scan`` dictionary used by the production NBV planner. Object geometry is
    taken only from :class:`observed_occupancy.ObservedOccupancy`; platform
    geometry is taken from observed or accepted inferred RGB-D boundaries.

Outputs / 输出:
    :class:`CuroboRouteResult` containing a candidate joint-space trajectory
    and timing/status evidence. The result is only a proposal: callers must
    still apply the production observed-occupancy, known-free-space and
    execution-time contact guards.

This module deliberately imports cuRobo lazily. Normal ``safe_roadmap`` runs
therefore have no CUDA dependency and preserve their established behaviour.

本模块将 cuRobo 限定为“候选自由空间路线生成器”。它不决定下一视角，
不读取仿真物体位姿，也不取代现有的未知空间与执行期安全审计。
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Mapping, Sequence

import numpy as np

import config as cfg


@dataclass(frozen=True)
class CuroboRouteResult:
    """One cuRobo route proposal and its machine-readable diagnostics.

    输入由 :meth:`CuroboNBVRoutePlanner.plan` 提供；输出中 ``qposes`` 是候选
    轨迹，``success=False`` 表示 cuRobo 未找到路线，不代表物理上不可达。
    """

    success: bool
    qposes: tuple[np.ndarray, ...] = ()
    status: str = "unavailable"
    wall_s: float = 0.0
    solve_s: float | None = None
    setup_s: float = 0.0
    scene_update_s: float = 0.0
    raw_waypoints: int = 0

    def to_log(self) -> dict[str, object]:
        """Return JSON-safe route diagnostics without changing planner state.

        返回可写入结果 JSON 的路线状态和耗时，无副作用。
        """

        return {
            "planner": "curobo",
            "success": bool(self.success),
            "status": str(self.status),
            "wall_s": round(float(self.wall_s), 6),
            "solve_s": (
                None if self.solve_s is None else round(float(self.solve_s), 6)
            ),
            "setup_s": round(float(self.setup_s), 6),
            "scene_update_s": round(float(self.scene_update_s), 6),
            "waypoints": len(self.qposes),
            "raw_waypoints": int(self.raw_waypoints),
        }


def _simplify_joint_route(
    route: np.ndarray,
    start_qpose: np.ndarray,
    *,
    tolerance: float = 0.003,
) -> tuple[np.ndarray, ...]:
    """Remove redundant cuRobo samples while preserving joint-space shape.

    Inputs / 输入:
        Dense cuRobo route, measured start state and maximum joint-space chord
        error in radians.
    Outputs / 输出:
        Ordered sparse waypoints. The production swept-path checker will
        interpolate and validate every simplified segment before motion.

    这里只删除几乎共线的密集点，不会授权运动；简化后的
    每段仍必须通过 07 原有的整机与观测空间安全复核。
    """

    points = np.asarray(route, dtype=np.float64).reshape(-1, 6)
    if len(points) == 0:
        return ()
    keep_unique = [0]
    for index in range(1, len(points)):
        if float(np.linalg.norm(points[index] - points[keep_unique[-1]])) > 1e-6:
            keep_unique.append(index)
    points = points[keep_unique]
    if len(points) <= 2:
        simplified = points
    else:
        keep = {0, len(points) - 1}
        stack = [(0, len(points) - 1)]
        while stack:
            first, last = stack.pop()
            segment = points[last] - points[first]
            denominator = float(np.dot(segment, segment))
            interior = points[first + 1 : last]
            if len(interior) == 0:
                continue
            if denominator <= 1e-12:
                distances = np.linalg.norm(interior - points[first], axis=1)
            else:
                fractions = np.clip(
                    ((interior - points[first]) @ segment) / denominator,
                    0.0,
                    1.0,
                )
                projections = points[first] + fractions[:, None] * segment
                distances = np.linalg.norm(interior - projections, axis=1)
            local = int(np.argmax(distances))
            if float(distances[local]) <= float(tolerance):
                continue
            split = first + 1 + local
            keep.add(split)
            stack.append((first, split))
            stack.append((split, last))
        simplified = points[sorted(keep)]
    start = np.asarray(start_qpose, dtype=np.float64).reshape(6)
    if len(simplified) > 1 and float(np.linalg.norm(simplified[0] - start)) < 1e-5:
        simplified = simplified[1:]
    return tuple(np.asarray(item, dtype=np.float64) for item in simplified)


def _default_runtime_root() -> Path:
    """Locate the isolated runtime next to the desktop workspace.

    优先使用 ``SEARCH_EAT_CUROBO_RUNTIME``；否则使用当前工作区旁的
    ``.curobo-runtime/search-eat-07``。
    """

    configured = os.environ.get("SEARCH_EAT_CUROBO_RUNTIME")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[3] / ".curobo-runtime" / "search-eat-07"


def _occupancy_cuboid(occupancy, plane_z: float | None) -> dict[str, object]:
    """Convert one RGB-D occupancy OBB to a cuRobo cuboid.

    输入为观测 OBB 和可选支撑平面高度；输出为 cuRobo cuboid 记录。
    底面保守延伸到支撑面，避免只看到顶面时伪造空心障碍。
    """

    axes = np.asarray(occupancy.obb_axes_xy, dtype=np.float64).reshape(2, 2)
    yaw = math.atan2(float(axes[1, 0]), float(axes[0, 0]))
    z_range = np.asarray(occupancy.z_range, dtype=np.float64).reshape(2)
    z_min = float(np.min(z_range))
    if plane_z is not None and math.isfinite(float(plane_z)):
        z_min = min(z_min, float(plane_z))
    z_max = float(np.max(z_range))
    half_xy = np.maximum(
        np.asarray(occupancy.obb_half_xy, dtype=np.float64).reshape(2),
        0.004,
    )
    center = [
        float(occupancy.obb_center_xy[0]),
        float(occupancy.obb_center_xy[1]),
        0.5 * (z_min + z_max),
    ]
    dims = [
        2.0 * float(half_xy[0]),
        2.0 * float(half_xy[1]),
        max(z_max - z_min, 0.008),
    ]
    return {
        "dims": dims,
        "pose": center
        + [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)],
    }


def _sphere_intersects_wall_segment(
    sphere: np.ndarray,
    *,
    center_xy: np.ndarray,
    half_xy: np.ndarray,
    z_min: float,
    z_max: float,
) -> bool:
    """Return whether one start-state robot sphere occupies a wall segment.

    Inputs / 输入:
        One ``[x, y, z, radius]`` sphere and one axis-aligned wall segment.
    Output / 输出:
        ``True`` only when their XY and Z extents overlap. This supports the
        same bounded start-state escape concept as the downstream audit.
        仅当起点机器人球与未知边界段的 XY 和 Z 范围都重叠时
        返回 ``True``，用于保留有界起点退出口。
    """

    value = np.asarray(sphere, dtype=np.float64).reshape(4)
    radius = max(0.0, float(value[3]))
    if float(value[2]) + radius < z_min or float(value[2]) - radius > z_max:
        return False
    delta = np.maximum(
        np.abs(value[:2] - np.asarray(center_xy, dtype=np.float64))
        - np.asarray(half_xy, dtype=np.float64),
        0.0,
    )
    return float(np.linalg.norm(delta)) <= radius


def _unknown_workplane_wall_cuboids(
    coverage_state,
    *,
    plane_z: float | None,
    safe_z: float,
    start_spheres: np.ndarray | None = None,
    authorized_frontier_cells: Sequence[int] = (),
) -> tuple[dict[str, object], dict[str, int]]:
    """Convert the known-free boundary into compact vertical cuRobo walls.

    Inputs / 输入:
        A workspace coverage snapshot, observed support-plane height, low-path
        threshold, and optional start-state robot spheres.
    Outputs / 输出:
        Named cuRobo cuboids plus counts of raw, retained and start-exempt edge
        segments. Only RGB-D-derived free cells are consumed.

    The walls lie on grid edges between observed free cells and all cells not
    yet confirmed free. Collinear segments are merged exactly; no observed
    free cell is filled. / 竖直墙位于已观测自由网格与尚未确认
    自由网格之间。共线段会精确合并，不会填充已观测自由区。
    """

    empty_stats = {
        "raw_segments": 0,
        "retained_segments": 0,
        "start_exempt": 0,
        "frontier_exempt": 0,
    }
    if coverage_state is None or plane_z is None:
        return {}, empty_stats
    known = {
        int(cell) for cell in getattr(coverage_state, "observed_plane_cells", ())
    }
    shape = tuple(int(value) for value in getattr(coverage_state, "shape", (0, 0)))
    if not known or len(shape) != 2 or min(shape) <= 0 or safe_z <= plane_z:
        return {}, empty_stats
    rows, cols = shape
    resolution = float(getattr(coverage_state, "resolution", cfg.WORKPLANE_GRID_RESOLUTION))
    x_min = float(cfg.WORKPLANE_DISCOVERY_X_RANGE[0])
    y_min = float(cfg.WORKPLANE_DISCOVERY_Y_RANGE[0])
    thickness = min(0.002, 0.25 * resolution)
    z_min = float(plane_z)
    z_max = float(safe_z)
    spheres = np.asarray(
        np.empty((0, 4)) if start_spheres is None else start_spheres,
        dtype=np.float64,
    ).reshape(-1, 4)
    authorized = {int(cell) for cell in authorized_frontier_cells}
    # A one-cell opening is narrower than the distal collision envelope. Use
    # the measured start-state sphere radius to create a robot-sized aperture
    # around only the frontier currently being explored. The remaining
    # unknown boundary stays closed and the exact downstream audit still owns
    # final motion authorization.
    # 单网格开口容不下末端碰撞包络，因此仅在当前待探 frontier
    # 周围按起始碰撞球半径扩宽；其余未知边界仍保持封闭。
    aperture_radius_cells = (
        0
        if not authorized
        else max(
            1,
            int(
                math.ceil(
                    min(0.04, float(np.max(spheres[:, 3])) if len(spheres) else 0.0)
                    / resolution
                )
            ),
        )
    )
    authorized_xy = tuple(divmod(cell, cols) for cell in authorized)

    def is_authorized_aperture(cell: int) -> bool:
        """Return whether one unknown cell belongs to the active aperture.

        输入一个未知网格索引；输出它是否位于当前 frontier
        的机器人尺寸受控开口内。
        """

        iy, ix = divmod(cell, cols)
        return any(
            max(abs(ix - frontier_ix), abs(iy - frontier_iy))
            <= aperture_radius_cells
            for frontier_iy, frontier_ix in authorized_xy
        )

    # Edge keys are (orientation, fixed grid line, varying segment index).
    # ``v`` is a vertical XY line (constant x), ``h`` a horizontal line.
    raw_edges: dict[tuple[str, int, int], int] = {}
    for cell in known:
        iy, ix = divmod(cell, cols)
        if not (0 <= ix < cols and 0 <= iy < rows):
            continue
        for dx, dy, orientation, fixed, varying in (
            (-1, 0, "v", ix, iy),
            (1, 0, "v", ix + 1, iy),
            (0, -1, "h", iy, ix),
            (0, 1, "h", iy + 1, ix),
        ):
            nx, ny = ix + dx, iy + dy
            if not (0 <= nx < cols and 0 <= ny < rows):
                continue
            neighbor = ny * cols + nx
            if neighbor not in known:
                raw_edges[(orientation, fixed, varying)] = neighbor

    retained: set[tuple[str, int, int]] = set()
    start_exempt = 0
    frontier_exempt = 0
    for (orientation, fixed, varying), unknown_neighbor in raw_edges.items():
        if is_authorized_aperture(unknown_neighbor):
            frontier_exempt += 1
            continue
        if orientation == "v":
            center_xy = np.array(
                [x_min + fixed * resolution, y_min + (varying + 0.5) * resolution]
            )
            half_xy = np.array([0.5 * thickness, 0.5 * resolution])
        else:
            center_xy = np.array(
                [x_min + (varying + 0.5) * resolution, y_min + fixed * resolution]
            )
            half_xy = np.array([0.5 * resolution, 0.5 * thickness])
        if any(
            _sphere_intersects_wall_segment(
                sphere,
                center_xy=center_xy,
                half_xy=half_xy,
                z_min=z_min,
                z_max=z_max,
            )
            for sphere in spheres
        ):
            start_exempt += 1
            continue
        retained.add((orientation, fixed, varying))

    grouped: dict[tuple[str, int], list[int]] = {}
    for orientation, fixed, varying in retained:
        grouped.setdefault((orientation, fixed), []).append(varying)
    cuboids: dict[str, object] = {}
    wall_index = 0
    for (orientation, fixed), values in sorted(grouped.items()):
        ordered = sorted(set(values))
        run_start = run_end = ordered[0]
        runs: list[tuple[int, int]] = []
        for value in ordered[1:]:
            if value == run_end + 1:
                run_end = value
            else:
                runs.append((run_start, run_end))
                run_start = run_end = value
        runs.append((run_start, run_end))
        for first, last in runs:
            span = (last - first + 1) * resolution
            if orientation == "v":
                center_xy = [
                    x_min + fixed * resolution,
                    y_min + 0.5 * (first + last + 1) * resolution,
                ]
                dims_xy = [thickness, span]
            else:
                center_xy = [
                    x_min + 0.5 * (first + last + 1) * resolution,
                    y_min + fixed * resolution,
                ]
                dims_xy = [span, thickness]
            cuboids[f"unknown_boundary_{wall_index:03d}"] = {
                "dims": [*dims_xy, z_max - z_min],
                "pose": [
                    *center_xy,
                    0.5 * (z_min + z_max),
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                ],
            }
            wall_index += 1
    return cuboids, {
        "raw_segments": len(raw_edges),
        "retained_segments": len(retained),
        "start_exempt": start_exempt,
        "frontier_exempt": frontier_exempt,
    }


def observed_scene_dict(
    scan: Mapping[str, object],
    *,
    coverage_state=None,
    start_spheres: np.ndarray | None = None,
    authorized_frontier_cells: Sequence[int] = (),
) -> dict[str, object]:
    """Build a cuRobo scene solely from current RGB-D beliefs.

    Inputs / 输入:
        Fused scan with ``occupancies`` and observed/inferred platform fields,
        plus optional workspace coverage and start-state robot spheres.
    Outputs / 输出:
        ``{"cuboid": ...}`` accepted by cuRobo. No MuJoCo body pose or scene
        name is read.
    """

    plane_z_value = scan.get("platform_plane_z")
    plane_z = (
        float(plane_z_value)
        if plane_z_value is not None and math.isfinite(float(plane_z_value))
        else None
    )
    cuboids: dict[str, object] = {}
    for name, occupancy in sorted(
        dict(scan.get("occupancies", {})).items(),
        key=lambda item: str(item[0]),
    ):
        if occupancy is None:
            continue
        cuboids[f"observed_{name}"] = _occupancy_cuboid(occupancy, plane_z)

    bounds = scan.get("observed_platform_bounds_xy")
    if bounds is None and bool(scan.get("platform_boundary_inferred", False)):
        bounds = scan.get("inferred_platform_bounds_xy")
    if bounds is not None and plane_z is not None:
        x_bounds, y_bounds = bounds
        x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
        y_min, y_max = float(y_bounds[0]), float(y_bounds[1])
        if x_max > x_min and y_max > y_min:
            thickness = 0.05
            cuboids["observed_platform"] = {
                "dims": [x_max - x_min, y_max - y_min, thickness],
                "pose": [
                    0.5 * (x_min + x_max),
                    0.5 * (y_min + y_max),
                    plane_z - 0.5 * thickness,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                ],
            }
    unknown_walls, _ = _unknown_workplane_wall_cuboids(
        coverage_state,
        plane_z=plane_z,
        safe_z=float(cfg.GLOBAL_VIEW_DYNAMIC_UNKNOWN_PATH_SAFE_Z),
        start_spheres=start_spheres,
        authorized_frontier_cells=authorized_frontier_cells,
    )
    cuboids.update(unknown_walls)
    return {"cuboid": cuboids}


class CuroboNBVRoutePlanner:
    """Persistent cuRobo adapter used by one complete task episode.

    Public interface / 公开接口:
        ``plan(start, goal, scan)`` plans one endpoint; ``plan_many(...)``
        solves a shortlist in one fixed-size CUDA batch.
        ``to_json()`` exposes aggregate timings; ``close()`` releases CUDA
        graph resources. Setup and warmup happen once, on the first call.
    """

    name = "curobo"
    BATCH_SIZE = 32

    def __init__(self, runtime_root: Path | None = None) -> None:
        """Create a lazy episode-local adapter without allocating CUDA yet.

        Input is an optional isolated runtime root; output state owns planner
        resources and aggregate telemetry for one episode.
        输入为可选的隔离运行时路径；输出状态在首次规划前不分配
        CUDA，并统一持有单回合规划器资源与统计。
        """

        self.runtime_root = (runtime_root or _default_runtime_root()).resolve()
        self._planner = None
        self._torch = None
        self._joint_state_type = None
        self._scene_type = None
        self._scene_fingerprint: str | None = None
        self._setup_s = 0.0
        self._scene_update_s = 0.0
        self._planning_s = 0.0
        self._requests = 0
        self._successes = 0
        self._batches = 0
        self._unknown_wall_cuboids = 0
        self._unknown_wall_raw_segments = 0
        self._unknown_wall_start_exempt = 0
        self._unknown_wall_frontier_exempt = 0

    def _load_runtime(self) -> None:
        """Load and warm the isolated cuRobo runtime once.

        仅首次调用时加载与预热；不会替换 07 已导入的 PyTorch。
        """

        if self._planner is not None:
            return
        source = self.runtime_root / "src"
        site_packages = next(
            iter(sorted((self.runtime_root / "env" / "lib").glob("python*/site-packages"))),
            None,
        )
        robot_config = self.runtime_root / "so101-curobo-calibrated.yml"
        if not source.is_dir() or site_packages is None or not robot_config.is_file():
            raise RuntimeError(
                f"cuRobo runtime incomplete at {self.runtime_root}; "
                "expected src, env/lib/python*/site-packages and calibrated config"
            )
        source_text = str(source)
        if source_text not in sys.path:
            sys.path.insert(0, source_text)
        site_text = str(site_packages)
        if site_text not in sys.path:
            # Append third-party dependencies so the active 07 environment's
            # torch/mujoco packages keep precedence.
            sys.path.append(site_text)

        # ``cuda`` is a namespace package already present in the 07 environment.
        # Extend that namespace explicitly so ``cuda.core`` and its matching
        # pathfinder come from the isolated, internally consistent runtime,
        # without placing the isolated torch ahead of the active environment.
        # 07 环境已有较早的 ``cuda`` 命名空间；只把隔离环境的
        # cuda 子包放到该命名空间前面，不改变已加载的 PyTorch。
        import cuda

        isolated_cuda = str(site_packages / "cuda")
        cuda.__path__ = [
            isolated_cuda,
            *[item for item in cuda.__path__ if str(item) != isolated_cuda],
        ]

        started = time.perf_counter()
        import torch
        from curobo._src.geom.types import SceneCfg
        from curobo.batch_motion_planner import BatchMotionPlanner, MotionPlannerCfg
        from curobo.types import JointState

        if not torch.cuda.is_available():
            raise RuntimeError("cuRobo NBV route planner requires an available CUDA device")
        config = MotionPlannerCfg.create(
            robot=str(robot_config),
            scene_model={"cuboid": {}},
            # 192 leaves room for observed OBBs and merged unknown-boundary
            # walls while keeping Warp's flattened CUDA launch below its
            # signed 32-bit index limit for a 32-problem batch.
            # 192 既能容纳观测 OBB 和合并后的未知边界墙，
            # 也能避免 32 路批处理超过 Warp 的 32 位索引上限。
            collision_cache={"cuboid": 192},
            random_seed=0,
            use_cuda_graph=True,
            max_batch_size=self.BATCH_SIZE,
        )
        self._planner = BatchMotionPlanner(config)
        # Workspace NBV produces many nearby joint goals. One batched
        # trajectory-optimization pass is the fast path; the existing 07
        # observed-space audit remains the final route authority.
        self._planner.warmup(enable_graph=False, num_warmup_iterations=1)
        self._torch = torch
        self._joint_state_type = JointState
        self._scene_type = SceneCfg
        self._setup_s = time.perf_counter() - started

    def _joint_state(self, values: np.ndarray):
        """Convert one or more six-joint NumPy vectors to planner state.

        输入一个或多个六维关节向量，输出 cuRobo ``JointState``。
        """

        assert self._planner is not None
        assert self._torch is not None
        assert self._joint_state_type is not None
        array = np.asarray(values, dtype=np.float64).reshape(-1, 6)
        tensor = self._torch.tensor(
            array.tolist(),
            device="cuda",
            dtype=self._torch.float32,
        )
        return self._joint_state_type.from_position(
            tensor,
            joint_names=self._planner.joint_names,
        )

    def _start_robot_spheres(self, start_qpose: np.ndarray) -> np.ndarray:
        """Return cuRobo collision spheres at the measured route start.

        输入实测起始关节位姿，输出 cuRobo 标定的机器人碰撞球，
        仅用于构建与现有审计一致的有界起点退出口。
        """

        assert self._planner is not None
        state = self._planner.compute_kinematics(self._joint_state(start_qpose))
        spheres = state.robot_spheres
        if spheres is None:
            return np.empty((0, 4), dtype=np.float64)
        return spheres.detach().reshape(-1, 4).cpu().numpy().astype(np.float64)

    def _update_scene(
        self,
        scan: Mapping[str, object],
        coverage_state,
        start_qpose: np.ndarray,
        authorized_frontier_cells: Sequence[int],
    ) -> float:
        """Update cuRobo only when the observation-derived scene changes.

        输入当前融合观测；输出本次场景更新耗时。相同观测指纹不重复上传。
        """

        assert self._planner is not None
        assert self._scene_type is not None
        start_spheres = self._start_robot_spheres(start_qpose)
        scene = observed_scene_dict(scan)
        unknown_walls, wall_stats = _unknown_workplane_wall_cuboids(
            coverage_state,
            plane_z=(
                None
                if scan.get("platform_plane_z") is None
                else float(scan.get("platform_plane_z"))
            ),
            safe_z=float(cfg.GLOBAL_VIEW_DYNAMIC_UNKNOWN_PATH_SAFE_Z),
            start_spheres=start_spheres,
            authorized_frontier_cells=authorized_frontier_cells,
        )
        scene.setdefault("cuboid", {}).update(unknown_walls)
        self._unknown_wall_cuboids = len(unknown_walls)
        self._unknown_wall_raw_segments = int(wall_stats["raw_segments"])
        self._unknown_wall_start_exempt = int(wall_stats["start_exempt"])
        self._unknown_wall_frontier_exempt = int(wall_stats["frontier_exempt"])
        encoded = json.dumps(scene, sort_keys=True, separators=(",", ":")).encode()
        fingerprint = hashlib.sha256(encoded).hexdigest()
        if fingerprint == self._scene_fingerprint:
            return 0.0
        started = time.perf_counter()
        self._planner.update_world(self._scene_type.create(scene))
        elapsed = time.perf_counter() - started
        self._scene_fingerprint = fingerprint
        self._scene_update_s += elapsed
        return elapsed

    @staticmethod
    def _result_time(result) -> float | None:
        """Read cuRobo solve time across compatible result revisions.

        输入 cuRobo 结果，输出可序列化的求解时间。
        """

        if result is None:
            return None
        value = getattr(result, "solve_time", None)
        if value is None:
            value = getattr(result, "total_time", None)
        return None if value is None else float(value)

    def _decode_batch_result(
        self,
        result,
        goals: Sequence[np.ndarray],
        *,
        start_qpose: np.ndarray,
        wall_s: float,
        scene_update_s: float,
    ) -> tuple[CuroboRouteResult, ...]:
        """Split one fixed-size cuRobo result into requested candidate routes.

        Padding entries are ignored. Each requested goal receives one result,
        preserving the NBV shortlist order.
        忽略补齐槽位，并按 NBV 短名单原顺序返回每条路线。
        """

        requested = len(goals)
        solve_s = self._result_time(result)
        if result is None or result.js_solution is None:
            status = "no_result" if result is None else str(
                getattr(result, "status", "failed")
            )
            return tuple(
                CuroboRouteResult(
                    success=False,
                    status=status,
                    wall_s=wall_s,
                    solve_s=solve_s,
                    setup_s=self._setup_s,
                    scene_update_s=scene_update_s,
                )
                for _ in goals
            )

        success = result.success.detach().bool()
        success = success.reshape(self.BATCH_SIZE, -1)
        positions = result.js_solution.position.detach()
        if positions.shape[0] == self.BATCH_SIZE:
            if positions.ndim == 3:
                positions = positions.unsqueeze(1)
            elif positions.ndim != 4:
                positions = None
        elif positions.shape[0] % self.BATCH_SIZE == 0:
            seed_count = positions.shape[0] // self.BATCH_SIZE
            positions = positions.reshape(
                self.BATCH_SIZE,
                seed_count,
                *positions.shape[1:],
            )
        else:
            positions = None

        decoded: list[CuroboRouteResult] = []
        for index, goal in enumerate(goals):
            successful_seeds = self._torch.nonzero(success[index], as_tuple=False)
            if positions is None or successful_seeds.numel() == 0:
                decoded.append(
                    CuroboRouteResult(
                        success=False,
                        status=str(getattr(result, "status", "failed")),
                        wall_s=wall_s,
                        solve_s=solve_s,
                        setup_s=self._setup_s,
                        scene_update_s=scene_update_s,
                    )
                )
                continue
            seed_index = min(int(successful_seeds[0, 0].item()), positions.shape[1] - 1)
            route = positions[index, seed_index].reshape(-1, 6).cpu().numpy()
            raw_waypoints = len(route)
            qposes = _simplify_joint_route(route, start_qpose)
            endpoint_error = (
                float("inf")
                if not qposes
                else float(
                    np.linalg.norm(
                        qposes[-1] - np.asarray(goal, dtype=np.float64).reshape(6)
                    )
                )
            )
            if endpoint_error > 5e-3:
                decoded.append(
                    CuroboRouteResult(
                        success=False,
                        status="endpoint_error",
                        wall_s=wall_s,
                        solve_s=solve_s,
                        setup_s=self._setup_s,
                        scene_update_s=scene_update_s,
                        raw_waypoints=raw_waypoints,
                    )
                )
                continue
            self._successes += 1
            decoded.append(
                CuroboRouteResult(
                    success=True,
                    qposes=qposes,
                    status=str(getattr(result, "status", "success")),
                    wall_s=wall_s,
                    solve_s=solve_s,
                    setup_s=self._setup_s,
                    scene_update_s=scene_update_s,
                    raw_waypoints=raw_waypoints,
                )
            )
        if len(decoded) != requested:
            raise RuntimeError("cuRobo batch decoding lost requested candidates")
        return tuple(decoded)

    def plan_many(
        self,
        start_qpose: np.ndarray,
        goal_qposes: Sequence[np.ndarray],
        scan: Mapping[str, object],
        coverage_state=None,
        authorized_frontier_cells: Sequence[int] | None = None,
    ) -> tuple[CuroboRouteResult, ...]:
        """Plan an ordered NBV shortlist in fixed-size CUDA batches.

        Inputs / 输入:
            One measured start state, ordered candidate goals and RGB-D belief.
        Outputs / 输出:
            One :class:`CuroboRouteResult` per goal in the same order. Goals
            beyond one CUDA batch are split deterministically.
        """

        goals = tuple(
            np.asarray(goal, dtype=np.float64).reshape(6) for goal in goal_qposes
        )
        if not goals:
            return ()
        self._load_runtime()
        assert self._planner is not None
        if authorized_frontier_cells is None:
            authorized_frontier_cells = tuple(
                int(cell)
                for cell in getattr(coverage_state, "search_priority_cells", ())
            )
        scene_update_s = self._update_scene(
            scan,
            coverage_state,
            start_qpose,
            authorized_frontier_cells,
        )
        decoded: list[CuroboRouteResult] = []
        for offset in range(0, len(goals), self.BATCH_SIZE):
            chunk = goals[offset : offset + self.BATCH_SIZE]
            padded = list(chunk)
            padded.extend([chunk[-1]] * (self.BATCH_SIZE - len(chunk)))
            starts = np.repeat(
                np.asarray(start_qpose, dtype=np.float64).reshape(1, 6),
                self.BATCH_SIZE,
                axis=0,
            )
            started = time.perf_counter()
            result = self._planner.plan_cspace(
                self._joint_state(np.asarray(padded)),
                self._joint_state(starts),
                # First try the fast local optimizer. If any endpoint remains
                # unsolved, the second pass adds cuRobo's graph seed so the
                # batch can rise above and route around unknown-space walls.
                # 先尝试快速局部优化；仍有失败终点时，第二轮
                # 加入 cuRobo 图搜索种子，以先抬高再绕过未知边界墙。
                max_attempts=2,
                success_ratio=1.0,
                enable_graph_attempt=1,
            )
            wall_s = time.perf_counter() - started
            self._batches += 1
            self._planning_s += wall_s
            decoded.extend(
                self._decode_batch_result(
                    result,
                    chunk,
                    start_qpose=np.asarray(start_qpose, dtype=np.float64),
                    wall_s=wall_s,
                    scene_update_s=scene_update_s if offset == 0 else 0.0,
                )
            )
        self._requests += len(goals)
        return tuple(decoded)

    def plan(
        self,
        start_qpose: np.ndarray,
        goal_qpose: np.ndarray,
        scan: Mapping[str, object],
        coverage_state=None,
        authorized_frontier_cells: Sequence[int] | None = None,
    ) -> CuroboRouteResult:
        """Plan one collision-aware candidate route.

        Inputs / 输入:
            Measured start joints, one NBV endpoint and current RGB-D belief.
        Outputs / 输出:
            Candidate trajectory and timings. The caller remains responsible
            for exact observed-point and unknown-space validation.
        """

        return self.plan_many(
            start_qpose,
            (goal_qpose,),
            scan,
            coverage_state,
            authorized_frontier_cells,
        )[0]

    def to_json(self) -> dict[str, object]:
        """Return aggregate setup, scene-update and route timing evidence.

        返回整回合累计请求数、成功数与耗时，无副作用。
        """

        return {
            "name": self.name,
            "runtime_root": str(self.runtime_root),
            "initialized": self._planner is not None,
            "setup_s": float(self._setup_s),
            "scene_update_s": float(self._scene_update_s),
            "planning_s": float(self._planning_s),
            "requests": int(self._requests),
            "batches": int(self._batches),
            "successes": int(self._successes),
            "unknown_wall_cuboids": int(self._unknown_wall_cuboids),
            "unknown_wall_raw_segments": int(self._unknown_wall_raw_segments),
            "unknown_wall_start_exempt": int(self._unknown_wall_start_exempt),
            "unknown_wall_frontier_exempt": int(
                self._unknown_wall_frontier_exempt
            ),
        }

    def close(self) -> None:
        """Release planner CUDA resources; repeated calls are harmless.

        释放 cuRobo/CUDA 资源；重复调用不会产生新动作。
        """

        if self._planner is not None and hasattr(self._planner, "destroy"):
            self._planner.destroy()
        self._planner = None
