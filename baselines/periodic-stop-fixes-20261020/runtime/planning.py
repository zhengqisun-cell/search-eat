"""平台边缘与台面栅格的唯一所有者；只接受观察与实际运动结果。"""

from dataclasses import dataclass, replace
from copy import copy, deepcopy
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from collections import deque
import hashlib
import ctypes
import inspect
import multiprocessing
import os
from pathlib import Path
import pickle
import time

import numpy as np

from observation import EdgeObservation, Plane, PlatformObservation, ScanConfig, is_target_entity, obstacle_fragments_match


class PlanningExpired(TimeoutError):
    """计算预算耗尽，不表示物理上不存在方案。"""

_PUSH_SEARCH_DEADLINE = None


def check_planning_deadline(deadline):
    if deadline is not None and _PUSH_SEARCH_DEADLINE is not None:
        deadline = min(deadline, _PUSH_SEARCH_DEADLINE.value)
    if deadline is not None and time.monotonic() >= deadline:
        raise PlanningExpired("本轮规划计算预算耗尽")


def _supported_call(method, *args, **kwargs):
    """旧静态测试适配器可省略执行器新增的私有可选参数。"""
    parameters = inspect.signature(method).parameters
    if not any(value.kind == inspect.Parameter.VAR_KEYWORD for value in parameters.values()):
        kwargs = {key: value for key, value in kwargs.items() if key in parameters}
    return method(*args, **kwargs)


def _planning_cpus(limit, available=None):
    available = sorted(os.sched_getaffinity(0) if available is None else available)
    physical = {}
    for cpu in available:
        directory = Path('/sys/devices/system/cpu') / f'cpu{cpu}' / 'topology'
        try:
            key = ((directory / 'physical_package_id').read_text().strip(),
                   (directory / 'core_id').read_text().strip())
        except OSError:
            key = cpu
        physical.setdefault(key, cpu)
    return list(physical.values())[:limit]


def _single_thread_numeric():
    """使用已经载入的BLAS线程入口；不引入新的运行依赖。"""
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    libraries = {line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                 if 'openblas' in line.lower() and line.split()[-1].startswith('/')}
    for path in libraries:
        library = ctypes.CDLL(path)
        for name in ('openblas_set_num_threads', 'openblas_set_num_threads64_', 'scipy_openblas_set_num_threads'):
            setter = getattr(library, name, None)
            if setter is not None:
                setter.argtypes = [ctypes.c_int]
                setter(1)
                break


def _push_worker_init(cpus, search_deadline=None):
    global _PUSH_SEARCH_DEADLINE
    _PUSH_SEARCH_DEADLINE = search_deadline
    index = multiprocessing.current_process()._identity[-1] - 1
    os.sched_setaffinity(0, {cpus[index % len(cpus)]})
    global _PUSH_WORKER_ROBOT
    _single_thread_numeric()
    _PUSH_WORKER_ROBOT = None


def _push_worker_probe(delay=.05):
    time.sleep(delay)
    return {'pid': os.getpid(), 'affinity': sorted(os.sched_getaffinity(0))}


def _push_pool(robot, cpu_limit):
    _single_thread_numeric()
    if not hasattr(robot, '_planning_original_affinity'):
        robot._planning_original_affinity = os.sched_getaffinity(0)
        robot._planning_original_thread_affinities = {
            int(path.name): os.sched_getaffinity(int(path.name)) for path in Path('/proc/self/task').iterdir()}
    cpus = _planning_cpus(cpu_limit, robot._planning_original_affinity)
    robot._planning_cpus = cpus
    for path in Path('/proc/self/task').iterdir():
        try:
            os.sched_setaffinity(int(path.name), {cpus[0]})
        except ProcessLookupError:
            pass
    if len(cpus) <= 1:
        pool = getattr(robot, '_planning_pool', None)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
            robot._planning_pool = None
        return None, 1
    pool = getattr(robot, '_planning_pool', None)
    if pool is None or getattr(robot, '_planning_pool_size', None) != len(cpus) - 1:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        # 数值库在线程/进程初始化前即获单线程配置；所有子进程遵守本轮核数限制。
        names = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
        previous = {key: os.environ.get(key) for key in names}
        try:
            for key in names:
                os.environ[key] = '1'
            robot._planning_search_deadline = multiprocessing.get_context('spawn').Value('d', np.inf)
            pool = ProcessPoolExecutor(max_workers=len(cpus) - 1,
                                       mp_context=multiprocessing.get_context('spawn'),
                                       initializer=_push_worker_init,
                                       initargs=(cpus[1:], robot._planning_search_deadline))
            # 启动惰性进程时仍保持配置；首次提交在下面完成。
            probes = [pool.submit(_push_worker_probe) for _ in cpus[1:]]
            robot._planning_pool_probes = probes
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        robot._planning_pool, robot._planning_pool_size = pool, len(cpus) - 1
    return pool, len(cpus)


def _push_job(snapshot, job, robot=None):
    """只处理自身模型和结构化信念；工作进程没有相机或外层环境状态。"""
    worker_owned = robot is None
    if worker_owned:
        global _PUSH_WORKER_ROBOT
        if (_PUSH_WORKER_ROBOT is None or
                _PUSH_WORKER_ROBOT.arm_motion != snapshot.get("arm_motion", "dynamic")):
            if _PUSH_WORKER_ROBOT is not None:
                _PUSH_WORKER_ROBOT.close()
            from simulation import Simulation
            _PUSH_WORKER_ROBOT = Simulation(planning_only=True, arm_motion=snapshot.get("arm_motion", "dynamic"))
        robot = _PUSH_WORKER_ROBOT
    old_deadline = getattr(robot, '_planning_deadline', None)
    robot._planning_deadline = job['deadline']
    result = dict(kind=job['kind'], branch=job['branch'], pid=os.getpid(),
                  affinity=sorted(os.sched_getaffinity(0)), status='finished')
    if worker_owned and snapshot['joints'] is not None and hasattr(robot, 'data'):
        import mujoco
        robot.data.qpos[:6] = snapshot['joints']
        robot.data.qvel[:6] = snapshot['velocity']
        robot.data.ctrl[:6] = snapshot['control']
        mujoco.mj_forward(robot.model, robot.data)
    selected = snapshot['obstacles'][job['obstacle_index']]
    try:
        check_planning_deadline(job['deadline'])
        if job['kind'] == 'seeds':
            result['pool'] = _supported_call(robot._push_start_candidates, selected, job['direction'],
                job['gap'], snapshot['vertices'], route_obstacles(snapshot['obstacles'], snapshot['target']),
                seed_indices=job['seed_indices'],
                **({'above': snapshot['target'].center} if snapshot['grasp_clear'] else {}))
            if time.monotonic() >= job['deadline']:
                result['status'] = 'timed_out'
            return result
        planner = PlatformScan(snapshot['config'], push_weights=snapshot['weights'],
                               push_unknown_limit=snapshot['unknown_limit'])
        planner.vertices, planner.plane = snapshot['vertices'], snapshot['plane']
        planner.obstacles, planner.target = snapshot['obstacles'], snapshot['target']
        pose, distance = job['pose'], job['distance']
        result.update(distance=distance, pose=pose)
        goal = robot._push_start_joints(pose)
        if goal is None:
            result['status'] = 'start_pose_not_found'
            return result
        end = pose.position + (robot.push_contact_gap(pose, selected) + distance) * pose.direction
        robot._push_line_failure = None
        try:
            path = _supported_call(robot._push_cartesian_path, pose, end, start=goal, prefix=job.get('prefix'))
        except ValueError:
            if job.get('prefix') is None:
                raise
            path = robot._push_cartesian_path(pose, end, start=goal)
        result.update(end=end, goal=goal, path=path)
        if path is None:
            result['status'] = 'no_fixed_rotation_line'
            failed = getattr(robot, '_push_line_failure', None)
            if failed is not None:
                result['line_failure_distance'] = max(0., failed - robot.push_contact_gap(pose, selected))
            return result
        if hasattr(robot, '_push_posture_clear') and not robot._push_posture_clear(path, pose.direction):
            result['status'] = 'posture_tracking_margin'
            return result
        if snapshot['local_planner'] is not None:
            planner = snapshot['local_planner']  # 无模型的接口测试沿用注入的几何守卫。
        if not planner.push_path_clear(robot, pose, end, selected, path):
            result['status'] = ('belief_geometry_conflict' if getattr(planner, '_push_prediction_error', None)
                                else 'push_route_blocked')
            if getattr(planner, '_push_prediction_error', None):
                result['reason'] = planner._push_prediction_error
            return result
        if planner._push_forecast is not None:
            final = planner._push_forecast[1].final.get(selected.identifier)
            if final is not None:
                center = (selected.motion_pose[0] if selected.motion_pose is not None else
                          sum(belief_bounds(selected)) / 2.)
                result['predicted_motion_m'] = float((final.center - center) @ pose.direction)
                if result['predicted_motion_m'] <= 1e-6:
                    result['status'] = 'no_predicted_motion'
                    return result
        approach = job.get('approach')
        if approach is None or not np.array_equal(goal, job.get('approach_goal')):
            # 抓取清障给已通过推动验算的起姿更多接近时间；仍受300秒总截止限制。
            approach_seconds = 60. if snapshot['grasp_clear'] else 30.
            robot._planning_deadline = min(job.get('search_deadline', job['deadline']),
                                           time.monotonic() + approach_seconds)
            approach = _supported_call(robot._push_start_path, goal, lambda q, **kw:
                robot._start_pose_clearance(q, snapshot['vertices'], route_obstacles(snapshot['obstacles'], snapshot['target']), **kw),
                tracking_error=robot.push_tracking_error, seconds=approach_seconds, gpu=True)
        if approach is None:
            result['status'] = 'approach_route_not_found'
            return result
        result.update(status='qualified', approach=approach, forecast=planner._push_forecast)
        if snapshot['grasp_clear']:
            # 完整推动已验算；附加抓取预览不能撤销它，也不能占满候选额度。
            stage_deadline = robot._planning_deadline
            robot._planning_deadline = min(stage_deadline, time.monotonic() + 1.)
            try:
                result['grasp'] = planner._forecast_grasp(robot, selected, pose.direction,
                    result.get('predicted_motion_m', distance),
                    final=None if planner._push_forecast is None else
                    planner._push_forecast[1].final.get(selected.identifier))
            except PlanningExpired:
                result['grasp'] = dict(grasp_preview_status='timed_out')
            finally:
                robot._planning_deadline = stage_deadline
        return result
    except PlanningExpired:
        result['status'] = 'timed_out'
        return result
    finally:
        robot._planning_deadline = old_deadline


def belief_bounds(item):
    """裁剪前的位置范围保留为源信念；交叠解除后可恢复。"""
    return (getattr(item, "unclipped_bounds", None)
            or (item.possible_minimum, item.possible_maximum))


def truncate_smaller_boxes(boxes):
    """大盒优先；小盒保留体积最大的非交叠矩形部分，输入不被改写。"""
    result = {key: tuple(np.array(value, dtype=float, copy=True) for value in bounds)
              for key, bounds in boxes.items()}
    if any(a.shape != (3,) or b.shape != (3,) or np.any(b < a)
           or not np.all(np.isfinite([a, b])) for a, b in result.values()):
        raise ValueError("实体裁剪需要有限、非反向的三维包围盒")
    order = sorted(result, key=lambda key: (-float(np.prod(result[key][1] - result[key][0])), key))
    for index, key in enumerate(order):
        low, high = result[key]
        for larger in order[:index]:
            a, b = result[larger]
            if np.any(high <= low) or np.any(b <= a) or np.any(high <= a) or np.any(low >= b):
                continue  # 共享边界不算实体内部交叠。
            candidates = []
            for axis in range(3):
                for bound, lower in ((a[axis], False), (b[axis], True)):
                    left, right = low.copy(), high.copy()
                    if lower:
                        left[axis] = max(left[axis], min(bound, right[axis]))
                    else:
                        right[axis] = min(right[axis], max(bound, left[axis]))
                    candidates.append((float(np.prod(right - left)), left, right))
            _, low, high = max(candidates, key=lambda option: option[0])
            result[key] = low, high
    return result


@dataclass
class EdgeBelief:
    anchor: np.ndarray
    direction: np.ndarray
    inward: np.ndarray
    support_low: float
    support_high: float
    low: float = -np.inf
    high: float = np.inf

    @property
    def kind(self):
        ends = int(np.isfinite(self.low)) + int(np.isfinite(self.high))
        return ("line", "ray", "segment")[ends]


@dataclass
class ObstacleBelief:
    identifier: int
    minimum: np.ndarray
    maximum: np.ndarray
    possible_minimum: np.ndarray
    possible_maximum: np.ndarray
    color: np.ndarray
    height_known: bool
    last_seen: float
    relocated: bool = False
    seam_range: tuple[float | None, float | None] = (None, None)
    uncertain: bool = False  # 动作预测不是实测位置；possible_* 保存暂时可能范围。
    motion_pose: tuple | None = None  # 预测中心、朝向、局部半尺寸；不能当作实测抓取位置。
    unclipped_bounds: tuple | None = None  # 未裁剪的位置范围；不丢弃被临时压低的信念。


@dataclass(frozen=True)
class MotionResult:
    status: str
    camera_position: np.ndarray
    reason: str = ""
    obstacle_id: int | None = None
    start_conflict: bool = False
    robot_minimum: np.ndarray | None = None
    robot_maximum: np.ndarray | None = None
    joints: np.ndarray | None = None  # 当前实际关节读数，由执行层拥有副本。


@dataclass(frozen=True)
class ScanDecision:
    status: str
    camera_position: np.ndarray | None = None
    look_at: np.ndarray | None = None
    reason: str = ""
    joint_goal: np.ndarray | None = None
    view_key: str | None = None
    scan_angles: tuple[float, float] | None = None  # 底座前方的方位角、俯仰角（度）。


@dataclass(frozen=True)
class ViewCandidate:
    """执行层已检查路线的真实关节目标和相机姿态。"""

    key: str
    kind: str
    joints: np.ndarray
    camera_position: np.ndarray
    camera_rotation: np.ndarray


@dataclass(frozen=True)
class PlanningNeed:
    """扫描与推动共用的需求；几何证据和动作命令仍由原接口拥有。"""

    purpose: str  # search_target / localize_target / plan_grasp / clear_grasp_route
    target_id: int | None
    region: tuple | None
    missing_axes: tuple[int, ...]
    position_error_xyz: tuple[float, ...]
    required_error_m: float
    revision: str

    def to_dict(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class GraspPose:
    position: np.ndarray  # 名义夹持宽度时，两侧夹垫内面的中点；不是旧tcp。
    rotation: np.ndarray

    def __post_init__(self):
        point, rotation = np.array(self.position, dtype=float, copy=True), np.array(self.rotation, dtype=float, copy=True)
        if (point.shape != (3,) or rotation.shape != (3, 3) or not np.all(np.isfinite(point))
                or not np.all(np.isfinite(rotation)) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
                or np.linalg.det(rotation) < .999999 or rotation[2, 2] <= 0.):
            raise ValueError("抓取位姿需要有限位置、正规旋转及向下的爪尖方向")
        point.flags.writeable = rotation.flags.writeable = False
        object.__setattr__(self, "position", point)
        object.__setattr__(self, "rotation", rotation)

    def to_dict(self):
        return {"position": self.position.tolist(), "rotation": self.rotation.tolist()}


@dataclass(frozen=True)
class TargetBelief:
    identifier: int
    center: np.ndarray
    rotation: np.ndarray
    side: float
    position_error: float
    timestamp: float
    position_error_xyz: np.ndarray | None = None  # 世界XYZ误差；旧六字段输入仍按等向误差解释。

    def __post_init__(self):
        if not np.isfinite(self.position_error) or self.position_error < 0.:
            raise ValueError("目标位置误差必须有限且非负")
        if self.position_error_xyz is None:
            return
        errors = np.array(self.position_error_xyz, dtype=float, copy=True)
        if errors.shape != (3,) or not np.all(np.isfinite(errors)) or np.any(errors < 0.):
            raise ValueError("目标位置误差必须是三个有限非负数")
        errors.flags.writeable = False
        object.__setattr__(self, "position_error_xyz", errors)
        object.__setattr__(self, "position_error", float(errors.max()))

    @property
    def error_xyz(self):
        return np.full(3, self.position_error) if self.position_error_xyz is None else self.position_error_xyz

    @property
    def minimum(self):
        return self.center - abs(self.rotation) @ np.full(3, self.side / 2)

    @property
    def maximum(self):
        return self.center + abs(self.rotation) @ np.full(3, self.side / 2)

    def to_dict(self):
        return {"identifier": self.identifier, "center": self.center.tolist(), "rotation": self.rotation.tolist(),
                "side": self.side, "position_error": self.position_error, "timestamp": self.timestamp,
                "position_error_xyz": self.error_xyz.tolist()}


def route_obstacles(obstacles, target):
    """已识别目标有尺寸先验；只派生有限高度，不改写实测、栅格或其他障碍。"""
    result = []
    for item in obstacles:
        if target is not None and item.identifier == target.identifier:
            high = item.possible_maximum.copy()
            high[2] = max(high[2], target.maximum[2] + target.error_xyz[2])
            item = replace(item, possible_maximum=high, height_known=True)
        result.append(item)
    return tuple(result)


@dataclass(frozen=True)
class PushStartPose:
    """唯一初始姿态输出：固定爪指中段中心、推动方向、完整旋转；外侧−X平面受力。"""

    FACE_ANGLE_LIMIT = np.deg2rad(15.)
    START_ANGLE_RESERVE = np.deg2rad(2.)
    ROTATION_TOLERANCE = np.deg2rad(5.)

    position: np.ndarray
    direction: np.ndarray
    rotation: np.ndarray

    def __post_init__(self):
        p, d, r = (np.array(value, dtype=float, copy=True) for value in
                   (self.position, self.direction, self.rotation))
        if (p.shape != (3,) or d.shape != (3,) or r.shape != (3, 3)
                or not all(np.all(np.isfinite(value)) for value in (p, d, r))
                or np.linalg.norm(d) == 0 or abs(d[2]) > 1e-9
                or not np.allclose(r.T @ r, np.eye(3), atol=1e-8, rtol=0.)
                or abs(np.linalg.det(r) - 1.) > 1e-8):
            raise ValueError("初始推动姿态需要有限XYZ、水平非零方向和正交旋转矩阵")
        d /= np.linalg.norm(d)
        if r[2, 2] < -1e-8 or (-r[:, 0]) @ d < np.cos(self.FACE_ANGLE_LIMIT) - 1e-8:
            raise ValueError("爪尖不能朝上，固定爪指外侧平面法向与推向的夹角不能超过15度")
        for name, value in (("position", p), ("direction", d), ("rotation", r)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    def to_dict(self):
        return {name: getattr(self, name).tolist() for name in ("position", "direction", "rotation")}


class PlaneGrid:
    """以真实闭合凸多边形裁剪的二维格；边界格按实际面积计权。"""

    def __init__(self, vertices, normal, resolution=0.002):
        vertices = np.asarray(vertices, dtype=float)
        normal = np.asarray(normal, dtype=float)
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3
                or normal.shape != (3,) or not np.all(np.isfinite(vertices))
                or not np.all(np.isfinite(normal)) or np.linalg.norm(normal) == 0
                or not np.isfinite(resolution) or resolution <= 0):
            raise ValueError("平台栅格需要有限的凸多边形、法向和正分辨率")
        self.normal = normal / np.linalg.norm(normal)
        delta = vertices[1] - vertices[0]
        delta -= self.normal * (delta @ self.normal)
        if np.linalg.norm(delta) == 0:
            raise ValueError("平台首条边的长度必须为正数")
        u = delta / np.linalg.norm(delta)
        self.axes = np.array([u, np.cross(self.normal, u)])
        coordinates = (vertices - vertices[0]) @ self.axes.T
        if np.max(np.abs((vertices - vertices[0]) @ self.normal)) > 1e-7:
            raise ValueError("平台顶点必须位于同一平面")
        signed_area = 0.5 * np.sum(coordinates[:, 0] * np.roll(coordinates[:, 1], -1)
                                 - coordinates[:, 1] * np.roll(coordinates[:, 0], -1))
        if signed_area == 0:
            raise ValueError("平台多边形面积必须为正数")
        if signed_area < 0:
            coordinates = coordinates[::-1]
        low, high = coordinates.min(axis=0), coordinates.max(axis=0)
        self.origin = vertices[0] + low @ self.axes
        self.resolution = float(resolution)
        self._polygon = coordinates - low
        self._upper = high - low
        self._edge_vectors = np.roll(self._polygon, -1, axis=0) - self._polygon
        turns = (self._edge_vectors[:, 0] * np.roll(self._edge_vectors[:, 1], -1)
                 - self._edge_vectors[:, 1] * np.roll(self._edge_vectors[:, 0], -1))
        if np.any(turns < -1e-12):
            raise ValueError("平台栅格只接受凸多边形")
        counts = np.maximum(1, np.ceil(self._upper / self.resolution - 1e-10).astype(int))
        self.shape = (int(counts[1]), int(counts[0]))
        rows, columns = np.indices(self.shape)
        lower = np.column_stack([columns.ravel(), rows.ravel()]) * self.resolution
        rectangles = lower[:, None, :] + self.resolution * np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        distance = self._halfplanes(rectangles)
        full = np.all(distance >= -1e-14, axis=(1, 2))
        outside = np.any(np.max(distance, axis=1) < -1e-14, axis=1)
        polygons = {}
        boundary = np.flatnonzero(~full & ~outside)
        for index in boundary:
            polygon = self._clip(rectangles[index])
            if len(polygon) >= 3:
                area, center = self._area_center(polygon)
                if area > 1e-18:
                    polygons[int(index)] = (polygon, area, center)
        valid = full.copy()
        valid[list(polygons)] = True
        lattice_ids = np.flatnonzero(valid)
        self._lookup = np.full(np.prod(self.shape), -1, dtype=np.int64)
        self._lookup[lattice_ids] = np.arange(len(lattice_ids))
        self._lookup = self._lookup.reshape(self.shape)
        size = max(4, max((len(item[0]) for item in polygons.values()), default=4))
        corners = np.empty((len(lattice_ids), size, 2), dtype=float)
        corners[:, :4] = rectangles[lattice_ids]
        corners[:, 4:] = rectangles[lattice_ids, 3:4]
        centers = lower[lattice_ids] + self.resolution * 0.5
        self.areas = np.full(len(lattice_ids), self.resolution ** 2)
        for index, (polygon, area, center) in polygons.items():
            dense = self._lookup.flat[index]
            corners[dense, :len(polygon)] = polygon
            corners[dense, len(polygon):] = polygon[-1]
            centers[dense] = center
            self.areas[dense] = area
        self.corners = self.origin + corners @ self.axes
        self.centers = self.origin + centers @ self.axes
        self.states = np.full(len(lattice_ids), -1, dtype=np.int32)

    def _halfplanes(self, points):
        offset = points[..., None, :] - self._polygon
        return (self._edge_vectors[:, 0] * offset[..., 1]
                - self._edge_vectors[:, 1] * offset[..., 0])

    def _clip(self, polygon):
        """仅边界格逐条裁剪；内部完整格使用向量化路径。"""
        for anchor, edge in zip(self._polygon, self._edge_vectors):
            output = []
            if not len(polygon):
                break
            previous = polygon[-1]
            previous_distance = edge[0] * (previous[1] - anchor[1]) - edge[1] * (previous[0] - anchor[0])
            for current in polygon:
                distance = edge[0] * (current[1] - anchor[1]) - edge[1] * (current[0] - anchor[0])
                if (distance >= 0) != (previous_distance >= 0):
                    fraction = previous_distance / (previous_distance - distance)
                    output.append(previous + fraction * (current - previous))
                if distance >= 0:
                    output.append(current)
                previous, previous_distance = current, distance
            polygon = np.asarray(output, dtype=float).reshape(-1, 2)
        return polygon

    @staticmethod
    def _area_center(polygon):
        following = np.roll(polygon, -1, axis=0)
        cross = polygon[:, 0] * following[:, 1] - polygon[:, 1] * following[:, 0]
        area = 0.5 * cross.sum()
        center = ((polygon + following) * cross[:, None]).sum(axis=0) / (6 * area) if area > 0 else polygon.mean(axis=0)
        return float(area), center

    def locate(self, points):
        """返回平台内点的紧凑格编号；平面外或多边形外返回 -1。"""
        points = np.asarray(points, dtype=float)
        if points.shape[-1:] != (3,):
            raise ValueError("栅格定位需要 XYZ 点")
        flat = points.reshape(-1, 3)
        coordinates = (flat - self.origin) @ self.axes.T
        inside = (np.all(np.isfinite(flat), axis=1)
                  & (np.abs((flat - self.origin) @ self.normal) <= 1e-7)
                  & np.all(self._halfplanes(coordinates) >= -1e-14, axis=1))
        result = np.full(len(flat), -1, dtype=np.int64)
        selected = np.flatnonzero(inside)
        if len(selected):
            bounded = np.minimum(np.maximum(coordinates[selected], 0.), np.nextafter(self._upper, -np.inf))
            cell = np.floor(bounded / self.resolution).astype(int)
            cell = np.minimum(cell, np.array(self.shape[::-1]) - 1)
            result[selected] = self._lookup[cell[:, 1], cell[:, 0]]
        return result.reshape(points.shape[:-1])

    @property
    def coverage(self):
        return float(self.areas[self.states >= 0].sum() / self.areas.sum())


class PlatformScan:
    PUSH_WEIGHTS = (1., 1.)  # 预计暴露正收益、扫过未知负收益。
    MAX_PUSH_UNKNOWN_AREA = 1500e-6  # 平方米；超过此值直接拒绝。

    def __init__(self, config: ScanConfig = ScanConfig(), *, push_weights=None, push_unknown_limit=None):
        weights = np.asarray(self.PUSH_WEIGHTS if push_weights is None else push_weights, dtype=float)
        limit = float(self.MAX_PUSH_UNKNOWN_AREA if push_unknown_limit is None else push_unknown_limit)
        if (weights.shape != (2,) or not np.all(np.isfinite(weights)) or np.any(weights < 0.)
                or not np.any(weights > 0.) or not np.isfinite(limit) or limit < 0.):
            raise ValueError("推动正负权重需为有限非负数且不能同时为零；未知面积上限需为有限非负数")
        self.push_weights, self.push_unknown_limit = tuple(weights.tolist()), limit
        self.config = config
        self.plane: Plane | None = None
        self.edges: list[EdgeBelief] = []
        self.vertices: list[np.ndarray] = []
        self.frames = 0
        self.stalled = 0
        self.complete = False
        self.completion_reason = ""
        self.boundary_complete = False
        self.boundary_bootstrap = False
        self.phase = "prescan"
        self.grid: PlaneGrid | None = None
        self._target_cells = None
        self._target_grid_geometry = None
        self.boundary_frames = 0
        self.surface_frames = 0
        self.prescan_frames = 0
        self.prescan_index = 0
        self._prescan_reached = set()
        self._prescan_blocked = {}
        self._prescan_reviewed = set()
        # 首帧先下视辨认台面；保留前方180度的俯视和平视扫描。
        down = (0., -30., -60., -90., 30., 60., 90.)
        self.prescan_angles = tuple((pan, pitch) for pitch, pans in
                                   ((-45., down), (0., tuple(range(90, -91, -30))))
                                   for pan in pans) + ((0., -45.),)
        self.surface_started_at: float | None = None
        self.surface_finished_at: float | None = None
        self.coverage_90_at: float | None = None
        self.last_grid_gain_at: float | None = None
        self._surface_time: float | None = None
        self._surface_exit_token = ""
        self.active_view: ViewCandidate | None = None
        self._view_start_area = 0.
        self._used_view_keys = set()
        self._failed_view_contexts = {}
        self._view_start_joints = None
        self._folded_selected = False
        self._observation = None
        self._frame_obstacle_ids = np.empty(0, dtype=np.int32)
        self.last_position = None
        self.events: list[str] = []
        self.obstacles: list[ObstacleBelief] = []
        self._obstacle_aliases = {}
        self._next_obstacle_id = 1
        self._boundary_obstacle_revision = 0
        self._view_start_evidence = (0, 0., 0)
        self._view_start_time = 0.
        self._post_push_affected = None
        self._post_push_shapes = {}
        self._motion_world = None
        self._motion_selected = None
        self._motion_affected = set()
        self._motion_invalidated = 0
        self._motion_last_grid_time = -np.inf
        self._motion_last_boxes = {}
        self._push_forecast = None
        self.push_evaluations = []
        self.push_search_report = {}
        self._push_gain_context = None
        self._push_search_resume = None
        self.target: TargetBelief | None = None
        self.target_views = []
        self.target_candidates = set()
        self.grasp_evaluations = []
        self._grasp_clearance_routes = []

    @property
    def current_need(self):
        """唯一需求交接；目标身份、定位精度与抓取阻挡不能混为同一种失败。"""
        target = self.target
        errors = () if target is None else tuple(float(value) for value in target.error_xyz)
        missing = tuple(index for index, value in enumerate(errors) if value > .001)
        purpose = ('search_target' if target is None else 'localize_target' if missing else
                   'clear_grasp_route' if self._grasp_clearance_routes else 'plan_grasp')
        if purpose in ('localize_target', 'plan_grasp'):
            bounds = target.minimum - target.error_xyz, target.maximum + target.error_xyz
        elif purpose == 'clear_grasp_route':
            boxes = [route['boxes'] for route in self._grasp_clearance_routes]
            bounds = np.concatenate([box[0] for box in boxes]).min(axis=0), np.concatenate([box[1] for box in boxes]).max(axis=0)
        elif len(self.vertices):
            bounds = np.min(self.vertices, axis=0), np.max(self.vertices, axis=0)
        else:
            bounds = None
        region = None if bounds is None else tuple(tuple(float(value) for value in bound) for bound in bounds)
        geometry = [(item.identifier, np.round(item.possible_minimum, 4), np.round(item.possible_maximum, 4),
                     item.height_known, item.uncertain) for item in self.obstacles]
        signature = (purpose, None if target is None else target.identifier, missing,
                     np.round(errors, 4), None if region is None else np.round(region, 4), geometry)
        revision = hashlib.blake2b(pickle.dumps(signature, protocol=5), digest_size=12).hexdigest()
        return PlanningNeed(purpose, None if target is None else target.identifier,
                            region, missing, errors, .001, revision)

    def need_progress(self, need):
        """实测位置误差验收；预测可见性不能充当定位证据。"""
        if need.purpose != 'localize_target' or self.target is None or self.target.identifier != need.target_id:
            return dict(met=False, position_error_xyz=None, improvement_m=0.)
        errors = self.target.error_xyz
        return dict(met=bool(np.all(errors <= need.required_error_m)), position_error_xyz=errors.tolist(),
                    improvement_m=float(np.maximum(np.asarray(need.position_error_xyz) - need.required_error_m, 0.).sum()
                                        - np.maximum(errors - need.required_error_m, 0.).sum()))

    def assess_target_search_stop(self):
        """只读形状排除：未知格保守扩张后，以可内含圆半径上界判定。

        18mm立方体任意朝向的投影都包含半径9mm的圆。只有每个
        保守未知连通片连这一必要条件都不满足时，才返回 excluded。
        这是一项基于已有观察证据的搜索停止收据，不是碰撞许可。
        """
        from scipy.ndimage import binary_dilation, distance_transform_edt
        from observation import TARGET_RGB

        answer = dict(status='inconclusive', reason='', target_side_m=.018,
                      evidence='accumulated_observed_target_exclusion',
                      requires_current_safe_pose=True)
        def blocked(reason):
            answer['reason'] = reason
            return answer
        if self.target is not None or getattr(self, 'target_held', False) or self.target_candidates:
            return blocked('target_belief_or_candidate_present')
        if self._motion_world is not None:
            return blocked('physical_motion_prediction_active')
        if self.phase not in ('surface', 'next'):
            return blocked('closed_surface_scan_not_established')
        if self.grid is None or self.plane is None or len(self.vertices) < 3 or self._target_cells is None:
            return blocked('closed_map_or_target_evidence_unavailable')
        red = np.asarray(TARGET_RGB, dtype=float)
        red = (red - red.min()) / (red.max() - red.min())
        for item in self.obstacles:
            if item.uncertain:
                return blocked('unresolved_obstacle_belief')
            color = np.asarray(item.color, dtype=float)
            if color.shape != (3,) or not np.all(np.isfinite(color)):
                return blocked('invalid_entity_color_evidence')
            if np.linalg.norm(color - red) < self.config.color_tolerance:
                return blocked('target_color_fragment_present')
        grid = self.grid
        cells = np.asarray(self._target_cells)
        lookup, axes = np.asarray(grid._lookup), np.asarray(grid.axes)
        corners, areas = np.asarray(grid.corners), np.asarray(grid.areas)
        origin = np.asarray(grid.origin)
        resolution = float(grid.resolution)
        if (cells.ndim != 1 or not len(cells) or not np.issubdtype(cells.dtype, np.integer)
                or np.any((cells < -1) | (cells > 1))):
            return blocked('invalid_target_grid_states')
        if np.any(cells == 1):
            return blocked('positive_target_cell_present')
        if (lookup.ndim != 2 or not np.issubdtype(lookup.dtype, np.integer)
                or tuple(lookup.shape) != tuple(grid.shape) or np.any(lookup < -1)
                or not np.array_equal(np.sort(lookup[lookup >= 0]), np.arange(len(cells)))
                or axes.shape != (2, 3) or origin.shape != (3,)
                or corners.ndim != 3 or corners.shape[0] != len(cells) or corners.shape[-1] != 3
                or corners.shape[1] < 3 or areas.shape != cells.shape
                or not np.isfinite(resolution) or resolution <= 0
                or not all(np.all(np.isfinite(a)) for a in (axes, origin, corners, areas))
                or np.any(areas <= 0) or np.any(areas > resolution ** 2 + 1e-12)
                or not np.allclose(axes @ axes.T, np.eye(2), atol=1e-9, rtol=0)):
            return blocked('invalid_or_nonrectangular_grid_geometry')
        rows, columns = np.nonzero(lookup >= 0)
        ids = lookup[rows, columns]
        projected = (corners[ids] - origin) @ axes.T
        low = np.column_stack((columns, rows)) * resolution
        if (np.any(projected < low[:, None] - 1e-9)
                or np.any(projected > low[:, None] + resolution + 1e-9)):
            return blocked('cell_geometry_outside_conservative_lattice')
        mask = np.zeros(lookup.shape, dtype=bool)
        mask[rows, columns] = cells[ids] < 0
        margin = float(self.config.plane_tolerance)
        if not np.isfinite(margin) or margin <= 0:
            return blocked('invalid_observation_margin')
        halo = int(np.ceil(margin / resolution))
        expanded = np.pad(mask, halo + 1)
        if mask.any():
            expanded = binary_dilation(expanded, structure=np.ones((3, 3), bool), iterations=halo)
        # Every 18mm cube projection contains a radius-9mm disk, for every yaw.
        # EDT is measured between pixel centers. Adding half a pixel diagonal
        # bounds any continuous point inside its whole (possibly clipped) cell.
        # The mask and its 2mm halo overapproximate the physical unknown region.
        upper = ((float(distance_transform_edt(expanded).max()) + np.sqrt(2) / 2) * resolution
                 if mask.any() else 0.)
        excluded = bool(upper < answer['target_side_m'] / 2 - 1e-12)
        answer.update(status='excluded' if excluded else 'possible',
            reason='unknown_regions_cannot_fit_target' if excluded else 'unknown_region_may_fit_target',
            raw_unknown_cells=int(mask.sum()), conservative_unknown_cells=int(expanded.sum()),
            unknown_margin_m=margin, dilation_cells=halo,
            inscribed_radius_upper_bound_m=float(upper), required_inscribed_radius_m=answer['target_side_m'] / 2,
            shape_test='continuous_inradius_upper_bound_after_conservative_dilation',
            search_map_sha256=hashlib.sha256(cells.tobytes()).hexdigest(),
            cell_resolution_m=resolution)
        return answer

    def check_target_search_stop(self, timestamp, *, force=False):
        """每模拟秒检查一次形状；只申请原扫描退出，不提交任务成功。"""
        stamp = float(timestamp)
        if not np.isfinite(stamp):
            return None
        previous = getattr(self, '_search_stop_checked_at', -np.inf)
        if not force and stamp < previous + 1. - 1e-8:
            return None
        self._search_stop_checked_at = stamp
        proof = self.assess_target_search_stop()
        proof['simulation_time'] = stamp
        if not hasattr(self, 'search_stop_assessments'):
            self.search_stop_assessments = []
        self.search_stop_assessments.append(proof)
        if self.phase == 'surface':
            if proof['status'] == 'excluded':
                self._surface_exit_token = 'target_search_exhausted'
            elif self._surface_exit_token == 'target_search_exhausted':
                self._surface_exit_token = ''
        return proof

    def _localization_gain(self, views, observation, need):
        """前向可见的目标面能补哪些缺证轴；只作排序，不确认未知格或几何。"""
        target = self.target
        if target is None or target.identifier != need.target_id or not need.missing_axes:
            return 0.
        half = target.side / 2
        faces, normals = [], []
        for axis in range(3):
            others = [index for index in range(3) if index != axis]
            for sign in (-1., 1.):
                local = np.zeros((4, 3))
                local[:, axis] = sign * half
                local[:, others] = np.array([[-half, -half], [-half, half], [half, -half], [half, half]])
                faces.append(target.center + local @ target.rotation.T)
                normals.append(sign * target.rotation[:, axis])
        points, normals = np.asarray(faces), np.asarray(normals)
        visible = np.zeros(points.shape[:2], bool)
        for view in views:
            facing = np.einsum('ij,ij->i', view.camera_position - points.mean(axis=1), normals) > 1e-9
            visible |= self._visible_points(view, observation, points, ignore_id=target.identifier) & facing[:, None]
        if not visible.any():
            return 0.
        item = next((item for item in self.obstacles if item.identifier == target.identifier), None)
        measured_low = target.center.copy() if item is None else item.minimum
        measured_high = target.center.copy() if item is None else item.maximum
        observed = points[visible]
        span = np.minimum(target.side, np.maximum(measured_high, observed.max(axis=0))
                          - np.minimum(measured_low, observed.min(axis=0)))
        predicted_errors = .0003 + np.maximum(0., target.side - span) / 2
        if visible[5].all():
            predicted_errors[2] = .0003  # 看全顶面后可用已知边长与台面定位Z。
        decrease = np.maximum(0., np.asarray(need.position_error_xyz)
                              - np.maximum(need.required_error_m, predicted_errors))
        return float(decrease[list(need.missing_axes)].sum())

    def view_score(self, candidate, observation, need=None):
        """所有扫描入口消费同一需求；定位收益独立于单调目标搜索图。"""
        need = self.current_need if need is None else need
        if need.purpose == 'localize_target':
            return self._localization_gain((candidate,), observation, need)
        return self._predicted_area(candidate, observation)

    def remember_target_view(self, observation, joints):
        """只保留实际看见目标的代表性关节与相机姿态，不保存点云或路线许可。"""
        if (self.target is None or self.target.identifier not in self._frame_obstacle_ids
                or joints is None or observation.camera_rotation is None):
            return
        key = f"target_seen_{self.target.identifier}_"
        self.target_views = [view for view in self.target_views if view.key.startswith(key)]
        q = np.asarray(joints, dtype=float)
        if self.target_views and np.max(abs(self.target_views[-1].joints - q)) < .025:
            return
        self.target_views.append(ViewCandidate(key + f"{observation.timestamp:.3f}", "target_history",
                                q.copy(), observation.camera_position.copy(), observation.camera_rotation.copy()))
        self.target_views = self.target_views[-8:]

    def predict_localization_push_gain(self, selected, direction, distance, views, observation, need):
        before = self._localization_gain(views, observation, need)
        forecast = copy(self)
        shift = distance * np.asarray(direction)
        forecast.obstacles = [replace(item, **{name: getattr(item, name) + shift for name in
                              ('minimum', 'maximum', 'possible_minimum', 'possible_maximum')},
                              unclipped_bounds=None) if item.identifier == selected.identifier else replace(item)
                              for item in self.obstacles]
        forecast._truncate_obstacles()
        return max(0., forecast._localization_gain(views, observation, need) - before)

    @staticmethod
    def _push_key(pose, end, selected):
        geometry = np.empty(0) if selected.motion_pose is None else np.concatenate(
            [value.ravel() for value in selected.motion_pose])
        return tuple(np.r_[pose.position, pose.rotation.ravel(), pose.direction, end,
                           selected.identifier, selected.possible_minimum, selected.possible_maximum, geometry])

    def begin_push(self, robot, pose, end, selected, *, timestamp):
        """开始正式动作的唯一信念交接；命令三字段不变，预测器由规划层拥有。"""
        from belief_motion import BeliefMotion
        if self.grid is None or not self.boundary_complete:
            raise ValueError("动作预测需要已经闭合的平台栅格")
        if not selected.height_known:
            raise ValueError("高度未知的障碍不能作为有限物理盒子进行推动预测")
        self._motion_world = BeliefMotion(self.vertices, tuple(self.obstacles), robot.joints, timestamp,
                                          target=self.target,
                                          position_error=self.config.plane_tolerance,
                                          arm_motion=getattr(robot, "arm_motion", "dynamic"))
        self._motion_world.last_velocity = robot.joint_velocity
        self._motion_world.last_control = robot.joint_control
        self._motion_selected, self._motion_affected = selected.identifier, {selected.identifier}
        self._motion_invalidated, self._motion_last_grid_time = 0, -np.inf
        self._motion_last_boxes = {}
        self._post_push_affected = set(self._motion_affected)
        self._post_push_shapes = {selected.identifier: (selected.maximum - selected.minimum,
                                  float(selected.possible_maximum[2]), selected.height_known)}
        for item in self.obstacles:
            if item.identifier == selected.identifier:
                item.uncertain = True
        self._grasp_clearance_routes = []
        self.events.append("push_prediction_started")
        self.advance_motion(robot, timestamp=timestamp)

    def _invalidate_motion_grid(self, low, high, affected):
        margin = np.array([self.config.obstacle_margin, self.config.obstacle_margin, 0.])
        low, high = low - margin, high + margin
        corners = self.grid.corners
        changed = (np.all(corners.max(axis=1)[:, :2] >= low[:2], axis=1)
                   & np.all(corners.min(axis=1)[:, :2] <= high[:2], axis=1))
        changed |= np.isin(self.grid.states, tuple(affected))
        count = int(np.count_nonzero(changed & (self.grid.states >= 0)))
        self.grid.states[changed] = -1
        return count

    def advance_motion(self, robot, *, timestamp):
        """实际关节、速度和控制命令都是自身信号；环境真值不进入预测。"""
        if self._motion_world is None:
            return
        self._restore_obstacle_bounds()
        states = self._motion_world.advance(robot.joints, timestamp, velocity=robot.joint_velocity,
                                             control=robot.joint_control)
        for item in self.obstacles:
            state = states.get(item.identifier)
            if state is None:
                continue
            initial_low, initial_high = self._motion_world.initial[item.identifier]
            displacement = max(float(np.max(abs(state.minimum - initial_low))),
                               float(np.max(abs(state.maximum - initial_high))))
            if item.identifier != self._motion_selected and displacement <= self.config.plane_tolerance:
                continue
            if item.identifier not in self._motion_affected:
                self._motion_affected.add(item.identifier)
                self._post_push_shapes[item.identifier] = (item.maximum - item.minimum,
                                                           float(item.possible_maximum[2]), item.height_known)
                item.uncertain = True
            low, high = belief_bounds(state)
            item.possible_minimum = low.copy()
            item.possible_maximum = high.copy()
            item.motion_pose = (state.center.copy(), state.rotation.copy(), state.half_size.copy())
            if not state.measurement_valid:
                item.uncertain = True
        self._truncate_obstacles()
        self._post_push_affected = set(self._motion_affected)
        if timestamp >= self._motion_last_grid_time + self.config.capture_interval - 1e-8:
            lows, highs = [], []
            for identifier in self._motion_affected:
                state = states[identifier]
                old_a, old_b = self._motion_last_boxes.get(identifier, (state.possible_minimum, state.possible_maximum))
                lows.append(np.minimum(old_a, state.possible_minimum))
                highs.append(np.maximum(old_b, state.possible_maximum))
                self._motion_last_boxes[identifier] = (state.possible_minimum.copy(), state.possible_maximum.copy())
            low, high = np.min(lows, axis=0), np.max(highs, axis=0)
            self._motion_invalidated += self._invalidate_motion_grid(low, high, self._motion_affected)
            self._motion_last_grid_time = float(timestamp)
        if self.target is not None and self.target.identifier in self._motion_affected:
            self.target = None

    def end_motion(self):
        """完成折叠返回后停止动作预测；当前可能范围交给已有观察融合继续维护。"""
        if self._motion_world is not None:
            for identifier, state in self._motion_world.state().items():
                if identifier in self._motion_affected:
                    item = next(entry for entry in self.obstacles if entry.identifier == identifier)
                    self._post_push_shapes[identifier] = (state.maximum - state.minimum,
                                                           float(state.maximum[2]), item.height_known)
        self._motion_world = None
        self._push_forecast = None

    def finish_push(self, robot, pose, end, selected, *, timestamp):
        """推动完成交接：只使动作影响范围失效，不把预测位置当作实测占用。"""
        if self.grid is None or not self.boundary_complete:
            raise ValueError("推动后更新需要已经闭合的平台栅格")
        now = float(timestamp)
        end = np.asarray(end, dtype=float)
        if not np.isfinite(now) or end.shape != (3,) or not np.all(np.isfinite(end)):
            raise ValueError("推动完成需要有限终点和实际时间")
        gap = robot.push_contact_gap(pose, selected)
        travel = float((end - pose.position) @ pose.direction)
        if gap < -1e-6 or travel < gap or np.linalg.norm(end - pose.position - travel * pose.direction) > 1e-7:
            raise ValueError("推动终点必须沿原推向并越过预接触间隙")
        shift = max(0., travel - gap) * pose.direction
        margin = np.array([self.config.obstacle_margin, self.config.obstacle_margin, 0.])
        tolerance = np.array([self.config.plane_tolerance, self.config.plane_tolerance, 0.])
        low = np.minimum(selected.possible_minimum, selected.possible_minimum + shift) - tolerance
        high = np.maximum(selected.possible_maximum, selected.possible_maximum + shift) + tolerance
        if self._motion_world is not None:
            self.advance_motion(robot, timestamp=timestamp)
            states = self._motion_world.state()
            current = states[selected.identifier]
            low, high = current.swept_minimum.copy(), current.swept_maximum.copy()
            self._motion_invalidated += self._invalidate_motion_grid(low, high, self._motion_affected)
            return {"affected_ids": sorted(self._motion_affected),
                    "predicted_shift": (current.center - (selected.possible_minimum + selected.possible_maximum) / 2.).tolist(),
                    "possible_minimum": current.possible_minimum.tolist(),
                    "possible_maximum": current.possible_maximum.tolist(),
                    "swept_minimum": low.tolist(), "swept_maximum": high.tolist(),
                    "predicted_rotation": current.rotation.tolist(), "invalidated_cells": self._motion_invalidated,
                    "prediction_source": "belief_physics_and_robot_proprioception"}
        affected_low, affected_high = low - margin, high + margin
        affected = {item.identifier for item in self.obstacles
                    if np.all(item.possible_maximum >= affected_low) and np.all(item.possible_minimum <= affected_high)}
        if selected.identifier not in affected:
            raise ValueError("推动障碍必须属于当前信念")
        # 平移改变位置，不抹掉已确认的大小和顶面。仅用于可能范围，不能冒充新点云。
        self._post_push_shapes = {item.identifier: (item.maximum - item.minimum,
                                  float(item.possible_maximum[2]), item.height_known)
                                  for item in self.obstacles if item.identifier in affected}
        self._restore_obstacle_bounds()
        for item in self.obstacles:
            if item.identifier not in affected:
                continue
            item.uncertain = True
            if item.identifier == selected.identifier:
                # 无实际轨迹的静态交接只给出终点预测；实测范围仍属于旧时间。
                item.possible_minimum = selected.possible_minimum.copy() + shift - tolerance
                item.possible_maximum = selected.possible_maximum.copy() + shift + tolerance
        self._truncate_obstacles()
        # 整格与影响范围相交就撤销旧证据；未受影响的格和障碍不动。
        invalidated = self._invalidate_motion_grid(low, high, affected)
        self._post_push_affected = affected
        self._grasp_clearance_routes = []
        if self.target is not None and self.target.identifier in affected:
            self.target = None
        self._observation = None
        self._frame_obstacle_ids = np.empty(0, dtype=np.int32)
        self.events.append("push_belief_invalidated")
        moved = next(item for item in self.obstacles if item.identifier == selected.identifier)
        return {"affected_ids": sorted(affected), "predicted_shift": shift.tolist(),
                "possible_minimum": moved.possible_minimum.tolist(), "possible_maximum": moved.possible_maximum.tolist(),
                "swept_minimum": low.tolist(), "swept_maximum": high.tolist(),
                "invalidated_cells": invalidated}

    def resume_surface(self, *, timestamp):
        """场景已改变后复用原栅格扫描；平台边缘、实体编号和其余证据保留。"""
        if self.grid is None or not self.boundary_complete:
            raise ValueError("重扫需要已有闭合平台")
        now = float(timestamp)
        if not np.isfinite(now):
            raise ValueError("重扫时间必须有限")
        self.phase, self.complete, self.completion_reason = "surface", False, ""
        self.surface_started_at, self.surface_finished_at = now, None
        self._surface_time, self.last_grid_gain_at = now, now
        self.coverage_90_at = now if self.coverage >= .9 else None
        self._surface_exit_token = ""
        self.active_view = None
        self.stalled = 0
        self._folded_selected = False
        self._used_view_keys.clear()
        self._failed_view_contexts.clear()
        self._view_start_joints = None
        self.events.append("post_push_surface_scan_started")

    def check_post_push_route(self, robot, q, *, motion=None, contact_obstacle=None):
        """使用更新后的可能范围检查整臂；回撤沿用选中障碍的夹爪接触许可。"""
        return robot._start_pose_clearance(q, self.vertices, route_obstacles(self.obstacles, self.target), motion=motion,
                                           pushing=contact_obstacle)

    def push_unknown_area(self, selected, direction, distance):
        """四个直推方向新增扫过的未知面积；不计障碍原底面，不改栅格证据。"""
        direction, distance = np.asarray(direction, dtype=float), float(distance)
        if (direction.shape != (3,) or not np.all(np.isfinite(direction))
                or not np.isfinite(distance) or distance < 0.):
            raise ValueError("未知面积评估需要有限的平面直推方向和非负距离")
        axis = int(np.argmax(abs(direction)))
        if axis == 2 or not np.isclose(abs(direction[axis]), 1., atol=1e-9, rtol=0.) or np.count_nonzero(direction) != 1:
            raise ValueError("未知面积评估只接受沿X或Y轴的单位直推方向")
        if distance == 0.:
            return 0.
        if self.grid is None:
            return np.inf
        low, high = selected.possible_minimum[:2].copy(), selected.possible_maximum[:2].copy()
        if direction[axis] > 0.:
            low[axis], high[axis] = high[axis], high[axis] + distance
        else:
            low[axis], high[axis] = low[axis] - distance, low[axis]
        polygons = self.grid.corners[:, :, :2]
        intersects = (np.all(polygons.max(axis=1) > low, axis=1)
                      & np.all(polygons.min(axis=1) < high, axis=1)
                      & (self.grid.states < 0))
        area = 0.
        for polygon in polygons[intersects]:
            # 格子可能斜放、部分越过原底面；按真实相交部分计面积。
            for coordinate, bound, sign in ((0, low[0], 1.), (0, high[0], -1.),
                                             (1, low[1], 1.), (1, high[1], -1.)):
                if not len(polygon):
                    break
                output = []
                previous = polygon[-1]
                previous_distance = sign * (previous[coordinate] - bound)
                for current in polygon:
                    current_distance = sign * (current[coordinate] - bound)
                    if (current_distance >= 0.) != (previous_distance >= 0.):
                        output.append(previous + (current - previous) * previous_distance
                                      / (previous_distance - current_distance))
                    if current_distance >= 0.:
                        output.append(current)
                    previous, previous_distance = current, current_distance
                polygon = np.asarray(output).reshape(-1, 2)
            if len(polygon) >= 3:
                area += abs(self.grid._area_center(polygon)[0])
        return float(area / abs(self.grid.normal[2]))

    def push_score(self, gain, unknown_area):
        """正负面积统一换算为2mm等效格；超硬上限或无效输入不可参与收益比较。"""
        gain, unknown_area = float(gain), float(unknown_area)
        if (not np.isfinite(gain) or gain < 0. or not np.isfinite(unknown_area)
                or unknown_area < 0. or unknown_area > self.push_unknown_limit):
            return -np.inf
        return (self.push_weights[0] * gain - self.push_weights[1] * unknown_area) / 4e-6

    def push_gain_rank(self, gain, distance, unknown_area):
        """综合收益最大，同分推动最短；未知面积仅用于同分同长度的择优。"""
        return (-self.push_score(gain, unknown_area), float(distance), float(unknown_area))

    @staticmethod
    def push_plan_rank(entry):
        if entry.get('objective') == 'grasp_route':
            if entry.get('grasp_preview_clear') or entry.get('grasp_workspace_clear'):
                return (0 if entry.get('grasp_preview_clear') else 1, entry['distance_m'],
                        entry['swept_unknown_area_m2'], entry['required_clear_after_m'])
            return (2, -entry['grasp_clearance_gain_m'],
                    entry.get('grasp_workspace_after_m', entry['required_clear_after_m']),
                    entry['swept_unknown_area_m2'], entry['distance_m'])
        if entry.get('objective') == 'localize_target':
            return (-entry['localization_gain_m'], -entry['net_score_cells'], entry['distance_m'])
        return (-entry['net_score_cells'], entry['distance_m'], entry['swept_unknown_area_m2'])

    @staticmethod
    def _grasp_required_shift(boxes, selected, direction):
        """三维扫过体积对应的首个无相交平移量；不把目标的XY投影当成无限高禁区。"""
        low, high = boxes
        axis = int(np.argmax(abs(direction)))
        cross = [i for i in range(3) if i != axis]
        a, b = selected.possible_minimum.copy(), selected.possible_maximum.copy()
        if not selected.height_known:
            b[2] = np.inf
        mask = np.all(high[:, cross] > a[cross], axis=1) & np.all(low[:, cross] < b[cross], axis=1)
        if direction[axis] > 0.:
            starts, stops = low[mask, axis] - b[axis], high[mask, axis] - a[axis]
        else:
            starts, stops = a[axis] - high[mask, axis], b[axis] - low[mask, axis]
        needed = 0.
        for index in np.argsort(starts):
            if starts[index] > needed + 1e-9:
                break
            if stops[index] > needed:
                needed = float(stops[index])
        return max(0., needed)

    def _grasp_push_workspace(self):
        """每轮固定一个完整抓取工作空间；基准为各挡路实体最短退出量之和。"""
        context = self._push_gain_context
        if context is not None and 'grasp_workspace' in context:
            return context['grasp_workspace']
        directions = np.array(((1., 0., 0.), (-1., 0., 0.), (0., 1., 0.), (0., -1., 0.)))
        choices = []
        for route in self._grasp_clearance_routes:
            remaining = {item.identifier: min(self._grasp_required_shift(route['boxes'], item, vector)
                                              for vector in directions)
                         for item in self.obstacles if item.identifier in route['blocked']
                         and (self.target is None or item.identifier != self.target.identifier)}
            total = float(sum(remaining.values()))
            choices.append(((total, sum(value > 1e-9 for value in remaining.values()), route['index']),
                            route, remaining, total))
        workspace = min(choices, key=lambda item: item[0])[1:] if choices else None
        if context is not None:
            context['grasp_workspace'] = workspace
        return workspace

    @staticmethod
    def _pushed_belief(selected, direction, distance, final=None):
        """推动后的信念盒。无预演时按名义平移；有预演时按其终位姿刚体移动当前盒，
        计入侧向漂移和转角带来的包络增大（不计缩小，不叠加预演误差余量）。"""
        if final is None:
            shift, growth = distance * np.asarray(direction, dtype=float), np.zeros(3)
        else:
            if selected.motion_pose is not None:
                center, rotation = selected.motion_pose[0], selected.motion_pose[1]
            else:
                center, rotation = sum(belief_bounds(selected)) / 2., np.eye(3)
            half = np.asarray(final.half_size, dtype=float)
            shift = np.asarray(final.center, dtype=float) - center
            growth = np.maximum(abs(np.asarray(final.rotation)) @ half - abs(np.asarray(rotation)) @ half, 0.)
            shift[2] = growth[2] = 0.  # 平台上的水平推动；竖直方向只保留原信念。
        return replace(selected, **{name: getattr(selected, name) + shift + sign * growth
                                    for name, sign in (('minimum', -1.), ('maximum', 1.),
                                                       ('possible_minimum', -1.), ('possible_maximum', 1.))},
                       unclipped_bounds=None if selected.unclipped_bounds is None else
                       (selected.unclipped_bounds[0] + shift - growth, selected.unclipped_bounds[1] + shift + growth))

    def _push_grasp_gain(self, robot, selected, direction, distance, final=None):
        """共同工作空间的净改善；沿候选推向的退出量另供长度搜索，不作收益。"""
        workspace = self._grasp_push_workspace()
        if workspace is None:
            return None
        route, remaining, total = workspace
        before = remaining.get(selected.identifier, 0.)
        if before <= 1e-9:
            return None
        moved = self._pushed_belief(selected, direction, distance, final)
        directions = np.array(((1., 0., 0.), (-1., 0., 0.), (0., 1., 0.), (0., -1., 0.)))
        after = min(self._grasp_required_shift(route['boxes'], moved, vector) for vector in directions)
        gain = before - after
        if gain <= 1e-6:
            return None
        return dict(required_clear_before_m=self._grasp_required_shift(route['boxes'], selected, direction),
                    required_clear_after_m=self._grasp_required_shift(route['boxes'], moved, direction),
                    grasp_clearance_gain_m=gain, grasp_route_pose=route['index'],
                    grasp_workspace_before_m=total, grasp_workspace_after_m=max(0., total - gain))

    def _forecast_grasp(self, robot, selected, direction, distance, final=None):
        forecast = copy(self)
        moved = self._pushed_belief(selected, direction, distance, final)
        forecast.obstacles = [moved if item.identifier == selected.identifier else item for item in self.obstacles]
        absent = object()
        previous = {name: getattr(robot, name, absent) for name in
                    ('_grasp_attachment', '_prepared_grasp', '_grasp_goal_seeds')}
        try:
            command = forecast.plan_grasp(robot, diagnose=False)
            return dict(grasp_preview_clear=command is not None, forecast_grasp_evaluations=forecast.grasp_evaluations)
        finally:
            for name, value in previous.items():
                if value is absent:
                    if hasattr(robot, name):
                        delattr(robot, name)
                else:
                    setattr(robot, name, value)

    def predict_push_gain(self, selected, direction, distance, views, observation):
        """历史实际到达视角的整格可见并集；仅计新显露的未知格，不写证据。"""
        context = self._push_gain_context
        mode = getattr(self, '_push_gain_precision', 'fine')
        cached = None if context is None else context.get(mode)
        if cached is None:
            unknown = np.flatnonzero(self._search_cells() < 0)
            areas = self.grid.areas[unknown]
            if mode == 'coarse' and len(unknown):
                coordinates = (self.grid.centers[unknown] - self.grid.origin) @ self.grid.axes.T
                tiles = np.floor(coordinates / .008).astype(np.int64)
                _, first, inverse = np.unique(tiles, axis=0, return_index=True, return_inverse=True)
                areas = np.bincount(inverse, weights=areas)
                unknown = unknown[first]
            samples = np.concatenate((self.grid.corners[unknown], self.grid.centers[unknown, None]), axis=1)
            before = np.zeros(len(unknown), bool)
            for view in views:
                check_planning_deadline(getattr(self, '_planning_deadline', None))
                before |= self._visible_points(view, observation, samples).all(axis=1)
            cached = unknown, samples, areas, before
            if context is not None:
                context[mode] = cached
        unknown, samples, areas, before = cached
        forecast = copy(self)
        shift = distance * np.asarray(direction, dtype=float)
        moved = replace(selected, **{name: getattr(selected, name) + shift for name in
                        ('minimum', 'maximum', 'possible_minimum', 'possible_maximum')},
                        unclipped_bounds=None if selected.unclipped_bounds is None else
                        tuple(value + shift for value in selected.unclipped_bounds))
        forecast.obstacles = [replace(moved if item.identifier == selected.identifier else item)
                              for item in self.obstacles]
        forecast._truncate_obstacles()
        after = np.zeros(len(unknown), bool)
        for view in views:
            check_planning_deadline(getattr(self, '_planning_deadline', None))
            after |= forecast._visible_points(view, observation, samples).all(axis=1)
        gained = after & ~before
        return float(areas[gained].sum()), unknown[gained]

    def push_distance_limit(self, selected, direction):
        """整块底面仍由闭合平台支撑时，该直推方向允许的最大位移。"""
        corners = np.array([[x, y, selected.possible_minimum[2]] for x in
                            (selected.possible_minimum[0], selected.possible_maximum[0])
                            for y in (selected.possible_minimum[1], selected.possible_maximum[1])])
        limit = np.inf
        for a, b in zip(self.vertices, np.roll(self.vertices, -1, axis=0)):
            inward = np.cross(self.plane.normal, b - a)
            if inward @ (np.mean(self.vertices, axis=0) - a) < 0.:
                inward = -inward
            available, slope = (corners - a) @ inward, inward @ direction
            if np.any(available < -1e-9):
                return 0.
            if slope < -1e-12:
                limit = min(limit, float(available.min() / -slope))
        return max(0., limit)

    def push_path_clear(self, robot, pose, end, selected, path):
        """连续检验整臂与沿推动区间变化的障碍范围，复用原有证明。"""
        if path is None or len(path) < 2:
            return False
        if not self.prepare_push_prediction(robot, pose, end, selected, path=path):
            return False
        def check(a, b, fa, fb, depth=0):
            check_planning_deadline(getattr(robot, '_planning_deadline', None))
            value = self.check_push_route(robot, pose, end, selected, (a + b) / 2,
                                          (fa + fb) / 2, motion=(b - a) / 2, interval=(fa, fb))
            if np.isfinite(value) and value > 1e-9:
                return True
            if depth >= 16:
                return False
            mid, fm = (a + b) / 2, (fa + fb) / 2
            return check(a, mid, fa, fm, depth + 1) and check(mid, b, fm, fb, depth + 1)
        return all(check(a, b, i / (len(path) - 1), (i + 1) / (len(path) - 1))
                   for i, (a, b) in enumerate(zip(path[:-1], path[1:])))

    def _push_prediction_context(self):
        """预测依据的信念；准备和启动检查使用同一份定义。"""
        return (tuple(np.asarray(self.vertices).ravel()),
                   tuple(tuple(np.r_[item.identifier, item.possible_minimum, item.possible_maximum,
                                     *belief_bounds(item),
                                     item.height_known, [] if item.motion_pose is None else
                                     np.concatenate([value.ravel() for value in item.motion_pose])])
                         for item in self.obstacles),
                   () if self.target is None else tuple(np.r_[self.target.identifier, self.target.center,
                       self.target.rotation.ravel(), self.target.side, self.target.error_xyz]))

    def prepare_push_prediction(self, robot, pose, end, selected, *, path=None):
        """信念及命令相同时复用预演；到达起点后更新信念需重新准备。"""
        predict = getattr(robot, "predict_push_motion", None)
        if predict is None:
            self._push_forecast = None  # 静态几何测试适配器没有动力学输入。
            return True
        if not selected.height_known:
            return False
        key = self._push_key(pose, end, selected)
        context = self._push_prediction_context()
        if path is None:
            goal = robot._push_start_joints(pose)
            if goal is None:
                return False
            path = robot._push_cartesian_path(pose, end, start=goal)
        if path is None:
            return False
        if (self._push_forecast is not None and self._push_forecast[0] == key
                and self._push_forecast[2] == context and np.array_equal(self._push_forecast[3], path)):
            return True
        from belief_motion import BeliefGeometryConflict
        self._push_prediction_error = None
        try:
            forecast = predict(self.vertices, tuple(self.obstacles), path, pose, end,
                               target=self.target)
        except BeliefGeometryConflict as error:
            self._push_forecast = None
            self._push_prediction_error = str(error)
            self.events.append(f"belief_geometry_conflict:{error}")
            return False
        self._push_forecast = key, forecast, context, np.array(path, copy=True)
        return True

    def _push_search_context(self, robot, views, observation):
        """派生方案的输入指纹；真实起点或信念变化后不能采用旧证明。"""
        values = (self.vertices, self.plane, self.grid.states if self.grid is not None else None,
                  self._target_cells,
                  self.obstacles, self.target, views, observation,
                  getattr(robot, 'joints', None), getattr(robot, 'joint_velocity', None),
                  getattr(robot, 'joint_control', None))
        return hashlib.blake2b(pickle.dumps(values, protocol=5), digest_size=16).digest()

    def _plan_gain_push(self, selected, robot, gap, views, observation, *, cpu_limit, seconds, need):
        """全场粗筛、多分支限时细化；只择优已经完整验算的三项命令。"""
        started = time.monotonic()
        first_candidate_deadline = started + seconds
        verification_seconds = min(5., seconds * .15)
        search_deadline = first_candidate_deadline
        deadline = search_deadline + verification_seconds
        grasp_clear = need.purpose == 'clear_grasp_route'
        localize = need.purpose == 'localize_target'
        report = dict(status='exhausted', has_solution=False, wall_seconds=0., cpu_limit=1,
                      worker_pids=[], worker_affinities={}, branches=[], best=None, timed_out_jobs=0,
                      first_candidate_wait_seconds=float(seconds), comparison_seconds=30.,
                      first_qualified_seconds=None, comparison_end_seconds=None)
        report['need'] = need.to_dict()
        report['historical_views'] = len(views)
        self.push_search_report = report
        context = self._push_search_context(robot, views, observation)
        resume_key = hashlib.blake2b(context + pickle.dumps((id(robot), tuple(item.identifier for item in selected),
            gap, self.config, self.push_weights, self.push_unknown_limit, self._grasp_clearance_routes,
            getattr(robot, 'arm_motion', 'dynamic'), getattr(robot, 'push_tracking_error', None),
            PushStartPose.ROTATION_TOLERANCE,
            PushStartPose.FACE_ANGLE_LIMIT, PushStartPose.START_ANGLE_RESERVE, need), protocol=5), digest_size=16).digest()
        saved = self._push_search_resume
        resumed = saved is not None and saved['key'] == resume_key
        if not resumed:
            self._push_search_resume = None
        report.update(resumed=resumed, search_attempt=saved['attempt'] + 1 if resumed else 1,
                      retained_candidate_checks=0, resumed_timeout_tasks=0, new_deep_checks=0,
                      new_seed_jobs=0, continuation_exhausted=False)
        real = hasattr(robot, 'model') and hasattr(robot, 'data')
        snapshot = dict(vertices=np.array(self.vertices, copy=True), plane=deepcopy(self.plane),
                        obstacles=deepcopy(self.obstacles), target=deepcopy(self.target), config=self.config,
                        weights=self.push_weights, unknown_limit=self.push_unknown_limit,
                        joints=robot.joints if real else None, velocity=robot.joint_velocity if real else None,
                        control=robot.joint_control if real else None, grasp_clear=grasp_clear,
                        arm_motion=getattr(robot, "arm_motion", "dynamic"),
                        local_planner=None if real else self)
        pool, width = _push_pool(robot, cpu_limit) if real else (None, 1)
        shared_deadline = getattr(robot, '_planning_search_deadline', None)
        if shared_deadline is not None:
            shared_deadline.value = search_deadline
        report['cpu_limit'] = width
        branches, seed_queue, pending, qualified = [], deque(), {}, []
        deferred_seeds = []
        seed_limit = 40 if resumed else 24  # GPU初值最多16个，原CPU初值24个；重试才补剩余初值。
        if resumed:
            branches = deepcopy(saved['branches'])
            seed_queue.extend(deepcopy(saved['seeds']))
            qualified = deepcopy(saved['qualified'])
            report['branches'] = [branch['audit'] for branch in branches]
            report['retained_candidate_checks'] = sum(sum(status != 'timed_out' for status in branch['results'].values())
                                                      for branch in branches)
            report['resumed_timeout_tasks'] = len(seed_queue) + sum(len(branch['unfinished']) for branch in branches)
            if qualified:
                search_deadline, deadline = started, started + verification_seconds
                report.update(first_qualified_seconds=0., comparison_end_seconds=0.)
        old_deadline = getattr(robot, '_planning_deadline', None)
        self._push_gain_context = deepcopy(saved['gain']) if resumed else {}
        self._push_gain_precision = 'coarse'
        self._planning_deadline = robot._planning_deadline = search_deadline
        serial = 0
        expired = False

        def estimate(branch, distance, fine=False):
            precision = 'fine' if fine else 'coarse'
            key = precision, round(distance, 9)
            if key in branch['estimates']:
                return branch['estimates'][key]
            check_planning_deadline(search_deadline)
            item, direction = branch['item'], branch['direction']
            area = self.push_unknown_area(item, direction, distance)
            entry = dict(obstacle_id=item.identifier, direction=branch['name'], distance_m=float(distance),
                         swept_unknown_area_m2=area, status='unexamined', gain_precision=precision,
                         objective='grasp_route' if grasp_clear else 'localize_target' if localize else 'observation', static_candidates=0,
                         predicted_gain_m2=0., predicted_new_cells=0, net_score_cells=None)
            if not np.isfinite(area) or area > self.push_unknown_limit:
                entry['status'] = 'unknown_sweep_limit_exceeded'
            elif grasp_clear:
                detail = self._push_grasp_gain(robot, item, direction, distance)
                if detail is None:
                    entry['status'] = 'no_grasp_route_improvement'
                else:
                    entry.update(detail)
            elif localize:
                gain = self.predict_localization_push_gain(item, direction, distance, views, observation, need)
                entry.update(localization_gain_m=gain,
                             net_score_cells=float(self.push_score(gain * self.target.side, area)))
                if gain <= 1e-9:
                    entry['status'] = 'no_localization_improvement'
            else:
                self._push_gain_precision = precision
                gain, indices = self.predict_push_gain(item, direction, distance, views, observation)
                score = self.push_score(gain, area)
                entry.update(predicted_gain_m2=gain, predicted_new_cells=len(indices),
                             net_score_cells=float(score) if np.isfinite(score) else None)
                if not np.isfinite(score) or score <= 0.:
                    entry['status'] = 'nonpositive_net_gain'
            branch['estimates'][key] = entry
            self.push_evaluations.append(entry)
            return entry

        def add_length(branch, index, distance):
            distance = round(float(distance), 9)
            key = index, distance
            if (key in branch['scheduled'] or distance < .002 - 1e-9
                    or distance > branch['pose_limits'].get(index, branch['limit']) + 1e-9):
                return False
            entry = estimate(branch, distance)
            if entry['status'] in ('unknown_sweep_limit_exceeded', 'no_grasp_route_improvement', 'no_localization_improvement'):
                return False
            branch['scheduled'].add(key)
            branch['queue'].append((index, distance, entry))
            return True

        def priority(entry):
            if entry['objective'] == 'grasp_route':
                return (entry.get('grasp_workspace_after_m', np.inf), entry['distance_m'])
            if entry['objective'] == 'localize_target':
                return (-entry.get('localization_gain_m', 0.), entry['distance_m'])
            return (-(entry['net_score_cells'] or 0.), entry['distance_m'])

        def consume(job, answer):
            nonlocal search_deadline, deadline
            branch = branches[job['branch']]
            pid = answer['pid']
            if pid not in report['worker_pids']:
                report['worker_pids'].append(pid)
            report['worker_affinities'][str(pid)] = answer['affinity']
            if answer['status'] == 'timed_out':
                report['timed_out_jobs'] += 1
            if answer['kind'] == 'seeds':
                report['new_seed_jobs'] += 1
                if answer['status'] == 'timed_out':
                    branch['audit']['seed_timeouts'] += 1
                    deferred_seeds.append(dict(job, retry_index=job.get('retry_index', 0) + 1))
                for score, pose, q in answer.get('pool', ()):
                    if any(np.linalg.norm(pose.position - previous[1].position) < 1e-7
                           and np.max(abs(pose.rotation - previous[1].rotation)) < 1e-6
                           and np.max(abs(q - previous[2])) < 1e-5 for previous in branch['pool']):
                        continue
                    branch['pool'].append((score, pose, q))
                    index = len(branch['pool']) - 1
                    for distance in branch['lengths']:
                        try:
                            add_length(branch, index, distance)
                        except PlanningExpired:
                            break
                branch['audit']['static_candidates'] = len(branch['pool'])
                return
            entry = job['entry']
            entry['status'] = answer['status']
            if 'reason' in answer:
                entry['reason'] = answer['reason']
            if 'predicted_motion_m' in answer:
                entry['predicted_motion_m'] = answer['predicted_motion_m']
            if answer['status'] == 'qualified' and time.monotonic() >= search_deadline:
                answer['status'] = entry['status'] = 'timed_out'
                report['timed_out_jobs'] += 1
            if grasp_clear and answer['status'] == 'qualified':
                # 粗筛可用名义平移；实际择优必须使用已经算出的有效障碍位移。
                entry['estimated_required_clear_after_m'] = entry['required_clear_after_m']
                forecast = answer.get('forecast')
                detail = self._push_grasp_gain(robot, branch['item'], branch['direction'],
                    answer.get('predicted_motion_m', job['distance']),
                    final=None if forecast is None else forecast[1].final.get(branch['item'].identifier))
                if detail is None:
                    answer['status'] = entry['status'] = 'no_grasp_route_improvement'
                else:
                    entry.update(detail, grasp_workspace_clear=detail['grasp_workspace_after_m'] <= 1e-9)
            branch['audit']['deep_checks'] += 1
            report['new_deep_checks'] += 1
            key = job['candidate'], job['distance']
            branch['results'][key] = answer['status']
            if answer['status'] == 'timed_out':
                branch['unfinished'].add(key)
                branch['retry_counts'][key] = job.get('retry_index', 0) + 1
            else:
                branch['unfinished'].discard(key)
            if answer.get('path') is not None:
                branch['paths'].setdefault(job['candidate'], {})[job['distance']] = answer['path']
            if answer.get('approach') is not None:
                branch['approaches'][job['candidate']] = answer['goal'], answer['approach']
            if answer['status'] == 'qualified':
                now = time.monotonic()
                if report['first_qualified_seconds'] is None:
                    report['first_qualified_seconds'] = now - started
                    search_deadline = now + report['comparison_seconds']
                    deadline = search_deadline + verification_seconds
                    report['comparison_end_seconds'] = search_deadline - started
                    self._planning_deadline = robot._planning_deadline = search_deadline
                    if shared_deadline is not None:
                        shared_deadline.value = search_deadline
                entry.update(answer.get('grasp', {}))
                branch['audit']['qualified'] += 1
                qualified.append((entry, answer, branch['item']))
                qualified.sort(key=lambda item: self.push_plan_rank(item[0]))
                del qualified[5:]
            elif answer['status'] != 'timed_out':
                branch['failures'] += 1
            if grasp_clear:
                index, distance = job['candidate'], job['distance']
                outcomes = branch['outcomes'].setdefault(index, {})
                outcomes[distance] = answer['status']
                limit = branch['pose_limits'].get(index, branch['limit'])
                if answer['status'] in ('start_pose_not_found', 'approach_route_not_found'):
                    limit = 0.  # 起姿或接近失败与推动长度无关。
                elif answer.get('line_failure_distance') is not None:
                    limit = min(limit, max(0., .002 * (
                        np.ceil(answer['line_failure_distance'] / .002 - 1e-9) - 1)))
                branch['pose_limits'][index] = limit
                previous = len(branch['queue'])
                branch['queue'] = [c for c in branch['queue'] if c[0] != index or c[1] <= limit + 1e-9]
                branch['audit']['pruned_lengths'] += previous - len(branch['queue'])
                if limit < .002 or time.monotonic() >= search_deadline:
                    return
                passed = sorted(length for length, status in outcomes.items() if status == 'qualified')
                failed = sorted(length for length, status in outcomes.items()
                                if status not in ('qualified', 'timed_out'))
                if answer['status'] == 'qualified':
                    if entry['required_clear_after_m'] <= 1e-9 or entry.get('grasp_preview_clear'):
                        return
                    # 名义清障长度可用但有效位移不足时，先补足预测差额。
                    goal = min(limit, .002 * np.ceil(
                        (distance + entry['required_clear_after_m']) / .002 - 1e-9))
                    upper = min((length for length in failed if length > distance), default=limit)
                    if goal > distance + 1e-9 and goal < upper + 1e-9 and (index, round(goal, 9)) not in branch['scheduled']:
                        if add_length(branch, index, goal):
                            return
                    lower = max(passed)
                else:
                    upper = min(distance, limit)
                    lower = max((length for length in passed if length < upper), default=0.)
                    # 已知逆解失败点时直接尝试它前方；仍重新验算整条路线。
                    if limit < distance - 1e-9 and (index, round(limit, 9)) not in branch['scheduled']:
                        if add_length(branch, index, limit):
                            return
                # 缩短与局部细化仅决定试算顺序，不把超时当成不可行证明。
                if upper - lower > .002 + 1e-9:
                    middle = .002 * np.floor((lower + upper) / .004 + 1e-9)
                    if lower < middle < upper:
                        if add_length(branch, index, middle):
                            return
                # 两端失败也不证明区间内部失败；补查粗缩短跳过的2mm区间。
                ceiling = min(limit, max([branch['goal_length']] + [length for pose, length in branch['scheduled']
                                                                    if pose == index]))
                tried = sorted({0., ceiling, *(length for pose, length in branch['scheduled']
                                                if pose == index and length <= ceiling),
                                *(length for (_, length), estimate in branch['estimates'].items()
                                  if length <= ceiling and estimate['status'] in
                                     ('unknown_sweep_limit_exceeded', 'no_grasp_route_improvement'))})
                while True:
                    check_planning_deadline(search_deadline)
                    gaps = sorted(zip(tried[:-1], tried[1:]), key=lambda pair: (pair[1] - pair[0], pair[1]), reverse=True)
                    gaps = [pair for pair in gaps if pair[1] - pair[0] > .002 + 1e-9]
                    if not gaps:
                        break
                    left, right = gaps[0]
                    middle = .002 * np.floor((left + right) / .004 + 1e-9)
                    if not left < middle < right:
                        break
                    if add_length(branch, index, middle):
                        break
                    tried = sorted({*tried, middle})
                return
            if (answer['status'] not in ('qualified', 'timed_out', 'no_predicted_motion')
                    and any(e.get('selected_start_candidate') == job['candidate']
                            and e['distance_m'] < job['distance']
                            and selected.identifier == branch['item'].identifier
                            and e['direction'] == branch['name']
                            for e, _, selected in qualified)):
                # 延长被拒只结束当前分支；其他方向和接触姿态仍可参与择优。
                entry['stop_reason'] = 'short_push_extension_rejected'
            # 只限制本轮、当前起姿；超时不剪枝，已有短推时在首次延长失败处结束。
            limit = None
            if answer['status'] in ('start_pose_not_found', 'approach_route_not_found'):
                limit = 0.
            elif answer.get('line_failure_distance') is not None:
                limit = max(0., .002 * (np.ceil(answer['line_failure_distance'] / .002 - 1e-9) - 1))
            elif answer['status'] not in ('qualified', 'timed_out', 'no_predicted_motion') and job['candidate'] in branch['approaches']:
                # 已有有效短推时，首次延长失败就保留较短方案；只结束当前接触姿态。
                limit = max(0., job['distance'] - .002)
            if limit is not None:
                index = job['candidate']
                limit = min(limit, branch['pose_limits'].get(index, branch['limit']))
                branch['pose_limits'][index] = limit
                previous = len(branch['queue'])
                branch['queue'] = [c for c in branch['queue'] if c[0] != index or c[1] <= limit + 1e-9]
                branch['audit']['pruned_lengths'] += previous - len(branch['queue'])
                if limit >= .002 and time.monotonic() < search_deadline:
                    add_length(branch, index, limit)
                return
            # 仅细化已经深入的姿态邻域；其它方向仍保留探索机会。
            if time.monotonic() >= search_deadline:
                return
            points = sorted({.002, branch['limit'], *branch['lengths'],
                             *(length for candidate, length in branch['scheduled'] if candidate == job['candidate'])})
            place = points.index(job['distance'])
            for left, right in zip(points[max(0, place - 1):place + 2], points[max(0, place - 1) + 1:place + 3]):
                if right - left > .002 + 1e-9:
                    middle = .002 * round((left + right) / .004)
                    if left < middle < right:
                        try:
                            add_length(branch, job['candidate'], middle)
                        except PlanningExpired:
                            return

        def next_job(explore=False):
            busy = {job['branch'] for job in pending.values()}
            busy_seeds = {job['branch'] for job in pending.values() if job['kind'] == 'seeds'}
            busy_poses = {(job['branch'], job['candidate']) for job in pending.values() if job['kind'] == 'deep'}
            # 先让全部方向获得首批姿态搜索；精筛批次在有希望的分支按需追加。
            if seed_queue:
                job = seed_queue.popleft()
                branches[job['branch']]['audit']['seed_batches'] += 1
                return job
            available = {branch['index']: [candidate for candidate in branch['queue']
                         if (branch['index'], candidate[0]) not in busy_poses] for branch in branches}
            ready = [branch for branch in branches if available[branch['index']] and branch['index'] not in busy_seeds]
            expandable = [branch for branch in branches if branch['index'] not in busy
                          and branch['next_seed'] < seed_limit and branch['supports_batches']
                          and not branch.get('gain_blocked', False)
                          and (not ready or (explore and branch['audit']['deep_checks'] >= 3
                               and branch['audit']['seed_batches'] <= branch['audit']['deep_checks'] // 3))]
            if not ready or expandable:
                if expandable:
                    branch = min(expandable, key=lambda b: (min(priority(e) for e in b['estimates'].values()),
                                                           b['audit']['seed_batches']))
                    indices = [i for i in range(branch['next_seed'], min(seed_limit, branch['next_seed'] + 4))
                               if i not in (0, 4, 8, 16)]
                    branch['next_seed'] += 4
                    if indices:
                        branch['audit']['seed_batches'] += 1
                        return dict(kind='seeds', branch=branch['index'], obstacle_index=branch['obstacle_index'],
                                    direction=branch['direction'], gap=gap, seed_indices=indices)
                if not ready:
                    return None
            if grasp_clear:
                # 新方向、接触姿态先尝试一次清开的长路线，再细化缩短分支。
                choices = [(branch, candidate) for branch in ready for candidate in available[branch['index']]]
                def clearance_priority(pair):
                    branch, candidate = pair
                    fresh = candidate[0] not in branch['outcomes']
                    cost = priority(candidate[2])[0]
                    return (0 if cost <= 1e-9 else 1, 0 if fresh else 1,
                            branch['audit']['deep_checks'] if explore else cost * (1. + branch['failures']),
                            candidate[1] if cost <= 1e-9 else -candidate[1], candidate[0])
                branch, candidate = min(choices, key=clearance_priority)
            elif explore:
                branch = min(ready, key=lambda b: (b['audit']['deep_checks'], b['index']))
                candidate = min(available[branch['index']], key=lambda c: (c[1], c[0]))
            else:
                def refinement_cost(branch):
                    cost = min(priority(c[2]) for c in available[branch['index']])[0]
                    penalty = 1. + branch['failures']
                    # 抓取使用正的剩余位移，观察使用负的净收益；失败均应降低优先级。
                    return cost * penalty if grasp_clear else cost / penalty
                branch = min(ready, key=lambda b: (refinement_cost(b), b['audit']['deep_checks']))
                candidate = min(available[branch['index']], key=lambda c: (priority(c[2]), c[0]))
                # 同一起姿先短后长；成功后沿用已证明的接近路线和直线前缀。
                candidate = min((c for c in available[branch['index']] if c[0] == candidate[0]), key=lambda c: c[1])
            branch['queue'].remove(candidate)
            index, distance, _ = candidate
            entry = dict(estimate(branch, distance, fine=True), selected_start_candidate=index,
                         static_candidates=len(branch['pool']))
            self.push_evaluations.append(entry)
            if entry['status'] != 'unexamined':
                return dict(kind='skip', branch=branch['index'])
            old_paths = branch['paths'].get(index, {})
            length = max((value for value in old_paths if value < distance), default=None)
            prefix = old_paths.get(distance) if (index, distance) in branch['unfinished'] else None
            if prefix is None and length is not None:
                prefix = old_paths[length]
            if grasp_clear and prefix is None:
                longer = min((value for value in old_paths if value > distance), default=None)
                if longer is not None:
                    # 长路径前缀按当前直线采样重排，执行器仍逐点核对原姿态门限。
                    previous = old_paths[longer]
                    pose = branch['pool'][index][1]
                    contact_gap = robot.push_contact_gap(pose, branch['item'])
                    total = contact_gap + distance
                    fractions = np.linspace(0., total / (contact_gap + longer),
                        max(2, int(np.ceil(total / .0005)) + 1))
                    prefix = np.column_stack([np.interp(fractions, np.linspace(0., 1., len(previous)), values)
                                              for values in previous.T])
            goal, approach = branch['approaches'].get(index, (None, None))
            return dict(kind='deep', branch=branch['index'], obstacle_index=branch['obstacle_index'],
                        pose=branch['pool'][index][1], candidate=index, distance=distance, entry=entry,
                        prefix=prefix, approach=approach, approach_goal=goal,
                        retry_index=branch['retry_counts'].get((index, distance), 0))

        try:
            workspace = self._grasp_push_workspace() if grasp_clear else None
            if workspace is not None:
                report.update(grasp_workspace_pose=workspace[0]['index'],
                              grasp_workspace_before_m=workspace[2])
            if resumed:
                for branch in branches:
                    queued = {(index, distance) for index, distance, _ in branch['queue']}
                    for index, distance in sorted(branch['unfinished']):
                        if distance > branch['pose_limits'].get(index, branch['limit']) + 1e-9:
                            branch['results'][index, distance] = 'pruned_by_line_limit'
                            branch['unfinished'].discard((index, distance))
                        elif (index, distance) not in queued:
                            branch['queue'].append((index, distance, estimate(branch, distance)))
            for item in (() if resumed else selected):
                if grasp_clear and (workspace is None or item.identifier not in workspace[1]):
                    self.push_evaluations.append(dict(obstacle_id=item.identifier, status='not_a_grasp_blocker',
                                                      objective='grasp_route'))
                    continue
                for name, vector in (('+X', [1., 0., 0.]), ('-X', [-1., 0., 0.]),
                                     ('+Y', [0., 1., 0.]), ('-Y', [0., -1., 0.])):
                    direction = np.array(vector)
                    limit = .002 * int(np.floor(self.push_distance_limit(item, direction) / .002))
                    audit = dict(obstacle_id=item.identifier, direction=name, coarse_candidates=0,
                                 seed_batches=0, seed_timeouts=0, deep_checks=0, qualified=0, static_candidates=0,
                                 pruned_lengths=0)
                    report['branches'].append(audit)
                    if limit < .002:
                        continue
                    if grasp_clear:
                        needed = self._grasp_required_shift(workspace[0]['boxes'], item, direction)
                        lengths = [min(limit, max(.002, .002 * np.ceil(needed / .002 - 1e-9)))]
                    else:
                        lengths = sorted(set(float(value) for value in (.002, .008, .016, .032, .064, limit)
                                             if value <= limit + 1e-9))
                    branch = dict(index=len(branches), item=item, direction=direction, name=name, limit=limit,
                                  obstacle_index=next(i for i, o in enumerate(snapshot['obstacles'])
                                                      if o.identifier == item.identifier), lengths=lengths,
                                  estimates={}, queue=[], scheduled=set(), pool=[], paths={}, approaches={}, pose_limits={},
                                  audit=audit, failures=0, next_seed=0, outcomes={}, goal_length=lengths[-1],
                                  results={}, unfinished=set(), retry_counts={},
                                  supports_batches='seed_indices' in inspect.signature(robot._push_start_candidates).parameters)
                    branches.append(branch)
                    for distance in lengths:
                        entry = estimate(branch, distance)
                        audit['coarse_candidates'] += 1
                    if grasp_clear:
                        # 长推超出未知区域限制时，也允许先粗缩短再寻找可行备用。
                        while entry['status'] in ('unknown_sweep_limit_exceeded', 'no_grasp_route_improvement') and distance > .002:
                            distance = max(.002, .002 * np.floor(distance / .004 + 1e-9))
                            entry = estimate(branch, distance)
                            audit['coarse_candidates'] += 1
                        branch['lengths'] = [distance]
                    if all(entry['status'] in ('unknown_sweep_limit_exceeded', 'no_grasp_route_improvement', 'no_localization_improvement')
                           for entry in branch['estimates'].values()):
                        branch['next_seed'] = 24
                        branch['gain_blocked'] = True
                        continue
                    seed_queue.append(dict(kind='seeds', branch=branch['index'], obstacle_index=branch['obstacle_index'],
                                           direction=direction, gap=gap, seed_indices=[0, 4, 8, 16]))
            slots = max(1, width - 1)
            while time.monotonic() < search_deadline:
                while len(pending) < slots and time.monotonic() < search_deadline:
                    job = next_job(explore=(serial % 5 == 4))
                    if job is None:
                        break
                    if job['kind'] == 'skip':
                        continue
                    check_planning_deadline(search_deadline)
                    serial += 1
                    job['search_deadline'] = search_deadline
                    allowance = (8. if job['kind'] == 'seeds' else 10.) * 2 ** min(6, job.get('retry_index', 0))
                    job['deadline'] = min(search_deadline, time.monotonic() + allowance)
                    if job['kind'] == 'deep':
                        job['entry'].update(task_attempt=job.get('retry_index', 0) + 1,
                                            task_budget_seconds=min(float(seconds), allowance))
                    if pool is None:
                        consume(job, _push_job(snapshot, job, robot))
                    else:
                        pending[pool.submit(_push_job, snapshot, job)] = job
                if not pending:
                    if seed_queue or any(b['queue'] for b in branches):
                        continue
                    break
                done, _ = wait(pending, timeout=min(.05, max(0., search_deadline - time.monotonic())),
                               return_when=FIRST_COMPLETED)
                for future in done:
                    consume(pending.pop(future), future.result())
            expired = time.monotonic() >= search_deadline
        except PlanningExpired:
            expired = True
        finally:
            if shared_deadline is not None:
                shared_deadline.value = time.monotonic()
            for future in pending:
                future.cancel()
            for future, job in list(pending.items()):
                if not future.cancelled():
                    # 子求解器协作退出；不让上一轮写入下一轮的结果。
                    consume(job, future.result())
                elif job['kind'] == 'seeds':
                    deferred_seeds.append(job)
                else:
                    branches[job['branch']]['unfinished'].add((job['candidate'], job['distance']))
            if shared_deadline is not None:
                shared_deadline.value = np.inf
            gain_context = self._push_gain_context
            self._push_gain_context, self._push_gain_precision = None, 'fine'
            self._planning_deadline = None
            robot._planning_deadline = deadline
        report['status'] = 'timed_out' if expired or report['timed_out_jobs'] else ('completed' if qualified else 'exhausted')
        report['termination_reason'] = ('comparison_window_elapsed' if report['first_qualified_seconds'] is not None
                                         else 'first_candidate_timeout') if expired else 'search_exhausted'
        self._push_search_resume = dict(key=resume_key, attempt=report['search_attempt'], branches=branches,
            seeds=list(seed_queue) + deferred_seeds, qualified=qualified, gain=gain_context)
        report['continuation_exhausted'] = not qualified and not seed_queue and not deferred_seeds and all(
            not branch['queue'] and not branch['unfinished'] and
            (branch.get('gain_blocked', False) or not branch['supports_batches'] or branch['next_seed'] >= 40)
            for branch in branches)
        try:
            if self._push_search_context(robot, views, observation) != context:
                report['status'] = 'stale'
                self._push_search_resume = None
                return None
            for entry, answer, item in qualified:
                check_planning_deadline(deadline)
                pose, end = answer['pose'], answer['end']
                resolved = robot._push_start_joints(pose)
                if resolved is None or not np.allclose(resolved, answer['goal'], atol=1e-7, rtol=0.):
                    entry['status'] = 'command_pose_mismatch'
                    continue
                if hasattr(robot, '_push_posture_clear') and not robot._push_posture_clear(answer['path'], pose.direction):
                    entry['status'] = 'posture_recheck_failed'
                    continue
                self._push_forecast = answer['forecast']
                clear = lambda q, **kw: robot._start_pose_clearance(q, self.vertices, route_obstacles(self.obstacles, self.target),
                                                                  tracking_error=robot.push_tracking_error, **kw)
                if hasattr(robot, '_clear_joint_path') and not robot._clear_joint_path(answer['approach'], clear):
                    entry['status'] = 'approach_recheck_failed'
                    continue
                if not self.push_path_clear(robot, pose, end, item, answer['path']):
                    entry['status'] = 'push_recheck_failed'
                    continue
                entry['status'] = 'selected'
                report.update(has_solution=True, best=dict(entry))
                self._push_search_resume = None
                return pose, end.copy(), deepcopy(item)
            return None
        except PlanningExpired:
            report['status'] = 'timed_out'
            return None
        finally:
            robot._planning_deadline = old_deadline
            if self._push_search_resume is not None:
                self._push_search_resume['qualified'] = [row for row in self._push_search_resume['qualified']
                                                        if row[0]['status'] == 'qualified']
            report['wall_seconds'] = time.monotonic() - started

    def plan_push_start(self, obstacle_id, robot, *, gap, travel=0.):
        """只规划固定爪指侧面的静态预接触姿态，不执行动作。"""
        gap = float(gap)
        if not np.isfinite(gap) or gap <= 0:
            raise ValueError("预接触间隙必须为有限正数，单位米")
        item = next((value for value in self.obstacles if value.identifier == obstacle_id), None)
        if item is None:
            raise ValueError("需要选择已有障碍信念的编号")
        if self.plane is None or len(self.vertices) < 3:
            return None
        low, high = item.possible_minimum, item.possible_maximum
        best, best_rank = None, None
        for axis in (0, 1):
            for sign in (1., -1.):
                direction = np.zeros(3)
                direction[axis] = sign
                area = self.push_unknown_area(item, direction, max(0., travel - gap)) if travel else 0.
                if not np.isfinite(area) or area > self.push_unknown_limit:
                    continue
                center = (low + high) * .5
                center[axis] = low[axis] if sign > 0 else high[axis]
                pose = robot.solve_push_start(item, direction, gap,
                                             self.vertices, tuple(self.obstacles),
                                             **({"travel": travel} if travel else {}))
                if pose is None:
                    continue
                projected_contact = pose.position + robot.push_contact_offset(pose.rotation, direction) + gap * direction
                error = float(np.linalg.norm(projected_contact - center))
                rank = (self.push_weights[1] * area, error)
                if best_rank is None or rank < best_rank:
                    best, best_rank = pose, rank
        return best

    def plan_push(self, obstacle_id, robot, *, gap, distance=None, views=(), observation=None,
                  cpu_limit=6, seconds=300., excluded_obstacle_ids=(), need=None):
        """最小直推命令三项：初始姿态、终点、当前障碍信念快照；不发送关节路线。"""
        self.push_evaluations = []
        self.push_search_report = dict(status='unavailable', has_solution=False, wall_seconds=0.,
                                       cpu_limit=1, branches=[], best=None)
        gap = float(gap)
        if not np.isfinite(gap) or gap <= 0.:
            raise ValueError("预接触间隙必须为有限正数，单位米")
        if (not isinstance(cpu_limit, int) or isinstance(cpu_limit, bool) or not 1 <= cpu_limit <= 12
                or not np.isfinite(seconds) or seconds <= 0.):
            raise ValueError("单任务规划需使用1至12核及有限正计算时限")
        excluded = set(excluded_obstacle_ids)
        if distance is None:
            current = self.current_need
            if need is not None and need != current:
                self.push_search_report['status'] = 'stale'
                return None
            need = current
            if need.purpose == 'plan_grasp':
                self.push_search_report.update(status='grasp_pending', need=need.to_dict())
                return None
            selected = [item for item in self.obstacles if item.identifier not in self.target_candidates
                        and item.identifier not in excluded
                        and (obstacle_id is None or item.identifier == obstacle_id)]
            if obstacle_id is not None and not any(item.identifier == obstacle_id for item in self.obstacles):
                raise ValueError("需要选择已有障碍信念的编号")
            observation = self._observation if observation is None else observation
            if (self.grid is None or self.plane is None or len(self.vertices) < 3
                    or ((need.purpose != 'clear_grasp_route')
                        and (not views or observation is None))):
                return None
            if not selected:
                self.push_search_report = dict(status='exhausted', has_solution=False, wall_seconds=0.,
                                               cpu_limit=1, branches=[], best=None)
                return None
            return self._plan_gain_push(deepcopy(selected), robot, gap, views, observation,
                                        cpu_limit=cpu_limit, seconds=float(seconds), need=need)
        if obstacle_id is None:
            raise ValueError("指定距离的静态入口需要明确的障碍编号")
        if obstacle_id in excluded:
            self.push_search_report['status'] = 'exhausted'
            return None
        if not np.isfinite(distance) or distance <= 0.:
            raise ValueError("期望物体位移必须为有限正数，单位米")
        pose = self.plan_push_start(obstacle_id, robot, gap=gap, travel=gap + distance)
        if pose is None:
            return None
        selected = next(item for item in self.obstacles if item.identifier == obstacle_id)
        selected = replace(selected, **{name: getattr(selected, name).copy() for name in
                           ("minimum", "maximum", "possible_minimum", "possible_maximum", "color")})
        # 夹爪其他部件可能先接触；期望物体位移只增加实际首次接触前的空行程。
        end = pose.position + (robot.push_contact_gap(pose, selected) + distance) * pose.direction
        if distance > self.push_distance_limit(selected, pose.direction) + 1e-9:
            return None
        return pose, end, selected

    def check_push_route(self, robot, pose, end, selected, q, fraction, *, motion, interval):
        """用内层预演的连续占用区间；纯静态适配器只计算名义平移。"""
        if self._push_forecast is not None:
            if (len(self._push_forecast) != 4
                    or self._push_forecast[0] != self._push_key(pose, end, selected)
                    or self._push_forecast[2] != self._push_prediction_context()):
                return -np.inf  # 旧预测只能重新准备，不能按名义平移绕过完整检查。
            forecast = self._push_forecast[1]
            # 裁剪不能抹掉内层动力学已经预测出的实体接触。
            if any(selected.identifier in pair for pair in forecast.object_contacts):
                return -1e-6
            bounds = forecast.bounds(*interval)
            if any(item.identifier not in bounds for item in self.obstacles):
                return -np.inf
            obstacles = [replace(item, possible_minimum=bounds[item.identifier][0],
                                 possible_maximum=bounds[item.identifier][1]) for item in self.obstacles]
            moved = next(item for item in obstacles if item.identifier == selected.identifier)
        else:
            if getattr(robot, "predict_push_motion", None) is not None:
                return -np.inf  # 实际执行器必须有与最新信念一致的完整预测。
            gap = robot.push_contact_gap(pose, selected)
            travel = float((end - pose.position) @ pose.direction)
            shifts = np.array([max(0., f * travel - gap) * pose.direction for f in interval])
            moved = replace(selected, possible_minimum=selected.possible_minimum + shifts.min(axis=0),
                            possible_maximum=selected.possible_maximum + shifts.max(axis=0))
            obstacles = [moved if item.identifier == selected.identifier else item for item in self.obstacles]
        obstacles = route_obstacles(obstacles, self.target)
        value = robot._start_pose_clearance(q, self.vertices, obstacles, motion=motion, pushing=selected.identifier,
                                           tracking_error=robot.push_tracking_error)
        high = moved.possible_maximum.copy()
        if not moved.height_known:
            high[2] = np.inf
        for other in obstacles:
            if other.identifier == selected.identifier:
                continue
            other_high = other.possible_maximum.copy()
            if not other.height_known:
                other_high[2] = np.inf
            # 被推实体的整个扫过体积也不得撞到其他已知实体，包括已确认目标。
            distance = float(np.maximum(other.possible_minimum - high,
                                        moved.possible_minimum - other_high).max())
            if distance < -1e-12:
                value = min(value, distance)
        return value

    def _restore_obstacle_bounds(self):
        for item in self.obstacles:
            if item.unclipped_bounds is not None:
                item.possible_minimum, item.possible_maximum = (value.copy() for value in item.unclipped_bounds)
                item.unclipped_bounds = None

    def _truncate_obstacles(self):
        sources = {item.identifier: belief_bounds(item) for item in self.obstacles}
        bounds = truncate_smaller_boxes(sources)
        for item in self.obstacles:
            source, clipped = sources[item.identifier], bounds[item.identifier]
            changed = any(not np.array_equal(a, b) for a, b in zip(source, clipped))
            item.unclipped_bounds = tuple(value.copy() for value in source) if changed else None
            item.possible_minimum, item.possible_maximum = clipped

    def _retain_push_shape(self, belief, previous_low, previous_high):
        hint = self._post_push_shapes.get(belief.identifier)
        if hint is None:
            return
        size, top, known = hint
        if self._motion_world is not None and belief.identifier in self._motion_affected:
            self._motion_world.correct(belief.identifier, belief.minimum, belief.maximum,
                                       possible_minimum=belief.possible_minimum,
                                       possible_maximum=belief.possible_maximum)
            state = self._motion_world.state()[belief.identifier]
            belief.possible_minimum = np.minimum(state.possible_minimum, belief.minimum)
            belief.possible_maximum = np.maximum(state.possible_maximum, belief.maximum)
            belief.motion_pose = (state.center.copy(), state.rotation.copy(), state.half_size.copy())
            if known and belief.maximum[2] <= state.maximum[2] + self.config.plane_tolerance:
                belief.height_known = True
            return
        # 动作结束后允许复扫收紧可能范围；未见部分仍保留完整尺寸，不补回固定动作余量。
        for axis in (0, 1):
            if belief.possible_maximum[axis] - belief.possible_minimum[axis] < size[axis] - 1e-9:
                # 保留完整尺寸所允许的当前位置区间，而不是恢复动作历史的两端。
                half = size[axis] / 2.
                low = max(previous_low[axis] + half, belief.maximum[axis] - half)
                high = min(previous_high[axis] - half, belief.minimum[axis] + half)
                if low > high:
                    # 观测与旧预测矛盾，保留所有能容纳实测点的完整形状位置。
                    low, high = belief.maximum[axis] - half, belief.minimum[axis] + half
                belief.possible_minimum[axis] = min(low, high) - half
                belief.possible_maximum[axis] = max(low, high) + half
        if known and belief.maximum[2] <= top + self.config.plane_tolerance:
            belief.height_known = True
            belief.possible_maximum[2] = max(top, belief.maximum[2])

    def _merge_obstacle(self, belief, seen, timestamp):
        previous_low, previous_high = belief.possible_minimum.copy(), belief.possible_maximum.copy()
        previous_top = belief.maximum[2]
        previous_height_known = belief.height_known
        belief.minimum = np.minimum(belief.minimum, seen.minimum)
        belief.maximum = np.maximum(belief.maximum, seen.maximum)
        belief.possible_minimum = np.minimum(belief.minimum, np.maximum(belief.possible_minimum, seen.possible_minimum))
        belief.possible_maximum = np.maximum(belief.maximum, np.minimum(belief.possible_maximum, seen.possible_maximum))
        belief.height_known = bool((belief.height_known and previous_top >= belief.maximum[2] - self.config.plane_tolerance)
                                   or (seen.height_known and seen.maximum[2] >= belief.maximum[2] - self.config.plane_tolerance))
        if belief.height_known:
            belief.possible_maximum[2] = belief.maximum[2]
        elif previous_height_known:
            belief.possible_maximum[2] = max(belief.possible_maximum[2], seen.possible_maximum[2])
        bounds = []
        for axis, choose in ((0, max), (1, min)):
            values = [item.seam_range[axis] for item in (belief, seen) if item.seam_range[axis] is not None]
            old_bound, new_bound = belief.seam_range[axis], seen.seam_range[axis]
            bounds.append(old_bound if old_bound is not None and new_bound is not None
                          and abs(old_bound - new_bound) <= self.config.plane_tolerance else
                          choose(values) if values else None)
        if tuple(bounds) != belief.seam_range:
            if self.grid is not None:
                # 老障碍团的格标签不能自动归给新确认的下半或上半；等待实际像素重新归属。
                self.grid.states[self.grid.states == belief.identifier] = -1
            self.events.append("obstacle_partitioned")
            # 接缝出现前积累的整团外包不能冒充某一个分体的实测外包。
            belief.minimum = seen.minimum.copy()
            belief.maximum = seen.maximum.copy()
            belief.height_known = bool(seen.height_known)
            self._post_push_shapes.pop(belief.identifier, None)
            belief.motion_pose = None
        belief.seam_range = tuple(bounds)
        for axis, bound in enumerate(bounds):
            if bound is not None:
                if axis == 0:
                    belief.minimum[2] = max(belief.minimum[2], bound)
                    belief.possible_minimum[2] = max(belief.possible_minimum[2], bound)
                else:
                    belief.maximum[2] = min(belief.maximum[2], bound)
                    belief.possible_maximum[2] = min(belief.possible_maximum[2], bound)
        belief.last_seen = timestamp
        self._retain_push_shape(belief, previous_low, previous_high)

    def _canonical_obstacle_id(self, identifier):
        while identifier in self._obstacle_aliases:
            identifier = self._obstacle_aliases[identifier]
        return identifier

    def _update_obstacles(self, observation):
        self._next_obstacle_id = max(self._next_obstacle_id, max((item.identifier for item in self.obstacles), default=0) + 1)
        before = {item.identifier: (item.minimum.copy(), item.maximum.copy(), item.possible_minimum.copy(),
                                   item.possible_maximum.copy(), item.height_known, item.seam_range)
                  for item in self.obstacles}
        self._restore_obstacle_bounds()
        margin = self.config.obstacle_margin
        frame_ids = np.empty(len(observation.obstacles), dtype=np.int32)
        # 明确的目标补观测可扩展实测几何；其他未移动障碍仍按原规则冻结。
        refresh = {index for index, item in enumerate(observation.obstacles)
                   if self._target_candidate(item, observation.plane)}
        for seen_index, seen in enumerate(observation.obstacles):
            if self._post_push_affected is not None:
                # 动作后关联只在预测可能范围内进行，范围外既有实体冻结。
                matches = [item for item in self.obstacles
                           if np.linalg.norm(item.color - seen.color) < self.config.color_tolerance
                           and np.all(seen.maximum >= item.possible_minimum - self.config.plane_tolerance)
                           and np.all(seen.minimum <= item.possible_maximum + self.config.plane_tolerance)
                           and obstacle_fragments_match(item, seen, self.config, 2 * margin)]
                if matches:
                    belief = min(matches, key=lambda item: np.linalg.norm(
                        (item.minimum[:2] + item.maximum[:2] - seen.minimum[:2] - seen.maximum[:2]) * .5))
                    if belief.identifier in self._post_push_affected or seen_index in refresh:
                        if belief.uncertain:
                            # 第一帧重新建立实测范围；不与动作前的点包围盒合并。
                            previous_low, previous_high = belief.possible_minimum.copy(), belief.possible_maximum.copy()
                            belief.minimum, belief.maximum = seen.minimum.copy(), seen.maximum.copy()
                            belief.possible_minimum = np.minimum(seen.minimum, np.maximum(belief.possible_minimum, seen.possible_minimum))
                            belief.possible_maximum = np.maximum(seen.maximum, np.minimum(belief.possible_maximum, seen.possible_maximum))
                            belief.height_known = bool(seen.height_known)
                            belief.seam_range = seen.seam_range
                            belief.uncertain, belief.relocated = False, True
                            belief.last_seen = observation.timestamp
                            self._retain_push_shape(belief, previous_low, previous_high)
                            self.events.append("obstacle_relocated")
                        else:
                            self._merge_obstacle(belief, seen, observation.timestamp)
                    frame_ids[seen_index] = belief.identifier
                    continue
            if seen.relocated_id is not None:
                identifier = self._canonical_obstacle_id(seen.relocated_id)
                index = next((i for i, item in enumerate(self.obstacles) if item.identifier == identifier), None)
                if index is None:
                    raise ValueError("已移动物体的确认编号不存在")
                if self._post_push_affected is not None and identifier not in self._post_push_affected and seen_index not in refresh:
                    frame_ids[seen_index] = identifier
                    continue
                self.obstacles[index] = ObstacleBelief(identifier, seen.minimum.copy(), seen.maximum.copy(),
                                                      seen.possible_minimum.copy(), seen.possible_maximum.copy(),
                                                      seen.color.copy(), seen.height_known, observation.timestamp, True,
                                                      seen.seam_range)
                self.events.append("obstacle_relocated")
                frame_ids[seen_index] = identifier
                continue
            matches = [item for item in self.obstacles
                       if obstacle_fragments_match(item, seen, self.config, 2 * margin)]
            if matches:
                belief = min(matches, key=lambda item: item.identifier)
                if self._post_push_affected is not None:
                    if belief.identifier in self._post_push_affected or seen_index in refresh:
                        self._merge_obstacle(belief, seen, observation.timestamp)
                    frame_ids[seen_index] = belief.identifier
                    continue
                for duplicate in matches:
                    if duplicate is belief or not obstacle_fragments_match(belief, duplicate, self.config, 2 * margin):
                        continue
                    self._merge_obstacle(belief, duplicate, max(belief.last_seen, duplicate.last_seen))
                    self._obstacle_aliases[duplicate.identifier] = belief.identifier
                    if self.grid is not None:
                        self.grid.states[self.grid.states == duplicate.identifier] = belief.identifier
                    self.obstacles = [item for item in self.obstacles if item is not duplicate]
                self._merge_obstacle(belief, seen, observation.timestamp)
                frame_ids[seen_index] = belief.identifier
                continue
            identifier = max(self._next_obstacle_id, max((item.identifier for item in self.obstacles), default=0) + 1)
            self._next_obstacle_id = identifier + 1
            self.obstacles.append(ObstacleBelief(identifier, seen.minimum.copy(), seen.maximum.copy(),
                                                 seen.possible_minimum.copy(), seen.possible_maximum.copy(),
                                                 seen.color.copy(), seen.height_known, observation.timestamp,
                                                 seam_range=seen.seam_range))
            frame_ids[seen_index] = identifier
        self._observation = observation
        self._frame_obstacle_ids = np.array([self._canonical_obstacle_id(int(i)) for i in frame_ids], dtype=np.int32)
        self.observe_target(observation)
        self._truncate_obstacles()
        return (len(self.obstacles) != len(before)
                or any(item.identifier not in before or item.seam_range != before[item.identifier][5]
                       or (item.height_known and not before[item.identifier][4])
                       or any(np.max(np.abs(getattr(item, name) - before[item.identifier][i])) > 0.003
                              for i, name in enumerate(("minimum", "maximum", "possible_minimum", "possible_maximum")))
                       for item in self.obstacles))

    def _target_candidate(self, item, plane):
        """颜色与已测尺寸共同确认身份，遮挡的可能范围不是尺寸证据。"""
        return is_target_entity(item, plane, self.config)

    def observe_target(self, observation):
        """从累计实体包围盒更新目标；相机本帧无需看全或看见目标。"""
        side = .018
        plane = self.plane if self.plane is not None else observation.plane
        candidates = [item for item in self.obstacles if self._target_candidate(item, plane)]
        self.target_candidates = {item.identifier for item in candidates}
        self.target = None
        if len(candidates) > 1:
            if not self.events or self.events[-1] != "target_identity_ambiguous":
                self.events.append("target_identity_ambiguous")
            return
        if not candidates or plane is None or candidates[0].uncertain:
            return  # 动作预测还未重新定位，不能当作已确认的位置。
        item = candidates[0]
        center = (item.minimum + item.maximum) / 2
        dimensions = item.maximum - item.minimum
        # 累计实测外包不足18mm的轴仍允许生成候选；缺口保留为位置误差。
        errors = .0003 + abs(dimensions - side) / 2
        if item.height_known:
            top = float((item.maximum - plane.origin) @ plane.normal)
            center += (top - side / 2 - (center - plane.origin) @ plane.normal) * plane.normal
            errors[2] = .0003  # 下沿2mm的点云过滤不改变已测顶面与已知边长。
        xaxis = np.array([1., 0., 0.]) - plane.normal[0] * plane.normal
        xaxis /= np.linalg.norm(xaxis)
        rotation = np.column_stack((xaxis, np.cross(plane.normal, xaxis), plane.normal))
        self.target = TargetBelief(item.identifier, center, rotation, side, float(errors.max()), item.last_seen, errors)
        # 尺寸先验只收紧已有可能范围，不把候选误差扩成新的占用或空闲证据。
        item.possible_minimum = np.minimum(item.minimum, np.maximum(item.possible_minimum,
                                           self.target.minimum - self.target.error_xyz))
        item.possible_maximum = np.maximum(item.maximum, np.minimum(item.possible_maximum,
                                           self.target.maximum + self.target.error_xyz))

    def plan_grasp(self, robot, *, diagnose=True):
        """先求无其他障碍的完整抓取，再逐实体验算；三项动作交接不变。"""
        self.grasp_evaluations = []
        self._grasp_clearance_routes = []
        if self.target is None or self.plane is None or len(self.vertices) < 3:
            return None
        target = self.target
        if np.any(target.error_xyz > .001):
            # 身份与保护范围保留；局部表面尚不足以定位时交回现有定向补观测。
            self.grasp_evaluations.append({"status": "needs_observation",
                                           "reason": "目标中心位置不确定性超过1毫米，需补观测",
                                           "position_error_xyz": target.error_xyz.tolist()})
            return None
        end = target.center + .055 * self.plane.normal
        forecast = copy(self)
        target_only = [item for item in self.obstacles if item.identifier == target.identifier]
        for index, pose in enumerate(robot.grasp_pose_candidates(target)):
            # 只移除其他障碍的假设；平台、自身、目标及携带目标约束始终保留。
            forecast.obstacles = target_only
            check = lambda q, **kwargs: forecast.check_grasp_route(robot, pose, target, q, **kwargs)
            result = robot.preview_grasp(pose, end, target, clearance=check)
            entry = {"pose": pose.to_dict(), "status": result.status, "reason": result.reason,
                     "obstacle_free_status": result.status}
            self.grasp_evaluations.append(entry)
            if result.status != "clear":
                continue
            if len(target_only) == len(self.obstacles):
                return pose, end, target
            prepared = robot._prepared_grasp
            paths = [(name, prepared[name], name == 'lift', name in ('close', 'lift'))
                     for name in ('approach', 'descent', 'close', 'lift')]
            blocked = {}
            for item in self.obstacles:
                if item.identifier == target.identifier:
                    continue
                forecast.obstacles = [value for value in self.obstacles
                                      if value.identifier in (target.identifier, item.identifier)]
                parts = [name for name, path, carrying, contact in paths
                         if not robot._grasp_path_clear(path, check, carrying=carrying, contact=contact)]
                if parts:
                    blocked[item.identifier] = parts
            if not blocked:
                return pose, end, target
            entry.update(status='blocked', reason='信念障碍阻挡已求得的抓取路线', blocking_stages=blocked)
            if diagnose:
                self._grasp_clearance_routes.append(dict(index=index, pose=pose, paths=paths, blocked=blocked,
                                                         attachment=prepared['attachment'],
                                                         boxes=robot.grasp_space_bounds(paths, pose, target)))
        return None

    def check_grasp_route(self, robot, pose, target, q, *, motion=None, carrying=False, contact=False):
        """整臂、夹持目标及其他实体使用同一个几何守卫。"""
        center, rotation = target.center, target.rotation
        if carrying:
            center, rotation = robot.grasp_geometry(q, pose, target)
        local_error = abs(target.rotation.T) @ target.error_xyz
        attachment = getattr(robot, "_grasp_attachment", None)
        if carrying and attachment is not None and attachment[0] == target.identifier and len(attachment) > 3:
            local_error = attachment[3]
        extent = (abs(rotation) @ (np.full(3, target.side / 2) + local_error) if carrying
                  else abs(rotation) @ np.full(3, target.side / 2) + target.error_xyz)
        low, high = center - extent, center + extent
        if contact and not carrying and hasattr(robot, "grasp_contact_bounds"):
            bounds = robot.grasp_contact_bounds(q, target)
            if bounds is None:
                return -np.inf
            nominal = abs(rotation) @ np.full(3, target.side / 2)
            low, high = bounds[0] - nominal, bounds[1] + nominal
        item = next(item for item in self.obstacles if item.identifier == target.identifier)
        selected = replace(item, minimum=low, maximum=high,
                           possible_minimum=low, possible_maximum=high, height_known=True)
        obstacles = tuple(selected if other.identifier == target.identifier else other for other in self.obstacles)
        if not carrying:
            bounds = truncate_smaller_boxes({other.identifier: (other.possible_minimum, other.possible_maximum)
                                             if other.identifier == target.identifier else belief_bounds(other)
                                             for other in obstacles})
            obstacles = tuple(replace(other, possible_minimum=bounds[other.identifier][0],
                                      possible_maximum=bounds[other.identifier][1]) for other in obstacles)
        # 携带目标保留观测姿态，世界XYZ位置误差保守转换到其局部三个轴。
        # 粗筛仍用外包盒，近距离查询使用真实方向的盒子，避免随姿态虚增体积。
        held, travel = None, 0.
        if carrying:
            half = np.full(3, target.side / 2) + local_error
            attachment = getattr(robot, "_grasp_attachment", None)
            attached = attachment is not None and attachment[0] == target.identifier
            movement = motion[:5] if motion is not None and attached else motion
            offset = attachment[1] if attached else target.center - pose.position
            radius = float(robot.route_radius.max() + np.linalg.norm(offset) + np.linalg.norm(half))
            travel = 0. if motion is None else radius * float(np.sum(abs(movement)))
            # 持物相对机械臂其他部件的连续界包含双方位移，不能只扣机器人位移。
            held = (target.identifier, center, rotation, half, travel)
        value = robot._start_pose_clearance(q, self.vertices, obstacles, motion=motion,
                                           grasping=target.identifier if contact or carrying else None,
                                           held_geometry=held, grasp_target=target.identifier)
        if carrying:
            # 目标由台面支撑开始；允许初始支撑接触，不允许向下穿台或撞上其他实体。
            # 持物跟随固定夹垫；第六关节的力反馈只改变移动爪，不改变持物参考。
            bottom = float(center[2] - extent[2] - self.plane.origin[2])
            # 累计局部观测的名义底面可能偏高，以初始可能底面和相对抬升判定支撑。
            # 整个运动区间仍在离台首1mm内才给原接触余量；机器人台面膨胀不变。
            initial_extent = abs(target.rotation) @ np.full(3, target.side / 2) + target.error_xyz
            initial_bottom = float(target.center[2] - initial_extent[2] - self.plane.origin[2])
            lifted = float(center[2] - target.center[2])
            release = .001 if initial_bottom <= .001 and lifted + travel <= .001 else 0.
            value = min(value, bottom + release - travel)
            for other in obstacles:
                if other.identifier == target.identifier:
                    continue
                high = other.possible_maximum.copy()
                if not other.height_known:
                    high[2] = np.inf
                distance = float(np.maximum(other.possible_minimum - (center + extent), center - extent - high).max())
                value = min(value, distance - travel)
        return value

    def target_view_targets(self, need=None):
        """目标补证独立于全局覆盖出口，复用同一相机位置/朝向请求接口。"""
        if self.target is not None:
            centers = [self.target.center]
        else:
            centers = [(item.minimum + item.maximum) / 2 for item in self.obstacles
                       if item.identifier in self.target_candidates]
        need = self.current_need if need is None else need
        if need.purpose in ('plan_grasp', 'clear_grasp_route'):
            return ()
        targets = []
        for index, center in enumerate(centers):
            for height in (.12, .18):
                for dx, dy in ((0., 0.), (-.06, 0.), (0., -.07), (0., .07), (.03, -.05), (.03, .05)):
                    position = center + [dx, dy, height]
                    targets.append({"key": f"target_{index}_{height}_{dx}_{dy}", "kind": "target",
                                    "camera_position": position, "look_at": center.copy(), "need": need})
        return targets

    def _match(self, edge, observation):
        alignment = edge.direction @ observation.direction
        offset = abs((observation.anchor - edge.anchor) @ edge.inward)
        return alignment > np.cos(np.deg2rad(6)) and offset <= self.config.join_tolerance

    def _intersection(self, a, b):
        normal = self.plane.normal
        denominator = np.dot(np.cross(a.direction, b.direction), normal)
        if abs(denominator) < np.sin(np.deg2rad(8)):
            return None
        offset = b.anchor - a.anchor
        t = np.dot(np.cross(offset, b.direction), normal) / denominator
        return a.anchor + t * a.direction

    def _new_edge(self, observed):
        return EdgeBelief(observed.anchor.copy(), observed.direction.copy(),
                          observed.inward.copy(), observed.support_low, observed.support_high)

    def _extend_support(self, edge, seen):
        # 实测范围与无限直线/射线的信念范围分开；重复帧不增加存储。
        ends = seen.anchor + np.array([seen.support_low, seen.support_high])[:, None] * seen.direction
        parameters = (ends - edge.anchor) @ edge.direction
        edge.support_low = min(edge.support_low, float(parameters.min()))
        edge.support_high = max(edge.support_high, float(parameters.max()))

    def _adjacent(self, current, observed, corner, camera):
        tolerance = self.config.join_tolerance
        # 当前版本采用矩形平台先验：相邻边只能逆时针转约 90 度。
        if np.dot(np.cross(current.direction, observed.direction), self.plane.normal) < np.cos(np.deg2rad(6)):
            return False
        # 相交位置必须在当前追踪方向前方，且靠近双方的可见支持区间。
        t = float((corner - current.anchor) @ current.direction)
        if np.isfinite(current.low) and t <= current.low + tolerance:
            return False
        # 实测支持区间只记录观测证据；延长线与交点的距离不限制边缘信念。
        return True

    def _refresh_domains(self):
        count = len(self.edges)
        for i, edge in enumerate(self.edges):
            edge.low = -np.inf
            edge.high = np.inf
            if i > 0 or self.boundary_complete:
                start = self._intersection(self.edges[i - 1], edge)
                edge.low = float((start - edge.anchor) @ edge.direction)
            if i < count - 1 or self.boundary_complete:
                end = self._intersection(edge, self.edges[(i + 1) % count])
                edge.high = float((end - edge.anchor) @ edge.direction)
        if self.boundary_complete:
            self.vertices = [edge.anchor + edge.low * edge.direction for edge in self.edges]

    def _valid_closure(self):
        # 四条可信外边按一致方向围成矩形，尺寸与位置仍来自相机。
        if len(self.edges) != 4:
            return False
        corners = [self._intersection(self.edges[i - 1], edge) for i, edge in enumerate(self.edges)]
        if any(corner is None for corner in corners):
            return False
        for i, edge in enumerate(self.edges):
            if (corners[(i + 1) % 4] - corners[i]) @ edge.direction <= self.config.min_edge_length:
                return False
            if np.dot(np.cross(edge.direction, self.edges[(i + 1) % 4].direction), self.plane.normal) < np.cos(np.deg2rad(6)):
                return False
            # 允许交点任意远离实测区间；已测边却伸出闭合平台是几何矛盾。
            low = float((corners[i] - edge.anchor) @ edge.direction)
            high = float((corners[(i + 1) % 4] - edge.anchor) @ edge.direction)
            if (edge.support_low < low - self.config.join_tolerance
                    or edge.support_high > high + self.config.join_tolerance):
                return False
        return True

    def _merge_edges(self, observation):
        """预扫与边缘扫描共用几何融合；不启动栅格或改变扫描阶段。"""
        if observation.plane is None and observation.edges:
            raise ValueError("边缘观察必须同时提供台面平面")
        if not self.edges and observation.edges:
            first = max(observation.edges, key=lambda edge: edge.support_high - edge.support_low)
            self.edges.append(self._new_edge(first))
            self.events.append("first_line")
        if self.edges:
            for seen in observation.edges:
                for belief in self.edges:
                    if self._match(belief, seen):
                        self._extend_support(belief, seen)
                        break
            current = self.edges[-1]
            adjacent = []
            for seen in observation.edges:
                matched = next((i for i, belief in enumerate(self.edges) if self._match(belief, seen)), None)
                if len(self.edges) >= 4 and matched != 0:
                    continue
                if matched is not None and not (matched == 0 and len(self.edges) >= 3):
                    continue
                corner = self._intersection(current, seen)
                if corner is not None and self._adjacent(current, seen, corner, observation.camera_position):
                    adjacent.append((float((corner - current.anchor) @ current.direction), seen, matched))
            if adjacent:
                _, seen, matched = min(adjacent, key=lambda item: item[0])
                if matched is None:
                    self.edges.append(self._new_edge(seen))
                    self._refresh_domains()
                    self.events.append("next_ray")

    def _finish_boundary(self, observation):
        # 四条已观测边的延长线围成矩形即闭合，不要求再看见首条边或角点。
        if not self._valid_closure():
            return None
        self.boundary_complete = True
        self.boundary_bootstrap = False
        self._refresh_domains()
        normal = self.plane.normal / np.linalg.norm(self.plane.normal)
        self.vertices = [vertex - normal * ((vertex - self.plane.origin) @ normal)
                         for vertex in self.vertices]
        self.grid = PlaneGrid(self.vertices, self.plane.normal)
        self.phase = "surface"
        self.surface_started_at = self._advance_surface_time(observation.timestamp)
        self.last_grid_gain_at = self.surface_started_at
        self.stalled = 0
        self.active_view = None
        self._used_view_keys.clear()
        self._failed_view_contexts.clear()
        self.events.extend(("polygon_closed", "surface_scan_started"))
        self.apply_grid(observation)
        return ScanDecision("survey", reason="边缘延长线已闭合，选择台面扫描视角")

    def _boundary_evidence(self):
        return (len(self.edges), sum(edge.support_high - edge.support_low for edge in self.edges),
                self._boundary_obstacle_revision)

    def _new_boundary_evidence(self, before):
        after = self._boundary_evidence()
        return (after[0] > before[0] or after[1] > before[1] + self.config.edge_tolerance
                or after[2] > before[2])

    def update(self, observation: PlatformObservation, motion: MotionResult | None = None):
        """先融合本次真实证据，再评估一次完整观察的收益。"""
        if self.complete:
            return ScanDecision("complete", reason=self.completion_reason)
        if self.phase == "prescan":
            return self._prescan_update(observation, motion)
        if self.boundary_complete:
            return self._surface_update(observation, motion)
        self.frames += 1
        self.boundary_frames += 1
        camera = np.asarray(observation.camera_position, dtype=float)
        self.last_position = camera.copy()
        if motion and motion.status == "collision":
            return ScanDecision("incomplete", reason=motion.reason or "运动碰撞")
        before = self._boundary_evidence()
        if observation.plane is None and observation.edges:
            raise ValueError("边缘观察必须同时提供台面平面")
        if observation.plane is not None:
            if self.plane is None:
                self.plane = Plane(observation.plane.origin.copy(), observation.plane.normal.copy())
            elif (abs((observation.plane.origin - self.plane.origin) @ self.plane.normal) > self.config.join_tolerance
                  or observation.plane.normal @ self.plane.normal < np.cos(np.deg2rad(5))):
                return ScanDecision("incomplete", reason="观察到的台面平面不一致")
        if self._update_obstacles(observation):
            self._boundary_obstacle_revision += 1
        self._merge_edges(observation)
        if self.boundary_bootstrap:
            if motion and motion.status == "reached":
                self.boundary_bootstrap = False
                self.stalled = 0
            elif motion and motion.status in ("blocked", "unknown", "unreachable", "interrupted"):
                return ScanDecision("incomplete", reason="折叠预扫已完成，无法安全转入边缘扫描启动姿态：" + motion.reason)
            elif self.boundary_frames >= self.config.max_frames:
                return ScanDecision("incomplete", reason="边缘扫描启动帧数达到上限")
            else:
                return ScanDecision("bootstrap", reason="转入已检查的边缘扫描启动姿态")
        closed = self._finish_boundary(observation)
        if closed is not None:
            return closed
        if self._new_boundary_evidence(before):
            self.stalled = 0
            self._used_view_keys.clear()
        if self.active_view is not None and motion and motion.status in (
                "reached", "interrupted", "blocked", "unknown", "unreachable"):
            gained = self._new_boundary_evidence(self._view_start_evidence)
            observed = motion.status in ("reached", "interrupted") or observation.timestamp > self._view_start_time
            if observed:
                self.stalled = 0 if gained else self.stalled + 1
            self._used_view_keys.add(self.active_view.key)
            self.active_view = None
        if self.boundary_frames >= self.config.max_frames or self.stalled >= self.config.max_stalled:
            return ScanDecision("incomplete", reason="边缘扫描帧数或无信息视角次数达到上限")
        if motion and motion.start_conflict:
            self.active_view = None
            return ScanDecision("retreat", reason="新遮挡信念覆盖当前位置，沿已走过的关节路线退回")
        if self.active_view is not None:
            return self._view_decision()
        if self.edges:
            return ScanDecision("survey", reason="选择观察当前边延长方向的安全视角")
        if self.plane is not None and observation.plane_center is not None:
            center = observation.plane_center
            direction = center - camera
            direction -= self.plane.normal * (direction @ self.plane.normal)
            direction /= max(np.linalg.norm(direction), 1e-9)
            return ScanDecision("move", camera + self.config.step * direction,
                                center + self.config.look_ahead * direction, "寻找首条台面边缘")
        return ScanDecision("bootstrap", reason="俯视寻找台面")

    def _prescan_update(self, observation, motion):
        """先扫描可达方向，再复核受阻方向；未扫描空间继续保持未知。"""
        self.frames += 1
        self.prescan_frames += 1
        if motion and motion.status == "collision":
            return ScanDecision("incomplete", reason=motion.reason or "预扫运动碰撞")
        if observation.plane is not None:
            if self.plane is None:
                self.plane = Plane(observation.plane.origin.copy(), observation.plane.normal.copy())
            elif (abs((observation.plane.origin - self.plane.origin) @ self.plane.normal) > self.config.join_tolerance
                  or observation.plane.normal @ self.plane.normal < np.cos(np.deg2rad(5))):
                return ScanDecision("incomplete", reason="观察到的台面平面不一致")
        changed = self._update_obstacles(observation)
        if not self.events:
            self.events.append("prescan_started")
        self._merge_edges(observation)
        if motion and motion.start_conflict:
            self.active_view = None
            if self.prescan_frames >= self.config.max_frames:
                return ScanDecision("incomplete", reason="折叠预扫帧数达到上限")
            return ScanDecision("retreat", reason="预扫当前位置进入未知区域，沿已认证路线退回")
        if self.active_view is not None and motion:
            if motion.status == "reached":
                if self.active_view.kind == "folded_prescan":
                    self._prescan_reached.add(self.prescan_index)
                    self._prescan_blocked.pop(self.prescan_index, None)
                self.active_view = None
                self.stalled = 0
            elif motion.status in ("blocked", "unknown", "unreachable", "interrupted"):
                self.active_view = None
                self.stalled = 0 if changed else self.stalled + 1
        elif motion and motion.status in ("blocked", "unknown", "unreachable", "interrupted"):
            self.stalled = 0 if changed else self.stalled + 1
        if motion and motion.status in ("blocked", "unknown", "unreachable", "interrupted"):
            self._prescan_blocked[self.prescan_index] = (
                self._joint_reading(motion), motion.obstacle_id, self._obstacle_snapshot(motion.obstacle_id))
        if self.active_view is not None:
            if self.prescan_frames >= self.config.max_frames:
                return ScanDecision("incomplete", reason="折叠预扫帧数达到上限")
            return self._view_decision()
        pending = [index for index in range(len(self.prescan_angles))
                   if index not in self._prescan_reached and index not in self._prescan_blocked]
        if not pending:
            pending = [index for index, (q, identifier, previous) in self._prescan_blocked.items()
                       if index not in self._prescan_reviewed
                       or self._view_context_changed(motion, identifier, previous, (q,))]
            if pending:
                self._prescan_reviewed.add(pending[0])
        self.prescan_index = pending[0] if pending else len(self.prescan_angles)
        if self.prescan_index == len(self.prescan_angles):
            if self.plane is None:
                return ScanDecision("incomplete", reason="折叠预扫结束，尚未识别台面平面")
            self.phase = "boundary"
            self.stalled = 0
            self.events.append("prescan_completed")
            if self._prescan_blocked:
                self.events.append("prescan_partial")
            closed = self._finish_boundary(observation)
            if closed is not None:
                return closed
            self.boundary_bootstrap = True
            self.last_position = None
            # 交接帧只计入预扫；复用原启动姿态接回边缘跟踪。
            return ScanDecision("bootstrap", reason="折叠预扫完成，转入边缘扫描启动姿态")
        if self.prescan_frames >= self.config.max_frames:
            return ScanDecision("incomplete", reason="折叠预扫帧数达到上限" +
                                ("：" + motion.reason if motion and motion.reason else ""))
        return ScanDecision("prescan", view_key=f"prescan_{self.prescan_index:02d}",
                            scan_angles=self.prescan_angles[self.prescan_index],
                            reason="折叠姿态俯视与平视扫描前方180度")

    def select_prescan_view(self, candidate):
        if (self.phase != "prescan" or candidate.key != f"prescan_{self.prescan_index:02d}"
                or candidate.kind not in ("folded_prescan", "folded_entry")):
            raise ValueError("预扫候选必须对应当前规划指令")
        self.active_view = ViewCandidate(candidate.key, candidate.kind, candidate.joints.copy(),
                                         candidate.camera_position.copy(), candidate.camera_rotation.copy())
        return self._view_decision()

    @property
    def frame_obstacle_ids(self):
        return self._frame_obstacle_ids.copy()

    @property
    def coverage(self):
        return 0. if self.grid is None else self.grid.coverage

    @property
    def target_cells(self):
        """观察层目标搜索图的独立只读镜像；不能用历史占据格决定抓取位姿。"""
        if self._target_cells is None:
            return None
        snapshot = self._target_cells.copy()
        snapshot.setflags(write=False)
        return snapshot

    def _search_cells(self):
        """仅搜索使用目标图；没有新图的离线夹具沿用原图。"""
        return self._target_cells if self._target_cells is not None else self.grid.states

    def _search_known_area(self):
        return 0. if self.grid is None else float(self.grid.areas[self._search_cells() >= 0].sum())

    @property
    def search_coverage(self):
        """搜索确认面积的派生诊断；不替换原覆盖率出口或碰撞证据。"""
        return 0. if self.grid is None else self._search_known_area() / float(self.grid.areas.sum())

    def apply_target_grid(self, cells):
        """接收观察层累积快照；确认过的0/1永久锁定，不耗帧或改变原图。"""
        if cells is None:
            return 0
        if self.grid is None:
            raise ValueError("目标搜索图需要已经建立的原平台栅格")
        cells = np.asarray(cells)
        if (cells.shape != self.grid.states.shape or not np.issubdtype(cells.dtype, np.integer)
                or np.any(cells < -1) or np.any(cells > 1)):
            raise ValueError("目标搜索图必须对应原平台格号，并使用-1、0、1三态")
        signature = hashlib.sha256()
        for name in ("centers", "corners", "areas", "normal", "origin", "axes", "_lookup"):
            value = getattr(self.grid, name, None)
            if value is not None:
                array = np.asarray(value, dtype=np.int64 if name == "_lookup" else np.float64)
                signature.update(str((name, array.shape)).encode())
                signature.update(array.tobytes())
        signature.update(str((self.grid.shape, self.grid.resolution)).encode())
        geometry = signature.digest()
        if self._target_grid_geometry is not None and geometry != self._target_grid_geometry:
            raise ValueError("目标搜索图的原格几何或编号已改变，不能重写已确认信念")
        previous = self._target_cells
        if previous is not None and np.any((previous >= 0) & (cells != previous)):
            raise ValueError("目标搜索图已确认的0/1不能改写或撤销")
        confirmed = int(np.count_nonzero((cells >= 0) & (True if previous is None else previous < 0)))
        snapshot = np.array(cells, dtype=np.int8, copy=True)
        snapshot.setflags(write=False)
        self._target_cells, self._target_grid_geometry = snapshot, geometry
        if confirmed and self._surface_time is not None:
            self.last_grid_gain_at = self._surface_time
        return confirmed

    def _advance_surface_time(self, timestamp):
        """只推进真实模拟时间；缓存回放与旧时间戳不能回拨栅格计时。"""
        if timestamp is not None:
            timestamp = float(timestamp)
            if not np.isfinite(timestamp):
                raise ValueError("台面扫描时间戳必须为有限模拟时间")
            self._surface_time = timestamp if self._surface_time is None else max(self._surface_time, timestamp)
        return self._surface_time

    @property
    def surface_exit_reason(self):
        """仅报告当前退出条件；完成仍须由当前整臂安全收据确认。"""
        if self._surface_exit_token:
            return self._surface_exit_token
        if self.grid is None or self.surface_started_at is None or self._surface_time is None:
            return ""
        if self.coverage >= 0.99 - 1e-12:
            return "coverage_99_reached"
        if (self.config.surface_extra_seconds is not None and self.coverage_90_at is not None
                and self._surface_time - self.coverage_90_at >= self.config.surface_extra_seconds):
            return "surface_extra_time_elapsed"
        if (self.last_grid_gain_at is not None
                and self._surface_time - self.last_grid_gain_at >= self.config.surface_no_gain_seconds):
            return "surface_idle_timeout"
        return ""

    def _finish_surface(self):
        """只在调用方确认当前位置安全后，提交已经达到的观察出口。"""
        reason = self.surface_exit_reason
        if not reason:
            return
        descriptions = {
            "target_search_exhausted": "累计目标搜索图的剩余未知形状容纳不下18毫米目标，申请安全结束搜索",
            "coverage_99_reached": "台面已知覆盖率达到 99%，栅格观察结束",
            "surface_idle_timeout": (f"连续 {self.config.surface_no_gain_seconds:g} 秒无新增实测栅格，"
                                     "剩余未知区域留给下一阶段"),
        }
        if self.config.surface_extra_seconds is not None:
            descriptions["surface_extra_time_elapsed"] = (
                f"台面覆盖率首次达到 90% 后额外观察 {self.config.surface_extra_seconds:g} 秒已满，"
                "剩余未知区域留给下一阶段")
        if not self.complete:
            self.events.append(reason)
        self._surface_exit_token = reason
        self.surface_finished_at = self._surface_time
        self.completion_reason = descriptions[reason]
        self.complete = True
        self.phase = "next"
        self.active_view = None

    def apply_grid(self, observation_or_cells, *, obstacle_ids=None, timestamp=None):
        """合并直接格证据而不完成任务；原始缓存格沿用当前时间，不耗帧数。"""
        if self.grid is None:
            return 0
        target_cells = None
        if isinstance(observation_or_cells, PlatformObservation):
            if observation_or_cells is not self._observation:
                self._update_obstacles(observation_or_cells)
            cells = observation_or_cells.cells
            target_cells = observation_or_cells.target_cells
            if timestamp is None:
                timestamp = observation_or_cells.timestamp
        else:
            cells = observation_or_cells
        if cells is None:
            self._advance_surface_time(timestamp)
            self.apply_target_grid(target_cells)
            return 0
        cells = np.asarray(cells)
        if (cells.shape != self.grid.states.shape or not np.issubdtype(cells.dtype, np.integer)
                or np.any(cells < -1)):
            raise ValueError("当前帧栅格证据必须与平台栅格一致，并使用整数编号")
        actor = cells > 0
        identifiers = self._frame_obstacle_ids if obstacle_ids is None else np.asarray(obstacle_ids)
        if identifiers.ndim != 1 or not np.issubdtype(identifiers.dtype, np.integer):
            raise ValueError("缓存证据必须关联到已经确认的实体编号")
        identifiers = np.array([self._canonical_obstacle_id(int(i)) for i in identifiers], dtype=np.int32)
        if any(int(i) not in {item.identifier for item in self.obstacles} for i in identifiers):
            raise ValueError("缓存证据必须关联到已经确认的实体编号")
        if np.any(cells[actor] > len(identifiers)):
            raise ValueError("当前帧占用格缺少对应的实测障碍")
        measured = cells >= 0
        confirmed = int(np.count_nonzero(measured & (self.grid.states < 0)))
        now = self._advance_surface_time(timestamp)
        self.apply_target_grid(target_cells)
        self.grid.states[measured] = 0
        self.grid.states[actor] = identifiers[cells[actor] - 1]
        if confirmed and self._target_cells is None:
            self.last_grid_gain_at = now
        if self.coverage_90_at is None and self.coverage >= 0.9 - 1e-12:
            self.coverage_90_at = now
            self.events.append("coverage_reached")
        return confirmed

    @staticmethod
    def _joint_reading(motion):
        if motion is None or motion.joints is None:
            return None
        joints = np.asarray(motion.joints, dtype=float)
        if joints.ndim != 1 or not joints.size or not np.all(np.isfinite(joints)):
            raise ValueError("实际关节收据必须为有限的一维读数")
        return joints.copy()

    def _obstacle_snapshot(self, identifier):
        item = next((item for item in self.obstacles if item.identifier == identifier), None)
        return (None if item is None else
                (item.minimum.copy(), item.maximum.copy(), item.possible_minimum.copy(),
                 item.possible_maximum.copy(), item.height_known))

    def _record_failed_view(self, motion):
        view = self.active_view
        if view is not None:
            self._failed_view_contexts[view.key] = (
                None if self._view_start_joints is None else self._view_start_joints.copy(),
                self._joint_reading(motion), motion.obstacle_id, self._obstacle_snapshot(motion.obstacle_id), None,
                ViewCandidate(view.key, view.kind, view.joints.copy(), view.camera_position.copy(),
                              view.camera_rotation.copy()))

    def _view_context_changed(self, motion, identifier, previous, poses):
        if identifier is not None:
            current = self._obstacle_snapshot(identifier)
            if ((previous is None) != (current is None)
                    or (current is not None and previous is not None
                        and (current[4] != previous[4]
                             or any(np.max(np.abs(a - b)) > 0.003
                                    for a, b in zip(current[:4], previous[:4]))))):
                return True
        joints = self._joint_reading(motion)
        return joints is not None and all(
            pose is not None and pose.shape == joints.shape
            and np.max(np.abs(joints - pose)) > 0.025 for pose in poses)

    def _view_available(self, key, motion):
        if key in self._used_view_keys:
            return False
        failure = self._failed_view_contexts.get(key)
        if failure is None:
            return True
        start, stopped, identifier, previous, checked, _ = failure
        # 同时排除实际失败起点和停稳点；一次无结果预检也不能抹掉这段失败记录。
        if not self._view_context_changed(motion, identifier, previous, (start, stopped)):
            return False
        return checked is None or self._view_context_changed(motion, identifier, checked[1], (checked[0],))

    def retry_views(self, motion):
        """返回条件已变化的原失败目标副本，供执行层重新预检；旧检查不能许可运动。"""
        if (self.phase != "surface" or self.complete or self.surface_exit_reason or motion is None
                or motion.status != "clear" or motion.start_conflict):
            return ()
        if self._joint_reading(motion) is None:
            return ()
        return tuple(ViewCandidate(view.key, view.kind, view.joints.copy(), view.camera_position.copy(),
                                   view.camera_rotation.copy())
                     for key, failure in self._failed_view_contexts.items()
                     if self._view_available(key, motion) for view in (failure[5],))

    def _view_decision(self):
        view = self.active_view
        return ScanDecision("move", view.camera_position.copy(),
                            view.camera_position - view.camera_rotation[:, 2] * self.config.camera_height,
                            ("移动到已检查的折叠预扫视角" if self.phase == "prescan" else
                             "移动到已检查的边缘观察视角" if self.phase == "boundary" else "移动到已检查的台面扫描视角"),
                            view.joints.copy(), view.key,
                            self.prescan_angles[self.prescan_index] if self.phase == "prescan" else None)

    def _surface_update(self, observation, motion):
        """融合真实新增格并推进计时；期满先停选角，再等待当前安全确认。"""
        self.frames += 1
        self.surface_frames += 1
        if motion and motion.status == "collision":
            return ScanDecision("incomplete", reason=motion.reason or "运动碰撞")
        if observation.plane is not None and (
                abs((observation.plane.origin - self.plane.origin) @ self.plane.normal) > self.config.join_tolerance
                or observation.plane.normal @ self.plane.normal < np.cos(np.deg2rad(5))):
            return ScanDecision("incomplete", reason="观察到的台面平面不一致")
        need = self.current_need
        obstacle_changed = self._update_obstacles(observation)
        previous_search = self._target_cells
        confirmed = self.apply_grid(observation)
        if self._target_cells is not None:
            confirmed = int(np.count_nonzero((self._target_cells >= 0)
                            & (True if previous_search is None else previous_search < 0)))
        if need.purpose == 'localize_target' and self.need_progress(need)['improvement_m'] > 1e-7:
            self.last_grid_gain_at = self._surface_time
            confirmed += 1
        if motion and motion.start_conflict:
            self._record_failed_view(motion)
            self.active_view = None
            return ScanDecision("retreat", reason="新遮挡信念覆盖当前位置，沿已走过的关节路线退回")
        if self.surface_exit_reason:
            self.active_view = None
            return ScanDecision("survey", reason="栅格观察达到退出条件，核验当前位置整臂安全")
        if self.active_view is not None and motion:
            if motion.status == "reached":
                area = self._search_known_area()
                self.stalled = 0 if area > self._view_start_area + 1e-15 else self.stalled + 1
                self._used_view_keys.add(self.active_view.key)
                self._failed_view_contexts.pop(self.active_view.key, None)
                self.active_view = None
            elif motion.status in ("blocked", "unknown", "unreachable", "interrupted"):
                self._record_failed_view(motion)
                self.active_view = None
        if self.active_view is not None:
            return self._view_decision()
        if (motion and motion.status == "observing" and not confirmed and not obstacle_changed
                and not any(self._view_available(key, motion) for key in self._failed_view_contexts)):
            return ScanDecision("observe", reason="原地继续采集，等待新增实测栅格或观察时限")
        return ScanDecision("survey", reason="选择可增加未知台面证据的安全视角")

    @staticmethod
    def _rays_intersect_box(eye, points, minimum, maximum):
        direction = points - eye
        near = np.zeros(points.shape[:-1])
        far = np.ones(points.shape[:-1])
        possible = np.ones(points.shape[:-1], dtype=bool)
        for axis in range(3):
            parallel = np.abs(direction[..., axis]) < 1e-15
            possible &= ~parallel | ((eye[axis] >= minimum[axis]) & (eye[axis] <= maximum[axis]))
            divisor = np.where(parallel, 1., direction[..., axis])
            one = (minimum[axis] - eye[axis]) / divisor
            two = (maximum[axis] - eye[axis]) / divisor
            lower = np.where(parallel, -np.inf, np.minimum(one, two))
            upper = np.where(parallel, np.inf, np.maximum(one, two))
            near = np.maximum(near, lower)
            far = np.minimum(far, upper)
        return possible & (near <= far) & (far > 1e-9) & (near < 1. - 1e-9)

    def _visible_points(self, candidate, observation, points, *, ignore_id=None):
        """只预测真实相机姿态的视野和信念遮挡，不产生确认格或边缘证据。"""
        visible = np.zeros(points.shape[:-1], dtype=bool)
        eye = np.asarray(candidate.camera_position, dtype=float)
        rotation = np.asarray(candidate.camera_rotation, dtype=float)
        joints = np.asarray(candidate.joints, dtype=float)
        if (eye.shape != (3,) or rotation.shape != (3, 3) or joints.ndim != 1
                or not np.all(np.isfinite(eye)) or not np.all(np.isfinite(rotation))
                or not np.all(np.isfinite(joints)) or observation.image_shape is None
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
                or np.linalg.det(rotation) < 0.999999):
            return visible
        shape = tuple(observation.image_shape)
        if len(shape) != 2 or min(shape) < 2 or not np.isfinite(observation.fovy) or not 0 < observation.fovy < 180:
            return visible
        local = (points - eye) @ rotation
        depth = -local[..., 2]
        height, width = shape
        focal = 0.5 * height / np.tan(0.5 * np.deg2rad(observation.fovy))
        x = (width - 1.) * 0.5 + focal * local[..., 0] / np.maximum(depth, 1e-15)
        y = (height - 1.) * 0.5 - focal * local[..., 1] / np.maximum(depth, 1e-15)
        visible = (depth > 0) & (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
        for obstacle in self.obstacles:
            if obstacle.identifier == ignore_id:
                continue
            maximum = obstacle.possible_maximum.copy()
            if not obstacle.height_known:
                maximum[2] = np.inf
            visible &= ~self._rays_intersect_box(eye, points, obstacle.possible_minimum, maximum)
        return visible

    def _predicted_area(self, candidate, observation):
        """预计整格可见的未知面积；只用于排序，不写入任何证据。"""
        if self.grid is None:
            return 0.
        unknown = np.flatnonzero(self._search_cells() < 0)
        if not len(unknown):
            return 0.
        samples = np.concatenate([self.grid.corners[unknown], self.grid.centers[unknown, None, :]], axis=1)
        visible = self._visible_points(candidate, observation, samples).all(axis=1)
        return float(self.grid.areas[unknown[visible]].sum())

    def _predicted_boundary_gain(self, candidate, observation, *, past_occluders=False):
        if not self.edges:
            return 0.
        current = self.edges[-1]
        distance = self.config.step + self.config.look_ahead
        if past_occluders:
            # 近端整段不可见时，仍允许观察已知遮挡之后的延长线。
            # 范围来自障碍信念；只改变收益预测，不延长实测边或放行路线。
            intervals = []
            for obstacle in self.obstacles:
                center = (obstacle.possible_minimum + obstacle.possible_maximum) * 0.5 - current.anchor
                half = (obstacle.possible_maximum - obstacle.possible_minimum) * 0.5
                if abs(center @ current.inward) > half @ np.abs(current.inward) + self.config.edge_tolerance:
                    continue
                low = center @ current.direction - half @ np.abs(current.direction)
                high = center @ current.direction + half @ np.abs(current.direction)
                intervals.append((float(low), float(high)))
            for low, high in sorted(intervals):
                if high >= current.support_high and low <= current.support_high + distance:
                    distance = max(distance, high - current.support_high + self.config.step + self.config.look_ahead)
        parameters = current.support_high + np.linspace(0., distance, 65)[1:]
        points = current.anchor + parameters[:, None] * current.direction
        return float(self._visible_points(candidate, observation, points).mean() * distance)

    def select_view(self, candidates, observation, motion=None):
        """从执行层安全候选中选择真实姿态；不重复处理帧或预算。"""
        if self.complete:
            return ScanDecision("complete", reason=self.completion_reason)
        if self.phase not in ("boundary", "surface") or (self.phase == "boundary" and not self.edges):
            return ScanDecision("incomplete", reason="尚无可追踪的边缘或闭合台面")
        if motion and motion.start_conflict:
            if self.phase == "surface":
                self._record_failed_view(motion)
            self.active_view = None
            return ScanDecision("retreat", reason="当前位置需要沿已认证路线退回")
        if motion and motion.status != "clear":
            return ScanDecision("incomplete", reason=motion.reason or "当前位置尚未通过安全检查")
        if self.phase == "surface":
            if motion is None:
                return ScanDecision("incomplete", reason="当前位置缺少新鲜整臂安全检查收据")
            if self.surface_exit_reason:
                self._finish_surface()
                return ScanDecision("complete", reason=self.completion_reason)
            current_joints = self._joint_reading(motion)
        if self.active_view is not None:
            return self._view_decision()
        need = self.current_need
        predictor = self._predicted_boundary_gain if self.phase == "boundary" else lambda view, seen: self.view_score(view, seen, need)
        scored = [(predictor(view, observation), view) for view in candidates
                  if (self._view_available(view.key, motion) if self.phase == "surface"
                      else view.key not in self._used_view_keys)]
        informative = [(area, view) for area, view in scored if area > 1e-15]
        if not informative and self.phase == "boundary":
            informative = [(gain, view) for _, view in scored
                           if (gain := self._predicted_boundary_gain(view, observation, past_occluders=True)) > 1e-15]
        if not informative:
            if self.phase == "surface":
                # 本轮已重新预检但无可选视角；消费本次变化，避免每帧重做同一预检。
                for key, failure in self._failed_view_contexts.items():
                    if self._view_available(key, motion):
                        self._failed_view_contexts[key] = (
                            *failure[:4], (current_joints, self._obstacle_snapshot(failure[2])), failure[5])
                return ScanDecision("observe", reason="暂无未用且预计增加证据的安全视角，原地继续采集")
            return ScanDecision("incomplete", reason="没有可执行且预计增加" +
                                ("边缘" if self.phase == "boundary" else "台面") + "证据的安全视角")
        folded = [(area, view) for area, view in informative if view.kind.startswith("folded")]
        pool = folded if self.phase == "surface" and need.purpose in ('search_target', 'plan_grasp') and not self._folded_selected and folded else informative
        _, selected = max(pool, key=lambda item: item[0])
        self.active_view = ViewCandidate(selected.key, selected.kind, np.asarray(selected.joints).copy(),
                                         np.asarray(selected.camera_position).copy(), np.asarray(selected.camera_rotation).copy())
        if self.phase == "boundary":
            self._view_start_evidence = self._boundary_evidence()
            self._view_start_time = observation.timestamp
        else:
            if selected.key in self._failed_view_contexts:
                self.events.append("surface_view_retry")
            self._view_start_joints = current_joints
            self._folded_selected |= selected.kind.startswith("folded")
            self._view_start_area = self._search_known_area()
        return self._view_decision()

    def local_view_targets(self, *, limit=2):
        """边缘提供信息前沿的两侧视点；闭合后复用未知面积分块视点。"""
        if self.phase == "boundary" and self.edges and self.plane is not None:
            current = self.edges[-1]
            focus = current.anchor + (current.support_high + self.config.step) * current.direction
            camera = self.last_position if self.last_position is not None else focus + self.config.camera_height * self.plane.normal
            projected = camera - self.plane.normal * ((camera - self.plane.origin) @ self.plane.normal)
            middle = (focus + projected) * 0.5
            positions = [focus + self.config.inset * current.inward,
                         projected, projected + self.config.step * current.direction]
            positions.extend(middle + side * self.config.camera_height * current.inward for side in (0., -1., 1.))
            positions.extend(focus + side * self.config.camera_height * current.inward for side in (-1., 1.))
            return tuple({"key": f"boundary_{len(self.edges)}_{index}", "kind": "boundary",
                          "camera_position": point + self.config.camera_height * self.plane.normal,
                          "look_at": focus.copy()} for index, point in enumerate(positions))
        if self.grid is None:
            return ()
        if self.current_need.purpose == 'localize_target':
            return tuple(self.target_view_targets())
        ids = np.flatnonzero(self._search_cells() < 0)
        if not len(ids):
            return ()
        local = (self.grid.centers[ids] - self.grid.origin) @ self.grid.axes.T
        blocks = np.floor(local / 0.05).astype(int)
        unique, inverse = np.unique(blocks, axis=0, return_inverse=True)
        areas = np.bincount(inverse, weights=self.grid.areas[ids])
        targets = []
        for index in np.argsort(-areas, kind="stable")[:limit]:
            members = ids[inverse == index]
            center = np.average(self.grid.centers[members], axis=0, weights=self.grid.areas[members])
            for offset_index, offset in enumerate((0., -self.config.inset, self.config.inset)):
                key = f"surface_{unique[index, 0]}_{unique[index, 1]}_{offset_index}"
                if key not in self._used_view_keys:
                    targets.append({"key": key, "kind": "surface", "camera_position":
                                    center + self.config.camera_height * self.grid.normal + offset * self.grid.axes[0],
                                    "look_at": center.copy()})
        return tuple(targets)
