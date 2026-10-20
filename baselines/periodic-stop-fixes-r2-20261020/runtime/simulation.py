"""平台扫描运行入口；相机采集与受控运动的最小模拟桥接。"""

import argparse
import copy
from dataclasses import asdict, dataclass, replace
from itertools import combinations
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from observation import CameraFrame, Observation, ScanConfig, depth_to_points
from planning import (GraspPose, MotionResult, PlatformScan, PlanningExpired, PushStartPose, ScanDecision,
                      ViewCandidate, check_planning_deadline, route_obstacles)


FOLDED_ARM_DEGREES = (0., -90., 10., 92., 0.)  # 初始化与动作后返回共用；夹爪开合保持当前值。
FOLDED_NEAR_OFFSETS = ((-0.1, 0.1, -0.1), (0.1, -0.1, -0.1),
                       (0.0, -0.15, -0.15), (0.0, 0.15, -0.15))
IDEAL_CONTACT_ARMATURE = 1e4
# 夹垫允许的受力压缩及合爪终点的过盈量：力反馈在两侧达到接触阈值时即停合，此值只是可用余量。
GRASP_SQUEEZE = .0005
_POLYTOPE_TRIPLES = {n: np.array(list(combinations(range(n), 3))) for n in (8, 10)}


def _small_polytope_extrema(normals, limits, bounds, objectives, *, deadline=None):
    """有界三维截面一次求出全部极值；临界或病态问题沿用原线性规划。"""
    check_planning_deadline(deadline)
    a, b = np.asarray(normals, dtype=float), np.asarray(limits, dtype=float)
    axes = np.asarray(objectives, dtype=float)

    def original():
        from scipy.optimize import linprog
        result = []
        for axis in axes:
            pair = []
            for sign in (1., -1.):
                check_planning_deadline(deadline)
                answer = linprog(sign * axis, A_ub=a, b_ub=b, bounds=bounds, method="highs")
                check_planning_deadline(deadline)
                if not answer.success:
                    return None
                pair.append(float(axis @ answer.x))
            result.append(pair)
        return np.asarray(result)

    # 平移到局部坐标，避免世界位置与亚毫米误差相减损失精度。
    anchor = np.array([(lo + hi) * .5 if lo is not None and hi is not None else 0.
                       for lo, hi in bounds])
    extra_a, extra_b = [], []
    for index, (lo, hi) in enumerate(bounds):
        axis = np.eye(3)[index]
        if lo is not None:
            extra_a.append(-axis)
            extra_b.append(anchor[index] - lo)
        if hi is not None:
            extra_a.append(axis)
            extra_b.append(hi - anchor[index])
    planes, offsets = np.vstack((a, extra_a)), np.r_[b - a @ anchor, extra_b]
    triples = _POLYTOPE_TRIPLES.get(len(offsets))
    if triples is None or not np.all(np.isfinite(offsets)):
        return original()
    matrices = planes[triples]
    determinants = abs(np.linalg.det(matrices))
    # 精确平行的平面不形成顶点；接近平行但可能有用的组合不作近似判断。
    if np.any((determinants > 64 * np.finfo(float).eps) & (determinants <= 1e-10)):
        return original()
    independent = determinants > 1e-10
    try:
        vertices = np.linalg.solve(matrices[independent], offsets[triples[independent]][..., None])[..., 0]
    except np.linalg.LinAlgError:
        return original()
    violation = (vertices @ planes.T - offsets).max(axis=1)
    # HiGHS 的默认可行性容差会影响接触边界；此处不另行放宽或收紧它。
    if np.any((violation > 1e-10) & (violation <= 2e-7)):
        return original()
    vertices = vertices[violation <= 1e-10]
    if not len(vertices) or np.min(offsets - planes @ vertices.mean(axis=0)) <= 2e-7:
        return original()
    values = (vertices + anchor) @ axes.T
    check_planning_deadline(deadline)
    return np.column_stack((values.min(axis=0), values.max(axis=0)))


def _box_separation_lower_bound(model, data, first, second):
    """两个盒子在15条分离轴上的最大投影间隙；任何轴的间隙都不超过真实欧氏距离，相交时为非正。"""
    first_rotation = data.geom_xmat[first].reshape(3, 3)
    second_rotation = data.geom_xmat[second].reshape(3, 3)
    axes = np.vstack((first_rotation.T, second_rotation.T,
                      np.cross(first_rotation.T[:, None, :], second_rotation.T[None, :, :]).reshape(-1, 3)))
    lengths = np.linalg.norm(axes, axis=1)
    axes = axes[lengths > 1e-12] / lengths[lengths > 1e-12, None]
    gaps = (abs(axes @ (data.geom_xpos[first] - data.geom_xpos[second]))
            - abs(axes @ first_rotation) @ model.geom_size[first]
            - abs(axes @ second_rotation) @ model.geom_size[second])
    return float(gaps.max())


def _static_box_distance(model, data, geom, proxy):
    """静态姿态距离；盒-盒伪零时用分离轴间隙下界替换，非盒或真实接触保持原查询。"""
    value = float(mujoco.mj_geomDistance(model, data, geom, proxy, 1., None))
    if value == 0. and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
        value = max(value, _box_separation_lower_bound(model, data, geom, proxy))
    return value


def configure_arm_motion(model, *, arm_motion="dynamic"):
    """新模型只配置一次；高惯量近似使接触求解中的六关节也遵循规定运动。"""
    if arm_motion == "dynamic":
        return
    if arm_motion != "ideal":
        raise ValueError("机械臂运动模式必须为 dynamic 或 ideal")
    model.dof_armature[:6] += IDEAL_CONTACT_ARMATURE
    # 重建常量不能重置正在使用的折叠姿态、控制参考或环境状态。
    mujoco.mj_setConst(model, mujoco.MjData(model))


def step_arm(model, data, reference=None, *, arm_motion="dynamic"):
    """同一物理步入口：理想模式固定六关节参考，环境自由度仍由接触动力学积分。"""
    if arm_motion == "dynamic":
        mujoco.mj_step(model, data)
        return
    if arm_motion != "ideal":
        raise ValueError("机械臂运动模式必须为 dynamic 或 ideal")
    reference = np.array(data.qpos[:6] if reference is None else reference, dtype=float, copy=True)
    if reference.shape != (6,) or not np.all(np.isfinite(reference)):
        raise ValueError("理想轨迹需要六个有限关节参考值")
    velocity = (reference - data.qpos[:6]) / model.opt.timestep
    # 接触求解使用本步的规定速度；步后只校正机械臂，不改写任何环境位姿。
    data.qvel[:6] = velocity
    mujoco.mj_step(model, data)
    data.qpos[:6] = reference
    data.qvel[:6] = velocity
    data.qacc_warmstart[:6] = 0.
    mujoco.mj_forward(model, data)


@dataclass(frozen=True)
class ScanRun:
    status: str
    reason: str
    vertices: list
    edge_kinds: list
    events: list
    frames: int
    moves: int
    simulation_time: float
    belief: list
    plane: dict | None
    obstacles: list
    route_checks: dict
    safety_stops: int
    grid: dict | None = None
    coverage: float = 0.0
    stage: str = "boundary"
    boundary_frames: int = 0
    surface_frames: int = 0
    surface_views: list | None = None
    prescan_frames: int = 0
    prescan_views: list | None = None
    prescan_peak_keyframes: int = 0
    prescan_grid_confirmed: int = 0
    boundary_views: list | None = None
    surface_started_at: float | None = None
    coverage_90_at: float | None = None
    last_grid_gain_at: float | None = None
    surface_finished_at: float | None = None
    surface_exit_reason: str = ""
    target_grid: dict | None = None


def _target_grid_snapshot(planner):
    """与原平台图共用格号；搜索历史不能用作当前碰撞或抓取占用。"""
    cells = planner.target_cells
    if cells is None:
        return None
    return {"shape": list(planner.grid.shape), "resolution": float(planner.grid.resolution),
            "states": cells.tolist(), "counts": {name: int(np.count_nonzero(cells == value))
            for name, value in (("unobserved", -1), ("absent", 0), ("present", 1))}}


class Simulation:
    """不向观察或规划暴露模拟模型；机器人自身运动学和接触用于执行核对。"""

    # 停稳与2mm/s推动的关节跟踪误差包络（弧度），覆盖归档实测并留余量。
    # 接近路线也为中间停点留这一余量；扫描不使用，推动后还须核对包络。
    push_tracking_error = np.deg2rad((.055, .075, .04, .015, .0075, .0002))

    def __init__(self, scene: str | Path | None = None, *, capture_interval=ScanConfig().capture_interval,
                 obstacle_margin=ScanConfig().obstacle_margin, planning_only=False, arm_motion="dynamic"):
        if arm_motion not in ("dynamic", "ideal"):
            raise ValueError("机械臂运动模式必须为 dynamic 或 ideal")
        self.arm_motion = arm_motion
        self.push_tracking_error = (type(self).push_tracking_error.copy() if arm_motion == "dynamic"
                                    else np.full(6, 1e-7))  # 仅容纳原逆解的数值收敛误差；实体膨胀不变。
        if not np.isfinite(capture_interval) or capture_interval <= 0:
            raise ValueError("采集间隔必须是有限正数")
        self.capture_interval = float(capture_interval)
        if not np.isfinite(obstacle_margin) or obstacle_margin <= 0:
            raise ValueError("障碍余量必须是有限正数")
        self.obstacle_margin = float(obstacle_margin)
        self.next_capture_time = 0.0
        self._planning_deadline = None
        if planning_only:
            if scene is not None:
                raise ValueError("只计算的机器人不接受外层场景，只从自身模型和输入信念规划")
            own = mujoco.MjSpec.from_file(str(Path(__file__).with_name("so101_new_calib.xml")))
            own.worldbody.add_geom(name="planning_proxy", type=mujoco.mjtGeom.mjGEOM_BOX,
                                   size=[.001, .001, .001], contype=0, conaffinity=0)
            self.model = own.compile()
        else:
            self.model = (scene.compile() if isinstance(scene, mujoco.MjSpec)
                          else mujoco.MjModel.from_xml_path(str(scene or Path(__file__).with_name("scene.xml"))))
        if (self.model.nu != 6 or self.model.nq < 6
                or not np.array_equal(self.model.jnt_qposadr[:6], np.arange(6))
                or not np.array_equal(self.model.actuator_trnid[:, 0], np.arange(6))):
            raise ValueError("此桥接要求 SO101 六个关节和执行器在前，环境自由度不进入机器人接口")
        self.data = mujoco.MjData(self.model)
        self.scratch = mujoco.MjData(self.model)
        self.camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
        self.camera_body = int(self.model.cam_bodyid[self.camera_id])
        self.arm_joints = np.array([mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                                   for name in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")])
        self.qindices = self.model.jnt_qposadr[self.arm_joints]
        self.dofindices = self.model.jnt_dofadr[self.arm_joints]
        # 初始化为更紧的折叠姿态，减少前伸并保留平台与前方障碍的首帧视野。
        self.data.qpos[self.qindices] = np.deg2rad(FOLDED_ARM_DEGREES)
        self.data.ctrl[:] = self.joints
        base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        bodies = {base}
        for body in range(base + 1, self.model.nbody):
            if int(self.model.body_parentid[body]) in bodies:
                bodies.add(body)
        self.robot_geom = np.isin(self.model.geom_bodyid, list(bodies))
        # 独立距离模型：世界几何槽被完整改写为相机信念的临时盒子。
        # 距离查询只涉及自身几何与该盒子，不查询模拟场景里的物体真值。
        self.distance_model = copy.copy(self.model)
        self.distance_data = mujoco.MjData(self.distance_model)
        self.distance_proxy = int(np.flatnonzero(~self.robot_geom)[0])
        self.distance_model.geom_type[self.distance_proxy] = mujoco.mjtGeom.mjGEOM_BOX
        self.distance_model.geom_dataid[self.distance_proxy] = -1
        self.distance_model.geom_contype[:] = 0
        self.distance_model.geom_conaffinity[:] = 0
        self.markers = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                        for name in ("cam_body", "cam_lens")]
        # 复用现有机械臂碰撞分解，避免外观模型的大包围盒把空隙也封死。
        physical = self.robot_geom & ((self.model.geom_contype != 0) | (self.model.geom_conaffinity != 0))
        physical[self.markers] = True
        self.route_geoms = np.flatnonzero(physical)
        self.route_radius = []
        self.route_joint_mask = []
        for geom in self.route_geoms:
            ancestors = []
            body = int(self.model.geom_bodyid[geom])
            while body:
                ancestors.append(body)
                body = int(self.model.body_parentid[body])
            local = self.model.geom_aabb[geom]
            self.route_radius.append(sum(np.linalg.norm(self.model.body_pos[body]) for body in ancestors)
                                     + np.linalg.norm(self.model.geom_pos[geom])
                                     + np.linalg.norm(local[:3]) + np.linalg.norm(local[3:]))
            self.route_joint_mask.append(np.isin(self.model.jnt_bodyid[:6], ancestors))
        self.route_radius = np.asarray(self.route_radius)
        self.route_joint_mask = np.asarray(self.route_joint_mask)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = [1, 0, 1, 0, 0, 0]
        self.option.sitegroup[:] = 0
        mujoco.mj_forward(self.model, self.data)
        self.renderer = None
        if not planning_only:
            samples = self.model.vis.quality.offsamples
            try:
                self.model.vis.quality.offsamples = 0
                self.renderer = mujoco.Renderer(self.model, height=480, width=640)
            finally:
                self.model.vis.quality.offsamples = samples
        self.moves = 0
        self.active_goal = None
        self.active_path = None
        self._joint_reference = None
        self._push_start_anchor = None
        self.last_path_segment = 0
        self.active_retrace = False
        self.executed_routes = []  # 只保存自身关节轨迹，不保存点云或环境真值。
        self._fold_return_trace = [self.joints]  # 来路候选；信念变化后仍须重新验算。
        self.route_epoch = 0
        self.route_checks = {"clear": 0, "blocked": 0, "unknown": 0, "retraced": 0, "horizontal": 0}
        self.safety_stops = 0
        self.last_route_evidence = None
        self._push_trace = None
        self._push_contact_geoms = frozenset()
        self._release_contact = None
        self._motion_observer = None  # 规划层的自身运动回执，不传出环境自由度。
        configure_arm_motion(self.model, arm_motion=self.arm_motion)
        if self.arm_motion == "ideal":
            mujoco.mj_forward(self.model, self.data)

    def close(self):
        try:
            pool = getattr(self, "_planning_pool", None)
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
        finally:
            self._planning_pool = None
            try:
                affinity = getattr(self, "_planning_original_affinity", None)
                if affinity is not None:
                    os.sched_setaffinity(0, affinity)
                    self._planning_original_affinity = None
                for tid, previous in getattr(self, "_planning_original_thread_affinities", {}).items():
                    try:
                        os.sched_setaffinity(tid, previous)
                    except ProcessLookupError:
                        pass
                self._planning_original_thread_affinities = {}
            finally:
                renderer = getattr(self, "renderer", None)
                if renderer is not None:
                    renderer.close()
                    self.renderer = None

    def invalidate_routes(self):
        self.route_epoch += 1
        self.executed_routes.clear()
        self.active_retrace = False

    @property
    def joints(self):
        """公开接口只返回机器人六关节；可动环境的自由度不向规划层传播。"""
        return self.data.qpos[:6].copy()

    @property
    def joint_velocity(self):
        return self.data.qvel[:6].copy()

    @property
    def joint_control(self):
        return self.data.ctrl[:6].copy()

    def predict_push_motion(self, vertices, obstacles, path, pose, end, *, target=None):
        """只提供自身模型和候选关节路线给规划层的隔离信念预测。"""
        from belief_motion import BeliefMotion
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        world = BeliefMotion(vertices, obstacles, path[0], 0., target=target, arm_motion=self.arm_motion)
        duration = max(.3, (1.875 if self.arm_motion == "ideal" else 1.)
                       * np.linalg.norm(np.asarray(end) - pose.position) / .002)
        return world.rollout(path, duration, deadline=getattr(self, "_planning_deadline", None))

    @property
    def camera_position(self):
        return self.data.cam_xpos[self.camera_id].copy()

    @property
    def push_contact_depth(self):
        """固定爪指中段中心到外侧−X平面的厚度；不包含用户指定的预接触间隙。"""
        geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_finger_col")
        return float(self.model.geom_size[geom, 0])

    def push_contact_offset(self, rotation, direction):
        """固定爪指沿推向的首次接触点偏移；侧面倾斜时计入其边缘。"""
        geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_finger_col")
        components = np.asarray(rotation).T @ np.asarray(direction)
        signs = np.where(np.abs(components) > 1e-10, np.sign(components), 0.)
        return np.asarray(rotation) @ (self.model.geom_size[geom] * signs)

    @property
    def _gripper_contact_geoms(self):
        """推动及原路回撤共用的许可部件；不包括腕部、相机和手臂。"""
        if not hasattr(self, "_gripper_contact_ids"):
            names = ("fixed_pad_col", "fixed_root_col", "fixed_finger_col",
                     "moving_pad_col", "moving_root_col", "moving_finger_col")
            self._gripper_contact_ids = frozenset(
                geom for name in names
                if (geom := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)) >= 0
                and self.robot_geom[geom])
        return self._gripper_contact_ids

    def _push_contact_allowed(self, contact, expected):
        a, b = map(int, (contact.geom1, contact.geom2))
        return ((a in self._gripper_contact_geoms and b in expected)
                or (b in self._gripper_contact_geoms and a in expected))

    def push_contact_gap(self, pose, selected):
        """整夹爪沿直线到信念盒的首次接触间隙；使用自身定向盒而非世界包围盒。"""
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        key = tuple(np.r_[pose.position, pose.rotation.ravel(), pose.direction,
                          selected.possible_minimum, selected.possible_maximum,
                          float(selected.height_known), self.data.qpos[5]])
        cached = getattr(self, "_last_push_gap", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "fixed_finger_push")
        transform = pose.rotation @ self.data.site_xmat[site].reshape(3, 3).T
        low, high = selected.possible_minimum.copy(), selected.possible_maximum.copy()
        if not selected.height_known:
            high[2] = max(high[2], float(self.route_radius.max()))
        box_center, box_half = (low + high) * .5, (high - low) * .5
        gap = np.inf
        for geom in self._gripper_contact_geoms:
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            if self.model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX:
                raise ValueError("推动接触间隙要求夹爪碰撞几何为定向盒")
            rotation = transform @ self.data.geom_xmat[geom].reshape(3, 3)
            center = pose.position + transform @ (self.data.geom_xpos[geom] - self.data.site_xpos[site])
            # 定向盒与信念盒的15条分离轴，同时求每条轴允许的直线位移区间。
            axes = np.vstack((np.eye(3), rotation.T,
                              np.cross(rotation.T[:, None, :], np.eye(3)[None, :, :]).reshape(-1, 3)))
            lengths = np.linalg.norm(axes, axis=1)
            axes = axes[lengths > 1e-10] / lengths[lengths > 1e-10, None]
            radius = abs(axes @ rotation) @ self.model.geom_size[geom] + abs(axes) @ box_half
            offset, speed = axes @ (center - box_center), axes @ pose.direction
            moving = abs(speed) > 1e-10
            if np.any(abs(offset[~moving]) > radius[~moving] + 1e-10):
                continue
            first = (-radius[moving] - offset[moving]) / speed[moving]
            last = (radius[moving] - offset[moving]) / speed[moving]
            enter = max(0., float(np.minimum(first, last).max()))
            leave = float(np.maximum(first, last).min())
            if enter <= leave + 1e-10:
                gap = min(gap, enter)
        if not np.isfinite(gap):
            raise ValueError("夹爪沿该直线无法接触选定障碍信念")
        self._last_push_gap = key, gap
        return gap

    def _start_pose_clearance(self, q, vertices, obstacles, *, motion=None, pushing=None, grasping=None,
                              held_geometry=None, grasp_target=None, tracking_error=None):
        """整臂信念距离；路段变化与跟踪误差共用部件位移上界，默认不增加误差。"""
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        deviation = np.zeros_like(q) if motion is None else np.abs(motion)
        if tracking_error is not None:
            error = np.asarray(tracking_error, dtype=float)
            if error.shape != np.shape(q) or not np.all(np.isfinite(error)) or np.any(error < 0.):
                raise ValueError("关节跟踪误差上界必须与关节读数同形且为有限非负值")
            deviation = deviation + error
        swept = motion is not None or tracking_error is not None
        self._set_scratch(q)
        clearance = min((float(c.dist) for c in self.scratch.contact
                         if self.robot_geom[c.geom1] and self.robot_geom[c.geom2]), default=1.)
        self.distance_data.qpos[:6] = q
        self.distance_data.qvel[:] = 0.
        mujoco.mj_fwdPosition(self.distance_model, self.distance_data)
        points = np.asarray(vertices)
        low, high = points.min(axis=0), points.max(axis=0)
        low[2] = -float(self.route_radius.max())
        # 台面实体的规划碰撞盒向各方向膨胀1毫米，容纳微小执行偏差。
        boxes = [(low - .001, high + .001, None)]
        for item in obstacles:
            a, b = item.possible_minimum.copy(), item.possible_maximum.copy()
            if held_geometry is not None and item.identifier == held_geometry[0]:
                _, center, rotation, half, _ = held_geometry
                extent = abs(rotation) @ half
                a, b = center - extent, center + extent
            if not item.height_known:
                b[2] = max(b[2], float(self.route_radius.max()))
            # 障碍预留1mm执行偏差。夹持目标沿用真实尺寸与已有位置误差，避免吞掉开爪间隙。
            margin = 0. if item.identifier == grasp_target else .001
            boxes.append((a - margin, b + margin, item.identifier))
        self._gpu_candidate_boxes = [(a.copy(),b.copy()) for a,b,_ in boxes]
        indices = self.route_geoms
        bounds = self.model.geom_aabb[indices]
        rotations = self.distance_data.geom_xmat[indices].reshape(-1, 3, 3)
        centers = self.distance_data.geom_xpos[indices] + np.einsum("nij,nj->ni", rotations, bounds[:, :3])
        extents = np.einsum("nij,nj->ni", np.abs(rotations), bounds[:, 3:])
        travel = self.route_radius * (self.route_joint_mask @ deviation)
        def distance_between(model, data, first, second, limit=.001):
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            # 大查询半径会让部分凸网格对厚台面返回伪零；小半径仍给出可靠下界。
            value = float(mujoco.mj_geomDistance(model, data, int(first), int(second), limit, None))
            if value == 0. and model.geom_type[first] == model.geom_type[second] == mujoco.mjtGeom.mjGEOM_BOX:
                # 盒子伪零改用分离轴投影间隙下界；接触、相交仍沿用原查询。
                first_rotation = data.geom_xmat[first].reshape(3, 3)
                second_rotation = data.geom_xmat[second].reshape(3, 3)
                axes = np.vstack((first_rotation.T, second_rotation.T,
                    np.cross(first_rotation.T[:, None, :], second_rotation.T[None, :, :]).reshape(-1, 3)))
                lengths = np.linalg.norm(axes, axis=1)
                axes = axes[lengths > 1e-12] / lengths[lengths > 1e-12, None]
                gaps = (abs(axes @ (data.geom_xpos[first] - data.geom_xpos[second]))
                        - abs(axes @ first_rotation) @ model.geom_size[first]
                        - abs(axes @ second_rotation) @ model.geom_size[second])
                lower_bound = float(gaps.max())
                if lower_bound > 0.:
                    return min(limit, lower_bound)
            while value == 0. and limit > 1e-6:
                check_planning_deadline(getattr(self, "_planning_deadline", None))
                limit = max(1e-6, min(limit * .5, .001))
                value = float(mujoco.mj_geomDistance(model, data, int(first), int(second), limit, None))
            return value
        proxy = self.distance_proxy
        for a, b, identifier in boxes:
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            carried = held_geometry is not None and identifier == held_geometry[0]
            self.distance_model.geom_size[proxy] = (held_geometry[3] if carried else
                                                    np.maximum((b - a) * .5, 1e-9))
            self.distance_model.geom_rbound[proxy] = np.linalg.norm(self.distance_model.geom_size[proxy])
            self.distance_data.geom_xpos[proxy] = held_geometry[1] if carried else (a + b) * .5
            self.distance_data.geom_xmat[proxy] = (held_geometry[2] if carried else np.eye(3)).ravel()
            distances = np.maximum(a - (centers + extents), centers - extents - b).max(axis=1)
            allowed = (np.isin(indices, tuple(self._gripper_contact_geoms))
                       if identifier is not None and identifier == pushing else np.zeros(len(indices), dtype=bool))
            if identifier is not None and identifier == grasping:
                allowed |= np.isin(indices, [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                                            for name in ("fixed_pad_col", "moving_pad_col")])
            distances[allowed] = np.inf
            sweep = travel + held_geometry[4] if carried else travel
            for i in np.flatnonzero(distances <= sweep):
                check_planning_deadline(getattr(self, "_planning_deadline", None))
                distances[i] = (_static_box_distance(self.distance_model, self.distance_data, int(indices[i]), proxy)
                                if not swept else
                                distance_between(self.distance_model, self.distance_data, indices[i], proxy,
                                                 sweep[i] + 2e-6))
            if carried and identifier == grasping:
                # 持物盒按合爪过盈放大且合爪终点按最大过盈计；手指盒对持物只允许不超过 GRASP_SQUEEZE 的重叠。
                fingers = np.isin(indices, [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                                            for name in ("fixed_finger_col", "moving_finger_col")])
                distances[fingers] += GRASP_SQUEEZE
            clearance = min(clearance, float((distances - sweep).min()))
        if swept:
            if not hasattr(self, "_route_self_pairs"):
                explicit = {tuple(sorted((int(a), int(b)))) for a, b in
                            zip(self.model.pair_geom1, self.model.pair_geom2)}
                excluded = set(map(int, self.model.exclude_signature))
                pairs = []
                for i, first in enumerate(indices):
                    check_planning_deadline(getattr(self, "_planning_deadline", None))
                    for j in range(i + 1, len(indices)):
                        second = indices[j]
                        a, b = map(int, self.model.geom_bodyid[[first, second]])
                        wa, wb = map(int, self.model.body_weldid[[a, b]])
                        signature = (min(a, b) << 16) + max(a, b)
                        if signature in excluded:
                            continue
                        if tuple(sorted((int(first), int(second)))) not in explicit:
                            parent_filter = not (self.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT))
                            if wa == wb or (parent_filter and wa and wb and (
                                    wa == self.model.body_weldid[self.model.body_parentid[wb]] or
                                    wb == self.model.body_weldid[self.model.body_parentid[wa]])):
                                continue
                            if not (self.model.geom_contype[first] & self.model.geom_conaffinity[second] or
                                    self.model.geom_contype[second] & self.model.geom_conaffinity[first]):
                                continue
                        pairs.append((i, j))
                self._route_self_pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
            if len(self._route_self_pairs):
                i, j = self._route_self_pairs.T
                # 两部件共同上游的关节只作刚体变换，不改变它们的相对间距。
                relative = self.route_joint_mask[i] ^ self.route_joint_mask[j]
                bound = (self.route_radius[i] + self.route_radius[j]) * (relative @ deviation)
                distances = np.maximum(centers[i] - extents[i] - centers[j] - extents[j],
                                       centers[j] - extents[j] - centers[i] - extents[i]).max(axis=1)
                for k in np.flatnonzero(distances <= bound):
                    check_planning_deadline(getattr(self, "_planning_deadline", None))
                    distances[k] = distance_between(self.model, self.scratch, indices[i[k]], indices[j[k]],
                                                    bound[k] + 2e-6)
                clearance = min(clearance, float((distances - bound).min()))
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        return clearance

    def solve_push_start(self, selected, direction, gap, vertices, obstacles, *, travel=0.):
        """复用同一组静态候选，返回最靠近面中点且满足指定行程的起姿。"""
        direction = np.asarray(direction, dtype=float)
        for _, start, q in self._push_start_candidates(selected, direction, gap, vertices, obstacles):
            actual_travel = self.push_contact_gap(start, selected) + max(0., travel - gap) if travel else 0.
            if travel and self._push_cartesian_path(start, start.position + actual_travel * direction, start=q) is None:
                continue
            self._set_scratch(q)
            return start
        return None

    def _push_start_candidates(self, selected, direction, gap, vertices, obstacles, *, above=None, seed_indices=None):
        """一次求出当前信念下的静态候选；长度搜索只在本轮规划内复用。"""
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        from scipy.optimize import minimize
        from scipy.stats import qmc
        direction = np.asarray(direction, dtype=float)
        site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "fixed_finger_push")
        axis = int(np.argmax(np.abs(direction)))
        tangent_axes = [i for i in range(3) if i != axis]
        center = (selected.possible_minimum + selected.possible_maximum) * .5
        center[axis] = (selected.possible_minimum if direction[axis] > 0
                        else selected.possible_maximum)[axis]
        fixed = self.joints
        limits = self.model.jnt_range[self.arm_joints]
        tracking = float(np.sum(self.push_tracking_error[self.qindices]))
        # 受力面预留姿态变化；爪尖允许水平至朝下，沿途倾角另按实际路线验收。
        reserve = PushStartPose.START_ANGLE_RESERVE + tracking
        pan = -np.arctan2(center[1], center[0])
        seeds = [fixed[self.qindices].copy()]
        for elbow in (-.8, .8):
            for wrist in (-.8, .8):
                for roll in (-1.4, 1.4):
                    seeds.append(np.array([pan, -.575, elbow, wrist, roll]))
        seeds.extend(qmc.scale(qmc.Sobol(5, scramble=True, seed=1).random_base2(4)[:15],
                               limits[:, 0] + 1e-6, limits[:, 1] - 1e-6))
        from gpu_backend import available, request, audit
        if available():
            self._start_pose_clearance(fixed,vertices,obstacles,tracking_error=self.push_tracking_error)
            geom = mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,'fixed_finger_col')
            levels = list(dict.fromkeys([float(center[2]),
                *[float(np.clip(np.min(np.asarray(vertices)[:,2])+height,
                    selected.possible_minimum[2]+.002,selected.possible_maximum[2]-.002))
                  for height in (.025,.045,.065)]]))
            lateral = next(i for i in tangent_axes if i!=2)
            points = []
            for height in levels:
                for fraction in (0.,-.25,.25):
                    point = center.copy();point[2]=height
                    point[lateral] += fraction*(selected.possible_maximum[lateral]-selected.possible_minimum[lateral])
                    points.append(point-(gap+self.model.geom_size[geom,0])*direction)
            tick = time.monotonic()
            answer = request(dict(kind='ik',boxes=self._gpu_candidate_boxes,points=points,
                                  direction=direction),getattr(self,'_planning_deadline',None))
            gpu_seeds = answer['seeds']
            audit(kind='gpu_start_seeds',seeds=len(gpu_seeds),points=len(points),
                  seconds=time.monotonic()-tick,cache_hit=answer['cache_hit'])
            if gpu_seeds:
                seeds = gpu_seeds[:16] + seeds
        if seed_indices is None:
            chosen = list(enumerate(seeds))
        else:
            requested = tuple(seed_indices)
            if any(isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
                   for index in requested):
                raise ValueError("初值批次必须使用原列表的整数索引")
            chosen = [(index, seeds[index]) for index in dict.fromkeys(requested) if 0 <= index < len(seeds)]
        last = {}
        aligned = False
        def pose(x):
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            if "x" not in last or not np.array_equal(last["x"], x):
                q = fixed.copy()
                q[self.qindices] = x
                self._set_scratch(q)
                rotation = self.scratch.site_xmat[site].reshape(3, 3).copy()
                position = self.scratch.site_xpos[site].copy()
                contact = position + self.push_contact_offset(rotation, direction)
                last.update(x=np.array(x, copy=True), q=q, rotation=rotation, position=position, contact=contact)
            return last
        def objective(x):
            delta = pose(x)["contact"] + gap * direction - center
            value = float(delta @ delta) * 1e4 + 1e-3 * (1. - pose(x)["rotation"][2, 2])
            if aligned:
                value += 1e4 * float(np.sum((pose(x)['position'][:2] - above[:2]) ** 2))
            return value
        def equality(x):
            value = pose(x)
            return np.array([100 * ((value["contact"] - center) @ direction + gap)])
        def inequality(x):
            value = pose(x)
            point = value["contact"] + gap * direction
            checks = np.r_[(-value["rotation"][:, 0]) @ direction - np.cos(PushStartPose.FACE_ANGLE_LIMIT - reserve),
                         value["rotation"][2, 2] - np.sin(tip_reserve),
                         100 * (point[tangent_axes] - selected.possible_minimum[tangent_axes]),
                         100 * (selected.possible_maximum[tangent_axes] - point[tangent_axes]),
                         100 * (self._start_pose_clearance(value["q"], vertices, obstacles,
                                                           tracking_error=self.push_tracking_error) - 1e-6)]
            if aligned:
                checks = np.r_[checks, 100 * (.001 - abs(value['position'][:2] - above[:2]))]
            return checks
        candidates = []
        aligned_side = above is not None and (center - above) @ direction > gap
        attempts = ([(True, seed) for index, seed in chosen if index < 8] if aligned_side else []) + [
            (False, seed) for _, seed in chosen]
        for aligned, seed in attempts:
            try:
                # 保留原初值的已可行解；失败时再扩大到接近水平的倾角范围。
                for tip_reserve in (reserve, tracking):
                    check_planning_deadline(getattr(self, "_planning_deadline", None))
                    answer = minimize(objective, np.clip(seed, limits[:, 0] + 1e-8, limits[:, 1] - 1e-8),
                                      method="SLSQP", bounds=limits,
                                      constraints=({"type": "eq", "fun": equality}, {"type": "ineq", "fun": inequality}),
                                      options={"maxiter": 130, "ftol": 1e-10})
                    if np.max(np.abs(equality(answer.x))) <= 1e-6 and np.min(inequality(answer.x)) >= -1e-9:
                        break
                if np.max(np.abs(equality(answer.x))) > 1e-6 or np.min(inequality(answer.x)) < -1e-9:
                    continue
                value = pose(answer.x)
                start = PushStartPose(value["position"], direction, value["rotation"])
                candidate_q = value["q"].copy()
                score = objective(answer.x) - (100. if aligned else 0.)
                candidates.append((score, start, candidate_q))
            except PlanningExpired:
                # 只保留完整静态验收过的结果，当前未验完的求解不进入候选池。
                if not candidates:
                    raise
                break
        return sorted(candidates, key=lambda item: item[0])

    def _push_start_joints(self, pose):
        """执行器只从三字段命令求关节目标，不要求规划器发送关节路径。"""
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        anchor = self._push_start_anchor
        if anchor is not None and all(np.array_equal(value, saved) for value, saved in
                                      zip((pose.position, pose.direction, pose.rotation), anchor[:3])):
            return anchor[3].copy()
        from scipy.optimize import least_squares
        fixed = self.joints
        limits = self.model.jnt_range[self.arm_joints]
        site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "fixed_finger_push")
        def residual(x):
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            q = fixed.copy()
            q[self.qindices] = x
            self._set_scratch(q)
            quat = np.empty(4)
            actual = self.scratch.site_xmat[site].reshape(3, 3)
            mujoco.mju_mat2Quat(quat, (pose.rotation @ actual.T).ravel())
            return np.r_[100 * (self.scratch.site_xpos[site] - pose.position), 2 * quat[1:]]
        pan = -np.arctan2(pose.position[1], pose.position[0])
        seeds = [fixed[self.qindices]] + [np.array([pan, -.575, elbow, 1.3, roll])
                 for elbow in (-.8, .8) for roll in (-np.pi / 2, np.pi / 2)]
        for seed in seeds:
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            answer = least_squares(residual, np.clip(seed, limits[:, 0] + 1e-8, limits[:, 1] - 1e-8),
                                   bounds=limits.T, max_nfev=180,
                                   ftol=1e-10, gtol=1e-10, xtol=1e-10)
            if np.max(np.abs(residual(answer.x))) <= 1e-6 and not self._contact(self.scratch, self_only=True, tolerance=0.):
                q = fixed.copy()
                q[self.qindices] = answer.x
                return q
        return None

    def _push_start_path(self, goal, clearance, *, seed=0, max_iterations=2000, seconds=30., tracking_error=None, gpu=False):
        """先验同步直连，再用单一 RRT-Connect；每条边自适应核对整臂连续运动。"""
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        start = self.joints
        limits = self.model.jnt_range[self.arm_joints]
        deadline = time.monotonic() + seconds
        cache = {}
        tracking = {} if tracking_error is None else {"tracking_error": tracking_error}
        def distance(q):
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            key = q.tobytes()
            if key not in cache:
                cache[key] = float(clearance(q, motion=np.zeros_like(q), **tracking))
                check_planning_deadline(getattr(self, "_planning_deadline", None))
            return cache[key]
        def clear(a, b, depth=0):
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            if time.monotonic() >= deadline:
                return False
            middle = (a + b) * .5
            value = distance(middle)
            if not np.isfinite(value) or value <= 1e-9:
                return False
            proof = float(clearance(middle, motion=(b - a) * .5, **tracking))
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            if np.isfinite(proof) and proof > 1e-9:
                return True
            if depth >= 18:
                return False
            return clear(a, middle, depth + 1) and clear(middle, b, depth + 1)
        if any(not np.isfinite(distance(q)) or distance(q) <= 1e-9 for q in (start, goal)):
            return None
        if clear(start, goal):
            return np.array([start, goal])
        if gpu and max_iterations:
            from gpu_backend import available, request, audit
            if available():
                for extra in (0.,.002):
                    check_planning_deadline(getattr(self,'_planning_deadline',None))
                    if time.monotonic()>=deadline:break
                    tick = time.monotonic()
                    answer = request(dict(kind='path',boxes=self._gpu_candidate_boxes,
                        start=start,goal=goal,extra_margin=extra),
                        min(deadline,getattr(self,'_planning_deadline',None) or np.inf))
                    path = answer['path']
                    valid = False
                    if path is not None and path.ndim==2 and path.shape[1]==len(start) and np.all(np.isfinite(path)):
                        path[:,self.qindices] = np.clip(path[:,self.qindices],limits[:,0],limits[:,1])
                        if np.array_equal(path[0],start) and np.array_equal(path[-1],goal):
                            valid = all(clear(a,b) for a,b in zip(path[:-1],path[1:]))
                    if valid:
                        shortened = [path[0]];index = 0
                        while index<len(path)-1:
                            if time.monotonic()>=deadline:
                                shortened.extend(path[index+1:]);break
                            last = len(path)-1
                            choices = list(dict.fromkeys([last,(index+last)//2,
                                *[min(last,index+step) for step in (32,16,8,4,2,1)]]))
                            next_index = next((i for i in choices if i>index and clear(path[index],path[i])),index+1)
                            shortened.append(path[next_index]);index = next_index
                        path = np.asarray(shortened)
                    audit(kind='gpu_approach_candidate',found=path is not None,validated=valid,
                          extra_margin=extra,seconds=time.monotonic()-tick,
                          compute_seconds=answer['compute_seconds'],cache_hit=answer['cache_hit'],
                          path_points=0 if path is None else len(path))
                    if valid:return path
                audit(kind='cpu_approach_fallback')
        rng = np.random.default_rng(seed)
        nodes_a, parents_a = [start], [-1]
        nodes_b, parents_b = [goal.copy()], [-1]
        from_start = True
        def extend(nodes, parents, target):
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            index = int(np.argmin([np.linalg.norm((q - target)[self.qindices]) for q in nodes]))
            delta = target - nodes[index]
            length = np.linalg.norm(delta[self.qindices])
            if length < 1e-12:
                return index, True
            # 预接触终点间隙很小；受阻时缩短扩展，避免固定大步使目标树无法生长。
            for subdivision in range(8):
                check_planning_deadline(getattr(self, "_planning_deadline", None))
                step = .25 / (2 ** subdivision)
                candidate = nodes[index] + min(1., step / length) * delta
                if clear(nodes[index], candidate):
                    nodes.append(candidate)
                    parents.append(index)
                    return len(nodes) - 1, length <= step
            return None, False
        def trace(nodes, parents, index):
            path = []
            while index != -1:
                path.append(nodes[index])
                index = parents[index]
            return path[::-1]
        for _ in range(max_iterations):
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            if time.monotonic() >= deadline:
                break
            sample = start.copy()
            sample[self.qindices] = rng.uniform(limits[:, 0], limits[:, 1])
            index_a, _ = extend(nodes_a, parents_a, sample)
            if index_a is not None:
                while time.monotonic() < deadline:
                    check_planning_deadline(getattr(self, "_planning_deadline", None))
                    index_b, reached = extend(nodes_b, parents_b, nodes_a[index_a])
                    if index_b is None:
                        break
                    if reached:
                        a = trace(nodes_a, parents_a, index_a)
                        b = trace(nodes_b, parents_b, index_b)
                        path = a + b[::-1][1:] if from_start else b + a[::-1][1:]
                        return np.array(path)
            nodes_a, nodes_b = nodes_b, nodes_a
            parents_a, parents_b = parents_b, parents_a
            from_start = not from_start
        return None

    def move_push_start(self, pose: PushStartPose, *, clearance, on_frame=None):
        """三字段动作不变；信念检查回调独立传入，路径只在执行器内部求解。"""
        self._push_start_anchor = None
        goal = self._push_start_joints(pose)
        if goal is None:
            return MotionResult("unreachable", self.camera_position, "初始推动姿态未求得合格关节解")
        path = self._push_start_path(goal, clearance, seconds=60., tracking_error=self.push_tracking_error, gpu=True)
        if path is None:
            return MotionResult("unreachable", self.camera_position, "本轮未找到整臂无碰撞的到达路线",
                                joints=self.joints)
        observation_paused = False
        pause_reason = None
        def hold_reference(reference):
            # 证明围绕原指令展开；当前实测偏差不能再平移一次误差包络。
            return (np.all(abs(self.joints - reference) <= self.push_tracking_error)
                    and clearance(reference, motion=np.zeros(6),
                                  tracking_error=self.push_tracking_error) > 1e-9)
        def process_frame(frame, motion):
            nonlocal observation_paused, pause_reason
            signal = on_frame(frame, motion)
            if signal or self.active_goal is None:
                return signal
            reference = self._joint_reference
            if (reference is None or not np.all(np.isfinite(self.joints))
                    or not np.all(np.isfinite(reference))
                    or np.any(abs(self.joints - reference) > self.push_tracking_error)):
                pause_reason = "接近推动起点时实际关节误差超出原指令包络"
            # 控制器仍跟踪原指令折线；实测偏差只验是否在包络内，不能再次平移包络。
            remaining = (None if reference is None else
                         np.vstack((reference, self.active_path[self.last_path_segment + 1:])))
            if pause_reason is None and not self._clear_joint_path(remaining, lambda q, **kw:
                    clearance(q, tracking_error=self.push_tracking_error, **kw)):
                pause_reason = "最新信念下剩余指令路线未通过整臂避碰检查"
            if pause_reason is not None:
                observation_paused = True
                self.last_route_evidence = None
                return "blocked"
            return None
        result = MotionResult("reached", self.camera_position, joints=self.joints)
        try:
            for index, waypoint in enumerate(path[1:], 1):
                # 从实际读数重新验算下一段；各段由原控制器停稳，避免折线转弯切角。
                if self._push_start_path(waypoint, clearance, max_iterations=0,
                                         tracking_error=self.push_tracking_error) is None:
                    return MotionResult("unreachable", self.camera_position, "实际停稳姿态到下一路点的路线未通过检查",
                                        joints=self.joints)
                self.active_goal = goal.copy()
                self.active_path = np.vstack((self.joints, path[index:]))
                result = self._move_joints(waypoint, process_frame if on_frame is not None else None,
                                           record=False, contact_tolerance=0., hold_reference=hold_reference)
                if result.status != "reached":
                    return replace(result, status="observation_paused" if observation_paused and result.status == "blocked"
                                   else result.status,
                                   reason=pause_reason if observation_paused and result.status == "blocked" else result.reason,
                                   joints=self.joints)
        finally:
            self.active_goal = self.active_path = None
            self._joint_reference = None
        reason = self._push_start_error(pose, goal, clearance=clearance)
        if reason:
            return MotionResult("blocked", self.camera_position, reason, joints=self.joints)
        # 只交接成功验收的名义关节解；命令与数组均由执行器独立持有。
        self._push_start_anchor = tuple(value.copy() for value in
                                       (pose.position, pose.direction, pose.rotation, goal))
        return replace(result, joints=self.joints)

    def _push_start_error(self, pose, goal, *, clearance=None):
        """推动交接只接受实际读数；通用控制器的宽松到达标记不足以放行。"""
        q = self.joints
        if not np.all(np.isfinite(q)) or np.any(abs(q - goal) > self.push_tracking_error):
            return "实际起姿关节误差超出推动规划包络"
        self._set_scratch(q)
        site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "fixed_finger_push")
        rotation = self.scratch.site_xmat[site].reshape(3, 3)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, (pose.rotation @ rotation.T).ravel())
        if (np.linalg.norm(self.scratch.site_xpos[site] - pose.position) > .001
                or 2 * np.arccos(np.clip(abs(quat[0]), 0., 1.)) > PushStartPose.ROTATION_TOLERANCE
                or rotation[2, 2] < -1e-8
                or (-rotation[:, 0]) @ pose.direction < np.cos(PushStartPose.FACE_ANGLE_LIMIT) - 1e-8):
            return "实际起姿夹爪位置或姿态未通过验收"
        if clearance is not None:
            value = clearance(q, motion=np.zeros_like(q))
            if not np.isfinite(value) or value <= 1e-9:
                return "实际起姿的整臂间距未通过验收"
        return ""

    def grasp_reference(self, q, *, jaw_angle=None):
        """指定开合角下的真实两夹垫中点；逆解参考角与输出开合角须一致。"""
        value = np.array(q, dtype=float, copy=True)
        if jaw_angle is not None:
            value[5] = jaw_angle
        self._set_scratch(value)
        fixed, moving, tcp = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
                              for name in ("fixed_pad", "moving_pad", "tcp")]
        return ((self.scratch.site_xpos[fixed] + self.scratch.site_xpos[moving]) / 2,
                self.scratch.site_xmat[tcp].reshape(3, 3).copy())

    def _grasp_angle(self, width):
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        if not hasattr(self, "_grasp_gap_curve"):
            fixed, moving = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                             for name in ("fixed_pad_col", "moving_pad_col")]
            angles = np.linspace(-.05, .5, 111)
            gaps = []
            for angle in angles:
                check_planning_deadline(getattr(self, "_planning_deadline", None))
                q = self.joints
                q[5] = angle
                self._set_scratch(q)
                a, b = (self.scratch.geom_xmat[i].reshape(3, 3) for i in (fixed, moving))
                axis = a[:, 0]
                gaps.append((self.scratch.geom_xpos[moving] - self.scratch.geom_xpos[fixed]) @ axis
                            - self.model.geom_size[fixed, 0] - self.model.geom_size[moving] @ abs(b.T @ axis))
            self._grasp_gap_curve = np.array(gaps), angles
        gaps, angles = self._grasp_gap_curve
        if not gaps[0] <= width <= gaps[-1]:
            raise ValueError("夹持宽度超过现有夹爪范围")
        return float(np.interp(width, gaps, angles))

    def _grasp_patch_interval(self, target, rotation, origin):
        """有限夹垫截过已知立方体的爪轴区间；统一用于宽度和触觉就位。"""
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        fixed = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_pad_col")
        half = self.model.geom_size[fixed]
        axes = target.rotation.T @ rotation
        offset = target.rotation.T @ (np.asarray(origin) - target.center)
        limits = np.r_[np.full(3, target.side / 2) - offset,
                       np.full(3, target.side / 2) + offset]
        bounds = [(None, None), (-half[1], half[1]), (-half[2], half[2])]
        interval = _small_polytope_extrema(np.r_[axes, -axes], limits, bounds, [[1., 0., 0.]],
                                         deadline=getattr(self, "_planning_deadline", None))
        if interval is None:
            raise ValueError("有限夹垫与目标信念没有相交截面")
        return interval[0]

    def _seat_grasp(self, q, target):
        """双侧夹持后的自身几何约束；只修正合爪轴上的就位，不读取物体位姿。"""
        _, rotation = self.grasp_reference(q)
        fixed = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_pad_col")
        point = self.scratch.geom_xpos[fixed].copy()
        pad_rotation = self.scratch.geom_xmat[fixed].reshape(3, 3).copy()
        axis = pad_rotation[:, 0]
        face = point + self.model.geom_size[fixed, 0] * axis
        first = self._grasp_patch_interval(target, pad_rotation, face)[0]
        center = target.center - first * axis
        bounds = self.grasp_contact_bounds(q, target)
        error = target.error_xyz if bounds is None else np.maximum(center - bounds[0], bounds[1] - center)
        self._grasp_attachment = (target.identifier, rotation.T @ (center - point),
                                  rotation.T @ target.rotation, abs(target.rotation.T) @ error)
        return center

    def grasp_contact_bounds(self, q, target):
        """有限夹垫与目标盒的分离约束，只收缩原观测中心误差范围。"""
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        self._set_scratch(q)
        normals, limits = [], []
        for name in ("fixed_pad_col", "moving_pad_col"):
            geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            rotation = self.scratch.geom_xmat[geom].reshape(3, 3)
            # 两个有限盒子的15条分离轴，包含夹垫边缘，避免把内面无限延伸。
            axes = np.vstack((rotation.T, target.rotation.T,
                              np.cross(rotation.T[:, None, :],
                                       target.rotation.T[None, :, :]).reshape(-1, 3)))
            lengths = np.linalg.norm(axes, axis=1)
            axes = axes[lengths > 1e-12] / lengths[lengths > 1e-12, None]
            delta = target.center - self.scratch.geom_xpos[geom]
            axes *= np.where(axes @ delta >= 0., 1., -1.)[:, None]
            extent = (abs(axes @ rotation) @ self.model.geom_size[geom]
                      + target.side / 2 * abs(axes @ target.rotation).sum(axis=1))
            selected = int(np.argmax(axes @ delta - extent))
            normal = axes[selected]
            normals.append(-normal)
            # 夹垫允许受力压缩 GRASP_SQUEEZE；手指、台面及其他实体的检查不变。
            limits.append(-float(normal @ self.scratch.geom_xpos[geom]) - extent[selected] + GRASP_SQUEEZE)
        bounds = list(zip(target.center - target.error_xyz, target.center + target.error_xyz))
        interval = _small_polytope_extrema(normals, limits, bounds, np.eye(3),
                                         deadline=getattr(self, "_planning_deadline", None))
        return None if interval is None else (interval[:, 0], interval[:, 1])

    def grasp_geometry(self, q, pose, target):
        """持物几何与固定夹垫共用参考；力反馈开合不会虚构目标平移。"""
        point, rotation = self.grasp_reference(q)
        attached = getattr(self, "_grasp_attachment", None)
        if attached is not None and attached[0] == target.identifier:
            fixed = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_pad_col")
            return self.scratch.geom_xpos[fixed] + rotation @ attached[1], rotation @ attached[2]
        change = rotation @ pose.rotation.T
        return point + change @ (target.center - pose.position), change @ target.rotation

    def grasp_pose_candidates(self, target):
        """有界自身运动学搜索，先向下，再允许斜向下；不查环境位置真值。"""
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        from scipy.optimize import least_squares
        from scipy.stats import qmc
        limits = self.model.jnt_range[self.arm_joints]
        fixed = self.joints
        pan = -np.arctan2(target.center[1], target.center[0])
        seeds = [fixed[:5], np.array([pan, 0., .3, 1.24, .25])]
        seeds.extend(np.array([pan, shoulder, elbow, wrist, roll])
                     for shoulder, elbow, wrist in ((-.5, .8, .8), (.7, -.8, 1.2)) for roll in (-1.4, 0., 1.4))
        seeds.extend(qmc.scale(qmc.Sobol(5, scramble=True, seed=0).random_base2(3),
                               limits[:, 0] + 1e-7, limits[:, 1] - 1e-7))
        found = []
        self._grasp_goal_seeds = {}
        for desired_axis in (target.rotation[:, 0], target.rotation[:, 1]):
            def residual(x):
                check_planning_deadline(getattr(self, "_planning_deadline", None))
                q = fixed.copy()
                q[:5] = x
                _, rotation = self.grasp_reference(q)
                wanted = target.center + .001 * target.rotation[:, 2]
                interval = self._grasp_patch_interval(target, rotation, wanted)
                width = interval[1] - interval[0]
                q[5] = self._grasp_angle(width)
                point, rotation = self.grasp_reference(q)
                return np.r_[1000 * (point - wanted), 8 * rotation[:2, 2],
                             2 * np.cross(rotation[:, 0], desired_axis), 10 * max(0., .25 - rotation[2, 2])]
            for seed in seeds:
                check_planning_deadline(getattr(self, "_planning_deadline", None))
                answer = least_squares(residual, np.clip(seed, limits[:, 0] + 1e-7, limits[:, 1] - 1e-7),
                                       bounds=limits.T, max_nfev=100, ftol=1e-8, xtol=1e-8, gtol=1e-8)
                error = residual(answer.x)
                q = fixed.copy()
                q[:5] = answer.x
                _, rotation = self.grasp_reference(q)
                wanted = target.center + .001 * target.rotation[:, 2]
                interval = self._grasp_patch_interval(target, rotation, wanted)
                q[5] = self._grasp_angle(interval[1] - interval[0])
                point, rotation = self.grasp_reference(q)
                if np.linalg.norm(error[:3]) > .6 or rotation[2, 2] <= .25:
                    continue
                if any(np.max(abs(q - previous[2])) < .005 for previous in found):
                    continue
                pose = GraspPose(point.copy(), rotation.copy())
                key = tuple(np.r_[pose.position, pose.rotation.ravel()])
                self._grasp_goal_seeds[key] = q.copy()
                found.append((1. - rotation[2, 2], pose, q.copy()))
        return tuple(item[1] for item in sorted(found, key=lambda item: item[0]))

    def _grasp_ik(self, point, rotation, seed, *, reference_angle, jaw_angle, rotation_tolerance=.04):
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        from scipy.optimize import least_squares
        limits = self.model.jnt_range[self.arm_joints]
        quat = np.empty(4)
        def residual(x):
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            q = np.array(seed, copy=True)
            q[:5] = x
            position, actual = self.grasp_reference(q, jaw_angle=reference_angle)
            mujoco.mju_mat2Quat(quat, (rotation @ actual.T).ravel())
            if quat[0] < 0:
                quat[:] *= -1
            return np.r_[1000 * (position - point), 2 * quat[1:]]
        result = least_squares(residual, np.clip(seed[:5], limits[:, 0] + 1e-8, limits[:, 1] - 1e-8),
                               bounds=limits.T, max_nfev=100, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        error = residual(result.x)
        q = np.array(seed, copy=True)
        q[:5], q[5] = result.x, jaw_angle
        _, actual = self.grasp_reference(q, jaw_angle=reference_angle)
        angle = 2 * np.arctan2(np.linalg.norm(quat[1:]), abs(quat[0]))
        return q if np.linalg.norm(error[:3]) < .3 and actual[2, 2] > .25 and angle < rotation_tolerance else None

    def _grasp_line(self, start, end, *, reference_angle):
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        point, rotation = self.grasp_reference(start, jaw_angle=reference_angle)
        distance = np.linalg.norm(end - point)
        path = [start.copy()]
        for fraction in np.linspace(0., 1., max(2, int(np.ceil(distance / .001)) + 1))[1:]:
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            q = self._grasp_ik(point + fraction * (end - point), rotation, path[-1],
                               reference_angle=reference_angle, jaw_angle=start[5], rotation_tolerance=.35)
            if q is None:
                return None
            path.append(q)
        return np.array(path)

    def _fixed_face_offset(self, q, angle):
        """指定开合角下，固定夹垫内面相对两夹垫中点沿固定爪法向的距离（夹爪自身几何）。"""
        value = np.array(q, dtype=float, copy=True)
        value[5] = angle
        point, _ = self.grasp_reference(value)
        fixed = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_pad_col")
        axis = self.scratch.geom_xmat[fixed].reshape(3, 3)[:, 0].copy()
        face = self.scratch.geom_xpos[fixed] + self.model.geom_size[fixed, 0] * axis
        return float((face - point) @ axis), axis

    def _grasp_close_path(self, start, pose, jaw_angle, anchor=None):
        """合爪时同步移动手臂。anchor 为空时保持夹垫中点不变；
        anchor=(目标夹垫截面区间, 推入量, 开始贴靠的间隙) 时，先把固定夹垫移到目标近侧面再推入并保持，
        动爪只在接近名义闭合角时才接触目标，避免动爪指身先于夹垫接触。"""
        path = [start.copy()]
        if anchor is not None:
            interval, push, contact_gap = anchor
            start_offset, axis = self._fixed_face_offset(start, start[5])
            sign = 1. if axis @ pose.rotation[:, 0] >= 0. else -1.
            # 区间沿抓取位姿 x 轴；换算到固定爪法向上的目标近侧面，再推入 push。
            face_goal = (interval[0] if sign > 0. else -interval[1]) + push
            gaps, angles = self._grasp_gap_curve
            start_gap = float(np.interp(start[5], angles, gaps))
        for angle in np.linspace(start[5], jaw_angle, max(2, int(np.ceil(abs(start[5] - jaw_angle) / .005)) + 1))[1:]:
            position = pose.position
            if anchor is not None:
                gap = float(np.interp(angle, angles, gaps))
                # 间隙从开爪值减到 contact_gap 期间，固定内面线性移向 face_goal；之后保持不动。
                fraction = 1. if gap <= contact_gap else (start_gap - gap) / max(start_gap - contact_gap, 1e-12)
                face = start_offset + min(1., max(0., fraction)) * (face_goal - start_offset)
                offset, _ = self._fixed_face_offset(path[-1], angle)
                position = pose.position + sign * (face - offset) * pose.rotation[:, 0]
            q = self._grasp_ik(position, pose.rotation, path[-1],
                               reference_angle=angle, jaw_angle=angle, rotation_tolerance=.04)
            if q is None:
                return None
            path.append(q)
        return np.array(path)

    @staticmethod
    def _grasp_path_clear(path, clearance, *, carrying=False, contact=False, jaw_range=None):
        if path is None or len(path) == 0:
            return False
        if len(path) == 1:
            return clearance(path[0], motion=np.zeros(6), carrying=carrying, contact=contact) > 1e-9
        def clear(a, b, jaws=None, depth=0):
            middle = (a + b) / 2
            motion = abs(b - a) / 2
            if jaws is not None:
                middle[5], motion[5] = sum(jaws) / 2, (jaws[1] - jaws[0]) / 2
            static = clearance(middle, motion=np.zeros(6), carrying=carrying, contact=contact)
            if not np.isfinite(static) or static <= 1e-9:
                return False
            proof = clearance(middle, motion=motion, carrying=carrying, contact=contact)
            if np.isfinite(proof) and proof > 1e-9:
                return True
            if depth >= 18:
                return False
            if jaws is not None and motion[5] >= np.max(motion[:5]):
                mid = sum(jaws) / 2
                return clear(a, b, (jaws[0], mid), depth + 1) and clear(a, b, (mid, jaws[1]), depth + 1)
            return clear(a, (a + b) / 2, jaws, depth + 1) and clear((a + b) / 2, b, jaws, depth + 1)
        return all(clear(a, b, jaw_range) for a, b in zip(path[:-1], path[1:]))

    def grasp_space_bounds(self, paths, pose, target):
        """完整抓取四段的整臂三维扫过盒；不读取环境实体真值。"""
        lows, highs = [], []
        indices, bounds = self.route_geoms, self.model.geom_aabb[self.route_geoms]
        for name, path, carrying, _ in paths:
            pairs = list(zip(path[:-1], path[1:])) or [(path[0], path[0])]
            for start, end in pairs:
                points = np.linspace(start, end, max(2, int(np.ceil(np.max(abs(end - start)) / .02)) + 1))
                for a, b in zip(points[:-1], points[1:]):
                    q, motion = (a + b) / 2, abs(b - a) / 2
                    self._set_scratch(q)
                    rotation = self.scratch.geom_xmat[indices].reshape(-1, 3, 3)
                    center = self.scratch.geom_xpos[indices] + np.einsum('nij,nj->ni', rotation, bounds[:, :3])
                    extent = np.einsum('nij,nj->ni', abs(rotation), bounds[:, 3:])
                    travel = self.route_radius * (self.route_joint_mask @ motion) + .001
                    lows.extend(center - extent - travel[:, None])
                    highs.extend(center + extent + travel[:, None])
                    if carrying:
                        center, rotation = self.grasp_geometry(q, pose, target)
                        attachment = getattr(self, "_grasp_attachment", None)
                        error = (attachment[3] if attachment is not None and attachment[0] == target.identifier
                                 and len(attachment) > 3 else abs(target.rotation.T) @ target.error_xyz)
                        extent = abs(rotation) @ (np.full(3, target.side / 2)
                                                  + error)
                        travel = (self.route_radius.max() + target.side) * float(motion[:5].sum())
                        lows.append(center - extent - travel)
                        highs.append(center + extent + travel)
        return np.asarray(lows), np.asarray(highs)

    def preview_grasp(self, pose, end, target, *, clearance):
        """只读完整预检；私有关节轨迹不成为规划到执行的第四项命令。"""
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        end = np.asarray(end, dtype=float)
        if end.shape != (3,) or not np.all(np.isfinite(end)) or end[2] <= pose.position[2]:
            raise ValueError("抓取抬升终点必须是向上的有限XYZ")
        key = tuple(np.r_[pose.position, pose.rotation.ravel()])
        goal = getattr(self, "_grasp_goal_seeds", {}).get(key)
        try:
            interval = self._grasp_patch_interval(target, pose.rotation, pose.position)
            width = interval[1] - interval[0]
            reference = self._grasp_angle(width)
        except ValueError as error:
            return MotionResult("unreachable", self.camera_position, str(error))
        if goal is None:
            goal = self._grasp_ik(pose.position, pose.rotation, self.joints,
                                  reference_angle=reference, jaw_angle=reference, rotation_tolerance=.04)
        if goal is None:
            return MotionResult("unreachable", self.camera_position, "抓取位姿未求得关节解")
        uncertainty = float(abs(pose.rotation[:, 0]) @ target.error_xyz)
        try:
            opening = self._grasp_angle(width + .006 + 2 * uncertainty)
        except ValueError as error:
            return MotionResult("unreachable", self.camera_position, str(error))
        opened = self._grasp_ik(pose.position, pose.rotation, goal,
                                reference_angle=opening, jaw_angle=opening)
        if opened is None:
            return MotionResult("unreachable", self.camera_position, "实际开爪位姿未求得关节解")
        up = self._grasp_line(opened, pose.position + np.array([0., 0., .04]), reference_angle=opening)
        if up is None:
            return MotionResult("unreachable", self.camera_position, "抓取上方接入线无法求解")
        descent = up[::-1].copy()
        approach = self._push_start_path(descent[0], lambda q, **kw: clearance(q, **kw), seconds=3.)
        # 按夹垫间距的 GRASP_SQUEEZE 过盈余量换算闭合角，不能用固定角度替代距离。
        # 固定夹垫先贴靠并推入不超过沿闭爪轴的定位误差（与 grasp_contact_bounds 的可行中心范围一致），
        # 剩余间隙到 2mm 前完成贴靠；动爪在近名义角接触，指身不会先于夹垫碰到目标。
        close = self._grasp_close_path(opened, pose, self._grasp_angle(width - GRASP_SQUEEZE),
                                       anchor=(interval, uncertainty, width + .002))
        if close is None:
            return MotionResult("unreachable", self.camera_position, "保持实际夹垫中点的合爪路线无法求解")
        goal = close[-1].copy()
        try:
            seated = self._seat_grasp(goal, target)
        except ValueError as error:
            return MotionResult("blocked", self.camera_position, str(error))
        point, _ = self.grasp_reference(goal)
        lift = self._grasp_line(goal, end - (seated - point), reference_angle=reference)
        for name, path, carrying in (("接入", approach, False), ("下降", descent, False),
                                      ("夹爪闭合", close, False), ("携带目标抬升", lift, True)):
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            if not self._grasp_path_clear(path, clearance, carrying=carrying,
                                          contact=name in ("夹爪闭合", "携带目标抬升")):
                return MotionResult("blocked", self.camera_position, f"{name}完整路线未通过整臂与实体检查")
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        self._prepared_grasp = dict(pose=pose, end=end.copy(), target=target, approach=approach,
                                    descent=descent, close=close, reference=reference, lift=lift,
                                    attachment=copy.deepcopy(self._grasp_attachment))
        return MotionResult("clear", self.camera_position, "接入、开合与携带目标路线均通过预检")

    def move_grasp(self, pose, end, target, *, clearance, on_frame=None, on_event=None):
        """三项动作命令；慢合爪、接触力限载、抬升和保持完全由执行器负责。"""
        result = self.preview_grasp(pose, end, target, clearance=clearance)
        if result.status != "clear":
            return result
        prepared = self._prepared_grasp
        pad_ids = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                   for name in ("fixed_pad_col", "moving_pad_col")}
        entity = None
        hold_completed = False
        reference = prepared["reference"]
        self.grasp_report = {"stages": [], "maximum_contact_force": 0., "same_entity_hold_seconds": 0.}
        def event(name):
            self.grasp_report["stages"].append({"stage": name, "time": float(self.data.time)})
            if on_event is not None:
                on_event(name)
        def allowed(contact):
            nonlocal entity
            pair = (int(contact.geom1), int(contact.geom2))
            own = next((geom for geom in pair if geom in pad_ids), None)
            if own is None:
                return False
            other = pair[1] if own == pair[0] else pair[0]
            if self.robot_geom[other]:
                return False
            rotation = self.data.geom_xmat[own].reshape(3, 3)
            local = rotation.T @ (contact.pos - self.data.geom_xpos[own])
            sign = 1. if mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, own) == "fixed_pad_col" else -1.
            normal = contact.frame[:3] * (1. if pair[0] == own else -1.)
            if (abs(local[0] - sign * self.model.geom_size[own, 0]) > .0007
                    or np.any(abs(local[1:]) > self.model.geom_size[own, 1:] + .0004)
                    or normal @ (sign * rotation[:, 0]) < .7
                    or contact.pos[2] < target.minimum[2] + .003):
                return False
            if entity is None:
                if np.any(contact.pos < target.minimum - .003) or np.any(contact.pos > target.maximum + .003):
                    return False
                entity = other  # 自身触觉提供的实体句柄，不查询该实体的真值位姿。
            return other == entity
        def forces():
            values = {geom: 0. for geom in pad_ids}
            if entity is not None:
                force = np.empty(6)
                for index, contact in enumerate(self.data.contact):
                    pair = (int(contact.geom1), int(contact.geom2))
                    if entity not in pair:
                        continue
                    own = pair[1] if pair[0] == entity else pair[0]
                    if own in values:
                        mujoco.mj_contactForce(self.model, self.data, index, force)
                        values[own] += max(0., float(force[0]))
            self.grasp_report["maximum_contact_force"] = max(self.grasp_report["maximum_contact_force"], max(values.values()))
            return tuple(values.values())
        dt = self.model.opt.timestep
        command = prepared["descent"][-1, 5]
        control_bounds = [prepared["close"][-1, 5], command]
        gaps, angles = self._grasp_gap_curve
        fine_start = self._grasp_angle(float(np.interp(reference, angles, gaps)) + .0005)
        fine_closing = False
        def grip_control():
            nonlocal command, fine_closing
            left, right = forces()
            # 单侧接触只说明目标偏离夹垫中点，慢合会在截止前耗尽时间；双侧接触或接近名义接触角才转慢合。
            fine_closing = fine_closing or min(left, right) > .02 or command <= fine_start
            if max(left, right) > 3.:
                command += .05 * dt
            elif min(left, right) < .15:
                # 接近预计接触面或已有触觉接触时慢合爪，减少反复冲击。
                command -= (.005 if fine_closing else .08) * dt
            command = float(np.clip(command, *control_bounds))
            return command
        original_force = self.model.actuator_forcerange[5].copy()
        try:
            event("grasp_approach")
            for waypoint in prepared["approach"][1:]:
                result = self._move_joints(waypoint, on_frame, record=False, contact_tolerance=0.)
                if result.status != "reached":
                    return result
            event("grasp_descend")
            result = self._move_joints(prepared["descent"][-1], on_frame,
                                       waypoints=prepared["descent"][1:], record=False, contact_tolerance=0.)
            if result.status != "reached":
                return result
            event("grasp_close")
            self._release_contact = allowed
            self.model.actuator_forcerange[5] = [-.15, .15]
            stable, deadline = 0., self.data.time + 4.
            arm = self.joints.copy()
            while self.data.time < deadline and stable < .15:
                # 反馈开合角与已验算合爪路线共用参数，避免固定爪停在张开时的位置。
                jaw = grip_control()
                arm[:5] = [np.interp(jaw, prepared["close"][::-1, 5],
                                     prepared["close"][::-1, joint]) for joint in range(5)]
                self.data.ctrl[:] = arm
                self.data.ctrl[5] = jaw
                self._step(self.data.ctrl)
                reason = self._contact(self.data, tolerance=0.)
                if reason:
                    self.safety_stops += 1
                    return MotionResult("collision", self.camera_position, reason)
                stable = stable + dt if min(forces()) > .05 else 0.
                self._sample(on_frame)
            if stable < .15:
                return MotionResult("grasp_failed", self.camera_position, "未建立同一实体的双侧夹持")
            # 力反馈后的实际开合角重新求解并预检；不沿名义闭合角直接起抬。
            actual = self.joints
            point, rotation = self.grasp_reference(actual)
            try:
                seated = self._seat_grasp(actual, target)
            except ValueError as error:
                return MotionResult("blocked", self.camera_position, str(error))
            carried_end = np.asarray(end) - (seated - point)
            lift = self._grasp_line(actual, carried_end, reference_angle=actual[5])
            control_bounds[:] = [max(prepared["close"][-1, 5], actual[5] - .002), actual[5] + .002]
            if not self._grasp_path_clear(lift, clearance, carrying=True, contact=True, jaw_range=tuple(control_bounds)):
                return MotionResult("blocked", self.camera_position, "实际夹持姿态的抬升路线未通过重新预检")
            event("grasp_lift")
            self.model.actuator_forcerange[5] = [-.10, .10]
            result = self._move_joints(lift[-1], on_frame, waypoints=lift[1:], record=False,
                                       contact_tolerance=0., grip_control=grip_control)
            if result.status != "reached":
                return result
            event("grasp_hold")
            hold_started = float(self.data.time)
            deadline, stable = hold_started + 1., 0.
            arm = self.joints.copy()
            while self.data.time < deadline:
                self.data.ctrl[:] = arm
                self.data.ctrl[5] = grip_control()
                self._step(self.data.ctrl)
                if self._contact(self.data, tolerance=0.):
                    self.safety_stops += 1
                    return MotionResult("collision", self.camera_position, "夹持保持期间发生非计划接触")
                stable = stable + dt if min(forces()) > .03 else 0.
                self._sample(on_frame)
            hold_completed = True
            self.grasp_report.update(same_entity_hold_seconds=stable, tactile_entity=entity,
                                     hold_seconds=float(self.data.time) - hold_started,
                                     outcome_verification="external_lift_and_position_stability")
            return MotionResult("reached", self.camera_position, "抬升及一秒保持动作已完成", joints=self.joints)
        finally:
            held = entity is not None and (hold_completed or min(forces()) > .03)
            self.model.actuator_forcerange[5] = [-.10, .10] if held else original_force
            self.data.ctrl[:5] = self.joints[:5]
            self.data.ctrl[5] = command if held else self.joints[5]
            self._held_entity = entity if held else None
            self._release_contact = allowed if held else None
            if not held:
                self._grasp_attachment = None

    def _push_cartesian_path(self, pose, end, *, start=None, prefix=None):
        """直线关节序列；前缀须同起点及当前≤.5mm采样格点，仍逐点核对原门限。"""
        self._push_line_failure = None
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        from scipy.optimize import least_squares
        end = np.asarray(end, dtype=float)
        if end.shape != (3,) or not np.all(np.isfinite(end)):
            raise ValueError("推动终点必须为有限XYZ，单位米")
        delta = end - pose.position
        length = float(delta @ pose.direction)
        if length <= 0. or np.linalg.norm(delta - length * pose.direction) > 1e-9:
            raise ValueError("推动终点必须在起点的正向水平直线上，单位米")
        site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "fixed_finger_push")
        q = self.joints if start is None else np.array(start, dtype=float, copy=True)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            raise ValueError("推动起点需要有限的六关节读数")
        self._set_scratch(q)
        quat = np.empty(4)
        rotation = self.scratch.site_xmat[site].reshape(3, 3)
        def allowed(rotation):
            return (rotation[2, 2] >= -1e-8
                    and (-rotation[:, 0]) @ pose.direction >= np.cos(PushStartPose.FACE_ANGLE_LIMIT) - 1e-8)
        mujoco.mju_mat2Quat(quat, (pose.rotation @ rotation.T).ravel())
        if (np.linalg.norm(self.scratch.site_xpos[site] - pose.position) > .001
                or 2 * np.arccos(np.clip(abs(quat[0]), 0., 1.)) > PushStartPose.ROTATION_TOLERANCE
                or not allowed(rotation)):
            self._push_line_failure = 0.
            return None
        limits = self.model.jnt_range[self.arm_joints]
        fractions = np.linspace(0., 1., max(2, int(np.ceil(length / .0005)) + 1))
        path = [q.copy()]
        if prefix is not None:
            previous = np.array(prefix, dtype=float, copy=True)
            if (previous.ndim != 2 or previous.shape[1:] != (6,) or not 1 <= len(previous) <= len(fractions)
                    or not np.all(np.isfinite(previous)) or not np.array_equal(previous[0], q)
                    or not np.array_equal(previous[:, 5], np.full(len(previous), q[5]))
                    or np.any(previous[:, self.qindices] < limits[:, 0])
                    or np.any(previous[:, self.qindices] > limits[:, 1])):
                raise ValueError("推动前缀必须同起点、同开合角且关节有限合法")
            for index, candidate in enumerate(previous[1:], 1):
                check_planning_deadline(getattr(self, "_planning_deadline", None))
                self._set_scratch(candidate)
                rotation = self.scratch.site_xmat[site].reshape(3, 3)
                mujoco.mju_mat2Quat(quat, (pose.rotation @ rotation.T).ravel())
                angle = 2 * np.arctan2(np.linalg.norm(quat[1:]), abs(quat[0]))
                if (np.linalg.norm(self.scratch.site_xpos[site] - (pose.position + fractions[index] * delta)) > .00005
                        or angle > PushStartPose.ROTATION_TOLERANCE or not allowed(rotation)):
                    raise ValueError("推动前缀与当前直线采样或原姿态门限不匹配")
            path = [value.copy() for value in previous]
            q = path[-1].copy()
        for fraction in fractions[len(path):]:
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            target = pose.position + fraction * delta
            fixed = q.copy()
            def residual(x):
                check_planning_deadline(getattr(self, "_planning_deadline", None))
                candidate = fixed.copy()
                candidate[self.qindices] = x
                self._set_scratch(candidate)
                mujoco.mju_mat2Quat(quat, (pose.rotation @ self.scratch.site_xmat[site].reshape(3, 3).T).ravel())
                return np.r_[100 * (self.scratch.site_xpos[site] - target), 2 * quat[1:]]
            answer = least_squares(residual, np.clip(q[self.qindices], limits[:, 0] + 1e-9, limits[:, 1] - 1e-9),
                                   bounds=limits.T, max_nfev=100, ftol=1e-10, gtol=1e-10, xtol=1e-10)
            error = residual(answer.x)
            angle = 2 * np.arctan2(np.linalg.norm(quat[1:]), abs(quat[0]))
            if (np.linalg.norm(error[:3]) > .005 or angle > PushStartPose.ROTATION_TOLERANCE
                    or not allowed(self.scratch.site_xmat[site].reshape(3, 3))):
                self._push_line_failure = float(fraction * length)
                return None
            q = fixed.copy()
            q[self.qindices] = answer.x
            path.append(q)
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        return np.array(path)

    def _push_posture_clear(self, path, direction):
        """复用连续证明，把关节误差包络计入朝向限值；执行门限保持原值。"""
        path = np.asarray(path, dtype=float)
        if path.ndim != 2 or path.shape[1:] != (6,) or len(path) < 2 or not np.all(np.isfinite(path)):
            return False
        site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'fixed_finger_push')
        tracking = float(np.sum(self.push_tracking_error[self.qindices]))
        self._set_scratch(path[0])
        initial = self.scratch.site_xmat[site].reshape(3, 3).copy()
        def margin(q, *, motion):
            self._set_scratch(q)
            rotation = self.scratch.site_xmat[site].reshape(3, 3)
            face = np.arccos(np.clip((-rotation[:, 0]) @ direction, -1., 1.))
            tip = np.arccos(np.clip(rotation[2, 2], -1., 1.))
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, (initial @ rotation.T).ravel())
            change = 2 * np.arctan2(np.linalg.norm(quat[1:]), abs(quat[0]))
            # 串联转动关节的总转角变化不超过各关节变化绝对值之和。
            bound = tracking + float(np.sum(abs(motion[self.qindices])))
            return min(PushStartPose.FACE_ANGLE_LIMIT - face, np.pi / 2 - tip,
                       PushStartPose.ROTATION_TOLERANCE - change) - bound
        return self._clear_joint_path(path, margin)

    def move_push(self, pose, end, selected, *, clearance, on_step=None, on_start=None):
        """三项输入为起姿、终点、选中障碍；直线控制及关节求解由执行层负责。

        clearance 是规划层的完整路线验算上下文，按预测物体位移更新选中盒子，
        仅许可整个夹爪与选中障碍接触。全部启动检查通过后通知 on_start，
        随后正式推动不中断，终点保持；on_start 是内部交接，不增加命令字段。
        """
        # 与规划预检使用同一名义起姿；实际偏差由同一关节误差包络覆盖。
        # 不把带跟踪偏差的实际起姿改成另一条名义路线，再重复扣除误差余量。
        goal = self._push_start_joints(pose)
        self._push_start_anchor = None  # 每次推动只消费一次，失败或改命令均不沿用。
        if goal is None:
            return MotionResult("unreachable", self.camera_position, "初始推动姿态未求得合格关节解", joints=self.joints)
        reason = self._push_start_error(pose, goal)
        if reason:
            return MotionResult("blocked", self.camera_position, reason, joints=self.joints)
        path = self._push_cartesian_path(pose, end, start=goal)
        if path is None:
            return MotionResult("unreachable", self.camera_position, "整条直线无法保持推动姿态", joints=self.joints)
        def clear(a, b, fa, fb, depth=0):
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            mid = (a + b) * .5
            distance = clearance(mid, (fa + fb) * .5, motion=(b - a) * .5, interval=(fa, fb))
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            if np.isfinite(distance) and distance > 1e-9:
                return True
            if depth >= 16:
                return False
            return (clear(a, mid, fa, (fa + fb) * .5, depth + 1)
                    and clear(mid, b, (fa + fb) * .5, fb, depth + 1))
        for i, (a, b) in enumerate(zip(path[:-1], path[1:])):
            if not clear(a, b, i / (len(path) - 1), (i + 1) / (len(path) - 1)):
                return MotionResult("blocked", self.camera_position, "固定姿态推动路线的整臂预检受阻", joints=self.joints)
        site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "fixed_finger_push")
        # 仅用于执行后的接触核对；不用于生成路线或推动参数。
        colors = self.model.geom_rgba[:, :3].copy()
        colors -= colors.min(axis=1)[:, None]
        colors /= np.maximum(colors.max(axis=1)[:, None], 1e-9)
        matches = np.flatnonzero(~self.robot_geom & (np.linalg.norm(colors - selected.color, axis=1) < .08))
        expected = set()
        for geom in matches:
            local = self.model.geom_aabb[geom]
            rotation = self.data.geom_xmat[geom].reshape(3, 3)
            center = self.data.geom_xpos[geom] + rotation @ local[:3]
            extent = abs(rotation) @ local[3:]
            if np.all(center + extent >= selected.possible_minimum - .003) and np.all(center - extent <= selected.possible_maximum + .003):
                expected.add(int(geom))
        delta = np.asarray(end) - pose.position
        # 五次平滑曲线的最大斜率为1.875；将推动峰值限制在2mm/s。
        duration = max(.3, 1.875 * np.linalg.norm(delta) / .002)
        steps = int(np.ceil(duration / self.model.opt.timestep))
        violations, error_position, error_angle, wrong_posture = set(), 0., 0., False
        tracking_peak = np.zeros(6)
        trace = [self.joints]
        if on_start is not None:
            on_start(self)
        self._push_trace = None
        self._push_contact_geoms = frozenset(expected)
        self.moves += 1
        for step in range(steps + 501):
            fraction = min(1., (step + 1) / steps)
            eased = fraction ** 3 * (10 - 15 * fraction + 6 * fraction ** 2)
            index = min(int(eased * (len(path) - 1)), len(path) - 2)
            within = eased * (len(path) - 1) - index
            self.data.ctrl[:] = path[index] + within * (path[index + 1] - path[index])
            self._step(self.data.ctrl)
            mujoco.mj_forward(self.model, self.data)
            if self._motion_observer is not None:
                self._motion_observer(self)
            tracking_peak = np.maximum(tracking_peak, abs(self.joints - self.data.ctrl))
            if np.max(np.abs(self.joints - trace[-1])) >= .001:
                trace.append(self.joints)
            rotation = self.data.site_xmat[site].reshape(3, 3)
            wrong_posture |= (rotation[2, 2] < -1e-8
                              or (-rotation[:, 0]) @ pose.direction < np.cos(PushStartPose.FACE_ANGLE_LIMIT) - 1e-8)
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, (pose.rotation @ rotation.T).ravel())
            error_angle = max(error_angle, 2 * np.arccos(np.clip(abs(quat[0]), 0., 1.)))
            error_position = max(error_position, np.linalg.norm(self.data.site_xpos[site] - (pose.position + eased * delta)))
            for contact in self.data.contact:
                if contact.dist > 0. or not (self.robot_geom[contact.geom1] or self.robot_geom[contact.geom2]):
                    continue
                own, other = (contact.geom1, contact.geom2) if self.robot_geom[contact.geom1] else (contact.geom2, contact.geom1)
                if not self._push_contact_allowed(contact, expected):
                    violations.add("/".join(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or str(g)
                                            for g in (own, other)))
            if on_step is not None:
                on_step(self)
        # 不自动撤离，不在正式推动中增加接触中止；越界将本次执行标记失败。
        reason = []
        if violations:
            reason.append("非许可接触：" + ",".join(sorted(violations)))
        if error_position > .001:
            reason.append(f"位置误差 {error_position * 1000:.3f}毫米")
        if error_angle > PushStartPose.ROTATION_TOLERANCE:
            reason.append(f"姿态误差 {np.rad2deg(error_angle):.3f}度")
        if wrong_posture:
            reason.append("爪尖朝上或受力面偏离推向超过15度")
        if np.any(tracking_peak > self.push_tracking_error):
            reason.append("关节跟踪误差超出规划包络：" +
                          ",".join(f"{value:.4f}" for value in np.rad2deg(tracking_peak)) + "度")
        trace.append(self.joints)
        if not reason:
            self._push_trace = np.array(trace, copy=True)
        return MotionResult("failed" if reason else "reached", self.camera_position, "；".join(reason), joints=self.joints)

    def retract_push(self, *, clearance, on_frame=None):
        """先重验原推动来路；受阻或途中信念变化时复用整臂搜索回到起点。"""
        trace = self._push_trace
        if trace is None or np.max(np.abs(self.joints - trace[-1])) > .015:
            return MotionResult("unreachable", self.camera_position, "没有与当前终点匹配的成功推动轨迹", joints=self.joints)
        goal = trace[0].copy()
        path = np.vstack((self.joints, trace[-2::-1]))
        deadline = time.monotonic() + 30.
        rerouted = False
        def releasing(contact):
            return self._push_contact_allowed(contact, self._push_contact_geoms)
        self._release_contact = releasing
        try:
            for attempt in range(3):
                if path is None or not self._clear_joint_path(path, clearance):
                    seconds = deadline - time.monotonic()
                    path = None if seconds <= 0. else self._push_start_path(goal, clearance, seconds=seconds)
                    rerouted = True
                    if path is None or not self._clear_joint_path(path, clearance):
                        return MotionResult("blocked", self.camera_position, "新信念下未找到回到推动起点的整臂安全路线", joints=self.joints)
                self.active_goal, self.active_path = goal.copy(), path.copy()
                result = self._move_joints(goal, on_frame, waypoints=path[1:], record=False,
                                           contact_tolerance=0.)
                if result.status not in ("blocked", "unknown") or attempt == 2:
                    break
                # 仅观测暂停可重规划；真实碰撞和控制失败保留原停止结果。
                path = None
        finally:
            self.active_goal = self.active_path = None
            self._release_contact = None
        if result.status == "reached":
            self._push_trace = None
            if rerouted:
                result = replace(result, reason="原回撤路线受阻，已沿替代安全路线返回推动起点")
        return replace(result, joints=self.joints)

    def _clear_joint_path(self, path, clearance):
        """完整关节折线的连续距离证明；同一守卫用于回撤及途中剩余路线。"""
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        def clear(a, b, depth=0):
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            value = clearance((a + b) * .5, motion=(b - a) * .5)
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            if np.isfinite(value) and value > 1e-9:
                return True
            if depth >= 18:
                return False
            middle = (a + b) * .5
            return clear(a, middle, depth + 1) and clear(middle, b, depth + 1)
        return all(clear(a, b) for a, b in zip(path[:-1], path[1:]))

    def move_folded(self, *, plane_center, clearance, on_frame=None, goal_check=None):
        """原折叠位置优先；需接回观察时，也尝试侧转的同一折叠姿态。"""
        center = np.asarray(plane_center, dtype=float)
        if center.shape != (3,) or not np.all(np.isfinite(center)):
            raise ValueError("折叠返回需要平台信念中心")
        folded = self.joints
        folded[self.qindices] = np.deg2rad(FOLDED_ARM_DEGREES)
        offsets = (0.,) if goal_check is None else (0., 10., -10., 20., -20., 30., -30., 45., -45., 60., -60., 90., -90.)
        deadline = time.monotonic() + 30.
        for offset in offsets:
            goal = folded.copy()
            goal[0] += np.deg2rad(offset)
            if (not self.model.jnt_range[0, 0] <= goal[0] <= self.model.jnt_range[0, 1]
                    or (goal_check is not None and not goal_check(goal))):
                continue
            path = np.array([self.joints, goal])
            if not self._clear_joint_path(path, clearance):
                path = np.vstack((self.joints, self._fold_return_trace[::-1], goal))
                path[:, 5] = goal[5]  # 返回只改变臂轴；按当前开合重新检查来路。
                keep = np.r_[True, np.max(abs(np.diff(path, axis=0)), axis=1) > 1e-10]
                path = path[keep]
                if len(path) < 2:
                    path = np.array([self.joints, goal])
                if not self._clear_joint_path(path, clearance):
                    seconds = deadline - time.monotonic()
                    path = None if seconds <= 0. else self._push_start_path(goal, clearance, seconds=seconds)
            if path is None or not self._clear_joint_path(path, clearance):
                continue
            self.active_goal, self.active_path = goal.copy(), path.copy()
            try:
                result = self._move_joints(goal, on_frame, waypoints=path[1:], contact_tolerance=0.)
            finally:
                self.active_goal = self.active_path = None
            if result.status != "reached":
                return replace(result, joints=self.joints)
            if goal_check is None or goal_check(self.joints):
                self._fold_return_trace = [self.joints]
                return replace(result, joints=self.joints,
                               reason="" if offset == 0. else "已返回通过观察安全检查的侧转折叠姿态")
        return MotionResult("blocked", self.camera_position, "新信念下未找到可继续观察的折叠返回路线" if goal_check is not None
                            else "新信念下未找到返回折叠姿态的整臂安全路线", joints=self.joints)

    def capture(self):
        if self.renderer is None:
            raise RuntimeError("只计算的机器人没有相机渲染器")
        # 每次采集前刷新积分后的实际位姿；深度和外参取自同一状态。
        mujoco.mj_forward(self.model, self.data)
        # 相机外观标记只是绘图辅助，不遮挡其自身镜头；实际机械臂仍可遮挡。
        alpha = self.model.geom_rgba[self.markers, 3].copy()
        try:
            self.model.geom_rgba[self.markers, 3] = 0
            self.renderer.update_scene(self.data, camera="wrist_cam", scene_option=self.option)
            rgb = self.renderer.render().copy()
            self.renderer.enable_depth_rendering()
            self.renderer.update_scene(self.data, camera="wrist_cam", scene_option=self.option)
            depth = self.renderer.render().copy()
            self.renderer.disable_depth_rendering()
            self.renderer.enable_segmentation_rendering()
            self.renderer.update_scene(self.data, camera="wrist_cam", scene_option=self.option)
            labels = self.renderer.render().copy()
            # 渲染场景已解析几何与材质的固有色；不从受光照影响的图像估计颜色。
            palette = np.zeros((self.model.ngeom, 3), dtype=np.uint8)
            for item in self.renderer.scene.geoms[:self.renderer.scene.ngeom]:
                if item.objtype == int(mujoco.mjtObj.mjOBJ_GEOM) and 0 <= item.objid < self.model.ngeom:
                    palette[item.objid] = np.round(np.clip(item.rgba[:3], 0., 1.) * 255).astype(np.uint8)
        finally:
            self.renderer.disable_depth_rendering()
            self.renderer.disable_segmentation_rendering()
            self.model.geom_rgba[self.markers, 3] = alpha
        background = labels[..., 0] < 0
        geom = (labels[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (labels[..., 0] >= 0)
        self_mask = geom & self.robot_geom[np.clip(labels[..., 0], 0, self.model.ngeom - 1)]
        valid = np.isfinite(depth) & (depth > 0) & ~background & ~self_mask
        depth[~valid] = np.nan
        entity_rgb = np.zeros_like(rgb)
        entity_rgb[valid & geom] = palette[labels[..., 0][valid & geom]]
        points = depth_to_points(depth, self.camera_position,
                                 self.data.cam_xmat[self.camera_id].reshape(3, 3),
                                 float(self.model.cam_fovy[self.camera_id]))
        return CameraFrame(points, background, self.camera_position, float(self.data.time), rgb,
                           self.data.cam_xmat[self.camera_id].reshape(3, 3).copy(),
                           float(self.model.cam_fovy[self.camera_id]), entity_rgb)

    def _sample(self, on_frame, motion=None, *, force=False):
        """固定模拟时间节拍；回调立即处理本帧，不在桥接保存点云。"""
        if on_frame is None or (not force and self.data.time + 1e-9 < self.next_capture_time):
            return None
        frame = self.capture()
        while self.next_capture_time <= self.data.time + 1e-9:
            self.next_capture_time += self.capture_interval
        result = replace(motion or MotionResult("moving", frame.camera_position), joints=self.joints)
        return on_frame(frame, result)

    def _contact(self, data, *, self_only=False, tolerance=0.0001):
        for contact in data.contact:
            allowed = getattr(self, "_release_contact", None) if data is self.data and not self_only else None
            if allowed is not None and allowed(contact):
                continue
            if self_only and not (self.robot_geom[contact.geom1] and self.robot_geom[contact.geom2]):
                continue
            if (contact.dist < -tolerance or (tolerance == 0. and contact.dist == 0.)) and (self.robot_geom[contact.geom1] or self.robot_geom[contact.geom2]):
                names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or str(g)
                         for g in (contact.geom1, contact.geom2)]
                return "机械臂接触：" + "/".join(names)
        return ""

    def route_geometry(self, goal, *, start=None):
        """仅用机器人自身模型和关节读数，返回整段路径的几何包围范围。"""
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        start = self.joints if start is None else np.asarray(start)
        count = max(2, int(np.ceil(np.max(np.abs(goal - start)) / 0.025)) + 1)
        indices = self.route_geoms
        local = self.model.geom_aabb[indices]
        minimum, maximum = [], []
        for fraction in np.linspace(0, 1, count):
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            self._set_scratch(start + fraction * (goal - start))
            rotation = self.scratch.geom_xmat[indices].reshape(-1, 3, 3)
            center = self.scratch.geom_xpos[indices] + np.einsum("nij,nj->ni", rotation, local[:, :3])
            extent = np.einsum("nij,nj->ni", np.abs(rotation), local[:, 3:])
            minimum.append(center - extent)
            maximum.append(center + extent)
        # 点的曲率上界是链长乘累计关节转角的平方；除以 8 包住弦与弧的最大偏差。
        angle = self.route_joint_mask @ (np.abs(goal - start) / (count - 1))
        curve = (self.route_radius * angle ** 2 / 8)[:, None]
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        return np.minimum(minimum[:-1], minimum[1:]) - curve, np.maximum(maximum[:-1], maximum[1:]) + curve

    def _intersects(self, start, goal, count, key, low, high):
        """复用自身碰撞形状的距离；位移上界包住采样间连续运动。"""
        segment, item = key
        q0 = start + segment / count * (goal - start)
        q1 = start + (segment + 1) / count * (goal - start)
        proxy = self.distance_proxy
        self.distance_model.geom_size[proxy] = np.maximum((high - low) * 0.5, 1e-9)
        self.distance_model.geom_rbound[proxy] = np.linalg.norm(self.distance_model.geom_size[proxy])

        def clear(a, b, depth=0):
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            middle = (a + b) * 0.5
            self.distance_data.qpos[:6] = middle
            self.distance_data.qvel[:] = 0
            mujoco.mj_fwdPosition(self.distance_model, self.distance_data)
            self.distance_data.geom_xpos[proxy] = (low + high) * 0.5
            self.distance_data.geom_xmat[proxy] = np.eye(3).ravel()
            travel = self.route_radius[item] * (self.route_joint_mask[item] @ np.abs(b - a)) * 0.5
            limit = self.obstacle_margin + travel
            geom = int(self.route_geoms[item])
            distance = mujoco.mj_geomDistance(self.distance_model, self.distance_data,
                                             geom, proxy, limit + 1e-6, None)
            if distance == 0. and self.distance_model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
                # 盒-盒查询在µm级扰动下会偶发伪零；分离轴间隙是真实距离的下界，只在其为正时替换。
                distance = max(distance, _box_separation_lower_bound(self.distance_model, self.distance_data,
                                                                      geom, proxy))
            check_planning_deadline(getattr(self, "_planning_deadline", None))
            if distance > limit:
                return True
            if distance <= self.obstacle_margin or depth >= 8:
                return False
            return clear(a, middle, depth + 1) and clear(middle, b, depth + 1)

        return not clear(q0, q1)

    def assess_route(self, goal, check, *, start=None, refine=True):
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        start = self.joints if start is None else np.asarray(start)
        minimum, maximum = self.route_geometry(goal, start=start)
        evidence = (check(minimum, maximum,
                          intersects=lambda key, low, high: self._intersects(start, goal, len(minimum), key, low, high))
                    if refine else check(minimum, maximum))
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        self.last_route_evidence = evidence
        self.route_checks[evidence.status] += 1
        return evidence

    def _route_result(self, evidence, *, start_conflict=False):
        return MotionResult(evidence.status, self.camera_position, evidence.reason, evidence.obstacle_id,
                            start_conflict, evidence.robot_minimum, evidence.robot_maximum, self.joints)

    def _set_scratch(self, q):
        self.scratch.qpos[:6] = q
        self.scratch.qvel[:] = 0
        # 规划只读取位置、雅可比和接触；执行及重力/力前馈保留完整动力学。
        mujoco.mj_fwdPosition(self.model, self.scratch)

    def _joint_path_reason(self, path, *, tolerance=0.0):
        """只检查机器人关节限位和自身碰撞，不用环境真值预选路线。"""
        check_planning_deadline(getattr(self, "_planning_deadline", None))
        if (np.any(path[1:] < self.model.jnt_range[:6, 0] - tolerance)
                or np.any(path[1:] > self.model.jnt_range[:6, 1] + tolerance)):
            return "关节限位"
        for a, b in zip(path[:-1], path[1:]):
            samples = max(2, int(np.ceil(np.max(np.abs(b - a)) / 0.025)) + 1)
            for fraction in np.linspace(0, 1, samples):
                check_planning_deadline(getattr(self, "_planning_deadline", None))
                self._set_scratch(a + fraction * (b - a))
                if self._contact(self.scratch, self_only=True):
                    return "候选关节路径发生碰撞"
        return ""

    def _path_evidence(self, path, check):
        for start, goal in zip(path[:-1], path[1:]):
            evidence = self.assess_route(goal, check, start=start)
            if evidence.status != "clear":
                return evidence
        return evidence

    def _plan_joint_path(self, goal, route_check=None):
        """共用的只读路线候选：直连受阻时侧转、侧方转姿、转回，不依赖平台边缘。"""
        start = self.joints
        direct = np.array([start, goal])
        reason = self._joint_path_reason(direct)
        failure = MotionResult("unreachable", self.camera_position, reason) if reason else None
        rejected = None
        if not reason:
            if route_check is None:
                return direct, None
            rejected = self.assess_route(goal, route_check)
            if rejected.status == "clear":
                return direct, None
            failure = self._route_result(rejected)
        # 两端本身必须安全；绕行不能使一个不可达或被占用的目标变安全。
        if self._joint_path_reason(np.array([goal, goal])):
            return None, failure
        if route_check is not None:
            for pose, at_start in ((start, True), (goal, False)):
                evidence = self.assess_route(pose, route_check, start=pose)
                if evidence.status != "clear":
                    return None, self._route_result(evidence, start_conflict=at_start and evidence.status == "unknown")
        # 只改变底座转角构造侧方路点，目标关节与相机姿态保持原值。
        heading = 0.5 * (start[0] + goal[0])
        for degrees in (15., -15., 30., -30., 45., -45., 60., -60., 90., -90.):
            pan = heading + np.deg2rad(degrees)
            if not self.model.jnt_range[0, 0] <= pan <= self.model.jnt_range[0, 1]:
                continue
            side_start = np.clip(start, self.model.jnt_range[:6, 0], self.model.jnt_range[:6, 1])
            side_goal = np.asarray(goal).copy()
            side_start[0] = side_goal[0] = pan
            path = np.array([start, side_start, side_goal, goal])
            if self._joint_path_reason(path):
                continue
            if route_check is None or self._path_evidence(path, route_check).status == "clear":
                return path, None
        if rejected is not None:
            self.last_route_evidence = rejected
        return None, failure

    def assess_remaining_route(self, check):
        """更新观测后核对所有剩余路段，不能用当前位置到最终目标的直连代替。"""
        if self.active_path is None:
            return self.assess_route(self.active_goal, check)
        path = np.array([self.joints, *self.active_path[self.last_path_segment + 1:]])
        return self._path_evidence(path, check)

    def preview_view(self, joints, key, kind, route_check=None):
        """只读预检完整路线，候选相机位置与朝向直接取目标关节的真实 FK。"""
        goal = np.asarray(joints, dtype=float)
        if goal.shape != (6,) or not np.all(np.isfinite(goal)):
            return None
        path, _ = self._plan_joint_path(goal, route_check)
        if path is None:
            return None
        self._set_scratch(goal)
        return ViewCandidate(str(key), str(kind), goal.copy(), self.scratch.cam_xpos[self.camera_id].copy(),
                             self.scratch.cam_xmat[self.camera_id].reshape(3, 3).copy())

    def preview_target_views(self, views, route_check, score, excluded=()):
        """围绕真实目标视角小范围选角；预计收益排序后仍检查完整整臂路线。"""
        proposals = []
        for view in views:
            offsets = [(None, 0.)] + [(axis, step) for axis in range(5) for step in (-.1, -.05, .05, .1)]
            for axis, step in offsets:
                key = f"{view.key}_j{axis}_{step:+.2f}"
                if key in excluded:
                    continue
                q = view.joints.copy()
                q[-1] = self.joints[-1]
                if axis is not None:
                    q[axis] += step
                if np.any(q < self.model.jnt_range[:6, 0]) or np.any(q > self.model.jnt_range[:6, 1]):
                    continue
                self._set_scratch(q)
                candidate = ViewCandidate(key + ":0", "target", q,
                    self.scratch.cam_xpos[self.camera_id].copy(),
                    self.scratch.cam_xmat[self.camera_id].reshape(3, 3).copy())
                gain = score(candidate)
                if gain > 1e-9:
                    proposals.append((gain, -np.max(abs(q - self.joints)), candidate))
        for _, _, candidate in sorted(proposals, key=lambda item: item[:2], reverse=True):
            checked = self.preview_view(candidate.joints, candidate.key, candidate.kind, route_check)
            if checked is not None:
                return [checked]
        return []

    def preview_views(self, local_targets, route_check=None, *, folded=True, plane_center=None, retry_views=()):
        """有界折叠种子与局部 IK 共用完整路线预检，不改变实际关节或模拟时间。"""
        current = self.joints
        pan = 0.0
        if plane_center is not None:
            center = np.asarray(plane_center, dtype=float)
            if center.shape == (3,) and np.all(np.isfinite(center)):
                pan = float(-np.arctan2(center[1], center[0]))
        compact = np.array([pan, -1.25, 0.4, 1.65, np.pi / 2, current[-1]])
        seeds = []
        if folded:
            for offset in (0.0, -0.2, 0.2, -0.4, 0.4):
                seed = compact.copy()
                seed[0] += offset
                seeds.append((f"folded_pan_{offset:+.2f}", seed))
            for shoulder, elbow, wrist in FOLDED_NEAR_OFFSETS:
                seed = compact.copy()
                seed[1:4] += (shoulder, elbow, wrist)
                seeds.append((f"folded_near_{shoulder:+.2f}_{elbow:+.2f}_{wrist:+.2f}", seed))
        candidates = []
        for previous in retry_views:
            candidate = self.preview_view(previous.joints, previous.key, previous.kind, route_check)
            if candidate is not None:
                candidates.append(candidate)
        retried = {candidate.key for candidate in candidates}
        for key, seed in seeds:
            if key in retried:
                continue
            candidate = self.preview_view(seed, key, "folded", route_check)
            if candidate is not None:
                candidates.append(candidate)
        for target in tuple(local_targets)[:8]:
            position = np.asarray(target["camera_position"], dtype=float)
            look_at = np.asarray(target["look_at"], dtype=float)
            if position.shape != (3,) or look_at.shape != (3,) or not np.all(np.isfinite([position, look_at])):
                continue
            aimed = current.copy()
            aimed[0] = -np.arctan2(position[1], position[0])
            ik_seeds = (current, compact, aimed)
            found = [candidate.joints for candidate in candidates
                     if candidate.key.rpartition(":")[0] == target["key"]]
            for index, seed in enumerate(ik_seeds):
                key = f"{target['key']}:ik{index}"
                if key in retried:
                    continue
                goal = self._ik(position, look_at, seed)
                if goal is None or any(np.max(np.abs(goal - previous)) < 1e-5 for previous in found):
                    continue
                found.append(goal)
                candidate = self.preview_view(goal, key, target.get("kind", "surface"), route_check)
                if candidate is not None:
                    candidates.append(candidate)
        return tuple(candidates)

    def preview_prescan_view(self, angles, key, route_check):
        """复用紧凑折叠姿态；方位和俯仰请求只转换为自身关节与真实FK。"""
        pan, pitch = map(float, angles)
        if not np.isfinite(pan) or not -90 <= pan <= 90 or pitch not in (-45., 0.):
            raise ValueError("预扫视角必须位于前方180度，并使用下视或平视")
        wrist = {-45.: 1.65, 0.: 0.85}[pitch]
        goal = np.array([-np.deg2rad(pan), -1.25, 0.4, wrist, np.pi / 2, self.joints[-1]])
        kind = "folded_prescan"
        if key == "prescan_00" and self.data.qpos[1] > -1.2:
            # 先回收上臂，再在底座附近转腕；不让同步转腕扫过前方障碍。
            goal = self.joints
            goal[1] = -1.25
            kind = "folded_entry"
        self.last_route_evidence = None
        offsets = ((0., 0., 0.),) if kind == "folded_entry" else ((0., 0., 0.), *FOLDED_NEAR_OFFSETS)
        for offset in offsets:
            candidate_goal = goal.copy()
            candidate_goal[1:4] += offset
            candidate = self.preview_view(candidate_goal, key, kind, route_check)
            if candidate is not None:
                return candidate
        return None

    def checked_q_goal(self, goal, on_frame=None, route_check=None):
        """执行原候选关节，不重新 IK；实际起点完整预检与途中监测使用原守卫。"""
        goal = np.asarray(goal, dtype=float).copy()
        if goal.shape != (6,) or not np.all(np.isfinite(goal)):
            raise ValueError("关节目标必须包含六个有限数值")
        path, failure = self._plan_joint_path(goal, route_check)
        if path is None:
            return failure
        self.active_goal = goal.copy()
        self.active_path = path
        if len(path) > 2:
            self.route_checks["horizontal"] += 1
        try:
            result = self._move_joints(goal, on_frame, waypoints=path[1:] if len(path) > 2 else None)
        finally:
            self.active_goal = None
            self.active_path = None
        if result.status == "unknown" and route_check is not None:
            evidence = self.assess_route(self.joints, route_check)
            if evidence.status == "unknown":
                return self._route_result(evidence, start_conflict=True)
        return result

    def move_view(self, candidate, on_frame=None, route_check=None):
        """直接接收视角或规划决定内的原关节目标，复用同一个运动控制器。"""
        goal = getattr(candidate, "joint_goal", None)
        if goal is None:
            goal = getattr(candidate, "joints", None)
        if goal is None:
            raise ValueError("所选视角缺少原关节目标")
        return self.checked_q_goal(goal, on_frame, route_check)

    def observe(self, on_frame, route_check):
        """保持当前安全姿态到下一次采样；不伪造运动段或重复相机帧。"""
        evidence = self.assess_route(self.joints, route_check)
        if evidence.status != "clear":
            return self._route_result(evidence, start_conflict=evidence.status == "unknown")
        until = max(float(self.data.time) + self.model.opt.timestep, self.next_capture_time)
        while self.data.time + 1e-9 < until:
            self._step()
            reason = self._contact(self.data)
            if reason:
                self.safety_stops += 1
                self.data.ctrl[:] = self.joints
                return MotionResult("collision", self.camera_position, reason)
            signal = self._sample(on_frame, MotionResult("observing", self.camera_position))
            if signal in ("complete", "incomplete"):
                break
            if signal:
                evidence = self.assess_route(self.joints, route_check)
                return self._route_result(evidence, start_conflict=evidence.status == "unknown")
        mujoco.mj_forward(self.model, self.data)
        evidence = self.assess_route(self.joints, route_check)
        if evidence.status != "clear":
            return self._route_result(evidence, start_conflict=evidence.status == "unknown")
        return MotionResult("observed", self.camera_position)

    def _step(self, reference=None):
        """所有执行阶段共用模式入口；reference 为轨迹姿态而非前馈修正后的电机命令。"""
        step_arm(self.model, self.data, reference, arm_motion=self.arm_motion)

    def _gravity_hold_control(self, reference):
        """复用无接触的距离模型，只读取自身六关节的重力偏置。"""
        self.distance_data.qpos[:6] = self.joints
        self.distance_data.qvel[:] = 0.
        mujoco.mj_forward(self.distance_model, self.distance_data)
        gain = self.model.actuator_gainprm[:, 0]
        if np.any(~np.isfinite(gain)) or np.any(gain <= 0.):
            raise ValueError("重力停稳需要六个有效的位置执行器增益")
        control = np.array(reference, copy=True) + self.distance_data.qfrc_bias[:6] / gain
        limited = np.asarray(self.model.actuator_ctrllimited, dtype=bool)
        control[limited] = np.clip(control[limited], self.model.actuator_ctrlrange[limited, 0],
                                   self.model.actuator_ctrlrange[limited, 1])
        return control

    def _tracking_control(self, reference, velocity, acceleration):
        """接近阶段的自身动力学前馈；环境位置、质量和接触不参与计算。"""
        self.distance_data.qpos[:6] = self.joints
        self.distance_data.qvel[:] = 0.
        self.distance_data.qacc[:] = 0.
        self.distance_data.qvel[:6] = velocity
        self.distance_data.qacc[:6] = acceleration
        mujoco.mj_inverse(self.distance_model, self.distance_data)
        gain = self.model.actuator_gainprm[:, 0]
        if np.any(~np.isfinite(gain)) or np.any(gain <= 0.):
            raise ValueError("接近跟踪需要六个有效的位置执行器增益")
        force = self.distance_data.qfrc_inverse[:6] - self.model.actuator_biasprm[:, 2] * velocity
        # reference 是本步积分后的目标；位置反馈应对齐积分前，避免多提前一个时间步。
        control = np.array(reference, copy=True) - self.model.opt.timestep * velocity + force / gain
        limited = np.asarray(self.model.actuator_ctrllimited, dtype=bool)
        control[limited] = np.clip(control[limited], self.model.actuator_ctrlrange[limited, 0],
                                   self.model.actuator_ctrlrange[limited, 1])
        return control

    def _move_joints(self, goal, on_frame=None, *, waypoints=None, record=True, contact_tolerance=0.0001,
                     grip_control=None, hold_reference=None):
        start = self.joints
        route_epoch = self.route_epoch
        path = np.array([start, goal] if waypoints is None else [start, *waypoints])
        # 起点是实际读数；软限位的小幅误差不能阻止机器人向范围内移动。
        tolerance = 0.015 if waypoints is not None else 0.
        reason = self._joint_path_reason(path, tolerance=tolerance)
        if reason:
            return MotionResult("unreachable", self.camera_position, reason)
        lengths = np.max(np.abs(np.diff(path, axis=0)), axis=1)
        cumulative = np.r_[0., np.cumsum(lengths)]
        duration = max(0.3, float(cumulative[-1]) / 0.65)
        steps = int(np.ceil(duration / self.model.opt.timestep))
        self.moves += 1
        step, finish = 0, steps + 251
        hold = None
        hold_is_reference = False
        stopped_status = "interrupted"
        stopped_reason = "观察更新，已停稳待重新规划"
        stopped_obstacle = None
        stopped_minimum = stopped_maximum = None
        sampling = True
        trace = [start]
        self.last_path_segment = 0
        while step < finish:
            fraction = min(1.0, (step + 1) / steps)
            eased = fraction ** 3 * (10 - 15 * fraction + 6 * fraction ** 2)
            distance = eased * cumulative[-1]
            segment = min(int(np.searchsorted(cumulative, distance, side="right")) - 1, len(path) - 2)
            segment = max(segment, 0)
            within = (distance - cumulative[segment]) / max(lengths[segment], 1e-12)
            target = (start + eased * (goal - start) if waypoints is None
                      else path[segment] + within * (path[segment + 1] - path[segment]))
            if hold is None:
                self.last_path_segment = segment
            if hold_is_reference and not hold_reference(hold):
                hold, hold_is_reference = self.joints, False
            if hold_reference is not None and hold is None:
                tangent = ((goal - start) if waypoints is None else
                           (path[segment + 1] - path[segment]) * cumulative[-1] / max(lengths[segment], 1e-12))
                seconds = steps * self.model.opt.timestep
                velocity = tangent * (30 * fraction ** 2 * (1 - fraction) ** 2) / seconds
                acceleration = tangent * (60 * fraction * (1 - fraction) * (1 - 2 * fraction)) / seconds ** 2
                self.data.ctrl[:] = self._tracking_control(target, velocity, acceleration)
            else:
                self.data.ctrl[:] = (self._gravity_hold_control(hold) if hold_is_reference else
                                     hold if hold is not None else target)
            self._joint_reference = (target if hold is None else hold).copy()
            if grip_control is not None:
                self.data.ctrl[5] = grip_control()
            reference = self._joint_reference.copy()
            if grip_control is not None:
                reference[5] = self.data.ctrl[5]
            self._step(reference)
            if self._motion_observer is not None:
                self._motion_observer(self)
            step += 1
            if np.max(np.abs(self.joints - trace[-1])) >= 0.01:
                trace.append(self.joints)
            reason = self._contact(self.data, tolerance=contact_tolerance)
            if reason:
                self.safety_stops += 1
                self.data.ctrl[:] = self.joints
                mujoco.mj_forward(self.model, self.data)
                return MotionResult("collision", self.camera_position, reason)
            # 最后一步由运行层取终点帧，避免同一时刻重复拍摄。
            signal = self._sample(on_frame) if sampling and step < finish else None
            if not record and route_epoch != self.route_epoch:
                signal = signal or "interrupt"
            if signal:
                if hold is None:
                    hold_is_reference = hold_reference is not None and bool(hold_reference(target))
                    hold = target.copy() if hold_is_reference else self.joints
                    finish = step + 251
                    self.active_goal = None
                    if signal in ("blocked", "unknown"):
                        stopped_status = signal
                        stopped_reason = "途中观察更新，完整路线需要重新核对"
                        stopped_obstacle = None if self.last_route_evidence is None else self.last_route_evidence.obstacle_id
                        if self.last_route_evidence is not None:
                            stopped_minimum = self.last_route_evidence.robot_minimum
                            stopped_maximum = self.last_route_evidence.robot_maximum
                if signal in ("complete", "incomplete"):
                    sampling = False  # 扫描已结束；只执行停稳，不再增加扫描帧数。
            reason = self._contact(self.data, tolerance=contact_tolerance)
            if reason:
                self.safety_stops += 1
                self.data.ctrl[:] = self.joints
                return MotionResult("collision", self.camera_position, reason)
        # 最后一步积分后刷新位姿，采集使用与最新关节读数一致的相机外参。
        mujoco.mj_forward(self.model, self.data)
        reason = self._contact(self.data, tolerance=contact_tolerance)
        if reason:
            self.safety_stops += 1
            self.data.ctrl[:] = self.joints
            return MotionResult("collision", self.camera_position, reason)
        if record or self.active_retrace:
            trace.append(self.joints)
            self._fold_return_trace.extend(np.array(trace, copy=True))
            if record and route_epoch == self.route_epoch:
                self.executed_routes.append(np.array(trace))
        if hold is not None:
            return MotionResult(stopped_status, self.camera_position, stopped_reason, stopped_obstacle,
                                robot_minimum=stopped_minimum, robot_maximum=stopped_maximum)
        if np.max(np.abs(self.joints - goal)) > 0.015:
            return MotionResult("unreachable", self.camera_position, "关节到达误差过大")
        return MotionResult("reached", self.camera_position)

    def bootstrap(self, on_frame=None, route_check=None):
        # 原版观察姿态增加俯视角；仅机器人姿态，不含平台位置或尺寸。
        goal = np.array([0., -0.575, -0.21, 1.6, 0., 0.5])
        return self.checked_q_goal(goal, on_frame, route_check)

    def retreat(self, on_frame, route_check):
        """静态扫描环境中只原路重走实际轨迹；不向任意候选路线发放豁免。"""
        if not self.executed_routes:
            return MotionResult("unreachable", self.camera_position, "没有已走过的关节路线可以退回")
        trace = self.executed_routes[-1]
        if np.max(np.abs(self.joints - trace[-1])) > 0.015:
            return MotionResult("unreachable", self.camera_position, "当前位置不在已记录路线终点")
        for a, b in zip(trace[-1:0:-1], trace[-2::-1]):
            evidence = self.assess_route(b, route_check, start=a)
            if evidence.status != "clear":
                return self._route_result(evidence)
        self.active_retrace = True
        route_epoch = self.route_epoch
        try:
            result = self._move_joints(trace[0], on_frame, waypoints=trace[-2::-1], record=False)
        finally:
            self.active_retrace = False
        if route_epoch != self.route_epoch:
            return replace(result, reason="物体位置变化，已走路线证明失效，退回已中断")
        if result.status == "reached":
            self.executed_routes.pop()
            self.route_checks["retraced"] += 1
        elif result.status == "collision":
            self.executed_routes.clear()
        else:
            remaining = max(1, len(trace) - self.last_path_segment - 1)
            self.executed_routes[-1] = np.vstack((trace[:remaining], self.joints))
        return result

    def _ik(self, position, look_at, seed):
        q = seed.copy()
        limits = self.model.jnt_range[self.arm_joints]
        # 位置是沿线扫描的约束；观察朝向是偏好。五自由度机械臂
        # 无法保证任意位置都同时满足指定光轴，原边暂不可见仍可继续。
        weight = 0.015
        for _ in range(180):
            self._set_scratch(q)
            eye = self.scratch.cam_xpos[self.camera_id]
            forward = -self.scratch.cam_xmat[self.camera_id].reshape(3, 3)[:, 2]
            desired = look_at - eye
            distance = np.linalg.norm(desired)
            if distance < 1e-6:
                return None
            desired /= distance
            error = np.r_[position - eye, weight * (desired - forward)]
            if np.linalg.norm(position - eye) < 0.003 and forward @ desired > np.cos(0.04):
                break
            jp = np.zeros((3, self.model.nv))
            jr = np.zeros_like(jp)
            mujoco.mj_jac(self.model, self.scratch, jp, jr, eye, self.camera_body)
            x, y, z = forward
            skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
            jf = -skew @ jr + (np.eye(3) - np.outer(desired, desired)) @ jp / distance
            jac = np.vstack((jp[:, self.dofindices], weight * jf[:, self.dofindices]))
            active = np.zeros(len(self.qindices), dtype=bool)
            for _ in range(len(active) + 1):
                free_jac = jac.copy()
                free_jac[:, active] = 0
                delta = free_jac.T @ np.linalg.solve(free_jac @ free_jac.T + 1e-5 * np.eye(6), error)
                blocked = ((q[self.qindices] <= limits[:, 0] + 1e-7) & (delta < 0)
                           | (q[self.qindices] >= limits[:, 1] - 1e-7) & (delta > 0))
                if not np.any(blocked & ~active):
                    break
                active |= blocked
            delta = np.clip(delta, -0.10, 0.10)
            cost = float(error @ error)
            accepted = False
            for scale in (1., 0.5, 0.25, 0.125, 0.0625):
                candidate = q.copy()
                candidate[self.qindices] = np.clip(q[self.qindices] + scale * delta, limits[:, 0], limits[:, 1])
                self._set_scratch(candidate)
                candidate_eye = self.scratch.cam_xpos[self.camera_id]
                candidate_desired = look_at - candidate_eye
                candidate_desired /= max(np.linalg.norm(candidate_desired), 1e-9)
                candidate_forward = -self.scratch.cam_xmat[self.camera_id].reshape(3, 3)[:, 2]
                candidate_error = np.r_[position - candidate_eye, weight * (candidate_desired - candidate_forward)]
                if candidate_error @ candidate_error < cost - 1e-12:
                    q = candidate
                    accepted = True
                    break
            if not accepted:
                break
        self._set_scratch(q)
        eye = self.scratch.cam_xpos[self.camera_id]
        desired = look_at - eye
        desired /= max(np.linalg.norm(desired), 1e-9)
        forward = -self.scratch.cam_xmat[self.camera_id].reshape(3, 3)[:, 2]
        if np.linalg.norm(position - eye) > 0.006 or self._contact(self.scratch, self_only=True):
            return None
        return q

    def move_camera(self, position, look_at, on_frame=None, route_check=None):
        position, look_at = np.asarray(position, dtype=float), np.asarray(look_at, dtype=float)
        if position.shape != (3,) or look_at.shape != (3,) or not np.all(np.isfinite([position, look_at])):
            raise ValueError("相机目标必须是有限的三维位置")
        initial = self.camera_position
        rejection = None
        candidates = []

        def execute(goal, target):
            result = self.checked_q_goal(goal, on_frame, route_check)
            if result.status == "reached" and np.linalg.norm(self.camera_position - target) > 0.01:
                return MotionResult("unreachable", self.camera_position, "实际相机位置误差过大")
            return result

        for fraction in (1.0, 0.65, 0.35):
            target = initial + fraction * (position - initial)
            seeds = [self.joints]
            seed = self.joints
            seed[0] = -np.arctan2(target[1], target[0])
            seeds.append(seed)
            for elbow in (-0.8, 0.8):
                alternative = seed.copy()
                alternative[2] = elbow
                seeds.append(alternative)
            for seed in seeds:
                goal = self._ik(target, look_at, seed)
                if goal is None:
                    continue
                candidates.append((goal, target))
                if route_check is not None:
                    evidence = self.assess_route(goal, route_check, refine=False)
                    if evidence.status != "clear":
                        rejection = self._route_result(evidence)
                        continue
                return execute(goal, target)
        if route_check is not None:
            evidence = self.assess_route(self.joints, route_check)
            if evidence.status == "unknown":
                return self._route_result(evidence, start_conflict=True)
            # 优先采用包围盒就能证明的路线；没有这种路线时复用精确距离排除假相交。
            for goal, target in candidates:
                evidence = self.assess_route(goal, route_check)
                if evidence.status == "clear":
                    return execute(goal, target)
                rejection = self._route_result(evidence)
            # 直连候选均受阻时，启动转姿与沿边观察复用同一个水平绕行搜索。
            for goal, target in candidates:
                path, failure = self._plan_joint_path(goal, route_check)
                if path is not None:
                    return execute(goal, target)
                rejection = failure
        return rejection or MotionResult("unreachable", self.camera_position, "相机目标及缩短后的沿线步长不可达")


def run_scan(config: ScanConfig = ScanConfig(), *, verbose=False, scene=None, arm_motion="dynamic"):
    planner = PlatformScan(config)
    observer = Observation(config)
    simulation = Simulation(scene, capture_interval=config.capture_interval, obstacle_margin=config.obstacle_margin,
                            arm_motion=arm_motion)
    return continue_scan(planner, observer, simulation, verbose=verbose, release=True)


def record_observed_view(views, robot, key, joints=None):
    """登记成功观测的实际姿态；历史视野不携带未来运动的安全许可。"""
    q = np.array(robot.joints if joints is None else joints, dtype=float, copy=True)
    point_key = tuple(np.round(q, 3))
    if any(tuple(np.round(view.joints, 3)) == point_key for view in views):
        return
    robot._set_scratch(q)
    views.append(ViewCandidate(key, "observed_history", q, robot.scratch.cam_xpos[robot.camera_id].copy(),
                               robot.scratch.cam_xmat[robot.camera_id].reshape(3, 3).copy()))


def run_task(config: ScanConfig = ScanConfig(), *, scene=None, push_weights=None, on_event=None,
             max_pushes=6, max_planning_attempts=6, arm_motion="dynamic"):
    """共用机器人与信念；max_pushes按障碍独立计数，规划失败按本轮独立重试。"""
    if any(not isinstance(value, int) or isinstance(value, bool) or value < minimum
           for value, minimum in ((max_pushes, 0), (max_planning_attempts, 1))):
        raise ValueError("每障碍推动额度需为非负整数，每轮规划额度需为正整数")
    planner = PlatformScan(config, push_weights=push_weights)
    planner._periodic_search_stop_enabled = True  # Searching task only; a standalone platform scan is unchanged.
    observer = Observation(config)
    robot = Simulation(scene, capture_interval=config.capture_interval, obstacle_margin=config.obstacle_margin,
                            arm_motion=arm_motion)
    report = {"status": "started", "reason": "", "arm_motion": arm_motion,
              "actions": [], "decisions": [], "pushes": 0,
              "pushes_by_obstacle": {}, "push_limit_per_obstacle": max_pushes,
              "planning_attempt_limit": max_planning_attempts}
    clearing_plan = 0
    views, used, paused_approaches = [], set(), set()
    belief_revision = 0
    def event(stage, **payload):
        if on_event is not None:
            on_event(stage, payload)
    def search_check(timestamp, *, force=False):
        method = getattr(planner, 'check_target_search_stop', None)
        return method(timestamp, force=force) if callable(method) else None
    def consistent_plane(seen):
        return (planner.plane is not None and seen.plane is not None
                and abs((seen.plane.origin - planner.plane.origin) @ planner.plane.normal) <= config.join_tolerance
                and seen.plane.normal @ planner.plane.normal >= np.cos(np.deg2rad(5)))
    def finish_search_stop():
        # Geometry may request an interruption during scanning/approach. Only
        # this fresh, contact-free, original-guard receipt commits task exit.
        if robot.safety_stops:
            return False
        proof = search_check(float(robot.data.time), force=True)
        if proof is None or proof['status'] != 'excluded':
            return False
        fresh = {}
        def refresh(frame, motion):
            seen = observer.update(frame, planner.plane, planner.grid, planner.obstacles)
            fresh['observation'] = seen
            if consistent_plane(seen):
                planner.apply_grid(seen)
                planner.remember_target_view(seen, motion.joints)
                fresh['valid'] = True
        robot._sample(refresh, MotionResult('observing', robot.camera_position), force=True)
        if not fresh.get('valid'):
            return False
        proof = search_check(float(robot.data.time), force=True)
        if proof is None or proof['status'] != 'excluded':
            return False
        age = float(robot.data.time) - float(fresh['observation'].timestamp)
        proof['observation_age_seconds'] = age
        if not -1e-8 <= age <= config.capture_interval + 1e-8:
            proof.update(status='inconclusive', reason='current_observation_not_fresh')
            return False
        receipt = robot.assess_route(robot.joints, observation_route, start=robot.joints)
        proof['current_pose_safety_status'] = receipt.status
        proof['current_pose_safety_reason'] = receipt.reason
        if receipt.status != 'clear' or robot.safety_stops:
            proof.update(status='inconclusive', reason='current_pose_not_certified_clear')
            return False
        report.update(status='target_search_exhausted',
            reason='累计目标搜索图的未知区域经保守扩张后仍容纳不下18毫米目标，已按原守卫安全停稳',
            search_stop=proof)
        event('target_search_exhausted', assessment=proof)
        return True
    def fuse_frame(frame, motion):
        nonlocal belief_revision
        seen = observer.update(frame, planner.plane, planner.grid, planner.obstacles)
        planner.apply_grid(seen)
        planner.remember_target_view(seen, motion.joints)
        belief_revision += 1
        if consistent_plane(seen):
            proof = search_check(frame.timestamp)
            if proof is not None and proof['status'] == 'excluded':
                receipt = robot.assess_route(robot.joints, observation_route, start=robot.joints)
                proof['request_pose_safety_status'] = receipt.status
                if receipt.status == 'clear':
                    return 'complete'  # Existing controller holds for 251 steps, with all original guards.
        return None
    def observation_route(low, high, **kw):
        return observer.check_route(low, high, route_obstacles(planner.obstacles, planner.target), **kw)
    def observe(frame, motion):
        signal = fuse_frame(frame, motion)
        if signal:
            return signal
        if robot.active_goal is not None:
            evidence = robot.assess_remaining_route(observation_route)
            if evidence.status != "clear":
                return evidence.status
        return None
    def camera_only(frame, motion):
        nonlocal belief_revision
        # 动作期间仅合并目标搜索历史，实时障碍占用仍由原动作预测和后续观测更新。
        seen = observer.update(frame, planner.plane, planner.grid, planner.obstacles)
        planner.apply_target_grid(seen.target_cells)
        belief_revision += 1
    def add_history(scan):
        receipts = [receipt for name in ('prescan_views', 'boundary_views', 'surface_views')
                    for receipt in (scan[name] if isinstance(scan, dict) else getattr(scan, name))]
        for receipt in receipts:
            if receipt["motion"] != "reached":
                continue
            record_observed_view(views, robot, receipt["key"], receipt["actual_joints"])
    def supplement(*, search=False):
        # 调用者刚完成失败评估；只交接本轮最后一次、输入未变化的结果。
        motion, command = None, None
        assessed_at = (belief_revision, float(robot.data.time), robot.joints.copy())
        if not search and not planner.target_view_targets():
            return motion, command, assessed_at
        for attempt in range(8):
            route = observation_route
            need = planner.current_need
            if need.purpose in ('clear_grasp_route', 'plan_grasp'):
                return motion, command, assessed_at
            requested = planner.local_view_targets(limit=None) if search else planner.target_view_targets(need)
            targets = [item for item in requested if (need.revision, item["key"]) not in used]
            candidates = []
            if need.purpose == 'localize_target':
                candidates = robot.preview_target_views(planner.target_views, route,
                    lambda view: planner.view_score(view, planner._observation, need),
                    excluded={key for revision, key in used if revision == need.revision})
            for offset in range(0, 0 if candidates else len(targets), 8):
                batch = robot.preview_views(targets[offset:offset + 8], route, folded=False)
                if search:
                    batch = [item for item in batch if planner.view_score(item, planner._observation, need) > 1e-15]
                candidates.extend(batch)
                if search and candidates:
                    break  # 有安全且有收益的视角就执行，不等待遍历全部阴影。
            if need.purpose == 'localize_target':
                candidates = [item for item in candidates if planner.view_score(item, planner._observation, need) > 1e-9]
            if not candidates:
                return motion, command, assessed_at
            metadata = planner._observation
            candidate = max(candidates, key=lambda item: (planner.view_score(item, metadata, need),
                                                          -np.max(abs(item.joints - robot.joints))))
            used.add((need.revision, candidate.key.rpartition(":")[0]))
            planner.active_view = candidate
            action = "search_observation" if search else "target_observation"
            event(action, key=candidate.key, attempt=attempt, need=need.to_dict())
            assessed_at = None
            motion = robot.move_view(candidate, observe, route)
            robot._sample(observe, motion, force=True)
            planner.active_view = None
            report["decisions"].append({"action": action, "view": candidate.key,
                                         "status": motion.status, "reason": motion.reason,
                                         "need": need.to_dict(), "progress": planner.need_progress(need)})
            if motion.status == "collision":
                return motion, None, None
            if motion.status == "reached":
                record_observed_view(views, robot, candidate.key)
                if not search:
                    command = planner.plan_grasp(robot)
                    assessed_at = (belief_revision, float(robot.data.time), robot.joints.copy())
                    if command is not None:
                        return motion, command, assessed_at
            if search:
                return motion, command, assessed_at  # 用新帧和实际到达姿态重新评估任务。
        return motion, command, assessed_at
    try:
        event("scan")
        scan = continue_scan(planner, observer, robot)
        report.update(initial_scan={"status": scan.status, "reason": scan.reason, "coverage": scan.coverage,
                                    "simulation_time": scan.simulation_time, "obstacles": scan.obstacles},
                      scan_safety_stops=scan.safety_stops)
        event("assess", scan=report["initial_scan"])
        if scan.status == "complete" and finish_search_stop():
            return report
        if scan.status != "complete":
            report.update(status="observation_failed", reason=scan.reason)
            return report
        add_history(scan)
        while True:
            if finish_search_stop():
                return report
            command = planner.plan_grasp(robot)
            if command is None and planner.target_candidates and planner.current_need.purpose not in ('clear_grasp_route', 'plan_grasp'):
                observation, command, assessed_at = supplement()
                if observation is not None and observation.status == "collision":
                    report.update(status="observation_failed", reason=observation.reason)
                    return report
                if (assessed_at is None or assessed_at[0] != belief_revision
                        or assessed_at[1] != float(robot.data.time)
                        or not np.array_equal(assessed_at[2], robot.joints)):
                    command = planner.plan_grasp(robot)
            if command is not None:
                pose, end, target = command
                report["grasp_command"] = {"pose": pose.to_dict(), "end": end.tolist(), "target": target.to_dict()}
                event("grasp_planned", command=report["grasp_command"])
                result = robot.move_grasp(pose, end, target,
                                           clearance=lambda q, **kw: planner.check_grasp_route(robot, pose, target, q, **kw),
                                           on_frame=camera_only, on_event=lambda stage: event(stage))
                robot._sample(camera_only, result, force=True)
                report.update(status="grasp_executed" if result.status == "reached" else "grasp_failed",
                              reason=result.reason, grasp_status=result.status,
                              grasp_report=getattr(robot, "grasp_report", {}))
                if result.status == "reached":
                    center, rotation = robot.grasp_geometry(robot.joints, pose, target)
                    planner.target = replace(target, center=center, rotation=rotation,
                                             timestamp=float(robot.data.time))
                    planner.target_held = True
                    planner.grid.states[planner.grid.states == target.identifier] = -1
                    planner.obstacles = [item for item in planner.obstacles if item.identifier != target.identifier]
                return report
            report["grasp_evaluations"] = planner.grasp_evaluations
            need = planner.current_need
            report["decisions"].append(dict(action="planning_need", need=need.to_dict(),
                                           simulation_time=float(robot.data.time)))
            if need.purpose == 'plan_grasp':
                report.update(status='grasp_planning_failed',
                              reason='目标已定位，但无其他障碍的完整抓取预检未通过')
                event('grasp_planning_failed', evaluations=planner.grasp_evaluations)
                return report
            exhausted = {item.identifier for item in planner.obstacles
                         if report["pushes_by_obstacle"].get(item.identifier, 0) >= max_pushes}
            eligible = {item.identifier for item in planner.obstacles
                        if item.identifier not in planner.target_candidates and item.identifier not in exhausted}
            if not eligible and (max_pushes == 0 or exhausted - planner.target_candidates):
                report.update(status="incomplete", reason="本次有限动作测试已结束：可选障碍的独立推动额度耗尽，仍无可执行抓取")
                return report
            clearing_plan += 1
            proposal, prediction = None, None
            search_observation = None
            for attempt in range(1, max_planning_attempts + 1):
                event("push_planning", clearing_plan=clearing_plan, attempt=attempt,
                      attempt_limit=max_planning_attempts, excluded_obstacle_ids=sorted(exhausted))
                proposal = planner.plan_push(None, robot, gap=.003, views=views,
                                             excluded_obstacle_ids=exhausted, need=need)
                search = copy.deepcopy(planner.push_search_report)
                search.update(clearing_plan=clearing_plan, attempt=attempt,
                              excluded_obstacle_ids=sorted(exhausted))
                report.setdefault("planning_rounds", []).append(search)
                prediction = next((entry for entry in planner.push_evaluations if entry["status"] == "selected"), None)
                if proposal is not None and prediction is not None:
                    break
                if need.purpose == 'search_target' and not planner.target_candidates:
                    search_observation, _, _ = supplement(search=True)
                    if search_observation is not None:
                        break
                if search.get('continuation_exhausted'):
                    break
            if search_observation is not None:
                if search_observation.status == 'collision':
                    report.update(status='observation_failed', reason=search_observation.reason)
                    return report
                continue
            if proposal is None or prediction is None:
                report.update(status="incomplete", reason=("目标已确认，但没有安全且能改善受阻抓取路线的清障方案"
                                                           if need.purpose == 'clear_grasp_route' else
                                                           "没有安全且能补充目标定位证据的推动方案"
                                                           if need.purpose == 'localize_target' else
                                                           "没有安全且有正观察收益的补观测推动方案"))
                if planner.push_search_report.get("status") == "timed_out":
                    report["reason"] = "本轮规划计算预算耗尽，尚未返回完整验算的方案"
                report["reason"] += f"；本轮已尝试{attempt}次规划"
                return report
            pose, end, selected = proposal
            if not planner.prepare_push_prediction(robot, pose, end, selected):
                report.update(status="push_failed", reason="选中推动的完整占用预测不可用")
                return report
            event("push_approach", prediction=prediction)
            arrival = robot.move_push_start(pose, clearance=lambda q, **kw:
                                             robot._start_pose_clearance(q, planner.vertices, route_obstacles(planner.obstacles, planner.target), **kw),
                                             on_frame=fuse_frame)
            if finish_search_stop():
                return report
            if arrival.status == "observation_paused":
                context = (tuple(np.round(np.r_[pose.position, pose.rotation.ravel(), end, selected.identifier], 4)),
                           tuple(np.round(robot.joints, 4)),
                           tuple(tuple(np.r_[item.identifier, np.round(item.possible_minimum, 4),
                                             np.round(item.possible_maximum, 4), item.height_known, item.uncertain])
                                 for item in sorted(planner.obstacles, key=lambda item: item.identifier)))
                report["decisions"].append(dict(action="reassess", status=arrival.status, reason=arrival.reason,
                                               simulation_time=float(robot.data.time)))
                if context in paused_approaches:
                    report.update(status="incomplete", reason="相同信念、停稳姿态与命令重复触发安全暂停，本轮无进展")
                    return report
                paused_approaches.add(context)
                used.clear()
                event("assess", reason=arrival.reason)
                continue
            if arrival.status != "reached":
                report.update(status="push_approach_failed", reason=arrival.reason)
                return report
            # 接近中的新观测已改变预测依据；目标出现不打断当前推动。
            robot._sample(fuse_frame, arrival, force=True)
            if finish_search_stop():
                return report
            current = next((item for item in planner.obstacles if item.identifier == selected.identifier), None)
            if current is None:
                report.update(status="push_failed", reason="选中障碍已无法对应最新信念")
                return report
            selected = copy.deepcopy(current)
            if not planner.prepare_push_prediction(robot, pose, end, selected):
                report.update(status="push_failed", reason="最新信念下的完整推动预测不可用")
                return report
            def start_push(live):
                planner.begin_push(live, pose, end, selected, timestamp=float(live.data.time))
                live._motion_observer = lambda actor: planner.advance_motion(actor, timestamp=float(actor.data.time))
                event("push")
            pushed = robot.move_push(pose, end, selected, clearance=lambda q, f, **kw:
                                     planner.check_push_route(robot, pose, end, selected, q, f, **kw),
                                     on_start=start_push,
                                     on_step=lambda live: live._sample(camera_only))
            report["actions"].append({"action": "push", "target_id": selected.identifier,
                                        "status": pushed.status, "prediction": prediction})
            if pushed.status != "reached":
                report.update(status="push_failed", reason=pushed.reason)
                return report
            report["pushes"] += 1
            counts = report["pushes_by_obstacle"]
            counts[selected.identifier] = counts.get(selected.identifier, 0) + 1
            event("post_push")
            post = finish_push_and_rescan(planner, observer, robot, pose, end, selected)
            report["actions"][-1]["post_push"] = {key: value for key, value in post.items() if key != "scan"}
            if post["status"] != "complete":
                report.update(status="post_push_failed", reason=post["reason"])
                return report
            add_history(post["scan"])
            report["actions"][-1]["need_progress"] = planner.need_progress(need)
            used.clear()
            event("assess", coverage=planner.coverage)
    finally:
        robot._motion_observer = None
        report['search_stop_assessments'] = getattr(planner, 'search_stop_assessments', [])
        report.update(coverage=planner.coverage, simulation_time=float(robot.data.time), safety_stops=robot.safety_stops,
                      target_grid=_target_grid_snapshot(planner),
                      target=None if planner.target is None else planner.target.to_dict(),
                      target_held=getattr(planner, "target_held", False),
                      current_need=planner.current_need.to_dict(),
                      obstacle_beliefs=[{"id": item.identifier, "minimum": item.minimum.tolist(), "maximum": item.maximum.tolist(),
                                        "height_known": item.height_known} for item in planner.obstacles])
        event("finished", result=report)
        observer.release()
        robot.close()


def finish_push_and_rescan(planner, observer, simulation, pose, end, selected, *, verbose=False):
    """动作完成后的唯一交接：局部失效、原路回撤、折叠返回、复用栅格扫描。"""
    update = planner.finish_push(simulation, pose, end, selected, timestamp=simulation.data.time)
    simulation.invalidate_routes()
    observer.clear_prescan()
    observer.frame = None
    report = {"update": update, "status": "started"}
    contact_obstacle = selected.identifier

    def process_frame(frame, motion):
        previous = {item.identifier: (item.possible_minimum.copy(), item.possible_maximum.copy(), item.height_known)
                    for item in planner.obstacles}
        seen = observer.update(frame, planner.plane, planner.grid, planner.obstacles)
        planner.apply_grid(seen)
        planner.remember_target_view(seen, motion.joints)
        if simulation.active_path is not None and any(
                item.identifier not in previous or item.height_known != previous[item.identifier][2]
                or np.max(np.abs(item.possible_minimum - previous[item.identifier][0])) > planner.config.plane_tolerance
                or np.max(np.abs(item.possible_maximum - previous[item.identifier][1])) > planner.config.plane_tolerance
                for item in planner.obstacles):
            remaining = np.vstack((simulation.joints, simulation.active_path[simulation.last_path_segment + 1:]))
            if not simulation._clear_joint_path(remaining, lambda q, **kwargs:
                    planner.check_post_push_route(simulation, q, contact_obstacle=contact_obstacle, **kwargs)):
                return "blocked"
        return None

    # 相机持续采集：用终点当前帧收紧模糊范围，不重放动作前的证据。
    simulation._sample(process_frame, MotionResult("held", simulation.camera_position), force=True)
    started = float(simulation.data.time)
    returned = simulation.retract_push(clearance=lambda q, **kwargs:
                                      planner.check_post_push_route(simulation, q, contact_obstacle=contact_obstacle, **kwargs),
                                      on_frame=process_frame)
    report.update(retraction={"status": returned.status, "reason": returned.reason,
                              "joints": None if returned.joints is None else returned.joints.tolist()},
                  retraction_seconds=float(simulation.data.time) - started)
    if returned.status != "reached":
        report.update(status="retraction_failed", reason=returned.reason)
        return report
    simulation._sample(process_frame, returned, force=True)
    contact_obstacle = None
    started = float(simulation.data.time)
    folded = simulation.move_folded(plane_center=np.mean(planner.vertices, axis=0),
                                    clearance=lambda q, **kwargs: planner.check_post_push_route(simulation, q, **kwargs),
                                    on_frame=process_frame,
                                    goal_check=lambda q: simulation.assess_route(q, lambda low, high, **kwargs:
                                        observer.check_route(low, high, planner.obstacles, **kwargs), start=q).status == "clear")
    report.update(folded={"status": folded.status, "reason": folded.reason,
                          "joints": None if folded.joints is None else folded.joints.tolist()},
                  folded_seconds=float(simulation.data.time) - started)
    if folded.status != "reached":
        report.update(status="folded_return_failed", reason=folded.reason)
        return report
    simulation._sample(process_frame, folded, force=True)
    simulation._motion_observer = None
    planner.end_motion()
    planner.resume_surface(timestamp=simulation.data.time)
    scan = continue_scan(planner, observer, simulation, verbose=verbose)
    report.update(status=scan.status, reason=scan.reason, scan=asdict(scan))
    return report


def continue_scan(planner, observer, simulation, *, verbose=False, release=False):
    """原扫描循环复用现有信念与机器人；调用者保有会话资源的生命周期。"""
    decision = None
    latest_observation = None
    surface_views = []
    boundary_views = []
    prescan_views = []
    prescan_grid_confirmed = 0

    def process_frame(frame, motion):
        nonlocal decision, latest_observation, prescan_grid_confirmed
        previous_edges = len(planner.edges)
        previous_relocations = planner.events.count("obstacle_relocated")
        previous_partitions = planner.events.count("obstacle_partitioned")
        previous_phase = planner.phase
        prescan_view = planner.active_view if previous_phase == "prescan" else None
        observed = observer.update(frame, reference_plane=planner.plane, grid=planner.grid,
                                   obstacle_beliefs=planner.obstacles)
        decision = planner.update(observed, motion)
        planner.remember_target_view(observed, motion.joints)
        if prescan_view is not None and prescan_view.kind == "folded_prescan" and motion.status == "reached":
            observer.remember_prescan(prescan_view.key, observed.obstacles, planner.frame_obstacle_ids)
        if (planner.events.count("obstacle_relocated") > previous_relocations
                or planner.events.count("obstacle_partitioned") > previous_partitions):
            observer.clear_prescan()
        if planner.grid is not None and previous_phase in ("prescan", "boundary"):
            for cells, identifiers in observer.prescan_evidence(planner.grid):
                prescan_grid_confirmed += planner.apply_grid(cells, obstacle_ids=identifiers, timestamp=frame.timestamp)
        if planner.grid is not None and observed.cells is None:
            cells = observer.grid_evidence(planner.grid, observed.obstacles)
            planner.apply_grid(cells, timestamp=frame.timestamp)
            observer.fill_target_grid(planner.grid, observed.obstacles, cells)
        if planner.grid is not None:
            planner.apply_target_grid(observer.target_cells)
        # A shape exit is requested on fresh accepted map updates, every simulated
        # second. The existing select_view/current-route path still certifies exit.
        checker = getattr(planner, 'check_target_search_stop', None)
        if (getattr(planner, '_periodic_search_stop_enabled', False)
                and decision.status not in ("incomplete", "retreat") and callable(checker)):
            checker(frame.timestamp)
        if (planner.phase == "surface" and planner.surface_exit_reason
                and decision.status not in ("incomplete", "retreat")):
            current = simulation.assess_route(simulation.joints,
                                              lambda low, high, **kwargs: observer.check_route(low, high, planner.obstacles, **kwargs))
            receipt = simulation._route_result(current, start_conflict=current.status == "unknown")
            decision = planner.select_view((), observed, receipt)
        latest_observation = observed
        if planner.events.count("obstacle_relocated") > previous_relocations:
            was_retracing = simulation.active_retrace
            simulation.invalidate_routes()
            if was_retracing:
                return "interrupt"
        if verbose:
            print(json.dumps({"frame": planner.frames, "time": frame.timestamp,
                              "motion": motion.status, "observed_edges": len(observed.edges),
                              "route_obstacle": motion.obstacle_id,
                              "obstacles": len(planner.obstacles), "stalled": planner.stalled,
                              "belief": [edge.kind for edge in planner.edges], "decision": decision.status,
                              "stage": planner.phase, "coverage": round(planner.coverage, 6),
                              "prescan_index": planner.prescan_index,
                              "camera": frame.camera_position.round(4).tolist(), "reason": decision.reason}, ensure_ascii=False), flush=True)
        if decision.status in ("complete", "incomplete"):
            return decision.status
        if decision.status == "retreat" and planner.phase == "surface":
            return "unknown"
        if previous_phase != planner.phase or (previous_phase == "boundary"
                and not planner.boundary_bootstrap
                and previous_edges > 0 and len(planner.edges) > previous_edges):
            return "interrupt"
        if simulation.active_retrace and planner.obstacles:
            evidence = simulation.assess_route(simulation.data.ctrl.copy(),
                                               lambda low, high, **kwargs: observer.check_route(low, high, planner.obstacles, retracing=True, **kwargs))
            if evidence.status != "clear":
                return evidence.status
        elif simulation.active_goal is not None and planner.obstacles:
            evidence = simulation.assess_remaining_route(
                                               lambda low, high, **kwargs: observer.check_route(low, high, planner.obstacles, **kwargs))
            if evidence.status != "clear":
                return evidence.status
        return None

    try:
        simulation._sample(process_frame, MotionResult("initial", simulation.camera_position), force=True)
        while decision.status not in ("complete", "incomplete"):
            route_check = lambda low, high, **kwargs: observer.check_route(low, high, planner.obstacles, **kwargs)
            candidates = ()
            prescan_failure = None
            requested_angles = decision.scan_angles
            if decision.status == "prescan":
                candidate = simulation.preview_prescan_view(decision.scan_angles, decision.view_key, route_check)
                if candidate is not None:
                    candidates = (candidate,)
                    decision = planner.select_prescan_view(candidate)
                elif simulation.last_route_evidence is not None:
                    rejected = simulation.last_route_evidence
                    at_start = simulation.assess_route(simulation.joints, route_check)
                    prescan_failure = simulation._route_result(rejected, start_conflict=at_start.status == "unknown")
                else:
                    prescan_failure = MotionResult("unreachable", simulation.camera_position,
                                                    "折叠预扫关节路线未通过限位或自碰撞检查")
            if decision.status == "survey":
                targets = planner.local_view_targets()
                center = (targets[0]["look_at"] if planner.phase == "boundary" and targets else
                          np.mean(planner.grid.centers, axis=0) if planner.grid is not None else None)
                current = simulation.assess_route(simulation.joints, route_check)
                evidence = simulation._route_result(current, start_conflict=current.status == "unknown")
                candidates = simulation.preview_views(targets, route_check, folded=True, plane_center=center,
                                                      retry_views=planner.retry_views(evidence))
                decision = planner.select_view(candidates, latest_observation, evidence)
                if decision.status in ("complete", "incomplete"):
                    break
                if decision.status == "survey":
                    decision = ScanDecision("incomplete", reason="没有可执行且有观测收益的安全视角")
                    break
            view = next((candidate for candidate in candidates if candidate.key == decision.view_key), None)
            if view is None and decision.joint_goal is not None:
                view = planner.active_view
            coverage_before = planner.coverage
            start_joints = simulation.joints
            previous_horizontal = simulation.route_checks["horizontal"]
            view_phase = planner.phase
            if prescan_failure is not None:
                motion = prescan_failure
            elif decision.status == "bootstrap":
                motion = simulation.bootstrap(process_frame, route_check)
            elif decision.status == "retreat":
                motion = simulation.retreat(process_frame,
                                             lambda low, high, **kwargs: observer.check_route(low, high, planner.obstacles, retracing=True, **kwargs))
            elif decision.status == "observe":
                motion = simulation.observe(process_frame, route_check)
            elif decision.joint_goal is not None:
                motion = simulation.move_view(decision, process_frame, route_check)
            else:
                motion = simulation.move_camera(decision.camera_position, decision.look_at, process_frame, route_check)
            if simulation.route_checks["horizontal"] > previous_horizontal:
                planner.events.append("horizontal_route_selected")
            if motion.status == "collision":
                decision = ScanDecision("incomplete", reason=motion.reason)
            elif decision.status not in ("complete", "incomplete") and motion.status != "observed":
                simulation._sample(process_frame, motion, force=True)
            if view is not None:
                receipt = {"key": view.key, "kind": view.kind,
                                      "joint_goal": np.asarray(view.joints).tolist(),
                                      "start_joints": start_joints.tolist(),
                                      "actual_joints": simulation.joints.tolist(),
                                      "camera_position": simulation.camera_position.tolist(),
                                      "motion": motion.status, "reason": motion.reason,
                                      "coverage_before": float(coverage_before), "coverage_after": float(planner.coverage),
                                      "time": float(simulation.data.time)}
                if view.kind in ("folded_prescan", "folded_entry"):
                    forward = -simulation.data.cam_xmat[simulation.camera_id].reshape(3, 3)[:, 2]
                    receipt.update(scan_angles=list(requested_angles),
                                   obstacles=len(planner.obstacles),
                                   known_heights=sum(item.height_known for item in planner.obstacles),
                                   actual_azimuth=float(np.rad2deg(np.arctan2(forward[1], forward[0]))),
                                   actual_elevation=float(np.rad2deg(np.arcsin(np.clip(forward[2], -1., 1.)))))
                    prescan_views.append(receipt)
                elif view_phase == "boundary":
                    boundary_views.append(receipt)
                else:
                    surface_views.append(receipt)
        belief = [{"kind": edge.kind, "anchor": edge.anchor.tolist(),
                   "direction": edge.direction.tolist(), "inward": edge.inward.tolist(),
                   "support_low": edge.support_low, "support_high": edge.support_high,
                   "low": float(edge.low) if np.isfinite(edge.low) else None,
                   "high": float(edge.high) if np.isfinite(edge.high) else None}
                  for edge in planner.edges]
        plane = None if planner.plane is None else {"origin": planner.plane.origin.tolist(),
                                                    "normal": planner.plane.normal.tolist()}
        obstacles = [{"id": item.identifier, "minimum": item.minimum.tolist(), "maximum": item.maximum.tolist(),
                      "possible_minimum": item.possible_minimum.tolist(), "possible_maximum": item.possible_maximum.tolist(),
                      "height_known": item.height_known, "last_seen": item.last_seen, "relocated": item.relocated,
                      "seam_range": item.seam_range}
                     for item in planner.obstacles]
        grid = None if planner.grid is None else {"shape": list(planner.grid.shape),
                                                  "resolution": float(planner.grid.resolution),
                                                  "states": planner.grid.states.tolist(),
                                                  "areas": planner.grid.areas.tolist(),
                                                  "centers": planner.grid.centers.tolist(),
                                                  "normal": planner.grid.normal.tolist()}
        return ScanRun(decision.status, decision.reason,
                       [vertex.tolist() for vertex in planner.vertices],
                       [edge.kind for edge in planner.edges], planner.events.copy(),
                       planner.frames, simulation.moves, float(simulation.data.time), belief, plane,
                       obstacles, simulation.route_checks.copy(), simulation.safety_stops,
                       grid, float(planner.coverage), planner.phase, planner.boundary_frames, planner.surface_frames, surface_views,
                       planner.prescan_frames, prescan_views, observer.prescan_peak_keyframes, prescan_grid_confirmed,
                       boundary_views, planner.surface_started_at, planner.coverage_90_at,
                       planner.last_grid_gain_at, planner.surface_finished_at, planner.surface_exit_reason,
                       _target_grid_snapshot(planner))
    finally:
        if release:
            observer.release()
            simulation.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="用腕部 RGB 与深度相机逐边扫描矩形工作平台")
    parser.add_argument("--max-frames", type=int, default=ScanConfig().max_frames)
    parser.add_argument("--quiet", action="store_true", help="只输出最终结果")
    parser.add_argument("--scene", type=Path, help="包含当前机器人与平台的场景 XML")
    parser.add_argument("--arm-motion", choices=("dynamic", "ideal"), default="dynamic",
                        help="dynamic：电机动力学；ideal：逐步严格沿规划关节轨迹运动")
    args = parser.parse_args()
    if args.max_frames < 1:
        parser.error("扫描帧数上限必须为正数")
    result = run_scan(replace(ScanConfig(), max_frames=args.max_frames), verbose=not args.quiet, scene=args.scene, arm_motion=args.arm_motion)
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    raise SystemExit(0 if result.status == "complete" else 2)
