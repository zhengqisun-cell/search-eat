"""动作条件下的障碍预测；环境只能从信念构建，不能复制外层模拟状态。

只载入自身 SO101 模型。机器人关节被输入轨迹约束，内层障碍由接触动力学
推进。100g/0.8 是公开的测试先验；输出带误差的预测，不产生相机栅格证据。
"""

from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

from planning import belief_bounds, check_planning_deadline, truncate_smaller_boxes


class BeliefGeometryConflict(ValueError):
    """已有尺寸和位置误差无法组成互不相交的初始实体。"""


@dataclass(frozen=True)
class PredictedObstacle:
    center: np.ndarray
    rotation: np.ndarray
    half_size: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    possible_minimum: np.ndarray
    possible_maximum: np.ndarray
    swept_minimum: np.ndarray
    swept_maximum: np.ndarray
    measurement_valid: bool = False
    unclipped_bounds: tuple | None = None


@dataclass(frozen=True)
class MotionForecast:
    fractions: np.ndarray
    minimums: dict
    maximums: dict
    final: dict
    object_contacts: frozenset = frozenset()
    initial: dict | None = None  # 名义实体初态；可能范围的中点不是接触模型中心。

    def bounds(self, first, last):
        left = max(0, int(np.searchsorted(self.fractions, first, side="right")) - 1)
        right = min(len(self.fractions), int(np.searchsorted(self.fractions, last, side="left")) + 1)
        return truncate_smaller_boxes({identifier: (values[left:right].min(axis=0),
                                                   self.maximums[identifier][left:right].max(axis=0))
                                       for identifier, values in self.minimums.items()})

    def interval(self, identifier, first, last):
        return self.bounds(first, last)[identifier]


class BeliefMotion:
    """输入信念和带时间的自身关节读数，返回当前位置及单独的历史扫过范围。"""

    def __init__(self, vertices, obstacles, joints, timestamp, *, target=None,
                 position_error=.002, angle_error=np.deg2rad(2.), mass=.1, friction=.8, arm_motion="dynamic"):
        if arm_motion not in ("dynamic", "ideal"):
            raise ValueError("机械臂运动模式必须为 dynamic 或 ideal")
        self.arm_motion = arm_motion
        points, q = np.asarray(vertices, dtype=float), np.asarray(joints, dtype=float)
        values = np.array([timestamp, position_error, angle_error, mass, friction])
        if (points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 3
                or not np.all(np.isfinite(points)) or q.shape != (6,) or not np.all(np.isfinite(q))
                or not np.all(np.isfinite(values)) or np.any(values[1:] < 0.) or mass <= 0.):
            raise ValueError("预测需要有限平台多边形、六关节读数、时间及有效物理先验")
        if np.ptp(points[:, 2]) > 1e-5:
            raise ValueError("当前预测器只处理水平支撑平台")
        self.position_error, self.angle_error = float(position_error), float(angle_error)
        self.last_q, self.timestamp = q.copy(), float(timestamp)
        self.last_velocity, self.last_control = np.zeros(6), q.copy()
        self.identifiers, self.dynamic, self.half = {}, set(), {}
        self.swept, self.initial, self.contacts, self.initial_error = {}, {}, set(), {}
        self.initial_rotation = {}
        self.measured = {}
        target_id = None if target is None else target.identifier
        if target is not None and (not np.isfinite(target.side) or target.side <= 0.
                                   or not np.isfinite(target.position_error) or target.position_error < 0.):
            raise ValueError("目标信念需要有效边长及独立的位置误差")
        spec = mujoco.MjSpec.from_file(str(Path(__file__).with_name("so101_new_calib.xml")))
        spec.option.timestep = .001
        spec.option.gravity = [0., 0., -9.81]
        spec.option.impratio = 20.
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        own = spec.compile()
        for index, geom in enumerate(spec.geoms):
            physical = bool(own.geom_contype[index] or own.geom_conaffinity[index])
            geom.contype, geom.conaffinity = (1, 2) if physical else (0, 0)
        low, high = points.min(axis=0), points.max(axis=0)
        table_top = float(high[2])
        low[2] -= .05
        spec.worldbody.add_geom(name="belief_platform", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=(low + high) / 2., size=(high - low) / 2.,
                                contype=2, conaffinity=3, friction=[.3, .005, .0001],
                                solref=[.005, 1.], solimp=[.99, .999, .0001, .5, 2.])
        obstacles = tuple(obstacles)
        placement = truncate_smaller_boxes({item.identifier: (item.possible_minimum, item.possible_maximum)
                                           for item in obstacles})
        placed = []

        def box_axes(rotation, other_rotation):
            axes = np.vstack((rotation.T, other_rotation.T,
                np.cross(rotation.T[:, None, :], other_rotation.T[None, :, :]).reshape(-1, 3)))
            lengths = np.linalg.norm(axes, axis=1)
            return axes[lengths > 1e-12] / lengths[lengths > 1e-12, None]

        def overlaps(center, rotation, half):
            for other_center, other_rotation, other_half in placed:
                axes = box_axes(rotation, other_rotation)
                gaps = (abs(axes @ (center - other_center)) - abs(axes @ rotation) @ half
                        - abs(axes @ other_rotation) @ other_half)
                if np.max(gaps) < -1e-12:
                    return True
            return False

        def separated_center(center, rotation, half, allowed):
            # 裁剪的是占用投影，不是实体尺寸。只在原误差矩形内平移小实体，
            # 用定向盒的分离轴检查所有已放置实体，保留高度、旋转和完整尺寸。
            groups, lines = [], []
            for other_center, other_rotation, other_half in placed:
                axes = box_axes(rotation, other_rotation)
                radii = abs(axes @ rotation) @ half + abs(axes @ other_rotation) @ other_half
                offsets = axes @ (center - other_center)
                normals = np.vstack((axes[:, :2], -axes[:, :2]))
                required = np.r_[radii - offsets, radii + offsets]
                spans = abs(normals) @ allowed
                groups.append((axes[:, :2], offsets, radii))
                if np.any(required <= -spans):
                    continue  # 整个位置误差范围都已与此实体分离。
                if np.all(required > spans + 1e-12):
                    return None
                lengths = np.linalg.norm(normals, axis=1)
                active = (abs(required) <= spans + 1e-12) & (lengths > 1e-12)
                lines.extend(np.c_[normals[active] / lengths[active, None], required[active] / lengths[active]])
            lines.extend([[1., 0., allowed[0]], [1., 0., -allowed[0]],
                          [0., 1., allowed[1]], [0., 1., -allowed[1]]])
            lines = np.array(lines)
            candidates = [np.zeros(2), *(lines[:, :2] * lines[:, 2, None])]
            # 可行集合由这些分离边界和误差矩形组成。最近位置只能是原点、
            # 单边界的垂足或两边界交点；无需采样或扩大位置误差。
            for index, (x, y, distance) in enumerate(lines):
                others = lines[index + 1:]
                determinants = x * others[:, 1] - y * others[:, 0]
                valid = abs(determinants) > 1e-12
                others, determinants = others[valid], determinants[valid]
                candidates.extend(np.c_[(distance * others[:, 1] - y * others[:, 2]) / determinants,
                                         (x * others[:, 2] - distance * others[:, 0]) / determinants])
            candidates = np.array(candidates)
            candidates = np.clip(candidates[np.all(abs(candidates) <= allowed + 1e-12, axis=1)], -allowed, allowed)
            valid = np.ones(len(candidates), dtype=bool)
            for axes, offsets, radii in groups:
                valid &= np.max(abs(candidates @ axes.T + offsets) - radii, axis=1) >= -1e-12
            candidates = candidates[valid]
            if not len(candidates):
                return None
            result = center.copy()
            result[:2] += candidates[np.argmin(np.sum(candidates ** 2, axis=1))]
            return None if overlaps(result, rotation, half) else result

        # 与信念裁剪相同：保留较大实体，必要时在小实体已有误差内选择名义位置。
        for item in sorted(obstacles, key=lambda value: (-float(np.prod(
                value.possible_maximum - value.possible_minimum)), value.identifier)):
            if item.identifier in self.identifiers:
                raise ValueError("预测世界的实体编号必须唯一")
            a, b = (np.asarray(value) for value in belief_bounds(item))
            if a.shape != (3,) or b.shape != (3,) or not np.all(np.isfinite([a, b])) or np.any(b <= a):
                raise ValueError("障碍信念必须具有有限且非退化的范围")
            a, b = a.copy(), b.copy()
            # 支撑物的底面来自平台信念；相机剔除的约2mm薄层不是悬空证据。
            if abs(a[2] - table_top) <= .003:
                a[2] = table_top
            known = bool(item.height_known or item.identifier == target_id)
            if not known:
                b[2] = max(b[2], .75)  # 只作静态高柱体，不能冒充已知物高。
            center, rotation, half = (a + b) / 2., np.eye(3), (b - a) / 2.
            previous = getattr(item, "motion_pose", None)
            if known and previous is None and item.identifier != target_id:
                measured_a = np.asarray(item.minimum, dtype=float)
                measured_b = np.asarray(item.maximum, dtype=float)
                # 阴影外包是可能占用，不是已知实体尺寸。较完整的实测水平外包
                # 只用于名义接触模型；未见部分仍完整留在下面的上下界误差中。
                # 薄侧面不足以建立水平盒子，继续使用原保守外包。
                if np.all(measured_b[:2] - measured_a[:2] > 2. * position_error):
                    center[:2] = (measured_a[:2] + measured_b[:2]) / 2.
                    half[:2] = (measured_b[:2] - measured_a[:2]) / 2.
            if item.identifier == target_id:
                previous = target.center, target.rotation, np.full(3, target.side / 2.)
            if previous is not None and known:
                center, rotation, half = (np.array(value, dtype=float, copy=True) for value in previous)
                if (center.shape != (3,) or rotation.shape != (3, 3) or half.shape != (3,)
                        or not np.all(np.isfinite([center, half])) or not np.all(np.isfinite(rotation))
                        or np.any(half <= 0.) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)):
                    raise ValueError("保存的障碍预测位姿和局部尺寸必须有效")
            if item.identifier == target_id and abs(a[2] - table_top) <= .003:
                # 部分侧面的中点不是完整物体中心。支撑与尺寸先验用于初始化，
                # 避免内层模型自身的沉降被算成外层动作；位置误差仍完整保留。
                center[2] = table_top + float((abs(rotation) @ half)[2])
            if overlaps(center, rotation, half):
                extent = abs(rotation) @ half
                allowed = target.error_xyz[:2] if item.identifier == target_id else np.full(2, position_error)
                clipped_a, clipped_b = placement[item.identifier]
                left = np.maximum(clipped_a[:2] + extent[:2], center[:2] - allowed)
                right = np.minimum(clipped_b[:2] - extent[:2], center[:2] + allowed)
                incompatible = np.any(left > right + 1e-12)
                candidate = None if incompatible else np.r_[np.clip(center[:2], left, np.maximum(left, right)), center[2]]
                if candidate is None or overlaps(candidate, rotation, half):
                    candidate = separated_center(center, rotation, half, allowed)
                if candidate is None:
                    reason = "的尺寸、裁剪范围和位置误差不兼容" if incompatible else "在已有位置误差内仍与其他实体相交"
                    raise BeliefGeometryConflict(f"实体{item.identifier}{reason}")
                center = candidate
            placed.append((center.copy(), rotation.copy(), half.copy()))
            nominal_a, nominal_b = center - abs(rotation) @ half, center + abs(rotation) @ half
            lower_error, upper_error = np.maximum(nominal_a - a, 0.), np.maximum(b - nominal_b, 0.)
            if item.identifier == target_id:
                lower_error = np.maximum(lower_error, target.error_xyz)
                upper_error = np.maximum(upper_error, target.error_xyz)
            self.initial_error[item.identifier] = lower_error, upper_error
            self.initial_rotation[item.identifier] = rotation.copy()
            body = spec.worldbody.add_body(name=f"belief_{item.identifier}", pos=center)
            if known:
                for axis, vector in zip("xyz", np.eye(3)):
                    body.add_joint(name=f"belief_{item.identifier}_{axis}",
                                   type=mujoco.mjtJoint.mjJNT_SLIDE, axis=vector,
                                   damping=0., frictionloss=0., armature=0.)
                body.add_joint(name=f"belief_{item.identifier}_yaw", type=mujoco.mjtJoint.mjJNT_HINGE,
                               axis=[0., 0., 1.], damping=0., frictionloss=0., armature=0.)
                self.dynamic.add(item.identifier)
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, rotation.ravel())
            body.add_geom(name=f"belief_{item.identifier}_col", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=half, quat=quaternion, mass=.006 if item.identifier == target_id else mass,
                          contype=2, conaffinity=3, friction=[friction, .005, .0001],
                          solref=[.005, 1.], solimp=[.99, .999, .0001, .5, 2.])
            self.identifiers[item.identifier] = body.name
            self.half[item.identifier] = half.copy()
            self.initial[item.identifier] = (nominal_a.copy(), nominal_b.copy())
            self.swept[item.identifier] = (a.copy(), b.copy())
        self.model = spec.compile()
        from simulation import configure_arm_motion
        configure_arm_motion(self.model, arm_motion=self.arm_motion)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:6] = q
        self.data.time = float(timestamp)
        self._geom_ids = {identifier: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,
                                                     f"{name}_col") for identifier, name in self.identifiers.items()}
        self._joint_ids = {identifier: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT,
                                                       f"{name}_x") for identifier, name in self.identifiers.items()
                           if identifier in self.dynamic}
        self._objects_by_geom = {geom: identifier for identifier, geom in self._geom_ids.items()}
        self._geom_names = tuple(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom)
                                 or f"robot_geom_{geom}" for geom in range(self.model.ngeom))
        self._object_geoms = np.zeros(self.model.ngeom, dtype=bool)
        self._object_geoms[list(self._objects_by_geom)] = True
        self._contact_pairs = np.zeros((self.model.ngeom, self.model.ngeom), dtype=bool)
        mujoco.mj_forward(self.model, self.data)

    def state(self):
        """所有数组都是副本；调用者不能通过结果修改内层模型。"""
        result = {}
        for identifier, geom in self._geom_ids.items():
            center = self.data.geom_xpos[geom].copy()
            rotation = self.data.geom_xmat[geom].reshape(3, 3).copy()
            half = self.half[identifier]
            extent = abs(rotation) @ half
            # 旋转误差的位移上界，包含区间内所有角度，而非只检查两个端点。
            reference = self.measured.get(identifier)
            anchor, anchor_rotation = (reference if reference is not None else
                                      ((sum(self.initial[identifier]) / 2.), self.initial_rotation[identifier]))
            moved = np.linalg.norm(center[:2] - anchor[:2])
            relative = rotation @ anchor_rotation.T
            moved += np.linalg.norm(half[:2]) * abs(np.arctan2(relative[1, 0], relative[0, 0]))
            scale = min(1., moved / .002)
            error = np.full(3, self.position_error * scale)
            source_low, source_high = self.initial_error[identifier]
            radius = np.linalg.norm(half[:2] + np.maximum(source_low[:2], source_high[:2]))
            error[:2] += radius * self.angle_error * scale
            error[2] = 0.
            # 未见形状随实体转动，既保留原世界轴误差，也包住转动后的余量。
            turn = rotation @ self.initial_rotation[identifier].T
            positive, negative = np.maximum(turn, 0.), np.maximum(-turn, 0.)
            source_low, source_high = (np.maximum(source_low, positive @ source_low + negative @ source_high),
                                       np.maximum(source_high, positive @ source_high + negative @ source_low))
            # 已有上下界误差分别保留；固定竖直余量也只计一次。
            lower_error, upper_error = (np.maximum(value, [0., 0., .0001]) + error
                                        for value in (source_low, source_high))
            a, b = center - extent, center + extent
            swept_a, swept_b = self.swept[identifier]
            measurement_valid = bool(reference is not None and
                                      np.linalg.norm(center - reference[0])
                                      + np.linalg.norm(half) * np.linalg.norm(rotation - reference[1], ord=2)
                                      <= self.position_error)
            result[identifier] = PredictedObstacle(center, rotation, half.copy(), a, b,
                                                  a - lower_error, b + upper_error, swept_a.copy(), swept_b.copy(), measurement_valid)
        bounds = truncate_smaller_boxes({identifier: belief_bounds(item) for identifier, item in result.items()})
        for identifier, item in result.items():
            low, high = bounds[identifier]
            if not np.array_equal(low, item.possible_minimum) or not np.array_equal(high, item.possible_maximum):
                result[identifier] = replace(item, possible_minimum=low, possible_maximum=high,
                                             unclipped_bounds=(item.possible_minimum, item.possible_maximum))
        return result

    def _record_contacts(self):
        contacts = self.data.contact
        first, second = contacts.geom1, contacts.geom2
        # 共享边界会产生约1e-17m的浮点负零；仅忽略1pm以内的数值误差。
        # 每步仍读取所有当前接触，真实负间距事件与接触去重规则保持不变。
        fresh = (~(contacts.dist >= -1e-12) & (self._object_geoms[first] | self._object_geoms[second])
                 & ~self._contact_pairs[first, second])
        for first, second in contacts.geom[fresh]:
            if not self._contact_pairs[first, second]:
                self.contacts.add(tuple(sorted((self._geom_names[first], self._geom_names[second]))))
                self._contact_pairs[first, second] = self._contact_pairs[second, first] = True

    def _update_swept(self, state):
        for identifier, item in state.items():
            a, b = self.swept[identifier]
            low, high = belief_bounds(item)
            self.swept[identifier] = (np.minimum(a, low), np.maximum(b, high))

    def rollout(self, path, duration, *, deadline=None):
        """复用自身位置伺服参数预演整条动作，保存每一物理步的占用预测。"""
        check_planning_deadline(deadline)
        route = np.asarray(path, dtype=float)
        if (route.ndim != 2 or route.shape[1:] != (6,) or len(route) < 2
                or not np.all(np.isfinite(route)) or not np.isfinite(duration) or duration <= 0.):
            raise ValueError("预演需要完整有限关节路线和正持续时间")
        if np.max(abs(self.last_q - route[0])) > 1e-7:
            raise ValueError("预演路线必须从预测世界的自身起点开始")
        start = self.timestamp
        steps = int(np.ceil(duration / self.model.opt.timestep))
        fractions, states = [0.], [self.state()]
        for index in range(steps + 501):
            check_planning_deadline(deadline)
            fraction = min(1., (index + 1) / steps)
            eased = fraction ** 3 * (10 - 15 * fraction + 6 * fraction ** 2)
            segment = min(int(eased * (len(route) - 1)), len(route) - 2)
            within = eased * (len(route) - 1) - segment
            self.data.ctrl[:] = route[segment] + within * (route[segment + 1] - route[segment])
            from simulation import step_arm
            step_arm(self.model, self.data, self.data.ctrl, arm_motion=self.arm_motion)
            self._record_contacts()
            mujoco.mj_forward(self.model, self.data)
            state = self.state()
            self._update_swept(state)
            fractions.append(eased)
            states.append(state)
        self.last_q, self.timestamp = self.data.qpos[:6].copy(), float(self.data.time)
        self.last_velocity, self.last_control = self.data.qvel[:6].copy(), self.data.ctrl.copy()
        if self.timestamp <= start or not np.all(np.isfinite(self.data.qpos)):
            raise ValueError("预演未得到有限向前的物理状态")
        names = {f"belief_{identifier}_col": identifier for identifier in self.identifiers}
        object_contacts = frozenset(tuple(sorted((names[a], names[b]))) for a, b in self.contacts
                                    if a in names and b in names)
        minimums, maximums = {}, {}
        for identifier in self.identifiers:
            bounds = []
            for index, state in enumerate(states):
                if index % 64 == 0:
                    check_planning_deadline(deadline)
                bounds.append(belief_bounds(state[identifier]))
            minimums[identifier] = np.array([value[0] for value in bounds])
            maximums[identifier] = np.array([value[1] for value in bounds])
        check_planning_deadline(deadline)
        return MotionForecast(np.asarray(fractions), minimums, maximums, self.state(), object_contacts, states[0])

    def advance(self, joints, timestamp, *, velocity=None, control=None):
        q, now = np.asarray(joints, dtype=float), float(timestamp)
        if q.shape != (6,) or not np.all(np.isfinite(q)) or not np.isfinite(now) or now < self.timestamp - 1e-9:
            raise ValueError("预测需要有限且按时间递增的六关节读数")
        duration = now - self.timestamp
        if duration <= 1e-10:
            if np.max(abs(q - self.last_q)) > 1e-7:
                raise ValueError("同一时间不能具有不同的机械臂占用")
            return self.state()
        count = max(1, int(np.ceil(duration / .001 - 1e-8)))
        self.model.opt.timestep = duration / count
        speed = (q - self.last_q) / duration if velocity is None else np.asarray(velocity, dtype=float)
        command = q if control is None else np.asarray(control, dtype=float)
        if (speed.shape != (6,) or command.shape != (6,)
                or not np.all(np.isfinite([speed, command]))):
            raise ValueError("自身速度和控制命令必须是六个有限数值")
        for index in range(count):
            fraction = index / count
            self.data.qpos[:6] = self.last_q + index / count * (q - self.last_q)
            self.data.qvel[:6] = (speed if velocity is None else
                                  self.last_velocity + fraction * (speed - self.last_velocity))
            self.data.ctrl[:] = self.last_control + (index + 1) / count * (command - self.last_control)
            from simulation import step_arm
            step_arm(self.model, self.data, self.last_q + (index + 1) / count * (q - self.last_q),
                     arm_motion=self.arm_motion)
            self._record_contacts()
        self.last_q, self.timestamp = q.copy(), now
        self.last_velocity, self.last_control = speed.copy(), command.copy()
        self.data.qpos[:6] = q
        self.data.qvel[:6] = speed
        self.data.time = now
        mujoco.mj_forward(self.model, self.data)
        if not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)):
            raise ValueError("内层动作预测产生了非有限状态")
        self._update_swept(self.state())
        return self.state()

    def correct(self, identifier, minimum, maximum, *, possible_minimum=None, possible_maximum=None):
        """部分点只约束位置，不把薄侧面当作物体尺寸，也不恢复动作前位置。"""
        if identifier not in self.dynamic:
            return
        a, b = np.asarray(minimum, dtype=float), np.asarray(maximum, dtype=float)
        if a.shape != (3,) or b.shape != (3,) or not np.all(np.isfinite([a, b])) or np.any(b < a):
            raise ValueError("观测修正需要有限的点包围盒")
        bounds = None
        if possible_minimum is not None or possible_maximum is not None:
            low, high = np.asarray(possible_minimum, dtype=float), np.asarray(possible_maximum, dtype=float)
            if (low.shape != (3,) or high.shape != (3,) or not np.all(np.isfinite([low, high]))
                    or np.any(high < low) or np.any(low > a + 1e-12) or np.any(high < b - 1e-12)):
                raise ValueError("观测的可能范围必须有限且包含实测点包围盒")
            bounds = low, high
        state = self.state()[identifier]
        extent = (state.maximum - state.minimum) / 2.
        lower, upper = b - extent, a + extent
        delta = np.clip(state.center, np.minimum(lower, upper), np.maximum(lower, upper)) - state.center
        delta[2] = 0.  # 未看到底面或顶面时不能用侧面重心改变支撑高度。
        address = self.model.jnt_qposadr[self._joint_ids[identifier]]
        self.data.qpos[address:address + 3] += delta
        if np.linalg.norm(delta) > self.position_error:
            dof = self.model.jnt_dofadr[self._joint_ids[identifier]]
            self.data.qvel[dof:dof + 4] = 0.
            self.data.qacc_warmstart[:] = 0.
        mujoco.mj_forward(self.model, self.data)
        corrected = self.state()[identifier]
        low, high = (value.copy() for value in belief_bounds(corrected))
        if bounds is not None:
            # 新观测只能收紧它能约束的方向；完整已知形状与实测点都保留。
            low[:2] = np.minimum(np.minimum(corrected.minimum[:2], a[:2]),
                                np.maximum(low[:2], bounds[0][:2]))
            high[:2] = np.maximum(np.maximum(corrected.maximum[:2], b[:2]),
                                 np.minimum(high[:2], bounds[1][:2]))
        self.initial_error[identifier] = (np.maximum(corrected.minimum - low, 0.),
                                          np.maximum(high - corrected.maximum, 0.))
        # 动作初始位置与历史扫过范围不变；仅重新锚定后续未观测运动的误差。
        self.measured[identifier] = corrected.center.copy(), corrected.rotation.copy()
        self._update_swept(self.state())
