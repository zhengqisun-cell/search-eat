"""Guarded execution, force feedback, and audit telemetry for pushes.

Inputs / 输入:
    A planned ``PushPlan``, MuJoCo robot state, contact guards, and optional
    viewer/telemetry callbacks.

Outputs / 输出:
    Structured execution dictionaries preserving the legacy caller contract.
    In the default ``privileged_simulator`` experiment mode, simulator contact
    force, contact identity, and blocker displacement are also execution
    feedback. ``observable_effort`` restores the robot-observable alternative.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import config as cfg
import evaluate_grasp_shapes as eval_shapes
from push_planning import (
    PushPlan,
    _push_forbidden_contact_geom_ids,
    _push_position_site_name,
    moving_root_shove_graze_tolerance,
    postcontact_pad_proxy_contact_ignored,
    postcontact_root_contact_allowed,
    push_contact_geom_names,
    push_waypoint_errors_acceptable,
    solve_push_waypoints,
)


# Offline/video telemetry / 离线与视频遥测


def push_contact_position(model, data, site_name: str) -> np.ndarray:
    """Return a real or virtual pushing TCP position.

    ``pad_midpoint`` is the average of the two fingertip sites and therefore
    needs no MJCF site. Other names preserve the normal MuJoCo-site behavior.

    English contract / 英文契约:
        Purpose: expose one position interface for pad, root, and dual-tip push.
        Inputs: robot model, forwarded state, and contact-site name.
        Output: three-dimensional world position of that real or virtual TCP.
        Side effects: none.

    中文契约：
        用途：为夹垫、固定根部和双爪尖推动提供统一的位置接口。
        输入：机器人模型、已完成正运动学的状态和接触点名称。
        输出：真实或虚拟推动 TCP 的三维世界坐标。
        副作用：无。``pad_midpoint`` 直接取两爪尖位置平均值，不修改 MJCF。
    """

    if str(site_name) == "pad_midpoint":
        fixed = np.asarray(
            data.site_xpos[model.site("fixed_pad").id], dtype=np.float64
        )
        moving = np.asarray(
            data.site_xpos[model.site("moving_pad").id], dtype=np.float64
        )
        return 0.5 * (fixed + moving)
    return np.asarray(data.site_xpos[model.site(str(site_name)).id], dtype=np.float64)


def push_progress_metrics(
    direction: np.ndarray,
    planned_distance: float,
    blocker_start: np.ndarray,
    blocker_current: np.ndarray,
    pad_start_projection: float | None,
    pad_current_projection: float,
) -> dict[str, float]:
    """Compute display-only push progress from an execution snapshot.

    Inputs are the planned XY direction/distance, the blocker's start/current
    world position, and fixed-pad projections. Blocker pose is simulator truth
    and must only be used for recording or offline audit, never planning.

    English contract / 英文契约:
        Purpose: ``push_progress_metrics`` implements the push progress metrics step.
        Inputs: ``direction``, ``planned_distance``, ``blocker_start``, ``blocker_current``, ``pad_start_projection``, ``pad_current_projection``.
        Output: Returns ``dict[str, float]``.
        Flow: directly calls ``np.asarray``, ``np.linalg.norm``, ``float``, ``max``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``push_progress_metrics`` 实现推动`progress``metrics`步骤。
        输入：``direction``、``planned_distance``、``blocker_start``、``blocker_current``、``pad_start_projection``、``pad_current_projection``。
        输出：返回 ``dict[str, float]``。
        流程：直接调用 ``np.asarray``、``np.linalg.norm``、``float``、``max``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    push_dir = np.asarray(direction, dtype=float)[:2]
    push_dir /= np.linalg.norm(push_dir) + 1e-9
    delta = np.asarray(blocker_current, dtype=float) - np.asarray(blocker_start, dtype=float)
    along = float(delta[:2] @ push_dir)
    lateral_vector = delta[:2] - along * push_dir
    planned = max(float(planned_distance), 0.0)
    pad_advance = 0.0 if pad_start_projection is None else float(pad_current_projection - pad_start_projection)
    return {
        "planned_distance": planned,
        "actual_push_distance": along,
        "lateral_drift": float(np.linalg.norm(lateral_vector)),
        "vertical_drift": float(delta[2]),
        "remaining_distance": planned - along,
        "distance_error": along - planned,
        "completion_ratio": along / planned if planned > 1e-9 else 0.0,
        "pad_advance": pad_advance,
    }


def body_tilt_deg(
    data,
    body_id: int,
    reference_up: np.ndarray | None = None,
) -> float:
    """Return body tilt from its initial upright axis for offline audit.

    Input / 输入:
        Forwarded MuJoCo ``data``, a body id, and an optional reference local-Z
        axis in world coordinates.
    Output / 输出:
        The unsigned angle in degrees. Lightweight test doubles without
        ``xmat`` return ``0``.
    Side effects / 副作用:
        None. This simulator-truth metric is written to diagnostics only and
        never enters planning or control.

        返回物体当前局部 Z 轴相对初始 Z 轴的无符号倾角。该仿真
        真值只用于离线对比，不会回流到规划或控制。
    """

    if not hasattr(data, "xmat"):
        return 0.0
    rotation = np.asarray(data.xmat[int(body_id)], dtype=float).reshape(3, 3)
    current_up = rotation[:, 2]
    reference = (
        np.array([0.0, 0.0, 1.0], dtype=float)
        if reference_up is None
        else np.asarray(reference_up, dtype=float)
    )
    denominator = float(np.linalg.norm(current_up) * np.linalg.norm(reference))
    if denominator <= 1e-12:
        return 0.0
    cosine = float(np.clip(current_up @ reference / denominator, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


@dataclass
class ObjectMotionEnvelope:
    """Track 10 ms velocity windows for every task object.

    English contract:
        Inputs: MuJoCo model/data plus configured window, speed, and speed-change
        limits. Only target/clutter body positions are sampled.
        Output: per-object maxima and the first envelope violation.
        Side effects: updates in-memory audit state only; it never supplies a
        pose to perception or planning.

    中文契约：
        输入：MuJoCo 模型/状态，以及时间窗、速度和速度变化上限。
        输出：每个目标/障碍的最大滤波速度、最大速度变化和首个越界事件。
        副作用：只更新内存审计状态；物体位姿不会回流到感知或规划。
    """

    model: object
    data: object
    window_s: float = cfg.OBJECT_MOTION_WINDOW_S
    max_speed: float = cfg.OBJECT_MOTION_MAX_SPEED
    max_delta_speed: float = cfg.OBJECT_MOTION_MAX_DELTA_SPEED
    stable_windows_required: int = cfg.OBJECT_MOTION_STABLE_WINDOWS
    retreat_delta_confirm_windows: int = (
        cfg.OBJECT_MOTION_RETREAT_DELTA_CONFIRM_WINDOWS
    )

    def __post_init__(self) -> None:
        """Initialize per-entity motion windows after the scene is stable.

        在场景稳定后，为目标和每个障碍初始化独立的运动时间窗。
        """

        now = float(getattr(self.data, "time", 0.0))
        self._states: dict[str, dict[str, object]] = {}
        # Lightweight unit-test adapters may expose only the selected blocker
        # geom. In that case the envelope is simply empty; production MuJoCo
        # models always expose ``nbody`` and named task bodies.
        # 轻量单元测试替身可能只提供当前障碍 geom，此时运动包络自然为空。
        for body_id in range(int(getattr(self.model, "nbody", 0))):
            name = self.model.body(body_id).name or ""
            if name != "target_body" and not name.startswith("clutter_"):
                continue
            position = np.asarray(self.data.xpos[body_id], dtype=float).copy()
            self._states[str(name)] = {
                "body_id": int(body_id),
                "window_time": now,
                "window_position": position,
                "previous_velocity": None,
                "max_speed_m_s": 0.0,
                "max_delta_speed_m_s": 0.0,
                "samples": 0,
                "armed": False,
                "stable_windows": 0,
                "delta_violation_streak": 0,
                "delta_violation_phase": None,
            }
        self.violations: list[dict[str, object]] = []
        self.delta_speed_excursions: list[dict[str, object]] = []

    def observe(self, phase: str) -> None:
        """Close elapsed windows and update per-object motion maxima.

        当一个时间窗达到 10 ms 时计算三维平均速度，再与上一窗口
        的速度向量比较。不足一窗的仿真步不会产生误报。
        """

        now = float(getattr(self.data, "time", 0.0))
        window = max(float(self.window_s), 1e-6)
        for name, state in self._states.items():
            elapsed = now - float(state["window_time"])
            if elapsed + 1e-12 < window:
                continue
            body_id = int(state["body_id"])
            position = np.asarray(self.data.xpos[body_id], dtype=float).copy()
            velocity = (
                position - np.asarray(state["window_position"], dtype=float)
            ) / max(elapsed, 1e-9)
            speed = float(np.linalg.norm(velocity))
            previous = state["previous_velocity"]
            delta_speed = (
                0.0
                if previous is None
                else float(np.linalg.norm(velocity - np.asarray(previous, dtype=float)))
            )
            state["window_time"] = now
            state["window_position"] = position
            state["previous_velocity"] = velocity
            state["max_speed_m_s"] = max(float(state["max_speed_m_s"]), speed)
            state["max_delta_speed_m_s"] = max(
                float(state["max_delta_speed_m_s"]), delta_speed
            )
            state["samples"] = int(state["samples"]) + 1
            speed_violation = speed > float(self.max_speed)
            delta_violation = (
                previous is not None
                and delta_speed > float(self.max_delta_speed)
            )
            if not bool(state["armed"]):
                if not speed_violation and not delta_violation:
                    state["stable_windows"] = int(state["stable_windows"]) + 1
                    if int(state["stable_windows"]) >= max(
                        int(self.stable_windows_required),
                        1,
                    ):
                        state["armed"] = True
                else:
                    state["stable_windows"] = 0
                # Stabilization samples establish the baseline; they are not
                # attributed to the physical action that follows.
                # 稳定化样本只用于建立基线，不归因于随后执行的物理动作。
                continue

            phase_name = str(phase)
            delta_confirm_required = (
                max(int(self.retreat_delta_confirm_windows), 1)
                if phase_name == "retreat"
                else 1
            )
            if state["delta_violation_phase"] != phase_name:
                state["delta_violation_streak"] = 0
                state["delta_violation_phase"] = phase_name
            if delta_violation:
                state["delta_violation_streak"] = (
                    int(state["delta_violation_streak"]) + 1
                )
                delta_confirmed = (
                    int(state["delta_violation_streak"])
                    >= delta_confirm_required
                )
                # Preserve isolated retreat spikes for diagnosis without
                # turning them into accepted safety violations. This keeps the
                # final JSON honest while preventing one solver-settling frame
                # from stranding the arm beside the blocker.
                # 保留孤立回撤尖峰供诊断，但不将它计为已确认的安全越界，
                # 避免接触求解器一帧回稳就把机械臂留在障碍旁。
                self.delta_speed_excursions.append(
                    {
                        "entity": name,
                        "phase": phase_name,
                        "sim_time_s": now,
                        "speed_change_m_s": delta_speed,
                        "speed_change_limit_m_s": float(self.max_delta_speed),
                        "consecutive_windows": int(
                            state["delta_violation_streak"]
                        ),
                        "required_windows": int(delta_confirm_required),
                        "confirmed": bool(delta_confirmed),
                    }
                )
            else:
                state["delta_violation_streak"] = 0
                delta_confirmed = False

            if speed_violation or delta_confirmed:
                if speed_violation and delta_confirmed:
                    reason = "absolute_speed_and_confirmed_delta_speed"
                elif speed_violation:
                    reason = "absolute_speed"
                else:
                    reason = "confirmed_delta_speed"
                self.violations.append(
                    {
                        "entity": name,
                        "phase": phase_name,
                        "sim_time_s": now,
                        "reason": reason,
                        "filtered_speed_m_s": speed,
                        "speed_change_m_s": delta_speed,
                        "speed_limit_m_s": float(self.max_speed),
                        "speed_change_limit_m_s": float(self.max_delta_speed),
                        "delta_speed_consecutive_windows": int(
                            state["delta_violation_streak"]
                        ),
                        "delta_speed_required_windows": int(
                            delta_confirm_required
                        ),
                    }
                )

    def latest_violation(self) -> dict[str, object] | None:
        """Return the newest violation, if any. / 返回最新越界事件。"""

        return dict(self.violations[-1]) if self.violations else None

    @property
    def violation_count(self) -> int:
        """Return the number of recorded windows outside the envelope.

        返回已记录的越界时间窗数。
        """

        return len(self.violations)

    def summary(self) -> dict[str, object]:
        """Return JSON-safe acceptance evidence. / 返回可写入 JSON 的验收证据。"""

        entities = {
            name: {
                "max_filtered_speed_m_s": float(state["max_speed_m_s"]),
                "max_speed_change_m_s": float(state["max_delta_speed_m_s"]),
                "window_samples": int(state["samples"]),
                "armed": bool(state["armed"]),
                "stable_windows": int(state["stable_windows"]),
                "delta_speed_violation_streak": int(
                    state["delta_violation_streak"]
                ),
            }
            for name, state in self._states.items()
        }
        return {
            "object_motion_window_s": float(self.window_s),
            "object_motion_speed_limit_m_s": float(self.max_speed),
            "object_motion_speed_change_limit_m_s": float(self.max_delta_speed),
            "object_motion_retreat_delta_confirm_windows": int(
                max(int(self.retreat_delta_confirm_windows), 1)
            ),
            "object_motion_entities": entities,
            "object_motion_delta_speed_excursions": list(
                self.delta_speed_excursions
            ),
            "object_motion_violations": list(self.violations),
            "object_motion_envelope_passed": not bool(self.violations),
        }


@dataclass
class PushExecutionTelemetry:
    """Live push telemetry shared by recordings and feedback adapters.

    Simulator truth remains excluded from geometric planning. In the explicitly
    configured ``privileged_simulator`` mode, the executor may read the same
    pose/force state for low-level contact, sliding, and force-limit feedback.
    """

    model: object
    data: object
    plan: PushPlan
    blocker_geom_id: int
    base_overlay: object = None
    sample_callback: object = None
    phase: str = "planning"
    status: str = "running"
    stop_reason: str = "running"
    motion_state: str = "unobserved"
    blocker_started_moving: bool = False
    force: float = 0.0
    force_peak: float = 0.0
    force_target: float | None = None
    effort_max: float = 0.0
    effort_target: float | None = None
    pad_start_projection: float | None = None
    pad_advance_peak: float = 0.0
    push_end_metrics: dict[str, float] | None = None
    phase_end_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    robot_joint_history: dict[str, list[np.ndarray]] = field(default_factory=dict)
    trace: list[dict[str, float | str]] = field(default_factory=list)
    trace_dropped_samples: int = 0
    unplanned_contact_events: list[dict[str, object]] = field(default_factory=list)
    motion_damping_steps: int = 0
    peak_instantaneous_blocker_speed_m_s: float = 0.0
    peak_force_contacts: list[str] = field(default_factory=list)
    max_blocker_tilt_deg: float = 0.0

    def __post_init__(self) -> None:
        """Implement the module's post init operation.

        实现本模块的`post``init`功能。

        English contract / 英文契约:
            Purpose: ``PushExecutionTelemetry.__post_init__`` implements the post init step.
            Inputs: ``self``.
            Output: Returns ``None``.
            Flow: directly calls ``int``, ``np.asarray(self.data.xpos[self.blocker_body_id], dtype=float).copy``, ``np.asarray``, ``self.model.site``, ``np.linalg.norm``, ``float``; contains 0 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``PushExecutionTelemetry.__post_init__`` 实现`post``init`步骤。
            输入：``self``。
            输出：返回 ``None``。
            流程：直接调用 ``int``、``np.asarray(self.data.xpos[self.blocker_body_id], dtype=float).copy``、``np.asarray``、``self.model.site``、``np.linalg.norm``、``float``；包含 0 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """
        self.blocker_body_id = int(self.model.geom_bodyid[int(self.blocker_geom_id)])
        self.blocker_start = np.asarray(self.data.xpos[self.blocker_body_id], dtype=float).copy()
        self.contact_site_name = str(self.plan.contact_site)
        direction = np.asarray(self.plan.direction, dtype=float)[:2]
        self.direction = direction / (np.linalg.norm(direction) + 1e-9)
        self.planned_distance = float(
            self.plan.shove_distance
            if self.plan.shove_distance is not None
            else np.linalg.norm(np.asarray(self.plan.end)[:2] - np.asarray(self.plan.contact)[:2])
        )
        self._observe_count = 0
        self._trace_last_time = float(getattr(self.data, "time", 0.0))
        self._trace_last_blocker = np.asarray(
            self.data.xpos[self.blocker_body_id], dtype=float
        ).copy()
        self._trace_last_pad_projection = self._pad_projection()
        if hasattr(self.data, "xmat"):
            rotation = np.asarray(
                self.data.xmat[self.blocker_body_id], dtype=float
            ).reshape(3, 3)
            self.blocker_start_up = rotation[:, 2].copy()
        else:
            self.blocker_start_up = np.array([0.0, 0.0, 1.0], dtype=float)
        self.motion_envelope = ObjectMotionEnvelope(self.model, self.data)

    def begin_phase(self, phase: str) -> None:
        """Implement the module's begin phase operation.

        实现本模块的`begin``phase`功能。

        English contract / 英文契约:
            Purpose: ``PushExecutionTelemetry.begin_phase`` implements the begin phase step.
            Inputs: ``self``, ``phase``.
            Output: Returns ``None``.
            Flow: directly calls ``str``, ``self._pad_projection``; contains 2 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``PushExecutionTelemetry.begin_phase`` 实现`begin``phase`步骤。
            输入：``self``、``phase``。
            输出：返回 ``None``。
            流程：直接调用 ``str``、``self._pad_projection``；包含 2 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """
        phase = str(phase)
        if phase == self.phase:
            return

        # Snapshot the object exactly when commanded pushing ends.  The final
        # pose is still retained separately because unloading or retreat may
        # move an unstable object.  Both values are offline MuJoCo audit data;
        # neither participates in online control.
        # 在指令推动刚结束时保存障碍位姿快照。最终位姿仍单独保留，因为卸载
        # 或回撤可能再次带动物体。这两组数据都只用于 MuJoCo 离线审计，不参与
        # 在线控制。
        if self.phase in {"approach", "precontact", "push", "unload", "retreat"}:
            phase_snapshot = dict(self.metrics())
            self.phase_end_metrics.setdefault(self.phase, phase_snapshot)
            if self.phase == "push" and self.push_end_metrics is None:
                self.push_end_metrics = phase_snapshot

        self.phase = phase
        if phase == "push" and self.pad_start_projection is None:
            self.pad_start_projection = self._pad_projection()

    def _pad_projection(self) -> float:
        """Implement the module's pad projection operation.

        实现本模块的`pad``projection`功能。

        English contract / 英文契约:
            Purpose: ``PushExecutionTelemetry._pad_projection`` implements the pad projection step.
            Inputs: ``self``.
            Output: Returns ``float``.
            Flow: directly calls ``np.asarray``, ``float``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``PushExecutionTelemetry._pad_projection`` 实现`pad``projection`步骤。
            输入：``self``。
            输出：返回 ``float``。
            流程：直接调用 ``np.asarray``、``float``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        site_xy = push_contact_position(
            self.model, self.data, self.contact_site_name
        )[:2]
        return float(site_xy @ self.direction)

    def metrics(self) -> dict[str, float]:
        """Implement the module's metrics operation.

        实现本模块的`metrics`功能。

        English contract / 英文契约:
            Purpose: ``PushExecutionTelemetry.metrics`` implements the metrics step.
            Inputs: ``self``.
            Output: Returns ``dict[str, float]``.
            Flow: directly calls ``push_progress_metrics``, ``np.asarray``, ``self._pad_projection``; contains 1 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``PushExecutionTelemetry.metrics`` 实现`metrics`步骤。
            输入：``self``。
            输出：返回 ``dict[str, float]``。
            流程：直接调用 ``push_progress_metrics``、``np.asarray``、``self._pad_projection``；包含 1 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """
        metrics = push_progress_metrics(
            self.direction,
            self.planned_distance,
            self.blocker_start,
            np.asarray(self.data.xpos[self.blocker_body_id], dtype=float),
            self.pad_start_projection,
            self._pad_projection(),
        )
        if self.phase == "retreat":
            metrics["pad_advance"] = self.pad_advance_peak
        metrics["blocker_tilt_deg"] = body_tilt_deg(
            self.data,
            self.blocker_body_id,
            self.blocker_start_up,
        )
        return metrics

    def observe(self, mujoco, phase: str) -> None:
        """Implement the module's observe operation.

        实现本模块的观测功能。

        English contract / 英文契约:
            Purpose: ``PushExecutionTelemetry.observe`` implements the observe step.
            Inputs: ``self``, ``mujoco``, ``phase``.
            Output: Returns ``None``.
            Flow: reads display-only simulator force and robot-observable motor
            effort, then updates the recording metrics.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``PushExecutionTelemetry.observe`` 实现观测步骤。
            输入：``self``、``mujoco``、``phase``。
            输出：返回 ``None``。
            流程：读取仅供显示的仿真接触力与机器人可观测电机努力量，再更新
            录像审计指标。
            副作用：可能更新可变输入或运行时对象。
        """
        self.begin_phase(phase)
        # Recovery may have to begin before a push reaches its planned endpoint.
        # Preserve measured push states as well as approach states so recovery
        # can reverse the path that was physically executed instead of assuming
        # the planned endpoint was reached.
        # 推动可能在规划终点前中断。除接近轨迹外也保存实测推动
        # 轨迹，使回撤能沿真实走过的路径倒放，而不假设已到终点。
        if phase in {"approach", "precontact", "push"}:
            joint_state = np.asarray(self.data.qpos[:6], dtype=float).copy()
            history = self.robot_joint_history.setdefault(str(phase), [])
            minimum_delta = max(
                float(
                    getattr(
                        cfg,
                        "CLUTTER_PUSH_RECOVERY_HISTORY_MIN_JOINT_DELTA",
                        0.0005,
                    )
                ),
                0.0,
            )
            if (
                not history
                or float(np.max(np.abs(joint_state - history[-1])))
                >= minimum_delta
            ):
                history.append(joint_state)
        self.force = float(
            simulator_contact_force_for_audit(
                mujoco,
                self.model,
                self.data,
                self.blocker_geom_id,
            )
        )
        if self.force > self.force_peak:
            self.force_peak = self.force
            self.peak_force_contacts = self._selected_blocker_contact_labels()
        _, self.effort_max = motor_effort_proxy(self.data)
        metrics = self.metrics()
        self.max_blocker_tilt_deg = max(
            self.max_blocker_tilt_deg,
            float(metrics["blocker_tilt_deg"]),
        )
        self.pad_advance_peak = max(self.pad_advance_peak, metrics["pad_advance"])
        self._record_trace_sample(metrics)
        self.motion_envelope.observe(phase)
        if self.sample_callback is not None:
            self.sample_callback(self)

    def _selected_blocker_contact_labels(self) -> list[str]:
        """Return robot parts touching the selected blocker for audit only.

        返回当前与指定障碍接触的机器人几何名。该结果只写入离线诊断，
        不参与视角、推面、方向或终点规划。
        """

        labels: list[str] = []
        blocker = int(self.blocker_geom_id)
        robot_ids = _finger_geom_ids(self.model)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if float(contact.dist) > 0.0:
                continue
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)
            if geom1 == blocker and geom2 in robot_ids:
                labels.append(_label(self.model, geom2))
            elif geom2 == blocker and geom1 in robot_ids:
                labels.append(_label(self.model, geom1))
        return sorted(set(labels))

    def record_unplanned_contacts(
        self,
        contacts: list[str],
        phase: str,
    ) -> None:
        """Record the first pose of each unauthorized robot-object contact.

        The execution guard supplies contact labels as body:geom pairs. This
        recorder stores object poses for offline displacement acceptance only;
        it does not stop motion or select views, blockers, faces, or endpoints.

        执行守卫传入“主体名:几何名”接触标签。这里只保存起始位姿用于离线
        位移验收，不中止在线动作，也不参与视角、障碍、推面或终点选择。
        """

        for label in contacts:
            object_label, _, robot_and_distance = str(label).partition("<->")
            robot_label, _, distance_text = robot_and_distance.partition(" dist=")
            object_geom = object_label.split(":", 1)[-1]
            robot_geom = robot_label.split(":", 1)[-1]
            try:
                geom_id = int(self.model.geom(object_geom).id)
            except KeyError:
                continue
            body_id = int(self.model.geom_bodyid[geom_id])
            body_name = self.model.body(body_id).name or object_geom
            key = (str(body_name), str(robot_geom), str(phase))
            if any(
                (
                    event.get("object"),
                    event.get("robot_part"),
                    event.get("phase"),
                )
                == key
                for event in self.unplanned_contact_events
            ):
                continue
            try:
                distance = float(distance_text)
            except ValueError:
                distance = 0.0
            self.unplanned_contact_events.append(
                {
                    "object": str(body_name),
                    "robot_part": str(robot_geom),
                    "phase": str(phase),
                    "penetration_m": max(0.0, -distance),
                    "sim_time_s": float(getattr(self.data, "time", 0.0)),
                    "start_position": np.asarray(
                        self.data.xpos[body_id], dtype=float
                    ).copy(),
                    "body_id": body_id,
                    "recovery_result": "pending",
                }
            )

    def mark_contact_recovery(self, completed: bool) -> None:
        """Attach the guarded-retreat outcome to pending contact events.

        将受守卫回撤是否完成写入所有待定接触事件。
        """

        result = "safe_retreat_complete" if completed else "retreat_failed"
        for event in self.unplanned_contact_events:
            if event.get("recovery_result") == "pending":
                event["recovery_result"] = result

    def contact_event_summary(self) -> list[dict[str, object]]:
        """Return offline displacement audit from every recorded contact start.

        The simulator-truth thresholds are evidence only. They never stop the
        online controller; 3 mm is a warning and 5 mm is a final offline
        acceptance failure.

        返回每次计划外接触从接触起点到当前的实际位移。仿真真值
        门限只作为证据，不中止在线控制；3 mm 是预警，5 mm 是最终
        离线验收失败。
        """

        result: list[dict[str, object]] = []
        early = float(cfg.UNPLANNED_CONTACT_EARLY_STOP_DISPLACEMENT)
        hard = float(cfg.UNPLANNED_CONTACT_HARD_DISPLACEMENT)
        for event in self.unplanned_contact_events:
            body_id = int(event["body_id"])
            displacement = float(
                np.linalg.norm(
                    np.asarray(self.data.xpos[body_id], dtype=float)
                    - np.asarray(event["start_position"], dtype=float)
                )
            )
            result.append(
                {
                    key: value.tolist() if isinstance(value, np.ndarray) else value
                    for key, value in event.items()
                    if key != "body_id"
                }
                | {
                    "displacement_m": displacement,
                    "early_stop_threshold_reached": displacement >= early,
                    "hard_failure": displacement >= hard,
                    "audit_scope": "offline_only",
                }
            )
        return result

    def latest_motion_violation(
        self,
        since_count: int = 0,
    ) -> dict[str, object] | None:
        """Expose only a violation created after the caller's phase began.

        只返回调用方当前阶段开始后新产生的越界，避免上一阶段
        的历史记录阻止安全回撤。
        """

        if self.motion_envelope.violation_count <= int(since_count):
            return None
        return self.motion_envelope.latest_violation()

    def _record_trace_sample(self, metrics: dict[str, float]) -> None:
        """Record one JSON-safe execution sample for offline diagnosis.

        Push and unload retain every MuJoCo step so short contact impulses are
        not hidden by video frame rate. Other phases are decimated. Simulator
        pose and force remain diagnostic data; they do not change planning.

        中文契约：
            推动与卸力阶段保留每一个 MuJoCo 步，避免视频帧率掩盖短时
            力脉冲；其他阶段降采样。仿真位姿和接触力只用于诊断，
            不参与几何规划。

        Input / 输入:
            Current progress metrics from :meth:`metrics`.
        Output / 输出:
            None; appends a scalar-only dictionary to ``trace``.
        """

        self._observe_count += 1
        now = float(self.data.time)
        blocker = np.asarray(
            self.data.xpos[self.blocker_body_id], dtype=float
        ).copy()
        pad_projection = self._pad_projection()
        dt = max(now - float(self._trace_last_time), 1e-9)
        blocker_delta = blocker - self._trace_last_blocker
        along_velocity = float(blocker_delta[:2] @ self.direction) / dt
        lateral_delta = blocker_delta[:2] - (
            float(blocker_delta[:2] @ self.direction) * self.direction
        )
        lateral_velocity = float(np.linalg.norm(lateral_delta)) / dt
        pusher_velocity = (
            float(pad_projection - self._trace_last_pad_projection) / dt
        )
        self._trace_last_time = now
        self._trace_last_blocker = blocker
        self._trace_last_pad_projection = pad_projection

        enabled = bool(getattr(cfg, "CLUTTER_PUSH_TRACE_ENABLED", True))
        stride = max(int(getattr(cfg, "CLUTTER_PUSH_TRACE_NONPUSH_STRIDE", 10)), 1)
        keep = self.phase in {"push", "unload"} or self._observe_count % stride == 0
        if not enabled or not keep:
            return
        maximum = max(int(getattr(cfg, "CLUTTER_PUSH_TRACE_MAX_SAMPLES", 12000)), 1)
        if len(self.trace) >= maximum:
            self.trace_dropped_samples += 1
            # Keep the most recent physical evidence. Long pushes used to retain
            # only startup samples and discard the terminal failure itself.
            # 保留最新物理证据；旧实现会在长推动中只留下启动段，反而丢掉
            # 最终故障现场。
            del self.trace[0]
        tracking_error = float(
            np.max(
                np.abs(
                    np.asarray(self.data.ctrl[:5], dtype=float)
                    - np.asarray(self.data.qpos[:5], dtype=float)
                ),
                initial=0.0,
            )
        )
        self.trace.append(
            {
                "sim_time_s": now,
                "phase": str(self.phase),
                "force_n": float(self.force),
                "force_peak_n": float(self.force_peak),
                "effort_max": float(self.effort_max),
                "pusher_advance_m": float(metrics["pad_advance"]),
                "pusher_velocity_m_s": pusher_velocity,
                "blocker_displacement_m": float(metrics["actual_push_distance"]),
                "blocker_velocity_m_s": along_velocity,
                "lateral_drift_m": float(metrics["lateral_drift"]),
                "lateral_velocity_m_s": lateral_velocity,
                "vertical_drift_m": float(metrics["vertical_drift"]),
                "blocker_tilt_deg": float(metrics["blocker_tilt_deg"]),
                "remaining_distance_m": float(metrics["remaining_distance"]),
                "control_tracking_error_rad": tracking_error,
            }
        )

    def reversed_robot_joint_history(
        self,
        *phases: str,
    ) -> tuple[np.ndarray, ...]:
        """Return measured execution states in safe reverse temporal order.

        English contract:
            Inputs: phase names ordered from newest to oldest.
            Output: deduplicated robot qpos waypoints, current state first.
            Side effects: none.

        中文契约：
            输入：从最新到最旧排列的阶段名。
            输出：去重后的实测机器人 qpos 回撤路点，当前状态在最前。
            副作用：无。

        The history contains robot state only. Object pose, contact normal, and
        simulator force do not influence the returned route.
        /轨迹只包含机器人关节状态；物体位姿、接触法向和仿真力不参与生成该路线。
        """

        result: list[np.ndarray] = [
            np.asarray(self.data.qpos[:6], dtype=float).copy()
        ]
        for phase in phases:
            for state in reversed(self.robot_joint_history.get(str(phase), [])):
                candidate = np.asarray(state, dtype=float).copy()
                if result and np.allclose(candidate, result[-1], atol=1e-9):
                    continue
                result.append(candidate)
        return tuple(result)

    def set_outcome(self, result: dict[str, object]) -> None:
        """Implement the module's set outcome operation.

        实现本模块的`set``outcome`功能。

        English contract / 英文契约:
            Purpose: ``PushExecutionTelemetry.set_outcome`` implements the set outcome step.
            Inputs: ``self``, ``result``.
            Output: Returns ``None``.
            Flow: directly calls ``str``, ``result.get``; contains 0 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``PushExecutionTelemetry.set_outcome`` 实现`set``outcome`步骤。
            输入：``self``、``result``。
            输出：返回 ``None``。
            流程：直接调用 ``str``、``result.get``；包含 0 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """
        self.status = str(result.get("status", "unknown"))
        self.stop_reason = str(result.get("stop_reason", "path_complete"))
        self.motion_state = str(result.get("motion_state", self.motion_state))

    def status_lines(self) -> list[str]:
        """Implement the module's status lines operation.

        实现本模块的`status``lines`功能。

        English contract / 英文契约:
            Purpose: ``PushExecutionTelemetry.status_lines`` implements the status lines step.
            Inputs: ``self``.
            Output: Returns ``list[str]``.
            Flow: directly calls ``self.metrics``, ``self.phase.upper``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``PushExecutionTelemetry.status_lines`` 实现`status``lines`步骤。
            输入：``self``。
            输出：返回 ``list[str]``。
            流程：直接调用 ``self.metrics``、``self.phase.upper``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        metrics = self.metrics()
        return [
            (
                f"PUSH TELEMETRY | phase={self.phase.upper()}  "
                f"feedback={push_feedback_mode()}"
            ),
            f"planned={1000.0 * metrics['planned_distance']:.1f} mm  pad={1000.0 * metrics['pad_advance']:.1f} mm",
            f"SIM measured={1000.0 * metrics['actual_push_distance']:.1f} mm  remain={1000.0 * metrics['remaining_distance']:.1f} mm",
            f"lateral={1000.0 * metrics['lateral_drift']:.1f} mm  vertical={1000.0 * metrics['vertical_drift']:.1f} mm",
            (
                f"completion={100.0 * metrics['completion_ratio']:.1f}%  "
                f"force={self.force:.2f}/{self.force_peak:.2f} N  target={self.force_target:.2f} N"
                if self.force_target is not None
                else f"completion={100.0 * metrics['completion_ratio']:.1f}%  force={self.force:.2f}/{self.force_peak:.2f} N"
            ),
            (
                f"effort={self.effort_max:.2f}/{self.effort_target:.2f}  motion={self.motion_state}"
                if self.effort_target is not None
                else f"effort={self.effort_max:.2f}  motion={self.motion_state}"
            ),
            f"status={self.status}  stop={self.stop_reason}",
        ]

    def overlay(self) -> dict[str, object]:
        """Implement the module's overlay operation.

        实现本模块的`overlay`功能。

        English contract / 英文契约:
            Purpose: ``PushExecutionTelemetry.overlay`` implements the overlay step.
            Inputs: ``self``.
            Output: Returns ``dict[str, object]``.
            Flow: directly calls ``callable``, ``self.base_overlay``, ``dict``, ``eval_shapes._overlay_dict``, ``info.get``, ``self.status_lines``; contains 0 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``PushExecutionTelemetry.overlay`` 实现`overlay`步骤。
            输入：``self``。
            输出：返回 ``dict[str, object]``。
            流程：直接调用 ``callable``、``self.base_overlay``、``dict``、``eval_shapes._overlay_dict``、``info.get``、``self.status_lines``；包含 0 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """
        source = self.base_overlay() if callable(self.base_overlay) else self.base_overlay
        info = dict(eval_shapes._overlay_dict(source))
        info["stage"] = self.phase
        info["status_lines"] = [*info.get("status_lines", []), *self.status_lines()]
        return info

    def summary(self) -> dict[str, object]:
        """Implement the module's summary operation.

        实现本模块的`summary`功能。

        English contract / 英文契约:
            Purpose: ``PushExecutionTelemetry.summary`` implements the summary step.
            Inputs: ``self``.
            Output: Returns ``dict[str, float | str]``.
            Flow: directly calls ``self.metrics``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``PushExecutionTelemetry.summary`` 实现`summary`步骤。
            输入：``self``。
            输出：返回 ``dict[str, float | str]``。
            流程：直接调用 ``self.metrics``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        metrics = self.metrics()
        push_end = self.push_end_metrics or metrics
        return {
            **metrics,
            **{
                f"push_end_{name}": float(value)
                for name, value in push_end.items()
            },
            **{
                f"{phase}_end_{name}": float(value)
                for phase, snapshot in self.phase_end_metrics.items()
                for name, value in snapshot.items()
            },
            "telemetry_source": "mujoco_truth",
            "telemetry_phase": self.phase,
            "telemetry_force_peak": self.force_peak,
            "telemetry_pad_advance_peak": self.pad_advance_peak,
            "telemetry_max_blocker_tilt_deg": float(self.max_blocker_tilt_deg),
            "telemetry_trace": list(self.trace),
            "telemetry_trace_samples": len(self.trace),
            "telemetry_trace_dropped_samples": int(self.trace_dropped_samples),
            "motion_damping_steps": int(self.motion_damping_steps),
            "peak_instantaneous_blocker_speed_m_s": float(
                self.peak_instantaneous_blocker_speed_m_s
            ),
            "peak_force_contacts": list(self.peak_force_contacts),
            "waypoint_site_diagnostics": list(
                getattr(self, "waypoint_site_diagnostics", [])
            ),
            **self.motion_envelope.summary(),
            "unplanned_contact_events": self.contact_event_summary(),
            "unplanned_contact_motion_audit_scope": "offline_only",
            "unplanned_contact_hard_failure": any(
                bool(event["hard_failure"])
                for event in self.contact_event_summary()
            ),
        }
# Contact and effort sensing / 接触与电机努力量观测


def push_feedback_mode(mode: str | None = None) -> str:
    """Return a validated push-feedback mode.

    English contract / 英文契约:
        Input: optional explicit mode; otherwise ``cfg.CLUTTER_PUSH_FEEDBACK_MODE``.
        Output: ``privileged_simulator`` or ``observable_effort``.
        Failure: invalid configuration raises ``ValueError`` before motion.

    中文契约：
        输入：可选显式模式；默认读取 ``cfg.CLUTTER_PUSH_FEEDBACK_MODE``。
        输出：``privileged_simulator`` 或 ``observable_effort``。
        失败：配置非法时在任何动作前抛出 ``ValueError``。
    """

    selected = str(
        getattr(cfg, "CLUTTER_PUSH_FEEDBACK_MODE", "observable_effort")
        if mode is None
        else mode
    )
    allowed = tuple(
        getattr(
            cfg,
            "CLUTTER_PUSH_FEEDBACK_MODES",
            ("privileged_simulator", "observable_effort"),
        )
    )
    if selected not in allowed:
        raise ValueError(
            f"unsupported push feedback mode {selected!r}; expected one of {allowed}"
        )
    return selected


def startup_force_limit_exceeded(
    force: float,
    blocker_motion: float,
    *,
    enabled: bool,
    force_limit: float,
    motion_window: float,
) -> bool:
    """Return whether breakaway loading must stop before a launch impulse.

    The guard is intentionally narrow: it applies only while privileged
    simulator feedback reports that the blocker remains inside the initial
    breakaway-motion window. Once stable sliding has progressed beyond that
    window, the normal sliding and emergency-force limits take over.

    中文契约：
        判断障碍在刚开始滑动的窄窗口内是否出现过大接触力。只有仿真
        真值显示障碍尚未移出启动位移窗口时才生效；稳定滑动后继续使用
        原有的滑动控制和紧急力上限。

    Inputs / 输入:
        Contact force, measured along-axis blocker motion, feature switch,
        force threshold, and startup-motion window.
    Output / 输出:
        ``True`` only when startup loading must be interrupted.
    """

    return bool(
        enabled
        and float(force_limit) > 0.0
        and float(motion_window) > 0.0
        and float(blocker_motion) < float(motion_window)
        and float(force) > float(force_limit)
    )


def _finger_geom_ids(model) -> set[int]:
    """Implement the module's finger geom ids operation.

    实现本模块的`finger``geom``ids`功能。

    English contract / 英文契约:
        Purpose: ``_finger_geom_ids`` implements the finger geom ids step.
        Inputs: ``model``.
        Output: Returns ``set[int]``.
        Flow: directly calls ``set``, ``range``, ``model.body``, ``ids.add``, ``int``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_finger_geom_ids`` 实现`finger``geom``ids`步骤。
        输入：``model``。
        输出：返回 ``set[int]``。
        流程：直接调用 ``set``、``range``、``model.body``、``ids.add``、``int``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    ids = set()
    for geom_id in range(model.ngeom):
        body_name = model.body(model.geom_bodyid[geom_id]).name
        if body_name in {"gripper", "moving_jaw_so101_v1"} and model.geom_contype[geom_id]:
            ids.add(int(geom_id))
    return ids


def _push_contact_geom_ids(
    model,
    contact_mode: str | None = None,
) -> set[int]:
    """Return collision geoms permitted to touch the blocker during a push.

    English contract / 英文契约:
        Purpose: ``_push_contact_geom_ids`` implements the push contact geom ids step.
        Inputs: ``model``.
        Output: Returns ``set[int]``.
        Flow: directly calls ``set``, ``getattr``, ``int``, ``range``, ``model.geom``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_push_contact_geom_ids`` 实现推动接触`geom``ids`步骤。
        输入：``model``。
        输出：返回 ``set[int]``。
        流程：直接调用 ``set``、``getattr``、``int``、``range``、``model.geom``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    names = set(push_contact_geom_names(contact_mode))
    ids = {
        int(geom_id)
        for geom_id in range(model.ngeom)
        if model.geom(geom_id).name in names and model.geom_contype[geom_id]
    }
    if str(contact_mode) == "fixed_finger":
        # The named finger box is a calibrated planning proxy. The unnamed
        # collision mesh on the same fixed-jaw body is the physical gripper
        # surface represented by that proxy, so both belong to one declared
        # contact assembly. Moving-jaw meshes, wrist and links remain excluded.
        # 具名爪指盒是规划标定代理；同一固定夹爪刚体上的匿名
        # 碰撞网格是其所表示的真实实体表面，两者同属一个声明接触
        # 总成。活动爪匿名网格、手腕和连杆仍不在其中。
        ids.update(
            int(geom_id)
            for geom_id in range(model.ngeom)
            if not model.geom(geom_id).name
            and model.body(model.geom_bodyid[geom_id]).name == "gripper"
            and int(model.geom_contype[geom_id]) != 0
        )
    return ids


def _moving_root_graze_geom_ids(
    model,
    contact_mode: str | None,
    group_member_count: int,
) -> set[int]:
    """Return the passive root geom eligible for bounded shove contact.

    English contract / 英文契约:
        Inputs: robot model, selected contact mode, and moved group size.
        Output: ``moving_root_col`` only when the shared planning policy grants
        a positive tolerance; otherwise an empty set.
        Side effects: none.

    中文契约：
        输入：机器人模型、当前接触模式和一起推动的障碍数量。
        输出：规划侧允许非零容差时仅返回 ``moving_root_col``，否则返回空集。
        副作用：无。该集合只用于当前选中障碍的浅接触守卫。
    """

    tolerance = moving_root_shove_graze_tolerance(
        contact_mode,
        group_member_count,
    )
    if tolerance <= 0.0:
        return set()
    return {
        int(geom_id)
        for geom_id in range(model.ngeom)
        if model.geom(geom_id).name == "moving_root_col"
        and int(model.geom_contype[geom_id]) != 0
    }


def _wrist_graze_geom_ids(
    model,
    contact_mode: str | None,
    group_member_count: int,
) -> set[int]:
    """Return wrist collision geoms eligible for the 2 mm graze allowance.

    The allowance is deliberately narrow: a single selected blocker, a
    fixed-root push, and collision geoms attached directly to the ``wrist``
    body. Object-side guards decide which blocker may receive that contact.

    中文：返回可使用 2 mm 浅擦碰容差的手腕碰撞体。该许可仅适用于
    单个已选障碍的 fixed-root 推动，且只包含直接挂在 ``wrist``
    body 下的碰撞 geom；物体侧守卫仍决定允许接触哪个障碍。
    """

    enabled = bool(getattr(cfg, "CLUTTER_PUSH_WRIST_GRAZE_ENABLED", False))
    tolerance = float(getattr(cfg, "CLUTTER_PUSH_WRIST_GRAZE_TOLERANCE", 0.0))
    if (
        not enabled
        or tolerance <= 0.0
        or str(contact_mode) != "fixed_root"
        or int(group_member_count) != 1
    ):
        return set()
    return {
        int(geom_id)
        for geom_id in range(model.ngeom)
        if model.body(model.geom_bodyid[geom_id]).name == "wrist"
        and int(model.geom_contype[geom_id]) != 0
    }


def _precontact_root_graze_geom_ids(
    model,
    contact_mode: str | None,
    group_member_count: int,
) -> set[int]:
    """Return root-assembly geoms eligible for bounded precontact contact.

    English contract:
        Inputs: robot model, selected contact mode, and moved blocker count.
        Output: both named jaw roots for a single-blocker fixed-pad push. For a
        single-blocker fixed-root push, return the planned fixed root plus only
        unnamed collision meshes attached to the same fixed ``gripper`` body.
        Other modes, group pushes, and disabled tolerances return an empty set.
        Side effects: none.

    中文契约：
        输入：机器人模型、选定接触模式和一起移动的障碍数量。
        输出：单障碍 fixed-pad 推动返回两个命名爪根；单障碍
        fixed-root 推动仅返回计划固定爪根和同一 ``gripper`` 刚体上
        的匿名碰撞网格。其它模式、成组推动或关闭容差时返回空集合。
        副作用：无。
    """

    tolerance = float(
        getattr(cfg, "CLUTTER_PUSH_EXECUTION_PRECONTACT_ROOT_TOLERANCE", 0.0)
    )
    if (
        tolerance <= 0.0
        or int(group_member_count) != 1
    ):
        return set()
    mode = str(contact_mode)
    if mode == "fixed_pad":
        root_names = {"fixed_root_col", "moving_root_col"}
        return {
            int(geom_id)
            for geom_id in range(model.ngeom)
            if model.geom(geom_id).name in root_names
            and int(model.geom_contype[geom_id]) != 0
        }
    if mode != "fixed_root":
        return set()

    # The planned proxy and the physical collision mesh are rigidly attached to
    # the same fixed gripper body.  Keep pads and all moving-jaw geoms excluded.
    # 计划代理与实际碰撞网格固定在同一夹爪刚体上；夹垫和活动爪
    # 的任何碰撞体都不纳入该局部容差。
    return {
        int(geom_id)
        for geom_id in range(model.ngeom)
        if model.body(model.geom_bodyid[geom_id]).name == "gripper"
        and (
            model.geom(geom_id).name == "fixed_root_col"
            or not model.geom(geom_id).name
        )
        and int(model.geom_contype[geom_id]) != 0
    }


def _auxiliary_root_contact_geom_ids(
    model,
    contact_mode: str | None,
    group_member_count: int,
    blocker_height_estimate: float | None,
) -> set[int]:
    """Return root-assembly geoms eligible for guarded contact confirmation.

    English contract:
        Inputs: model, selected contact mode, moved-object count, and the
        observation-derived blocker height.
        Output: jaw-root proxy boxes and collision meshes only for an enabled,
        large, single-blocker ``fixed_pad`` fallback; otherwise an empty set.
        Semantics: membership alone never confirms contact. The path
        controller additionally requires confirmed motion of the selected
        blocker before accepting an auxiliary root load path.
        Side effects: none.

    中文契约：
        输入：模型、接触模式、共同移动物体数量和观测估计的障碍高度。
        输出：仅对已启用的大型单障碍 ``fixed_pad`` 回退返回爪根
        代理盒和同一根部总成上的碰撞网格 ID，其余情况返回空集合。
        语义：仅属于该集合不能确认接触；执行器还必须确认当前障碍已经
        开始移动，才接受爪根辅助传力。
        副作用：无。
    """

    if (
        not bool(
            getattr(cfg, "CLUTTER_PUSH_AUXILIARY_ROOT_CONTACT_ENABLED", False)
        )
        or str(contact_mode) != "fixed_pad"
        or int(group_member_count) != 1
        or blocker_height_estimate is None
        or float(blocker_height_estimate)
        <= float(getattr(cfg, "CLUTTER_PUSH_PAD_MAX_HEIGHT", 0.070))
    ):
        return set()
    root_names = {"fixed_root_col", "moving_root_col"}
    root_body_names = {"gripper", "moving_jaw_so101_v1"}
    return {
        int(geom_id)
        for geom_id in range(model.ngeom)
        if (
            model.geom(geom_id).name in root_names
            or (
                not model.geom(geom_id).name
                and model.body(model.geom_bodyid[geom_id]).name
                in root_body_names
            )
        )
        and int(model.geom_contype[geom_id]) != 0
    }


def _auxiliary_finger_contact_geom_ids(
    model,
    contact_mode: str | None,
    group_member_count: int,
) -> set[int]:
    """Return finger geoms that may share one closed-jaw single-blocker push.

    English contract:
        Inputs are the live model, normalized contact mode, and moved blocker
        count. Output contains the two physical finger collision geoms only for
        an enabled single-blocker ``fixed_root`` or ``fixed_pad`` action.
        Membership is bounded auxiliary contact, not primary-pusher
        authorization: the executor applies the configured penetration limit
        and requires selected-blocker motion before this contact can confirm a
        push. Side effects: none.

    中文契约：
        输入实时模型、标准化接触模式和共同移动的障碍数量。仅对已启用的
        单障碍 ``fixed_root`` 或 ``fixed_pad`` 动作返回两个真实爪指碰撞体。
        该集合只表示有界辅助接触，不是主推面授权；执行器仍检查配置的
        侵入上限，并要求当前障碍已开始移动后才能辅助确认接触。无副作用。
    """

    if (
        not bool(
            getattr(cfg, "CLUTTER_PUSH_AUXILIARY_FINGER_CONTACT_ENABLED", False)
        )
        or str(contact_mode) not in {"fixed_root", "fixed_pad"}
        or int(group_member_count) != 1
    ):
        return set()
    finger_names = {"fixed_finger_col", "moving_finger_col"}
    return {
        int(geom_id)
        for geom_id in range(model.ngeom)
        if model.geom(geom_id).name in finger_names
        and int(model.geom_contype[geom_id]) != 0
    }


def _postcontact_root_contact_geom_ids(
    model,
    contact_mode: str | None,
    group_member_count: int,
) -> set[int]:
    """Return jaw roots allowed to touch the selected blocker after contact.

    The returned IDs are used only for the shove and its direct retreat.  The
    approach path remains strict, and the object-side allow-list still contains
    only the selected blocker, so target or unrelated-clutter contact aborts.

    中文：返回接触后可继续贴住当前障碍的夹爪根部 ID。该集合只用于推动及其
    直接回撤；接近阶段仍严格，而且物体侧白名单仍只有当前障碍，因此碰到目标
    或其它障碍依然会中止。
    """

    if not postcontact_root_contact_allowed(contact_mode, group_member_count):
        return set()
    root_names = {"fixed_root_col", "moving_root_col"}
    return {
        int(geom_id)
        for geom_id in range(model.ngeom)
        if model.geom(geom_id).name in root_names
        and int(model.geom_contype[geom_id]) != 0
    }


def _postcontact_pad_proxy_geom_ids(
    model,
    contact_mode: str | None,
    group_member_count: int,
) -> set[int]:
    """Return non-physical pad proxies ignored for the selected blocker.

    These IDs are added only to the selected blocker's shove/retreat allow-list.
    The geoms remain in the model for grasp contact and telemetry, while target,
    platform, unrelated-clutter, and pre-contact guards remain unchanged.

    中文：返回推动期针对当前障碍忽略的非实体夹垫代理 ID。它们只加入当前
    障碍推动和直接回撤的白名单；模型中的夹取接触与遥测功能仍保留，目标、
    平台、其它障碍及接触前守卫不变。
    """

    if not postcontact_pad_proxy_contact_ignored(contact_mode, group_member_count):
        return set()
    pad_names = {"fixed_pad_col", "moving_pad_col"}
    return {
        int(geom_id)
        for geom_id in range(model.ngeom)
        if model.geom(geom_id).name in pad_names
        and int(model.geom_contype[geom_id]) != 0
    }


def recovery_pad_proxy_contact_policy(
    model,
    contact_mode: str | None,
    group_member_count: int,
) -> tuple[set[int], float]:
    """Return the selected-blocker pad policy for interrupted retreat only.

    English contract:
        Inputs: robot model, planned push contact mode, and moving-group size.
        Output: pad-proxy geom IDs and their maximum recovery penetration.
        Side effects: none.

    Forward approach is deliberately unaffected: it still stops at the first
    pad contact. A positive policy is available only for a single-blocker
    fixed-root push whose non-physical pads are already configured as
    post-contact proxies.

    中文契约：
        输入：机器人模型、计划推动接触模式和共同移动的障碍数。
        输出：中断回撤时可容忍的夹垫代理 geom ID 与最大侵入量。
        副作用：无。

    向前接近完全不受影响，夹垫一接触仍立即停止。只有单障碍
    fixed-root 推动且夹垫已被配置为非实体接触代理时，回撤政策才可为正。
    """

    tolerance = max(
        float(
            getattr(
                cfg,
                "CLUTTER_PUSH_RECOVERY_PAD_PROXY_TOLERANCE",
                0.0,
            )
        ),
        0.0,
    )
    if tolerance <= 0.0:
        return set(), 0.0
    geom_ids = _postcontact_pad_proxy_geom_ids(
        model,
        contact_mode,
        group_member_count,
    )
    return (geom_ids, tolerance) if geom_ids else (set(), 0.0)


def synchronize_recovery_control_to_measured_state(
    data,
    arm_dofs: int = 6,
) -> float:
    """Cancel stale forward tracking error before an interrupted retreat.

    English contract:
        Inputs: mutable robot control state and controlled DOF count.
        Output: maximum command-to-measured joint gap before synchronization.
        Side effects: sets selected control targets to measured robot qpos.

    中文契约：
        输入：可变的机器人控制状态与受控关节数。
        输出：同步前控制指令与实测关节的最大绝对差。
        副作用：把对应关节的控制目标设为当前实测 qpos。

    Only robot joint state is read. Object pose, contact identity, and force do
    not participate. /只读取机器人关节状态；物体位姿、接触对象和力均不参与。
    """

    count = max(min(int(arm_dofs), len(data.ctrl), len(data.qpos)), 0)
    if count == 0:
        return 0.0
    measured = np.asarray(data.qpos[:count], dtype=float).copy()
    commanded = np.asarray(data.ctrl[:count], dtype=float).copy()
    tracking_gap = float(np.max(np.abs(commanded - measured)))
    data.ctrl[:count] = measured
    return tracking_gap


def _robot_geom_ids(model) -> set[int]:
    """Return collision geoms that belong to the robot body tree.

    English contract / 英文契约:
        Purpose: ``_robot_geom_ids`` implements the robot geom ids step.
        Inputs: ``model``.
        Output: Returns ``set[int]``.
        Flow: directly calls ``set``, ``range``, ``model.body``, ``model.geom``, ``body_name.startswith``, ``geom_name.startswith``; contains 4 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_robot_geom_ids`` 实现`robot``geom``ids`步骤。
        输入：``model``。
        输出：返回 ``set[int]``。
        流程：直接调用 ``set``、``range``、``model.body``、``model.geom``、``body_name.startswith``、``geom_name.startswith``；包含 4 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    ids = set()
    for geom_id in range(model.ngeom):
        body_name = model.body(model.geom_bodyid[geom_id]).name
        geom_name = model.geom(geom_id).name
        if body_name.startswith(("target", "clutter_")) or geom_name.startswith(("target", "clutter_")):
            continue
        if body_name in {"world", "platform"} or geom_name == "platform":
            continue
        if model.geom_contype[geom_id]:
            ids.add(int(geom_id))
    return ids


def _push_guard_geom_ids(model) -> set[int]:
    """Return platform, target, and clutter geoms guarded during clearing.

    English contract / 英文契约:
        Purpose: return every environment geom that must stop an unauthorized
        clearing contact. The selected blocker remains phase-authorized by the
        caller; the platform and target are never authorized push supports.
        Inputs: ``model``.
        Output: Returns ``set[int]``.
        Flow: directly calls ``set``, ``eval_shapes.target_geom_ids``, ``range``, ``model.geom(geom_id).name.startswith``, ``model.geom``, ``ids.add``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：返回清障时所有必须阻止未授权接触的环境 geom。
        调用方只能按阶段授权当前障碍的计划推面；平台和目标
        永远不能作为推动支点。
        输入：``model``。
        输出：返回 ``set[int]``。
        流程：直接调用 ``set``、``eval_shapes.target_geom_ids``、``range``、``model.geom(geom_id).name.startswith``、``model.geom``、``ids.add``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    ids = set(eval_shapes.target_geom_ids(model))
    for geom_id in range(model.ngeom):
        geom_name = str(model.geom(geom_id).name)
        if geom_name == "platform" or geom_name.startswith("clutter_"):
            ids.add(int(geom_id))
    return ids


def _label(model, geom_id: int) -> str:
    """Implement the module's label operation.

    实现本模块的`label`功能。

    English contract / 英文契约:
        Purpose: ``_label`` implements the label step.
        Inputs: ``model``, ``geom_id``.
        Output: Returns ``str``.
        Flow: directly calls ``model.body``, ``model.geom``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_label`` 实现`label`步骤。
        输入：``model``、``geom_id``。
        输出：返回 ``str``。
        流程：直接调用 ``model.body``、``model.geom``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    body_name = model.body(model.geom_bodyid[geom_id]).name
    geom_name = model.geom(geom_id).name
    return f"{body_name}:{geom_name}"


def push_geometry_snapshot(model, data, site_name: str) -> dict[str, object]:
    """Capture read-only robot push geometry at an execution stop.

    The snapshot is diagnostic evidence only. It records arm state, the active
    contact site, jaw collision-geom centres/orientations, and current contact
    pairs so an approach failure can be traced to a concrete robot surface.
    It never changes control, collision masks, or planner decisions.

    在执行停止时采集只读的机器人推动几何快照。它记录机械臂状态、
    当前接触站点、夹爪碰撞体中心/姿态与当前接触对，用于定位接近
    失败究竟由哪个机器人表面引起。它不改变控制、碰撞掩码或规划判断。

    English contract / 英文契约:
        Inputs: MuJoCo model/data and the planned pusher site name.
        Output: JSON-serializable joint, site, jaw-geom, and contact evidence.
        Failure behavior: a missing site is represented by ``None``.
        Side effects: none.

    中文契约：
        输入：MuJoCo 模型/状态以及计划推面站点名。
        输出：可写入 JSON 的关节、站点、夹爪 geom 与接触证据。
        失败语义：站点不存在时位置记为 ``None``。
        副作用：无。
    """

    jaw_names = {
        "fixed_pad_col",
        "fixed_finger_col",
        "moving_pad_col",
        "moving_finger_col",
        "fixed_root_col",
        "moving_root_col",
    }
    jaw_geoms: dict[str, object] = {}
    for geom_id in range(model.ngeom):
        name = str(model.geom(geom_id).name)
        if name not in jaw_names:
            continue
        jaw_geoms[name] = {
            "id": int(geom_id),
            "body": str(model.body(model.geom_bodyid[geom_id]).name),
            "position": np.asarray(data.geom_xpos[geom_id], dtype=float).tolist(),
            "rotation": np.asarray(data.geom_xmat[geom_id], dtype=float)
            .reshape(3, 3)
            .tolist(),
        }
    site_position = None
    try:
        site_id = int(model.site(str(site_name)).id)
    except KeyError:
        site_id = -1
    if site_id >= 0:
        site_position = np.asarray(data.site_xpos[site_id], dtype=float).tolist()
    contacts = []
    for idx in range(data.ncon):
        contact = data.contact[idx]
        if float(contact.dist) > 0.0:
            continue
        contacts.append(
            {
                "geom1": _label(model, int(contact.geom1)),
                "geom2": _label(model, int(contact.geom2)),
                "distance": float(contact.dist),
                "position": np.asarray(contact.pos, dtype=float).tolist(),
            }
        )
    return {
        "qpos": np.asarray(data.qpos[:6], dtype=float).tolist(),
        "ctrl": np.asarray(data.ctrl[:6], dtype=float).tolist(),
        "site_name": str(site_name),
        "site_position": site_position,
        "jaw_geoms": jaw_geoms,
        "contacts": contacts,
    }


def guarded_robot_contacts(
    model,
    data,
    guard_geom_ids: set[int] | list[int],
    allowed_geom_ids: set[int] | list[int] | None = None,
    tolerated_geom_ids: set[int] | list[int] | None = None,
    max_tolerated_penetration: float = 0.0,
    max_distance: float | None = None,
    allowed_robot_geom_ids: set[int] | list[int] | None = None,
    tolerated_robot_geom_ids: set[int] | list[int] | None = None,
    tolerated_robot_geom_penetrations: dict[int, float] | None = None,
    tolerated_pair_penetrations: dict[tuple[int, int], float] | None = None,
) -> list[str]:
    """Report hard robot contacts with guarded observed-object geoms.

    allowed_geom_ids are unrestricted for the current phase. Geoms in
    tolerated_geom_ids are ignored only while penetration remains below
    max_tolerated_penetration; this supports guarded, shallow contact with the
    blocker being approached without weakening target/other-clutter safety.

    English contract / 英文契约:
        Purpose: ``guarded_robot_contacts`` implements the guarded robot contacts step.
        Inputs: ``model``, ``data``, object/robot allow-lists, the default
        tolerated penetration, optional per-robot-geom penetration limits, and
        exact ``(guarded object, robot geom)`` pair limits.
        Output: Returns ``list[str]``.
        Flow: directly calls ``int``, ``set``, ``_robot_geom_ids``, ``float``, ``range``, ``max``; contains 7 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``guarded_robot_contacts`` 实现`guarded``robot``contacts`步骤。
        输入：``model``、``data``、物体/机器人接触白名单、默认浅接触容差，
        以及可选的按机器人 geom 分别设置的侵入上限。
        输出：返回 ``list[str]``。
        流程：直接调用 ``int``、``set``、``_robot_geom_ids``、``float``、``range``、``max``；包含 7 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    guard_ids = {int(item) for item in guard_geom_ids}
    allowed_ids = {int(item) for item in (allowed_geom_ids or set())}
    tolerated_ids = {int(item) for item in (tolerated_geom_ids or set())}
    allowed_robot_ids = None if allowed_robot_geom_ids is None else {
        int(item) for item in allowed_robot_geom_ids
    }
    tolerated_robot_ids = None if tolerated_robot_geom_ids is None else {
        int(item) for item in tolerated_robot_geom_ids
    }
    per_robot_tolerances = {
        int(geom_id): max(float(tolerance), 0.0)
        for geom_id, tolerance in (tolerated_robot_geom_penetrations or {}).items()
    }
    pair_tolerances = {
        (int(object_id), int(robot_id)): max(float(tolerance), 0.0)
        for (object_id, robot_id), tolerance in (
            tolerated_pair_penetrations or {}
        ).items()
    }
    robot_ids = _robot_geom_ids(model)
    threshold = 0.0 if max_distance is None else float(max_distance)
    details: list[str] = []
    for idx in range(data.ncon):
        contact = data.contact[idx]
        if float(contact.dist) > threshold:
            continue
        g1 = int(contact.geom1)
        g2 = int(contact.geom2)
        watched = None
        other = None
        if g1 in guard_ids and g2 in robot_ids:
            watched, other = g1, g2
        elif g2 in guard_ids and g1 in robot_ids:
            watched, other = g2, g1
        if watched is None:
            continue
        penetration = max(0.0, -float(contact.dist))
        pair_tolerance = pair_tolerances.get((int(watched), int(other)))
        if pair_tolerance is not None and penetration <= pair_tolerance:
            continue
        if watched in allowed_ids and (allowed_robot_ids is None or other in allowed_robot_ids):
            continue
        tolerated_penetration = per_robot_tolerances.get(
            int(other),
            float(max_tolerated_penetration),
        )
        if (
            watched in tolerated_ids
            and penetration <= tolerated_penetration
            and (tolerated_robot_ids is None or other in tolerated_robot_ids)
        ):
            continue
        details.append(f"{_label(model, watched)}<->{_label(model, other)} dist={float(contact.dist):.6f}")
    return sorted(set(details))


def simulator_contact_force_for_audit(
    mujoco, model, data, blocker_geom_id: int
) -> float:
    """Return privileged simulator force against the selected blocker.

    The value is always available to video/audit code. It may additionally feed
    low-level execution only when ``push_feedback_mode()`` is
    ``privileged_simulator``. It never changes geometric planning.

    该值始终可用于录像和审计；只有当 ``push_feedback_mode()`` 为
    ``privileged_simulator`` 时，才允许参与底层执行减速和限力。
    它不会改变几何规划。

    English contract / 英文契约:
        Purpose: expose simulator-only contact force to recording, audit, and
        the explicitly privileged execution adapter.
        Inputs: MuJoCo API, model/data, and the audited blocker geom ID.
        Output: maximum normal contact force against a finger geom.
        Side effects: none.

    中文契约：
        用途：向录像、审计和显式特权执行适配器提供仿真接触力。
        输入：MuJoCo API、模型/状态和被审计障碍 geom ID。
        输出：该障碍与夹爪几何之间的最大法向接触力。
        副作用：无。
    """
    fingers = _finger_geom_ids(model)
    buf = np.zeros(6)
    fmax = 0.0
    for idx in range(data.ncon):
        contact = data.contact[idx]
        g1 = int(contact.geom1)
        g2 = int(contact.geom2)
        if (g1 == blocker_geom_id and g2 in fingers) or (g2 == blocker_geom_id and g1 in fingers):
            mujoco.mj_contactForce(model, data, idx, buf)
            fmax = max(fmax, abs(float(buf[0])))
    return fmax


def simulator_planned_contact(
    model,
    data,
    blocker_geom_id: int,
    planned_robot_geom_ids: set[int] | list[int] | None,
) -> bool:
    """Return whether the planned pusher truly contacts the selected blocker.

    Only penetrating/touching MuJoCo contacts count. Contacts made by another
    robot part, the target, or another blocker do not confirm the plan.

    只有计划推面与当前障碍的 MuJoCo 真实接触才返回真。其它机器人
    部件、目标或其它障碍的接触不能确认该推动计划。

    English contract / 英文契约:
        Inputs: MuJoCo model/data, selected blocker geom ID, and planned pusher
        geom IDs.
        Output: ``True`` only for a matching contact with ``dist <= 0``.
        Side effects: none.

    中文契约：
        输入：MuJoCo 模型/状态、所选障碍 geom ID 和计划推面 geom ID。
        输出：只有匹配接触且 ``dist <= 0`` 时返回 ``True``。
        副作用：无。
    """

    robot_ids = {int(item) for item in (planned_robot_geom_ids or set())}
    if not robot_ids:
        return False
    blocker = int(blocker_geom_id)
    for idx in range(data.ncon):
        contact = data.contact[idx]
        if float(contact.dist) > 0.0:
            continue
        pair = {int(contact.geom1), int(contact.geom2)}
        if blocker in pair and pair.intersection(robot_ids):
            return True
    return False


def motor_effort_proxy(data, arm_dofs: int = 5) -> tuple[float, float]:
    """Return robot-observable actuator effort proxies for push feedback.

    MuJoCo actuator force is the simulation counterpart of motor-current-based
    joint torque sensing. The output is ``(L2 norm, max absolute joint effort)``
    over arm joints only; object pose and contact truth are not read.

    English contract / 英文契约:
        Purpose: ``motor_effort_proxy`` implements the motor effort proxy step.
        Inputs: ``data``, ``arm_dofs``.
        Output: Returns ``tuple[float, float]``.
        Flow: directly calls ``np.asarray``, ``float``, ``np.linalg.norm``, ``np.max``, ``np.abs``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``motor_effort_proxy`` 实现`motor``effort``proxy`步骤。
        输入：``data``、``arm_dofs``。
        输出：返回 ``tuple[float, float]``。
        流程：直接调用 ``np.asarray``、``float``、``np.linalg.norm``、``np.max``、``np.abs``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    effort = np.asarray(data.actuator_force[:arm_dofs], dtype=float)
    return float(np.linalg.norm(effort)), float(np.max(np.abs(effort), initial=0.0))


def motor_effort_vector(data, arm_dofs: int = 5) -> np.ndarray:
    """Return the observable per-joint effort vector.

    MuJoCo actuator effort represents calibrated motor-current-derived torque in
    simulation. A real implementation supplies the same vector after applying
    its current-to-torque calibration.

    返回机械臂各关节的可观测努力量向量。仿真使用执行器力矩；真实系统应在
    完成电流到力矩标定后提供同形状向量。

    English contract / 英文契约:
        Purpose: normalize the per-joint motor-effort input.
        Inputs: robot state and number of arm joints.
        Output: copied floating-point effort vector.
        Side effects: none.

    中文契约：
        用途：统一逐关节电机努力量输入。
        输入：机器人状态和机械臂关节数。
        输出：复制后的浮点努力量向量。
        副作用：无。
    """

    return np.asarray(data.actuator_force[:arm_dofs], dtype=np.float64).copy()


def motor_state_vector(data, arm_dofs: int = 5) -> np.ndarray:
    """Return the robot state used to select a no-contact current baseline.

    The vector contains joint position, velocity, and servo tracking error.
    These terms capture pose-dependent gravity, motion, and controller load
    without reading object pose or contact truth.

    返回用于检索无接触电流基线的机器人状态：关节位置、速度和伺服跟踪误差。
    它描述姿态相关重力、正常运动和控制负载，不读取物体位姿或接触真值。

    English contract / 英文契约:
        Purpose: build the lookup key for a state-conditioned current baseline.
        Inputs: robot state and number of arm joints.
        Output: concatenated position, velocity, and tracking-error vector.
        Side effects: none.

    中文契约：
        用途：构造状态相关电流基线的检索键。
        输入：机器人状态和机械臂关节数。
        输出：拼接后的关节位置、速度和跟踪误差向量。
        副作用：无。
    """

    q = np.asarray(data.qpos[:arm_dofs], dtype=np.float64)
    qvel = np.asarray(data.qvel[:arm_dofs], dtype=np.float64)
    tracking = np.asarray(data.ctrl[:arm_dofs], dtype=np.float64) - q
    return np.concatenate((q, qvel, tracking))


@dataclass
class StateConditionedEffortMonitor:
    """Estimate contact load as residual from nearby no-contact robot states.

    Baseline samples are collected only on paths that are known, from planning
    geometry, to precede contact. At query time the monitor finds nearby robot
    states and uses their median effort as the expected normal-motion current.
    The output is therefore robust to pose, velocity, controller error, and an
    already-carried load when the corresponding calibrated samples are present.

    基线样本只在规划几何明确处于接触前的路径上采集。查询时按关节位置、速度
    和跟踪误差寻找相近状态，用其中位努力量作为正常动作电流。只要标定数据
    覆盖对应状态，姿态、速度、控制误差和已有负载就不会被误认为碰撞。
    """

    max_samples: int = cfg.CLUTTER_PUSH_EFFORT_BASELINE_MAX_SAMPLES
    neighbors: int = cfg.CLUTTER_PUSH_EFFORT_BASELINE_NEIGHBORS
    min_samples: int = cfg.CLUTTER_PUSH_EFFORT_BASELINE_MIN_SAMPLES
    states: list[np.ndarray] = field(default_factory=list)
    efforts: list[np.ndarray] = field(default_factory=list)
    residual_peak: float = 0.0

    def add_baseline(self, data) -> None:
        """Record one trusted no-contact robot state and effort sample.

        记录一个由规划路径保证无接触的机器人状态和努力量样本。

        English contract / 英文契约:
            Purpose: append one trusted no-contact calibration sample.
            Inputs: current robot state.
            Output: none.
            Side effects: updates the bounded baseline sample library.

        中文契约：
            用途：追加一个可信的无接触标定样本。
            输入：当前机器人状态。
            输出：无。
            副作用：更新有容量上限的基线样本库。
        """

        self.states.append(motor_state_vector(data))
        self.efforts.append(motor_effort_vector(data))
        if len(self.states) > int(self.max_samples):
            self.states = self.states[-int(self.max_samples) :]
            self.efforts = self.efforts[-int(self.max_samples) :]

    @property
    def ready(self) -> bool:
        """Return whether enough baseline samples exist for residual control.

        返回基线样本是否足以启用残差控制。

        English contract / 英文契约:
            Purpose: gate residual control until calibration is sufficient.
            Inputs: monitor state.
            Output: readiness boolean.
            Side effects: none.

        中文契约：
            用途：在标定样本足够前禁止启用残差控制。
            输入：监视器状态。
            输出：是否就绪。
            副作用：无。
        """

        return len(self.states) >= max(int(self.min_samples), 1)

    def expected_effort(self, data) -> np.ndarray:
        """Predict normal effort from nearest calibrated robot states.

        根据最相近的已标定机器人状态预测正常努力量。

        English contract / 英文契约:
            Purpose: estimate normal motion effort at the current robot state.
            Inputs: current robot state and stored calibration samples.
            Output: median effort vector from nearest states.
            Side effects: none.

        中文契约：
            用途：估计当前机器人状态下的正常动作努力量。
            输入：当前机器人状态和已保存标定样本。
            输出：最近状态样本的努力量中位向量。
            副作用：无。
        """

        current = motor_effort_vector(data)
        if not self.ready:
            return current
        state = motor_state_vector(data)
        matrix = np.asarray(self.states, dtype=np.float64)
        arm_dofs = len(current)
        scales = np.concatenate(
            (
                np.full(arm_dofs, cfg.CLUTTER_PUSH_EFFORT_STATE_Q_SCALE),
                np.full(arm_dofs, cfg.CLUTTER_PUSH_EFFORT_STATE_V_SCALE),
                np.full(
                    arm_dofs,
                    cfg.CLUTTER_PUSH_EFFORT_STATE_TRACKING_SCALE,
                ),
            )
        )
        distance = np.linalg.norm((matrix - state) / np.maximum(scales, 1e-6), axis=1)
        count = min(max(int(self.neighbors), 1), len(distance))
        nearest = np.argpartition(distance, count - 1)[:count]
        return np.median(np.asarray(self.efforts)[nearest], axis=0)

    def residual(self, data) -> tuple[float, float]:
        """Return L2 and maximum current residual without simulator truth.

        返回努力量残差的 L2 范数和最大绝对值，不使用仿真接触真值。

        English contract / 英文契约:
            Purpose: measure extra load above the state-conditioned baseline.
            Inputs: current robot state and effort.
            Output: L2 and maximum absolute residual.
            Side effects: updates the audit peak.

        中文契约：
            用途：测量超过状态相关基线的额外负载。
            输入：当前机器人状态与努力量。
            输出：残差 L2 范数和最大绝对值。
            副作用：更新审计峰值。
        """

        delta = motor_effort_vector(data) - self.expected_effort(data)
        l2 = float(np.linalg.norm(delta))
        maximum = float(np.max(np.abs(delta), initial=0.0))
        self.residual_peak = max(self.residual_peak, maximum)
        return l2, maximum


def joint_tracking_error(data, arm_dofs: int = 5) -> tuple[float, float]:
    """Return L2 and max absolute position-control errors for arm joints.

    English contract / 英文契约:
        Purpose: ``joint_tracking_error`` implements the joint tracking error step.
        Inputs: ``data``, ``arm_dofs``.
        Output: Returns ``tuple[float, float]``.
        Flow: directly calls ``np.asarray``, ``float``, ``np.linalg.norm``, ``np.max``, ``np.abs``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``joint_tracking_error`` 实现`joint``tracking``error`步骤。
        输入：``data``、``arm_dofs``。
        输出：返回 ``tuple[float, float]``。
        流程：直接调用 ``np.asarray``、``float``、``np.linalg.norm``、``np.max``、``np.abs``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    error = np.asarray(data.ctrl[:arm_dofs], dtype=float) - np.asarray(data.qpos[:arm_dofs], dtype=float)
    return float(np.linalg.norm(error)), float(np.max(np.abs(error), initial=0.0))


def limit_joint_command_tracking_lead(
    measured_qpos: np.ndarray,
    desired_ctrl: np.ndarray,
    max_error: float | None,
    arm_dofs: int = 5,
) -> np.ndarray:
    """Limit a new arm command to a bounded lead over measured joints.

    English contract:
        Inputs: measured joint positions, a desired controller command, an
        optional per-joint lead limit in radians, and the number of arm joints.
        Output: a copied command whose arm-joint infinity-norm error is no
        greater than ``max_error``; non-arm commands are unchanged.
        Side effects: none.

    The tracking gate used to correct an excessive command only on the next
    simulation iteration. A newly generated command could therefore run one
    physics step beyond the same limit. Applying this helper before assignment
    closes that one-step gap without changing the geometric path.

    中文契约：
        输入：实测关节位置、期望控制命令、可选的单关节领先上限（弧度）
        以及机械臂关节数量。
        输出：一份命令副本；机械臂关节的最大领先量不超过上限，夹爪等
        非机械臂命令保持不变。
        副作用：无。

    旧门控只会在下一次仿真循环发现命令超前并回缩，因此新命令仍可能先
    越过门限执行一个物理步。本函数在命令写入前就施加同一上限，堵住这次
    “单步偷跑”，但不改变原规划几何路径。
    """

    limited = np.asarray(desired_ctrl, dtype=float).copy()
    measured = np.asarray(measured_qpos, dtype=float)
    count = max(min(int(arm_dofs), limited.size, measured.size), 0)
    if max_error is None or count == 0:
        return limited
    limit = max(float(max_error), 0.0)
    delta = limited[:count] - measured[:count]
    peak = float(np.max(np.abs(delta), initial=0.0))
    if peak > limit:
        if limit <= 0.0:
            limited[:count] = measured[:count]
        else:
            limited[:count] = measured[:count] + delta * (limit / peak)
    return limited


def limit_pusher_tcp_command_speed(
    mujoco,
    model,
    data,
    desired_ctrl: np.ndarray,
    site_name: str,
    max_speed: float,
    max_acceleration: float = 0.0,
    arm_dofs: int = 5,
) -> tuple[np.ndarray, float, float]:
    """Limit one joint command by its local planar TCP displacement.

    English contract:
        Inputs: current robot state, a desired joint command, pushing site, and
        maximum planar TCP speed in metres per second, and an optional command
        acceleration limit in metres per second squared.
        Output: limited command, unlimited predicted speed, and applied scale.
        Side effects: none. The current command is advanced toward the desired
        command at the requested TCP speed, while the caller separately bounds
        command-to-measured tracking error. Object pose and contact truth are
        not inputs.

    中文契约：
        输入：当前机器人状态、期望关节命令、推动 site、TCP 平面速度上限，
        以及可选的命令加速度上限。
        输出：限速后的命令、限速前预测速度和缩放比例。
        副作用：无。当前控制目标按指定 TCP 速度朝期望命令前进，调用者另行
        限制命令相对实测关节的领先量；不读取物体位姿或接触真值。
    """

    desired = np.asarray(desired_ctrl, dtype=float).copy()
    speed_limit = max(float(max_speed), 0.0)
    controlled = max(
        min(int(arm_dofs), len(desired), len(data.qpos), int(model.nv)),
        0,
    )
    timestep = max(float(model.opt.timestep), 1e-9)
    if speed_limit <= 0.0 or controlled == 0:
        return desired, 0.0, 1.0

    jacp = np.zeros((3, int(model.nv)), dtype=float)
    jacr = np.zeros((3, int(model.nv)), dtype=float)
    mujoco.mj_jacSite(model, data, jacp, jacr, int(model.site(site_name).id))
    command_start = np.asarray(data.ctrl[:controlled], dtype=float).copy()
    joint_delta = desired[:controlled] - command_start
    planar_delta = jacp[:2, :controlled] @ joint_delta
    predicted_speed = float(np.linalg.norm(planar_delta)) / timestep
    acceleration_limit = max(float(max_acceleration), 0.0)
    if acceleration_limit > 0.0:
        measured_velocity = jacp[:2, :controlled] @ np.asarray(
            data.qvel[:controlled], dtype=float
        )
        speed_limit = min(
            speed_limit,
            float(np.linalg.norm(measured_velocity)) + acceleration_limit * timestep,
        )
    if predicted_speed <= speed_limit + 1e-12:
        return desired, predicted_speed, 1.0

    scale = float(np.clip(speed_limit / predicted_speed, 0.0, 1.0))
    desired[:controlled] = command_start + (scale * joint_delta)
    return desired, predicted_speed, scale


def advance_tcp_command_speed_cap(
    current_cap: float,
    maximum_speed: float,
    maximum_acceleration: float,
    timestep: float,
) -> float:
    """Advance a stateful TCP command-speed cap by one simulation step.

    English contract:
        Inputs: the previous command-speed cap, absolute speed limit,
        acceleration limit, and simulation timestep.
        Output: the next non-negative command-speed cap. A non-positive
        acceleration disables ramping and returns the absolute speed limit.
        Side effects: none; callers own and persist the returned state.

    中文契约：
        输入：上一个仿真步的指令速度上限、绝对速度上限、加速度上限和
        仿真时间步。
        输出：下一步的非负指令速度上限。加速度非正时关闭爬升，
        直接返回绝对速度上限。无副作用，状态由调用者保存。
    """

    speed_limit = max(float(maximum_speed), 0.0)
    acceleration_limit = max(float(maximum_acceleration), 0.0)
    if acceleration_limit <= 0.0:
        return speed_limit
    return min(
        speed_limit,
        max(float(current_cap), 0.0)
        + acceleration_limit * max(float(timestep), 0.0),
    )


def terminal_push_advance_cap(
    remaining: float,
    taper_distance: float,
    start_advance: float,
    minimum_advance: float,
) -> float:
    """Return a smooth command-step cap for the final push segment.

    English contract / 英文契约:
        Purpose: ``terminal_push_advance_cap`` implements the terminal push advance cap step.
        Inputs: ``remaining``, ``taper_distance``, ``start_advance``, ``minimum_advance``.
        Output: Returns ``float``.
        Flow: directly calls ``max``, ``float``, ``np.clip``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``terminal_push_advance_cap`` 实现`terminal`推动`advance``cap`步骤。
        输入：``remaining``、``taper_distance``、``start_advance``、``minimum_advance``。
        输出：返回 ``float``。
        流程：直接调用 ``max``、``float``、``np.clip``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    # smoothstep 保证进入减速区和到达终点时都没有推进步长突变。
    distance = max(float(taper_distance), 1e-9)
    ratio = float(np.clip(float(remaining) / distance, 0.0, 1.0))
    smooth = ratio * ratio * (3.0 - 2.0 * ratio)
    low = max(float(minimum_advance), 1e-6)
    high = max(float(start_advance), low)
    return low + (high - low) * smooth


def contact_start_advance_cap(
    contact_progress: float,
    ramp_distance: float,
    minimum_advance: float,
    contact_advance: float,
) -> float:
    """Ramp command lead smoothly after reaching the planned contact plane.

    Inputs / 输入:
        contact_progress: observed pushing-TCP travel beyond the planned face.
        ramp_distance: distance over which static-friction startup is softened.
        minimum_advance/contact_advance: command-lead bounds.
        ``contact_progress``：推动 TCP 越过规划接触面的距离；其余参数为
        爬升距离、最低指令超前和稳定滑动阶段指令超前。

    Output / 输出:
        A smoothstep-interpolated command cap. No object pose, contact identity,
        or simulator force is read.
        smoothstep 插值得到的指令超前上限；不读取物体位姿、接触身份或
        仿真接触力。
    """

    low = max(float(minimum_advance), 1e-6)
    high = max(float(contact_advance), low)
    distance = float(ramp_distance)
    if distance <= 1e-9:
        return high
    ratio = float(np.clip(float(contact_progress) / distance, 0.0, 1.0))
    smooth = ratio * ratio * (3.0 - 2.0 * ratio)
    return low + (high - low) * smooth


@dataclass(frozen=True)
class PushMotionProfile:
    """Robot-observable speed envelope for one planned push.

    The profile is derived from observed contact geometry. It contains no
    simulator object pose or contact-force feedback.

    中文：单次推动的机器人可观测速度包络。它只由观测接触几何生成，
    不包含仿真物体位姿或接触力反馈。
    """

    leverage_ratio: float
    risk: float
    start_advance: float
    minimum_advance: float
    contact_advance: float
    contact_ramp_distance: float
    terminal_taper_distance: float
    loading_ratio: float
    loading_delta: float
    release_ratio: float
    loading_relax_blend: float


def push_motion_profile(
    plan: PushPlan,
    *,
    adjacent_group_push: bool = False,
) -> PushMotionProfile:
    """Build a smooth execution profile from observed tipping leverage.

    Inputs / 输入:
        A push plan carrying contact height and directional support half-width;
        coupled pushes are explicitly identified by the caller.
        包含接触高度和推动方向支撑半宽的计划；调用者显式标记成组推动。

    Output / 输出:
        Continuous motion parameters. Coupled pushes retain their established
        conservative values. Disabling the feature restores the legacy single-
        blocker values exactly.
        连续运动参数。成组推动保留既有保守参数；关闭特性开关时，单障碍
        精确恢复旧参数。
    """

    if adjacent_group_push:
        return PushMotionProfile(
            leverage_ratio=0.0,
            risk=0.0,
            start_advance=float(cfg.ADJACENT_GROUP_PUSH_START_ADVANCE),
            minimum_advance=float(cfg.ADJACENT_GROUP_PUSH_MIN_ADVANCE),
            contact_advance=float(cfg.ADJACENT_GROUP_PUSH_CONTACT_ADVANCE),
            contact_ramp_distance=0.0,
            terminal_taper_distance=float(cfg.CLUTTER_PUSH_TERMINAL_TAPER_DISTANCE),
            loading_ratio=float(cfg.CLUTTER_PUSH_EFFORT_LOADING_RATIO),
            loading_delta=float(cfg.CLUTTER_PUSH_EFFORT_LOADING_DELTA),
            release_ratio=float(cfg.CLUTTER_PUSH_EFFORT_RELEASE_RATIO),
            loading_relax_blend=1.0,
        )

    legacy = PushMotionProfile(
        leverage_ratio=0.0,
        risk=0.0,
        start_advance=float(cfg.CLUTTER_PUSH_START_ADVANCE),
        minimum_advance=float(cfg.CLUTTER_MIN_ADVANCE),
        contact_advance=float(cfg.CLUTTER_PUSH_CONTACT_ADVANCE),
        contact_ramp_distance=0.0,
        terminal_taper_distance=float(cfg.CLUTTER_PUSH_TERMINAL_TAPER_DISTANCE),
        loading_ratio=float(cfg.CLUTTER_PUSH_EFFORT_LOADING_RATIO),
        loading_delta=float(cfg.CLUTTER_PUSH_EFFORT_LOADING_DELTA),
        release_ratio=float(cfg.CLUTTER_PUSH_EFFORT_RELEASE_RATIO),
        loading_relax_blend=1.0,
    )
    if not bool(getattr(cfg, "CLUTTER_PUSH_LEVERAGE_PROFILE_ENABLED", False)):
        return legacy

    support_half = float(plan.support_half_width or 0.0)
    contact_height = max(float(plan.height) - float(cfg.PLAT_TOP), 0.0)
    if support_half <= 1e-9:
        return legacy
    leverage = contact_height / support_half
    low = float(getattr(cfg, "CLUTTER_PUSH_LEVERAGE_LOW", 0.60))
    high = max(float(getattr(cfg, "CLUTTER_PUSH_LEVERAGE_HIGH", 1.40)), low + 1e-6)
    t = float(np.clip((leverage - low) / (high - low), 0.0, 1.0))
    risk = t * t * (3.0 - 2.0 * t)

    def blend(normal: float, cautious: float) -> float:
        """Blend nominal and cautious motion limits by tipping risk.

        按当前倾覆风险在常规与保守运动门限之间平滑插值。
        """

        return (1.0 - risk) * float(normal) + risk * float(cautious)

    return PushMotionProfile(
        leverage_ratio=float(leverage),
        risk=float(risk),
        start_advance=blend(
            legacy.start_advance,
            getattr(cfg, "CLUTTER_PUSH_HIGH_LEVERAGE_START_ADVANCE", 0.04),
        ),
        minimum_advance=blend(
            legacy.minimum_advance,
            getattr(cfg, "CLUTTER_PUSH_HIGH_LEVERAGE_MIN_ADVANCE", 0.015),
        ),
        contact_advance=blend(
            legacy.contact_advance,
            getattr(cfg, "CLUTTER_PUSH_HIGH_LEVERAGE_CONTACT_ADVANCE", 0.025),
        ),
        contact_ramp_distance=risk
        * float(getattr(cfg, "CLUTTER_PUSH_CONTACT_RAMP_DISTANCE", 0.012)),
        terminal_taper_distance=blend(
            legacy.terminal_taper_distance,
            getattr(
                cfg,
                "CLUTTER_PUSH_HIGH_LEVERAGE_TERMINAL_TAPER_DISTANCE",
                0.022,
            ),
        ),
        loading_ratio=blend(
            legacy.loading_ratio,
            getattr(cfg, "CLUTTER_PUSH_HIGH_LEVERAGE_LOADING_RATIO", 1.02),
        ),
        loading_delta=blend(
            legacy.loading_delta,
            getattr(cfg, "CLUTTER_PUSH_HIGH_LEVERAGE_LOADING_DELTA", 0.10),
        ),
        release_ratio=blend(
            legacy.release_ratio,
            getattr(cfg, "CLUTTER_PUSH_HIGH_LEVERAGE_RELEASE_RATIO", 0.92),
        ),
        loading_relax_blend=blend(
            legacy.loading_relax_blend,
            getattr(cfg, "CLUTTER_PUSH_HIGH_LEVERAGE_RELAX_BLEND", 0.45),
        ),
    )


def terminal_effort_envelope(
    sliding_effort: float,
    remaining: float,
    taper_distance: float,
    terminal_ratio: float,
    baseline_effort: float = 0.0,
) -> float:
    """Decrease allowable effort from sliding level to just below friction.

    English contract / 英文契约:
        Purpose: ``terminal_effort_envelope`` implements the terminal effort envelope step.
        Inputs: ``sliding_effort``, ``remaining``, ``taper_distance``, ``terminal_ratio``.
        Output: Returns ``float``.
        Flow: directly calls ``max``, ``float``, ``np.clip``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``terminal_effort_envelope`` 实现`terminal``effort``envelope`步骤。
        输入：``sliding_effort``、``remaining``、``taper_distance``、``terminal_ratio``。
        输出：返回 ``float``。
        流程：直接调用 ``max``、``float``、``np.clip``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    # 终点目标严格小于滑动阶段的努力量估计，避免撤离前继续推动物块。
    friction = max(float(sliding_effort), 1e-6)
    baseline = float(np.clip(float(baseline_effort), 0.0, friction))
    ratio = float(np.clip(float(remaining) / max(float(taper_distance), 1e-9), 0.0, 1.0))
    # Only the contact-induced excess may be reduced below the sliding value.
    # The pose-dependent no-contact baseline remains physically necessary.
    # 只衰减高于空载基线的接触增量；姿态相关的空载努力量仍是物理必需项。
    excess = max(friction - baseline, 0.0)
    terminal = baseline + excess * float(np.clip(terminal_ratio, 0.0, 0.999))
    return terminal + (friction - terminal) * ratio


def bounded_lag_low_resistance_progress(
    motion_confirmation_distance: float | None,
) -> float:
    """Return a reachable low-resistance confirmation distance.

    A bounded-lag push must be able to classify low-resistance motion before
    the unconfirmed-travel guard fires. The observation still combines actual
    pad progress with an actuator-effort reading below the loading threshold;
    it does not read object pose or velocity.

    English contract / 英文契约:
        Purpose: keep low-resistance motion confirmation reachable before the
        bounded-lag abort guard.
        Input: the maximum unconfirmed pad travel, or ``None`` for an ordinary
        push.
        Output: a non-negative distance used by ``EffortMotionObserver``.
        Side effects: none.

    中文契约：
        用途：确保低阻力运动确认能在有界滞后中止门限之前发生。
        输入：夹垫允许的最大未确认行程；普通推动传入 ``None``。
        输出：``EffortMotionObserver`` 使用的非负低阻力确认距离。
        副作用：无。该判断只结合夹垫实际位移与电机努力量，不读取物体
        位姿或速度真值。
    """

    configured = max(float(cfg.CLUTTER_PUSH_LOW_RESISTANCE_PROGRESS), 0.0)
    if motion_confirmation_distance is None:
        return configured
    return min(configured, max(float(motion_confirmation_distance), 0.0))


def update_blocker_started_moving(
    already_started: bool,
    motion_state: str,
    actual_motion: float | None = None,
    motion_threshold: float = cfg.CLUTTER_PUSH_PRIVILEGED_MIN_MOTION,
) -> bool:
    """Return the sticky transition from startup loading to coupled motion.

    Inputs / 输入:
        Previous switch state, the observable/privileged motion-state label,
        and optional simulator displacement used only by the privileged
        execution adapter.

    Output / 输出:
        Once sliding has been observed, returns ``True`` for the rest of the
        push. A later loading spike cannot reset the switch.

    中文：这是一个粘性开关。电流残差状态报告滑动，或仿真特权反馈
    确认障碍已移动后，本次推动始终保持 ``True``。后续推力再次升高
    不会把系统退回“障碍未移动”状态。
    """

    if bool(already_started):
        return True
    if str(motion_state) in {"sliding", "low_resistance_progress", "sliding_truth"}:
        return True
    return bool(
        actual_motion is not None
        and float(actual_motion) >= max(float(motion_threshold), 0.0)
    )


@dataclass
class EffortMotionObserver:
    """Infer push loading and sliding from robot actuator effort only.

    The observer calibrates a free-motion effort baseline before the planned
    contact zone, detects a relative loading peak, then marks sliding after the
    load falls for several samples while the pad keeps advancing. Object pose,
    velocity, and MuJoCo contact truth are not inputs.
    """

    contact_projection: float
    slow_distance: float = cfg.CLUTTER_PUSH_CONTACT_SLOW_DISTANCE
    loading_ratio: float = cfg.CLUTTER_PUSH_EFFORT_LOADING_RATIO
    loading_delta: float = cfg.CLUTTER_PUSH_EFFORT_LOADING_DELTA
    release_ratio: float = cfg.CLUTTER_PUSH_EFFORT_RELEASE_RATIO
    min_follow: float = cfg.CLUTTER_PUSH_EFFORT_MIN_FOLLOW
    release_samples: int = cfg.CLUTTER_PUSH_EFFORT_RELEASE_SAMPLES
    clear_ratio: float = cfg.CLUTTER_PUSH_EFFORT_CLEAR_RATIO
    low_resistance_progress: float = cfg.CLUTTER_PUSH_LOW_RESISTANCE_PROGRESS
    baseline_samples: list[float] = field(default_factory=list)
    baseline: float | None = None
    effort_peak: float = 0.0
    contact_effort_peak: float = 0.0
    loading_projection: float | None = None
    release_count: int = 0
    sliding_effort_samples: list[float] = field(default_factory=list)
    state: str = "free"

    def in_contact_zone(self, projection: float) -> bool:
        """Implement the module's in contact zone operation.

        实现本模块的`in`接触`zone`功能。

        English contract / 英文契约:
            Purpose: ``EffortMotionObserver.in_contact_zone`` implements the in contact zone step.
            Inputs: ``self``, ``projection``.
            Output: Returns ``bool``.
            Flow: directly calls ``float``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``EffortMotionObserver.in_contact_zone`` 实现`in`接触`zone`步骤。
            输入：``self``、``projection``。
            输出：返回 ``bool``。
            流程：直接调用 ``float``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return float(projection) >= float(self.contact_projection - self.slow_distance)

    def update(self, projection: float, effort_max: float) -> str:
        """Implement the module's update operation.

        实现本模块的`update`功能。

        English contract / 英文契约:
            Purpose: ``EffortMotionObserver.update`` implements the update step.
            Inputs: ``self``, ``projection``, ``effort_max``.
            Output: Returns ``str``.
            Flow: directly calls ``float``, ``self.in_contact_zone``, ``self.baseline_samples.append``, ``np.median``, ``max``, ``self.sliding_effort_samples.append``; contains 9 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``EffortMotionObserver.update`` 实现`update`步骤。
            输入：``self``、``projection``、``effort_max``。
            输出：返回 ``str``。
            流程：直接调用 ``float``、``self.in_contact_zone``、``self.baseline_samples.append``、``np.median``、``max``、``self.sliding_effort_samples.append``；包含 9 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """
        projection = float(projection)
        effort_max = float(effort_max)
        if not self.in_contact_zone(projection):
            self.baseline_samples.append(effort_max)
            self.baseline_samples = self.baseline_samples[-40:]
            return self.state
        if self.baseline is None:
            samples = self.baseline_samples[-20:]
            self.baseline = float(np.median(samples)) if samples else max(effort_max, 1e-6)
        self.contact_effort_peak = max(self.contact_effort_peak, effort_max)
        loading_level = max(
            self.baseline * float(self.loading_ratio),
            self.baseline + float(self.loading_delta),
        )
        if self.state in {"free", "low_resistance_progress"}:
            # A low-resistance start may encounter higher friction later. The
            # old one-way state machine ignored that late load and kept pushing
            # with accumulated position error. Re-enter loading so the runtime
            # compliance branch can yield before force continues to grow.
            # 低阻启动后仍可能遇到更高摩擦。旧单向状态机忽略后续加载，
            # 导致位置误差持续积累；现在重新进入 loading，让执行器及时顺应。
            if effort_max >= loading_level:
                self.state = "loading"
                self.effort_peak = effort_max
                self.loading_projection = projection
                self.release_count = 0
            elif (
                self.state == "free"
                and projection
                >= self.contact_projection + float(self.low_resistance_progress)
            ):
                # Reaching useful progress without crossing the static-load
                # threshold is itself evidence of a low-resistance slide. The
                # previous baseline*clear_ratio ceiling rejected real motion
                # whenever steady sliding current was modestly above no-load.
                # 接触区后已产生有效推进且电流始终未越过静摩擦加载门限，
                # 即可判定为低阻力滑动；不再要求滑动电流近似空载电流。
                self.state = "low_resistance_progress"
                self.sliding_effort_samples.append(effort_max)
            return self.state
        if self.state == "loading":
            self.effort_peak = max(self.effort_peak, effort_max)
            travelled = projection - float(self.loading_projection or projection)
            released = effort_max <= self.effort_peak * float(self.release_ratio)
            if travelled >= float(self.min_follow) and released:
                self.release_count += 1
            else:
                self.release_count = 0
            if self.release_count >= int(self.release_samples):
                self.state = "sliding"
        if self.state in {"sliding", "low_resistance_progress"}:
            self.sliding_effort_samples.append(effort_max)
            self.sliding_effort_samples = self.sliding_effort_samples[-30:]
        return self.state

    def contact_effort_rise(self) -> float:
        """Return peak contact-zone effort above the no-contact baseline.

        Output / 输出:
            Non-negative motor-effort increase measured after entering the
            planned contact zone. No object pose or contact truth is read.
            进入计划接触区后，电机努力量相对空载基线的非负增量；
            不读取物体位姿或接触真值。
        """

        if self.baseline is None:
            return 0.0
        return max(float(self.contact_effort_peak) - float(self.baseline), 0.0)

    def sliding_effort_estimate(self, current_effort: float | None = None) -> float:
        """Estimate the effort needed to sustain sliding from robot signals.

        English contract / 英文契约:
            Purpose: ``EffortMotionObserver.sliding_effort_estimate`` implements the sliding effort estimate step.
            Inputs: ``self``, ``current_effort``.
            Output: Returns ``float``.
            Flow: directly calls ``float``, ``np.median``, ``max``; contains 3 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``EffortMotionObserver.sliding_effort_estimate`` 实现`sliding``effort`估计步骤。
            输入：``self``、``current_effort``。
            输出：返回 ``float``。
            流程：直接调用 ``float``、``np.median``、``max``；包含 3 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """

        if self.sliding_effort_samples:
            return float(np.median(self.sliding_effort_samples[-20:]))
        if self.effort_peak > 0.0:
            return float(self.effort_peak * self.release_ratio)
        if self.baseline is not None:
            return float(self.baseline * self.clear_ratio)
        return max(float(current_effort or 0.0), 1e-6)


def planned_contact_from_observation(
    projection: float,
    required_projection: float | None,
    motion_state: str,
    contact_effort_rise: float | None = None,
    minimum_effort_rise: float = 0.0,
) -> bool:
    """Confirm planned contact from TCP geometry and motor loading evidence.

    The planned contact surface has already been chosen and collision-checked
    from RGB-D occupancy. Runtime confirmation requires the observed pushing TCP
    to reach that plane and the current-residual observer to report loading or
    subsequent motion. No simulator geom identity is read.

    计划推面已由 RGB-D 占用完成选择和碰撞检查。运行时只有在推动 TCP 到达
    该平面，且电流残差观察器报告加载或后续滑动时，才确认预计接触；不读取
    任何仿真 geom 身份。

    English contract / 英文契约:
        Purpose: confirm expected contact from planned geometry and effort state.
        Inputs: TCP projection, required contact projection, and inferred motion
        state.
        Output: contact-confirmed boolean.
        Side effects: none.

    中文契约：
        用途：根据计划几何和努力量状态确认预计接触。
        输入：TCP 投影、要求的接触投影和推断运动状态。
        输出：接触是否已确认。
        副作用：无。
    """

    if required_projection is None:
        return False
    reached = float(projection) >= float(required_projection)
    if not reached:
        return False
    state = str(motion_state)
    if state in {"loading", "sliding"}:
        return True
    if state != "low_resistance_progress":
        return False
    # Low-resistance TCP travel is accepted only when it also carries a small
    # observable load increase. Otherwise an inaccurate virtual contact point
    # could advance through empty space and falsely report object motion.
    # 低阻力 TCP 前进只有在同时观测到小幅加载增量时才能确认接触；
    # 否则虚拟接触点可能只是穿过空间，并未真正推动障碍。
    if contact_effort_rise is None:
        return float(minimum_effort_rise) <= 0.0
    return float(contact_effort_rise) >= max(float(minimum_effort_rise), 0.0)


# Guarded joint-path controller / 带守卫的关节路径控制器


def _step_with_viewer(
    mujoco,
    model,
    data,
    viewer=None,
    overlay=None,
    telemetry: PushExecutionTelemetry | None = None,
    phase: str = "path",
) -> bool:
    """Implement the module's step with viewer operation.

    实现本模块的`step``with``viewer`功能。

    English contract / 英文契约:
        Purpose: ``_step_with_viewer`` implements the step with viewer step.
        Inputs: ``mujoco``, ``model``, ``data``, ``viewer``, ``overlay``, ``telemetry``, ``phase``.
        Output: Returns ``bool``.
        Flow: directly calls ``mujoco.mj_step``, ``telemetry.observe``, ``eval_shapes.sync_viewer``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_step_with_viewer`` 实现`step``with``viewer`步骤。
        输入：``mujoco``、``model``、``data``、``viewer``、``overlay``、``telemetry``、``phase``。
        输出：返回 ``bool``。
        流程：直接调用 ``mujoco.mj_step``、``telemetry.observe``、``eval_shapes.sync_viewer``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    mujoco.mj_step(model, data)
    if telemetry is not None:
        telemetry.observe(mujoco, phase)
    return eval_shapes.sync_viewer(viewer, mujoco, overlay, data)
