"""Guarded joint-path following for obstacle pushes.

Inputs / 输入:
    MuJoCo robot state, joint waypoints, phase-specific contact permissions,
    tracking limits, and optional force/effort feedback configuration.

Outputs / 输出:
    A structured path result describing completion, safety aborts, tracking,
    contact, force, and effort evidence.

Responsibility / 职责:
    This module advances one validated joint path. It does not choose a
    blocker, solve push waypoints, or decide the next task-level phase.

    本模块只执行一条已经验证的关节路径；它不选择障碍、不求解推动路点，
    也不决定任务级的下一阶段。

Information boundary / 信息边界:
    Simulator contact truth is consumed only by the configured execution
    safety/feedback adapter. It is never returned to geometric planning.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import config as cfg
from push_execution import (
    EffortMotionObserver,
    PushExecutionTelemetry,
    StateConditionedEffortMonitor,
    _step_with_viewer,
    advance_tcp_command_speed_cap,
    bounded_lag_low_resistance_progress,
    contact_start_advance_cap,
    guarded_robot_contacts,
    joint_tracking_error,
    limit_joint_command_tracking_lead,
    limit_pusher_tcp_command_speed,
    motor_effort_proxy,
    planned_contact_from_observation,
    push_contact_position,
    push_feedback_mode,
    push_geometry_snapshot,
    simulator_contact_force_for_audit,
    simulator_planned_contact,
    startup_force_limit_exceeded,
    synchronize_recovery_control_to_measured_state,
    terminal_effort_envelope,
    terminal_push_advance_cap,
    update_blocker_started_moving,
)


def limit_synchronized_path_tracking_lead(
    measured_q: np.ndarray,
    path_start_q: np.ndarray,
    path_target_q: np.ndarray,
    desired_q: np.ndarray,
    max_lead: float,
) -> np.ndarray:
    """Limit endpoint tracking while staying on the planned joint segment.

    Inputs / 输入:
        Measured joints, the current planned segment endpoints, its desired
        command, and the maximum arm-joint lead. / 实测关节、当前规划线段
        起终点、期望命令及允许的最大关节超前量。
    Output / 输出:
        A command whose first five joints share one scalar path progress. The
        gripper command is copied unchanged. / 前五个关节共用同一轨迹进度、
        夹爪命令保持不变的新命令。
    Responsibility / 职责:
        Prevent the endpoint loop from alternating between a pulled-back
        command and the full target. Unlike independent joint clipping, this
        helper cannot bend the planner-audited joint segment. / 防止终点追赶在
        收回命令和完整目标之间振荡；不同于逐关节裁剪，它不会掰弯已审计线段。
    """

    measured = np.asarray(measured_q, dtype=float)
    start = np.asarray(path_start_q, dtype=float)
    target = np.asarray(path_target_q, dtype=float)
    desired = np.asarray(desired_q, dtype=float)
    result = desired.copy()
    arm_size = min(5, len(measured), len(start), len(target), len(desired))
    if arm_size <= 0:
        return result

    delta = target[:arm_size] - start[:arm_size]
    active = np.abs(delta) > 1e-12
    if not np.any(active):
        return result

    desired_progress = float(
        np.median(
            (desired[:arm_size][active] - start[:arm_size][active])
            / delta[active]
        )
    )
    desired_progress = float(np.clip(desired_progress, 0.0, 1.0))
    lead = max(float(max_lead), 0.0)
    directional_limit = (
        measured[:arm_size][active]
        + np.sign(delta[active]) * lead
        - start[:arm_size][active]
    ) / delta[active]
    safe_progress = float(
        np.clip(
            min(desired_progress, float(np.min(directional_limit))),
            0.0,
            desired_progress,
        )
    )
    result[:arm_size] = start[:arm_size] + delta * safe_progress
    return result


@dataclass
class PushEndpointWatchdog:
    """Bound terminal convergence by task-space progress.

    Inputs / 输入:
        Position tolerance, minimum measurable projection gain, consecutive
        no-progress limit, and an absolute per-waypoint step limit.
        终点位置容差、最小可测投影增量、连续无进展步数和单路点绝对步数上限。
    Output / 输出:
        ``observe()`` returns ``reached``, ``no_progress``, ``step_limit``, or
        ``None`` while execution may continue.
        ``observe()`` 返回 ``reached``、``no_progress``、``step_limit``，
        或在仍可继续时返回 ``None``。
    Responsibility / 职责:
        It judges only the end of an already planned push. It does not alter
        commands, collision guards, force limits, or path tracking.
        它只判断已规划推动的终点，不修改控制指令、碰撞守卫、推力门限或
        路径跟踪规则。
    """

    position_tolerance: float
    progress_epsilon: float
    no_progress_limit: int
    step_limit: int
    best_projection: float | None = None
    no_progress_steps: int = 0
    total_steps: int = 0

    def observe(
        self,
        projection: float,
        stop_projection: float,
        *,
        path_complete: bool,
    ) -> str | None:
        """Observe one simulation step and return a terminal event if any.

        先允许任务空间终点容差成功；路径尚未完成时只记录进度。只有参考
        路径完成后，连续没有足够投影增量才会报告 ``no_progress``。
        """

        self.total_steps += 1
        projection = float(projection)
        remaining = float(stop_projection) - projection
        if remaining <= max(float(self.position_tolerance), 0.0):
            return "reached"
        if self.total_steps > max(int(self.step_limit), 0):
            return "step_limit"
        if not path_complete:
            self.best_projection = projection
            self.no_progress_steps = 0
            return None
        if (
            self.best_projection is None
            or projection
            >= self.best_projection + max(float(self.progress_epsilon), 0.0)
        ):
            self.best_projection = projection
            self.no_progress_steps = 0
            return None
        self.no_progress_steps += 1
        if self.no_progress_steps > max(int(self.no_progress_limit), 0):
            return "no_progress"
        return None


def contact_deadline_reached(
    projection: float,
    required_projection: float | None,
    phase_start_projection: float | None,
    required_advance: float | None,
) -> bool:
    """Return whether an unconfirmed-contact motion reached its deadline.

    The absolute observation-derived plane alone is not sufficient because IK
    and contact-site frames can carry a small fixed offset. A deadline is valid
    only after the pusher has also advanced by the requested distance in the
    current phase. This prevents an immediate false abort before the first
    forward command.

    仅凭观测坐标中的绝对接触面不足以触发截止判断，因为 IK 与接触 site
    之间可能存在固定小偏差。只有推面在当前阶段也真实前进了指定距离，
    才算到达截止点，从而避免尚未发出前进指令就误报接触失败。
    """

    if required_projection is None:
        return False
    if float(projection) < float(required_projection):
        return False
    if required_advance is None:
        return True
    if phase_start_projection is None:
        return False
    return (
        float(projection) - float(phase_start_projection)
        >= max(float(required_advance), 0.0)
    )


def auxiliary_contact_confirms_planned_contact(
    auxiliary_contact_present: bool,
    selected_blocker_started_moving: bool,
) -> bool:
    """Confirm an auxiliary load path only after selected-blocker motion.

    Inputs / 输入:
        Whether an eligible jaw root currently touches the selected blocker,
        and whether that same blocker has crossed the motion-confirmation gate.
        合格爪根是否正接触当前障碍，以及该障碍是否已越过运动确认门限。
    Output / 输出:
        ``True`` only when both facts hold. / 仅两项同时成立时返回真。
    Side effects / 副作用:
        None. / 无。
    """

    return bool(auxiliary_contact_present and selected_blocker_started_moving)


def phase_tracking_error_limit(
    base_limit: float | None,
    confirmed_contact_limit: float | None,
    *,
    phase: str,
    planned_contact_confirmed: bool,
) -> float | None:
    """Select a tracking limit without weakening free-space motion.

    English contract:
        Inputs: the normal path limit, an optional post-contact limit, current
        phase, and the sticky planned-contact verdict.
        Output: the post-contact limit only for a confirmed ``push`` phase;
        otherwise the normal limit. Side effects: none.

    中文契约：
        输入：普通路径门限、可选的接触后门限、当前阶段和粘滞的
        计划接触确认结果。
        输出：仅在 ``push`` 阶段已确认接触时返回接触后
        门限，其余情况保持原门限。副作用：无。
    """

    if (
        str(phase) == "push"
        and bool(planned_contact_confirmed)
        and confirmed_contact_limit is not None
    ):
        return max(float(confirmed_contact_limit), 0.0)
    return None if base_limit is None else max(float(base_limit), 0.0)


def next_path_tracking_timeout_streak(
    previous_streak: int,
    tracking_error: float,
    hard_error_limit: float | None,
) -> int:
    """Count only consecutive samples above the hard tracking gate.

    The recovery hysteresis band still pauses path progress, but a sample that
    has already returned below the hard gate resets the hard-timeout streak.
    This prevents a few microradians above the lower resume gate from being
    misclassified as a persistent loss of joint tracking.

    只统计连续高于硬跟踪门限的采样。恢复滞回区仍会暂停路径，
    但误差一旦回到硬门限以内，就重置硬超时连续计数，避免因
    仅比较低的恢复门限高几个微弧度而被误判为持续失跟。

    Inputs / 输入:
        Previous consecutive hard-failure count, current maximum joint error,
        and the hard gate. / 上一次硬失败连续计数、当前最大关节
        误差与硬门限。
    Output / 输出:
        Updated consecutive hard-failure count. / 更新后的硬失败连续计数。
    Side effects / 副作用:
        None. / 无。
    """

    if hard_error_limit is None:
        return 0
    if float(tracking_error) > max(float(hard_error_limit), 0.0):
        return max(int(previous_streak), 0) + 1
    return 0


def step_with_arm_gravity_compensation(
    mujoco,
    model,
    data,
    *,
    enabled: bool,
    ratio: float,
    viewer=None,
    overlay=None,
    telemetry: PushExecutionTelemetry | None = None,
    phase: str = "path",
) -> tuple[bool, np.ndarray]:
    """Advance one step with temporary arm gravity feed-forward.

    Inputs / 输入:
        MuJoCo handles, the current model/data, enable switch, compensation
        ratio, and the normal viewer/telemetry arguments. / MuJoCo 句柄、
        当前 model/data、启用开关、补偿比例及常规可视化与遥测参数。
    Outputs / 输出:
        ``(viewer_open, applied_torque)``. The torque vector follows the first
        five arm actuators. / 返回视窗是否继续及前五个机械臂
        执行器本步施加的补偿力矩。
    Side effects / 副作用:
        Adds the current bias force to ``qfrc_applied`` only while
        ``_step_with_viewer`` runs, then restores every touched DOF even if
        stepping raises. It never changes ``ctrl`` or the planned path. /
        仅在当前仿真步内向 ``qfrc_applied`` 叠加当前偏置力，
        步进结束或异常时都恢复原值；不修改 ``ctrl`` 或规划路径。

    MuJoCo's ``qfrc_bias`` also contains velocity-dependent terms. Push paths
    are intentionally slow, so this is a gravity-dominated feed-forward rather
    than a replacement for a calibrated real-arm torque model.
    MuJoCo 的 ``qfrc_bias`` 还包含速度相关项；由于推动路径刻意低速，
    这里是以重力为主的前馈，不冒充真机标定力矩模型。
    """

    actuator_count = min(5, int(getattr(model, "nu", 0)))
    applied = np.zeros(actuator_count, dtype=float)
    if not enabled or actuator_count <= 0 or float(ratio) == 0.0:
        return (
            _step_with_viewer(
                mujoco,
                model,
                data,
                viewer=viewer,
                overlay=overlay,
                telemetry=telemetry,
                phase=phase,
            ),
            applied,
        )

    dof_ids: list[int] = []
    actuator_indices: list[int] = []
    for actuator_id in range(actuator_count):
        joint_id = int(model.actuator_trnid[actuator_id, 0])
        if joint_id < 0:
            continue
        dof_id = int(model.jnt_dofadr[joint_id])
        if dof_id < 0 or dof_id >= int(model.nv) or dof_id in dof_ids:
            continue
        dof_ids.append(dof_id)
        actuator_indices.append(actuator_id)
    if not dof_ids:
        return (
            _step_with_viewer(
                mujoco,
                model,
                data,
                viewer=viewer,
                overlay=overlay,
                telemetry=telemetry,
                phase=phase,
            ),
            applied,
        )

    saved = np.asarray(data.qfrc_applied[dof_ids], dtype=float).copy()
    compensation = float(ratio) * np.asarray(
        data.qfrc_bias[dof_ids],
        dtype=float,
    )
    applied[np.asarray(actuator_indices, dtype=int)] = compensation
    data.qfrc_applied[dof_ids] = saved + compensation
    try:
        viewer_open = _step_with_viewer(
            mujoco,
            model,
            data,
            viewer=viewer,
            overlay=overlay,
            telemetry=telemetry,
            phase=phase,
        )
    finally:
        data.qfrc_applied[dof_ids] = saved
    return viewer_open, applied


def run_joint_path(
    mujoco,
    model,
    data,
    waypoints: list[np.ndarray],
    blocker_geom_id: int,
    hold: int = 60,
    track_effort: bool = False,
    step_size: float = 0.005,
    guard_geom_ids: set[int] | list[int] | None = None,
    allowed_contact_geom_ids: set[int] | list[int] | None = None,
    tolerated_contact_geom_ids: set[int] | list[int] | None = None,
    max_tolerated_penetration: float = 0.0,
    allowed_robot_contact_geom_ids: set[int] | list[int] | None = None,
    tolerated_robot_contact_geom_ids: set[int] | list[int] | None = None,
    tolerated_robot_contact_penetrations: dict[int, float] | None = None,
    tolerated_contact_pair_penetrations: dict[tuple[int, int], float] | None = None,
    stop_direction: np.ndarray | None = None,
    stop_projection: float | None = None,
    stop_site_name: str = "gripperframe",
    initial_advance: float = 1.0,
    min_advance: float | None = None,
    max_advance: float = 1.0,
    contact_advance: float | None = None,
    contact_ramp_distance: float = 0.0,
    effort_loading_ratio: float | None = None,
    effort_loading_delta: float | None = None,
    effort_release_ratio: float | None = None,
    loading_relax_blend: float = 1.0,
    feedback_mode: str | None = None,
    force_abort_threshold: float | None = None,
    force_slow_threshold: float | None = None,
    startup_force_guard: bool | None = None,
    startup_force_limit: float | None = None,
    startup_motion_window: float | None = None,
    effort_abort_residual: float | None = None,
    effort_slow_residual: float | None = None,
    effort_monitor: StateConditionedEffortMonitor | None = None,
    learn_effort_baseline: bool = False,
    effort_feedback: bool = False,
    contact_projection: float | None = None,
    motion_confirmation_distance: float | None = None,
    require_planned_contact: bool = False,
    required_contact_projection: float | None = None,
    required_contact_advance: float | None = None,
    planned_contact_robot_geom_ids: set[int] | list[int] | None = None,
    auxiliary_contact_robot_geom_ids: set[int] | list[int] | None = None,
    stop_on_planned_contact: bool = False,
    planned_contact_position: np.ndarray | None = None,
    planned_contact_position_tolerance: float | None = None,
    terminal_force_taper: bool = False,
    terminal_taper_distance: float | None = None,
    settle_tracking_max: float | None = None,
    settle_samples: int = 1,
    max_path_tracking_error: float | None = None,
    confirmed_contact_path_tracking_error: float | None = None,
    path_tracking_wait_limit: int = 250,
    max_tcp_speed: float | None = None,
    max_tcp_acceleration: float | None = None,
    tcp_speed_limit_distance: float = 0.0,
    synchronize_start: bool = False,
    relax_tracking_error: bool = False,
    tracking_recovery_lead_ratio: float = cfg.PATH_TRACKING_RECOVERY_LEAD_RATIO,
    tracking_resume_ratio: float = cfg.PATH_TRACKING_RESUME_RATIO,
    gravity_compensation: bool = cfg.ARM_PATH_GRAVITY_COMPENSATION_ENABLED,
    gravity_compensation_ratio: float = cfg.ARM_PATH_GRAVITY_COMPENSATION_RATIO,
    phase: str = "path",
    viewer=None,
    overlay=None,
    telemetry: PushExecutionTelemetry | None = None,
    enforce_motion_envelope: bool = True,
    record_tolerated_contacts: bool = False,
    stop_on_selected_contact_release: bool = False,
    contact_release_robot_geom_ids: set[int] | list[int] | None = None,
    contact_release_settle_steps: int = 5,
    contact_release_tail_joint_distance: float = 0.0,
) -> dict[str, object]:
    """Implement the module's run joint path operation.

    实现本模块的`run``joint`路径功能。

    English contract / 英文契约:
        Purpose: ``run_joint_path`` implements the run joint path step.
        Inputs: robot path and safety guards, a selected privileged/observable
        feedback adapter, planned and auxiliary contact geometry, optional
        planned-contact phase transition, and optional telemetry. Auxiliary
        geometry can confirm contact only together with selected-blocker motion.
        Output: Returns ``dict[str, object]``. ``enforce_motion_envelope`` may
        be disabled only for a guarded retreat; telemetry still records every
        violation while the arm exits contact. ``record_tolerated_contacts``
        audits bounded shallow contacts without using simulator-truth object
        displacement to stop the online path.
        Flow: directly calls ``telemetry.begin_phase``, ``model.site``, ``np.asarray``, ``np.linalg.norm``, ``EffortMotionObserver``, ``float``; contains 39 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``run_joint_path`` 实现`run``joint`路径步骤。
        输入：机器人路径与安全守卫、选定的特权/可观测反馈适配器、
        计划/辅助接触几何、可选的计划接触阶段转换和可选录像遥测；辅助
        几何只有在当前障碍已确认移动时才能确认接触。
        输出：返回 ``dict[str, object]``。``enforce_motion_envelope`` 仅可在
        受守卫回撤中关闭；机械臂脱离接触时的所有越界仍会记入遥测。
        ``record_tolerated_contacts`` 会审计有界浅接触，但不使用
        仿真真值物体位移中止在线路径。
        流程：直接调用 ``telemetry.begin_phase``、``model.site``、``np.asarray``、``np.linalg.norm``、``EffortMotionObserver``、``float``；包含 39 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    fmax = 0.0
    effort_residual_peak = 0.0
    path_tracking_peak = 0.0
    path_tracking_wait_total = 0
    path_tracking_wait_consecutive = 0
    path_tracking_recovery_active = False
    gravity_compensation_peak = 0.0
    recovery_ratio = float(np.clip(tracking_recovery_lead_ratio, 0.0, 1.0))
    resume_ratio = float(
        np.clip(tracking_resume_ratio, recovery_ratio, 1.0)
    )
    selected_feedback_mode = push_feedback_mode(feedback_mode)
    start_tracking_gap = (
        synchronize_recovery_control_to_measured_state(data)
        if synchronize_start
        else 0.0
    )

    def step_simulation() -> bool:
        """Step once and retain only aggregate gravity-feed-forward evidence.

        执行一个仿真步，并且只保留重力前馈峰值这项汇总证据。
        """

        nonlocal gravity_compensation_peak
        viewer_open, applied = step_with_arm_gravity_compensation(
            mujoco,
            model,
            data,
            enabled=gravity_compensation,
            ratio=gravity_compensation_ratio,
            viewer=viewer,
            overlay=overlay,
            telemetry=telemetry,
            phase=phase,
        )
        gravity_compensation_peak = max(
            gravity_compensation_peak,
            float(np.max(np.abs(applied), initial=0.0)),
        )
        return viewer_open
    privileged_feedback = bool(
        track_effort and selected_feedback_mode == "privileged_simulator"
    )
    observable_feedback = bool(
        track_effort and selected_feedback_mode == "observable_effort"
    )
    if telemetry is not None:
        telemetry.begin_phase(phase)
    motion_violation_start_count = (
        telemetry.motion_envelope.violation_count
        if telemetry is not None
        else 0
    )
    contact_tracking = bool(
        stop_direction is not None and stop_projection is not None
    )
    stop_dir = None if stop_direction is None else np.asarray(stop_direction, dtype=float)[:2]
    if stop_dir is not None:
        stop_dir = stop_dir / (np.linalg.norm(stop_dir) + 1e-9)
    phase_start_projection = (
        float(push_contact_position(model, data, stop_site_name)[:2] @ stop_dir)
        if contact_tracking and stop_dir is not None
        else None
    )
    effort_observer = None
    planned_contact_confirmed = not bool(require_planned_contact)
    planned_contact_confirmation_source = (
        "not_required" if planned_contact_confirmed else None
    )
    blocker_started_moving = bool(
        telemetry.blocker_started_moving if telemetry is not None else False
    )
    release_contact_ids = set(contact_release_robot_geom_ids or ())
    release_contact_seen = bool(stop_on_selected_contact_release)
    release_clear_steps = 0
    release_settled_q: np.ndarray | None = None
    release_tail_required = max(
        float(contact_release_tail_joint_distance),
        0.0,
    )
    if (
        observable_feedback
        and effort_feedback
        and contact_tracking
        and contact_projection is not None
    ):
        effort_observer = EffortMotionObserver(
            float(contact_projection),
            loading_ratio=float(
                cfg.CLUTTER_PUSH_EFFORT_LOADING_RATIO
                if effort_loading_ratio is None
                else effort_loading_ratio
            ),
            loading_delta=float(
                cfg.CLUTTER_PUSH_EFFORT_LOADING_DELTA
                if effort_loading_delta is None
                else effort_loading_delta
            ),
            release_ratio=float(
                cfg.CLUTTER_PUSH_EFFORT_RELEASE_RATIO
                if effort_release_ratio is None
                else effort_release_ratio
            ),
            low_resistance_progress=bounded_lag_low_resistance_progress(
                motion_confirmation_distance
            ),
        )
    taper_enabled = bool(
        terminal_force_taper
        and (effort_observer is not None or privileged_feedback)
        and contact_tracking
        and stop_dir is not None
        and stop_projection is not None
        and getattr(cfg, "CLUTTER_PUSH_FORCE_TAPER_ENABLED", True)
    )
    taper_distance = float(
        getattr(cfg, "CLUTTER_PUSH_TERMINAL_TAPER_DISTANCE", 0.012)
        if terminal_taper_distance is None
        else terminal_taper_distance
    )
    terminal_min_advance = float(getattr(cfg, "CLUTTER_PUSH_TERMINAL_MIN_ADVANCE", 0.02))
    contact_advance = float(
        getattr(cfg, "CLUTTER_PUSH_CONTACT_ADVANCE", 0.08)
        if contact_advance is None
        else contact_advance
    )
    force_abort_threshold = float(
        cfg.CLUTTER_FORCE_ABORT_THRESH
        if force_abort_threshold is None
        else force_abort_threshold
    )
    force_slow_threshold = float(
        cfg.CLUTTER_FORCE_SLOW_THRESH
        if force_slow_threshold is None
        else force_slow_threshold
    )
    startup_force_guard = bool(
        getattr(cfg, "CLUTTER_PUSH_STARTUP_FORCE_GUARD_ENABLED", True)
        if startup_force_guard is None
        else startup_force_guard
    )
    startup_force_limit = float(
        getattr(cfg, "CLUTTER_PUSH_STARTUP_FORCE_LIMIT", 30.0)
        if startup_force_limit is None
        else startup_force_limit
    )
    startup_motion_window = float(
        getattr(cfg, "CLUTTER_PUSH_STARTUP_MOTION_WINDOW", 0.003)
        if startup_motion_window is None
        else startup_motion_window
    )
    effort_abort_residual = float(
        cfg.CLUTTER_PUSH_EFFORT_ABORT_RESIDUAL
        if effort_abort_residual is None
        else effort_abort_residual
    )
    effort_slow_residual = float(
        cfg.CLUTTER_PUSH_EFFORT_SLOW_RESIDUAL
        if effort_slow_residual is None
        else effort_slow_residual
    )
    blocker_body_id = int(model.geom_bodyid[int(blocker_geom_id)])
    blocker_start = np.asarray(data.xpos[blocker_body_id], dtype=float).copy()
    privileged_motion_threshold = float(
        getattr(cfg, "CLUTTER_PUSH_PRIVILEGED_MIN_MOTION", 0.001)
    )
    privileged_sliding_forces: list[float] = []
    tcp_command_speed_cap = 0.0

    def sample_effort(projection: float | None = None) -> tuple[float, float]:
        """Read observable effort and optionally grow the no-contact baseline.

        读取可观测努力量，并在规划几何仍位于接触区之前时扩充无接触基线。

        English contract / 英文契约:
            Purpose: sample effort residual and optionally learn a safe baseline.
            Inputs: optional current TCP projection.
            Output: residual L2 and maximum values.
            Side effects: may append calibration data and update the peak.

        中文契约：
            用途：采样努力量残差，并可选择学习安全基线。
            输入：可选的当前 TCP 投影。
            输出：残差 L2 与最大值。
            副作用：可能追加标定数据并更新峰值。
        """

        nonlocal effort_residual_peak
        if privileged_feedback:
            # Keep raw effort in telemetry only. It must not train or query the
            # residual model while simulator truth owns execution decisions.
            # 特权模式下只记录原始努力量，不训练或查询残差模型。
            return motor_effort_proxy(data)
        if effort_monitor is None:
            return motor_effort_proxy(data)
        before_contact = (
            effort_observer is None
            or projection is None
            or not effort_observer.in_contact_zone(float(projection))
        )
        if observable_feedback and learn_effort_baseline and before_contact:
            effort_monitor.add_baseline(data)
        residual_l2, residual_max = effort_monitor.residual(data)
        effort_residual_peak = max(effort_residual_peak, residual_max)
        return residual_l2, residual_max

    def audit_force() -> float:
        """Read simulator force for audit and the privileged feedback adapter.

        读取 MuJoCo 接触力。特权模式可用于执行判断，可观测回退
        模式只将它写入审计与录像。

        English contract / 英文契约:
            Purpose: obtain simulator force; only the privileged adapter may
            branch on it.
            Inputs: enclosing execution state.
            Output: audit force scalar.
            Side effects: none.

        中文契约：
            用途：取得仿真接触力；只有特权适配器可据此分支。
            输入：外层执行状态。
            输出：审计力标量。
            副作用：无。
        """

        if telemetry is not None:
            return float(telemetry.force)
        return float(
            simulator_contact_force_for_audit(
                mujoco,
                model,
                data,
                blocker_geom_id,
            )
        )

    def privileged_motion() -> float:
        """Return true blocker displacement along the planned push axis.

        返回障碍沿计划推动轴的 MuJoCo 真实位移。该值只在
        ``privileged_simulator`` 模式下允许改变执行结果。

        English contract / 英文契约:
            Inputs: selected blocker pose, path-start pose, and push direction.
            Output: signed true along-axis displacement in metres.
            Side effects: none.

        中文契约：
            输入：所选障碍位姿、路径起点位姿和推动方向。
            输出：以米为单位的真实沿轴有符号位移。
            副作用：无。
        """

        if stop_dir is None:
            return 0.0
        current = np.asarray(data.xpos[blocker_body_id], dtype=float)
        return float((current[:2] - blocker_start[:2]) @ stop_dir)

    def privileged_motion_state(force: float) -> str:
        """Classify free/contact/sliding directly from simulator truth.

        使用计划推面接触身份、真实位移和接触力直接分类自由、
        加载和滑动状态。

        English contract / 英文契约:
            Inputs: current simulator contacts, blocker motion, and force sample.
            Output: ``free_truth``, ``contact_truth``, or ``sliding_truth``.
            Side effects: none.

        中文契约：
            输入：当前仿真接触、障碍位移和力样本。
            输出：``free_truth``、``contact_truth`` 或 ``sliding_truth``。
            副作用：无。
        """

        if privileged_motion() >= privileged_motion_threshold:
            return "sliding_truth"
        if simulator_planned_contact(
            model,
            data,
            blocker_geom_id,
            planned_contact_robot_geom_ids,
        ):
            return "contact_truth"
        return "free_truth"

    def privileged_force_abort(force: float) -> dict[str, object] | None:
        """Return a force-limit result when privileged normal force is unsafe.

        当 MuJoCo 法向接触力超过当前单障碍/组合障碍上限时，
        返回统一限力中止结果。

        English contract / 英文契约:
            Input: current privileged normal force.
            Output: force-limit result or ``None``.
            Side effects: none.

        中文契约：
            输入：当前特权法向接触力。
            输出：限力中止结果或 ``None``。
            副作用：无。
        """

        if not privileged_feedback or force <= force_abort_threshold:
            return None
        return {
            "status": "push_force_limit",
            "force": fmax,
            "contacts": [],
            "phase": phase,
            "stopped_early": True,
            "stop_reason": "privileged_simulator_contact_force_limit",
            "feedback_mode": selected_feedback_mode,
            "force_abort_threshold": force_abort_threshold,
        }

    def safety_abort(contacts: list[str]) -> dict[str, object]:
        """Return a generic stop signal; geom labels remain offline evidence.

        返回不包含物体身份决策含义的统一安全停机信号；geom 标签只保存在
        离线审计字段中。

        English contract / 英文契约:
            Purpose: convert privileged contact details into a generic stop.
            Inputs: offline contact labels from the safety guard.
            Output: generic safety-abort result.
            Side effects: none.

        中文契约：
            用途：把特权接触细节转换为统一停机信号。
            输入：安全守卫生成的离线接触标签。
            输出：统一安全停机结果。
            副作用：无。
        """

        # Cancel forward servo error before the caller starts its guarded
        # retreat. Contact labels remain audit-only.
        # 在受守卫回撤前先消除继续向前的伺服误差；接触标签仅用于审计。
        data.ctrl[:5] = data.qpos[:5]
        if telemetry is not None:
            telemetry.record_unplanned_contacts(contacts, phase)
        return {
            "status": "safety_abort",
            "force": fmax,
            "contacts": [],
            "offline_safety_contacts": list(contacts),
            "phase": phase,
            "safety_phase": phase,
            "stop_reason": "unauthorized_contact_guard",
            "effort_residual_peak": effort_residual_peak,
            "path_tracking_peak": path_tracking_peak,
            "path_tracking_wait_steps": path_tracking_wait_total,
            "geometry_snapshot": push_geometry_snapshot(
                model,
                data,
                stop_site_name,
            ),
        }

    def contact_guard_abort() -> dict[str, object] | None:
        """Apply one shared hard guard and audit tolerated shallow contacts.

        The first query preserves the caller's normal policy. If it passes, an
        audit-only query exposes contacts hidden only by the tolerance. This
        records simulator-truth displacement for offline evaluation only; it
        never branches online execution on measured object motion.

        先按调用方的正常接触策略执行硬守卫。通过后再用只审计查询
        记录仅因容差被忽略的浅接触。物体真值位移只供离线验收，
        不得改变在线执行。
        """

        if guard_geom_ids is None:
            return None
        hard_contacts = guarded_robot_contacts(
            model,
            data,
            guard_geom_ids,
            allowed_contact_geom_ids,
            tolerated_contact_geom_ids,
            max_tolerated_penetration,
            allowed_robot_geom_ids=allowed_robot_contact_geom_ids,
            tolerated_robot_geom_ids=tolerated_robot_contact_geom_ids,
            tolerated_robot_geom_penetrations=tolerated_robot_contact_penetrations,
            tolerated_pair_penetrations=tolerated_contact_pair_penetrations,
        )
        if hard_contacts:
            return safety_abort(hard_contacts)
        if (
            not record_tolerated_contacts
            or telemetry is None
            or not (
                tolerated_contact_geom_ids
                or tolerated_contact_pair_penetrations
            )
        ):
            return None

        # The hard query already ruled out every non-tolerated pair. Removing
        # only the tolerance exposes the current shallow pairs for audit.
        # 硬查询已排除所有非容差接触；此处只移除容差以审计浅接触。
        shallow_contacts = guarded_robot_contacts(
            model,
            data,
            guard_geom_ids,
            allowed_contact_geom_ids,
            tolerated_geom_ids=None,
            max_tolerated_penetration=0.0,
            allowed_robot_geom_ids=allowed_robot_contact_geom_ids,
        )
        if shallow_contacts:
            telemetry.record_unplanned_contacts(shallow_contacts, phase)
        return None

    def planned_contact_transition() -> dict[str, object] | None:
        """Finish this path when its declared pusher first reaches the blocker.

        This is deliberately narrower than a penetration tolerance: only a
        MuJoCo contact pair made of the selected blocker and one of the
        declared pusher geoms can end the phase successfully.  The caller then
        starts the slower precontact controller from the measured joint state.

        当声明的推力部件第一次碰到所选障碍时，正常结束当前路径。它不是
        普通穿透容差：只有“所选障碍 + 声明推力 geom”这一接触对可以触发；
        随后由调用方从实测关节状态进入更慢的预接触控制。

        Input / 输入:
            Current simulator contacts and the declared planned-contact IDs.
            当前仿真接触与声明的计划接触几何 ID。
        Output / 输出:
            A successful transition result, or ``None`` when no planned
            contact exists. / 成功转换结果；尚未接触时返回 ``None``。
        Side effects / 副作用:
            Cancels stored forward servo lead before changing phase.
            在切换阶段前消除位置控制器积累的前进超前量。
        """

        if not stop_on_planned_contact or not simulator_planned_contact(
            model,
            data,
            blocker_geom_id,
            planned_contact_robot_geom_ids,
        ):
            return None
        position_error = None
        if planned_contact_position is not None:
            current = push_contact_position(model, data, stop_site_name)
            position_error = float(
                np.linalg.norm(
                    current[:3]
                    - np.asarray(planned_contact_position, dtype=float)[:3]
                )
            )
            tolerance = float(
                getattr(
                    cfg,
                    "CLUTTER_PUSH_PLANNED_CONTACT_POSITION_TOLERANCE",
                    0.012,
                )
                if planned_contact_position_tolerance is None
                else planned_contact_position_tolerance
            )
            if position_error > max(tolerance, 0.0):
                # Reclassify the matching geom pair as an unauthorized contact
                # because it reached the blocker outside the planned contact
                # neighbourhood. / 同名推面在计划接触邻域之外碰到障碍时，
                # 仍按未授权接触处理。
                labels = guarded_robot_contacts(
                    model,
                    data,
                    {int(blocker_geom_id)},
                )
                return safety_abort(labels)
        data.ctrl[:5] = data.qpos[:5]
        return {
            "status": "ok",
            "force": fmax,
            "contacts": [],
            "phase": phase,
            "stopped_early": True,
            "stop_reason": "planned_contact_transition",
            "planned_contact_confirmed": True,
            "planned_contact_position_error": position_error,
            "effort_residual_peak": effort_residual_peak,
            "path_tracking_peak": path_tracking_peak,
            "path_tracking_wait_steps": path_tracking_wait_total,
        }

    def motion_envelope_abort() -> dict[str, object] | None:
        """Convert a 10 ms object-motion violation into a guarded stop.

        将 10 ms 物体运动包络越界转换为统一安全停止。
        """

        # A guarded retreat must be allowed to unload and leave an accidental
        # contact. The telemetry observer still records the violation, so the
        # episode acceptance gate can reject the run afterwards. Stopping the
        # retreat on the same event would strand the robot in contact and make
        # the mandatory RGB-D recovery scan impossible.
        # 计划外接触后的受守卫回撤必须能够卸力并离开。遥测仍会
        # 记录越界，因此回合验收仍可以否决该次运行；但不应用同一
        # 事件再次中止回撤，否则机械臂会停在接触中，也无法强制重扫。
        if not bool(enforce_motion_envelope):
            return None

        violation = (
            telemetry.latest_motion_violation(motion_violation_start_count)
            if telemetry is not None
            else None
        )
        if violation is None:
            return None
        data.ctrl[:5] = data.qpos[:5]
        return {
            "status": "object_motion_envelope_violation",
            "force": fmax,
            "contacts": [],
            "phase": phase,
            "stopped_early": True,
            "stop_reason": "object_motion_envelope_violation",
            "motion_envelope_violation": violation,
            "geometry_snapshot": push_geometry_snapshot(
                model,
                data,
                stop_site_name,
            ),
        }

    def terminal_release(
        stop_reason: str,
        *,
        result_meta: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Release endpoint load through the selected feedback adapter.

        English contract / 英文契约:
            Purpose: ``run_joint_path.terminal_release`` implements the terminal release step.
            Inputs: ``stop_reason`` and optional terminal diagnostics.
            Output: Returns ``dict[str, object]``.
            Flow: directly calls ``motor_effort_proxy``, ``effort_observer.sliding_effort_estimate``, ``float``, ``getattr``, ``np.clip``, ``max``; contains 11 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``run_joint_path.terminal_release`` 实现`terminal``release`步骤。
            输入：``stop_reason`` 和可选终点诊断。
            输出：返回 ``dict[str, object]``。
            流程：直接调用 ``motor_effort_proxy``、``effort_observer.sliding_effort_estimate``、``float``、``getattr``、``np.clip``、``max``；包含 11 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """

        nonlocal fmax
        if privileged_feedback:
            return privileged_terminal_release(
                stop_reason,
                result_meta=result_meta,
            )
        assert effort_observer is not None and contact_tracking and stop_dir is not None
        projection = float(
            push_contact_position(model, data, stop_site_name)[:2] @ stop_dir
        )
        _, effort_now = sample_effort(projection)
        sliding_effort = effort_observer.sliding_effort_estimate(effort_now)
        effort_target = terminal_effort_envelope(
            sliding_effort,
            0.0,
            taper_distance,
            float(getattr(cfg, "CLUTTER_PUSH_TERMINAL_EFFORT_RATIO", 0.95)),
            float(effort_observer.baseline or 0.0),
        )
        if telemetry is not None:
            telemetry.effort_target = effort_target
            telemetry.stop_reason = "terminal_effort_release"
        blend = float(np.clip(getattr(cfg, "CLUTTER_PUSH_TERMINAL_RELEASE_BLEND", 0.55), 0.0, 1.0))
        stable_needed = max(int(getattr(cfg, "CLUTTER_PUSH_TERMINAL_STABLE_SAMPLES", 4)), 1)
        max_steps = max(int(getattr(cfg, "CLUTTER_PUSH_TERMINAL_RELEASE_STEPS", 40)), stable_needed)
        stable = 0
        release_steps = 0
        for release_steps in range(1, max_steps + 1):
            if effort_now > effort_target:
                data.ctrl[:5] = data.qpos[:5] + blend * (data.ctrl[:5] - data.qpos[:5])
                stable = 0
            if not step_simulation():
                return {"status": "viewer_closed", "force": fmax, "contacts": [], "phase": phase}
            motion_abort = motion_envelope_abort()
            if motion_abort is not None:
                return motion_abort
            force = audit_force()
            fmax = max(fmax, force)
            guard_abort = contact_guard_abort()
            if guard_abort is not None:
                return guard_abort
            projection = float(
                push_contact_position(model, data, stop_site_name)[:2] @ stop_dir
            )
            _, effort_now = sample_effort(projection)
            if (
                track_effort
                and effort_monitor is not None
                and effort_monitor.ready
                and effort_now > effort_abort_residual
            ):
                return {
                    "status": "push_effort_limit",
                    "force": fmax,
                    "contacts": [],
                    "phase": phase,
                    "stop_reason": "state_conditioned_effort_residual",
                    "effort_residual_peak": effort_residual_peak,
                }
            if effort_now <= effort_target:
                stable += 1
                if stable >= stable_needed:
                    break
            else:
                stable = 0

        projection = float(
            push_contact_position(model, data, stop_site_name)[:2] @ stop_dir
        )
        position_error = float(stop_projection) - projection
        position_tolerance = float(
            getattr(cfg, "CLUTTER_PUSH_TERMINAL_POSITION_TOLERANCE", 0.0015)
        )
        if stable < stable_needed:
            status = "terminal_effort_not_released"
        elif abs(position_error) > position_tolerance:
            status = "terminal_position_drift"
        else:
            status = "ok"
        result = {
            "status": status,
            "force": fmax,
            "contacts": [],
            "phase": phase,
            "stopped_early": False,
            "stop_reason": stop_reason if status == "ok" else status,
            "motion_state": effort_observer.state,
            "effort_baseline": effort_observer.baseline,
            "effort_peak": effort_observer.effort_peak,
            "contact_effort_rise": effort_observer.contact_effort_rise(),
            "sliding_effort_estimate": sliding_effort,
            "terminal_effort_target": effort_target,
            "terminal_effort_final": effort_now,
            "terminal_release_steps": release_steps,
            "terminal_position_error": position_error,
            "effort_residual_peak": effort_residual_peak,
            "effort_baseline_samples": (
                len(effort_monitor.states) if effort_monitor is not None else 0
            ),
            "planned_contact_confirmed": planned_contact_confirmed,
            "planned_contact_confirmation_source": (
                planned_contact_confirmation_source
            ),
        }
        if result_meta:
            result.update(result_meta)
        return result

    def privileged_terminal_release(
        stop_reason: str,
        *,
        result_meta: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Unload to a simulator-force target at the planned endpoint.

        Sliding-force samples are collected only after true blocker motion. The
        controller then relaxes its joint command until normal contact force is
        below 95% of their median for the configured number of stable samples.

        只在障碍真实滑动后采集接触力样本。到达规划终点后，逐步
        放松关节指令，直到法向接触力连续低于样本中位数的 95%。

        English contract / 英文契约:
            Input: endpoint stop-reason label and enclosing execution state.
            Output: normal path-result dictionary with force-release evidence.
            Side effects: advances MuJoCo and relaxes arm position commands.

        中文契约：
            输入：终点停止原因和外层执行状态。
            输出：带真值卸力证据的标准路径结果字典。
            副作用：推进 MuJoCo 并放松机械臂位置指令。
        """

        nonlocal fmax
        assert contact_tracking and stop_dir is not None and stop_projection is not None
        force_now = audit_force()
        sliding_force = float(
            np.median(privileged_sliding_forces)
            if privileged_sliding_forces
            else force_now
        )
        force_target = max(
            sliding_force
            * float(getattr(cfg, "CLUTTER_PUSH_TERMINAL_FORCE_RATIO", 0.95)),
            0.0,
        )
        if telemetry is not None:
            telemetry.force_target = force_target
            telemetry.stop_reason = "terminal_privileged_force_release"
        blend = float(
            np.clip(
                getattr(cfg, "CLUTTER_PUSH_TERMINAL_RELEASE_BLEND", 0.55),
                0.0,
                1.0,
            )
        )
        stable_needed = max(
            int(getattr(cfg, "CLUTTER_PUSH_TERMINAL_STABLE_SAMPLES", 4)),
            1,
        )
        max_steps = max(
            int(getattr(cfg, "CLUTTER_PUSH_TERMINAL_RELEASE_STEPS", 40)),
            stable_needed,
        )
        stable = 0
        release_steps = 0
        for release_steps in range(1, max_steps + 1):
            if force_now > force_target:
                data.ctrl[:5] = data.qpos[:5] + blend * (
                    data.ctrl[:5] - data.qpos[:5]
                )
                stable = 0
            if not step_simulation():
                return {
                    "status": "viewer_closed",
                    "force": fmax,
                    "contacts": [],
                    "phase": phase,
                }
            motion_abort = motion_envelope_abort()
            if motion_abort is not None:
                return motion_abort
            force_now = audit_force()
            fmax = max(fmax, force_now)
            guard_abort = contact_guard_abort()
            if guard_abort is not None:
                return guard_abort
            force_abort = privileged_force_abort(force_now)
            if force_abort is not None:
                return force_abort
            if force_now <= force_target:
                stable += 1
                if stable >= stable_needed:
                    break
            else:
                stable = 0

        projection = float(
            push_contact_position(model, data, stop_site_name)[:2] @ stop_dir
        )
        position_error = float(stop_projection) - projection
        position_tolerance = float(
            getattr(cfg, "CLUTTER_PUSH_TERMINAL_POSITION_TOLERANCE", 0.0015)
        )
        if stable < stable_needed:
            status = "terminal_force_not_released"
        elif abs(position_error) > position_tolerance:
            status = "terminal_position_drift"
        else:
            status = "ok"
        result = {
            "status": status,
            "force": fmax,
            "contacts": [],
            "phase": phase,
            "stopped_early": False,
            "stop_reason": stop_reason if status == "ok" else status,
            "motion_state": privileged_motion_state(force_now),
            "sliding_force_estimate": sliding_force,
            "terminal_force_target": force_target,
            "terminal_force_final": force_now,
            "terminal_release_steps": release_steps,
            "terminal_position_error": position_error,
            "planned_contact_confirmed": planned_contact_confirmed,
            "planned_contact_confirmation_source": (
                planned_contact_confirmation_source
            ),
            "feedback_mode": selected_feedback_mode,
        }
        if result_meta:
            result.update(result_meta)
        return result
    total_loop_steps = 0
    for waypoint_index, waypoint in enumerate(waypoints):
        cur = data.ctrl[:6].copy()
        tgt = np.asarray(waypoint, dtype=float)
        n = max(int(np.abs(tgt - cur).max() / step_size), 1)
        i = 0.0
        advance_floor = float(cfg.CLUTTER_MIN_ADVANCE if min_advance is None else min_advance)
        advance_ceiling = float(np.clip(max_advance, advance_floor, 1.0))
        advance = float(np.clip(initial_advance, advance_floor, advance_ceiling))
        waypoint_step_limit = max(
            int(
                np.ceil(
                    max(
                        float(
                            getattr(
                                cfg,
                                "CLUTTER_PATH_MAX_WAYPOINT_SIM_TIME",
                                30.0,
                            )
                        ),
                        0.0,
                    )
                    / max(float(model.opt.timestep), 1e-9)
                )
            ),
            int(path_tracking_wait_limit) + 1,
        )
        endpoint_watchdog = (
            PushEndpointWatchdog(
                position_tolerance=float(
                    getattr(
                        cfg,
                        "CLUTTER_PUSH_TERMINAL_POSITION_TOLERANCE",
                        0.0015,
                    )
                ),
                progress_epsilon=float(
                    getattr(
                        cfg,
                        "CLUTTER_PUSH_ENDPOINT_PROGRESS_EPSILON",
                        0.0001,
                    )
                ),
                no_progress_limit=max(
                    int(
                        np.ceil(
                            float(
                                getattr(
                                    cfg,
                                    "CLUTTER_PUSH_ENDPOINT_NO_PROGRESS_TIME",
                                    1.0,
                                )
                            )
                            / max(float(model.opt.timestep), 1e-9)
                        )
                    ),
                    1,
                ),
                step_limit=waypoint_step_limit,
            )
            if phase == "push"
            and contact_tracking
            and stop_dir is not None
            and stop_projection is not None
            else None
        )
        waypoint_loop_steps = 0
        def command_still_tracking() -> bool:
            """Return whether measured joints still trail the issued command.

            判断实际关节是否仍滞后于已经下发的控制命令。
            """

            if max_path_tracking_error is None:
                return False
            return bool(
                np.max(
                    np.abs(
                        np.asarray(data.ctrl[:5], dtype=float)
                        - np.asarray(data.qpos[:5], dtype=float)
                    ),
                    initial=0.0,
                )
                > max(float(max_path_tracking_error), 0.0)
            )

        def command_target_pending() -> bool:
            """Return whether the limited command has not reached this waypoint.

            判断受速度限制的控制指令是否还没有到达当前路点。参考轨迹可以
            正常前进，但在控制指令真正追上终点前，执行循环不得提前结束。
            """

            return bool(
                np.max(
                    np.abs(
                        np.asarray(data.ctrl[:5], dtype=float)
                        - np.asarray(tgt[:5], dtype=float)
                    ),
                    initial=0.0,
                )
                > 1e-6
            )

        # Finishing command interpolation is not the same as reaching the
        # waypoint. Keep stepping under the same guards until measured joints
        # catch up, so the controller cannot silently shortcut a Cartesian
        # segment before endpoint/contact checks run.
        # 控制插值结束不等于机械臂已经到达路点。继续在同一套守卫下等待实际
        # 关节跟上，避免控制器在终点或接触检查之前偷偷跳过笛卡尔路径。
        while i < n or command_target_pending() or command_still_tracking():
            total_loop_steps += 1
            waypoint_loop_steps += 1
            if waypoint_loop_steps > waypoint_step_limit:
                projection_now = (
                    float(
                        push_contact_position(model, data, stop_site_name)[:2]
                        @ stop_dir
                    )
                    if contact_tracking and stop_dir is not None
                    else None
                )
                command_target_error = float(
                    np.max(
                        np.abs(
                            np.asarray(data.ctrl[:5], dtype=float)
                            - np.asarray(tgt[:5], dtype=float)
                        ),
                        initial=0.0,
                    )
                )
                data.ctrl[:5] = data.qpos[:5]
                return {
                    "status": (
                        "push_endpoint_shortfall"
                        if endpoint_watchdog is not None and i >= n
                        else "path_execution_timeout"
                    ),
                    "force": fmax,
                    "contacts": [],
                    "phase": phase,
                    "stopped_early": True,
                    "stop_reason": "waypoint_step_limit",
                    "terminal_position_error": (
                        float(stop_projection) - projection_now
                        if projection_now is not None
                        and stop_projection is not None
                        else None
                    ),
                    "command_target_error": command_target_error,
                    "endpoint_loop_steps": waypoint_loop_steps,
                    "endpoint_no_progress_steps": (
                        endpoint_watchdog.no_progress_steps
                        if endpoint_watchdog is not None
                        else 0
                    ),
                    "termination_source": "absolute_step_limit",
                    "planned_contact_confirmed": planned_contact_confirmed,
                    "planned_contact_confirmation_source": (
                        planned_contact_confirmation_source
                    ),
                }
            active_floor = advance_floor
            active_ceiling = advance_ceiling
            remaining = None
            if taper_enabled:
                # Both adapters use the planned TCP projection for endpoint
                # geometry; only their load feedback differs.
                # 两种适配器都用计划 TCP 投影控制终点几何，仅负载反馈来源不同。
                projection = float(
                    push_contact_position(model, data, stop_site_name)[:2]
                    @ stop_dir
                )
                remaining = float(stop_projection) - projection
                if remaining <= taper_distance:
                    active_floor = min(active_floor, terminal_min_advance)
                    active_ceiling = min(
                        active_ceiling,
                        terminal_push_advance_cap(
                            remaining,
                            taper_distance,
                            initial_advance,
                            terminal_min_advance,
                        ),
                    )
                    advance = min(advance, active_ceiling)
            if effort_observer is not None:
                projection = float(
                    push_contact_position(model, data, stop_site_name)[:2]
                    @ stop_dir
                )
                if effort_observer.in_contact_zone(projection):
                    startup_cap = contact_start_advance_cap(
                        projection - float(effort_observer.contact_projection),
                        contact_ramp_distance,
                        active_floor,
                        contact_advance,
                    )
                    advance = min(advance, startup_cap, active_ceiling)
            elif (
                privileged_feedback
                and contact_projection is not None
                and stop_dir is not None
            ):
                projection = float(
                    push_contact_position(model, data, stop_site_name)[:2]
                    @ stop_dir
                )
                if projection >= float(contact_projection):
                    startup_cap = contact_start_advance_cap(
                        projection - float(contact_projection),
                        contact_ramp_distance,
                        active_floor,
                        contact_advance,
                    )
                    advance = min(advance, startup_cap, active_ceiling)
            # Capture the pre-recovery command error. The recovery limiter may
            # immediately shorten ``data.ctrl`` below, so reading it only at
            # timeout would hide the command that actually triggered the gate.
            # 先保存回收指令前的跟踪误差。下方的恢复限制器会立即
            # 缩短 ``data.ctrl``，若超时时才读取就会丢失真正触发门控的指令。
            tracking_target_q = np.asarray(
                data.ctrl[:5],
                dtype=float,
            ).copy()
            tracking_actual_q = np.asarray(
                data.qpos[:5],
                dtype=float,
            ).copy()
            tracking_errors = tracking_target_q - tracking_actual_q
            tracking_now = float(
                np.max(np.abs(tracking_errors), initial=0.0)
            )
            path_tracking_peak = max(path_tracking_peak, tracking_now)
            speed_scale = 1.0
            tracking_gate = phase_tracking_error_limit(
                max_path_tracking_error,
                confirmed_contact_path_tracking_error,
                phase=phase,
                planned_contact_confirmed=planned_contact_confirmed,
            )
            if tracking_gate is not None and tracking_now > tracking_gate:
                path_tracking_recovery_active = True
            tracking_blocked = bool(
                path_tracking_recovery_active
                and tracking_gate is not None
                and tracking_now > tracking_gate * resume_ratio
            )
            if tracking_blocked:
                path_tracking_wait_total += 1
                path_tracking_wait_consecutive = (
                    next_path_tracking_timeout_streak(
                        path_tracking_wait_consecutive,
                        tracking_now,
                        tracking_gate,
                    )
                )
                if relax_tracking_error and max_path_tracking_error is not None:
                    if i >= n:
                        data.ctrl[:] = limit_synchronized_path_tracking_lead(
                            data.qpos,
                            cur,
                            tgt,
                            tgt,
                            tracking_gate * recovery_ratio,
                        )
                    else:
                        data.ctrl[:] = limit_joint_command_tracking_lead(
                            data.qpos,
                            data.ctrl,
                            tracking_gate * recovery_ratio,
                        )
                if path_tracking_wait_consecutive > max(
                    int(path_tracking_wait_limit),
                    0,
                ):
                    tracking_joint_index = int(
                        np.argmax(np.abs(tracking_errors))
                    )
                    try:
                        tracking_actuator_name = str(
                            model.actuator(tracking_joint_index).name
                        )
                    except (KeyError, IndexError, TypeError, ValueError):
                        tracking_actuator_name = (
                            f"actuator_{tracking_joint_index}"
                        )
                    return {
                        "status": "path_tracking_timeout",
                        "force": fmax,
                        "contacts": [],
                        "phase": phase,
                        "stopped_early": True,
                        "stop_reason": "measured_joint_path_not_tracking",
                        "path_tracking_peak": path_tracking_peak,
                        "path_tracking_wait_steps": path_tracking_wait_total,
                        "path_tracking_wait_consecutive": (
                            path_tracking_wait_consecutive
                        ),
                        "path_tracking_wait_limit": int(
                            path_tracking_wait_limit
                        ),
                        "path_tracking_error": tracking_now,
                        "path_tracking_gate": float(tracking_gate),
                        "path_tracking_resume_gate": float(
                            tracking_gate * resume_ratio
                        ),
                        "path_tracking_joint_index": tracking_joint_index,
                        "path_tracking_actuator_name": (
                            tracking_actuator_name
                        ),
                        "path_tracking_error_vector": (
                            tracking_errors.tolist()
                        ),
                        "path_tracking_command_q": (
                            tracking_target_q.tolist()
                        ),
                        "path_tracking_actual_q": tracking_actual_q.tolist(),
                        "path_tracking_actuator_force": np.asarray(
                            data.actuator_force[:5],
                            dtype=float,
                        ).tolist(),
                        "gravity_compensation_enabled": bool(
                            gravity_compensation
                        ),
                        "gravity_compensation_ratio": float(
                            gravity_compensation_ratio
                        ),
                        "gravity_compensation_peak": float(
                            gravity_compensation_peak
                        ),
                        "path_tracking_waypoint_index": int(waypoint_index),
                        "path_tracking_waypoint_count": int(len(waypoints)),
                        "path_tracking_segment_index": float(i),
                        "path_tracking_segment_steps": int(n),
                        "path_tracking_segment_progress": float(
                            np.clip(i / max(float(n), 1.0), 0.0, 1.0)
                        ),
                        "path_tracking_segment_start_q": np.asarray(
                            cur[:5],
                            dtype=float,
                        ).tolist(),
                        "path_tracking_segment_target_q": np.asarray(
                            tgt[:5],
                            dtype=float,
                        ).tolist(),
                        "path_tracking_sim_time": float(data.time),
                        "planned_contact_confirmed": planned_contact_confirmed,
                        "planned_contact_confirmation_source": (
                            planned_contact_confirmation_source
                        ),
                    }
            else:
                path_tracking_recovery_active = False
                path_tracking_wait_consecutive = 0
                next_i = min(i + advance, n)
                r = next_i / n
                smooth = r * r * (3.0 - 2.0 * r)
                desired_ctrl = cur + (tgt - cur) * smooth
                if (
                    max_tcp_speed is not None
                    and float(max_tcp_speed) > 0.0
                ):
                    speed_limited_zone = bool(
                        contact_projection is None or stop_dir is None
                    )
                    if not speed_limited_zone:
                        current_projection = float(
                            push_contact_position(
                                model,
                                data,
                                stop_site_name,
                            )[:2]
                            @ stop_dir
                        )
                        speed_zone_start = float(contact_projection) - max(
                            float(tcp_speed_limit_distance),
                            0.0,
                        )
                        speed_limited_zone = current_projection >= speed_zone_start
                    if speed_limited_zone:
                        tcp_command_speed_cap = advance_tcp_command_speed_cap(
                            tcp_command_speed_cap,
                            float(max_tcp_speed),
                            0.0
                            if max_tcp_acceleration is None
                            else float(max_tcp_acceleration),
                            float(model.opt.timestep),
                        )
                        desired_ctrl, _, speed_scale = (
                            limit_pusher_tcp_command_speed(
                                mujoco,
                                model,
                                data,
                                desired_ctrl,
                                stop_site_name,
                                tcp_command_speed_cap,
                                0.0,
                            )
                        )
                # Keep the nominal command on the same scalar interpolation
                # audited by the planner. Per-joint clipping here bends that
                # line even when tracking is already within tolerance, so the
                # measured arm can enter geometry that planning never sampled.
                # The tracking-blocked branch above still pulls back an
                # actually over-leading command before waiting.
                #
                # 正常跟踪时必须保留规划器审计过的同步标量插值。若在这里逐
                # 关节裁剪，即使跟踪误差尚未超限，也会把直线路径掰弯，使机械
                # 臂进入规划从未检查的姿态。真正超限时，上面的暂停分支仍会先
                # 收回超前命令再等待。
                data.ctrl[:6] = desired_ctrl
                # ``speed_scale`` limits how far the command may move toward
                # the current reference in this simulation step. It must not
                # also slow the reference index: doing both applies the same
                # limit twice and can leave a push stalled for hundreds of
                # thousands of steps. Endpoint completion is guarded above by
                # ``command_target_pending()``.
                #
                # ``speed_scale`` 只限制本仿真步控制指令追随参考点的幅度，
                # 不能再次缩慢参考轨迹索引，否则会重复限速并造成推动近乎停滞。
                # 上面的 ``command_target_pending()`` 负责保证终点不会被跳过。
                if (
                    relax_tracking_error
                    and tracking_gate is not None
                    and next_i >= n
                    and command_target_pending()
                ):
                    desired_ctrl = limit_synchronized_path_tracking_lead(
                        data.qpos,
                        cur,
                        tgt,
                        desired_ctrl,
                        tracking_gate * recovery_ratio,
                    )
                i = next_i
            if phase == "push" and total_loop_steps % 5000 == 0:
                diagnostic_projection = (
                    float(
                        push_contact_position(model, data, stop_site_name)[:2]
                        @ stop_dir
                    )
                    if stop_dir is not None
                    else 0.0
                )
                print(
                    "[push phase] progress"
                    f" | waypoint={waypoint_index + 1}/{len(waypoints)},"
                    f" path_index={i:.3f}/{n}, advance={advance:.6f},"
                    f" speed_cap={tcp_command_speed_cap:.6f},"
                    f" speed_scale={speed_scale:.6f},"
                    f" tracking={tracking_now:.6f},"
                    f" projection={diagnostic_projection:.4f},"
                    f" loop_steps={total_loop_steps}",
                    flush=True,
                )
            if not step_simulation():
                return {"status": "viewer_closed", "force": fmax, "contacts": [], "phase": phase}
            if stop_on_selected_contact_release and release_contact_ids:
                release_contact_now = simulator_planned_contact(
                    model,
                    data,
                    blocker_geom_id,
                    release_contact_ids,
                )
                if release_contact_now:
                    release_contact_seen = True
                    release_clear_steps = 0
                    release_settled_q = None
                elif release_contact_seen:
                    release_clear_steps += 1
                    if release_clear_steps >= max(
                        int(contact_release_settle_steps),
                        1,
                    ):
                        if release_settled_q is None:
                            release_settled_q = np.asarray(
                                data.qpos[:5],
                                dtype=np.float64,
                            ).copy()
                        release_tail_progress = float(
                            np.max(
                                np.abs(
                                    np.asarray(data.qpos[:5], dtype=np.float64)
                                    - release_settled_q
                                ),
                                initial=0.0,
                            )
                        )
                        if release_tail_progress + 1e-12 < release_tail_required:
                            continue
                        data.ctrl[:5] = data.qpos[:5]
                        return {
                            "status": "ok",
                            "force": fmax,
                            "contacts": [],
                            "phase": phase,
                            "stopped_early": True,
                            "stop_reason": "selected_contact_released",
                            "release_confirmed": True,
                            "release_clear_steps": release_clear_steps,
                            "release_tail_joint_distance": release_tail_progress,
                            # The release may be confirmed midway through one
                            # reverse waypoint.  The caller needs this cursor
                            # to continue the unconsumed measured path instead
                            # of interpolating directly to an older phase.
                            #
                            # 脱离可能在某个反向路点的中途确认。上层需要
                            # 这个游标继续尚未回放的实测路径，避免直接
                            # 插值到更早阶段而产生捷径。
                            "path_waypoint_index": int(waypoint_index),
                            "path_waypoint_count": int(len(waypoints)),
                            "path_segment_progress": float(i / max(n, 1)),
                            "planned_contact_confirmed": (
                                planned_contact_confirmed
                            ),
                            "planned_contact_confirmation_source": (
                                planned_contact_confirmation_source
                            ),
                        }
            if privileged_feedback and phase == "push":
                blocker_speed = float(
                    np.linalg.norm(
                        np.asarray(data.cvel[blocker_body_id], dtype=float)[3:6]
                    )
                )
                damping_speed = max(
                    float(
                        getattr(
                            cfg,
                            "CLUTTER_PUSH_PRIVILEGED_MOTION_DAMPING_SPEED",
                            0.0,
                        )
                    ),
                    0.0,
                )
                if telemetry is not None:
                    telemetry.peak_instantaneous_blocker_speed_m_s = max(
                        telemetry.peak_instantaneous_blocker_speed_m_s,
                        blocker_speed,
                    )
                if damping_speed > 0.0 and blocker_speed >= damping_speed:
                    damping_blend = float(
                        np.clip(
                            getattr(
                                cfg,
                                "CLUTTER_PUSH_PRIVILEGED_MOTION_DAMPING_BLEND",
                                0.10,
                            ),
                            0.0,
                            1.0,
                        )
                    )
                    data.ctrl[:5] = data.qpos[:5] + damping_blend * (
                        data.ctrl[:5] - data.qpos[:5]
                    )
                    advance = active_floor
                    if telemetry is not None:
                        telemetry.motion_damping_steps += 1
            motion_abort = motion_envelope_abort()
            if motion_abort is not None:
                return motion_abort
            tracking_after_step = float(
                np.max(
                    np.abs(
                        np.asarray(data.ctrl[:5], dtype=float)
                        - np.asarray(data.qpos[:5], dtype=float)
                    ),
                    initial=0.0,
                )
            )
            path_tracking_peak = max(path_tracking_peak, tracking_after_step)
            force = audit_force()
            fmax = max(fmax, force)
            projection = (
                float(
                    push_contact_position(model, data, stop_site_name)[:2]
                    @ stop_dir
                )
                if stop_dir is not None
                else None
            )
            _, effort_max = sample_effort(projection)
            if (
                observable_feedback
                and effort_monitor is not None
                and effort_monitor.ready
                and effort_max > effort_abort_residual
            ):
                return {
                    "status": "push_effort_limit",
                    "force": fmax,
                    "contacts": [],
                    "phase": phase,
                    "stopped_early": True,
                    "stop_reason": "state_conditioned_effort_residual",
                    "effort_residual_peak": effort_residual_peak,
                    "effort_baseline_samples": len(effort_monitor.states),
                }
            guard_abort = contact_guard_abort()
            if guard_abort is not None:
                return guard_abort
            contact_transition = planned_contact_transition()
            if contact_transition is not None:
                return contact_transition
            force_abort = privileged_force_abort(force)
            if force_abort is not None:
                return force_abort
            if privileged_feedback and phase == "push":
                startup_motion = privileged_motion()
                if startup_force_limit_exceeded(
                    force,
                    startup_motion,
                    enabled=startup_force_guard,
                    force_limit=startup_force_limit,
                    motion_window=startup_motion_window,
                ):
                    # Remove stored position-control error immediately.  The
                    # caller still performs its normal guarded unload and
                    # retreat, so this stop cannot strand the arm in contact.
                    # 立即释放位置控制器积累的跟踪误差。调用者仍会
                    # 执行原有的守卫卸力和回撤，不会让机械臂停在受力状态。
                    data.ctrl[:5] = data.qpos[:5]
                    startup_metrics = telemetry.metrics() if telemetry is not None else {}
                    return {
                        "status": "push_startup_force_limit",
                        "force": fmax,
                        "contacts": [],
                        "phase": phase,
                        "stopped_early": True,
                        "stop_reason": "startup_contact_force_peak",
                        "motion_state": privileged_motion_state(force),
                        "actual_push_distance": startup_motion,
                        "planned_contact_confirmed": simulator_planned_contact(
                            model,
                            data,
                            blocker_geom_id,
                            planned_contact_robot_geom_ids,
                        ),
                        "feedback_mode": selected_feedback_mode,
                        "startup_force_guard_enabled": startup_force_guard,
                        "startup_force_limit": startup_force_limit,
                        "startup_motion_window": startup_motion_window,
                        "startup_force_at_trigger": force,
                        "startup_motion_at_trigger": startup_motion,
                        "startup_pusher_advance_at_trigger": startup_metrics.get(
                            "pad_advance"
                        ),
                        "startup_trigger_sim_time": float(data.time),
                        "push_start_tracking_gap": start_tracking_gap,
                    }
            if privileged_feedback and force > force_slow_threshold:
                if phase == "push" and privileged_motion() < privileged_motion_threshold:
                    relax = float(np.clip(loading_relax_blend, 0.0, 1.0))
                    data.ctrl[:5] = data.qpos[:5] + relax * (
                        data.ctrl[:5] - data.qpos[:5]
                    )
                advance = max(advance * cfg.CLUTTER_SLOW_FACTOR, active_floor)
            elif observable_feedback and effort_max > effort_slow_residual:
                advance = max(advance * cfg.CLUTTER_SLOW_FACTOR, active_floor)
            else:
                advance = min(advance * cfg.CLUTTER_RECOVER_FACTOR, active_ceiling)
            if effort_observer is not None:
                assert projection is not None
                inferred_state = effort_observer.update(projection, effort_max)
                blocker_started_moving = update_blocker_started_moving(
                    blocker_started_moving,
                    inferred_state,
                )
                if telemetry is not None:
                    telemetry.motion_state = inferred_state
                    telemetry.blocker_started_moving = blocker_started_moving
                if inferred_state == "loading":
                    # Yield accumulated position-control error while the object
                    # is still overcoming static friction. This is the joint-
                    # current analogue of a compliant force controller; it
                    # never reads object motion or simulator contact force.
                    # 障碍仍处于静摩擦加载阶段时，释放已经积累的位置控制
                    # 误差。这相当于基于关节电流的顺应控制，不读取物体运动
                    # 或仿真接触力。
                    relax = float(np.clip(loading_relax_blend, 0.0, 1.0))
                    data.ctrl[:5] = data.qpos[:5] + relax * (
                        data.ctrl[:5] - data.qpos[:5]
                    )
                    advance = max(
                        advance * float(cfg.CLUTTER_SLOW_FACTOR),
                        active_floor,
                    )
                if require_planned_contact and planned_contact_from_observation(
                    projection,
                    required_contact_projection,
                    inferred_state,
                    effort_observer.contact_effort_rise(),
                    float(
                        getattr(
                            cfg,
                            "CLUTTER_PUSH_MIN_CONTACT_EFFORT_RISE",
                            0.020,
                        )
                    ),
                ):
                    planned_contact_confirmed = True
                    planned_contact_confirmation_source = "observable_effort_loading"
                deadline_reached = contact_deadline_reached(
                    projection,
                    required_contact_projection,
                    phase_start_projection,
                    required_contact_advance,
                )
                if (
                    require_planned_contact
                    and not planned_contact_confirmed
                    and deadline_reached
                ):
                    return {
                        "status": "planned_contact_unconfirmed",
                        "force": fmax,
                        "contacts": [],
                        "phase": phase,
                        "stopped_early": True,
                        "stop_reason": "no_effort_loading_at_planned_contact",
                        "motion_state": inferred_state,
                        "contact_effort_rise": effort_observer.contact_effort_rise(),
                        "effort_residual_peak": effort_residual_peak,
                        "effort_baseline_samples": (
                            len(effort_monitor.states)
                            if effort_monitor is not None
                            else 0
                        ),
                        "planned_contact_confirmed": False,
                        "geometry_snapshot": push_geometry_snapshot(
                            model,
                            data,
                            stop_site_name,
                        ),
                    }
                if motion_confirmation_distance is not None:
                    confirmation_margin = (
                        0.0
                        if bool(
                            getattr(cfg, "CLUTTER_PUSH_STARTUP_COUPLING_ENABLED", False)
                        )
                        else float(
                            getattr(
                                cfg,
                                "CLUTTER_PUSH_BOUNDED_LAG_CONFIRMATION_MARGIN",
                                0.004,
                            )
                        )
                    )
                    confirmation_projection = (
                        float(effort_observer.contact_projection)
                        + max(float(motion_confirmation_distance), 0.0)
                        + max(confirmation_margin, 0.0)
                    )
                    if (
                        projection >= confirmation_projection
                        and not blocker_started_moving
                    ):
                        return {
                            "status": "push_motion_unconfirmed",
                            "force": fmax,
                            "contacts": [],
                            "phase": phase,
                            "stopped_early": True,
                            "motion_state": inferred_state,
                            "effort_baseline": effort_observer.baseline,
                            "effort_peak": effort_observer.effort_peak,
                            "contact_effort_rise": effort_observer.contact_effort_rise(),
                            "effort_residual_peak": effort_residual_peak,
                            "motion_confirmation_distance": float(
                                motion_confirmation_distance
                            ),
                        }
                if taper_enabled:
                    remaining = float(stop_projection) - projection
                    if remaining <= taper_distance:
                        sliding_effort = effort_observer.sliding_effort_estimate(effort_max)
                        effort_target = terminal_effort_envelope(
                            sliding_effort,
                            remaining,
                            taper_distance,
                            float(getattr(cfg, "CLUTTER_PUSH_TERMINAL_EFFORT_RATIO", 0.95)),
                            float(effort_observer.baseline or 0.0),
                        )
                        if telemetry is not None:
                            telemetry.effort_target = effort_target
                        if effort_max > effort_target:
                            advance = max(advance * cfg.CLUTTER_SLOW_FACTOR, terminal_min_advance)
                if (
                    inferred_state in {"sliding", "low_resistance_progress"}
                    and bool(getattr(cfg, "CLUTTER_PUSH_STOP_ON_MOTION_INFERENCE", False))
                ):
                    return {
                        "status": "ok",
                        "force": fmax,
                        "contacts": [],
                        "phase": phase,
                        "stopped_early": True,
                        "motion_state": inferred_state,
                        "effort_baseline": effort_observer.baseline,
                        "effort_peak": effort_observer.effort_peak,
                        "contact_effort_rise": effort_observer.contact_effort_rise(),
                        "effort_residual_peak": effort_residual_peak,
                        "planned_contact_confirmed": planned_contact_confirmed,
                    }
            elif privileged_feedback and contact_tracking:
                # Privileged displacement is meaningful only on a path with a
                # declared push axis. Approach, unload, and retreat paths still
                # keep privileged force/contact guards, but must not pretend to
                # measure along-axis blocker progress.
                # 只有声明了推动轴的路径才计算特权位移。接近、卸载和
                # 回撤仍保留真值限力/接触守卫，但不会伪装成推动测距阶段。
                assert projection is not None
                inferred_state = privileged_motion_state(force)
                if telemetry is not None:
                    telemetry.motion_state = inferred_state
                planned_contact_now = simulator_planned_contact(
                    model,
                    data,
                    blocker_geom_id,
                    planned_contact_robot_geom_ids,
                )
                if planned_contact_now:
                    planned_contact_confirmed = True
                    planned_contact_confirmation_source = "planned_pusher_contact"
                actual_motion = privileged_motion()
                blocker_started_moving = update_blocker_started_moving(
                    blocker_started_moving,
                    inferred_state,
                    actual_motion,
                    privileged_motion_threshold,
                )
                if telemetry is not None:
                    telemetry.blocker_started_moving = blocker_started_moving
                auxiliary_contact_now = simulator_planned_contact(
                    model,
                    data,
                    blocker_geom_id,
                    auxiliary_contact_robot_geom_ids,
                )
                if (
                    not planned_contact_confirmed
                    and auxiliary_contact_confirms_planned_contact(
                        auxiliary_contact_now,
                        blocker_started_moving,
                    )
                ):
                    # A root touching the selected large blocker is only an
                    # auxiliary load path. It cannot confirm the pad plan until
                    # simulator truth also confirms that this same blocker has
                    # started moving. This privileged feedback never enters
                    # geometric planning.
                    # 爪根接触大型当前障碍只表示辅助传力；只有仿真真值同时
                    # 确认该障碍已开始移动，才能替代夹垫完成接触确认。该
                    # 特权反馈不会回流到几何规划。
                    planned_contact_confirmed = True
                    planned_contact_confirmation_source = (
                        "auxiliary_root_contact_with_motion"
                    )
                if actual_motion >= privileged_motion_threshold and force > 0.0:
                    privileged_sliding_forces.append(float(force))
                deadline_reached = contact_deadline_reached(
                    projection,
                    required_contact_projection,
                    phase_start_projection,
                    required_contact_advance,
                )
                if (
                    require_planned_contact
                    and not planned_contact_confirmed
                    and deadline_reached
                ):
                    return {
                        "status": "planned_contact_unconfirmed",
                        "force": fmax,
                        "contacts": [],
                        "phase": phase,
                        "stopped_early": True,
                        "stop_reason": "no_privileged_contact_at_planned_surface",
                        "motion_state": inferred_state,
                        "actual_push_distance": actual_motion,
                        "planned_contact_confirmed": False,
                        "planned_contact_confirmation_source": None,
                        "feedback_mode": selected_feedback_mode,
                        "geometry_snapshot": push_geometry_snapshot(
                            model,
                            data,
                            stop_site_name,
                        ),
                    }
                if (
                    motion_confirmation_distance is not None
                    and contact_projection is not None
                ):
                    confirmation_margin = (
                        0.0
                        if bool(
                            getattr(cfg, "CLUTTER_PUSH_STARTUP_COUPLING_ENABLED", False)
                        )
                        else float(
                            getattr(
                                cfg,
                                "CLUTTER_PUSH_BOUNDED_LAG_CONFIRMATION_MARGIN",
                                0.004,
                            )
                        )
                    )
                    confirmation_projection = (
                        float(contact_projection)
                        + max(float(motion_confirmation_distance), 0.0)
                        + max(confirmation_margin, 0.0)
                    )
                    if (
                        projection >= confirmation_projection
                        and not blocker_started_moving
                    ):
                        return {
                            "status": "push_motion_unconfirmed",
                            "force": fmax,
                            "contacts": [],
                            "phase": phase,
                            "stopped_early": True,
                            "stop_reason": "no_privileged_blocker_motion",
                            "motion_state": inferred_state,
                            "actual_push_distance": actual_motion,
                            "motion_confirmation_distance": float(
                                motion_confirmation_distance
                            ),
                            "feedback_mode": selected_feedback_mode,
                        }
                if taper_enabled:
                    remaining = float(stop_projection) - projection
                    if remaining <= taper_distance:
                        sliding_force = float(
                            np.median(privileged_sliding_forces)
                            if privileged_sliding_forces
                            else force
                        )
                        force_target = terminal_effort_envelope(
                            sliding_force,
                            remaining,
                            taper_distance,
                            float(
                                getattr(
                                    cfg,
                                    "CLUTTER_PUSH_TERMINAL_FORCE_RATIO",
                                    0.95,
                                )
                            ),
                            0.0,
                        )
                        if telemetry is not None:
                            telemetry.force_target = force_target
                        if force > force_target:
                            advance = max(
                                advance * cfg.CLUTTER_SLOW_FACTOR,
                                terminal_min_advance,
                            )
                if (
                    inferred_state == "sliding_truth"
                    and bool(
                        getattr(
                            cfg,
                            "CLUTTER_PUSH_STOP_ON_MOTION_INFERENCE",
                            False,
                        )
                    )
                ):
                    return {
                        "status": "ok",
                        "force": fmax,
                        "contacts": [],
                        "phase": phase,
                        "stopped_early": True,
                        "motion_state": inferred_state,
                        "actual_push_distance": actual_motion,
                        "planned_contact_confirmed": planned_contact_confirmed,
                        "planned_contact_confirmation_source": (
                            planned_contact_confirmation_source
                        ),
                        "feedback_mode": selected_feedback_mode,
                    }
            if contact_tracking and stop_dir is not None and stop_projection is not None:
                site_xy = push_contact_position(
                    model, data, stop_site_name
                )[:2]
                endpoint_projection = float(site_xy @ stop_dir)
                endpoint_state = (
                    endpoint_watchdog.observe(
                        endpoint_projection,
                        float(stop_projection),
                        path_complete=bool(i >= n),
                    )
                    if endpoint_watchdog is not None
                    else "reached"
                    if endpoint_projection >= float(stop_projection)
                    else None
                )
                if endpoint_state == "reached":
                    if taper_enabled:
                        return terminal_release(
                            "terminal_tolerance_force_released"
                            if privileged_feedback
                            else "terminal_tolerance_effort_released",
                            result_meta={
                                "command_target_error": float(
                                    np.max(
                                        np.abs(
                                            np.asarray(data.ctrl[:5], dtype=float)
                                            - np.asarray(tgt[:5], dtype=float)
                                        ),
                                        initial=0.0,
                                    )
                                ),
                                "endpoint_loop_steps": (
                                    endpoint_watchdog.total_steps
                                    if endpoint_watchdog is not None
                                    else waypoint_loop_steps
                                ),
                                "endpoint_no_progress_steps": (
                                    endpoint_watchdog.no_progress_steps
                                    if endpoint_watchdog is not None
                                    else 0
                                ),
                                "termination_source": "task_space_tolerance",
                            },
                        )
                    return {
                        "status": "ok",
                        "force": fmax,
                        "contacts": [],
                        "phase": phase,
                        "stopped_early": False,
                        "stop_reason": "terminal_position_tolerance",
                        "motion_state": (
                            privileged_motion_state(force)
                            if privileged_feedback
                            else effort_observer.state
                            if effort_observer is not None
                            else "unobserved"
                        ),
                        "effort_baseline": effort_observer.baseline if effort_observer is not None else None,
                        "effort_peak": effort_observer.effort_peak if effort_observer is not None else None,
                        "contact_effort_rise": (
                            effort_observer.contact_effort_rise()
                            if effort_observer is not None
                            else None
                        ),
                        "effort_residual_peak": effort_residual_peak,
                        "planned_contact_confirmed": planned_contact_confirmed,
                        "planned_contact_confirmation_source": (
                            planned_contact_confirmation_source
                        ),
                        "feedback_mode": selected_feedback_mode,
                        "terminal_position_error": (
                            float(stop_projection) - endpoint_projection
                        ),
                        "endpoint_loop_steps": (
                            endpoint_watchdog.total_steps
                            if endpoint_watchdog is not None
                            else waypoint_loop_steps
                        ),
                        "endpoint_no_progress_steps": (
                            endpoint_watchdog.no_progress_steps
                            if endpoint_watchdog is not None
                            else 0
                        ),
                        "termination_source": "task_space_tolerance",
                    }
                if endpoint_state in {"no_progress", "step_limit"}:
                    # Preserve the current command preload for the caller's
                    # guarded, small-step unload. Snapping ``ctrl`` directly to
                    # measured qpos here releases contact force in one simulator
                    # step and can make a laterally loaded blocker rebound. A
                    # failed endpoint is still reported as failure; only the
                    # release transition is delegated to the existing unload.
                    # 保留当前控制指令的预载，交给调用方现有的受守卫小步卸力。
                    # 若在此处把 ``ctrl`` 瞬间改为实测 qpos，接触力会在一个
                    # 仿真步内释放，已有横向载荷的障碍可能回弹。终点不足
                    # 仍然按失败返回，只是让既有卸力器平滑处理释放过程。
                    command_target_error = float(
                        np.max(
                            np.abs(
                                np.asarray(data.ctrl[:5], dtype=float)
                                - np.asarray(tgt[:5], dtype=float)
                            ),
                            initial=0.0,
                        )
                    )
                    return {
                        "status": "push_endpoint_shortfall",
                        "force": fmax,
                        "contacts": [],
                        "phase": phase,
                        "stopped_early": True,
                        "stop_reason": (
                            "terminal_no_progress"
                            if endpoint_state == "no_progress"
                            else "waypoint_step_limit"
                        ),
                        "motion_state": (
                            privileged_motion_state(force)
                            if privileged_feedback
                            else effort_observer.state
                            if effort_observer is not None
                            else "unobserved"
                        ),
                        "actual_push_distance": (
                            privileged_motion() if privileged_feedback else None
                        ),
                        "terminal_position_error": (
                            float(stop_projection) - endpoint_projection
                        ),
                        "command_target_error": command_target_error,
                        "endpoint_loop_steps": endpoint_watchdog.total_steps,
                        "endpoint_no_progress_steps": (
                            endpoint_watchdog.no_progress_steps
                        ),
                        "termination_source": (
                            "task_space_no_progress"
                            if endpoint_state == "no_progress"
                            else "absolute_step_limit"
                        ),
                        "planned_contact_confirmed": planned_contact_confirmed,
                        "planned_contact_confirmation_source": (
                            planned_contact_confirmation_source
                        ),
                        "feedback_mode": selected_feedback_mode,
                    }
    if taper_enabled:
        projection = float(
            push_contact_position(model, data, stop_site_name)[:2] @ stop_dir
        )
        position_error = float(stop_projection) - projection
        position_tolerance = float(
            getattr(cfg, "CLUTTER_PUSH_TERMINAL_POSITION_TOLERANCE", 0.0015)
        )
        if abs(position_error) <= position_tolerance:
            return terminal_release(
                "path_complete_force_released"
                if privileged_feedback
                else "path_complete_effort_released"
            )
        return {
            "status": "push_endpoint_shortfall" if position_error > 0.0 else "push_endpoint_overshoot",
            "force": fmax,
            "contacts": [],
            "phase": phase,
            "stopped_early": False,
            "stop_reason": "terminal_position_error",
            "motion_state": (
                privileged_motion_state(audit_force())
                if privileged_feedback
                else effort_observer.state
            ),
            "effort_baseline": (
                effort_observer.baseline if effort_observer is not None else None
            ),
            "effort_peak": (
                effort_observer.effort_peak if effort_observer is not None else None
            ),
            "terminal_position_error": position_error,
            "planned_contact_confirmed": planned_contact_confirmed,
            "planned_contact_confirmation_source": (
                planned_contact_confirmation_source
            ),
            "feedback_mode": selected_feedback_mode,
        }
    settled_count = 0
    settled = settle_tracking_max is None
    for _ in range(hold):
        if not step_simulation():
            return {"status": "viewer_closed", "force": fmax, "contacts": [], "phase": phase}
        motion_abort = motion_envelope_abort()
        if motion_abort is not None:
            return motion_abort
        force = audit_force()
        fmax = max(fmax, force)
        projection = (
            float(
                push_contact_position(model, data, stop_site_name)[:2]
                @ stop_dir
            )
            if stop_dir is not None
            else None
        )
        _, effort_max = sample_effort(projection)
        if (
            observable_feedback
            and effort_monitor is not None
            and effort_monitor.ready
            and effort_max > effort_abort_residual
        ):
            return {
                "status": "push_effort_limit",
                "force": fmax,
                "contacts": [],
                "phase": phase,
                "stop_reason": "state_conditioned_effort_residual",
                "effort_residual_peak": effort_residual_peak,
                "effort_baseline_samples": len(effort_monitor.states),
            }
        guard_abort = contact_guard_abort()
        if guard_abort is not None:
            return guard_abort
        contact_transition = planned_contact_transition()
        if contact_transition is not None:
            return contact_transition
        force_abort = privileged_force_abort(force)
        if force_abort is not None:
            return force_abort
        if settle_tracking_max is not None:
            _, tracking_max = joint_tracking_error(data)
            if tracking_max <= float(settle_tracking_max):
                settled_count += 1
                if settled_count >= max(int(settle_samples), 1):
                    settled = True
                    break
            else:
                settled_count = 0
    if not settled:
        tracking_errors = np.asarray(
            data.ctrl[:5] - data.qpos[:5],
            dtype=float,
        )
        tracking_joint_index = int(np.argmax(np.abs(tracking_errors)))
        return {
            "status": f"{phase}_unsettled",
            "force": fmax,
            "contacts": [],
            "phase": phase,
            "stopped_early": False,
            "tracking_l2": float(np.linalg.norm(tracking_errors)),
            "tracking_max": float(np.max(np.abs(tracking_errors), initial=0.0)),
            "tracking_joint_index": tracking_joint_index,
            "tracking_errors": tracking_errors.tolist(),
            "tracking_target_q": np.asarray(data.ctrl[:5], dtype=float).tolist(),
            "tracking_actual_q": np.asarray(data.qpos[:5], dtype=float).tolist(),
            "tracking_actuator_force": np.asarray(
                data.actuator_force[:5],
                dtype=float,
            ).tolist(),
        }
    return {
        "status": "ok",
        "force": fmax,
        "contacts": [],
        "phase": phase,
        "stopped_early": False,
        "motion_state": effort_observer.state if effort_observer is not None else "unobserved",
        "effort_baseline": effort_observer.baseline if effort_observer is not None else None,
        "effort_peak": effort_observer.effort_peak if effort_observer is not None else None,
        "effort_residual_peak": effort_residual_peak,
        "path_tracking_peak": path_tracking_peak,
        "path_tracking_wait_steps": path_tracking_wait_total,
        "gravity_compensation_enabled": bool(gravity_compensation),
        "gravity_compensation_ratio": float(gravity_compensation_ratio),
        "gravity_compensation_peak": float(gravity_compensation_peak),
        "effort_baseline_samples": (
            len(effort_monitor.states) if effort_monitor is not None else 0
        ),
        "feedback_mode": selected_feedback_mode,
        "path_waypoint_index": int(len(waypoints)),
        "path_waypoint_count": int(len(waypoints)),
        "path_segment_progress": 1.0,
    }
