"""Task-level phase orchestration for one planned obstacle push.

Inputs / 输入:
    A validated ``PushPlan``, MuJoCo robot state, blocker geometry identity,
    and optional viewer/telemetry dependencies.

Outputs / 输出:
    The legacy execution-result dictionary, including phase status, measured
    force/contact evidence, retreat state, and rescan requirements.

Responsibility / 职责:
    This module sequences recovery, approach, precontact, push, unload, and
    retreat. Joint interpolation and within-path feedback remain hidden in
    ``push_path_controller``.

    本模块只编排恢复、接近、预接触、推动、卸载和回撤阶段；关节插值与
    单条路径内部的反馈控制由 ``push_path_controller`` 负责。

Information boundary / 信息边界:
    Planning geometry comes from the supplied observation-derived plan.
    Simulator truth is limited to execution safety and audit telemetry.
"""

from __future__ import annotations

import time

import numpy as np

import config as cfg
import evaluate_grasp_shapes as eval_shapes
from push_execution import (
    PushExecutionTelemetry,
    StateConditionedEffortMonitor,
    _auxiliary_root_contact_geom_ids,
    _moving_root_graze_geom_ids,
    _postcontact_pad_proxy_geom_ids,
    _postcontact_root_contact_geom_ids,
    _precontact_root_graze_geom_ids,
    _push_contact_geom_ids,
    _push_guard_geom_ids,
    _wrist_graze_geom_ids,
    bounded_lag_low_resistance_progress,
    guarded_robot_contacts,
    push_feedback_mode,
    push_motion_profile,
    recovery_pad_proxy_contact_policy,
    simulator_planned_contact,
    synchronize_recovery_control_to_measured_state,
)
from push_path_controller import run_joint_path
from push_planning import (
    PushPlan,
    _push_forbidden_contact_geom_ids,
    moving_root_shove_graze_tolerance,
    push_waypoint_errors_acceptable,
    solve_push_waypoints,
)


def use_endpoint_local_unload_after_interrupt(
    push_result: dict[str, object],
    *,
    endpoint_waypoints_available: bool,
    max_terminal_error: float,
) -> bool:
    """Choose endpoint-local unload only when measured robot TCP is nearby.

    This decision uses robot execution state, not object pose.  A push that
    stopped close to its commanded endpoint can use the already validated
    local reverse-and-lift route.  A push that stopped farther away must unload
    along measured history because an endpoint route would command an unsafe
    forward jump.

    仅在机器人实测 TCP 已接近推动终点时选择终点局部卸力。该判断
    不读取物体位姿；离终点较远的中断必须沿实测历史卸力，避免
    终点路径反而命令机械臂继续向前。

    Inputs / 输入:
        ``push_result`` is the low-level path result;
        ``endpoint_waypoints_available`` states whether planning validated the
        local unload route; ``max_terminal_error`` is the robot TCP tolerance.

    Output / 输出:
        ``True`` only for interrupted, planned-contact-confirmed pushes whose
        finite terminal TCP error is within the configured tolerance.
    """

    if not endpoint_waypoints_available:
        return False
    if str(push_result.get("status", "")) == "ok":
        return False
    if not bool(push_result.get("planned_contact_confirmed", False)):
        return False
    try:
        terminal_error = abs(float(push_result["terminal_position_error"]))
    except (KeyError, TypeError, ValueError):
        return False
    return bool(
        np.isfinite(terminal_error)
        and terminal_error <= max(float(max_terminal_error), 0.0)
    )


def run_group_push_unload(
    mujoco,
    model,
    data,
    unload_waypoints: tuple[np.ndarray, ...] | list[np.ndarray],
    blocker_geom_id: int,
    guard_geom_ids: set[int],
    push_contact_geom_ids: set[int],
    forbidden_push_contact_geom_ids: set[int],
    effort_monitor: StateConditionedEffortMonitor,
    *,
    force_abort_threshold: float,
    effort_abort_residual: float,
    viewer=None,
    overlay=None,
    telemetry: PushExecutionTelemetry | None = None,
    stop_when_selected_contact_released: bool = False,
) -> dict[str, object]:
    """Run a guarded unload and prove release before strict retreat.

    Normal input waypoints are planned near the completed push endpoint: a
    short local reverse followed by a local lift. Interrupted pushes may pass
    measured push history and request an early stop at confirmed release, so a
    useful partial push is not replayed all the way back. During unload only, the
    selected blocker may keep shallow contact with either gripper root. The
    target, passive blockers, and every other robot surface remain protected.
    At the final lifted pose the function performs one strict contact check;
    normal retreat may start only when it is empty. The active default uses
    privileged MuJoCo contact force for unloading safety; the observable
    rollback mode uses state-conditioned motor effort.

    常规输入是推动终点附近的局部反向与抬升位姿。中断推动
    可传入实测推动历史，并在确认脱离接触时立即停止，避免把
    有效的部分推动全部倒放。仅在这段
    卸载中，当前被推动障碍可以与任一夹爪根部保持极浅接触；目标、被动
    障碍和其它机械结构仍受保护。到达最终抬升位姿后执行零容忍接触检查，
    确认完全脱离后才允许正常退让。当前默认用 MuJoCo 真实接触力
    保护卸载；可观测回退模式则使用状态相关电机努力量。

    Returns / 返回:
        The normal ``run_joint_path`` result plus ``release_confirmed``.
        ``unload_not_released`` means the reverse path completed but a guarded
        object still touches the robot.

    English contract / 英文契约:
        Purpose: safely remove residual load after a coupled-blocker push.
        Inputs: MuJoCo robot state, validated endpoint unload waypoints, the
        selected blocker, observed-object guards, gripper contact sets, and
        the force/effort limits selected for a single or grouped blocker.
        Output: a path result with an explicit contact-release verdict.
        Flow: identify both root collision geoms, follow the endpoint-local
        unload under shallow selected-blocker tolerance, then perform a
        zero-tolerance contact check.
        Side effects: advances the robot simulation and updates telemetry.

    中文契约：
        用途：在相邻障碍整体推动后安全释放残余载荷。
        输入：MuJoCo 机器人状态、已验证的终点局部卸载路点、当前障碍、观测物体
        守卫、夹爪接触集合，以及根据单障碍/组合障碍选择的力和努力量上限。
        输出：带明确脱离判定的路径执行结果。
        流程：识别两侧根部碰撞几何，在仅容许当前障碍极浅接触的条件下
        执行局部卸载，最后执行零容忍接触检查。
        副作用：推进机器人仿真并更新遥测。
    """

    unload_root_ids = {
        int(geom_id)
        for geom_id in (
            set(forbidden_push_contact_geom_ids) | set(push_contact_geom_ids)
        )
        if model.geom(geom_id).name in {"fixed_root_col", "moving_root_col"}
    }
    release_contact_robot_ids = set(push_contact_geom_ids) | unload_root_ids
    if stop_when_selected_contact_released and not simulator_planned_contact(
        model,
        data,
        blocker_geom_id,
        release_contact_robot_ids,
    ):
        return {
            "status": "not_required",
            "force": 0.0,
            "contacts": [],
            "phase": "unload",
            "stop_reason": "selected_contact_already_released",
            "release_confirmed": True,
        }
    result = run_joint_path(
        mujoco,
        model,
        data,
        [
            np.asarray(q, dtype=np.float64).copy()
            for q in unload_waypoints
        ],
        blocker_geom_id,
        hold=8,
        track_effort=True,
        step_size=float(getattr(cfg, "CLUTTER_PUSH_UNLOAD_STEP", 0.0002)),
        guard_geom_ids=guard_geom_ids,
        allowed_contact_geom_ids={int(blocker_geom_id)},
        allowed_robot_contact_geom_ids=push_contact_geom_ids,
        tolerated_contact_geom_ids={int(blocker_geom_id)},
        tolerated_robot_contact_geom_ids=unload_root_ids,
        max_tolerated_penetration=float(
            getattr(cfg, "ADJACENT_GROUP_UNLOAD_ROOT_GRAZE_TOLERANCE", 0.0002)
        ),
        force_abort_threshold=float(force_abort_threshold),
        effort_abort_residual=float(effort_abort_residual),
        effort_monitor=effort_monitor,
        phase="unload",
        viewer=viewer,
        overlay=overlay,
        telemetry=telemetry,
        stop_on_selected_contact_release=stop_when_selected_contact_released,
        contact_release_robot_geom_ids=release_contact_robot_ids,
        contact_release_settle_steps=int(
            getattr(cfg, "CLUTTER_PUSH_INTERRUPT_RELEASE_SETTLE_STEPS", 5)
        ),
    )
    if result["status"] != "ok":
        return {**result, "release_confirmed": False}

    release_contacts = guarded_robot_contacts(
        model,
        data,
        guard_geom_ids,
    )
    if release_contacts:
        return {
            **result,
            "status": "safety_abort",
            "contacts": [],
            "offline_safety_contacts": release_contacts,
            "safety_phase": "unload",
            "stop_reason": "strict_contact_release_failed",
            "release_confirmed": False,
        }
    return {
        **result,
        "stop_reason": "strict_contact_release_confirmed",
        "release_confirmed": True,
    }


def _push_result(
    plan: PushPlan,
    telemetry: PushExecutionTelemetry,
    errors: tuple[float, ...],
    *,
    status: object,
    stop_reason: object,
    force: float,
    approach_force: float,
    push_force: float,
    contacts: object,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build the shared execution result without changing legacy fields.

    输入为计划、遥测、IK 误差和当前阶段结果；输出保持原有字典契约。
    ``extra`` 仅用于 precontact 或完整 push 阶段的附加审计字段。

    English contract / 英文契约:
        Purpose: ``_push_result`` implements the push result step.
        Inputs: ``plan``, ``telemetry``, ``errors``, ``status``, ``stop_reason``, ``force``, ``approach_force``, ``push_force``, ``contacts``, ``extra``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``list``, ``plan.direction.tolist``, ``float``, ``plan.affected_region[0].tolist``, ``plan.affected_region[1].tolist``, ``dict``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_push_result`` 实现推动结果步骤。
        输入：``plan``、``telemetry``、``errors``、``status``、``stop_reason``、``force``、``approach_force``、``push_force``、``contacts``、``extra``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``list``、``plan.direction.tolist``、``float``、``plan.affected_region[0].tolist``、``plan.affected_region[1].tolist``、``dict``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    result = {
        "blocker": plan.blocker,
        "group_members": list(plan.group_members),
        "direct_contact_blocker": plan.direct_contact_blocker or plan.blocker,
        "edge": plan.edge,
        "strategy": plan.strategy,
        "shove_distance": plan.shove_distance,
        "planned_contact_position": np.asarray(
            getattr(plan, "contact", np.zeros(2)), dtype=float
        ).tolist(),
        "planned_end_position": np.asarray(
            getattr(plan, "end", np.zeros(2)), dtype=float
        ).tolist(),
        "planned_stop_projection": float(getattr(plan, "stop_projection", 0.0)),
        "direction": plan.direction.tolist(),
        "force": float(force),
        "approach_force": float(approach_force),
        "push_force": float(push_force),
        "status": status,
        "stop_reason": str(stop_reason),
        "contacts": list(contacts),
        "ik_errors": list(errors),
        "waypoint_errors": list(errors),
        "affected_region": [
            plan.affected_region[0].tolist(),
            plan.affected_region[1].tolist(),
        ],
        "blocked_edges": dict(plan.blocked_edges),
        "contact_mode": plan.contact_mode,
        "high_approach_mode": plan.high_approach_mode,
        "ik_seed_index": int(getattr(plan, "ik_seed_index", 0)),
        "ik_seed_wrist_roll": float(getattr(plan, "ik_seed_wrist_roll", 0.0)),
        "solution_wrist_roll": float(getattr(plan, "solution_wrist_roll", 0.0)),
        "distance_limit": plan.distance_limit,
        "geometry_path_samples": plan.geometry_path_samples,
        "long_stroke": bool(plan.long_stroke),
        "push_feedback_mode": push_feedback_mode(),
    }
    if extra:
        result.update(extra)
    telemetry_summary = telemetry.summary()
    result.update(telemetry_summary)
    # Status belongs to the phase that actually ended the execution. Keep it
    # authoritative even if an audit payload or future telemetry field happens
    # to reuse the same key.
    # 状态属于真正结束执行的阶段。即使附加审计数据或未来遥测字段重用了同名
    # 键，也必须以调用方明确给出的最终状态为准。
    result["status"] = status
    result["stop_reason"] = str(stop_reason)
    if bool(telemetry_summary.get("unplanned_contact_hard_failure", False)):
        result["status"] = "unplanned_contact_motion_hard_failure"
        result["stop_reason"] = "unplanned_contact_displacement_5mm"
    return result


def _execute_push_plan_impl(
    mujoco,
    model,
    data,
    plan: PushPlan,
    blocker_geom_id: int,
    viewer=None,
    overlay=None,
    telemetry_callback=None,
    effort_reference: StateConditionedEffortMonitor | None = None,
) -> dict[str, object]:
    """Execute one guarded push and return planning plus measured audit data.

    ``telemetry_callback`` receives read-only video/audit data.
    ``effort_reference`` may provide a pre-calibrated state/current library from
    the real robot; when omitted, this episode learns no-contact samples during
    the guarded approach.

    ``telemetry_callback`` 只接收录像/审计数据。``effort_reference`` 可注入
    真实机器人预先标定的“状态-电流”基线库；未提供时，本回合会在受守卫
    接近路径上采集无接触样本。

    English contract / 英文契约:
        Purpose: ``execute_push_plan`` implements the execute push plan step.
        Inputs: ``mujoco``, ``model``, ``data``, ``plan``, ``blocker_geom_id``, ``viewer``, ``overlay``, ``telemetry_callback``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``PushExecutionTelemetry``, ``np.asarray(q, dtype=np.float64).copy``, ``np.asarray``, ``tuple``, ``float``, ``data.ctrl[:6].copy``; contains 5 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``execute_push_plan`` 实现执行推动规划步骤。
        输入：``mujoco``、``model``、``data``、``plan``、``blocker_geom_id``、``viewer``、``overlay``、``telemetry_callback``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``PushExecutionTelemetry``、``np.asarray(q, dtype=np.float64).copy``、``np.asarray``、``tuple``、``float``、``data.ctrl[:6].copy``；包含 5 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    telemetry = PushExecutionTelemetry(
        model,
        data,
        plan,
        blocker_geom_id,
        base_overlay=overlay,
        sample_callback=telemetry_callback,
    )
    effort_monitor = (
        effort_reference
        if effort_reference is not None
        else StateConditionedEffortMonitor()
    )
    telemetry_overlay = telemetry.overlay

    def phase_started(name: str, waypoint_count: int) -> float:
        """Print and return the wall-clock start of one execution phase.

        打印一个推动执行阶段的开始信息，并返回其墙钟起始时间。
        """

        print(
            "[push phase] start"
            f" | phase={name}, waypoints={int(waypoint_count)},"
            f" sim_time_s={float(getattr(data, 'time', 0.0)):.3f}",
            flush=True,
        )
        return time.perf_counter()

    def phase_finished(name: str, started_at: float, result: dict[str, object]) -> None:
        """Print wall/simulation timing and outcome for one execution phase.

        打印一个推动执行阶段的墙钟耗时、仿真时间和结果。
        """

        print(
            "[push phase] finish"
            f" | phase={name}, status={result.get('status', '-')},"
            f" wall_s={time.perf_counter() - started_at:.3f},"
            f" sim_time_s={float(getattr(data, 'time', 0.0)):.3f},"
            f" tracking_wait={int(result.get('path_tracking_wait_steps', 0) or 0)}",
            flush=True,
        )

    if plan.joint_waypoints is not None:
        waypoints = [np.asarray(q, dtype=np.float64).copy() for q in plan.joint_waypoints]
        errors = tuple(float(value) for value in (plan.waypoint_errors or ()))
    else:
        seed = data.ctrl[:6].copy()
        waypoints, errors = solve_push_waypoints(
            mujoco,
            model,
            plan.above_pre,
            plan.pre,
            plan.contact,
            plan.end,
            plan.height,
            plan.direction,
            float(plan.theta),
            seed,
            grip_target=plan.grip_target,
            contact_mode=plan.contact_mode,
            high_approach_mode=plan.high_approach_mode,
        )
    if len(waypoints) < 4:
        telemetry.set_outcome(
            {
                "status": "invalid_push_waypoints",
                "stop_reason": "invalid_push_waypoints",
            }
        )
        return _push_result(
            plan,
            telemetry,
            errors,
            status="invalid_push_waypoints",
            stop_reason="invalid_push_waypoints",
            force=0.0,
            approach_force=0.0,
            push_force=0.0,
            contacts=[],
        )
    q_above, q_pre, q_contact = waypoints[:3]
    q_push_waypoints = waypoints[3:]
    q_end = q_push_waypoints[-1]
    diagnostic_data = mujoco.MjData(model)
    contact_site_id = model.site(plan.contact_site).id
    waypoint_names = [
        "above",
        "pre",
        "contact",
        *[f"push_{index + 1}" for index in range(len(q_push_waypoints))],
    ]
    waypoint_site_diagnostics: list[dict[str, object]] = []
    for name, waypoint in zip(waypoint_names, waypoints):
        diagnostic_data.qpos[:6] = np.asarray(waypoint, dtype=float)
        diagnostic_data.ctrl[:6] = np.asarray(waypoint, dtype=float)
        mujoco.mj_forward(model, diagnostic_data)
        site_position = np.asarray(
            diagnostic_data.site_xpos[contact_site_id],
            dtype=float,
        )
        waypoint_site_diagnostics.append(
            {
                "name": name,
                "q": np.asarray(waypoint, dtype=float).tolist(),
                "position": site_position.tolist(),
                "projection": float(site_position[:2] @ plan.direction),
            }
        )
    telemetry.waypoint_site_diagnostics = waypoint_site_diagnostics
    planned_contact_position = np.asarray(
        waypoint_site_diagnostics[2]["position"],
        dtype=np.float64,
    )
    transit_waypoints = [
        np.asarray(q, dtype=np.float64).copy()
        for q in plan.transit_waypoints
    ]
    transit_errors = tuple(float(value) for value in plan.transit_waypoint_errors)
    endpoint_unload_waypoints = [
        np.asarray(q, dtype=np.float64).copy()
        for q in plan.endpoint_unload_waypoints
    ]
    endpoint_unload_errors = tuple(
        float(value)
        for value in plan.endpoint_unload_waypoint_errors
    )
    ik_accepted, max_err, staging_error = push_waypoint_errors_acceptable(
        errors,
        plan.high_approach_mode,
        extra_errors=transit_errors,
        endpoint_unload_errors=endpoint_unload_errors,
    )
    if not ik_accepted:
        telemetry.set_outcome(
            {
                "status": "ik_unreachable",
                "stop_reason": "ik_unreachable",
                "decision_error": float(max_err),
                "staging_error": float(staging_error),
            }
        )
        return _push_result(
            plan,
            telemetry,
            errors,
            status="ik_unreachable",
            stop_reason="ik_unreachable",
            force=0.0,
            approach_force=0.0,
            push_force=0.0,
            contacts=[],
        )

    guard_ids = _push_guard_geom_ids(model)
    push_contact_ids = _push_contact_geom_ids(model, plan.contact_mode)
    forbidden_push_contact_ids = _push_forbidden_contact_geom_ids(
        model,
        plan.contact_mode,
    )
    adjacent_group_push = len(plan.group_members) > 1
    motion_profile = push_motion_profile(
        plan,
        adjacent_group_push=adjacent_group_push,
    )
    legacy_root_graze_tolerance = 0.0 if plan.contact_mode == "fixed_root" else float(
        getattr(
            cfg,
            (
                "ADJACENT_GROUP_PUSH_ROOT_GRAZE_TOLERANCE"
                if adjacent_group_push
                else "CLUTTER_PUSH_ROOT_GRAZE_TOLERANCE"
            ),
            0.0,
        )
    )
    moving_root_graze_tolerance = moving_root_shove_graze_tolerance(
        plan.contact_mode,
        max(len(plan.group_members), 1),
    )
    moving_root_graze_ids = _moving_root_graze_geom_ids(
        model,
        plan.contact_mode,
        max(len(plan.group_members), 1),
    )
    wrist_graze_ids = _wrist_graze_geom_ids(
        model,
        plan.contact_mode,
        max(len(plan.group_members), 1),
    )
    wrist_graze_tolerance = (
        float(getattr(cfg, "CLUTTER_PUSH_WRIST_GRAZE_TOLERANCE", 0.0))
        if wrist_graze_ids
        else 0.0
    )
    wrist_graze_penetrations = {
        int(geom_id): wrist_graze_tolerance
        for geom_id in wrist_graze_ids
    }
    precontact_root_graze_ids = _precontact_root_graze_geom_ids(
        model,
        plan.contact_mode,
        max(len(plan.group_members), 1),
    )
    auxiliary_root_contact_ids = _auxiliary_root_contact_geom_ids(
        model,
        plan.contact_mode,
        max(len(plan.group_members), 1),
        plan.blocker_height_estimate,
    )
    precontact_root_graze_tolerance = (
        float(
            getattr(
                cfg,
                "CLUTTER_PUSH_EXECUTION_PRECONTACT_ROOT_TOLERANCE",
                0.0,
            )
        )
        if precontact_root_graze_ids
        else 0.0
    )
    precontact_robot_tolerances = dict(wrist_graze_penetrations)
    precontact_robot_tolerances.update(
        {
            int(geom_id): precontact_root_graze_tolerance
            for geom_id in precontact_root_graze_ids
        }
    )
    postcontact_root_contact_ids = _postcontact_root_contact_geom_ids(
        model,
        plan.contact_mode,
        max(len(plan.group_members), 1),
    )
    postcontact_pad_proxy_ids = _postcontact_pad_proxy_geom_ids(
        model,
        plan.contact_mode,
        max(len(plan.group_members), 1),
    )
    recovery_pad_proxy_ids, recovery_pad_proxy_tolerance = (
        recovery_pad_proxy_contact_policy(
            model,
            plan.contact_mode,
            max(len(plan.group_members), 1),
        )
    )
    postcontact_allowed_robot_ids = (
        push_contact_ids
        | postcontact_root_contact_ids
        | postcontact_pad_proxy_ids
    )
    shove_graze_tolerance = (
        moving_root_graze_tolerance
        if moving_root_graze_ids
        else legacy_root_graze_tolerance
    )
    shove_graze_robot_ids = (
        moving_root_graze_ids
        if moving_root_graze_ids
        else forbidden_push_contact_ids
    )
    single_shove_tolerated_robot_ids = (
        shove_graze_robot_ids | wrist_graze_ids
    )
    # Full post-contact permission has intentional precedence over shallow-graze
    # tolerance. Keep the policies disjoint before they enter the path guard so
    # configuration cannot silently bypass a penetration limit.
    # 接触后的完整许可有意优先于浅接触容差。传入路径守卫前先令两组互斥，
    # 避免同一几何同时出现时悄悄绕过穿透深度门限。
    postcontact_tolerated_robot_ids = (
        set()
        if adjacent_group_push
        else single_shove_tolerated_robot_ids - postcontact_allowed_robot_ids
    )
    if not push_contact_ids:
        telemetry.set_outcome(
            {"status": "push_contact_geom_missing", "stop_reason": "push_contact_geom_missing"}
        )
        return _push_result(
            plan,
            telemetry,
            errors,
            status="push_contact_geom_missing",
            stop_reason="push_contact_geom_missing",
            force=0.0,
            approach_force=0.0,
            push_force=0.0,
            contacts=[],
        )

    def recover_after_interrupt(
        waypoints_to_home: list[np.ndarray],
        interrupted: dict[str, object],
        *,
        path_mode: str = "planned_fallback",
        allow_selected_blocker_contact: bool = True,
    ) -> tuple[dict[str, object], bool]:
        """Run one guarded retreat independent of contact-object identity.

        The low-level contact guard may stop the retreat, but no geom label is
        inspected to decide what action follows. A fresh RGB-D scan is allowed
        only after this retreat reaches HOME.

        执行一次不依赖接触物体身份的受守卫回撤。底层接触守卫仍可紧急停止，
        但后续动作不解析任何 geom 标签；只有成功回到 HOME 后才允许 RGB-D
        重扫。

        English contract / 英文契约:
            Purpose: retreat after interruption before allowing perception.
            Inputs: guarded waypoints to HOME and the interruption result.
            Output: retreat result and completion boolean.
            Side effects: advances the robot simulation.

        中文契约：
            用途：中断后先安全回撤，再允许感知重扫。
            输入：返回 HOME 的受守卫路点和中断结果。
            输出：回撤结果与是否完成。
            副作用：推进机器人仿真。
        """

        if str(interrupted.get("status", "")) == "viewer_closed":
            return {
                "status": "not_run",
                "contacts": [],
                "force": 0.0,
                "phase": "retreat",
            }, False
        recovery_robot_tolerances = dict(wrist_graze_penetrations)
        recovery_robot_tolerances.update(
            {
                int(geom_id): recovery_pad_proxy_tolerance
                for geom_id in recovery_pad_proxy_ids
            }
        )
        recovery_ctrl_synchronized = bool(
            getattr(cfg, "CLUTTER_PUSH_RECOVERY_SYNC_CTRL_TO_QPOS", False)
        )
        recovery_ctrl_qpos_gap = 0.0
        if recovery_ctrl_synchronized:
            recovery_ctrl_qpos_gap = (
                synchronize_recovery_control_to_measured_state(data)
            )
        recovery_allowed_object_ids = (
            {int(blocker_geom_id)} if allow_selected_blocker_contact else None
        )
        recovery_allowed_robot_ids = (
            push_contact_ids if allow_selected_blocker_contact else None
        )
        recovery_tolerated_object_ids = (
            {int(blocker_geom_id)} if allow_selected_blocker_contact else None
        )
        recovery_tolerated_robot_ids = (
            single_shove_tolerated_robot_ids | recovery_pad_proxy_ids
            if allow_selected_blocker_contact
            else None
        )
        recovery_tolerance = (
            max(shove_graze_tolerance, recovery_pad_proxy_tolerance)
            if allow_selected_blocker_contact
            else 0.0
        )
        recovery = run_joint_path(
            mujoco,
            model,
            data,
            waypoints_to_home,
            blocker_geom_id,
            hold=30,
            step_size=float(getattr(cfg, "CLUTTER_PUSH_RECOVERY_STEP", 0.0002)),
            guard_geom_ids=guard_ids,
            allowed_contact_geom_ids=recovery_allowed_object_ids,
            allowed_robot_contact_geom_ids=recovery_allowed_robot_ids,
            tolerated_contact_geom_ids=recovery_tolerated_object_ids,
            tolerated_robot_contact_geom_ids=recovery_tolerated_robot_ids,
            tolerated_robot_contact_penetrations=recovery_robot_tolerances,
            max_tolerated_penetration=recovery_tolerance,
            effort_monitor=effort_monitor,
            stop_site_name=plan.contact_site,
            max_tcp_speed=float(
                getattr(cfg, "CLUTTER_PUSH_RECOVERY_TCP_SPEED_LIMIT", 0.005)
            ),
            max_tcp_acceleration=float(
                getattr(cfg, "CLUTTER_PUSH_RECOVERY_TCP_ACCEL_LIMIT", 0.10)
            ),
            phase="retreat",
            viewer=viewer,
            overlay=telemetry_overlay,
            telemetry=telemetry,
            # Recovery is the only phase allowed to continue after a newly
            # observed motion-envelope violation. Telemetry remains active and
            # the episode-level gate still rejects any non-smooth run.
            # 回撤是唯一允许在新的运动包络越界后继续的阶段。遥测
            # 仍持续记录，回合级门控仍会否决不平滑的运行。
            enforce_motion_envelope=False,
        )
        recovery["recovery_path_mode"] = str(path_mode)
        recovery["selected_blocker_contact_allowed"] = bool(
            allow_selected_blocker_contact
        )
        recovery["recovery_waypoint_count"] = len(waypoints_to_home)
        recovery["recovery_ctrl_synchronized"] = recovery_ctrl_synchronized
        recovery["recovery_ctrl_qpos_gap_before"] = recovery_ctrl_qpos_gap
        completed = recovery.get("status") == "ok"
        telemetry.mark_contact_recovery(completed)
        return recovery, completed

    approach_started_at = phase_started(
        "approach",
        3 + len(transit_waypoints),
    )
    approach = run_joint_path(
        mujoco,
        model,
        data,
        [eval_shapes.HOME, *transit_waypoints, q_above, q_pre],
        blocker_geom_id,
        hold=45,
        step_size=float(getattr(cfg, "CLUTTER_PUSH_APPROACH_STEP", 0.005)),
        guard_geom_ids=guard_ids,
        # A first contact made by the declared pusher against the selected
        # blocker is the expected approach -> precontact boundary.  It ends
        # approach immediately; every other robot/object pair stays guarded.
        # 声明推力部件第一次碰到所选障碍，是 approach -> precontact 的正常
        # 边界，并立即结束接近阶段；其它机器人/物体接触仍由守卫中止。
        allowed_contact_geom_ids={int(blocker_geom_id)},
        allowed_robot_contact_geom_ids=push_contact_ids,
        planned_contact_robot_geom_ids=push_contact_ids,
        stop_on_planned_contact=True,
        planned_contact_position=planned_contact_position,
        planned_contact_position_tolerance=float(
            getattr(
                cfg,
                "CLUTTER_PUSH_PLANNED_CONTACT_POSITION_TOLERANCE",
                0.012,
            )
        ),
        max_tolerated_penetration=float(
            getattr(cfg, "CLUTTER_APPROACH_BLOCKER_CONTACT_TOLERANCE", 0.0)
        ),
        effort_monitor=effort_monitor,
        learn_effort_baseline=True,
        stop_site_name=plan.contact_site,
        phase="approach",
        viewer=viewer,
        overlay=telemetry_overlay,
        telemetry=telemetry,
        max_path_tracking_error=float(
            getattr(cfg, "CLUTTER_PUSH_APPROACH_PATH_TRACKING_MAX", 0.001)
        ),
        path_tracking_wait_limit=int(
            getattr(
                cfg,
                "CLUTTER_PUSH_APPROACH_PATH_TRACKING_WAIT_STEPS",
                250,
            )
        ),
        relax_tracking_error=bool(
            getattr(
                cfg,
                "CLUTTER_PUSH_APPROACH_RELAX_TRACKING_ERROR",
                True,
            )
        ),
    )
    phase_finished("approach", approach_started_at, approach)
    if approach["status"] != "ok":
        measured_retrace = (
            telemetry.reversed_robot_joint_history("approach")
            if bool(
                getattr(
                    cfg,
                    "CLUTTER_PUSH_RETRACE_APPROACH_ON_INTERRUPT",
                    False,
                )
            )
            else ()
        )
        recovery_waypoints = (
            [*measured_retrace, np.asarray(eval_shapes.HOME, dtype=float)]
            if len(measured_retrace) >= 2
            else [*reversed(transit_waypoints), eval_shapes.HOME]
        )
        recovery, safe_retreat_complete = recover_after_interrupt(
            recovery_waypoints,
            approach,
            path_mode=(
                "measured_approach_retrace"
                if len(measured_retrace) >= 2
                else "planned_fallback"
            ),
        )
        telemetry.set_outcome(approach)
        return _push_result(
            plan,
            telemetry,
            errors,
            status=approach["status"],
            stop_reason=approach.get(
                "stop_reason",
                approach.get("status", "approach_failed"),
            ),
            force=float(approach["force"]),
            approach_force=float(approach["force"]),
            push_force=0.0,
            contacts=approach["contacts"],
            extra={
                "offline_safety_contacts": approach.get(
                    "offline_safety_contacts",
                    [],
                ),
                "geometry_snapshot": approach.get("geometry_snapshot"),
                "safety_phase": approach.get("safety_phase"),
                "path_tracking_peak": approach.get(
                    "path_tracking_peak",
                    0.0,
                ),
                "path_tracking_wait_steps": approach.get(
                    "path_tracking_wait_steps",
                    0,
                ),
                "retreat_status": recovery.get("status", "not_run"),
                "recovery_path_mode": recovery.get(
                    "recovery_path_mode",
                    "not_run",
                ),
                "recovery_waypoint_count": recovery.get(
                    "recovery_waypoint_count",
                    0,
                ),
                "recovery_ctrl_synchronized": recovery.get(
                    "recovery_ctrl_synchronized",
                    False,
                ),
                "recovery_ctrl_qpos_gap_before": recovery.get(
                    "recovery_ctrl_qpos_gap_before",
                    0.0,
                ),
                "safe_retreat_complete": safe_retreat_complete,
                "rescan_required": safe_retreat_complete,
                "effort_residual_peak": effort_monitor.residual_peak,
                "effort_baseline_samples": len(effort_monitor.states),
            },
        )

    approach_contact_transition = bool(
        approach.get("stop_reason") == "planned_contact_transition"
        and approach.get("planned_contact_confirmed", False)
    )
    # If the planned pusher already reached the blocker during approach, the
    # measured joints define the physical contact state. Chasing the old IK
    # contact waypoint would command the root through the blocker and create a
    # force spike. Otherwise retain the original explicit contact waypoint.
    # 若计划推面在接近阶段已经碰到障碍，实测关节状态就是物理接触起点。
    # 继续追赶旧 IK 接触路点会命令爪根穿过障碍并造成力峰；没有提前接触时
    # 则仍使用原来的显式接触路点。
    precontact_waypoint = (
        np.asarray(data.qpos[:6], dtype=np.float64).copy()
        if approach_contact_transition
        else q_contact
    )
    precontact_started_at = phase_started("precontact", 1)
    precontact = run_joint_path(
        mujoco,
        model,
        data,
        [precontact_waypoint],
        blocker_geom_id,
        hold=int(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_MAX_HOLD", 200)),
        track_effort=True,
        step_size=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_STEP", 0.001)),
        guard_geom_ids=guard_ids,
        # The contact waypoint may already touch the selected blocker.  Permit
        # only the planned pusher surface against that blocker; passive
        # blockers, target geometry, pads, and all other robot geoms remain
        # guarded. / 接触路点可能已经触到选定障碍。这里只允许计划推面与该
        # 障碍接触；被动障碍、目标、垫片及其它机器人几何仍受严格保护。
        # The selected pusher touching the selected blocker is the expected
        # transition into contact for every contact mode. Other robot parts and
        # every other object remain guarded.
        # 无论使用爪根还是爪尖，计划推面与当前障碍接触都是进入
        # 接触阶段的预期转换；其他机器人部件和其他物体仍受硬守卫。
        allowed_contact_geom_ids={int(blocker_geom_id)},
        allowed_robot_contact_geom_ids=push_contact_ids,
        tolerated_contact_geom_ids=(
            {int(blocker_geom_id)}
            if adjacent_group_push or wrist_graze_ids or precontact_root_graze_ids
            else None
        ),
        tolerated_robot_contact_geom_ids=(
            (wrist_graze_ids | precontact_root_graze_ids)
            if wrist_graze_ids or precontact_root_graze_ids
            else None
        ),
        tolerated_robot_contact_penetrations=precontact_robot_tolerances,
        max_tolerated_penetration=(
            legacy_root_graze_tolerance
            if adjacent_group_push
            else wrist_graze_tolerance
        ),
        # Precontact owns only the guarded descent to ``q_contact``. The final
        # push endpoint belongs to the following push phase; applying it here
        # can stop a five-DOF overhead descent when the root site swings across
        # that XY projection before reaching the contact posture.
        # 预接触阶段只负责受守卫地下降到 ``q_contact``。最终推动终点属于下一
        # 阶段；若在这里复用，五自由度机械臂从上方转腕下降时，爪根 site
        # 可能暂时越过该 XY 投影并被误判为“已经推到终点”。
        stop_direction=None,
        stop_projection=None,
        stop_site_name=plan.contact_site,
        initial_advance=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_ADVANCE", 0.03)),
        min_advance=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_MIN_ADVANCE", 0.02)),
        max_advance=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_ADVANCE", 0.03)),
        force_abort_threshold=float(
            cfg.ADJACENT_GROUP_PUSH_FORCE_ABORT_THRESHOLD
            if adjacent_group_push
            else cfg.CLUTTER_FORCE_ABORT_THRESH
        ),
        effort_abort_residual=float(cfg.CLUTTER_PUSH_EFFORT_ABORT_RESIDUAL),
        effort_monitor=effort_monitor,
        learn_effort_baseline=True,
        effort_feedback=True,
        planned_contact_robot_geom_ids=push_contact_ids,
        contact_projection=None,
        settle_tracking_max=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_TRACKING_MAX", 0.003)),
        settle_samples=int(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_SETTLE_SAMPLES", 8)),
        phase="precontact",
        viewer=viewer,
        overlay=telemetry_overlay,
        telemetry=telemetry,
    )
    phase_finished("precontact", precontact_started_at, precontact)
    if precontact["status"] != "ok":
        measured_retrace = (
            telemetry.reversed_robot_joint_history(
                "precontact",
                "approach",
            )
            if bool(
                getattr(
                    cfg,
                    "CLUTTER_PUSH_RETRACE_APPROACH_ON_INTERRUPT",
                    False,
                )
            )
            else ()
        )
        recovery_waypoints = (
            [*measured_retrace, np.asarray(eval_shapes.HOME, dtype=float)]
            if len(measured_retrace) >= 2
            else [q_pre, q_above, *reversed(transit_waypoints), eval_shapes.HOME]
        )
        recovery, safe_retreat_complete = recover_after_interrupt(
            recovery_waypoints,
            precontact,
            path_mode=(
                "measured_precontact_approach_retrace"
                if len(measured_retrace) >= 2
                else "planned_fallback"
            ),
        )
        telemetry.set_outcome(precontact)
        return _push_result(
            plan,
            telemetry,
            errors,
            status=precontact["status"],
            stop_reason=precontact.get(
                "stop_reason",
                precontact.get("status", "precontact_failed"),
            ),
            force=max(float(approach["force"]), float(precontact["force"])),
            approach_force=float(approach["force"]),
            push_force=0.0,
            contacts=precontact["contacts"],
            extra={
                "precontact_force": float(precontact["force"]),
                "approach_contact_transition": approach_contact_transition,
                "approach_stop_reason": approach.get("stop_reason"),
                "precontact_tracking_l2": precontact.get("tracking_l2"),
                "precontact_tracking_max": precontact.get("tracking_max"),
                "precontact_tracking_joint_index": precontact.get(
                    "tracking_joint_index"
                ),
                "precontact_tracking_errors": precontact.get(
                    "tracking_errors"
                ),
                "precontact_target_q": precontact.get("tracking_target_q"),
                "precontact_actual_q": precontact.get("tracking_actual_q"),
                "precontact_actuator_force": precontact.get(
                    "tracking_actuator_force"
                ),
                "offline_safety_contacts": precontact.get(
                    "offline_safety_contacts",
                    [],
                ),
                "geometry_snapshot": precontact.get("geometry_snapshot"),
                "safety_phase": precontact.get("safety_phase"),
                "retreat_status": recovery.get("status", "not_run"),
                "recovery_path_mode": recovery.get(
                    "recovery_path_mode",
                    "not_run",
                ),
                "recovery_waypoint_count": recovery.get(
                    "recovery_waypoint_count",
                    0,
                ),
                "recovery_ctrl_synchronized": recovery.get(
                    "recovery_ctrl_synchronized",
                    False,
                ),
                "recovery_ctrl_qpos_gap_before": recovery.get(
                    "recovery_ctrl_qpos_gap_before",
                    0.0,
                ),
                "safe_retreat_complete": safe_retreat_complete,
                "rescan_required": safe_retreat_complete,
                "effort_residual_peak": effort_monitor.residual_peak,
                "effort_baseline_samples": len(effort_monitor.states),
            },
        )

    contact_face_gap = float(
        getattr(cfg, "CLUTTER_PUSH_PRECONTACT_FACE_GAP", 0.008)
    )
    contact_deadline_margin = float(
        max(
            getattr(
                cfg,
                "ADJACENT_GROUP_PUSH_CONTACT_DEADLINE_MARGIN",
                0.002,
            ),
            bounded_lag_low_resistance_progress(plan.lag_bound),
        )
    )
    push_started_at = phase_started("push", len(q_push_waypoints))
    push = run_joint_path(
        mujoco,
        model,
        data,
        q_push_waypoints,
        blocker_geom_id,
        hold=140,
        track_effort=True,
        step_size=cfg.CLUTTER_PUSH_STEP,
        guard_geom_ids=guard_ids,
        allowed_contact_geom_ids={int(blocker_geom_id)},
        allowed_robot_contact_geom_ids=postcontact_allowed_robot_ids,
        # The selected root face and configured post-contact root/pad proxies
        # may touch this blocker. Every other robot geom/object remains guarded.
        # 接触后，选定根部推面及配置允许的根部/夹垫代理可接触当前障碍；其它
        # 机器人几何和所有其它物体仍受严格保护。
        tolerated_contact_geom_ids={int(blocker_geom_id)},
        tolerated_robot_contact_geom_ids=(
            postcontact_tolerated_robot_ids or None
        ),
        tolerated_robot_contact_penetrations=wrist_graze_penetrations,
        max_tolerated_penetration=shove_graze_tolerance,
        stop_direction=plan.direction,
        stop_projection=plan.stop_projection,
        stop_site_name=plan.contact_site,
        initial_advance=float(
            motion_profile.start_advance
        ),
        min_advance=float(
            motion_profile.minimum_advance
        ),
        contact_advance=float(
            motion_profile.contact_advance
        ),
        contact_ramp_distance=float(motion_profile.contact_ramp_distance),
        effort_loading_ratio=float(motion_profile.loading_ratio),
        effort_loading_delta=float(motion_profile.loading_delta),
        effort_release_ratio=float(motion_profile.release_ratio),
        loading_relax_blend=float(motion_profile.loading_relax_blend),
        force_abort_threshold=float(
            cfg.ADJACENT_GROUP_PUSH_FORCE_ABORT_THRESHOLD
            if adjacent_group_push
            else cfg.CLUTTER_FORCE_ABORT_THRESH
        ),
        startup_force_guard=bool(
            getattr(cfg, "CLUTTER_PUSH_STARTUP_FORCE_GUARD_ENABLED", True)
        ),
        startup_force_limit=float(
            getattr(cfg, "CLUTTER_PUSH_STARTUP_FORCE_LIMIT", 30.0)
        ),
        startup_motion_window=float(
            getattr(cfg, "CLUTTER_PUSH_STARTUP_MOTION_WINDOW", 0.003)
        ),
        effort_abort_residual=float(
            cfg.ADJACENT_GROUP_PUSH_EFFORT_ABORT_RESIDUAL
            if adjacent_group_push
            else cfg.CLUTTER_PUSH_EFFORT_ABORT_RESIDUAL
        ),
        effort_monitor=effort_monitor,
        effort_feedback=True,
        planned_contact_robot_geom_ids=push_contact_ids,
        # This set is deliberately separate from the declared pad pusher.
        # The controller accepts it only with confirmed selected-blocker motion.
        # 该集合不冒充声明的夹垫推面；执行器只有在当前障碍已确认移动时
        # 才允许它作为辅助接触完成确认。
        auxiliary_contact_robot_geom_ids=auxiliary_root_contact_ids,
        terminal_force_taper=True,
        terminal_taper_distance=float(motion_profile.terminal_taper_distance),
        max_path_tracking_error=float(
            getattr(cfg, "CLUTTER_PUSH_CONTACT_PATH_TRACKING_MAX", 0.001)
        ),
        confirmed_contact_path_tracking_error=float(
            getattr(
                cfg,
                "CLUTTER_PUSH_CONFIRMED_CONTACT_PATH_TRACKING_MAX",
                0.003,
            )
        ),
        path_tracking_wait_limit=int(
            getattr(cfg, "CLUTTER_PUSH_CONTACT_PATH_TRACKING_WAIT_STEPS", 250)
        ),
        max_tcp_speed=float(
            getattr(cfg, "CLUTTER_PUSH_CONTACT_TCP_SPEED_LIMIT", 0.020)
        ),
        max_tcp_acceleration=float(
            getattr(cfg, "CLUTTER_PUSH_CONTACT_TCP_ACCEL_LIMIT", 0.0)
        ),
        tcp_speed_limit_distance=float(
            getattr(cfg, "CLUTTER_PUSH_CONTACT_SPEED_LIMIT_DISTANCE", 0.015)
        ),
        synchronize_start=bool(
            getattr(cfg, "CLUTTER_PUSH_SYNC_CTRL_BEFORE_CONTACT", True)
        ),
        relax_tracking_error=bool(
            getattr(cfg, "CLUTTER_PUSH_RELAX_TRACKING_ERROR", True)
        ),
        contact_projection=float(
            np.dot(plan.contact, plan.direction)
            + contact_face_gap
        ),
        motion_confirmation_distance=plan.lag_bound,
        require_planned_contact=(
            bool(getattr(cfg, "CLUTTER_PUSH_REQUIRE_OBSERVED_LOADING", True))
            or plan.contact_mode == "fixed_root"
        ),
        required_contact_projection=(
            float(
                np.dot(plan.contact, plan.direction)
                + contact_face_gap
                + contact_deadline_margin
            )
            if (
                bool(getattr(cfg, "CLUTTER_PUSH_REQUIRE_OBSERVED_LOADING", True))
                or plan.contact_mode == "fixed_root"
            )
            else None
        ),
        required_contact_advance=(
            contact_face_gap + contact_deadline_margin
            if (
                bool(getattr(cfg, "CLUTTER_PUSH_REQUIRE_OBSERVED_LOADING", True))
                or plan.contact_mode == "fixed_root"
            )
            else None
        ),
        phase="push",
        viewer=viewer,
        overlay=telemetry_overlay,
        telemetry=telemetry,
    )
    phase_finished("push", push_started_at, push)
    fmax = max(float(approach["force"]), float(precontact["force"]), float(push["force"]))
    telemetry.set_outcome(push)
    # A moved blocker invalidates the pre-push free-space assumption. Every
    # successful push must first leave its verified contact corridor, prove
    # release, and only then retreat through the high transit corridor.
    # This prevents a direct end-pose-to-HOME interpolation from sweeping the
    # freshly moved blocker sideways.  The feature can be restored from the
    # pre-change backup documented in backups/smooth_push_executor_*.
    # 障碍移动后，推动前的自由空间假设已经失效。每次推动都要先沿已验证的
    # 接触走廊卸载，确认脱离后再经高位通道回撤。这可避免从推动终点
    # 直接插值到 HOME 时将刚移动的障碍横向扫走。回退方法记录在对应备份目录。
    endpoint_local_unload = bool(endpoint_unload_waypoints)
    unload_path = (
        endpoint_unload_waypoints
        if endpoint_local_unload
        else [q_contact, q_pre]
    )
    retreat_waypoints = (
        [*reversed(transit_waypoints), eval_shapes.HOME]
        if endpoint_local_unload
        else [q_above, *reversed(transit_waypoints), eval_shapes.HOME]
    )
    # Normal retreat begins only after endpoint unload has proved that the
    # robot is no longer touching a guarded object. Keep that contract explicit
    # at the controller boundary instead of relying on permissive-looking
    # defaults that future refactors could change.
    # 普通回撤只能在终点卸力已确认机器人与受保护物体脱离后开始。
    # 在控制器边界显式传入零容忍规则，避免后续重构改变默认值时意外放宽。
    retreat_allowed_contact_ids = None
    retreat_allowed_robot_ids = None
    retreat_tolerated_contact_ids = None
    retreat_tolerated_robot_ids = None
    retreat_tolerance = 0.0
    push_interrupted = push.get("status") != "ok"
    interrupt_endpoint_local_unload = use_endpoint_local_unload_after_interrupt(
        push,
        endpoint_waypoints_available=endpoint_local_unload,
        max_terminal_error=float(
            getattr(
                cfg,
                "CLUTTER_PUSH_INTERRUPT_ENDPOINT_UNLOAD_MAX_TCP_ERROR",
                0.008,
            )
        ),
    )
    interruption_requires_rescan = push_interrupted
    post_push_recovery_mode = (
        "interrupted_endpoint_local_unload"
        if interrupt_endpoint_local_unload
        else "normal_endpoint_unload"
    )
    interrupted_unload_waypoint_count = 0
    unload_force_threshold = float(
        cfg.ADJACENT_GROUP_PUSH_FORCE_ABORT_THRESHOLD
        if adjacent_group_push
        else cfg.CLUTTER_FORCE_ABORT_THRESH
    )
    unload_effort_threshold = float(
        cfg.ADJACENT_GROUP_PUSH_EFFORT_ABORT_RESIDUAL
        if adjacent_group_push
        else cfg.CLUTTER_PUSH_EFFORT_ABORT_RESIDUAL
    )

    if push_interrupted and not interrupt_endpoint_local_unload and bool(
        getattr(cfg, "CLUTTER_PUSH_RETRACE_PUSH_ON_INTERRUPT", True)
    ):
        # A short push must not reverse all measured push states: doing so can
        # undo useful blocker motion. Starting at measured joints, reverse only
        # until every selected-blocker pusher/root contact has stayed absent for
        # several steps. The remaining recovery then uses contact-free
        # precontact/approach history.
        # 推动中断时不能倒放全部推动历史，否则会撤销已经获得的
        # 障碍位移。从实测关节开始，只反向到当前障碍与推力部件/
        # 辅助爻根的接触连续数帧消失；之后才进入无接触回撤。
        measured_unload_path = telemetry.reversed_robot_joint_history("push")
        interrupted_unload_waypoint_count = len(measured_unload_path)
        unload = run_group_push_unload(
            mujoco,
            model,
            data,
            measured_unload_path,
            blocker_geom_id,
            guard_ids,
            push_contact_ids,
            forbidden_push_contact_ids,
            effort_monitor,
            force_abort_threshold=unload_force_threshold,
            effort_abort_residual=unload_effort_threshold,
            viewer=viewer,
            overlay=telemetry_overlay,
            telemetry=telemetry,
            stop_when_selected_contact_released=True,
        )
        contact_free_retrace = telemetry.reversed_robot_joint_history(
            "precontact",
            "approach",
        )
        if unload.get("status") in {"ok", "not_required"}:
            recovery_waypoints = [
                *contact_free_retrace,
                np.asarray(eval_shapes.HOME, dtype=float),
            ]
            recovery_mode = "measured_release_then_free_retrace"
            recovery_contact_allowed = False
        else:
            measured_fallback = telemetry.reversed_robot_joint_history(
                "push",
                "precontact",
                "approach",
            )
            recovery_waypoints = [
                *measured_fallback,
                np.asarray(eval_shapes.HOME, dtype=float),
            ]
            recovery_mode = "measured_full_retrace_after_release_failure"
            recovery_contact_allowed = True
        retreat, safe_retreat_complete = recover_after_interrupt(
            recovery_waypoints,
            push,
            path_mode=recovery_mode,
            allow_selected_blocker_contact=recovery_contact_allowed,
        )
        post_push_recovery_mode = str(
            retreat.get("recovery_path_mode", "push_interrupt_recovery")
        )
    else:
        unload = run_group_push_unload(
            mujoco,
            model,
            data,
            unload_path,
            blocker_geom_id,
            guard_ids,
            push_contact_ids,
            forbidden_push_contact_ids,
            effort_monitor,
            force_abort_threshold=unload_force_threshold,
            effort_abort_residual=unload_effort_threshold,
            viewer=viewer,
            overlay=telemetry_overlay,
            telemetry=telemetry,
        )
        if unload["status"] in {"ok", "not_required"}:
            retreat = run_joint_path(
                mujoco,
                model,
                data,
                retreat_waypoints,
                blocker_geom_id,
                hold=30,
                step_size=float(
                    getattr(cfg, "CLUTTER_PUSH_PRECONTACT_STEP", 0.001)
                ),
                guard_geom_ids=guard_ids,
                allowed_contact_geom_ids=retreat_allowed_contact_ids,
                allowed_robot_contact_geom_ids=retreat_allowed_robot_ids,
                tolerated_contact_geom_ids=retreat_tolerated_contact_ids,
                tolerated_robot_contact_geom_ids=retreat_tolerated_robot_ids,
                max_tolerated_penetration=retreat_tolerance,
                phase="retreat",
                viewer=viewer,
                overlay=telemetry_overlay,
                telemetry=telemetry,
            )
            safe_retreat_complete = retreat.get("status") == "ok"
        else:
            # An unload failure is already an interrupted physical action. Keep
            # its failure status, but continue through the verified outward path
            # with recovery semantics so a completed HOME return can authorize a
            # fresh RGB-D scan.
            # 卸力失败已经属于物理动作中断。保留失败状态，但改用回撤
            # 语义继续沿已验证的向外路径返回 HOME；只有成功返回后才授权重扫。
            interruption_requires_rescan = True
            recovery_waypoints = [*unload_path, *retreat_waypoints]
            retreat, safe_retreat_complete = recover_after_interrupt(
                recovery_waypoints,
                unload,
                path_mode="continue_verified_unload",
            )
            post_push_recovery_mode = str(
                retreat.get("recovery_path_mode", "failed_unload_recovery")
            )

    fmax = max(fmax, float(unload.get("force", 0.0)), float(retreat.get("force", 0.0)))
    telemetry.mark_contact_recovery(safe_retreat_complete)
    final = push
    if unload["status"] not in {"ok", "not_required"}:
        final = {
            **push,
            "status": unload["status"],
            "contacts": unload.get("contacts", []),
            "stop_reason": "guarded_unload_failed",
            "unload_status": unload["status"],
            "retreat_status": retreat.get("status", "not_run"),
        }
    elif retreat["status"] != "ok":
        final = {
            **push,
            "status": retreat["status"],
            "contacts": retreat.get("contacts", []),
            "stop_reason": "guarded_retreat_failed",
            "retreat_status": retreat["status"],
        }
    telemetry.set_outcome(final)
    return _push_result(
        plan,
        telemetry,
        errors,
        status=final["status"],
        stop_reason=final.get(
            "stop_reason",
            final.get("status", "push_failed"),
        ),
        force=fmax,
        approach_force=float(approach["force"]),
        push_force=float(push["force"]),
        contacts=final["contacts"],
        extra={
            "incremental": plan.incremental,
            "clearance_gap_before": plan.clearance_gap_before,
            "clearance_gap_after": plan.clearance_gap_after,
            "workspace_radius": plan.workspace_radius,
            "workspace_planning_radius": plan.workspace_planning_radius,
            "workspace_distance_before": plan.workspace_distance_before,
            "workspace_distance_after": plan.workspace_distance_after,
            "workspace_required_travel": plan.workspace_required_travel,
            "lag_bound": plan.lag_bound,
            "lag_mode": plan.lag_mode,
            "precontact_force": float(precontact["force"]),
            "approach_contact_transition": approach_contact_transition,
            "approach_stop_reason": approach.get("stop_reason"),
            "stopped_early": bool(push.get("stopped_early", False)),
            "motion_state": push.get("motion_state", "unobserved"),
            "blocker_started_moving": bool(telemetry.blocker_started_moving),
            "effort_baseline": push.get("effort_baseline"),
            "effort_peak": push.get("effort_peak"),
            "contact_effort_rise": push.get("contact_effort_rise"),
            "effort_residual_peak": float(
                push.get("effort_residual_peak", 0.0) or 0.0
            ),
            "episode_effort_residual_peak": effort_monitor.residual_peak,
            "effort_baseline_samples": len(effort_monitor.states),
            "sliding_effort_estimate": push.get("sliding_effort_estimate"),
            "terminal_effort_target": push.get("terminal_effort_target"),
            "terminal_effort_final": push.get("terminal_effort_final"),
            "terminal_release_steps": push.get("terminal_release_steps", 0),
            "terminal_position_error": push.get("terminal_position_error"),
            "command_target_error": push.get("command_target_error"),
            "endpoint_loop_steps": push.get("endpoint_loop_steps", 0),
            "endpoint_no_progress_steps": push.get(
                "endpoint_no_progress_steps",
                0,
            ),
            "termination_source": push.get("termination_source"),
            "push_leverage_ratio": float(motion_profile.leverage_ratio),
            "push_motion_risk": float(motion_profile.risk),
            "push_start_advance": float(motion_profile.start_advance),
            "push_minimum_advance": float(motion_profile.minimum_advance),
            "push_contact_advance": float(motion_profile.contact_advance),
            "push_contact_ramp_distance": float(
                motion_profile.contact_ramp_distance
            ),
            "push_terminal_taper_distance": float(
                motion_profile.terminal_taper_distance
            ),
            "push_loading_ratio": float(motion_profile.loading_ratio),
            "push_loading_delta": float(motion_profile.loading_delta),
            "push_release_ratio": float(motion_profile.release_ratio),
            "push_loading_relax_blend": float(
                motion_profile.loading_relax_blend
            ),
            "planned_contact_confirmed": bool(
                push.get(
                    "planned_contact_confirmed",
                    plan.contact_mode != "fixed_root",
                )
            ),
            "planned_contact_confirmation_source": push.get(
                "planned_contact_confirmation_source"
            ),
            "auxiliary_contact_robot_geoms": sorted(
                model.geom(geom_id).name
                for geom_id in auxiliary_root_contact_ids
            ),
            "geometry_snapshot": push.get("geometry_snapshot"),
            "startup_force_guard_enabled": bool(
                getattr(cfg, "CLUTTER_PUSH_STARTUP_FORCE_GUARD_ENABLED", True)
            ),
            "startup_force_limit": float(
                push.get(
                    "startup_force_limit",
                    getattr(cfg, "CLUTTER_PUSH_STARTUP_FORCE_LIMIT", 30.0),
                )
            ),
            "startup_motion_window": float(
                push.get(
                    "startup_motion_window",
                    getattr(cfg, "CLUTTER_PUSH_STARTUP_MOTION_WINDOW", 0.003),
                )
            ),
            "startup_force_at_trigger": push.get("startup_force_at_trigger"),
            "startup_motion_at_trigger": push.get("startup_motion_at_trigger"),
            "startup_pusher_advance_at_trigger": push.get(
                "startup_pusher_advance_at_trigger"
            ),
            "startup_trigger_sim_time": push.get("startup_trigger_sim_time"),
            "unload_status": unload.get("status", "unknown"),
            "unload_force_abort_threshold": float(
                cfg.ADJACENT_GROUP_PUSH_FORCE_ABORT_THRESHOLD
                if adjacent_group_push
                else cfg.CLUTTER_FORCE_ABORT_THRESH
            ),
            "unload_effort_abort_residual": float(
                cfg.ADJACENT_GROUP_PUSH_EFFORT_ABORT_RESIDUAL
                if adjacent_group_push
                else cfg.CLUTTER_PUSH_EFFORT_ABORT_RESIDUAL
            ),
            "unload_release_confirmed": bool(
                unload.get("release_confirmed", False)
            ),
            "unload_path_mode": (
                "interrupted_endpoint_local"
                if interrupt_endpoint_local_unload
                else "measured_state_contact_release"
                if push_interrupted
                and bool(
                    getattr(cfg, "CLUTTER_PUSH_RETRACE_PUSH_ON_INTERRUPT", True)
                )
                else "endpoint_local"
                if endpoint_unload_waypoints
                else "legacy_contact_pre"
                if adjacent_group_push
                else "single_contact_pre"
            ),
            "unload_waypoints": (
                len(endpoint_unload_waypoints)
                if interrupt_endpoint_local_unload
                else interrupted_unload_waypoint_count
                if push_interrupted
                and bool(
                    getattr(cfg, "CLUTTER_PUSH_RETRACE_PUSH_ON_INTERRUPT", True)
                )
                else len(endpoint_unload_waypoints)
                if endpoint_unload_waypoints
                else 2
            ),
            "endpoint_unload_waypoint_errors": list(endpoint_unload_errors),
            "retreat_status": retreat.get("status", "unknown"),
            "post_push_recovery_mode": post_push_recovery_mode,
            "recovery_path_mode": retreat.get("recovery_path_mode", "not_run"),
            "recovery_waypoint_count": retreat.get("recovery_waypoint_count", 0),
            "safe_retreat_complete": safe_retreat_complete,
            "rescan_required": bool(
                interruption_requires_rescan and safe_retreat_complete
            ),
            "safety_phase": push.get("safety_phase"),
            "offline_safety_contacts": push.get(
                "offline_safety_contacts",
                [],
            ),
        },
    )


def execute_push_plan(
    mujoco,
    model,
    data,
    plan: PushPlan,
    blocker_geom_id: int,
    viewer=None,
    overlay=None,
    telemetry_callback=None,
    effort_reference: StateConditionedEffortMonitor | None = None,
) -> dict[str, object]:
    """Execute a push while keeping nonphysical pad proxies action-local.

    Inputs and output match :func:`_execute_push_plan_impl`. For a fixed-root
    action only, the two pad localization proxies have their MuJoCo contact
    masks set to zero. A ``finally`` block restores every original mask even
    after a guarded early return or exception.

    输入输出与 :func:`_execute_push_plan_impl` 一致。只在根部推动期间暂停
    两个夹垫定位代理的 MuJoCo 接触；即使安全早停或抛出异常，
    ``finally`` 也会恢复原始接触掩码。
    """

    suspend_pad_proxies = bool(
        str(plan.contact_mode) == "fixed_root"
        and getattr(
            cfg,
            "CLUTTER_PUSH_FIXED_ROOT_PAD_PROXIES_NONPHYSICAL",
            False,
        )
    )
    saved_masks: list[tuple[int, int, int]] = []
    if suspend_pad_proxies:
        for geom_id in range(model.ngeom):
            if model.geom(geom_id).name not in {"fixed_pad_col", "moving_pad_col"}:
                continue
            saved_masks.append(
                (
                    int(geom_id),
                    int(model.geom_contype[geom_id]),
                    int(model.geom_conaffinity[geom_id]),
                )
            )
            model.geom_contype[geom_id] = 0
            model.geom_conaffinity[geom_id] = 0
        mujoco.mj_forward(model, data)
    try:
        return _execute_push_plan_impl(
            mujoco,
            model,
            data,
            plan,
            blocker_geom_id,
            viewer=viewer,
            overlay=overlay,
            telemetry_callback=telemetry_callback,
            effort_reference=effort_reference,
        )
    finally:
        for geom_id, contype, conaffinity in saved_masks:
            model.geom_contype[geom_id] = contype
            model.geom_conaffinity[geom_id] = conaffinity
        if saved_masks:
            mujoco.mj_forward(model, data)
