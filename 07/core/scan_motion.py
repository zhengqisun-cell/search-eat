"""Measured-joint execution for collision-checked wrist-camera routes.

Inputs / 输入:
    MuJoCo robot state, one collision-checked joint target, an execution-time
    contact guard, and optional viewer/overlay callbacks.

Outputs / 输出:
    ``ScanMotionResult`` with completion state, guard contacts, tracking
    telemetry, and measured-history recovery status.

The module reads only robot joint state during trajectory tracking. Contact
truth is consumed solely by the supplied safety guard and never changes NBV
candidate generation or scoring.

本模块在轨迹跟踪时只读取机器人关节状态。接触真值仅由外部安全守卫
用于中止执行，不参与 NBV 候选生成或评分。
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Iterable

import numpy as np

import config as cfg


@dataclass(frozen=True)
class ScanMotionResult:
    """Describe one tracked scan move and any automatic measured retrace.

    English contract:
        The immutable result distinguishes completion, contact, tracking
        timeout, and viewer closure while exposing bounded telemetry only.

    中文契约：
        不可变结果明确区分完成、接触、跟踪超时和查看器关闭，并只对外
        暴露有界的审计数据。
    """

    completed: bool
    reason: str
    contacts: tuple[str, ...] = ()
    command_samples: int = 0
    wait_steps: int = 0
    measured_samples: int = 0
    peak_tracking_error: float = 0.0
    start_ctrl_qpos_gap: float = 0.0
    interpolation_step: float = 0.0
    interpolation_targets: int = 0
    lead_limited_steps: int = 0
    speed_profile: str = "guarded"
    tracking_limit: float = 0.0
    recovery_attempted: bool = False
    recovery_completed: bool = False
    recovery_reason: str = "not_needed"

    def to_log(self) -> dict[str, object]:
        """Return compact JSON-safe fields for stage and result logs.

        输入为当前结果；输出为适合阶段日志和 JSON 的紧凑字段；无副作用。
        """

        return {
            "motion_completed": bool(self.completed),
            "motion_reason": self.reason,
            "tracking_peak": float(self.peak_tracking_error),
            "tracking_wait_steps": int(self.wait_steps),
            "command_samples": int(self.command_samples),
            "measured_samples": int(self.measured_samples),
            "start_ctrl_qpos_gap": float(self.start_ctrl_qpos_gap),
            "interpolation_step": float(self.interpolation_step),
            "interpolation_targets": int(self.interpolation_targets),
            "lead_limited_steps": int(self.lead_limited_steps),
            "speed_profile": self.speed_profile,
            "tracking_limit": float(self.tracking_limit),
            "recovery_attempted": bool(self.recovery_attempted),
            "recovery_completed": bool(self.recovery_completed),
            "recovery_reason": self.recovery_reason,
        }


@dataclass
class _MotionAccumulator:
    """Collect mutable telemetry while a tracked route is executing.

    英文：输入为执行中的采样值，输出为累计计数和峰值，仅在模块内部修改。
    中文：收集跟踪等待、指令数和实测历史的内部可变状态。
    """

    command_samples: int = 0
    wait_steps: int = 0
    lead_limited_steps: int = 0
    peak_tracking_error: float = 0.0
    history: list[np.ndarray] | None = None


def _normalise_guard_result(value: object) -> tuple[str, ...]:
    """Convert a truthy guard result into stable contact strings.

    English: input is an arbitrary guard return value; output is a tuple of
    strings; no state is changed.
    中文：输入任意守卫返回值，输出稳定的接触字符串元组，无副作用。
    """

    if not value:
        return ()
    if isinstance(value, str):
        return (value,)
    try:
        return tuple(str(item) for item in value)  # type: ignore[arg-type]
    except TypeError:
        return (str(value),)


def candidate_family_name(name: str) -> str:
    """Return the stable planner name for an executable safe-prefix variant.

    English: strips only the generated ``__safe_prefix_NN`` execution suffix;
    all other names are returned unchanged. This lets a runtime failure suppress
    the planner candidate family that produced it.
    中文：仅移除执行期生成的 ``__safe_prefix_NN`` 后缀，其他名称不变，
    使运行失败能够禁用产生它的基础规划候选。
    """

    return str(name).split("__safe_prefix_", 1)[0]


def _tracking_peak(data, arm_dofs: int = 5) -> float:
    """Return the maximum command-to-measured arm-joint error.

    English: reads controller and measured joints and returns radians without
    changing simulation state.
    中文：读取控制指令与实测关节，返回最大弧度误差，不修改仿真。
    """

    count = max(min(int(arm_dofs), len(data.ctrl), len(data.qpos)), 0)
    if count == 0:
        return 0.0
    return float(
        np.max(
            np.abs(
                np.asarray(data.ctrl[:count], dtype=np.float64)
                - np.asarray(data.qpos[:count], dtype=np.float64)
            ),
            initial=0.0,
        )
    )


def _limit_command_lead(
    measured: np.ndarray,
    desired: np.ndarray,
    maximum: float,
    arm_dofs: int = 5,
) -> np.ndarray:
    """Bound one command's lead over measured arm joints.

    English: returns a copied command with infinity-norm arm lead no greater
    than ``maximum``; gripper commands are unchanged.
    中文：返回指令副本，机械臂关节相对实测值的最大超前量不超过
    ``maximum``，夹爪指令不变。
    """

    limited = np.asarray(desired, dtype=np.float64).copy()
    count = max(min(int(arm_dofs), len(limited), len(measured)), 0)
    if count == 0:
        return limited
    delta = limited[:count] - np.asarray(measured[:count], dtype=np.float64)
    peak = float(np.max(np.abs(delta), initial=0.0))
    bound = max(float(maximum), 0.0)
    if peak > bound:
        if bound <= 0.0:
            limited[:count] = measured[:count]
        else:
            limited[:count] = measured[:count] + delta * (bound / peak)
    return limited


def _adaptive_interpolation_step(
    joint_distance: float,
    requested_step: float,
) -> float:
    """Choose sparse path targets while preserving the measured lead limit.

    English contract:
        Inputs are the maximum joint travel of one straight segment and the
        caller's minimum interpolation step. Short, medium and long moves use
        at least 1, 3 and 5 mrad respectively. This function changes only the
        number of internal targets; ``_limit_command_lead`` still bounds every
        issued command, so execution cannot jump between sparse targets.

    中文契约：
        输入一段直线关节运动的最大行程和调用者要求的最小
        插值步长。短、中、长行程分别至少使用 1、3、5 毫弧度。
        本函数只减少内部目标数；``_limit_command_lead`` 仍限制每次
        真实指令，所以机器人不会跨过稀疏目标走捷径。
    """

    distance = max(float(joint_distance), 0.0)
    step = max(float(requested_step), 1e-6)
    if distance >= float(cfg.GLOBAL_VIEW_MOVE_COARSE_DISTANCE):
        return max(step, float(cfg.GLOBAL_VIEW_MOVE_STEP_COARSE))
    if distance >= float(cfg.GLOBAL_VIEW_MOVE_MEDIUM_DISTANCE):
        return max(step, float(cfg.GLOBAL_VIEW_MOVE_STEP_MEDIUM))
    return step


def select_scan_tracking_profile(
    joint_distance: float,
    clearance_certified: bool,
    *,
    guarded_limit: float = cfg.ARM_PATH_TRACKING_MAX,
    fast_limit: float = cfg.GLOBAL_VIEW_FAST_TRACKING_MAX,
    minimum_fast_distance: float = cfg.GLOBAL_VIEW_FAST_MIN_JOINT_DISTANCE,
) -> tuple[str, float]:
    """Select the measured-joint envelope for one verified scan segment.

    English: a faster envelope is returned only for a sufficiently long route
    whose complete robot sweep has an observation-certified clearance margin.
    The function is pure and does not inspect simulator object truth.

    中文：只有行程足够长，且整机扫掠路径已通过观测净空认证时，
    才返回快速跟踪包络。本函数为纯函数，不读取仿真物体真值。
    """

    guarded = max(float(guarded_limit), 1e-9)
    fast = max(float(fast_limit), guarded)
    eligible = bool(
        clearance_certified
        and float(joint_distance) >= max(float(minimum_fast_distance), 0.0)
        and fast > guarded + 1e-12
    )
    return ("clearance_fast", fast) if eligible else ("guarded", guarded)


def _sync_viewer(viewer, mujoco, overlay, data) -> bool:
    """Refresh an optional GUI or recorder for one physics step.

    English: returns whether execution should continue and may update the
    supplied viewer; robot or object state is not changed here.
    中文：刷新可选 GUI 或录制器，返回是否继续；本函数不修改机器人或物体状态。
    """

    if viewer is None:
        return True
    active_overlay = overlay() if callable(overlay) else overlay
    if hasattr(viewer, "capture"):
        return bool(viewer.capture(data, active_overlay))
    if not viewer.is_running():
        return False
    if active_overlay is not None and mujoco is not None:
        from evaluate_grasp_shapes import draw_scene_overlay

        draw_scene_overlay(mujoco, viewer, active_overlay)
    viewer.sync()
    time.sleep(0.001)
    return True


def _record_measured_state(
    accumulator: _MotionAccumulator,
    data,
    minimum_delta: float,
) -> None:
    """Append a measured joint state when it differs enough from history.

    English: updates only the accumulator's bounded recovery history.
    中文：当关节变化足够大时追加实测状态，只修改内部回撤历史。
    """

    if accumulator.history is None:
        return
    measured = np.asarray(data.qpos[:6], dtype=np.float64).copy()
    if not accumulator.history or float(
        np.max(np.abs(measured - accumulator.history[-1]), initial=0.0)
    ) >= max(float(minimum_delta), 0.0):
        accumulator.history.append(measured)


def _physics_step(
    mujoco,
    model,
    data,
    accumulator: _MotionAccumulator,
    *,
    guard: Callable[[], object] | None,
    viewer,
    overlay,
    minimum_history_delta: float,
) -> tuple[tuple[str, ...], bool]:
    """Advance one physics step and sample guards, tracking, and history.

    English: mutates the supplied MuJoCo state by one step and returns contacts
    plus viewer liveness.
    中文：推进一个仿真步，更新跟踪和历史，返回接触与查看器存活状态。
    """

    mujoco.mj_step(model, data)
    accumulator.peak_tracking_error = max(
        accumulator.peak_tracking_error,
        _tracking_peak(data),
    )
    _record_measured_state(accumulator, data, minimum_history_delta)
    contacts = _normalise_guard_result(guard() if guard is not None else None)
    viewer_alive = _sync_viewer(viewer, mujoco, overlay, data)
    return contacts, viewer_alive


def _follow_targets(
    mujoco,
    model,
    data,
    targets: Iterable[np.ndarray],
    accumulator: _MotionAccumulator,
    *,
    tracking_limit: float,
    wait_limit: int,
    total_wait_limit: int,
    relax_tracking_error: bool,
    recovery_lead_ratio: float,
    resume_ratio: float,
    guard: Callable[[], object] | None,
    viewer,
    overlay,
    minimum_history_delta: float,
) -> tuple[str, tuple[str, ...]]:
    """Follow ordered commands while measured joints remain within the gate.

    English: consumes already collision-checked command targets, mutates robot
    control/physics state, and returns ``completed`` or a bounded stop reason.
    中文：按顺序执行已检查指令，只在实测关节追上后才前进，返回完成或
    有界中止原因。
    """

    gate = max(float(tracking_limit), 1e-9)
    recovery_ratio = float(np.clip(recovery_lead_ratio, 0.0, 1.0))
    resume_fraction = float(np.clip(resume_ratio, recovery_ratio, 1.0))
    recovery_lead = gate * recovery_ratio
    resume_gate = gate * resume_fraction
    maximum_wait = max(int(wait_limit), 1)
    maximum_total_wait = max(int(total_wait_limit), 0)
    progress_epsilon = max(float(cfg.GLOBAL_VIEW_PROGRESS_EPSILON), 0.0)

    def total_wait_exhausted() -> bool:
        """Return whether this complete command polyline used its work budget.

        English: the input is the shared accumulator; the output is a pure
        boolean. A zero budget disables this additional bound.
        中文：输入共享累计器，输出布尔值；设为 0 时关闭该附加上限。
        """

        return bool(
            maximum_total_wait > 0
            and accumulator.wait_steps > maximum_total_wait
        )

    for raw_target in targets:
        target = np.asarray(raw_target, dtype=np.float64)
        consecutive_waits = 0
        tracking_recovery_active = False
        while True:
            tracking = _tracking_peak(data)
            accumulator.peak_tracking_error = max(
                accumulator.peak_tracking_error,
                tracking,
            )
            if tracking > gate:
                tracking_recovery_active = True
            tracking_blocked = bool(
                tracking_recovery_active and tracking > resume_gate
            )
            if tracking_blocked:
                if relax_tracking_error:
                    data.ctrl[:6] = _limit_command_lead(
                        np.asarray(data.qpos[:6], dtype=np.float64),
                        np.asarray(data.ctrl[:6], dtype=np.float64),
                        recovery_lead,
                    )
                accumulator.wait_steps += 1
                consecutive_waits += 1
                if total_wait_exhausted():
                    return "path_tracking_total_wait_budget", ()
                if consecutive_waits > maximum_wait:
                    return "path_tracking_timeout", ()
                contacts, viewer_alive = _physics_step(
                    mujoco,
                    model,
                    data,
                    accumulator,
                    guard=guard,
                    viewer=viewer,
                    overlay=overlay,
                    minimum_history_delta=minimum_history_delta,
                )
                if contacts:
                    return "contact_guard", contacts
                if not viewer_alive:
                    return "viewer_closed", ()
                continue

            tracking_recovery_active = False

            command = _limit_command_lead(
                np.asarray(data.qpos[:6], dtype=np.float64),
                target,
                recovery_lead,
            )
            command_reached_target = bool(
                float(np.max(np.abs(command - target), initial=0.0)) <= 1e-10
            )
            if not command_reached_target:
                accumulator.lead_limited_steps += 1
            error_before_step = float(
                np.max(
                    np.abs(target - np.asarray(data.qpos[:6], dtype=np.float64)),
                    initial=0.0,
                )
            )
            data.ctrl[:6] = command
            accumulator.command_samples += 1
            contacts, viewer_alive = _physics_step(
                mujoco,
                model,
                data,
                accumulator,
                guard=guard,
                viewer=viewer,
                overlay=overlay,
                minimum_history_delta=minimum_history_delta,
            )
            if contacts:
                return "contact_guard", contacts
            if not viewer_alive:
                return "viewer_closed", ()
            if command_reached_target:
                consecutive_waits = 0
                break
            error_after_step = float(
                np.max(
                    np.abs(target - np.asarray(data.qpos[:6], dtype=np.float64)),
                    initial=0.0,
                )
            )
            if error_before_step - error_after_step < progress_epsilon:
                # A lead-limited command is normal while measured joints keep
                # moving toward the target. Only a lack of measured progress
                # consumes the deterministic wait budget.
                # 受超前包络限制的指令只要仍让实测关节接近目标，
                # 就是正常跟随；只有无实测进展才消耗等待预算。
                accumulator.wait_steps += 1
                consecutive_waits += 1
                if total_wait_exhausted():
                    return "path_tracking_total_wait_budget", ()
                if consecutive_waits > maximum_wait:
                    return "path_tracking_timeout", ()
            else:
                consecutive_waits = 0
    consecutive_waits = 0
    tracking_recovery_active = _tracking_peak(data) > gate
    while tracking_recovery_active:
        if relax_tracking_error:
            data.ctrl[:6] = _limit_command_lead(
                np.asarray(data.qpos[:6], dtype=np.float64),
                np.asarray(data.ctrl[:6], dtype=np.float64),
                recovery_lead,
            )
        accumulator.wait_steps += 1
        consecutive_waits += 1
        if total_wait_exhausted():
            return "path_tracking_total_wait_budget", ()
        if consecutive_waits > maximum_wait:
            return "path_tracking_timeout", ()
        contacts, viewer_alive = _physics_step(
            mujoco,
            model,
            data,
            accumulator,
            guard=guard,
            viewer=viewer,
            overlay=overlay,
            minimum_history_delta=minimum_history_delta,
        )
        if contacts:
            return "contact_guard", contacts
        if not viewer_alive:
            return "viewer_closed", ()
        tracking_recovery_active = _tracking_peak(data) > resume_gate
    return "completed", ()


def _retrace_measured_history(
    mujoco,
    model,
    data,
    history: list[np.ndarray],
    *,
    tracking_limit: float,
    wait_limit: int,
    relax_tracking_error: bool,
    recovery_lead_ratio: float,
    resume_ratio: float,
    viewer,
    overlay,
) -> tuple[bool, str]:
    """Return along the measured path without inventing a direct shortcut.

    English: synchronizes stale control to measured joints, replays history in
    reverse without an object-identity guard, and reports bounded completion.
    The guard is intentionally omitted because the first reverse samples leave
    the contact that triggered recovery.

    中文：先将旧控制目标同步到实测关节，再倒放实际路径，不新建直线捷径。
    回撤开始必须离开刚触发中止的接触，因此此处不再用对象身份守卫阻断
    第一个反向采样点。
    """

    data.ctrl[:6] = np.asarray(data.qpos[:6], dtype=np.float64)
    if len(history) < 2:
        return True, "no_motion_to_retrace"
    recovery = _MotionAccumulator(history=None)
    reason, _ = _follow_targets(
        mujoco,
        model,
        data,
        reversed(history[:-1]),
        recovery,
        tracking_limit=tracking_limit,
        wait_limit=wait_limit,
        total_wait_limit=0,
        relax_tracking_error=relax_tracking_error,
        recovery_lead_ratio=recovery_lead_ratio,
        resume_ratio=resume_ratio,
        guard=None,
        viewer=viewer,
        overlay=overlay,
        minimum_history_delta=0.0,
    )
    return reason == "completed", reason


def move_to_measured(
    mujoco,
    model,
    data,
    target_qpose: np.ndarray,
    *,
    guard: Callable[[], object] | None = None,
    viewer=None,
    overlay=None,
    command_step: float = cfg.GLOBAL_VIEW_MOVE_STEP,
    tracking_limit: float = cfg.ARM_PATH_TRACKING_MAX,
    wait_limit: int = cfg.ARM_PATH_TRACKING_WAIT_STEPS,
    total_wait_limit: int = cfg.GLOBAL_VIEW_PATH_TRACKING_TOTAL_WAIT_STEPS,
    relax_tracking_error: bool = cfg.ARM_PATH_TRACKING_RELAX_ERROR,
    recovery_lead_ratio: float = cfg.PATH_TRACKING_RECOVERY_LEAD_RATIO,
    resume_ratio: float = cfg.PATH_TRACKING_RESUME_RATIO,
    retrace_on_interrupt: bool = cfg.GLOBAL_VIEW_RETRACE_ON_INTERRUPT,
    minimum_history_delta: float = cfg.GLOBAL_VIEW_HISTORY_MIN_JOINT_DELTA,
    settle_steps: int = 0,
    speed_profile: str = "guarded",
) -> ScanMotionResult:
    """Execute one NBV joint segment with measured tracking and safe retrace.

    English contract:
        Inputs are the live robot state, one collision-checked six-joint target,
        an optional runtime contact guard, and optional endpoint settling. The
        function synchronizes stale control to measured qpos, sparsifies short,
        medium and long interpolation targets adaptively, advances the checked
        command polyline under the unchanged measured-joint lead bound, and
        reverses measured history on contact or timeout. Normal lead-limited
        progress is telemetry rather than wait-budget consumption. Output is a
        structured audit result. Object pose, identity, and force are not
        trajectory inputs.

    中文契约：
        输入实时机器人状态、一个已通过碰撞检查的六关节目标、可选接触守卫
        和可选终点稳定步数。函数先把残留指令同步到实测 qpos，再
        根据行程自适应稀疏短、中、长插值目标，并在原有实测
        关节超前包络内沿已检查折线运动。正常的受限跟随只记录
        遥测，不消耗异常等待预算。接触或超时后倒放实测历史。
        输出结构化审计结果。物体位姿、身份和力不参与轨迹计算。
    """

    start = np.asarray(data.qpos[:6], dtype=np.float64).copy()
    target = np.asarray(target_qpose, dtype=np.float64).copy()
    start_gap = float(
        np.max(
            np.abs(np.asarray(data.ctrl[:6], dtype=np.float64) - start),
            initial=0.0,
        )
    )
    data.ctrl[:6] = start
    joint_distance = float(
        np.max(np.abs(target - start), initial=0.0)
    )
    step = _adaptive_interpolation_step(joint_distance, command_step)
    sample_count = max(
        int(np.ceil(joint_distance / step)),
        1,
    )
    targets = tuple(
        start + (target - start) * (sample_index / sample_count)
        for sample_index in range(1, sample_count + 1)
    )
    accumulator = _MotionAccumulator(history=[start.copy()])
    reason, contacts = _follow_targets(
        mujoco,
        model,
        data,
        targets,
        accumulator,
        tracking_limit=tracking_limit,
        wait_limit=wait_limit,
        total_wait_limit=total_wait_limit,
        relax_tracking_error=relax_tracking_error,
        recovery_lead_ratio=recovery_lead_ratio,
        resume_ratio=resume_ratio,
        guard=guard,
        viewer=viewer,
        overlay=overlay,
        minimum_history_delta=minimum_history_delta,
    )
    if reason == "completed":
        for _ in range(max(int(settle_steps), 0)):
            contacts, viewer_alive = _physics_step(
                mujoco,
                model,
                data,
                accumulator,
                guard=guard,
                viewer=viewer,
                overlay=overlay,
                minimum_history_delta=minimum_history_delta,
            )
            if contacts:
                reason = "contact_guard"
                break
            if not viewer_alive:
                reason = "viewer_closed"
                break

    if reason == "completed":
        return ScanMotionResult(
            completed=True,
            reason=reason,
            command_samples=accumulator.command_samples,
            wait_steps=accumulator.wait_steps,
            measured_samples=len(accumulator.history or ()),
            peak_tracking_error=accumulator.peak_tracking_error,
            start_ctrl_qpos_gap=start_gap,
            interpolation_step=step,
            interpolation_targets=sample_count,
            lead_limited_steps=accumulator.lead_limited_steps,
            speed_profile=str(speed_profile),
            tracking_limit=float(tracking_limit),
        )

    recovery_attempted = bool(
        retrace_on_interrupt
        and reason
        in {
            "contact_guard",
            "path_tracking_timeout",
            "path_tracking_total_wait_budget",
        }
    )
    recovery_completed = False
    recovery_reason = "disabled_or_not_required"
    if recovery_attempted:
        recovery_completed, recovery_reason = _retrace_measured_history(
            mujoco,
            model,
            data,
            accumulator.history or [],
            tracking_limit=tracking_limit,
            wait_limit=wait_limit,
            relax_tracking_error=relax_tracking_error,
            recovery_lead_ratio=recovery_lead_ratio,
            resume_ratio=resume_ratio,
            viewer=viewer,
            overlay=overlay,
        )
    return ScanMotionResult(
        completed=False,
        reason=reason,
        contacts=contacts,
        command_samples=accumulator.command_samples,
        wait_steps=accumulator.wait_steps,
        measured_samples=len(accumulator.history or ()),
        peak_tracking_error=accumulator.peak_tracking_error,
        start_ctrl_qpos_gap=start_gap,
        interpolation_step=step,
        interpolation_targets=sample_count,
        lead_limited_steps=accumulator.lead_limited_steps,
        speed_profile=str(speed_profile),
        tracking_limit=float(tracking_limit),
        recovery_attempted=recovery_attempted,
        recovery_completed=recovery_completed,
        recovery_reason=recovery_reason,
    )
