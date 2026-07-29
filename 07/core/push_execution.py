"""Guarded execution, force feedback, and audit telemetry for pushes.

Inputs / 输入:
    A planned ``PushPlan``, MuJoCo robot state, contact guards, and optional
    viewer/telemetry callbacks.

Outputs / 输出:
    Structured execution dictionaries preserving the legacy caller contract.
    Simulator object pose is used only for video/offline telemetry, never for
    planning or stopping decisions.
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
    push_contact_geom_names,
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


@dataclass
class PushExecutionTelemetry:
    """Read-only live telemetry used by recordings and execution summaries.

    The class reads simulator blocker pose solely for video/audit output. None
    of its values are fed back into the push planner, path controller, or stop
    conditions.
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
    force: float = 0.0
    force_peak: float = 0.0
    effort_max: float = 0.0
    effort_target: float | None = None
    pad_start_projection: float | None = None
    pad_advance_peak: float = 0.0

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
        if phase == self.phase:
            return
        self.phase = str(phase)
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
        self.force = float(
            simulator_contact_force_for_audit(
                mujoco,
                self.model,
                self.data,
                self.blocker_geom_id,
            )
        )
        self.force_peak = max(self.force_peak, self.force)
        _, self.effort_max = motor_effort_proxy(self.data)
        self.pad_advance_peak = max(self.pad_advance_peak, self.metrics()["pad_advance"])
        if self.sample_callback is not None:
            self.sample_callback(self)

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
            f"PUSH TELEMETRY | phase={self.phase.upper()}",
            f"planned={1000.0 * metrics['planned_distance']:.1f} mm  pad={1000.0 * metrics['pad_advance']:.1f} mm",
            f"SIM measured={1000.0 * metrics['actual_push_distance']:.1f} mm  remain={1000.0 * metrics['remaining_distance']:.1f} mm",
            f"lateral={1000.0 * metrics['lateral_drift']:.1f} mm  vertical={1000.0 * metrics['vertical_drift']:.1f} mm",
            f"completion={100.0 * metrics['completion_ratio']:.1f}%  force={self.force:.2f}/{self.force_peak:.2f} N",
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

    def summary(self) -> dict[str, float | str]:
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
        return {
            **metrics,
            "telemetry_source": "mujoco_truth_offline_audit",
            "telemetry_phase": self.phase,
            "telemetry_force_peak": self.force_peak,
            "telemetry_pad_advance_peak": self.pad_advance_peak,
        }
# Contact and effort sensing / 接触与电机努力量观测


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
    return {
        int(geom_id)
        for geom_id in range(model.ngeom)
        if model.geom(geom_id).name in names and model.geom_contype[geom_id]
    }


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
    """Return target and clutter geoms guarded during local-clear motion.

    English contract / 英文契约:
        Purpose: ``_push_guard_geom_ids`` implements the push guard geom ids step.
        Inputs: ``model``.
        Output: Returns ``set[int]``.
        Flow: directly calls ``set``, ``eval_shapes.target_geom_ids``, ``range``, ``model.geom(geom_id).name.startswith``, ``model.geom``, ``ids.add``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_push_guard_geom_ids`` 实现推动守卫`geom``ids`步骤。
        输入：``model``。
        输出：返回 ``set[int]``。
        流程：直接调用 ``set``、``eval_shapes.target_geom_ids``、``range``、``model.geom(geom_id).name.startswith``、``model.geom``、``ids.add``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    ids = set(eval_shapes.target_geom_ids(model))
    for geom_id in range(model.ngeom):
        if model.geom(geom_id).name.startswith("clutter_"):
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
) -> list[str]:
    """Report hard robot contacts with guarded observed-object geoms.

    allowed_geom_ids are unrestricted for the current phase. Geoms in
    tolerated_geom_ids are ignored only while penetration remains below
    max_tolerated_penetration; this supports guarded, shallow contact with the
    blocker being approached without weakening target/other-clutter safety.

    English contract / 英文契约:
        Purpose: ``guarded_robot_contacts`` implements the guarded robot contacts step.
        Inputs: ``model``, ``data``, ``guard_geom_ids``, ``allowed_geom_ids``, ``tolerated_geom_ids``, ``max_tolerated_penetration``, ``max_distance``, ``allowed_robot_geom_ids``, ``tolerated_robot_geom_ids``.
        Output: Returns ``list[str]``.
        Flow: directly calls ``int``, ``set``, ``_robot_geom_ids``, ``float``, ``range``, ``max``; contains 7 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``guarded_robot_contacts`` 实现`guarded``robot``contacts`步骤。
        输入：``model``、``data``、``guard_geom_ids``、``allowed_geom_ids``、``tolerated_geom_ids``、``max_tolerated_penetration``、``max_distance``、``allowed_robot_geom_ids``、``tolerated_robot_geom_ids``。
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
        if watched in allowed_ids and (allowed_robot_ids is None or other in allowed_robot_ids):
            continue
        if (
            watched in tolerated_ids
            and penetration <= float(max_tolerated_penetration)
            and (tolerated_robot_ids is None or other in tolerated_robot_ids)
        ):
            continue
        details.append(f"{_label(model, watched)}<->{_label(model, other)} dist={float(contact.dist):.6f}")
    return sorted(set(details))


def simulator_contact_force_for_audit(
    mujoco, model, data, blocker_geom_id: int
) -> float:
    """Return privileged simulator force for display and offline audit only.

    This function must never feed planning, speed, force limiting, expected
    contact confirmation, or recovery branching. Real hardware does not expose
    MuJoCo contact identities or ``mj_contactForce``.

    本函数只为录像显示和离线审计返回仿真接触力，严禁参与规划、减速、限力、
    预计接触确认或恢复分支。真实机器人并不存在 MuJoCo 接触 ID 或
    ``mj_contactForce`` 接口。

    English contract / 英文契约:
        Purpose: expose simulator-only contact force to recording and offline
        audit code.
        Inputs: MuJoCo API, model/data, and the audited blocker geom ID.
        Output: maximum normal contact force against a finger geom.
        Side effects: none; callers must not feed the value into control.

    中文契约：
        用途：只向录像和离线审计代码提供仿真接触力。
        输入：MuJoCo API、模型/状态和被审计障碍 geom ID。
        输出：该障碍与夹爪几何之间的最大法向接触力。
        副作用：无；调用者不得把该值反馈给控制器。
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


def terminal_effort_envelope(
    sliding_effort: float,
    remaining: float,
    taper_distance: float,
    terminal_ratio: float,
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
    ratio = float(np.clip(float(remaining) / max(float(taper_distance), 1e-9), 0.0, 1.0))
    terminal = friction * float(np.clip(terminal_ratio, 0.0, 0.999))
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
        if self.state == "free":
            loading_level = max(
                self.baseline * float(self.loading_ratio),
                self.baseline + float(self.loading_delta),
            )
            if effort_max >= loading_level:
                self.state = "loading"
                self.effort_peak = effort_max
                self.loading_projection = projection
            elif projection >= self.contact_projection + float(self.low_resistance_progress):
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
    return reached and str(motion_state) in {
        "loading",
        "sliding",
        "low_resistance_progress",
    }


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
    stop_direction: np.ndarray | None = None,
    stop_projection: float | None = None,
    stop_site_name: str = "gripperframe",
    initial_advance: float = 1.0,
    min_advance: float | None = None,
    max_advance: float = 1.0,
    contact_advance: float | None = None,
    effort_abort_residual: float | None = None,
    effort_slow_residual: float | None = None,
    effort_monitor: StateConditionedEffortMonitor | None = None,
    learn_effort_baseline: bool = False,
    effort_feedback: bool = False,
    contact_projection: float | None = None,
    motion_confirmation_distance: float | None = None,
    require_planned_contact: bool = False,
    required_contact_projection: float | None = None,
    terminal_force_taper: bool = False,
    settle_tracking_max: float | None = None,
    settle_samples: int = 1,
    phase: str = "path",
    viewer=None,
    overlay=None,
    telemetry: PushExecutionTelemetry | None = None,
) -> dict[str, object]:
    """Implement the module's run joint path operation.

    实现本模块的`run``joint`路径功能。

    English contract / 英文契约:
        Purpose: ``run_joint_path`` implements the run joint path step.
        Inputs: robot path and safety guards, a state-conditioned effort
        monitor, planned contact geometry, and optional viewer telemetry.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``telemetry.begin_phase``, ``model.site``, ``np.asarray``, ``np.linalg.norm``, ``EffortMotionObserver``, ``float``; contains 39 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``run_joint_path`` 实现`run``joint`路径步骤。
        输入：机器人路径与安全守卫、状态相关努力量监视器、计划接触几何和
        可选录像遥测。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``telemetry.begin_phase``、``model.site``、``np.asarray``、``np.linalg.norm``、``EffortMotionObserver``、``float``；包含 39 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    fmax = 0.0
    effort_residual_peak = 0.0
    if telemetry is not None:
        telemetry.begin_phase(phase)
    contact_tracking = bool(
        stop_direction is not None and stop_projection is not None
    )
    stop_dir = None if stop_direction is None else np.asarray(stop_direction, dtype=float)[:2]
    if stop_dir is not None:
        stop_dir = stop_dir / (np.linalg.norm(stop_dir) + 1e-9)
    effort_observer = None
    planned_contact_confirmed = not bool(require_planned_contact)
    if effort_feedback and contact_tracking and contact_projection is not None:
        effort_observer = EffortMotionObserver(
            float(contact_projection),
            low_resistance_progress=bounded_lag_low_resistance_progress(
                motion_confirmation_distance
            ),
        )
    taper_enabled = bool(
        terminal_force_taper
        and effort_observer is not None
        and contact_tracking
        and stop_dir is not None
        and stop_projection is not None
        and getattr(cfg, "CLUTTER_PUSH_FORCE_TAPER_ENABLED", True)
    )
    taper_distance = float(getattr(cfg, "CLUTTER_PUSH_TERMINAL_TAPER_DISTANCE", 0.012))
    terminal_min_advance = float(getattr(cfg, "CLUTTER_PUSH_TERMINAL_MIN_ADVANCE", 0.02))
    contact_advance = float(
        getattr(cfg, "CLUTTER_PUSH_CONTACT_ADVANCE", 0.08)
        if contact_advance is None
        else contact_advance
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
        if effort_monitor is None:
            return motor_effort_proxy(data)
        before_contact = (
            effort_observer is None
            or projection is None
            or not effort_observer.in_contact_zone(float(projection))
        )
        if learn_effort_baseline and before_contact:
            effort_monitor.add_baseline(data)
        residual_l2, residual_max = effort_monitor.residual(data)
        effort_residual_peak = max(effort_residual_peak, residual_max)
        return residual_l2, residual_max

    def audit_force() -> float:
        """Read simulator force solely for the returned offline audit fields.

        仅读取用于返回结果和录像的仿真力；调用结果不得进入控制判断。

        English contract / 英文契约:
            Purpose: obtain display-only simulator force.
            Inputs: enclosing execution state.
            Output: audit force scalar.
            Side effects: none.

        中文契约：
            用途：取得仅供显示的仿真接触力。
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

        return {
            "status": "safety_abort",
            "force": fmax,
            "contacts": [],
            "offline_safety_contacts": list(contacts),
            "phase": phase,
            "safety_phase": phase,
            "stop_reason": "unauthorized_contact_guard",
            "effort_residual_peak": effort_residual_peak,
        }

    def terminal_release(stop_reason: str) -> dict[str, object]:
        """Relax position-control effort at the endpoint without object truth.

        English contract / 英文契约:
            Purpose: ``run_joint_path.terminal_release`` implements the terminal release step.
            Inputs: ``stop_reason``.
            Output: Returns ``dict[str, object]``.
            Flow: directly calls ``motor_effort_proxy``, ``effort_observer.sliding_effort_estimate``, ``float``, ``getattr``, ``np.clip``, ``max``; contains 11 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``run_joint_path.terminal_release`` 实现`terminal``release`步骤。
            输入：``stop_reason``。
            输出：返回 ``dict[str, object]``。
            流程：直接调用 ``motor_effort_proxy``、``effort_observer.sliding_effort_estimate``、``float``、``getattr``、``np.clip``、``max``；包含 11 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """

        nonlocal fmax
        assert effort_observer is not None and contact_tracking and stop_dir is not None
        projection = float(
            push_contact_position(model, data, stop_site_name)[:2] @ stop_dir
        )
        _, effort_now = sample_effort(projection)
        sliding_effort = effort_observer.sliding_effort_estimate(effort_now)
        effort_target = sliding_effort * float(
            getattr(cfg, "CLUTTER_PUSH_TERMINAL_EFFORT_RATIO", 0.95)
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
            if not _step_with_viewer(
                mujoco,
                model,
                data,
                viewer=viewer,
                overlay=overlay,
                telemetry=telemetry,
                phase=phase,
            ):
                return {"status": "viewer_closed", "force": fmax, "contacts": [], "phase": phase}
            force = audit_force()
            fmax = max(fmax, force)
            if guard_geom_ids is not None:
                contacts = guarded_robot_contacts(
                    model,
                    data,
                    guard_geom_ids,
                    allowed_contact_geom_ids,
                    tolerated_contact_geom_ids,
                    max_tolerated_penetration,
                    allowed_robot_geom_ids=allowed_robot_contact_geom_ids,
                    tolerated_robot_geom_ids=tolerated_robot_contact_geom_ids,
                )
                if contacts:
                    return safety_abort(contacts)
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
        return {
            "status": status,
            "force": fmax,
            "contacts": [],
            "phase": phase,
            "stopped_early": False,
            "stop_reason": stop_reason if status == "ok" else status,
            "motion_state": effort_observer.state,
            "effort_baseline": effort_observer.baseline,
            "effort_peak": effort_observer.effort_peak,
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
        }
    for waypoint in waypoints:
        cur = data.ctrl[:6].copy()
        tgt = np.asarray(waypoint, dtype=float)
        n = max(int(np.abs(tgt - cur).max() / step_size), 1)
        i = 0.0
        advance_floor = float(cfg.CLUTTER_MIN_ADVANCE if min_advance is None else min_advance)
        advance_ceiling = float(np.clip(max_advance, advance_floor, 1.0))
        advance = float(np.clip(initial_advance, advance_floor, advance_ceiling))
        while i < n:
            active_floor = advance_floor
            active_ceiling = advance_ceiling
            remaining = None
            if taper_enabled:
                # 只使用夹爪位姿和电机努力量闭环；物块真值仅写入离线遥测。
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
                    advance = min(advance, contact_advance, active_ceiling)
            i = min(i + advance, n)
            r = i / n
            smooth = r * r * (3.0 - 2.0 * r)
            data.ctrl[:6] = cur + (tgt - cur) * smooth
            if not _step_with_viewer(
                mujoco,
                model,
                data,
                viewer=viewer,
                overlay=overlay,
                telemetry=telemetry,
                phase=phase,
            ):
                return {"status": "viewer_closed", "force": fmax, "contacts": [], "phase": phase}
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
                track_effort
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
            if guard_geom_ids is not None:
                contacts = guarded_robot_contacts(
                    model,
                    data,
                    guard_geom_ids,
                    allowed_contact_geom_ids,
                    tolerated_contact_geom_ids,
                    max_tolerated_penetration,
                    allowed_robot_geom_ids=allowed_robot_contact_geom_ids,
                    tolerated_robot_geom_ids=tolerated_robot_contact_geom_ids,
                )
                if contacts:
                    return safety_abort(contacts)
            if track_effort and effort_max > effort_slow_residual:
                advance = max(advance * cfg.CLUTTER_SLOW_FACTOR, active_floor)
            else:
                advance = min(advance * cfg.CLUTTER_RECOVER_FACTOR, active_ceiling)
            if effort_observer is not None:
                assert projection is not None
                inferred_state = effort_observer.update(projection, effort_max)
                if telemetry is not None:
                    telemetry.motion_state = inferred_state
                if require_planned_contact and planned_contact_from_observation(
                    projection,
                    required_contact_projection,
                    inferred_state,
                ):
                    planned_contact_confirmed = True
                if (
                    require_planned_contact
                    and not planned_contact_confirmed
                    and required_contact_projection is not None
                    and projection >= float(required_contact_projection)
                ):
                    return {
                        "status": "planned_contact_unconfirmed",
                        "force": fmax,
                        "contacts": [],
                        "phase": phase,
                        "stopped_early": True,
                        "stop_reason": "no_effort_loading_at_planned_contact",
                        "motion_state": inferred_state,
                        "effort_residual_peak": effort_residual_peak,
                        "effort_baseline_samples": (
                            len(effort_monitor.states)
                            if effort_monitor is not None
                            else 0
                        ),
                        "planned_contact_confirmed": False,
                    }
                if motion_confirmation_distance is not None:
                    confirmation_margin = float(
                        getattr(cfg, "CLUTTER_PUSH_BOUNDED_LAG_CONFIRMATION_MARGIN", 0.004)
                    )
                    confirmation_projection = (
                        float(effort_observer.contact_projection)
                        + max(float(motion_confirmation_distance), 0.0)
                        + max(confirmation_margin, 0.0)
                    )
                    if (
                        projection >= confirmation_projection
                        and inferred_state not in {"sliding", "low_resistance_progress"}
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
                        "effort_residual_peak": effort_residual_peak,
                        "planned_contact_confirmed": planned_contact_confirmed,
                    }
            if contact_tracking and stop_dir is not None and stop_projection is not None:
                site_xy = push_contact_position(
                    model, data, stop_site_name
                )[:2]
                if float(site_xy @ stop_dir) >= float(stop_projection):
                    if taper_enabled:
                        return terminal_release("planned_projection_effort_released")
                    return {
                        "status": "ok",
                        "force": fmax,
                        "contacts": [],
                        "phase": phase,
                        "stopped_early": False,
                        "stop_reason": "planned_projection",
                        "motion_state": effort_observer.state if effort_observer is not None else "unobserved",
                        "effort_baseline": effort_observer.baseline if effort_observer is not None else None,
                        "effort_peak": effort_observer.effort_peak if effort_observer is not None else None,
                        "effort_residual_peak": effort_residual_peak,
                        "planned_contact_confirmed": planned_contact_confirmed,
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
            return terminal_release("path_complete_effort_released")
        return {
            "status": "push_endpoint_shortfall" if position_error > 0.0 else "push_endpoint_overshoot",
            "force": fmax,
            "contacts": [],
            "phase": phase,
            "stopped_early": False,
            "stop_reason": "terminal_position_error",
            "motion_state": effort_observer.state,
            "effort_baseline": effort_observer.baseline,
            "effort_peak": effort_observer.effort_peak,
            "terminal_position_error": position_error,
            "planned_contact_confirmed": planned_contact_confirmed,
        }
    settled_count = 0
    settled = settle_tracking_max is None
    for _ in range(hold):
        if not _step_with_viewer(
            mujoco,
            model,
            data,
            viewer=viewer,
            overlay=overlay,
            telemetry=telemetry,
            phase=phase,
        ):
            return {"status": "viewer_closed", "force": fmax, "contacts": [], "phase": phase}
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
            track_effort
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
        if guard_geom_ids is not None:
            contacts = guarded_robot_contacts(
                model,
                data,
                guard_geom_ids,
                allowed_contact_geom_ids,
                tolerated_contact_geom_ids,
                max_tolerated_penetration,
                allowed_robot_geom_ids=allowed_robot_contact_geom_ids,
                tolerated_robot_geom_ids=tolerated_robot_contact_geom_ids,
            )
            if contacts:
                return safety_abort(contacts)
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
        "effort_baseline_samples": (
            len(effort_monitor.states) if effort_monitor is not None else 0
        ),
    }


# Push phase orchestration and result contract / 推动阶段编排与结果契约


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
    viewer=None,
    overlay=None,
    telemetry: PushExecutionTelemetry | None = None,
) -> dict[str, object]:
    """Run a planned endpoint unload and prove release before strict retreat.

    The input waypoints are planned near the completed push endpoint: a short
    local reverse followed by a local lift. During this unload only, the
    selected blocker may keep shallow contact with either gripper root. The
    target, passive blockers, and every other robot surface remain protected.
    At the final lifted pose the function performs one strict contact check;
    normal retreat may start only when it is empty. Decisions use robot
    contacts and motor effort, never object pose.

    输入是已在推动终点附近规划好的局部反向位姿和局部抬升位姿。仅在这段
    卸载中，当前被推动障碍可以与任一夹爪根部保持极浅接触；目标、被动
    障碍和其它机械结构仍受保护。到达最终抬升位姿后执行零容忍接触检查，
    确认完全脱离后才允许正常退让。控制判断只使用机器人接触和电机努力量，
    不读取物体位姿真值。

    Returns / 返回:
        The normal ``run_joint_path`` result plus ``release_confirmed``.
        ``unload_not_released`` means the reverse path completed but a guarded
        object still touches the robot.

    English contract / 英文契约:
        Purpose: safely remove residual load after a coupled-blocker push.
        Inputs: MuJoCo robot state, validated endpoint unload waypoints, the
        selected blocker, observed-object guards, and gripper contact sets.
        Output: a path result with an explicit contact-release verdict.
        Flow: identify both root collision geoms, follow the endpoint-local
        unload under shallow selected-blocker tolerance, then perform a
        zero-tolerance contact check.
        Side effects: advances the robot simulation and updates telemetry.

    中文契约：
        用途：在相邻障碍整体推动后安全释放残余载荷。
        输入：MuJoCo 机器人状态、已验证的终点局部卸载路点、当前障碍、观测物体
        守卫和夹爪接触集合。
        输出：带明确脱离判定的路径执行结果。
        流程：识别两侧根部碰撞几何，在仅容许当前障碍极浅接触的条件下
        执行局部卸载，最后执行零容忍接触检查。
        副作用：推进机器人仿真并更新遥测。
    """

    unload_root_ids = {
        int(geom_id)
        for geom_id in forbidden_push_contact_geom_ids
        if model.geom(geom_id).name in {"fixed_root_col", "moving_root_col"}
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
        step_size=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_STEP", 0.001)),
        guard_geom_ids=guard_geom_ids,
        allowed_contact_geom_ids={int(blocker_geom_id)},
        allowed_robot_contact_geom_ids=push_contact_geom_ids,
        tolerated_contact_geom_ids={int(blocker_geom_id)},
        tolerated_robot_contact_geom_ids=unload_root_ids,
        max_tolerated_penetration=float(
            getattr(cfg, "ADJACENT_GROUP_UNLOAD_ROOT_GRAZE_TOLERANCE", 0.0002)
        ),
        effort_abort_residual=float(
            cfg.ADJACENT_GROUP_PUSH_EFFORT_ABORT_RESIDUAL
        ),
        effort_monitor=effort_monitor,
        phase="unload",
        viewer=viewer,
        overlay=overlay,
        telemetry=telemetry,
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
        Inputs: ``plan``, ``telemetry``, ``errors``, ``status``, ``force``, ``approach_force``, ``push_force``, ``contacts``, ``extra``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``list``, ``plan.direction.tolist``, ``float``, ``plan.affected_region[0].tolist``, ``plan.affected_region[1].tolist``, ``dict``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_push_result`` 实现推动结果步骤。
        输入：``plan``、``telemetry``、``errors``、``status``、``force``、``approach_force``、``push_force``、``contacts``、``extra``。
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
        "direction": plan.direction.tolist(),
        "force": float(force),
        "approach_force": float(approach_force),
        "push_force": float(push_force),
        "status": status,
        "contacts": list(contacts),
        "ik_errors": list(errors),
        "waypoint_errors": list(errors),
        "affected_region": [
            plan.affected_region[0].tolist(),
            plan.affected_region[1].tolist(),
        ],
        "blocked_edges": dict(plan.blocked_edges),
        "contact_mode": plan.contact_mode,
        "distance_limit": plan.distance_limit,
        "geometry_path_samples": plan.geometry_path_samples,
        "long_stroke": bool(plan.long_stroke),
    }
    if extra:
        result.update(extra)
    result.update(telemetry.summary())
    return result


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
            force=0.0,
            approach_force=0.0,
            push_force=0.0,
            contacts=[],
        )
    q_above, q_pre, q_contact = waypoints[:3]
    q_push_waypoints = waypoints[3:]
    q_end = q_push_waypoints[-1]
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
    max_err = max(
        *[float(err) for err in errors],
        *transit_errors,
        *endpoint_unload_errors,
    )
    if max_err > getattr(cfg, "CLUTTER_PUSH_IK_MAX_ERR", 0.008):
        telemetry.set_outcome({"status": "ik_unreachable", "stop_reason": "ik_unreachable"})
        return _push_result(
            plan,
            telemetry,
            errors,
            status="ik_unreachable",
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
    root_graze_tolerance = 0.0 if plan.contact_mode == "fixed_root" else float(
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
    if not push_contact_ids:
        telemetry.set_outcome(
            {"status": "push_contact_geom_missing", "stop_reason": "push_contact_geom_missing"}
        )
        return _push_result(
            plan,
            telemetry,
            errors,
            status="push_contact_geom_missing",
            force=0.0,
            approach_force=0.0,
            push_force=0.0,
            contacts=[],
        )

    def recover_after_interrupt(
        waypoints_to_home: list[np.ndarray],
        interrupted: dict[str, object],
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
        recovery = run_joint_path(
            mujoco,
            model,
            data,
            waypoints_to_home,
            blocker_geom_id,
            hold=30,
            step_size=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_STEP", 0.001)),
            guard_geom_ids=guard_ids,
            allowed_contact_geom_ids={int(blocker_geom_id)},
            allowed_robot_contact_geom_ids=push_contact_ids,
            tolerated_contact_geom_ids={int(blocker_geom_id)},
            tolerated_robot_contact_geom_ids=forbidden_push_contact_ids,
            max_tolerated_penetration=root_graze_tolerance,
            effort_monitor=effort_monitor,
            phase="retreat",
            viewer=viewer,
            overlay=telemetry_overlay,
            telemetry=telemetry,
        )
        return recovery, recovery.get("status") == "ok"

    approach = run_joint_path(
        mujoco,
        model,
        data,
        [eval_shapes.HOME, *transit_waypoints, q_above, q_pre],
        blocker_geom_id,
        hold=45,
        guard_geom_ids=guard_ids,
        tolerated_contact_geom_ids={int(blocker_geom_id)},
        tolerated_robot_contact_geom_ids=push_contact_ids,
        max_tolerated_penetration=float(
            getattr(cfg, "CLUTTER_APPROACH_BLOCKER_CONTACT_TOLERANCE", 0.0)
        ),
        effort_monitor=effort_monitor,
        learn_effort_baseline=True,
        phase="approach",
        viewer=viewer,
        overlay=telemetry_overlay,
        telemetry=telemetry,
    )
    if approach["status"] != "ok":
        recovery, safe_retreat_complete = recover_after_interrupt(
            [*reversed(transit_waypoints), eval_shapes.HOME],
            approach,
        )
        telemetry.set_outcome(approach)
        return _push_result(
            plan,
            telemetry,
            errors,
            status=approach["status"],
            force=float(approach["force"]),
            approach_force=float(approach["force"]),
            push_force=0.0,
            contacts=approach["contacts"],
            extra={
                "offline_safety_contacts": approach.get(
                    "offline_safety_contacts",
                    [],
                ),
                "safety_phase": approach.get("safety_phase"),
                "retreat_status": recovery.get("status", "not_run"),
                "safe_retreat_complete": safe_retreat_complete,
                "rescan_required": safe_retreat_complete,
                "effort_residual_peak": effort_monitor.residual_peak,
                "effort_baseline_samples": len(effort_monitor.states),
            },
        )

    precontact = run_joint_path(
        mujoco,
        model,
        data,
        [q_contact],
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
        allowed_contact_geom_ids=(
            {int(blocker_geom_id)}
            if plan.contact_mode == "fixed_root"
            else None
        ),
        allowed_robot_contact_geom_ids=(
            push_contact_ids
            if plan.contact_mode == "fixed_root"
            else None
        ),
        tolerated_contact_geom_ids=(
            {int(blocker_geom_id)} if adjacent_group_push else None
        ),
        tolerated_robot_contact_geom_ids=None,
        max_tolerated_penetration=(
            root_graze_tolerance if adjacent_group_push else 0.0
        ),
        stop_direction=plan.direction,
        stop_projection=plan.stop_projection,
        stop_site_name=plan.contact_site,
        initial_advance=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_ADVANCE", 0.03)),
        min_advance=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_MIN_ADVANCE", 0.02)),
        max_advance=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_ADVANCE", 0.03)),
        effort_abort_residual=float(cfg.CLUTTER_PUSH_EFFORT_ABORT_RESIDUAL),
        effort_monitor=effort_monitor,
        learn_effort_baseline=True,
        effort_feedback=True,
        contact_projection=float(
            np.dot(plan.contact, plan.direction)
            + getattr(cfg, "CLUTTER_PUSH_PRECONTACT_FACE_GAP", 0.008)
        ),
        settle_tracking_max=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_TRACKING_MAX", 0.003)),
        settle_samples=int(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_SETTLE_SAMPLES", 8)),
        phase="precontact",
        viewer=viewer,
        overlay=telemetry_overlay,
        telemetry=telemetry,
    )
    if precontact["status"] != "ok":
        recovery, safe_retreat_complete = recover_after_interrupt(
            [q_pre, q_above, *reversed(transit_waypoints), eval_shapes.HOME],
            precontact,
        )
        telemetry.set_outcome(precontact)
        return _push_result(
            plan,
            telemetry,
            errors,
            status=precontact["status"],
            force=max(float(approach["force"]), float(precontact["force"])),
            approach_force=float(approach["force"]),
            push_force=0.0,
            contacts=precontact["contacts"],
            extra={
                "precontact_force": float(precontact["force"]),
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
                "safety_phase": precontact.get("safety_phase"),
                "retreat_status": recovery.get("status", "not_run"),
                "safe_retreat_complete": safe_retreat_complete,
                "rescan_required": safe_retreat_complete,
                "effort_residual_peak": effort_monitor.residual_peak,
                "effort_baseline_samples": len(effort_monitor.states),
            },
        )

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
        allowed_robot_contact_geom_ids=push_contact_ids,
        # Only the contact surface selected by the planner may load the direct
        # blocker; all other robot geometry remains guarded.
        # 只有规划器选定的推面可以对直接障碍施力，其余机器人几何仍受保护。
        tolerated_contact_geom_ids={int(blocker_geom_id)},
        tolerated_robot_contact_geom_ids=(
            None if adjacent_group_push else forbidden_push_contact_ids
        ),
        max_tolerated_penetration=root_graze_tolerance,
        stop_direction=plan.direction,
        stop_projection=plan.stop_projection,
        stop_site_name=plan.contact_site,
        initial_advance=float(
            getattr(
                cfg,
                "ADJACENT_GROUP_PUSH_START_ADVANCE"
                if adjacent_group_push
                else "CLUTTER_PUSH_START_ADVANCE",
                0.05 if adjacent_group_push else 0.15,
            )
        ),
        min_advance=float(
            getattr(
                cfg,
                "ADJACENT_GROUP_PUSH_MIN_ADVANCE"
                if adjacent_group_push
                else "CLUTTER_MIN_ADVANCE",
                0.02 if adjacent_group_push else cfg.CLUTTER_MIN_ADVANCE,
            )
        ),
        contact_advance=float(
            getattr(
                cfg,
                "ADJACENT_GROUP_PUSH_CONTACT_ADVANCE"
                if adjacent_group_push
                else "CLUTTER_PUSH_CONTACT_ADVANCE",
                0.03 if adjacent_group_push else cfg.CLUTTER_PUSH_CONTACT_ADVANCE,
            )
        ),
        effort_abort_residual=float(
            cfg.ADJACENT_GROUP_PUSH_EFFORT_ABORT_RESIDUAL
            if adjacent_group_push
            else cfg.CLUTTER_PUSH_EFFORT_ABORT_RESIDUAL
        ),
        effort_monitor=effort_monitor,
        effort_feedback=True,
        terminal_force_taper=True,
        contact_projection=float(
            np.dot(plan.contact, plan.direction)
            + getattr(cfg, "CLUTTER_PUSH_PRECONTACT_FACE_GAP", 0.008)
        ),
        motion_confirmation_distance=plan.lag_bound,
        require_planned_contact=plan.contact_mode == "fixed_root",
        required_contact_projection=(
            float(
                np.dot(plan.contact, plan.direction)
                + getattr(cfg, "CLUTTER_PUSH_PRECONTACT_FACE_GAP", 0.008)
                + max(
                    getattr(
                        cfg,
                        "ADJACENT_GROUP_PUSH_CONTACT_DEADLINE_MARGIN",
                        0.002,
                    ),
                    bounded_lag_low_resistance_progress(plan.lag_bound),
                )
            )
            if plan.contact_mode == "fixed_root"
            else None
        ),
        phase="push",
        viewer=viewer,
        overlay=telemetry_overlay,
        telemetry=telemetry,
    )
    fmax = max(float(approach["force"]), float(precontact["force"]), float(push["force"]))
    telemetry.set_outcome(push)
    # A moved blocker invalidates the pre-push free-space assumption. Coupled
    # pushes therefore reverse through the known contact path, prove complete
    # release, and only then use a strict retreat. Single blockers retain the
    # legacy guarded reverse path for rollback compatibility.
    # 障碍移动后，推动前的自由空间假设已经失效。整组推动必须先沿已知接触
    # 路径反向卸载并确认完全脱离，然后才执行严格退让；单障碍继续保留旧
    # 的受守卫反向路径，便于回退。
    if adjacent_group_push:
        endpoint_local_unload = bool(endpoint_unload_waypoints)
        unload_path = (
            endpoint_unload_waypoints
            if endpoint_local_unload
            else [q_contact, q_pre]
        )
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
            viewer=viewer,
            overlay=telemetry_overlay,
            telemetry=telemetry,
        )
        retreat_waypoints = (
            [*reversed(transit_waypoints), eval_shapes.HOME]
            if endpoint_local_unload
            else [q_above, *reversed(transit_waypoints), eval_shapes.HOME]
        )
        retreat_allowed_contact_ids = None
        retreat_allowed_robot_ids = None
        retreat_tolerated_contact_ids = None
        retreat_tolerated_robot_ids = None
        retreat_tolerance = 0.0
    else:
        unload = {
            "status": "not_required",
            "force": 0.0,
            "contacts": [],
            "release_confirmed": True,
        }
        retreat_waypoints = (
            [q_contact, q_pre, q_above, eval_shapes.HOME]
            if push["status"] != "ok"
            else [eval_shapes.HOME]
        )
        retreat_allowed_contact_ids = {int(blocker_geom_id)}
        retreat_allowed_robot_ids = push_contact_ids
        retreat_tolerated_contact_ids = {int(blocker_geom_id)}
        retreat_tolerated_robot_ids = forbidden_push_contact_ids
        retreat_tolerance = root_graze_tolerance

    if unload["status"] == "ok" or unload["status"] == "not_required":
        retreat = run_joint_path(
            mujoco,
            model,
            data,
            retreat_waypoints,
            blocker_geom_id,
            hold=30,
            step_size=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_STEP", 0.001)),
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
    else:
        retreat = {
            "status": "not_run",
            "force": 0.0,
            "contacts": [],
            "phase": "retreat",
        }
    fmax = max(fmax, float(unload.get("force", 0.0)), float(retreat.get("force", 0.0)))
    safe_retreat_complete = (
        unload.get("status") in {"ok", "not_required"}
        and retreat.get("status") == "ok"
    )
    push_interrupted = push.get("status") != "ok"
    final = push
    if unload["status"] not in {"ok", "not_required"}:
        final = {
            **push,
            "status": unload["status"],
            "contacts": unload.get("contacts", []),
            "stop_reason": "guarded_unload_failed",
            "unload_status": unload["status"],
            "retreat_status": "not_run",
        }
    elif retreat["status"] != "ok":
        final = {
            **push,
            "status": retreat["status"],
            "contacts": retreat.get("contacts", []),
            "stop_reason": "guarded_retreat_failed",
            "retreat_status": retreat["status"],
        }
    return _push_result(
        plan,
        telemetry,
        errors,
        status=final["status"],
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
            "stopped_early": bool(push.get("stopped_early", False)),
            "stop_reason": push.get("stop_reason", "path_complete"),
            "motion_state": push.get("motion_state", "unobserved"),
            "effort_baseline": push.get("effort_baseline"),
            "effort_peak": push.get("effort_peak"),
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
            "planned_contact_confirmed": bool(
                push.get(
                    "planned_contact_confirmed",
                    plan.contact_mode != "fixed_root",
                )
            ),
            "unload_status": unload.get("status", "unknown"),
            "unload_release_confirmed": bool(
                unload.get("release_confirmed", False)
            ),
            "unload_path_mode": (
                "endpoint_local"
                if adjacent_group_push and endpoint_unload_waypoints
                else "legacy_contact_pre"
                if adjacent_group_push
                else "not_required"
            ),
            "unload_waypoints": (
                len(endpoint_unload_waypoints)
                if adjacent_group_push and endpoint_unload_waypoints
                else 2
                if adjacent_group_push
                else 0
            ),
            "endpoint_unload_waypoint_errors": list(endpoint_unload_errors),
            "retreat_status": retreat.get("status", "unknown"),
            "safe_retreat_complete": safe_retreat_complete,
            "rescan_required": bool(
                push_interrupted and safe_retreat_complete
            ),
            "safety_phase": push.get("safety_phase"),
            "offline_safety_contacts": push.get(
                "offline_safety_contacts",
                [],
            ),
        },
    )
