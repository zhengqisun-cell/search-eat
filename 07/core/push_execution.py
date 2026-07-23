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
    solve_push_waypoints,
)


# Offline/video telemetry / 离线与视频遥测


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
        self.site_id = int(self.model.site(self.plan.contact_site).id)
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
        site_xy = np.asarray(self.data.site_xpos[self.site_id], dtype=float)[:2]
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
            Flow: directly calls ``self.begin_phase``, ``float``, ``felt_force``, ``max``, ``motor_effort_proxy``, ``self.metrics``; contains 1 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``PushExecutionTelemetry.observe`` 实现观测步骤。
            输入：``self``、``mujoco``、``phase``。
            输出：返回 ``None``。
            流程：直接调用 ``self.begin_phase``、``float``、``felt_force``、``max``、``motor_effort_proxy``、``self.metrics``；包含 1 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """
        self.begin_phase(phase)
        self.force = float(felt_force(mujoco, self.model, self.data, self.blocker_geom_id))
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


def _push_contact_geom_ids(model) -> set[int]:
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

    names = set(getattr(cfg, "CLUTTER_PUSH_ALLOWED_CONTACT_GEOMS", ("fixed_pad_col", "moving_pad_col")))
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


def felt_force(mujoco, model, data, blocker_geom_id: int) -> float:
    """Implement the module's felt force operation.

    实现本模块的`felt``force`功能。

    English contract / 英文契约:
        Purpose: ``felt_force`` implements the felt force step.
        Inputs: ``mujoco``, ``model``, ``data``, ``blocker_geom_id``.
        Output: Returns ``float``.
        Flow: directly calls ``_finger_geom_ids``, ``np.zeros``, ``range``, ``int``, ``mujoco.mj_contactForce``, ``max``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``felt_force`` 实现`felt``force`步骤。
        输入：``mujoco``、``model``、``data``、``blocker_geom_id``。
        输出：返回 ``float``。
        流程：直接调用 ``_finger_geom_ids``、``np.zeros``、``range``、``int``、``mujoco.mj_contactForce``、``max``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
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
    track_force: bool = False,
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
    force_abort_threshold: float | None = None,
    effort_feedback: bool = False,
    contact_projection: float | None = None,
    motion_confirmation_distance: float | None = None,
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
        Inputs: ``mujoco``, ``model``, ``data``, ``waypoints``, ``blocker_geom_id``, ``hold``, ``track_force``, ``step_size``, ``guard_geom_ids``, ``allowed_contact_geom_ids``, ``tolerated_contact_geom_ids``, ``max_tolerated_penetration``, ``allowed_robot_contact_geom_ids``, ``tolerated_robot_contact_geom_ids``, ``stop_direction``, ``stop_projection``, ``stop_site_name``, ``initial_advance``, ``min_advance``, ``max_advance``, ``contact_advance``, ``force_abort_threshold``, ``effort_feedback``, ``contact_projection``, ``motion_confirmation_distance``, ``terminal_force_taper``, ``settle_tracking_max``, ``settle_samples``, ``phase``, ``viewer``, ``overlay``, ``telemetry``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``telemetry.begin_phase``, ``model.site``, ``np.asarray``, ``np.linalg.norm``, ``EffortMotionObserver``, ``float``; contains 39 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``run_joint_path`` 实现`run``joint`路径步骤。
        输入：``mujoco``、``model``、``data``、``waypoints``、``blocker_geom_id``、``hold``、``track_force``、``step_size``、``guard_geom_ids``、``allowed_contact_geom_ids``、``tolerated_contact_geom_ids``、``max_tolerated_penetration``、``allowed_robot_contact_geom_ids``、``tolerated_robot_contact_geom_ids``、``stop_direction``、``stop_projection``、``stop_site_name``、``initial_advance``、``min_advance``、``max_advance``、``contact_advance``、``force_abort_threshold``、``effort_feedback``、``contact_projection``、``motion_confirmation_distance``、``terminal_force_taper``、``settle_tracking_max``、``settle_samples``、``phase``、``viewer``、``overlay``、``telemetry``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``telemetry.begin_phase``、``model.site``、``np.asarray``、``np.linalg.norm``、``EffortMotionObserver``、``float``；包含 39 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    fmax = 0.0
    if telemetry is not None:
        telemetry.begin_phase(phase)
    site_id = model.site(stop_site_name).id if stop_direction is not None and stop_projection is not None else None
    stop_dir = None if stop_direction is None else np.asarray(stop_direction, dtype=float)[:2]
    if stop_dir is not None:
        stop_dir = stop_dir / (np.linalg.norm(stop_dir) + 1e-9)
    effort_observer = None
    if effort_feedback and site_id is not None and contact_projection is not None:
        effort_observer = EffortMotionObserver(float(contact_projection))
    taper_enabled = bool(
        terminal_force_taper
        and effort_observer is not None
        and site_id is not None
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
    force_abort_threshold = float(
        cfg.CLUTTER_FORCE_ABORT_THRESH
        if force_abort_threshold is None
        else force_abort_threshold
    )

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
        assert effort_observer is not None and site_id is not None and stop_dir is not None
        _, effort_now = motor_effort_proxy(data)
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
            force = felt_force(mujoco, model, data, blocker_geom_id)
            fmax = max(fmax, force)
            if force > force_abort_threshold:
                return {"status": "push_force_limit", "force": fmax, "contacts": [], "phase": phase}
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
                    return {"status": f"{phase}_collision", "force": fmax, "contacts": contacts, "phase": phase}
            _, effort_now = motor_effort_proxy(data)
            if effort_now <= effort_target:
                stable += 1
                if stable >= stable_needed:
                    break
            else:
                stable = 0

        projection = float(np.asarray(data.site_xpos[site_id], dtype=float)[:2] @ stop_dir)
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
                projection = float(np.asarray(data.site_xpos[site_id], dtype=float)[:2] @ stop_dir)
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
                projection = float(np.asarray(data.site_xpos[site_id], dtype=float)[:2] @ stop_dir)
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
            force = felt_force(mujoco, model, data, blocker_geom_id)
            _, effort_max = motor_effort_proxy(data)
            if track_force:
                fmax = max(fmax, force)
                if force > force_abort_threshold:
                    return {
                        "status": "push_force_limit",
                        "force": fmax,
                        "contacts": [],
                        "phase": phase,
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
                    return {"status": f"{phase}_collision", "force": fmax, "contacts": contacts, "phase": phase}
            if track_force and force > cfg.CLUTTER_FORCE_SLOW_THRESH:
                advance = max(advance * cfg.CLUTTER_SLOW_FACTOR, active_floor)
            else:
                advance = min(advance * cfg.CLUTTER_RECOVER_FACTOR, active_ceiling)
            if effort_observer is not None:
                projection = float(np.asarray(data.site_xpos[site_id], dtype=float)[:2] @ stop_dir)
                inferred_state = effort_observer.update(projection, effort_max)
                if telemetry is not None:
                    telemetry.motion_state = inferred_state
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
                    }
            if site_id is not None and stop_dir is not None and stop_projection is not None:
                site_xy = np.asarray(data.site_xpos[site_id], dtype=float)[:2]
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
                    }
    if taper_enabled:
        projection = float(np.asarray(data.site_xpos[site_id], dtype=float)[:2] @ stop_dir)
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
        force = felt_force(mujoco, model, data, blocker_geom_id)
        if track_force:
            fmax = max(fmax, force)
            if force > force_abort_threshold:
                return {
                    "status": "push_force_limit",
                    "force": fmax,
                    "contacts": [],
                    "phase": phase,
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
                return {"status": f"{phase}_collision", "force": fmax, "contacts": contacts, "phase": phase}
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
        return {
            "status": f"{phase}_unsettled",
            "force": fmax,
            "contacts": [],
            "phase": phase,
            "stopped_early": False,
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
    }


# Push phase orchestration and result contract / 推动阶段编排与结果契约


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
) -> dict[str, object]:
    """Execute one guarded push and return planning plus measured audit data.

    ``telemetry_callback`` receives the read-only telemetry object after every
    simulation step. It is intended for CSV/video audit and cannot change the
    planner or stopping logic.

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
        )
    q_above, q_pre, q_contact, q_end = waypoints
    max_err = max(float(err) for err in errors)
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
    push_contact_ids = _push_contact_geom_ids(model)
    forbidden_push_contact_ids = _push_forbidden_contact_geom_ids(model)
    adjacent_group_push = len(plan.group_members) > 1
    fixed_root_contact_ids = {
        int(geom_id)
        for geom_id in forbidden_push_contact_ids
        if model.geom(geom_id).name == "fixed_root_col"
    }
    root_graze_tolerance = float(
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
    approach = run_joint_path(
        mujoco,
        model,
        data,
        [eval_shapes.HOME, q_above, q_pre],
        blocker_geom_id,
        hold=45,
        guard_geom_ids=guard_ids,
        tolerated_contact_geom_ids={int(blocker_geom_id)},
        tolerated_robot_contact_geom_ids=push_contact_ids,
        max_tolerated_penetration=float(
            getattr(cfg, "CLUTTER_APPROACH_BLOCKER_CONTACT_TOLERANCE", 0.0)
        ),
        phase="approach",
        viewer=viewer,
        overlay=telemetry_overlay,
        telemetry=telemetry,
    )
    if approach["status"] != "ok":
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
        )

    precontact = run_joint_path(
        mujoco,
        model,
        data,
        [q_contact],
        blocker_geom_id,
        hold=int(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_MAX_HOLD", 200)),
        track_force=True,
        step_size=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_STEP", 0.001)),
        guard_geom_ids=guard_ids,
        tolerated_contact_geom_ids=(
            {int(blocker_geom_id)} if adjacent_group_push else None
        ),
        tolerated_robot_contact_geom_ids=(
            fixed_root_contact_ids if adjacent_group_push else None
        ),
        max_tolerated_penetration=(
            root_graze_tolerance if adjacent_group_push else 0.0
        ),
        stop_direction=plan.direction,
        stop_projection=plan.stop_projection,
        stop_site_name=plan.contact_site,
        initial_advance=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_ADVANCE", 0.03)),
        min_advance=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_MIN_ADVANCE", 0.02)),
        max_advance=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_ADVANCE", 0.03)),
        settle_tracking_max=float(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_TRACKING_MAX", 0.003)),
        settle_samples=int(getattr(cfg, "CLUTTER_PUSH_PRECONTACT_SETTLE_SAMPLES", 8)),
        phase="precontact",
        viewer=viewer,
        overlay=telemetry_overlay,
        telemetry=telemetry,
    )
    if precontact["status"] != "ok":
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
            extra={"precontact_force": float(precontact["force"])},
        )

    push = run_joint_path(
        mujoco,
        model,
        data,
        [q_end],
        blocker_geom_id,
        hold=140,
        track_force=True,
        step_size=cfg.CLUTTER_PUSH_STEP,
        guard_geom_ids=guard_ids,
        allowed_contact_geom_ids={int(blocker_geom_id)},
        allowed_robot_contact_geom_ids=push_contact_ids,
        # Group planning and execution share the same bounded fixed-root graze
        # cap against the selected blocker; the root is never the intended
        # pushing face. / 整组规划与执行对选中障碍共用同一
        # 固定根部轻擦上限，根部绝不是预期推面。
        tolerated_contact_geom_ids={int(blocker_geom_id)},
        tolerated_robot_contact_geom_ids=(
            fixed_root_contact_ids if adjacent_group_push else forbidden_push_contact_ids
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
        force_abort_threshold=float(
            getattr(
                cfg,
                "ADJACENT_GROUP_PUSH_FORCE_ABORT_THRESHOLD"
                if adjacent_group_push
                else "CLUTTER_FORCE_ABORT_THRESH",
                12.0 if adjacent_group_push else cfg.CLUTTER_FORCE_ABORT_THRESH,
            )
        ),
        effort_feedback=True,
        terminal_force_taper=True,
        contact_projection=float(
            np.dot(plan.contact, plan.direction)
            + getattr(cfg, "CLUTTER_PUSH_PRECONTACT_FACE_GAP", 0.008)
        ),
        motion_confirmation_distance=plan.lag_bound,
        phase="push",
        viewer=viewer,
        overlay=telemetry_overlay,
        telemetry=telemetry,
    )
    fmax = max(float(approach["force"]), float(precontact["force"]), float(push["force"]))
    telemetry.set_outcome(push)
    run_joint_path(
        mujoco,
        model,
        data,
        [eval_shapes.HOME],
        blocker_geom_id,
        hold=30,
        phase="retreat",
        viewer=viewer,
        overlay=telemetry_overlay,
        telemetry=telemetry,
    )
    return _push_result(
        plan,
        telemetry,
        errors,
        status=push["status"],
        force=fmax,
        approach_force=float(approach["force"]),
        push_force=float(push["force"]),
        contacts=push["contacts"],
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
            "sliding_effort_estimate": push.get("sliding_effort_estimate"),
            "terminal_effort_target": push.get("terminal_effort_target"),
            "terminal_effort_final": push.get("terminal_effort_final"),
            "terminal_release_steps": push.get("terminal_release_steps", 0),
            "terminal_position_error": push.get("terminal_position_error"),
        },
    )
