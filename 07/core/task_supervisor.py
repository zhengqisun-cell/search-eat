"""Own high-level task order through one temporal-state interface.

The supervisor is independent from perception, planning, MuJoCo, and robot
execution algorithms. Callers submit compact ``TaskEvidence`` through
``decide()``, execute the returned ``TaskDirective``, commit observable events
through ``advance()``, and retrieve one JSON-safe record through ``snapshot()``.

中文：通过一个时序状态接口拥有端到端任务顺序。本模块不依赖具体感知、
规划、MuJoCo 或机器人执行算法。调用方通过 ``decide()`` 提交紧凑证据并
执行唯一指令，再通过 ``advance()`` 提交可观测结果，最后由 ``snapshot()``
输出完整记录。

Inputs / 输入:
    ``TaskEvidence`` at decision seams and ``TaskEvent`` after observable
    transitions. / 决策接缝的任务证据和可观察转换后的任务事件。

Outputs / 输出:
    Authoritative ``TaskDirective`` values, transition audits, and a JSON-safe
    episode snapshot. / 权威任务指令、转换审计和可序列化回合快照。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping

import clear_action_coordinator


class TaskState(str, Enum):
    """Represent one high-level task phase. / 表示一个高层任务阶段。"""

    OBSERVE_WORKSPACE = "observe_workspace"
    SEARCH_TARGET = "search_target"
    REFINE_GEOMETRY = "refine_geometry"
    SELECT_CLEAR = "select_clear"
    EXECUTE_CLEAR = "execute_clear"
    VERIFY_CLEAR = "verify_clear"
    ASSESS_GRASP = "assess_grasp"
    EXECUTE_GRASP = "execute_grasp"
    VERIFY_LIFT = "verify_lift"
    DONE = "done"
    FAILED = "failed"


class TaskAction(str, Enum):
    """Name an event accepted by the temporal interface. / 命名时序接口事件。"""

    OBSERVE = "observe"
    SEARCH_TARGET = "search_target"
    REFINE_GEOMETRY = "refine_geometry"
    SELECT_CLEAR = "select_clear"
    EXECUTE_CLEAR = "execute_clear"
    CLEAR_RESULT = "clear_result"
    VERIFY_CLEAR = "verify_clear"
    ASSESS_GRASP = "assess_grasp"
    EXECUTE_GRASP = "execute_grasp"
    VERIFY_LIFT = "verify_lift"
    TERMINATE_SUCCESS = "terminate_success"
    TERMINATE_FAILURE = "terminate_failure"


class TaskGoal(str, Enum):
    """Define the evidence required for a successful exit. / 定义成功退出证据。"""

    STABLE_LIFT = "stable_lift"
    TARGET_EXPOSED = "target_exposed"
    WORKSPACE_SURVEY = "workspace_survey"


class DecisionPoint(str, Enum):
    """Identify the workflow seam requesting one decision. / 标识请求决策的接缝。"""

    POST_SCAN = "post_scan"
    POST_TARGET_ANALYSIS = "post_target_analysis"
    POST_GRASP = "post_grasp"


class TaskDirectiveKind(str, Enum):
    """Name one authoritative high-level workflow command. / 命名一个权威高层指令。"""

    CONTINUE_ANALYSIS = "continue_analysis"
    VERIFY_CLEAR = "verify_clear"
    COMPLETE_WORKSPACE_SURVEY = "complete_workspace_survey"
    REFINE_TARGET = "refine_target"
    SEARCH_CLEAR = "search_clear"
    CLEAR_TARGET_WORKSPACE = "clear_target_workspace"
    COMPLETE_TARGET_EXPOSURE = "complete_target_exposure"
    ASSESS_GRASP = "assess_grasp"
    RETRY_OBSERVATION = "retry_observation"
    RETRY_GRASP = "retry_grasp"
    REACTIVE_CLEAR = "reactive_clear"
    COMPLETE_TASK = "complete_task"
    FAIL = "fail"


@dataclass(frozen=True)
class TaskEvidence:
    """Carry only facts needed to choose the next high-level stage.

    Fields are grouped by ``point``; irrelevant fields retain conservative
    defaults.  The supervisor decides priority, while workflow adapters compute
    perception- or executor-specific facts.

    中文：只携带选择下一高层阶段所需事实。字段按 ``point`` 分组，无关字段
    保持保守默认值。监督器决定优先级，工作流适配层只计算感知或执行事实。
    """

    point: DecisionPoint
    cycle: int
    scene_epoch: int
    workspace_survey_requested: bool = False
    workspace_survey_ready: bool = False
    workspace_survey_reason: str = "workspace_survey_incomplete"
    clear_verification_pending: bool = False
    scan_failure_reason: str = ""
    survey_gate_required: bool = False
    survey_gate_ready: bool = True
    observation_only_refinement_completed: bool = False
    target_refinement_required: bool = False
    target_surface_unresolved: bool = False
    target_search_required: bool = False
    target_search_enabled: bool = True
    target_search_failure_reason: str = "target_search_exhausted"
    workspace_clear_required: bool = False
    workspace_clear_failure_reason: str = "scene_action_budget_exhausted"
    target_exposure_requested: bool = False
    grasp_success: bool = False
    direct_grasp_probe: bool = False
    corridor_clear_requested: bool = False
    clearing_enabled: bool = True
    max_scene_actions: int = 0
    grasp_attempts: int = 0
    max_grasp_attempts: int = 0
    postclose_failures: int = 0
    max_postclose_failures: int = 0
    active_view_planning: bool = False
    reactive_rescans: int = 0
    grasp_corridor_present: bool = False
    non_target_interference: bool = False
    failure_reason: str = ""
    detail: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskDirective:
    """Tell the workflow exactly one next high-level action.

    中文：向工作流返回唯一的下一高层动作。
    """

    kind: TaskDirectiveKind
    reason: str
    detail: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskEvent:
    """Describe one observable transition request.

    中文：描述一次可观察的状态转换请求；未提供的字段不会被推测为真。
    """

    action: TaskAction
    cycle: int
    scene_epoch: int
    action_id: int | None = None
    target_visible: bool = False
    grasp_ready: bool = False
    blocker_present: bool = False
    scene_changed: bool = False
    stable_lift: bool = False
    failure_reason: str = ""
    detail: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class TemporalDirective:
    """Return the audit result without commanding robot motion.

    中文：返回审计结果而不直接命令机器人运动。
    """

    allowed: bool
    previous_state: TaskState
    current_state: TaskState
    required_actions: tuple[TaskAction, ...]
    violations: tuple[str, ...] = ()


class TemporalTaskSupervisor:
    """Choose high-level stages and check temporal invariants.

    ``decide`` owns stage priority, ``advance`` commits observable transitions,
    and ``snapshot`` exposes the complete record.  The contained clear-action
    coordinator owns its specialized cross-cycle transaction state.

    中文：选择高层阶段并检查任务时序不变量。``decide`` 独占阶段优先级，
    ``advance`` 提交可观察转换，``snapshot`` 输出完整记录；内部清障协调器
    独占清障事务的跨周期状态。
    """

    def __init__(
        self,
        *,
        goal: TaskGoal = TaskGoal.STABLE_LIFT,
    ) -> None:
        """Initialize authoritative task and clear state. / 初始化权威任务与清障状态。"""

        self.goal = goal
        self.state = TaskState.OBSERVE_WORKSPACE
        self.clear = clear_action_coordinator.ClearActionCoordinator()
        self._trace: list[dict[str, object]] = []
        self._decisions: list[dict[str, object]] = []
        self._violations: list[dict[str, object]] = []
        self._pending_clear_action_id: int | None = None
        self._pending_clear_observed = False
        self._observation_required_after_change = False
        self._last_action_id = 0
        self._last_scene_epoch = 0
        self._terminated = False

    def decide(self, evidence: TaskEvidence) -> TaskDirective:
        """Choose and record the sole next high-level stage.

        Inputs / 输入:
            Compact facts for one named decision seam. / 一个命名决策接缝的事实。
        Output / 输出:
            One authoritative directive; the caller must not run a competing
            legacy stage branch. / 唯一权威指令；调用方不得再运行竞争旧分支。
        """

        if self._terminated:
            directive = TaskDirective(
                TaskDirectiveKind.FAIL,
                "decision_after_termination",
            )
        elif self.state == TaskState.FAILED:
            directive = TaskDirective(
                TaskDirectiveKind.FAIL,
                "decision_after_failure",
            )
        elif evidence.point == DecisionPoint.POST_SCAN:
            directive = self._decide_post_scan(evidence)
        elif evidence.point == DecisionPoint.POST_TARGET_ANALYSIS:
            directive = self._decide_post_target_analysis(evidence)
        elif evidence.point == DecisionPoint.POST_GRASP:
            directive = self._decide_post_grasp(evidence)
        else:
            directive = TaskDirective(
                TaskDirectiveKind.FAIL,
                "unknown_decision_point",
            )
        self._apply_directive(directive)
        self._decisions.append(
            {
                "index": len(self._decisions),
                "point": evidence.point.value,
                "cycle": int(evidence.cycle),
                "scene_epoch": int(evidence.scene_epoch),
                "kind": directive.kind.value,
                "reason": directive.reason,
                "detail": dict(directive.detail),
            }
        )
        return directive

    def advance(self, event: TaskEvent) -> TemporalDirective:
        """Validate and record one event, then return the next legal actions.

        ``allowed`` reports whether execution followed the authoritative model.
        中文：``allowed`` 表示执行结果是否遵守权威时序模型。
        """

        previous = self.state
        violations = self._validate(event)
        if not violations:
            self._apply(event)
        for code in violations:
            self._violations.append(
                {
                    "event_index": len(self._trace),
                    "cycle": int(event.cycle),
                    "action": event.action.value,
                    "code": code,
                }
            )
        self._trace.append(self._event_json(event, previous, violations))
        return TemporalDirective(
            allowed=not violations,
            previous_state=previous,
            current_state=self.state,
            required_actions=self._required_actions(),
            violations=tuple(violations),
        )

    def snapshot(self) -> dict[str, object]:
        """Return the complete JSON-safe temporal audit. / 返回完整可序列化审计。"""

        return {
            "model": "task_temporal_supervisor_v3",
            "mode": "authoritative",
            "goal": self.goal.value,
            "state": self.state.value,
            "terminated": self._terminated,
            "valid": not self._violations,
            "pending_clear_action_id": self._pending_clear_action_id,
            "required_actions": [item.value for item in self._required_actions()],
            "invariants": [
                "illegal event -> state unchanged",
                "scene_change -> next(observe)",
                "execute_grasp -> target_visible and grasp_ready",
                "execute_clear -> blocker_present",
                "execute_clear -> observe -> verify_clear",
                "stable_lift_goal_success -> stable_lift",
            ],
            "violations": list(self._violations),
            "decisions": list(self._decisions),
            "trace": list(self._trace),
            "clear_action_coordinator": self.clear.to_json(),
        }

    def _decide_post_scan(self, evidence: TaskEvidence) -> TaskDirective:
        """Choose the first stage after one fused scan. / 选择融合扫描后的首个阶段。"""

        if evidence.workspace_survey_requested:
            return TaskDirective(
                TaskDirectiveKind.COMPLETE_WORKSPACE_SURVEY,
                (
                    "workspace_survey_complete"
                    if evidence.workspace_survey_ready
                    else evidence.workspace_survey_reason
                ),
                {"success": evidence.workspace_survey_ready},
            )
        if evidence.clear_verification_pending:
            return TaskDirective(
                TaskDirectiveKind.VERIFY_CLEAR,
                "pending_clear_requires_fresh_verification",
            )
        if evidence.scan_failure_reason:
            return TaskDirective(
                TaskDirectiveKind.FAIL,
                evidence.scan_failure_reason,
            )
        if evidence.survey_gate_required and not evidence.survey_gate_ready:
            if evidence.observation_only_refinement_completed:
                return TaskDirective(
                    TaskDirectiveKind.RETRY_OBSERVATION,
                    "survey_retry_after_geometry_refinement",
                )
            return TaskDirective(
                TaskDirectiveKind.FAIL,
                "physical_action_before_survey_gate",
            )
        return TaskDirective(
            TaskDirectiveKind.CONTINUE_ANALYSIS,
            "scan_accepted_for_target_analysis",
        )

    def _decide_post_target_analysis(
        self,
        evidence: TaskEvidence,
    ) -> TaskDirective:
        """Choose refinement, clearing, or grasp after target analysis.

        中文：在目标分析后选择补扫、清障或抓取。
        """

        if evidence.target_refinement_required:
            return TaskDirective(
                TaskDirectiveKind.REFINE_TARGET,
                "target_completion_refinement_required",
            )
        if evidence.target_surface_unresolved:
            return TaskDirective(
                TaskDirectiveKind.FAIL,
                "target_surface_unresolved",
            )
        if evidence.target_search_required:
            search_available = bool(
                evidence.target_search_enabled
                and self._clear_budget_available(evidence)
            )
            return TaskDirective(
                (
                    TaskDirectiveKind.SEARCH_CLEAR
                    if search_available
                    else TaskDirectiveKind.FAIL
                ),
                (
                    "target_search_clear_required"
                    if search_available
                    else evidence.target_search_failure_reason
                ),
            )
        if evidence.workspace_clear_required:
            workspace_clear_available = self._clear_budget_available(evidence)
            return TaskDirective(
                (
                    TaskDirectiveKind.CLEAR_TARGET_WORKSPACE
                    if workspace_clear_available
                    else TaskDirectiveKind.FAIL
                ),
                (
                    "target_workspace_clear_required"
                    if workspace_clear_available
                    else evidence.workspace_clear_failure_reason
                ),
            )
        if evidence.target_exposure_requested:
            return TaskDirective(
                TaskDirectiveKind.COMPLETE_TARGET_EXPOSURE,
                "target_exposure_audit_required",
            )
        return TaskDirective(
            TaskDirectiveKind.ASSESS_GRASP,
            "target_ready_for_grasp_assessment",
        )

    def _decide_post_grasp(self, evidence: TaskEvidence) -> TaskDirective:
        """Choose success, retry, reactive clear, or failure after grasping.

        中文：在抓取后选择成功、重试、反应式清障或失败。
        """

        if evidence.grasp_success:
            return TaskDirective(TaskDirectiveKind.COMPLETE_TASK, "stable_lift")
        if evidence.direct_grasp_probe:
            if evidence.corridor_clear_requested:
                return TaskDirective(
                    TaskDirectiveKind.REACTIVE_CLEAR,
                    "direct_grasp_corridor_clear_required",
                )
            return TaskDirective(
                TaskDirectiveKind.RETRY_OBSERVATION,
                "direct_grasp_requires_workspace_recovery",
            )
        retryable_grasp = bool(
            evidence.failure_reason
            in {"dropped_or_not_lifted", "no_grasp_contact", "preclose_collision"}
            and evidence.grasp_attempts < evidence.max_grasp_attempts
            and evidence.postclose_failures < evidence.max_postclose_failures
        )
        if retryable_grasp:
            return TaskDirective(
                TaskDirectiveKind.RETRY_GRASP,
                "retryable_grasp_failure",
            )
        reactive_clear_allowed = bool(
            self._clear_budget_available(evidence)
            and (
                evidence.failure_reason
                in {
                    "preclose_clutter_collision",
                    "non_target_contact",
                    "non_target_motion",
                    "non_target_contact_or_motion",
                    "no_candidate_satisfied_non_target_constraints",
                    "no_grasp_contact",
                }
                or evidence.non_target_interference
            )
        )
        if not reactive_clear_allowed:
            return TaskDirective(
                TaskDirectiveKind.FAIL,
                evidence.failure_reason or "grasp_failed_without_recovery",
            )
        if (
            evidence.active_view_planning
            and evidence.reactive_rescans < 1
            and not evidence.grasp_corridor_present
        ):
            return TaskDirective(
                TaskDirectiveKind.RETRY_OBSERVATION,
                "reactive_rescan_before_clear",
            )
        return TaskDirective(
            TaskDirectiveKind.REACTIVE_CLEAR,
            "reactive_clear_required",
        )

    def _clear_budget_available(self, evidence: TaskEvidence) -> bool:
        """Return whether one more physical clear may start. / 判断是否还能开始清障。"""

        return bool(
            evidence.clearing_enabled
            and self.clear.action_budget_used < max(0, int(evidence.max_scene_actions))
        )

    def _apply_directive(self, directive: TaskDirective) -> None:
        """Reflect an authoritative directive in the task state. / 将权威指令映射到状态。"""

        self.state = {
            TaskDirectiveKind.CONTINUE_ANALYSIS: TaskState.OBSERVE_WORKSPACE,
            TaskDirectiveKind.VERIFY_CLEAR: TaskState.VERIFY_CLEAR,
            TaskDirectiveKind.COMPLETE_WORKSPACE_SURVEY: TaskState.OBSERVE_WORKSPACE,
            TaskDirectiveKind.REFINE_TARGET: TaskState.REFINE_GEOMETRY,
            TaskDirectiveKind.SEARCH_CLEAR: TaskState.SEARCH_TARGET,
            TaskDirectiveKind.CLEAR_TARGET_WORKSPACE: TaskState.SELECT_CLEAR,
            TaskDirectiveKind.COMPLETE_TARGET_EXPOSURE: TaskState.OBSERVE_WORKSPACE,
            TaskDirectiveKind.ASSESS_GRASP: TaskState.ASSESS_GRASP,
            TaskDirectiveKind.RETRY_OBSERVATION: TaskState.OBSERVE_WORKSPACE,
            TaskDirectiveKind.RETRY_GRASP: TaskState.ASSESS_GRASP,
            TaskDirectiveKind.REACTIVE_CLEAR: TaskState.SELECT_CLEAR,
            TaskDirectiveKind.COMPLETE_TASK: TaskState.VERIFY_LIFT,
            TaskDirectiveKind.FAIL: TaskState.FAILED,
        }[directive.kind]

    def _validate(self, event: TaskEvent) -> list[str]:
        """Return invariant violations without mutating state. / 无副作用检查违规。"""

        violations: list[str] = []
        required_actions = self._required_actions()
        if event.action not in required_actions:
            violations.append(
                f"illegal_state_transition:{self.state.value}->{event.action.value}"
            )
        if self._terminated:
            violations.append("action_after_termination")
        if int(event.scene_epoch) < self._last_scene_epoch:
            violations.append("scene_epoch_regressed")
        if (
            self._observation_required_after_change
            and event.action
            not in {TaskAction.OBSERVE, TaskAction.TERMINATE_FAILURE}
        ):
            violations.append("scene_change_not_followed_by_observation")
        if event.action == TaskAction.EXECUTE_CLEAR:
            if not event.blocker_present:
                violations.append("clear_without_observed_blocker")
            if self._pending_clear_action_id is not None:
                violations.append("clear_started_before_previous_verification")
        if event.action == TaskAction.CLEAR_RESULT:
            if event.action_id is None:
                violations.append("clear_action_id_missing")
            elif int(event.action_id) <= self._last_action_id:
                violations.append("clear_action_id_not_monotonic")
        if event.action == TaskAction.VERIFY_CLEAR:
            if self._pending_clear_action_id is None:
                violations.append("verification_without_pending_clear")
            elif event.action_id != self._pending_clear_action_id:
                violations.append("verification_action_id_mismatch")
            if not self._pending_clear_observed:
                violations.append("verification_without_fresh_observation")
        if event.action == TaskAction.EXECUTE_GRASP:
            if not event.target_visible:
                violations.append("grasp_without_visible_target")
            if not event.grasp_ready:
                violations.append("grasp_without_ready_workspace")
        if event.action == TaskAction.TERMINATE_SUCCESS:
            if self.goal == TaskGoal.STABLE_LIFT and not event.stable_lift:
                violations.append("success_without_stable_lift")
        if event.action == TaskAction.TERMINATE_FAILURE and not event.failure_reason:
            violations.append("failure_without_reason")
        return violations

    def _apply(self, event: TaskEvent) -> None:
        """Advance audit state after validation. / 在校验后推进审计状态。"""

        self._last_scene_epoch = max(self._last_scene_epoch, int(event.scene_epoch))
        if event.action == TaskAction.OBSERVE:
            self.state = (
                TaskState.VERIFY_CLEAR
                if self._pending_clear_action_id is not None
                else TaskState.OBSERVE_WORKSPACE
            )
            if self._pending_clear_action_id is not None:
                self._pending_clear_observed = True
            self._observation_required_after_change = False
        elif event.action == TaskAction.SEARCH_TARGET:
            self.state = TaskState.SEARCH_TARGET
        elif event.action == TaskAction.REFINE_GEOMETRY:
            self.state = TaskState.REFINE_GEOMETRY
        elif event.action == TaskAction.SELECT_CLEAR:
            self.state = TaskState.SELECT_CLEAR
        elif event.action == TaskAction.EXECUTE_CLEAR:
            self.state = TaskState.EXECUTE_CLEAR
        elif event.action == TaskAction.CLEAR_RESULT:
            self.state = TaskState.VERIFY_CLEAR
            self._pending_clear_action_id = event.action_id
            self._pending_clear_observed = False
            if event.action_id is not None:
                self._last_action_id = max(self._last_action_id, int(event.action_id))
            self._observation_required_after_change = bool(event.scene_changed)
        elif event.action == TaskAction.VERIFY_CLEAR:
            self.state = TaskState.OBSERVE_WORKSPACE
            self._pending_clear_action_id = None
            self._pending_clear_observed = False
            self._observation_required_after_change = False
        elif event.action == TaskAction.ASSESS_GRASP:
            self.state = TaskState.ASSESS_GRASP
        elif event.action == TaskAction.EXECUTE_GRASP:
            self.state = TaskState.EXECUTE_GRASP
        elif event.action == TaskAction.VERIFY_LIFT:
            self.state = TaskState.VERIFY_LIFT
        elif event.action == TaskAction.TERMINATE_SUCCESS:
            self.state = TaskState.DONE
            self._terminated = True
        elif event.action == TaskAction.TERMINATE_FAILURE:
            self.state = TaskState.FAILED
            self._terminated = True

    def _required_actions(self) -> tuple[TaskAction, ...]:
        """Return legal next actions for audit and debugging. / 返回合法后继动作。"""

        if self._terminated:
            return ()
        if self._observation_required_after_change:
            return (TaskAction.OBSERVE, TaskAction.TERMINATE_FAILURE)
        if self._pending_clear_action_id is not None:
            if self._pending_clear_observed:
                return (TaskAction.VERIFY_CLEAR, TaskAction.TERMINATE_FAILURE)
            return (TaskAction.OBSERVE, TaskAction.TERMINATE_FAILURE)
        return {
            TaskState.OBSERVE_WORKSPACE: (
                TaskAction.OBSERVE,
                TaskAction.SEARCH_TARGET,
                TaskAction.SELECT_CLEAR,
                TaskAction.ASSESS_GRASP,
                TaskAction.TERMINATE_SUCCESS,
                TaskAction.TERMINATE_FAILURE,
            ),
            TaskState.SEARCH_TARGET: (
                TaskAction.SEARCH_TARGET,
                TaskAction.OBSERVE,
                TaskAction.SELECT_CLEAR,
                TaskAction.ASSESS_GRASP,
                TaskAction.TERMINATE_FAILURE,
            ),
            TaskState.REFINE_GEOMETRY: (
                TaskAction.OBSERVE,
                TaskAction.SELECT_CLEAR,
                TaskAction.TERMINATE_FAILURE,
            ),
            TaskState.SELECT_CLEAR: (
                TaskAction.SELECT_CLEAR,
                TaskAction.EXECUTE_CLEAR,
                TaskAction.REFINE_GEOMETRY,
                TaskAction.OBSERVE,
                TaskAction.TERMINATE_FAILURE,
            ),
            TaskState.ASSESS_GRASP: (
                TaskAction.ASSESS_GRASP,
                TaskAction.EXECUTE_GRASP,
                TaskAction.SELECT_CLEAR,
                TaskAction.OBSERVE,
                TaskAction.TERMINATE_FAILURE,
            ),
            TaskState.EXECUTE_GRASP: (
                TaskAction.VERIFY_LIFT,
                TaskAction.TERMINATE_FAILURE,
            ),
            TaskState.VERIFY_LIFT: (
                TaskAction.ASSESS_GRASP,
                TaskAction.TERMINATE_SUCCESS,
                TaskAction.TERMINATE_FAILURE,
            ),
            TaskState.EXECUTE_CLEAR: (
                TaskAction.CLEAR_RESULT,
                TaskAction.REFINE_GEOMETRY,
                TaskAction.TERMINATE_FAILURE,
            ),
            TaskState.VERIFY_CLEAR: (TaskAction.OBSERVE,),
            TaskState.DONE: (),
            TaskState.FAILED: (TaskAction.TERMINATE_FAILURE,),
        }[self.state]

    def _event_json(
        self,
        event: TaskEvent,
        previous: TaskState,
        violations: list[str],
    ) -> dict[str, object]:
        """Serialize one event without leaking mutable state. / 序列化单个事件。"""

        return {
            "index": len(self._trace),
            "cycle": int(event.cycle),
            "action": event.action.value,
            "previous_state": previous.value,
            "current_state": self.state.value,
            "scene_epoch": int(event.scene_epoch),
            "action_id": event.action_id,
            "target_visible": bool(event.target_visible),
            "grasp_ready": bool(event.grasp_ready),
            "blocker_present": bool(event.blocker_present),
            "scene_changed": bool(event.scene_changed),
            "stable_lift": bool(event.stable_lift),
            "failure_reason": str(event.failure_reason),
            "detail": dict(event.detail),
            "violations": list(violations),
        }
