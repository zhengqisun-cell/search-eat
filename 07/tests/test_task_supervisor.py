"""Tests for the behavior-neutral temporal task supervisor.

Inputs / 输入:
    Synthetic task events with no MuJoCo or planner dependency.
    / 不依赖 MuJoCo 或规划器的合成任务事件。

Outputs / 输出:
    Assertions for legal traces, invariant violations, and JSON snapshots.
    / 对合法轨迹、时序违规和 JSON 快照的断言。
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest


ROOT_07 = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT_07 / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

import task_supervisor


class TemporalTaskSupervisorTests(unittest.TestCase):
    """Exercise decision, transition, and snapshot interfaces. / 测试监督器接口。"""

    def event(
        self,
        action: task_supervisor.TaskAction,
        **overrides: object,
    ) -> task_supervisor.TaskEvent:
        """Build one compact event for a test trace. / 构造一个紧凑测试事件。"""

        values: dict[str, object] = {
            "action": action,
            "cycle": 1,
            "scene_epoch": 0,
        }
        values.update(overrides)
        return task_supervisor.TaskEvent(**values)

    def evidence(
        self,
        point: task_supervisor.DecisionPoint,
        **overrides: object,
    ) -> task_supervisor.TaskEvidence:
        """Build compact decision evidence. / 构造紧凑决策证据。"""

        values: dict[str, object] = {
            "point": point,
            "cycle": 1,
            "scene_epoch": 0,
        }
        values.update(overrides)
        return task_supervisor.TaskEvidence(**values)

    def authorize_clear(
        self,
        supervisor: task_supervisor.TemporalTaskSupervisor,
        *,
        search: bool = False,
    ) -> None:
        """Advance to the stable physical-clear state. / 推进到稳定物理清障状态。"""

        supervisor.advance(self.event(task_supervisor.TaskAction.OBSERVE))
        if search:
            supervisor.advance(self.event(task_supervisor.TaskAction.SEARCH_TARGET))
        supervisor.advance(
            self.event(
                task_supervisor.TaskAction.SELECT_CLEAR,
                blocker_present=True,
            )
        )
        result = supervisor.advance(
            self.event(
                task_supervisor.TaskAction.EXECUTE_CLEAR,
                blocker_present=True,
            )
        )
        self.assertTrue(result.allowed)
        self.assertEqual(task_supervisor.TaskState.EXECUTE_CLEAR, supervisor.state)

    def test_valid_clear_and_grasp_trace_has_no_violations(self) -> None:
        """Accept observe-clear-verify-grasp-lift order. / 接受完整合法顺序。"""

        supervisor = task_supervisor.TemporalTaskSupervisor()
        events = (
            self.event(task_supervisor.TaskAction.OBSERVE),
            self.event(task_supervisor.TaskAction.SEARCH_TARGET),
            self.event(task_supervisor.TaskAction.SELECT_CLEAR, blocker_present=True),
            self.event(
                task_supervisor.TaskAction.EXECUTE_CLEAR,
                blocker_present=True,
            ),
            self.event(
                task_supervisor.TaskAction.CLEAR_RESULT,
                action_id=1,
                scene_epoch=1,
                scene_changed=True,
            ),
            self.event(task_supervisor.TaskAction.OBSERVE, scene_epoch=1),
            self.event(
                task_supervisor.TaskAction.VERIFY_CLEAR,
                action_id=1,
                scene_epoch=1,
            ),
            self.event(
                task_supervisor.TaskAction.ASSESS_GRASP,
                target_visible=True,
                grasp_ready=True,
                scene_epoch=1,
            ),
            self.event(
                task_supervisor.TaskAction.EXECUTE_GRASP,
                target_visible=True,
                grasp_ready=True,
                scene_epoch=1,
            ),
            self.event(
                task_supervisor.TaskAction.VERIFY_LIFT,
                stable_lift=True,
                scene_epoch=1,
            ),
            self.event(
                task_supervisor.TaskAction.TERMINATE_SUCCESS,
                stable_lift=True,
                scene_epoch=1,
            ),
        )
        directives = [supervisor.advance(event) for event in events]

        self.assertTrue(all(item.allowed for item in directives))
        self.assertEqual(task_supervisor.TaskState.DONE, supervisor.state)
        self.assertTrue(supervisor.snapshot()["valid"])

    def test_scene_change_requires_fresh_observation_before_verification(self) -> None:
        """Detect verification immediately after scene change. / 检出变场景后直接验证。"""

        supervisor = task_supervisor.TemporalTaskSupervisor()
        self.authorize_clear(supervisor)
        supervisor.advance(
            self.event(
                task_supervisor.TaskAction.CLEAR_RESULT,
                blocker_present=True,
                action_id=1,
                scene_epoch=1,
                scene_changed=True,
            )
        )
        result = supervisor.advance(
            self.event(
                task_supervisor.TaskAction.VERIFY_CLEAR,
                action_id=1,
                scene_epoch=1,
            )
        )

        self.assertFalse(result.allowed)
        self.assertIn("scene_change_not_followed_by_observation", result.violations)
        self.assertIn("verification_without_fresh_observation", result.violations)
        self.assertEqual(task_supervisor.TaskState.VERIFY_CLEAR, supervisor.state)

    def test_clear_requires_blocker_and_monotonic_action_id(self) -> None:
        """Reject missing blocker evidence and reused IDs. / 拒绝无障碍证据和复用编号。"""

        supervisor = task_supervisor.TemporalTaskSupervisor()
        supervisor.advance(self.event(task_supervisor.TaskAction.OBSERVE))
        supervisor.advance(
            self.event(task_supervisor.TaskAction.SELECT_CLEAR, blocker_present=True)
        )
        first = supervisor.advance(
            self.event(task_supervisor.TaskAction.EXECUTE_CLEAR)
        )
        self.assertEqual(task_supervisor.TaskState.SELECT_CLEAR, supervisor.state)
        second = supervisor.advance(
            self.event(
                task_supervisor.TaskAction.EXECUTE_CLEAR,
                blocker_present=True,
            )
        )
        first_result = supervisor.advance(
            self.event(task_supervisor.TaskAction.CLEAR_RESULT, action_id=1)
        )
        supervisor.advance(self.event(task_supervisor.TaskAction.OBSERVE))
        supervisor.advance(
            self.event(task_supervisor.TaskAction.VERIFY_CLEAR, action_id=1)
        )
        supervisor.advance(
            self.event(task_supervisor.TaskAction.SELECT_CLEAR, blocker_present=True)
        )
        supervisor.advance(
            self.event(
                task_supervisor.TaskAction.EXECUTE_CLEAR,
                blocker_present=True,
            )
        )
        reused = supervisor.advance(
            self.event(task_supervisor.TaskAction.CLEAR_RESULT, action_id=1)
        )

        self.assertIn("clear_without_observed_blocker", first.violations)
        self.assertTrue(second.allowed)
        self.assertTrue(first_result.allowed)
        self.assertIn("clear_action_id_not_monotonic", reused.violations)
        self.assertEqual(task_supervisor.TaskState.EXECUTE_CLEAR, supervisor.state)

    def test_grasp_requires_visible_ready_target(self) -> None:
        """Reject grasp execution without its observation contract. / 拒绝无就绪证据抓取。"""

        supervisor = task_supervisor.TemporalTaskSupervisor()
        supervisor.advance(self.event(task_supervisor.TaskAction.OBSERVE))
        supervisor.advance(self.event(task_supervisor.TaskAction.ASSESS_GRASP))
        result = supervisor.advance(
            self.event(task_supervisor.TaskAction.EXECUTE_GRASP)
        )

        self.assertEqual(
            {
                "grasp_without_visible_target",
                "grasp_without_ready_workspace",
            },
            set(result.violations),
        )

    def test_verification_must_match_pending_action(self) -> None:
        """Reject stale verification IDs after a fresh scan. / 拒绝重扫后的过期验证编号。"""

        supervisor = task_supervisor.TemporalTaskSupervisor()
        self.authorize_clear(supervisor)
        supervisor.advance(
            self.event(
                task_supervisor.TaskAction.CLEAR_RESULT,
                blocker_present=True,
                action_id=2,
            )
        )
        supervisor.advance(self.event(task_supervisor.TaskAction.OBSERVE))
        result = supervisor.advance(
            self.event(task_supervisor.TaskAction.VERIFY_CLEAR, action_id=1)
        )

        self.assertIn("verification_action_id_mismatch", result.violations)
        self.assertEqual(task_supervisor.TaskState.VERIFY_CLEAR, supervisor.state)

    def test_success_evidence_depends_on_episode_goal(self) -> None:
        """Require lift only for full grasp episodes. / 仅完整抓取回合要求稳定抬升。"""

        full = task_supervisor.TemporalTaskSupervisor()
        diagnostic = task_supervisor.TemporalTaskSupervisor(
            goal=task_supervisor.TaskGoal.TARGET_EXPOSED
        )

        full.advance(self.event(task_supervisor.TaskAction.OBSERVE))
        diagnostic.advance(self.event(task_supervisor.TaskAction.OBSERVE))

        full_result = full.advance(
            self.event(task_supervisor.TaskAction.TERMINATE_SUCCESS)
        )
        diagnostic_result = diagnostic.advance(
            self.event(task_supervisor.TaskAction.TERMINATE_SUCCESS)
        )

        self.assertIn("success_without_stable_lift", full_result.violations)
        self.assertTrue(diagnostic_result.allowed)
        self.assertEqual(task_supervisor.TaskState.OBSERVE_WORKSPACE, full.state)

    def test_snapshot_is_json_serializable_and_authoritative(self) -> None:
        """Expose a stable JSON record and authority mode. / 输出稳定记录及权限模式。"""

        supervisor = task_supervisor.TemporalTaskSupervisor()
        supervisor.advance(self.event(task_supervisor.TaskAction.OBSERVE))
        snapshot = supervisor.snapshot()

        json.dumps(snapshot)
        self.assertEqual("authoritative", snapshot["mode"])
        self.assertEqual("task_temporal_supervisor_v3", snapshot["model"])
        self.assertIn("required_actions", snapshot)
        self.assertIn("clear_action_coordinator", snapshot)

    def test_illegal_grasp_does_not_mutate_state(self) -> None:
        """Reject an out-of-order grasp without applying it. / 拒绝乱序抓取且不变状态。"""

        supervisor = task_supervisor.TemporalTaskSupervisor()
        result = supervisor.advance(
            self.event(
                task_supervisor.TaskAction.EXECUTE_GRASP,
                target_visible=True,
                grasp_ready=True,
            )
        )

        self.assertFalse(result.allowed)
        self.assertIn(
            "illegal_state_transition:observe_workspace->execute_grasp",
            result.violations,
        )
        self.assertEqual(task_supervisor.TaskState.OBSERVE_WORKSPACE, supervisor.state)

    def test_failed_state_cannot_resume_with_observe_or_decide(self) -> None:
        """Keep FAILED absorbing until failure termination. / 失败态只能终止，不能恢复。"""

        supervisor = task_supervisor.TemporalTaskSupervisor()
        directive = supervisor.decide(
            self.evidence(
                task_supervisor.DecisionPoint.POST_SCAN,
                scan_failure_reason="dynamic_coverage_unreachable",
            )
        )
        self.assertEqual(task_supervisor.TaskDirectiveKind.FAIL, directive.kind)
        observe = supervisor.advance(self.event(task_supervisor.TaskAction.OBSERVE))
        retry = supervisor.decide(
            self.evidence(task_supervisor.DecisionPoint.POST_TARGET_ANALYSIS)
        )

        self.assertFalse(observe.allowed)
        self.assertEqual(task_supervisor.TaskState.FAILED, supervisor.state)
        self.assertEqual(task_supervisor.TaskDirectiveKind.FAIL, retry.kind)
        self.assertEqual("decision_after_failure", retry.reason)

        terminated = supervisor.advance(
            self.event(
                task_supervisor.TaskAction.TERMINATE_FAILURE,
                failure_reason="dynamic_coverage_unreachable",
            )
        )
        self.assertTrue(terminated.allowed)
        self.assertTrue(supervisor.snapshot()["terminated"])

    def test_post_scan_priority_matches_frozen_workflow_order(self) -> None:
        """Preserve survey, verification, failure, then gate priority.

        中文：保持“诊断退出、清障验证、扫描失败、覆盖门”的冻结优先级。
        """

        cases = (
            (
                self.evidence(
                    task_supervisor.DecisionPoint.POST_SCAN,
                    workspace_survey_requested=True,
                    workspace_survey_ready=True,
                    clear_verification_pending=True,
                    scan_failure_reason="dynamic_coverage_unreachable",
                ),
                task_supervisor.TaskDirectiveKind.COMPLETE_WORKSPACE_SURVEY,
            ),
            (
                self.evidence(
                    task_supervisor.DecisionPoint.POST_SCAN,
                    clear_verification_pending=True,
                    scan_failure_reason="dynamic_coverage_unreachable",
                ),
                task_supervisor.TaskDirectiveKind.VERIFY_CLEAR,
            ),
            (
                self.evidence(
                    task_supervisor.DecisionPoint.POST_SCAN,
                    scan_failure_reason="dynamic_coverage_unreachable",
                    survey_gate_required=True,
                    survey_gate_ready=False,
                ),
                task_supervisor.TaskDirectiveKind.FAIL,
            ),
            (
                self.evidence(
                    task_supervisor.DecisionPoint.POST_SCAN,
                    survey_gate_required=True,
                    survey_gate_ready=False,
                ),
                task_supervisor.TaskDirectiveKind.FAIL,
            ),
        )

        for evidence, expected in cases:
            with self.subTest(expected=expected.value):
                supervisor = task_supervisor.TemporalTaskSupervisor()
                self.assertEqual(expected, supervisor.decide(evidence).kind)

    def test_completed_observation_refinement_retries_survey_before_action(self) -> None:
        """A completed geometry view restores observation, not action permission.

        中文：几何补扫完成后只能重试扫描，不能直接授权物理动作。
        """

        supervisor = task_supervisor.TemporalTaskSupervisor()
        directive = supervisor.decide(
            self.evidence(
                task_supervisor.DecisionPoint.POST_SCAN,
                survey_gate_required=True,
                survey_gate_ready=False,
                observation_only_refinement_completed=True,
            )
        )

        self.assertEqual(
            task_supervisor.TaskDirectiveKind.RETRY_OBSERVATION,
            directive.kind,
        )
        self.assertEqual("survey_retry_after_geometry_refinement", directive.reason)
        self.assertEqual(
            task_supervisor.TaskState.OBSERVE_WORKSPACE,
            supervisor.state,
        )

    def test_target_analysis_priority_matches_frozen_workflow_order(self) -> None:
        """Preserve refine, safety, search, workspace, and grasp priority.

        中文：保持“补扫、安全、搜索、工作区、抓取”的冻结优先级。
        """

        supervisor = task_supervisor.TemporalTaskSupervisor()
        directive = supervisor.decide(
            self.evidence(
                task_supervisor.DecisionPoint.POST_TARGET_ANALYSIS,
                target_refinement_required=True,
                target_surface_unresolved=True,
                target_search_required=True,
                workspace_clear_required=True,
                target_exposure_requested=True,
            )
        )
        self.assertEqual(task_supervisor.TaskDirectiveKind.REFINE_TARGET, directive.kind)

        supervisor = task_supervisor.TemporalTaskSupervisor()
        directive = supervisor.decide(
            self.evidence(
                task_supervisor.DecisionPoint.POST_TARGET_ANALYSIS,
                target_search_required=True,
                target_search_enabled=False,
                workspace_clear_required=True,
            )
        )
        self.assertEqual(task_supervisor.TaskDirectiveKind.FAIL, directive.kind)
        self.assertEqual("target_search_exhausted", directive.reason)

    def test_post_grasp_decision_owns_retry_and_reactive_clear_order(self) -> None:
        """Choose one recovery after grasp assessment. / 抓取评估后只选择一种恢复。"""

        supervisor = task_supervisor.TemporalTaskSupervisor()
        direct = supervisor.decide(
            self.evidence(
                task_supervisor.DecisionPoint.POST_GRASP,
                direct_grasp_probe=True,
                corridor_clear_requested=True,
            )
        )
        self.assertEqual(task_supervisor.TaskDirectiveKind.REACTIVE_CLEAR, direct.kind)

        supervisor = task_supervisor.TemporalTaskSupervisor()
        retry = supervisor.decide(
            self.evidence(
                task_supervisor.DecisionPoint.POST_GRASP,
                failure_reason="no_grasp_contact",
                grasp_attempts=1,
                max_grasp_attempts=3,
                postclose_failures=1,
                max_postclose_failures=3,
                clearing_enabled=True,
                max_scene_actions=3,
                active_view_planning=True,
            )
        )
        self.assertEqual(task_supervisor.TaskDirectiveKind.RETRY_GRASP, retry.kind)


if __name__ == "__main__":
    unittest.main()
