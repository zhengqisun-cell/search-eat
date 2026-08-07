"""Tests for the extracted closed-loop workspace NBV controller.

Inputs / 输入:
    Synthetic coverage states, planner decisions, and measured-motion adapters.

Outputs / 输出:
    Assertions that the controller preserves scan handoff, capture, roadmap
    return, and audit behavior without requiring a MuJoCo render or GPU.
"""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


ROOT_07 = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT_07 / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

import workspace_nbv
import workspace_nbv_controller


class _CompletedMotion:
    """Minimal successful measured-motion result used by controller tests."""

    completed = True
    contacts: tuple[str, ...] = ()
    reason = "completed"

    def to_log(self) -> dict[str, object]:
        """Return the fields consumed by the controller audit / 返回运动审计。"""

        return {"motion_completed": True, "motion_reason": self.reason}


def _coverage_state(
    *,
    coverage: float,
    views: int,
    accounted: frozenset[int] = frozenset(),
    search: frozenset[int] = frozenset(),
) -> SimpleNamespace:
    """Build the complete coverage-state surface used by the controller.

    输入：覆盖率、视角数和两类网格集合。输出：确定性的轻量覆盖状态。
    """

    return SimpleNamespace(
        accounted_coverage_ratio=coverage,
        plane_coverage_ratio=max(0.0, coverage - 0.02),
        successful_distinct_views=views,
        accounted_cells=accounted,
        search_priority_cells=search,
        unknown_cells=frozenset({9}),
        frontiers=(),
        target_detected=False,
        target_search_complete=False,
        target_search_reason="unattributed_target_sized_region_remains",
        unattributed_target_regions=1,
        likely_occluders=(('clutter_00', 4),),
        to_json=lambda: {
            "accounted_coverage_ratio": coverage,
            "successful_distinct_views": views,
        },
    )


def _runtime() -> workspace_nbv_controller.WorkspaceNBVRuntime:
    """Return a no-render runtime adapter with one HOME observation.

    输入：无。输出：可供控制器测试调用的运行时适配器。
    """

    data = SimpleNamespace(qpos=np.zeros(6, dtype=np.float64))
    return workspace_nbv_controller.WorkspaceNBVRuntime(
        mujoco=SimpleNamespace(),
        model=SimpleNamespace(),
        data=data,
        view_outputs=[{"name": "home"}],
        visited_qposes=[np.zeros(6, dtype=np.float64)],
        failed_qposes=[],
        failed_names=set(),
        move_segment=Mock(return_value=_CompletedMotion()),
        capture_candidate=Mock(),
        mark_view_failed=Mock(),
        log_stage=Mock(),
    )


def _request() -> workspace_nbv_controller.WorkspaceNBVRequest:
    """Return the production-shaped request shared by unit tests / 返回请求。"""

    return workspace_nbv_controller.WorkspaceNBVRequest(
        scene_epoch=3,
        min_target_points=80,
        scan_policy="dynamic_only",
        backend_name="safe_roadmap",
        bootstrap_view_count=1,
    )


class WorkspaceNBVControllerTests(unittest.TestCase):
    """Verify the new module boundary without changing planner semantics."""

    def test_ready_initial_scan_skips_planner_and_motion(self) -> None:
        """已有足够覆盖时应直接交接，不生成候选，也不移动机器人。"""

        runtime = _runtime()
        ready_state = _coverage_state(coverage=0.82, views=3)
        gate = SimpleNamespace(
            ready_for_physical_action=True,
            full_coverage_met=True,
            semantic_shadow_ready=False,
            reason="accounted_coverage_reached",
        )
        with (
            patch.object(
                workspace_nbv_controller.clutter_perception,
                "merge_views",
                return_value={},
            ),
            patch.object(
                workspace_nbv_controller.workspace_nbv,
                "build_workspace_coverage",
                return_value=ready_state,
            ),
            patch.object(
                workspace_nbv_controller.workspace_nbv,
                "plan_next_workspace_view",
            ) as planner,
            patch.object(
                workspace_nbv_controller.nbv_policy,
                "evaluate_workspace_survey",
                return_value=gate,
            ),
        ):
            result = workspace_nbv_controller.run_workspace_survey(
                runtime,
                _request(),
            )

        planner.assert_not_called()
        runtime.capture_candidate.assert_not_called()
        runtime.move_segment.assert_not_called()
        self.assertTrue(result["coverage_met"])
        self.assertEqual("accounted_coverage_reached", result["stop_reason"])

    def test_controller_applies_persistent_coverage_before_gate(self) -> None:
        """清障后新视角较少时，控制器仍应看到未失效的历史覆盖。"""

        runtime = _runtime()
        runtime.coverage_memory = workspace_nbv.WorkspaceCoverageMemory(
            scene_epoch=4,
            observed_plane_cells=frozenset({1, 2, 3}),
            accounted_cells=frozenset({1, 2, 3, 4}),
            source_view_names=frozenset({"home", "nbv_1", "nbv_2"}),
        )
        with patch.object(
            workspace_nbv_controller.clutter_perception,
            "merge_views",
            return_value={
                "observed_plane_cells": {5},
                "confident_obstacle_footprint_cells": set(),
            },
        ):
            merged = workspace_nbv_controller._merged_scan(runtime, _request())

        self.assertEqual({1, 2, 3, 4, 5}, merged["accounted_workspace_cells"])
        self.assertEqual(("home", "nbv_1", "nbv_2"), merged["persistent_coverage_view_names"])

    def test_selected_view_is_captured_and_returns_over_verified_edge(self) -> None:
        """成功候选必须采集、计入收益，并沿成功边回到扫描根节点。"""

        runtime = _runtime()
        before = _coverage_state(
            coverage=0.70,
            views=2,
            accounted=frozenset({1}),
            search=frozenset({7, 8}),
        )
        after = _coverage_state(
            coverage=0.82,
            views=3,
            accounted=frozenset({1, 2, 3}),
            search=frozenset({8}),
        )
        endpoint = np.array([0.02, 0.01, 0.0, 0.0, 0.0, 0.0])
        candidate = workspace_nbv.WorkspaceViewCandidate(
            name="nbv_workspace_frontier_00_test",
            qpos=endpoint,
            frontier_id="frontier_00",
            camera_position=np.zeros(3),
            look_at=np.zeros(3),
            score=1.0,
            expected_gain=0.2,
            predicted_new_cells=frozenset({2, 3}),
            predicted_frontier_cells=2,
            motion_cost=0.02,
            position_error=0.0,
            angular_error=0.0,
            route_qposes=(endpoint,),
        )
        decision = workspace_nbv.WorkspaceViewDecision(
            selected=candidate,
            candidates=(candidate,),
            rejected=(),
            planning_time_s=0.01,
            stop_reason="selected",
        )
        gate = SimpleNamespace(
            ready_for_physical_action=True,
            full_coverage_met=True,
            semantic_shadow_ready=False,
            reason="accounted_coverage_reached",
        )

        def capture(selected, _index, _total) -> None:
            runtime.view_outputs.append({"name": selected.name})
            runtime.data.qpos[:] = selected.qpos

        runtime.capture_candidate.side_effect = capture
        with (
            patch.object(
                workspace_nbv_controller.clutter_perception,
                "merge_views",
                return_value={},
            ),
            patch.object(
                workspace_nbv_controller.workspace_nbv,
                "build_workspace_coverage",
                side_effect=[before, after, after, after],
            ),
            patch.object(
                workspace_nbv_controller.workspace_nbv,
                "plan_next_workspace_view",
                return_value=decision,
            ),
            patch.object(
                workspace_nbv_controller.nbv_policy,
                "evaluate_workspace_survey",
                return_value=gate,
            ),
        ):
            result = workspace_nbv_controller.run_workspace_survey(
                runtime,
                _request(),
            )

        runtime.capture_candidate.assert_called_once_with(candidate, 1, 7)
        runtime.move_segment.assert_called_once()
        self.assertEqual("workspace_nbv_backtrack", runtime.move_segment.call_args.args[1])
        self.assertEqual(1, result["successful_dynamic_views"])
        self.assertEqual(2, result["decisions"][0]["actual_new_accounted_cells"])
        self.assertEqual(1, result["decisions"][0]["actual_resolved_target_hypotheses"])


if __name__ == "__main__":
    unittest.main()
