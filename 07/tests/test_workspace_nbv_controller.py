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
import config as cfg
from observed_platform import PlatformViewEvidence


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
        free_space_coverage_ratio=coverage,
        plane_coverage_ratio=max(0.0, coverage - 0.02),
        successful_distinct_views=views,
        accounted_cells=accounted,
        search_priority_cells=search,
        unknown_cells=frozenset({9}),
        frontiers=(),
        target_detected=False,
        target_search_complete=False,
        target_search_reason="unattributed_target_sized_region_remains",
        target_hypothesis_regions=1 if search else 0,
        unresolved_target_regions=1 if search else 0,
        unattributed_target_regions=1 if search else 0,
        likely_occluders=(('clutter_00', 4),),
        to_json=lambda: {
            "accounted_coverage_ratio": coverage,
            "free_space_coverage_ratio": coverage,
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
            semantic_target_ready=False,
            semantic_shadow_ready=False,
            reason="free_space_coverage_resolved",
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
        self.assertEqual("free_space_coverage_resolved", result["stop_reason"])

    def test_near_complete_inference_skips_boundary_only_extra_view(self) -> None:
        """Resolved target regions plus inferred boundary must not plan a third view."""

        runtime = _runtime()
        ready_state = _coverage_state(
            coverage=0.82,
            views=2,
            search=frozenset(),
        )
        ready_state.unattributed_target_regions = 0
        ready_state.platform_boundary_complete = False
        ready_state.platform_boundary_inferred = True
        ready_state.platform_boundary_inference_confidence = 0.81
        gate = SimpleNamespace(
            ready_for_physical_action=True,
            full_coverage_met=True,
            semantic_target_ready=False,
            semantic_shadow_ready=False,
            reason="free_space_coverage_resolved",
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
        self.assertTrue(result["coverage_met"])

    def test_narrow_fov_uses_eight_view_budget(self) -> None:
        """D435 类窄视场可用 8 次视角预算，宽视场仍保持 6 次。"""

        self.assertEqual(
            8,
            workspace_nbv_controller._workspace_view_budget(58.0),
        )
        self.assertEqual(
            6,
            workspace_nbv_controller._workspace_view_budget(128.0),
        )

    def test_cli_request_can_raise_but_not_lower_workspace_view_budget(self) -> None:
        """CLI 可把 D435 扫描上调到 12，默认与较小值仍保持 8。"""

        self.assertEqual(
            12,
            workspace_nbv_controller._workspace_view_budget(
                58.0,
                requested_views=12,
            ),
        )
        self.assertEqual(
            8,
            workspace_nbv_controller._workspace_view_budget(
                58.0,
                requested_views=4,
            ),
        )

    def test_all_rgbd_stages_use_d435_depth_frustum(self) -> None:
        """采集与 NBV 规划必须共享同一个 D435 深度视锥。"""

        self.assertEqual(58.0, cfg.RGBD_CAMERA_FOVY)
        self.assertEqual(cfg.RGBD_CAMERA_FOVY, cfg.ENVIRONMENT_SCAN_FOVY)
        horizontal_fov = np.rad2deg(
            2.0
            * np.arctan(
                np.tan(np.deg2rad(cfg.RGBD_CAMERA_FOVY) / 2.0)
                * cfg.RGBD_WIDTH
                / cfg.RGBD_HEIGHT
            )
        )
        self.assertAlmostEqual(87.0, float(horizontal_fov), delta=2.0)

    def test_view_coverage_audit_separates_new_and_repeated_cells(self) -> None:
        """逐视角审计应区分首次解释与旧视角已解释的网格。"""

        def evidence(observed, outside) -> PlatformViewEvidence:
            resolved = frozenset(set(observed) | set(outside))
            return PlatformViewEvidence(
                plane_z=0.05,
                platform_points=np.empty((0, 3), dtype=np.float64),
                observed_cells=frozenset(observed),
                outside_cells=frozenset(outside),
                resolved_cells=resolved,
                open_cells=frozenset(),
                touches_image_edges=(),
            )

        state = _coverage_state(
            coverage=0.8,
            views=2,
            accounted=frozenset({1, 2, 3, 4}),
        )
        state.resolution = 0.008
        state.shape = (90, 63)
        state.observed_plane_cells = frozenset({1, 2, 3})
        state.obstacle_footprint_cells = frozenset()
        state.unknown_cells = frozenset({5})
        state.platform_domain_cells = frozenset({1, 2, 3, 4, 5})
        state.outside_platform_cells = frozenset({4})
        state.unattributed_target_hypothesis_cells = frozenset()
        state.unverified_shadow_hypothesis_cells = frozenset()
        state.resolved_shadow_hypothesis_cells = frozenset()
        state.observed_platform_edge_lines = ()
        state.platform_plane_z = 0.05
        views = [
            {
                "name": "home",
                "mode": "bootstrap",
                "camera_fovy": 58.0,
                "platform_view_evidence": evidence({1, 2}, {4}),
                "target_points": np.empty((0, 3)),
                "clutter": (),
            },
            {
                "name": "nbv_1",
                "mode": "workspace_nbv",
                "camera_fovy": 58.0,
                "platform_view_evidence": evidence({2, 3}, {4}),
                "target_points": np.empty((0, 3)),
                "clutter": (),
            },
        ]

        audit = workspace_nbv_controller._build_view_coverage_audit(views, state)

        self.assertEqual([1, 2, 4], audit["views"][0]["new_resolved_cells"])
        self.assertEqual(58.0, audit["views"][0]["camera_fovy"])
        self.assertEqual(248, audit["camera_model"]["image_width"])
        self.assertEqual(144, audit["camera_model"]["image_height"])
        self.assertEqual([3], audit["views"][1]["new_resolved_cells"])
        self.assertEqual([2, 4], audit["views"][1]["repeated_resolved_cells"])
        self.assertAlmostEqual(
            2.0 / 3.0,
            audit["views"][1]["resolved_overlap_ratio"],
        )
        self.assertEqual(
            [1, 2, 3],
            audit["final_cells"]["observed_platform"],
        )

    def test_view_edge_attribution_requires_inside_and_outside_support(self) -> None:
        """边缘归属必须同时有平台内侧和外侧 RGB-D 证据。"""

        centers, shape = (
            workspace_nbv_controller.clutter_perception.workplane_grid()
        )
        columns = int(shape[1])
        observed = {10 * columns + column for column in range(10, 21)}
        outside = {9 * columns + column for column in range(10, 21)}
        boundary_y = 0.5 * (
            float(centers[next(iter(observed)), 1])
            + float(centers[next(iter(outside)), 1])
        )
        edge = {
            "normal_xy": [0.0, -1.0],
            "offset": -boundary_y,
        }

        self.assertTrue(
            workspace_nbv_controller._view_supports_platform_edge(
                observed,
                outside,
                edge,
                centers,
                0.008,
            )
        )
        self.assertFalse(
            workspace_nbv_controller._view_supports_platform_edge(
                observed,
                set(),
                edge,
                centers,
                0.008,
            )
        )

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
            search=frozenset(),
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
            semantic_target_ready=False,
            semantic_shadow_ready=False,
            reason="free_space_coverage_resolved",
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

        runtime.capture_candidate.assert_called_once_with(candidate, 1, 9)
        # Successful handoff remains at the latest verified view. Backtracking
        # is reserved for exhausted/low-gain branches, not normal completion.
        # 成功交接停在最新安全视角；只有死路或低收益分支才执行回退。
        runtime.move_segment.assert_not_called()
        np.testing.assert_allclose(runtime.data.qpos, endpoint)
        self.assertEqual([], result["roadmap_recovery"])
        self.assertEqual(1, result["successful_dynamic_views"])
        self.assertEqual(2, result["decisions"][0]["actual_new_accounted_cells"])
        self.assertEqual(2, result["decisions"][0]["actual_resolved_target_hypotheses"])


if __name__ == "__main__":
    unittest.main()
