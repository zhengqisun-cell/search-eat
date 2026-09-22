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
import clutter_perception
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
    likely_occluders: tuple[tuple[str, int], ...] = (),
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
        likely_occluders=likely_occluders,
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
        mujoco=SimpleNamespace(MjData=lambda _model: SimpleNamespace()),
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

    def test_view_fusion_cache_recomputes_only_after_append(self) -> None:
        """同一批视角只融合一次，新增视角后恰好重算一次。"""

        views = [{"name": "home"}]
        cache = clutter_perception.ViewFusionCache(views)
        with patch.object(
            clutter_perception,
            "merge_views",
            side_effect=lambda items: {"view_count": len(items)},
        ) as merge:
            first = cache.merged()
            first["phase_local"] = True
            second = cache.merged()
            cache.append({"name": "nbv_0"})
            third = cache.merged()

        self.assertEqual(2, merge.call_count)
        self.assertEqual({"view_count": 1}, second)
        self.assertEqual({"view_count": 2}, third)
        self.assertEqual(2, cache.recomputations)
        self.assertEqual(1, cache.cache_hits)

    def test_controller_merged_scan_reuses_observation_cache(self) -> None:
        """控制器重复读取同一观测时不得重新构建占用和 OBB。"""

        runtime = _runtime()
        runtime.fusion_cache = clutter_perception.ViewFusionCache(
            runtime.view_outputs
        )
        request = _request()
        with patch.object(
            clutter_perception,
            "merge_views",
            return_value={"occupancies": {}},
        ) as merge:
            first = workspace_nbv_controller._merged_scan(runtime, request)
            second = workspace_nbv_controller._merged_scan(runtime, request)

        self.assertEqual(1, merge.call_count)
        self.assertEqual(request.scene_epoch, first["scene_epoch"])
        self.assertEqual(request.scene_epoch, second["scene_epoch"])

    def test_survey_belief_and_route_cache_expire_only_after_capture(self) -> None:
        """无采图回溯复用完整信念；追加视角后必须创建新会话。"""

        runtime = _runtime()
        request = _request()
        state = workspace_nbv_controller._SurveyState(
            [],
            [],
            {},
            workspace_nbv.WorkspaceRoadmapMemory(),
        )
        coverage = _coverage_state(coverage=0.4, views=1)
        first_session = SimpleNamespace(
            to_json=lambda: {
                "edge_cache_entries": 7,
                "ik_cache_hits": 3,
            }
        )
        second_session = SimpleNamespace(to_json=lambda: {})
        with (
            patch.object(
                workspace_nbv_controller.clutter_perception,
                "merge_views",
                return_value={"occupancies": {}},
            ) as merge,
            patch.object(
                workspace_nbv_controller.workspace_nbv,
                "build_workspace_coverage",
                return_value=coverage,
            ) as build,
            patch.object(
                workspace_nbv_controller.workspace_nbv.SafeCameraRoutePlanningSession,
                "create",
                side_effect=[first_session, second_session],
            ) as create,
        ):
            first = workspace_nbv_controller._survey_belief(
                runtime,
                request,
                state,
            )
            first_planning = workspace_nbv_controller._belief_planning_session(
                runtime,
                first,
            )
            repeated = workspace_nbv_controller._survey_belief(
                runtime,
                request,
                state,
            )
            repeated_planning = workspace_nbv_controller._belief_planning_session(
                runtime,
                repeated,
            )
            runtime.view_outputs.append({"name": "nbv_0"})
            refreshed = workspace_nbv_controller._survey_belief(
                runtime,
                request,
                state,
            )
            refreshed_planning = workspace_nbv_controller._belief_planning_session(
                runtime,
                refreshed,
            )

        self.assertIs(first, repeated)
        self.assertIs(first_planning, repeated_planning)
        self.assertIsNot(first, refreshed)
        self.assertIs(first_session, first_planning)
        self.assertIs(second_session, refreshed_planning)
        self.assertEqual(2, merge.call_count)
        self.assertEqual(2, build.call_count)
        self.assertEqual(2, create.call_count)
        self.assertEqual(1, state.belief_cache_hits)
        self.assertEqual(1, state.completed_planning_sessions)
        self.assertEqual(7, state.planning_cache_totals["edge_cache_entries"])
        self.assertEqual(3, state.planning_cache_totals["ik_cache_hits"])

    def test_shadow_geometry_status_requires_converged_blocker_obb(self) -> None:
        """高阴影收益障碍的 OBB 未收敛时不得提前结束扫描。"""

        coverage = _coverage_state(
            coverage=0.82,
            views=3,
            likely_occluders=(("clutter_00", 12),),
        )
        with patch.object(
            workspace_nbv_controller.active_view_planning,
            "blocker_geometry_evidence",
            return_value={
                "available": True,
                "sufficient": False,
                "reason": "obb_not_converged",
                "source_views": 2,
                "angular_span_deg": 18.0,
                "obb_converged": False,
                "obb_surface_fit": True,
                "obb_expansion_constrained": False,
            },
        ):
            status = workspace_nbv_controller._shadow_blocker_geometry_status(
                {"occupancies": {}},
                coverage,
            )

        self.assertFalse(status["ready"])
        self.assertEqual(["clutter_00"], status["unready_blockers"])
        self.assertEqual("obb_not_converged", status["blockers"][0]["reason"])

    def test_shadow_geometry_status_ignores_tiny_residual_shadow(self) -> None:
        """微小残余阴影不应独占高收益障碍的 OBB 补扫预算。"""

        coverage = _coverage_state(
            coverage=0.82,
            views=3,
            likely_occluders=(("clutter_00", 20), ("clutter_02", 2)),
        )
        with patch.object(
            workspace_nbv_controller.active_view_planning,
            "blocker_geometry_evidence",
            return_value={"available": True, "sufficient": True},
        ) as evidence:
            status = workspace_nbv_controller._shadow_blocker_geometry_status(
                {"occupancies": {}},
                coverage,
            )

        self.assertTrue(status["ready"])
        evidence.assert_called_once_with({"occupancies": {}}, "clutter_00")

    def test_nonconverged_supported_obb_is_only_refinement_fallback_eligible(
        self,
    ) -> None:
        """三视角支持的最终 OBB 只能在补扫不可达后作为保守回退。"""

        coverage = _coverage_state(
            coverage=0.82,
            views=3,
            likely_occluders=(("clutter_00", 12),),
        )
        with patch.object(
            workspace_nbv_controller.active_view_planning,
            "blocker_geometry_evidence",
            return_value={
                "available": True,
                "sufficient": False,
                "reason": "obb_not_converged",
                "source_views": 3,
                "geometry_evidence_available": True,
                "obb_converged": False,
                "obb_surface_fit": True,
                "obb_expansion_constrained": True,
                "geometry_anomalous": False,
                "raw_robust_extent_ratio": 1.05,
            },
        ):
            status = workspace_nbv_controller._shadow_blocker_geometry_status(
                {"occupancies": {}},
                coverage,
            )

        self.assertFalse(status["ready"])
        self.assertTrue(status["refinement_fallback_ready"])
        self.assertEqual(
            ["clutter_00"],
            status["refinement_fallback_blockers"],
        )

    def test_unconstrained_obb_cannot_use_refinement_fallback(self) -> None:
        """仍可向未知方向扩张的 OBB 即使补扫不可达也不能交接。"""

        coverage = _coverage_state(
            coverage=0.82,
            views=3,
            likely_occluders=(("clutter_00", 12),),
        )
        with patch.object(
            workspace_nbv_controller.active_view_planning,
            "blocker_geometry_evidence",
            return_value={
                "available": True,
                "sufficient": False,
                "reason": "obb_not_converged,obb_unconstrained_expansion:axis_1_max",
                "source_views": 3,
                "geometry_evidence_available": True,
                "obb_converged": False,
                "obb_surface_fit": True,
                "obb_expansion_constrained": False,
                "geometry_anomalous": False,
                "raw_robust_extent_ratio": 1.05,
            },
        ):
            status = workspace_nbv_controller._shadow_blocker_geometry_status(
                {"occupancies": {}},
                coverage,
            )

        self.assertFalse(status["refinement_fallback_ready"])

    def test_geometry_progress_counts_new_blocker_view(self) -> None:
        """新增障碍来源视角应算有效收益，避免被低收益恢复误删。"""

        before = {
            "blockers": [
                {"blocker": "clutter_00", "source_views": 2, "sufficient": False}
            ]
        }
        after = {
            "blockers": [
                {"blocker": "clutter_00", "source_views": 3, "sufficient": False}
            ]
        }

        self.assertTrue(
            workspace_nbv_controller._shadow_geometry_progress(before, after)
        )

    def test_geometry_refinement_uses_highest_shadow_safe_candidate(self) -> None:
        """定向补扫应先检查最高阴影层，并复用共享安全路线。"""

        runtime = _runtime()
        runtime.mujoco = SimpleNamespace(
            mjtObj=SimpleNamespace(mjOBJ_CAMERA=1),
            mj_name2id=Mock(return_value=0),
            MjData=Mock(
                return_value=SimpleNamespace(
                    cam_xpos=np.array([[0.2, 0.1, 0.2]], dtype=np.float64)
                )
            ),
        )
        state = workspace_nbv_controller._SurveyState(
            [],
            [],
            {},
            workspace_nbv.WorkspaceRoadmapMemory(),
        )
        coverage = _coverage_state(
            coverage=0.82,
            views=3,
            likely_occluders=(("clutter_01", 20), ("clutter_00", 8)),
        )
        geometry_candidate = SimpleNamespace(
            name="nbv_blocker_refine_clutter_01_axis_0_side",
            qpos=np.full(6, 0.1, dtype=np.float64),
            camera_position=np.array([0.2, 0.1, 0.2]),
            look_at=np.array([0.2, 0.0, 0.1]),
            position_error=0.001,
            angular_error=0.01,
            angular_novelty=1.2,
        )
        route = SimpleNamespace(
            available=True,
            qposes=(geometry_candidate.qpos,),
            mode="direct",
            cost=0.2,
            warnings=(),
        )
        session = SimpleNamespace(cache_stats={"route_edge": 5})

        def plan_route_with_cache_hit(*_args, **_kwargs):
            """模拟共享路线审计命中，但不改变候选结果。"""

            session.cache_stats["route_edge"] += 7
            return route

        with (
            patch.object(
                workspace_nbv_controller.workspace_nbv.SafeCameraRoutePlanningSession,
                "create",
                return_value=session,
            ),
            patch.object(
                workspace_nbv_controller.active_view_planning,
                "blocker_geometry_refinement_candidates",
                return_value=[geometry_candidate],
            ) as generate,
            patch.object(
                workspace_nbv_controller.workspace_nbv,
                "plan_safe_camera_route",
                side_effect=plan_route_with_cache_hit,
            ) as plan_route,
            patch.object(
                workspace_nbv_controller.active_view_planning,
                "set_robot_only_state",
            ) as set_state,
        ):
            decision = workspace_nbv_controller._plan_shadow_geometry_view(
                runtime,
                state,
                {},
                coverage,
                {
                    "unready_blockers": ["clutter_01", "clutter_00"],
                },
            )
            runtime.failed_names.add(geometry_candidate.name + "__safe_prefix_18")
            alternative = SimpleNamespace(
                **{**vars(geometry_candidate), "name": "nbv_blocker_refine_clutter_01_axis_1_side"}
            )
            generate.return_value = [geometry_candidate, alternative]
            retry = workspace_nbv_controller._plan_shadow_geometry_view(
                runtime, state, {}, coverage,
                {"unready_blockers": ["clutter_01", "clutter_00"]},
            )
            self.assertEqual(plan_route.call_count, 2)

            # A safe prefix at the old bearing must not keep its goal's score.
            # 截短后停在旧方位的路线不能借用未到达目标的高新颖度。
            runtime.failed_names.clear()
            raised = SimpleNamespace(**{
                **vars(geometry_candidate),
                "name": "nbv_blocker_refine_clutter_01_raised_current",
                "qpos": np.full(6, 0.2), "angular_novelty": 0.0,
            })
            generate.return_value = [geometry_candidate, raised]
            plan_route.side_effect = lambda *args, **_kwargs: SimpleNamespace(
                available=True, qposes=(args[3],), cost=0.2,
                mode="safe_prefix[direct]", warnings=({"route_progress": 0.15},),
            )
            set_state.side_effect = lambda _mj, _model, scratch, q: setattr(
                scratch, "cam_xpos", np.array([[0.2, 0.1, 0.1 + q[0]]])
            )
            ranked = workspace_nbv_controller._plan_shadow_geometry_view(
                runtime, state,
                {"views": [{"clutter_names": ["clutter_01"],
                            "camera_position": [0.2, 0.1, 0.2]}]},
                coverage, {"unready_blockers": ["clutter_01", "clutter_00"]},
            )

        self.assertEqual(
            "nbv_blocker_refine_clutter_01_axis_0_side",
            decision.selected.name,
        )
        self.assertEqual("blocker_geometry:clutter_01", decision.selected.frontier_id)
        self.assertEqual("clutter_01", generate.call_args.args[4])
        self.assertEqual(plan_route.call_count, 4)
        self.assertEqual(retry.selected.name, alternative.name)
        self.assertEqual(retry.rejected[0]["reason"], "geometry_candidate_low_gain")
        self.assertEqual(7, decision.route_cache_hits)
        self.assertEqual(0, decision.visibility_cache_hits)
        self.assertTrue(ranked.selected.name.startswith(raised.name))
        self.assertGreater(ranked.candidates[0].score, ranked.candidates[1].score)
        self.assertAlmostEqual(ranked.candidates[1].score, 0.0)

    def test_geometry_progress_requires_new_geometric_evidence(self) -> None:
        """New source names cannot turn an unchanged thin OBB into progress.

        新视角名称不能把未变化的薄片盒体伪装成几何进展。
        """

        previous = {
            "blocker": "clutter_01", "source_views": 3, "sufficient": False,
            "obb_convergence_available": True, "obb_converged": True,
            "obb_surface_fit": True, "obb_expansion_constrained": False,
            "obb_unconstrained_directions": ["axis_1_min", "axis_1_max"],
            "geometry_anomalous": False,
        }
        for change, expected in (
            ({}, False),
            ({"obb_converged": False}, True),
            ({"obb_unconstrained_directions": ["axis_1_max"]}, True),
            ({"obb_expansion_constrained": True}, True),
            ({"sufficient": True}, True),
            ({"geometry_anomalous": True, "obb_converged": False}, False),
        ):
            with self.subTest(change=change):
                current = {**previous, "source_views": 4, **change}
                self.assertEqual(
                    workspace_nbv_controller._shadow_geometry_progress(
                        {"blockers": [previous]}, {"blockers": [current]},
                    ),
                    expected,
                )

    def test_frontier_exhaustion_preserves_unknown_region_recovery(self) -> None:
        """Unresolved workspace search must retain the normal roadmap recovery.

        未解析的工作区仍走既有路线图恢复，不能提前改成局部几何补扫。
        """

        for frontier_available, unready, coverage_ratio, boundary_complete in (
            (False, True, 0.81, True), (True, True, 0.81, True),
            (False, False, 0.81, True), (True, False, 0.81, True),
            (False, True, 0.74, True), (False, True, 0.81, False),
        ):
            with self.subTest(frontier=frontier_available, unready=unready,
                              coverage=coverage_ratio, boundary=boundary_complete):
                runtime = _runtime()
                endpoint = np.full(6, 0.02)
                candidate = workspace_nbv.WorkspaceViewCandidate(
                    name="nbv_blocker_refine_test", qpos=endpoint,
                    frontier_id="blocker_geometry:test", camera_position=np.zeros(3),
                    look_at=np.zeros(3), score=1.0, expected_gain=1.0,
                    predicted_new_cells=frozenset(), predicted_frontier_cells=0,
                    motion_cost=0.1, position_error=0.0, angular_error=0.0,
                    route_qposes=(endpoint,),
                )
                frontier = workspace_nbv.WorkspaceViewDecision(
                    selected=candidate if frontier_available else None,
                    candidates=(candidate,) if frontier_available else (),
                    rejected=({"name": "frontier_rejected", "reason": "unknown_workplane_path"},),
                    planning_time_s=0.4, stop_reason="frontier_exhausted",
                    cartesian_candidates_tested=24, joint_candidates_tested=48,
                )
                coverage = _coverage_state(
                    coverage=coverage_ratio, views=3, search=frozenset({7}),
                    likely_occluders=(("test", 20),),
                )
                coverage.platform_boundary_complete = boundary_complete
                geometry = {
                    "ready": not unready, "reason": "geometry_unresolved",
                    "blockers": [], "unready_blockers": ["test"] if unready else [],
                    # Even a geometry fallback must not bypass unknown regions.
                    "refinement_fallback_ready": True,
                }
                gate = SimpleNamespace(
                    ready_for_physical_action=False, full_coverage_met=False,
                    semantic_target_ready=False, semantic_shadow_ready=False,
                    reason="unattributed_target_sized_region_remains",
                )
                with (
                    patch.object(clutter_perception, "merge_views", return_value={}),
                    patch.object(workspace_nbv, "build_workspace_coverage", return_value=coverage),
                    patch.object(workspace_nbv_controller, "_shadow_blocker_geometry_status", return_value=geometry),
                    patch.object(workspace_nbv, "plan_next_workspace_view", return_value=frontier) as plan,
                    patch.object(workspace_nbv_controller, "_plan_shadow_geometry_view",
                                 side_effect=AssertionError("premature geometry refinement")) as refine,
                    patch.object(workspace_nbv_controller, "_execute_candidate_transit", side_effect=InterruptedError("test selected route")) as transit,
                    patch.object(workspace_nbv_controller, "_record_unavailable_candidate", return_value=False) as recover,
                    patch.object(workspace_nbv_controller.nbv_policy, "evaluate_workspace_survey", return_value=gate),
                ):
                    if frontier_available:
                        with self.assertRaisesRegex(InterruptedError, "test selected route"):
                            workspace_nbv_controller.run_workspace_survey(runtime, _request())
                        record = transit.call_args.args[3]
                        self.assertAlmostEqual(record["planning_time_s"], 0.4)
                        self.assertEqual(record["cartesian_candidates_tested"], 24)
                        self.assertEqual(record["joint_candidates_tested"], 48)
                        self.assertIn(frontier.rejected[0], record["rejected"])
                    else:
                        result = workspace_nbv_controller.run_workspace_survey(runtime, _request())
                        self.assertFalse(result["survey_ready"])
                        transit.assert_not_called()
                        recover.assert_called_once()
                    plan.assert_called_once()
                    refine.assert_not_called()
                    runtime.capture_candidate.assert_not_called()

    def test_unavailable_geometry_refinement_uses_shared_backtrack(self) -> None:
        """障碍补扫候选耗尽时必须先复用路线图回退，不得直接结束。"""

        runtime = _runtime()
        coverage = _coverage_state(
            coverage=0.82,
            views=3,
            likely_occluders=(("clutter_00", 20),),
        )
        unavailable = workspace_nbv.WorkspaceViewDecision(
            selected=None,
            candidates=(),
            rejected=(),
            planning_time_s=0.01,
            stop_reason="no_safe_shadow_geometry_refinement_view",
        )
        geometry_status = {
            "ready": False,
            "reason": "shadow_blocker_geometry_unresolved",
            "blockers": [],
            "unready_blockers": ["clutter_00"],
            "selection": {},
        }
        gate = SimpleNamespace(
            ready_for_physical_action=False,
            full_coverage_met=False,
            semantic_target_ready=False,
            semantic_shadow_ready=False,
            reason="blocker_geometry_unresolved",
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
                return_value=coverage,
            ),
            patch.object(
                workspace_nbv_controller,
                "_shadow_blocker_geometry_status",
                return_value=geometry_status,
            ),
            patch.object(
                workspace_nbv_controller,
                "_plan_shadow_geometry_view",
                return_value=unavailable,
            ),
            patch.object(
                workspace_nbv_controller,
                "_record_unavailable_candidate",
                return_value=False,
            ) as recover,
            patch.object(
                workspace_nbv_controller.nbv_policy,
                "evaluate_workspace_survey",
                return_value=gate,
            ),
        ):
            workspace_nbv_controller.run_workspace_survey(runtime, _request())

        recover.assert_called_once()

    def test_supported_geometry_hands_off_only_after_refinement_route_exhaustion(
        self,
    ) -> None:
        """补扫不可达时，受支持保守 OBB 应交接且不执行无效回溯。"""

        runtime = _runtime()
        coverage = _coverage_state(
            coverage=0.82,
            views=3,
            likely_occluders=(("clutter_00", 20),),
        )
        unavailable = workspace_nbv.WorkspaceViewDecision(
            selected=None,
            candidates=(),
            rejected=(),
            planning_time_s=0.01,
            stop_reason="no_safe_shadow_geometry_refinement_view",
        )
        geometry_status = {
            "ready": False,
            "reason": "shadow_blocker_geometry_unresolved",
            "blockers": [],
            "unready_blockers": ["clutter_00"],
            "refinement_fallback_ready": True,
            "refinement_fallback_blockers": ["clutter_00"],
            "selection": {},
        }

        def finalize(_runtime, _request, state, **_kwargs):
            """Expose the controller stop reason / 暴露控制器停止原因。"""

            return {"stop_reason": state.stop_reason}

        with (
            patch.object(
                workspace_nbv_controller.clutter_perception,
                "merge_views",
                return_value={},
            ),
            patch.object(
                workspace_nbv_controller.workspace_nbv,
                "build_workspace_coverage",
                return_value=coverage,
            ),
            patch.object(
                workspace_nbv_controller,
                "_shadow_blocker_geometry_status",
                return_value=geometry_status,
            ),
            patch.object(
                workspace_nbv_controller,
                "_plan_shadow_geometry_view",
                return_value=unavailable,
            ),
            patch.object(
                workspace_nbv_controller,
                "_record_unavailable_candidate",
                return_value=False,
            ) as recover,
            patch.object(
                workspace_nbv_controller,
                "_finalize_survey",
                side_effect=finalize,
            ),
        ):
            result = workspace_nbv_controller.run_workspace_survey(
                runtime,
                _request(),
            )

        self.assertEqual(
            "supported_geometry_after_refinement_exhausted",
            result["stop_reason"],
        )
        recover.assert_not_called()

    def test_route_planner_lifecycle_stays_outside_workflow(self) -> None:
        """路线器创建、统计和关闭应由 NBV 控制边界统一管理。"""

        self.assertIsNone(
            workspace_nbv_controller.build_route_planner("safe_roadmap")
        )
        fake = SimpleNamespace(
            to_json=Mock(return_value={"name": "fake", "requests": 2}),
            close=Mock(),
        )
        self.assertEqual(
            {"name": "fake", "requests": 2},
            workspace_nbv_controller.route_planner_summary(
                fake,
                default_name="safe_roadmap",
            ),
        )
        workspace_nbv_controller.close_route_planner(fake)
        fake.close.assert_called_once_with()

    def test_curobo_route_planner_is_loaded_lazily(self) -> None:
        """只有显式选择 cuRobo 时才加载其独立适配器。"""

        fake_planner = object()
        fake_module = SimpleNamespace(
            CuroboNBVRoutePlanner=Mock(return_value=fake_planner)
        )
        with patch.object(
            workspace_nbv_controller.importlib,
            "import_module",
            return_value=fake_module,
        ) as importer:
            planner = workspace_nbv_controller.build_route_planner("curobo")
        self.assertIs(fake_planner, planner)
        importer.assert_called_once_with("curobo_nbv_route")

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

    def test_narrow_fov_uses_twelve_view_budget(self) -> None:
        """D435 类窄视场可用 12 次视角预算，宽视场仍保持 6 次。"""

        self.assertEqual(
            12,
            workspace_nbv_controller._workspace_view_budget(58.0),
        )
        self.assertEqual(
            6,
            workspace_nbv_controller._workspace_view_budget(128.0),
        )

    def test_cli_request_can_raise_but_not_lower_workspace_view_budget(self) -> None:
        """CLI 只能提高 D435 的 12 次默认预算，不能通过小值降低。"""

        self.assertEqual(
            12,
            workspace_nbv_controller._workspace_view_budget(
                58.0,
                requested_views=12,
            ),
        )
        self.assertEqual(
            12,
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
        self.assertEqual(tuple(runtime.view_outputs), merged["_raw_view_outputs"])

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

        runtime.capture_candidate.assert_called_once_with(candidate, 1, 13)
        self.assertIsNotNone(planner.call_args.kwargs["planning_session"])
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
