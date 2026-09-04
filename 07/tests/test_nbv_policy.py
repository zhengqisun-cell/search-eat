"""Unit tests for the production safe-roadmap wrist-camera NBV policy.

Inputs / 输入:
    Synthetic policy evidence and RGB-D-derived workplane cell sets.

Outputs / 输出:
    Phase-order, semantic survey-gate, and observation-only path-safety
    assertions for the sole live NBV implementation.
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np


ROOT_07 = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT_07 / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

import clutter_perception
import nbv_policy


def _path_evidence(*, ready: bool) -> nbv_policy.PathSafetyEvidence:
    """Build minimal deterministic path evidence for backend-only tests.

    输入：期望的 ready 状态。输出：不依赖场景的走廊证据。
    """

    corridor = nbv_policy.PathCorridorEvidence(
        name="x_positive",
        direction_xy=(1.0, 0.0),
        candidate_cells=frozenset({1, 2}),
        fine_cells=frozenset({10, 11}),
        unknown_cells=frozenset() if ready else frozenset({11}),
        obstacle_cells=frozenset(),
        unknown_ratio=0.0 if ready else 0.5,
    )
    return nbv_policy.PathSafetyEvidence(
        enabled=True,
        ready=ready,
        reason="path_corridor_explained" if ready else "path_corridor_contains_unknown_space",
        selected=corridor,
        corridors=(corridor,),
    )


def _evidence(**overrides) -> nbv_policy.NBVEvidence:
    """Return a complete nominal decision request with selected overrides.

    输入：要覆盖的字段。输出：可直接交给 NBV 后端的请求。
    """

    values = {
        "coverage_met": True,
        "target_ready": True,
        "target_point_count": 900,
        "unknown_surface_ratio": 0.10,
        "has_grasp_blockers": False,
        "uncertain_blockers": (),
        "active_view_index": 1,
        "last_active_view_low_gain": False,
        "max_unknown_surface_ratio": 0.35,
        "path_safety": _path_evidence(ready=True),
    }
    values.update(overrides)
    return nbv_policy.NBVEvidence(**values)


class BackendBoundaryTests(unittest.TestCase):
    """Verify the sole live backend and its phase contract."""

    def test_safe_roadmap_orders_workspace_target_then_path(self) -> None:
        """Early target evidence must not bypass the workspace survey."""

        backend = nbv_policy.make_nbv_backend()
        self.assertEqual("safe_roadmap", backend.name)
        self.assertEqual(
            nbv_policy.NBVPhase.WORKSPACE,
            backend.decide(_evidence(coverage_met=False)).phase,
        )
        self.assertEqual(
            nbv_policy.NBVPhase.TARGET_DISCOVERY,
            backend.decide(_evidence(target_ready=False)).phase,
        )
        path_decision = backend.decide(
            _evidence(path_safety=_path_evidence(ready=False))
        )
        self.assertEqual(nbv_policy.NBVPhase.PATH_SAFETY, path_decision.phase)
        self.assertEqual(frozenset({1, 2}), path_decision.priority_cells)

    def test_safe_roadmap_keeps_target_completion_conditions(self) -> None:
        """目标缺失、表面不确定和障碍边界仍会请求新视角。"""

        backend = nbv_policy.make_nbv_backend()
        self.assertEqual(
            nbv_policy.NBVPhase.TARGET_DISCOVERY,
            backend.decide(_evidence(target_ready=False)).phase,
        )
        self.assertEqual(
            nbv_policy.NBVPhase.TARGET_COMPLETION,
            backend.decide(_evidence(unknown_surface_ratio=0.6)).phase,
        )
        self.assertTrue(
            backend.decide(
                _evidence(has_grasp_blockers=True, active_view_index=0)
            ).continue_scanning
        )

    def test_historical_backend_fails_before_motion(self) -> None:
        """Recycled backend names must not silently re-enter production."""

        with self.assertRaises(ValueError):
            nbv_policy.make_nbv_backend("legacy")


class WorkspaceSurveyGateTests(unittest.TestCase):
    """Verify full coverage and blocker-shadow understanding stay distinct."""

    @staticmethod
    def _gate(**overrides) -> nbv_policy.WorkspaceSurveyGate:
        """Build one nominal semantic-shadow gate request. / 构建默认请求。"""

        values = {
            "coverage_ratio": 0.764,
            "successful_views": 3,
            "coverage_goal": 0.80,
            "minimum_views": 3,
            "semantic_coverage_floor": 0.75,
            "semantic_minimum_views": 3,
            "unresolved_target_regions": 108,
            "unattributed_target_regions": 0,
            "likely_occluders": (("clutter_00", 87),),
            "blocked_open_frontier": True,
            "safe_candidates_exhausted": True,
            "target_evidence_sufficient": False,
        }
        values.update(overrides)
        return nbv_policy.evaluate_workspace_survey(**values)

    def test_attributed_shadow_allows_clear_below_full_coverage(self) -> None:
        """76% plus explicit blocked shadow may transfer control to clearing."""

        gate = self._gate()
        self.assertTrue(gate.ready_for_physical_action)
        self.assertFalse(gate.full_coverage_met)
        self.assertFalse(gate.semantic_target_ready)
        self.assertTrue(gate.semantic_shadow_ready)
        self.assertEqual("blocker_shadow_understood", gate.reason)

    def test_low_coverage_or_unattributed_space_cannot_start_action(self) -> None:
        """低覆盖或无法归因的未知空间不得触发物理动作。"""

        self.assertFalse(self._gate(coverage_ratio=0.749).ready_for_physical_action)
        self.assertFalse(self._gate(likely_occluders=()).ready_for_physical_action)
        self.assertFalse(
            self._gate(unattributed_target_regions=1).ready_for_physical_action
        )

    def test_no_frontier_can_handoff_when_all_regions_are_attributed(self) -> None:
        """Candidate exhaustion is sufficient once every target region is a shadow."""

        gate = self._gate(blocked_open_frontier=False)
        self.assertTrue(gate.ready_for_physical_action)
        self.assertTrue(gate.semantic_shadow_ready)

    def test_full_coverage_remains_preferred_completion(self) -> None:
        """80% coverage passes without requiring a hidden-shadow explanation."""

        gate = self._gate(
            coverage_ratio=0.80,
            unresolved_target_regions=0,
            likely_occluders=(),
            blocked_open_frontier=False,
            safe_candidates_exhausted=False,
        )
        self.assertTrue(gate.ready_for_physical_action)
        self.assertTrue(gate.full_coverage_met)
        self.assertFalse(gate.semantic_target_ready)
        self.assertFalse(gate.semantic_shadow_ready)

    def test_closed_platform_and_target_evidence_handoff_at_quality_floor(self) -> None:
        """5003-like evidence may hand off below the preferred 80% target."""

        gate = self._gate(
            coverage_ratio=0.7959183673469388,
            successful_views=16,
            unresolved_target_regions=430,
            likely_occluders=(),
            safe_candidates_exhausted=False,
            platform_boundary_complete=True,
            target_evidence_sufficient=True,
        )

        self.assertTrue(gate.ready_for_physical_action)
        self.assertFalse(gate.full_coverage_met)
        self.assertTrue(gate.semantic_target_ready)
        self.assertFalse(gate.semantic_shadow_ready)
        self.assertEqual("platform_boundary_target_understood", gate.reason)

    def test_target_evidence_handoff_keeps_boundary_and_quality_guards(self) -> None:
        """目标已发现不能绕过平台边界、覆盖底线或未归属区域。"""

        target_ready = {"target_evidence_sufficient": True, "likely_occluders": ()}
        self.assertFalse(
            self._gate(coverage_ratio=0.749, **target_ready).ready_for_physical_action
        )
        self.assertFalse(
            self._gate(
                platform_boundary_complete=False, **target_ready
            ).ready_for_physical_action
        )
        self.assertFalse(
            self._gate(
                unattributed_target_regions=1, **target_ready
            ).ready_for_physical_action
        )
        self.assertFalse(
            self._gate(successful_views=2, **target_ready).ready_for_physical_action
        )

    def test_resolved_high_coverage_does_not_require_three_view_names(self) -> None:
        """Closed evidence may hand off even when only two views added support."""

        gate = self._gate(
            coverage_ratio=0.936,
            successful_views=2,
            unresolved_target_regions=0,
            unattributed_target_regions=0,
            safe_candidates_exhausted=True,
        )

        self.assertTrue(gate.ready_for_physical_action)
        self.assertTrue(gate.full_coverage_met)
        self.assertEqual("free_space_coverage_resolved", gate.reason)

    def test_high_free_coverage_cannot_hide_unattributed_target_region(self) -> None:
        """High free-space coverage alone cannot excuse target-sized unknowns."""

        gate = self._gate(
            coverage_ratio=0.92,
            successful_views=6,
            unresolved_target_regions=1,
            unattributed_target_regions=1,
            likely_occluders=(),
            safe_candidates_exhausted=True,
        )

        self.assertFalse(gate.ready_for_physical_action)
        self.assertFalse(gate.full_coverage_met)
        self.assertEqual("dynamic_coverage_unreachable", gate.reason)

    def test_unresolved_blocker_geometry_prevents_physical_handoff(self) -> None:
        """平台覆盖达标也不能绕过高阴影障碍的 OBB 收敛门槛。"""

        gate = self._gate(
            coverage_ratio=0.82,
            unresolved_target_regions=0,
            unattributed_target_regions=0,
            blocker_geometry_ready=False,
        )

        self.assertFalse(gate.ready_for_physical_action)
        self.assertFalse(gate.full_coverage_met)
        self.assertEqual("blocker_geometry_unresolved", gate.reason)

    def test_unresolved_high_coverage_still_requires_multiple_views(self) -> None:
        """A high ratio alone cannot excuse unresolved target-sized space."""

        gate = self._gate(
            coverage_ratio=0.936,
            successful_views=2,
            unresolved_target_regions=12,
            unattributed_target_regions=1,
            likely_occluders=(),
            safe_candidates_exhausted=True,
        )

        self.assertFalse(gate.ready_for_physical_action)
        self.assertFalse(gate.full_coverage_met)
        self.assertEqual("dynamic_coverage_unreachable", gate.reason)


class ProvisionalPathSafetyTests(unittest.TestCase):
    """Verify observation-only approach-corridor construction."""

    @staticmethod
    def _target_points() -> np.ndarray:
        """Return visible/planning points for a 24 mm cube.

        输入：无。输出：平台中部立方体的八个角点。
        """

        center = np.array([0.23, 0.0, 0.062], dtype=np.float64)
        offsets = np.array(
            [
                [x, y, z]
                for x in (-0.012, 0.012)
                for y in (-0.012, 0.012)
                for z in (-0.012, 0.012)
            ],
            dtype=np.float64,
        )
        return center + offsets

    def test_fully_explained_corridor_is_ready(self) -> None:
        """A fully observed workplane must not request another path view."""

        fine_centers, _ = clutter_perception.workplane_grid()
        evidence = nbv_policy.build_provisional_path_safety(
            {
                "planning_target_points": self._target_points(),
                "accounted_workspace_cells": set(range(len(fine_centers))),
                "confident_obstacle_footprint_cells": set(),
            },
            corridor_length=0.09,
            corridor_half_width=0.018,
            max_unknown_ratio=0.10,
        )
        self.assertTrue(evidence.enabled)
        self.assertTrue(evidence.ready)
        self.assertIsNotNone(evidence.selected)

    def test_best_unblocked_corridor_requests_unknown_cells(self) -> None:
        """Known obstacles steer selection, then unknown cells request a view."""

        target_points = self._target_points()
        center = np.mean(target_points, axis=0)
        fine_centers, _ = clutter_perception.workplane_grid()
        all_cells = set(range(len(fine_centers)))
        plus_x = set(
            nbv_policy._corridor_cells(
                fine_centers,
                center[:2],
                np.array([1.0, 0.0]),
                0.015,
                0.105,
                0.018,
            )
        )
        blocked_other_directions: set[int] = set()
        for direction in (
            np.array([-1.0, 0.0]),
            np.array([0.0, 1.0]),
            np.array([0.0, -1.0]),
        ):
            blocked_other_directions.update(
                nbv_policy._corridor_cells(
                    fine_centers,
                    center[:2],
                    direction,
                    0.015,
                    0.105,
                    0.018,
                )
            )
        evidence = nbv_policy.build_provisional_path_safety(
            {
                "planning_target_points": target_points,
                "accounted_workspace_cells": all_cells - plus_x,
                "confident_obstacle_footprint_cells": blocked_other_directions,
            },
            corridor_length=0.09,
            corridor_half_width=0.018,
            max_unknown_ratio=0.10,
        )
        self.assertFalse(evidence.ready)
        self.assertEqual("x_positive", evidence.selected.name)
        self.assertTrue(evidence.selected.unknown_cells)
        self.assertTrue(evidence.candidate_cells)

    def test_missing_target_geometry_disables_path_phase(self) -> None:
        """No target cloud means target discovery, not invented path geometry."""

        evidence = nbv_policy.build_provisional_path_safety(
            {"target_points": np.empty((0, 3))},
            corridor_length=0.09,
            corridor_half_width=0.018,
            max_unknown_ratio=0.10,
        )
        self.assertFalse(evidence.enabled)
        self.assertEqual("target_geometry_unavailable", evidence.reason)


if __name__ == "__main__":
    unittest.main()
