"""Tests for RGB-D-only platform boundary discovery.

验证平台高度、支撑域和边界闭合都来自 platform geom-id
像素，而不是 MJCF 平台位姿或尺寸。
"""

from __future__ import annotations

import inspect
from pathlib import Path
import sys
import unittest

import numpy as np


ROOT_07 = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT_07 / "core"
for path in (ROOT_07, CORE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import nbv_policy
import observed_platform
import workflow
import workspace_nbv


class ObservedPlatformTests(unittest.TestCase):
    """Exercise the public observed-platform contracts. / 验证公开契约。"""

    @staticmethod
    def _evidence(
        *,
        observed: set[int],
        outside: set[int] = set(),
        opened: set[int] = set(),
        plane_z: float = 0.073,
    ) -> observed_platform.PlatformViewEvidence:
        """Build compact synthetic view evidence. / 构造紧凑的合成视角证据。"""

        return observed_platform.PlatformViewEvidence(
            plane_z=plane_z,
            platform_points=np.zeros((max(1, len(observed)), 3)),
            observed_cells=frozenset(observed),
            outside_cells=frozenset(outside),
            resolved_cells=frozenset(observed | outside),
            open_cells=frozenset(opened),
            touches_image_edges=("right",) if opened else (),
        )

    def test_platform_plane_is_estimated_from_platform_id_points(self) -> None:
        """The measured top plane must replace the unrelated default height."""

        height = width = 16
        world = np.zeros((height, width, 3), dtype=np.float64)
        world[..., 0] = np.linspace(-0.06, 0.06, width)[None, :]
        world[..., 1] = np.linspace(-0.06, 0.06, height)[:, None]
        world[..., 2] = 0.073
        geom_ids = np.full((height, width), 7, dtype=np.int64)
        centers = np.array([[0.0, 0.0], [0.02, 0.0]], dtype=np.float64)
        evidence = observed_platform.observe_platform_view(
            world=world,
            valid_depth=np.ones((height, width), dtype=bool),
            segmentation_geom_ids=geom_ids,
            platform_geom_id=7,
            camera_position=np.array([0.0, 0.0, 0.5]),
            camera_matrix=np.eye(3),
            fovy_degrees=60.0,
            grid_centers_xy=centers,
            grid_shape=(1, 2),
            grid_resolution=0.02,
            grid_origin_xy=(-0.01, -0.01),
            plane_bin_size=0.003,
            plane_tolerance=0.005,
            projection_depth_tolerance=0.004,
            edge_band_pixels=2,
            minimum_edge_rays=2,
            minimum_platform_points=20,
        )
        self.assertIsNotNone(evidence)
        assert evidence is not None
        self.assertAlmostEqual(0.073, evidence.plane_z, places=6)
        self.assertGreaterEqual(len(evidence.platform_points), 20)

    def test_open_image_edge_keeps_platform_boundary_unresolved(self) -> None:
        """An unresolved continuation cannot be called a discovered boundary."""

        centers = np.column_stack(np.meshgrid(np.arange(4), np.arange(4))).reshape(-1, 2)
        result = observed_platform.merge_platform_views(
            [("home", self._evidence(observed={5, 6, 9, 10}, opened={7}))],
            grid_centers_xy=centers,
        )
        self.assertFalse(result.boundary_complete)
        self.assertEqual(frozenset({7}), result.pending_open_cells)

    def test_later_view_resolves_an_old_open_frontier(self) -> None:
        """A later platform/outside measurement closes the matching frontier."""

        grid_x, grid_y = np.meshgrid(np.arange(5), np.arange(5), indexing="xy")
        centers = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        result = observed_platform.merge_platform_views(
            [
                ("home", self._evidence(observed={6, 7, 11, 12}, opened={8})),
                (
                    "next",
                    self._evidence(
                        observed={8, 13, 16, 17, 18},
                        outside={1, 2, 3, 5, 9, 10, 14, 15, 19, 21, 22, 23},
                        opened=set(),
                    ),
                ),
            ],
            grid_centers_xy=centers,
        )
        self.assertTrue(result.boundary_complete)
        self.assertFalse(result.pending_open_cells)

    def test_distant_background_does_not_close_hidden_platform_strip(self) -> None:
        """Background beyond support extrema is not local boundary evidence."""

        grid_x, grid_y = np.meshgrid(np.arange(7), np.arange(7), indexing="xy")
        centers = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        result = observed_platform.merge_platform_views(
            [
                (
                    "home",
                    self._evidence(
                        observed={16, 17, 23, 24},
                        outside={0, 6, 42, 48},
                        opened={15, 22},
                    ),
                )
            ],
            grid_centers_xy=centers,
            inference_enabled=True,
            inference_minimum_edge_cells=1,
        )

        self.assertFalse(result.boundary_complete)
        self.assertEqual(frozenset({15, 22}), result.pending_open_cells)

    def test_inferred_rectangle_keeps_occluded_interior_unknown(self) -> None:
        """A hidden interior strip belongs to the domain, not observed support."""

        grid_x, grid_y = np.meshgrid(np.arange(7), np.arange(7), indexing="xy")
        centers = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        support = {
            8, 9, 10, 11, 12,
            15, 19,
            22, 26,
            29, 33,
            36, 37, 38, 39, 40,
        }
        outside = {
            1, 2, 3, 4, 5,
            7, 13, 14, 20, 21, 27, 28, 34, 35, 41,
            43, 44, 45, 46, 47,
        }
        result = observed_platform.merge_platform_views(
            [("home", self._evidence(observed=support, outside=outside))],
            grid_centers_xy=centers,
            inference_enabled=True,
            inference_minimum_edge_cells=1,
        )

        interior = {row * 7 + col for row in range(1, 6) for col in range(1, 6)}
        self.assertTrue(result.boundary_complete)
        self.assertTrue(interior.issubset(result.domain_cells))
        self.assertFalse((interior - support) & result.observed_cells)

    def test_three_measured_sides_create_conservative_boundary_inference(self) -> None:
        """Three repeated edge fragments may close only a conservative hypothesis."""

        grid_x, grid_y = np.meshgrid(np.arange(5), np.arange(5), indexing="xy")
        centers = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        support = {6, 7, 8, 11, 12, 13, 16, 17, 18}
        outside = {1, 2, 3, 5, 9, 10, 14, 15, 19}
        records = [
            (
                name,
                self._evidence(
                    observed=support,
                    outside=outside,
                    opened={21, 22, 23},
                ),
            )
            for name in ("home", "left", "right")
        ]
        result = observed_platform.merge_platform_views(
            records,
            grid_centers_xy=centers,
            inference_enabled=True,
            inference_minimum_views=3,
            inference_minimum_edge_cells=3,
            inference_minimum_confidence=0.78,
        )

        self.assertFalse(result.boundary_complete)
        self.assertTrue(result.boundary_inferred)
        self.assertGreaterEqual(result.boundary_inference_confidence, 0.78)
        self.assertEqual(("left", "right", "bottom"), result.observed_edge_sides)
        self.assertEqual(((0.5, 3.5), (0.5, 4.5)), result.inferred_bounds_xy)

    def test_two_measured_sides_do_not_authorize_boundary_inference(self) -> None:
        """A corner alone cannot determine the missing platform extent."""

        grid_x, grid_y = np.meshgrid(np.arange(5), np.arange(5), indexing="xy")
        centers = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        support = {6, 7, 8, 11, 12, 13, 16, 17, 18}
        outside = {1, 2, 3, 5, 10, 15}
        result = observed_platform.merge_platform_views(
            [
                (name, self._evidence(observed=support, outside=outside))
                for name in ("home", "left", "right")
            ],
            grid_centers_xy=centers,
            inference_enabled=True,
            inference_minimum_views=3,
            inference_minimum_edge_cells=3,
            inference_minimum_confidence=0.78,
        )

        self.assertFalse(result.boundary_complete)
        self.assertFalse(result.boundary_inferred)
        self.assertEqual(("left", "bottom"), result.observed_edge_sides)

    def test_disconnected_collinear_fragments_form_one_polygon_edge(self) -> None:
        """An occluder gap must not split one physical platform edge."""

        size = 9
        grid_x, grid_y = np.meshgrid(
            np.arange(size), np.arange(size), indexing="xy"
        )
        centers = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        support = {
            row * size + col
            for row in range(2, 7)
            for col in range(2, 7)
        }
        outside: set[int] = set()
        # Each side has two short pieces separated by an unseen middle gap.
        # 每条边只有两段短证据，中间缺口模拟障碍遮挡。
        for col in (2, 3, 5, 6):
            outside.update({size + col, 7 * size + col})
        for row in (2, 3, 5, 6):
            outside.update({row * size + 1, row * size + 7})

        polygon, confidence, lines = (
            observed_platform._infer_convex_platform_polygon(
                support_cells=support,
                outside_cells=outside,
                grid_centers_xy=centers,
                source_view_count=3,
                minimum_views=3,
                minimum_edge_points=2,
            )
        )

        self.assertIsNotNone(polygon)
        self.assertEqual(4, len(lines))
        self.assertGreaterEqual(confidence, 0.78)
        assert polygon is not None
        polygon_xy = np.asarray(polygon)
        np.testing.assert_allclose(np.min(polygon_xy, axis=0), [1.5, 1.5])
        np.testing.assert_allclose(np.max(polygon_xy, axis=0), [6.5, 6.5])

    def test_rotated_platform_uses_polygon_not_axis_aligned_rectangle(self) -> None:
        """Four diagonal edge traces must close a rotated polygon hypothesis."""

        values = np.arange(-0.8, 0.81, 0.1)
        grid_x, grid_y = np.meshgrid(values, values, indexing="xy")
        centers = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        size = len(values)
        support = {
            index
            for index, (x_value, y_value) in enumerate(centers)
            if abs(x_value) + abs(y_value) <= 0.55 + 1e-9
        }
        outside: set[int] = set()
        for cell in support:
            row, col = divmod(cell, size)
            for neighbor in (
                (row - 1) * size + col,
                (row + 1) * size + col,
                row * size + col - 1,
                row * size + col + 1,
            ):
                if 0 <= neighbor < len(centers) and neighbor not in support:
                    outside.add(neighbor)
        result = observed_platform.merge_platform_views(
            [
                (name, self._evidence(observed=support, outside=outside))
                for name in ("home", "side_a", "side_b")
            ],
            grid_centers_xy=centers,
            inference_enabled=True,
            inference_minimum_views=3,
            inference_minimum_edge_cells=3,
            inference_minimum_confidence=0.78,
        )

        self.assertFalse(result.boundary_complete)
        self.assertTrue(result.boundary_inferred)
        self.assertEqual("multi_edge_polygon_inference", result.boundary_inference_reason)
        self.assertEqual(4, len(result.observed_edge_lines))
        self.assertIsNotNone(result.inferred_polygon_xy)

    def test_five_edge_platform_rejects_cross_edge_false_line(self) -> None:
        """A polygon fit must keep five true sides and discard an accidental line."""

        angles = np.linspace(0.0, 2.0 * np.pi, 6)[:-1] + np.pi / 2.0
        vertices = np.column_stack(
            [0.4 * np.cos(angles), 0.4 * np.sin(angles)]
        )
        transitions = np.vstack(
            [
                (1.0 - fraction) * first + fraction * second
                for first, second in zip(
                    vertices, np.roll(vertices, -1, axis=0), strict=True
                )
                for fraction in np.linspace(0.1, 0.9, 5)
            ]
        )
        support = np.vstack([[0.0, 0.0], 0.5 * vertices])
        raw_lines = observed_platform._extract_platform_edge_lines(
            transition_points=transitions,
            support_points=support,
            resolution=0.05,
            minimum_edge_points=3,
        )
        polygon, selected_lines = (
            observed_platform._select_consistent_edge_polygon(
                raw_lines,
                support_points=support,
                transition_points=transitions,
                resolution=0.05,
            )
        )

        self.assertGreater(len(raw_lines), 5)
        self.assertEqual(5, len(selected_lines))
        self.assertIsNotNone(polygon)

    def test_small_boundary_gap_allows_two_view_inference(self) -> None:
        """A short remaining frontier may use inference instead of a third view."""

        grid_x, grid_y = np.meshgrid(np.arange(5), np.arange(5), indexing="xy")
        centers = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        support = {6, 7, 8, 11, 12, 13, 16, 17, 18}
        outside = {1, 2, 3, 5, 9, 10, 14, 15, 19}
        result = observed_platform.merge_platform_views(
            [
                (
                    name,
                    self._evidence(
                        observed=support,
                        outside=outside,
                        opened={21},
                    ),
                )
                for name in ("home", "side")
            ],
            grid_centers_xy=centers,
            inference_enabled=True,
            inference_minimum_views=3,
            inference_minimum_edge_cells=3,
            inference_minimum_confidence=0.78,
            inference_near_complete_minimum_views=2,
            inference_near_complete_max_open_ratio=0.10,
        )

        self.assertFalse(result.boundary_complete)
        self.assertTrue(result.boundary_inferred)
        self.assertLessEqual(result.boundary_missing_ratio, 0.10)
        self.assertEqual(
            "near_complete_boundary_filled",
            result.boundary_inference_reason,
        )

    def test_large_boundary_gap_still_requires_more_views(self) -> None:
        """Two views cannot fill a broad unresolved platform continuation."""

        grid_x, grid_y = np.meshgrid(np.arange(5), np.arange(5), indexing="xy")
        centers = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        support = {6, 7, 8, 11, 12, 13, 16, 17, 18}
        outside = {1, 2, 3, 5, 9, 10, 14, 15, 19}
        result = observed_platform.merge_platform_views(
            [
                (
                    name,
                    self._evidence(
                        observed=support,
                        outside=outside,
                        opened={20, 21, 22, 23},
                    ),
                )
                for name in ("home", "side")
            ],
            grid_centers_xy=centers,
            inference_enabled=True,
            inference_minimum_views=3,
            inference_minimum_edge_cells=3,
            inference_minimum_confidence=0.78,
            inference_near_complete_minimum_views=2,
            inference_near_complete_max_open_ratio=0.10,
        )

        self.assertFalse(result.boundary_inferred)
        self.assertGreater(result.boundary_missing_ratio, 0.10)
        self.assertEqual(
            "insufficient_independent_views",
            result.boundary_inference_reason,
        )

    def test_coverage_denominator_is_the_observed_platform_domain(self) -> None:
        """Exploration-envelope cells outside the platform must not dilute coverage."""

        scan = {
            "platform_domain_cells": {10, 11, 12, 13},
            "observed_plane_cells": {10, 11, 12},
            "confident_obstacle_footprint_cells": {13},
            "platform_boundary_complete": True,
            "target_points": np.empty((0, 3)),
        }
        state = workspace_nbv.build_workspace_coverage(scan)
        self.assertEqual(frozenset({10, 11, 12, 13}), state.accounted_cells)
        self.assertEqual(1.0, state.accounted_coverage_ratio)
        self.assertEqual(1.0, state.free_space_coverage_ratio)
        self.assertEqual(0.75, state.plane_coverage_ratio)
        self.assertFalse(state.unknown_cells)

    def test_unresolved_platform_boundary_blocks_physical_action(self) -> None:
        """High local coverage alone must not authorize clearing."""

        gate = nbv_policy.evaluate_workspace_survey(
            coverage_ratio=0.95,
            successful_views=5,
            coverage_goal=0.80,
            minimum_views=3,
            semantic_coverage_floor=0.75,
            semantic_minimum_views=3,
            unresolved_target_regions=1,
            unattributed_target_regions=0,
            likely_occluders=(("clutter_00", 20),),
            blocked_open_frontier=True,
            safe_candidates_exhausted=True,
            platform_boundary_complete=False,
        )
        self.assertFalse(gate.ready_for_physical_action)
        self.assertEqual("platform_boundary_unresolved", gate.reason)

    def test_high_confidence_inferred_boundary_can_handoff(self) -> None:
        """Accepted RGB-D inference may replace direct closure at the survey gate."""

        gate = nbv_policy.evaluate_workspace_survey(
            coverage_ratio=0.82,
            successful_views=3,
            coverage_goal=0.80,
            minimum_views=3,
            semantic_coverage_floor=0.75,
            semantic_minimum_views=3,
            unresolved_target_regions=0,
            unattributed_target_regions=0,
            likely_occluders=(),
            blocked_open_frontier=True,
            safe_candidates_exhausted=True,
            platform_boundary_complete=False,
            platform_boundary_inferred=True,
            platform_boundary_inference_confidence=0.81,
            platform_boundary_inference_min_confidence=0.78,
        )

        self.assertTrue(gate.ready_for_physical_action)
        self.assertTrue(gate.full_coverage_met)

    def test_inferred_boundary_survives_coverage_memory(self) -> None:
        """Inference evidence must survive perception-to-controller handoff."""

        scan = {
            "platform_domain_cells": {0, 1, 2, 3},
            "observed_plane_cells": {0, 1, 2},
            "confident_obstacle_footprint_cells": {3},
            "platform_boundary_complete": False,
            "platform_boundary_inferred": True,
            "platform_boundary_inference_confidence": 0.82,
            "inferred_platform_bounds_xy": ((0.1, 0.3), (-0.2, 0.2)),
            "observed_platform_edge_sides": ("left", "right", "bottom"),
            "observed_platform_edge_lines": (
                {
                    "normal_xy": [1.0, 0.0],
                    "offset": 0.3,
                    "point_count": 4,
                    "span": 0.2,
                    "mean_residual": 0.001,
                },
            ),
            "inferred_platform_polygon_xy": (
                (0.1, -0.2),
                (0.3, -0.2),
                (0.3, 0.2),
                (0.1, 0.2),
            ),
            "target_points": np.empty((0, 3)),
        }
        memory = workspace_nbv.WorkspaceCoverageMemory().observe(
            scan,
            scene_epoch=0,
        )
        merged = memory.apply_to_scan(scan)
        state = workspace_nbv.build_workspace_coverage(merged)

        self.assertTrue(state.platform_boundary_inferred)
        self.assertAlmostEqual(0.82, state.platform_boundary_inference_confidence)
        self.assertEqual(((0.1, 0.3), (-0.2, 0.2)), state.inferred_platform_bounds_xy)
        self.assertEqual(
            ("bottom", "left", "right"),
            state.observed_platform_edge_sides,
        )
        self.assertEqual(1, len(state.observed_platform_edge_lines))
        self.assertEqual(
            ((0.1, -0.2), (0.3, -0.2), (0.3, 0.2), (0.1, 0.2)),
            state.inferred_platform_polygon_xy,
        )

    def test_confirmed_edge_frontiers_are_ranked_after_missing_edges(self) -> None:
        """NBV should inspect a new polygon edge before repeating a known one."""

        centers, shape = workspace_nbv.clutter_perception.workplane_grid()
        resolution = float(workspace_nbv.cfg.WORKPLANE_GRID_RESOLUTION)
        left_cell = int(np.argmin(centers[:, 0]))
        middle_cell = int(np.argmin(np.linalg.norm(centers, axis=1)))

        def frontier(name: str, cell: int) -> workspace_nbv.WorkspaceFrontier:
            return workspace_nbv.WorkspaceFrontier(
                frontier_id=name,
                cells=frozenset({cell}),
                boundary_cells=frozenset({cell}),
                center_xy=centers[cell],
                known_side_direction=np.array([1.0, 0.0]),
                area=resolution * resolution,
            )

        edge_lines = (
            {
                "normal_xy": [-1.0, 0.0],
                "offset": -float(centers[left_cell, 0]),
                "point_count": 4,
                "span": 0.1,
                "mean_residual": 0.0,
            },
        )
        ordered = workspace_nbv._prioritize_unconfirmed_edge_frontiers(
            (frontier("known", left_cell), frontier("missing", middle_cell)),
            shape=shape,
            resolution=resolution,
            edge_lines=edge_lines,
        )

        self.assertEqual(middle_cell, next(iter(ordered[0].cells)))
        self.assertEqual("frontier_00", ordered[0].frontier_id)

    def test_low_confidence_inferred_boundary_remains_unresolved(self) -> None:
        """A hypothesis below threshold cannot authorize physical action."""

        gate = nbv_policy.evaluate_workspace_survey(
            coverage_ratio=0.95,
            successful_views=5,
            coverage_goal=0.80,
            minimum_views=3,
            semantic_coverage_floor=0.75,
            semantic_minimum_views=3,
            unresolved_target_regions=0,
            unattributed_target_regions=0,
            likely_occluders=(),
            blocked_open_frontier=True,
            safe_candidates_exhausted=True,
            platform_boundary_complete=False,
            platform_boundary_inferred=True,
            platform_boundary_inference_confidence=0.70,
            platform_boundary_inference_min_confidence=0.78,
        )

        self.assertFalse(gate.ready_for_physical_action)
        self.assertEqual("platform_boundary_unresolved", gate.reason)

    def test_runtime_setup_does_not_read_platform_geom_extent(self) -> None:
        """The startup function has no model input and no geom-truth access."""

        source = inspect.getsource(workflow.configure_runtime_exploration_envelope)
        self.assertNotIn("geom_pos", source)
        self.assertNotIn("geom_size", source)
        self.assertNotIn("model", inspect.signature(
            workflow.configure_runtime_exploration_envelope
        ).parameters)


if __name__ == "__main__":
    unittest.main()
