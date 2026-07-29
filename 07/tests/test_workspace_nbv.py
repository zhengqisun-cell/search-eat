"""Focused tests for measured workplane coverage and autonomous workspace NBV.

Inputs / 输入:
    Synthetic RGB-D plane points/coverage cells and the checked-in MuJoCo robot
    model for robot-only kinematic invariance checks.

Outputs / 输出:
    Regression assertions that coverage is measured rather than theoretical,
    frontiers react to current unknown space, easy scenes can stop early, and
    unsafe unknown-space motion cannot be rescued by a high score.
"""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np


ROOT_07 = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT_07 / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

import active_view_planning
import clutter_perception
import observed_path_safety
import robot_observation
import workspace_nbv


class WorkplaneCoverageTests(unittest.TestCase):
    def test_workplane_cells_require_real_point_support(self) -> None:
        resolution = float(clutter_perception.cfg.WORKPLANE_GRID_RESOLUTION)
        x = clutter_perception.cfg.PLATFORM_X_RANGE[0] + 0.5 * resolution
        y = clutter_perception.cfg.PLATFORM_Y_RANGE[0] + 0.5 * resolution
        one = np.array([[x, y, clutter_perception.cfg.PLAT_TOP]])
        two = np.vstack([one, one + np.array([0.001, 0.001, 0.0])])
        self.assertEqual(set(), clutter_perception.workplane_cells_from_points(one))
        self.assertEqual({0}, clutter_perception.workplane_cells_from_points(two))

    def test_merge_keeps_theoretical_and_measured_coverage_separate(self) -> None:
        view = {
            "name": "home",
            "target_points": np.empty((0, 3)),
            "target_colors": np.empty((0, 3)),
            "clutter": [],
            "workspace_cells": {0, 1, 2, 3},
            "observed_plane_cells": {1, 2},
            "workplane_points": np.empty((0, 3)),
        }
        scan = clutter_perception.merge_views([view])
        self.assertEqual({0, 1, 2, 3}, scan["workspace_cells"])
        self.assertEqual({1, 2}, scan["observed_plane_cells"])
        self.assertNotEqual(
            len(scan["workspace_cells"]),
            len(scan["accounted_workspace_cells"]),
        )

    def test_frontier_moves_when_unknown_geometry_changes(self) -> None:
        shape = (6, 6)
        first = workspace_nbv.build_workspace_frontiers(
            {7, 8, 9},
            shape,
            0.008,
            accounted_cells={1, 2, 3},
        )
        second = workspace_nbv.build_workspace_frontiers(
            {25, 26, 27},
            shape,
            0.008,
            accounted_cells={19, 20, 21},
        )
        self.assertTrue(first)
        self.assertTrue(second)
        self.assertFalse(np.allclose(first[0].center_xy, second[0].center_xy))

    def test_direct_target_evidence_skips_global_exploration(self) -> None:
        scan = {"target_points": np.zeros((80, 3), dtype=np.float64)}
        self.assertFalse(workspace_nbv.global_exploration_required(scan, 80))
        self.assertTrue(
            workspace_nbv.global_exploration_required(
                {"target_points": np.zeros((79, 3), dtype=np.float64)},
                80,
            )
        )

    def test_scene_epoch_is_preserved_in_coverage_state(self) -> None:
        state = workspace_nbv.build_workspace_coverage(
            {
                "observed_plane_cells": {0, 1},
                "confident_obstacle_footprint_cells": {2},
                "coverage_source_views": {"0": ("home",)},
            },
            scene_epoch=4,
        )
        self.assertEqual(4, state.scene_epoch)
        self.assertEqual(frozenset({0, 1, 2}), state.accounted_cells)

    def test_target_fit_rejects_unknown_sliver_smaller_than_target(self) -> None:
        """A thin unseen strip must not keep the hidden-target search alive."""

        cells = {row * 8 + 3 for row in range(8)}
        fitted = workspace_nbv._target_fit_cells(
            cells,
            (8, 8),
            0.008,
            (0.024, 0.024),
        )
        self.assertEqual(set(), fitted)

    def test_camera_ray_attributes_unknown_region_to_observed_blocker(self) -> None:
        occupancy = SimpleNamespace(
            obb_center_xy=np.array([0.23, 0.0]),
            obb_axes_xy=np.eye(2),
            obb_half_xy=np.array([0.02, 0.04]),
            z_range=np.array([0.05, 0.15]),
        )
        self.assertTrue(
            workspace_nbv._segment_intersects_occupancy_xy(
                np.array([0.10, 0.0]),
                np.array([0.30, 0.0]),
                occupancy,
            )
        )
        self.assertFalse(
            workspace_nbv._segment_intersects_occupancy_xy(
                np.array([0.10, 0.10]),
                np.array([0.30, 0.10]),
                occupancy,
            )
        )
        self.assertTrue(
            workspace_nbv._segment_shadowed_by_occupancy(
                np.array([0.10, 0.0, 0.25]),
                np.array([0.30, 0.0, 0.0625]),
                occupancy,
            )
        )
        low_occupancy = SimpleNamespace(
            obb_center_xy=occupancy.obb_center_xy,
            obb_axes_xy=occupancy.obb_axes_xy,
            obb_half_xy=occupancy.obb_half_xy,
            z_range=np.array([0.05, 0.07]),
        )
        self.assertFalse(
            workspace_nbv._segment_shadowed_by_occupancy(
                np.array([0.10, 0.0, 0.25]),
                np.array([0.30, 0.0, 0.0625]),
                low_occupancy,
            )
        )

    def test_resolved_blocker_shadow_completes_global_target_search(self) -> None:
        centers, shape = clutter_perception.workplane_grid()
        occupancy = SimpleNamespace(
            obb_center_xy=np.array([0.23, 0.0]),
            obb_axes_xy=np.eye(2),
            obb_half_xy=np.array([0.016, 0.035]),
            z_range=np.array([0.05, 0.15]),
            source_views=("home", "side"),
            confidence=0.9,
        )
        obstacle_cells = {
            index
            for index, center in enumerate(centers)
            if workspace_nbv._point_in_occupancy_xy(center, occupancy)
        }
        shadow_cells = {
            index
            for index, center in enumerate(centers)
            if 0.27 <= center[0] <= 0.31 and -0.028 <= center[1] <= 0.028
        }
        all_cells = set(range(shape[0] * shape[1]))
        observed = all_cells - obstacle_cells - shadow_cells
        scan = {
            "target_points": np.empty((0, 3)),
            "observed_plane_cells": observed,
            "confident_obstacle_footprint_cells": obstacle_cells,
            "coverage_source_views": {
                str(cell): ("home", "side")
                for cell in observed
            },
            "occupancies": {"clutter_00": occupancy},
            "views": [
                {
                    "name": "home",
                    "camera_position": [0.10, 0.0, 0.25],
                    "visible_workplane_cells": sorted(all_cells),
                },
                {
                    "name": "side",
                    "camera_position": [0.10, 0.01, 0.25],
                    "visible_workplane_cells": sorted(all_cells),
                },
            ],
        }
        state = workspace_nbv.build_workspace_coverage(scan, min_target_points=80)
        self.assertTrue(state.target_hypothesis_cells)
        self.assertTrue(state.resolved_shadow_hypothesis_cells)
        self.assertFalse(state.search_priority_cells)
        self.assertTrue(state.target_search_complete)
        self.assertEqual("clutter_00", state.likely_occluders[0][0])
        self.assertFalse(workspace_nbv.global_exploration_required(scan, 80, state))

    def test_unseen_target_sized_region_still_requires_global_search(self) -> None:
        state = workspace_nbv.build_workspace_coverage(
            {
                "target_points": np.empty((0, 3)),
                "observed_plane_cells": set(),
                "confident_obstacle_footprint_cells": set(),
                "coverage_source_views": {},
                "occupancies": {},
                "views": [],
            },
            min_target_points=80,
        )
        self.assertTrue(state.unattributed_target_hypothesis_cells)
        self.assertFalse(state.target_search_complete)
        self.assertTrue(
            workspace_nbv.global_exploration_required(
                {"target_points": np.empty((0, 3))},
                80,
                state,
            )
        )

    def test_joint_fallback_interleaves_multiple_frontiers_before_limit(self) -> None:
        """有限候选池必须覆盖多个未知区域，而非被首个 frontier 占满。"""

        frontiers = tuple(
            workspace_nbv.WorkspaceFrontier(
                frontier_id=f"frontier_{index}",
                cells=frozenset({index}),
                boundary_cells=frozenset({index}),
                center_xy=np.array([0.20 + 0.03 * index, -0.05 + 0.05 * index]),
                known_side_direction=np.array([1.0, 0.0]),
                area=0.001,
            )
            for index in range(3)
        )
        state = workspace_nbv.WorkspaceCoverageState(
            scene_epoch=0,
            resolution=0.008,
            shape=(10, 10),
            observed_plane_cells=frozenset(),
            obstacle_footprint_cells=frozenset(),
            accounted_cells=frozenset(),
            unknown_cells=frozenset({0, 1, 2}),
            plane_coverage_ratio=0.0,
            accounted_coverage_ratio=0.0,
            frontiers=frontiers,
            successful_distinct_views=1,
        )
        model = SimpleNamespace(
            jnt_range=np.tile(np.array([[-1.5, 1.5]], dtype=np.float64), (6, 1))
        )

        candidates = workspace_nbv._frontier_joint_candidates(model, state)

        self.assertEqual(len(candidates), workspace_nbv.cfg.GLOBAL_CANDIDATE_MAX_IK)
        self.assertEqual(
            {candidate[1].frontier_id for candidate in candidates[:3]},
            {"frontier_0", "frontier_1", "frontier_2"},
        )


class WorkspacePathSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import mujoco

        cls.mujoco = mujoco
        cls.model = mujoco.MjModel.from_xml_path(
            str(ROOT_07 / "scenes" / "model" / "full_occlusion.xml")
        )

    def _home_data(self):
        data = self.mujoco.MjData(self.model)
        data.qpos[:6] = robot_observation.HOME
        data.ctrl[:6] = robot_observation.HOME
        self.mujoco.mj_forward(self.model, data)
        return data

    def test_unknown_workplane_motion_is_a_hard_rejection(self) -> None:
        data = self._home_data()
        probe = self.mujoco.MjData(self.model)
        active_view_planning.set_robot_only_state(
            self.mujoco,
            self.model,
            probe,
            robot_observation.HOME,
        )
        start_cells = {
            observed_path_safety._workplane_cell_id(probe.geom_xpos[geom_id])
            for geom_id in observed_path_safety.robot_collision_geom_ids(self.model)
            if (self.model.geom(geom_id).name or "")
            in {"fixed_pad_col", "moving_pad_col"}
        }
        goal = robot_observation.HOME.copy()
        goal[0] += 0.8
        result = observed_path_safety.check_known_free_joint_path(
            self.mujoco,
            self.model,
            data,
            goal,
            {cell for cell in start_cells if cell is not None},
        )
        self.assertFalse(result.safe)
        self.assertEqual("unknown_workplane_path", result.reason)

    def test_camera_ik_does_not_depend_on_live_object_qpos(self) -> None:
        data_a = self._home_data()
        data_b = self._home_data()
        if self.model.nq > 6:
            data_b.qpos[6:] = data_a.qpos[6:]
            data_b.qpos[6] += 0.07
        camera_id = int(self.model.camera("wrist_cam").id)
        kwargs = {
            "camera_position": np.array([0.17, 0.03, 0.25]),
            "look_at": np.array([0.24, 0.03, 0.05]),
            "seed": robot_observation.HOME,
            "iters": 20,
        }
        result_a = active_view_planning.camera_pose_ik(
            self.mujoco,
            self.model,
            data_a,
            camera_id,
            **kwargs,
        )
        result_b = active_view_planning.camera_pose_ik(
            self.mujoco,
            self.model,
            data_b,
            camera_id,
            **kwargs,
        )
        np.testing.assert_allclose(result_a[0], result_b[0], atol=1e-12)
        self.assertAlmostEqual(result_a[1], result_b[1], places=12)
        self.assertAlmostEqual(result_a[2], result_b[2], places=12)


if __name__ == "__main__":
    unittest.main()
