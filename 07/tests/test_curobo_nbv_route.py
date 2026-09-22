"""CPU-only tests for the optional cuRobo NBV route adapter.

Inputs / 输入:
    Synthetic observation-limited OBBs and platform boundary evidence.
Outputs / 输出:
    Assertions that scene conversion uses only those observations and retains
    object orientation/support volume. CUDA planning is covered by the runtime
    integration benchmark rather than these unit tests.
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

import curobo_nbv_route


class CuroboObservedSceneTests(unittest.TestCase):
    """Verify the observation-only scene adapter without importing CUDA."""

    def test_observed_scene_contains_oriented_support_anchored_object(self) -> None:
        """观测 OBB 应保留旋转，并从顶面保守延伸到支撑平面。"""

        angle = np.deg2rad(30.0)
        axes = np.array(
            [
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)],
            ],
            dtype=np.float64,
        )
        occupancy = SimpleNamespace(
            obb_center_xy=np.array([0.2, -0.1]),
            obb_axes_xy=axes,
            obb_half_xy=np.array([0.03, 0.02]),
            z_range=np.array([0.09, 0.12]),
        )
        scene = curobo_nbv_route.observed_scene_dict(
            {
                "occupancies": {"clutter_00": occupancy},
                "platform_plane_z": 0.05,
                "platform_boundary_inferred": True,
                "inferred_platform_bounds_xy": ((0.1, 0.3), (-0.2, 0.2)),
            }
        )
        cuboids = scene["cuboid"]
        blocker = cuboids["observed_clutter_00"]
        self.assertTrue(np.allclose(blocker["dims"], [0.06, 0.04, 0.07]))
        self.assertAlmostEqual(float(blocker["pose"][2]), 0.085)
        self.assertAlmostEqual(float(blocker["pose"][3]), np.cos(angle / 2.0))
        self.assertAlmostEqual(float(blocker["pose"][6]), np.sin(angle / 2.0))
        self.assertTrue(
            np.allclose(
                cuboids["observed_platform"]["dims"],
                [0.2, 0.4, 0.05],
            )
        )

    def test_platform_is_not_invented_without_observed_or_inferred_bounds(self) -> None:
        """没有 RGB-D 边界证据时，适配器不得使用预设平台尺寸。"""

        scene = curobo_nbv_route.observed_scene_dict(
            {"occupancies": {}, "platform_plane_z": 0.05}
        )
        self.assertNotIn("observed_platform", scene["cuboid"])

    def test_dense_joint_route_is_simplified_without_moving_endpoints(self) -> None:
        """共线密集路点应被压缩，但起点之外的终点不得改变。"""

        start = np.zeros(6, dtype=np.float64)
        route = np.linspace(start, np.ones(6) * 0.2, 81)
        simplified = curobo_nbv_route._simplify_joint_route(route, start)
        self.assertEqual(1, len(simplified))
        self.assertTrue(np.allclose(simplified[-1], route[-1]))

    def test_curved_joint_route_keeps_shape_change(self) -> None:
        """偏离直线超过容差的绕行点必须保留。"""

        start = np.zeros(6, dtype=np.float64)
        route = np.vstack(
            [
                start,
                np.array([0.1, 0.02, 0.0, 0.0, 0.0, 0.0]),
                np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0]),
            ]
        )
        simplified = curobo_nbv_route._simplify_joint_route(route, start)
        self.assertEqual(2, len(simplified))
        self.assertTrue(np.allclose(simplified[0], route[1]))

    def test_unknown_boundary_is_merged_without_filling_known_free_cells(self) -> None:
        """已知自由区与未知区之间应形成精确合并的薄墙。"""

        state = SimpleNamespace(
            shape=(3, 4),
            resolution=0.008,
            observed_plane_cells=frozenset(
                row * 4 + column for row in range(3) for column in (0, 1)
            ),
        )
        walls, stats = curobo_nbv_route._unknown_workplane_wall_cuboids(
            state,
            plane_z=0.05,
            safe_z=0.16,
        )
        self.assertEqual(3, stats["raw_segments"])
        self.assertEqual(1, len(walls))
        wall = next(iter(walls.values()))
        self.assertTrue(np.allclose(wall["dims"], [0.002, 0.024, 0.11]))
        self.assertAlmostEqual(
            wall["pose"][0],
            curobo_nbv_route.cfg.WORKPLANE_DISCOVERY_X_RANGE[0] + 0.016,
        )

    def test_start_sphere_opens_only_its_overlapping_boundary_segment(self) -> None:
        """起始碰撞球只豁免它占用的边界段，不能删除整面墙。"""

        state = SimpleNamespace(
            shape=(3, 4),
            resolution=0.008,
            observed_plane_cells=frozenset(
                row * 4 + column for row in range(3) for column in (0, 1)
            ),
        )
        x = curobo_nbv_route.cfg.WORKPLANE_DISCOVERY_X_RANGE[0] + 0.016
        y = curobo_nbv_route.cfg.WORKPLANE_DISCOVERY_Y_RANGE[0] + 0.012
        walls, stats = curobo_nbv_route._unknown_workplane_wall_cuboids(
            state,
            plane_z=0.05,
            safe_z=0.16,
            start_spheres=np.array([[x, y, 0.10, 0.002]]),
        )
        self.assertEqual(1, stats["start_exempt"])
        self.assertEqual(2, stats["retained_segments"])
        self.assertEqual(2, len(walls))

    def test_authorized_frontier_opens_robot_sized_local_aperture(self) -> None:
        """当前 frontier 按机器人包络扩宽，远处未知边界仍保持。"""

        state = SimpleNamespace(
            shape=(12, 4),
            resolution=0.008,
            observed_plane_cells=frozenset(
                row * 4 + column for row in range(12) for column in (0, 1)
            ),
        )
        walls, stats = curobo_nbv_route._unknown_workplane_wall_cuboids(
            state,
            plane_z=0.05,
            safe_z=0.16,
            authorized_frontier_cells=(1 * 4 + 2,),
            start_spheres=np.array([[0.4, 0.4, 0.3, 0.024]]),
        )
        self.assertEqual(5, stats["frontier_exempt"])
        self.assertEqual(7, stats["retained_segments"])
        self.assertEqual(1, len(walls))


if __name__ == "__main__":
    unittest.main()
