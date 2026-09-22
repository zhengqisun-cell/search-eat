"""Tests for robust occupancy, grasp centering, and blocker relocation.

Inputs are synthetic observation-space point clouds. Outputs are assertions on
planning geometry; no MuJoCo body pose or qpos truth is used.
"""

from __future__ import annotations

import dataclasses
import ast
import inspect
import tempfile
import unittest
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np


ROOT_07 = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT_07 / "core"
for path in (ROOT_07, CORE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import blocker_action_policy
import blocker_relocation
import blocker_relocation_execution
import active_view_planning
import clear_action_coordinator
import clutter_perception
import config as cfg
import evaluate_grasp_shapes as eval_shapes
from scenes import generate as scene_generator
import workflow as easy_runner
import push_clearance
import push_execution
import push_path_controller
import push_planning
import push_plan_executor
import observed_path_safety
import point_cloud_overlay
import robot_observation
from clutter_perception import ClutterAABB
from graspnet_session import get_graspnet_session
from observed_occupancy import build_occupancy, corridor_intersects


def box_points(center, half, count=600, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-np.asarray(half), np.asarray(half), size=(count, 3)) + np.asarray(center)


def box_surface_points(center, half, samples=13):
    """Return deterministic samples on all six faces of one cuboid."""

    center = np.asarray(center, dtype=np.float64)
    half = np.asarray(half, dtype=np.float64)
    axes = [
        np.linspace(center[index] - half[index], center[index] + half[index], samples)
        for index in range(3)
    ]
    faces = []
    for fixed_axis in range(3):
        free_axes = [index for index in range(3) if index != fixed_axis]
        first, second = np.meshgrid(
            axes[free_axes[0]],
            axes[free_axes[1]],
            indexing="xy",
        )
        for sign in (-1.0, 1.0):
            points = np.empty((first.size, 3), dtype=np.float64)
            points[:, fixed_axis] = center[fixed_axis] + sign * half[fixed_axis]
            points[:, free_axes[0]] = first.ravel()
            points[:, free_axes[1]] = second.ravel()
            faces.append(points)
    return np.vstack(faces)


def blocker_view(name, points, camera_position):
    """Build matching public/raw view records for geometry-evidence tests."""

    return (
        {
            "name": name,
            "source_view_name": name,
            "clutter_names": ["clutter_00"],
            "camera_position": camera_position,
        },
        {
            "source_view_name": name,
            "clutter": [SimpleNamespace(name="clutter_00", points=points)],
        },
    )


class ObservedOccupancyTests(unittest.TestCase):
    def test_geometry_refinement_can_raise_current_camera_with_shared_ik(self):
        """A raised bearing is dynamic and uses the unchanged IK/repeat gates.

        上移候选由当前相机和观测盒顶生成，仍受相同 IK 与重复位姿门控约束。
        """

        occupancy = SimpleNamespace(
            center=np.array([0.24, -0.1, 0.1]),
            robust_mins=np.array([0.21, -0.13, 0.05]),
            robust_maxs=np.array([0.27, -0.07, 0.15]),
            obb_axes_xy=np.eye(2), obb_half_xy=np.array([0.03, 0.03]),
        )
        scan = {"occupancies": {"observed_box": occupancy}}
        data = SimpleNamespace(qpos=np.zeros(6), cam_xpos=np.array([[0.12, -0.02, 0.18]]))
        mj = SimpleNamespace(mjtObj=SimpleNamespace(mjOBJ_CAMERA=1), mj_name2id=lambda *_: 0)

        def solve(_mj, _model, _data, _id, eye, _look, _seed):
            return np.r_[eye * 10.0, np.zeros(3)], 0.001, 0.01

        with patch.object(active_view_planning, "camera_pose_ik", side_effect=solve) as ik:
            candidates = active_view_planning.blocker_geometry_refinement_candidates(
                mj, None, data, scan, "observed_box"
            )
            raised = next(item for item in candidates if item.name.endswith("raised_current"))
            np.testing.assert_allclose(raised.camera_position, [0.12, -0.02, 0.275])
            self.assertEqual(ik.call_count, 18)
            repeated = active_view_planning.blocker_geometry_refinement_candidates(
                mj, None, data, scan, "observed_box", [raised.qpos]
            )
            self.assertFalse(any(item.name.endswith("raised_current") for item in repeated))
            ik.side_effect = lambda *args: (solve(*args)[0], 0.036, 0.01)
            self.assertEqual(
                active_view_planning.blocker_geometry_refinement_candidates(
                    mj, None, data, scan, "observed_box"
                ), []
            )
        np.testing.assert_allclose(data.cam_xpos, [[0.12, -0.02, 0.18]])

    @classmethod
    def setUpClass(cls):
        """Generate the derived MJCF needed by MuJoCo geometry tests."""

        cls._scene_tempdir = tempfile.TemporaryDirectory()
        cls.partial_occlusion_xml = scene_generator.build_case_xml(
            scene_generator.CASES["partial_occlusion"],
            Path(cls._scene_tempdir.name),
        )

    @classmethod
    def tearDownClass(cls):
        cls._scene_tempdir.cleanup()

    def test_robust_bounds_ignore_single_far_outlier(self):
        points = box_points([0.25, 0.0, 0.075], [0.02, 0.02, 0.025])
        points = np.vstack([points, np.array([[0.60, 0.50, 0.40]])])
        occupancy = build_occupancy("clutter_00", points)
        self.assertGreater(occupancy.raw_maxs[0], 0.50)
        self.assertLess(occupancy.robust_maxs[0], 0.28)
        self.assertLess(occupancy.robust_maxs[1], 0.03)

    def test_segmentation_interior_removes_boundary_and_isolated_ids(self):
        """Only a stable same-ID neighborhood may produce object depth points.

        只有稳定的同 ID 内部邻域才能生成物体深度点；孤立误标和轮廓
        像素必须被移除。
        """

        geom_ids = np.zeros((7, 7), dtype=np.int64)
        geom_ids[2:5, 2:5] = 41
        geom_ids[0, 6] = 41

        interior = clutter_perception.segmentation_interior_mask(
            geom_ids,
            41,
            erosion_pixels=1,
        )

        self.assertEqual(int(interior.sum()), 1)
        self.assertTrue(bool(interior[3, 3]))
        self.assertFalse(bool(interior[0, 6]))

    def test_segmentation_interior_can_be_disabled_for_rollback(self):
        """A zero radius preserves the historical exact-ID mask."""

        geom_ids = np.array([[7, 0], [7, 7]], dtype=np.int64)
        np.testing.assert_array_equal(
            clutter_perception.segmentation_interior_mask(
                geom_ids,
                7,
                erosion_pixels=0,
            ),
            geom_ids == 7,
        )

    def test_target_color_rejects_purple_without_losing_magenta(self):
        """Separate target hue from purple across target brightness levels.

        区分洋红色与紫色，不按场景名称或物体真值来识别目标。
        """

        rgb = np.array([[
            [255, 0, 255], [230, 26, 217], [160, 18, 151],
            [173, 97, 229], [180, 85, 240], [255, 255, 255],
        ]], dtype=np.uint8)
        np.testing.assert_array_equal(
            clutter_perception.magenta_target_mask(rgb),
            [[True, True, True, False, False, False]],
        )

    def test_target_pixels_cannot_also_belong_to_known_environment(self):
        """Segmentation ownership wins over an ambiguous target color.

        已知障碍和平台像素不能进入目标点云；目标隐藏时必须返回空目标。
        使用合成图像和标签，不依赖物体位姿或 GPU 渲染。
        """

        for target_visible in (False, True):
            with self.subTest(target_visible=target_visible):
                rgb = np.full((24, 48, 3), 30, dtype=np.uint8)
                seg = np.full((24, 48, 2), 99, dtype=np.int64)
                rgb[2:22, 24:44] = [255, 0, 255]
                seg[2:22, 24:44, 0] = 77
                rgb[:2, :2] = [255, 0, 255]
                seg[:2, :2, 0] = -1
                rgb[:2, 5:7] = [255, 0, 255]
                if target_visible:
                    rgb[4:14, 4:14] = [230, 26, 217]
                    seg[4:14, 4:14, 0] = 42
                ys, xs = np.mgrid[:24, :48]
                world = np.stack(
                    [0.2 + xs * 0.001, ys * 0.001, np.full(xs.shape, 0.08)],
                    axis=-1,
                )
                with (
                    patch.object(clutter_perception, "render_wrist_rgbd_segmentation",
                                 return_value=(rgb, np.full((24, 48), 0.3), seg)),
                    patch.object(clutter_perception, "camera_points", return_value=world),
                    patch.object(clutter_perception, "_clutter_geom_ids",
                                 return_value={77: "clutter_00"}),
                    patch.object(clutter_perception, "camera_workspace_cells", return_value=set()),
                    patch.object(clutter_perception, "camera_workplane_cells", return_value=set()),
                    patch.object(cfg, "PLATFORM_BOUNDARY_DISCOVERY_ENABLED", False),
                    patch.object(cfg, "RGBD_GEOM_INTERIOR_EROSION_PIXELS", 1),
                ):
                    scan = clutter_perception.perceive_current_view(
                        Mock(), SimpleNamespace(geom=lambda name: SimpleNamespace(id=99)),
                        Mock(), width=48, height=24,
                    )
                self.assertEqual(scan["target_geom_id"], 42 if target_visible else None)
                self.assertEqual(len(scan["target_points"]), 64 if target_visible else 0)
                self.assertFalse(np.any(scan["target_mask"] & (seg[..., 0] != 42)))
                self.assertEqual(scan["clutter"][0].name, "clutter_00")
                self.assertEqual(
                    scan["segmentation_interior_filter"]["target_rejected_environment_pixels"],
                    404,
                )

    def test_dense_new_top_view_does_not_drown_old_side_geometry(self):
        """A repeated top view must not erase older side/support evidence.

        新顶视图即使有大量重复像素，也不得淹没旧侧面与支撑面证据。
        """

        center = np.array([0.205, 0.186, 0.0895], dtype=float)
        half = np.array([0.028, 0.018, 0.0395], dtype=float)
        x = np.linspace(center[0] - half[0], center[0] + half[0], 18)
        y = np.linspace(center[1] - half[1], center[1] + half[1], 12)
        z = np.linspace(center[2] - half[2], center[2] + half[2], 22)
        side_x, side_z = np.meshgrid(x, z, indexing="xy")
        side_y, side_z_y = np.meshgrid(y, z, indexing="xy")
        old_geometry = np.vstack(
            [
                np.column_stack(
                    [side_x.ravel(), np.full(side_x.size, center[1] - half[1]), side_z.ravel()]
                ),
                np.column_stack(
                    [side_x.ravel(), np.full(side_x.size, center[1] + half[1]), side_z.ravel()]
                ),
                np.column_stack(
                    [np.full(side_y.size, center[0] - half[0]), side_y.ravel(), side_z_y.ravel()]
                ),
                np.column_stack(
                    [np.full(side_y.size, center[0] + half[0]), side_y.ravel(), side_z_y.ravel()]
                ),
            ]
        )
        top_x, top_y = np.meshgrid(x, y, indexing="xy")
        top = np.column_stack(
            [
                top_x.ravel(),
                top_y.ravel(),
                np.full(top_x.size, center[2] + half[2]),
            ]
        )
        density_biased = np.vstack([old_geometry, np.repeat(top, 40, axis=0)])

        occupancy = build_occupancy(
            "clutter_00",
            density_biased,
            voxel_size=0.004,
            support_plane_z=center[2] - half[2],
        )

        self.assertLess(np.linalg.norm(occupancy.center - center), 0.005)
        self.assertAlmostEqual(float(np.ptp(occupancy.z_range)), 2.0 * half[2], delta=0.005)
        self.assertTrue(np.allclose(2.0 * occupancy.obb_half_xy, 2.0 * half[:2], atol=0.006))

    def test_converged_surface_obb_does_not_require_fixed_view_angle(self):
        """几何已收敛时，固定视角数和角跨度只能作为诊断。"""

        points = box_surface_points([0.24, 0.0, 0.09], [0.025, 0.020, 0.040])
        occupancy = build_occupancy(
            "clutter_00",
            np.vstack([points, points]),
            source_views=("front_a", "front_b"),
            support_plane_z=0.05,
        )
        view_a, raw_a = blocker_view("front_a", points, [0.10, -0.004, 0.22])
        view_b, raw_b = blocker_view("front_b", points, [0.10, 0.004, 0.22])
        evidence = active_view_planning.blocker_geometry_evidence(
            {
                "occupancies": {"clutter_00": occupancy},
                "views": [view_a, view_b],
                "_raw_view_outputs": [raw_a, raw_b],
            },
            "clutter_00",
        )

        self.assertTrue(evidence["sufficient"])
        self.assertTrue(evidence["obb_converged"])
        self.assertTrue(evidence["obb_surface_fit"])
        self.assertTrue(evidence["obb_expansion_constrained"])
        self.assertLess(evidence["angular_span_deg"], 40.0)
        self.assertIn("insufficient_angular_diversity", evidence["diagnostic_warnings"])

    def test_thin_front_plane_keeps_expansion_direction_unconstrained(self):
        """重复正面薄层不能把未见的物体深度冒充为完整 OBB。"""

        x, z = np.meshgrid(
            np.linspace(0.215, 0.265, 13),
            np.linspace(0.05, 0.13, 13),
            indexing="xy",
        )
        points = np.column_stack([x.ravel(), np.full(x.size, -0.020), z.ravel()])
        occupancy = build_occupancy(
            "clutter_00",
            np.vstack([points, points]),
            source_views=("front_a", "front_b"),
            support_plane_z=0.05,
        )
        view_a, raw_a = blocker_view("front_a", points, [0.10, -0.004, 0.22])
        view_b, raw_b = blocker_view("front_b", points, [0.10, 0.004, 0.22])
        evidence = active_view_planning.blocker_geometry_evidence(
            {
                "occupancies": {"clutter_00": occupancy},
                "views": [view_a, view_b],
                "_raw_view_outputs": [raw_a, raw_b],
            },
            "clutter_00",
        )

        self.assertFalse(evidence["sufficient"])
        self.assertFalse(evidence["obb_expansion_constrained"])
        self.assertIn("obb_unconstrained_expansion", evidence["reason"])

    def test_interior_cloud_fails_obb_surface_residual(self):
        """大量盒内点不能冒充由真实表面支持的 OBB。"""

        points = box_points([0.24, 0.0, 0.09], [0.025, 0.020, 0.040], count=4000)
        occupancy = build_occupancy(
            "clutter_00",
            np.vstack([points, points]),
            source_views=("volume_a", "volume_b"),
            support_plane_z=0.05,
        )
        view_a, raw_a = blocker_view("volume_a", points, [0.10, 0.0, 0.22])
        view_b, raw_b = blocker_view("volume_b", points, [0.10, 0.002, 0.22])
        evidence = active_view_planning.blocker_geometry_evidence(
            {
                "occupancies": {"clutter_00": occupancy},
                "views": [view_a, view_b],
                "_raw_view_outputs": [raw_a, raw_b],
            },
            "clutter_00",
        )

        self.assertFalse(evidence["sufficient"])
        self.assertFalse(evidence["obb_surface_fit"])
        self.assertIn("obb_surface_fit_insufficient", evidence["reason"])

    def test_new_view_that_expands_obb_requires_another_confirmation(self):
        """最新视角显著扩张 OBB 时必须继续补扫确认。"""

        full = box_surface_points([0.24, 0.0, 0.09], [0.025, 0.020, 0.040])
        partial = full[full[:, 0] <= 0.24]
        occupancy = build_occupancy(
            "clutter_00",
            np.vstack([partial, full]),
            source_views=("partial", "full"),
            support_plane_z=0.05,
        )
        view_a, raw_a = blocker_view("partial", partial, [0.10, 0.0, 0.22])
        view_b, raw_b = blocker_view("full", full, [0.10, 0.002, 0.22])
        evidence = active_view_planning.blocker_geometry_evidence(
            {
                "occupancies": {"clutter_00": occupancy},
                "views": [view_a, view_b],
                "_raw_view_outputs": [raw_a, raw_b],
            },
            "clutter_00",
        )

        self.assertFalse(evidence["sufficient"])
        self.assertFalse(evidence["obb_converged"])
        self.assertIn("obb_not_converged", evidence["reason"])

    def test_geometry_sufficiency_only_clears_legacy_uncertainty_flag(self):
        """新门控只解除旧不确定标志，不得修改任何规划几何。"""

        points = box_surface_points([0.24, 0.0, 0.09], [0.025, 0.020, 0.040])
        occupancy = build_occupancy(
            "clutter_00",
            np.vstack([points, points]),
            source_views=("front_a", "front_b"),
            support_plane_z=0.05,
        )
        occupancy = dataclasses.replace(occupancy, uncertain=True)
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=1,
            points=occupancy.raw_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        view_a, raw_a = blocker_view("front_a", points, [0.10, -0.004, 0.22])
        view_b, raw_b = blocker_view("front_b", points, [0.10, 0.004, 0.22])
        prepared, evidence = easy_runner.blocker_with_verified_observed_obb(
            {
                "occupancies": {"clutter_00": occupancy},
                "views": [view_a, view_b],
                "_raw_view_outputs": [raw_a, raw_b],
            },
            blocker,
        )

        self.assertTrue(evidence["sufficient"])
        self.assertTrue(blocker.occupancy.uncertain)
        self.assertFalse(prepared.occupancy.uncertain)
        self.assertEqual("geometry_sufficient_observed_obb", prepared.planning_geometry)
        np.testing.assert_array_equal(
            blocker.occupancy.voxel_points,
            prepared.occupancy.voxel_points,
        )
        np.testing.assert_array_equal(
            blocker.occupancy.obb_half_xy,
            prepared.occupancy.obb_half_xy,
        )

    def test_blocker_geometry_accepts_supported_disconnected_surfaces(self):
        """Occluded strips cannot overrule a converged, fully supported box.

        顶部与底部属于同一盒面，中间未观测；只有三项几何证据齐全时放行。
        """

        x, y = np.meshgrid(np.linspace(0.22, 0.26, 21), np.linspace(-0.025, 0.025, 26))
        top = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 0.14)])
        y, z = np.meshgrid(np.linspace(-0.025, 0.025, 26), np.linspace(0.05, 0.07, 11))
        lower = np.column_stack([np.full(y.size, 0.22), y.ravel(), z.ravel()])
        upper = lower + [0.0, 0.0, 0.07]
        chunks = [np.vstack([top, upper]), lower, top]
        occupancy = build_occupancy(
            "observed_box", np.vstack(chunks), source_views=("upper", "lower", "top"),
            support_plane_z=0.05,
        )
        scan = {
            "occupancies": {"observed_box": occupancy},
            "views": [],
            "_raw_view_outputs": [
                {"source_view_name": name, "clutter": [SimpleNamespace(name="observed_box", points=points)]}
                for name, points in zip(("upper", "lower", "top"), chunks)
            ],
        }
        evidence = active_view_planning.blocker_geometry_evidence(scan, "observed_box")
        self.assertTrue(evidence["geometry_sufficient"])
        self.assertGreaterEqual(evidence["significant_component_count"], 2)
        self.assertFalse(evidence["geometry_anomalous"])
        self.assertTrue(evidence["sufficient"])
        self.assertIn("disconnected_surface_patches", evidence["diagnostic_warnings"])
        for helper, field in (
            ("_cumulative_obb_convergence", "obb_converged"),
            ("_obb_surface_fit", "obb_surface_fit"),
            ("_obb_expansion_support", "obb_expansion_constrained"),
        ):
            original = getattr(active_view_planning, helper)
            details = (
                original(occupancy, active_view_planning._blocker_view_geometry_records(scan, "observed_box"))
                if helper == "_cumulative_obb_convergence" else original(occupancy)
            )
            with self.subTest(missing=field), patch.object(
                active_view_planning, helper, return_value={**details, field: False}
            ):
                rejected = active_view_planning.blocker_geometry_evidence(scan, "observed_box")
                self.assertFalse(rejected["sufficient"])
                self.assertIn("disconnected_observed_geometry", rejected["reason"])

    def test_blocker_geometry_evidence_rejects_disconnected_fused_span(self):
        """多个离散点团不得被包成一个可推动 OBB。"""

        left_points = box_points(
            [0.20, -0.01, 0.09],
            [0.020, 0.015, 0.030],
            seed=10,
        )
        right_points = box_points(
            [0.40, 0.01, 0.09],
            [0.020, 0.015, 0.030],
            seed=11,
        )
        occupancy = build_occupancy(
            "clutter_00",
            np.vstack([left_points, right_points]),
            source_views=("front", "left", "right"),
        )
        raw_views = [
            {
                "source_view_name": name,
                "clutter": [
                    SimpleNamespace(name="clutter_00", points=points)
                ],
            }
            for name, points in (
                ("front", left_points),
                ("left", right_points),
                ("right", left_points),
            )
        ]
        scan = {
            "occupancies": {"clutter_00": occupancy},
            "views": [
                {
                    "name": name,
                    "source_view_name": name,
                    "clutter_names": ["clutter_00"],
                    "camera_position": position,
                }
                for name, position in (
                    ("front", [0.08, 0.0, 0.22]),
                    ("left", [0.30, 0.20, 0.22]),
                    ("right", [0.30, -0.20, 0.22]),
                )
            ],
            "_raw_view_outputs": raw_views,
        }

        evidence = active_view_planning.blocker_geometry_evidence(
            scan,
            "clutter_00",
        )

        self.assertFalse(evidence["sufficient"])
        self.assertTrue(evidence["geometry_anomalous"])
        self.assertIn("disconnected_observed_geometry", evidence["reason"])
        self.assertIn(
            "fused_view_extent_disagreement",
            evidence["diagnostic_warnings"],
        )
        self.assertTrue(evidence["component_check_performed"])
        self.assertGreaterEqual(evidence["significant_component_count"], 2)

    def test_prepush_refinement_request_is_planning_only_and_once_per_epoch(self):
        occupancy = build_occupancy(
            "clutter_00",
            box_points([0.24, 0.0, 0.09], [0.025, 0.020, 0.040]),
        )
        scan = {
            "occupancies": {"clutter_00": occupancy},
            "views": [],
            "_raw_view_outputs": [object()],
            "scene_epoch": 0,
            "grasp_corridor_clear_request": {
                "blocker": "clutter_00",
                "candidate_index": -206,
            },
        }
        failure = {
            "reason": "blocker_geometry_refinement_required",
            "blocker": "clutter_00",
            "pushes": [],
            "relocations": [],
        }
        request = easy_runner.make_blocker_geometry_refinement_request(
            scan,
            failure,
            {},
        )
        self.assertIsNotNone(request)
        self.assertEqual(request["blocker"], "clutter_00")
        self.assertEqual(
            request["grasp_corridor_clear_request"],
            scan["grasp_corridor_clear_request"],
        )
        self.assertIsNone(
            easy_runner.make_blocker_geometry_refinement_request(
                scan,
                {**failure, "pushes": [{"status": "contact_abort"}]},
                {},
            )
        )
        # Episode-level history must not suppress a planning-only refinement in
        # the current cycle. / 回合历史推动不得屏蔽当前纯规划补扫。
        after_prior_push = easy_runner.make_blocker_geometry_refinement_request(
            scan,
            {
                **failure,
                "current_action_executed": False,
                "pushes": [{"status": "ok", "from_prior_cycle": True}],
            },
            {},
        )
        self.assertIsNotNone(after_prior_push)
        self.assertIsNone(
            easy_runner.make_blocker_geometry_refinement_request(
                scan,
                failure,
                {
                    "clutter_00@epoch_0": (
                        cfg.PREPUSH_BLOCKER_REFINEMENT_MAX_ATTEMPTS
                    )
                },
            )
        )
        self.assertIsNone(
            easy_runner.make_blocker_geometry_refinement_request(
                scan,
                failure,
                {"clutter_00": cfg.PREPUSH_BLOCKER_REFINEMENT_MAX_ATTEMPTS},
            )
        )
        next_epoch_request = easy_runner.make_blocker_geometry_refinement_request(
            {**scan, "scene_epoch": 1},
            failure,
            {"clutter_00@epoch_0": cfg.PREPUSH_BLOCKER_REFINEMENT_MAX_ATTEMPTS},
        )
        self.assertIsNotNone(next_epoch_request)
        self.assertEqual(next_epoch_request["attempt_key"], "clutter_00@epoch_1")

    def test_alternate_blocker_reuses_sufficient_geometry(self):
        """第二候选几何充分时直接复用，不得强制执行重复补扫。"""

        occupancy = build_occupancy(
            "clutter_01",
            box_points([0.24, 0.0, 0.09], [0.025, 0.020, 0.040]),
            source_views=("front", "left", "right"),
        )
        views = [
            {
                "name": name,
                "source_view_name": name,
                "clutter_names": ["clutter_01"],
                "camera_position": position,
            }
            for name, position in (
                ("front", [0.10, 0.0, 0.22]),
                ("left", [0.24, 0.15, 0.22]),
                ("right", [0.24, -0.15, 0.22]),
            )
        ]
        scan = {
            "occupancies": {"clutter_01": occupancy},
            "views": views,
            "_raw_view_outputs": [object()],
        }
        first = easy_runner.alternate_blocker_geometry_gate(scan, "clutter_01", 0)
        self.assertTrue(first["allowed"])

        alternate = easy_runner.alternate_blocker_geometry_gate(scan, "clutter_01", 1)
        self.assertTrue(alternate["allowed"])
        self.assertFalse(alternate["request_refinement"])
        self.assertEqual(
            alternate["reason"],
            "alternate_blocker_geometry_sufficient",
        )

        forced_request = easy_runner.make_blocker_geometry_refinement_request(
            scan,
            {
                "reason": "blocker_geometry_refinement_required",
                "blocker": "clutter_01",
                "pushes": [],
                "relocations": [],
                "force_geometry_refinement": True,
                "geometry_refinement_trigger": "alternate_blocker_test",
            },
            {},
        )
        self.assertIsNotNone(forced_request)
        self.assertEqual(forced_request["trigger"], "alternate_blocker_test")
        self.assertTrue(forced_request["force_refinement"])

        incomplete = {
            **scan,
            "views": [],
            "blocker_geometry_refinement": {
                "requested": True,
                "performed": False,
                "blocker": "clutter_01",
            },
        }
        rejected = easy_runner.alternate_blocker_geometry_gate(
            incomplete,
            "clutter_01",
            1,
        )
        self.assertFalse(rejected["allowed"])
        self.assertFalse(rejected["request_refinement"])
        self.assertEqual(
            rejected["reason"],
            "alternate_blocker_geometry_incomplete_after_refinement",
        )

        verified = {
            **scan,
            "blocker_geometry_refinement": {
                "requested": True,
                "performed": True,
                "blocker": "clutter_01",
            },
        }
        accepted = easy_runner.alternate_blocker_geometry_gate(
            verified,
            "clutter_01",
            1,
        )
        self.assertTrue(accepted["allowed"])
        self.assertEqual(
            accepted["reason"],
            "alternate_blocker_geometry_sufficient",
        )

        later_blocker_is_current = {
            **incomplete,
            "blocker_geometry_refinement": {
                "requested": True,
                "performed": True,
                "blocker": "clutter_02",
            },
            "blocker_geometry_refinement_records": {
                "clutter_01": incomplete["blocker_geometry_refinement"],
                "clutter_02": {
                    "requested": True,
                    "performed": True,
                    "blocker": "clutter_02",
                },
            },
        }
        retained_rejection = easy_runner.alternate_blocker_geometry_gate(
            later_blocker_is_current,
            "clutter_01",
            1,
        )
        self.assertFalse(retained_rejection["allowed"])
        self.assertFalse(retained_rejection["request_refinement"])

    def test_geometry_anomaly_refines_primary_then_rejects_if_persistent(self):
        """首选障碍的异常 OBB 也只能补扫，不得直接参与推动。"""

        scan = {
            "occupancies": {"clutter_00": object()},
            "_raw_view_outputs": [object()],
        }
        anomalous = {
            "available": True,
            "sufficient": False,
            "geometry_anomalous": True,
            "reason": "disconnected_observed_geometry",
        }
        with patch.object(
            active_view_planning,
            "blocker_geometry_evidence",
            return_value=anomalous,
        ):
            requested = easy_runner.alternate_blocker_geometry_gate(
                scan,
                "clutter_00",
                0,
            )
            persistent = easy_runner.alternate_blocker_geometry_gate(
                {
                    **scan,
                    "blocker_geometry_refinement": {
                        "requested": True,
                        "performed": True,
                        "blocker": "clutter_00",
                    },
                },
                "clutter_00",
                0,
            )

        self.assertFalse(requested["allowed"])
        self.assertTrue(requested["request_refinement"])
        self.assertEqual(
            requested["refinement_trigger"],
            "cross_view_geometry_anomaly",
        )
        self.assertFalse(persistent["allowed"])
        self.assertFalse(persistent["request_refinement"])
        self.assertEqual(
            persistent["reason"],
            "blocker_geometry_anomaly_persists_after_refinement",
        )

    def test_offline_obb_audit_reports_center_size_and_yaw_errors(self):
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        geom_id = int(model.geom("clutter_00").id)
        truth_center = np.asarray(data.geom_xpos[geom_id], dtype=float)
        truth_half = np.asarray(model.geom_size[geom_id], dtype=float)
        points = box_points(truth_center, truth_half * 0.98, count=2000)
        occupancy = build_occupancy("clutter_00", points)
        blocker = SimpleNamespace(
            name="clutter_00",
            geom_id=geom_id,
            occupancy=occupancy,
        )
        target_geom_id = int(model.geom("target").id)
        target_center = np.asarray(data.geom_xpos[target_geom_id], dtype=float)
        target_half = np.asarray(model.geom_size[target_geom_id], dtype=float)
        target_points = box_points(target_center, target_half * 0.98, count=1000)
        target_mins = target_center - target_half
        target_maxs = target_center + target_half

        audit = easy_runner.offline_observed_obb_audit(
            mujoco,
            model,
            data,
            {
                "clutter": [blocker],
                "target_points": target_points,
                "planning_target_points": target_points,
                "target_completion": {
                    "enabled": True,
                    "estimated_mins": target_mins.tolist(),
                    "estimated_maxs": target_maxs.tolist(),
                },
            },
        )

        record = audit["objects"]["clutter_00"]
        self.assertEqual(audit["truth_usage"], "offline_audit_only")
        self.assertIn("center_error_norm", record)
        self.assertIn("center_error_norm_mm", record)
        self.assertIn("size_error_xyz", record)
        self.assertIn("size_error_xyz_mm", record)
        self.assertIn("observed_yaw_deg", record)
        self.assertIn("truth_yaw_deg", record)
        self.assertIn("yaw_error_deg", record)
        target_record = audit["objects"]["target"]
        self.assertEqual("target", target_record["object_role"])
        self.assertEqual("target_symmetric_completion", target_record["estimate_source"])
        self.assertTrue(target_record["estimate_available"])
        self.assertIn("estimated_center_xyz", target_record)
        self.assertIn("truth_center", target_record)
        self.assertIn("actual_center_xyz", target_record)
        self.assertIn("center_error_xyz_mm", target_record)
        self.assertIn("estimated_size_xyz", target_record)
        self.assertIn("truth_size_xyz", target_record)
        self.assertIn("actual_size_xyz", target_record)
        self.assertIn("size_error_xyz_mm", target_record)
        self.assertLess(target_record["center_error_norm_mm"], 1e-6)
        self.assertLess(target_record["size_error_norm_mm"], 1e-6)

    def test_offline_obb_audit_marks_unobserved_objects_without_fake_estimates(self):
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        audit = easy_runner.offline_observed_obb_audit(
            mujoco,
            model,
            data,
            {
                "clutter": [],
                "target_points": np.empty((0, 3)),
                "planning_target_points": np.empty((0, 3)),
                "target_completion": {"enabled": False},
            },
        )

        self.assertIn("clutter_00", audit["objects"])
        self.assertFalse(audit["objects"]["clutter_00"]["estimate_available"])
        self.assertNotIn("estimated_center_xyz", audit["objects"]["clutter_00"])
        self.assertFalse(audit["objects"]["target"]["estimate_available"])
        self.assertCountEqual(
            ["clutter_00", "target"],
            audit["missing_estimates"],
        )

    def test_offline_platform_boundary_audit_reports_estimate_truth_error(self):
        """Platform truth comparison must remain an explicit offline JSON audit."""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        audit = easy_runner.offline_platform_boundary_audit(
            mujoco,
            model,
            data,
            {
                "platform_boundary_complete": False,
                "platform_boundary_inferred": True,
                "platform_boundary_inference_confidence": 0.85,
                "observed_platform_edge_sides": (
                    "left",
                    "right",
                    "bottom",
                ),
                "inferred_platform_bounds_xy": (
                    (0.14, 0.32),
                    (-0.26, 0.25),
                ),
                "platform_plane_z": 0.050,
            },
        )

        self.assertEqual("offline_audit_only", audit["truth_usage"])
        self.assertTrue(audit["estimate_available"])
        self.assertTrue(audit["boundary_inferred_accepted"])
        self.assertIn("actual_bounds_xy", audit)
        self.assertIn("estimated_bounds_xy", audit)
        self.assertIn("inferred_hypothesis_bounds_xy", audit)
        self.assertIn("center_error_xy_mm", audit)
        self.assertIn("size_error_xy_mm", audit)
        self.assertIn("lower_bound_error_xy_mm", audit)
        self.assertIn("upper_bound_error_xy_mm", audit)
        self.assertIn("bounds_iou_xy", audit)
        self.assertIn("top_z_error_mm", audit)
        self.assertEqual((2, 2), np.asarray(audit["actual_bounds_xy"]).shape)
        self.assertLess(
            audit["actual_bounds_xy"][0][0],
            audit["actual_bounds_xy"][0][1],
        )

    def test_relocation_requires_both_finger_pads_to_hold_blocker(self):
        moving_only = blocker_relocation_execution.blocker_pad_support(
            ["clutter_00:clutter_00<->moving_pad_col:moving_jaw_so101_v1 dist=-0.000001"]
        )
        self.assertFalse(moving_only["bilateral"])

        bilateral = blocker_relocation_execution.blocker_pad_support(
            [
                "clutter_00:clutter_00<->fixed_pad_col:gripper dist=-0.000001",
                "clutter_00:clutter_00<->moving_pad_col:moving_jaw_so101_v1 dist=-0.000001",
            ]
        )
        self.assertTrue(bilateral["bilateral"])
        self.assertEqual(len(bilateral["fixed_pad_contacts"]), 1)
        self.assertEqual(len(bilateral["moving_pad_contacts"]), 1)

    def test_relocation_root_contacts_do_not_count_as_pad_support(self):
        support = blocker_relocation_execution.blocker_pad_support(
            [
                "clutter_00:clutter_00<->fixed_root_col:gripper dist=-0.000001",
                "clutter_00:clutter_00<->moving_root_col:moving_jaw_so101_v1 dist=-0.000001",
            ]
        )
        self.assertFalse(support["bilateral"])

    def test_relocation_approach_tolerates_only_shallow_selected_pad_contact(self):
        """搬移预抓取只容许选中障碍与夹垫的数值级浅接触。"""

        self.assertTrue(
            blocker_relocation_execution.pickup_pad_contact_is_tolerable(
                "clutter_01:clutter_01<->fixed_pad_col:gripper dist=-0.000148"
            )
        )
        self.assertFalse(
            blocker_relocation_execution.pickup_pad_contact_is_tolerable(
                "clutter_01:clutter_01<->fixed_root_col:gripper dist=-0.000148"
            )
        )
        self.assertFalse(
            blocker_relocation_execution.pickup_pad_contact_is_tolerable(
                "clutter_01:clutter_01<->fixed_pad_col:gripper dist=-0.000400"
            )
        )

    def test_relocation_force_control_restores_position_servo(self):
        """障碍力控闭合退出后必须恢复夹爪位置伺服参数。"""

        model = SimpleNamespace(
            actuator=lambda _name: SimpleNamespace(id=0),
            actuator_gainprm=np.array([[12.0, 0.0, 0.0]], dtype=float),
            actuator_biasprm=np.array([[0.0, -12.0, 0.0]], dtype=float),
        )
        with blocker_relocation_execution.force_controlled_gripper(model):
            self.assertEqual(float(model.actuator_gainprm[0, 0]), 0.0)
            self.assertEqual(float(model.actuator_biasprm[0, 1]), 0.0)
        self.assertEqual(float(model.actuator_gainprm[0, 0]), 12.0)
        self.assertEqual(float(model.actuator_biasprm[0, 1]), -12.0)

    def test_relocation_pick_height_is_support_anchored_for_top_only_cloud(self):
        """顶面薄点云不得把搬移抓取点放在障碍顶部。"""

        rng = np.random.default_rng(92)
        points = np.column_stack(
            [
                rng.uniform(0.24, 0.28, 400),
                rng.uniform(-0.04, 0.00, 400),
                rng.uniform(0.142, 0.146, 400),
            ]
        )
        occupancy = build_occupancy("clutter_01", points)
        engage, _ = blocker_relocation_execution._pickup_geometry(
            occupancy,
            np.array([1.0, 0.0, 0.0]),
        )
        expected = cfg.PLAT_TOP + 0.5 * (occupancy.raw_maxs[2] - cfg.PLAT_TOP) + cfg.GRASP_Z_BIAS
        self.assertAlmostEqual(float(engage[2]), float(expected), delta=0.004)
        self.assertLess(float(engage[2]), float(np.median(points[:, 2])) - 0.02)

    def test_relocation_reachability_caches_pickup_chain_per_jaw(self):
        """同一 jaw 测试多个放置点时，只重复计算 transit IK。"""

        blocker = build_occupancy(
            "clutter_00",
            box_points([0.25, 0.0, 0.08], [0.02, 0.02, 0.03]),
        )
        target = build_occupancy(
            "target",
            box_points([0.30, 0.0, 0.065], [0.012, 0.012, 0.0125], seed=2),
        )
        model = SimpleNamespace(
            site=lambda _name: SimpleNamespace(id=0),
            body=lambda _name: SimpleNamespace(id=0),
        )
        data = SimpleNamespace(qpos=np.zeros(6, dtype=float))

        def fake_ik(*args, **kwargs):
            del kwargs
            seed = np.asarray(args[8], dtype=float)
            return seed.copy(), 0.001, 0.01

        with (
            patch.object(blocker_relocation_execution, "corridor_intersects", return_value=False),
            patch.object(
                blocker_relocation_execution.eval_shapes,
                "ik_site_multiseed",
                side_effect=fake_ik,
            ) as ik_mock,
            patch.object(
                blocker_relocation_execution.observed_path_safety,
                "check_observed_qpose_chain",
                return_value=observed_path_safety.ObservedPathCheck(safe=True),
            ),
        ):
            checker = blocker_relocation_execution.make_reachability_checker(
                object(), model, data, blocker, target, []
            )
            jaw = np.array([1.0, 0.0, 0.0])
            first_ok, first = checker(
                blocker.center,
                blocker.center + np.array([0.04, 0.08, 0.0]),
                jaw,
                0.19,
            )
            second_ok, second = checker(
                blocker.center,
                blocker.center + np.array([0.06, -0.08, 0.0]),
                jaw,
                0.19,
            )

        self.assertTrue(first_ok)
        self.assertTrue(second_ok)
        self.assertFalse(first["pickup_cache_hit"])
        self.assertTrue(second["pickup_cache_hit"])
        # First point: pregrasp/pickup/lift/transit. Second point: transit only.
        self.assertEqual(ik_mock.call_count, 5)

    def test_voxel_corridor_distinguishes_near_and_far_objects(self):
        near = build_occupancy("near", box_points([0.25, 0.01, 0.08], [0.01, 0.01, 0.02]))
        far = build_occupancy("far", box_points([0.25, 0.10, 0.08], [0.01, 0.01, 0.02]))
        start = np.array([0.20, 0.0])
        end = np.array([0.30, 0.0])
        self.assertTrue(corridor_intersects(near, start, end, 0.015, 0.04, 0.14))
        self.assertFalse(corridor_intersects(far, start, end, 0.015, 0.04, 0.14))

    def test_push_height_uses_support_and_observed_top_not_thin_robust_z(self):
        rng = np.random.default_rng(7)
        points = np.column_stack(
            [
                rng.uniform(0.24, 0.28, 300),
                rng.uniform(-0.02, 0.02, 300),
                rng.uniform(0.1055, 0.1060, 300),
            ]
        )
        occupancy = build_occupancy("clutter_00", points)
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
            raw_mins=np.array([0.24, -0.02, cfg.PLAT_TOP]),
            raw_maxs=np.array([0.28, 0.02, 0.123]),
        )
        self.assertAlmostEqual(blocker.half[2], 0.004)
        contact_z, estimated_height = push_clearance.blocker_push_contact_height(blocker)
        self.assertAlmostEqual(estimated_height, 0.123 - cfg.PLAT_TOP, delta=1e-6)
        self.assertAlmostEqual(
            contact_z,
            cfg.PLAT_TOP + cfg.CLUTTER_PUSH_CONTACT_HEIGHT_FRACTION * estimated_height,
            delta=1e-6,
        )

    def test_fixed_root_contact_height_adapts_only_for_tall_blockers(self):
        """高障碍提高根部接触点，矮障碍仍保留平台净空下限。"""

        tall_height = 0.111
        tall = push_planning.fixed_root_contact_height(
            cfg.PLAT_TOP + 0.050,
            tall_height,
            cfg.OCCUPANCY_VOXEL_SIZE,
        )
        short_height = 0.078
        short = push_planning.fixed_root_contact_height(
            cfg.PLAT_TOP + 0.039,
            short_height,
            cfg.OCCUPANCY_VOXEL_SIZE,
        )

        self.assertAlmostEqual(
            tall,
            cfg.PLAT_TOP
            + min(
                cfg.CLUTTER_PUSH_ROOT_CONTACT_HEIGHT_FRACTION * tall_height,
                cfg.CLUTTER_PUSH_ROOT_CONTACT_HEIGHT_MAX,
                tall_height - cfg.OCCUPANCY_VOXEL_SIZE,
            ),
            delta=1e-9,
        )
        self.assertAlmostEqual(
            short,
            cfg.PLAT_TOP + cfg.CLUTTER_PUSH_ROOT_MIN_HEIGHT_ABOVE_SUPPORT,
            delta=1e-9,
        )
        self.assertLessEqual(
            tall,
            cfg.PLAT_TOP + tall_height - cfg.OCCUPANCY_VOXEL_SIZE,
        )

    def test_adaptive_fixed_pad_height_uses_directional_support_width(self):
        """窄支撑方向必须比宽支撑方向选择更低的爪尖接触点。"""

        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=np.empty((0, 3)),
            mins=np.array([0.172, 0.172, cfg.PLAT_TOP]),
            maxs=np.array([0.228, 0.208, cfg.PLAT_TOP + 0.040]),
        )
        fallback = cfg.PLAT_TOP + 0.5 * 0.040
        x_height = push_planning.adaptive_fixed_pad_contact_height(
            blocker,
            np.array([1.0, 0.0]),
            0.040,
            fallback,
        )
        y_height = push_planning.adaptive_fixed_pad_contact_height(
            blocker,
            np.array([0.0, 1.0]),
            0.040,
            fallback,
        )

        self.assertGreater(x_height, y_height)
        self.assertLess(x_height, fallback)
        self.assertAlmostEqual(
            x_height - cfg.PLAT_TOP,
            0.45 * 0.040,
            delta=1e-6,
        )
        self.assertAlmostEqual(
            y_height - cfg.PLAT_TOP,
            0.85 * 0.018,
            delta=1e-6,
        )

    def test_adaptive_fixed_pad_height_keeps_root_above_tall_blocker(self):
        """高障碍的低位接触仍必须为夹爪根部保留顶面净空。"""

        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=np.empty((0, 3)),
            mins=np.array([0.172, 0.172, cfg.PLAT_TOP]),
            maxs=np.array([0.228, 0.208, cfg.PLAT_TOP + 0.078]),
        )
        height = push_planning.adaptive_fixed_pad_contact_height(
            blocker,
            np.array([-0.393, -0.919]),
            0.078,
            cfg.PLAT_TOP + 0.039,
        )
        expected_offset = (
            0.078
            - cfg.CLUTTER_PUSH_PAD_TO_ROOT_VERTICAL_SEPARATION
            + cfg.CLUTTER_PUSH_PAD_ROOT_TOP_CLEARANCE
        )
        self.assertAlmostEqual(height - cfg.PLAT_TOP, expected_offset, delta=1e-6)
        self.assertLess(height, cfg.PLAT_TOP + 0.039)

    def test_adaptive_fixed_pad_height_switch_restores_fallback(self):
        """关闭自适应低位推动时必须精确恢复旧接触高度。"""

        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=np.empty((0, 3)),
            mins=np.array([0.18, -0.02, cfg.PLAT_TOP]),
            maxs=np.array([0.22, 0.02, cfg.PLAT_TOP + 0.078]),
        )
        fallback = cfg.PLAT_TOP + 0.039
        with patch.object(cfg, "CLUTTER_PUSH_ADAPTIVE_LOW_PAD_HEIGHT", False):
            self.assertEqual(
                push_planning.adaptive_fixed_pad_contact_height(
                    blocker,
                    np.array([0.0, 1.0]),
                    0.078,
                    fallback,
                ),
                fallback,
            )

    def test_adaptive_fixed_pad_feasibility_fallback_is_enabled(self):
        """低位候选不可行时必须允许恢复受控推力的旧高度。"""

        self.assertTrue(cfg.CLUTTER_PUSH_ADAPTIVE_LOW_PAD_FEASIBILITY_FALLBACK)
        source = inspect.getsource(push_planning.plan_local_clear_push)
        self.assertIn("adaptive_low_height_fallback", source)
        self.assertIn("_fixed_pad_contact_height_override=float(pz)", source)

    def test_alternate_contact_fallback_is_bidirectional_and_one_shot(self):
        """单障碍可在爪根和爪尖间双向回退，但成组或已重试时禁用。"""

        self.assertTrue(cfg.CLUTTER_PUSH_PAD_TO_ROOT_FALLBACK)
        self.assertEqual(
            push_planning.alternate_contact_fallback_mode(
                "fixed_root", 1, None
            ),
            "fixed_pad",
        )
        self.assertEqual(
            push_planning.alternate_contact_fallback_mode(
                "fixed_pad", 1, None
            ),
            "fixed_root",
        )
        self.assertIsNone(
            push_planning.alternate_contact_fallback_mode(
                "fixed_pad", 2, None
            )
        )
        self.assertIsNone(
            push_planning.alternate_contact_fallback_mode(
                "fixed_pad", 1, "fixed_root"
            )
        )

    def test_joint_contact_selector_plans_all_modes_and_prefers_clearance(self):
        """单障碍三种推面都必须完整规划，并优先选择实测净空更大的方案。"""

        calls = []

        def plan_for(mode, diagnostics):
            calls.append(mode)
            diagnostics.update(
                {
                    "contact_mode": mode,
                    "observed_posture_clearance": (
                        0.006
                        if mode == "fixed_pad"
                        else 0.004
                        if mode == "fixed_finger"
                        else 0.002
                    ),
                    "tested_ik_configurations": 4,
                }
            )
            return push_planning.PushPlan(
                blocker="clutter_00",
                contact=np.array([0.2, 0.0]),
                end=np.array([0.24, 0.0]),
                direction=np.array([1.0, 0.0]),
                edge="local_0",
                height=cfg.PLAT_TOP + 0.04,
                theta=0.0,
                pre=np.array([0.15, 0.0]),
                above_pre=np.array([0.15, 0.0, 0.12]),
                affected_region=(np.zeros(3), np.ones(3)),
                blocked_edges={},
                shove_distance=0.04,
                waypoint_errors=(0.001, 0.001, 0.001, 0.001),
                joint_waypoints=(np.zeros(6), np.full(6, 0.01)),
                contact_mode=mode,
            )

        diagnostics = {}
        selected = push_planning.select_joint_push_contact_plan(
            plan_for,
            "fixed_root",
            1,
            0.08,
            np.zeros(6),
            diagnostics,
        )

        self.assertEqual(calls, ["fixed_root", "fixed_finger", "fixed_pad"])
        self.assertEqual(selected.contact_mode, "fixed_pad")
        self.assertEqual(
            diagnostics["joint_contact_selection"]["selected_mode"],
            "fixed_pad",
        )

    def test_joint_contact_selector_uses_stability_after_clearance_tie(self):
        """净空相同时应选择接触更低且更居中的稳定方案。"""

        def plan_for(mode, diagnostics):
            diagnostics["observed_posture_clearance"] = 0.004
            return push_planning.PushPlan(
                blocker="clutter_00",
                contact=np.array([0.2, 0.0]),
                end=np.array([0.24, 0.0]),
                direction=np.array([1.0, 0.0]),
                edge="local_0",
                height=cfg.PLAT_TOP + (0.035 if mode == "fixed_pad" else 0.060),
                theta=0.0,
                pre=np.array([0.15, 0.0]),
                above_pre=np.array([0.15, 0.0, 0.12]),
                affected_region=(np.zeros(3), np.ones(3)),
                blocked_edges={},
                shove_distance=0.04,
                waypoint_errors=(0.001, 0.001, 0.001, 0.001),
                joint_waypoints=(np.zeros(6),),
                contact_mode=mode,
                lateral_offset=0.0 if mode == "fixed_pad" else 0.003,
            )

        selected = push_planning.select_joint_push_contact_plan(
            plan_for,
            "fixed_root",
            1,
            0.08,
            np.zeros(6),
            {},
        )

        self.assertEqual(selected.contact_mode, "fixed_pad")

    def test_joint_contact_selector_prefers_safe_root_over_root_first_pad(self):
        """Pad 方案中爪根先接触时，应优先完整可行的爪根方案。"""

        def plan_for(mode, diagnostics):
            if mode == "fixed_finger":
                diagnostics["reason"] = "finger_not_part_of_this_fixture"
                return None
            diagnostics.update(
                {
                    "observed_posture_clearance": (
                        0.008 if mode == "fixed_pad" else 0.002
                    ),
                    "auxiliary_root_precontact_risk": mode == "fixed_pad",
                    "root_first_contact_fraction": (
                        0.50 if mode == "fixed_pad" else None
                    ),
                    "pad_first_contact_fraction": (
                        0.875 if mode == "fixed_pad" else None
                    ),
                    "root_contact_lead_fraction": (
                        0.375 if mode == "fixed_pad" else None
                    ),
                }
            )
            return push_planning.PushPlan(
                blocker="clutter_00",
                contact=np.array([0.2, 0.0]),
                end=np.array([0.24, 0.0]),
                direction=np.array([1.0, 0.0]),
                edge="local_0",
                height=cfg.PLAT_TOP + 0.04,
                theta=0.0,
                pre=np.array([0.15, 0.0]),
                above_pre=np.array([0.15, 0.0, 0.12]),
                affected_region=(np.zeros(3), np.ones(3)),
                blocked_edges={},
                shove_distance=0.04,
                waypoint_errors=(0.001, 0.001, 0.001, 0.001),
                joint_waypoints=(np.zeros(6), np.full(6, 0.01)),
                contact_mode=mode,
            )

        diagnostics = {}
        selected = push_planning.select_joint_push_contact_plan(
            plan_for,
            "fixed_pad",
            1,
            0.08,
            np.zeros(6),
            diagnostics,
        )

        self.assertEqual(selected.contact_mode, "fixed_root")
        attempts = diagnostics["joint_contact_selection"]["attempts"]
        pad_attempt = next(
            attempt
            for attempt in attempts
            if attempt["contact_mode"] == "fixed_pad"
        )
        self.assertTrue(pad_attempt["auxiliary_root_precontact_risk"])
        self.assertEqual(pad_attempt["root_first_contact_fraction"], 0.50)
        self.assertEqual(pad_attempt["pad_first_contact_fraction"], 0.875)

    def test_joint_contact_selector_keeps_pad_when_root_is_unavailable(self):
        """爪根方案不可用时，风险 pad 方案仍交给既有执行守卫处理。"""

        def plan_for(mode, diagnostics):
            if mode in {"fixed_root", "fixed_finger"}:
                diagnostics["reason"] = "ik_unreachable"
                return None
            diagnostics.update(
                {
                    "observed_posture_clearance": 0.004,
                    "auxiliary_root_precontact_risk": True,
                }
            )
            return push_planning.PushPlan(
                blocker="clutter_00",
                contact=np.array([0.2, 0.0]),
                end=np.array([0.24, 0.0]),
                direction=np.array([1.0, 0.0]),
                edge="local_0",
                height=cfg.PLAT_TOP + 0.04,
                theta=0.0,
                pre=np.array([0.15, 0.0]),
                above_pre=np.array([0.15, 0.0, 0.12]),
                affected_region=(np.zeros(3), np.ones(3)),
                blocked_edges={},
                shove_distance=0.04,
                waypoint_errors=(0.001, 0.001, 0.001, 0.001),
                joint_waypoints=(np.zeros(6), np.full(6, 0.01)),
                contact_mode=mode,
            )

        selected = push_planning.select_joint_push_contact_plan(
            plan_for,
            "fixed_root",
            1,
            0.08,
            np.zeros(6),
            {},
        )

        self.assertEqual(selected.contact_mode, "fixed_pad")

    def test_joint_contact_modes_do_not_expand_group_contact_policy(self):
        """相邻障碍组不得因联合选择而新增爪尖推动。"""

        self.assertEqual(
            push_planning.joint_push_contact_modes("fixed_root", 2),
            ("fixed_root",),
        )

    def test_joint_contact_selector_keeps_each_failure_auditable(self):
        """三种接触都不可行时必须分别保留终止原因。"""

        def reject(mode, diagnostics):
            diagnostics.update(
                {
                    "reason": f"{mode}_unavailable",
                    "tested_ik_configurations": 3,
                    "blocked_edges": {"local_0": "ik_unreachable"},
                    "rejection_counts": {
                        "local_0": {"ik_unreachable": 3},
                    },
                }
            )
            return None

        diagnostics = {}
        selected = push_planning.select_joint_push_contact_plan(
            reject,
            "fixed_root",
            1,
            0.08,
            np.zeros(6),
            diagnostics,
        )

        self.assertIsNone(selected)
        attempts = diagnostics["joint_contact_selection"]["attempts"]
        self.assertEqual(
            [attempt["reason"] for attempt in attempts],
            [
                "fixed_root_unavailable",
                "fixed_finger_unavailable",
                "fixed_pad_unavailable",
            ],
        )
        self.assertTrue(all(attempt["failure_summary"] for attempt in attempts))

    def test_joint_contact_selector_can_choose_physical_finger(self):
        """爪根和爪尖不可行时，完整可行的实体爪指方案必须可被选中。"""

        def plan_for(mode, diagnostics):
            if mode != "fixed_finger":
                diagnostics["reason"] = f"{mode}_unavailable"
                return None
            diagnostics["observed_posture_clearance"] = 0.003
            return push_planning.PushPlan(
                blocker="clutter_00",
                contact=np.array([0.2, 0.0]),
                end=np.array([0.24, 0.0]),
                direction=np.array([1.0, 0.0]),
                edge="local_0",
                height=cfg.PLAT_TOP + 0.04,
                theta=0.0,
                pre=np.array([0.15, 0.0]),
                above_pre=np.array([0.15, 0.0, 0.12]),
                affected_region=(np.zeros(3), np.ones(3)),
                blocked_edges={},
                shove_distance=0.04,
                waypoint_errors=(0.001, 0.001, 0.001, 0.001),
                joint_waypoints=(np.zeros(6), np.full(6, 0.01)),
                contact_mode=mode,
            )

        diagnostics = {}
        selected = push_planning.select_joint_push_contact_plan(
            plan_for,
            "fixed_root",
            1,
            0.068,
            np.zeros(6),
            diagnostics,
        )

        self.assertIsNotNone(selected)
        self.assertEqual(selected.contact_mode, "fixed_finger")
        self.assertEqual(
            diagnostics["joint_contact_selection"]["selected_mode"],
            "fixed_finger",
        )

    def test_local_clear_uses_joint_complete_plan_selector(self):
        """局部清障必须通过统一入口重建每种模式的全部安全检查。"""

        source = inspect.getsource(push_planning.plan_local_clear_push)
        self.assertIn("select_joint_push_contact_plan(", source)
        self.assertIn("_contact_mode_override=mode", source)
        self.assertNotIn("retry_with_alternate_contact", source)

    def test_local_clear_candidate_budget_is_fair_per_direction(self):
        """困难首方向不得耗尽其它方向和接触模式的 IK 机会。"""

        source = inspect.getsource(push_planning.plan_local_clear_push)
        self.assertIn("CLUTTER_PUSH_MAX_IK_PER_DIRECTION", source)
        self.assertIn("direction_ik_counts[direction_index]", source)
        self.assertIn('"ik_budget_policy": "per_direction_fair_cap"', source)
        self.assertGreaterEqual(cfg.CLUTTER_PUSH_MAX_IK_PER_DIRECTION, 1)

    def test_risky_clear_fallback_is_opt_in_and_second_tier(self):
        """风险清障必须默认关闭，且只能排在普通规划耗尽之后。"""

        self.assertFalse(cfg.ALLOW_RISKY_CLEAR_FALLBACK)
        source = inspect.getsource(easy_runner.execute_local_clear)
        safe_plan = source.index("plan = push_clearance.plan_local_clear_push(")
        risk_gate = source.index('getattr(args, "allow_risky_clear_fallback"')
        risk_plan = source.index("risk_mode=True")
        self.assertLess(safe_plan, risk_gate)
        self.assertLess(risk_gate, risk_plan)
        self.assertIn("selected is None", source[safe_plan:risk_plan])

    def test_risky_clear_accepts_target_change_only_after_passed_audit(self):
        """风险清障只有后验两项条件通过时才能接受新目标几何。"""

        coordinator_module = easy_runner.clear_action_coordinator
        controller = easy_runner.task_supervisor.TemporalTaskSupervisor()
        coordinator = controller.clear
        authorization = easy_runner.authorize_clear_execution(
            controller,
            intent=coordinator_module.ClearIntent.TARGET_WORKSPACE,
            blocker_names=["clutter_00"],
            cycle=1,
        )
        self.assertTrue(authorization.allowed)
        transition = easy_runner.record_clear_action_transition(
            controller,
            intent=coordinator_module.ClearIntent.TARGET_WORKSPACE,
            pre_scan={"clutter": []},
            acted=True,
            clear_info={
                "kind": "push",
                "blocker": "clutter_00",
                "pushes": [
                    {
                        "risk_mode": True,
                        "actual_push_distance": 0.0,
                        "lateral_drift": 0.0,
                        "vertical_drift": 0.0,
                        "risky_clear_postcondition": {"passed": True},
                    }
                ],
            },
            target_before={"valid": True, "count": 100},
            target_revisit_views=[],
        )
        self.assertEqual(
            transition.kind,
            coordinator_module.DirectiveKind.VERIFY,
        )
        self.assertIsNotNone(coordinator.pending)
        self.assertTrue(coordinator.pending.get("risk_mode"))
        self.assertTrue(
            coordinator.pending.get("risky_clear_postcondition_passed")
        )

        base_verification = {
            "verify_target_change": True,
            "target_before": {"valid": True, "count": 100},
            "target_before_full": {"valid": True, "count": 100},
            "target_revisit_views": [],
            "risk_mode": True,
        }

        def pending(postcondition_passed):
            return coordinator_module.PendingClearAction(
                action_id=1,
                intent=coordinator_module.ClearIntent.TARGET_WORKSPACE,
                kind="push",
                blocker="clutter_00",
                placement_center=None,
                scene_epoch=1,
                scene_changed=True,
                action_budget_cost=1,
                completed_blockers=("clutter_00",),
                required_observed_blockers=(),
                verification={
                    **base_verification,
                    "risky_clear_postcondition_passed": postcondition_passed,
                },
            )

        scan = {
            "clutter": [],
            "target_points": box_points(
                [0.25, 0.0, 0.075],
                [0.01, 0.01, 0.01],
                count=20,
            ),
        }
        args = SimpleNamespace()
        rejected_change = {
            "valid": True,
            "accepted": False,
            "acceptance_reason": "target_change_rejected",
        }
        with patch.object(
            easy_runner,
            "observed_target_change",
            return_value=dict(rejected_change),
        ):
            accepted = easy_runner.evaluate_clear_verification(
                pending(True), scan, args
            )
            rejected = easy_runner.evaluate_clear_verification(
                pending(False), scan, args
            )

        self.assertTrue(accepted["accepted"])
        self.assertEqual(
            accepted["reason"], "risky_clear_target_change_accepted"
        )
        self.assertTrue(
            accepted["target_change"]["accepted_under_risk_mode"]
        )
        self.assertFalse(rejected["accepted"])
        self.assertEqual(
            rejected["reason"], "local_clear_changed_target_observed"
        )

    def test_clear_result_requires_prior_temporal_authorization(self):
        """未授权时不得提交执行结果或修改清障协调器状态。"""

        controller = easy_runner.task_supervisor.TemporalTaskSupervisor()
        coordinator = controller.clear

        with self.assertRaises(easy_runner.TemporalTransitionRejected):
            easy_runner.record_clear_action_transition(
                controller,
                intent=easy_runner.clear_action_coordinator.ClearIntent.TARGET_SEARCH,
                pre_scan={"clutter": []},
                acted=True,
                clear_info={
                    "kind": "push",
                    "blocker": "clutter_00",
                    "pushes": [{"actual_push_distance": 0.010}],
                },
                target_before={"valid": False, "count": 0},
                target_revisit_views=[],
            )

        self.assertEqual(0, coordinator.scene_epoch)
        self.assertEqual(0, coordinator.action_budget_used)
        self.assertIsNone(coordinator.pending)
        self.assertEqual(
            easy_runner.task_supervisor.TaskState.OBSERVE_WORKSPACE,
            controller.state,
        )

    def test_every_workflow_clear_executor_has_preceding_authorization(self):
        """三个清障分支必须分别在物理执行前获得一次监督器授权。"""

        source = inspect.getsource(easy_runner.run)
        authorization_marker = "authorize_clear_execution("
        execution_marker = "acted, clear_info = execute_size_aware_clear("
        authorization_offsets = []
        execution_offsets = []
        cursor = 0
        while (offset := source.find(authorization_marker, cursor)) >= 0:
            authorization_offsets.append(offset)
            cursor = offset + len(authorization_marker)
        cursor = 0
        while (offset := source.find(execution_marker, cursor)) >= 0:
            execution_offsets.append(offset)
            cursor = offset + len(execution_marker)

        self.assertEqual(3, len(authorization_offsets))
        self.assertEqual(3, len(execution_offsets))
        previous_execution = -1
        for authorization, execution in zip(
            authorization_offsets,
            execution_offsets,
            strict=True,
        ):
            self.assertLess(previous_execution, authorization)
            self.assertLess(authorization, execution)
            previous_execution = execution

    def test_search_clear_authorization_commits_search_before_execution(self):
        """隐藏目标清障必须显式经过 SEARCH_TARGET 状态。"""

        controller = easy_runner.task_supervisor.TemporalTaskSupervisor()
        result = easy_runner.authorize_clear_execution(
            controller,
            intent=easy_runner.clear_action_coordinator.ClearIntent.TARGET_SEARCH,
            blocker_names=["clutter_00"],
            cycle=1,
        )
        snapshot = controller.snapshot()

        self.assertTrue(result.allowed)
        self.assertEqual(
            ["search_target", "select_clear", "execute_clear"],
            [item["action"] for item in snapshot["trace"]],
        )
        self.assertEqual(
            easy_runner.task_supervisor.TaskState.EXECUTE_CLEAR,
            controller.state,
        )

    def test_push_failure_summary_uses_primary_nested_evidence(self):
        """替代接触不得把主规划器的逐方向失败细节藏在嵌套字典中。"""

        diagnostics = {
            "reason": "no_safe_push_candidate",
            "primary_contact_mode": "fixed_pad",
            "fallback_contact_mode": "fixed_root",
            "fallback_reason": "root_contact_surface_too_short",
            "fallback_outcome": "unavailable",
            "primary_rejection_details": {
                "reason": "no_safe_push_candidate",
                "tested_ik_configurations": 720,
                "blocked_edges": {
                    "local_0": "ik_unreachable",
                    "local_1": "ik_unreachable",
                },
                "rejection_counts": {
                    "local_0": {
                        "ik_unreachable": 324,
                        "constrained_goal_invalid:platform_geometry:moving_pad_col": 27,
                        "constrained_goal_invalid:push_geometry:gripper:clutter_00": 9,
                    },
                    "local_1": {"ik_unreachable": 360},
                },
                "best_ik_by_edge": {
                    "local_0": {
                        "max_error": 0.0085,
                        "waypoint_errors": [0.0008, 0.0332, 0.0085, 0.0055],
                        "high_approach_mode": "constrained_region",
                        "constrained_goal_guard_reason": (
                            "platform_geometry:moving_pad_col"
                        ),
                    },
                    "local_1": {
                        "max_error": 0.0136,
                        "waypoint_errors": [0.0008, 0.0049, 0.0056, 0.0136],
                        "high_approach_mode": "position_only",
                    },
                },
            },
        }

        summary = push_planning.summarize_push_planning_failure(diagnostics)

        self.assertEqual(summary["tested_ik_configurations"], 720)
        self.assertEqual(summary["contact_mode"], "fixed_pad")
        self.assertEqual(summary["fallback_reason"], "root_contact_surface_too_short")
        first, second = summary["edges"]
        self.assertEqual(first["tested_configurations"], 360)
        self.assertEqual(first["ik_rejected"], 324)
        self.assertEqual(first["post_ik_rejected"], 36)
        self.assertTrue(first["best_ik_position_gate_passed"])
        self.assertEqual(first["worst_raw_waypoint"], "pre_or_stage")
        self.assertEqual(second["terminal_reason"], "all_candidates_failed_ik_accuracy")
        self.assertFalse(second["best_ik_position_gate_passed"])
        self.assertEqual(second["worst_raw_waypoint"], "push_1")

    def test_push_failure_summary_does_not_count_budget_skips_as_ik(self):
        """公平预算跳过的组合不能计入已执行 IK 数量。"""

        summary = push_planning.summarize_push_planning_failure(
            {
                "reason": "no_safe_push_candidate",
                "tested_ik_configurations": 24,
                "ik_attempts_by_direction": {"local_0": 24},
                "blocked_edges": {
                    "local_0": "direction_candidate_budget_exhausted"
                },
                "rejection_counts": {
                    "local_0": {
                        "ik_unreachable": 20,
                        "push_geometry:clutter": 4,
                        "direction_candidate_budget_exhausted": 216,
                    }
                },
            }
        )

        edge = summary["edges"][0]
        self.assertEqual(edge["tested_configurations"], 24)
        self.assertEqual(edge["ik_rejected"], 20)
        self.assertEqual(edge["post_ik_rejected"], 4)
        self.assertNotIn(
            "direction_candidate_budget_exhausted",
            edge["post_ik_rejection_counts"],
        )

    def test_push_failure_summary_recognizes_ik_mode_suffixes(self):
        """IK pose-mode suffixes cannot be reported as a geometry rejection.

        带姿态模式后缀的 IK 失败仍是 IK 失败，不能冒充已通过 IK。
        """

        summary = push_planning.summarize_push_planning_failure({
            "rejection_counts": {"reveal_0": {
                "ik_unreachable:position_only": 12,
                "ik_unreachable:push_aligned": 12,
            }},
            "ik_attempts_by_direction": {"reveal_0": 24},
        })
        edge = summary["edges"][0]
        self.assertEqual(edge["ik_rejected"], 24)
        self.assertEqual(edge["post_ik_rejected"], 0)
        self.assertEqual(edge["terminal_reason"], "all_candidates_failed_ik_accuracy")

    def test_target_reveal_uses_joint_complete_plan_selector(self):
        """隐藏目标揭露推动也必须统一比较两种完整接触计划。"""

        source = inspect.getsource(push_planning.plan_target_reveal_push)
        self.assertIn('_contact_mode_override: str | None = None', source)
        self.assertIn('_contact_mode_override=mode', source)
        self.assertIn('select_joint_push_contact_plan(', source)
        self.assertNotIn('retry_with_alternate_contact', source)
        self.assertIn('"no_safe_reveal_push_candidate"', source)
        self.assertIn("CLUTTER_PUSH_MAX_IK_PER_DIRECTION", source)
        self.assertIn("direction_ik_counts[direction_index]", source)
        self.assertIn("risk_mode: bool = False", source)
        self.assertIn("approach_start_q=seed_q", source)
        self.assertIn("np.asarray(seed_q, dtype=float)", source)

    def test_straight_push_only_is_enabled(self):
        """默认只沿观测 OBB 侧面法向推动，不生成斜推。"""

        self.assertTrue(cfg.CLUTTER_STRAIGHT_PUSH_ONLY)

    def test_adjacent_large_group_contacts_the_taller_blocker(self):
        """相邻大型障碍必须由较高者直接接触，并朝较低者传力。"""

        def observed_blocker(name, center, half, seed):
            occupancy = build_occupancy(name, box_points(center, half, seed=seed))
            return ClutterAABB(
                name=name,
                geom_id=seed,
                points=occupancy.voxel_points,
                mins=occupancy.robust_mins,
                maxs=occupancy.robust_maxs,
                occupancy=occupancy,
                raw_mins=occupancy.raw_mins,
                raw_maxs=occupancy.raw_maxs,
            )

        higher = observed_blocker(
            "clutter_00",
            [0.263, 0.035, cfg.PLAT_TOP + 0.052],
            [0.022, 0.028, 0.052],
            71,
        )
        lower = observed_blocker(
            "clutter_01",
            [0.263, -0.035, cfg.PLAT_TOP + 0.048],
            [0.021, 0.026, 0.048],
            72,
        )
        group = push_clearance.select_adjacent_large_push_group(
            [lower],
            [lower, higher],
        )
        self.assertIsNotNone(group)
        self.assertEqual(group.contact.name, "clutter_00")
        self.assertEqual(group.passive.name, "clutter_01")
        self.assertLess(group.transfer_direction[1], -0.95)
        self.assertTrue(
            push_clearance._group_direction_is_transmissive(
                np.array([0.0, -1.0]), group.contact, list(group.members)
            )
        )
        self.assertFalse(
            push_clearance._group_direction_is_transmissive(
                np.array([0.0, 1.0]), group.contact, list(group.members)
            )
        )

    def test_adjacent_group_rejects_distant_or_small_partner(self):
        def observed_blocker(name, center, half, seed):
            occupancy = build_occupancy(name, box_points(center, half, seed=seed))
            return ClutterAABB(
                name=name,
                geom_id=seed,
                points=occupancy.voxel_points,
                mins=occupancy.robust_mins,
                maxs=occupancy.robust_maxs,
                occupancy=occupancy,
            )

        large = observed_blocker(
            "clutter_00", [0.25, 0.04, cfg.PLAT_TOP + 0.05], [0.025, 0.025, 0.05], 73
        )
        distant = observed_blocker(
            "clutter_01", [0.25, -0.10, cfg.PLAT_TOP + 0.05], [0.025, 0.025, 0.05], 74
        )
        compact = observed_blocker(
            "clutter_02", [0.25, -0.01, cfg.PLAT_TOP + 0.015], [0.012, 0.012, 0.015], 75
        )
        too_short = observed_blocker(
            "clutter_03", [0.25, -0.01, cfg.PLAT_TOP + 0.020], [0.025, 0.025, 0.020], 76
        )
        self.assertIsNone(
            push_clearance.select_adjacent_large_push_group([large], [large, distant])
        )
        self.assertIsNone(
            push_clearance.select_adjacent_large_push_group([large], [large, compact])
        )
        self.assertIsNone(
            push_clearance.select_adjacent_large_push_group([large], [large, too_short])
        )

    def test_reveal_direction_cone_stays_away_from_hidden_shadow(self):
        """揭露推动可扩展可达方向，但不得进入隐藏目标半平面。"""

        away = np.array([0.6, 0.8], dtype=float)
        directions = push_clearance.reveal_direction_candidates(away)
        self.assertGreaterEqual(len(directions), 9)
        np.testing.assert_allclose(directions[0], -away, atol=1e-7)
        self.assertTrue(all(float(direction @ away) < 0.0 for direction in directions))

    def test_straight_reveal_directions_are_observed_face_normals(self):
        """只正推模式不得从旋转方向锥中产生斜向候选。"""

        angle = np.deg2rad(25.0)
        axes = np.array(
            [
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)],
            ],
            dtype=float,
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=1,
            points=np.array([[0.20, -0.02, 0.05], [0.26, 0.02, 0.11]]),
            mins=np.array([0.20, -0.02, 0.02]),
            maxs=np.array([0.26, 0.02, 0.12]),
            occupancy=SimpleNamespace(
                uncertain=False,
                obb_axes_xy=axes,
                obb_center_xy=np.array([0.23, 0.0]),
                obb_corners_xy=np.array(
                    [
                        [0.20, -0.02],
                        [0.20, 0.02],
                        [0.26, -0.02],
                        [0.26, 0.02],
                    ],
                    dtype=float,
                ),
            ),
        )
        away = axes[:, 0]
        directions = push_clearance.straight_reveal_direction_candidates(
            blocker,
            away,
        )
        self.assertEqual(len(directions), 4)
        np.testing.assert_allclose(directions[0], -away, atol=1e-8)
        face_normals = push_clearance.observed_side_face_normals(blocker)
        self.assertTrue(
            all(
                max(float(direction @ normal) for normal in face_normals)
                >= 1.0 - 1e-8
                for direction in directions
            )
        )

    def test_straight_push_keeps_centre_contact_and_face_normals(self):
        """只正推模式保留中心接触并走观测侧面法向分支。"""

        self.assertTrue(cfg.CLUTTER_STRAIGHT_PUSH_ONLY)
        self.assertFalse(cfg.CLUTTER_PUSH_EDGE_CONTACT_ENABLED)
        self.assertEqual(cfg.BLOCKER_REVEAL_LATERAL_FRACTIONS, (0.0,))
        source = inspect.getsource(push_clearance.plan_local_clear_push)
        self.assertIn('getattr(cfg, "CLUTTER_STRAIGHT_PUSH_ONLY", False)', source)
        self.assertIn("direction_candidates.extend(face_first_directions)", source)
        reveal_source = inspect.getsource(push_clearance.plan_target_reveal_push)
        self.assertIn("straight_reveal_direction_candidates(blocker, away)", reveal_source)
        variants = push_clearance._reveal_search_variants(
            None,
            np.zeros(6, dtype=float),
            seed_count=1,
        )
        self.assertEqual({float(item[0]) for item in variants}, {0.0})

    def test_reveal_shadow_guard_checks_full_obb_sweep(self):
        """四个正推方向只拒绝真正扫入目标可能阴影的路线。"""

        points = box_points([0.20, 0.0, 0.09], [0.02, 0.02, 0.04], seed=812)
        occupancy = build_occupancy("clutter_00", points)
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=1,
            points=occupancy.voxel_points,
            mins=np.array([0.18, -0.02, cfg.PLAT_TOP]),
            maxs=np.array([0.22, 0.02, 0.13]),
            occupancy=occupancy,
        )
        hypotheses = [
            {
                "center": np.array([0.2725, 0.0, 0.09]),
                "away_direction": np.array([1.0, 0.0, 0.0]),
                "tangent_direction": np.array([0.0, 1.0, 0.0]),
                "shadow_near": 0.030,
                "shadow_far": 0.115,
                "tangent_half_extent": 0.020,
            }
        ]
        self.assertTrue(
            push_clearance.push_sweep_avoids_search_shadows(
                blocker, np.array([-1.0, 0.0]), 0.035, hypotheses
            )
        )
        # A perpendicular face push remains in front of the shadow cell and is
        # therefore safe even though it does not retreat along the shadow axis.
        # 垂直于阴影轴的正推仍留在阴影前方，因此应放行。
        self.assertTrue(
            push_clearance.push_sweep_avoids_search_shadows(
                blocker, np.array([0.0, 1.0]), 0.035, hypotheses
            )
        )
        self.assertFalse(
            push_clearance.push_sweep_avoids_search_shadows(
                blocker, np.array([1.0, 0.0]), 0.035, hypotheses
            )
        )

    def test_reveal_contact_heights_use_observed_support_extent(self):
        """多高度接触依据支撑面与观测顶面，而非薄 robust Z 层。"""

        points = box_points([0.25, 0.0, 0.09], [0.03, 0.03, 0.04], seed=81)
        occupancy = build_occupancy("clutter_00", points)
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
            raw_mins=np.array([0.22, -0.03, cfg.PLAT_TOP]),
            raw_maxs=np.array([0.28, 0.03, 0.13]),
        )
        heights, estimated_height = push_clearance.reveal_contact_heights(blocker)
        self.assertGreaterEqual(len(heights), 3)
        self.assertAlmostEqual(estimated_height, 0.08, delta=0.004)
        self.assertTrue(all(cfg.PLAT_TOP < height < cfg.PLAT_TOP + estimated_height for height in heights))

    def test_reveal_search_schedule_contains_multiple_robot_only_ik_seeds(self):
        """分层日程在不放宽 IK 门限的前提下覆盖多个确定性初值。"""

        model = SimpleNamespace(
            jnt_range=np.tile(np.array([[-1.5, 1.5]], dtype=float), (6, 1)),
        )
        preferred = np.array([0.1, -0.8, 0.6, 0.5, 0.0, 0.2], dtype=float)
        seeds = push_clearance.push_ik_seed_candidates(model, preferred)
        variants = push_clearance._reveal_search_variants(model, preferred)
        self.assertGreaterEqual(len(seeds), 6)
        self.assertEqual(variants[0][-1], 0)
        self.assertEqual({variant[-1] for variant in variants}, set(range(len(seeds))))

    def test_fixed_root_roll_seeds_are_deterministic_limited_and_reversible(self):
        """根部推只改变腕滚初值，并可由单一配置开关恢复旧行为。"""

        model = SimpleNamespace(
            jnt_range=np.tile(np.array([[-1.5, 1.5]], dtype=float), (6, 1)),
        )
        preferred = np.array([0.1, -0.8, 0.6, 0.5, 0.0, 0.2], dtype=float)
        with (
            patch.object(cfg, "CLUTTER_PUSH_ROOT_ROLL_SEARCH_ENABLED", True),
            patch.object(
                cfg,
                "CLUTTER_PUSH_ROOT_ROLL_SEED_DEGREES",
                (0.0, -45.0, 45.0),
            ),
        ):
            first = push_planning.fixed_root_roll_seed_candidates(model, preferred)
            second = push_planning.fixed_root_roll_seed_candidates(model, preferred)

        self.assertEqual(len(first), 6)
        for actual, repeated in zip(first, second):
            np.testing.assert_allclose(actual, repeated)
            self.assertTrue(np.all(actual >= model.jnt_range[:, 0]))
            self.assertTrue(np.all(actual <= model.jnt_range[:, 1]))
        for actual in first[:3]:
            np.testing.assert_allclose(actual[[0, 1, 2, 3, 5]], preferred[[0, 1, 2, 3, 5]])
        home = np.clip(np.asarray(cfg.HOME, dtype=float), model.jnt_range[:, 0], model.jnt_range[:, 1])
        for actual in first[3:]:
            np.testing.assert_allclose(actual[[0, 1, 2, 3, 5]], home[[0, 1, 2, 3, 5]])
        self.assertEqual(
            [round(float(seed[4]), 6) for seed in first],
            [
                0.0,
                round(float(-np.pi / 4.0), 6),
                round(float(np.pi / 4.0), 6),
                round(float(home[4]), 6),
                round(float(np.clip(home[4] - np.pi / 4.0, -1.5, 1.5)), 6),
                round(float(np.clip(home[4] + np.pi / 4.0, -1.5, 1.5)), 6),
            ],
        )

        with patch.object(cfg, "CLUTTER_PUSH_ROOT_ROLL_SEARCH_ENABLED", False):
            disabled = push_planning.fixed_root_roll_seed_candidates(model, preferred)
        self.assertEqual(len(disabled), 1)
        np.testing.assert_allclose(disabled[0], preferred)

    def test_fixed_root_roll_seeds_reach_distinct_valid_push_postures(self):
        """同一推面法向可由不同腕滚初值到达不同且合格的镜像姿态。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        preferred = np.asarray(eval_shapes.HOME, dtype=float)
        direction = np.array([0.0, -1.0], dtype=float)
        target = np.array([0.263, 0.046, 0.100], dtype=float)
        with patch.object(cfg, "CLUTTER_PUSH_ROOT_ROLL_SEARCH_ENABLED", True):
            seeds = push_planning.fixed_root_roll_seed_candidates(model, preferred)
        solutions = [
            push_clearance.ik_push_pose(
                mujoco,
                model,
                target,
                direction,
                np.pi / 2.0,
                seed,
                iters=1000,
                contact_mode="fixed_root",
            )
            for seed in seeds
        ]

        self.assertTrue(
            all(error < cfg.CLUTTER_PUSH_IK_MAX_ERR for _, error in solutions)
        )
        solved_rolls = [float(q[4]) for q, _ in solutions]
        self.assertGreater(max(solved_rolls) - min(solved_rolls), 2.0)

    def test_reveal_high_approach_aligns_pusher_before_descent(self):
        """高位对齐模式应从第一个路点开始使用推动姿态 IK。"""

        model = SimpleNamespace(
            site=lambda _name: SimpleNamespace(id=0),
        )
        seed = np.zeros(6, dtype=float)
        solved = []

        def fake_push_ik(*args, **kwargs):
            solved.append(np.asarray(args[2], dtype=float).copy())
            return seed.copy(), 0.0

        with (
            patch.object(push_planning, "ik_push_pose", side_effect=fake_push_ik),
            patch.object(push_planning, "ik_position_pose") as position_ik,
            patch.object(
                push_planning,
                "_authoritative_push_waypoint_errors",
                return_value=(0.0, 0.0, 0.0, 0.0),
            ),
        ):
            waypoints, errors = push_planning.solve_push_waypoints(
                object(),
                model,
                np.array([0.20, 0.00, 0.15]),
                np.array([0.20, 0.00]),
                np.array([0.20, 0.05]),
                np.array([0.20, 0.08]),
                0.08,
                np.array([0.0, 1.0]),
                0.0,
                seed,
                contact_mode="fixed_root",
                high_approach_mode="push_aligned",
            )

        position_ik.assert_not_called()
        self.assertEqual(len(waypoints), 4)
        self.assertEqual(errors, (0.0, 0.0, 0.0, 0.0))
        np.testing.assert_allclose(solved[0], [0.20, 0.00, 0.15])

    def test_reveal_high_approach_keeps_legacy_position_fallback(self):
        """配置仍可退回原有的高位位置 IK 接近链。"""

        model = SimpleNamespace(
            site=lambda _name: SimpleNamespace(id=0),
        )
        seed = np.zeros(6, dtype=float)
        with (
            patch.object(
                push_planning,
                "ik_position_pose",
                return_value=(seed.copy(), 0.0),
            ) as position_ik,
            patch.object(
                push_planning,
                "ik_push_pose",
                return_value=(seed.copy(), 0.0),
            ),
            patch.object(
                push_planning,
                "_authoritative_push_waypoint_errors",
                return_value=(0.0, 0.0, 0.0, 0.0),
            ),
        ):
            push_planning.solve_push_waypoints(
                object(),
                model,
                np.array([0.20, 0.00, 0.15]),
                np.array([0.20, 0.00]),
                np.array([0.20, 0.05]),
                np.array([0.20, 0.08]),
                0.08,
                np.array([0.0, 1.0]),
                0.0,
                seed,
                contact_mode="fixed_root",
                high_approach_mode="position_only",
            )

        position_ik.assert_called_once()
        self.assertEqual(
            cfg.BLOCKER_REVEAL_HIGH_APPROACH_MODES,
            ("push_aligned", "position_only"),
        )

    def test_contact_overhead_stages_orientation_before_guarded_descent(self):
        """远侧低位不可达时，应从接触点正上方安全下降。"""

        model = SimpleNamespace(
            site=lambda _name: SimpleNamespace(id=0),
        )
        seed = np.zeros(6, dtype=float)
        position_targets = []
        push_targets = []

        def fake_position_ik(*args, **kwargs):
            position_targets.append(np.asarray(args[2], dtype=float).copy())
            return seed.copy(), 0.0

        def fake_push_ik(*args, **kwargs):
            push_targets.append(np.asarray(args[2], dtype=float).copy())
            return seed.copy(), 0.0

        above_contact = np.array([0.31, 0.04, 0.18])
        contact = np.array([0.31, 0.04])
        with (
            patch.object(
                push_planning,
                "ik_position_pose",
                side_effect=fake_position_ik,
            ),
            patch.object(
                push_planning,
                "ik_push_pose",
                side_effect=fake_push_ik,
            ),
            patch.object(
                push_planning,
                "_authoritative_push_waypoint_errors",
                return_value=(0.0, 0.0, 0.0, 0.0),
            ),
        ):
            waypoints, errors = push_planning.solve_push_waypoints(
                object(),
                model,
                above_contact,
                contact,
                contact,
                np.array([0.27, 0.04]),
                0.08,
                np.array([-1.0, 0.0]),
                0.0,
                seed,
                contact_mode="fixed_pad",
                high_approach_mode="contact_overhead",
            )

        self.assertEqual(len(waypoints), 4)
        self.assertEqual(errors, (0.0, 0.0, 0.0, 0.0))
        np.testing.assert_allclose(position_targets, [above_contact])
        np.testing.assert_allclose(push_targets[0], above_contact)
        np.testing.assert_allclose(push_targets[1], [0.31, 0.04, 0.08])
        self.assertTrue(
            all(
                mode in {"position_only", "constrained_region"}
                for _, mode in push_planning.local_clear_approach_options(1)
            )
        )
        self.assertTrue(
            any(
                mode == "constrained_region"
                for _, mode in push_planning.local_clear_approach_options(1)
            )
        )
        self.assertNotIn(
            "constrained_region",
            {mode for _, mode in push_planning.local_clear_approach_options(2)},
        )
        self.assertNotIn(
            "contact_overhead",
            {mode for _, mode in push_planning.local_clear_approach_options(1)},
        )
        self.assertNotIn(
            "contact_overhead",
            {mode for _, mode in push_planning.local_clear_approach_options(2)},
        )
        position_only = push_planning.local_clear_approach_options(
            1,
            position_only=True,
        )
        self.assertTrue(position_only)
        self.assertEqual(position_only[0][1], "position_only")
        self.assertTrue(
            all(
                mode in {"position_only", "constrained_region"}
                for _, mode in position_only
            )
        )

    def test_contact_overhead_has_separate_non_contact_stage_error_gate(self):
        """Only the raised orientation stage may use the bounded relaxed gate."""

        with patch.object(
            push_planning.cfg,
            "CLUTTER_PUSH_IK_MAX_ERR",
            0.008,
        ), patch.object(
            push_planning.cfg,
            "CLUTTER_PUSH_OVERHEAD_STAGE_MAX_ERR",
            0.020,
        ):
            accepted, decision_error, staging_error = (
                push_planning.push_waypoint_errors_acceptable(
                    (0.001, 0.015, 0.007, 0.002),
                    "contact_overhead",
                )
            )
            self.assertTrue(accepted)
            self.assertAlmostEqual(decision_error, 0.007)
            self.assertAlmostEqual(staging_error, 0.015)

            self.assertFalse(
                push_planning.push_waypoint_errors_acceptable(
                    (0.001, 0.015, 0.009, 0.002),
                    "contact_overhead",
                )[0]
            )
            self.assertFalse(
                push_planning.push_waypoint_errors_acceptable(
                    (0.001, 0.015, 0.007, 0.002),
                    "position_only",
                )[0]
            )

    def test_constrained_region_replaces_staging_but_keeps_contact_strict(self):
        """Route vertices are geometric; contact and shove remain strict IK."""

        with patch.object(
            push_planning.cfg,
            "CLUTTER_PUSH_IK_MAX_ERR",
            0.010,
        ):
            accepted, decision_error, region_error = (
                push_planning.push_waypoint_errors_acceptable(
                    (0.050, 0.080, 0.009, 0.008),
                    "constrained_region",
                )
            )
            self.assertTrue(accepted)
            self.assertAlmostEqual(decision_error, 0.009)
            self.assertAlmostEqual(region_error, 0.0)
            self.assertFalse(
                push_planning.push_waypoint_errors_acceptable(
                    (0.050, 0.080, 0.0101, 0.008),
                    "constrained_region",
                )[0]
            )

    def test_constrained_push_approach_uses_deterministic_work_budgets(self):
        """Recording or CPU load must not change constrained candidate coverage.

        约束接近只能由节点和边检查数量终止，不得使用墙钟时间
        决定候选是否会被检查。
        """

        source = inspect.getsource(push_planning.plan_local_clear_push)
        self.assertNotIn("time.perf_counter", source)
        self.assertNotIn("CLUTTER_PUSH_CONSTRAINED_APPROACH_TIME_BUDGET", source)
        self.assertIn("CLUTTER_PUSH_CONSTRAINED_APPROACH_MAX_NODES", source)
        self.assertIn("CLUTTER_PUSH_CONSTRAINED_APPROACH_EDGE_CHECK_BUDGET", source)
        self.assertIn('constrained_budget_reason = "edge_check_budget"', source)
        self.assertIn("direct_only=bool", source)
        self.assertIn("constrained_route_deferred_for_fair_sweep", source)
        self.assertIn('"bounded_detour_replay"', source)
        self.assertIn("_constrained_direct_sweep=True", source)

    def test_contact_overhead_orientation_exception_is_local_to_planner_call(self):
        """The overhead mode skips only pre-contact orientation, not geometry."""

        q_pre = np.full(6, 1.0)
        q_contact = np.full(6, 2.0)
        q_push = np.full(6, 3.0)
        phases = push_planning._push_orientation_audit_waypoints(
            q_pre,
            q_contact,
            [q_push],
            require_pre_orientation=False,
        )
        self.assertEqual([phase for phase, _ in phases], ["contact", "shove_1"])
        np.testing.assert_allclose(phases[0][1], q_contact)
        np.testing.assert_allclose(phases[1][1], q_push)

    def test_constrained_region_applies_hard_orientation_from_contact_onward(self):
        """A free precontact region must not weaken contact/shove alignment."""

        q_pre = np.full(6, 1.0)
        q_contact = np.full(6, 2.0)
        q_push = np.full(6, 3.0)
        phases = push_planning._push_orientation_audit_waypoints(
            q_pre,
            q_contact,
            [q_push],
            require_pre_orientation=False,
        )

        self.assertEqual([phase for phase, _ in phases], ["contact", "shove_1"])

    def test_constrained_approach_keeps_free_space_collision_tolerance_zero(self):
        """The selected-blocker tolerance starts only in the contact envelope.

        当前障碍的观测误差容差只能用于计划接触包络，不得放宽
        全局自由空间路线。
        """

        source = inspect.getsource(
            push_planning.guarded_push_approach_edge_reason
        )
        self.assertIn(
            "if is_direct and inside_contact_envelope",
            source,
        )

    def test_uncertain_blocker_is_rejected_for_push(self):
        points = box_points([0.25, 0.0, 0.08], [0.02, 0.02, 0.03])
        occupancy = build_occupancy(
            "clutter_00",
            points,
            view_centers=np.array([[0.20, 0.0, 0.08], [0.30, 0.0, 0.08]]),
            center_spread_limit=0.015,
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        self.assertTrue(occupancy.uncertain)
        self.assertEqual(push_clearance.blocker_push_readiness(blocker), (False, "occupancy_uncertain"))

    def test_environment_qposes_expose_base_and_supplemental_pools(self):
        """环境普查候选经统一机器人接口生成并裁剪到关节限位。"""

        model = SimpleNamespace(
            jnt_range=np.tile(np.array([[-1.2, 1.2]], dtype=float), (6, 1)),
        )
        base = robot_observation.environment_qposes(model)
        supplemental = robot_observation.environment_qposes(model, supplemental=True)
        self.assertEqual([name for name, _ in base], list(cfg.ENVIRONMENT_OBSERVATION_OFFSETS))
        self.assertEqual([name for name, _ in supplemental], list(cfg.ENVIRONMENT_SUPPLEMENTAL_OFFSETS))
        self.assertTrue(all(np.all(np.abs(q) <= 1.2 + 1e-9) for _, q in base + supplemental))

    def test_hidden_target_conservative_push_requires_completed_survey(self):
        """保守 raw-bounds 推动不得绕过隐藏目标与环境普查门控。"""

        points = box_points([0.25, 0.0, 0.10], [0.04, 0.03, 0.05], count=800, seed=44)
        occupancy = build_occupancy(
            "clutter_00",
            points,
            source_views=("env_left", "env_right", "env_high"),
            view_centers=np.array([[0.20, 0.0, 0.10], [0.30, 0.0, 0.10], [0.25, 0.06, 0.10]]),
            center_spread_limit=0.015,
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
            raw_mins=occupancy.raw_mins,
            raw_maxs=occupancy.raw_maxs,
        )
        self.assertTrue(occupancy.uncertain)
        incomplete = {"target_points": np.empty((0, 3)), "environment_survey": {"completed": False}}
        self.assertEqual(
            easy_runner.hidden_target_conservative_push_readiness(incomplete, blocker),
            (False, "environment_survey_incomplete"),
        )
        completed = {"target_points": np.empty((0, 3)), "environment_survey": {"completed": True}}
        allowed, reason = easy_runner.hidden_target_conservative_push_readiness(completed, blocker)
        self.assertTrue(allowed)
        self.assertEqual(reason, "survey_exhausted_conservative_raw_bounds")

        visible_after_survey = {
            "target_points": box_points([0.30, 0.0, 0.065], [0.012, 0.012, 0.012], seed=45),
            "environment_survey": {"completed": True},
        }
        allowed, reason = easy_runner.hidden_target_conservative_push_readiness(visible_after_survey, blocker)
        self.assertTrue(allowed)
        self.assertEqual(reason, "survey_completed_conservative_raw_bounds")

        proxy = push_clearance.conservative_push_proxy(blocker)
        self.assertIsNone(proxy.occupancy)
        self.assertEqual(proxy.planning_geometry, "conservative_raw_bounds")
        self.assertGreater(len(proxy.points), 0)
        self.assertLess(len(proxy.points), len(occupancy.raw_points))
        self.assertLessEqual(proxy.mins[2], cfg.PLAT_TOP)
        margin = (
            cfg.TARGET_SEARCH_CONSERVATIVE_XY_MARGIN_VOXELS
            * cfg.OCCUPANCY_VOXEL_SIZE
        )
        self.assertTrue(
            np.all(proxy.mins[:2] >= occupancy.robust_mins[:2] - margin - 1e-9)
        )
        self.assertTrue(
            np.all(proxy.maxs[:2] <= occupancy.robust_maxs[:2] + margin + 1e-9)
        )
        self.assertLessEqual(proxy.mins[2], occupancy.raw_mins[2] + 1e-9)
        self.assertGreaterEqual(proxy.maxs[2], occupancy.raw_maxs[2] - 1e-9)

    def test_conservative_proxy_bounds_cross_object_xy_contamination(self):
        """相邻物体串点不得把 survey proxy 扩张进目标工作区。"""

        clean = box_points(
            [0.260, 0.020, 0.100],
            [0.020, 0.020, 0.050],
            count=900,
            seed=445,
        )
        occupancy = build_occupancy(
            "clutter_00",
            clean,
            source_views=("env_left", "env_right", "env_high"),
            view_centers=np.array(
                [[0.235, 0.020, 0.100], [0.285, 0.020, 0.100], [0.260, 0.070, 0.100]]
            ),
            center_spread_limit=0.015,
        )
        contamination = np.array(
            [
                [0.298, 0.020, 0.100],
                [0.260, -0.038, 0.100],
                [0.296, -0.036, 0.145],
            ],
            dtype=float,
        )
        raw_points = np.vstack([occupancy.raw_points, contamination])
        contaminated = dataclasses.replace(
            occupancy,
            raw_points=raw_points,
            raw_mins=raw_points.min(axis=0),
            raw_maxs=raw_points.max(axis=0),
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=contaminated.voxel_points,
            mins=contaminated.robust_mins,
            maxs=contaminated.robust_maxs,
            occupancy=contaminated,
            raw_mins=contaminated.raw_mins,
            raw_maxs=contaminated.raw_maxs,
        )

        proxy = push_clearance.conservative_push_proxy(blocker)
        margin = (
            cfg.TARGET_SEARCH_CONSERVATIVE_XY_MARGIN_VOXELS
            * cfg.OCCUPANCY_VOXEL_SIZE
        )
        self.assertLessEqual(
            proxy.maxs[0],
            contaminated.robust_maxs[0] + margin + 1e-9,
        )
        self.assertGreaterEqual(
            proxy.mins[1],
            contaminated.robust_mins[1] - margin - 1e-9,
        )
        self.assertTrue(np.all(proxy.points[:, :2] >= proxy.mins[:2] - 1e-9))
        self.assertTrue(np.all(proxy.points[:, :2] <= proxy.maxs[:2] + 1e-9))
        self.assertGreaterEqual(proxy.maxs[2], contaminated.raw_maxs[2] - 1e-9)

        with patch.object(cfg, "TARGET_SEARCH_BOUNDED_CONSERVATIVE_XY", False):
            legacy = push_clearance.conservative_push_proxy(blocker)
        self.assertGreaterEqual(
            legacy.maxs[0],
            contaminated.raw_maxs[0] - 1e-9,
        )
        self.assertLessEqual(
            legacy.mins[1],
            contaminated.raw_mins[1] + 1e-9,
        )

    def test_completed_survey_uses_separate_conservative_stability_ratio(self):
        """普查门控可接受中等宽底大障碍，但不得改变常规 0.45 门限。"""

        points = box_points(
            [0.26, 0.0, 0.10],
            [0.018, 0.030, 0.050],
            count=900,
            seed=244,
        )
        occupancy = build_occupancy(
            "clutter_00",
            points,
            source_views=("env_left", "env_right", "env_high"),
            view_centers=np.array(
                [[0.20, 0.0, 0.10], [0.30, 0.0, 0.10], [0.26, 0.06, 0.10]]
            ),
            center_spread_limit=0.015,
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
            raw_mins=occupancy.raw_mins,
            raw_maxs=occupancy.raw_maxs,
        )
        regular_stable, regular_metrics = blocker_action_policy.conservative_raw_push_stability(
            occupancy
        )
        allowed, reason = easy_runner.hidden_target_conservative_push_readiness(
            {
                "target_points": np.empty((0, 3)),
                "environment_survey": {"completed": True},
            },
            blocker,
        )

        self.assertLess(regular_metrics["support_ratio"], cfg.BLOCKER_PUSH_STABILITY_MIN)
        self.assertFalse(regular_stable)
        self.assertTrue(allowed)
        self.assertEqual(reason, "survey_exhausted_conservative_raw_bounds")
        self.assertEqual(cfg.BLOCKER_PUSH_STABILITY_MIN, 0.45)
        self.assertEqual(cfg.TARGET_SEARCH_CONSERVATIVE_PUSH_STABILITY_MIN, 0.33)

    def test_group_push_names_require_independent_survey_approval(self):
        """相邻组成员必须逐个通过普查保守门控。"""

        blockers = [
            SimpleNamespace(name="clutter_00"),
            SimpleNamespace(name="clutter_01"),
            SimpleNamespace(name="clutter_02"),
        ]
        with patch.object(
            easy_runner,
            "hidden_target_conservative_push_readiness",
            side_effect=[
                (True, "survey_exhausted_conservative_raw_bounds"),
                (False, "insufficient_observed_points"),
                (True, "survey_exhausted_conservative_raw_bounds"),
            ],
        ):
            approved = easy_runner.surveyed_conservative_push_names({}, blockers)

        self.assertEqual(approved, {"clutter_00", "clutter_02"})

    def test_group_push_readiness_audits_every_member_independently(self):
        """整组资格应保留每个成员的接受门和拒绝原因。"""

        occupancies = [
            SimpleNamespace(source_views=("home", "left"), raw_points=np.zeros((220, 3))),
            SimpleNamespace(source_views=("home",), raw_points=np.zeros((180, 3))),
        ]
        members = tuple(
            SimpleNamespace(name=f"clutter_{index:02d}", occupancy=occupancy)
            for index, occupancy in enumerate(occupancies)
        )
        with (
            patch.object(
                push_clearance,
                "blocker_push_readiness",
                side_effect=[
                    (False, "occupancy_uncertain"),
                    (False, "occupancy_uncertain"),
                ],
            ),
            patch.object(
                easy_runner,
                "hidden_target_conservative_push_readiness",
                side_effect=[
                    (True, "survey_completed_conservative_raw_bounds"),
                    (False, "insufficient_source_views"),
                ],
            ),
        ):
            ready, audit = easy_runner.group_push_readiness_audit({}, members)

        self.assertFalse(ready)
        self.assertEqual(audit["clutter_00"]["gate"], "surveyed_conservative_raw_bounds")
        self.assertEqual(audit["clutter_00"]["source_views"], 2)
        self.assertEqual(audit["clutter_01"]["gate"], "rejected")
        self.assertEqual(audit["clutter_01"]["conservative_reason"], "insufficient_source_views")
        self.assertEqual(audit["clutter_01"]["observed_points"], 180)

    def test_prevalidated_conservative_proxy_survives_group_preparation(self):
        """已获准的 raw-bounds 代理不得在 group 层被误判为占用缺失。"""

        points = box_points([0.25, 0.0, 0.10], [0.04, 0.03, 0.05], count=800, seed=144)
        occupancy = build_occupancy(
            "clutter_00",
            points,
            source_views=("env_left", "env_right", "env_high"),
            view_centers=np.array([[0.20, 0.0, 0.10], [0.30, 0.0, 0.10], [0.25, 0.06, 0.10]]),
            center_spread_limit=0.015,
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
            raw_mins=occupancy.raw_mins,
            raw_maxs=occupancy.raw_maxs,
        )
        proxy = push_clearance.conservative_push_proxy(blocker)

        self.assertTrue(push_clearance._is_complete_conservative_push_proxy(proxy))

        prepared, reason = push_clearance._prepared_group_members(proxy, None, True)

        self.assertIsNone(reason)
        self.assertIsNotNone(prepared)
        self.assertEqual(len(prepared), 1)
        self.assertIs(prepared[0], proxy)

        unmarked = dataclasses.replace(proxy, planning_geometry="observed_occupancy")
        self.assertFalse(
            push_clearance._is_complete_conservative_push_proxy(unmarked)
        )
        prepared, reason = push_clearance._prepared_group_members(unmarked, None, True)
        self.assertIsNone(prepared)
        self.assertEqual(reason, "group_occupancy_missing:clutter_00")

        # Root/pad selection recursively re-enters the local planner with the
        # proxy. Reaching target geometry proves that the planner accepted the
        # prevalidated internal proxy instead of returning occupancy_missing.
        # 爪根/爪尖联合选择会递归进入局部规划器；能走到目标几何步骤即可
        # 证明内部代理没有再次被误判为 occupancy_missing。
        diagnostics: dict[str, object] = {}
        with patch.object(push_clearance, "_target_aabb", return_value=None):
            plan = push_clearance.plan_local_clear_push(
                object(),
                object(),
                proxy,
                np.zeros((3, 3), dtype=np.float64),
                np.zeros(6, dtype=np.float64),
                diagnostics=diagnostics,
                allow_conservative_uncertain=True,
            )
        self.assertIsNone(plan)
        self.assertNotEqual(diagnostics.get("reason"), "occupancy_missing")

        rejected_diagnostics: dict[str, object] = {}
        plan = push_clearance.plan_local_clear_push(
            object(),
            object(),
            unmarked,
            np.zeros((3, 3), dtype=np.float64),
            np.zeros(6, dtype=np.float64),
            diagnostics=rejected_diagnostics,
            allow_conservative_uncertain=True,
        )
        self.assertIsNone(plan)
        self.assertEqual(rejected_diagnostics.get("reason"), "occupancy_missing")

        # Reveal-push root/pad selection recursively re-enters its planner with
        # the same proxy. It must reach shadow validation, while an unmarked
        # occupancy-missing obstacle must still stop at the readiness gate.
        # 揭露推动的爪根/爪尖选择也会递归进入规划器。合法代理
        # 应继续到阴影校验，未标记的缺失占用仍必须在入口拒绝。
        reveal_diagnostics: dict[str, object] = {}
        reveal_plan = push_clearance.plan_target_reveal_push(
            object(),
            object(),
            proxy,
            np.zeros(6, dtype=np.float64),
            [],
            diagnostics=reveal_diagnostics,
            allow_conservative_uncertain=True,
        )
        self.assertIsNone(reveal_plan)
        self.assertEqual(reveal_diagnostics.get("reason"), "missing_search_shadow")

        rejected_reveal_diagnostics: dict[str, object] = {}
        reveal_plan = push_clearance.plan_target_reveal_push(
            object(),
            object(),
            unmarked,
            np.zeros(6, dtype=np.float64),
            [],
            diagnostics=rejected_reveal_diagnostics,
            allow_conservative_uncertain=True,
        )
        self.assertIsNone(reveal_plan)
        self.assertEqual(
            rejected_reveal_diagnostics.get("reason"),
            "occupancy_missing",
        )

    def test_sparse_target_with_unresolved_space_requests_reveal_push(self):
        """少量目标点不得掩盖“安全视角已耗尽且遮挡空间仍未知”。"""

        scan = {
            "target_points": box_points([0.30, 0.0, 0.065], [0.012, 0.012, 0.012], count=153),
            "target_uncertainty": {
                "unknown_surface_ratio": 0.361,
                "occluded_by": "clutter_01",
            },
            "active_view_search": {
                "exhausted": True,
                "stop_reason": "no_safe_or_informative_view",
            },
            "clutter": [],
        }
        args = SimpleNamespace(min_target_points=80, max_unknown_surface_ratio=0.35)
        state = easy_runner.occluded_space_search_state(scan, args)
        self.assertTrue(state["reveal_required"])
        self.assertEqual(state["reason"], "sparse_target_and_unresolved_occluded_space")
        self.assertEqual(state["occluders"], ["clutter_01"])

    def test_sparse_but_localized_target_uses_target_workspace_clear_geometry(self):
        """达到基础点数后，清障应保护目标工作区而不是继续假设目标未知。"""

        args = SimpleNamespace(min_target_points=80)
        scan = {
            "target_points": box_points(
                [0.30, 0.0, 0.065],
                [0.012, 0.012, 0.012],
                count=80,
                seed=145,
            ),
            "space_search": {"reveal_required": True},
        }
        self.assertTrue(easy_runner.target_clear_geometry_ready(scan, args))

        scan["target_points"] = np.asarray(scan["target_points"])[:79]
        self.assertFalse(easy_runner.target_clear_geometry_ready(scan, args))

    def test_target_observation_gate_requires_points_and_surface_evidence(self):
        """584 点目标仍应揭露阴影；达到 700 点和 70% 表面后才清工作区。"""

        args = SimpleNamespace(
            min_target_points=80,
            min_exposure_surface_ratio=0.70,
        )
        scan = {
            "target_points": box_points(
                [0.30, 0.0, 0.065],
                [0.012, 0.012, 0.012],
                count=584,
                seed=151,
            ),
            "target_uncertainty": {"unknown_surface_ratio": 0.10},
            "space_search": {"reveal_required": False},
        }
        self.assertTrue(easy_runner.target_clear_geometry_ready(scan, args))
        self.assertFalse(easy_runner.target_observation_ready(scan, args)["ready"])

        scan["target_points"] = box_points(
            [0.30, 0.0, 0.065],
            [0.012, 0.012, 0.012],
            count=700,
            seed=152,
        )
        self.assertTrue(easy_runner.target_observation_ready(scan, args)["ready"])

    def test_target_points_anchor_workspace_before_surface_is_complete(self):
        """可靠定位点云可切换工作区清理，但不会越过抓取门。"""

        args = SimpleNamespace(
            min_target_points=80,
            min_exposure_surface_ratio=0.70,
        )
        scan = {
            "target_points": box_points(
                [0.30, 0.0, 0.065],
                [0.012, 0.012, 0.012],
                count=300,
                seed=155,
            ),
            "target_uncertainty": {"unknown_surface_ratio": 0.50},
            "space_search": {"reveal_required": False},
        }

        self.assertTrue(easy_runner.target_workspace_anchor_ready(scan, args))
        self.assertFalse(easy_runner.target_observation_ready(scan, args)["ready"])

        # 阴影搜索的旧标志不得把已经稳定定位的目标拉回揭露推动。
        scan["space_search"]["reveal_required"] = True
        self.assertTrue(easy_runner.target_workspace_anchor_ready(scan, args))

        scan["target_points"] = np.asarray(scan["target_points"])[:199]
        self.assertFalse(easy_runner.target_workspace_anchor_ready(scan, args))

    def test_located_clear_workspace_requests_one_target_refinement(self):
        args = SimpleNamespace(
            min_target_points=80,
            min_exposure_surface_ratio=0.70,
        )
        scan = {
            "target_points": box_points(
                [0.30, 0.0, 0.065],
                [0.012, 0.012, 0.012],
                count=639,
                seed=156,
            ),
            "target_uncertainty": {"unknown_surface_ratio": 0.45},
        }
        self.assertTrue(
            easy_runner.target_completion_refinement_required(
                scan, args, [], 2, set()
            )
        )
        self.assertFalse(
            easy_runner.target_completion_refinement_required(
                scan, args, [], 2, {2}
            )
        )

    def test_two_millimetre_workspace_residual_gets_one_rescan(self):
        blocker = SimpleNamespace(name="clutter_00")
        self.assertTrue(
            easy_runner.workspace_residual_refinement_required(
                [(blocker, 0.046)],
                workspace_radius=0.048,
                actions_used=5,
                action_limit=5,
                scene_epoch=3,
                attempted_epochs=set(),
            )
        )
        self.assertFalse(
            easy_runner.workspace_residual_refinement_required(
                [(blocker, 0.040)],
                workspace_radius=0.048,
                actions_used=5,
                action_limit=5,
                scene_epoch=3,
                attempted_epochs=set(),
            )
        )

    def test_exposure_audit_requires_points_surface_and_clear_workspace(self):
        """暴露成功必须同时满足点数、70% 表面估计和空工作区。"""

        args = SimpleNamespace(
            min_target_points=80,
            min_exposure_surface_ratio=0.70,
        )
        scan = {
            "target_points": box_points(
                [0.30, 0.0, 0.065],
                [0.012, 0.012, 0.012],
                count=800,
                seed=146,
            ),
            "target_uncertainty": {"unknown_surface_ratio": 0.25},
        }

        exposed = easy_runner.target_exposure_state(scan, args, [])
        self.assertTrue(exposed["exposed"])
        self.assertAlmostEqual(exposed["observed_surface_ratio"], 0.75)
        self.assertEqual(exposed["reason"], "target_exposed")

        blocker = SimpleNamespace(name="clutter_00")
        blocked = easy_runner.target_exposure_state(
            scan,
            args,
            [(blocker, 0.02)],
        )
        self.assertFalse(blocked["exposed"])
        self.assertEqual(blocked["reason"], "target_workspace_blocked")

        scan["target_uncertainty"]["unknown_surface_ratio"] = 0.35
        incomplete = easy_runner.target_exposure_state(scan, args, [])
        self.assertFalse(incomplete["exposed"])
        self.assertEqual(incomplete["reason"], "insufficient_observed_surface")

    def test_sparse_target_points_anchor_group_keepout_without_grasp_readiness(self):
        """三个以上真实目标点可保护整体推动，但仍不足以宣告抓取就绪。"""

        points = np.array(
            [
                [0.299, -0.001, 0.060],
                [0.300, 0.000, 0.061],
                [0.301, 0.001, 0.062],
                [0.450, 0.200, 0.090],
            ],
            dtype=np.float64,
        )
        anchor = easy_runner.sparse_target_workspace_anchor(points)

        np.testing.assert_allclose(anchor, np.median(points, axis=0))
        self.assertIsNone(easy_runner.sparse_target_workspace_anchor(points[:2]))
        self.assertFalse(
            easy_runner.target_clear_geometry_ready(
                {"target_points": points},
                SimpleNamespace(min_target_points=80),
            )
        )

    def test_resolved_target_does_not_request_reveal_push(self):
        """点云充足且未知面低时保持现有成功抓取路径。"""

        scan = {
            "target_points": box_points([0.30, 0.0, 0.065], [0.012, 0.012, 0.012], count=2200),
            "target_uncertainty": {
                "unknown_surface_ratio": 0.122,
                "occluded_by": "clutter_01",
            },
            "active_view_search": {"exhausted": True},
            "clutter": [],
        }
        args = SimpleNamespace(min_target_points=80, max_unknown_surface_ratio=0.35)
        state = easy_runner.occluded_space_search_state(scan, args)
        self.assertFalse(state["reveal_required"])
        self.assertEqual(state["reason"], "target_evidence_sufficient")

    def test_reliable_target_points_with_incomplete_surface_keep_search_context(self):
        """753 个点但仅 50% 表面时，交接仍需要阴影几何。"""

        scan = {
            "target_points": box_points(
                [0.30, 0.0, 0.065],
                [0.012, 0.012, 0.012],
                count=753,
                seed=153,
            ),
            "target_uncertainty": {
                "unknown_surface_ratio": 0.50,
                "occluded_by": "clutter_00",
            },
            "active_view_search": {"exhausted": True},
            "clutter": [],
        }
        args = SimpleNamespace(
            min_target_points=80,
            max_unknown_surface_ratio=0.35,
            min_exposure_surface_ratio=0.70,
        )

        state = easy_runner.occluded_space_search_state(scan, args)

        self.assertFalse(state["reveal_required"])
        self.assertEqual(state["occluders"], ["clutter_00"])
        self.assertTrue(easy_runner.target_search_context_required(scan, args, state))

    def test_incomplete_surface_does_not_clear_an_empty_target_workspace(self):
        """60 mm 工作区已空时，仅表面不足不得再推障碍。"""

        scan = {
            "target_points": box_points(
                [0.30, 0.0, 0.065],
                [0.012, 0.012, 0.012],
                count=753,
                seed=154,
            ),
            "target_uncertainty": {
                "unknown_surface_ratio": 0.50,
                "occluded_by": "clutter_00",
            },
        }
        args = SimpleNamespace(
            min_target_points=80,
            max_unknown_surface_ratio=0.35,
            min_exposure_surface_ratio=0.70,
        )

        self.assertTrue(
            easy_runner.stop_surface_recovery_without_clear(scan, args, [])
        )
        self.assertFalse(
            easy_runner.stop_surface_recovery_without_clear(
                scan,
                args,
                [(object(), 0.021)],
            )
        )

    def test_unresolved_space_waits_until_safe_view_search_is_exhausted(self):
        """仍有安全视角可探索时不得提前推动。"""

        scan = {
            "target_points": np.empty((0, 3)),
            "target_uncertainty": {"unknown_surface_ratio": 1.0, "occluded_by": "clutter_00"},
            "active_view_search": {"exhausted": False},
            "clutter": [],
        }
        args = SimpleNamespace(min_target_points=80, max_unknown_surface_ratio=0.35)
        state = easy_runner.occluded_space_search_state(scan, args)
        self.assertFalse(state["reveal_required"])
        self.assertEqual(state["reason"], "safe_view_search_not_exhausted")

    def test_missing_target_uses_workspace_shadow_reward_order(self):
        """目标未找到时，清障顺序应来自未知阴影网格数而非对象名称。"""

        scan = {
            "target_points": np.empty((0, 3)),
            "target_uncertainty": {
                "unknown_surface_ratio": 1.0,
                "occluded_by": "clutter_00,clutter_01,clutter_02",
            },
            "active_view_search": {"exhausted": True},
            "environment_survey": {
                "likely_occluders": [
                    {"name": "clutter_02", "hypothesis_cells": 19},
                    {"name": "clutter_01", "hypothesis_cells": 11},
                    {"name": "clutter_00", "hypothesis_cells": 3},
                ]
            },
            "clutter": [
                SimpleNamespace(name="clutter_00"),
                SimpleNamespace(name="clutter_01"),
                SimpleNamespace(name="clutter_02"),
            ],
        }
        args = SimpleNamespace(min_target_points=80, max_unknown_surface_ratio=0.35)

        state = easy_runner.occluded_space_search_state(scan, args)

        self.assertTrue(state["reveal_required"])
        self.assertEqual(
            state["occluders"],
            ["clutter_02", "clutter_01", "clutter_00"],
        )

    def test_workspace_shadow_order_is_score_based_and_stable(self):
        """阴影排序按网格数降序，同分时才按名称稳定排序。"""

        scan = {
            "environment_survey": {
                "likely_occluders": [
                    {"name": "clutter_00", "hypothesis_cells": 2},
                    {"name": "clutter_02", "hypothesis_cells": 8},
                    {"name": "clutter_01", "hypothesis_cells": 8},
                ]
            }
        }

        self.assertEqual(
            easy_runner.workspace_shadow_occluder_order(scan),
            ["clutter_01", "clutter_02", "clutter_00"],
        )

    def test_workspace_view_blocker_is_added_after_shadow_rank(self):
        """视角通道障碍应进入清障队列，但不伪造目标阴影分数。"""

        scan = {
            "environment_survey": {
                "likely_occluders": [
                    {"name": "clutter_00", "hypothesis_cells": 7},
                ],
                "view_blockers": ["clutter_02"],
            }
        }

        self.assertEqual(
            easy_runner.workspace_shadow_occluder_order(scan),
            ["clutter_00", "clutter_02"],
        )

    def test_located_target_hands_direct_blocker_to_search_clear(self):
        """目标已定位但未就绪时，应先清理当前直接阻挡物。"""

        scan = {
            "target_points": np.ones((133, 3), dtype=float),
            "grasp_blockers": [SimpleNamespace(name="clutter_00")],
            "likely_occluders": [],
            "environment_survey": {
                "likely_occluders": [
                    {"name": "clutter_02", "hypothesis_cells": 12},
                ]
            },
        }
        args = SimpleNamespace(min_target_points=80)
        self.assertEqual(
            easy_runner.search_clear_occluder_order(scan, args),
            ["clutter_00", "clutter_02"],
        )

    def test_verified_scan_return_route_requires_current_terminal_and_home_end(self):
        """只有当前仍在扫描终点时，才可倒序复用已验证路线。"""

        home = np.zeros(6, dtype=float)
        middle = np.full(6, 0.2, dtype=float)
        terminal = np.full(6, 0.4, dtype=float)
        scan = {
            "verified_scan_terminal_qpose": terminal,
            "verified_scan_return_qposes": (middle, home),
        }
        route = easy_runner.verified_scan_return_route(scan, terminal, home)
        self.assertEqual(len(route), 2)
        np.testing.assert_allclose(route[0], middle)
        np.testing.assert_allclose(route[1], home)
        self.assertEqual(
            easy_runner.verified_scan_return_route(
                scan,
                terminal + 0.03,
                home,
            ),
            (),
        )

    def test_verified_scan_start_anchor_requires_current_terminal(self):
        """清障锚点只能复用机器人当前仍停留的成功扫描终点。"""

        terminal = np.full(6, 0.4, dtype=float)
        scan = {"verified_scan_terminal_qpose": terminal}
        np.testing.assert_allclose(
            easy_runner.verified_scan_start_anchor(scan, terminal),
            terminal,
        )
        self.assertIsNone(
            easy_runner.verified_scan_start_anchor(scan, terminal + 0.03)
        )

    def test_hidden_target_clear_requires_home_anchor(self):
        """目标仍隐藏时，观察相机姿态不得直接成为推动起点。"""

        terminal = np.array([0.1, -0.7, 0.5, 0.6, 0.2, 0.5])
        scan = {"verified_scan_terminal_qpose": terminal.copy()}

        anchor, mode = easy_runner.select_local_clear_start_anchor(
            scan,
            terminal,
            target_workspace_anchored=False,
        )

        self.assertIsNone(anchor)
        self.assertEqual("home_target_reveal", mode)

    def test_located_target_clear_requires_home_anchor(self):
        """目标已定位时，扫描姿态仍不能直接成为推动起点。"""

        terminal = np.array([0.1, -0.7, 0.5, 0.6, 0.2, 0.5])
        scan = {"verified_scan_terminal_qpose": terminal.copy()}

        anchor, mode = easy_runner.select_local_clear_start_anchor(
            scan,
            terminal,
            target_workspace_anchored=True,
        )

        self.assertIsNone(anchor)
        self.assertEqual("home_target_workspace", mode)

    def test_push_return_anchor_prefers_plan_and_falls_back_to_home(self):
        """执行器应返回计划锚点；无效锚点必须显式回退 HOME。"""

        model = SimpleNamespace(
            jnt_range=np.tile(np.array([[-1.0, 1.0]], dtype=float), (6, 1))
        )
        plan = SimpleNamespace(
            start_anchor_qpose=np.array([0.2, -0.3, 0.4, 0.5, -0.6, 0.7]),
            start_anchor_mode="verified_scan_anchor",
        )
        anchor, mode = push_plan_executor.resolve_push_return_anchor(model, plan)
        np.testing.assert_allclose(anchor, plan.start_anchor_qpose)
        self.assertEqual("verified_scan_anchor", mode)

        invalid = SimpleNamespace(start_anchor_qpose=np.array([np.nan] * 6))
        fallback, fallback_mode = push_plan_executor.resolve_push_return_anchor(
            model,
            invalid,
        )
        np.testing.assert_allclose(fallback, eval_shapes.HOME)
        self.assertEqual("home_fallback_invalid_anchor", fallback_mode)

    def test_search_exploration_memory_prefers_unprocessed_occluders(self):
        """推动过一个障碍后，应先探索当前列表中尚未处理的障碍。"""

        observed = ["clutter_00", "clutter_01", "clutter_02"]
        prioritized = clear_action_coordinator.rank_search_occluders(
            observed,
            {"clutter_00": 1},
        )
        self.assertEqual(
            prioritized,
            ["clutter_01", "clutter_02", "clutter_00"],
        )

    def test_search_exploration_memory_eventually_allows_revisit(self):
        """所有当前障碍处理次数相同时，应恢复最新观测顺序。"""

        observed = ["clutter_02", "clutter_00", "clutter_01", "clutter_02"]
        prioritized = clear_action_coordinator.rank_search_occluders(
            observed,
            {
                "clutter_00": 1,
                "clutter_01": 1,
                "clutter_02": 1,
                "stale_blocker": 0,
            },
        )
        self.assertEqual(
            prioritized,
            ["clutter_02", "clutter_00", "clutter_01"],
        )

    def test_search_clear_diagnostic_override_only_reorders_observed_blocker(self):
        """定向诊断只能提前已观测障碍，不得凭空插入仿真真值名称。"""

        observed = ["clutter_00", "clutter_01", "clutter_02"]
        forced = clear_action_coordinator.rank_search_occluders(
            observed,
            {"clutter_00": 0, "clutter_01": 1},
            "clutter_01",
        )
        unseen = clear_action_coordinator.rank_search_occluders(
            observed,
            {},
            "clutter_99",
        )
        self.assertEqual(forced[0], "clutter_01")
        self.assertEqual(unseen, observed)

    def test_zero_motion_cooldown_prefers_other_blockers_then_stops_retry(self):
        """零位移恢复先换障碍，两次预算用完后不得第三次空推。"""

        ordered = ["clutter_00", "clutter_01", "clutter_02"]
        self.assertEqual(
            easy_runner.available_clear_blockers(
                ordered,
                {"clutter_00"},
                zero_motion_recoveries=1,
                recovery_budget=2,
            ),
            ["clutter_01", "clutter_02", "clutter_00"],
        )
        self.assertEqual(
            easy_runner.available_clear_blockers(
                ordered,
                {"clutter_00", "clutter_01"},
                zero_motion_recoveries=2,
                recovery_budget=2,
            ),
            ["clutter_02"],
        )
        self.assertEqual(
            easy_runner.available_clear_blockers(
                ["clutter_00"],
                {"clutter_00"},
                zero_motion_recoveries=2,
                recovery_budget=2,
            ),
            [],
        )

    def test_reveal_search_honours_relocation_preference(self):
        """多遮挡搜索不得用强制先推覆盖稳定搬移建议。"""

        blocker_0 = SimpleNamespace(name="clutter_00", occupancy=None)
        blocker_1 = SimpleNamespace(name="clutter_01", occupancy=None)
        assessment = SimpleNamespace(
            preferred_action="relocate",
            fallback_action=None,
            to_log=lambda: {"preferred": "relocate"},
        )
        scan = {
            "target_points": np.ones((153, 3)),
            "space_search": {"reveal_required": True},
            "likely_occluders": ["clutter_01", "clutter_00"],
            "clutter": [blocker_0, blocker_1],
            "grasp_blockers": [blocker_0, blocker_1],
        }
        args = SimpleNamespace()
        with (
            patch.object(
                blocker_action_policy,
                "rank_blocker_actions",
                return_value=[(blocker_0, assessment), (blocker_1, assessment)],
            ),
            patch.object(
                easy_runner,
                "hidden_target_conservative_push_readiness",
                return_value=(False, "not_needed"),
            ),
            patch.object(
                easy_runner,
                "execute_local_clear",
                return_value=(True, {"blocker": "clutter_01", "pushes": []}),
            ) as clear_mock,
            patch.object(
                easy_runner,
                "execute_blocker_relocation",
                return_value=(
                    True,
                    {
                        "blocker": "clutter_00",
                        "placement_center": np.array([0.18, 0.18, 0.08]),
                        "relocations": [],
                    },
                ),
            ) as relocation_mock,
        ):
            acted, result = easy_runner.execute_size_aware_clear(
                object(),
                object(),
                object(),
                scan,
                args,
                graspnet_class=object(),
                preferred_blocker_names=["clutter_01", "clutter_00"],
                prefer_push=True,
            )

        self.assertTrue(acted)
        self.assertEqual(result["kind"], "search_relocation")
        self.assertEqual(result["blocker"], "clutter_00")
        clear_mock.assert_not_called()
        self.assertEqual(
            relocation_mock.call_args.kwargs["preferred_blocker_names"],
            ["clutter_00"],
        )

    def test_uncertain_first_blocker_does_not_hide_clearable_second_blocker(self):
        """首选障碍不确定时，应继续检查后续可安全规划的障碍。"""

        uncertain = SimpleNamespace(name="clutter_00", uncertain=True)
        confident = SimpleNamespace(name="clutter_01", uncertain=False)
        first = SimpleNamespace(name="clutter_00", occupancy=uncertain)
        second = SimpleNamespace(name="clutter_01", occupancy=confident)
        first_assessment = SimpleNamespace(to_log=lambda: {"support_ratio": 0.3})
        second_assessment = SimpleNamespace(to_log=lambda: {"support_ratio": 0.9})
        with patch.object(
            easy_runner,
            "hidden_target_conservative_push_readiness",
            side_effect=[
                (False, "raw_support_ratio_too_small"),
                (False, "not_needed"),
            ],
        ):
            candidates, rejected = easy_runner.clearable_blocker_candidates(
                {"target_points": np.empty((0, 3))},
                [(first, first_assessment), (second, second_assessment)],
            )

        self.assertEqual(len(candidates), 1)
        self.assertIs(candidates[0][0], second)
        self.assertEqual([item["blocker"] for item in rejected], ["clutter_00"])

    def test_clear_executor_receives_only_the_gate_approved_blocker(self):
        """清障执行器不得重新收到已被策略层拒绝的不确定障碍。"""

        first = SimpleNamespace(
            name="clutter_00",
            occupancy=SimpleNamespace(uncertain=True),
        )
        second = SimpleNamespace(
            name="clutter_01",
            occupancy=SimpleNamespace(uncertain=False),
        )
        assessment = SimpleNamespace(
            preferred_action="push",
            fallback_action=None,
            to_log=lambda: {"support_ratio": 0.7},
        )
        scan = {
            "target_points": np.empty((0, 3)),
            "space_search": {"reveal_required": True},
            "likely_occluders": ["clutter_00", "clutter_01"],
            "clutter": [first, second],
            "grasp_blockers": [],
        }
        with (
            patch.object(
                blocker_action_policy,
                "rank_blocker_actions",
                return_value=[(first, assessment), (second, assessment)],
            ),
            patch.object(
                easy_runner,
                "hidden_target_conservative_push_readiness",
                side_effect=[
                    (False, "raw_support_ratio_too_small"),
                    (False, "not_needed"),
                ],
            ),
            patch.object(
                easy_runner,
                "execute_local_clear",
                return_value=(True, {"blocker": "clutter_01", "pushes": []}),
            ) as clear_mock,
        ):
            acted, result = easy_runner.execute_size_aware_clear(
                object(),
                object(),
                object(),
                scan,
                SimpleNamespace(),
            )

        self.assertTrue(acted)
        self.assertEqual(result["blocker"], "clutter_01")
        self.assertEqual(
            clear_mock.call_args.kwargs["preferred_blocker_names"],
            ["clutter_01"],
        )

    def test_planning_failure_tries_next_implicated_blocker(self):
        """首选障碍无可行动作时，应尝试下一相关障碍并交由外层重扫。"""

        first = SimpleNamespace(
            name="clutter_00",
            occupancy=SimpleNamespace(uncertain=False),
        )
        second = SimpleNamespace(
            name="clutter_01",
            occupancy=SimpleNamespace(uncertain=False),
        )
        assessment = SimpleNamespace(
            preferred_action="push",
            fallback_action=None,
            to_log=lambda: {"preferred": "push"},
        )
        scan = {
            "target_points": np.empty((0, 3)),
            "space_search": {"reveal_required": True},
            "likely_occluders": ["clutter_00", "clutter_01"],
            "clutter": [first, second],
            "grasp_blockers": [],
        }
        with (
            patch.object(
                blocker_action_policy,
                "rank_blocker_actions",
                return_value=[(first, assessment), (second, assessment)],
            ),
            patch.object(
                easy_runner,
                "hidden_target_conservative_push_readiness",
                return_value=(False, "not_needed"),
            ),
            patch.object(
                easy_runner,
                "execute_local_clear",
                side_effect=[
                    (False, {"reason": "local_clear_unavailable", "pushes": []}),
                    (True, {"blocker": "clutter_01", "pushes": [{"status": "ok"}]}),
                ],
            ) as clear_mock,
        ):
            acted, result = easy_runner.execute_size_aware_clear(
                object(),
                object(),
                object(),
                scan,
                SimpleNamespace(),
            )

        self.assertTrue(acted)
        self.assertEqual(result["blocker"], "clutter_01")
        self.assertEqual(result["kind"], "search_push")
        self.assertEqual(len(result["previous_blocker_failures"]), 1)
        self.assertEqual(
            [call.kwargs["preferred_blocker_names"] for call in clear_mock.call_args_list],
            [["clutter_00"], ["clutter_01"]],
        )

    def test_exhausted_refinement_checks_next_blocker_without_fake_completion(self):
        """Unavailable same-epoch refinement permits alternates, not unsafe reuse.

        同场景已尝试的补扫不能重复阻塞其他障碍，也不能伪装成补扫成功。
        """

        first = SimpleNamespace(name="clutter_00", occupancy=SimpleNamespace(uncertain=False))
        second = SimpleNamespace(name="clutter_01", occupancy=SimpleNamespace(uncertain=False))
        assessment = SimpleNamespace(
            preferred_action="push", fallback_action="relocate",
            to_log=lambda: {"preferred": "push"},
        )
        record = {
            "blocker": "clutter_00", "scene_epoch": 2, "requested": True,
            "performed": False, "after": {"sufficient": True},
            "reason": "no_safe_informative_refinement_view",
        }
        for label, record_updates, record_key, physical, second_acted in (
            ("exhausted", {}, "clutter_00", False, True),
            ("stale", {"scene_epoch": 1}, "clutter_00", False, True),
            ("not_requested", {"requested": False}, "clutter_00", False, True),
            ("other_blocker", {}, "clutter_01", False, True),
            ("physical_interruption", {}, "clutter_00", True, True),
            ("all_unavailable", {}, "clutter_00", False, False),
        ):
            with self.subTest(case=label):
                scan = {
                    "scene_epoch": 2, "target_points": np.empty((0, 3)),
                    "space_search": {"reveal_required": True},
                    "likely_occluders": [first.name, second.name],
                    "clutter": [first, second], "grasp_blockers": [],
                    "blocker_geometry_refinement_records": {
                        record_key: {**record, **record_updates},
                    },
                }
                first_result = {
                    "reason": "blocker_geometry_refinement_required",
                    "blocker": first.name,
                    "planning_diagnostics": {"clutter_00": {"reason": "low_margin"}},
                    "pushes": [{"status": "interrupted"}] if physical else [],
                }
                with (
                    patch.object(blocker_action_policy, "rank_blocker_actions",
                                 return_value=[(first, assessment), (second, assessment)]),
                    patch.object(easy_runner, "hidden_target_conservative_push_readiness",
                                 return_value=(False, "not_needed")),
                    patch.object(easy_runner, "execute_local_clear", side_effect=[
                        (False, first_result),
                        (second_acted, {"blocker": second.name,
                                        "reason": "ok" if second_acted else "local_clear_unavailable",
                                        "pushes": [{"status": "ok"}] if second_acted else []}),
                    ]) as clear_mock,
                    patch.object(easy_runner, "execute_blocker_relocation",
                                 return_value=(False, {"reason": "unavailable", "relocations": []})) as relocate,
                    patch.object(easy_runner.shape_runner, "print_stage"),
                ):
                    acted, result = easy_runner.execute_size_aware_clear(
                        object(), object(), object(), scan, SimpleNamespace(),
                        graspnet_class=object(),
                    )
                self.assertFalse(easy_runner.blocker_geometry_refinement_completed(scan, first.name))
                if label in {"exhausted", "all_unavailable"}:
                    self.assertEqual(acted, second_acted)
                    self.assertEqual(clear_mock.call_count, 2)
                    failures = result.get("previous_blocker_failures", result.get("planning_failures"))
                    self.assertEqual(failures[0]["reason"], "blocker_geometry_refinement_exhausted")
                    self.assertEqual(failures[0]["planning_diagnostics"], first_result["planning_diagnostics"])
                    self.assertEqual(result["blocker"], second.name if second_acted else first.name)
                    self.assertFalse(any(call.kwargs["preferred_blocker_names"] == [first.name]
                                         for call in relocate.call_args_list))
                    if not second_acted:
                        self.assertEqual(result["reason"], "clear_action_unavailable")
                else:
                    self.assertFalse(acted)
                    self.assertEqual(clear_mock.call_count, 1)
                    relocate.assert_not_called()
                    self.assertEqual(result["reason"],
                                     "clear_action_interrupted_without_safe_rescan" if physical
                                     else "blocker_geometry_refinement_required")

    def test_route_blocker_dependency_uses_only_structured_clutter_evidence(self):
        """前置清障只能由已观测障碍的结构化路线碰撞证据触发。"""

        result = {
            "planning_failures": [
                {
                    "planning_diagnostics": {
                        "clutter_02": {
                            "blocked_edges": {
                                "local_0": "direction_candidate_budget_exhausted",
                                "local_1": "clutter:clutter_00",
                                "local_2": "workspace_exit_unavailable",
                            },
                            "rejection_counts": {
                                "local_1": {"clutter:clutter_00": 8},
                                "local_2": {"clutter:unobserved": 99},
                            },
                        }
                    }
                }
            ]
        }

        self.assertEqual(
            easy_runner.clear_route_blocker_dependencies(
                result,
                ["clutter_02"],
                ["clutter_00", "clutter_01", "clutter_02"],
            ),
            ["clutter_00"],
        )

    def test_route_blocker_dependency_executes_at_most_one_physical_action(self):
        """主障碍纯规划失败后，可短推一个挡路障碍并交由外层重扫。"""

        blocker_0 = SimpleNamespace(name="clutter_00")
        blocker_2 = SimpleNamespace(name="clutter_02")
        primary_failure = {
            "reason": "clear_action_unavailable",
            "planning_failures": [
                {
                    "planning_diagnostics": {
                        "clutter_02": {
                            "blocked_edges": {"local_1": "clutter:clutter_00"},
                            "rejection_counts": {
                                "local_1": {"clutter:clutter_00": 4}
                            },
                        }
                    }
                }
            ],
            "pushes": [],
            "relocations": [],
        }
        dependency_success = {
            "reason": "local_clear_done",
            "kind": "push",
            "blocker": "clutter_00",
            "pushes": [{"status": "ok"}],
            "relocations": [],
        }
        scan = {
            "clutter": [blocker_0, blocker_2],
            "target_points": np.ones((700, 3)),
        }
        with (
            patch.object(easy_runner, "target_workspace_anchor_ready", return_value=True),
            patch.object(
                easy_runner,
                "_execute_size_aware_clear_once",
                side_effect=[(False, primary_failure), (True, dependency_success)],
            ) as execute_once,
        ):
            acted, result = easy_runner.execute_size_aware_clear(
                object(),
                object(),
                object(),
                scan,
                SimpleNamespace(),
                preferred_blocker_names=["clutter_02"],
                prefer_push=True,
            )

        self.assertTrue(acted)
        self.assertEqual(result["blocker"], "clutter_00")
        self.assertEqual(
            result["route_blocker_prerequisite"]["primary_blockers"],
            ["clutter_02"],
        )
        self.assertEqual(execute_once.call_count, 2)
        dependency_call = execute_once.call_args_list[1]
        self.assertEqual(
            dependency_call.kwargs["preferred_blocker_names"],
            ["clutter_00"],
        )
        self.assertEqual(
            dependency_call.args[3]["grasp_corridor_clear_request"],
            {
                "blocker": "clutter_00",
                "source": "clear_route_dependency",
            },
        )

    def test_route_blocker_dependency_never_replans_after_action_record(self):
        """主路径已产生动作记录时，不得继续使用过期点云规划前置动作。"""

        interrupted = {
            "reason": "push_interrupted",
            "pushes": [{"status": "contact_guard"}],
            "relocations": [],
        }
        with patch.object(
            easy_runner,
            "_execute_size_aware_clear_once",
            return_value=(False, interrupted),
        ) as execute_once:
            acted, result = easy_runner.execute_size_aware_clear(
                object(),
                object(),
                object(),
                {"clutter": []},
                SimpleNamespace(),
                preferred_blocker_names=["clutter_02"],
            )

        self.assertFalse(acted)
        self.assertIs(result, interrupted)
        execute_once.assert_called_once()

    def test_planning_failure_tries_geometry_sufficient_alternate(self):
        """首选规划失败后，应直接尝试几何充分的第二候选。"""

        first = SimpleNamespace(
            name="clutter_00",
            occupancy=SimpleNamespace(uncertain=False),
        )
        second = SimpleNamespace(
            name="clutter_01",
            occupancy=SimpleNamespace(uncertain=False),
        )
        assessment = SimpleNamespace(
            preferred_action="push",
            fallback_action=None,
            to_log=lambda: {"preferred": "push"},
        )
        scan = {
            "target_points": np.empty((0, 3)),
            "space_search": {"reveal_required": True},
            "likely_occluders": ["clutter_00", "clutter_01"],
            "clutter": [first, second],
            "grasp_blockers": [],
            "_raw_view_outputs": [object()],
        }
        with (
            patch.object(
                blocker_action_policy,
                "rank_blocker_actions",
                return_value=[(first, assessment), (second, assessment)],
            ),
            patch.object(
                easy_runner,
                "hidden_target_conservative_push_readiness",
                return_value=(False, "not_needed"),
            ),
            patch.object(
                active_view_planning,
                "blocker_geometry_evidence",
                return_value={"available": True, "sufficient": True},
            ),
            patch.object(
                easy_runner,
                "execute_local_clear",
                return_value=(
                    False,
                    {"reason": "local_clear_unavailable", "pushes": []},
                ),
            ) as clear_mock,
        ):
            acted, result = easy_runner.execute_size_aware_clear(
                object(),
                object(),
                object(),
                scan,
                SimpleNamespace(),
            )

        self.assertFalse(acted)
        self.assertEqual(result["reason"], "clear_action_unavailable")
        self.assertEqual(clear_mock.call_count, 2)
        self.assertEqual(
            [
                call.kwargs["preferred_blocker_names"]
                for call in clear_mock.call_args_list
            ],
            [["clutter_00"], ["clutter_01"]],
        )

    def test_failed_execution_does_not_plan_another_blocker_from_stale_scan(self):
        """执行器已启动但未安全回撤重扫时，不得继续使用旧点云。"""

        first = SimpleNamespace(
            name="clutter_00",
            occupancy=SimpleNamespace(uncertain=False),
        )
        second = SimpleNamespace(
            name="clutter_01",
            occupancy=SimpleNamespace(uncertain=False),
        )
        assessment = SimpleNamespace(
            preferred_action="push",
            fallback_action=None,
            to_log=lambda: {"preferred": "push"},
        )
        scan = {
            "target_points": np.empty((0, 3)),
            "space_search": {"reveal_required": True},
            "likely_occluders": ["clutter_00", "clutter_01"],
            "clutter": [first, second],
            "grasp_blockers": [],
        }
        with (
            patch.object(
                blocker_action_policy,
                "rank_blocker_actions",
                return_value=[(first, assessment), (second, assessment)],
            ),
            patch.object(
                easy_runner,
                "hidden_target_conservative_push_readiness",
                return_value=(False, "not_needed"),
            ),
            patch.object(
                easy_runner,
                "execute_local_clear",
                return_value=(
                    False,
                    {
                        "reason": "push_guard_abort",
                        "pushes": [{"status": "guard_abort"}],
                    },
                ),
            ) as clear_mock,
        ):
            acted, result = easy_runner.execute_size_aware_clear(
                object(),
                object(),
                object(),
                scan,
                SimpleNamespace(),
            )

        self.assertFalse(acted)
        self.assertEqual(
            result["reason"],
            "clear_action_interrupted_without_safe_rescan",
        )
        clear_mock.assert_called_once()

    def test_offline_zero_distance_does_not_authorize_stale_scan_reuse(self):
        """仿真离线位移即使为零，也不得授权在线规划复用旧点云。"""

        first = SimpleNamespace(
            name="clutter_00",
            occupancy=SimpleNamespace(uncertain=False),
        )
        second = SimpleNamespace(
            name="clutter_01",
            occupancy=SimpleNamespace(uncertain=False),
        )
        assessment = SimpleNamespace(
            preferred_action="push",
            fallback_action=None,
            to_log=lambda: {"preferred": "push"},
        )
        scan = {
            "target_points": np.empty((0, 3)),
            "space_search": {"reveal_required": True},
            "likely_occluders": ["clutter_00", "clutter_01"],
            "clutter": [first, second],
            "grasp_blockers": [],
        }
        with (
            patch.object(
                blocker_action_policy,
                "rank_blocker_actions",
                return_value=[(first, assessment), (second, assessment)],
            ),
            patch.object(
                easy_runner,
                "hidden_target_conservative_push_readiness",
                return_value=(False, "not_needed"),
            ),
            patch.object(
                easy_runner,
                "execute_local_clear",
                side_effect=[
                    (
                        False,
                        {
                            "reason": "ik_unreachable",
                            "pushes": [{"actual_push_distance": 0.0}],
                        },
                    ),
                    (True, {"blocker": "clutter_01", "pushes": [{"status": "ok"}]}),
                ],
            ) as clear_mock,
        ):
            acted, result = easy_runner.execute_size_aware_clear(
                object(),
                object(),
                object(),
                scan,
                SimpleNamespace(),
            )

        self.assertFalse(acted)
        self.assertEqual(
            result["reason"],
            "clear_action_interrupted_without_safe_rescan",
        )
        clear_mock.assert_called_once()

    def test_conservative_raw_bounds_can_recover_underestimated_obb_support(self):
        """普查后可用 raw bounds 修正 OBB 窄边导致的误拒绝。"""

        points = box_points([0.26, 0.0, 0.10], [0.026, 0.042, 0.05], count=900, seed=46)
        occupancy = build_occupancy(
            "clutter_00",
            points,
            source_views=("env_left", "env_right", "env_high"),
            view_centers=np.array([[0.20, 0.0, 0.10], [0.32, 0.0, 0.10], [0.26, 0.08, 0.10]]),
            center_spread_limit=0.015,
        )
        # Emulate a partial-surface PCA fit whose narrow OBB side falls below
        # the stability threshold while the raw multi-view footprint remains broad.
        occupancy = dataclasses.replace(occupancy, obb_half_xy=np.array([0.018, 0.040]))
        assessment = blocker_action_policy.assess_blocker_action(occupancy)
        self.assertFalse(assessment.push_stable)
        stable, metrics = blocker_action_policy.conservative_raw_push_stability(occupancy)
        self.assertTrue(stable)
        self.assertGreaterEqual(metrics["support_ratio"], cfg.BLOCKER_PUSH_STABILITY_MIN)

    def test_target_workspace_lists_only_observed_intruders(self):
        target = box_points([0.20, 0.0, 0.075], [0.012, 0.012, 0.012], seed=31)
        near_occupancy = build_occupancy(
            "clutter_near",
            box_points([0.25, 0.0, 0.080], [0.020, 0.020, 0.025], seed=32),
        )
        far_occupancy = build_occupancy(
            "clutter_far",
            box_points([0.31, 0.0, 0.080], [0.012, 0.012, 0.025], seed=33),
        )

        def as_blocker(occupancy):
            return ClutterAABB(
                name=occupancy.name,
                geom_id=0,
                points=occupancy.voxel_points,
                mins=occupancy.robust_mins,
                maxs=occupancy.robust_maxs,
                occupancy=occupancy,
            )

        intruders = push_clearance.target_workspace_blockers(
            target,
            [as_blocker(far_occupancy), as_blocker(near_occupancy)],
            radius=0.060,
        )
        self.assertEqual([item.name for item, _ in intruders], ["clutter_near"])
        self.assertLess(intruders[0][1], 0.060)

    def test_workspace_exit_distance_is_geometry_derived_and_directional(self):
        target = box_points([0.20, 0.0, 0.075], [0.012, 0.012, 0.012], seed=34)
        occupancy = build_occupancy(
            "clutter_00",
            box_points([0.25, 0.0, 0.080], [0.020, 0.020, 0.025], seed=35),
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        center = push_clearance.target_workspace_center(target)
        required = push_clearance.required_workspace_exit_distance(
            blocker,
            center,
            np.array([1.0, 0.0]),
            radius=0.060,
        )
        self.assertIsNotNone(required)
        self.assertGreater(required, 0.015)
        self.assertLess(required, 0.050)
        self.assertAlmostEqual(
            push_clearance.blocker_workspace_distance(
                blocker,
                center,
                np.array([required, 0.0]),
            ),
            0.060,
            delta=2e-5,
        )
        self.assertIsNone(
            push_clearance.required_workspace_exit_distance(
                blocker,
                center,
                np.array([-1.0, 0.0]),
                radius=0.060,
            )
        )

    def test_workspace_exit_distance_changes_with_relative_geometry(self):
        target = box_points([0.20, 0.0, 0.075], [0.012, 0.012, 0.012], seed=36)
        center = push_clearance.target_workspace_center(target)

        def required_for(blocker_x, seed):
            occupancy = build_occupancy(
                f"clutter_{seed}",
                box_points([blocker_x, 0.0, 0.080], [0.020, 0.020, 0.025], seed=seed),
            )
            blocker = ClutterAABB(
                name=occupancy.name,
                geom_id=0,
                points=occupancy.voxel_points,
                mins=occupancy.robust_mins,
                maxs=occupancy.robust_maxs,
                occupancy=occupancy,
            )
            return push_clearance.required_workspace_exit_distance(
                blocker,
                center,
                np.array([1.0, 0.0]),
                radius=0.060,
            )

        closer_required = required_for(0.24, 37)
        farther_required = required_for(0.25, 38)
        self.assertIsNotNone(closer_required)
        self.assertIsNotNone(farther_required)
        self.assertGreater(closer_required, farther_required + 0.006)

    def test_workspace_exit_allows_safe_lateral_pass_before_moving_away(self):
        """先从目标侧面经过再远离时，应由连续 OBB 扫掠决定可行性。"""

        target_min = np.array([0.283899, -0.005796, 0.050000])
        target_max = np.array([0.307899, 0.018204, 0.075000])
        target_center = 0.5 * (target_min + target_max)
        blocker = ClutterAABB(
            name="clutter_02",
            geom_id=2,
            points=np.empty((0, 3)),
            mins=np.array([0.244752, -0.011291, 0.050000]),
            maxs=np.array([0.280898, 0.033893, 0.147442]),
        )
        diagnostics: dict[str, object] = {}

        required = push_clearance.required_workspace_exit_distance(
            blocker,
            target_center,
            np.array([0.0, -1.0]),
            radius=0.060,
            target_bounds=(target_min, target_max),
            diagnostics=diagnostics,
        )

        self.assertIsNotNone(required)
        self.assertGreater(required, 0.080)
        self.assertEqual("workspace_exit_found", diagnostics["reason"])
        self.assertFalse(diagnostics["target_swept_obb_collision"])

    def test_workspace_exit_rejects_direction_whose_obb_sweep_hits_target(self):
        """终点虽可退出，但中途穿过目标的方向必须拒绝。"""

        target_min = np.array([0.283899, -0.005796, 0.050000])
        target_max = np.array([0.307899, 0.018204, 0.075000])
        target_center = 0.5 * (target_min + target_max)
        blocker = ClutterAABB(
            name="clutter_02",
            geom_id=2,
            points=np.empty((0, 3)),
            # Only 0.5 mm nominal X clearance remains; the configured 1 mm
            # target geometry margin therefore makes the lateral pass unsafe.
            # X 向名义净空只剩 0.5 mm，小于 1 mm 目标几何余量。
            mins=np.array([0.247253, -0.011291, 0.050000]),
            maxs=np.array([0.283399, 0.033893, 0.147442]),
        )
        diagnostics: dict[str, object] = {}

        required = push_clearance.required_workspace_exit_distance(
            blocker,
            target_center,
            np.array([0.0, -1.0]),
            radius=0.060,
            target_bounds=(target_min, target_max),
            diagnostics=diagnostics,
        )

        self.assertIsNone(required)
        self.assertEqual("target_swept_obb_collision", diagnostics["reason"])
        self.assertTrue(diagnostics["target_swept_obb_collision"])

    def test_group_workspace_exit_allows_guarded_lateral_pass(self):
        """整组可横向经过目标，但不得侵入最小目标间隙。"""

        higher = ClutterAABB(
            "clutter_00",
            0,
            np.empty((0, 3)),
            np.array([0.24, 0.005, cfg.PLAT_TOP]),
            np.array([0.28, 0.060, 0.150]),
        )
        lower = ClutterAABB(
            "clutter_01",
            1,
            np.empty((0, 3)),
            np.array([0.24, -0.060, cfg.PLAT_TOP]),
            np.array([0.28, -0.010, 0.145]),
        )
        target_center = np.array([0.30, 0.0, 0.065])
        required = push_clearance.required_group_workspace_exit_distance(
            [higher, lower], target_center, np.array([0.0, -1.0]), 0.060
        )
        self.assertIsNotNone(required)
        self.assertGreater(required, 0.10)
        self.assertGreater(required, cfg.ADJACENT_GROUP_PUSH_MAX_SEGMENT)

        unsafe_higher = dataclasses.replace(
            higher,
            maxs=np.array([0.298, 0.060, 0.150]),
        )
        self.assertIsNone(
            push_clearance.required_group_workspace_exit_distance(
                [unsafe_higher, lower], target_center, np.array([0.0, -1.0]), 0.060
            )
        )

    def test_root_group_long_stroke_uses_guarded_mechanical_ceiling(self):
        """根部宽面整组推动可使用长行程安全上限，而非固定 50 mm 指令。"""

        with (
            patch.object(cfg, "ADJACENT_GROUP_PUSH_MAX_SEGMENT", 0.050),
            patch.object(cfg, "ADJACENT_GROUP_PUSH_LONG_STROKE_ENABLED", True),
            patch.object(cfg, "ADJACENT_GROUP_PUSH_LONG_STROKE_MAX", 0.130),
        ):
            self.assertAlmostEqual(
                push_clearance.adjacent_group_push_distance_limit(
                    2,
                    "fixed_root",
                ),
                0.130,
            )
            self.assertAlmostEqual(
                push_clearance.adjacent_group_push_distance_limit(
                    2,
                    "fixed_pad",
                ),
                0.050,
            )

    def test_disabling_long_stroke_restores_legacy_group_cap(self):
        """关闭特性开关必须完整恢复旧的 50 mm 整组分段上限。"""

        with (
            patch.object(cfg, "ADJACENT_GROUP_PUSH_MAX_SEGMENT", 0.050),
            patch.object(cfg, "ADJACENT_GROUP_PUSH_LONG_STROKE_ENABLED", False),
            patch.object(cfg, "ADJACENT_GROUP_PUSH_LONG_STROKE_MAX", 0.130),
        ):
            self.assertAlmostEqual(
                push_clearance.adjacent_group_push_distance_limit(
                    2,
                    "fixed_root",
                ),
                0.050,
            )

    def test_long_root_push_increases_full_path_geometry_samples(self):
        """约 113 mm 的根部直推必须按 4 mm 步长加密整段碰撞检查。"""

        with (
            patch.object(cfg, "CLUTTER_PUSH_GEOMETRY_SAMPLES", 7),
            patch.object(cfg, "ADJACENT_GROUP_PUSH_MAX_SEGMENT", 0.050),
            patch.object(cfg, "ADJACENT_GROUP_PUSH_LONG_STROKE_ENABLED", True),
            patch.object(
                cfg,
                "ADJACENT_GROUP_PUSH_LONG_STROKE_SAMPLE_STEP",
                0.004,
            ),
        ):
            samples = push_clearance.planned_push_geometry_samples(
                0.113,
                2,
                "fixed_root",
            )
            self.assertEqual(samples, 30)
            self.assertEqual(
                push_clearance._planned_push_segment_count(
                    0.113,
                    2,
                    "fixed_root",
                ),
                5,
            )
            self.assertEqual(
                push_clearance._push_geometry_samples_per_segment(
                    0.113,
                    2,
                    "fixed_root",
                ),
                7,
            )
            self.assertEqual(
                push_clearance.planned_push_geometry_samples(
                    0.050,
                    2,
                    "fixed_root",
                ),
                7,
            )

    def test_single_root_long_stroke_uses_straight_cartesian_subsegments(self):
        """单障碍 80 mm 爪根推动也必须分段，避免关节插值形成弧线。"""

        with (
            patch.object(cfg, "CLUTTER_PUSH_SINGLE_ROOT_LONG_STROKE_ENABLED", True),
            patch.object(cfg, "CLUTTER_PUSH_SINGLE_ROOT_LONG_STROKE_THRESHOLD", 0.050),
            patch.object(cfg, "CLUTTER_PUSH_SINGLE_ROOT_LONG_STROKE_WAYPOINT_STEP", 0.025),
            patch.object(cfg, "CLUTTER_PUSH_SINGLE_ROOT_LONG_STROKE_SAMPLE_STEP", 0.004),
        ):
            self.assertEqual(
                push_clearance._planned_push_segment_count(
                    0.080,
                    1,
                    "fixed_root",
                ),
                4,
            )
            self.assertEqual(
                push_clearance.planned_push_geometry_samples(
                    0.080,
                    1,
                    "fixed_root",
                ),
                21,
            )
        with patch.object(
            cfg,
            "CLUTTER_PUSH_SINGLE_ROOT_LONG_STROKE_ENABLED",
            False,
        ):
            self.assertEqual(
                push_clearance._planned_push_segment_count(
                    0.080,
                    1,
                    "fixed_root",
                ),
                1,
            )

    def test_only_endpoint_unload_uses_the_12mm_ik_gate(self):
        """卸力可用 12 mm 门限，受力接触和推动仍严格限制为 10 mm。"""

        accepted, decision_error, _ = push_clearance.push_waypoint_errors_acceptable(
            (0.001, 0.002, 0.003, 0.004),
            "position_only",
            endpoint_unload_errors=(0.011,),
        )
        self.assertTrue(accepted)
        self.assertAlmostEqual(decision_error, 0.011)
        rejected, _, _ = push_clearance.push_waypoint_errors_acceptable(
            (0.001, 0.002, 0.011, 0.004),
            "position_only",
            endpoint_unload_errors=(0.005,),
        )
        self.assertFalse(rejected)
        self.assertEqual(cfg.CLUTTER_PUSH_IK_MAX_ERR, 0.010)
        self.assertEqual(cfg.CLUTTER_PUSH_ENDPOINT_UNLOAD_IK_MAX_ERR, 0.012)

    def test_adjacent_group_direction_cone_keeps_force_transmissive(self):
        """稳定优先模式只允许沿两障碍中心传力线直推。"""

        transfer = np.array([0.0, -1.0])
        directions = push_clearance.adjacent_group_direction_candidates(transfer)
        self.assertEqual(len(directions), 1)
        np.testing.assert_allclose(directions[0], transfer, atol=1e-9)
        self.assertGreaterEqual(
            float(directions[0] @ transfer),
            cfg.ADJACENT_GROUP_PUSH_MIN_DIRECTION_COS,
        )

    def test_removed_vertical_dual_tip_path_cannot_return(self):
        """5-DOF SO-101 不得重新引入不可实现的竖直双爪尖控制分支。"""

        sources = "\n".join(
            (
                inspect.getsource(cfg),
                inspect.getsource(push_clearance.plan_local_clear_push),
                inspect.getsource(push_clearance.solve_push_waypoints),
                inspect.getsource(push_clearance.execute_push_plan),
            )
        )
        for obsolete_symbol in (
            "dual_tip",
            "vertical_tip_pair",
            "center_pads",
            "ADJACENT_GROUP_DUAL_TIP",
        ):
            self.assertNotIn(obsolete_symbol, sources)

    def test_group_push_uses_low_impulse_control_profile(self):
        """整组推动应采用小步进和独立的可观测努力量残差门限。"""

        self.assertLessEqual(cfg.ADJACENT_GROUP_PUSH_START_ADVANCE, 0.02)
        self.assertLessEqual(cfg.ADJACENT_GROUP_PUSH_CONTACT_ADVANCE, 0.01)
        self.assertLess(cfg.ADJACENT_GROUP_PUSH_MIN_ADVANCE, 0.01)
        self.assertLess(
            cfg.ADJACENT_GROUP_PUSH_EFFORT_ABORT_RESIDUAL,
            cfg.CLUTTER_PUSH_EFFORT_ABORT_RESIDUAL,
        )

    def test_root_push_declares_both_broad_roots_as_contact_assembly(self):
        """五自由度直推应允许任一宽爪根确认同一障碍的计划接触。"""

        self.assertTrue(cfg.CLUTTER_PUSH_ROOT_CONTACT_ASSEMBLY)

    def test_single_push_unloads_before_strict_retreat(self):
        """单障碍推动后不得从末端姿态直接返回 HOME。"""

        source = inspect.getsource(push_plan_executor._execute_push_plan_impl)
        self.assertIn("endpoint_local_unload = bool(endpoint_unload_waypoints)", source)
        self.assertIn("unload_path,", source)
        self.assertIn("unload = run_group_push_unload", source)
        self.assertIn('"endpoint_local"', source)
        self.assertIn("guard_geom_ids=guard_ids", source)
        self.assertIn('"retreat_status"', source)
        self.assertIn('"retreat_offline_safety_contacts"', source)
        self.assertIn('"retreat_shallow_target_contact_allowed"', source)
        self.assertIn('"retreat_shallow_target_contact_tolerance"', source)
        self.assertIn('"retreat_motion_envelope_enforced"', source)
        self.assertIn("unload_force_threshold = float(", source)
        self.assertIn("else cfg.CLUTTER_FORCE_ABORT_THRESH", source)
        self.assertIn(
            "force_abort_threshold=unload_force_threshold",
            source,
        )
        self.assertIn(
            "cfg.CLUTTER_PUSH_EFFORT_ABORT_RESIDUAL",
            source,
        )
        self.assertIn("allow_shallow_target_contact=False", source)
        self.assertIn("enforce_recovery_motion_envelope=True", source)
        self.assertIn("UNPLANNED_CONTACT_SHALLOW_TOLERANCE", source)
        self.assertIn("record_tolerated_contacts=(", source)
        self.assertIn("allow_shallow_target_contact", source)
        self.assertIn("or allow_shallow_selected_blocker_contact", source)

        controller_source = inspect.getsource(push_path_controller.run_joint_path)
        self.assertEqual(controller_source.count("def contact_guard_abort()"), 1)
        self.assertNotIn("early_stop_threshold_reached", controller_source)
        self.assertNotIn("unplanned_contact_displacement_3mm", controller_source)
        self.assertNotIn("unplanned_contact_displacement_5mm", controller_source)

    def test_unplanned_object_displacement_is_offline_audit_only(self):
        """Object truth may reject final acceptance, never stop online motion.

        物体真值位移只能否决最终离线验收，不得中止在线路径。
        """

        controller_source = inspect.getsource(
            push_path_controller.run_joint_path
        )
        executor_source = inspect.getsource(push_plan_executor._push_result)
        workflow_source = inspect.getsource(easy_runner.run)
        summary_source = inspect.getsource(
            push_clearance.PushExecutionTelemetry.contact_event_summary
        )

        self.assertNotIn("early_stop_threshold_reached", controller_source)
        self.assertNotIn("unplanned_contact_hard_failure", executor_source)
        self.assertIn('"audit_scope": "offline_only"', summary_source)
        self.assertIn(
            '"unplanned_contact_displacement_5mm_offline_audit"',
            workflow_source,
        )

    def test_unplanned_contact_audit_decodes_body_geom_labels(self):
        """Decode body:geom labels without losing target or finger identity.

        正确区分主体名与几何名，保留目标接触和两爪各自的离线位移记录。
        """

        for prefixed in (True, False):
            with self.subTest(prefixed=prefixed):
                model = Mock(geom_bodyid=np.array([1], dtype=int))
                model.geom.side_effect = lambda name: SimpleNamespace(
                    id={"target": 0}[name]
                )
                model.body.return_value = SimpleNamespace(name="target_body")
                data = SimpleNamespace(
                    time=1.0,
                    xpos=np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.05]]),
                )
                telemetry = object.__new__(push_execution.PushExecutionTelemetry)
                telemetry.model = model
                telemetry.data = data
                telemetry.unplanned_contact_events = []
                object_label = "target_body:target" if prefixed else "target"
                parts = ("fixed_finger_col", "moving_finger_col")
                labels = [
                    f"{object_label}<->{('gripper:' if prefixed else '')}{part}"
                    " dist=-0.0001"
                    for part in parts
                ]

                telemetry.record_unplanned_contacts(labels + labels[:1], "retreat")

                self.assertEqual(len(telemetry.unplanned_contact_events), 2)
                self.assertEqual(
                    [event["robot_part"] for event in telemetry.unplanned_contact_events],
                    list(parts),
                )
                data.xpos[1, 0] += 0.006
                telemetry.mark_contact_recovery(True)
                for event in telemetry.contact_event_summary():
                    self.assertEqual(event["object"], "target_body")
                    self.assertAlmostEqual(event["penetration_m"], 0.0001)
                    self.assertAlmostEqual(event["displacement_m"], 0.006)
                    self.assertTrue(event["hard_failure"])
                    self.assertEqual(event["audit_scope"], "offline_only")
                    self.assertEqual(event["recovery_result"], "safe_retreat_complete")

    def test_push_end_snapshot_separates_push_from_retreat_motion(self):
        """推动末端快照不得被后续回撤中的物体位移覆盖。"""

        class FakeModel:
            geom_bodyid = np.array([0], dtype=int)

            @staticmethod
            def site(_name):
                return SimpleNamespace(id=0)

        data = SimpleNamespace(
            xpos=np.array([[0.0, 0.0, 0.05]], dtype=float),
            site_xpos=np.array([[0.0, 0.0, 0.05]], dtype=float),
        )
        plan = SimpleNamespace(
            contact_site="fixed_root",
            direction=np.array([1.0, 0.0]),
            shove_distance=0.04,
            contact=np.array([0.0, 0.0, 0.05]),
            end=np.array([0.04, 0.0, 0.05]),
        )
        telemetry = push_clearance.PushExecutionTelemetry(
            FakeModel(), data, plan, 0
        )
        telemetry.begin_phase("push")
        data.xpos[0] = np.array([0.03, 0.002, 0.05])
        data.site_xpos[0] = np.array([0.04, 0.0, 0.05])
        telemetry.begin_phase("unload")

        data.xpos[0] = np.array([0.03, 0.20, -0.20])
        summary = telemetry.summary()
        self.assertAlmostEqual(summary["push_end_actual_push_distance"], 0.03)
        self.assertAlmostEqual(summary["push_end_lateral_drift"], 0.002)
        self.assertAlmostEqual(summary["push_end_vertical_drift"], 0.0)
        self.assertAlmostEqual(summary["lateral_drift"], 0.20)
        self.assertAlmostEqual(summary["vertical_drift"], -0.25)

    def test_body_tilt_audit_uses_initial_up_axis(self):
        """倾角审计应测量物体局部 Z 轴相对初始姿态的夹角。"""

        angle = np.deg2rad(25.0)
        rotation = np.array(
            [
                [np.cos(angle), 0.0, np.sin(angle)],
                [0.0, 1.0, 0.0],
                [-np.sin(angle), 0.0, np.cos(angle)],
            ],
            dtype=float,
        )
        data = SimpleNamespace(xmat=np.array([rotation.reshape(-1)]))
        self.assertAlmostEqual(
            push_clearance.body_tilt_deg(data, 0, np.array([0.0, 0.0, 1.0])),
            25.0,
        )

    def test_body_tilt_audit_supports_lightweight_test_data(self):
        """无 ``xmat`` 的轻量测试替身应安全返回零倾角。"""

        self.assertEqual(
            push_clearance.body_tilt_deg(SimpleNamespace(), 0),
            0.0,
        )

    def test_risky_clear_postcondition_allows_yaw_but_rejects_tip_or_off_table(self):
        """风险模式允许平面旋转，但倾倒或完整足迹离台必须失败。"""

        class Named:
            def __init__(self, name):
                self.name = name

        class FakeModel:
            nbody = 3
            ngeom = 2
            geom_bodyid = np.array([1, 2], dtype=int)
            geom_size = np.array(
                [[0.02, 0.02, 0.02], [0.03, 0.02, 0.04]],
                dtype=float,
            )

            @staticmethod
            def body(index):
                return Named(("world", "target_body", "clutter_00")[index])

        yaw = np.array(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=float,
        )
        data = SimpleNamespace(
            xmat=np.array([np.eye(3).reshape(-1), yaw.reshape(-1), np.eye(3).reshape(-1)]),
            xpos=np.array([[0.0, 0.0, 0.0], [0.20, 0.00, 0.07], [0.26, 0.00, 0.09]]),
            geom_xmat=np.array([yaw.reshape(-1), np.eye(3).reshape(-1)]),
            geom_xpos=np.array([[0.20, 0.00, 0.07], [0.26, 0.00, 0.09]]),
        )
        with (
            patch.object(cfg, "PLATFORM_X_RANGE", (0.10, 0.35)),
            patch.object(cfg, "PLATFORM_Y_RANGE", (-0.20, 0.20)),
            patch.object(cfg, "PLAT_TOP", 0.05),
        ):
            audit = push_plan_executor.risky_clear_postcondition_audit(
                FakeModel(), data
            )
            self.assertTrue(audit["passed"])
            self.assertAlmostEqual(
                audit["objects"]["target_body"]["tilt_deg"], 0.0
            )

            angle = np.deg2rad(60.0)
            tipped = np.array(
                [[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]],
                dtype=float,
            )
            data.xmat[2] = tipped.reshape(-1)
            data.geom_xmat[1] = tipped.reshape(-1)
            self.assertFalse(
                push_plan_executor.risky_clear_postcondition_audit(
                    FakeModel(), data
                )["passed"]
            )

            data.xmat[2] = np.eye(3).reshape(-1)
            data.geom_xmat[1] = np.eye(3).reshape(-1)
            data.geom_xpos[1, 0] = 0.34
            self.assertFalse(
                push_plan_executor.risky_clear_postcondition_audit(
                    FakeModel(), data
                )["passed"]
            )

    def test_startup_force_guard_only_applies_before_stable_sliding(self):
        """启动力守卫只拦截刚接触时的大力脉冲。"""

        self.assertTrue(
            push_clearance.startup_force_limit_exceeded(
                30.1,
                0.0005,
                enabled=True,
                force_limit=30.0,
                motion_window=0.003,
            )
        )
        self.assertFalse(
            push_clearance.startup_force_limit_exceeded(
                29.9,
                0.0005,
                enabled=True,
                force_limit=30.0,
                motion_window=0.003,
            )
        )
        self.assertFalse(
            push_clearance.startup_force_limit_exceeded(
                80.0,
                0.004,
                enabled=True,
                force_limit=30.0,
                motion_window=0.003,
            )
        )
        self.assertFalse(
            push_clearance.startup_force_limit_exceeded(
                80.0,
                0.0005,
                enabled=False,
                force_limit=30.0,
                motion_window=0.003,
            )
        )

    def test_push_trace_records_per_step_force_motion_and_tracking(self):
        """逐步诊断保留力、位移、速度、横漂和控制误差。"""

        class FakeModel:
            geom_bodyid = np.array([0], dtype=int)

            @staticmethod
            def site(_name):
                return SimpleNamespace(id=0)

        data = SimpleNamespace(
            time=0.0,
            xpos=np.array([[0.0, 0.0, 0.05]], dtype=float),
            site_xpos=np.array([[0.0, 0.0, 0.05]], dtype=float),
            qpos=np.zeros(6, dtype=float),
            ctrl=np.zeros(6, dtype=float),
        )
        plan = SimpleNamespace(
            contact_site="fixed_root",
            direction=np.array([1.0, 0.0]),
            shove_distance=0.04,
            contact=np.array([0.0, 0.0, 0.05]),
            end=np.array([0.04, 0.0, 0.05]),
        )
        telemetry = push_clearance.PushExecutionTelemetry(
            FakeModel(), data, plan, 0
        )
        telemetry.begin_phase("push")
        data.time = 0.001
        data.xpos[0] = np.array([0.0002, 0.0001, 0.05])
        data.site_xpos[0] = np.array([0.0001, 0.0, 0.05])
        data.ctrl[2] = 0.004
        telemetry.force = 12.5
        telemetry.force_peak = 12.5
        telemetry.effort_max = 0.8
        telemetry._record_trace_sample(telemetry.metrics())

        sample = telemetry.trace[-1]
        self.assertEqual(sample["phase"], "push")
        self.assertAlmostEqual(sample["force_n"], 12.5)
        self.assertAlmostEqual(sample["blocker_displacement_m"], 0.0002)
        self.assertAlmostEqual(sample["blocker_velocity_m_s"], 0.2)
        self.assertAlmostEqual(sample["lateral_drift_m"], 0.0001)
        self.assertAlmostEqual(sample["lateral_velocity_m_s"], 0.1)
        self.assertAlmostEqual(sample["pusher_velocity_m_s"], 0.1)
        self.assertAlmostEqual(sample["control_tracking_error_rad"], 0.004)

    def test_object_motion_envelope_uses_ten_millisecond_windows(self):
        """10 ms 滤波应区分平稳运动和速度越界。"""

        class Named:
            def __init__(self, name):
                self.name = name

        class FakeModel:
            nbody = 2

            @staticmethod
            def body(body_id):
                return Named(("world", "clutter_00")[int(body_id)])

        data = SimpleNamespace(
            time=0.0,
            xpos=np.zeros((2, 3), dtype=float),
        )
        envelope = push_clearance.ObjectMotionEnvelope(
            FakeModel(),
            data,
            window_s=0.010,
            max_speed=0.05,
            max_delta_speed=0.02,
        )
        data.time = 0.005
        data.xpos[1, 0] = 0.0002
        envelope.observe("push")
        self.assertEqual(envelope.summary()["object_motion_entities"]["clutter_00"]["window_samples"], 0)

        data.time = 0.010
        data.xpos[1, 0] = 0.0004
        envelope.observe("push")
        self.assertIsNone(envelope.latest_violation())

        data.time = 0.020
        data.xpos[1, 0] = 0.0010
        envelope.observe("push")
        violation = envelope.latest_violation()
        self.assertIsNotNone(violation)
        self.assertEqual(violation["entity"], "clutter_00")
        self.assertGreater(violation["filtered_speed_m_s"], 0.05)

    def test_runtime_motion_envelope_keeps_absolute_speed_guard(self):
        """临时放宽速度变化时，不得同时放宽绝对速度上限。"""

        self.assertEqual(cfg.OBJECT_MOTION_WINDOW_S, 0.010)
        self.assertEqual(cfg.OBJECT_MOTION_MAX_SPEED, 0.15)
        self.assertEqual(cfg.OBJECT_MOTION_MAX_DELTA_SPEED, 0.04)
        self.assertEqual(
            cfg.OBJECT_MOTION_RETREAT_DELTA_CONFIRM_WINDOWS,
            2,
        )

    def test_retreat_delta_speed_requires_two_consecutive_windows(self):
        """Isolated retreat spikes are audited; two consecutive spikes stop.

        回撤阶段孤立速度变化尖峰只记录，连续两窗才硬中止。
        """

        class Named:
            def __init__(self, name):
                self.name = name

        class FakeModel:
            nbody = 2

            @staticmethod
            def body(body_id):
                return Named(("world", "clutter_00")[int(body_id)])

        data = SimpleNamespace(time=0.0, xpos=np.zeros((2, 3), dtype=float))
        envelope = push_clearance.ObjectMotionEnvelope(
            FakeModel(),
            data,
            window_s=0.010,
            max_speed=1.0,
            max_delta_speed=0.02,
            retreat_delta_confirm_windows=2,
        )
        # First calm window arms the monitor.
        data.time = 0.010
        envelope.observe("retreat")

        # One 30 mm/s velocity change is retained as an unconfirmed excursion.
        data.time = 0.020
        data.xpos[1, 0] = 0.0003
        envelope.observe("retreat")
        self.assertIsNone(envelope.latest_violation())
        first_summary = envelope.summary()
        self.assertEqual(
            len(first_summary["object_motion_delta_speed_excursions"]),
            1,
        )
        self.assertFalse(
            first_summary["object_motion_delta_speed_excursions"][0][
                "confirmed"
            ]
        )
        self.assertTrue(first_summary["object_motion_envelope_passed"])

        # A second consecutive violating window confirms the abnormal change.
        data.time = 0.030
        data.xpos[1, 0] = 0.0009
        envelope.observe("retreat")
        violation = envelope.latest_violation()
        self.assertIsNotNone(violation)
        self.assertEqual(violation["reason"], "confirmed_delta_speed")
        self.assertEqual(violation["delta_speed_consecutive_windows"], 2)

    def test_retreat_absolute_speed_violation_remains_immediate(self):
        """回撤阶段绝对速度越界仍必须在第一个时间窗中止。"""

        class Named:
            def __init__(self, name):
                self.name = name

        class FakeModel:
            nbody = 2

            @staticmethod
            def body(body_id):
                return Named(("world", "clutter_00")[int(body_id)])

        data = SimpleNamespace(time=0.0, xpos=np.zeros((2, 3), dtype=float))
        envelope = push_clearance.ObjectMotionEnvelope(
            FakeModel(),
            data,
            window_s=0.010,
            max_speed=0.05,
            max_delta_speed=0.02,
            retreat_delta_confirm_windows=2,
        )
        data.time = 0.010
        envelope.observe("retreat")
        data.time = 0.020
        data.xpos[1, 0] = 0.0006
        envelope.observe("retreat")

        violation = envelope.latest_violation()
        self.assertIsNotNone(violation)
        self.assertEqual(violation["reason"], "absolute_speed")
        self.assertEqual(violation["delta_speed_consecutive_windows"], 1)

    def test_object_motion_envelope_ignores_residual_motion_until_stable(self):
        """重扫余振应先稳定，之后的动作速度才进入硬门控。"""

        class Named:
            def __init__(self, name):
                self.name = name

        class FakeModel:
            nbody = 2

            @staticmethod
            def body(body_id):
                return Named(("world", "clutter_00")[int(body_id)])

        data = SimpleNamespace(time=0.0, xpos=np.zeros((2, 3), dtype=float))
        envelope = push_clearance.ObjectMotionEnvelope(
            FakeModel(),
            data,
            window_s=0.010,
            max_speed=0.05,
            max_delta_speed=0.02,
        )
        data.time = 0.010
        data.xpos[1, 0] = 0.0007
        envelope.observe("approach")
        self.assertIsNone(envelope.latest_violation())
        self.assertFalse(
            envelope.summary()["object_motion_entities"]["clutter_00"]["armed"]
        )

        data.time = 0.020
        envelope.observe("approach")
        data.time = 0.030
        envelope.observe("approach")
        self.assertTrue(
            envelope.summary()["object_motion_entities"]["clutter_00"]["armed"]
        )

        data.time = 0.040
        data.xpos[1, 0] += 0.0007
        envelope.observe("push")
        self.assertIsNotNone(envelope.latest_violation())

    def test_contact_deadline_requires_current_phase_advance(self):
        """绝对投影偏置不得让推动在第一帧误报接触失败。"""

        self.assertFalse(
            push_clearance.contact_deadline_reached(
                projection=1.020,
                required_projection=1.010,
                phase_start_projection=1.020,
                required_advance=0.010,
            )
        )
        self.assertTrue(
            push_clearance.contact_deadline_reached(
                projection=1.031,
                required_projection=1.010,
                phase_start_projection=1.020,
                required_advance=0.010,
            )
        )

    def test_target_workspace_clear_waits_for_700_points_and_70_percent(self):
        """进入目标工作区清理前必须同时达到点数和表面门槛。"""

        args = SimpleNamespace(
            min_target_points=80,
            min_exposure_surface_ratio=0.70,
        )
        insufficient = {
            "target_points": np.zeros((699, 3), dtype=float),
            "visible_point_count": 699,
            "target_uncertainty": {"unknown_surface_ratio": 0.10},
        }
        enough = {
            "target_points": np.zeros((700, 3), dtype=float),
            "visible_point_count": 700,
            "target_uncertainty": {"unknown_surface_ratio": 0.30},
        }
        self.assertFalse(easy_runner.target_observation_ready(insufficient, args)["ready"])
        self.assertTrue(easy_runner.target_observation_ready(enough, args)["ready"])

    def test_bounded_verification_retains_only_fresh_contact_free_context(self):
        """恢复重扫保留提示和同 epoch 无接触点云，不带入推动前的旧几何。"""

        source = ast.parse(inspect.getsource(easy_runner.run))
        call = next(
            node for node in ast.walk(source)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "perceive_easy_scene"
            and len(node.args) > 3
            and isinstance(node.args[3], ast.Name)
            and node.args[3].id == "verification_args"
        )
        prior_assignment = next(
            node for node in ast.walk(source)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "verification_prior_scan"
                for target in node.targets
            )
        )
        expression = compile(ast.fix_missing_locations(ast.Module(
            body=[prior_assignment, ast.Expr(value=call)], type_ignores=[],
        )), "verification_call", "exec")
        pre_action = {"scene_epoch": 2, "_raw_view_outputs": [object()]}
        views = [{"source_view_name": "last_safe", "clutter_names": ["clutter_02"]}]
        hints = [{"blocker": "clutter_02", "planning_use": "reacquisition_only"}]
        pending = {
            "stationary_prior_scan": pre_action,
            "target_revisit_views": views,
            "blocker_reacquisition_hints": hints,
        }
        current_qpose = np.arange(6, dtype=float)
        for epoch, contacts, expected_reuse in (
            (3, [], True),
            (2, [], False),
            (3, ["clutter_02<->fixed_root_col"], False),
            (3, None, False),
        ):
            with self.subTest(epoch=epoch, contacts=contacts):
                fresh = {
                    "scene_epoch": epoch,
                    "scan_motion_contacts": contacts,
                    "_raw_view_outputs": [object()],
                }
                if contacts is None:
                    fresh.pop("scan_motion_contacts")
                perceive = Mock()
                exec(expression, {
                    "perceive_easy_scene": perceive,
                    "mujoco": object(), "model": object(),
                    "data": SimpleNamespace(qpos=current_qpose),
                    "verification_args": SimpleNamespace(max_active_views=1),
                    "viewer": None, "np": np, "scan": fresh,
                    "pending_clear": pending,
                    "clear_coordinator": SimpleNamespace(
                        scene_epoch=3, coverage_memory=object(),
                    ),
                })
                kwargs = perceive.call_args.kwargs
                self.assertIs(kwargs["revisit_views"], views)
                self.assertIs(kwargs["reacquisition_hints"], hints)
                self.assertIs(
                    kwargs["stationary_prior_scan"], fresh if expected_reuse else None,
                )
                if expected_reuse:
                    np.testing.assert_array_equal(kwargs["bootstrap_qpose"], current_qpose)
                    self.assertFalse(np.shares_memory(kwargs["bootstrap_qpose"], current_qpose))
                else:
                    self.assertIsNone(kwargs["bootstrap_qpose"])

    def test_standard_grasp_planning_failure_reuses_stationary_observation(self):
        """普通候选规划失败也保留点云；同 epoch 无接触重扫从当前姿态开始。"""

        source = ast.parse(inspect.getsource(easy_runner.run))
        choice_branch = next(
            node for node in ast.walk(source)
            if isinstance(node, ast.If)
            and ast.unparse(node.test) == "choice is not None"
        )
        scan = {"scene_epoch": 3, "scan_motion_contacts": [], "_raw_view_outputs": [object()]}
        revisit = [{"source_view_name": "last_target_view"}]
        context = Mock(return_value=(scan, revisit))
        namespace = {
            "scan": scan, "direct_grasp_probe_this_cycle": False,
            "all_pushes": [], "target_observation_retry_context": context,
            "observation_retry_prior_scan": None,
            "observation_retry_revisit_views": [],
        }
        exec(compile(ast.Module(body=choice_branch.orelse, type_ignores=[]), "no_grasp_choice", "exec"), namespace)
        context.assert_called_once_with(scan)
        self.assertIs(namespace["observation_retry_prior_scan"], scan)
        self.assertIs(namespace["observation_retry_revisit_views"], revisit)
        self.assertNotIn("target_observation_retry_context", ast.unparse(choice_branch.body))

        assignments = [
            node for node in ast.walk(source)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in {"retry_prior_scan", "retry_revisit_views"} for t in node.targets)
        ]
        call = next(
            node for node in ast.walk(source)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "perceive_easy_scene"
            and len(node.args) > 3 and isinstance(node.args[3], ast.Name)
            and node.args[3].id == "args"
        )
        code = compile(ast.fix_missing_locations(ast.Module(
            body=[*assignments, ast.Expr(value=call)], type_ignores=[],
        )), "stationary_retry_entry", "exec")
        qpos = np.arange(6, dtype=float)
        for epoch, contacts, retained in (
            (3, [], True), (2, [], False),
            (3, ["clutter_02<->fixed_pad_col"], False), (3, None, False),
        ):
            with self.subTest(epoch=epoch, contacts=contacts):
                prior = {"scene_epoch": epoch, "_raw_view_outputs": [object()]}
                if contacts is not None:
                    prior["scan_motion_contacts"] = contacts
                perceive = Mock()
                namespace = {
                    "observation_retry_prior_scan": prior,
                    "observation_retry_revisit_views": revisit,
                    "pending_clear": None, "active_refinement_request": None,
                    "clear_coordinator": SimpleNamespace(scene_epoch=3, coverage_memory=object()),
                    "perceive_easy_scene": perceive, "mujoco": object(),
                    "model": object(), "data": SimpleNamespace(qpos=qpos),
                    "args": object(), "viewer": None, "np": np,
                }
                exec(code, namespace)
                kwargs = perceive.call_args.kwargs
                self.assertIs(kwargs["stationary_prior_scan"], prior if retained else None)
                self.assertEqual(kwargs["revisit_views"], revisit if retained else [])
                if retained:
                    np.testing.assert_array_equal(kwargs["bootstrap_qpose"], qpos)
                    self.assertFalse(np.shares_memory(kwargs["bootstrap_qpose"], qpos))
                else:
                    self.assertIsNone(kwargs["bootstrap_qpose"])

    def test_refined_geometry_survives_one_contact_free_survey_retry(self):
        """补扫后的同场景无接触点云传入下一轮，不能跨推动或另一个补扫复用。"""

        source = ast.parse(inspect.getsource(easy_runner.run))
        retry_branch = next(
            node for node in ast.walk(source)
            if isinstance(node, ast.If)
            and "survey_retry_after_geometry_refinement" in ast.unparse(node.test)
        )
        body = [node for node in retry_branch.body if not isinstance(node, ast.Continue)]
        code = compile(ast.Module(body=body, type_ignores=[]), "refinement_retry", "exec")
        for epoch, contacts, retained in (
            (3, [], True), (2, [], False),
            (3, ["clutter_01<->fixed_root_col"], False), (3, None, False),
        ):
            with self.subTest(epoch=epoch, contacts=contacts):
                scan = {"scene_epoch": epoch, "_raw_view_outputs": [object()] * 5}
                if contacts is not None:
                    scan["scan_motion_contacts"] = contacts
                namespace = {
                    "scan": scan,
                    "observation_retry_prior_scan": None,
                    "observation_retry_revisit_views": [],
                    "clear_coordinator": SimpleNamespace(scene_epoch=3),
                    "refinement_record": {"blocker": "clutter_01"},
                    "post_scan_directive": SimpleNamespace(
                        reason="survey_retry_after_geometry_refinement",
                    ),
                    "shape_runner": SimpleNamespace(print_stage=Mock()),
                }
                exec(code, namespace)
                self.assertIs(namespace["observation_retry_prior_scan"], scan if retained else None)
                self.assertEqual(namespace["observation_retry_revisit_views"], [])

        assignment = next(
            node for node in ast.walk(source)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "retry_prior_scan" for t in node.targets)
        )
        code = compile(ast.Module(body=[assignment], type_ignores=[]), "retry_consumer", "exec")
        for pending, refinement, epoch, accepted in (
            (None, None, 3, True), (object(), None, 3, False),
            (None, object(), 3, False), (None, None, 4, False),
        ):
            with self.subTest(pending=pending, refinement=refinement, epoch=epoch):
                scan = {"scene_epoch": 3, "scan_motion_contacts": []}
                namespace = {
                    "observation_retry_prior_scan": scan,
                    "pending_clear": pending, "active_refinement_request": refinement,
                    "clear_coordinator": SimpleNamespace(scene_epoch=epoch),
                }
                exec(code, namespace)
                self.assertIs(namespace["retry_prior_scan"], scan if accepted else None)

    def test_scan_contact_guard_records_contacts_without_relaxing_stop(self):
        """首次扫描接触照常中止，同时使后续点云复用失效。"""

        source = ast.parse(inspect.getsource(easy_runner.perceive_easy_scene))
        guard = next(
            node for node in ast.walk(source)
            if isinstance(node, ast.FunctionDef) and node.name == "scan_motion_guard"
        )
        contacts = ["clutter_02<->fixed_pad_col"]
        recorded = set()
        getter = Mock(return_value=contacts)
        namespace = {
            "scan_motion_contacts": recorded,
            "eval_shapes": SimpleNamespace(robot_contacts_with_geoms=getter),
            "model": object(), "data": object(),
            "scan_guard_geom_ids": (1, 2), "scan_proxy_names": (),
        }
        exec(compile(ast.Module(body=[guard], type_ignores=[]), "scan_guard", "exec"), namespace)
        self.assertEqual(namespace["scan_motion_guard"](), contacts)
        self.assertEqual(recorded, set(contacts))
        getter.return_value = []
        self.assertEqual(namespace["scan_motion_guard"](), [])
        self.assertEqual(recorded, set(contacts))

    def test_incomplete_survey_keeps_verification_metadata(self):
        """扫描门控未达标也必须完成统一收尾，不能丢失接触和重定位记录。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        args = easy_runner.make_parser().parse_args([
            "--no-gui", "--active-view-planning",
            "--workspace-scan-policy", "dynamic_only",
            "--observation-mode", "active",
        ])
        with (
            patch.object(easy_runner.bridge, "observation_qposes", return_value=[]),
            patch.object(easy_runner.workspace_nbv_controller, "run_workspace_survey", return_value={
                "coverage_met": False,
                "survey_ready": False,
                "stop_reason": "blocker_geometry_unresolved",
            }) as survey,
            patch.object(
                active_view_planning, "rank_active_view_candidates",
                side_effect=AssertionError("Incomplete survey must not start target NBV"),
            ),
        ):
            scan = easy_runner.perceive_easy_scene(
                mujoco, model, data, args, scene_epoch=3,
                reacquisition_hints=[{"blocker": "clutter_02"}],
            )
        survey.assert_called_once()
        self.assertEqual(scan["scene_epoch"], 3)
        self.assertEqual(scan["scan_failure_reason"], "blocker_geometry_unresolved")
        self.assertEqual(scan["scan_motion_contacts"], [])
        self.assertEqual(scan["post_clear_reacquisition"]["requested"], ["clutter_02"])
        self.assertFalse(scan["post_clear_reacquisition"]["complete"])
        self.assertIn("verified_scan_terminal_qpose", scan)
        self.assertIn("verified_scan_return_qposes", scan)
        self.assertIn("blocker_geometry_refinement", scan)

    def test_reacquisition_gaze_fallback_preserves_route_and_capture_guards(self):
        """指定相机位置不可达时可凝视，但仍须安全路线和真实新观测确认。"""

        source = ast.parse(inspect.getsource(easy_runner.perceive_easy_scene))
        loop = next(
            node for node in ast.walk(source)
            if isinstance(node, ast.For)
            and isinstance(node.target, ast.Name) and node.target.id == "hint"
            and isinstance(node.iter, ast.Subscript)
            and isinstance(node.iter.value, ast.Name)
            and node.iter.value.id == "reacquisition_plan"
        )
        executable = compile(ast.Module(body=[loop], type_ignores=[]), "reacquisition", "exec")
        primary_q = np.zeros(6)
        gaze_q = np.full(6, 0.01)
        for position_error, gaze_error, safe_route, captured in (
            (0.001, 0.01, True, True),
            (0.03637, 0.01, True, True),
            (0.03637, 0.4, True, True),
            (0.03637, float("nan"), True, True),
            (0.03637, 0.01, False, True),
            (0.03637, 0.01, True, False),
        ):
            with self.subTest(position_error=position_error, gaze_error=gaze_error,
                              safe_route=safe_route, captured=captured):
                reference = {
                    "source_view_name": "observed_view",
                    "qpos": np.full(6, 0.2),
                    "camera_position": [0.1, 0.0, 0.2],
                    "clutter_names": ["blocker"],
                }
                hint = {"blocker": "blocker", "planning_use": "reacquisition_only"}
                view_outputs = []

                def capture(*args):
                    if captured:
                        view_outputs.append({"clutter": [SimpleNamespace(name="blocker")]})

                pose_ik = Mock(return_value=(primary_q, position_error, 0.01))
                gaze_ik = Mock(return_value=(gaze_q, gaze_error))
                route = SimpleNamespace(
                    available=safe_route, mode="direct", qposes=(gaze_q,),
                    to_json=lambda: {"available": safe_route},
                )
                plan_route = Mock(return_value=route)
                observation = {"occupancies": {"only_observed": object()}}
                namespace = {
                    "np": np, "cfg": cfg, "mujoco": object(), "model": object(),
                    "data": SimpleNamespace(qpos=np.zeros(6)), "camera_id": 0,
                    "args": SimpleNamespace(min_target_points=80), "scene_epoch": 3,
                    "reacquisition_plan": [hint], "max_reacquisition_views": 2,
                    "revisit_plan": [reference], "reacquisition_attempts": [],
                    "reacquired_blockers": set(), "view_outputs": view_outputs,
                    "qposes": [], "capture_view": Mock(side_effect=capture),
                    "translated_reacquisition_view_goal": Mock(return_value=(
                        np.array([0.1, 0.035, 0.2]), np.array([0.2, 0.035, 0.1]),
                    )),
                    "active_view_planning": SimpleNamespace(
                        camera_pose_ik=pose_ik, camera_look_at_ik=gaze_ik,
                    ),
                    "workspace_nbv": SimpleNamespace(
                        build_workspace_coverage=Mock(return_value=object()),
                        plan_safe_camera_route=plan_route,
                    ),
                    "complete_scan": Mock(return_value=observation),
                    "merge_current_views": Mock(return_value=observation),
                    "verified_scan_route_prefixes": Mock(return_value=()),
                    "shape_runner": SimpleNamespace(print_stage=Mock()),
                }
                exec(executable, namespace)
                audit = namespace["reacquisition_attempts"][0]
                gaze_valid = np.isfinite(gaze_error) and gaze_error <= 0.25
                ik_valid = position_error <= 0.035 or gaze_valid
                expected_capture = ik_valid and safe_route
                self.assertEqual(namespace["capture_view"].called, expected_capture)
                self.assertEqual(audit["matched"], expected_capture and captured)
                self.assertEqual(gaze_ik.call_count, 0 if position_error <= 0.035 else 2)
                if ik_valid:
                    plan_route.assert_called_once()
                    self.assertIs(plan_route.call_args.args[4], observation)
                    self.assertEqual(plan_route.call_args.kwargs["route_policy"], "safe_roadmap")
                    expected_q = primary_q if position_error <= 0.035 else gaze_q
                    np.testing.assert_array_equal(plan_route.call_args.args[3], expected_q)
                    if position_error > 0.035:
                        self.assertEqual(audit["ik_task"], "look_at")
                        self.assertIsNone(audit["ik_position_error"])
                        self.assertEqual(audit["full_pose_ik_position_error"], position_error)
                else:
                    plan_route.assert_not_called()
                    self.assertEqual(audit["reason"], "reacquisition_ik_error")

    def test_sparse_target_keeps_cross_blocker_shadow_search_enabled(self):
        """未达抓取就绪点数的目标碎片不得提前退出障碍阴影搜索。"""

        source = inspect.getsource(
            active_view_planning.rank_active_view_candidates
        )
        self.assertIn("len(target_points) < reliable_minimum", source)
        self.assertIn("_rank_target_search_candidates", source)
        workflow_source = inspect.getsource(easy_runner.perceive_easy_scene)
        self.assertIn("minimum_target_points=max(", workflow_source)
        self.assertIn("CLUTTER_GRASP_READY_TARGET_POINTS", workflow_source)

    def test_target_shadow_route_work_is_bounded_and_cached(self):
        """阴影搜索应限制完整路线尝试数并复用单轮审计缓存。"""

        workflow_source = inspect.getsource(easy_runner.perceive_easy_scene)
        self.assertEqual(8, cfg.TARGET_SEARCH_SAFE_ROUTE_ATTEMPT_LIMIT)
        self.assertIn("SafeCameraRoutePlanningSession.create", workflow_source)
        self.assertIn("TARGET_SEARCH_SAFE_ROUTE_ATTEMPT_LIMIT", workflow_source)
        self.assertIn("tier_candidates[:route_attempt_limit]", workflow_source)
        self.assertIn("planning_session=shadow_route_planning_session", workflow_source)
        self.assertIn("route_attempt_budget_exhausted", workflow_source)

    def test_episode_motion_summary_keeps_earlier_push_violations(self):
        """回合汇总不得丢失早期推动的速度越界或计划外接触。"""

        summary = easy_runner.episode_object_motion_summary(
            [
                {
                    "object_motion_entities": {
                        "clutter_00": {
                            "max_filtered_speed_m_s": 0.061,
                            "max_speed_change_m_s": 0.024,
                            "window_samples": 3,
                        }
                    },
                    "object_motion_violations": [{"entity": "clutter_00"}],
                    "unplanned_contact_events": [
                        {
                            "object": "clutter_01",
                            "displacement_m": 0.0051,
                            "hard_failure": True,
                        }
                    ],
                },
                {
                    "object_motion_entities": {
                        "clutter_00": {
                            "max_filtered_speed_m_s": 0.020,
                            "max_speed_change_m_s": 0.010,
                            "window_samples": 4,
                        }
                    },
                    "object_motion_violations": [],
                },
            ]
        )
        self.assertFalse(summary["motion_envelope_passed"])
        self.assertTrue(summary["unplanned_contact_hard_failure"])
        self.assertEqual(summary["violations"][0]["push_index"], 0)
        self.assertEqual(summary["entities"]["clutter_00"]["window_samples"], 7)
        self.assertAlmostEqual(
            summary["entities"]["clutter_00"]["max_filtered_speed_m_s"],
            0.061,
        )

    def test_approach_contact_transitions_only_for_declared_pusher(self):
        """接近仍无穿透容差，但计划推面首次接触应转换到预接触阶段。"""

        self.assertEqual(cfg.CLUTTER_APPROACH_BLOCKER_CONTACT_TOLERANCE, 0.0)
        source = inspect.getsource(push_plan_executor._execute_push_plan_impl)
        approach_source = source[
            source.index("approach = run_joint_path") : source.index(
                'if approach["status"] != "ok"'
            )
        ]
        self.assertIn("allowed_contact_geom_ids={int(blocker_geom_id)}", approach_source)
        self.assertIn("allowed_robot_contact_geom_ids=push_contact_ids", approach_source)
        self.assertIn("planned_contact_robot_geom_ids=push_contact_ids", approach_source)
        self.assertIn("stop_on_planned_contact=True", approach_source)
        self.assertIn("planned_contact_position=planned_contact_position", approach_source)
        self.assertNotIn("tolerated_contact_geom_ids", approach_source)
        self.assertIn("approach_contact_transition", source)
        self.assertIn("np.asarray(data.qpos[:6]", source)
        self.assertIn("[precontact_waypoint]", source)
        runner_source = inspect.getsource(push_clearance.run_joint_path)
        self.assertIn("planned_contact_transition", runner_source)
        self.assertIn('"stop_reason": "planned_contact_transition"', runner_source)
        self.assertIn("planned_contact_position_error", runner_source)
        self.assertAlmostEqual(
            cfg.CLUTTER_PUSH_PLANNED_CONTACT_POSITION_TOLERANCE,
            0.012,
        )

    def test_workspace_push_segment_crosses_small_terminal_shortfall(self):
        """单次稳定直推应覆盖 80 mm 基线末端留下的毫米级缺口。"""

        self.assertAlmostEqual(cfg.TARGET_WORKSPACE_MAX_PUSH_SEGMENT, 0.085)
        self.assertGreater(cfg.TARGET_WORKSPACE_MAX_PUSH_SEGMENT, 0.080)
        self.assertAlmostEqual(cfg.TARGET_WORKSPACE_NOMINAL_EXIT_MARGIN, 0.004)
        self.assertAlmostEqual(cfg.CLUTTER_PLATFORM_KEEP_MARGIN, 0.010)

    def test_target_workspace_radius_matches_verified_grasp_clearance(self):
        """49 mm 重扫净空应通过 48 mm 工作区门控。"""

        self.assertAlmostEqual(cfg.TARGET_WORKSPACE_RADIUS, 0.048)
        self.assertLess(cfg.TARGET_WORKSPACE_RADIUS, 0.0493)

    def test_overhead_lift_clears_observed_blocker_top(self):
        """高位转向点必须高于障碍原始顶面和推面余量。"""

        blocker = SimpleNamespace(
            raw_maxs=np.array([0.23, 0.19, 0.127]),
            maxs=np.array([0.23, 0.19, 0.125]),
        )
        lifts = push_planning.overhead_approach_lift_options(
            blocker,
            contact_height=0.039,
            configured_options=(0.07, 0.10, 0.13),
        )
        self.assertEqual(lifts, (0.13,))
        self.assertGreaterEqual(
            0.039 + lifts[0],
            0.127 + cfg.CLUTTER_PUSH_OVERHEAD_TOP_CLEARANCE,
        )

    def test_overhead_lift_switch_restores_fixed_options(self):
        """关闭自适应净空时必须原样恢复旧抬升列表。"""

        blocker = SimpleNamespace(
            raw_maxs=np.array([0.23, 0.19, 0.127]),
            maxs=np.array([0.23, 0.19, 0.125]),
        )
        with patch.object(cfg, "CLUTTER_PUSH_ADAPTIVE_OVERHEAD_CLEARANCE", False):
            lifts = push_planning.overhead_approach_lift_options(
                blocker,
                contact_height=0.039,
                configured_options=(0.07, 0.10, 0.13),
            )
        self.assertEqual(lifts, (0.07, 0.10, 0.13))

    def test_group_push_uses_shallow_unload_then_strict_retreat(self):
        """整组推动只在终点局部卸载，并继续严格保护目标与被动障碍。"""

        unload_source = inspect.getsource(push_clearance.run_group_push_unload)
        execute_source = inspect.getsource(push_plan_executor._execute_push_plan_impl)
        planner_source = inspect.getsource(
            push_clearance.solve_endpoint_unload_waypoints
        )
        audit_source = inspect.getsource(
            push_clearance.endpoint_unload_path_reason
        )
        self.assertIn('{"fixed_root_col", "moving_root_col"}', unload_source)
        self.assertIn("ADJACENT_GROUP_UNLOAD_ROOT_GRAZE_TOLERANCE", unload_source)
        self.assertIn("force_abort_threshold=float(force_abort_threshold)", unload_source)
        self.assertNotIn(
            "force_abort_threshold=float(\n            cfg.ADJACENT_GROUP_PUSH_FORCE_ABORT_THRESHOLD",
            unload_source,
        )
        self.assertIn("release_contacts = guarded_robot_contacts", unload_source)
        self.assertIn("endpoint_unload_waypoints", execute_source)
        self.assertIn('"endpoint_local"', execute_source)
        self.assertIn(
            "ADJACENT_GROUP_ENDPOINT_UNLOAD_REVERSE_DISTANCE",
            planner_source,
        )
        self.assertIn("_target_push_contact_reason", audit_source)
        self.assertNotIn("nonphysical_pad_proxy_names", audit_source)
        self.assertIn("ignored_robot_geom_names=()", audit_source)
        self.assertIn("target_occupancy=target_occupancy", audit_source)
        self.assertIn("eval_shapes.HOME", audit_source)
        self.assertIn("retreat_tolerance = 0.0", execute_source)
        self.assertEqual(cfg.ADJACENT_GROUP_UNLOAD_ROOT_GRAZE_TOLERANCE, 0.0002)
        self.assertEqual(cfg.ADJACENT_GROUP_PUSH_ROOT_GRAZE_TOLERANCE, 0.0)
        self.assertEqual(
            cfg.ADJACENT_GROUP_ENDPOINT_UNLOAD_REVERSE_DISTANCE,
            0.006,
        )
        self.assertTrue(cfg.ADJACENT_GROUP_ENDPOINT_UNLOAD_ENABLED)

    def test_endpoint_unload_reverses_six_mm_then_lifts_locally(self):
        """长推卸力不得返回原始接触点，而应在终点附近反向 6 mm 后抬升。"""

        q_end = np.zeros(6, dtype=float)
        q_release = np.full(6, 0.1, dtype=float)
        q_lift = np.full(6, 0.2, dtype=float)
        contact = np.array([0.250, 0.050], dtype=float)
        end = np.array([0.256, -0.066], dtype=float)
        direction = np.array([0.0, -1.0], dtype=float)
        with patch(
            "push_planning.ik_push_pose",
            side_effect=((q_release, 0.001), (q_lift, 0.002)),
        ) as ik_mock:
            waypoints, errors = push_clearance.solve_endpoint_unload_waypoints(
                Mock(),
                Mock(),
                contact,
                end,
                0.100,
                direction,
                0.0,
                q_end,
                grip_target=0.280,
            )

        release_target = np.asarray(ik_mock.call_args_list[0].args[2], dtype=float)
        lift_target = np.asarray(ik_mock.call_args_list[1].args[2], dtype=float)
        expected_release_xy = (
            end
            - direction
            * cfg.ADJACENT_GROUP_ENDPOINT_UNLOAD_REVERSE_DISTANCE
        )
        self.assertTrue(np.allclose(release_target[:2], expected_release_xy))
        self.assertAlmostEqual(release_target[2], 0.100)
        self.assertTrue(np.allclose(lift_target[:2], expected_release_xy))
        self.assertAlmostEqual(
            lift_target[2],
            0.100 + cfg.ADJACENT_GROUP_ENDPOINT_UNLOAD_LIFT,
        )
        self.assertGreater(
            float(np.linalg.norm(release_target[:2] - contact)),
            0.090,
        )
        self.assertTrue(np.array_equal(waypoints[0], q_release))
        self.assertTrue(np.array_equal(waypoints[1], q_lift))
        self.assertEqual(errors, (0.001, 0.002))

    def test_precontact_allows_only_the_selected_pusher_surface(self):
        """所有模式都只放行选定推面与选定障碍的预期接触。"""

        source = inspect.getsource(push_plan_executor._execute_push_plan_impl)
        self.assertIn(
            "allowed_contact_geom_ids={int(blocker_geom_id)}",
            source,
        )
        self.assertIn("allowed_robot_contact_geom_ids=push_contact_ids", source)

    def test_push_feedback_mode_keeps_both_privileged_and_observable_paths(self):
        """当前默认使用仿真真值，但电流残差路径必须可回退。"""

        source = inspect.getsource(push_clearance.run_joint_path)
        self.assertIn("planned_contact_from_observation(", source)
        self.assertNotIn("mj_contactForce", source)
        self.assertIn("simulator_planned_contact(", source)
        self.assertIn('selected_feedback_mode == "privileged_simulator"', source)
        self.assertEqual(
            push_clearance.push_feedback_mode(),
            "privileged_simulator",
        )
        with patch.object(cfg, "CLUTTER_PUSH_FEEDBACK_MODE", "observable_effort"):
            self.assertEqual(
                push_clearance.push_feedback_mode(),
                "observable_effort",
            )
        with self.assertRaises(ValueError):
            push_clearance.push_feedback_mode("unknown")

    def test_privileged_displacement_requires_a_declared_push_axis(self):
        """卸载和回撤没有推动轴时，不得进入特权位移测距分支。"""

        source = inspect.getsource(push_clearance.run_joint_path)
        self.assertIn(
            "elif privileged_feedback and contact_tracking:",
            source,
        )

    def test_push_safety_abort_records_geometry_without_changing_guard_policy(self):
        """接近中止必须记录几何快照，但不得改写碰撞守卫。"""

        source = inspect.getsource(push_clearance.run_joint_path)
        self.assertIn('"geometry_snapshot": push_geometry_snapshot(', source)
        approach_source = inspect.getsource(push_plan_executor._execute_push_plan_impl)
        self.assertIn("stop_site_name=plan.contact_site", approach_source)
        self.assertIn(
            '"geometry_snapshot": approach.get("geometry_snapshot")',
            approach_source,
        )

    def test_privileged_contact_confirms_only_selected_pusher_and_blocker(self):
        """特权接触确认不得把其它机器人部件或其它物体当成计划接触。"""

        data = SimpleNamespace(
            ncon=1,
            contact=[SimpleNamespace(geom1=7, geom2=3, dist=-0.0001)],
        )
        self.assertTrue(
            push_clearance.simulator_planned_contact(
                None,
                data,
                blocker_geom_id=7,
                planned_robot_geom_ids={3},
            )
        )
        self.assertFalse(
            push_clearance.simulator_planned_contact(
                None,
                data,
                blocker_geom_id=7,
                planned_robot_geom_ids={4},
            )
        )
        self.assertFalse(
            push_clearance.simulator_planned_contact(
                None,
                data,
                blocker_geom_id=8,
                planned_robot_geom_ids={3},
            )
        )

    def test_observable_contact_latch_remains_available_for_rollback(self):
        """可观测回退路径仍保留 TCP 几何与电流加载锁存。"""

        self.assertTrue(
            push_clearance.planned_contact_from_observation(
                projection=0.102,
                required_projection=0.100,
                motion_state="loading",
            )
        )
        self.assertFalse(
            push_clearance.planned_contact_from_observation(
                projection=0.102,
                required_projection=0.100,
                motion_state="free",
            )
        )
        self.assertFalse(
            push_clearance.planned_contact_from_observation(
                projection=0.102,
                required_projection=0.100,
                motion_state="low_resistance_progress",
                contact_effort_rise=0.005,
                minimum_effort_rise=0.020,
            )
        )
        self.assertTrue(
            push_clearance.planned_contact_from_observation(
                projection=0.102,
                required_projection=0.100,
                motion_state="low_resistance_progress",
                contact_effort_rise=0.025,
                minimum_effort_rise=0.020,
            )
        )

    def test_all_push_surfaces_require_observed_loading_confirmation(self):
        """爪尖和爪根都不得只凭虚拟 TCP 前进就认定接触。"""

        source = inspect.getsource(push_plan_executor._execute_push_plan_impl)
        self.assertTrue(cfg.CLUTTER_PUSH_REQUIRE_OBSERVED_LOADING)
        self.assertGreater(cfg.CLUTTER_PUSH_MIN_CONTACT_EFFORT_RISE, 0.0)
        self.assertIn("CLUTTER_PUSH_REQUIRE_OBSERVED_LOADING", source)
        self.assertIn("CLUTTER_PUSH_MIN_CONTACT_EFFORT_RISE", inspect.getsource(push_clearance.run_joint_path))

    def test_group_push_uses_observable_fixed_root_contact_confirmation(self):
        """整组直推使用宽根部推面，并由可观测反馈确认接触。"""

        source = inspect.getsource(push_plan_executor._execute_push_plan_impl)
        planning_source = inspect.getsource(push_clearance.plan_local_clear_push)
        self.assertIn('plan.contact_mode == "fixed_root"', source)
        self.assertIn("require_planned_contact=", source)
        self.assertIn("effort_monitor=effort_monitor", source)
        self.assertIn(
            "postcontact_tolerated_robot_ids or None",
            source,
        )
        self.assertIn("contact_profile", planning_source)
        self.assertIn("fixed_root", planning_source)
        self.assertEqual(cfg.ADJACENT_GROUP_PUSH_ROOT_GRAZE_TOLERANCE, 0.0)
        self.assertEqual(
            push_clearance.moving_root_shove_graze_tolerance(
                "fixed_root",
                2,
            ),
            0.0,
        )

    def test_push_result_keeps_final_status_and_stop_reason_authoritative(self):
        """最终阶段的状态和原因不得被旧遥测或附加字段覆盖。"""

        plan = SimpleNamespace(
            blocker="clutter_00",
            group_members=(),
            direct_contact_blocker=None,
            edge="local_0",
            strategy="local_clear",
            shove_distance=0.035,
            direction=np.array([1.0, 0.0, 0.0]),
            affected_region=(np.zeros(3), np.ones(3)),
            blocked_edges={},
            contact_mode="fixed_root",
            high_approach_mode="position_only",
            distance_limit=0.05,
            geometry_path_samples=8,
            long_stroke=False,
        )
        telemetry = SimpleNamespace(
            summary=lambda: {
                "status": "stale_push_status",
                "stop_reason": "path_complete",
                "telemetry_source": "unit_test",
            }
        )

        result = push_clearance._push_result(
            plan,
            telemetry,
            (),
            status="safety_abort",
            stop_reason="unauthorized_contact_guard",
            force=18.0,
            approach_force=18.0,
            push_force=0.0,
            contacts=[],
            extra={"stop_reason": "stale_extra_reason"},
        )

        self.assertEqual(result["status"], "safety_abort")
        self.assertEqual(result["stop_reason"], "unauthorized_contact_guard")
        self.assertEqual(result["telemetry_source"], "unit_test")

    def test_postcontact_allowed_and_tolerated_sets_are_disjoint(self):
        """完整许可优先，push 阶段不得把同一几何再次放入浅接触集合。"""

        source = inspect.getsource(push_plan_executor._execute_push_plan_impl)
        self.assertIn(
            "single_shove_tolerated_robot_ids\n            | precontact_root_graze_ids",
            source,
        )
        self.assertIn(") - postcontact_allowed_robot_ids", source)
        self.assertIn("postcontact_tolerated_robot_ids or None", source)
        self.assertTrue(cfg.CLUTTER_PUSH_POSTCONTACT_ROOT_CONTACT_RELAXED)

    def test_root_push_guard_fills_observed_blocker_interior(self):
        """宽根部直推守卫不得只检查稀疏表面点。"""

        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=np.array(
                [
                    [0.24, -0.04, cfg.PLAT_TOP + 0.10],
                    [0.28, 0.04, cfg.PLAT_TOP + 0.10],
                ],
                dtype=float,
            ),
            mins=np.array([0.24, -0.04, cfg.PLAT_TOP], dtype=float),
            maxs=np.array([0.28, 0.04, cfg.PLAT_TOP + 0.10], dtype=float),
            raw_mins=np.array([0.24, -0.04, cfg.PLAT_TOP], dtype=float),
            raw_maxs=np.array([0.28, 0.04, cfg.PLAT_TOP + 0.10], dtype=float),
        )
        points = push_clearance._solid_blocker_guard_points(blocker, 0.004)
        center = np.array([0.26, 0.0, cfg.PLAT_TOP + 0.05])
        self.assertGreater(len(points), 1000)
        self.assertLess(float(np.min(np.linalg.norm(points - center, axis=1))), 0.004)
        self.assertLessEqual(float(points[:, 2].min()), cfg.PLAT_TOP + 1e-9)
        self.assertGreaterEqual(
            float(points[:, 2].max()),
            cfg.PLAT_TOP + 0.10 - 0.002,
        )

    def test_group_unload_never_tolerates_passive_blocker_contact(self):
        """相同根部轻触只可用于当前障碍，不能扩散到被动障碍。"""

        geom_names = ["clutter_00", "clutter_01", "moving_root_col"]
        body_names = ["clutter_00", "clutter_01", "moving_jaw_so101_v1"]

        class FakeModel:
            ngeom = 3
            geom_contype = np.ones(3, dtype=int)
            geom_bodyid = np.array([0, 1, 2], dtype=int)

            @staticmethod
            def geom(geom_id):
                return SimpleNamespace(name=geom_names[int(geom_id)])

            @staticmethod
            def body(body_id):
                return SimpleNamespace(name=body_names[int(body_id)])

        def guarded(watched_geom_id):
            data = SimpleNamespace(
                ncon=1,
                contact=[
                    SimpleNamespace(
                        geom1=int(watched_geom_id),
                        geom2=2,
                        dist=-0.0001,
                    )
                ],
            )
            return push_clearance.guarded_robot_contacts(
                FakeModel(),
                data,
                guard_geom_ids={0, 1},
                tolerated_geom_ids={0},
                tolerated_robot_geom_ids={2},
                max_tolerated_penetration=(
                    cfg.ADJACENT_GROUP_UNLOAD_ROOT_GRAZE_TOLERANCE
                ),
            )

        self.assertEqual(guarded(0), [])
        self.assertEqual(len(guarded(1)), 1)

    def test_side_dominant_workspace_exit_avoids_tight_target_side(self):
        """侧向为主的斜推可绕开紧贴目标一侧，且障碍仍单调退出工作区。"""

        target = box_points([0.305, 0.0, 0.063], [0.012, 0.012, 0.012], seed=47)
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=box_points([0.261, 0.013, 0.10], [0.025, 0.041, 0.05], seed=48),
            mins=np.array([0.236, -0.028, cfg.PLAT_TOP]),
            maxs=np.array([0.286, 0.054, 0.150]),
            raw_mins=np.array([0.236, -0.028, cfg.PLAT_TOP]),
            raw_maxs=np.array([0.286, 0.054, 0.150]),
        )
        center = push_clearance.target_workspace_center(target)
        away = blocker.center[:2] - center[:2]
        away /= np.linalg.norm(away)
        tangent = np.array([away[1], -away[0]])
        direction = away + 2.0 * tangent
        direction /= np.linalg.norm(direction)
        required = push_clearance.required_workspace_exit_distance(
            blocker,
            center,
            direction,
            radius=cfg.TARGET_WORKSPACE_RADIUS,
        )
        self.assertIsNotNone(required)
        surface = push_clearance._observed_upstream_surface(blocker, direction)
        contact = push_clearance._pad_contact_target(surface, direction)
        end = contact + direction * push_clearance._commanded_pad_travel(required)
        self.assertGreaterEqual(
            push_clearance._segment_distance_xy(center[:2], contact, end),
            cfg.CLUTTER_LOCAL_CLEAR_KEEP_OUT,
        )

    def test_target_keepout_uses_floor_plus_observed_target_half_size(self):
        """10 mm 是下限；有效门限应随观测目标尺寸增大。"""

        nominal = push_clearance.effective_target_keepout(
            np.array([0.288, -0.012, cfg.PLAT_TOP]),
            np.array([0.312, 0.012, cfg.PLAT_TOP + 0.025]),
        )
        enlarged = push_clearance.effective_target_keepout(
            np.array([0.284, -0.016, cfg.PLAT_TOP]),
            np.array([0.316, 0.016, cfg.PLAT_TOP + 0.033]),
        )

        self.assertAlmostEqual(cfg.CLUTTER_LOCAL_CLEAR_KEEP_OUT, 0.010)
        self.assertAlmostEqual(nominal, 0.014)
        self.assertAlmostEqual(enlarged, 0.018)

    def test_target_keepout_defers_only_high_contacts_to_full_3d_guard(self):
        """XY 过近的低位路径仍拒绝；高位路径只延后给三维守卫。"""

        target_xy = np.array([0.300, 0.0], dtype=float)
        contact = np.array([0.299, 0.0], dtype=float)
        end = np.array([0.220, 0.0], dtype=float)
        target_top = cfg.PLAT_TOP + 0.025
        keepout = 0.014

        self.assertTrue(
            push_clearance.coarse_target_push_line_rejected(
                target_xy,
                target_top,
                contact,
                end,
                target_top + 0.002,
                keepout,
            )
        )
        self.assertFalse(
            push_clearance.coarse_target_push_line_rejected(
                target_xy,
                target_top,
                contact,
                end,
                target_top + 0.030,
                keepout,
            )
        )
        with patch.object(cfg, "CLUTTER_PUSH_HEIGHT_AWARE_TARGET_KEEP_OUT", False):
            self.assertTrue(
                push_clearance.coarse_target_push_line_rejected(
                    target_xy,
                    target_top,
                    contact,
                    end,
                    target_top + 0.030,
                    keepout,
                )
            )

    def test_face_first_push_uses_accessible_tangent_faces_when_gap_is_tight(self):
        """目标紧贴障碍时，应保留无需插入狭缝且不靠近目标的侧向推面。"""

        occupancy = build_occupancy(
            "clutter_00",
            box_points([0.265, 0.0, 0.10], [0.020, 0.025, 0.050], seed=91),
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        directions = push_clearance.face_first_push_directions(
            blocker,
            np.array([0.300, 0.0]),
            0.014,
            "fixed_root",
        )

        self.assertGreaterEqual(len(directions), 1)
        self.assertLessEqual(len(directions), 2)
        self.assertTrue(all(abs(float(direction[0])) < 0.20 for direction in directions))
        blocker_to_target = np.array([0.265, 0.0]) - np.array([0.300, 0.0])
        self.assertTrue(
            all(
                float(direction @ blocker_to_target)
                >= -cfg.CLUTTER_PUSH_NEUTRAL_DIRECTION_TOLERANCE - 1e-6
                for direction in directions
            )
        )

    def test_face_first_high_contact_preserves_straight_workspace_exit(self):
        """高障碍可从低目标上方接近，但仍只保留侧面法向正推。"""

        occupancy = build_occupancy(
            "clutter_00",
            box_points([0.200, 0.188, 0.089], [0.026, 0.018, 0.039], seed=93),
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        directions = push_clearance.face_first_push_directions(
            blocker,
            np.array([0.200, 0.224]),
            0.014,
            "fixed_root",
            contact_height=0.105,
            target_top=0.075,
        )

        self.assertTrue(any(float(direction[1]) < -0.95 for direction in directions))
        self.assertTrue(
            all(
                max(abs(float(direction[0])), abs(float(direction[1]))) > 0.95
                for direction in directions
            )
        )

    def test_face_first_defers_initially_approaching_side_pass_to_obb_sweep(self):
        """方向投影不能提前删除具有横向净空的侧面经过方案。"""

        occupancy = build_occupancy(
            "clutter_02",
            box_points(
                [0.262825, 0.011301, 0.098721],
                [0.018073, 0.022592, 0.048721],
                seed=509,
            ),
        )
        blocker = ClutterAABB(
            name="clutter_02",
            geom_id=2,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        target_min = np.array([0.283899, -0.005796, 0.050000])
        target_max = np.array([0.307899, 0.018204, 0.075000])
        diagnostics: dict[str, object] = {}

        directions = push_clearance.face_first_push_directions(
            blocker,
            0.5 * (target_min[:2] + target_max[:2]),
            0.014,
            "fixed_root",
            target_bounds=(target_min, target_max),
            contact_height=0.124,
            target_top=float(target_max[2]),
            diagnostics=diagnostics,
        )

        self.assertTrue(any(float(direction[1]) < -0.95 for direction in directions))
        deferred = [
            face
            for face in diagnostics["face_evaluations"]
            if face.get("direction_projection_deferred_to_swept_obb")
        ]
        self.assertGreaterEqual(len(deferred), 1)

    def test_face_first_push_diagnostics_explain_every_rejected_face(self):
        """正推面全部失败时，日志必须说明四个面分别为何被拒绝。"""

        occupancy = build_occupancy(
            "clutter_00",
            box_points([0.265, 0.0, 0.10], [0.020, 0.025, 0.050], seed=92),
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        diagnostics: dict[str, object] = {}

        directions = push_clearance.face_first_push_directions(
            blocker,
            np.array([0.265, 0.0]),
            1.0,
            "fixed_root",
            contact_height=0.080,
            target_top=0.080,
            diagnostics=diagnostics,
        )

        self.assertEqual(directions, [])
        self.assertEqual(diagnostics["evaluated_faces"], 4)
        self.assertEqual(diagnostics["accepted_faces"], 0)
        self.assertEqual(diagnostics["rejected_faces"], 4)
        self.assertEqual(
            diagnostics["rejection_counts"],
            {"approach_enters_target_keepout": 4},
        )
        self.assertTrue(
            all(
                "approach_distance_to_target" in face
                and "target_keepout" in face
                for face in diagnostics["face_evaluations"]
            )
        )

    def test_push_target_bounds_ignore_sparse_rgbd_outliers(self):
        """孤立目标噪点不得放大清障保护半径或目标顶部。"""

        clean = box_points(
            [0.299, 0.0, 0.0625],
            [0.012, 0.012, 0.0125],
            count=1200,
            seed=203,
        )
        noisy = np.vstack(
            (
                clean,
                np.array(
                    [
                        [0.440, 0.180, 0.130],
                        [np.nan, 0.0, 0.070],
                    ]
                ),
            )
        )

        robust_min, robust_max = push_planning._target_aabb(noisy)
        raw_finite = noisy[np.all(np.isfinite(noisy), axis=1)]

        self.assertGreater(raw_finite[:, 0].max(), 0.40)
        self.assertGreater(raw_finite[:, 2].max(), 0.12)
        self.assertLess(robust_max[0], 0.315)
        self.assertLess(robust_max[2], 0.076)
        self.assertGreater(robust_min[0], 0.285)
        self.assertLess(
            push_planning.effective_target_keepout(robust_min, robust_max),
            0.020,
        )

    def test_scale_aware_contact_uses_root_for_tall_single_blocker(self):
        """79 mm 高障碍不应让小夹垫先于爪根接触。"""

        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=np.empty((0, 3), dtype=float),
            mins=np.array([0.174, 0.172, cfg.PLAT_TOP]),
            maxs=np.array([0.225, 0.206, cfg.PLAT_TOP + 0.079]),
        )

        self.assertEqual(
            push_clearance.scale_aware_push_contact_mode(blocker, 1, 0.079),
            "fixed_root",
        )
        self.assertAlmostEqual(push_clearance._push_grip_target("fixed_root"), 0.0)
        self.assertAlmostEqual(
            push_clearance._push_grip_target("fixed_pad"),
            cfg.CLUTTER_PUSH_GRIP_TARGET,
        )
        self.assertEqual(
            set(push_clearance.push_contact_geom_names("fixed_root")),
            {"fixed_root_col", "moving_root_col"},
        )

    def test_workspace_push_radius_adds_observation_uncertainty_buffer(self):
        occupancy = build_occupancy(
            "clutter_00",
            box_points([0.25, 0.0, 0.080], [0.020, 0.020, 0.025], seed=39),
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        planning_radius = push_clearance.workspace_push_planning_radius(blocker, 0.060)
        self.assertGreater(planning_radius, 0.060)
        self.assertLessEqual(
            planning_radius,
            0.060 + cfg.TARGET_WORKSPACE_UNCERTAINTY_BUFFER_MAX,
        )
        proxy = push_clearance.conservative_push_proxy(blocker)
        self.assertEqual(push_clearance.workspace_push_planning_radius(proxy, 0.060), 0.060)
        # The planner must retain the original blocker as the uncertainty source
        # even though the raw-bounds proxy itself deliberately has no OBB.
        source = inspect.getsource(push_clearance.plan_local_clear_push)
        self.assertIn("uncertainty_source_blocker", source)

    def test_push_platform_gate_distinguishes_nominal_from_observation_margin(self):
        """名义 OBB 可留在平台上时，低观测裕量仍应要求补扫。"""

        occupancy = build_occupancy(
            "clutter_00",
            box_points([0.280, 0.0, 0.080], [0.020, 0.020, 0.025], seed=93),
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        current_max_x = float(np.max(occupancy.obb_corners_xy[:, 0]))
        nominal_limit = (
            float(cfg.PLATFORM_X_RANGE[1])
            - float(cfg.CLUTTER_PLATFORM_KEEP_MARGIN)
        )
        translation = np.array(
            [nominal_limit - current_max_x - 0.001, 0.0],
            dtype=float,
        )

        gate = push_clearance.push_platform_safety_gate((blocker,), translation)

        self.assertTrue(gate["nominal_ok"])
        self.assertFalse(gate["envelope_ok"])
        self.assertGreater(gate["uncertainty_buffers"]["clutter_00"], 0.001)

    def test_push_platform_gate_does_not_inflate_unchanged_transverse_axis(self):
        """A +Y continuation must not invent a new lateral X-edge risk."""

        occupancy = build_occupancy(
            "clutter_00",
            box_points([0.155, 0.0, 0.080], [0.020, 0.020, 0.025], seed=95),
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        with patch.object(cfg, "PLATFORM_X_RANGE", (0.124, 0.340)), patch.object(
            cfg, "PLATFORM_Y_RANGE", (-0.272, 0.288)
        ):
            gate = push_clearance.push_platform_safety_gate(
                (blocker,),
                np.array([0.0, 0.050], dtype=float),
            )

        self.assertTrue(gate["nominal_ok"])
        self.assertTrue(gate["envelope_ok"])
        self.assertEqual("forward_longitudinal_only", gate["uncertainty_model"])
        self.assertEqual(0.0, gate["transverse_uncertainty_buffer"])

    def test_push_platform_gate_accepts_existing_sub_margin_transverse_support(self):
        """+Y 直推不应因未变的 X 间距少于基础余量而被拒绝。"""

        occupancy = build_occupancy(
            "clutter_00",
            box_points([0.176, 0.210, 0.080], [0.018, 0.028, 0.025], seed=96),
        )
        occupancy = dataclasses.replace(
            occupancy,
            obb_center_xy=np.array([0.175893, 0.209646], dtype=float),
            obb_axes_xy=np.eye(2, dtype=float),
            obb_half_xy=np.array([0.017935, 0.027786], dtype=float),
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        with patch.object(cfg, "PLATFORM_X_RANGE", (0.148, 0.332)), patch.object(
            cfg, "PLATFORM_Y_RANGE", (-0.272, 0.272)
        ):
            gate = push_clearance.push_platform_safety_gate(
                (blocker,),
                np.array([0.0, 0.012], dtype=float),
            )

        self.assertTrue(gate["nominal_ok"])
        self.assertTrue(gate["envelope_ok"])
        self.assertEqual([0.0, cfg.CLUTTER_PLATFORM_KEEP_MARGIN], gate["axis_margins"])

    def test_low_margin_diagnostic_reuses_existing_refinement_request(self):
        """低裕量规划失败只产生现有补扫请求，不创建第二套状态。"""

        occupancy = build_occupancy(
            "clutter_00",
            box_points([0.24, 0.0, 0.09], [0.025, 0.020, 0.040], seed=94),
        )
        diagnostics = {
            "clutter_00": {
                "reason": "blocker_geometry_refinement_required",
                "blocker": "clutter_00",
                "force_geometry_refinement": True,
                "geometry_refinement_trigger": "push_route_observation_margin",
            }
        }
        signal = push_clearance.first_geometry_refinement_signal(diagnostics)
        self.assertIs(signal, diagnostics["clutter_00"])

        request = easy_runner.make_blocker_geometry_refinement_request(
            {
                "occupancies": {"clutter_00": occupancy},
                "views": [],
                "_raw_view_outputs": [object()],
                "scene_epoch": 3,
            },
            {**signal, "pushes": [], "relocations": []},
            {},
        )
        self.assertIsNotNone(request)
        self.assertEqual(request["blocker"], "clutter_00")
        self.assertEqual(request["scene_epoch"], 3)
        self.assertEqual(request["trigger"], "push_route_observation_margin")
        self.assertTrue(request["force_refinement"])
        refinement_source = inspect.getsource(easy_runner.perceive_easy_scene)
        self.assertIn('and not bool(report["forced"])', refinement_source)

    def test_completed_refinement_is_forwarded_to_push_planners(self):
        """同 epoch 的充分补扫必须抑制重复补扫请求。"""

        scan = {
            "scene_epoch": 4,
            "blocker_geometry_refinement_records": {
                "clutter_00": {
                    "scene_epoch": 4,
                    "performed": True,
                    "after": {"sufficient": True},
                }
            },
        }
        self.assertTrue(
            easy_runner.blocker_geometry_refinement_completed(scan, "clutter_00")
        )
        scan["scene_epoch"] = 5
        self.assertFalse(
            easy_runner.blocker_geometry_refinement_completed(scan, "clutter_00")
        )
        scan["scene_epoch"] = 4
        record = scan["blocker_geometry_refinement_records"]["clutter_00"]
        for performed, sufficient in ((False, True), (True, False)):
            record["performed"] = performed
            record["after"]["sufficient"] = sufficient
            self.assertFalse(
                easy_runner.blocker_geometry_refinement_completed(scan, "clutter_00")
            )

        source = inspect.getsource(easy_runner.execute_local_clear)
        planner_names = {"plan_local_clear_push", "plan_target_reveal_push"}
        calls = [
            node for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in planner_names
        ]
        self.assertEqual({call.func.attr for call in calls}, planner_names)
        for call in calls:
            forwarding = next(
                (arg.value for arg in call.keywords if arg.arg == "geometry_refinement_completed"),
                None,
            )
            self.assertIsInstance(forwarding, ast.Call)
            self.assertEqual(forwarding.func.id, "blocker_geometry_refinement_completed")

        for planner in (push_clearance.plan_local_clear_push, push_clearance.plan_target_reveal_push):
            planner_source = inspect.getsource(planner)
            self.assertIn(
                "low_observation_margin and not geometry_refinement_completed",
                planner_source,
            )
            self.assertIn(
                "geometry_refinement_completed=geometry_refinement_completed",
                planner_source,
            )

    def test_reveal_refinement_completion_preserves_platform_rejection(self):
        """补扫完成只消除重复申请，不放行有平台风险的任何接触模式。"""

        occupancy = build_occupancy(
            "clutter_00",
            box_surface_points([0.24, 0.0, 0.09], [0.025, 0.020, 0.040]),
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        seed = np.zeros(6, dtype=np.float64)
        for nominal_ok in (False, True):
            for completed in (False, True):
                with self.subTest(nominal_ok=nominal_ok, completed=completed):
                    diagnostics = {}
                    with (
                        patch.object(push_planning, "blocker_push_readiness", return_value=(True, "ok")),
                        patch.object(push_planning, "fixed_root_roll_seed_candidates", return_value=[seed]),
                        patch.object(push_planning, "fixed_pad_roll_seed_candidates", return_value=[seed]),
                        patch.object(push_planning, "_reveal_search_variants", return_value=[(0.0, 0.5, 0.05, 0.07, 90.0, 0)]),
                        patch.object(cfg, "BLOCKER_REVEAL_SHOVES", (0.035,)),
                        patch.object(push_planning, "push_platform_safety_gate", return_value={"nominal_ok": nominal_ok, "envelope_ok": False}),
                        patch.object(push_planning, "solve_push_waypoints") as solve,
                    ):
                        plan = push_planning.plan_target_reveal_push(
                            object(), object(), blocker, seed,
                            [{"blocker": "clutter_00", "away_direction": [1.0, 0.0]}],
                            diagnostics=diagnostics,
                            geometry_refinement_completed=completed,
                        )
                    self.assertIsNone(plan)
                    solve.assert_not_called()
                    request_expected = nominal_ok and not completed
                    self.assertEqual(
                        diagnostics["force_geometry_refinement"], request_expected
                    )
                    self.assertEqual(
                        diagnostics["geometry_refinement_completed"], completed
                    )
                    expected_reason = (
                        "blocker_geometry_refinement_required"
                        if request_expected else "no_safe_reveal_push_candidate"
                    )
                    self.assertEqual(diagnostics["reason"], expected_reason)
                    attempts = diagnostics["joint_contact_selection"]["attempts"]
                    self.assertGreater(len(attempts), 1)
                    self.assertTrue(all(a["reason"] == expected_reason for a in attempts))
                    self.assertIsNone(
                        diagnostics["joint_contact_selection"]["selected_mode"]
                    )

    def test_direct_grasp_opportunity_is_opt_in_and_once_per_scene_epoch(self):
        """直接抓取默认关闭；显式开启后每个 scene epoch 只允许一次。"""

        args = SimpleNamespace(
            min_target_points=80,
            min_exposure_surface_ratio=0.70,
            stop_after_target_exposed=False,
        )
        scan = {
            "target_points": np.zeros((700, 3), dtype=np.float64),
            "target_uncertainty": {"unknown_surface_ratio": 1.0},
        }
        intruders = [(Mock(name="clutter_00"), 0.01)]

        self.assertFalse(
            easy_runner.direct_grasp_opportunity_ready(
                scan,
                args,
                intruders,
                scene_epoch=2,
                attempted_epochs=set(),
            )
        )

        with patch.object(
            cfg, "DIRECT_GRASP_BEFORE_WORKSPACE_CLEAR_ENABLED", True
        ):
            self.assertTrue(
                easy_runner.direct_grasp_opportunity_ready(
                    scan,
                    args,
                    intruders,
                    scene_epoch=2,
                    attempted_epochs=set(),
                )
            )
            self.assertFalse(
                easy_runner.direct_grasp_opportunity_ready(
                    scan,
                    args,
                    intruders,
                    scene_epoch=2,
                    attempted_epochs={2},
                )
            )
            args.stop_after_target_exposed = True
            self.assertFalse(
                easy_runner.direct_grasp_opportunity_ready(
                    scan,
                    args,
                    intruders,
                    scene_epoch=3,
                    attempted_epochs=set(),
                )
            )

        source = inspect.getsource(easy_runner.run)
        self.assertIn(
            "workspace_intruders and not direct_grasp_probe_this_cycle",
            source,
        )
        self.assertIn(
            "not direct_grasp_probe_this_cycle",
            source,
        )
        self.assertIn(
            'args.selection_mode == "geometric"',
            source,
        )
        self.assertNotIn("grasp_retry_prior_scan = scan", source)
        self.assertIn("target_observation_retry_context", source)
        self.assertGreaterEqual(source.count("target_observation_retry_context"), 3)
        self.assertIn("stationary_prior_scan=(", source)
        self.assertIn("else retry_prior_scan", source)
        self.assertIn("else retry_revisit_views", source)
        self.assertIn("observation_retry_prior_scan = None", source)
        self.assertIn(
            '"next": "revisit_target_views_then_workspace_clear"',
            source,
        )

    def test_reachable_route_blocker_requests_one_bounded_corridor_clear(self):
        """可达抓取通道仅被障碍挡住时，应输出可审计的短推请求。"""

        args = SimpleNamespace(
            selection_mode="geometric",
            geometric_axis_fallback=False,
            failed_candidate_signatures=[],
            blocker_axis_hard_threshold=0.92,
            max_geometric_pre_err=0.018,
            max_geometric_grasp_err=0.014,
            blocker_axis_weight=0.0,
        )
        blocked_choice = SimpleNamespace(
            source="graspnet",
            feasible=False,
            score=-0.7,
            index=12,
            pose=np.eye(4),
            engage=np.array([0.20, 0.03, 0.07]),
            jaw=np.array([0.0, 1.0, 0.0]),
            pre_err=0.001,
            grasp_err=0.001,
            preclose_path_safe=False,
            preclose_blocking_geom="moving_root_col",
            preclose_blocking_obstacle="clutter_00",
            preclose_blocking_segment="pregrasp_route",
            preclose_route_mode="unavailable",
            preclose_path_sample=7,
            preclose_path_sample_count=20,
            preclose_joint_fraction=7.0 / 19.0,
            preclose_minimum_signed_clearance=-0.0015,
            preclose_nominal_clearance=0.0,
            preclose_safety_margin=0.001,
            preclose_estimated_penetration=0.0015,
            preclose_clearance_reference="observed_obstacle_occupancy",
            closure_feasible=True,
            closure_width_error=0.0,
            predicted_target_shift=0.0,
            pad_proxy_contacts_fixed=1,
            pad_proxy_contacts_moving=1,
            side_center_offset_norm=0.0,
            center_distance=0.0,
        )
        with (
            patch.object(
                easy_runner.shape_runner,
                "candidate_choices",
                return_value=[blocked_choice],
            ),
            patch.object(
                easy_runner,
                "choice_clutter_conflict",
                return_value=(False, None),
            ),
            patch.object(
                easy_runner,
                "blocker_axis_penalty",
                return_value=(0.0, None),
            ),
            patch.object(easy_runner.shape_runner, "print_stage"),
        ):
            for source_name in ("graspnet", "geometric_axis_fallback"):
                with self.subTest(source=source_name):
                    blocked_choice.source = source_name
                    selected = easy_runner.select_candidate_with_easy_constraints(
                        Mock(),
                        Mock(),
                        Mock(),
                        [np.eye(4)],
                        np.zeros((3, 3)),
                        {"clutter": [SimpleNamespace(name="clutter_00")]},
                        args,
                    )

                    self.assertIsNone(selected)
                    request = args.grasp_candidate_diagnostics_history[-1][
                        "grasp_corridor_clear_request"
                    ]
                    self.assertEqual(request["blocker"], "clutter_00")
                    self.assertEqual(request["candidate_index"], 12)
                    self.assertEqual(request["candidate_source"], source_name)
                    self.assertEqual(request["blocking_geom"], "moving_root_col")
                    self.assertEqual(
                        request["policy"], "bounded_short_push_then_rescan"
                    )
                    detail = args.grasp_candidate_diagnostics_history[-1][
                        "rejection_details"
                    ][0]
                    self.assertEqual(detail["path_sample"], 7)
                    self.assertEqual(detail["path_sample_count"], 20)
                    self.assertAlmostEqual(
                        detail["minimum_signed_clearance"], -0.0015
                    )
                    self.assertAlmostEqual(detail["safety_margin"], 0.001)
                    self.assertAlmostEqual(detail["estimated_penetration"], 0.0015)
                    self.assertEqual(
                        detail["clearance_reference"],
                        "observed_obstacle_occupancy",
                    )
                    self.assertTrue(detail["corridor_request_eligible"])
                    self.assertIsNone(detail["corridor_request_rejection"])

    def test_grasp_corridor_clear_forces_selected_blocker_push_only(self):
        """抓取通道请求不得被搬移策略或另一障碍抢走。"""

        blocker_0 = SimpleNamespace(
            name="clutter_00",
            occupancy=SimpleNamespace(uncertain=False),
        )
        blocker_1 = SimpleNamespace(
            name="clutter_01",
            occupancy=SimpleNamespace(uncertain=False),
        )
        assessment = SimpleNamespace(
            preferred_action="relocate",
            fallback_action=None,
            to_log=lambda: {"preferred": "relocate"},
        )
        scan = {
            "target_points": np.ones((700, 3)),
            "space_search": {"reveal_required": False},
            "clutter": [blocker_0, blocker_1],
            "grasp_blockers": [blocker_0, blocker_1],
            "grasp_corridor_clear_request": {
                "blocker": "clutter_01",
                "candidate_index": 8,
            },
        }
        with (
            patch.object(
                blocker_action_policy,
                "rank_blocker_actions",
                return_value=[(blocker_0, assessment), (blocker_1, assessment)],
            ),
            patch.object(
                easy_runner,
                "execute_local_clear",
                return_value=(
                    True,
                    {
                        "blocker": "clutter_01",
                        "strategy": "grasp_corridor_clear",
                        "pushes": [{"status": "ok"}],
                    },
                ),
            ) as clear_mock,
            patch.object(easy_runner, "execute_blocker_relocation") as relocate_mock,
        ):
            acted, result = easy_runner.execute_size_aware_clear(
                object(), object(), object(), scan, SimpleNamespace()
            )

        self.assertTrue(acted)
        self.assertEqual(result["blocker"], "clutter_01")
        self.assertEqual(result["strategy"], "grasp_corridor_clear")
        clear_mock.assert_called_once()
        self.assertEqual(
            clear_mock.call_args.kwargs["preferred_blocker_names"],
            ["clutter_01"],
        )
        relocate_mock.assert_not_called()

    def test_grasp_corridor_planner_keeps_short_push_budget(self):
        """通道短推只替换距离目标，不得绕过既有安全规划器。"""

        source = inspect.getsource(push_clearance.plan_local_clear_push)
        self.assertIn("GRASP_CORRIDOR_SHORT_CLEAR_MAX_PUSH", source)
        self.assertIn("workspace_radius = (", source)
        self.assertIn('"grasp_corridor_clear"', source)
        self.assertLessEqual(cfg.GRASP_CORRIDOR_SHORT_CLEAR_MAX_PUSH, 0.025)
        supervisor = easy_runner.task_supervisor.TemporalTaskSupervisor()
        directive = supervisor.decide(
            easy_runner.task_supervisor.TaskEvidence(
                point=easy_runner.task_supervisor.DecisionPoint.POST_GRASP,
                cycle=1,
                scene_epoch=0,
                direct_grasp_probe=True,
                corridor_clear_requested=True,
                clearing_enabled=True,
                max_scene_actions=1,
            )
        )
        self.assertEqual(
            easy_runner.task_supervisor.TaskDirectiveKind.REACTIVE_CLEAR,
            directive.kind,
        )
        self.assertEqual("direct_grasp_corridor_clear_required", directive.reason)

        request = {"grasp_corridor_clear_request": {"blocker": "clutter_00"}}
        self.assertEqual(
            easy_runner.bounded_grasp_corridor_clear_request(request, 0),
            {"blocker": "clutter_00"},
        )
        self.assertIsNone(
            easy_runner.bounded_grasp_corridor_clear_request(
                request,
                cfg.GRASP_CORRIDOR_SHORT_CLEAR_MAX_ACTIONS,
            )
        )

    def test_blocked_corridor_zero_distance_still_gets_minimum_nudge(self):
        """抓取扫掠已确认受阻时，目标保护区距离为零仍需最小短推。"""

        minimum = cfg.CLUTTER_MIN_PUSH_TRAVEL
        maximum = cfg.GRASP_CORRIDOR_SHORT_CLEAR_MAX_PUSH
        self.assertAlmostEqual(
            push_clearance.bounded_grasp_corridor_travel(0.0, minimum, maximum),
            minimum,
        )
        self.assertAlmostEqual(
            push_clearance.bounded_grasp_corridor_travel(
                minimum * 1.5,
                minimum,
                maximum,
            ),
            minimum * 1.5,
        )
        self.assertAlmostEqual(
            push_clearance.bounded_grasp_corridor_travel(1.0, minimum, maximum),
            maximum,
        )
        self.assertIsNone(
            push_clearance.bounded_grasp_corridor_travel(None, minimum, maximum)
        )

    def test_corridor_refinement_precedes_size_aware_fallback(self):
        """短清障先补扫；仍不可推时应返回尺寸感知策略。"""

        self.assertTrue(
            easy_runner.preserve_corridor_refinement_request(
                {"reason": "blocker_geometry_refinement_required"}
            )
        )
        self.assertFalse(
            easy_runner.preserve_corridor_refinement_request(
                {"reason": "no_safe_push_candidate"}
            )
        )
        source = inspect.getsource(easy_runner.execute_local_clear)
        self.assertIn("return_to_size_aware_policy", source)
        self.assertNotIn('"outcome": "full_workspace_plan"', source)

    def test_corridor_request_survives_only_stationary_refinement(self):
        """纯规划补扫应保留通道意图，没有请求时不应创建虚假状态。"""

        request = {
            "blocker": "clutter_00",
            "candidate_index": -206,
            "policy": "bounded_short_push_then_rescan",
        }
        refined: dict[str, object] = {}
        self.assertTrue(
            easy_runner.retain_stationary_corridor_request(
                {"grasp_corridor_clear_request": request},
                refined,
            )
        )
        self.assertEqual(refined["grasp_corridor_clear_request"], request)
        self.assertTrue(
            refined["grasp_corridor_request_retained_after_refinement"]
        )

        untouched: dict[str, object] = {}
        self.assertFalse(
            easy_runner.retain_stationary_corridor_request({}, untouched)
        )
        self.assertNotIn("grasp_corridor_clear_request", untouched)

        explicit_request = {
            "blocker": "clutter_01",
            "candidate_index": -7,
        }
        explicit_refined: dict[str, object] = {}
        self.assertTrue(
            easy_runner.retain_stationary_corridor_request(
                {"grasp_corridor_clear_request": request},
                explicit_refined,
                explicit_request=explicit_request,
            )
        )
        self.assertEqual(
            explicit_refined["grasp_corridor_clear_request"],
            explicit_request,
        )

    def test_visible_face_center_shift_is_scaled_by_object_size(self):
        center = np.array([0.264, 0.022, 0.078])
        points = box_points(center, [0.022, 0.024, 0.028])
        occupancy = build_occupancy(
            "clutter_00",
            points,
            view_centers=np.array(
                [
                    center + [-0.022, 0.0, 0.0],
                    center + [0.022, 0.0, 0.0],
                    center + [0.0, -0.024, 0.0],
                    center + [0.0, 0.024, 0.0],
                ]
            ),
            center_spread_limit=0.015,
            center_spread_relative_limit=0.85,
        )
        self.assertGreater(occupancy.center_spread, 0.015)
        self.assertLess(occupancy.center_spread, occupancy.center_spread_limit)
        self.assertFalse(occupancy.uncertain)

    def test_push_ik_uses_fixed_root_site_and_broad_root_assembly(self):
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        data = mujoco.MjData(model)
        self.assertEqual(push_clearance.push_contact_mode(), "fixed_root")
        self.assertEqual(
            push_clearance._push_position_site_name(model),
            "fixed_root_push",
        )
        names = {
            model.geom(geom_id).name
            for geom_id in push_clearance._push_contact_geom_ids(
                model,
                "fixed_root",
            )
        }
        self.assertEqual(names, {"fixed_root_col", "moving_root_col"})

        forbidden = {
            model.geom(geom_id).name
            for geom_id in push_clearance._push_forbidden_contact_geom_ids(
                model,
                "fixed_root",
            )
        }
        self.assertEqual(
            forbidden,
            {"fixed_pad_col", "moving_pad_col"},
        )
        self.assertEqual(
            cfg.CLUTTER_PUSH_GRIP_TARGET,
            push_clearance.PUSH_GRIP_CLOSED,
        )
        self.assertLess(cfg.CLUTTER_PUSH_GRIP_TARGET, eval_shapes.GRIP_OPEN)
        self.assertEqual(cfg.CLUTTER_PUSH_IK_MAX_ERR, 0.010)
        self.assertEqual(cfg.CLUTTER_PUSH_ROTATION_WEIGHT, 0.10)
        self.assertGreaterEqual(cfg.CLUTTER_PUSH_MIN_AXIS_ALIGNMENT, 0.97)
        self.assertEqual(cfg.TARGET_SEARCH_CONSERVATIVE_PUSH_CONTACT_FRACTION, 0.60)

        data.qpos[:6] = np.array([*eval_shapes.HOME[:5], cfg.CLUTTER_PUSH_GRIP_TARGET])
        mujoco.mj_forward(model, data)
        root_site = data.site_xpos[model.site("fixed_root_push").id]
        root_geom = data.geom_xpos[model.geom("fixed_root_col").id]
        np.testing.assert_allclose(root_site, root_geom, atol=1e-9)
        self.assertEqual(cfg.CLUTTER_PUSH_ROOT_HALF_DEPTH, 0.006)
        self.assertEqual(push_clearance._push_contact_gap(), 0.015)
        self.assertEqual(
            push_clearance._push_position_site_name(model, "fixed_pad"),
            "fixed_pad",
        )
        self.assertEqual(
            push_clearance._push_position_site_name(model, "fixed_root"),
            "fixed_root_push",
        )
        self.assertEqual(
            push_clearance._push_position_site_name(model, "fixed_finger"),
            "fixed_finger_push",
        )
        finger_site = data.site_xpos[model.site("fixed_finger_push").id]
        finger_geom = data.geom_xpos[model.geom("fixed_finger_col").id]
        np.testing.assert_allclose(finger_site, finger_geom, atol=1e-9)
        self.assertEqual(
            set(push_planning.push_contact_geom_names("fixed_finger")),
            {
                "fixed_root_col",
                "moving_root_col",
                "fixed_finger_col",
                "moving_finger_col",
                "fixed_pad_col",
                "moving_pad_col",
            },
        )
        finger_execution_ids = push_clearance._push_contact_geom_ids(
            model,
            "fixed_finger",
        )
        self.assertIn(model.geom("fixed_finger_col").id, finger_execution_ids)
        self.assertIn(model.geom("moving_finger_col").id, finger_execution_ids)
        self.assertTrue(
            any(
                not model.geom(geom_id).name
                and model.body(model.geom_bodyid[geom_id]).name == "gripper"
                for geom_id in finger_execution_ids
            )
        )
        self.assertEqual(
            push_planning.direct_blocker_runtime_guarded_bodies(
                "fixed_finger",
                1,
                "pre_to_contact",
            ),
            ("gripper",),
        )
        self.assertEqual(
            push_planning.direct_blocker_runtime_guarded_bodies(
                "fixed_finger",
                2,
                "pre_to_contact",
            ),
            (),
        )
        self.assertEqual(
            set(push_planning.push_forbidden_contact_geom_names("fixed_finger")),
            set(),
        )
        self.assertEqual(
            push_clearance._push_contact_gap("fixed_finger"),
            cfg.CLUTTER_PUSH_FINGER_HALF_DEPTH
            + cfg.CLUTTER_PUSH_PRECONTACT_FACE_GAP,
        )
        self.assertEqual(
            push_clearance._push_contact_gap("fixed_pad"),
            cfg.CLUTTER_PUSH_PAD_CONTACT_GAP,
        )
        fixed = data.site_xpos[model.site("fixed_pad").id]
        moving = data.site_xpos[model.site("moving_pad").id]
        self.assertLess(np.linalg.norm(moving - fixed), 0.045)
        fixed_pad_geom = model.geom("fixed_pad_col").id
        target_probe_points = np.repeat(
            data.geom_xpos[fixed_pad_geom][None, :],
            4,
            axis=0,
        )
        point_diagnostics = {}
        reason = push_clearance._target_push_contact_reason(
            mujoco,
            model,
            data.qpos[:6],
            target_probe_points,
            diagnostics=point_diagnostics,
        )
        self.assertIsNotNone(reason)
        self.assertTrue(reason.startswith("target_geometry:"))
        point_audit = point_diagnostics["target_clearance"]
        self.assertEqual(point_audit["measurement_source"], "observed_target_points")
        self.assertEqual(point_audit["robot_geom"], "fixed_pad_col")
        self.assertLess(point_audit["minimum_signed_clearance"], 0.0)
        self.assertGreater(point_audit["estimated_penetration"], 0.0)
        self.assertAlmostEqual(
            point_audit["safety_margin"],
            cfg.CLUTTER_PUSH_TARGET_GEOMETRY_MARGIN,
        )

        root_center = np.asarray(
            data.geom_xpos[model.geom("fixed_root_col").id], dtype=float
        )
        target_occupancy = build_occupancy(
            "target",
            box_points(root_center, [0.018, 0.018, 0.012], count=200),
            min_points=3,
        )
        occupancy_diagnostics = {}
        occupancy_reason = push_clearance._target_push_contact_reason(
            mujoco,
            model,
            data.qpos[:6],
            None,
            target_occupancy=target_occupancy,
            diagnostics=occupancy_diagnostics,
        )
        self.assertIsNotNone(occupancy_reason)
        self.assertTrue(occupancy_reason.startswith("target_occupancy:"))
        occupancy_audit = occupancy_diagnostics["target_clearance"]
        self.assertEqual(
            occupancy_audit["measurement_source"],
            "observed_target_occupancy",
        )
        self.assertEqual(occupancy_audit["occupancy_name"], "target")
        self.assertEqual(occupancy_audit["robot_geom"], "fixed_root_col")
        self.assertAlmostEqual(
            occupancy_audit["safety_margin"],
            cfg.CLUTTER_PUSH_TARGET_GEOMETRY_MARGIN,
        )
        self.assertLessEqual(occupancy_audit["minimum_signed_clearance"], 0.0)
        self.assertGreaterEqual(occupancy_audit["estimated_penetration"], 0.0)

    def test_push_runtime_guard_includes_platform_target_and_clutter(self):
        """清障执行守卫不得漏掉平台、目标或障碍。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        names = {
            str(model.geom(geom_id).name)
            for geom_id in push_execution._push_guard_geom_ids(model)
        }
        self.assertIn("platform", names)
        self.assertIn("target", names)
        self.assertTrue(any(name.startswith("clutter_") for name in names))

    def test_pad_collision_proxies_are_compact_without_moving_contact_plane(self):
        """夹垫只缩小切向体积；闭合轴厚度、中心和接触 site 必须保持标定。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        expected_size = np.array([0.00175, 0.0020, 0.0020], dtype=float)
        for geom_name, site_name in (
            ("fixed_pad_col", "fixed_pad"),
            ("moving_pad_col", "moving_pad"),
        ):
            geom_id = model.geom(geom_name).id
            site_id = model.site(site_name).id
            np.testing.assert_allclose(model.geom_size[geom_id], expected_size)
            np.testing.assert_allclose(
                data.geom_xpos[geom_id],
                data.site_xpos[site_id],
                atol=1e-9,
            )

    def test_moving_root_graze_is_bounded_to_single_fixed_root_shoves(self):
        """活动根部浅擦碰只适用于单障碍 fixed-root 推动。"""

        with (
            patch.object(cfg, "CLUTTER_PUSH_MOVING_ROOT_GRAZE_ENABLED", True),
            patch.object(cfg, "CLUTTER_PUSH_ROOT_CONTACT_ASSEMBLY", False),
            patch.object(
                cfg,
                "CLUTTER_PUSH_MOVING_ROOT_GRAZE_TOLERANCE",
                0.001,
            ),
        ):
            self.assertEqual(
                push_clearance.moving_root_shove_graze_tolerance(
                    "fixed_root",
                    1,
                ),
                0.001,
            )
            self.assertEqual(
                push_clearance.moving_root_shove_graze_tolerance(
                    "fixed_root",
                    2,
                ),
                0.0,
            )
            self.assertEqual(
                push_clearance.moving_root_shove_graze_tolerance(
                    "fixed_pad",
                    1,
                ),
                0.0,
            )

    def test_root_assembly_replaces_redundant_moving_root_graze(self):
        """活动爪根已属计划组件时，不应再获得一套重复的浅擦碰特权。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        self.assertEqual(
            {
                model.geom(geom_id).name
                for geom_id in push_clearance._push_contact_geom_ids(
                    model,
                    "fixed_root",
                )
            },
            {"fixed_root_col", "moving_root_col"},
        )
        self.assertEqual(
            {
                model.geom(geom_id).name
                for geom_id in push_clearance._moving_root_graze_geom_ids(
                    model,
                    "fixed_root",
                    1,
                )
            },
            set(),
        )
        self.assertEqual(
            push_clearance._moving_root_graze_geom_ids(
                model,
                "fixed_root",
                2,
            ),
            set(),
        )

    def test_wrist_graze_is_bounded_to_single_fixed_root_shoves(self):
        """手腕容差只能选中 wrist 碰撞体，不能扩展到成组推动。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        wrist_ids = push_clearance._wrist_graze_geom_ids(
            model,
            "fixed_root",
            1,
        )
        self.assertTrue(wrist_ids)
        self.assertTrue(
            all(
                model.body(model.geom_bodyid[geom_id]).name == "wrist"
                for geom_id in wrist_ids
            )
        )
        self.assertEqual(
            push_clearance._wrist_graze_geom_ids(model, "fixed_root", 2),
            set(),
        )
        self.assertEqual(
            push_clearance._wrist_graze_geom_ids(model, "fixed_pad", 1),
            set(),
        )

    def test_postcontact_root_relaxation_is_single_fixed_root_only(self):
        """临时根部许可只适用于单障碍 fixed-root 推动期。"""

        with patch.object(
            cfg,
            "CLUTTER_PUSH_POSTCONTACT_ROOT_CONTACT_RELAXED",
            True,
        ):
            self.assertTrue(
                push_clearance.postcontact_root_contact_allowed("fixed_root", 1)
            )
            self.assertFalse(
                push_clearance.postcontact_root_contact_allowed("fixed_pad", 1)
            )
            self.assertFalse(
                push_clearance.postcontact_root_contact_allowed("fixed_root", 2)
            )
        with patch.object(
            cfg,
            "CLUTTER_PUSH_POSTCONTACT_ROOT_CONTACT_RELAXED",
            False,
        ):
            self.assertFalse(
                push_clearance.postcontact_root_contact_allowed("fixed_root", 1)
            )

    def test_postcontact_root_ids_match_the_planned_root_assembly(self):
        """推动期可接触根部应与计划声明的宽接触组件一致。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        roots = {
            model.geom(geom_id).name
            for geom_id in push_clearance._postcontact_root_contact_geom_ids(
                model,
                "fixed_root",
                1,
            )
        }
        self.assertEqual(roots, {"fixed_root_col", "moving_root_col"})
        planned = {
            model.geom(geom_id).name
            for geom_id in push_clearance._push_contact_geom_ids(
                model,
                "fixed_root",
            )
        }
        self.assertEqual(planned, {"fixed_root_col", "moving_root_col"})

    def test_postcontact_pad_proxy_ignore_is_single_fixed_root_only(self):
        """夹垫代理只在单障碍 fixed-root 接触后退出判定。"""

        with patch.object(
            cfg,
            "CLUTTER_PUSH_POSTCONTACT_PAD_PROXY_CONTACT_IGNORED",
            True,
        ):
            self.assertTrue(
                push_clearance.postcontact_pad_proxy_contact_ignored(
                    "fixed_root", 1
                )
            )
            self.assertFalse(
                push_clearance.postcontact_pad_proxy_contact_ignored(
                    "fixed_pad", 1
                )
            )
            self.assertFalse(
                push_clearance.postcontact_pad_proxy_contact_ignored(
                    "fixed_root", 2
                )
            )

    def test_postcontact_pad_proxy_ids_remain_available_in_model(self):
        """夹垫代理退出推动判定后仍保留给夹取接触和遥测。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        ignored = {
            model.geom(geom_id).name
            for geom_id in push_clearance._postcontact_pad_proxy_geom_ids(
                model,
                "fixed_root",
                1,
            )
        }
        self.assertEqual(ignored, {"fixed_pad_col", "moving_pad_col"})
        for geom_name in ignored:
            self.assertNotEqual(int(model.geom(geom_name).id), -1)
            self.assertNotEqual(int(model.geom_contype[model.geom(geom_name).id]), 0)

    def test_recovery_pad_proxy_tolerance_is_reversible_and_narrow(self):
        """夹垫浅接触只用于单障碍 fixed-root 中断回撤，且可一键关闭。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        with patch.object(
            cfg,
            "CLUTTER_PUSH_RECOVERY_PAD_PROXY_TOLERANCE",
            0.002,
        ):
            geom_ids, tolerance = (
                push_clearance.recovery_pad_proxy_contact_policy(
                    model,
                    "fixed_root",
                    1,
                )
            )
            self.assertEqual(
                {model.geom(geom_id).name for geom_id in geom_ids},
                {"fixed_pad_col", "moving_pad_col"},
            )
            self.assertEqual(tolerance, 0.002)
            group_ids, group_tolerance = (
                push_clearance.recovery_pad_proxy_contact_policy(
                    model,
                    "fixed_root",
                    2,
                )
            )
            self.assertEqual(group_ids, set())
            self.assertEqual(group_tolerance, 0.0)
        with patch.object(
            cfg,
            "CLUTTER_PUSH_RECOVERY_PAD_PROXY_TOLERANCE",
            0.0,
        ):
            geom_ids, tolerance = (
                push_clearance.recovery_pad_proxy_contact_policy(
                    model,
                    "fixed_root",
                    1,
                )
            )
            self.assertEqual(geom_ids, set())
            self.assertEqual(tolerance, 0.0)

        source = inspect.getsource(push_plan_executor._execute_push_plan_impl)
        self.assertIn("recovery_pad_proxy_contact_policy", source)
        self.assertIn("recover_after_interrupt", source)
        self.assertNotIn(
            "recovery_pad_proxy_ids",
            source[source.index("approach = run_joint_path") : source.index(
                'if approach["status"] != "ok"'
            )],
        )
        self.assertEqual(
            cfg.CLUTTER_PUSH_RECOVERY_PAD_PROXY_TOLERANCE,
            0.0002,
        )

    def test_interrupted_approach_retrace_reverses_measured_robot_state(self):
        """中断回撤倒放机器人实测 qpos，不读取物体状态。"""

        telemetry = object.__new__(push_clearance.PushExecutionTelemetry)
        telemetry.data = SimpleNamespace(
            qpos=np.array([0.3, 0.2, 0.1, 0.0, -0.1, 0.25], dtype=float)
        )
        telemetry.robot_joint_history = {
            "approach": [
                np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.25]),
                np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.25]),
                np.array([0.2, 0.1, 0.0, 0.0, 0.0, 0.25]),
            ],
            "precontact": [
                np.array([0.25, 0.15, 0.05, 0.0, -0.05, 0.25]),
            ],
        }

        path = telemetry.reversed_robot_joint_history(
            "precontact",
            "approach",
        )
        np.testing.assert_allclose(path[0], telemetry.data.qpos[:6])
        np.testing.assert_allclose(path[1], telemetry.robot_joint_history["precontact"][-1])
        np.testing.assert_allclose(path[-1], telemetry.robot_joint_history["approach"][0])
        self.assertTrue(cfg.CLUTTER_PUSH_RETRACE_APPROACH_ON_INTERRUPT)
        source = inspect.getsource(push_plan_executor._execute_push_plan_impl)
        self.assertIn("measured_approach_retrace", source)
        self.assertIn("measured_precontact_approach_retrace", source)

    def test_push_retraces_measured_path_to_home_before_rescan(self):
        """简化模式倒放实测轨迹回 HOME，成功后才重扫。"""

        telemetry = object.__new__(push_clearance.PushExecutionTelemetry)
        telemetry.data = SimpleNamespace(
            qpos=np.array([0.40, 0.30, 0.20, 0.10, 0.00, 0.25], dtype=float)
        )
        telemetry.robot_joint_history = {
            "approach": [
                np.array([0.00, 0.00, 0.00, 0.00, 0.00, 0.25]),
            ],
            "precontact": [
                np.array([0.20, 0.10, 0.05, 0.00, 0.00, 0.25]),
            ],
            "push": [
                np.array([0.30, 0.20, 0.10, 0.05, 0.00, 0.25]),
                np.array([0.38, 0.28, 0.18, 0.09, 0.00, 0.25]),
            ],
        }

        path = telemetry.reversed_robot_joint_history(
            "push",
            "precontact",
            "approach",
        )
        np.testing.assert_allclose(path[0], telemetry.data.qpos[:6])
        np.testing.assert_allclose(path[1], telemetry.robot_joint_history["push"][-1])
        np.testing.assert_allclose(path[2], telemetry.robot_joint_history["push"][0])
        np.testing.assert_allclose(path[-1], telemetry.robot_joint_history["approach"][0])

        release_path = telemetry.reversed_robot_joint_history("push")
        contact_free_path = telemetry.reversed_robot_joint_history(
            "precontact",
            "approach",
        )
        release_state = np.array(
            [0.36, 0.26, 0.16, 0.08, 0.00, 0.25],
            dtype=float,
        )
        continuous = push_plan_executor.compose_post_release_measured_retrace(
            release_state,
            release_path,
            1,
            contact_free_path,
            np.zeros(6, dtype=float),
        )
        np.testing.assert_allclose(continuous[0], release_state)
        np.testing.assert_allclose(continuous[1], release_path[1])
        np.testing.assert_allclose(continuous[2], release_path[2])
        np.testing.assert_allclose(
            continuous[3],
            telemetry.robot_joint_history["precontact"][-1],
        )
        self.assertFalse(
            any(np.allclose(q, contact_free_path[0]) for q in continuous[1:])
        )

        self.assertTrue(cfg.CLUTTER_PUSH_SIMPLE_HOME_RETRACE)
        self.assertTrue(cfg.CLUTTER_PUSH_RETRACE_PUSH_ON_INTERRUPT)
        self.assertLess(
            cfg.CLUTTER_PUSH_UNLOAD_STEP,
            cfg.CLUTTER_PUSH_PRECONTACT_STEP,
        )
        self.assertLessEqual(
            cfg.CLUTTER_PUSH_UNLOAD_STEP,
            cfg.CLUTTER_PUSH_RECOVERY_STEP,
        )
        self.assertLess(
            cfg.CLUTTER_PUSH_RECOVERY_STEP,
            cfg.CLUTTER_PUSH_PRECONTACT_STEP,
        )
        self.assertEqual(
            cfg.CLUTTER_PUSH_INTERRUPT_RELEASE_SETTLE_STEPS,
            30,
        )
        telemetry_source = inspect.getsource(
            push_clearance.PushExecutionTelemetry.observe
        )
        self.assertIn('"push"', telemetry_source)

        executor_source = inspect.getsource(
            push_plan_executor._execute_push_plan_impl
        )
        simple_branch = executor_source.index("if simple_home_retrace:")
        interrupt_branch = executor_source.index(
            "elif push_interrupted and not interrupt_endpoint_local_unload and bool("
        )
        endpoint_unload = executor_source.index(
            "unload = run_group_push_unload",
            interrupt_branch,
        )
        self.assertLess(simple_branch, interrupt_branch)
        self.assertLess(interrupt_branch, endpoint_unload)
        simple_source = executor_source[simple_branch:interrupt_branch]
        self.assertIn('"simple_measured_contact_release"', executor_source)
        self.assertIn(
            'telemetry.reversed_robot_joint_history("push")',
            simple_source,
        )
        self.assertIn("stop_when_selected_contact_released=True", simple_source)
        self.assertIn('"precontact",\n            "approach",', simple_source)
        self.assertIn("if bool(unload.get(\"release_confirmed\", False))", simple_source)
        self.assertIn("compose_post_release_measured_retrace", simple_source)
        self.assertIn("release_waypoint_index", simple_source)
        self.assertIn("allow_selected_blocker_contact=False", simple_source)
        self.assertNotIn(
            "\n                allow_selected_blocker_contact=True,",
            simple_source,
        )
        self.assertIn("allow_shallow_target_contact=False", simple_source)
        self.assertIn(
            "allow_shallow_selected_blocker_contact=True",
            simple_source,
        )
        self.assertIn("enforce_recovery_motion_envelope=True", simple_source)
        unload_source = inspect.getsource(
            push_plan_executor.run_group_push_unload
        )
        self.assertNotIn(
            '"selected_contact_already_released"',
            unload_source,
        )
        controller_source = inspect.getsource(
            push_clearance.run_joint_path
        )
        self.assertIn(
            "release_contact_seen = bool(stop_on_selected_contact_release)",
            controller_source,
        )
        self.assertIn('"simple_release_failed"', simple_source)
        self.assertIn("interruption_requires_rescan = True", executor_source)
        self.assertIn('"measured_release_then_free_retrace"', executor_source)
        self.assertIn("stop_when_selected_contact_released=True", executor_source)
        self.assertIn("CLUTTER_PUSH_RECOVERY_TCP_SPEED_LIMIT", executor_source)
        self.assertIn(
            "interruption_requires_rescan and safe_retreat_complete",
            executor_source,
        )

    def test_post_release_hysteresis_is_exact_and_submillimetre(self):
        """Released pusher contact gets 0.2 mm, not a broad object allowance.

        卸力后的推力部件只获得 0.2 mm 精确配对滞回，不形成宽泛白名单。
        """

        self.assertAlmostEqual(
            cfg.CLUTTER_PUSH_POST_RELEASE_CONTACT_HYSTERESIS,
            0.0002,
        )
        self.assertGreater(
            cfg.CLUTTER_PUSH_RELEASE_CLEARANCE_JOINT_DISTANCE,
            0.0,
        )
        source = inspect.getsource(
            push_plan_executor._execute_push_plan_impl
        )
        controller_source = inspect.getsource(
            push_plan_executor.run_group_push_unload
        )
        self.assertIn(
            "contact_release_tail_joint_distance",
            controller_source,
        )
        self.assertIn(
            "CLUTTER_PUSH_RELEASE_CLEARANCE_JOINT_DISTANCE",
            source,
        )
        self.assertIn(
            "recovery_pair_tolerances = dict(pad_platform_pair_tolerances)",
            source,
        )
        self.assertIn(
            "pair = (int(blocker_geom_id), int(robot_geom_id))",
            source,
        )
        self.assertIn(
            "for robot_geom_id in push_contact_ids",
            source,
        )
        self.assertIn(
            "tolerated_contact_pair_penetrations=recovery_pair_tolerances",
            source,
        )
        self.assertIn(
            "or allow_shallow_selected_blocker_contact",
            source,
        )

        class FakeModel:
            ngeom = 4
            geom_bodyid = np.array([0, 1, 2, 3], dtype=int)

            def geom(self, geom_id):
                names = {
                    0: "unused",
                    1: "clutter_00",
                    2: "fixed_finger_col",
                    3: "moving_finger_col",
                }
                return SimpleNamespace(name=names[int(geom_id)])

            def body(self, body_id):
                names = {0: "world", 1: "clutter_00", 2: "gripper", 3: "moving_jaw"}
                return SimpleNamespace(name=names[int(body_id)])

        pair_tolerance = {
            (1, 2): cfg.CLUTTER_PUSH_POST_RELEASE_CONTACT_HYSTERESIS
        }
        with patch.object(push_execution, "_robot_geom_ids", return_value={2, 3}):
            shallow = push_execution.guarded_robot_contacts(
                FakeModel(),
                SimpleNamespace(
                    ncon=1,
                    contact=[SimpleNamespace(geom1=1, geom2=2, dist=-0.000009)],
                ),
                {1},
                tolerated_pair_penetrations=pair_tolerance,
            )
            too_deep = push_execution.guarded_robot_contacts(
                FakeModel(),
                SimpleNamespace(
                    ncon=1,
                    contact=[SimpleNamespace(geom1=1, geom2=2, dist=-0.00021)],
                ),
                {1},
                tolerated_pair_penetrations=pair_tolerance,
            )
            wrong_robot_part = push_execution.guarded_robot_contacts(
                FakeModel(),
                SimpleNamespace(
                    ncon=1,
                    contact=[SimpleNamespace(geom1=1, geom2=3, dist=-0.000009)],
                ),
                {1},
                tolerated_pair_penetrations=pair_tolerance,
            )

        self.assertEqual(shallow, [])
        self.assertEqual(len(too_deep), 1)
        self.assertIn("fixed_finger_col", too_deep[0])
        self.assertEqual(len(wrong_robot_part), 1)
        self.assertIn("moving_finger_col", wrong_robot_part[0])

    def test_near_endpoint_interrupt_uses_local_unload_without_object_truth(self):
        """接近终点的中断使用局部卸力，离终点较远时仍回放实测轨迹。"""

        near = {
            "status": "push_endpoint_shortfall",
            "planned_contact_confirmed": True,
            "terminal_position_error": 0.0027,
        }
        far = {**near, "terminal_position_error": 0.028}
        self.assertTrue(
            push_plan_executor.use_endpoint_local_unload_after_interrupt(
                near,
                endpoint_waypoints_available=True,
                max_terminal_error=0.008,
            )
        )
        self.assertFalse(
            push_plan_executor.use_endpoint_local_unload_after_interrupt(
                far,
                endpoint_waypoints_available=True,
                max_terminal_error=0.008,
            )
        )
        self.assertFalse(
            push_plan_executor.use_endpoint_local_unload_after_interrupt(
                {**near, "planned_contact_confirmed": False},
                endpoint_waypoints_available=True,
                max_terminal_error=0.008,
            )
        )
        source = inspect.getsource(push_plan_executor._execute_push_plan_impl)
        self.assertIn('"interrupted_endpoint_local_unload"', source)
        self.assertIn("recovery_contact_allowed = False", source)
        self.assertIn(
            "allow_selected_blocker_contact=recovery_contact_allowed",
            source,
        )

    def test_auxiliary_root_precontact_motion_requires_geometry_replan(self):
        """爪根已推动或推斜障碍时不得继续按夹垫计划推动。"""

        predicate = (
            push_plan_executor.auxiliary_root_precontact_requires_replan
        )
        root_contact = {
            "planned_contact_confirmation_source": (
                "auxiliary_root_contact_with_motion"
            )
        }
        self.assertFalse(
            predicate(
                root_contact,
                {"actual_push_distance": 0.002, "blocker_tilt_deg": 2.0},
                max_motion=0.003,
                max_tilt_deg=3.0,
            )
        )
        self.assertTrue(
            predicate(
                root_contact,
                {"actual_push_distance": 0.004, "blocker_tilt_deg": 1.0},
                max_motion=0.003,
                max_tilt_deg=3.0,
            )
        )
        self.assertTrue(
            predicate(
                root_contact,
                {"actual_push_distance": 0.001, "blocker_tilt_deg": 4.0},
                max_motion=0.003,
                max_tilt_deg=3.0,
            )
        )
        self.assertFalse(
            predicate(
                {"planned_contact_confirmation_source": "planned_contact"},
                {"actual_push_distance": 0.010, "blocker_tilt_deg": 10.0},
                max_motion=0.003,
                max_tilt_deg=3.0,
            )
        )

    def test_interrupted_recovery_cancels_stale_forward_command(self):
        """回撤前把超前控制目标同步到实测 qpos。"""

        data = SimpleNamespace(
            qpos=np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60]),
            ctrl=np.array([0.11, 0.18, 0.34, 0.40, 0.49, 0.60]),
        )
        gap = push_clearance.synchronize_recovery_control_to_measured_state(data)
        self.assertAlmostEqual(gap, 0.04)
        np.testing.assert_allclose(data.ctrl, data.qpos)
        self.assertTrue(cfg.CLUTTER_PUSH_RECOVERY_SYNC_CTRL_TO_QPOS)

        source = inspect.getsource(push_plan_executor._execute_push_plan_impl)
        self.assertIn("synchronize_recovery_control_to_measured_state", source)
        self.assertIn("recovery_ctrl_qpos_gap_before", source)

    def test_arm_gravity_compensation_is_step_local_and_restored(self):
        """重力前馈只在单个仿真步内生效，不泄漏到其他控制阶段。"""

        model = SimpleNamespace(
            nu=6,
            nv=7,
            actuator_trnid=np.array(
                [[0, -1], [1, -1], [2, -1], [3, -1], [4, -1], [5, -1]],
                dtype=int,
            ),
            jnt_dofadr=np.arange(6, dtype=int),
        )
        data = SimpleNamespace(
            qfrc_bias=np.array([0.0, -0.45, -0.39, 0.08, -0.02, 4.0, 0.0]),
            qfrc_applied=np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        )
        original = data.qfrc_applied.copy()
        seen_during_step = []

        def fake_step(*args, **kwargs):
            seen_during_step.append(data.qfrc_applied.copy())
            return True

        with patch.object(
            push_path_controller,
            "_step_with_viewer",
            side_effect=fake_step,
        ):
            viewer_open, applied = (
                push_path_controller.step_with_arm_gravity_compensation(
                    object(),
                    model,
                    data,
                    enabled=True,
                    ratio=0.5,
                    phase="approach",
                )
            )

        self.assertTrue(viewer_open)
        np.testing.assert_allclose(
            applied,
            np.array([0.0, -0.225, -0.195, 0.04, -0.01]),
        )
        np.testing.assert_allclose(
            seen_during_step[0][:5],
            original[:5] + applied,
        )
        np.testing.assert_allclose(seen_during_step[0][5:], original[5:])
        np.testing.assert_allclose(data.qfrc_applied, original)
        self.assertTrue(cfg.ARM_PATH_GRAVITY_COMPENSATION_ENABLED)
        self.assertEqual(cfg.ARM_PATH_GRAVITY_COMPENSATION_RATIO, 1.0)

    def test_approach_and_push_wait_for_measured_joint_path_tracking(self):
        """接近和推动都必须阻止实测关节滞后后抄近路。"""

        self.assertEqual(cfg.ARM_PATH_TRACKING_MAX, 0.001)
        self.assertGreater(cfg.ARM_PATH_TRACKING_WAIT_STEPS, 0)
        source = inspect.getsource(push_plan_executor._execute_push_plan_impl)
        approach_start = source.index("approach = run_joint_path")
        precontact_start = source.index("precontact = run_joint_path")
        approach_source = source[approach_start:precontact_start]
        self.assertIn("max_path_tracking_error", approach_source)
        self.assertIn("ARM_PATH_TRACKING_MAX", approach_source)
        self.assertIn("relax_tracking_error", approach_source)
        self.assertIn(
            "ARM_PATH_TRACKING_RELAX_ERROR",
            approach_source,
        )
        self.assertTrue(cfg.ARM_PATH_TRACKING_RELAX_ERROR)
        self.assertEqual(cfg.PATH_TRACKING_RECOVERY_LEAD_RATIO, 0.80)
        self.assertEqual(cfg.PATH_TRACKING_RESUME_RATIO, 0.90)
        update_streak = (
            push_path_controller.next_path_tracking_timeout_streak
        )
        self.assertEqual(update_streak(250, 0.000903, 0.001), 0)
        self.assertEqual(update_streak(250, 0.001001, 0.001), 251)
        self.assertEqual(update_streak(7, 0.001, 0.001), 0)
        self.assertEqual(update_streak(7, 1.0, None), 0)

        runner_source = inspect.getsource(push_path_controller.run_joint_path)
        self.assertEqual(
            runner_source.count("limit_joint_command_tracking_lead("),
            1,
            "逐关节收回只能发生在跟踪超限分支，不能持续掰弯规划路径",
        )

        push_start = source.index("push = run_joint_path")
        push_source = source[push_start:]
        self.assertIn("ARM_PATH_TRACKING_MAX", push_source)
        self.assertIn("CLUTTER_PUSH_CONTACT_TCP_SPEED_LIMIT", push_source)
        self.assertIn("CLUTTER_PUSH_SYNC_CTRL_BEFORE_CONTACT", push_source)
        self.assertEqual(cfg.ARM_PATH_TRACKING_MAX, 0.001)
        self.assertEqual(
            cfg.CLUTTER_PUSH_CONFIRMED_CONTACT_PATH_TRACKING_MAX,
            0.003,
        )
        self.assertEqual(cfg.CLUTTER_PUSH_CONTACT_TCP_SPEED_LIMIT, 0.005)
        self.assertEqual(cfg.CLUTTER_PUSH_CONTACT_TCP_ACCEL_LIMIT, 0.25)
        self.assertEqual(cfg.CLUTTER_PUSH_PRIVILEGED_MOTION_DAMPING_SPEED, 0.015)

        self.assertIn("measured_joint_path_not_tracking", runner_source)
        self.assertIn("path_tracking_wait_consecutive", runner_source)
        self.assertIn("next_path_tracking_timeout_streak", runner_source)
        self.assertIn("path_tracking_recovery_active", runner_source)
        self.assertIn("path_tracking_joint_index", runner_source)
        self.assertIn("path_tracking_actuator_name", runner_source)
        self.assertIn("path_tracking_error_vector", runner_source)
        self.assertIn("path_tracking_waypoint_index", runner_source)
        self.assertIn("path_tracking_segment_progress", runner_source)
        self.assertIn("path_tracking_wait_consecutive", runner_source)
        self.assertIn("tracking_gate * recovery_ratio", runner_source)
        self.assertIn("limit_joint_command_tracking_lead", runner_source)
        self.assertIn("limit_pusher_tcp_command_speed", runner_source)
        self.assertIn("CLUTTER_PUSH_PRIVILEGED_MOTION_DAMPING_SPEED", runner_source)
        self.assertIn("loading_relax_blend", runner_source)
        self.assertIn("step_with_arm_gravity_compensation", runner_source)

        diagnostic = push_plan_executor.path_tracking_diagnostics(
            {
                "status": "path_tracking_timeout",
                "path_tracking_joint_index": 2,
                "path_tracking_actuator_name": "elbow_flex",
                "path_tracking_error": 0.012,
                "path_tracking_waypoint_index": 1,
                "path_tracking_segment_progress": 0.4,
                "unrelated": "must_not_escape",
            }
        )
        self.assertEqual(diagnostic["path_tracking_joint_index"], 2)
        self.assertEqual(
            diagnostic["path_tracking_actuator_name"],
            "elbow_flex",
        )
        self.assertAlmostEqual(diagnostic["path_tracking_error"], 0.012)
        self.assertNotIn("unrelated", diagnostic)
        self.assertGreaterEqual(
            inspect.getsource(
                push_plan_executor._execute_push_plan_impl
            ).count("path_tracking_diagnostics("),
            2,
        )

    def test_contact_tracking_authority_is_phase_limited(self):
        """额外跟踪权限只能在已确认接触的 push 阶段生效。"""

        select = push_path_controller.phase_tracking_error_limit
        self.assertEqual(
            select(0.001, 0.003, phase="approach", planned_contact_confirmed=True),
            0.001,
        )
        self.assertEqual(
            select(0.001, 0.003, phase="push", planned_contact_confirmed=False),
            0.001,
        )
        self.assertEqual(
            select(0.001, 0.003, phase="push", planned_contact_confirmed=True),
            0.003,
        )

        executor_source = inspect.getsource(
            push_plan_executor._execute_push_plan_impl
        )
        self.assertIn(
            "CLUTTER_PUSH_CONFIRMED_CONTACT_PATH_TRACKING_MAX",
            executor_source,
        )
        runner_source = inspect.getsource(push_path_controller.run_joint_path)
        self.assertIn("phase_tracking_error_limit(", runner_source)
        self.assertIn("planned_contact_confirmation_source", runner_source)

    def test_new_joint_command_is_limited_before_one_physics_step(self):
        """新命令写入前即受领先门限约束，夹爪命令保持不变。"""

        measured = np.array([0.10, -0.20, 0.30, -0.40, 0.50, 0.27])
        desired = np.array([0.12, -0.19, 0.28, -0.39, 0.53, 0.10])
        limited = push_clearance.limit_joint_command_tracking_lead(
            measured,
            desired,
            0.001,
        )

        self.assertLessEqual(
            np.max(np.abs(limited[:5] - measured[:5])),
            0.001 + 1e-12,
        )
        self.assertAlmostEqual(limited[5], desired[5])
        np.testing.assert_allclose(desired, [0.12, -0.19, 0.28, -0.39, 0.53, 0.10])

    def test_endpoint_tracking_lead_stays_on_synchronized_joint_segment(self):
        """终点追赶必须渐进前进且保持规划关节线段。"""

        start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, -0.1])
        target = np.array([1.0, -0.8, 0.6, -0.4, 0.2, -0.1])
        measured = start + (target - start) * 0.20
        limited = push_path_controller.limit_synchronized_path_tracking_lead(
            measured,
            start,
            target,
            target,
            0.001,
        )

        progress = (
            (limited[:5] - start[:5])
            / (target[:5] - start[:5])
        )
        np.testing.assert_allclose(progress, np.full(5, progress[0]))
        self.assertGreater(progress[0], 0.20)
        self.assertLess(progress[0], 1.0)
        self.assertLessEqual(
            np.max(np.abs(limited[:5] - measured[:5])),
            0.001 + 1e-12,
        )
        self.assertEqual(limited[5], target[5])

    def test_tcp_speed_limiter_scales_command_using_robot_jacobian(self):
        """接触区命令必须按机器人 Jacobian 限制 TCP 平面速度。"""

        class FakeMujoco:
            @staticmethod
            def mj_jacSite(model, data, jacp, jacr, site_id):
                del model, data, jacr, site_id
                jacp[0, 0] = 1.0

        class FakeModel:
            nv = 5
            opt = SimpleNamespace(timestep=0.001)

            @staticmethod
            def site(name):
                self = SimpleNamespace(id=0)
                self.name = name
                return self

        data = SimpleNamespace(
            qpos=np.zeros(5, dtype=float),
            ctrl=np.zeros(5, dtype=float),
            qvel=np.zeros(5, dtype=float),
        )
        desired = np.array([0.010, 0.0, 0.0, 0.0, 0.0], dtype=float)
        limited, predicted_speed, scale = (
            push_clearance.limit_pusher_tcp_command_speed(
                FakeMujoco,
                FakeModel(),
                data,
                desired,
                "fixed_root",
                0.020,
            )
        )

        self.assertAlmostEqual(predicted_speed, 10.0)
        self.assertAlmostEqual(scale, 0.002)
        self.assertAlmostEqual(limited[0], 0.000020)
        np.testing.assert_allclose(limited[1:], 0.0)

        data.ctrl[0] = 0.001
        limited, predicted_speed, scale = (
            push_clearance.limit_pusher_tcp_command_speed(
                FakeMujoco,
                FakeModel(),
                data,
                desired,
                "fixed_root",
                0.020,
            )
        )
        self.assertAlmostEqual(predicted_speed, 9.0)
        self.assertAlmostEqual(limited[0], 0.001020)
        self.assertLess(scale, 1.0)

    def test_tcp_acceleration_limiter_ramps_from_measured_speed(self):
        """接触区命令速度不得从静止状态瞬间跳到速度上限。"""

        class FakeMujoco:
            @staticmethod
            def mj_jacSite(model, data, jacp, jacr, site_id):
                del model, data, jacr, site_id
                jacp[0, 0] = 1.0

        class FakeModel:
            nv = 5
            opt = SimpleNamespace(timestep=0.001)

            @staticmethod
            def site(_name):
                return SimpleNamespace(id=0)

        data = SimpleNamespace(
            qpos=np.zeros(5, dtype=float),
            ctrl=np.zeros(5, dtype=float),
            qvel=np.zeros(5, dtype=float),
        )
        desired = np.array([0.010, 0.0, 0.0, 0.0, 0.0], dtype=float)
        limited, _, _ = push_clearance.limit_pusher_tcp_command_speed(
            FakeMujoco,
            FakeModel(),
            data,
            desired,
            "fixed_root",
            0.012,
            1.0,
        )
        self.assertAlmostEqual(limited[0], 0.000001)

    def test_stateful_tcp_speed_cap_reaches_limit_without_measured_motion(self):
        """指令加速度状态不得被静摩擦下的零实测速度每步重置。"""

        cap = 0.0
        samples = []
        for _ in range(24):
            cap = push_clearance.advance_tcp_command_speed_cap(
                cap,
                maximum_speed=0.005,
                maximum_acceleration=0.25,
                timestep=0.002,
            )
            samples.append(cap)

        self.assertAlmostEqual(samples[0], 0.0005)
        self.assertTrue(all(b >= a for a, b in zip(samples, samples[1:])))
        self.assertAlmostEqual(samples[9], 0.005)
        self.assertAlmostEqual(samples[-1], 0.005)

    def test_tcp_limited_path_separates_reference_and_command_progress(self):
        """参考轨迹不得被控制指令的速度缩放重复限速。"""

        source = (
            ROOT_07 / "core" / "push_path_controller.py"
        ).read_text(encoding="utf-8")
        self.assertIn("while i < n or command_target_pending()", source)
        self.assertIn("i = next_i", source)
        self.assertNotIn("advance_limited_path_index", source)

    def test_push_endpoint_watchdog_accepts_task_space_tolerance(self):
        """推动终点进入任务空间容差后应立即完成，不等待微小关节命令差。"""

        watchdog = push_path_controller.PushEndpointWatchdog(
            position_tolerance=0.0015,
            progress_epsilon=0.0001,
            no_progress_limit=10,
            step_limit=100,
        )
        self.assertEqual(
            watchdog.observe(0.1986, 0.2000, path_complete=True),
            "reached",
        )

    def test_push_endpoint_watchdog_bounds_terminal_no_progress(self):
        """参考路径完成后持续无任务空间进展必须有界退出。"""

        watchdog = push_path_controller.PushEndpointWatchdog(
            position_tolerance=0.0015,
            progress_epsilon=0.0001,
            no_progress_limit=3,
            step_limit=100,
        )
        self.assertIsNone(
            watchdog.observe(0.1900, 0.2000, path_complete=False)
        )
        self.assertIsNone(
            watchdog.observe(0.1900, 0.2000, path_complete=True)
        )
        self.assertIsNone(
            watchdog.observe(0.19005, 0.2000, path_complete=True)
        )
        self.assertIsNone(
            watchdog.observe(0.19008, 0.2000, path_complete=True)
        )
        self.assertEqual(
            watchdog.observe(0.19009, 0.2000, path_complete=True),
            "no_progress",
        )

    def test_push_endpoint_watchdog_resets_after_measurable_progress(self):
        """累计超过投影分辨率的真实进展应重新开始停滞计数。"""

        watchdog = push_path_controller.PushEndpointWatchdog(
            position_tolerance=0.0015,
            progress_epsilon=0.0001,
            no_progress_limit=2,
            step_limit=100,
        )
        watchdog.observe(0.1900, 0.2000, path_complete=True)
        watchdog.observe(0.19005, 0.2000, path_complete=True)
        self.assertIsNone(
            watchdog.observe(0.19011, 0.2000, path_complete=True)
        )
        self.assertEqual(watchdog.no_progress_steps, 0)

    def test_push_endpoint_watchdog_has_absolute_step_limit(self):
        """即使参考路径尚未完成，异常执行也不得无限循环。"""

        watchdog = push_path_controller.PushEndpointWatchdog(
            position_tolerance=0.0015,
            progress_epsilon=0.0001,
            no_progress_limit=20,
            step_limit=2,
        )
        self.assertIsNone(
            watchdog.observe(0.1800, 0.2000, path_complete=False)
        )
        self.assertIsNone(
            watchdog.observe(0.1810, 0.2000, path_complete=False)
        )
        self.assertEqual(
            watchdog.observe(0.1820, 0.2000, path_complete=False),
            "step_limit",
        )

    def test_endpoint_stall_delegates_gradual_release_to_unload(self):
        """终点停滞不得瞬间归零控制预载，应交由小步卸力器释放。"""

        source = inspect.getsource(push_path_controller.run_joint_path)
        branch_start = source.index(
            'if endpoint_state in {"no_progress", "step_limit"}:'
        )
        branch_end = source.index("\n    if taper_enabled:", branch_start)
        endpoint_stall_branch = source[branch_start:branch_end]

        self.assertNotIn(
            "data.ctrl[:5] = data.qpos[:5]",
            endpoint_stall_branch,
        )
        self.assertIn(
            "delegated to the existing unload",
            endpoint_stall_branch,
        )
        self.assertEqual(cfg.CLUTTER_PUSH_UNLOAD_STEP, 0.0001)
        self.assertGreaterEqual(
            cfg.CLUTTER_PUSH_INTERRUPT_RELEASE_SETTLE_STEPS,
            10,
        )

    def test_face_first_push_snaps_small_obb_noise_to_platform_axis(self):
        """小角度 OBB 噪声不得把正推变成朝目标的斜推。"""

        occupancy = build_occupancy(
            "clutter_00",
            box_points([0.20, 0.19, 0.09], [0.026, 0.018, 0.039], seed=193),
        )
        angle = np.deg2rad(7.0)
        occupancy.obb_axes_xy[:] = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        directions = push_clearance.face_first_push_directions(
            blocker,
            np.array([0.20, 0.224]),
            0.014,
            "fixed_root",
            contact_height=0.105,
            target_top=0.075,
        )
        self.assertTrue(
            any(np.allclose(np.abs(direction), [1.0, 0.0]) for direction in directions)
        )

    def test_root_contact_can_be_ignored_only_when_explicitly_allowed(self):
        """同一占用在普通守卫中拒绝，在推动期根部白名单中通过。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        data = mujoco.MjData(model)
        data.qpos[:6] = np.asarray(eval_shapes.HOME, dtype=float)
        mujoco.mj_forward(model, data)
        center = data.geom_xpos[model.geom("moving_root_col").id]
        occupancy = build_occupancy(
            "root_blocker",
            box_points(center, [0.001, 0.001, 0.001], count=120, seed=19),
            voxel_size=0.001,
        )
        blocker = ClutterAABB(
            name="root_blocker",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        with patch.object(cfg, "CLUTTER_PUSH_ROOT_CONTACT_ASSEMBLY", False):
            strict = push_clearance._forbidden_push_contact_reason(
                mujoco,
                model,
                np.asarray(eval_shapes.HOME),
                blocker,
                np.zeros(2),
                contact_mode="fixed_root",
            )
        relaxed = push_clearance._forbidden_push_contact_reason(
            mujoco,
            model,
            np.asarray(eval_shapes.HOME),
            blocker,
            np.zeros(2),
            contact_mode="fixed_root",
            allowed_contact_geom_names=("fixed_root_col", "moving_root_col"),
        )
        self.assertEqual(strict, "push_geometry:moving_root_col")
        self.assertIsNone(relaxed)

    def test_moving_root_graze_allows_one_mm_but_rejects_deep_overlap(self):
        """规划守卫允许亚毫米活动根部轻擦，但拒绝超过窗口的侵入。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        data = mujoco.MjData(model)
        data.qpos[:6] = np.asarray(eval_shapes.HOME, dtype=float)
        mujoco.mj_forward(model, data)
        geom_id = model.geom("moving_root_col").id
        rotation = data.geom_xmat[geom_id].reshape(3, 3)
        center = np.asarray(data.geom_xpos[geom_id], dtype=float)
        half_x = float(model.geom_size[geom_id][0])

        def blocker_at_depth(name: str, depth: float) -> ClutterAABB:
            point = center + rotation[:, 0] * (half_x - float(depth))
            occupancy = build_occupancy(
                name,
                box_points(
                    point,
                    [0.00002, 0.00002, 0.00002],
                    count=120,
                    seed=81,
                ),
                voxel_size=0.00005,
            )
            return ClutterAABB(
                name=name,
                geom_id=0,
                points=occupancy.voxel_points,
                mins=occupancy.robust_mins,
                maxs=occupancy.robust_maxs,
                occupancy=occupancy,
            )

        shallow = blocker_at_depth("shallow", 0.0005)
        with patch.object(cfg, "CLUTTER_PUSH_ROOT_CONTACT_ASSEMBLY", False):
            strict_reason = push_clearance._forbidden_push_contact_reason(
                mujoco,
                model,
                eval_shapes.HOME,
                shallow,
                np.zeros(2),
                contact_mode="fixed_root",
            )
            shallow_reason = push_clearance._forbidden_push_contact_reason(
                mujoco,
                model,
                eval_shapes.HOME,
                shallow,
                np.zeros(2),
                moving_root_graze_tolerance=0.001,
                contact_mode="fixed_root",
            )
            deep_reason = push_clearance._forbidden_push_contact_reason(
                mujoco,
                model,
                eval_shapes.HOME,
                blocker_at_depth("deep", 0.0015),
                np.zeros(2),
                moving_root_graze_tolerance=0.001,
                contact_mode="fixed_root",
            )

        self.assertEqual(strict_reason, "push_geometry:moving_root_col")
        self.assertIsNone(shallow_reason)
        self.assertEqual(deep_reason, "push_geometry:moving_root_col")

    def test_direct_blocker_band_never_covers_passive_root_overlap(self):
        """直接障碍的观测误差带不得豁免活动爪根。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        data = mujoco.MjData(model)
        data.qpos[:6] = np.asarray(eval_shapes.HOME, dtype=float)
        mujoco.mj_forward(model, data)
        geom_id = model.geom("moving_root_col").id
        rotation = data.geom_xmat[geom_id].reshape(3, 3)
        center = np.asarray(data.geom_xpos[geom_id], dtype=float)
        half_x = float(model.geom_size[geom_id][0])

        def blocker_at_depth(name: str, depth: float) -> ClutterAABB:
            point = center + rotation[:, 0] * (half_x - float(depth))
            occupancy = build_occupancy(
                name,
                box_points(
                    point,
                    [0.00002, 0.00002, 0.00002],
                    count=120,
                    seed=105,
                ),
                voxel_size=0.00005,
            )
            return ClutterAABB(
                name=name,
                geom_id=0,
                points=occupancy.voxel_points,
                mins=occupancy.robust_mins,
                maxs=occupancy.robust_maxs,
                occupancy=occupancy,
            )

        shallow_reason = push_planning._forbidden_push_contact_reason(
            mujoco,
            model,
            eval_shapes.HOME,
            blocker_at_depth("shallow", 0.0005),
            np.zeros(2),
            contact_mode="fixed_root",
            whole_robot=True,
            observation_penetration_tolerance=0.001,
        )
        deep_reason = push_planning._forbidden_push_contact_reason(
            mujoco,
            model,
            eval_shapes.HOME,
            blocker_at_depth("deep", 0.0015),
            np.zeros(2),
            contact_mode="fixed_root",
            whole_robot=True,
            observation_penetration_tolerance=0.001,
        )

        self.assertIsNotNone(shallow_reason)
        self.assertTrue(str(shallow_reason).startswith("push_geometry:"))
        self.assertIsNotNone(deep_reason)
        self.assertTrue(str(deep_reason).startswith("push_geometry:"))

    def test_runtime_body_deferral_never_hides_named_moving_root(self):
        """执行期 body 延迟不得跳过具名活动爪根的规划期碰撞。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        data = mujoco.MjData(model)
        data.qpos[:6] = np.asarray(eval_shapes.HOME, dtype=float)
        mujoco.mj_forward(model, data)
        geom_id = model.geom("moving_root_col").id
        rotation = data.geom_xmat[geom_id].reshape(3, 3)
        center = np.asarray(data.geom_xpos[geom_id], dtype=float)
        half_x = float(model.geom_size[geom_id][0])
        point = center + rotation[:, 0] * (half_x - 0.0001)
        occupancy = build_occupancy(
            "direct",
            box_points(
                point,
                [0.00002, 0.00002, 0.00002],
                count=120,
                seed=106,
            ),
            voxel_size=0.00005,
        )
        blocker = ClutterAABB(
            name="direct",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )

        reason = push_planning._forbidden_push_contact_reason(
            mujoco,
            model,
            eval_shapes.HOME,
            blocker,
            np.zeros(2),
            contact_mode="fixed_root",
            whole_robot=True,
            runtime_guarded_bodies=("wrist", "gripper", "moving_jaw_so101_v1"),
        )

        self.assertEqual(reason, "push_geometry:moving_root_col")

    def test_root_geometries_inherit_observation_band_but_pads_do_not(self):
        """两个爪根可使用观测误差带，但只有固定爪根能确认计划接触。"""

        self.assertEqual(
            push_planning._push_geom_observation_tolerance(
                "fixed_root_col", "fixed_root", 0.001
            ),
            0.001,
        )
        self.assertEqual(
            push_planning._push_geom_observation_tolerance(
                "moving_root_col", "fixed_root", 0.001
            ),
            0.001,
        )
        for passive_geom in (
            "fixed_pad_col",
            "moving_pad_col",
            "wrist_col",
            "upper_arm_col",
        ):
            self.assertEqual(
                push_planning._push_geom_observation_tolerance(
                    passive_geom, "fixed_root", 0.001
                ),
                0.0,
            )
        self.assertEqual(
            push_planning._push_geom_observation_tolerance(
                "fixed_pad_col", "fixed_pad", 0.001
            ),
            0.001,
        )

    def test_runtime_body_deferral_does_not_hide_named_pad_proxy(self):
        """夹垫与无名网格共用 body 时，仍必须在规划期被拒绝。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        data = mujoco.MjData(model)
        data.qpos[:6] = np.asarray(eval_shapes.HOME, dtype=float)
        mujoco.mj_forward(model, data)
        pad_center = np.asarray(
            data.geom_xpos[model.geom("fixed_pad_col").id],
            dtype=float,
        )
        occupancy = build_occupancy(
            "pad_blocker",
            box_points(
                pad_center,
                [0.00002, 0.00002, 0.00002],
                count=120,
                seed=106,
            ),
            voxel_size=0.00005,
        )
        blocker = ClutterAABB(
            name="pad_blocker",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )

        reason = push_planning._forbidden_push_contact_reason(
            mujoco,
            model,
            eval_shapes.HOME,
            blocker,
            np.zeros(2),
            contact_mode="fixed_root",
            whole_robot=True,
            observation_penetration_tolerance=0.001,
            runtime_guarded_bodies=("gripper",),
        )

        self.assertEqual(reason, "push_geometry:fixed_pad_col")

    def test_pad_solid_completion_is_narrow_and_reversible(self):
        """实体补全只服务爪根模式的夹垫，且有独立回退开关。"""

        source = inspect.getsource(
            push_planning._forbidden_push_contact_reason
        )
        self.assertIn("CLUTTER_PUSH_STRICT_PAD_SOLID_COMPLETION", source)
        self.assertIn("pad_guard_points = _solid_blocker_guard_points", source)
        self.assertIn(
            "strict_pad_clearance = _fixed_root_pad_needs_planning_clearance",
            source,
        )
        self.assertTrue(cfg.CLUTTER_PUSH_STRICT_PAD_SOLID_COMPLETION)

    def test_default_fixed_root_roll_fallback_keeps_legacy_seed_first(self):
        """默认滚转回退先试旧姿态，再覆盖正负九十度。"""

        model = SimpleNamespace(
            jnt_range=np.tile(np.array([[-2.0, 2.0]], dtype=float), (6, 1)),
        )
        preferred = np.array([0.1, -0.8, 0.6, 0.5, 0.0, 0.2], dtype=float)
        seeds = push_planning.fixed_root_roll_seed_candidates(model, preferred)

        self.assertGreaterEqual(len(seeds), 5)
        np.testing.assert_allclose(seeds[0], preferred)
        wrist_rolls = [float(seed[4]) for seed in seeds]
        self.assertTrue(any(abs(value + np.pi / 2.0) < 1e-6 for value in wrist_rolls))
        self.assertTrue(any(abs(value - np.pi / 2.0) < 1e-6 for value in wrist_rolls))

    def test_push_approach_sampling_follows_joint_distance(self):
        """爪根与爪尖接近路径都按关节距离加密，并保留回退开关。"""

        start = np.zeros(6, dtype=float)
        goal = np.array([0.30, 0.05, 0.0, 0.0, 0.0, 0.8], dtype=float)
        root_count = push_planning._push_approach_geometry_sample_count(
            start,
            goal,
            7,
            "fixed_root",
        )
        pad_count = push_planning._push_approach_geometry_sample_count(
            start,
            goal,
            7,
            "fixed_pad",
        )

        self.assertEqual(root_count, 25)
        self.assertEqual(pad_count, 25)
        with patch.object(
            cfg,
            "CLUTTER_PUSH_APPROACH_MAX_JOINT_STEP",
            0.0,
        ), patch.object(cfg, "CLUTTER_PUSH_ROOT_APPROACH_MAX_JOINT_STEP", 0.0):
            restored = push_planning._push_approach_geometry_sample_count(
                start,
                goal,
                7,
                "fixed_root",
            )
        self.assertEqual(restored, 7)

    def test_push_approach_uses_dedicated_guarded_speed(self):
        """非接触接近段必须使用可回退的专用慢速配置。"""

        source = inspect.getsource(push_plan_executor._execute_push_plan_impl)
        self.assertIn(
            'step_size=float(getattr(cfg, "CLUTTER_PUSH_APPROACH_STEP", 0.005))',
            source,
        )
        self.assertAlmostEqual(float(cfg.CLUTTER_PUSH_APPROACH_STEP), 0.0005)

    def test_wrist_allowance_matches_execution_phase_and_scope(self):
        """手腕 2 mm 容差只用于单障碍根部推的接触后相关阶段。"""

        expected = ("wrist", "gripper", "moving_jaw_so101_v1")
        self.assertEqual(
            push_planning.direct_blocker_runtime_guarded_bodies(
                "fixed_root", 1, "pre_to_contact"
            ),
            expected,
        )
        self.assertEqual(
            push_planning.direct_blocker_runtime_guarded_bodies(
                "fixed_root", 1, "shove"
            ),
            expected,
        )
        self.assertEqual(
            push_planning.direct_blocker_runtime_guarded_bodies(
                "fixed_root", 1, "retreat"
            ),
            expected,
        )
        self.assertEqual(
            push_planning.direct_blocker_runtime_guarded_bodies(
                "fixed_root", 1, "above_to_pre"
            ),
            (),
        )
        self.assertEqual(
            push_planning.direct_blocker_runtime_guarded_bodies(
                "fixed_root", 2, "shove"
            ),
            (),
        )
        auxiliary_expected = ("gripper", "moving_jaw_so101_v1")
        self.assertEqual(
            push_planning.direct_blocker_runtime_guarded_bodies(
                "fixed_pad", 1, "shove"
            ),
            auxiliary_expected,
        )
        self.assertEqual(
            push_planning.direct_blocker_runtime_guarded_bodies(
                "fixed_pad", 1, "pre_to_contact"
            ),
            auxiliary_expected,
        )
        self.assertEqual(
            push_planning.direct_blocker_runtime_guarded_bodies(
                "fixed_pad", 1, "retreat"
            ),
            auxiliary_expected,
        )
        self.assertEqual(
            push_planning.direct_blocker_runtime_guarded_bodies(
                "fixed_pad", 1, "above_to_pre"
            ),
            (),
        )

    def test_scale_aware_contact_uses_pad_only_for_compact_single_blocker(self):
        """紧凑单障碍使用爪尖，成组或高大障碍继续使用根部宽面。"""

        compact = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=np.empty((0, 3)),
            mins=np.array([0.25, -0.025, cfg.PLAT_TOP]),
            maxs=np.array([0.30, 0.025, cfg.PLAT_TOP + 0.060]),
        )
        tall = dataclasses.replace(
            compact,
            maxs=np.array([0.30, 0.025, cfg.PLAT_TOP + 0.100]),
        )
        broad = dataclasses.replace(
            compact,
            maxs=np.array([0.33, 0.025, cfg.PLAT_TOP + 0.060]),
        )

        self.assertEqual(
            push_clearance.scale_aware_push_contact_mode(compact, 1, 0.060),
            "fixed_pad",
        )
        self.assertEqual(
            push_clearance.scale_aware_push_contact_mode(compact, 2, 0.060),
            "fixed_root",
        )
        self.assertEqual(
            push_clearance.scale_aware_push_contact_mode(tall, 1, 0.100),
            "fixed_root",
        )
        self.assertEqual(
            push_clearance.scale_aware_push_contact_mode(broad, 1, 0.060),
            "fixed_root",
        )

    def test_push_runtime_tolerates_only_shallow_root_graze(self):
        """执行期容许数值级根部轻擦，但较深根部接触仍必须中止。"""

        geom_names = ["clutter_00", "fixed_root_col"]
        body_names = ["clutter_00", "gripper"]

        class FakeModel:
            ngeom = 2
            geom_contype = np.ones(2, dtype=int)
            geom_bodyid = np.array([0, 1], dtype=int)

            @staticmethod
            def geom(geom_id):
                return SimpleNamespace(name=geom_names[int(geom_id)])

            @staticmethod
            def body(body_id):
                return SimpleNamespace(name=body_names[int(body_id)])

        def contacts_at(distance):
            data = SimpleNamespace(
                ncon=1,
                contact=[SimpleNamespace(geom1=0, geom2=1, dist=float(distance))],
            )
            return push_clearance.guarded_robot_contacts(
                FakeModel(),
                data,
                guard_geom_ids={0},
                tolerated_geom_ids={0},
                tolerated_robot_geom_ids={1},
                max_tolerated_penetration=cfg.CLUTTER_PUSH_ROOT_GRAZE_TOLERANCE,
            )

        self.assertEqual(contacts_at(-0.0001), [])
        self.assertEqual(len(contacts_at(-0.0003)), 1)
        self.assertEqual(cfg.CLUTTER_PUSH_ROOT_GRAZE_TOLERANCE, 0.0002)

        # The planning guard remains independent and still forbids root geoms.
        source = inspect.getsource(push_plan_executor._execute_push_plan_impl)
        self.assertIn("_push_forbidden_contact_geom_ids", source)
        self.assertIn("tolerated_robot_contact_geom_ids", source)

    def test_push_runtime_applies_wrist_and_moving_root_tolerances_separately(self):
        """wrist 可浅擦 2 mm，moving-root 仍保持 1 mm 上限。"""

        geom_names = ["clutter_00", "moving_root_col", ""]
        body_names = ["clutter_00", "moving_jaw_so101_v1", "wrist"]

        class FakeModel:
            ngeom = 3
            geom_contype = np.ones(3, dtype=int)
            geom_bodyid = np.array([0, 1, 2], dtype=int)

            @staticmethod
            def geom(geom_id):
                return SimpleNamespace(name=geom_names[int(geom_id)])

            @staticmethod
            def body(body_id):
                return SimpleNamespace(name=body_names[int(body_id)])

        def contacts_for(robot_geom_id, penetration):
            data = SimpleNamespace(
                ncon=1,
                contact=[
                    SimpleNamespace(
                        geom1=0,
                        geom2=int(robot_geom_id),
                        dist=-float(penetration),
                    )
                ],
            )
            return push_clearance.guarded_robot_contacts(
                FakeModel(),
                data,
                guard_geom_ids={0},
                tolerated_geom_ids={0},
                tolerated_robot_geom_ids={1, 2},
                max_tolerated_penetration=0.001,
                tolerated_robot_geom_penetrations={2: 0.002},
            )

        self.assertEqual(contacts_for(2, 0.0019), [])
        self.assertEqual(len(contacts_for(2, 0.0021)), 1)
        self.assertEqual(contacts_for(1, 0.0009), [])
        self.assertEqual(len(contacts_for(1, 0.0011)), 1)

    def test_precontact_root_tolerance_is_narrowly_scoped(self):
        """2 mm 容差只覆盖当前推动模式对应的爪根总成。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        eligible = {
            model.geom(geom_id).name
            for geom_id in push_clearance._precontact_root_graze_geom_ids(
                model,
                "fixed_pad",
                1,
            )
        }
        self.assertEqual(eligible, {"fixed_root_col", "moving_root_col"})
        fixed_root_ids = push_clearance._precontact_root_graze_geom_ids(
            model,
            "fixed_root",
            1,
        )
        self.assertEqual(
            {model.geom(geom_id).name for geom_id in fixed_root_ids},
            {"", "fixed_root_col"},
        )
        self.assertEqual(
            {
                model.body(model.geom_bodyid[geom_id]).name
                for geom_id in fixed_root_ids
            },
            {"gripper"},
        )
        self.assertNotIn(model.geom("fixed_pad_col").id, fixed_root_ids)
        self.assertNotIn(model.geom("moving_root_col").id, fixed_root_ids)
        self.assertNotIn(model.geom("moving_pad_col").id, fixed_root_ids)
        self.assertEqual(
            push_clearance._precontact_root_graze_geom_ids(
                model,
                "fixed_pad",
                2,
            ),
            set(),
        )
        self.assertEqual(
            push_clearance._precontact_root_graze_geom_ids(
                model,
                "fixed_root",
                2,
            ),
            set(),
        )

    def test_fixed_root_shell_tolerance_continues_into_push_guard(self):
        """fixed-root 的 2 mm 外壳容差不应在 precontact/push 边界丢失。"""

        source = (CORE_DIR / "push_plan_executor.py").read_text()
        self.assertIn(
            "single_shove_tolerated_robot_ids\n            | precontact_root_graze_ids",
            source,
        )
        self.assertIn(
            "tolerated_robot_contact_penetrations=postcontact_robot_tolerances",
            source,
        )
        self.assertIn(
            "bounded_root_confirmation_ids = (\n        precontact_root_graze_ids - push_contact_ids",
            source,
        )
        self.assertIn(
            "auxiliary_contact_robot_geom_ids=contact_confirmation_auxiliary_ids",
            source,
        )
        self.assertIn(
            "precontact_root_graze_tolerance,\n        )",
            source,
        )
    def test_auxiliary_root_contact_is_large_single_fixed_pad_only(self):
        """辅助爪根确认只为大型单障碍爪尖回退提供候选几何。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        eligible_ids = push_clearance._auxiliary_root_contact_geom_ids(
            model,
            "fixed_pad",
            1,
            cfg.CLUTTER_PUSH_PAD_MAX_HEIGHT + 0.001,
        )
        eligible_names = {
            model.geom(geom_id).name for geom_id in eligible_ids
        }
        eligible_bodies = {
            model.body(model.geom_bodyid[geom_id]).name
            for geom_id in eligible_ids
        }
        self.assertTrue(
            {"fixed_root_col", "moving_root_col"}.issubset(eligible_names)
        )
        self.assertEqual(
            eligible_bodies,
            {"gripper", "moving_jaw_so101_v1"},
        )
        self.assertEqual(
            push_clearance._auxiliary_root_contact_geom_ids(
                model,
                "fixed_pad",
                1,
                cfg.CLUTTER_PUSH_PAD_MAX_HEIGHT,
            ),
            set(),
        )

    def test_auxiliary_fingers_cover_single_root_and_pad_pushes(self):
        """Closed-jaw fingers may assist either single-blocker push face."""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        eligible_ids = push_clearance._auxiliary_finger_contact_geom_ids(
            model,
            "fixed_root",
            1,
        )
        self.assertEqual(
            {model.geom(geom_id).name for geom_id in eligible_ids},
            {"fixed_finger_col", "moving_finger_col"},
        )
        self.assertEqual(
            push_clearance._auxiliary_finger_contact_geom_ids(
                model,
                "fixed_root",
                2,
            ),
            set(),
        )
        self.assertEqual(
            push_clearance._auxiliary_finger_contact_geom_ids(
                model,
                "fixed_pad",
                1,
            ),
            eligible_ids,
        )
        self.assertEqual(
            push_clearance._auxiliary_finger_contact_geom_ids(
                model,
                "fixed_pad",
                2,
            ),
            set(),
        )
        self.assertEqual(
            push_planning.auxiliary_finger_planning_contact_geom_names(
                "fixed_root",
                1,
            ),
            ("fixed_finger_col", "moving_finger_col"),
        )
        self.assertEqual(
            push_planning.auxiliary_finger_planning_contact_geom_names(
                "fixed_pad",
                1,
            ),
            ("fixed_finger_col", "moving_finger_col"),
        )
        self.assertEqual(
            push_planning.auxiliary_finger_planning_contact_geom_names(
                "fixed_finger",
                1,
            ),
            (),
        )
        self.assertEqual(
            push_planning.auxiliary_finger_planning_contact_geom_names(
                "fixed_pad",
                2,
            ),
            (),
        )
        self.assertEqual(
            cfg.CLUTTER_PUSH_AUXILIARY_FINGER_CONTACT_TOLERANCE,
            0.002,
        )
        self.assertEqual(
            push_clearance._auxiliary_root_contact_geom_ids(
                model,
                "fixed_pad",
                2,
                0.10,
            ),
            set(),
        )
        self.assertEqual(
            push_clearance._auxiliary_root_contact_geom_ids(
                model,
                "fixed_root",
                1,
                0.10,
            ),
            set(),
        )

    def test_selected_blocker_allows_every_other_robot_geom_as_auxiliary(self):
        """当前障碍可与任意非主推面机器人碰撞体有界辅助接触。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        primary = push_clearance._push_contact_geom_ids(model, "fixed_root")
        auxiliary = (
            push_plan_executor.selected_blocker_auxiliary_contact_geom_ids(
                model,
                primary,
            )
        )
        self.assertEqual(auxiliary, push_clearance._robot_geom_ids(model) - primary)
        self.assertTrue(primary.isdisjoint(auxiliary))
        self.assertIn(model.geom("fixed_finger_col").id, auxiliary)
        self.assertIn(model.geom("moving_finger_col").id, auxiliary)
        self.assertNotIn(model.geom("target").id, auxiliary)
        self.assertTrue(
            cfg.CLUTTER_PUSH_SELECTED_BLOCKER_AUXILIARY_CONTACT_ENABLED
        )
        self.assertEqual(
            cfg.CLUTTER_PUSH_SELECTED_BLOCKER_AUXILIARY_CONTACT_TOLERANCE,
            0.002,
        )

        executor_source = inspect.getsource(
            push_plan_executor._execute_push_plan_impl
        )
        self.assertIn(
            "| selected_blocker_auxiliary_contact_ids",
            executor_source,
        )
        unload_source = inspect.getsource(
            push_plan_executor.run_group_push_unload
        )
        self.assertNotIn(
            'name in {"fixed_finger_col", "moving_finger_col"}',
            unload_source,
        )

    def test_low_precontact_start_requires_real_free_run_and_contact_height(self):
        """The solved FK pose, not only its requested gap, defines safety.

        安全性必须根据求解后的 FK 位置判断，不能只信任名义 gap。
        """

        contact = np.array([0.25, 0.02, 0.08], dtype=float)
        direction = np.array([1.0, 0.0], dtype=float)
        diagnostics: dict[str, object] = {}
        self.assertIsNone(
            push_planning._low_precontact_free_run_reason(
                np.array([0.20, 0.02, 0.08], dtype=float),
                contact,
                direction,
                minimum_standoff=0.035,
                diagnostics=diagnostics,
            )
        )
        self.assertAlmostEqual(
            float(diagnostics["precontact_actual_standoff"]),
            0.05,
        )
        self.assertEqual(
            push_planning._low_precontact_free_run_reason(
                np.array([0.23, 0.02, 0.08], dtype=float),
                contact,
                direction,
                minimum_standoff=0.035,
            ),
            "precontact_start_too_close",
        )
        self.assertEqual(
            push_planning._low_precontact_free_run_reason(
                np.array([0.20, 0.02, 0.10], dtype=float),
                contact,
                direction,
                minimum_standoff=0.035,
            ),
            "precontact_start_height_mismatch",
        )

    def test_low_precontact_standoff_adapts_to_contact_assembly(self):
        """Required retreat equals assembly overhang plus the free-run band.

        所需退距应等于当前推动总成前伸量加无接触行程。
        """

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        data = mujoco.MjData(model)
        data.qpos[:6] = np.asarray(eval_shapes.HOME, dtype=float)[:6]
        mujoco.mj_forward(model, data)
        site_id = int(model.site("fixed_pad").id)
        required, overhang, limiting_geom = (
            push_planning._adaptive_precontact_required_standoff(
                mujoco,
                model,
                data,
                site_id,
                np.array([1.0, 0.0], dtype=float),
                ("fixed_pad_col", "fixed_finger_col", "moving_finger_col"),
            )
        )
        self.assertGreater(overhang, 0.0)
        self.assertAlmostEqual(
            required,
            overhang + cfg.CLUTTER_PUSH_LOW_PRECONTACT_MIN_FREE_RUN,
        )
        self.assertIn(
            limiting_geom,
            {"fixed_pad_col", "fixed_finger_col", "moving_finger_col"},
        )

    def test_auxiliary_fingers_begin_only_after_verified_low_start(self):
        """The stand-off sample stays strict before runtime-guarded contact."""

        source = inspect.getsource(push_planning.push_geometry_path_reason)
        self.assertIn(
            'phase == "pre_to_contact" and sample_index > 0',
            source,
        )
        self.assertIn("require_low_precontact_free_run", source)

    def test_auxiliary_root_planning_deferral_matches_execution_scope(self):
        """规划期只在执行器可确认的大型单障碍接触邻域延后爪根判定。"""

        compact = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=np.empty((0, 3)),
            mins=np.array([0.24, -0.03, cfg.PLAT_TOP]),
            maxs=np.array(
                [0.29, 0.03, cfg.PLAT_TOP + cfg.CLUTTER_PUSH_PAD_MAX_HEIGHT]
            ),
        )
        large = dataclasses.replace(
            compact,
            maxs=np.array(
                [
                    0.29,
                    0.03,
                    cfg.PLAT_TOP + cfg.CLUTTER_PUSH_PAD_MAX_HEIGHT + 0.001,
                ]
            ),
        )
        self.assertEqual(
            push_planning.auxiliary_root_planning_contact_geom_names(
                large, "fixed_pad", 1
            ),
            ("fixed_root_col", "moving_root_col"),
        )
        self.assertEqual(
            push_planning.auxiliary_root_planning_contact_geom_names(
                compact, "fixed_pad", 1
            ),
            (),
        )
        self.assertEqual(
            push_planning.auxiliary_root_planning_contact_geom_names(
                large, "fixed_pad", 2
            ),
            (),
        )
        self.assertEqual(
            push_planning.auxiliary_root_planning_contact_geom_names(
                large, "fixed_root", 1
            ),
            (),
        )

    def test_auxiliary_root_confirmation_requires_motion_in_controller(self):
        """爪根不能单独确认计划接触，必须同时确认当前障碍已移动。"""

        confirm = push_clearance.auxiliary_contact_confirms_planned_contact
        self.assertFalse(confirm(False, False))
        self.assertFalse(confirm(True, False))
        self.assertFalse(confirm(False, True))
        self.assertTrue(confirm(True, True))
        source = inspect.getsource(push_clearance.run_joint_path)
        self.assertIn("auxiliary_contact_robot_geom_ids", source)
        self.assertIn("auxiliary_contact_now", source)
        self.assertIn("auxiliary_contact_confirms_planned_contact", source)
        self.assertIn('"auxiliary_root_contact_with_motion"', source)
        executor_source = inspect.getsource(
            push_plan_executor._execute_push_plan_impl
        )
        self.assertIn(
            "auxiliary_contact_robot_geom_ids=contact_confirmation_auxiliary_ids",
            executor_source,
        )
        self.assertIn("auxiliary_finger_contact_ids", executor_source)

    def test_fixed_pad_precontact_root_tolerance_rejects_deeper_contact(self):
        """当前障碍的 2 mm 双爪根浅接触可通过，更深接触仍拒绝。"""

        geom_names = ["clutter_00", "moving_root_col", "fixed_root_col"]
        body_names = ["clutter_00", "moving_jaw_so101_v1", "gripper"]

        class FakeModel:
            ngeom = 3
            geom_contype = np.ones(3, dtype=int)
            geom_bodyid = np.array([0, 1, 2], dtype=int)

            @staticmethod
            def geom(geom_id):
                return SimpleNamespace(name=geom_names[int(geom_id)])

            @staticmethod
            def body(body_id):
                return SimpleNamespace(name=body_names[int(body_id)])

        def contacts_at(robot_geom_id, penetration):
            data = SimpleNamespace(
                ncon=1,
                contact=[
                    SimpleNamespace(
                        geom1=0,
                        geom2=int(robot_geom_id),
                        dist=-float(penetration),
                    )
                ],
            )
            return push_clearance.guarded_robot_contacts(
                FakeModel(),
                data,
                guard_geom_ids={0},
                tolerated_geom_ids={0},
                tolerated_robot_geom_ids={1, 2},
                tolerated_robot_geom_penetrations={
                    1: cfg.CLUTTER_PUSH_EXECUTION_PRECONTACT_ROOT_TOLERANCE,
                    2: cfg.CLUTTER_PUSH_EXECUTION_PRECONTACT_ROOT_TOLERANCE,
                },
            )

        tolerance = cfg.CLUTTER_PUSH_EXECUTION_PRECONTACT_ROOT_TOLERANCE
        for robot_geom_id in (1, 2):
            self.assertEqual(contacts_at(robot_geom_id, tolerance - 0.0001), [])
            self.assertEqual(
                len(contacts_at(robot_geom_id, tolerance + 0.0001)),
                1,
            )

    def test_fixed_pad_planner_applies_precontact_tolerance_to_both_roots(self):
        """Planning must match the executor's documented two-root tolerance."""

        planner_source = inspect.getsource(push_planning.push_geometry_path_reason)
        route_source = inspect.getsource(
            push_planning.guarded_push_approach_edge_reason
        )
        expected = 'str(contact_mode) in {"fixed_root", "fixed_pad"}'
        self.assertIn(expected, planner_source)
        self.assertIn(expected, route_source)

    def test_fixed_pad_precontact_tolerance_does_not_cover_other_blockers(self):
        """容差的物体侧白名单仍只包含当前直接障碍。"""

        source = inspect.getsource(push_plan_executor._execute_push_plan_impl)
        self.assertIn("precontact_root_graze_ids", source)
        self.assertIn("{int(blocker_geom_id)}", source)
        self.assertIn("precontact_robot_tolerances", source)

    def test_push_lateral_offsets_default_to_face_centre_with_rollback(self):
        occupancy = build_occupancy(
            "clutter_00",
            box_points([0.264, 0.022, 0.08], [0.020, 0.022, 0.025]),
        )
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        offsets = push_clearance._push_lateral_offsets(blocker, np.array([0.0, 1.0]))
        self.assertEqual(offsets, (0.0,))

        with patch.object(cfg, "CLUTTER_PUSH_EDGE_CONTACT_ENABLED", True):
            offsets = push_clearance._push_lateral_offsets(
                blocker,
                np.array([0.0, 1.0]),
            )
        expected = blocker.half[0] + cfg.CLUTTER_PUSH_EDGE_CONTACT_OVERHANG
        self.assertEqual(len(offsets), 5)
        self.assertAlmostEqual(offsets[0], 0.0)
        self.assertAlmostEqual(offsets[1], -0.5 * expected)
        self.assertAlmostEqual(offsets[2], 0.5 * expected)
        self.assertAlmostEqual(offsets[3], -expected)
        self.assertAlmostEqual(offsets[4], expected)

    def test_incremental_clear_accepts_short_progress_without_relaxing_ik(self):
        allowed, reason = push_clearance.incremental_clearance_allowed(0.0, 0.018, 0.035)
        self.assertTrue(allowed)
        self.assertEqual(reason, "incremental_progress")
        self.assertEqual(cfg.CLUTTER_PUSH_IK_MAX_ERR, 0.010)
        self.assertEqual(cfg.CLUTTER_LOCAL_CLEAR_SINGLE_SHOVE_MAX, 0.035)

    def test_incremental_clear_rejects_long_or_unproductive_push(self):
        self.assertEqual(
            push_clearance.incremental_clearance_allowed(0.0, 0.028, 0.07),
            (False, "incremental_shove_too_long"),
        )
        self.assertEqual(
            push_clearance.incremental_clearance_allowed(0.010, 0.018, 0.035),
            (False, "insufficient_gap_progress"),
        )

    def test_pad_contact_target_stays_upstream_of_observed_surface(self):
        surface = np.array([0.25, 0.02])
        direction = np.array([0.0, 1.0])
        target = push_clearance._pad_contact_target(
            surface,
            direction,
            "fixed_root",
        )
        np.testing.assert_allclose(target, [0.25, 0.005])
        self.assertEqual(cfg.CLUTTER_PUSH_PAD_CONTACT_GAP, 0.014)
        self.assertEqual(cfg.CLUTTER_PUSH_PRECONTACT_FACE_GAP, 0.008)
        self.assertEqual(cfg.CLUTTER_PUSH_ROOT_OBSERVED_STANDOFF, 0.001)
        self.assertAlmostEqual(
            push_clearance._commanded_pad_travel(0.035, "fixed_root"),
            0.044,
        )
        # The upstream retreat and added travel cancel at the final endpoint.
        endpoint = target + direction * push_clearance._commanded_pad_travel(
            0.035,
            "fixed_root",
        )
        np.testing.assert_allclose(endpoint, [0.25, 0.049])

        pad_target = push_clearance._pad_contact_target(
            surface,
            direction,
            "fixed_pad",
        )
        np.testing.assert_allclose(pad_target, [0.25, 0.006])
        self.assertAlmostEqual(
            push_clearance._commanded_pad_travel(0.035, "fixed_pad"),
            0.043,
        )

    def test_push_surface_uses_outer_observed_face_without_single_outlier(self):
        points = box_points([0.264, 0.022, 0.08], [0.020, 0.024, 0.025], count=2000, seed=12)
        points = np.vstack([points, [[0.264, -0.20, 0.08]]])
        occupancy = build_occupancy("clutter_00", points)
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        surface = push_clearance._observed_upstream_surface(blocker, np.array([0.0, 1.0]))
        self.assertAlmostEqual(surface[1], -0.002, delta=0.002)
        self.assertGreater(surface[1], -0.05)

    def test_diagonal_push_surface_intersects_obb_centre_line(self):
        """斜向候选也必须命中 OBB 侧面，不得把棱角投影套到轮廓外。"""

        points = box_points([0.25, 0.03, 0.08], [0.030, 0.020, 0.025], count=4000, seed=55)
        occupancy = build_occupancy("clutter_00", points)
        blocker = ClutterAABB(
            name="clutter_00",
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        direction = np.array([1.0, 0.25], dtype=float)
        direction /= np.linalg.norm(direction)
        surface = push_clearance._observed_upstream_surface(blocker, direction)
        local_surface = occupancy.obb_axes_xy.T @ (surface - occupancy.obb_center_xy)
        local_direction = occupancy.obb_axes_xy.T @ direction
        active_axis = int(np.argmax(np.abs(local_surface) / np.maximum(occupancy.obb_half_xy, 1e-6)))
        self.assertAlmostEqual(
            abs(float(local_surface[active_axis])),
            float(occupancy.obb_half_xy[active_axis]),
            delta=0.004,
        )
        self.assertLessEqual(float(local_surface @ local_direction), 0.0)

    def test_motor_effort_and_tracking_error_use_robot_state_only(self):
        data = SimpleNamespace(
            actuator_force=np.array([3.0, 4.0, 0.0, 0.0, 0.0, 99.0]),
            ctrl=np.array([0.2, 0.0, -0.1, 0.0, 0.0, 0.6]),
            qpos=np.array([0.1, 0.0, -0.1, 0.0, 0.0, 42.0]),
        )
        self.assertEqual(push_clearance.motor_effort_proxy(data), (5.0, 4.0))
        tracking_l2, tracking_max = push_clearance.joint_tracking_error(data)
        self.assertAlmostEqual(tracking_l2, 0.1)
        self.assertAlmostEqual(tracking_max, 0.1)

    def test_state_conditioned_effort_monitor_subtracts_normal_motion_load(self):
        """同一机器人状态的正常负载应被消除，额外加载应保留为残差。"""

        data = SimpleNamespace(
            qpos=np.zeros(6, dtype=float),
            qvel=np.zeros(6, dtype=float),
            ctrl=np.zeros(6, dtype=float),
            actuator_force=np.array([1.0, 2.0, 3.0, 2.0, 1.0, 99.0]),
        )
        monitor = push_clearance.StateConditionedEffortMonitor(
            min_samples=4,
            neighbors=4,
        )
        for offset in (0.0, 0.001, -0.001, 0.002):
            data.qpos[:5] = offset
            data.ctrl[:5] = offset
            monitor.add_baseline(data)

        data.qpos[:5] = 0.0
        data.ctrl[:5] = 0.0
        _, normal_residual = monitor.residual(data)
        self.assertLess(normal_residual, 1e-9)
        data.actuator_force[2] += 2.5
        _, loaded_residual = monitor.residual(data)
        self.assertAlmostEqual(loaded_residual, 2.5)
        self.assertGreater(
            monitor.residual_peak,
            cfg.CLUTTER_PUSH_EFFORT_SLOW_RESIDUAL,
        )

    def test_push_progress_reports_along_motion_and_lateral_error(self):
        metrics = push_clearance.push_progress_metrics(
            direction=np.array([1.0, 0.0]),
            planned_distance=0.040,
            blocker_start=np.array([0.20, 0.00, 0.06]),
            blocker_current=np.array([0.231, 0.004, 0.061]),
            pad_start_projection=0.18,
            pad_current_projection=0.215,
        )
        self.assertAlmostEqual(metrics["actual_push_distance"], 0.031)
        self.assertAlmostEqual(metrics["lateral_drift"], 0.004)
        self.assertAlmostEqual(metrics["vertical_drift"], 0.001)
        self.assertAlmostEqual(metrics["remaining_distance"], 0.009)
        self.assertAlmostEqual(metrics["pad_advance"], 0.035)

    def test_interrupted_push_rescans_only_after_safe_retreat(self):
        result = {
            "status": "safety_abort",
            "safe_retreat_complete": True,
            "rescan_required": True,
            "offline_safety_contacts": ["privileged-label-not-for-branching"],
        }
        self.assertTrue(easy_runner.interrupted_push_should_rescan(result))
        result["safe_retreat_complete"] = False
        self.assertFalse(easy_runner.interrupted_push_should_rescan(result))

    def test_guarded_retreat_motion_gate_depends_on_release_state(self):
        """紧急脱困可只审计，脱离后的正常回撤必须严格门控。"""

        executor_source = inspect.getsource(
            push_plan_executor._execute_push_plan_impl
        )
        recovery_source = executor_source[
            executor_source.index("def recover_after_interrupt") :
            executor_source.index("approach_started_at = phase_started")
        ]
        self.assertIn(
            "enforce_recovery_motion_envelope: bool = False",
            recovery_source,
        )
        self.assertIn(
            "enforce_motion_envelope=enforce_recovery_motion_envelope",
            recovery_source,
        )
        simple_source = executor_source[
            executor_source.index("if simple_home_retrace:") :
            executor_source.index(
                "elif push_interrupted and not interrupt_endpoint_local_unload"
            )
        ]
        self.assertIn("enforce_recovery_motion_envelope=True", simple_source)
        controller_source = inspect.getsource(push_clearance.run_joint_path)
        self.assertIn("if not bool(enforce_motion_envelope)", controller_source)
        workflow_source = inspect.getsource(easy_runner.run)
        self.assertIn('"object_motion_envelope_violation"', workflow_source)

    def test_group_effort_probe_requests_rescan_without_claiming_success(self):
        """中断原因和对象身份不影响决定；只认安全回撤完成标志。"""

        result = {
            "status": "push_motion_unconfirmed",
            "safe_retreat_complete": True,
            "rescan_required": True,
        }
        self.assertTrue(easy_runner.interrupted_push_should_rescan(result))
        result["status"] = "push_effort_limit"
        self.assertTrue(easy_runner.interrupted_push_should_rescan(result))
        result["rescan_required"] = False
        self.assertFalse(easy_runner.interrupted_push_should_rescan(result))

    def test_zero_displacement_push_does_not_consume_scene_action(self):
        """安全中止的零位移或亚毫米噪声不应消耗场景动作预算。"""

        self.assertFalse(
            easy_runner.push_consumes_scene_action(
                {
                    "status": "push_effort_limit",
                    "safe_retreat_complete": True,
                    "actual_push_distance": 8e-17,
                    "lateral_drift": 0.0004,
                    "vertical_drift": 0.0,
                }
            )
        )

    def test_any_effective_push_motion_consumes_scene_action(self):
        """任一方向达到 1 mm 都意味着观测几何过期并消耗预算。"""

        self.assertTrue(
            easy_runner.push_consumes_scene_action(
                {
                    "actual_push_distance": 0.0,
                    "lateral_drift": cfg.SCENE_ACTION_MIN_EFFECTIVE_PUSH_DISTANCE,
                    "vertical_drift": 0.0,
                }
            )
        )
        self.assertTrue(
            easy_runner.push_consumes_scene_action(
                {
                    "actual_push_distance": -0.0012,
                    "lateral_drift": 0.0,
                    "vertical_drift": 0.0,
                }
            )
        )

    def test_missing_push_motion_telemetry_consumes_budget_conservatively(self):
        """旧结果缺少位移字段时不得悄悄获得免费动作。"""

        self.assertTrue(easy_runner.push_consumes_scene_action({"status": "ok"}))

    def test_scene_action_count_keeps_attempts_but_charges_only_effective_motion(self):
        """预算与审计列表长度解耦，同时搬移动作仍正常计数。"""

        pushes = [
            {"actual_push_distance": 0.0, "lateral_drift": 0.0},
            {"actual_push_distance": 0.014, "lateral_drift": 0.004},
        ]
        relocations = [{"status": "ok"}]
        self.assertEqual(easy_runner.scene_action_count(pushes, relocations), 2)

    def test_zero_motion_push_edge_is_excluded_until_scene_changes(self):
        """重扫后不得重复执行已经零位移中断的同一接近边。"""

        exclusions: dict[str, set[str]] = {}
        remembered = easy_runner.remember_zero_motion_push_edges(
            exclusions,
            {
                "blocker": "clutter_00",
                "pushes": [
                    {
                        "blocker": "clutter_00",
                        "direct_contact_blocker": "clutter_00",
                        "edge": "local_0",
                        "actual_push_distance": 0.0002,
                        "lateral_drift": 0.0,
                        "vertical_drift": 0.0,
                    },
                    {
                        "blocker": "clutter_01",
                        "edge": "local_3",
                        "actual_push_distance": 0.012,
                        "lateral_drift": 0.0,
                        "vertical_drift": 0.0,
                    },
                ],
            },
        )

        self.assertEqual(remembered, [{"blocker": "clutter_00", "edge": "local_0"}])
        self.assertEqual(exclusions, {"clutter_00": {"local_0"}})

    def test_terminal_push_taper_reduces_advance_and_effort_to_below_friction(self):
        far = push_clearance.terminal_push_advance_cap(0.012, 0.012, 0.15, 0.02)
        middle = push_clearance.terminal_push_advance_cap(0.006, 0.012, 0.15, 0.02)
        endpoint = push_clearance.terminal_push_advance_cap(0.0, 0.012, 0.15, 0.02)
        self.assertAlmostEqual(far, 0.15)
        self.assertGreater(far, middle)
        self.assertGreater(middle, endpoint)
        self.assertAlmostEqual(endpoint, 0.02)

        self.assertAlmostEqual(
            push_clearance.terminal_effort_envelope(8.0, 0.012, 0.012, 0.95),
            8.0,
        )
        terminal = push_clearance.terminal_effort_envelope(8.0, 0.0, 0.012, 0.95)
        self.assertAlmostEqual(terminal, 7.6)
        self.assertLess(terminal, 8.0)

        baseline_terminal = push_clearance.terminal_effort_envelope(
            3.36,
            0.0,
            0.012,
            0.95,
            baseline_effort=3.35,
        )
        self.assertGreaterEqual(baseline_terminal, 3.35)
        self.assertAlmostEqual(baseline_terminal, 3.3595)

    def test_recorded_status_lines_are_burned_into_rgb_frame(self):
        frame = np.full((120, 240, 3), 255, dtype=np.uint8)
        rendered = eval_shapes.burn_status_lines(
            frame,
            {"status_lines": ["PUSH TELEMETRY | phase=PUSH", "planned=40.0 mm"]},
        )
        self.assertEqual(rendered.shape, frame.shape)
        self.assertFalse(np.array_equal(rendered, frame))
        np.testing.assert_array_equal(frame, np.full_like(frame, 255))

    def test_recorded_status_board_remains_compact_in_top_left_corner(self):
        """The video board must not obscure most of a 640x480 task frame.

        视频信息板必须保持在左上角，不得遮住 640x480 任务画面的大部分。
        """

        frame = np.full((480, 640, 3), 255, dtype=np.uint8)
        rendered = eval_shapes.burn_status_lines(
            frame,
            {"status_lines": ["STAGE | PUSH"] + ["parameter=" + "x" * 80] * 17},
        )
        changed = np.any(rendered != frame, axis=2)
        ys, xs = np.where(changed)
        self.assertLessEqual(int(xs.max()), 390)
        self.assertLessEqual(int(ys.max()), 300)

    def test_stage_listener_receives_terminal_stage_fields(self):
        received = []
        previous = easy_runner.shape_runner.set_stage_listener(
            lambda stage, fields: received.append((stage, fields))
        )
        try:
            easy_runner.shape_runner.print_stage(
                "observe", {"view": "home", "points": 42}
            )
        finally:
            easy_runner.shape_runner.set_stage_listener(previous)
        self.assertEqual(received, [("observe", {"view": "home", "points": 42})])

    def test_video_value_truncates_long_stage_details(self):
        compact = eval_shapes._video_value("x" * 100, limit=20)
        self.assertEqual(len(compact), 20)
        self.assertTrue(compact.endswith("..."))

    def test_recorder_stage_change_preserves_decision_only_snapshot(self):
        recorder = object.__new__(eval_shapes.OffscreenRecorder)
        recorder.latest_stage = "observe"
        recorder.latest_stage_fields = {}
        recorder.sticky_fields = {}
        recorder.last_data = object()
        recorder.stage_snapshot_repeats = 4
        recorder._append_frame = Mock()

        recorder.update_stage("target exposure audit", {"exposed": True})

        self.assertEqual(recorder.latest_stage, "target exposure audit")
        recorder._append_frame.assert_called_once_with(
            recorder.last_data,
            None,
            repeat=4,
        )

    def test_sim_time_recording_uses_physics_interval_without_hold_frames(self):
        """同步录像按物理时间编码，阶段切换不伪造静止时长。"""

        interval = eval_shapes.recording_frame_interval_seconds(0.001, 40, True)
        self.assertAlmostEqual(interval, 0.040)
        self.assertAlmostEqual(
            eval_shapes.recording_frame_interval_seconds(0.001, 40, False),
            0.060,
        )

        recorder = object.__new__(eval_shapes.OffscreenRecorder)
        recorder.latest_stage = "observe"
        recorder.latest_stage_fields = {}
        recorder.sticky_fields = {}
        recorder.last_data = object()
        recorder.synchronize_sim_time = True
        recorder.simulation_time_origin = None
        recorder.frame_interval_seconds = interval
        recorder.every = 40
        recorder.step = 39
        recorder.stage_snapshot_repeats = 0
        recorder._append_frame = Mock()
        recorder.update_stage("clear action", {"blocker": "clutter_02"})

        recorder._append_frame.assert_not_called()
        data = SimpleNamespace(time=0.390)
        recorder.capture(data)
        self.assertAlmostEqual(recorder.simulation_time_origin, 0.350)
        recorder._append_frame.assert_called_once_with(data, None)

    def test_recorder_capture_owns_state_without_live_renderer(self):
        """Capture must copy state and never invoke EGL during live control.

        实时控制阶段只能复制状态，不得创建或调用 EGL 渲染器。
        """

        recorder = object.__new__(eval_shapes.OffscreenRecorder)
        recorder.last_data = None
        recorder.step = 0
        recorder.every = 1
        recorder.synchronize_sim_time = False
        recorder.simulation_time_origin = None
        recorder.snapshots = []
        recorder.show_point_cloud = False
        recorder.point_cloud_panel = None
        recorder.renderer = Mock()
        recorder._status_overlay = Mock(
            return_value={"stage": "observe", "status_lines": []}
        )
        data = SimpleNamespace(
            time=1.25,
            qpos=np.array([1.0, 2.0]),
            qvel=np.array([3.0, 4.0]),
            ctrl=np.array([5.0]),
            act=np.array([], dtype=float),
            mocap_pos=np.empty((0, 3)),
            mocap_quat=np.empty((0, 4)),
        )

        recorder.capture(data)
        data.qpos[:] = -1.0

        self.assertEqual(len(recorder.snapshots), 1)
        np.testing.assert_array_equal(
            recorder.snapshots[0].qpos,
            np.array([1.0, 2.0]),
        )
        self.assertEqual(recorder.renderer.mock_calls, [])

    def test_deferred_replay_restores_snapshot_into_independent_data(self):
        """Offline replay restores owned state into a separate ``MjData``.

        离线回放必须恢复到独立 ``MjData``，不得改写实时 data。
        """

        recorder = object.__new__(eval_shapes.OffscreenRecorder)
        recorder.model = SimpleNamespace(na=1, nmocap=1)
        recorder.mujoco = SimpleNamespace(mj_forward=Mock())
        replay = SimpleNamespace(
            time=0.0,
            qpos=np.zeros(2),
            qvel=np.zeros(2),
            ctrl=np.zeros(1),
            act=np.zeros(1),
            mocap_pos=np.zeros((1, 3)),
            mocap_quat=np.zeros((1, 4)),
        )
        snapshot = eval_shapes.RecordedFrameSnapshot(
            time=2.5,
            qpos=np.array([1.0, 2.0]),
            qvel=np.array([3.0, 4.0]),
            ctrl=np.array([5.0]),
            act=np.array([6.0]),
            mocap_pos=np.array([[7.0, 8.0, 9.0]]),
            mocap_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
            overlay={},
            point_cloud_panel=None,
        )

        recorder._restore_snapshot(replay, snapshot)

        self.assertEqual(replay.time, 2.5)
        np.testing.assert_array_equal(replay.qpos, snapshot.qpos)
        np.testing.assert_array_equal(replay.qvel, snapshot.qvel)
        np.testing.assert_array_equal(replay.ctrl, snapshot.ctrl)
        np.testing.assert_array_equal(replay.act, snapshot.act)
        recorder.mujoco.mj_forward.assert_called_once_with(recorder.model, replay)

    def test_long_deferred_replay_renews_renderer_at_bounded_interval(self):
        """Long videos must not keep one native EGL renderer for all frames.

        长视频必须按有界批次重建 EGL 渲染器，避免原生资源累积。
        """

        import offscreen_recorder

        recorder = object.__new__(eval_shapes.OffscreenRecorder)
        batch = offscreen_recorder.RENDERER_BATCH_FRAMES
        recorder.snapshots = [object()] * (batch + 1)
        recorder._reset_renderer = Mock()
        recorder._render_snapshot = Mock(return_value=np.zeros((1, 1, 3), dtype=np.uint8))

        frames = list(recorder._render_frames(object()))

        self.assertEqual(len(frames), batch + 1)
        self.assertEqual(recorder._reset_renderer.call_count, 2)
        self.assertEqual(recorder._render_snapshot.call_count, batch + 1)

    def test_empty_snapshot_overlay_keeps_real_workflow_stage(self):
        recorder = object.__new__(eval_shapes.OffscreenRecorder)
        recorder.model = object()
        recorder.robot_body_ids = set()
        recorder.started_at = 0.0
        recorder.frames = []
        recorder.latest_stage = "target exposure audit"
        recorder.latest_stage_fields = {"exposed": True}
        recorder.sticky_fields = {"case": "dual_full_occlusion"}
        data = SimpleNamespace(time=2.0)

        with patch.object(
            eval_shapes,
            "video_collision_status_lines",
            return_value=["SIM COLLISION: NONE"],
        ), patch.object(eval_shapes.time, "perf_counter", return_value=3.0):
            overlay = recorder._status_overlay(data, None)

        self.assertEqual(overlay["stage"], "target exposure audit")
        self.assertEqual(overlay["status_lines"][0], "STAGE | TARGET EXPOSURE AUDIT")

    def test_observed_cloud_panel_separates_target_blocker_and_platform(self):
        target_points = box_points([0.24, 0.02, 0.075], [0.01, 0.01, 0.02], count=80)
        blocker_points = box_points([0.27, -0.06, 0.10], [0.02, 0.03, 0.05], count=90)
        platform_points = box_points([0.23, 0.0, cfg.PLAT_TOP], [0.08, 0.20, 0.0], count=120)
        scan = {
            "workplane_points": platform_points,
            "object_clouds": [
                SimpleNamespace(
                    name="target_body",
                    geom_id=None,
                    points=target_points,
                    is_target=True,
                ),
                SimpleNamespace(
                    name="clutter_00",
                    geom_id=17,
                    points=blocker_points,
                    is_target=False,
                ),
            ],
        }

        panel = point_cloud_overlay.build_observed_cloud_panel(
            scan,
            width=270,
            height=200,
            view_name="active_01",
            view_count=2,
        )

        self.assertEqual(panel.shape, (200, 270, 3))
        colors = {tuple(pixel) for pixel in panel.reshape(-1, 3)}
        self.assertIn((255, 70, 184), colors)
        self.assertIn((116, 132, 146), colors)
        self.assertIn(point_cloud_overlay._geom_color(17), colors)

    def test_point_cloud_compositor_owns_output_and_preserves_inputs(self):
        frame = np.full((180, 260, 3), 220, dtype=np.uint8)
        panel = np.full((80, 100, 3), 35, dtype=np.uint8)
        original_frame = frame.copy()
        original_panel = panel.copy()

        rendered = point_cloud_overlay.composite_observed_cloud_panel(
            frame,
            panel,
            margin=5,
        )

        np.testing.assert_array_equal(frame, original_frame)
        np.testing.assert_array_equal(panel, original_panel)
        self.assertFalse(np.array_equal(rendered, frame))
        np.testing.assert_array_equal(rendered[-85:-5, -105:-5], panel)

    def test_recorder_point_cloud_update_respects_feature_switch(self):
        recorder = object.__new__(eval_shapes.OffscreenRecorder)
        recorder.show_point_cloud = False
        recorder.point_cloud_panel = None
        recorder.point_cloud_panel_width = 220
        recorder.point_cloud_panel_height = 160
        recorder.last_data = None
        recorder.stage_snapshot_repeats = 4
        with patch.object(
            point_cloud_overlay,
            "build_observed_cloud_panel",
        ) as build_panel:
            recorder.update_point_cloud({}, view_name="home", view_count=1)
        build_panel.assert_not_called()

    def test_effort_observer_detects_loading_then_sliding(self):
        observer = push_clearance.EffortMotionObserver(contact_projection=0.0)
        for projection in np.linspace(-0.04, -0.016, 20):
            self.assertEqual(observer.update(float(projection), 5.0), "free")
        self.assertEqual(observer.update(-0.010, 8.0), "loading")
        self.assertEqual(observer.update(-0.006, 6.0), "loading")
        self.assertEqual(observer.update(-0.005, 6.0), "loading")
        self.assertEqual(observer.update(-0.004, 6.0), "sliding")
        self.assertAlmostEqual(observer.baseline, 5.0)
        self.assertAlmostEqual(observer.effort_peak, 8.0)

    def test_contact_start_advance_cap_ramps_without_a_step_change(self):
        """接触后指令超前必须从最低值平滑爬升。"""

        cap_start = push_clearance.contact_start_advance_cap(0.0, 0.012, 0.015, 0.025)
        cap_middle = push_clearance.contact_start_advance_cap(0.006, 0.012, 0.015, 0.025)
        cap_end = push_clearance.contact_start_advance_cap(0.012, 0.012, 0.015, 0.025)
        self.assertAlmostEqual(cap_start, 0.015)
        self.assertAlmostEqual(cap_middle, 0.020)
        self.assertAlmostEqual(cap_end, 0.025)

    def test_high_leverage_push_uses_cautious_motion_profile(self):
        """高位窄支撑推动必须自动降低启动和持续推进速度。"""

        plan = SimpleNamespace(
            height=cfg.PLAT_TOP + 0.039,
            support_half_width=0.0275,
        )
        profile = push_clearance.push_motion_profile(plan)
        self.assertGreater(profile.leverage_ratio, 1.40)
        self.assertAlmostEqual(profile.risk, 1.0)
        self.assertAlmostEqual(profile.start_advance, 0.020)
        self.assertAlmostEqual(profile.minimum_advance, 0.005)
        self.assertAlmostEqual(profile.contact_advance, 0.010)
        self.assertAlmostEqual(profile.contact_ramp_distance, 0.040)
        self.assertEqual(cfg.ARM_PATH_TRACKING_MAX, 0.001)
        self.assertEqual(cfg.CLUTTER_PUSH_STARTUP_FORCE_LIMIT, 30.0)
        self.assertGreater(
            profile.terminal_taper_distance,
            cfg.CLUTTER_PUSH_TERMINAL_TAPER_DISTANCE,
        )
        self.assertLess(
            profile.loading_delta,
            cfg.CLUTTER_PUSH_EFFORT_LOADING_DELTA,
        )
        self.assertGreater(
            profile.release_ratio,
            cfg.CLUTTER_PUSH_EFFORT_RELEASE_RATIO,
        )
        self.assertLess(profile.loading_relax_blend, 1.0)

    def test_leverage_profile_switch_restores_legacy_executor(self):
        """关闭杠杆包络时必须精确恢复旧执行参数。"""

        plan = SimpleNamespace(
            height=cfg.PLAT_TOP + 0.039,
            support_half_width=0.0275,
        )
        with patch.object(cfg, "CLUTTER_PUSH_LEVERAGE_PROFILE_ENABLED", False):
            profile = push_clearance.push_motion_profile(plan)
        self.assertEqual(profile.start_advance, cfg.CLUTTER_PUSH_START_ADVANCE)
        self.assertEqual(profile.minimum_advance, cfg.CLUTTER_MIN_ADVANCE)
        self.assertEqual(profile.contact_advance, cfg.CLUTTER_PUSH_CONTACT_ADVANCE)
        self.assertEqual(profile.contact_ramp_distance, 0.0)
        self.assertEqual(
            profile.loading_ratio,
            cfg.CLUTTER_PUSH_EFFORT_LOADING_RATIO,
        )
        self.assertEqual(profile.loading_delta, cfg.CLUTTER_PUSH_EFFORT_LOADING_DELTA)
        self.assertEqual(profile.loading_relax_blend, 1.0)

    def test_effort_observer_marks_low_resistance_progress(self):
        observer = push_clearance.EffortMotionObserver(contact_projection=0.0)
        for projection in np.linspace(-0.04, -0.016, 20):
            observer.update(float(projection), 1.0)
        self.assertEqual(observer.update(0.010, 1.05), "free")
        self.assertEqual(observer.update(0.016, 1.05), "low_resistance_progress")
        self.assertAlmostEqual(observer.sliding_effort_estimate(), 1.05)
        self.assertFalse(cfg.CLUTTER_PUSH_STOP_ON_MOTION_INFERENCE)

    def test_low_resistance_slide_may_exceed_old_no_load_ceiling(self):
        """未触发静摩擦加载峰值的持续推进仍应被识别为滑动。"""

        observer = push_clearance.EffortMotionObserver(contact_projection=0.0)
        for projection in np.linspace(-0.04, -0.016, 20):
            observer.update(float(projection), 1.0)
        # 1.35 exceeds the old 1.20 no-load ceiling but remains below the
        # 1.40 static-loading threshold (baseline + 0.40).
        self.assertEqual(observer.update(0.016, 1.35), "low_resistance_progress")

    def test_low_resistance_state_reenters_loading_when_effort_rises(self):
        """低阻启动后遇到更高摩擦时必须重新进入顺应加载状态。"""

        observer = push_clearance.EffortMotionObserver(contact_projection=0.0)
        for projection in np.linspace(-0.04, -0.016, 20):
            observer.update(float(projection), 1.0)
        self.assertEqual(observer.update(0.016, 1.05), "low_resistance_progress")
        self.assertEqual(observer.update(0.020, 1.50), "loading")
        self.assertAlmostEqual(observer.effort_peak, 1.50)

    def test_group_low_resistance_confirmation_precedes_abort_guard(self):
        """群组低阻力确认必须能在未确认行程耗尽前发生。"""

        lag_bound = cfg.ADJACENT_GROUP_PUSH_MAX_UNCONFIRMED_TRAVEL
        progress = push_clearance.bounded_lag_low_resistance_progress(lag_bound)
        margin = (
            0.0
            if cfg.CLUTTER_PUSH_STARTUP_COUPLING_ENABLED
            else cfg.CLUTTER_PUSH_BOUNDED_LAG_CONFIRMATION_MARGIN
        )
        confirmation_projection = progress + margin
        abort_projection = lag_bound + margin
        self.assertLessEqual(progress, lag_bound)
        self.assertLessEqual(confirmation_projection, abort_projection)

        observer = push_clearance.EffortMotionObserver(
            contact_projection=0.0,
            low_resistance_progress=progress,
        )
        for projection in np.linspace(-0.04, -0.016, 20):
            observer.update(float(projection), 1.0)
        self.assertEqual(observer.update(progress, 1.05), "low_resistance_progress")

    def test_push_geometry_guard_allows_fixed_root_but_rejects_pads(self):
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        data = mujoco.MjData(model)
        data.qpos[:6] = np.asarray(eval_shapes.HOME, dtype=float)
        mujoco.mj_forward(model, data)

        def blocker_at(name, center):
            occupancy = build_occupancy(
                name,
                box_points(center, [0.001, 0.001, 0.001], count=120, seed=11),
                voxel_size=0.001,
            )
            return ClutterAABB(
                name=name,
                geom_id=0,
                points=occupancy.voxel_points,
                mins=occupancy.robust_mins,
                maxs=occupancy.robust_maxs,
                occupancy=occupancy,
            )

        root_blocker = blocker_at("root_blocker", data.geom_xpos[model.geom("fixed_root_col").id])
        root_reason = push_clearance._forbidden_push_contact_reason(
            mujoco, model, eval_shapes.HOME, root_blocker, np.zeros(2)
        )
        self.assertIsNone(root_reason)

        pad_blocker = blocker_at("pad_blocker", data.geom_xpos[model.geom("fixed_pad_col").id])
        pad_reason = push_clearance._forbidden_push_contact_reason(
            mujoco, model, eval_shapes.HOME, pad_blocker, np.zeros(2)
        )
        self.assertEqual(pad_reason, "push_geometry:fixed_pad_col")

        path_reason = push_clearance.push_geometry_path_reason(
            mujoco,
            model,
            pad_blocker,
            [np.asarray(eval_shapes.HOME)] * 4,
            np.array([0.25, 0.0]),
            np.array([0.25, 0.05]),
        )
        # The compact pad remains a calibrated planned-contact proxy, but the
        # physical finger shaft may no longer be ignored. A blocker extending
        # from the pad into that shaft must be rejected before execution.
        # 紧凑 pad 仍是标定接触点，但真实爪指中段不再是空的。
        # 障碍从爪垫延伸进爪指时，必须在执行前拒绝该路径。
        self.assertEqual(
            "push_geometry:fixed_finger_col:pad_blocker:above_to_pre",
            path_reason,
        )

    def test_fixed_root_ik_uses_five_dimensional_contact_frame(self):
        """根部直推只约束推面法向，不重新引入完整六维姿态要求。"""

        source = inspect.getsource(push_clearance.ik_push_pose)
        geometry_source = inspect.getsource(
            push_clearance.push_geometry_path_reason
        )
        planner_source = inspect.getsource(
            push_clearance.plan_local_clear_push
        )
        self.assertIn("orientation_site_id = position_site_id", source)
        self.assertIn(
            "orientation_site_id = position_site_id",
            source,
        )
        self.assertIn("signed_normal = (", source)
        self.assertIn("er = np.cross(rot[:, 0], signed_normal)", source)
        self.assertIn("controlled_dofs = 5", source)
        self.assertIn(
            "_push_position_site_name(model, selected_contact_mode)",
            geometry_source,
        )
        self.assertIn("normal_alignment = abs", geometry_source)
        self.assertNotIn("z_alignment < minimum_alignment", geometry_source)
        self.assertIn("(90,)", planner_source)

    def test_fixed_pad_ik_is_five_dimensional_and_keeps_face_normal_aligned(self):
        """夹垫推动保留 XYZ+法向，但不锁死绕推动法向的滚转。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        preferred = np.asarray(eval_shapes.HOME, dtype=float)
        direction = np.array([0.0, -1.0], dtype=float)
        target = np.array([0.263, 0.046, 0.090], dtype=float)
        seeds = push_planning.fixed_pad_roll_seed_candidates(model, preferred)
        solutions = [
            push_clearance.ik_push_pose(
                mujoco,
                model,
                target,
                direction,
                0.0,
                seed,
                iters=1000,
                contact_mode="fixed_pad",
            )
            for seed in seeds
        ]

        valid_rolls: list[float] = []
        for q, error in solutions:
            if error >= cfg.CLUTTER_PUSH_IK_MAX_ERR:
                continue
            data = mujoco.MjData(model)
            data.qpos[:6] = q
            data.ctrl[:6] = q
            mujoco.mj_forward(model, data)
            rotation = data.site_xmat[
                model.site("fixed_pad").id
            ].reshape(3, 3)
            self.assertGreater(
                abs(float(rotation[:, 0] @ np.array([0.0, -1.0, 0.0]))),
                cfg.CLUTTER_PUSH_MIN_AXIS_ALIGNMENT,
            )
            valid_rolls.append(float(q[4]))

        self.assertGreaterEqual(len(valid_rolls), 2)
        self.assertGreater(max(valid_rolls) - min(valid_rolls), 2.0)

    def test_fixed_pad_roll_search_is_deterministic_and_reversible(self):
        """夹垫自由滚转搜索应确定、受限，并可通过独立开关回退。"""

        model = SimpleNamespace(
            jnt_range=np.tile(np.array([[-1.5, 1.5]], dtype=float), (6, 1)),
        )
        preferred = np.array([0.1, -0.8, 0.6, 0.5, 0.0, -0.1], dtype=float)
        with (
            patch.object(cfg, "CLUTTER_PUSH_FIXED_PAD_ROLL_SEARCH_ENABLED", True),
            patch.object(
                cfg,
                "CLUTTER_PUSH_FIXED_PAD_ROLL_SEED_DEGREES",
                (0.0, -45.0, 45.0),
            ),
            patch.object(cfg, "CLUTTER_PUSH_FIXED_PAD_BASE_SEEDS", 1),
        ):
            first = push_planning.fixed_pad_roll_seed_candidates(model, preferred)
            second = push_planning.fixed_pad_roll_seed_candidates(model, preferred)

        self.assertEqual(len(first), 3)
        for actual, repeated in zip(first, second):
            np.testing.assert_allclose(actual, repeated)
            np.testing.assert_allclose(
                actual[[0, 1, 2, 3, 5]],
                preferred[[0, 1, 2, 3, 5]],
            )

        with patch.object(
            cfg,
            "CLUTTER_PUSH_FIXED_PAD_ROLL_SEARCH_ENABLED",
            False,
        ):
            disabled = push_planning.fixed_pad_roll_seed_candidates(
                model,
                preferred,
            )
        self.assertEqual(len(disabled), 1)
        np.testing.assert_allclose(disabled[0], preferred)

    def test_fixed_root_tcp_reaches_y_push_with_its_own_face_normal(self):
        """根部 TCP 的真实宽面法向必须能生成场景所需的 Y 向直推。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        direction = np.array([0.0, -1.0], dtype=float)
        q, error = push_clearance.ik_push_pose(
            mujoco,
            model,
            np.array([0.263, 0.046, 0.090], dtype=float),
            direction,
            np.pi / 2.0,
            np.asarray(eval_shapes.HOME, dtype=float),
            iters=1000,
        )
        data = mujoco.MjData(model)
        data.qpos[:6] = q
        data.ctrl[:6] = q
        mujoco.mj_forward(model, data)
        root_rotation = data.site_xmat[
            model.site("fixed_root_push").id
        ].reshape(3, 3)

        self.assertLess(error, cfg.CLUTTER_PUSH_IK_MAX_ERR)
        self.assertGreater(
            abs(float(root_rotation[:, 0] @ np.array([0.0, -1.0, 0.0]))),
            cfg.CLUTTER_PUSH_MIN_AXIS_ALIGNMENT,
        )

    def test_push_platform_guard_rejects_low_hanging_fingertip(self):
        """根部 TCP 可达也不能让下垂爪尖穿入工作平台。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        low_root_pose = np.array(
            [-0.31798, 0.20570, -0.05427, 1.23318, 1.31692, 0.28],
            dtype=float,
        )
        reason = push_clearance._robot_platform_contact_reason(
            mujoco,
            model,
            low_root_pose,
        )

        self.assertEqual(reason, "platform_geometry:fixed_pad_col")
        self.assertGreaterEqual(
            cfg.CLUTTER_PUSH_ROOT_MIN_HEIGHT_ABOVE_SUPPORT,
            0.068,
        )

    def test_push_platform_guard_applies_planning_clearance_margin(self):
        """规划净空必须比运行时零接触门限更早拒绝贴台候选。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        q = np.asarray(eval_shapes.HOME, dtype=np.float64)
        self.assertIsNone(
            push_clearance._robot_platform_contact_reason(mujoco, model, q)
        )
        reason = push_clearance._robot_platform_contact_reason(
            mujoco,
            model,
            q,
            clearance_margin=1.0,
        )

        self.assertIsNotNone(reason)
        self.assertTrue(reason.startswith("platform_geometry:"))
        self.assertAlmostEqual(
            cfg.CLUTTER_PUSH_PLATFORM_PLANNING_CLEARANCE,
            0.0005,
        )

    def test_push_platform_guard_allows_only_bounded_pad_graze(self):
        """夹垫可浅擦平台，但更深穿入仍必须拒绝。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        clear_q = np.asarray(eval_shapes.HOME, dtype=np.float64)
        low_q = np.array(
            [-0.31798, 0.20570, -0.05427, 1.23318, 1.31692, 0.28],
            dtype=float,
        )
        shallow_q = None
        for fraction in np.linspace(0.0, 1.0, 401):
            q = clear_q + (low_q - clear_q) * float(fraction)
            strict_reason = push_clearance._robot_platform_contact_reason(
                mujoco,
                model,
                q,
                clearance_margin=cfg.CLUTTER_PUSH_PLATFORM_PLANNING_CLEARANCE,
            )
            tolerant_reason = push_clearance._robot_platform_contact_reason(
                mujoco,
                model,
                q,
                clearance_margin=cfg.CLUTTER_PUSH_PLATFORM_PLANNING_CLEARANCE,
                pad_graze_tolerance=cfg.CLUTTER_PUSH_PAD_PLATFORM_GRAZE_TOLERANCE,
            )
            if strict_reason is not None and tolerant_reason is None:
                shallow_q = q
                break

        self.assertIsNotNone(shallow_q)
        self.assertEqual(
            push_clearance._robot_platform_contact_reason(
                mujoco,
                model,
                low_q,
                pad_graze_tolerance=cfg.CLUTTER_PUSH_PAD_PLATFORM_GRAZE_TOLERANCE,
            ),
            "platform_geometry:fixed_pad_col",
        )

        diagnostics = {}
        push_clearance._robot_platform_contact_reason(
            mujoco,
            model,
            low_q,
            pad_graze_tolerance=cfg.CLUTTER_PUSH_PAD_PLATFORM_GRAZE_TOLERANCE,
            diagnostics=diagnostics,
        )
        audit = diagnostics["platform_clearance"]
        self.assertEqual(audit["robot_geom"], "fixed_pad_col")
        self.assertEqual(
            audit["measurement_source"],
            "calibrated_fingertip_envelope",
        )
        self.assertGreater(
            audit["estimated_penetration"],
            cfg.CLUTTER_PUSH_PAD_PLATFORM_GRAZE_TOLERANCE,
        )
        self.assertGreater(audit["tolerance_excess"], 0.0)

    def test_push_platform_guard_reports_root_graze_threshold_depth(self):
        """爪根 1 mm 内放行，超限时记录实际深度和超限量。"""

        class FakeModel:
            def geom(self, key):
                names = {0: "platform", 1: "fixed_root_col"}
                if isinstance(key, str):
                    if key == "platform":
                        return SimpleNamespace(id=0, name=key)
                    raise KeyError(key)
                return SimpleNamespace(id=int(key), name=names[int(key)])

        class FakeProbe:
            def __init__(self, penetration):
                self.qpos = np.zeros(6, dtype=float)
                self.qvel = np.zeros(6, dtype=float)
                self.geom_xmat = np.tile(
                    np.eye(3, dtype=float).reshape(1, 9),
                    (2, 1),
                )
                self.geom_xpos = np.zeros((2, 3), dtype=float)
                self.contact = [
                    SimpleNamespace(geom1=0, geom2=1, dist=-penetration)
                ]
                self.ncon = 1

        class FakeMujoco:
            @staticmethod
            def mj_forward(model, data):
                del model, data

        with patch.object(
            push_clearance.observed_path_safety,
            "robot_collision_geom_ids",
            return_value={1},
        ):
            for penetration in (0.0005, 0.0010):
                diagnostics = {}
                reason = push_clearance._robot_platform_contact_reason(
                    FakeMujoco,
                    FakeModel(),
                    np.zeros(6, dtype=float),
                    probe=FakeProbe(penetration),
                    robot_graze_tolerance=0.001,
                    diagnostics=diagnostics,
                )
                self.assertIsNone(reason)
                self.assertEqual(diagnostics, {})

            diagnostics = {}
            reason = push_clearance._robot_platform_contact_reason(
                FakeMujoco,
                FakeModel(),
                np.zeros(6, dtype=float),
                probe=FakeProbe(0.0011),
                robot_graze_tolerance=0.001,
                diagnostics=diagnostics,
            )

        self.assertEqual(reason, "platform_geometry:fixed_root_col")
        audit = diagnostics["platform_clearance"]
        self.assertAlmostEqual(audit["minimum_signed_clearance"], -0.0011)
        self.assertAlmostEqual(audit["estimated_penetration"], 0.0011)
        self.assertAlmostEqual(audit["graze_tolerance"], 0.001)
        self.assertAlmostEqual(audit["tolerance_excess"], 0.0001)
        self.assertAlmostEqual(audit["threshold_shortfall"], 0.0001)

    def test_runtime_platform_graze_tolerance_is_pair_specific(self):
        """平台容差只能放行指定 pad，不能形成对象/机器人交叉白名单。"""

        class FakeModel:
            ngeom = 3
            geom_bodyid = np.array([0, 1, 2], dtype=int)

            def geom(self, geom_id):
                names = {0: "unused", 1: "platform", 2: "fixed_pad_col"}
                return SimpleNamespace(name=names[int(geom_id)])

            def body(self, body_id):
                names = {0: "world", 1: "platform", 2: "gripper"}
                return SimpleNamespace(name=names[int(body_id)])

        data = SimpleNamespace(
            ncon=1,
            contact=[SimpleNamespace(geom1=1, geom2=2, dist=-0.0005)],
        )
        with patch.object(push_execution, "_robot_geom_ids", return_value={2}):
            allowed = push_execution.guarded_robot_contacts(
                FakeModel(),
                data,
                {1},
                tolerated_pair_penetrations={(1, 2): 0.001},
            )
            rejected = push_execution.guarded_robot_contacts(
                FakeModel(),
                data,
                {1},
                tolerated_pair_penetrations={(1, 0): 0.001},
            )

        self.assertEqual(allowed, [])
        self.assertEqual(
            rejected,
            ["platform:platform<->gripper:fixed_pad_col dist=-0.000500"],
        )

    def test_confident_blocker_uses_startup_then_coupled_motion(self):
        """高置信障碍只在启动窗口内允许未确认移动。"""

        occupancy = build_occupancy(
            "clutter_00",
            box_points([0.25, 0.0, 0.085], [0.032, 0.030, 0.035], count=900, seed=71),
            source_views=("left", "right", "high"),
        )
        blocker = ClutterAABB(
            name=occupancy.name,
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        lag, mode = push_clearance.bounded_push_lag_limit(blocker, 0.060)
        self.assertEqual(mode, "startup_then_coupled")
        self.assertAlmostEqual(lag, cfg.CLUTTER_PUSH_MAX_UNCONFIRMED_TRAVEL)

    def test_uncertain_blocker_keeps_stationary_worst_case_lag(self):
        """不确定占用继续保留静止障碍最坏情况守卫。"""

        occupancy = build_occupancy(
            "clutter_00",
            box_points([0.25, 0.0, 0.085], [0.032, 0.030, 0.035], count=900, seed=72),
        )
        occupancy = dataclasses.replace(occupancy, uncertain=True)
        blocker = ClutterAABB(
            name=occupancy.name,
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )
        lag, mode = push_clearance.bounded_push_lag_limit(blocker, 0.060)
        self.assertIsNone(lag)
        self.assertEqual(mode, "occupancy_uncertain")
        translations = push_clearance.shove_lag_translations(
            np.array([0.0, 0.060]), 0.5, lag
        )
        np.testing.assert_allclose(translations[0], np.zeros(2))
        np.testing.assert_allclose(translations[-1], np.array([0.0, 0.030]))

    def test_low_support_blocker_keeps_risk_but_uses_startup_coupling(self):
        """低支撑比保留侧翻标记，但不累积持续滞后。"""

        occupancy = build_occupancy(
            "clutter_tall",
            box_points([0.25, 0.0, 0.110], [0.014, 0.014, 0.060], count=900, seed=73),
            source_views=("left", "right", "high"),
            support_plane_z=cfg.PLAT_TOP,
        )
        assessment = blocker_action_policy.assess_blocker_action(occupancy)
        self.assertFalse(assessment.push_stable)
        blocker = ClutterAABB(
            name=occupancy.name,
            geom_id=0,
            points=occupancy.voxel_points,
            mins=occupancy.robust_mins,
            maxs=occupancy.robust_maxs,
            occupancy=occupancy,
        )

        lag, mode = push_clearance.bounded_push_lag_limit(blocker, 0.060)

        self.assertEqual(mode, "startup_then_coupled")
        self.assertAlmostEqual(lag, cfg.CLUTTER_PUSH_MAX_UNCONFIRMED_TRAVEL)

    def test_startup_window_checks_stationary_to_following_positions(self):
        """启动窗口内覆盖障碍仍静止到已开始跟随的可能位置。"""

        translations = push_clearance.shove_lag_translations(
            np.array([0.0, 0.060]), 0.025, cfg.CLUTTER_PUSH_MAX_UNCONFIRMED_TRAVEL
        )
        self.assertGreaterEqual(len(translations), 2)
        np.testing.assert_allclose(translations[0], np.zeros(2), atol=1e-9)
        np.testing.assert_allclose(translations[-1], np.array([0.0, 0.0015]), atol=1e-9)

    def test_after_startup_window_only_coupled_position_is_valid(self):
        """越过启动上限后，规划只检查障碍与推动器同步的位置。"""

        translations = push_clearance.shove_lag_translations(
            np.array([0.0, 0.060]), 0.5, cfg.CLUTTER_PUSH_MAX_UNCONFIRMED_TRAVEL
        )

        self.assertEqual(len(translations), 1)
        np.testing.assert_allclose(translations[0], np.array([0.0, 0.030]), atol=1e-9)

    def test_blocker_motion_switch_is_sticky(self):
        """障碍一旦开始移动，后续加载不得把状态退回启动阶段。"""

        started = push_clearance.update_blocker_started_moving(
            False, "sliding_truth", actual_motion=0.0012
        )
        self.assertTrue(started)
        self.assertTrue(
            push_clearance.update_blocker_started_moving(
                started, "contact_truth", actual_motion=0.0002
            )
        )

    def test_bounded_lag_requires_effort_motion_confirmation(self):
        """执行器越过滞后界限前必须由电机努力量确认物体已滑动。"""

        source = inspect.getsource(push_clearance.run_joint_path)
        self.assertIn("motion_confirmation_distance", source)
        self.assertIn("push_motion_unconfirmed", source)
        self.assertIn("blocker_started_moving", source)


class GraspCenteringTests(unittest.TestCase):
    def test_only_pointnet_cpu_backend_error_enables_geometric_fallback(self):
        self.assertTrue(
            easy_runner.recoverable_graspnet_runtime_error(
                RuntimeError('false INTERNAL ASSERT FAILED at "_ops/src/sampling.cpp":83; CPU not supported')
            )
        )
        self.assertFalse(
            easy_runner.recoverable_graspnet_runtime_error(RuntimeError("checkpoint shape mismatch"))
        )

    def test_empty_graspnet_candidates_use_axis_fallback_without_regular_ranker(self):
        """空模型输出应直接进入观测点云主轴候选，不调用常规排序器。"""

        args = SimpleNamespace(
            selection_mode="geometric",
            geometric_axis_fallback=True,
            failed_candidate_signatures=[],
            blocker_axis_hard_threshold=0.92,
            max_geometric_pre_err=0.018,
            max_geometric_grasp_err=0.014,
            blocker_axis_weight=0.0,
        )
        fallback_choice = SimpleNamespace(
            feasible=True,
            score=0.0,
            index=0,
            pose=np.eye(4),
            jaw=0.04,
            pre_err=0.0,
            grasp_err=0.0,
            preclose_path_safe=True,
            closure_feasible=True,
            pad_proxy_contacts_fixed=1,
            pad_proxy_contacts_moving=1,
            side_center_offset_norm=0.0,
            center_distance=0.0,
        )
        target_points = np.array(
            [[0.30, -0.01, 0.05], [0.30, 0.01, 0.05], [0.30, 0.0, 0.075]],
            dtype=float,
        )
        with (
            patch.object(
                easy_runner.shape_runner,
                "candidate_choices",
                side_effect=AssertionError("regular ranker must be skipped for empty poses"),
            ),
            patch.object(
                easy_runner,
                "geometric_axis_fallback_choices",
                return_value=[fallback_choice],
            ),
            patch.object(easy_runner, "choice_clutter_conflict", return_value=(False, None)),
            patch.object(easy_runner, "blocker_axis_penalty", return_value=(0.0, None)),
            patch.object(easy_runner.shape_runner, "print_stage"),
        ):
            selected = easy_runner.select_candidate_with_easy_constraints(
                Mock(),
                Mock(),
                Mock(),
                [],
                target_points,
                {"clutter": []},
                args,
            )
        self.assertIs(selected, fallback_choice)
        diagnostics = args.grasp_candidate_diagnostics_history[-1]
        self.assertEqual(diagnostics["generated_graspnet_candidates"], 0)
        self.assertEqual(diagnostics["evaluated_graspnet_candidates"], 0)
        self.assertEqual(diagnostics["geometric_fallback_candidates"], 1)
        self.assertEqual(diagnostics["ranked_candidates"], 1)
        self.assertEqual(diagnostics["safe_candidates"], 1)
        self.assertEqual(diagnostics["selected_candidate"], 0)
        self.assertEqual(
            diagnostics["by_source"]["graspnet"]["safe_candidates"],
            1,
        )

    def test_candidate_rejection_histogram_records_route_failure(self):
        """JSON 诊断应区分路线失败及其阻挡几何。"""

        args = SimpleNamespace(
            selection_mode="geometric",
            geometric_axis_fallback=True,
            failed_candidate_signatures=[],
            blocker_axis_hard_threshold=0.92,
            max_geometric_pre_err=0.018,
            max_geometric_grasp_err=0.014,
            blocker_axis_weight=0.0,
        )
        blocked_choice = SimpleNamespace(
            source="geometric_axis_fallback",
            feasible=False,
            score=0.0,
            index=4,
            pose=np.eye(4),
            jaw=np.array([1.0, 0.0, 0.0]),
            pre_err=0.001,
            grasp_err=0.001,
            preclose_path_safe=False,
            preclose_blocking_geom="fixed_root_col",
            preclose_blocking_obstacle="target_cloud",
            preclose_blocking_segment="descend",
            preclose_route_mode="unavailable",
            closure_feasible=True,
            pad_proxy_contacts_fixed=1,
            pad_proxy_contacts_moving=1,
            side_center_offset_norm=0.0,
            center_distance=0.0,
            closure_width_error=0.0,
            predicted_target_shift=0.0,
        )
        with (
            patch.object(
                easy_runner,
                "geometric_axis_fallback_choices",
                return_value=[blocked_choice],
            ),
            patch.object(easy_runner, "choice_clutter_conflict", return_value=(False, None)),
            patch.object(easy_runner, "blocker_axis_penalty", return_value=(0.0, None)),
            patch.object(easy_runner.shape_runner, "print_stage"),
        ):
            selected = easy_runner.select_candidate_with_easy_constraints(
                Mock(),
                Mock(),
                Mock(),
                [],
                np.zeros((3, 3)),
                {"clutter": []},
                args,
            )

        self.assertIsNone(selected)
        diagnostics = args.grasp_candidate_diagnostics_history[-1]
        self.assertEqual(
            diagnostics["rejection_counts"],
            {"target_cloud_in_preclose_path": 1},
        )
        self.assertEqual(diagnostics["blocking_geom_counts"], {"fixed_root_col": 1})
        self.assertEqual(diagnostics["blocking_segment_counts"], {"descend": 1})
        self.assertEqual(diagnostics["route_mode_counts"], {"unavailable": 1})
        fallback = diagnostics["by_source"]["geometric_axis_fallback"]
        self.assertEqual(
            fallback["rejection_counts"],
            {"target_cloud_in_preclose_path": 1},
        )
        self.assertEqual(fallback["blocking_segment_counts"], {"descend": 1})

    def test_axis_alignment_warning_does_not_override_safe_geometry(self):
        """高轴向风险只排序和告警，不得单独否决安全候选。"""

        args = SimpleNamespace(
            selection_mode="geometric",
            geometric_axis_fallback=True,
            failed_candidate_signatures=[],
            blocker_axis_hard_threshold=0.92,
            max_geometric_pre_err=0.018,
            max_geometric_grasp_err=0.014,
            blocker_axis_weight=0.1,
        )
        choice = SimpleNamespace(
            source="geometric_axis_fallback",
            feasible=True,
            score=0.0,
            index=-1,
            pose=np.eye(4),
            jaw=np.array([1.0, 0.0, 0.0]),
            pre_err=0.001,
            grasp_err=0.001,
            preclose_path_safe=True,
            preclose_route_mode="direct",
            closure_feasible=True,
            pad_proxy_contacts_fixed=1,
            pad_proxy_contacts_moving=1,
            side_center_offset_norm=0.0,
            center_distance=0.0,
        )
        with (
            patch.object(easy_runner, "geometric_axis_fallback_choices", return_value=[choice]),
            patch.object(easy_runner, "choice_clutter_conflict", return_value=(False, None)),
            patch.object(
                easy_runner,
                "blocker_axis_penalty",
                return_value=(0.99, "clutter_00"),
            ),
            patch.object(easy_runner.shape_runner, "print_stage"),
        ):
            selected = easy_runner.select_candidate_with_easy_constraints(
                Mock(), Mock(), Mock(), [], np.zeros((3, 3)), {"clutter": []}, args
            )

        self.assertIs(selected, choice)
        diagnostics = args.grasp_candidate_diagnostics_history[-1]
        self.assertEqual(diagnostics["axis_hard_warning_candidates"], 1)
        self.assertEqual(diagnostics["safe_candidates"], 1)

    def test_closure_conflict_remains_a_hard_rejection(self):
        """真实闭合通道冲突在去除轴向硬门后仍必须拒绝。"""

        args = SimpleNamespace(
            selection_mode="geometric",
            geometric_axis_fallback=True,
            failed_candidate_signatures=[],
            blocker_axis_hard_threshold=0.92,
            max_geometric_pre_err=0.018,
            max_geometric_grasp_err=0.014,
            blocker_axis_weight=0.1,
        )
        choice = SimpleNamespace(
            source="geometric_axis_fallback",
            feasible=True,
            score=0.0,
            index=-1,
            pose=np.eye(4),
            jaw=np.array([1.0, 0.0, 0.0]),
            pre_err=0.001,
            grasp_err=0.001,
            preclose_path_safe=True,
            preclose_route_mode="direct",
            closure_feasible=True,
            pad_proxy_contacts_fixed=1,
            pad_proxy_contacts_moving=1,
            side_center_offset_norm=0.0,
            center_distance=0.0,
        )
        with (
            patch.object(easy_runner, "geometric_axis_fallback_choices", return_value=[choice]),
            patch.object(
                easy_runner,
                "choice_clutter_conflict",
                return_value=(True, "clutter_00"),
            ),
            patch.object(
                easy_runner,
                "blocker_axis_penalty",
                return_value=(0.99, "clutter_00"),
            ),
            patch.object(easy_runner.shape_runner, "print_stage"),
        ):
            selected = easy_runner.select_candidate_with_easy_constraints(
                Mock(), Mock(), Mock(), [], np.zeros((3, 3)), {"clutter": []}, args
            )

        self.assertIsNone(selected)
        diagnostics = args.grasp_candidate_diagnostics_history[-1]
        self.assertEqual(
            diagnostics["rejection_counts"],
            {"clutter_in_gripper_closure": 1},
        )
        self.assertEqual(diagnostics["axis_hard_warning_candidates"], 1)

    @staticmethod
    def _closure_fixture():
        """Build an observed surface cloud that fits between both SO-101 pads.

        中文：构造一个能被 SO-101 双侧夹垫夹持的观测表面点云。
        """

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(ROOT_07 / "scenes/model/partial_occlusion.xml"))
        data = mujoco.MjData(model)
        q_grasp = np.asarray(cfg.HOME, dtype=np.float64).copy()
        q_grasp[5] = cfg.GRIP_OPEN
        data.qpos[:6] = q_grasp
        mujoco.mj_forward(model, data)
        jaw = data.xmat[model.body("gripper").id].reshape(3, 3)[:, 0].copy()
        jaw /= np.linalg.norm(jaw)

        contact_data = mujoco.MjData(model)
        q_contact = q_grasp.copy()
        q_contact[5] = 0.20
        contact_data.qpos[:6] = q_contact
        mujoco.mj_forward(model, contact_data)
        fixed_id = model.geom("fixed_pad_col").id
        moving_id = model.geom("moving_pad_col").id
        fixed_inner = (
            float(contact_data.geom_xpos[fixed_id] @ jaw)
            + eval_shapes._geom_support_on_axis(model, contact_data, fixed_id, jaw)
        )
        moving_inner = (
            float(contact_data.geom_xpos[moving_id] @ jaw)
            - eval_shapes._geom_support_on_axis(model, contact_data, moving_id, jaw)
        )
        midpoint = (contact_data.geom_xpos[fixed_id] + contact_data.geom_xpos[moving_id]) * 0.5
        center = midpoint + jaw * (
            0.5 * (fixed_inner + moving_inner) - float(midpoint @ jaw)
        )
        tangent = np.cross(np.array([0.0, 0.0, 1.0]), jaw)
        tangent /= np.linalg.norm(tangent)
        points = []
        for face in (fixed_inner, moving_inner):
            for tangent_offset in np.linspace(-0.005, 0.005, 11):
                for z_offset in np.linspace(-0.005, 0.005, 11):
                    point = center + tangent * tangent_offset + np.array([0.0, 0.0, z_offset])
                    point += jaw * (face - float(point @ jaw))
                    points.append(point)
        return mujoco, model, data, q_grasp, jaw, np.asarray(points)

    def test_side_face_center_has_lower_penalty_than_edge(self):
        points = box_points([0.25, 0.0, 0.075], [0.02, 0.02, 0.025])
        jaw = np.array([1.0, 0.0, 0.0])
        centered = eval_shapes.side_center_contact_metrics(
            points, np.array([0.23, 0.0, 0.075]), np.array([0.27, 0.0, 0.075]), jaw
        )
        edge = eval_shapes.side_center_contact_metrics(
            points, np.array([0.23, 0.018, 0.095]), np.array([0.27, 0.018, 0.095]), jaw
        )
        self.assertLess(centered["penalty"], edge["penalty"])
        self.assertLess(centered["offset_norm"], edge["offset_norm"])

    def test_candidate_center_is_preserved_on_target_side_plane(self):
        points = box_points([0.25, 0.0, 0.075], [0.02, 0.02, 0.025])
        jaw = np.array([1.0, 0.0, 0.0])
        candidate = np.array([0.26, 0.014, 0.088])
        projected = eval_shapes.candidate_grasp_center_from_cloud(points, candidate, jaw)
        self.assertAlmostEqual(projected[0], 0.25, delta=0.004)
        self.assertAlmostEqual(projected[1], candidate[1], delta=0.004)
        self.assertAlmostEqual(projected[2], candidate[2], delta=0.004)

    def test_candidate_center_outside_cloud_is_clamped(self):
        points = box_points([0.25, 0.0, 0.075], [0.02, 0.02, 0.025])
        projected = eval_shapes.candidate_grasp_center_from_cloud(
            points,
            np.array([0.25, 0.20, 0.20]),
            np.array([1.0, 0.0, 0.0]),
        )
        self.assertLess(projected[1], 0.025)
        self.assertLess(projected[2], 0.105)

    def test_engage_point_retains_candidate_side_and_height(self):
        points = box_points([0.25, 0.0, 0.075], [0.02, 0.02, 0.025])
        candidate = np.array([0.25, 0.013, 0.087])
        engage = eval_shapes.candidate_engage_point_from_cloud(
            points, candidate, np.array([1.0, 0.0, 0.0]), 0.02
        )
        self.assertAlmostEqual(engage[1], candidate[1], delta=0.004)
        self.assertAlmostEqual(engage[2], candidate[2] + eval_shapes.GRASP_Z_BIAS, delta=0.004)

    def test_bilateral_support_precedes_lower_score_unilateral_grasp(self):
        bilateral = SimpleNamespace(
            pad_proxy_contacts_fixed=4,
            pad_proxy_contacts_moving=4,
            side_center_offset_norm=0.7,
            center_distance=0.02,
            pre_err=0.010,
            grasp_err=0.010,
        )
        unilateral = SimpleNamespace(
            pad_proxy_contacts_fixed=8,
            pad_proxy_contacts_moving=0,
            side_center_offset_norm=0.0,
            center_distance=0.0,
            pre_err=0.001,
            grasp_err=0.001,
        )
        self.assertLess(
            easy_runner.grasp_stability_rank_key(bilateral, 0.2, 0.2),
            easy_runner.grasp_stability_rank_key(unilateral, 0.0, 0.01),
        )

    def test_closure_preflight_accepts_bilateral_observed_support(self):
        mujoco, model, data, q_grasp, jaw, points = self._closure_fixture()
        metrics = eval_shapes.grasp_closure_preflight_metrics(
            mujoco, model, data, q_grasp, points, jaw
        )
        self.assertTrue(metrics["closure_feasible"])
        self.assertEqual(metrics["closure_reason"], "bilateral_support")
        self.assertGreater(metrics["fixed_contacts"], 0)
        self.assertGreater(metrics["moving_contacts"], 0)
        self.assertLess(metrics["closure_width_error"], cfg.GRASP_PREFLIGHT_WIDTH_TOLERANCE)

    def test_preclose_preflight_rejects_target_inside_open_fixed_pad(self):
        mujoco, model, data, q_grasp, _jaw, _points = self._closure_fixture()
        fixed_id = model.geom("fixed_pad_col").id
        blocked_points = np.repeat(data.geom_xpos[fixed_id][None, :], 8, axis=0)
        metrics = eval_shapes.target_preclose_path_metrics(
            mujoco, model, data, q_grasp, q_grasp, q_grasp, blocked_points
        )
        self.assertFalse(metrics["safe"])
        self.assertEqual(metrics["blocking_geom"], "fixed_pad_col")
        self.assertEqual(metrics["clearance_reference"], "filtered_target_obb")

    def test_target_collision_obb_filters_sparse_outlier_and_is_cached(self):
        """A sparse depth outlier must not enlarge the pregrasp collision OBB.

        中文：孤立深度噪点不得拉大预抓取碰撞 OBB；同一点云应复用拟合结果。
        """

        clean = box_points(
            [0.25, 0.0, 0.075],
            [0.012, 0.012, 0.012],
            count=1200,
            seed=202,
        )
        noisy = np.vstack((clean, np.array([[0.45, 0.25, 0.20]])))
        eval_shapes._TARGET_COLLISION_OBB_CACHE.clear()

        first = eval_shapes._filtered_target_collision_obb(noisy)
        second = eval_shapes._filtered_target_collision_obb(noisy)

        self.assertIs(first, second)
        self.assertGreater(first.raw_maxs[0], 0.40)
        self.assertLess(first.robust_maxs[0], 0.27)
        self.assertLess(first.robust_maxs[1], 0.02)
        self.assertLess(first.obb_half_xy.max(), 0.016)


class RelocationPlanningTests(unittest.TestCase):
    def test_relocation_verification_uses_xy_and_reports_view_dependent_z(self):
        """重扫视角改变 Z 点云中心时，不得误判 XY 放置失败。"""

        metrics = easy_runner.relocation_verification_metrics(
            np.array([0.21, -0.03, 0.13]),
            np.array([0.22, -0.04, 0.067]),
        )
        self.assertAlmostEqual(metrics["placement_error"], np.sqrt(2.0) * 0.01)
        self.assertAlmostEqual(metrics["vertical_center_delta"], 0.063)

    def test_signed_jaw_directions_are_kept_for_asymmetric_gripper(self):
        """定夹垫从物体相反侧接近时可达性不同，不得去重。"""

        blocker = build_occupancy(
            "clutter_00",
            box_points([0.25, 0.0, 0.08], [0.02, 0.03, 0.03], seed=91),
        )
        jaws = blocker_relocation._jaw_candidates(blocker, None)
        self.assertGreaterEqual(len(jaws), 12)
        self.assertTrue(
            any(float(first[:2] @ second[:2]) < -0.985 for first in jaws for second in jaws)
        )

    def test_relocation_placement_center_uses_object_center_height(self):
        """放置验证中心使用物体中心高度，夹爪平移保持在 XY 平面。"""

        blocker = build_occupancy(
            "clutter_00",
            box_points([0.25, 0.0, 0.10], [0.018, 0.018, 0.05]),
        )
        target = build_occupancy(
            "target",
            box_points([0.31, 0.0, 0.065], [0.012, 0.012, 0.012]),
        )
        plan = blocker_relocation.plan_blocker_relocation(
            blocker,
            target,
            [],
            np.zeros(6),
            (cfg.PLATFORM_X_RANGE, cfg.PLATFORM_Y_RANGE),
            reachability=lambda *_args: (True, {}),
        )
        self.assertIsNotNone(plan)
        self.assertAlmostEqual(float(plan.placement_center[2]), float(blocker.center[2]))
        self.assertEqual(float(plan.translation[2]), 0.0)

    def test_plan_keeps_blocker_on_platform_and_away_from_target(self):
        target = build_occupancy("target_body", box_points([0.25, 0.0, 0.075], [0.02, 0.02, 0.025]))
        blocker = build_occupancy("clutter_00", box_points([0.25, 0.045, 0.08], [0.02, 0.02, 0.03], seed=1))
        other = build_occupancy("clutter_01", box_points([0.20, -0.08, 0.08], [0.02, 0.02, 0.03], seed=2))
        plan = blocker_relocation.plan_blocker_relocation(
            blocker,
            target,
            [other],
            np.asarray(cfg.HOME),
            (cfg.PLATFORM_X_RANGE, cfg.PLATFORM_Y_RANGE),
            reachability=lambda pickup, placement, jaw, transit: (True, {"ik_cost": 0.0}),
        )
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertTrue(
            blocker_relocation.placement_is_free(
                blocker,
                plan.placement_center[:2],
                target,
                [other],
                (cfg.PLATFORM_X_RANGE, cfg.PLATFORM_Y_RANGE),
            )
        )
        blocker_top_offset = float(blocker.raw_maxs[2] - plan.pickup_center[2])
        carried_top_at_transit = float(plan.transit_z + blocker_top_offset)
        self.assertGreaterEqual(
            carried_top_at_transit,
            float(max(target.robust_maxs[2], other.robust_maxs[2]))
            + cfg.BLOCKER_RELOCATION_TOP_CLEARANCE
            - 1e-9,
        )

    def test_no_plan_when_platform_has_no_free_placement(self):
        target = build_occupancy("target_body", box_points([0.25, 0.0, 0.075], [0.09, 0.24, 0.025]))
        blocker = build_occupancy("clutter_00", box_points([0.25, 0.0, 0.08], [0.02, 0.02, 0.03], seed=1))
        plan = blocker_relocation.plan_blocker_relocation(
            blocker,
            target,
            [],
            np.asarray(cfg.HOME),
            (cfg.PLATFORM_X_RANGE, cfg.PLATFORM_Y_RANGE),
        )
        self.assertIsNone(plan)


class BlockerActionPolicyTests(unittest.TestCase):
    def test_compact_graspable_blocker_prefers_relocation(self):
        occupancy = build_occupancy(
            "clutter_small",
            box_points([0.25, 0.0, 0.075], [0.018, 0.018, 0.020]),
        )
        assessment = blocker_action_policy.assess_blocker_action(occupancy)
        self.assertTrue(assessment.graspable)
        self.assertTrue(assessment.small)
        self.assertEqual(assessment.preferred_action, "relocate")

    def test_large_stable_blocker_prefers_push(self):
        occupancy = build_occupancy(
            "clutter_large",
            box_points([0.25, 0.0, 0.080], [0.030, 0.030, 0.030]),
        )
        assessment = blocker_action_policy.assess_blocker_action(occupancy)
        self.assertFalse(assessment.small)
        self.assertTrue(assessment.push_stable)
        self.assertEqual(assessment.preferred_action, "push")

    def test_top_surface_density_keeps_voxel_balanced_height_and_prefers_push(self):
        rng = np.random.default_rng(22)
        top_layer = np.column_stack(
            [
                rng.uniform(0.242, 0.286, 800),
                rng.uniform(-0.002, 0.046, 800),
                rng.uniform(0.102, 0.106, 800),
            ]
        )
        # Sparse side observations preserve vertical occupancy even though the
        # raw point count is dominated by the top surface.
        side = np.column_stack(
            [
                rng.uniform(0.242, 0.286, 32),
                rng.uniform(-0.002, 0.046, 32),
                rng.uniform(cfg.PLAT_TOP, 0.102, 32),
            ]
        )
        occupancy = build_occupancy(
            "clutter_top_visible",
            np.vstack([top_layer, side]),
            support_plane_z=cfg.PLAT_TOP,
        )
        assessment = blocker_action_policy.assess_blocker_action(occupancy)
        self.assertGreater(assessment.robust_height, 0.045)
        self.assertGreater(assessment.support_height, 0.050)
        self.assertGreater(assessment.height, 0.050)
        self.assertFalse(assessment.small)
        self.assertTrue(assessment.push_stable)
        self.assertEqual(assessment.preferred_action, "push")
        self.assertNotIn("support_anchored_height", assessment.reasons)

    def test_tall_narrow_blocker_does_not_use_unstable_relocation(self):
        occupancy = build_occupancy(
            "clutter_tall",
            box_points([0.25, 0.0, 0.110], [0.014, 0.014, 0.060]),
        )
        assessment = blocker_action_policy.assess_blocker_action(occupancy)
        self.assertTrue(assessment.graspable)
        self.assertFalse(assessment.small)
        self.assertFalse(assessment.push_stable)
        self.assertEqual(assessment.preferred_action, "push")
        self.assertIsNone(assessment.fallback_action)
        self.assertIn("large_relocation_disabled", assessment.reasons)

    def test_reveal_sweep_rejects_possible_target_shadow(self):
        region = (np.array([0.24, 0.03, 0.05]), np.array([0.28, 0.12, 0.12]))
        self.assertTrue(
            push_clearance._segment_overlaps_search_region(
                np.array([0.26, 0.00]), np.array([0.26, 0.08]), region, 0.005
            )
        )
        self.assertFalse(
            push_clearance._segment_overlaps_search_region(
                np.array([0.18, 0.00]), np.array([0.18, 0.08]), region, 0.005
            )
        )


class ObservedPathSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._scene_tempdir = tempfile.TemporaryDirectory()
        cls.partial_occlusion_xml = scene_generator.build_case_xml(
            scene_generator.CASES["partial_occlusion"],
            Path(cls._scene_tempdir.name),
        )

    @classmethod
    def tearDownClass(cls):
        cls._scene_tempdir.cleanup()

    def test_box_primitive_detects_inside_and_rejects_far_points(self):
        import mujoco

        rotation = np.eye(3)
        size = np.array([0.02, 0.03, 0.04])
        self.assertTrue(
            observed_path_safety._points_touch_geom(
                mujoco,
                int(mujoco.mjtGeom.mjGEOM_BOX),
                size,
                np.zeros(3),
                rotation,
                0.06,
                np.array([[0.019, 0.0, 0.0]]),
                0.002,
            )
        )
        self.assertFalse(
            observed_path_safety._points_touch_geom(
                mujoco,
                int(mujoco.mjtGeom.mjGEOM_BOX),
                size,
                np.zeros(3),
                rotation,
                0.06,
                np.array([[0.08, 0.0, 0.0]]),
                0.002,
            )
        )

        outside = observed_path_safety._minimum_point_geom_signed_clearance(
            mujoco,
            int(mujoco.mjtGeom.mjGEOM_BOX),
            size,
            np.zeros(3),
            rotation,
            0.06,
            np.array([[0.025, 0.0, 0.0]]),
        )
        inside = observed_path_safety._minimum_point_geom_signed_clearance(
            mujoco,
            int(mujoco.mjtGeom.mjGEOM_BOX),
            size,
            np.zeros(3),
            rotation,
            0.06,
            np.array([[0.019, 0.0, 0.0]]),
        )
        self.assertAlmostEqual(outside, 0.005)
        self.assertAlmostEqual(inside, -0.001)

        signed_outside = eval_shapes._obb_signed_clearance(
            np.zeros(3),
            rotation,
            np.array([0.02, 0.03, 0.04]),
            np.array([0.045, 0.0, 0.0]),
            rotation,
            np.array([0.02, 0.03, 0.04]),
        )
        signed_inside = eval_shapes._obb_signed_clearance(
            np.zeros(3),
            rotation,
            np.array([0.02, 0.03, 0.04]),
            np.array([0.039, 0.0, 0.0]),
            rotation,
            np.array([0.02, 0.03, 0.04]),
        )
        self.assertAlmostEqual(signed_outside, 0.005)
        self.assertAlmostEqual(signed_inside, -0.001)

    def test_observed_path_log_reports_clearance_and_path_sample(self):
        """详细日志必须同时保留距离、余量、穿入量和路径采样位置。"""

        report = observed_path_safety.ObservedPathCheck(
            safe=False,
            blocker="clutter_00",
            robot_geom="moving_root_col",
            sample_index=7,
            sample_count=20,
            joint_fraction=7.0 / 19.0,
            minimum_signed_clearance=-0.0015,
            nominal_clearance=0.0,
            safety_margin=0.001,
            estimated_penetration=0.0015,
        ).to_log()

        self.assertEqual(report["sample"], "8/20")
        self.assertEqual(report["minimum_signed_clearance"], -0.0015)
        self.assertEqual(report["nominal_clearance"], 0.0)
        self.assertEqual(report["safety_margin"], 0.001)
        self.assertEqual(report["estimated_penetration"], 0.0015)

    def test_explicit_total_margin_replaces_half_voxel_padding(self):
        """抓取专用总余量不得再次叠加默认余量或半体素。"""

        self.assertAlmostEqual(
            observed_path_safety.effective_observation_margin(0.002, 0.004),
            0.004,
        )
        self.assertAlmostEqual(
            observed_path_safety.effective_observation_margin(
                0.002,
                0.004,
                total_margin=0.001,
            ),
            0.001,
        )

    def test_qpose_chain_detects_non_gripper_robot_link(self):
        """整机守卫必须发现手臂中段碰撞，而不只是末端碰撞。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        data = mujoco.MjData(model)
        data.qpos[:6] = np.asarray(eval_shapes.HOME, dtype=np.float64)
        mujoco.mj_forward(model, data)
        middle_geom_id = 25
        occupancy = build_occupancy(
            "arm_obstacle",
            box_points(
                data.geom_xpos[middle_geom_id],
                [0.001, 0.001, 0.001],
                count=120,
                seed=101,
            ),
            voxel_size=0.001,
        )

        result = observed_path_safety.check_observed_qpose_chain(
            mujoco,
            model,
            (eval_shapes.HOME, eval_shapes.HOME),
            (occupancy,),
            margin=0.0,
        )

        self.assertFalse(result.safe)
        self.assertEqual(result.blocker, "arm_obstacle")
        self.assertNotIn(
            result.robot_geom,
            {"fixed_pad_col", "moving_pad_col", "fixed_root_col", "moving_root_col"},
        )

    def test_push_path_rejects_other_clutter_touching_middle_link(self):
        """推动候选必须检查其它障碍与整条机械臂的碰撞。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        data = mujoco.MjData(model)
        data.qpos[:6] = np.asarray(eval_shapes.HOME, dtype=np.float64)
        mujoco.mj_forward(model, data)

        def blocker_at(name, center):
            occupancy = build_occupancy(
                name,
                box_points(center, [0.001, 0.001, 0.001], count=120, seed=102),
                voxel_size=0.001,
            )
            return ClutterAABB(
                name=name,
                geom_id=0,
                points=occupancy.voxel_points,
                mins=occupancy.robust_mins,
                maxs=occupancy.robust_maxs,
                occupancy=occupancy,
            )

        selected = blocker_at("selected", np.array([0.50, 0.30, 0.20]))
        arm_obstacle = blocker_at("arm_obstacle", data.geom_xpos[25])
        reason = push_planning.push_geometry_path_reason(
            mujoco,
            model,
            selected,
            [np.asarray(eval_shapes.HOME)] * 4,
            np.array([0.50, 0.30]),
            np.array([0.50, 0.32]),
            clutter=[selected, arm_obstacle],
        )

        self.assertIsNotNone(reason)
        self.assertIn("arm_obstacle", reason)

    def test_grasp_preflight_rejects_obstacle_touching_middle_link(self):
        """抓取候选的接近链也必须检查非末端机械臂部件。"""

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(self.partial_occlusion_xml))
        data = mujoco.MjData(model)
        data.qpos[:6] = np.asarray(eval_shapes.HOME, dtype=np.float64)
        mujoco.mj_forward(model, data)
        obstacle = build_occupancy(
            "arm_obstacle",
            box_points(
                data.geom_xpos[25],
                [0.001, 0.001, 0.001],
                count=120,
                seed=103,
            ),
            voxel_size=0.001,
        )
        target_points = box_points(
            [0.30, 0.0, 0.065],
            [0.012, 0.012, 0.012],
            count=200,
            seed=104,
        )

        preflight = eval_shapes.grasp_preflight_metrics(
            mujoco,
            model,
            data,
            eval_shapes.HOME,
            eval_shapes.HOME,
            eval_shapes.HOME,
            target_points,
            np.array([1.0, 0.0, 0.0]),
            (obstacle,),
        )

        self.assertFalse(preflight["path"]["safe"])
        self.assertEqual(preflight["path"]["blocking_obstacle"], "arm_obstacle")

    def test_grasp_approach_prefers_local_detour_before_home(self):
        """直达被挡时优先执行局部绕行，不先返回 HOME。"""

        start = np.zeros(6, dtype=np.float64)
        pre = np.full(6, 0.2, dtype=np.float64)
        grasp = pre.copy()
        grasp[2] += 0.02
        via = np.array([0.1, -0.1, 0.05, 0.0, 0.0, 0.0], dtype=np.float64)

        def observed_check(_mujoco, _model, qposes, _occupancies, **_kwargs):
            edge_start, edge_goal = (np.asarray(q) for q in qposes)
            if np.allclose(edge_start, start) and np.allclose(edge_goal, pre):
                return observed_path_safety.ObservedPathCheck(
                    safe=False,
                    blocker="clutter_00",
                    robot_geom="fixed_root_col",
                )
            return observed_path_safety.ObservedPathCheck(safe=True)

        planned = eval_shapes.constrained_joint_planner.JointRouteResult(
            qposes=(start, via, pre),
            goal_index=0,
            explored_nodes=9,
            route_cost=0.7,
            direct=False,
        )
        with (
            patch.object(
                eval_shapes,
                "_target_qpose_chain_metrics",
                return_value={"safe": True},
            ),
            patch.object(
                eval_shapes.observed_path_safety,
                "check_observed_qpose_chain",
                side_effect=observed_check,
            ),
            patch.object(
                eval_shapes.constrained_joint_planner,
                "plan_bounded_joint_route",
                return_value=planned,
            ) as route_planner,
        ):
            result = eval_shapes.plan_grasp_approach_route(
                object(), object(), object(), start, pre, grasp, np.ones((3, 3))
            )

        self.assertTrue(result["safe"])
        self.assertEqual(result["route_mode"], "local_detour")
        self.assertEqual(len(result["route_qposes"]), 3)
        route_planner.assert_called_once()

    def test_grasp_approach_uses_one_millimetre_total_occupancy_margin(self):
        """所有抓取接近边都使用 1 mm 总余量，且不改变其它路径默认值。"""

        checked_kwargs = []

        def observed_check(_mujoco, _model, _qposes, _occupancies, **kwargs):
            checked_kwargs.append(dict(kwargs))
            return observed_path_safety.ObservedPathCheck(safe=True)

        with (
            patch.object(
                eval_shapes,
                "_target_qpose_chain_metrics",
                return_value={"safe": True},
            ),
            patch.object(
                eval_shapes.observed_path_safety,
                "check_observed_qpose_chain",
                side_effect=observed_check,
            ),
        ):
            result = eval_shapes.plan_grasp_approach_route(
                object(),
                object(),
                object(),
                np.zeros(6),
                np.ones(6) * 0.1,
                np.ones(6) * 0.2,
                np.ones((3, 3)),
            )

        self.assertTrue(result["safe"])
        self.assertGreaterEqual(len(checked_kwargs), 2)
        self.assertTrue(
            all(
                kwargs["total_margin"]
                == cfg.GRASP_APPROACH_OCCUPANCY_TOTAL_MARGIN
                for kwargs in checked_kwargs
            )
        )
        self.assertEqual(cfg.GRASP_APPROACH_OCCUPANCY_TOTAL_MARGIN, 0.001)

    def test_grasp_approach_uses_home_only_after_local_route_fails(self):
        """只有局部绕行耗尽且 HOME 两段均安全时才走 HOME。"""

        start = np.zeros(6, dtype=np.float64)
        pre = np.full(6, 0.2, dtype=np.float64)
        grasp = pre.copy()
        grasp[2] += 0.02

        def observed_check(_mujoco, _model, qposes, _occupancies, **_kwargs):
            edge_start, edge_goal = (np.asarray(q) for q in qposes)
            if np.allclose(edge_start, start) and np.allclose(edge_goal, pre):
                return observed_path_safety.ObservedPathCheck(
                    safe=False,
                    blocker="clutter_00",
                    robot_geom="fixed_root_col",
                )
            return observed_path_safety.ObservedPathCheck(safe=True)

        with (
            patch.object(
                eval_shapes,
                "_target_qpose_chain_metrics",
                return_value={"safe": True},
            ),
            patch.object(
                eval_shapes.observed_path_safety,
                "check_observed_qpose_chain",
                side_effect=observed_check,
            ),
            patch.object(
                eval_shapes.constrained_joint_planner,
                "plan_bounded_joint_route",
                return_value=None,
            ),
        ):
            result = eval_shapes.plan_grasp_approach_route(
                object(), object(), object(), start, pre, grasp, np.ones((3, 3))
            )

        self.assertTrue(result["safe"])
        self.assertEqual(result["route_mode"], "via_home")
        self.assertEqual(len(result["route_qposes"]), 3)
        self.assertTrue(np.allclose(result["route_qposes"][1][:5], eval_shapes.HOME[:5]))

    def test_grasp_approach_never_detours_around_unsafe_descend(self):
        """预抓取到抓取的下降段不安全时，不得用 RRT 绕过抓取语义。"""

        blocked = {
            "safe": False,
            "blocking_geom": "fixed_root_col",
            "segment": "descend",
        }
        with (
            patch.object(
                eval_shapes,
                "_target_qpose_chain_metrics",
                return_value=blocked,
            ),
            patch.object(
                eval_shapes.constrained_joint_planner,
                "plan_bounded_joint_route",
            ) as route_planner,
        ):
            result = eval_shapes.plan_grasp_approach_route(
                object(),
                object(),
                object(),
                np.zeros(6),
                np.ones(6),
                np.ones(6) * 1.1,
                np.ones((3, 3)),
            )

        self.assertFalse(result["safe"])
        self.assertEqual(result["route_mode"], "unavailable")
        route_planner.assert_not_called()


class EpisodeSafetyAuditTests(unittest.TestCase):
    def test_zero_motion_attempt_is_not_marked_as_completed_exploration(self):
        clear_info = {
            "blocker": "clutter_00",
            "group_members": ["clutter_00", "clutter_01"],
        }
        attempted = easy_runner.clear_attempt_blockers(clear_info)

        self.assertEqual(attempted, ["clutter_00", "clutter_01"])
        self.assertEqual(
            easy_runner.clear_completion_blockers(
                clear_info,
                scene_changed=False,
            ),
            [],
        )
        self.assertEqual(
            easy_runner.clear_completion_blockers(
                clear_info,
                scene_changed=True,
            ),
            attempted,
        )

        coordinator = easy_runner.clear_action_coordinator.ClearActionCoordinator()
        directive = coordinator.record_execution(
            easy_runner.clear_action_coordinator.ClearIntent.TARGET_SEARCH,
            {},
            {
                "acted": True,
                "kind": "search_push",
                "blocker": "clutter_00",
                "group_members": ["clutter_00", "clutter_01"],
                "pushes": [
                    {
                        "blocker": "clutter_00",
                        "edge": "reveal_0",
                        "actual_push_distance": 0.0,
                        "lateral_drift": 0.0,
                        "vertical_drift": 0.0,
                    }
                ],
            },
        )
        self.assertEqual(directive.kind.value, "verify")
        self.assertFalse(coordinator.pending.scene_changed)
        self.assertEqual(coordinator.pending.completed_blockers, ())
        self.assertEqual(coordinator.scene_epoch, 0)

    def test_zero_motion_rescan_preserves_previous_blocker_occupancy(self):
        previous = [SimpleNamespace(name="clutter_00", marker="before")]
        current = [SimpleNamespace(name="clutter_01", marker="current")]

        merged = easy_runner.preserve_stationary_blockers_after_zero_motion(
            current,
            previous,
            ["clutter_00"],
        )

        self.assertEqual([item.name for item in merged], ["clutter_01", "clutter_00"])
        self.assertEqual(merged[-1].marker, "before")

    def test_later_success_does_not_erase_earlier_clutter_motion(self):
        attempts = [
            {
                "attempt": 1,
                "non_target_robot_contacts": [],
                "non_target_robot_contacts_all": ["clutter_00<->gripper dist=-0.0002"],
                "non_target_motion_failures": [
                    {"name": "clutter_00", "displacement": 0.031, "lift": 0.001}
                ],
            },
            {
                "attempt": 2,
                "success": True,
                "non_target_robot_contacts": [],
                "non_target_robot_contacts_all": [],
                "non_target_motion_failures": [],
            },
        ]
        summary = easy_runner.episode_safety_summary(attempts)
        self.assertEqual(len(summary["non_target_motion_failures"]), 1)
        self.assertEqual(summary["non_target_motion_failures"][0]["attempt"], 1)
        self.assertAlmostEqual(summary["max_non_target_displacement"], 0.031)
        self.assertEqual(summary["max_non_target_lift"], 0.001)
        self.assertEqual(len(summary["non_target_robot_contacts_all"]), 1)

    def test_downward_motion_does_not_report_negative_max_lift(self):
        summary = easy_runner.episode_safety_summary(
            [
                {
                    "attempt": 1,
                    "non_target_motion_failures": [
                        {"name": "clutter_00", "displacement": 0.040, "lift": -0.006}
                    ],
                }
            ]
        )
        self.assertEqual(summary["max_non_target_lift"], 0.0)


class PostClearRevisitTests(unittest.TestCase):
    def test_one_way_support_accepts_newly_revealed_target_surface(self):
        """新点云可以变大，但旧目标样本必须仍被支持。"""

        rng = np.random.default_rng(801)
        before_points = np.column_stack(
            [
                rng.uniform(0.288, 0.294, 120),
                rng.uniform(-0.012, 0.012, 120),
                rng.uniform(0.053, 0.077, 120),
            ]
        )
        revealed_points = np.column_stack(
            [
                rng.uniform(0.294, 0.312, 500),
                rng.uniform(-0.012, 0.012, 500),
                rng.uniform(0.053, 0.077, 500),
            ]
        )
        before = easy_runner.observed_target_summary_from_points(before_points)
        after = easy_runner.observed_target_summary_from_points(
            np.vstack([before_points + 0.0004, revealed_points])
        )
        args = SimpleNamespace(
            min_target_points=80,
            max_observed_target_shift=0.004,
            min_observed_target_overlap=0.80,
        )

        result = easy_runner.observed_target_change(before, after, args)

        self.assertTrue(result["accepted"])
        self.assertTrue(result["support_identity_ok"])
        self.assertGreaterEqual(result["one_way_support_ratio"], 0.55)
    def test_geometric_identity_accepts_occlusion_driven_point_count_drop(self):
        """高重叠、小位移目标可在点数下降时仍被确认是同一物体。"""

        before = {
            "valid": True,
            "count": 1800,
            "center": np.array([0.30, 0.00, 0.065]),
            "mins": np.array([0.288, -0.012, 0.053]),
            "maxs": np.array([0.312, 0.012, 0.077]),
        }
        after = {
            "valid": True,
            "count": 864,
            "center": np.array([0.305, 0.001, 0.066]),
            "mins": np.array([0.289, -0.011, 0.054]),
            "maxs": np.array([0.313, 0.013, 0.078]),
        }
        args = SimpleNamespace(
            min_target_points=80,
            max_observed_target_shift=0.004,
            min_observed_target_overlap=0.80,
        )

        result = easy_runner.observed_target_change(before, after, args)

        self.assertTrue(result["accepted"])
        self.assertFalse(result["point_retention_ok"])
        self.assertTrue(result["geometric_identity_ok"])
        self.assertEqual(result["acceptance_reason"], "geometric_identity")

    def test_geometric_identity_rejects_shifted_low_retention_cloud(self):
        """点数低且中心明显移动时，不得用投影重叠掩盖目标位移。"""

        before = {
            "valid": True,
            "count": 1800,
            "center": np.array([0.30, 0.00, 0.065]),
            "mins": np.array([0.288, -0.012, 0.053]),
            "maxs": np.array([0.312, 0.012, 0.077]),
        }
        after = {
            "valid": True,
            "count": 864,
            "center": np.array([0.315, 0.000, 0.065]),
            "mins": np.array([0.289, -0.011, 0.054]),
            "maxs": np.array([0.313, 0.013, 0.078]),
        }
        args = SimpleNamespace(
            min_target_points=80,
            max_observed_target_shift=0.004,
            min_observed_target_overlap=0.80,
        )

        result = easy_runner.observed_target_change(before, after, args)

        self.assertFalse(result["accepted"])
        self.assertFalse(result["point_retention_ok"])
        self.assertFalse(result["geometric_identity_ok"])

    def test_geometric_identity_ignores_visible_surface_z_center_change(self):
        """同一 XY 轮廓的新可见高度不应被误判成目标横向移动。"""

        before = {
            "valid": True,
            "count": 753,
            "center": np.array([0.300, 0.001, 0.085]),
            "mins": np.array([0.288, -0.011, 0.060]),
            "maxs": np.array([0.312, 0.013, 0.110]),
        }
        after = {
            "valid": True,
            "count": 356,
            "center": np.array([0.3005, 0.0005, 0.0544]),
            "mins": np.array([0.2883, -0.012, 0.050]),
            "maxs": np.array([0.3123, 0.012, 0.059]),
        }
        args = SimpleNamespace(
            min_target_points=80,
            max_observed_target_shift=0.004,
            min_observed_target_overlap=0.80,
        )

        result = easy_runner.observed_target_change(before, after, args)

        self.assertTrue(result["accepted"])
        self.assertEqual(result["acceptance_reason"], "geometric_identity")
        self.assertLess(result["xy_center_shift"], 0.008)
        self.assertGreater(result["z_center_shift"], 0.030)
        self.assertGreater(result["center_shift"], 0.030)

    def test_selects_diverse_high_contribution_target_views(self):
        scan = {
            "target_points": np.zeros((1000, 3)),
            "views": [
                {
                    "name": "high",
                    "source_view_name": "high",
                    "visible_point_count": 500,
                    "clutter_names": ["clutter_00"],
                    "camera_position": [0.10, 0.20, 0.30],
                    "qpos": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
                    "camera_fovy": 45.0,
                },
                {
                    "name": "near_duplicate",
                    "source_view_name": "near_duplicate",
                    "visible_point_count": 400,
                    "clutter_names": ["clutter_00"],
                    "camera_position": [0.11, 0.20, 0.30],
                    "qpos": [0.52, 0.0, 0.0, 0.0, 0.0, 0.0],
                    "camera_fovy": 45.0,
                },
                {
                    "name": "left",
                    "source_view_name": "left",
                    "visible_point_count": 300,
                    "clutter_names": ["clutter_01"],
                    "camera_position": [-0.10, 0.20, 0.30],
                    "qpos": [-0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
                    "camera_fovy": 60.0,
                },
            ],
        }
        selected = easy_runner.select_target_revisit_views(scan)
        self.assertEqual(
            [view["source_view_name"] for view in selected],
            ["high", "left"],
        )
        self.assertEqual(sum(view["visible_point_count"] for view in selected), 800)
        self.assertEqual(selected[0]["clutter_names"], ["clutter_00"])
        self.assertEqual(selected[0]["camera_position"], [0.10, 0.20, 0.30])

    def test_translated_reacquisition_view_preserves_camera_object_relation(self):
        """推动后相机与 OBB 同步平移，但预测仅作重捕用途。"""

        goal = easy_runner.translated_reacquisition_view_goal(
            {
                "clutter_names": ["clutter_02"],
                "camera_position": [0.10, -0.20, 0.30],
            },
            {
                "blocker": "clutter_02",
                "translation_xy": [0.035, -0.010],
                "predicted_center": [0.235, 0.090, 0.090],
                "planning_use": "reacquisition_only",
            },
        )

        self.assertIsNotNone(goal)
        camera, look_at = goal
        np.testing.assert_allclose(camera, [0.135, -0.210, 0.30])
        np.testing.assert_allclose(look_at, [0.235, 0.090, 0.090])

    def test_translated_reacquisition_view_rejects_planning_geometry(self):
        """没有重捕用途标记的几何不能进入该路径。"""

        goal = easy_runner.translated_reacquisition_view_goal(
            {
                "clutter_names": ["clutter_02"],
                "camera_position": [0.10, -0.20, 0.30],
            },
            {
                "blocker": "clutter_02",
                "translation_xy": [0.035, 0.0],
                "predicted_center": [0.235, 0.10, 0.09],
                "planning_use": "collision_geometry",
            },
        )

        self.assertIsNone(goal)

    def test_matched_baseline_uses_only_selected_view_points(self):
        scan = {
            "target_points": np.zeros((12, 3)),
            "views": [
                {
                    "name": "home",
                    "source_view_name": "home",
                    "visible_point_count": 8,
                    "qpos": [0.0] * 6,
                    "camera_fovy": 45.0,
                },
                {
                    "name": "side",
                    "source_view_name": "side",
                    "visible_point_count": 4,
                    "qpos": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
                    "camera_fovy": 45.0,
                },
            ],
            "view_target_points": {
                "home": np.array(
                    [
                        [0.0, 0.0, 0.0],
                        [0.1, 0.0, 0.0],
                        [0.0, 0.1, 0.0],
                        [0.1, 0.1, 0.0],
                        [0.0, 0.0, 0.1],
                        [0.1, 0.0, 0.1],
                        [0.0, 0.1, 0.1],
                        [0.1, 0.1, 0.1],
                    ]
                ),
                "side": np.full((4, 3), 9.0),
            },
        }
        plan, baseline = easy_runner.prepare_target_revisit_verification(scan)
        self.assertEqual([view["source_view_name"] for view in plan], ["home", "side"])
        self.assertEqual(baseline["count"], 12)

    def test_group_revisit_adds_view_covering_missing_passive_blocker(self):
        """目标关键视角漏掉被动成员时，应补入能同时复核障碍组的旧视角。"""

        scan = {
            "target_points": np.zeros((100, 3)),
            "views": [
                {
                    "name": "target_side",
                    "source_view_name": "target_side",
                    "visible_point_count": 90,
                    "clutter_names": ["clutter_00"],
                    "qpos": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
                    "camera_fovy": 45.0,
                },
                {
                    "name": "pair_survey",
                    "source_view_name": "pair_survey",
                    "visible_point_count": 0,
                    "clutter_names": ["clutter_00", "clutter_01"],
                    "qpos": [-0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
                    "camera_fovy": 60.0,
                },
            ],
        }

        selected = easy_runner.select_target_revisit_views(
            scan,
            ("clutter_00", "clutter_01"),
        )

        self.assertEqual(
            [view["source_view_name"] for view in selected],
            ["target_side", "pair_survey"],
        )
        covered = {
            name
            for view in selected
            for name in view.get("clutter_names", [])
        }
        self.assertEqual(covered, {"clutter_00", "clutter_01"})

    def test_group_revisit_survives_empty_target_baseline(self):
        """目标仍隐藏时也必须保留障碍组复核视角。"""

        scan = {
            "target_points": np.empty((0, 3)),
            "views": [
                {
                    "name": "pair_survey",
                    "source_view_name": "pair_survey",
                    "visible_point_count": 0,
                    "clutter_names": ["clutter_00", "clutter_01"],
                    "qpos": [-0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
                    "camera_fovy": 60.0,
                },
            ],
            "view_target_points": {},
        }

        plan, baseline = easy_runner.prepare_target_revisit_verification(
            scan,
            ("clutter_00", "clutter_01"),
        )

        self.assertEqual([view["source_view_name"] for view in plan], ["pair_survey"])
        self.assertFalse(baseline["valid"])


class GraspNetSessionTests(unittest.TestCase):
    def test_session_cache_loads_model_once(self):
        class DummyGraspNet:
            loads = 0

            def __init__(self):
                DummyGraspNet.loads += 1

            def grasp_detection(self, cloud, targets):
                return [], None, None

        with tempfile.TemporaryDirectory() as directory:
            first = get_graspnet_session(DummyGraspNet, Path(directory), enabled=True)
            second = get_graspnet_session(DummyGraspNet, Path(directory), enabled=True)
            self.assertIs(first, second)
            self.assertEqual(DummyGraspNet.loads, 1)


if __name__ == "__main__":
    unittest.main()
