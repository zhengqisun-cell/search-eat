"""Tests for robust occupancy, grasp centering, and blocker relocation.

Inputs are synthetic observation-space point clouds. Outputs are assertions on
planning geometry; no MuJoCo body pose or qpos truth is used.
"""

from __future__ import annotations

import dataclasses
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
import config as cfg
import evaluate_grasp_shapes as eval_shapes
from scenes import generate as scene_generator
import workflow as easy_runner
import push_clearance
import observed_path_safety
import point_cloud_overlay
import robot_observation
from clutter_perception import ClutterAABB
from graspnet_session import get_graspnet_session
from observed_occupancy import build_occupancy, corridor_intersects


def box_points(center, half, count=600, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-np.asarray(half), np.asarray(half), size=(count, 3)) + np.asarray(center)


class ObservedOccupancyTests(unittest.TestCase):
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

    def test_reveal_shadow_guard_uses_native_radial_axis(self):
        """斜向候选只有在阴影原生轴上后退足够距离才可通过。"""

        hypotheses = [{"away_direction": np.array([1.0, 0.0, 0.0])}]
        angled_retreat = np.array([-0.5, np.sqrt(0.75)])
        self.assertTrue(
            push_clearance.push_retreats_from_search_shadows(
                angled_retreat, 0.035, hypotheses
            )
        )
        self.assertFalse(
            push_clearance.push_retreats_from_search_shadows(
                np.array([0.1, 0.995]), 0.035, hypotheses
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

        prepared, reason = push_clearance._prepared_group_members(proxy, None, True)

        self.assertIsNone(reason)
        self.assertIsNotNone(prepared)
        self.assertEqual(len(prepared), 1)
        self.assertIs(prepared[0], proxy)

        unmarked = dataclasses.replace(proxy, planning_geometry="observed_occupancy")
        prepared, reason = push_clearance._prepared_group_members(unmarked, None, True)
        self.assertIsNone(prepared)
        self.assertEqual(reason, "group_occupancy_missing:clutter_00")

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
            selected, rejected = easy_runner.select_clearable_blocker(
                {"target_points": np.empty((0, 3))},
                [(first, first_assessment), (second, second_assessment)],
            )

        self.assertIsNotNone(selected)
        self.assertIs(selected[0], second)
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

    def test_interrupted_push_reverses_through_guarded_contact_path(self):
        """中断后不得无守卫直返 HOME 并继续拖动障碍。"""

        source = inspect.getsource(push_clearance.execute_push_plan)
        self.assertIn("[q_contact, q_pre, q_above, eval_shapes.HOME]", source)
        self.assertIn("guard_geom_ids=guard_ids", source)
        self.assertIn('"retreat_status"', source)

    def test_group_push_uses_shallow_unload_then_strict_retreat(self):
        """整组推动只在终点局部卸载，并继续严格保护目标与被动障碍。"""

        unload_source = inspect.getsource(push_clearance.run_group_push_unload)
        execute_source = inspect.getsource(push_clearance.execute_push_plan)
        planner_source = inspect.getsource(
            push_clearance.solve_endpoint_unload_waypoints
        )
        audit_source = inspect.getsource(
            push_clearance.endpoint_unload_path_reason
        )
        self.assertIn('{"fixed_root_col", "moving_root_col"}', unload_source)
        self.assertIn("ADJACENT_GROUP_UNLOAD_ROOT_GRAZE_TOLERANCE", unload_source)
        self.assertIn("release_contacts = guarded_robot_contacts", unload_source)
        self.assertIn("endpoint_unload_waypoints", execute_source)
        self.assertIn('"endpoint_local"', execute_source)
        self.assertIn(
            "ADJACENT_GROUP_ENDPOINT_UNLOAD_REVERSE_DISTANCE",
            planner_source,
        )
        self.assertIn("_target_push_contact_reason", audit_source)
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

    def test_precontact_allows_only_the_planned_root_surface(self):
        """根部预接触不得被误判为碰撞，也不能放行其它夹爪表面。"""

        source = inspect.getsource(push_clearance.execute_push_plan)
        self.assertIn("allowed_robot_contact_geom_ids=(\n            push_contact_ids", source)
        self.assertIn('plan.contact_mode == "fixed_root"', source)

    def test_planned_push_contact_uses_geometry_and_effort_not_geom_truth(self):
        """计划接触只由 TCP 几何和电流加载锁存，不读取 geom 接触身份。"""

        source = inspect.getsource(push_clearance.run_joint_path)
        self.assertIn("planned_contact_from_observation(", source)
        self.assertNotIn("blocker_robot_contact_geom_ids", source)
        self.assertNotIn("mj_contactForce", source)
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

    def test_group_push_uses_observable_fixed_root_contact_confirmation(self):
        """整组直推使用宽根部推面，并由可观测反馈确认接触。"""

        source = inspect.getsource(push_clearance.execute_push_plan)
        planning_source = inspect.getsource(push_clearance.plan_local_clear_push)
        self.assertIn('plan.contact_mode == "fixed_root"', source)
        self.assertIn("require_planned_contact=", source)
        self.assertIn("effort_monitor=effort_monitor", source)
        self.assertIn("None if adjacent_group_push else forbidden_push_contact_ids", source)
        self.assertIn("contact_profile", planning_source)
        self.assertIn("fixed_root", planning_source)
        self.assertEqual(cfg.ADJACENT_GROUP_PUSH_ROOT_GRAZE_TOLERANCE, 0.0)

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

    def test_push_ik_uses_fixed_root_site_and_only_fixed_root_contact(self):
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
        self.assertEqual(names, {"fixed_root_col"})

        forbidden = {
            model.geom(geom_id).name
            for geom_id in push_clearance._push_forbidden_contact_geom_ids(
                model,
                "fixed_root",
            )
        }
        self.assertEqual(
            forbidden,
            {"fixed_pad_col", "moving_pad_col", "moving_root_col"},
        )
        self.assertGreater(cfg.CLUTTER_PUSH_GRIP_TARGET, push_clearance.PUSH_GRIP_CLOSED)
        self.assertLess(cfg.CLUTTER_PUSH_GRIP_TARGET, eval_shapes.GRIP_OPEN)
        self.assertEqual(cfg.CLUTTER_PUSH_IK_MAX_ERR, 0.008)
        self.assertEqual(cfg.CLUTTER_PUSH_ROTATION_WEIGHT, 0.10)
        self.assertGreaterEqual(cfg.CLUTTER_PUSH_MIN_AXIS_ALIGNMENT, 0.97)
        self.assertEqual(cfg.TARGET_SEARCH_CONSERVATIVE_PUSH_CONTACT_FRACTION, 0.60)

        data.qpos[:6] = np.array([*eval_shapes.HOME[:5], cfg.CLUTTER_PUSH_GRIP_TARGET])
        mujoco.mj_forward(model, data)
        root_site = data.site_xpos[model.site("fixed_root_push").id]
        root_geom = data.geom_xpos[model.geom("fixed_root_col").id]
        np.testing.assert_allclose(root_site, root_geom, atol=1e-9)
        self.assertEqual(cfg.CLUTTER_PUSH_ROOT_HALF_DEPTH, 0.006)
        self.assertEqual(push_clearance._push_contact_gap(), 0.014)
        self.assertEqual(
            push_clearance._push_position_site_name(model, "fixed_pad"),
            "fixed_pad",
        )
        self.assertEqual(
            push_clearance._push_position_site_name(model, "fixed_root"),
            "fixed_root_push",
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
        reason = push_clearance._target_push_contact_reason(
            mujoco,
            model,
            data.qpos[:6],
            target_probe_points,
        )
        self.assertIsNotNone(reason)
        self.assertTrue(reason.startswith("target_geometry:"))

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
        source = inspect.getsource(push_clearance.execute_push_plan)
        self.assertIn("_push_forbidden_contact_geom_ids", source)
        self.assertIn("tolerated_robot_contact_geom_ids", source)

    def test_push_lateral_offsets_scale_with_observed_blocker_width(self):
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
        self.assertEqual(cfg.CLUTTER_PUSH_IK_MAX_ERR, 0.008)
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
        target = push_clearance._pad_contact_target(surface, direction)
        np.testing.assert_allclose(target, [0.25, 0.006])
        self.assertEqual(cfg.CLUTTER_PUSH_PAD_CONTACT_GAP, 0.014)
        self.assertEqual(cfg.CLUTTER_PUSH_PRECONTACT_FACE_GAP, 0.008)
        self.assertAlmostEqual(push_clearance._commanded_pad_travel(0.035), 0.043)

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

    def test_recorded_status_lines_are_burned_into_rgb_frame(self):
        frame = np.full((120, 240, 3), 255, dtype=np.uint8)
        rendered = eval_shapes.burn_status_lines(
            frame,
            {"status_lines": ["PUSH TELEMETRY | phase=PUSH", "planned=40.0 mm"]},
        )
        self.assertEqual(rendered.shape, frame.shape)
        self.assertFalse(np.array_equal(rendered, frame))
        np.testing.assert_array_equal(frame, np.full_like(frame, 255))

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

    def test_group_low_resistance_confirmation_precedes_abort_guard(self):
        """群组低阻力确认必须能在未确认行程耗尽前发生。"""

        lag_bound = cfg.ADJACENT_GROUP_PUSH_MAX_UNCONFIRMED_TRAVEL
        progress = push_clearance.bounded_lag_low_resistance_progress(lag_bound)
        confirmation_projection = (
            progress
            + cfg.CLUTTER_PUSH_BOUNDED_LAG_CONFIRMATION_MARGIN
        )
        abort_projection = (
            lag_bound
            + cfg.CLUTTER_PUSH_BOUNDED_LAG_CONFIRMATION_MARGIN
        )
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
        self.assertTrue(path_reason.startswith("push_geometry:fixed_pad_col:"))

    def test_fixed_root_ik_uses_five_dimensional_contact_frame(self):
        """根部直推只约束推面法向，不重新引入完整六维姿态要求。"""

        source = inspect.getsource(push_clearance.ik_push_pose)
        geometry_source = inspect.getsource(
            push_clearance.push_geometry_path_reason
        )
        planner_source = inspect.getsource(
            push_clearance.plan_local_clear_push
        )
        self.assertIn(
            'root_face_mode = selected_contact_mode == "fixed_root"',
            source,
        )
        self.assertIn(
            "position_site_id if root_face_mode else model.site(\"gripperframe\").id",
            source,
        )
        self.assertIn("root_normal = tx if np.dot(rot[:, 0], tx)", source)
        self.assertIn("er = np.cross(rot[:, 0], root_normal)", source)
        self.assertIn("controlled_dofs = 5 if root_face_mode else 6", source)
        self.assertIn(
            "_push_position_site_name(model, selected_contact_mode)",
            geometry_source,
        )
        self.assertIn("abs(x_alignment) if root_face_mode", geometry_source)
        self.assertIn("not root_face_mode and z_alignment", geometry_source)
        self.assertIn("(90,)", planner_source)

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

    def test_confident_stable_blocker_uses_bounded_lag(self):
        """高置信宽底障碍使用有限滞后，不再假设全程静止。"""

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
        self.assertEqual(mode, "bounded_observed")
        self.assertIsNotNone(lag)
        assert lag is not None
        self.assertGreaterEqual(lag, cfg.CLUTTER_PUSH_BOUNDED_LAG_MIN_DISTANCE)
        self.assertLessEqual(lag, cfg.CLUTTER_PUSH_BOUNDED_LAG_MAX_DISTANCE)
        self.assertLess(lag, 0.060)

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

    def test_bounded_lag_samples_only_recent_blocker_positions(self):
        """包络覆盖最大滞后到理想随动之间，不含过旧的静止位置。"""

        translations = push_clearance.shove_lag_translations(
            np.array([0.0, 0.060]), 0.5, 0.010
        )
        self.assertGreaterEqual(len(translations), 2)
        np.testing.assert_allclose(translations[0], np.array([0.0, 0.020]), atol=1e-9)
        np.testing.assert_allclose(translations[-1], np.array([0.0, 0.030]), atol=1e-9)
        self.assertTrue(all(0.020 - 1e-9 <= item[1] <= 0.030 + 1e-9 for item in translations))

    def test_bounded_lag_requires_effort_motion_confirmation(self):
        """执行器越过滞后界限前必须由电机努力量确认物体已滑动。"""

        source = inspect.getsource(push_clearance.run_joint_path)
        self.assertIn("motion_confirmation_distance", source)
        self.assertIn("push_motion_unconfirmed", source)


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

    def test_top_surface_layer_uses_support_anchored_height_and_prefers_push(self):
        rng = np.random.default_rng(22)
        top_layer = np.column_stack(
            [
                rng.uniform(0.242, 0.286, 800),
                rng.uniform(-0.002, 0.046, 800),
                rng.uniform(0.102, 0.106, 800),
            ]
        )
        # Sparse side observations preserve the raw vertical extent while the
        # 5/95 robust Z interval remains a thin top surface.
        side = np.column_stack(
            [
                rng.uniform(0.242, 0.286, 32),
                rng.uniform(-0.002, 0.046, 32),
                rng.uniform(cfg.PLAT_TOP, 0.102, 32),
            ]
        )
        occupancy = build_occupancy("clutter_top_visible", np.vstack([top_layer, side]))
        assessment = blocker_action_policy.assess_blocker_action(occupancy)
        self.assertLess(assessment.robust_height, 0.010)
        self.assertGreater(assessment.support_height, 0.050)
        self.assertGreater(assessment.height, 0.050)
        self.assertFalse(assessment.small)
        self.assertTrue(assessment.push_stable)
        self.assertEqual(assessment.preferred_action, "push")
        self.assertIn("support_anchored_height", assessment.reasons)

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


class EpisodeSafetyAuditTests(unittest.TestCase):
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
                    "qpos": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
                    "camera_fovy": 45.0,
                },
                {
                    "name": "near_duplicate",
                    "source_view_name": "near_duplicate",
                    "visible_point_count": 400,
                    "qpos": [0.52, 0.0, 0.0, 0.0, 0.0, 0.0],
                    "camera_fovy": 45.0,
                },
                {
                    "name": "left",
                    "source_view_name": "left",
                    "visible_point_count": 300,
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
