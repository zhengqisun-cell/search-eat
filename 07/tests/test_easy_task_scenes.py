"""Tests for the Easy/Median benchmark scene-generation contract.

Inputs:
    Pure Python task templates and temporary output directories.

Outputs:
    Assertions that the complete experiment suite exists, seeded instances are
    reproducible and distinct, and generated MJCF preserves target/clutter ids.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT_07 = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT_07 / "core"
for path in (ROOT_07, CORE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scenes.generate import (  # noqa: E402
    CASES,
    DEFAULT_TRAINING_CASES,
    LARGE_BLOCK_HALF,
    PARTIAL_OCCLUSION_SCALE,
    TARGET_HALF,
    TARGET_POS,
    build_case_xml,
    instantiate_case,
)
from active_view_planning import target_search_hypotheses  # noqa: E402


class EasyMedianSceneTests(unittest.TestCase):
    def test_partial_occlusion_target_and_blocker_are_scaled_together(self):
        """局部遮挡验证场景放大 1/3，同时保留 2 mm 表面间隙。"""

        case = CASES["partial_occlusion"]
        blocker = case.objects[0]
        for actual, original in zip(case.target_size, TARGET_HALF):
            self.assertAlmostEqual(actual, original * PARTIAL_OCCLUSION_SCALE)
        for actual, original in zip(blocker.size, LARGE_BLOCK_HALF):
            self.assertAlmostEqual(actual, original * PARTIAL_OCCLUSION_SCALE)
        target_pos = instantiate_case(case).target_pos
        gap = (target_pos[0] - case.target_size[0]) - (blocker.pos[0] + blocker.size[0])
        self.assertAlmostEqual(gap, 0.002)

    def test_seeded_partial_occlusion_uses_enlarged_target_size_in_xml(self):
        case = CASES["partial_occlusion"]
        instance = instantiate_case(case, 123)
        self.assertEqual(instance.target_size, case.target_size)
        with tempfile.TemporaryDirectory() as tmp:
            output = build_case_xml(case, Path(tmp), instance=instance)
            target = ET.parse(output).getroot().find("./worldbody/body[@name='target_body']/geom[@name='target']")
            self.assertIsNotNone(target)
            parsed_size = tuple(float(value) for value in target.get("size", "").split())
            np.testing.assert_allclose(parsed_size, case.target_size, atol=1e-6)

    def test_complete_experiment_suite_is_in_default_training_cases(self):
        expected = {
            "single_cube",
            "adjacent_touching",
            "x_partial_occlusion",
            "full_occlusion",
            "median_partial_multi_occlusion",
            "median_full_multi_occlusion",
        }
        self.assertTrue(expected.issubset(DEFAULT_TRAINING_CASES))
        self.assertEqual(len(CASES["median_partial_multi_occlusion"].objects), 2)
        self.assertEqual(len(CASES["median_full_multi_occlusion"].objects), 3)

    def test_dual_full_occlusion_has_two_touching_aligned_blockers(self):
        """双障碍诊断场景应紧贴、等深，并覆盖目标所在的 Y 中线。"""

        case = CASES["dual_full_occlusion"]
        self.assertEqual(case.family, "full_multi_occluder_diagnostic")
        self.assertEqual(len(case.objects), 2)
        positive, negative = case.objects

        self.assertAlmostEqual(positive.pos[0] - positive.size[0], negative.pos[0] - negative.size[0])
        self.assertAlmostEqual(positive.pos[0] + positive.size[0], negative.pos[0] + negative.size[0])
        self.assertAlmostEqual(positive.pos[1] - positive.size[1], 0.0)
        self.assertAlmostEqual(negative.pos[1] + negative.size[1], 0.0)
        self.assertLessEqual(negative.pos[1] - negative.size[1], TARGET_POS[1])
        self.assertGreaterEqual(positive.pos[1] + positive.size[1], TARGET_POS[1])
        self.assertGreaterEqual(
            min(positive.size[2], negative.size[2]) / max(positive.size[2], negative.size[2]),
            0.5,
        )

    def test_separated_dual_scene_uses_only_smaller_blocker_to_hide_target(self):
        """两个障碍分开放置，且只有较小障碍占据目标的 HOME 视线。"""

        case = CASES["separated_dual_full_occlusion"]
        self.assertEqual(case.family, "full_multi_occluder_generalization")
        self.assertEqual(len(case.objects), 2)
        direct, detached = case.objects

        direct_volume = float(np.prod(np.asarray(direct.size, dtype=float)))
        detached_volume = float(np.prod(np.asarray(detached.size, dtype=float)))
        self.assertLess(direct_volume, detached_volume)

        # 直接遮挡物覆盖目标 Y 投影并位于目标的 HOME 相机侧。
        self.assertLess(direct.pos[0], TARGET_POS[0])
        self.assertLessEqual(direct.pos[1] - direct.size[1], TARGET_POS[1] - TARGET_HALF[1])
        self.assertGreaterEqual(direct.pos[1] + direct.size[1], TARGET_POS[1] + TARGET_HALF[1])

        # 较大障碍的 Y 投影不覆盖目标，两个障碍之间也保留明确空隙。
        self.assertTrue(
            detached.pos[1] + detached.size[1] < TARGET_POS[1] - TARGET_HALF[1]
            or detached.pos[1] - detached.size[1] > TARGET_POS[1] + TARGET_HALF[1]
        )
        direct_y = (direct.pos[1] - direct.size[1], direct.pos[1] + direct.size[1])
        detached_y = (detached.pos[1] - detached.size[1], detached.pos[1] + detached.size[1])
        self.assertTrue(detached_y[1] < direct_y[0] or direct_y[1] < detached_y[0])

    def test_separated_triple_scene_has_independent_push_clearance(self):
        """三个障碍互不相邻，且仅最小障碍覆盖目标的 HOME 投影。"""

        case = CASES["separated_triple_full_occlusion"]
        self.assertEqual(case.family, "full_multi_occluder_generalization")
        self.assertEqual(len(case.objects), 3)
        direct, *distractors = case.objects

        direct_volume = float(np.prod(np.asarray(direct.size, dtype=float)))
        self.assertTrue(
            all(direct_volume < float(np.prod(np.asarray(item.size, dtype=float))) for item in distractors)
        )
        self.assertLessEqual(direct.pos[1] - direct.size[1], TARGET_POS[1] - TARGET_HALF[1])
        self.assertGreaterEqual(direct.pos[1] + direct.size[1], TARGET_POS[1] + TARGET_HALF[1])

        for distractor in distractors:
            self.assertTrue(
                distractor.pos[1] + distractor.size[1] < TARGET_POS[1] - TARGET_HALF[1]
                or distractor.pos[1] - distractor.size[1] > TARGET_POS[1] + TARGET_HALF[1]
            )

        # 轴对齐盒在 XY 平面上的最短表面距离至少为 50 mm。
        for index, first in enumerate(case.objects):
            for second in case.objects[index + 1 :]:
                dx = max(abs(first.pos[0] - second.pos[0]) - first.size[0] - second.size[0], 0.0)
                dy = max(abs(first.pos[1] - second.pos[1]) - first.size[1] - second.size[1], 0.0)
                self.assertGreaterEqual(float(np.hypot(dx, dy)), 0.050)

    def test_second_largest_triple_scene_hides_target_with_middle_sized_blocker(self):
        """第二大障碍独自遮挡目标，其余障碍保持独立操作间隙。"""

        case = CASES["separated_triple_second_largest_occlusion"]
        self.assertEqual(case.family, "full_multi_occluder_generalization")
        self.assertEqual(len(case.objects), 3)

        by_volume = sorted(
            case.objects,
            key=lambda item: float(np.prod(np.asarray(item.size, dtype=float))),
        )
        direct = by_volume[1]
        self.assertEqual(direct.geom_name, "clutter_02")
        self.assertLess(direct.pos[0], TARGET_POS[0])
        self.assertLessEqual(direct.pos[1] - direct.size[1], TARGET_POS[1] - TARGET_HALF[1])
        self.assertGreaterEqual(direct.pos[1] + direct.size[1], TARGET_POS[1] + TARGET_HALF[1])

        for distractor in (by_volume[0], by_volume[2]):
            self.assertTrue(
                distractor.pos[1] + distractor.size[1] < TARGET_POS[1] - TARGET_HALF[1]
                or distractor.pos[1] - distractor.size[1] > TARGET_POS[1] + TARGET_HALF[1]
            )

        for index, first in enumerate(case.objects):
            for second in case.objects[index + 1 :]:
                dx = max(abs(first.pos[0] - second.pos[0]) - first.size[0] - second.size[0], 0.0)
                dy = max(abs(first.pos[1] - second.pos[1]) - first.size[1] - second.size[1], 0.0)
                self.assertGreaterEqual(float(np.hypot(dx, dy)), 0.050)

    def test_distributed_triple_scene_uses_both_platform_sides(self):
        """宽间距场景覆盖平台两侧，且仍仅由第二大障碍遮挡目标。"""

        case = CASES["distributed_triple_second_largest_occlusion"]
        self.assertEqual(case.family, "full_multi_occluder_generalization")
        self.assertEqual(len(case.objects), 3)

        by_volume = sorted(
            case.objects,
            key=lambda item: float(np.prod(np.asarray(item.size, dtype=float))),
        )
        direct = by_volume[1]
        distractors = (by_volume[0], by_volume[2])
        self.assertEqual(direct.geom_name, "clutter_02")
        self.assertLess(direct.pos[0], TARGET_POS[0])
        self.assertLessEqual(
            direct.pos[1] - direct.size[1],
            TARGET_POS[1] - TARGET_HALF[1],
        )
        self.assertGreaterEqual(
            direct.pos[1] + direct.size[1],
            TARGET_POS[1] + TARGET_HALF[1],
        )
        self.assertTrue(any(item.pos[1] > 0.18 for item in distractors))
        self.assertTrue(any(item.pos[1] < -0.18 for item in distractors))
        largest = by_volume[2]
        self.assertEqual(largest.geom_name, "clutter_01")
        self.assertAlmostEqual(largest.pos[0], 0.165)

        # 三者在 XY 平面的表面距离均至少 140 mm。
        for index, first in enumerate(case.objects):
            for second in case.objects[index + 1 :]:
                dx = max(
                    abs(first.pos[0] - second.pos[0])
                    - first.size[0]
                    - second.size[0],
                    0.0,
                )
                dy = max(
                    abs(first.pos[1] - second.pos[1])
                    - first.size[1]
                    - second.size[1],
                    0.0,
                )
                self.assertGreaterEqual(float(np.hypot(dx, dy)), 0.140)

        # 恢复默认平台后，目标和三个障碍的世界坐标仍保持不变。
        with tempfile.TemporaryDirectory() as tmp:
            output = build_case_xml(case, Path(tmp))
            root = ET.parse(output).getroot()
            platform = root.find("./worldbody/geom[@name='platform']")
            self.assertIsNotNone(platform)
            self.assertEqual(platform.get("size"), "0.10 0.27 0.025")
            target_body = root.find("./worldbody/body[@name='target_body']")
            self.assertEqual(target_body.get("pos"), "0.300000 0.000000 0.062500")
            for spec in case.objects:
                body = root.find(f"./worldbody/body[@name='{spec.body_name}']")
                self.assertIsNotNone(body)
                actual = tuple(float(value) for value in body.get("pos").split())
                np.testing.assert_allclose(actual, spec.pos, atol=1e-9)

    def test_distributed_triple_clutter01_is_the_only_direct_occluder(self):
        """目标与 clutter_01 位于平台侧边，三个障碍仍相互独立。"""

        case = CASES["distributed_triple_clutter01_occlusion"]
        self.assertEqual(case.family, "full_multi_occluder_generalization")
        self.assertEqual(len(case.objects), 3)
        instance = instantiate_case(case)
        target_pos = np.asarray(instance.target_pos, dtype=float)
        self.assertGreater(target_pos[1], 0.10)
        by_name = {item.geom_name: item for item in case.objects}
        direct = by_name["clutter_01"]
        self.assertLess(direct.pos[0], target_pos[0])
        self.assertLessEqual(
            direct.pos[1] - direct.size[1],
            target_pos[1] - TARGET_HALF[1],
        )
        self.assertGreaterEqual(
            direct.pos[1] + direct.size[1],
            target_pos[1] + TARGET_HALF[1],
        )
        for name in ("clutter_00", "clutter_02"):
            distractor = by_name[name]
            self.assertTrue(
                distractor.pos[1] + distractor.size[1]
                < target_pos[1] - TARGET_HALF[1]
                or distractor.pos[1] - distractor.size[1]
                > target_pos[1] + TARGET_HALF[1]
            )
        for index, first in enumerate(case.objects):
            for second in case.objects[index + 1 :]:
                dx = max(
                    abs(first.pos[0] - second.pos[0])
                    - first.size[0]
                    - second.size[0],
                    0.0,
                )
                dy = max(
                    abs(first.pos[1] - second.pos[1])
                    - first.size[1]
                    - second.size[1],
                    0.0,
                )
                self.assertGreaterEqual(float(np.hypot(dx, dy)), 0.080)

        with tempfile.TemporaryDirectory() as tmp:
            output = build_case_xml(case, Path(tmp))
            root = ET.parse(output).getroot()
            target_body = root.find("./worldbody/body[@name='target_body']")
            actual_target = tuple(
                float(value) for value in target_body.get("pos").split()
            )
            np.testing.assert_allclose(actual_target, instance.target_pos, atol=1e-9)

    def test_distributed_triple_clutter00_near_robot_layout(self):
        """00 遮挡变体只移动 00/目标，01 与中央 02 保持基准位置。"""

        baseline = CASES["distributed_triple_second_largest_occlusion"]
        case = CASES["distributed_triple_clutter00_occlusion"]
        self.assertEqual(case.family, "full_multi_occluder_generalization")

        by_name = {item.geom_name: item for item in case.objects}
        baseline_by_name = {item.geom_name: item for item in baseline.objects}
        direct = by_name["clutter_00"]
        target = np.asarray(case.target_pos, dtype=float)
        self.assertEqual(by_name["clutter_01"], baseline_by_name["clutter_01"])
        self.assertEqual(by_name["clutter_02"], baseline_by_name["clutter_02"])
        self.assertEqual(direct.pos[:2], (0.200, 0.190))
        direct_volume = float(np.prod(np.asarray(direct.size, dtype=float)))
        self.assertTrue(
            all(
                direct_volume
                < float(np.prod(np.asarray(by_name[name].size, dtype=float)))
                for name in ("clutter_01", "clutter_02")
            )
        )
        self.assertAlmostEqual(target[0], direct.pos[0])
        gap = (target[1] - TARGET_HALF[1]) - (
            direct.pos[1] + direct.size[1]
        )
        self.assertAlmostEqual(gap, 0.0005, places=9)
        self.assertGreaterEqual(
            target[0] - TARGET_HALF[0], direct.pos[0] - direct.size[0]
        )
        self.assertLessEqual(
            target[0] + TARGET_HALF[0], direct.pos[0] + direct.size[0]
        )
        self.assertLess(target[1] + TARGET_HALF[1], 0.270)

        # 02 仍在中央，00/01 仍分居平台正负 Y 两侧。
        self.assertAlmostEqual(by_name["clutter_02"].pos[1], 0.0)
        self.assertGreater(by_name["clutter_00"].pos[1], 0.18)
        self.assertLess(by_name["clutter_01"].pos[1], -0.18)

    def test_clutter02_only_scene_is_an_exact_single_blocker_isolation(self):
        """单障碍诊断场景只删除干扰物，不改写直接遮挡物。"""

        distributed = CASES["distributed_triple_second_largest_occlusion"]
        isolated = CASES["clutter02_only_full_occlusion"]
        source = next(item for item in distributed.objects if item.geom_name == "clutter_02")
        self.assertEqual(isolated.family, "single_occluder_isolation")
        self.assertEqual(isolated.objects, (source,))
        with tempfile.TemporaryDirectory() as tmp:
            output = build_case_xml(isolated, Path(tmp))
            root = ET.parse(output).getroot()
            platform = root.find("./worldbody/geom[@name='platform']")
            self.assertEqual(platform.get("size"), "0.10 0.27 0.025")
            clutter_bodies = root.findall("./worldbody/body")
            names = sorted(
                body.get("name")
                for body in clutter_bodies
                if body.get("name", "").startswith("clutter_")
            )
            self.assertEqual(names, ["clutter_02"])

    def test_negative_y_partial_occlusion_is_a_true_workspace_mirror(self):
        """负 Y 用例镜像成功基准的工作区方位，不改变其物理属性。"""

        positive = CASES["x_partial_occlusion"].objects[0]
        negative = CASES["negative_y_partial_occlusion"].objects[0]
        self.assertAlmostEqual(positive.pos[0], negative.pos[0])
        self.assertAlmostEqual(positive.pos[1], -negative.pos[1])
        self.assertEqual(positive.size, negative.size)
        self.assertEqual(positive.mass, negative.mass)
        # 障碍右表面与目标左表面之间保留 2 mm，避免初始物理穿透。
        gap = (TARGET_POS[0] - TARGET_HALF[0]) - (negative.pos[0] + negative.size[0])
        self.assertAlmostEqual(gap, 0.002)

    def test_y_partial_platform_extends_only_away_from_robot(self):
        """Y 部分遮挡只扩展平台远端，不改靠机械臂边界。"""

        case = CASES["y_partial_occlusion"]
        self.assertEqual(case.platform_pos, (0.29, 0.0, 0.025))
        self.assertEqual(case.platform_size, (0.16, 0.27, 0.025))
        self.assertAlmostEqual(case.platform_pos[0] - case.platform_size[0], 0.13)
        self.assertAlmostEqual(case.platform_pos[0] + case.platform_size[0], 0.45)

        with tempfile.TemporaryDirectory() as tmp:
            output = build_case_xml(case, Path(tmp))
            root = ET.parse(output).getroot()
            platform = root.find("./worldbody/geom[@name='platform']")
            self.assertIsNotNone(platform)
            self.assertEqual(platform.get("pos"), "0.290000 0.000000 0.025000")
            self.assertEqual(platform.get("size"), "0.160000 0.270000 0.025000")

    def test_complex_demo_has_three_direct_and_two_far_occluders(self):
        case = CASES["complex_five_occluders"]
        self.assertEqual(case.level, "demo")
        self.assertEqual(len(case.objects), 5)
        direct = case.objects[:3]
        farther = case.objects[3:]
        self.assertTrue(all(item.pos[0] > 0.23 for item in direct))
        self.assertTrue(all(abs(item.pos[1]) <= 0.05 for item in direct))
        self.assertTrue(all(abs(item.pos[1]) >= 0.14 for item in farther))
        self.assertNotIn("complex_five_occluders", DEFAULT_TRAINING_CASES)

        # The three direct blockers are separated in Y rather than starting
        # with interpenetrating MuJoCo boxes.
        intervals = sorted((item.pos[1] - item.size[1], item.pos[1] + item.size[1]) for item in direct)
        for left, right in zip(intervals, intervals[1:]):
            self.assertLess(left[1], right[0])

    def test_seeded_scene_is_reproducible_and_changes_geometry(self):
        case = CASES["median_partial_multi_occlusion"]
        first = instantiate_case(case, 7)
        repeated = instantiate_case(case, 7)
        different = instantiate_case(case, 8)
        self.assertEqual(first, repeated)
        self.assertNotEqual(first.target_pos, different.target_pos)
        self.assertNotEqual(first.objects, different.objects)
        self.assertEqual(first.metadata()["task_level"], "median")

    def test_generated_xml_and_sidecar_keep_public_ids(self):
        case = CASES["median_full_multi_occlusion"]
        instance = instantiate_case(case, 3)
        with tempfile.TemporaryDirectory() as tmp:
            output = build_case_xml(case, Path(tmp), instance=instance)
            root = ET.parse(output).getroot()
            self.assertIsNotNone(root.find("./worldbody/body[@name='target_body']/geom[@name='target']"))
            clutter = root.findall("./worldbody/body")
            clutter_names = sorted(body.get("name") for body in clutter if body.get("name", "").startswith("clutter_"))
            self.assertEqual(clutter_names, ["clutter_00", "clutter_01", "clutter_02"])
            sidecar = json.loads(output.with_suffix(".scene.json").read_text(encoding="utf-8"))
            self.assertEqual(sidecar["scene_instance_id"], instance.scene_instance_id)

    def test_median_full_platform_extends_only_away_from_robot(self):
        """The larger platform preserves every task-object pose.

        扩大的平台只增加机械臂远端支撑区，不移动目标或障碍。
        """

        case = CASES["median_full_multi_occlusion"]
        self.assertEqual(case.platform_pos, (0.29, 0.0, 0.025))
        self.assertEqual(case.platform_size, (0.16, 0.27, 0.025))
        self.assertAlmostEqual(case.platform_pos[0] - case.platform_size[0], 0.13)
        self.assertAlmostEqual(case.platform_pos[0] + case.platform_size[0], 0.45)
        self.assertEqual(case.target_pos, TARGET_POS)
        np.testing.assert_allclose(
            np.asarray([item.pos for item in case.objects], dtype=float),
            (
                (0.263, 0.032, 0.102),
                (0.263, -0.036, 0.098),
                (0.322, 0.037, 0.076),
            ),
            atol=1e-12,
        )

    def test_target_search_hypothesis_is_behind_observed_blocker(self):
        blocker = SimpleNamespace(
            name="clutter_00",
            mins=np.array([0.24, -0.02, 0.05]),
            maxs=np.array([0.28, 0.02, 0.15]),
        )
        camera = np.array([0.19, 0.05, 0.22])
        hypotheses = target_search_hypotheses({"clutter": [blocker]}, camera)
        self.assertEqual(len(hypotheses), 3)
        blocker_center = (blocker.mins + blocker.maxs) / 2.0
        away = blocker_center[:2] - camera[:2]
        for hypothesis in hypotheses:
            hidden = np.asarray(hypothesis["center"])[:2] - blocker_center[:2]
            self.assertGreater(float(np.dot(away, hidden)), 0.0)
        union_mins = np.min(np.vstack([item["mins"] for item in hypotheses]), axis=0)
        union_maxs = np.max(np.vstack([item["maxs"] for item in hypotheses]), axis=0)
        self.assertGreater(union_maxs[1] - union_mins[1], blocker.maxs[1] - blocker.mins[1])

        center = next(item for item in hypotheses if item["viewpoint_side"] == 0.0)
        self.assertAlmostEqual(center["blocker_max_z"], float(blocker.maxs[2]))
        np.testing.assert_allclose(center["blocker_center"], blocker_center)
        overhead_z = max(center["blocker_max_z"] + 0.085, 0.215)
        self.assertGreater(overhead_z, blocker.maxs[2])

    def test_target_search_shadow_uses_rgbd_view_provenance(self):
        """Survey end posture must not rotate an already observed shadow.

        普查结束时机械臂停在哪里，不得改变已有 RGB-D 观测定义的阴影方向。
        """

        blocker = SimpleNamespace(
            name="clutter_00",
            mins=np.array([0.24, -0.02, 0.05]),
            maxs=np.array([0.28, 0.02, 0.15]),
        )
        reference_camera = np.array([0.19, 0.05, 0.22])
        scan = {
            "clutter": [blocker],
            "views": [
                {
                    "source_view_name": "home",
                    "clutter_names": ["clutter_00"],
                    "camera_position": reference_camera,
                }
            ],
        }

        first = target_search_hypotheses(scan, np.array([0.40, 0.20, 0.25]))
        second = target_search_hypotheses(scan, np.array([0.10, -0.25, 0.18]))

        self.assertEqual(len(first), 3)
        self.assertEqual(len(second), 3)
        for first_item, second_item in zip(first, second):
            np.testing.assert_allclose(first_item["center"], second_item["center"])
            np.testing.assert_allclose(
                first_item["away_direction"], second_item["away_direction"]
            )
            np.testing.assert_allclose(
                first_item["reference_camera_position"], reference_camera
            )
            self.assertEqual(first_item["reference_view_name"], "home")

    def test_target_search_shadow_keeps_current_camera_fallback(self):
        """Legacy scans without view records retain their original behavior.

        没有逐视角来源记录的旧扫描继续使用调用者提供的当前相机位置。
        """

        blocker = SimpleNamespace(
            name="clutter_00",
            mins=np.array([0.24, -0.02, 0.05]),
            maxs=np.array([0.28, 0.02, 0.15]),
        )
        camera = np.array([0.19, 0.05, 0.22])
        hypotheses = target_search_hypotheses({"clutter": [blocker]}, camera)

        self.assertEqual(len(hypotheses), 3)
        for item in hypotheses:
            np.testing.assert_allclose(item["reference_camera_position"], camera)
            self.assertEqual(item["reference_view_name"], "current_camera_fallback")


if __name__ == "__main__":
    unittest.main()
