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


if __name__ == "__main__":
    unittest.main()
