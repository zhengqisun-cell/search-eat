"""Tests for observation-limited grasp success requirements.

Inputs:
    Synthetic target point clouds only.

Outputs:
    Verifies that lift acceptance scales with observed target height while
    retaining a safety floor and the legacy upper cap. No MuJoCo process runs.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


CORE_DIR = Path(__file__).resolve().parents[1] / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

import config as cfg
from evaluate_grasp_shapes import required_lift_distance


class RequiredLiftDistanceTests(unittest.TestCase):
    def test_missing_cloud_uses_legacy_cap(self) -> None:
        required, height = required_lift_distance(None)
        self.assertEqual(required, cfg.SUCCESS_MIN_LIFT)
        self.assertIsNone(height)

    def test_cube_cloud_uses_observed_height_plus_clearance(self) -> None:
        z = np.linspace(0.05, 0.075, 101)
        points = np.column_stack((np.zeros_like(z), np.zeros_like(z), z))
        required, height = required_lift_distance(points)
        self.assertIsNotNone(height)
        self.assertGreaterEqual(required, cfg.SUCCESS_MIN_LIFT_FLOOR)
        self.assertLess(required, cfg.SUCCESS_MIN_LIFT)

    def test_tall_target_keeps_legacy_cap(self) -> None:
        z = np.linspace(0.05, 0.15, 101)
        points = np.column_stack((np.zeros_like(z), np.zeros_like(z), z))
        required, _ = required_lift_distance(points)
        self.assertEqual(required, cfg.SUCCESS_MIN_LIFT)


if __name__ == "__main__":
    unittest.main()
