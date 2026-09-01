"""Tests for the shared deterministic joint-route planner.

Inputs / 输入:
    Synthetic joint limits, starts/goals, and edge predicates.

Outputs / 输出:
    Assertions that direct, detour, multi-goal, and exhausted searches preserve
    the planner contract without requiring MuJoCo scene truth.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


CORE_DIR = Path(__file__).resolve().parents[1] / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

import constrained_joint_planner


def _model() -> SimpleNamespace:
    """Return six bounded synthetic joints. / 返回六个有界合成关节。"""

    return SimpleNamespace(jnt_range=np.tile(np.array([[-1.0, 1.0]]), (6, 1)))


class ConstrainedJointPlannerTests(unittest.TestCase):
    """Verify route-search behavior independently from perception and control."""

    def test_selects_shortest_safe_direct_goal(self):
        start = np.zeros(6)
        blocked_goal = np.array([0.7, 0.0, 0.0, 0.0, 0.0, 0.0])
        safe_goal = np.array([0.2, 0.1, 0.0, 0.0, 0.0, 0.0])

        def edge_is_safe(_start, goal):
            return not np.allclose(goal, blocked_goal)

        result = constrained_joint_planner.plan_bounded_joint_route(
            _model(),
            start,
            (blocked_goal, safe_goal),
            edge_is_safe,
        )

        self.assertIsNotNone(result)
        self.assertTrue(result.direct)
        self.assertEqual(result.goal_index, 1)
        np.testing.assert_allclose(result.qposes[-1], safe_goal)

    def test_finds_deterministic_detour_around_joint_space_barrier(self):
        start = np.array([-0.8, 0.0, 0.0, 0.0, 0.0, 0.0])
        goal = np.array([0.8, 0.0, 0.0, 0.0, 0.0, 0.0])

        def edge_is_safe(edge_start, edge_goal):
            for fraction in np.linspace(0.0, 1.0, 31):
                q = edge_start + (edge_goal - edge_start) * fraction
                if abs(float(q[0])) < 0.16 and abs(float(q[1])) < 0.24:
                    return False
            return True

        first = constrained_joint_planner.plan_bounded_joint_route(
            _model(), start, (goal,), edge_is_safe, max_nodes=240, max_step=0.20
        )
        second = constrained_joint_planner.plan_bounded_joint_route(
            _model(), start, (goal,), edge_is_safe, max_nodes=240, max_step=0.20
        )

        self.assertIsNotNone(first)
        self.assertFalse(first.direct)
        self.assertGreater(len(first.qposes), 2)
        self.assertTrue(
            all(
                edge_is_safe(a, b)
                for a, b in zip(first.qposes, first.qposes[1:])
            )
        )
        self.assertEqual(len(first.qposes), len(second.qposes))
        for first_q, second_q in zip(first.qposes, second.qposes):
            np.testing.assert_allclose(first_q, second_q)

    def test_returns_none_when_every_edge_is_blocked(self):
        result = constrained_joint_planner.plan_bounded_joint_route(
            _model(),
            np.zeros(6),
            (np.ones(6) * 0.5,),
            lambda _start, _goal: False,
            max_nodes=20,
        )

        self.assertIsNone(result)

    def test_direct_only_gives_every_goal_one_check_without_detour_search(self):
        """A late direct goal must not starve behind early blocked goals.

        后面的直达目标必须在前面候选尚未开始绕行时获得检查。
        """

        start = np.zeros(6)
        goals = tuple(
            np.array([0.1 + index * 0.01, 0.0, 0.0, 0.0, 0.0, 0.0])
            for index in range(36)
        )
        checked: list[float] = []

        def edge_is_safe(_start, goal):
            checked.append(float(goal[0]))
            return np.allclose(goal, goals[-1])

        result = constrained_joint_planner.plan_bounded_joint_route(
            _model(),
            start,
            goals,
            edge_is_safe,
            max_nodes=2,
            direct_only=True,
        )

        self.assertIsNotNone(result)
        self.assertTrue(result.direct)
        self.assertEqual(result.goal_index, 35)
        self.assertEqual(len(checked), 36)

    def test_direct_only_does_not_expand_a_detour(self):
        start = np.zeros(6)
        goal = np.ones(6) * 0.5
        checked = 0

        def edge_is_safe(_start, _goal):
            nonlocal checked
            checked += 1
            return False

        result = constrained_joint_planner.plan_bounded_joint_route(
            _model(),
            start,
            (goal,),
            edge_is_safe,
            max_nodes=200,
            direct_only=True,
        )

        self.assertIsNone(result)
        self.assertEqual(checked, 1)


if __name__ == "__main__":
    unittest.main()
