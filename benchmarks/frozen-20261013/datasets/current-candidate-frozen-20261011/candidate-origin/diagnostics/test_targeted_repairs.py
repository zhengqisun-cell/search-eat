"""针对剩余退化的测试；仅合成信念与冻结观测，不使用环境真值规划。"""
import ast
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT.parent / 'regression7-minimal-fix-20261010'
RUNTIME = ROOT / 'workspace/gpu/runtime'
sys.path[:0] = [str(RUNTIME), str(ROOT / 'workspace/gpu')]
from belief_motion import BeliefGeometryConflict, BeliefMotion, PredictedObstacle
from planning import ObstacleBelief, TargetBelief, belief_bounds
import test_platform_scan as fixtures


class TargetedRepairs(unittest.TestCase):
    def blue_fixture(self):
        path = PREVIOUS / 'results/two-high-20/random-07-blue/test-01/timeline.json'
        row = min(json.loads(path.read_text()), key=lambda row: abs(row['time'] - 39.7))
        blue = next(v for v in row['obstacles'] if v['id'] == 1)
        item = ObstacleBelief(1, *(np.asarray(blue[key]) for key in
            ('minimum', 'maximum', 'possible_minimum', 'possible_maximum', 'color')),
            blue['height_known'], row['time'])
        return np.asarray(row['vertices']), item

    def world(self, vertices, items, target=None):
        with patch.object(mujoco, 'mj_step', side_effect=AssertionError('静态构造不能推进物理')):
            return BeliefMotion(vertices, items, np.zeros(6), 0., target=target, arm_motion='ideal')

    def test_shadow_extent_is_uncertainty_and_not_solid_width(self):
        vertices, item = self.blue_fixture()
        original = deepcopy(item)
        world = self.world(vertices, [item])
        state = world.state()[1]
        np.testing.assert_allclose(state.half_size[:2] * 2, item.maximum[:2] - item.minimum[:2])
        self.assertAlmostEqual(state.half_size[0] * 2000, 46.00103929193089)
        low, high = belief_bounds(state)
        self.assertTrue(np.all(low <= original.possible_minimum + 1e-12))
        self.assertTrue(np.all(high >= original.possible_maximum - 1e-12))
        self.assertGreater(world.initial_error[1][1][0], .015)
        np.testing.assert_array_equal(item.possible_maximum, original.possible_maximum)

    def test_shadow_overlap_does_not_require_a_target_size_change(self):
        vertices, blue = self.blue_fixture()
        target = TargetBelief(3, np.array([.173197, .08158, .034]), np.eye(3),
                             .018, .0003, 0., np.full(3, .0003))
        a, b = target.center - .009, target.center + .009
        item = ObstacleBelief(3, a.copy(), b.copy(), a - target.error_xyz,
                             b + target.error_xyz, np.array([1., 0., 0.]), True, 0.)
        world = self.world(vertices, [blue, item], target)
        np.testing.assert_allclose(world.half[3], [.009, .009, .009])
        self.assertAlmostEqual(world.state()[3].center[0], target.center[0])
        low, high = belief_bounds(world.state()[1])
        self.assertGreater(high[0], target.center[0] - .009)
        self.assertTrue(np.all(low <= blue.possible_minimum + 1e-12))

    def test_actual_nominal_overlap_still_rejects_model(self):
        vertices, blue = self.blue_fixture()
        target = TargetBelief(3, np.array([.158, .08158, .034]), np.eye(3),
                             .018, .0003, 0., np.full(3, .0003))
        a, b = target.center - .009, target.center + .009
        item = ObstacleBelief(3, a, b, a - target.error_xyz, b + target.error_xyz,
                             np.array([1., 0., 0.]), True, 0.)
        with self.assertRaises(BeliefGeometryConflict):
            self.world(vertices, [blue, item], target)

    def test_thin_side_and_unknown_height_keep_conservative_model(self):
        vertices, blue = self.blue_fixture()
        for item in [replace(blue, maximum=blue.minimum + [.001, .080, .138]),
                     replace(blue, height_known=False)]:
            world = self.world(vertices, [item])
            np.testing.assert_allclose(world.half[1][:2] * 2,
                                       item.possible_maximum[:2] - item.possible_minimum[:2])

    def test_saved_shape_and_partial_correction_cannot_shrink_shape(self):
        vertices, blue = self.blue_fixture()
        known = (np.array([.138197, .08158, .095]), np.eye(3), np.array([.023, .040, .070]))
        item = replace(blue, motion_pose=known)
        world = self.world(vertices, [item])
        world.correct(1, [.132, .076, .028], [.137, .080, .055])
        np.testing.assert_array_equal(world.half[1], known[2])

    def test_unseen_footprint_margin_survives_object_rotation(self):
        vertices, blue = self.blue_fixture()
        world = self.world(vertices, [blue])
        hidden_x = world.initial_error[1][1][0]
        address = world.model.jnt_qposadr[world._joint_ids[1]]
        world.data.qpos[address + 3] = np.pi / 2
        mujoco.mj_forward(world.model, world.data)
        state = world.state()[1]
        low, high = belief_bounds(state)
        self.assertGreaterEqual(high[1] - state.maximum[1], hidden_x)

    def test_localization_uses_predicted_envelope_not_commanded_shift(self):
        scan, metadata = fixtures.PlanningNeedTests().fixture()
        low, high = np.array([-.012, -.034, 0.]), np.array([.012, -.022, .05])
        blocker = ObstacleBelief(1, low, high, low.copy(), high.copy(), np.array([0., 1., 0.]), True, 0.)
        scan.obstacles.append(blocker)
        view = fixtures.view_candidate('front', [0., -.06, .009], scan.target.center, kind='target')
        need = scan.current_need
        self.assertGreater(scan.predict_localization_push_gain(blocker, [1., 0., 0.], .05,
                           [view], metadata, need), 0.)
        state = PredictedObstacle((blocker.minimum + blocker.maximum) / 2, np.eye(3),
            (blocker.maximum - blocker.minimum) / 2, blocker.minimum.copy(), blocker.maximum.copy(),
            blocker.possible_minimum.copy(), blocker.possible_maximum.copy(),
            blocker.minimum.copy(), blocker.maximum.copy())
        before = deepcopy(scan.obstacles)
        self.assertEqual(scan.predict_localization_push_gain(blocker, [1., 0., 0.], .05,
                         [view], metadata, need, prediction={1: state}), 0.)
        for old, new in zip(before, scan.obstacles):
            np.testing.assert_array_equal(old.possible_minimum, new.possible_minimum)

    def test_deep_result_without_localization_gain_cannot_be_selected(self):
        scan, selected, robot = fixtures.PushGainTests().search_fixture()
        scan.target = TargetBelief(3, np.array([.02, .05, .009]), np.eye(3),
                                  .018, .007, 0., np.array([.007, .0003, .0003]))
        scan.target_candidates = {3}
        scan.apply_target_grid(np.zeros(len(scan.grid.states), dtype=np.int8))
        def gain(item, direction, distance, views, seen, need, *, prediction=None):
            return .006 if prediction is None and direction[0] > 0 else 0.
        scan.predict_localization_push_gain = gain
        original = __import__('planning')._push_job
        def job(snapshot, data, robot=None):
            answer = original(snapshot, data, robot)
            if answer['status'] == 'qualified':
                answer['forecast'] = (None, SimpleNamespace(final={}), None, answer['path'])
            return answer
        with patch('planning._push_job', side_effect=job):
            result = scan.plan_push(1, robot, gap=.003, views=[object()], observation=object())
        self.assertIsNone(result)
        self.assertFalse(scan.push_search_report['has_solution'])
        entries = [v for v in scan.push_evaluations if 'estimated_localization_gain_m' in v]
        self.assertTrue(entries)
        self.assertTrue(all(v['status'] == 'no_localization_improvement' for v in entries))

    def test_nominal_target_box_cannot_add_measurement_evidence(self):
        scan, metadata = fixtures.PlanningNeedTests().fixture()
        target, item = scan.target, scan.obstacles[0]
        mask = np.zeros((6, 4), bool)
        mask[2, 0] = True  # 实际只能补到一个角点；完整模型不能冒充其他角点已测。
        scan._visible_points = lambda *args, **kwargs: mask.copy()
        view = fixtures.view_candidate('front', [0., -.06, .009], target.center, kind='target')
        a, b = target.center - .009, target.center + .009
        state = PredictedObstacle(target.center, np.eye(3), np.full(3, .009), a, b,
            a - target.error_xyz, b + target.error_xyz, a, b)
        result = scan.predict_localization_push_gain(item, [1., 0., 0.], 0., [view], metadata,
            scan.current_need, prediction={target.identifier: state})
        self.assertEqual(result, 0.)

    def test_predicted_model_cache_includes_measured_shape(self):
        scan, _ = fixtures.PlanningNeedTests().fixture()
        before = scan._push_prediction_context()
        scan.obstacles[0].maximum[0] += .001
        self.assertNotEqual(scan._push_prediction_context(), before)

    def test_effective_push_distance_uses_nominal_initial_center(self):
        import planning
        scan, selected, robot = fixtures.PushGainTests().search_fixture()
        direction = np.array([1., 0., 0.])
        pose = robot._push_start_candidates(selected, direction, .003, scan.vertices, scan.obstacles)[0][1]
        center = (selected.minimum + selected.maximum) / 2 - [.003, 0., 0.]
        motion = SimpleNamespace(initial={selected.identifier: SimpleNamespace(center=center)},
                                 final={selected.identifier: SimpleNamespace(center=center + .004 * direction)})
        def clear(*args):
            scan._push_forecast = (None, motion, None, None)
            return True
        scan.push_path_clear = clear
        snapshot = dict(vertices=scan.vertices, plane=scan.plane, obstacles=scan.obstacles, target=None,
            config=scan.config, weights=scan.push_weights, unknown_limit=scan.push_unknown_limit,
            local_planner=scan, grasp_clear=False)
        answer = planning._push_job(snapshot, dict(kind='check', branch=0, obstacle_index=0,
            pose=pose, distance=.004, deadline=time.monotonic() + 60), robot)
        self.assertEqual(answer['status'], 'qualified')
        self.assertAlmostEqual(answer['predicted_motion_m'], .004)

    def test_safety_execution_and_acceptance_functions_unchanged(self):
        paths = ['simulation.py', 'planning.py']
        names = {'_start_pose_clearance', 'assess_route', 'assess_remaining_route',
                 'move_folded', 'retract_push', 'move_push', 'move_grasp', 'grasp_contact_bounds',
                 'check_grasp_route', 'push_path_clear', 'check_push_route', '_grasp_path_clear',
                 '_grasp_close_path', 'need_progress', 'target_confirmed'}
        found = set()
        for name in paths:
            def functions(path):
                return {n.name: ast.dump(n, include_attributes=False) for n in ast.walk(ast.parse(path.read_text()))
                        if isinstance(n, ast.FunctionDef) and n.name in names}
            old = functions(PREVIOUS / 'workspace/gpu/runtime' / name)
            new = functions(RUNTIME / name)
            self.assertEqual(old, new)
            found.update(old)
        self.assertGreaterEqual(len(found), 14)
        self.assertEqual((PREVIOUS / 'workspace/gpu/runtime/simulation.py').read_bytes(),
                         (RUNTIME / 'simulation.py').read_bytes())


if __name__ == '__main__':
    unittest.main()
