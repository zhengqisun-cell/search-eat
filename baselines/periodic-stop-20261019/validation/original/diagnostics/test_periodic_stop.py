"""CPU-only geometric and integration guards; no physical simulation steps."""
import ast
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from observation import Plane
from planning import PlaneGrid, PlatformScan

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parents[1]


def planner():
    p = PlatformScan()
    p.vertices = np.array([[0., 0., 0.], [.12, 0., 0.], [.12, .12, 0.], [0., .12, 0.]])
    p.plane = Plane(np.zeros(3), np.array([0., 0., 1.]))
    p.grid = PlaneGrid(p.vertices, p.plane.normal, resolution=.002)
    p._target_cells = np.zeros(len(p.grid.states), dtype=np.int8)
    p.phase, p.complete = 'next', True
    return p


class SearchStopTests(unittest.TestCase):
    def test_empty_exclusion_map_stops(self):
        self.assertEqual(planner().assess_target_search_stop()['status'], 'excluded')

    def test_uninitialized_or_incomplete_maps_do_not_stop(self):
        for key, value in [('grid', None), ('plane', None), ('vertices', []),
                           ('_target_cells', None), ('phase', 'boundary')]:
            p = planner(); setattr(p, key, value)
            with self.subTest(key=key):
                self.assertEqual(p.assess_target_search_stop()['status'], 'inconclusive')

    def test_target_evidence_always_blocks_absence(self):
        for key, value in [('target', object()), ('target_candidates', {7}),
                           ('target_held', True), ('_motion_world', object())]:
            p = planner(); setattr(p, key, value)
            with self.subTest(key=key):
                self.assertEqual(p.assess_target_search_stop()['status'], 'inconclusive')
        p = planner(); p._target_cells[0] = 1
        self.assertEqual(p.assess_target_search_stop()['reason'], 'positive_target_cell_present')

    def test_ambiguous_red_fragment_and_uncertain_entity_block_absence(self):
        for color, uncertain in [(np.array([1., 0., 0.]), False),
                                  (np.array([0., 1., 0.]), True),
                                  (np.array([np.nan, 0., 0.]), False)]:
            p = planner(); p.obstacles = [SimpleNamespace(color=color, uncertain=uncertain)]
            self.assertEqual(p.assess_target_search_stop()['status'], 'inconclusive')

    def test_known_non_target_entity_does_not_block(self):
        p = planner(); p.obstacles = [SimpleNamespace(color=np.array([0., 1., 0.]), uncertain=False)]
        self.assertEqual(p.assess_target_search_stop()['status'], 'excluded')

    def test_unknown_target_footprint_at_offsets_and_yaws_remains_possible(self):
        for yaw in (0., np.pi/8, np.pi/4):
            for offset in (0., .0007, .0019):
                p = planner()
                c, s = np.cos(yaw), np.sin(yaw)
                rotation = np.array([[c, -s], [s, c]])
                local = (p.grid.centers[:, :2] - [.06 + offset, .06 - offset]) @ rotation
                # Overapproximate every grid square touched by the real footprint.
                touched = np.all(abs(local) <= .009 + np.sqrt(2)*.002, axis=1)
                p._target_cells[touched] = -1
                with self.subTest(yaw=yaw, offset=offset):
                    self.assertEqual(p.assess_target_search_stop()['status'], 'possible')

    def test_large_unknown_area_split_into_thin_strips_is_excluded(self):
        p = planner()
        for x in (.02, .05, .08):
            p._target_cells[abs(p.grid.centers[:, 0] - x) < .0011] = -1
        self.assertGreater(p.grid.areas[p._target_cells < 0].sum(), .018**2)
        self.assertEqual(p.assess_target_search_stop()['status'], 'excluded')

    def test_margin_can_prevent_overconfident_exclusion(self):
        p = planner()
        xy = p.grid.centers[:, :2]
        p._target_cells[np.all(abs(xy - .06) < .0071, axis=1)] = -1
        result = p.assess_target_search_stop()
        self.assertEqual(result['dilation_cells'], 1)
        self.assertEqual(result['status'], 'possible')

    def test_invalid_grid_evidence_cannot_certify_absence(self):
        for invalid in ('duplicate_id', 'misplaced_corner', 'bad_state', 'nonorthogonal_axes'):
            p = planner()
            if invalid == 'duplicate_id': p.grid._lookup.flat[1] = p.grid._lookup.flat[0]
            elif invalid == 'misplaced_corner': p.grid.corners[0, 0, 0] += .02
            elif invalid == 'bad_state': p._target_cells[0] = 2
            else: p.grid.axes[0] *= 2
            with self.subTest(invalid=invalid):
                self.assertEqual(p.assess_target_search_stop()['status'], 'inconclusive')

    def test_assessment_does_not_mutate_either_map(self):
        p = planner(); p._target_cells[10] = -1
        before = p._target_cells.copy(), p.grid.states.copy(), p.grid.corners.copy()
        p.assess_target_search_stop()
        for a, b in zip(before, (p._target_cells, p.grid.states, p.grid.corners)):
            np.testing.assert_array_equal(a, b)

    def test_archived_absent_terminal_maps_pass_conservative_test(self):
        old = WORK/'experiments/symmetric-search-repeat3-20261014/results/symmetric-search-3'
        for name in ('repeat-01', 'repeat-02', 'repeat-03'):
            f = old/name/'test-01'
            with np.load(f/'target-map-checkpoints.npz', allow_pickle=False) as a, \
                 np.load(f/'recording.npz', allow_pickle=False) as b:
                p = planner()
                p._target_cells = a['final_target_states']
                p.grid = SimpleNamespace(_lookup=a['grid_lookup'], axes=b['grid_axes'],
                    origin=b['grid_origin'], corners=a['grid_corners'], areas=a['grid_areas'],
                    shape=tuple(a['grid_shape']), resolution=.002)
                with self.subTest(name=name):
                    self.assertEqual(p.assess_target_search_stop()['status'], 'excluded')

    def test_incomplete_surface_scan_can_request_a_shape_exit(self):
        p = planner(); p.complete = False; p.phase = 'surface'
        self.assertEqual(p.check_target_search_stop(2.)['status'], 'excluded')
        self.assertFalse(p.complete, 'Geometry alone does not certify safe task exit')
        self.assertEqual(p.surface_exit_reason, 'target_search_exhausted')

    def test_l_shape_and_ring_are_excluded_despite_large_bounds_and_area(self):
        for shape in ('l_shape', 'ring'):
            p = planner(); x, y = p.grid.centers[:, :2].T
            if shape == 'l_shape':
                mask = (((abs(x-.02) < .0021) & (y>.02) & (y<.10))
                        | ((abs(y-.02) < .0021) & (x>.02) & (x<.10)))
            else:
                radius = np.sqrt((x-.06)**2 + (y-.06)**2)
                mask = abs(radius-.04) < .0021
            p._target_cells[mask] = -1
            self.assertGreater(p.grid.areas[mask].sum(), .018**2)
            result = p.assess_target_search_stop()
            with self.subTest(shape=shape):
                self.assertEqual(result['status'], 'excluded')
                self.assertLess(result['inscribed_radius_upper_bound_m'], .009)

    def test_periodic_cadence_and_forced_safety_recheck(self):
        p = planner(); p.complete = False; p.phase = 'surface'
        with patch.object(p, 'assess_target_search_stop', wraps=p.assess_target_search_stop) as call:
            self.assertIsNotNone(p.check_target_search_stop(10.))
            self.assertIsNone(p.check_target_search_stop(10.1))
            self.assertIsNone(p.check_target_search_stop(10.99))
            self.assertIsNotNone(p.check_target_search_stop(11.))
            self.assertIsNotNone(p.check_target_search_stop(11., force=True))
            self.assertEqual(call.call_count, 3)

    def test_new_positive_evidence_cancels_a_pending_shape_exit(self):
        p = planner(); p.complete = False; p.phase = 'surface'
        p.check_target_search_stop(0.)
        p._target_cells[0] = 1
        self.assertEqual(p.check_target_search_stop(1.)['reason'], 'positive_target_cell_present')
        self.assertNotEqual(p._surface_exit_token, 'target_search_exhausted')
        self.assertFalse(p.complete)

    def test_original_current_pose_guard_is_still_required(self):
        from planning import MotionResult
        for status in (None, 'moving', 'blocked', 'unknown', 'collision', 'clear'):
            p = planner(); p.complete = False; p.phase = 'surface'; p._surface_time = 1.
            p.check_target_search_stop(1.)
            observation = SimpleNamespace(timestamp=1., camera_position=np.zeros(3))
            motion = None if status is None else MotionResult(status, np.zeros(3))
            decision = p.select_view((), observation, motion)
            with self.subTest(status=status):
                self.assertEqual(decision.status == 'complete', status == 'clear')
                self.assertEqual(p.complete, status == 'clear')

    def test_runtime_refreshes_before_committing_absence(self):
        import simulation
        for age, guard, good_plane, new_target, expected in [
            (0., 'clear', True, False, True),
            (.2, 'clear', True, False, False),
            (0., 'blocked', True, False, False),
            (0., 'unknown', True, False, False),
            (0., 'clear', False, False, False),
            (0., 'clear', True, True, False),
        ]:
            p = planner(); p.plan_grasp = Mock(return_value=None)
            def apply(seen):
                if new_target: p._target_cells[0] = 1
            p.apply_grid = Mock(side_effect=apply)
            p.remember_target_view = Mock()
            seen = SimpleNamespace(timestamp=1.-age, plane=Plane(np.array([0.,0.,0.02 if not good_plane else 0.]),np.array([0.,0.,1.])))
            observer = Mock(); observer.update.return_value=seen
            robot = SimpleNamespace(data=SimpleNamespace(time=1.), joints=np.zeros(6),camera_position=np.zeros(3),
                safety_stops=0, close=Mock(),assess_route=Mock(return_value=SimpleNamespace(status=guard,reason='unit')))
            robot._sample = Mock(side_effect=lambda callback, motion, **kw: callback(SimpleNamespace(), SimpleNamespace(joints=np.zeros(6))))
            scan = SimpleNamespace(status='complete',reason='unit',coverage=1.,simulation_time=1.,
                obstacles=[],safety_stops=0,prescan_views=[],boundary_views=[],surface_views=[])
            with patch.object(simulation,'PlatformScan',return_value=p),patch.object(simulation,'Observation',return_value=observer), \
                 patch.object(simulation,'Simulation',return_value=robot),patch.object(simulation,'continue_scan',return_value=scan):
                result = simulation.run_task(max_pushes=0)
            with self.subTest(age=age,guard=guard,plane=good_plane,new_target=new_target):
                self.assertEqual(result['status']=='target_search_exhausted',expected)
                if expected:
                    self.assertEqual(result['search_stop']['current_pose_safety_status'],'clear')
                    self.assertEqual(result['search_stop']['observation_age_seconds'],0.)
                robot.close.assert_called_once()
                p.plan_grasp.assert_not_called() if expected else None

    def test_original_execution_and_perception_are_unchanged(self):
        base = WORK/'experiments/gpu-push-candidates-20261006/runtime'
        candidate = ROOT/'workspace/gpu/runtime'
        self.assertEqual((base/'observation.py').read_bytes(),(candidate/'observation.py').read_bytes())
        for name in ('planning.py','simulation.py'):
            old,new=ast.parse((base/name).read_text()),ast.parse((candidate/name).read_text())
            classes=lambda tree:{c.name:{m.name:m for m in c.body if isinstance(m,ast.FunctionDef)} for c in tree.body if isinstance(c,ast.ClassDef)}
            oc,nc=classes(old),classes(new)
            for cls,methods in oc.items():
                for method,node in methods.items():
                    actual=deepcopy(nc[cls][method])
                    if name=='planning.py' and cls=='PlatformScan' and method=='_finish_surface':
                        for d in ast.walk(actual):
                            if isinstance(d,ast.Dict):
                                pairs=[(k,v) for k,v in zip(d.keys,d.values) if not isinstance(k,ast.Constant) or k.value!='target_search_exhausted']
                                d.keys=[k for k,v in pairs]; d.values=[v for k,v in pairs]
                    self.assertEqual(ast.dump(node),ast.dump(actual),f'{name}:{cls}.{method}')

    def test_real_scan_loop_requests_exit_before_scan_timeout(self):
        from dataclasses import replace
        import simulation
        from planning import MotionResult
        from observation import RouteEvidence
        from test_platform_scan import SurfaceBeliefTests
        fixture = SurfaceBeliefTests()
        p = fixture.closed_scan()
        p._periodic_search_stop_enabled = True
        cells = np.full(len(p.grid.states), -1, np.int32)
        targets = np.zeros(len(cells), np.int8)
        seen = replace(fixture.surface_observation(cells, timestamp=2.), target_cells=targets)
        observer = SimpleNamespace(update=Mock(return_value=seen), target_cells=targets,
            prescan_peak_keyframes=0, clear_prescan=Mock())
        robot = SimpleNamespace(data=SimpleNamespace(time=2.), joints=np.zeros(6),
            camera_position=seen.camera_position, safety_stops=0, moves=0,
            active_retrace=False, active_goal=None, route_checks={'horizontal':0},
            assess_route=Mock(return_value=RouteEvidence('clear')))
        robot._route_result = lambda receipt, **kw: MotionResult(receipt.status, seen.camera_position, joints=robot.joints)
        robot._sample = lambda callback, motion, **kw: callback(SimpleNamespace(timestamp=2.), motion)
        result = simulation.continue_scan(p, observer, robot)
        self.assertEqual(result.status, 'complete')
        self.assertEqual(result.surface_exit_reason, 'target_search_exhausted')
        self.assertEqual(result.simulation_time, 2.)
        self.assertEqual(result.moves, 0)
        robot.assess_route.assert_called_once()

    def test_approach_interruption_hands_off_before_any_push(self):
        import simulation
        from planning import MotionResult
        p = planner(); p._target_cells[:] = -1
        obstacle = SimpleNamespace(identifier=1, color=np.array([0.,1.,0.]), uncertain=False,
            minimum=np.array([.08,.08,0.]), maximum=np.array([.10,.10,.05]), height_known=True,
            possible_minimum=np.array([.08,.08,0.]), possible_maximum=np.array([.10,.10,.05]))
        p.obstacles=[obstacle]
        p.plan_grasp=Mock(return_value=None)
        p.plan_push=Mock(return_value=(object(),np.zeros(3),obstacle))
        p.prepare_push_prediction=Mock(return_value=True)
        p.push_search_report={'status':'completed'}
        p.push_evaluations=[{'status':'selected'}]
        p.remember_target_view=Mock()
        p.apply_grid=Mock(side_effect=lambda seen:p._target_cells.fill(0))
        observer=Mock()
        observer.update.side_effect=lambda frame,*args:SimpleNamespace(timestamp=frame.timestamp,plane=p.plane)
        robot=SimpleNamespace(data=SimpleNamespace(time=0.),joints=np.zeros(6),camera_position=np.zeros(3),
            safety_stops=0,close=Mock(),move_push=Mock(),
            assess_route=Mock(return_value=SimpleNamespace(status='clear',reason='unit')))
        robot._sample=lambda callback,motion,**kw:callback(SimpleNamespace(timestamp=robot.data.time),SimpleNamespace(joints=robot.joints))
        signals=[]
        def approach(pose,*,clearance,on_frame):
            robot.data.time=1.
            signals.append(on_frame(SimpleNamespace(timestamp=1.),MotionResult('moving',robot.camera_position,joints=robot.joints)))
            robot.data.time=1.251  # Mock the existing controller's completed hold; no physical steps.
            return MotionResult('interrupted',robot.camera_position,joints=robot.joints)
        robot.move_push_start=approach
        scan=SimpleNamespace(status='complete',reason='unit',coverage=1.,simulation_time=0.,obstacles=[],
            safety_stops=0,prescan_views=[],boundary_views=[],surface_views=[])
        with patch.object(simulation,'PlatformScan',return_value=p),patch.object(simulation,'Observation',return_value=observer), \
             patch.object(simulation,'Simulation',return_value=robot),patch.object(simulation,'continue_scan',return_value=scan):
            result=simulation.run_task()
        self.assertEqual(signals,['complete'])
        self.assertEqual(result['status'],'target_search_exhausted')
        self.assertEqual(result['pushes'],0)
        self.assertEqual(result['search_stop']['observation_age_seconds'],0.)
        robot.move_push.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
