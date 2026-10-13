"""复用既有实际场景；审计两张栅格图的隔离和目标搜索图的永久确认规则。"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

HERE = Path('/home/zhengqi-sun/Documents/Codex/2026-09-29/new-chat/experiments/grasp-stage-20261003/target-search-map-20261004')
VARIANT = Path(__file__).resolve().parent / "candidate"
sys.path.insert(0, str(VARIANT))
import simulation, test_platform_scan
sys.path[:0] = [str(HERE.parent / 'broad-planning-20261004'), str(HERE.parent)]
import full_trial
import run_trial
from planning import _planning_cpus
run_trial.CODE = VARIANT
sys.path.insert(0, str(VARIANT))


def counts(cells):
    return {name: int(np.count_nonzero(cells == value)) for name, value in
            (('unobserved', -1), ('absent', 0), ('present', 1))}


def main(args):
    cpus = _planning_cpus(args.cpu_limit)
    os.sched_setaffinity(0, set(cpus))
    runtime = run_trial.runtime
    original_observer, original_planner, original_task = runtime.Observation, runtime.PlatformScan, runtime.run_task
    original_robot = runtime.Simulation
    audit = {'case': args.case, 'maximum_cpu_cores': args.cpu_limit, 'allowed_cpus': cpus,
             'terminal_rewrites': 0, 'old_grid_mutations_from_target_updates': 0,
             'snapshots_share_owner_storage': 0, 'owners': {}, 'events': [],
             'geometry_truth_used_for_planning': False}
    previous, owner = {}, {'planner': None, 'stage': 'scan'}
    checkpoints, old_checkpoints = [], []
    audit['approach_samples'], audit['approach_receipts'] = [], []
    audit['push_start_checks'] = []

    class TrialRetryLimit(Exception):
        pass

    class Robot(original_robot):
        def move_push(self, pose, end, selected, *, clearance, on_step=None, on_start=None):
            # 保留旧快照的测试入口；启动审计只应用于支持通知的当前执行器。
            if "on_start" not in inspect.signature(original_robot.move_push).parameters:
                return super().move_push(pose, end, selected, clearance=clearance, on_step=on_step)
            planner = owner['planner']
            original_grid = planner.grid.states.copy()
            original_boxes = [(item.possible_minimum.copy(), item.possible_maximum.copy(), item.uncertain)
                              for item in planner.obstacles]
            receipt = dict(time=float(self.data.time), selected_id=selected.identifier,
                target_id_before_push=None if planner.target is None else planner.target.identifier,
                forecast_ids=sorted(planner._push_forecast[1].minimums) if planner._push_forecast is not None else [],
                checks=0, start_notifications=0, preflight_state_mutations=0)
            audit['push_start_checks'].append(receipt)
            def unchanged():
                return (np.array_equal(original_grid, planner.grid.states)
                    and len(original_boxes) == len(planner.obstacles)
                    and all(np.array_equal(low, item.possible_minimum)
                            and np.array_equal(high, item.possible_maximum) and uncertain == item.uncertain
                            for item, (low, high, uncertain) in zip(planner.obstacles, original_boxes)))
            def checked_clearance(*args, **kwargs):
                receipt['checks'] += 1
                receipt['preflight_state_mutations'] += int(not unchanged() or planner._motion_world is not None)
                return clearance(*args, **kwargs)
            def checked_start(live):
                assert receipt['checks'] > 0 and unchanged() and planner._motion_world is None
                receipt['start_notifications'] += 1
                receipt['start_time'] = float(live.data.time)
                if on_start is not None:
                    on_start(live)
                receipt['invalidated_at_start'] = int(np.count_nonzero(original_grid != planner.grid.states))
            result = super().move_push(pose, end, selected, clearance=checked_clearance,
                                      on_start=checked_start, on_step=on_step)
            receipt['status'] = result.status
            receipt['reason'] = result.reason
            receipt['zero_motion_belief_unchanged'] = unchanged() if not receipt['start_notifications'] else None
            run_trial.save(args.output / 'push-start-audit.json', audit['push_start_checks'])
            return result
        def move_push_start(self, pose, *, clearance, on_frame=None):
            attempt = len(audit['approach_receipts']) + 1
            previous_motion_observer = self._motion_observer
            peak = np.zeros(6)
            checked_steps, exceeded_steps = 0, 0
            def checked_step(live):
                nonlocal checked_steps, exceeded_steps
                if live.active_goal is not None and live._joint_reference is not None:
                    errors = abs(live.joints - live._joint_reference)
                    np.maximum(peak, errors, out=peak)
                    checked_steps += 1
                    exceeded_steps += int(np.any(errors > live.push_tracking_error))
                if previous_motion_observer is not None:
                    previous_motion_observer(live)
            def checked_frame(frame, motion):
                signal = on_frame(frame, motion)
                reference = self._joint_reference.copy()
                actual = self.joints
                fraction = abs(actual - reference) / self.push_tracking_error
                audit['approach_samples'].append({
                    'attempt': attempt, 'time': float(self.data.time),
                    'reference': reference.tolist(), 'actual': actual.tolist(),
                    'error_degrees': np.rad2deg(actual - reference).tolist(),
                    'allowed_degrees': np.rad2deg(self.push_tracking_error).tolist(),
                    'maximum_error_fraction': float(np.max(fraction)),
                    'exceeded_joints': np.flatnonzero(fraction > 1.).tolist(),
                    'reference_guard_margin_m': float(clearance(reference, motion=np.zeros(6),
                                                       tracking_error=self.push_tracking_error))})
                return signal
            self._motion_observer = checked_step
            try:
                result = super().move_push_start(pose, clearance=clearance,
                    on_frame=checked_frame if on_frame is not None else None)
            finally:
                self._motion_observer = previous_motion_observer
            audit['approach_receipts'].append({'attempt': attempt, 'status': result.status,
                'reason': result.reason, 'time': float(self.data.time),
                'checked_physics_steps': checked_steps, 'exceeded_physics_steps': exceeded_steps,
                'peak_error_degrees': np.rad2deg(peak).tolist(),
                'maximum_error_fraction': float(np.max(peak / self.push_tracking_error))})
            run_trial.save(args.output / 'approach-audit.json', {
                'samples': audit['approach_samples'], 'receipts': audit['approach_receipts'],
                'input_is_robot_proprioception_and_camera_belief': True})
            print(json.dumps({'approach_receipt': audit['approach_receipts'][-1]}, ensure_ascii=False), flush=True)
            return result

    def check(name, snapshot, private, grid, old_before):
        if snapshot is None:
            return
        if old_before is not None and not np.array_equal(old_before, grid.states):
            audit['old_grid_mutations_from_target_updates'] += 1
            raise AssertionError('目标图更新修改了原占用图')
        if np.shares_memory(snapshot, private) or snapshot.flags.writeable:
            audit['snapshots_share_owner_storage'] += 1
            raise AssertionError('目标图公开快照必须独立且只读')
        before = previous.get(name)
        if before is not None and np.any((before >= 0) & (before != snapshot)):
            audit['terminal_rewrites'] += 1
            raise AssertionError('目标图已经确认的格被改写')
        newly_known = int(np.count_nonzero((snapshot >= 0) &
                         (True if before is None else before < 0)))
        record = audit['owners'].setdefault(name, {'updates': 0, 'confirmed_transitions': 0,
                                                  'initial_counts': counts(snapshot), 'trace': []})
        record['updates'] += 1
        record['confirmed_transitions'] += newly_known
        record['final_counts'] = counts(snapshot)
        if newly_known or before is None:
            record['trace'].append({'stage': owner['stage'], 'update': record['updates'],
                                    'newly_known': newly_known, **counts(snapshot)})
        previous[name] = snapshot.copy()

    class Observer(original_observer):
        def fill_target_grid(self, grid, obstacles, cells=None):
            old = grid.states.copy()
            snapshot = super().fill_target_grid(grid, obstacles, cells)
            check('observation', snapshot, self._target_cells, grid, old)
            return snapshot

    class Planner(original_planner):
        def __init__(self, *values, **kwargs):
            super().__init__(*values, **kwargs)
            owner['planner'] = self

        def apply_target_grid(self, cells):
            old = None if self.grid is None else self.grid.states.copy()
            confirmed = super().apply_target_grid(cells)
            if cells is not None:
                check('planning_mirror', self.target_cells, self._target_cells, self.grid, old)
            return confirmed

        def plan_push(self, *values, **kwargs):
            kwargs["cpu_limit"] = args.cpu_limit
            command = super().plan_push(*values, **kwargs)
            index = getattr(self, '_test_push_round', 0) + 1
            self._test_push_round = index
            run_trial.save(args.output / f'push-evaluations-{index:02}.json', self.push_evaluations)
            return command

    def task(*values, **kwargs):
        event = kwargs.get('on_event')
        finished = {}
        paused = 0
        def checked_event(stage, payload):
            nonlocal paused
            if stage == 'finished':
                finished['report'] = payload['result']
            owner['stage'] = stage
            planner = owner['planner']
            if planner is not None and planner.grid is not None and planner.target_cells is not None:
                snapshot = planner.target_cells
                audit['events'].append({'stage': stage, 'checkpoint': len(checkpoints),
                                        'search_coverage': planner.search_coverage,
                                        'occupancy_coverage': planner.coverage, **counts(snapshot)})
                checkpoints.append(snapshot)
                old_checkpoints.append(planner.grid.states.copy())
            if event is not None:
                event(stage, payload)
            if stage == 'assess' and payload.get('reason'):
                paused += 1
                if paused >= 8:
                    raise TrialRetryLimit
        kwargs['on_event'] = checked_event
        try:
            return original_task(*values, **kwargs)
        except TrialRetryLimit:
            report = finished['report']
            report.update(status='test_retry_limit', reason='本次试验达到八次接近暂停上限；任务仍未完成',
                          test_only_approach_retry_limit=8)
            audit['test_only_retry_limit_reached'] = True
            return report
        except Exception as error:
            if 'report' not in finished:
                raise
            (args.output / 'runtime-error.txt').write_text(traceback.format_exc())
            report = finished['report']
            report.update(status='runtime_exception', reason=f'{type(error).__name__}: {error}',
                          test_archived_runtime_exception=True)
            return report

    runtime.Observation, runtime.PlatformScan, runtime.run_task = Observer, Planner, task
    runtime.Simulation = Robot
    run_trial.scene = full_trial.scene
    try:
        run_trial.capture(args.case, args.output)
        result_path = args.output / 'result.json'
        result = json.loads(result_path.read_text())
        result['continuous_approach_tracking_passed'] = all(
            row['exceeded_physics_steps'] == 0 for row in audit['approach_receipts'])
        result['passed'] = result['strict_task_success'] = bool(
            result['strict_task_success'] and result['continuous_approach_tracking_passed'])
        run_trial.save(result_path, result)
    finally:
        runtime.Observation, runtime.PlatformScan, runtime.run_task = original_observer, original_planner, original_task
        runtime.Simulation = original_robot
        if args.output.exists():
            planner = owner['planner']
            if planner is not None and planner.grid is not None:
                grid = planner.grid
                np.savez_compressed(args.output / 'target-map-checkpoints.npz',
                    target_states=np.asarray(checkpoints, dtype=np.int8),
                    occupancy_states=np.asarray(old_checkpoints, dtype=np.int16),
                    final_target_states=planner.target_cells,
                    final_occupancy_states=grid.states,
                    grid_centers=grid.centers, grid_corners=grid.corners, grid_areas=grid.areas,
                    grid_lookup=grid._lookup, grid_shape=grid.shape)
            audit['passed'] = not any(audit[key] for key in ('terminal_rewrites',
                       'old_grid_mutations_from_target_updates', 'snapshots_share_owner_storage'))
            audit['source_sha256'] = {name: hashlib.sha256((run_trial.CODE / name).read_bytes()).hexdigest()
                        for name in ('observation.py', 'planning.py', 'simulation.py', 'belief_motion.py', 'test_platform_scan.py')}
            run_trial.save(args.output / 'target-map-audit.json', audit)
            run_trial.save(args.output / 'setup.json', {
                'case': args.case, 'obstacle_xy_m': full_trial.POSITIONS[:1] if args.case == 'single'
                       else full_trial.POSITIONS if args.case.startswith('three') else [],
                'target_xy_m': (.285, -.080) if args.case != 'near' else (.23, 0.),
                'geometry_changes_only': True, 'maximum_task_cpu_cores': args.cpu_limit,
                'target_visibility_audit_is_not_planner_input': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu-limit', type=int, choices=(6, 12), default=12)
    parser.add_argument('--case', choices=('near', 'single', 'three', 'three-high'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
