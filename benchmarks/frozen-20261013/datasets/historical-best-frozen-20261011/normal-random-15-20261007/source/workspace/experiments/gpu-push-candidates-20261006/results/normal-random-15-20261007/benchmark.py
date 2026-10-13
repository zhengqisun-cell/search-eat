"""普通高度三障碍的固定布局矩阵；只改变测试位置，不改变运行算法。"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / 'results/return-route-fallback-20261006/run_variant.py'
NAMES = ('blue', 'orange', 'green')
BASE_POSITIONS = ((.250, -.080), (.170, .055), (.130, .135))
OFFSETS = ((.035, 0.), (.035, 0.), (.034, .012))
POSITION_TOLERANCE_M = .001


def save(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def fixture():
    spec = importlib.util.spec_from_file_location('random_normal_fixture', PREVIOUS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def place(spec, layout, target_name):
    for body in spec.worldbody.bodies:
        if body.name.startswith('obstacle_'):
            body.pos[:2] = layout['obstacle_xy_m'][int(body.name.rsplit('_', 1)[1])]
        elif body.name == 'target':
            body.pos[:2] = layout['target_xy_m'][target_name]
    return spec


def source_files():
    files = [p for p in (ROOT / 'runtime').rglob('*')
             if p.is_file() and '__pycache__' not in p.parts]
    files += [ROOT / 'run_gpu.py', PREVIOUS, Path(__file__).resolve()]
    historical = ROOT.parents[1] / 'experiments/grasp-stage-20261003'
    files += [historical / name for name in (
        'run_trial.py', 'broad-planning-20261004/full_trial.py',
        'arm-motion-switch-20261005/run_mode_trial.py',
        'planning-fixes-20261004/approach-control-20261005/run_control_trial.py')]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def sources_unchanged():
    expected = json.loads((HERE / 'request.json').read_text())['source_sha256']
    return all(Path(p).is_file() and hashlib.sha256(Path(p).read_bytes()).hexdigest() == h
               for p, h in expected.items())


def prepare():
    import mujoco
    import numpy as np
    module = fixture()
    harness = module.harness()
    original = harness.trial.full_trial.scene
    base = original('three')
    model = base.compile()
    platform = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'platform')
    bounds = np.array([model.geom_pos[platform, :2] - model.geom_size[platform, :2],
                       model.geom_pos[platform, :2] + model.geom_size[platform, :2]])
    half = np.array([model.geom_size[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                                    f'obstacle_{i}_col'), :2] for i in range(3)])
    heights = [float(model.geom_size[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                                     f'obstacle_{i}_col'), 2] * 2000) for i in range(3)]
    np.testing.assert_allclose(heights, [70., 54., 54.], rtol=0., atol=1e-10)

    def physically_valid(positions):
        targets = positions + np.array(OFFSETS)
        for target in targets:
            centers = np.vstack([positions, target])
            sizes = np.vstack([half, [.009, .009]])
            if np.any(centers - sizes < bounds[0]) or np.any(centers + sizes > bounds[1]):
                return False
            for i in range(4):
                for j in range(i):
                    if np.all(np.abs(centers[i] - centers[j]) < sizes[i] + sizes[j] + .0001):
                        return False
        return True

    layouts = []
    for index in range(5):
        seed = None if index == 0 else 2026100700 + index
        rng = np.random.default_rng(seed)
        attempts = 0
        while True:
            attempts += 1
            positions = np.array(BASE_POSITIONS)
            if index:
                angles = rng.uniform(0., 2 * np.pi, 3)
                radii = .020 * np.sqrt(rng.uniform(0., 1., 3))
                positions += np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
            if physically_valid(positions):
                break
            if attempts >= 10000 or not index:
                raise RuntimeError('无法生成物理有效的测试布局')
        layout = dict(layout='original' if not index else f'random-{index}', scene_seed=seed,
                      generation_attempts=attempts, obstacle_names=list(NAMES),
                      obstacle_xy_m=positions.tolist(),
                      displacement_mm=((positions - BASE_POSITIONS) * 1000).tolist(),
                      target_xy_m={name: (positions[i] + OFFSETS[i]).tolist()
                                   for i, name in enumerate(NAMES)})
        layouts.append(layout)
    validations, signature = [], None
    from simulation import Simulation
    for layout in layouts:
        for name in NAMES:
            spec = place(original('three'), layout, name)
            compiled = spec.compile()
            positions = compiled.body_pos.copy()
            for body_name in ('obstacle_0', 'obstacle_1', 'obstacle_2', 'target'):
                body = mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_BODY, body_name)
                positions[body, :2] = model.body_pos[body, :2]
            arrays = [positions, compiled.geom_pos, compiled.geom_size, compiled.geom_rgba,
                      compiled.body_mass, compiled.geom_friction, compiled.jnt_type,
                      compiled.jnt_axis, compiled.qpos0[:6], compiled.dof_armature]
            if signature is None:
                signature = [a.copy() for a in arrays]
            else:
                for first, current in zip(signature, arrays):
                    np.testing.assert_array_equal(first, current)
            robot = Simulation(spec, arm_motion='ideal')
            try:
                contacts = []
                for c in robot.data.contact:
                    names = [mujoco.mj_id2name(robot.model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or ''
                             for g in (c.geom1, c.geom2)]
                    environment = [n.startswith('obstacle_') or n == 'target_col' for n in names]
                    if c.dist < -1e-7 and any(environment) and 'platform' not in names:
                        contacts.append(dict(geometries=names, distance_m=float(c.dist)))
                if contacts:
                    raise AssertionError((layout['layout'], name, contacts))
                validations.append(dict(layout=layout['layout'], target_behind=name,
                                        initial_entity_overlap=False, initial_robot_environment_collision=False,
                                        normal_obstacle_heights_mm=heights, unchanged_non_position_arrays=True))
            finally:
                robot.close()
    save(HERE / 'layouts.json', layouts)
    save(HERE / 'layout-validation.json', dict(platform_bounds_xy_m=bounds.tolist(),
                                              obstacle_half_size_xy_m=half.tolist(), cases=validations))
    save(HERE / 'request.json', dict(total_runs=15, runs_per_condition=1,
         layout_count=5, target_conditions=list(NAMES), randomization='independent uniform disk, radius 20 mm',
         target_motion='retain original offset from corresponding obstacle',
         runtime_random_seeds='unchanged fixed seeds in current planner and GPU configuration',
         normal_obstacle_heights_mm=heights, arm_motion='ideal', maximum_cpu_cores=12,
         first_candidate_wait_seconds=300., candidate_comparison_seconds=30.,
         per_obstacle_push_budget=6, planning_retry_budget=6, sequential_runs=True,
         position_acceptance=dict(tolerance_per_axis_m=POSITION_TOLERANCE_M,
             require_confirmed_target=True, require_reported_uncertainty_within_tolerance=True,
             reference='actual target geometry center at task completion'),
         grasp_acceptance=dict(minimum_target_bottom_height_m=.010, hold_seconds=1.,
                               maximum_position_change_m=.002),
         wall_time_definition='existing task wall_seconds; archive process time reported separately',
         push_count_definition='formal push start events, completed pushes also reported',
         truth_is_evaluation_only=True, no_success_or_visibility_filtering=True,
         inherited_test_approach_pause_limit=8, source_sha256=source_files()))
    print(json.dumps(dict(prepared_cases=len(validations), layouts=layouts), ensure_ascii=False), flush=True)


def terminal_metrics(result, truth):
    import numpy as np
    target = result.get('target')
    metrics = dict(target_belief_present=target is not None, target_position_confirmed=False,
                   target_error_xyz_mm=None, target_error_3d_mm=None, target_max_axis_error_mm=None,
                   target_uncertainty_xyz_mm=None,
                   target_truth_center_m=truth.get('target_center_m'),
                   target_belief_center_m=None if target is None else target.get('center'))
    if target is not None and truth.get('target_center_m') is not None:
        error = np.asarray(target['center']) - np.asarray(truth['target_center_m'])
        uncertainty = np.asarray(target.get('position_error_xyz', [target['position_error']] * 3))
        finite = bool(np.isfinite(error).all() and np.isfinite(uncertainty).all())
        metrics.update(target_error_xyz_mm=(error * 1000).tolist(),
                       target_error_3d_mm=float(np.linalg.norm(error) * 1000),
                       target_max_axis_error_mm=float(np.max(np.abs(error)) * 1000),
                       target_uncertainty_xyz_mm=(uncertainty * 1000).tolist(),
                       target_position_confirmed=bool(finite and np.all(abs(error) <= POSITION_TOLERANCE_M)
                                                      and np.all(uncertainty <= POSITION_TOLERANCE_M)))
    return metrics


def run_one(layout_name, target_name, out):
    import numpy as np
    import mujoco
    module = fixture()
    import simulation
    layout = next(row for row in json.loads((HERE / 'layouts.json').read_text())
                  if row['layout'] == layout_name)
    module.TARGETS = layout['target_xy_m']
    module.ENGLISH_LABELS = {n: f'Normal-height three obstacles | {layout_name} | Target behind {n}'
                             for n in NAMES}
    original_harness = module.harness
    def changed_harness():
        harness = original_harness()
        original_scene = harness.trial.full_trial.scene
        harness.trial.full_trial.scene = lambda case: place(original_scene(case), layout, target_name)
        return harness
    module.harness = changed_harness
    original_close = simulation.Simulation.close
    terminal = {}
    def audited_close(robot):
        target = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_GEOM, 'target_col')
        if target >= 0:
            rotation = robot.data.geom_xmat[target].reshape(3, 3)
            center = robot.data.geom_xpos[target].copy()
            terminal.update(time=float(robot.data.time), target_center_m=center.tolist(),
                target_bottom_above_table_m=float(center[2] - abs(rotation[2]) @ robot.model.geom_size[target] - .025),
                truth_is_evaluation_only=True)
        return original_close(robot)
    simulation.Simulation.close = audited_close
    try:
        module.run_gpu.full = lambda case, output: module.full(target_name, output)
        sys.argv = [str(__file__), '--action', 'full', '--case', 'three', '--output', str(out), '--gpu-grid']
        module.run_gpu.main()
    finally:
        simulation.Simulation.close = original_close
        if out.exists():
            save(out / 'terminal-truth.json', terminal)
    result = json.loads((out / 'result.json').read_text())
    stages = json.loads((out / 'stages.json').read_text())
    metrics = terminal_metrics(result, terminal)
    metrics.update(layout=layout_name, target_behind=target_name, scene_seed=layout['scene_seed'],
                   wall_seconds=result.get('wall_seconds'), simulation_time=result.get('simulation_time'),
                   push_count=sum(s['stage'] == 'push' for s in stages), completed_push_count=result.get('pushes'),
                   grasp_success=bool(result.get('passed')), grasp_physical_acceptance=bool(
                       result.get('grasp_acceptance', {}).get('passed')), status=result.get('status'),
                   reason=result.get('reason'), safety_stops=result.get('safety_stops'),
                   occupancy_coverage=result.get('coverage'), source_unchanged=sources_unchanged())
    save(out / 'metrics.json', metrics)
    for file in ('setup.json', 'manifest.json'):
        data = json.loads((out / file).read_text())
        data.update(layout=layout_name, scene_seed=layout['scene_seed'], obstacle_xy_m=layout['obstacle_xy_m'],
                    only_scene_change='obstacle XY and retained relative target XY', benchmark=str(HERE / 'request.json'))
        save(out / file, data)
    print('BENCHMARK_METRICS', json.dumps(metrics, ensure_ascii=False), flush=True)


def summary(records):
    valid = [r for r in records if r.get('metrics_complete')]
    columns = ('layout', 'target_behind', 'wall_seconds', 'simulation_time', 'push_count',
               'completed_push_count', 'target_position_confirmed', 'target_max_axis_error_mm',
               'target_error_3d_mm', 'grasp_success', 'status', 'reason', 'task_process_wall_seconds',
               'metrics_complete', 'exit_code')
    with (HERE / 'results.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    save(HERE / 'summary.json', dict(planned_runs=15, finished_runs=len(records),
         metrics_complete_runs=len(valid), successful_grasps=sum(r['grasp_success'] for r in valid),
         confirmed_target_positions=sum(r['target_position_confirmed'] for r in valid),
         success_fraction_over_finished=sum(r.get('grasp_success', False) for r in records) / len(records),
         all_sources_unchanged=sources_unchanged(), runs=records))


def suite():
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:12])
    save(HERE / 'process.json', dict(pid=os.getpid(), pgid=os.getpgrp(),
                                    cpu_affinity=sorted(os.sched_getaffinity(0))))
    records = json.loads((HERE / 'suite-progress.json').read_text()) if (HERE / 'suite-progress.json').exists() else []
    layouts = json.loads((HERE / 'layouts.json').read_text())
    for layout in layouts:
        for name in NAMES:
            identifier = layout['layout'] + '-' + name
            if any(r['run_id'] == identifier for r in records):
                continue
            if not sources_unchanged():
                raise RuntimeError('冻结源文件发生变化，停止基准测试')
            out = HERE / identifier
            if out.exists():
                raise RuntimeError(f'发现未完成归档，拒绝覆盖：{out}')
            started = time.monotonic()
            command = [sys.executable, '-u', str(__file__), '--action', 'one', '--layout', layout['layout'],
                       '--target-behind', name, '--output', str(out)]
            print('START', identifier, flush=True)
            with (HERE / f'{identifier}.log').open('w') as log, (HERE / f'{identifier}-wall-events.jsonl').open('w') as events:
                process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, bufsize=1)
                save(HERE / 'active-run.json', dict(run_id=identifier, pid=process.pid,
                                                   started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    try:
                        payload = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(payload, dict) and ('stage' in payload or 'event' in payload):
                        events.write(json.dumps(dict(wall_seconds=time.monotonic()-started, payload=payload),
                                                ensure_ascii=False)+'\n')
                        events.flush()
                code = process.wait()
            record = dict(run_id=identifier, layout=layout['layout'], target_behind=name, exit_code=code,
                          task_process_wall_seconds=time.monotonic()-started,
                          metrics_complete=(out / 'metrics.json').exists(), archive=str(out))
            if record['metrics_complete']:
                record.update(json.loads((out / 'metrics.json').read_text()))
            else:
                record.update(status='test_process_error', grasp_success=False,
                              reason='测试进程未生成完整指标；参见该次运行日志')
            records.append(record)
            save(HERE / 'suite-progress.json', records)
            summary(records)
            print('FINISH', json.dumps(record, ensure_ascii=False), flush=True)
    save(HERE / 'active-run.json', dict(finished=True, finished_runs=len(records)))
    print('SUITE_FINISHED', len(records), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--action', choices=('prepare', 'one', 'suite'), required=True)
    parser.add_argument('--layout', choices=('original', 'random-1', 'random-2', 'random-3', 'random-4'))
    parser.add_argument('--target-behind', choices=NAMES)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    elif args.action == 'suite':
        suite()
    else:
        if args.layout is None or args.target_behind is None or args.output is None:
            parser.error('one 需要 layout、target-behind 和 output')
        run_one(args.layout, args.target_behind, args.output.resolve())
