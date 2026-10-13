"""现版完整任务复测：冻结环境、串行运行、独立验收和逐场历史对比。"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
LIVE = WS / 'experiments/gpu-push-candidates-20261006'
GPU = HERE / 'workspace/gpu'
RUNTIME = GPU / 'runtime'
sys.path[:0] = [str(RUNTIME), str(GPU)]


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def unchanged():
    inputs = read(HERE / 'request.json')['source_sha256']
    return [p for p, h in inputs.items()
            if not Path(p).is_file() or hashlib.sha256(Path(p).read_bytes()).hexdigest() != h]


class TestWallTimeout(RuntimeError):
    pass


def localization(result, truth):
    import numpy as np
    target = result.get('target')
    answer = dict(target_belief_present=target is not None, target_position_confirmed=False,
        target_error_xyz_mm=None, target_uncertainty_xyz_mm=None, target_max_axis_error_mm=None)
    if target is not None and truth.get('target_center_m') is not None:
        error = np.asarray(target['center']) - truth['target_center_m']
        uncertainty = np.asarray(target.get('position_error_xyz', [target['position_error']] * 3))
        answer.update(target_error_xyz_mm=(1000 * error).tolist(),
            target_uncertainty_xyz_mm=(1000 * uncertainty).tolist(),
            target_max_axis_error_mm=float(1000 * max(abs(error))),
            target_position_confirmed=bool(np.isfinite(error).all() and np.isfinite(uncertainty).all()
                and np.all(abs(error) <= .001) and np.all(uncertainty <= .001)))
    return answer


def physical_grasp(out):
    import numpy as np
    rows = [r for r in read(out / 'physical-audit.json') if r['stage'] == 'grasp_hold']
    outcome = dict(passed=False, samples=len(rows))
    if len(rows) >= 2:
        centers = np.asarray([r['target_center'] for r in rows])
        span = rows[-1]['time'] - rows[0]['time']
        minimum = min(r['target_bottom_above_table'] for r in rows)
        diameter = float(np.max(np.linalg.norm(centers[:, None] - centers[None, :], axis=2)))
        outcome.update(hold_seconds=span, minimum_target_bottom_height_mm=minimum * 1000,
            maximum_position_change_mm=diameter * 1000,
            passed=bool(np.isfinite(centers).all() and span >= 1. - 1e-8
                        and minimum >= .010 and diameter <= .002))
    return outcome


def safety_acceptance(result):
    stops = result.get('safety_stops')
    contacts = result.get('unexpected_grasp_contacts')
    movement = result.get('maximum_grasp_other_object_motion_m')
    available = stops is not None and contacts is not None and movement is not None
    return dict(passed=bool(available and stops == 0 and not contacts),
                metrics_available=available, safety_stops=stops, unexpected_grasp_contacts=contacts,
                maximum_grasp_other_object_motion_mm=None if movement is None else movement * 1000,
                rule='existing collision guards; zero safety stops; allowed pad/target grasp contacts; other-object motion reported separately without adding a threshold')


def verify(row, out, result):
    import mujoco
    import numpy as np
    spec = importlib.util.spec_from_file_location('verify_frozen_environment', HERE / 'prepare.py')
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    model = mujoco.MjModel.from_binary_path(str(out / 'scene.mjb'))
    env_same = helper.fingerprint(helper.environment(model)) == row['environment_sha256']
    with np.load(out / 'recording.npz') as record:
        times = record['physics_times']
        raw = dict(first_time=float(times[0]), last_time=float(times[-1]), samples=len(times),
                   camera_saved='rgb' in record.files, occupancy_map_saved='grid_states' in record.files)
    stages = read(out / 'stages.json')
    map_audit = read(out / 'target-map-audit.json')
    checks = dict(environment_identical=env_same, frozen_inputs_unchanged=not unchanged(),
        full_episode_from_zero=abs(raw['first_time']) <= 1e-8,
        full_episode_to_task_end=abs(raw['last_time'] - result['simulation_time']) <= 1e-7,
        camera_and_occupancy_map_saved=raw['camera_saved'] and raw['occupancy_map_saved'],
        target_map_saved=(out / 'target-map-checkpoints.npz').exists() or not result.get('closed'),
        target_map_invariants=bool(map_audit['passed']),
        task_finished_marker=(out / 'task-finished.json').exists())
    return dict(all_checks_passed=all(checks.values()), checks=checks, raw_archive=raw,
                push_start_count=sum(s['stage'] == 'push' for s in stages))


def one(identifier):
    import mujoco
    import numpy as np
    import simulation, planning, observation, belief_motion, test_platform_scan, run_gpu
    row = next(r for r in read(HERE / 'cases.json') if r['case_id'] == identifier)
    out = HERE / 'results' / row['case_id'] / 'test-01'
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or unchanged():
        raise RuntimeError('拒绝覆盖测试或使用变化后的冻结输入')
    paths = {name: str(sys.modules[name].__file__) for name in (
        'simulation', 'planning', 'observation', 'belief_motion', 'test_platform_scan', 'run_gpu', 'gpu_backend')}
    assert all(Path(p).is_relative_to(GPU) for p in paths.values()), paths
    save(out.parent / 'runtime-imports.json', paths)
    loader = importlib.util.spec_from_file_location('current_full_task_fixture',
        WS / 'experiments/grasp-stage-20261003/arm-motion-switch-20261005/run_mode_trial.py')
    fixture = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(fixture)
    fixture.CODE = fixture.trial.VARIANT = fixture.trial.run_trial.CODE = RUNTIME
    fixture.trial.full_trial.scene = lambda case: mujoco.MjSpec.from_file(row['scene'])
    # 仅修正测试记录器的实体数量，执行器和规划输入均未改变。
    recorder = fixture.trial.run_trial
    source = inspect.getsource(recorder.capture)
    token = "range(3 if case.startswith('three') else int(case == 'single'))"
    assert source.count(token) == 1
    source = source.replace(token, f"range({row['obstacle_count']})")
    exec(compile(source, str(WS / 'experiments/grasp-stage-20261003/run_trial.py'), 'exec'), recorder.__dict__)
    sys.path[:0] = [str(RUNTIME), str(GPU)]
    original_task, original_close = simulation.run_task, simulation.Simulation.close
    terminal = {}
    state = dict(finished=False, timed_out=False)
    started = time.monotonic()

    def close(robot):
        target = robot.model.geom('target_col').id
        terminal.update(time=float(robot.data.time), target_center_m=robot.data.geom_xpos[target].tolist(),
                        truth_is_evaluation_only=True)
        return original_close(robot)

    def task(*values, **kwargs):
        callback = kwargs.get('on_event')
        def event(stage, payload):
            if stage == 'finished':
                state['finished'] = True
                signal.alarm(0)
                save(out / 'task-finished.json', dict(compute_wall_seconds=time.monotonic() - started,
                                                      timed_out=state['timed_out']))
            if callback is not None:
                return callback(stage, payload)
        kwargs['on_event'] = event
        return original_task(*values, **kwargs)

    def timeout(signum, frame):
        if state['finished']:
            return
        state['timed_out'] = True
        if out.exists():
            save(out / 'timeout.json', dict(timed_out=True, wall_limit_seconds=900))
        for child in multiprocessing.active_children():
            if child.name != 'GPU candidate service':
                child.terminate()
        raise TestWallTimeout('单场计算达到900秒上限')

    run_gpu.ROOT = WS / 'experiments/grasp-stage-20261003'
    run_gpu.full = lambda case, output: run_fixture(fixture, output)
    prior = signal.signal(signal.SIGALRM, timeout)
    simulation.run_task, simulation.Simulation.close = task, close
    signal.alarm(900)
    try:
        sys.argv = [str(__file__), '--action', 'full', '--case', 'three', '--output', str(out), '--gpu-grid']
        run_gpu.main()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prior)
        simulation.run_task, simulation.Simulation.close = original_task, original_close
        if out.exists():
            save(out / 'terminal-truth.json', terminal)
    result = read(out / 'result.json')
    if state['timed_out']:
        result.update(status='test_timeout', reason='单场计算达到900秒上限', timed_out=True,
                      passed=False, strict_task_success=False)
    metadata = dict(case_id=identifier, scene_seed=row['scene_seed'], layout=row['layout'],
        target_behind=row['target_behind'], obstacle_count=row['obstacle_count'],
        obstacle_dimensions_mm=[(2000 * np.asarray(x['size'])).tolist()
                    for x in row['environment']['geoms'] if x['name'].startswith('obstacle_')],
        obstacle_xy_m=[x['body_pos'][:2] for x in row['environment']['geoms'] if x['name'].startswith('obstacle_')],
        target_xy_m=row['environment']['geoms'][-1]['body_pos'][:2],
        scene=str(row['scene']), environment_sha256=row['environment_sha256'],
        label=f"{row['group']} | {row['run_id']}", maximum_task_cpu_cores=12,
        only_scene_change='none; reconstructed and verified frozen historical environment')
    result.update(metadata)
    save(out / 'result.json', result)
    for filename in ('setup.json', 'manifest.json'):
        value = read(out / filename)
        value.update(metadata)
        save(out / filename, value)
    physical = physical_grasp(out)
    verification = verify(row, out, result)
    verified_grasp = bool(result.get('grasp_status') == 'reached' and physical['passed'] and not state['timed_out'])
    verification['checks']['grasp_metrics_match_physics'] = bool(result.get('passed')) == verified_grasp
    verification['all_checks_passed'] = all(verification['checks'].values())
    metrics = dict(case_id=identifier, group=row['group'], run_id=row['run_id'],
        layout=row['layout'], target_behind=row['target_behind'], scene_seed=row['scene_seed'],
        wall_seconds=result.get('wall_seconds'), simulation_time=result.get('simulation_time'),
        task_process_wall_seconds=time.monotonic() - started,
        compute_wall_seconds=read(out / 'task-finished.json')['compute_wall_seconds'],
        push_count=verification['push_start_count'], completed_push_count=result.get('pushes'),
        grasp_success=verified_grasp, reported_grasp_success=bool(result.get('passed')),
        physical_grasp_acceptance=physical, status=result.get('status'), reason=result.get('reason'),
        safety_stops=result.get('safety_stops'), safety_acceptance=safety_acceptance(result), occupancy_coverage=result.get('coverage'),
        timed_out=state['timed_out'], source_unchanged=not unchanged(), archive=str(out),
        verification_passed=verification['all_checks_passed'], **localization(result, terminal))
    save(out / 'test-verification.json', verification)
    save(out / 'metrics.json', metrics)
    print('CASE_METRICS', json.dumps(metrics, ensure_ascii=False), flush=True)
    if not verification['all_checks_passed']:
        raise RuntimeError('本场测试归档或指标核验失败，停止队列以检查')


def run_fixture(fixture, output):
    sys.argv = [str(__file__), '--case', 'three', '--arm-motion', 'ideal', '--cpu-limit', '12', '--output', str(output)]
    fixture.main()


def old_metrics(path):
    path = Path(path)
    result = read(path / 'result.json')
    if (path / 'metrics.json').exists():
        answer = read(path / 'metrics.json')
        answer['arm_motion'] = result.get('arm_motion')
        answer['safety_acceptance'] = safety_acceptance(result)
        return answer
    stages = read(path / 'stages.json')
    truth_path = path / 'terminal-truth.json'
    if truth_path.exists():
        truth = read(truth_path)
    elif (path / 'physical-audit.json').exists():
        audit = read(path / 'physical-audit.json')
        truth = {'target_center_m': audit[-1]['target_center']} if audit else {}
    else:
        truth = {}
    answer = dict(wall_seconds=result.get('wall_seconds'), simulation_time=result.get('simulation_time'),
        push_count=sum(s['stage'] == 'push' for s in stages), completed_push_count=result.get('pushes'),
        grasp_success=result.get('passed'), status=result.get('status'), reason=result.get('reason'),
        localization_truth_source='terminal-truth.json' if truth_path.exists() else 'last physical audit sample',
        safety_stops=result.get('safety_stops'), safety_acceptance=safety_acceptance(result),
        arm_motion=result.get('arm_motion'), **localization(result, truth),
        localization_metrics_available=bool(truth))
    if not truth:
        answer['target_position_confirmed'] = None
    return answer


def costs(records):
    import statistics
    return {key: dict(available_runs=len(values), total=sum(values), mean=statistics.mean(values),
                     median=statistics.median(values)) if values else dict(available_runs=0)
            for key in ('wall_seconds', 'simulation_time', 'push_count', 'completed_push_count')
            for values in [[r[key] for r in records if r.get(key) is not None]]}


def report():
    cases = read(HERE / 'cases.json')
    records = read(HERE / 'suite-progress.json') if (HERE / 'suite-progress.json').exists() else []
    paired = []
    for row in cases:
        new = next((r for r in records if r['case_id'] == row['case_id']), None)
        paired.append(dict(case_id=row['case_id'], best=old_metrics(row['primary_reference']),
            before=old_metrics(row['pre_fix_reference']),
            previous_fix=old_metrics(row['previous_fix_reference']), repaired=new,
            archives=dict(best=row['primary_reference'], before=row['pre_fix_reference'],
                previous_fix=row['previous_fix_reference'], repaired=str(HERE / 'results' / row['case_id'] / 'test-01'))))
    complete = len(records) == len(cases) and all(r.get('verification_passed') for r in records)
    summary = dict(planned_runs=len(cases), finished_runs=len(records),
        confirmed_target_positions=sum(bool(r.get('target_position_confirmed')) for r in records),
        successful_grasps=sum(bool(r.get('grasp_success')) for r in records),
        safety_passed_runs=sum(bool(r.get('safety_acceptance', {}).get('passed')) for r in records),
        timed_out_runs=sum(bool(r.get('timed_out')) for r in records), all_two_verified=complete,
        per_run_wall_limit_seconds=900, live_runtime_modified=False, runs=records)
    save(HERE / 'summary.json', summary)
    caveats = ['历史最佳没有整场时限，这两场分别779.35及572.59秒完成，均在本轮900秒内。',
               '修复前、上一候选和本候选均为900秒计算及60秒归档。每场一次，异步搜索存在时序方差。',
               '候选仍在隔离目录；本次只复测两场，其他场景尚未完整复测。']
    save(HERE / 'comparison.json', dict(summary=summary, comparisons=paired, caveats=caveats))
    lines = ['双高03橙侧与07蓝侧的针对性修复', '',
        f'完成 {len(records)}/2；定位 {summary["confirmed_target_positions"]}/2；抓取 {summary["successful_grasps"]}/2；安全 {summary["safety_passed_runs"]}/2；超时 {summary["timed_out_runs"]}。',
        '定位每轴真实误差及报告不确定性≤1毫米；抓取提起≥10毫米、保持≥1秒、位置两两最大变化≤2毫米。碰撞、返回路线、抓取预检及接触守卫沿用。',
        '定位：按完整动力学预测后的全部占用重新计算收益；形状：实测水平外包作名义接触模型，阴影扩出的可能范围单独保留为占用误差，不放宽安全范围。',
        '薄侧面不足以建立水平盒子，仍使用原保守外包。原已保存形状与未知高度处理保持原样。',
        '每场900秒计算和60秒归档；完整物理、相机与地图归档，不导出视频，不覆盖历史记录。', '',
        '[源码差异](diagnostics/source.patch)、[验证](diagnostics/validation.json)、[冻结请求](request.json)、[结果](results/)。', '',
        '| 场次 | 版本 | 墙钟秒 | 模拟秒 | 推动开始/完成 | 定位 | 抓取 | 安全 |',
        '|---|---|---:|---:|---|---|---|---|']
    mark = lambda value: '通过' if value is True else '失败' if value is False else '缺测'
    num = lambda value: '缺测' if value is None else f'{value:.2f}'
    for pair in paired:
        for label, key in [('历史最佳', 'best'), ('修复前', 'before'), ('上一候选', 'previous_fix'), ('本次修复', 'repaired')]:
            v = pair[key]
            if v is None:
                lines.append(f'| {pair["case_id"]} | {label} | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |')
                continue
            lines.append(f'| {pair["case_id"]} | {label} | {num(v.get("wall_seconds"))} | {num(v.get("simulation_time"))} | {v.get("push_count", "缺测")}/{v.get("completed_push_count", "缺测")} | {mark(v.get("target_position_confirmed"))} | {mark(v.get("grasp_success"))} | {mark(v.get("safety_acceptance", {}).get("passed"))} |')
        if pair['repaired']:
            v = pair['repaired']
            lines += ['', f'{pair["case_id"]}：{v["status"]}（{v["reason"]}）；真实误差毫米 {v.get("target_error_xyz_mm")}；报告不确定性毫米 {v.get("target_uncertainty_xyz_mm")}。',
                      f'抓取物理验收：{v.get("physical_grasp_acceptance")}；安全：{v.get("safety_acceptance")}。']
    lines += ['', *caveats, '', '回退：本候选仅改planning.py与belief_motion.py，原文件见rollback/；上一候选及其冻结122份输入未改。']
    (HERE / 'report.md').write_text('\n'.join(lines) + '\n')


def suite():
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:12])
    save(HERE / 'process.json', dict(pid=os.getpid(), pgid=os.getpgrp(), cpu_affinity=sorted(os.sched_getaffinity(0))))
    records = read(HERE / 'suite-progress.json') if (HERE / 'suite-progress.json').exists() else []
    for row in read(HERE / 'cases.json'):
        if any(r['case_id'] == row['case_id'] for r in records):
            continue
        if unchanged():
            raise RuntimeError(f'冻结输入发生变化：{unchanged()}')
        here = HERE / 'results' / row['case_id']
        here.mkdir(parents=True, exist_ok=True)
        if (here / 'test-01').exists():
            raise RuntimeError(f'已有未登记归档，拒绝覆盖：{here}')
        tick = time.monotonic()
        print('START_CASE', row['case_id'], flush=True)
        with (here / 'test-01.log').open('x') as log:
            child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--one', row['case_id']],
                cwd=WS, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            save(HERE / 'active-run.json', dict(case_id=row['case_id'], pid=child.pid,
                started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                started_unix=time.time(), archive=str(here / 'test-01')))
            try:
                code = child.wait(timeout=960)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                code = child.wait()
                save(here / 'forced-timeout.json', dict(wall_limit_seconds=900, archive_grace_seconds=60,
                    forced_stop=True, task_finished_marker=(here / 'test-01/task-finished.json').exists()))
        value = dict(case_id=row['case_id'], group=row['group'], run_id=row['run_id'], exit_code=code,
                     metrics_complete=(here / 'test-01/metrics.json').exists(),
                     task_process_wall_seconds=time.monotonic() - tick)
        if value['metrics_complete']:
            value.update(read(here / 'test-01/metrics.json'))
        else:
            value.update(status='test_process_error', grasp_success=False,
                         reason='缺少指标；保留原始日志，停止队列检查')
        records.append(value)
        save(HERE / 'suite-progress.json', records)
        report()
        print('FINISH_CASE', json.dumps(value, ensure_ascii=False), flush=True)
        if code or not value.get('verification_passed'):
            save(HERE / 'sequence-state.json', dict(status='attention', case_id=row['case_id'],
                completed_runs=len(records), reason=value.get('reason'), exit_code=code))
            raise RuntimeError(f'测试启动、归档或验证异常：{row["case_id"]}')
    save(HERE / 'active-run.json', dict(finished=True, finished_runs=len(records)))
    save(HERE / 'sequence-state.json', dict(status='complete', completed_runs=len(records)))
    print('SUITE_FINISHED', len(records), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--one')
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    if args.report:
        report()
    elif args.one:
        one(args.one)
    else:
        suite()
