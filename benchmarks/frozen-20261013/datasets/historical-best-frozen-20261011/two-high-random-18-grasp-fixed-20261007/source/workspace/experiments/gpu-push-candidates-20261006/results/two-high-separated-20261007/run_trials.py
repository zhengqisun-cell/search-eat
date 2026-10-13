"""双高障碍独立测试配置；复用现有完整任务、指标与离线录像。"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = ROOT / 'results/search-shadow-recovery-20261007'
BENCHMARK = ROOT / 'results/normal-random-15-20261007/benchmark.py'
NAMES = ('blue', 'orange')
POSITIONS = ((.230, -.130), (.170, .130))
DIMENSIONS = (.046, .080, .140)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def helpers():
    benchmark = load('two_high_benchmark', BENCHMARK)
    benchmark.HERE = HERE
    benchmark.__file__ = str(Path(__file__).resolve())
    benchmark.NAMES = NAMES
    original_fixture = benchmark.fixture

    def fixture():
        module = original_fixture()
        original_harness = module.harness

        def harness():
            trial = original_harness()
            original_scene = trial.trial.full_trial.scene

            def scene(case):
                spec = original_scene(case)
                spec.delete(next(body for body in spec.worldbody.bodies if body.name == 'obstacle_2'))
                for body in spec.worldbody.bodies:
                    if body.name.startswith('obstacle_'):
                        body.geoms[0].size[:] = [.023, .040, .070]
                        body.pos[2] = .025 + .070
                return spec

            trial.trial.full_trial.scene = scene
            # 旧录像夹具将障碍数写死为3；只调整测试审计，避免把不存在的
            # 第三个障碍索引-1误当作目标。生产观察/规划/执行代码保持原样。
            recorder = trial.trial.run_trial
            if not getattr(recorder, '_two_entity_audit', False):
                source = inspect.getsource(recorder.capture)
                old = "range(3 if case.startswith('three') else int(case == 'single'))"
                assert source.count(old) == 1
                source = source.replace(old, "range(2 if case.startswith('three') else int(case == 'single'))")
                exec(compile(source, '<two-obstacle-recording-audit>', 'exec'), recorder.__dict__)
                recorder._two_entity_audit = True
            return trial

        module.harness = harness
        return module

    benchmark.fixture = fixture
    original_summary = benchmark.summary

    def summary(records):
        original_summary(records)
        result = json.loads((HERE / 'summary.json').read_text())
        result.update(planned_runs=2, obstacle_count=2, obstacle_dimensions_mm=[46, 80, 140],
                      obstacle_surface_gap_mm=180.543623552986)
        save(HERE / 'summary.json', result)

    benchmark.summary = summary
    return benchmark


def prepare():
    import mujoco
    import numpy as np
    from PIL import Image
    benchmark = helpers()
    layout = dict(layout='original', scene_seed=None, obstacle_names=list(NAMES),
                  obstacle_xy_m=[list(p) for p in POSITIONS],
                  target_xy_m={name: [POSITIONS[i][0] + .035, POSITIONS[i][1]]
                               for i, name in enumerate(NAMES)})
    request = json.loads((BASELINE / 'request.json').read_text())
    request.update(total_runs=2, target_conditions=list(NAMES), obstacle_count=2,
                   obstacle_heights_mm=[140, 140], obstacle_dimensions_mm=[46, 80, 140],
                   obstacle_surface_gap_mm=180.543623552986,
                   obstacle_xy_m=layout['obstacle_xy_m'], target_xy_m=layout['target_xy_m'],
                   randomization='none; separated two-obstacle layout',
                   only_scene_change='remove third obstacle; set two XY positions and target behind each',
                   only_runtime_change='none', original_results=str(BASELINE),
                   colors='blue and orange', test_script=str(Path(__file__).resolve()),
                   test_audit_change='record two actual obstacle bodies instead of historical fixed count three',
                   source_sha256=benchmark.source_files())
    request['source_sha256'][str(BENCHMARK)] = hashlib.sha256(BENCHMARK.read_bytes()).hexdigest()
    renderer = ROOT / 'results/three-high-shadow-variants-20261006/render_english.py'
    request['source_sha256'][str(renderer)] = hashlib.sha256(renderer.read_bytes()).hexdigest()
    save(HERE / 'layouts.json', [layout])
    save(HERE / 'request.json', request)
    trial = benchmark.fixture().harness()
    import simulation
    checks = []
    for name in NAMES:
        scene = benchmark.place(trial.trial.full_trial.scene('three'), layout, name)
        robot = simulation.Simulation(scene, arm_motion='ideal')
        try:
            model, data = robot.model, robot.data
            geometries = [i for i in range(model.ngeom)
                          if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or '').startswith('obstacle_')]
            assert len(geometries) == 2
            np.testing.assert_allclose(model.geom_size[geometries] * 2000, [[46, 80, 140]] * 2, rtol=0., atol=1e-9)
            np.testing.assert_allclose(data.geom_xpos[geometries, :2], POSITIONS, rtol=0., atol=1e-12)
            lower = data.geom_xpos[geometries, :2] - model.geom_size[geometries, :2]
            upper = data.geom_xpos[geometries, :2] + model.geom_size[geometries, :2]
            gaps = np.maximum(0., np.maximum(lower[0] - upper[1], lower[1] - upper[0]))
            separation = float(np.linalg.norm(gaps))
            assert separation >= .180
            platform = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'platform')
            entities = geometries + [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'target_col')]
            bounds = (data.geom_xpos[platform, :2] - model.geom_size[platform, :2],
                      data.geom_xpos[platform, :2] + model.geom_size[platform, :2])
            assert np.all(data.geom_xpos[entities, :2] - model.geom_size[entities, :2] >= bounds[0])
            assert np.all(data.geom_xpos[entities, :2] + model.geom_size[entities, :2] <= bounds[1])
            collisions = []
            for contact in data.contact:
                names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or ''
                         for g in (contact.geom1, contact.geom2)]
                if contact.dist < -1e-9 and 'platform' not in names and any(g in entities for g in (contact.geom1, contact.geom2)):
                    collisions.append(dict(names=names, distance_m=float(contact.dist)))
            assert not collisions, collisions
            frame = robot.capture()
            Image.fromarray(frame.rgb).save(HERE / f'initial-{name}.png')
            checks.append(dict(target_behind=name, obstacle_count=2,
                               obstacle_surface_gap_mm=separation * 1000,
                               initial_robot_entity_collisions=collisions,
                               platform_support=True))
        finally:
            robot.close()
    save(HERE / 'layout-validation.json', dict(passed=True, checks=checks))
    print('PREPARED', json.dumps(checks), flush=True)


def one(name, output):
    benchmark = helpers()
    benchmark.run_one('original', name, output)
    for filename in ('setup.json', 'manifest.json', 'result.json'):
        data = json.loads((output / filename).read_text())
        data.update(scene_variant='two-high-separated', obstacle_count=2,
                    obstacle_dimensions_mm=[46, 80, 140], obstacle_heights_mm=[140, 140],
                    obstacle_xy_m=[list(p) for p in POSITIONS],
                    only_scene_change='two separated high obstacles and relative target position',
                    label=f'Two 140 mm obstacles | Separated layout | Target behind {name}')
        save(output / filename, data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--action', choices=('prepare', 'one', 'suite', 'export'), required=True)
    parser.add_argument('--layout', default='original')
    parser.add_argument('--target-behind', choices=NAMES)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    elif args.action == 'suite':
        save(HERE / 'launcher-process.json', dict(pid=os.getpid(), pgid=os.getpgrp()))
        helpers().suite()
    elif args.action == 'export':
        exports = load('two_high_video_export', ROOT / 'results/normal-random-15-20261007/export_videos.py')
        exports.HERE = HERE
        exports.main()
    elif args.target_behind is None or args.output is None:
        parser.error('one requires target-behind and output')
    else:
        one(args.target_behind, args.output.resolve())
