"""九个随机双高障碍布局、十八次完整任务；仅改变测试场景位置。"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / 'results/two-high-separated-20261007/run_trials.py'
BENCHMARK = ROOT / 'results/normal-random-15-20261007/benchmark.py'
RENDERER = ROOT / 'results/three-high-shadow-variants-20261006/render_english.py'
EXPORTER = ROOT / 'results/normal-random-15-20261007/export_videos.py'
NAMES = ('blue', 'orange')
SEEDS = tuple(range(2026100711, 2026100720))
MINIMUM_SURFACE_GAP_M = .180


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def helpers():
    previous = load('separated_two_high_fixture', PREVIOUS)
    previous.HERE = HERE
    previous.__file__ = str(Path(__file__).resolve())
    benchmark = previous.helpers()
    original_summary = benchmark.summary

    def summary(records):
        original_summary(records)
        data = json.loads((HERE / 'summary.json').read_text())
        data.pop('obstacle_surface_gap_mm', None)
        data.update(planned_runs=18, layout_count=9,
                    minimum_obstacle_surface_gap_mm=MINIMUM_SURFACE_GAP_M * 1000,
                    localization_fraction_over_finished=sum(
                        row.get('target_position_confirmed', False) for row in records) / len(records))
        data['by_target_condition'] = {
            name: dict(finished_runs=sum(row['target_behind'] == name for row in records),
                       confirmed_target_positions=sum(row['target_behind'] == name and
                           row.get('target_position_confirmed', False) for row in records),
                       successful_grasps=sum(row['target_behind'] == name and
                           row.get('grasp_success', False) for row in records))
            for name in NAMES}
        save(HERE / 'summary.json', data)

    benchmark.summary = summary
    return benchmark


def prepare():
    import mujoco
    import numpy as np
    from PIL import Image
    import simulation
    benchmark = helpers()
    trial = benchmark.fixture().harness()
    original_scene = trial.trial.full_trial.scene
    base = original_scene('three').compile()
    platform_id = mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_GEOM, 'platform')
    bounds = np.array([base.geom_pos[platform_id, :2] - base.geom_size[platform_id, :2],
                       base.geom_pos[platform_id, :2] + base.geom_size[platform_id, :2]])
    half = np.array([.023, .040])
    target_half = np.array([.009, .009])
    offset = np.array([.035, 0.])
    lower = np.maximum(bounds[0] + half, bounds[0] + target_half - offset)
    upper = np.minimum(bounds[1] - half, bounds[1] - target_half - offset)
    layouts, checks, reference = [], [], None

    def geometric_valid(positions):
        separation = np.maximum(0., np.abs(positions[0] - positions[1]) - 2 * half)
        if np.linalg.norm(separation) < MINIMUM_SURFACE_GAP_M:
            return False
        for index in range(2):
            target = positions[index] + offset
            if np.any(target - target_half < bounds[0]) or np.any(target + target_half > bounds[1]):
                return False
            if np.any(np.all(np.abs(positions - target) < half + target_half + .0001, axis=1)):
                return False
        return True

    def collisions(robot):
        found = []
        for contact in robot.data.contact:
            names = [mujoco.mj_id2name(robot.model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or ''
                     for g in (contact.geom1, contact.geom2)]
            if (contact.dist < -1e-9 and 'platform' not in names and
                    any(name.startswith('obstacle_') or name == 'target_col' for name in names)):
                found.append(dict(geometries=names, distance_m=float(contact.dist)))
        return found

    for number, seed in enumerate(SEEDS, 1):
        rng = np.random.default_rng(seed)
        for attempts in range(1, 10001):
            positions = rng.uniform(lower, upper, size=(2, 2))
            if not geometric_valid(positions):
                continue
            layout = dict(layout=f'random-{number:02d}', scene_seed=seed,
                          generation_attempts=attempts, obstacle_names=list(NAMES),
                          obstacle_xy_m=positions.tolist(),
                          obstacle_surface_gap_mm=float(np.linalg.norm(np.maximum(
                              0., np.abs(positions[0] - positions[1]) - 2 * half)) * 1000),
                          target_xy_m={name: (positions[i] + offset).tolist()
                                       for i, name in enumerate(NAMES)})
            invalid = False
            for name in NAMES:
                robot = simulation.Simulation(benchmark.place(original_scene('three'), layout, name),
                                              arm_motion='ideal')
                try:
                    invalid |= bool(collisions(robot))
                finally:
                    robot.close()
            if not invalid:
                break
        else:
            raise RuntimeError(f'种子 {seed} 未能生成有效布局')
        layouts.append(layout)
        for name in NAMES:
            scene = benchmark.place(original_scene('three'), layout, name)
            robot = simulation.Simulation(scene, arm_motion='ideal')
            try:
                model, data = robot.model, robot.data
                geometries = [i for i in range(model.ngeom)
                    if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or '').startswith('obstacle_')]
                assert len(geometries) == 2
                np.testing.assert_allclose(model.geom_size[geometries] * 2000,
                                           [[46, 80, 140]] * 2, rtol=0., atol=1e-9)
                np.testing.assert_allclose(data.geom_xpos[geometries, :2], positions, rtol=0., atol=1e-12)
                entities = geometries + [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'target_col')]
                assert np.all(data.geom_xpos[entities, :2] - model.geom_size[entities, :2] >= bounds[0])
                assert np.all(data.geom_xpos[entities, :2] + model.geom_size[entities, :2] <= bounds[1])
                assert not collisions(robot)
                normalized_positions = model.body_pos.copy()
                for body_name in ('obstacle_0', 'obstacle_1', 'target'):
                    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
                    normalized_positions[body, :2] = 0.
                arrays = [normalized_positions, model.geom_size, model.geom_rgba, model.body_mass,
                          model.geom_friction, model.jnt_type, model.jnt_axis, model.qpos0[:6]]
                if reference is None:
                    reference = [a.copy() for a in arrays]
                else:
                    for first, current in zip(reference, arrays):
                        np.testing.assert_array_equal(first, current)
                Image.fromarray(robot.capture().rgb).save(HERE / f'initial-{layout["layout"]}-{name}.png')
                checks.append(dict(layout=layout['layout'], scene_seed=seed, target_behind=name,
                                   obstacle_count=2, obstacle_surface_gap_mm=layout['obstacle_surface_gap_mm'],
                                   initial_robot_entity_collisions=False, platform_support=True,
                                   unchanged_non_position_arrays=True))
            finally:
                robot.close()
    request = json.loads((PREVIOUS.parent / 'request.json').read_text())
    for key in ('obstacle_surface_gap_mm', 'obstacle_xy_m', 'target_xy_m'):
        request.pop(key, None)
    request.update(total_runs=18, layout_count=9, scene_seeds=list(SEEDS),
                   randomization='independent uniform XY positions, reject only invalid physical layouts',
                   obstacle_center_sampling_bounds_xy_m=[lower.tolist(), upper.tolist()],
                   minimum_obstacle_surface_gap_mm=MINIMUM_SURFACE_GAP_M * 1000,
                   only_scene_change='randomize two obstacle XY positions and retain relative target XY',
                   original_results=str(PREVIOUS.parent), test_script=str(Path(__file__).resolve()),
                   source_sha256=benchmark.source_files())
    for file in (PREVIOUS, BENCHMARK, RENDERER, EXPORTER):
        request['source_sha256'][str(file)] = hashlib.sha256(file.read_bytes()).hexdigest()
    save(HERE / 'layouts.json', layouts)
    save(HERE / 'request.json', request)
    save(HERE / 'layout-validation.json', dict(passed=True, platform_bounds_xy_m=bounds.tolist(), checks=checks))
    print('PREPARED', json.dumps(dict(cases=len(checks), layouts=layouts)), flush=True)


def one(layout_name, name, output):
    benchmark = helpers()
    benchmark.run_one(layout_name, name, output)
    layout = next(row for row in json.loads((HERE / 'layouts.json').read_text()) if row['layout'] == layout_name)
    for filename in ('setup.json', 'manifest.json', 'result.json'):
        data = json.loads((output / filename).read_text())
        data.update(scene_variant='two-high-random', obstacle_count=2,
                    obstacle_dimensions_mm=[46, 80, 140], obstacle_heights_mm=[140, 140],
                    obstacle_xy_m=layout['obstacle_xy_m'], scene_seed=layout['scene_seed'],
                    only_scene_change='random XY layout and corresponding relative target XY',
                    label=f'Two 140 mm obstacles | Scene seed {layout["scene_seed"]} | Target behind {name}')
        save(output / filename, data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--action', choices=('prepare', 'one', 'suite', 'export'), required=True)
    parser.add_argument('--layout')
    parser.add_argument('--target-behind', choices=NAMES)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    elif args.action == 'suite':
        save(HERE / 'launcher-process.json', dict(pid=os.getpid(), pgid=os.getpgrp()))
        helpers().suite()
    elif args.action == 'export':
        exports = load('random_two_high_video_export', EXPORTER)
        exports.HERE = HERE
        exports.main()
    elif args.layout is None or args.target_behind is None or args.output is None:
        parser.error('one requires layout, target-behind and output')
    else:
        one(args.layout, args.target_behind, args.output.resolve())
