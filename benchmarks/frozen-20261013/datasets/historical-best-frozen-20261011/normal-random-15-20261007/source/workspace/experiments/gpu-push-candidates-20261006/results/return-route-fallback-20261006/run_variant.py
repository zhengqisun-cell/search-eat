"""正常高度三障碍目标藏匿测试；复用当前GPU入口、规划、执行和验收。"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / 'runtime'
sys.path[:0] = [str(RUNTIME), str(ROOT)]
import run_gpu

TARGETS = {'blue': (.285, -.080), 'orange': (.205, .055), 'green': (.164, .147)}
ENGLISH_LABELS = {name: f'Three normal-height obstacles | Target behind {name}' for name in TARGETS}


def harness():
    # 与run_gpu.full一致：在历史夹具插入路径之前锁定隔离运行模块。
    import simulation, planning, observation, belief_motion, test_platform_scan
    path = run_gpu.ROOT / 'arm-motion-switch-20261005/run_mode_trial.py'
    spec = importlib.util.spec_from_file_location('shadow_mode_trial', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CODE = module.trial.VARIANT = module.trial.run_trial.CODE = RUNTIME
    sys.path.insert(0, str(RUNTIME))
    return module


def scene(module, name):
    spec = module.trial.full_trial.scene('three')
    body = next(body for body in spec.worldbody.bodies if body.name == 'target')
    body.pos[:2] = TARGETS[name]
    return spec


def full(name, output):
    import numpy as np
    import simulation
    import planning
    from observation import TARGET_RGB
    module = harness()
    original_scene = module.trial.full_trial.scene
    def changed_scene(case):
        assert case == 'three'
        spec = original_scene(case)
        next(body for body in spec.worldbody.bodies if body.name == 'target').pos[:2] = TARGETS[name]
        return spec
    module.trial.full_trial.scene = changed_scene
    original_capture = simulation.Simulation.capture
    original_observer = simulation.Observation
    original_grasp = planning.PlatformScan.plan_grasp
    grasp_audit = []
    def assess_grasp(planner, robot, **kwargs):
        target = planner.target
        entry = dict(time=float(robot.data.time), target_id=None if target is None else target.identifier,
                     position_error_xyz_m=None if target is None else target.error_xyz.tolist())
        command = original_grasp(planner, robot, **kwargs)
        entry.update(command_ready=command is not None, evaluations=planner.grasp_evaluations)
        grasp_audit.append(entry)
        return command
    planning.PlatformScan.plan_grasp = assess_grasp
    observer_instances = []
    class GridAudit(original_observer):
        def __init__(self, *values, **kwargs):
            super().__init__(*values, **kwargs)
            observer_instances.append(self)
    simulation.Observation = GridAudit
    visible_frames = []
    target_rgb = np.round(np.array(TARGET_RGB) * 255)
    def capture(robot):
        frame = original_capture(robot)
        visible_frames.append(dict(time=float(frame.timestamp), target_pixels=int(np.count_nonzero(
            np.all(frame.entity_rgb == target_rgb, axis=-1)))))
        return frame
    simulation.Simulation.capture = capture
    sys.argv = [str(__file__), '--case', 'three', '--arm-motion', 'ideal',
                '--cpu-limit', '12', '--output', str(output)]
    try:
        module.main()
    finally:
        simulation.Simulation.capture = original_capture
        simulation.Observation = original_observer
        planning.PlatformScan.plan_grasp = original_grasp
        if output.exists():
            (output / 'target-localization-audit.json').write_text(
                json.dumps(grasp_audit, ensure_ascii=False, indent=2)+'\n')
        if output.exists():
            (output / 'gpu-grid-audit.json').write_text(json.dumps(
                [item.gpu_grid_stats for item in observer_instances], indent=2)+'\n')
        if output.exists():
            (output / 'target-visibility-frames.json').write_text(json.dumps(visible_frames, indent=2)+'\n')
    setup = json.loads((output / 'setup.json').read_text())
    setup.update(target_behind=name, target_xy_m=TARGETS[name], only_scene_change='normal obstacle heights and target position', obstacle_heights_mm=[70,54,54], gpu_grid=True)
    (output / 'setup.json').write_text(json.dumps(setup, ensure_ascii=False, indent=2)+'\n')
    manifest = json.loads((output / 'manifest.json').read_text())
    manifest.update(label=ENGLISH_LABELS[name], target_behind=name, target_xy_m=TARGETS[name])
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    result = json.loads((output / 'result.json').read_text())
    cutoff = result.get('initial_scan', {}).get('simulation_time', 0.)
    initial_frames = [frame for frame in visible_frames if frame['time'] <= cutoff + 1e-8]
    initial_targets = [row for row in json.loads((output / 'timeline.json').read_text())
                       if row['time'] <= cutoff + 1e-8 and row.get('target') is not None]
    visibility = dict(initial_scan_end_time=cutoff, initial_scan_frames=len(initial_frames),
                      initial_scan_visible_target_frames=sum(frame['target_pixels'] > 0 for frame in initial_frames),
                      initial_scan_maximum_target_pixels=max((frame['target_pixels'] for frame in initial_frames), default=0),
                      initial_scan_target_confirmed=bool(initial_targets),
                      initial_scan_target_fully_hidden=bool(initial_frames and
                                                          all(frame['target_pixels'] == 0 for frame in initial_frames)),
                      scene_truth_is_not_planner_input=True)
    (output / 'target-visibility-summary.json').write_text(json.dumps(visibility, indent=2)+'\n')
    result.update(target_behind=name, target_xy_m=TARGETS[name], visibility_audit=visibility)
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')


def validate_initial(output):
    import mujoco
    import numpy as np
    from PIL import Image
    from observation import TARGET_RGB
    from simulation import Simulation
    module = harness()
    records, baseline = [], None
    for name in TARGETS:
        spec = scene(module, name)
        # 除目标XY外，逐个编译数组检查布局和机器人完全一致。
        model = spec.compile()
        obstacle_heights_mm = [float(model.geom_size[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'obstacle_{i}_col'), 2])*2000 for i in range(3)]
        np.testing.assert_allclose(obstacle_heights_mm, [70.,54.,54.], atol=1e-10, rtol=0.)
        target_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'target')
        body_positions = model.body_pos.copy()
        body_positions[target_body, :2] = TARGETS['blue']
        signature = [body_positions, model.geom_pos, model.geom_size, model.geom_rgba,
                     model.body_mass, model.geom_friction, model.jnt_type, model.jnt_axis,
                     model.qpos0[:6], model.dof_armature]
        if baseline is None:
            baseline = [value.copy() for value in signature]
        else:
            for before, after in zip(baseline, signature):
                np.testing.assert_array_equal(before, after)
        robot = Simulation(spec, arm_motion='ideal')
        try:
            frame = robot.capture()
            pixels = int(np.count_nonzero(np.all(frame.entity_rgb == np.round(np.array(TARGET_RGB)*255), axis=-1)))
            contacts = []
            for contact in robot.data.contact:
                names = [mujoco.mj_id2name(robot.model, mujoco.mjtObj.mjOBJ_GEOM, int(i)) or ''
                         for i in (contact.geom1, contact.geom2)]
                if contact.dist < 0. and 'target_col' in names:
                    contacts.append(dict(names=names, distance=float(contact.dist)))
            records.append(dict(target_behind=name, target_xy_m=TARGETS[name], initial_target_pixels=pixels,
                                initial_negative_target_contacts=contacts,
                                other_model_arrays_unchanged=True, obstacle_heights_mm=obstacle_heights_mm))
            Image.fromarray(frame.rgb).save(output / f'initial-{name}.png')
        finally:
            robot.close()
    (output / 'initial-layout-validation.json').write_text(json.dumps(records, indent=2)+'\n')
    print(json.dumps(records), flush=True)
    assert all(row['initial_target_pixels'] == 0 and not row['initial_negative_target_contacts'] for row in records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--target-behind', choices=tuple(TARGETS), default='blue')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--validate-initial', action='store_true')
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.validate_initial:
        validate_initial(args.output)
    else:
        run_gpu.full = lambda case, output: full(args.target_behind, output)
        sys.argv = [str(__file__), '--action', 'full', '--case', 'three', '--output', str(args.output), '--gpu-grid']
        run_gpu.main()
