"""冻结历史完整任务的环境；不随机化，不修改运行算法。"""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
LIVE = WS / 'experiments/gpu-push-candidates-20261006'
GPU = HERE / 'workspace/gpu'
sys.path[:0] = [str(GPU / 'runtime'), str(GPU)]
HISTORY = LIVE / 'results'


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array(value):
    return np.asarray(value).tolist()


def environment(model):
    """仅以环境而非机器人起姿或版本去重；保存编译后的真实物理参数。"""
    bodies = [model.body(i).name for i in range(model.nbody)
              if (model.body(i).name or '').startswith('obstacle_')]
    names = ['platform'] + [name + '_col' for name in bodies] + ['target_col']
    geoms = []
    for name in names:
        g = model.geom(name).id
        b = int(model.geom_bodyid[g])
        mid = int(model.geom_matid[g])
        item = dict(name=name, body=model.body(b).name, type=int(model.geom_type[g]),
                    pos=array(model.geom_pos[g]), quat=array(model.geom_quat[g]),
                    size=array(model.geom_size[g]), rgba=array(model.geom_rgba[g]),
                    material=None if mid < 0 else dict(name=model.material(mid).name,
                                                      rgba=array(model.mat_rgba[mid])),
                    friction=array(model.geom_friction[g]), solref=array(model.geom_solref[g]),
                    solimp=array(model.geom_solimp[g]), contype=int(model.geom_contype[g]),
                    conaffinity=int(model.geom_conaffinity[g]), condim=int(model.geom_condim[g]),
                    margin=float(model.geom_margin[g]), gap=float(model.geom_gap[g]),
                    priority=int(model.geom_priority[g]), solmix=float(model.geom_solmix[g]),
                    group=int(model.geom_group[g]))
        if b:
            item.update(body_pos=array(model.body_pos[b]), body_quat=array(model.body_quat[b]),
                        mass=float(model.body_mass[b]), inertia=array(model.body_inertia[b]),
                        inertial_pos=array(model.body_ipos[b]), inertial_quat=array(model.body_iquat[b]))
            joints = []
            for j in np.flatnonzero(model.jnt_bodyid == b):
                dof = int(model.jnt_dofadr[j])
                joints.append(dict(name=model.joint(int(j)).name, type=int(model.jnt_type[j]),
                     pos=array(model.jnt_pos[j]), axis=array(model.jnt_axis[j]),
                     limited=bool(model.jnt_limited[j]), range=array(model.jnt_range[j]),
                     damping=float(model.dof_damping[dof]), frictionloss=float(model.dof_frictionloss[dof]),
                     armature=float(model.dof_armature[dof])))
            item['joints'] = joints
        geoms.append(item)
    return dict(geoms=geoms, timestep=float(model.opt.timestep), gravity=array(model.opt.gravity),
                impratio=float(model.opt.impratio), cone=int(model.opt.cone))


def fingerprint(env):
    def normalized(value):
        if isinstance(value, float):
            return round(value, 12)
        if isinstance(value, list):
            return [normalized(v) for v in value]
        if isinstance(value, dict):
            return {k: normalized(v) for k, v in value.items()}
        return value
    return hashlib.sha256(json.dumps(normalized(env), sort_keys=True).encode()).hexdigest()


def eligible(path):
    out = path.parent
    if any(word in str(out.relative_to(WS)) for word in (
        'startup-failed', 'probe', 'checkpoint', 'replay', 'placement', 'partial-video',
        'before-edit', 'continuation', 'old-snapshot', 'diagnostic')):
        return False
    if not (out / 'result.json').exists() or not (out / 'stages.json').exists():
        return False
    result, stages = read(out / 'result.json'), read(out / 'stages.json')
    if not isinstance(result, dict) or not stages or stages[0].get('stage') != 'scan':
        return False
    if abs(stages[0]['time']) > 1e-8 or 'initial_scan' not in result:
        return False
    if result.get('diagnostic_dynamic_gripper') or result.get('diagnostic_kinematic_contact'):
        return False
    return True


def references():
    groups, excluded = {}, []
    roots = [WS / 'experiments/grasp-stage-20261003', HISTORY,
             WS / 'experiments/three-symmetric-20261009',
             WS / 'experiments/baseline80-dual40-20261009/results']
    for root in roots:
        for binary in sorted(root.rglob('scene.mjb')):
            if not eligible(binary):
                continue
            if binary.parent == HISTORY / 'three-high-shadow-variants-20261006/green':
                excluded.append(dict(archive=str(binary.parent), reason='explicitly excluded visibility calibration'))
                continue
            model = mujoco.MjModel.from_binary_path(str(binary))
            env = environment(model)
            key = fingerprint(env)
            groups.setdefault(key, dict(environment=env, archives=[]))['archives'].append(str(binary.parent))
    return groups, excluded


def reconstruct(env, xml):
    # 保留机器人原始XML全文，避免to_xml降低机器人标定和关节范围的精度。
    root = ET.parse(GPU / 'runtime/scene.xml').getroot()
    root.find('include').set('file', str(GPU / 'runtime/so101_new_calib.xml'))
    root.insert(1, ET.Element('compiler', dict(angle='radian', autolimits='true',
                                              meshdir=str(GPU / 'runtime/assets'))))
    def number(value):
        if isinstance(value, (list, tuple)):
            return ' '.join(number(v) for v in value)
        if isinstance(value, bool):
            return 'true' if value else 'false'
        return format(value, '.17g')
    option = root.find('option')
    for key in ('timestep', 'gravity', 'impratio'):
        option.set(key, number(env[key]))
    option.set('cone', 'elliptic' if env['cone'] else 'pyramidal')
    world = root.find('worldbody')
    for item in env['geoms']:
        name = item['name']
        if name == 'platform':
            geom = world.find("geom[@name='platform']")
            geom.attrib.clear()
        else:
            body = ET.SubElement(world, 'body', dict(name=item['body'], pos=number(item['body_pos']),
                                                   quat=number(item['body_quat'])))
            ET.SubElement(body, 'inertial', dict(pos=number(item['inertial_pos']),
                quat=number(item['inertial_quat']), mass=number(item['mass']),
                diaginertia=number(item['inertia'])))
            for joint in item['joints']:
                attrs = {k: number(v) for k, v in joint.items() if k not in ('name', 'type')}
                attrs.update(name=joint['name'], type={0: 'free', 1: 'ball', 2: 'slide', 3: 'hinge'}[joint['type']])
                ET.SubElement(body, 'joint', attrs)
            geom = ET.SubElement(body, 'geom')
        geom.set('name', name)
        assert item['type'] == int(mujoco.mjtGeom.mjGEOM_BOX)
        geom.set('type', 'box')
        for attr in ('pos', 'quat', 'size', 'rgba', 'friction', 'solref', 'solimp',
                     'contype', 'conaffinity', 'condim', 'margin', 'gap', 'priority', 'solmix', 'group'):
            geom.set(attr, number(item[attr]))
        if item['material'] is not None:
            geom.set('material', item['material']['name'])
            material = root.find(f"asset/material[@name='{item['material']['name']}']")
            material.set('rgba', number(item['material']['rgba']))
    ET.indent(root)
    xml.write_text(ET.tostring(root, encoding='unicode') + '\n')
    model = mujoco.MjSpec.from_file(str(xml)).compile()
    regenerated = environment(model)
    if fingerprint(regenerated) != fingerprint(env):
        save(xml.parent / 'geometry-mismatch.json', dict(expected=env, actual=regenerated))
        raise AssertionError(f'环境重建不一致：{xml.parent}')
    return dict(environment_parameters_identical=True, xml_reload_identical=True,
                environment_sha256=fingerprint(env), scene_sha256=digest(xml))


def prepare():
    groups, excluded = references()
    cases = []
    used = set()

    def add(group, identifier, env, primary, layout=None, target=None, seed=None):
        key = fingerprint(env)
        assert key not in used, (group, identifier)
        used.add(key)
        archives = groups.get(key, {}).get('archives', [])
        obstacles = [x for x in env['geoms'] if x['name'].startswith('obstacle_')]
        row = dict(case_id=f'{group}/{identifier}', group=group, run_id=identifier,
                   layout=layout or identifier, target_behind=target, scene_seed=seed,
                   obstacle_count=len(obstacles), environment=env, environment_sha256=key,
                   primary_reference=primary, historical_archives=archives,
                   scene=str(HERE / 'scenes' / group / identifier / 'scene.xml'))
        cases.append(row)

    for group, old in [('normal-three-15', 'normal-frozen-15-rerun-20261008'),
                       ('two-normal-20', 'two-normal-random-20-20261008'),
                       ('two-high-20', 'two-high-random-20-observation-fixed-20261008'),
                       ('uniform-double-three-3', 'uniform-double-height-default-20261007')]:
        batch = HISTORY / old
        template = environment(mujoco.MjModel.from_binary_path(str(next(batch.rglob('scene.mjb')))))
        for layout in read(batch / 'layouts.json'):
            for target in layout['obstacle_names']:
                name = layout['layout'] + '-' + target
                archive = batch / name
                if (archive / 'scene.mjb').exists():
                    env = environment(mujoco.MjModel.from_binary_path(str(archive / 'scene.mjb')))
                else:
                    # 原定但未运行的场次：使用冻结布局和该批次相同物理参数。
                    env = copy.deepcopy(template)
                    for item in env['geoms']:
                        if item['name'].startswith('obstacle_'):
                            i = int(item['body'].rsplit('_', 1)[1])
                            item['body_pos'][:2] = array(layout['obstacle_xy_m'][i])
                        elif item['body'] == 'target':
                            item['body_pos'][:2] = array(layout['target_xy_m'][target])
                add(group, name, env, str(archive) if (archive / 'result.json').exists() else None,
                    layout['layout'], target, layout.get('scene_seed'))
    for target in ('blue', 'orange', 'green'):
        name = 'green-hidden' if target == 'green' else target
        archive = HISTORY / 'three-high-shadow-variants-20261006' / name
        add('three-high-3', target, environment(mujoco.MjModel.from_binary_path(str(archive / 'scene.mjb'))),
            str(archive), target=target)
        archive = WS / 'experiments/three-symmetric-20261009'
        if target in ('blue', 'green'):
            archive = archive / 'grasp-full-900s-20261009' / f'target-behind-{target}' / 'test-01'
        else:
            archive = archive / 'need-interface-fix-20261009/target-behind-orange/test-01'
        add('symmetric-three-3', target, environment(mujoco.MjModel.from_binary_path(str(archive / 'scene.mjb'))),
            str(archive), target=target)
    extras = []
    for key, item in groups.items():
        if key in used:
            continue
        env = item['environment']
        ideal = [p for p in item['archives'] if read(Path(p) / 'result.json').get('arm_motion') == 'ideal']
        primary = max(ideal or item['archives'], key=lambda p: (Path(p) / 'result.json').stat().st_mtime)
        metrics = read(Path(primary) / 'result.json')
        target = metrics.get('target_behind')
        extras.append((key, env, primary, target))
    # 无障碍短场景先运行，验证隔离入口和完整归档，之后依次执行正式矩阵。
    extras.sort(key=lambda v: (sum(x['name'].startswith('obstacle_') for x in v[1]['geoms']),
                              v[1]['geoms'][-1]['body_pos'], v[0]))
    for index, (key, env, primary, target) in enumerate(extras, 1):
        add('other-full-scenes', f'scene-{index:02}', env, primary, target=target)
        if not np.allclose(env['geoms'][0]['material']['rgba'][:3], [.60, .55, .43], atol=1e-6, rtol=0.):
            cases[-1]['group'] = 'historical-color-compatibility'
    order = ['normal-three-15', 'two-normal-20', 'two-high-20', 'symmetric-three-3',
             'three-high-3', 'uniform-double-three-3', 'other-full-scenes', 'historical-color-compatibility']
    cases.sort(key=lambda row: (row['group'] == 'historical-color-compatibility', row['obstacle_count'] != 0,
                                row['environment']['geoms'][-1]['body_pos'] != [.23, 0., .034]
                                    if row['obstacle_count'] == 0 else False,
                                row['environment']['geoms'][0]['material']['rgba'][0] > .7
                                    if row['obstacle_count'] == 0 else False,
                                order.index(row['group']), row['run_id']))
    validation = []
    for row in cases:
        xml = Path(row['scene'])
        xml.parent.mkdir(parents=True, exist_ok=True)
        validation.append(dict(case_id=row['case_id'], **reconstruct(row['environment'], xml)))
    files = [p for p in GPU.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    fixture_files = [WS / 'experiments/grasp-stage-20261003' / n for n in (
        'run_trial.py', 'broad-planning-20261004/full_trial.py',
        'arm-motion-switch-20261005/run_mode_trial.py',
        'planning-fixes-20261004/approach-control-20261005/run_control_trial.py')]
    fixture_files += [WS / 'recordings/grid-exits-20261001/record_video.py']
    files += fixture_files + [Path(row['scene']) for row in cases] + [Path(__file__).resolve(), HERE / 'run_suite.py']
    save(HERE / 'cases.json', cases)
    files += [HERE / 'cases.json']
    save(HERE / 'geometry-validation.json', validation)
    save(HERE / 'history-inventory.json', dict(eligible_archives=sum(len(v['archives']) for v in groups.values()),
        unique_environments=len(groups), excluded_calibrations=excluded,
        original_planned_missing_archives=sum(row['primary_reference'] is None for row in cases),
        grouping='identical full-task environments share one new run across historical versions'))
    counts = {group: sum(r['group'] == group for r in cases) for group in dict.fromkeys(r['group'] for r in cases)}
    save(HERE / 'request.json', dict(total_runs=len(cases), group_counts=counts,
        scope='all independent historical full-task environments; repeated version batches merged',
        scope_assumption_pending_optional_user_reply=True, runs_per_environment=1,
        frozen_layouts=True, rerandomized=False, production_algorithms_modified=False,
        arm_motion='ideal', maximum_cpu_cores=12, gpu_grid=True,
        first_candidate_wait_seconds=300., candidate_comparison_seconds=30.,
        per_obstacle_push_budget=6, planning_retry_budget=6,
        per_run_wall_limit_seconds=900, timeout_archive_grace_seconds=60,
        inherited_test_approach_pause_limit=8, sequential_runs=True,
        position_acceptance=dict(tolerance_per_axis_m=.001, require_confirmed_target=True,
                                require_reported_uncertainty_within_tolerance=True),
        grasp_acceptance=dict(minimum_target_bottom_height_m=.010, hold_seconds=1.,
                              maximum_position_change_m=.002),
        truth_is_evaluation_only=True, full_state_and_camera_archives_retained=True,
        source_sha256={str(p): digest(p) for p in files}))
    print(json.dumps(dict(total_runs=len(cases), group_counts=counts,
        extras=[dict(case_id=r['case_id'], primary=r['primary_reference'], obstacles=r['obstacle_count'],
                     target_position=r['environment']['geoms'][-1]['body_pos'])
                for r in cases if r['group'] == 'other-full-scenes']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    prepare()
