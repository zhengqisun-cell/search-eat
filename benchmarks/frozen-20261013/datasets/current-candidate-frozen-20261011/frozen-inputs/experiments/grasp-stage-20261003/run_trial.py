"""真实RGB-D驱动的抓取整体验收；物体真值仅在这个测试记录器中使用。"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / 'experiments/push-pose-search-20261002/candidate'
sys.path.insert(0, str(CODE))
import simulation as runtime
from observation import ScanConfig, TARGET_RGB
from test_platform_scan import OBSTACLE_CASES

spec = importlib.util.spec_from_file_location('grasp_video', ROOT / 'recordings/grid-exits-20261001/record_video.py')
video = importlib.util.module_from_spec(spec)
spec.loader.exec_module(video)
video.FPS = 15
CASES = {'near': '无障碍·平台中部', 'far': '无障碍·远端目标', 'single': '单高障碍·隐藏目标',
         'three': '原高度三障碍', 'three-high': '三倍高三障碍'}
FAR = [.34051616473128227, -.13471779935261602, .034]
GRASP_ACCEPTANCE = {'minimum_target_bottom_height_m': .010, 'hold_seconds': 1.,
                    'maximum_position_change_m': .002}


def grasp_outcome(audit):
    """仿真验收专用：读取实际目标位置，不向规划或控制传递实体真值。"""
    held = [row for row in audit if row['stage'] == 'grasp_hold']
    result = dict(passed=False, hold_samples=len(held), hold_seconds=0.,
                  minimum_target_bottom_height_m=0., maximum_position_change_m=None)
    if len(held) < 2:
        return result
    times = np.array([row['time'] for row in held])
    heights = np.array([row['target_bottom_above_table'] for row in held])
    centers = np.array([row['target_center'] for row in held])
    if (centers.shape != (len(held), 3) or not np.all(np.isfinite(times))
            or not np.all(np.isfinite(heights)) or not np.all(np.isfinite(centers))
            or np.any(np.diff(times) < 0.)):
        return result
    duration = float(times[-1] - times[0])
    minimum = float(heights.min())
    diameter = float(np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2).max())
    result.update(hold_seconds=duration, minimum_target_bottom_height_m=minimum,
                  maximum_position_change_m=diameter,
                  passed=bool(duration >= GRASP_ACCEPTANCE['hold_seconds'] - 1e-8
                              and minimum >= GRASP_ACCEPTANCE['minimum_target_bottom_height_m']
                              and diameter <= GRASP_ACCEPTANCE['maximum_position_change_m']))
    return result


def scene(case):
    model = mujoco.MjSpec.from_file(str(CODE / 'scene.xml'))
    next(geom for geom in model.worldbody.geoms if geom.name == 'platform').pos[2] -= .025
    boxes = []
    if case == 'single':
        boxes = [((.27, -.12, .130), (.03, .04, .105), (.08, .45, .85))]
    elif case in ('three', 'three-high'):
        factor = 3 if case == 'three-high' else 1
        for pos, half, color in OBSTACLE_CASES['multiple']:
            half = list(half)
            half[2] *= factor
            boxes.append(((pos[0], pos[1], .025 + half[2]), half, color))
    for index, (pos, half, color) in enumerate(boxes):
        body = model.worldbody.add_body(name=f'obstacle_{index}', pos=pos)
        for axis, vector in zip('xyz', np.eye(3)):
            body.add_joint(name=f'obstacle_{index}_{axis}', type=mujoco.mjtJoint.mjJNT_SLIDE,
                           axis=vector, limited=False, damping=0., frictionloss=0., armature=0.)
        body.add_joint(name=f'obstacle_{index}_yaw', type=mujoco.mjtJoint.mjJNT_HINGE,
                       axis=[0., 0., 1.], limited=False, damping=0., frictionloss=0., armature=0.)
        body.add_geom(name=f'obstacle_{index}_col', type=mujoco.mjtGeom.mjGEOM_BOX, size=half,
                      mass=.1, rgba=(*color, 1.), friction=[.8, .005, .0001],
                      solref=[.005, 1.], solimp=[.99, .999, .0001, .5, 2.])
    target = model.worldbody.add_body(name='target', pos=[.23, 0., .034] if case == 'near' else FAR)
    target.add_freejoint(name='target_free')
    target.add_geom(name='target_col', type=mujoco.mjtGeom.mjGEOM_BOX, size=[.009] * 3,
                    mass=.006, rgba=(*TARGET_RGB, 1.), friction=[.8, .005, .0001],
                    solref=[.005, 1.], solimp=[.99, .999, .0001, .5, 2.])
    return model


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def capture(case, out):
    out.mkdir(parents=True, exist_ok=False)
    hashes = {name: hashlib.sha256((CODE / name).read_bytes()).hexdigest()
              for name in ('observation.py', 'planning.py', 'simulation.py', 'belief_motion.py', 'test_platform_scan.py')}
    recorder = video.Capture()
    recorder.phase = 'scan'
    audit, stages = [], []
    state = {'last_notice': -5., 'last_audit': -1., 'grasp_obstacles': None}
    old_planner, old_robot, old_step, old_continue = runtime.PlatformScan, runtime.Simulation, mujoco.mj_step, runtime.continue_scan
    class Planner(old_planner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            recorder.planner = self
    def snapshot(frame=None, motion='observing'):
        if frame is None and not recorder.photos:
            return
        recorder.snapshot(frame, motion)
        meta = recorder.metadata[-1]
        meta['obstacles'] = [dict(id=item.identifier, minimum=item.minimum.tolist(), maximum=item.maximum.tolist(),
                                  possible_minimum=item.possible_minimum.tolist(), possible_maximum=item.possible_maximum.tolist(),
                                  color=item.color.tolist(),
                                  height_known=bool(item.height_known), uncertain=bool(item.uncertain),
                                  predicted_pose=None if item.motion_pose is None else
                                  [value.tolist() for value in item.motion_pose]) for item in recorder.planner.obstacles]
        meta['motion_prediction_active'] = recorder.planner._motion_world is not None
        if recorder.phase != 'scan':
            meta['stage'] = recorder.phase
        meta['target'] = None if recorder.planner.target is None else recorder.planner.target.to_dict()
        if recorder.live.data.time >= state['last_notice'] + 5.:
            print(json.dumps({'stage': meta['stage'], 'simulation_time': meta['time'], 'coverage': meta['coverage'],
                              'target_confirmed': meta['target'] is not None, 'safety_stops': meta['safety_stops']},
                             ensure_ascii=False), flush=True)
            state['last_notice'] = meta['time']
    class Robot(old_robot):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            recorder.live = self
            mujoco.mj_saveModel(self.model, str(out / 'scene.mjb'))
            recorder.state(force=True)
        def _step(self, reference=None):
            super()._step(reference)
            if self.arm_motion == "ideal":
                step(self.model, self.data, _after_ideal=True)
        def _sample(self, on_frame, motion=None, *, force=False):
            if on_frame is None:
                return super()._sample(None, motion, force=force)
            def observed(frame, result):
                answer = on_frame(frame, result)
                snapshot(frame, result.status)
                return answer
            return super()._sample(observed, motion, force=force)
        def retract_push(self, **kwargs):
            recorder.phase = 'retract'
            return super().retract_push(**kwargs)
        def move_folded(self, **kwargs):
            recorder.phase = 'fold_return'
            return super().move_folded(**kwargs)
    def continuing(planner, observer, robot, **kwargs):
        recorder.phase = 'rescan' if planner._post_push_affected is not None else 'scan'
        return old_continue(planner, observer, robot, **kwargs)
    def event(stage, payload):
        if stage == 'finished' and recorder.phase == 'grasp_hold':
            step(recorder.live.model, recorder.live.data, _after_ideal=True, _force_audit=True)
        recorder.phase = stage
        stages.append({'stage': stage, 'time': float(recorder.live.data.time), **payload})
        print(json.dumps({'event': stage, 'simulation_time': float(recorder.live.data.time)}, ensure_ascii=False), flush=True)
        snapshot()
        if stage == 'grasp_approach':
            robot = recorder.live
            state['grasp_obstacles'] = {name: robot.data.xpos[mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, name)].copy()
                                        for name in (f'obstacle_{i}' for i in range(3 if case.startswith('three') else int(case == 'single')))}
        if stage == 'grasp_hold':
            step(recorder.live.model, recorder.live.data, _after_ideal=True, _force_audit=True)
    def step(model, data, *args, _after_ideal=False, _force_audit=False, **kwargs):
        result = None if _after_ideal else old_step(model, data, *args, **kwargs)
        robot = recorder.live
        if robot is None or model is not robot.model or data is not robot.data:
            return result
        if robot.arm_motion == "ideal" and not _after_ideal:
            return result  # 理想参考写回之后再记录，避免把中间积分状态当作实际轨迹。
        recorder.state()
        if not _force_audit and data.time < state['last_audit'] + .01:
            return result
        state['last_audit'] = float(data.time)
        target = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'target_col')
        rotation = data.geom_xmat[target].reshape(3, 3)
        center = data.geom_xpos[target]
        bottom = float(center[2] - abs(rotation[2]) @ model.geom_size[target])
        moves = {} if state['grasp_obstacles'] is None else {
            name: float(np.linalg.norm(data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)] - start))
            for name, start in state['grasp_obstacles'].items()}
        contacts = []
        for contact in data.contact:
            if contact.dist < 0 and (robot.robot_geom[contact.geom1] or robot.robot_geom[contact.geom2]):
                contacts.append([mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom)) or str(geom)
                                 for geom in (contact.geom1, contact.geom2)])
        audit.append({'time': float(data.time), 'stage': recorder.phase, 'target_bottom_above_table': bottom - .025,
                      'target_center': center.tolist(), 'grasp_other_object_motion': moves, 'robot_contacts': contacts})
        return result
    started = time.monotonic()
    runtime.PlatformScan, runtime.Simulation, runtime.continue_scan, mujoco.mj_step = Planner, Robot, continuing, step
    try:
        result = runtime.run_task(ScanConfig(surface_extra_seconds=None, surface_no_gain_seconds=15.),
                                  scene=scene(case), push_weights=(1., 2.5), on_event=event)
    finally:
        runtime.PlatformScan, runtime.Simulation, runtime.continue_scan, mujoco.mj_step = old_planner, old_robot, old_continue, old_step
        if recorder.live is not None and recorder.phase == 'grasp_hold':
            step(recorder.live.model, recorder.live.data, _after_ideal=True, _force_audit=True)
        recorder.state(force=True)
    held = [row for row in audit if row['stage'] == 'grasp_hold']
    grasped = [row for row in audit if row['stage'].startswith('grasp_')]
    movement = max((value for row in grasped for value in row['grasp_other_object_motion'].values()), default=0.)
    contacts = {tuple(pair) for row in grasped for pair in row['robot_contacts']}
    allowed = {'fixed_pad_col', 'moving_pad_col'}
    wrong = [pair for pair in contacts if not ('target_col' in pair and any(part in allowed for part in pair))]
    unchanged = all(hashlib.sha256((CODE / name).read_bytes()).hexdigest() == checksum for name, checksum in hashes.items())
    outcome = grasp_outcome(audit)
    minimum = outcome['minimum_target_bottom_height_m']
    passed = bool(result.get('grasp_status') == 'reached' and outcome['passed'] and unchanged)
    if passed:
        result['reason'] = '目标已提起并稳定保持一秒'
    elif result.get('grasp_status') == 'reached':
        result['reason'] = '目标高度或位置稳定性未满足抓取验收条件'
    result.update(case=case, passed=passed, strict_task_success=passed, planner_uses_truth=True,
                  privileged_inputs=['visible_surface_intrinsic_rgb'], planner_uses_geometry_truth=False,
                  full_observation=True, minimum_held_target_height_m=minimum, hold_samples=len(held),
                  maximum_grasp_other_object_motion_m=movement, grasp_contact_pairs=sorted(contacts),
                  unexpected_grasp_contacts=wrong, source_unchanged=unchanged, wall_seconds=time.monotonic() - started,
                  target_held=passed, grasp_acceptance=outcome, grasp_acceptance_rule=GRASP_ACCEPTANCE)
    save(out / 'result.json', result)
    save(out / 'stages.json', stages)
    save(out / 'physical-audit.json', audit)
    save(out / 'timeline.json', recorder.metadata)
    geometry = recorder.geometry
    if geometry is None:
        geometry = dict(origin=np.empty(0), axes=np.empty((0, 3)),
                        lookup=np.empty((0, 0), dtype=np.int64), areas=np.empty(0))
    np.savez_compressed(out / 'recording.npz', physics_times=np.array(recorder.times), physics_states=np.array(recorder.states),
                        rgb=np.array(recorder.photos), rgb_times=np.array(recorder.photo_times),
                        grid_states=np.asarray(recorder.grid_states, dtype=np.int16), grid_origin=geometry['origin'],
                        grid_axes=geometry['axes'], grid_lookup=geometry['lookup'], grid_areas=geometry['areas'],
                        grid_initialized=recorder.geometry is not None)
    save(out / 'manifest.json', {'case': case, 'label': CASES[case], 'source_sha256': hashes,
                                'interface': ['pose', 'end', 'target'], 'target_side_m': .018, 'target_rgb': TARGET_RGB,
                                'target_position_is_test_setup_only': True, 'platform_top_m': .025,
                                'platform_rgb': ScanConfig().platform_rgb,
                                'push_weights': [1., 2.5], 'maximum_push_unknown_area_m2': .0015,
                                'live_video_rendering': False, 'raw_point_clouds_archived': False,
                                'privileged_inputs': ['visible_surface_intrinsic_rgb'],
                                'geometry_source': 'camera_depth_and_extrinsics',
                                'entity_identity_source': 'planner_association',
                                'grasp_force_limit_persistent_while_held': True,
                                'grasp_acceptance_rule': GRASP_ACCEPTANCE,
                                'motion_prediction': {'environment_source': 'camera_beliefs',
                                                      'feedback': ['joints', 'joint_velocity', 'joint_control', 'timestamp'],
                                                      'mass_prior_kg': .1, 'sliding_friction_prior': .8,
                                                      'position_error_m': .002, 'angle_error_degrees': 2.,
                                                      'prediction_confirms_free_grid': False}})
    print(json.dumps({key: value for key, value in result.items() if key not in ('decisions', 'grasp_evaluations', 'actions')},
                     ensure_ascii=False), flush=True)


class TargetMapSnapshots:
    """仅显示已到达阶段的归档快照，不从占用地图推导目标地图。"""
    ABSENT = (192, 231, 188)
    PRESENT = (242, 79, 91)

    def __init__(self, out, archive, timeline):
        self.board = video.Board(archive)
        self.board.left = 1238
        if not len(self.board.areas):
            self.times = np.empty(0)
            return  # 平台未闭合，录像保留“尚无快照”，不构造规划地图。
        with np.load(out / 'target-map-checkpoints.npz', allow_pickle=False) as target_archive:
            self.states = target_archive['target_states']
            if not np.array_equal(target_archive['grid_lookup'], archive['grid_lookup']):
                raise ValueError('目标快照与占用录像的栅格位置不一致')
            if not np.array_equal(target_archive['grid_areas'], archive['grid_areas']):
                raise ValueError('目标快照与占用录像的栅格面积不一致')
        self.events = json.loads((out / 'target-map-audit.json').read_text())['events']
        stages = json.loads((out / 'stages.json').read_text())
        if not self.events:
            raise ValueError('目标地图归档没有阶段记录')
        # 未建图的初始阶段没有快照；其后的阶段必须逐项匹配，包括重复名称。
        start = next(i for i, item in enumerate(stages) if item['stage'] == self.events[0]['stage'])
        stages = stages[start:]
        if len(stages) != len(self.events) or len(self.states) != len(self.events):
            raise ValueError('目标快照数量与阶段日志不一致')
        for index, (event, stage) in enumerate(zip(self.events, stages)):
            if event['checkpoint'] != index or event['stage'] != stage['stage']:
                raise ValueError('目标快照与阶段日志顺序不一致')
        self.times = np.array([stage['time'] for stage in stages])
        if not np.isfinite(self.times).all() or np.any(np.diff(self.times) < 0):
            raise ValueError('目标快照时刻无效')
        self.board = video.Board(archive)
        self.board.left = 1238
        if self.states.shape != (len(stages), len(self.board.areas)) or not np.isin(self.states, (-1, 0, 1)).all():
            raise ValueError('目标快照必须使用未观测、无目标、有目标三个状态')
        meta_times = np.array([item['time'] for item in timeline])
        self.vertices = [timeline[np.searchsorted(meta_times, stamp, side='right') - 1]['vertices']
                         for stamp in self.times]
        if any(len(vertices) < 3 for vertices in self.vertices):
            raise ValueError('目标快照缺少已闭合平台边界')
        self.coverages = ((self.states >= 0) @ self.board.areas) / self.board.areas.sum()
        if not np.allclose(self.coverages, [event['search_coverage'] for event in self.events], atol=1e-10):
            raise ValueError('目标快照面积与审计覆盖率不一致')
        self.cached_index, self.cached_layer = -1, None

    def draw(self, image, now, names):
        board = self.board
        draw = ImageDraw.Draw(image)
        draw.rectangle((board.left, board.top, board.left + board.w, board.top + board.h), fill='#131d29')
        # 不增加时间容差，避免提前显示尚未发生的阶段快照。
        index = np.searchsorted(self.times, now, side='right') - 1
        if index < 0:
            video.text(draw, (board.left + 92, board.top + 250), '尚无归档快照', 26, video.MUTED)
            video.text(draw, (board.left + 28, board.top + 295), '首次快照前不显示后续地图', 23, video.MUTED)
            return
        states = self.states[index]
        if index != self.cached_index:
            # 复用占用板的坐标投影，仅将两种已确认状态换成目标地图颜色。
            layer = np.array(board.grid(states, self.vertices[index]))
            layer[(layer[:, :, :3] == video.FREE).all(axis=2), :3] = self.ABSENT
            layer[(layer[:, :, :3] == video.ACTORS[1]).all(axis=2), :3] = self.PRESENT
            self.cached_layer = Image.fromarray(layer)
            self.cached_index = index
        image.paste(self.cached_layer, (board.left, board.top), self.cached_layer)
        draw = ImageDraw.Draw(image)
        points = [board.position(point) for point in self.vertices[index]]
        draw.line(points + [points[0]], fill='#f4d26b', width=3)
        unknown, absent, present = (int(np.count_nonzero(states == value)) for value in (-1, 0, 1))
        video.text(draw, (board.left, 207), f'已确认 {self.coverages[index] * 100:.2f}% · 未观测 {unknown} 格', 18)
        stage = self.events[index]['stage']
        video.text(draw, (board.left + 5, 860), f'快照 {self.times[index]:.2f}s · {names.get(stage, stage)}', 18, video.MUTED)
        video.text(draw, (board.left + 5, 888), f'不存在目标 {absent} 格 · 存在目标 {present} 格', 18, video.MUTED)


def render(out):
    archive = np.load(out / 'recording.npz', allow_pickle=False)
    # 压缩归档的数组访问会重新解压整项；一次读取，逐帧只索引内存。
    physics_times, physics_states, rgb, grid_states = [archive[name] for name in
                                ('physics_times', 'physics_states', 'rgb', 'grid_states')]
    timeline = json.loads((out / 'timeline.json').read_text())
    manifest, result = [json.loads((out / name).read_text()) for name in ('manifest.json', 'result.json')]
    target_board = TargetMapSnapshots(out, archive, timeline) if (out / 'target-map-checkpoints.npz').exists() else None
    image_width = 2560 if target_board is not None else 1920
    output_name = 'full-task-target-map.mp4' if target_board is not None else 'full-task.mp4'
    model = mujoco.MjModel.from_binary_path(str(out / 'scene.mjb'))
    model.vis.quality.offsamples = 0
    model.vis.global_.offwidth = max(640, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(640, model.vis.global_.offheight)
    data, board = mujoco.MjData(model), video.Board(archive)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.19, -.03, .1]
    camera.distance, camera.azimuth, camera.elevation = .8, 133, -35
    option = mujoco.MjvOption()
    option.geomgroup[:] = [1, 0, 1, 0, 0, 0]
    option.sitegroup[:] = 0
    duration = float(physics_times[-1])
    times = np.array([item['time'] for item in timeline])
    total = int(math.ceil(duration * video.FPS)) + 1 + video.FPS
    encoder = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pixel_format', 'rgb24',
                                '-video_size', f'{image_width}x1080', '-framerate', str(video.FPS), '-i', '-', '-an', '-c:v', 'libx264',
                                '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p', '-threads', '4', '-movflags', '+faststart',
                                str(out / output_name)], stdin=subprocess.PIPE)
    names = dict(prescan='折叠预扫描', boundary='平台边缘扫描', surface='栅格扫描', assess='评估目标与动作',
                 target_observation='补充目标观测', push_planning='推动规划', push_approach='整臂避障接入', push='推动清障',
                 post_push='推动后交接', retract='原路回撤', fold_return='返回折叠姿态', rescan='局部重扫',
                 grasp_planned='完整抓取路线通过', grasp_approach='到达抓取上方', grasp_descend='下降到抓取位姿',
                 grasp_close='限载合爪', grasp_lift='夹持抬升', grasp_hold='保持夹持', finished='任务结束')
    renderer = None
    try:
        for index in range(total):
            now = min(index / video.FPS, duration)
            si = max(0, np.searchsorted(physics_times, now + 1e-8, side='right') - 1)
            mi = max(0, np.searchsorted(times, now + 1e-8, side='right') - 1)
            meta = dict(timeline[mi])
            # 板上画当前可能占用；归档仍区分实测点范围与动作预测。
            meta['obstacles'] = [dict(item, minimum=item.get('possible_minimum', item['minimum']),
                                      maximum=item.get('possible_maximum', item['maximum']))
                                 for item in meta['obstacles']]
            mujoco.mj_setState(model, data, physics_states[si], video.STATE_SPEC)
            mujoco.mj_forward(model, data)
            if renderer is None or index % 240 == 0:
                if renderer is not None:
                    renderer.close()
                renderer = mujoco.Renderer(model, height=640, width=640)
            renderer.update_scene(data, camera=camera, scene_option=option)
            image = Image.new('RGB', (image_width, 1080), video.BACKGROUND)
            draw = ImageDraw.Draw(image)
            video.text(draw, (24, 20), manifest['label'] + ' · 观察—规划—执行—验证', 32, bold=True)
            video.text(draw, (24, 94), names.get(meta['stage'], meta['stage']), 25)
            video.text(draw, (image_width - 670, 94), f'模拟 {now:.1f}s   占用覆盖 {meta["coverage"] * 100:.2f}%', 25)
            panels = [((24, 161, 674, 921), '实际机械臂与物体'), ((696, 161, 1206, 921), '平台边缘与占用信念')]
            if target_board is not None:
                panels += [((1228, 161, 1738, 921), '目标信念地图 · 阶段快照'),
                           ((1760, 161, 2536, 921), '腕部相机实际图像')]
                camera_x = 1828
            else:
                panels += [((1228, 161, 1896, 921), '腕部相机实际图像')]
                camera_x = 1242
            for box, title in panels:
                draw.rounded_rectangle(box, radius=12, fill=video.PANEL)
                video.text(draw, (box[0] + 15, 178), title, 24, bold=True)
            image.paste(Image.fromarray(renderer.render().copy()), (29, 227))
            board.draw(image, meta, None if meta['grid_index'] < 0 else grid_states[meta['grid_index']])
            if target_board is not None:
                target_board.draw(image, now, names)
            image.paste(Image.fromarray(rgb[max(0, meta['camera_index'])]), (camera_x, 233))
            draw = ImageDraw.Draw(image)
            video.text(draw, (camera_x + 2, 742), f'实拍时刻 {meta["camera_time"]:.2f}s  接触中止 {meta["safety_stops"]}', 21)
            video.text(draw, (camera_x + 2, 792), '目标已确认' if meta['target'] is not None else '目标尚未完整确认', 23)
            video.text(draw, (34, 958), '占用图：绿色 空闲 · 灰色 未知 · 其他颜色 实体占用 · 金色 平台边缘', 24)
            if target_board is not None:
                for x, color, label in ((1238, video.UNKNOWN, '未观测'), (1393, target_board.ABSENT, '不存在目标'),
                                        (1605, target_board.PRESENT, '存在目标')):
                    draw.rectangle((x, 958, x + 18, 976), fill=color)
                    video.text(draw, (x + 26, 949), label, 22)
            video.text(draw, (34, 1008), ('抓取验收通过' if result['passed'] else '未完成：' + result['reason'])
                       if now >= duration else '固有颜色来自特权；几何来自点云，位置真值仅用于验收。', 23, video.MUTED)
            encoder.stdin.write(image.tobytes())
            if index == total - 1:
                image.save(out / ('final-preview-target-map.png' if target_board is not None else 'final-preview.png'))
            if index % 240 == 0:
                print(f'录像回放 {index}/{total}', flush=True)
    finally:
        if renderer is not None:
            renderer.close()
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError('录像编码失败')
        archive.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('capture', 'render'))
    parser.add_argument('--case', choices=tuple(CASES), default='near')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    capture(args.case, args.output) if args.action == 'capture' else render(args.output)
