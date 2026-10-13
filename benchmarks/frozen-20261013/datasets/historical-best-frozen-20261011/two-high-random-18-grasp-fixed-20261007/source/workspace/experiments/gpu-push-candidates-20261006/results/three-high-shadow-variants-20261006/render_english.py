"""离线英文四窗口视频；复用原投影及目标阶段快照，不改变运行程序。"""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from run_variant import harness
module = harness()
trial = module.trial.run_trial
video = trial.video
import json
import mujoco
import numpy as np
from PIL import Image, ImageDraw

STAGES = dict(prescan='Folded prescan', boundary='Platform boundary scan', surface='Grid scan',
              assess='Assess target and actions', target_observation='Supplement target views',
              push_planning='Plan push', push_approach='Approach push start', push='Push obstacle',
              post_push='Update after push', retract='Retrace push path', fold_return='Return to folded pose',
              rescan='Local rescan', grasp_planned='Grasp route verified', grasp_approach='Approach grasp',
              grasp_descend='Descend to grasp', grasp_close='Close gripper', grasp_lift='Lift target',
              grasp_hold='Hold target', finished='Task finished')

original_text = video.text
target_identifier = None
def english_text(draw, xy, value, size=22, fill=video.TEXT, bold=False):
    value = str(value)
    fixed = {'等待首条边缘观测': 'Waiting for first edge',
             '平面坐标等比例；白点为相机位置': 'XY to scale; white dot = camera',
             '尚无归档快照': 'No snapshot yet',
             '首次快照前不显示后续地图': 'Shown after first archived snapshot'}
    value = fixed.get(value, value)
    match = re.fullmatch(r'边(\d+) (直线|射线|线段)', value)
    if match:
        value = f'E{match[1]} ' + {'直线': 'line', '射线': 'ray', '线段': 'segment'}[match[2]]
    match = re.fullmatch(r'实体(\d+)( 高度未知)?', value)
    if match:
        kind = 'Target' if int(match[1]) == target_identifier else 'Entity'
        value = f'{kind} {match[1]}' + (' | height ?' if match[2] else '')
    match = re.fullmatch(r'已确认 (.+)% · 未观测 (\d+) 格', value)
    if match:
        value = f'Confirmed {match[1]}% | Unknown: {match[2]}'
    match = re.fullmatch(r'快照 (.+)s · (.+)', value)
    if match:
        value = f'Snapshot {match[1]}s | {match[2]}'
    match = re.fullmatch(r'不存在目标 (\d+) 格 · 存在目标 (\d+) 格', value)
    if match:
        value = f'Absent: {match[1]} cells | Present: {match[2]}'
    if re.search(r'[\u3400-\u9fff]', value):
        raise ValueError(f'Untranslated video text: {value}')
    original_text(draw, xy, value, size, fill, bold)
video.text = english_text


def render(out, preview=False):
    global target_identifier
    archive = np.load(out/'recording.npz', allow_pickle=False)
    physics_times, physics_states, rgb, grid_states = [archive[key] for key in
        ('physics_times', 'physics_states', 'rgb', 'grid_states')]
    timeline = json.loads((out/'timeline.json').read_text())
    manifest, result = [json.loads((out/name).read_text()) for name in ('manifest.json', 'result.json')]
    board = video.Board(archive)
    target_board = trial.TargetMapSnapshots(out, archive, timeline)
    model = mujoco.MjModel.from_binary_path(str(out/'scene.mjb'))
    heights = [round(float(model.geom_size[i, 2])*2000) for i in range(model.ngeom)
               if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or '').startswith('obstacle_')
               and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or '').endswith('_col')]
    scene_title = manifest['label']+' | Heights: '+('/'.join(map(str, heights)))+' mm'
    model.vis.quality.offsamples = 0
    model.vis.global_.offwidth = max(640, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(640, model.vis.global_.offheight)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.19, -.03, .1]
    camera.distance, camera.azimuth, camera.elevation = .8, 133, -35
    option = mujoco.MjvOption()
    option.geomgroup[:] = [1, 0, 1, 0, 0, 0]
    option.sitegroup[:] = 0
    duration = float(physics_times[-1])
    times = np.array([row['time'] for row in timeline])
    total = int(math.ceil(duration*video.FPS))+1+video.FPS
    encoder = None if preview else subprocess.Popen([
        'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pixel_format', 'rgb24',
        '-video_size', '2560x1080', '-framerate', str(video.FPS), '-i', '-', '-an', '-c:v', 'libx264',
        '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p', '-threads', '4', '-movflags', '+faststart',
        str(out/'full-task-english.mp4')], stdin=subprocess.PIPE)
    renderer = None
    sample_frames = {0, int(total*.25), int(total*.5), int(total*.75), total-1}
    indices = sorted(sample_frames) if preview else range(total)
    try:
        for index in indices:
            now = min(index/video.FPS, duration)
            si = max(0, np.searchsorted(physics_times, now+1e-8, side='right')-1)
            mi = max(0, np.searchsorted(times, now+1e-8, side='right')-1)
            meta = dict(timeline[mi])
            meta['obstacles'] = [dict(item, minimum=item.get('possible_minimum', item['minimum']),
                                      maximum=item.get('possible_maximum', item['maximum'])) for item in meta['obstacles']]
            target_identifier = None if meta.get('target') is None else meta['target']['identifier']
            mujoco.mj_setState(model, data, physics_states[si], video.STATE_SPEC)
            mujoco.mj_forward(model, data)
            if renderer is None or index % 240 == 0:
                if renderer is not None:
                    renderer.close()
                renderer = mujoco.Renderer(model, height=640, width=640)
            renderer.update_scene(data, camera=camera, scene_option=option)
            image = Image.new('RGB', (2560, 1080), video.BACKGROUND)
            draw = ImageDraw.Draw(image)
            video.text(draw, (24, 20), scene_title+' | Observe / Plan / Execute / Verify', 30, bold=True)
            video.text(draw, (24, 94), STAGES.get(meta['stage'], meta['stage']), 25)
            video.text(draw, (1770, 94), f'Sim {now:.1f}s | Occupancy coverage {meta["coverage"]*100:.2f}%', 25)
            for box, title in [((24, 161, 674, 921), 'Physical scene'),
                               ((696, 161, 1206, 921), 'Edges + occupancy belief'),
                               ((1228, 161, 1738, 921), 'Target search belief | Snapshots'),
                               ((1760, 161, 2536, 921), 'Live wrist camera RGB')]:
                draw.rounded_rectangle(box, radius=12, fill=video.PANEL)
                video.text(draw, (box[0]+15, 178), title, 22, bold=True)
            image.paste(Image.fromarray(renderer.render().copy()), (29, 227))
            layer = image.copy()
            board.draw(layer, meta, None if meta['grid_index'] < 0 else grid_states[meta['grid_index']])
            image.paste(layer.crop((696, 161, 1206, 921)), (696, 161))
            layer = image.copy()
            target_board.draw(layer, now, STAGES)
            image.paste(layer.crop((1228, 161, 1738, 921)), (1228, 161))
            image.paste(Image.fromarray(rgb[max(0, meta['camera_index'])]), (1828, 233))
            draw = ImageDraw.Draw(image)
            video.text(draw, (1830, 742), f'Camera t={meta["camera_time"]:.2f}s | Safety stops: {meta["safety_stops"]}', 21)
            video.text(draw, (1830, 792), 'Target confirmed' if meta['target'] is not None else 'Target not yet confirmed', 23)
            video.text(draw, (34, 954), 'Occupancy: green = free | gray = unknown | colors = entities | gold = platform edges', 22)
            for x, color, label in ((1238, video.UNKNOWN, 'Unknown'), (1400, target_board.ABSENT, 'Absent'),
                                    (1570, target_board.PRESENT, 'Present')):
                draw.rectangle((x, 958, x+18, 976), fill=color)
                video.text(draw, (x+26, 949), label, 22)
            footer = ('PASS: target lifted and stable for 1 second' if result['passed'] else
                      'INCOMPLETE: '+result['status'].replace('_', ' ')) if now >= duration else (
                      'Visible colors are privileged; geometry comes from camera depth. Scene geometry truth is used only for evaluation.')
            video.text(draw, (34, 1008), footer, 22, video.MUTED)
            if encoder is not None:
                encoder.stdin.write(image.tobytes())
            if index in sample_frames:
                image.save(out/f'english-preview-{index:05}.png')
            if index % 240 == 0:
                print(f'Replay {index}/{total}', flush=True)
    finally:
        if renderer is not None:
            renderer.close()
        if encoder is not None:
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError('Video encoding failed')
        archive.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    render(args.output.resolve(), args.preview)
