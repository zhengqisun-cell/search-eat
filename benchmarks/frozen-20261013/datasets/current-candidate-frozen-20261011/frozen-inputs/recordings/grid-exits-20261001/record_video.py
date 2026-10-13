"""仅用于录像的外部工具：复制真实状态与传感器帧，结束后独立渲染。"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.dont_write_bytecode = True
SOURCE = Path('/home/zhengqi-sun/Documents/Codex/2026-09-29/new-chat/experiments/grid-exits-20261001/candidate')
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT
FACTOR = 1
sys.path.insert(0, str(SOURCE))

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import simulation
from test_platform_scan import scene_with_obstacles

FPS = 30
WIDTH, HEIGHT = 1920, 1080
STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
FONT_BOLD = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
BACKGROUND = '#101823'
PANEL = '#192431'
TEXT = '#e6edf5'
MUTED = '#97a8be'
UNKNOWN = (92, 107, 128)
FREE = (66, 210, 155)
ACTORS = {1: (63, 136, 239), 2: (244, 145, 75), 3: (173, 115, 238)}


def fingerprints():
    return {str(p.relative_to(SOURCE)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in SOURCE.rglob('*') if p.is_file()}


class Capture:
    def __init__(self):
        self.live = self.planner = self.decision = None
        self.times, self.states, self.photos, self.photo_times = [], [], [], []
        self.metadata, self.grid_states = [], []
        self.geometry = None
        self.next_state = 0.

    def state(self, force=False):
        if self.live is None:
            return
        stamp = float(self.live.data.time)
        if not force and stamp + 1e-9 < self.next_state:
            return
        value = np.empty(mujoco.mj_stateSize(self.live.model, STATE_SPEC))
        mujoco.mj_getState(self.live.model, self.live.data, value, STATE_SPEC)
        if self.times and abs(self.times[-1] - stamp) < 1e-9:
            self.states[-1] = value
        else:
            self.times.append(stamp)
            self.states.append(value)
        while self.next_state <= stamp + 1e-9:
            self.next_state += 1 / FPS

    def snapshot(self, frame=None, motion='complete'):
        if frame is not None:
            self.photos.append(frame.rgb.copy())
            self.photo_times.append(float(frame.timestamp))
        planner = self.planner
        grid_index = -1
        counts = [0, 0, 0]
        if planner.grid is not None:
            grid = planner.grid
            if self.geometry is None:
                self.geometry = {'origin': grid.origin.copy(), 'axes': grid.axes.copy(),
                                 'lookup': grid._lookup.copy(), 'areas': grid.areas.copy(),
                                 'resolution': float(grid.resolution)}
            grid_index = len(self.grid_states)
            self.grid_states.append(grid.states.copy())
            counts = [int(np.count_nonzero(grid.states == 0)), int(np.count_nonzero(grid.states > 0)),
                      int(np.count_nonzero(grid.states < 0))]
        view = planner.active_view
        decision = self.decision
        self.metadata.append({
            'time': float(self.live.data.time), 'camera_index': len(self.photos) - 1,
            'camera_time': self.photo_times[-1], 'grid_index': grid_index,
            'stage': planner.phase, 'coverage': float(planner.coverage), 'counts': counts,
            'frames': planner.frames, 'moves': self.live.moves, 'safety_stops': self.live.safety_stops,
            'surface_started_at': planner.surface_started_at, 'coverage_90_at': planner.coverage_90_at,
            'last_grid_gain_at': planner.last_grid_gain_at, 'surface_finished_at': planner.surface_finished_at,
            'surface_exit_reason': planner.surface_exit_reason,
            'motion': motion, 'view_kind': None if view is None else view.kind,
            'reason': '' if decision is None else decision.reason,
            'camera_position': (frame.camera_position if frame is not None else self.live.camera_position).tolist(),
            'camera_rotation': (frame.camera_rotation if frame is not None else
                                self.live.data.cam_xmat[self.live.camera_id].reshape(3, 3)).tolist(),
            'edges': [{'anchor': e.anchor.tolist(), 'direction': e.direction.tolist(),
                       'support_low': e.support_low, 'support_high': e.support_high,
                       'low': float(e.low) if np.isfinite(e.low) else None,
                       'high': float(e.high) if np.isfinite(e.high) else None, 'kind': e.kind}
                      for e in planner.edges],
            'vertices': [v.tolist() for v in planner.vertices],
            'obstacles': [{'id': b.identifier, 'minimum': b.minimum.tolist(), 'maximum': b.maximum.tolist(),
                           'height_known': bool(b.height_known)} for b in planner.obstacles]})


def capture_run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    before = fingerprints()
    recorder = Capture()
    original_init = simulation.Simulation.__init__
    original_planner_init = simulation.PlatformScan.__init__
    original_sample = simulation.Simulation._sample
    original_step = mujoco.mj_step
    original_update = simulation.PlatformScan.update
    original_select = simulation.PlatformScan.select_view

    def init_live(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        recorder.live = self
        mujoco.mj_saveModel(self.model, str(OUTPUT / 'scene.mjb'))
        recorder.state(force=True)

    def init_planner(self, *args, **kwargs):
        original_planner_init(self, *args, **kwargs)
        recorder.planner = self

    def sample(self, on_frame, motion=None, *, force=False):
        if on_frame is None:
            return original_sample(self, None, motion, force=force)
        def callback(frame, result):
            signal = on_frame(frame, result)
            recorder.snapshot(frame, result.status)
            recorder.state()
            return signal
        return original_sample(self, callback, motion, force=force)

    def step(model, data, *args, **kwargs):
        result = original_step(model, data, *args, **kwargs)
        if recorder.live is not None and model is recorder.live.model and data is recorder.live.data:
            recorder.state()
        return result

    def update(self, *args, **kwargs):
        result = original_update(self, *args, **kwargs)
        recorder.decision = result
        return result

    def select(self, *args, **kwargs):
        result = original_select(self, *args, **kwargs)
        recorder.decision = result
        return result

    simulation.Simulation.__init__ = init_live
    simulation.PlatformScan.__init__ = init_planner
    simulation.Simulation._sample = sample
    simulation.PlatformScan.update = update
    simulation.PlatformScan.select_view = select
    mujoco.mj_step = step
    try:
        result = simulation.run_scan(scene=scene_with_obstacles('multiple', height_multiplier=FACTOR), verbose=False)
        recorder.state(force=True)
        recorder.snapshot()
    finally:
        simulation.Simulation.__init__ = original_init
        simulation.PlatformScan.__init__ = original_planner_init
        simulation.Simulation._sample = original_sample
        simulation.PlatformScan.update = original_update
        simulation.PlatformScan.select_view = original_select
        mujoco.mj_step = original_step
    assert fingerprints() == before, '录像修改了测试版文件'
    assert result.status == 'complete' and result.edge_kinds == ['segment'] * 4 and result.safety_stops == 0, asdict(result)
    assert result.surface_exit_reason in ('coverage_99_reached', 'surface_extra_time_elapsed', 'surface_idle_timeout')
    assert len(recorder.photos) == result.frames
    geometry = recorder.geometry
    np.savez_compressed(OUTPUT / 'recording.npz',
                        physics_times=np.asarray(recorder.times), physics_states=np.asarray(recorder.states),
                        rgb=np.asarray(recorder.photos), rgb_times=np.asarray(recorder.photo_times),
                        grid_states=np.asarray(recorder.grid_states), grid_origin=geometry['origin'],
                        grid_axes=geometry['axes'], grid_lookup=geometry['lookup'], grid_areas=geometry['areas'])
    (OUTPUT / 'timeline.json').write_text(json.dumps(recorder.metadata, ensure_ascii=False))
    (OUTPUT / 'run-result.json').write_text(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    (OUTPUT / 'source-audit.json').write_text(json.dumps({'before': before, 'after': fingerprints(),
                 'unchanged': True, 'point_clouds_archived': False, 'height_multiplier': FACTOR}, ensure_ascii=False, indent=2))
    print(json.dumps({'status': result.status, 'coverage': result.coverage, 'frames': result.frames,
                      'moves': result.moves, 'simulation_time': result.simulation_time,
                      'physics_snapshots': len(recorder.times), 'camera_frames': len(recorder.photos),
                      'safety_stops': result.safety_stops}, ensure_ascii=False), flush=True)


FONTS = {}
def font(size=22, bold=False):
    key = size, bold
    if key not in FONTS:
        FONTS[key] = ImageFont.truetype(FONT_BOLD if bold else FONT, size, index=2)
    return FONTS[key]


def text(draw, xy, value, size=22, fill=TEXT, bold=False):
    draw.text(xy, str(value), font=font(size, bold), fill=fill)


class Board:
    def __init__(self, archive):
        self.origin = archive['grid_origin']
        self.axes = archive['grid_axes']
        self.lookup = archive['grid_lookup']
        self.areas = archive['grid_areas']
        self.resolution = .002
        self.left, self.top = 706, 231
        self.w, self.h = 480, 620
        self.xmin, self.ymax, self.scale = -.06, .31, 1000.
        self.inverse = np.linalg.inv(self.axes[:, :2].T) / self.resolution if len(self.areas) else None

    def position(self, p):
        return (self.left + (p[0] - self.xmin) * self.scale,
                self.top + (self.ymax - p[1]) * self.scale)

    def grid(self, states, vertices):
        valid = self.lookup >= 0
        image = np.zeros((*self.lookup.shape, 4), dtype=np.uint8)
        values = np.full(self.lookup.shape, -2)
        values[valid] = states[self.lookup[valid]]
        image[valid] = (*UNKNOWN, 255)
        image[values == 0] = (*FREE, 255)
        for actor in np.unique(states[states > 0]):
            image[values == actor] = (*ACTORS.get(int(actor), (230, 105, 170)), 255)
        base = np.array([self.xmin, self.ymax]) - self.origin[:2]
        offset = self.inverse @ base
        pixel_x = self.inverse[:, 0] / self.scale
        pixel_y = -self.inverse[:, 1] / self.scale
        affine = (pixel_x[0], pixel_y[0], offset[0], pixel_x[1], pixel_y[1], offset[1])
        layer = Image.fromarray(image).transform((self.w, self.h), Image.Transform.AFFINE, affine,
                                                 resample=Image.Resampling.NEAREST)
        mask = Image.new('L', (self.w, self.h), 0)
        points = [(self.position(v)[0] - self.left, self.position(v)[1] - self.top) for v in vertices]
        ImageDraw.Draw(mask).polygon(points, fill=255)
        layer.putalpha(Image.fromarray(np.minimum(np.asarray(layer.getchannel('A')), np.asarray(mask))))
        return layer

    def draw(self, image, meta, states=None):
        draw = ImageDraw.Draw(image)
        draw.rectangle((self.left, self.top, self.left+self.w, self.top+self.h), fill='#131d29')
        for x in np.arange(0., .401, .05):
            a, b = self.position([x, -.31]), self.position([x, .31])
            draw.line((a,b), fill='#253343', width=1)
        for y in np.arange(-.3, .301, .05):
            a, b = self.position([-.06,y]), self.position([.42,y])
            draw.line((a,b), fill='#253343', width=1)
        if states is not None:
            layer = self.grid(states, meta['vertices'])
            image.paste(layer, (self.left, self.top), layer)
        draw = ImageDraw.Draw(image)
        if not meta['edges']:
            text(draw, (self.left+78,self.top+242), '等待首条边缘观测', 23, MUTED)
        for i,e in enumerate(meta['edges']):
            anchor, direction = np.array(e['anchor']), np.array(e['direction'])
            low = -2. if e['low'] is None else e['low']
            high = 2. if e['high'] is None else e['high']
            a, b = np.array(self.position(anchor+low*direction)), np.array(self.position(anchor+high*direction))
            # 矩形裁切到当前绘图窗口，无限边信念用虚线与箭头表示。
            delta = b-a
            t0, t1 = 0., 1.
            for j, lower, upper in ((0,self.left+2,self.left+self.w-2),(1,self.top+2,self.top+self.h-2)):
                if abs(delta[j]) < 1e-12:
                    if a[j] < lower or a[j] > upper:
                        t0,t1 = 1.,0.
                    continue
                one, two = (lower-a[j])/delta[j], (upper-a[j])/delta[j]
                t0,t1 = max(t0,min(one,two)), min(t1,max(one,two))
            if t0 > t1:
                continue
            p, q = a+t0*delta, a+t1*delta
            color = '#f4d26b'
            if e['kind'] == 'segment':
                draw.line((tuple(p),tuple(q)), fill=color, width=4)
            else:
                length = np.linalg.norm(q-p)
                for offset in np.arange(0.,length,14.):
                    end = min(offset+8.,length)
                    draw.line((tuple(p+(q-p)*offset/max(length,1)),tuple(p+(q-p)*end/max(length,1))), fill=color, width=3)
                for endpoint, backward, unbounded in ((p,q,e['low'] is None),(q,p,e['high'] is None)):
                    if unbounded:
                        vector = (endpoint-backward)/max(np.linalg.norm(endpoint-backward),1)
                        side = np.array([-vector[1],vector[0]])
                        draw.polygon([tuple(endpoint),tuple(endpoint-vector*11+side*5),tuple(endpoint-vector*11-side*5)], fill=color)
            for value in (e['low'],e['high']):
                if value is not None:
                    x,y = self.position(anchor+value*direction)
                    if self.left <= x <= self.left+self.w and self.top <= y <= self.top+self.h:
                        draw.ellipse((x-4,y-4,x+4,y+4),fill=color)
            midpoint = (p+q)/2
            label = f"边{i+1} " + {'line':'直线','ray':'射线','segment':'线段'}[e['kind']]
            x = float(np.clip(midpoint[0]+8,self.left+4,self.left+self.w-132))
            y = float(np.clip(midpoint[1]-28,self.top+4,self.top+self.h-28))
            draw.rounded_rectangle((x-3,y-1,x+126,y+27),radius=4,fill='#1b2837')
            text(draw,(x,y),label,18,color)
        for obstacle in meta['obstacles']:
            low,high = obstacle['minimum'],obstacle['maximum']
            a,b = self.position([low[0],high[1]]),self.position([high[0],low[1]])
            color=ACTORS.get(obstacle['id'],(230,105,170))
            draw.rectangle((*a,*b),outline=color,width=2)
            text(draw,(a[0]+2,a[1]-24),f"实体{obstacle['id']}"+('' if obstacle['height_known'] else ' 高度未知'),17,color)
        eye = np.array(meta['camera_position'])
        x,y=self.position(eye)
        if self.left <= x <= self.left+self.w and self.top <= y <= self.top+self.h:
            draw.ellipse((x-6,y-6,x+6,y+6),fill='#eefaff',outline='#182d47',width=2)
            vector=-np.array(meta['camera_rotation'])[:,2][:2]
            if np.linalg.norm(vector)>.02:
                vector/=np.linalg.norm(vector)
                end=self.position(eye[:2]+.035*vector)
                draw.line((x,y,*end),fill='#eefaff',width=3)
        text(draw,(self.left+5,self.top+self.h+6),'平面坐标等比例；白点为相机位置',18,MUTED)


def render_video(preview_only=False):
    archive = np.load(OUTPUT/'recording.npz',allow_pickle=False)
    physics_times,physics_states=archive['physics_times'],archive['physics_states']
    rgb,grid_states=archive['rgb'],archive['grid_states']
    metadata=json.loads((OUTPUT/'timeline.json').read_text())
    result=json.loads((OUTPUT/'run-result.json').read_text())
    meta_times=np.array([m['time'] for m in metadata])
    model=mujoco.MjModel.from_binary_path(str(OUTPUT/'scene.mjb'))
    model.vis.quality.offsamples=0
    model.vis.global_.offwidth=max(640,model.vis.global_.offwidth)
    model.vis.global_.offheight=max(640,model.vis.global_.offheight)
    replay=mujoco.MjData(model)
    camera=mujoco.MjvCamera()
    camera.lookat[:]=[.13,0.,.12]
    camera.distance=.95
    camera.azimuth=133
    camera.elevation=-39
    option=mujoco.MjvOption()
    option.geomgroup[:]=[1,0,1,0,0,0]
    option.sitegroup[:]=0
    renderer=None
    board=Board(archive)
    cache={'belief_index': None, 'belief_image': None}
    title=('原高度三障碍' if FACTOR == 1 else '三倍高三障碍') + ' · 完整扫描与计时出口'
    duration=float(physics_times[-1])
    total=int(math.ceil(duration*FPS))+1+2*FPS
    preview_times=[0.,float(metadata[90]['time']),float(next(m['time'] for m in metadata if m['grid_index']>=0)),
                   float(next(m['time'] for m in metadata if m['coverage']>=.72)),duration]
    previews={int(round(t*FPS)):i for i,t in enumerate(preview_times)}
    if preview_only:
        frames=sorted(set(previews))
        encoder=None
    else:
        frames=range(total)
        command=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24',
                 '-video_size',f'{WIDTH}x{HEIGHT}','-framerate',str(FPS),'-i','-',
                 '-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-threads','4',
                 '-movflags','+faststart',str(OUTPUT/('three-obstacle-full-scan.mp4' if FACTOR==1 else 'three-high-obstacle-full-scan.mp4'))]
        encoder=subprocess.Popen(command,stdin=subprocess.PIPE)
    started=time.monotonic()
    try:
        for sequence,k in enumerate(frames):
            current=min(k/FPS,duration)
            si=max(0,int(np.searchsorted(physics_times,current+1e-8,side='right')-1))
            mi=max(0,int(np.searchsorted(meta_times,current+1e-8,side='right')-1))
            meta=metadata[mi]
            mujoco.mj_setState(model,replay,physics_states[si],STATE_SPEC)
            mujoco.mj_forward(model,replay)
            if renderer is None or sequence%240==0:
                if renderer is not None:
                    renderer.close()
                renderer=mujoco.Renderer(model,height=640,width=640)
            renderer.update_scene(replay,camera=camera,scene_option=option)
            world=renderer.render().copy()
            image=Image.new('RGB',(WIDTH,HEIGHT),BACKGROUND)
            draw=ImageDraw.Draw(image)
            text(draw,(24,19),title,35,bold=True)
            text(draw,(1514,30),f'模拟时间 {current:05.1f} 秒  |  1倍速',23)
            stage={'prescan':'折叠姿态 · 前方180度预扫描','boundary':'平台边缘扫描','surface':'栅格观察与补扫','next':'观察完成 · 下一阶段留空'}[meta['stage']]
            if meta['stage'] == 'surface' and meta['view_kind'] and meta['view_kind'].startswith('folded'):
                stage='折叠姿态 · 大范围栅格观察'
            draw.rounded_rectangle((24,84,1896,142),radius=10,fill='#223344')
            text(draw,(43,95),stage,25,bold=True)
            if meta['grid_index']>=0:
                text(draw,(961,98),f"确认覆盖率 {meta['coverage']*100:5.2f}%",24)
                draw.rounded_rectangle((1352,105,1852,124),radius=5,fill='#0e1925')
                draw.rounded_rectangle((1352,105,1352+500*meta['coverage'],124),radius=5,fill=FREE)
                draw.line((1802,100,1802,131),fill='#f4d26b',width=2)
            else:
                text(draw,(1013,99),'边界闭合后建立 2毫米 × 2毫米 栅格',23,MUTED)
            for box,label in [((24,161,674,921),'机械臂与三障碍场景'),((696,161,1206,921),'平台边缘与栅格信念'),
                              ((1228,161,1896,921),'腕部相机实时图像')]:
                draw.rounded_rectangle(box,radius=12,fill=PANEL)
                text(draw,(box[0]+16,178),label,24,bold=True)
            text(draw,(713,207),'2毫米栅格 · 逐格颜色表示当前信念' if meta['grid_index']>=0 else
                 '直线 → 射线 → 闭合边界',17,MUTED)
            image.paste(Image.fromarray(world),(29,227))
            if cache['belief_index'] != mi:
                board.draw(image,meta,None if meta['grid_index']<0 else grid_states[meta['grid_index']])
                cache['belief_image'] = image.crop((696,161,1206,921))
                cache['belief_index'] = mi
            else:
                image.paste(cache['belief_image'],(696,161))
            image.paste(Image.fromarray(rgb[meta['camera_index']]),(1242,233))
            draw=ImageDraw.Draw(image)
            text(draw,(1243,723),f"相机最新观测：{meta['camera_time']:05.2f} 秒  ·  采集间隔 0.1秒",20,MUTED)
            free,occupied,unknown=meta['counts']
            if meta['grid_index']>=0:
                text(draw,(1246,770),f'空闲 {free:,} 格    占用 {occupied:,} 格',22)
                text(draw,(1246,807),f'未知 {unknown:,} 格    边缘 {len(meta["edges"])} 条',22)
            else:
                kinds=[{'line':'直线','ray':'射线','segment':'线段'}[e['kind']] for e in meta['edges']]
                text(draw,(1246,770),'当前边缘信念：'+(' / '.join(kinds) or '尚未建立'),22)
                text(draw,(1246,807),'栅格尚未建立',22,MUTED)
            text(draw,(1246,855),f"机械臂运动段 {meta['moves']}   观测帧 {meta['frames']}   接触中止 {meta['safety_stops']}",20,MUTED)
            text(draw,(42,879),'场景全程回放；同步显示实际执行姿态',19,MUTED)
            legend=[(UNKNOWN,'未知'),(FREE,'已确认空闲')]+[(ACTORS[i],f'占用［实体{i}］') for i in (1,2,3)]
            xpos=26
            for color,label in legend:
                draw.rounded_rectangle((xpos,959,xpos+24,983),radius=4,fill=color)
                text(draw,(xpos+35,952),label,22)
                xpos+=265
            text(draw,(1400,954),'金色：边缘信念  ·  白色：相机',20,MUTED)
            if meta['grid_index'] >= 0:
                cutoff = meta['surface_finished_at'] if meta['surface_finished_at'] is not None else current
                quiet = max(0., 20. - (cutoff - meta['last_grid_gain_at']))
                window = ('尚未达到90%' if meta['coverage_90_at'] is None else
                          f"90%后续扫剩余 {max(0., 10. - (cutoff - meta['coverage_90_at'])):.1f}秒")
                exit_text = {'coverage_99_reached':'达到99%提前结束', 'surface_extra_time_elapsed':'90%后10秒窗口结束',
                             'surface_idle_timeout':'连续20秒无新增确认格', '':''}[meta['surface_exit_reason']]
                text(draw,(27,1010), f'{window}  ·  无新增超时剩余 {quiet:.1f}秒  ·  {exit_text or "未知格保持未知，继续尝试安全视角"}',21,MUTED)
            else:
                text(draw,(27,1010),'虚线及箭头表示直线／射线的延长方向；闭合后显示有限边界。遮挡或缺测格保留未知。',21,MUTED)
            if k in previews:
                image.save(OUTPUT/f'preview-{previews[k]:02d}.png')
            if encoder is not None:
                encoder.stdin.write(image.tobytes())
            if sequence%240==0:
                print(f'离线渲染 {sequence+1}/{len(frames)} 帧；模拟时间 {current:.2f} 秒',flush=True)
    finally:
        if renderer is not None:
            renderer.close()
        if encoder is not None:
            encoder.stdin.close()
            status=encoder.wait()
            if status:
                raise RuntimeError(f'视频编码失败，退出码{status}')
        archive.close()
    print(f'离线合成完成，耗时 {time.monotonic()-started:.1f} 秒',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='三障碍真实扫描的独立快照录制与离线合成')
    parser.add_argument('action',choices=['capture','preview','render'])
    parser.add_argument('--height',type=int,choices=(1,3),required=True)
    args=parser.parse_args()
    FACTOR=args.height
    OUTPUT=ROOT / ('three-obstacle' if FACTOR == 1 else 'three-high-obstacle')
    if args.action=='capture':
        capture_run()
    else:
        render_video(preview_only=args.action=='preview')
