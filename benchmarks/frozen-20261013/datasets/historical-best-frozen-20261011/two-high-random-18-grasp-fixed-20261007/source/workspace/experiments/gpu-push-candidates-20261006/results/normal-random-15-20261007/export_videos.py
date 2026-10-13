"""完整测试结束后串行回放全部场景，不占用测量阶段的GPU。"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RENDERER = ROOT / 'results/three-high-shadow-variants-20261006/render_english.py'


def save(name, value):
    path = HERE / name
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    save('video-process.json', dict(pid=os.getpid(), pgid=os.getpgrp()))
    save('video-request.json', dict(all_runs_including_failures=True, export_after_timed_tests=True,
         format='2560x1080, 15 fps, English labels, physical scene + occupancy + target belief + RGB',
         renderer=str(RENDERER), renderer_sha256=hashlib.sha256(RENDERER.read_bytes()).hexdigest()))
    suite_pid = json.loads((HERE / 'launcher-process.json').read_text())['pid']
    while True:
        active = json.loads((HERE / 'active-run.json').read_text()) if (HERE / 'active-run.json').exists() else {}
        if active.get('finished'):
            break
        status = Path(f'/proc/{suite_pid}/status')
        if not status.exists() or '\nState:\tZ' in status.read_text():
            save('video-progress.json', dict(status='blocked', reason='测试队列未正常结束；保留已有归档'))
            return
        time.sleep(10)
    records = json.loads((HERE / 'suite-progress.json').read_text())
    exports = json.loads((HERE / 'video-progress.json').read_text()).get('runs', []) if (HERE / 'video-progress.json').exists() else []
    for record in records:
        name = record['run_id']
        if any(r['run_id'] == name and r.get('verified') for r in exports):
            continue
        out = Path(record['archive'])
        started = time.monotonic()
        print('EXPORT', name, flush=True)
        with (HERE / f'{name}-render.log').open('w') as log:
            code = subprocess.run([sys.executable, str(RENDERER), '--output', str(out)], cwd=ROOT,
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        result = dict(run_id=name, export_exit_code=code, export_wall_seconds=time.monotonic()-started,
                      video=str(out / 'full-task-english.mp4'), verified=False)
        if code == 0:
            probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                '-show_entries', 'stream=width,height,avg_frame_rate,nb_frames,duration:format=duration',
                '-of', 'json', result['video']], capture_output=True, text=True)
            if probe.returncode == 0:
                metadata = json.loads(probe.stdout)
                stream = metadata['streams'][0]
                duration = float(metadata['format']['duration'])
                result.update(metadata=metadata, verified=bool(stream['width'] == 2560 and stream['height'] == 1080
                    and duration >= record['simulation_time'] and duration <= record['simulation_time']+1.2))
        exports = [r for r in exports if r['run_id'] != name] + [result]
        save('video-progress.json', dict(status='exporting', finished_exports=len(exports), total_runs=len(records), runs=exports))
        print('EXPORTED', json.dumps(result), flush=True)
    save('video-progress.json', dict(status='complete', finished_exports=len(exports), total_runs=len(records),
         verified_videos=sum(bool(r.get('verified')) for r in exports), runs=exports))
    print('VIDEOS_FINISHED', len(exports), flush=True)


if __name__ == '__main__':
    main()
