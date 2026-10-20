import json, sys
import numpy as np
X = sys.argv[1]
A, B = f'{X}/periodic-stop-fixes-20261020-r2', f'{X}/periodic-stop-fixes-20261020-r2b'
CASES = ['no-target/repeat-01', 'no-target/repeat-02', 'no-target/repeat-03',
         'target-control/blue', 'target-control/green', 'target-control/orange']
for case in CASES:
    pa, pb = f'{A}/results/{case}/test-01/', f'{B}/results/{case}/test-01/'
    ra, rb = np.load(pa + 'recording.npz'), np.load(pb + 'recording.npz')
    ta, sa, tb, sb = ra['physics_times'], ra['physics_states'], rb['physics_times'], rb['physics_states']
    n = min(len(ta), len(tb))
    same_t = np.abs(ta[:n] - tb[:n]) < 1e-9
    diff = np.max(np.abs(sa[:n] - sb[:n]), axis=1)
    bad = np.flatnonzero(~same_t | (diff > 1e-9))
    first = None if len(bad) == 0 else int(bad[0])
    tla, tlb = json.load(open(pa + 'timeline.json')), json.load(open(pb + 'timeline.json'))
    def stage_at(tl, t):
        times = [row['time'] for row in tl]
        i = max(0, int(np.searchsorted(times, t + 1e-9, side='right')) - 1)
        return tl[i]['stage']
    if first is None:
        print(f'{case}: 物理轨迹前 {n} 帧完全相同 (到 {ta[n-1]:.2f}s); 长度 {len(ta)} vs {len(tb)}')
    else:
        t = float(ta[first]) if same_t[first] else float(min(ta[first], tb[first]))
        print(f'{case}: 第 {first} 帧开始不同, t≈{t:.2f}s, 阶段 r2={stage_at(tla, t)} r2b={stage_at(tlb, t)}, 前一帧完全一致 ({float(ta[first-1]) if first else 0:.2f}s)')
