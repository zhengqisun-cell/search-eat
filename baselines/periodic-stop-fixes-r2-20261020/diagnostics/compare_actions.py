import json, sys
import numpy as np
X = sys.argv[1]
RUNS = [('orig', 'target-size-stop-periodic-20261019'), ('r1', 'periodic-stop-fixes-20261020-r1'),
        ('r2', 'periodic-stop-fixes-20261020-r2'), ('r2b', 'periodic-stop-fixes-20261020-r2b')]
CASES = ['no-target/repeat-01', 'no-target/repeat-02', 'no-target/repeat-03',
         'target-control/blue', 'target-control/green', 'target-control/orange']
def axis(rot):
    x = np.asarray(rot)[:, 0]
    i = int(np.argmax(abs(x)))
    return ('+' if x[i] > 0 else '-') + 'XYZ'[i]
out = {}
for case in CASES:
    out[case] = {}
    for tag, d in RUNS:
        p = f'{X}/{d}/results/{case}/test-01/'
        r = json.load(open(p + 'result.json')); m = json.load(open(p + 'metrics.json'))
        stages = json.load(open(p + 'stages.json'))
        t = lambda name: [round(s.get('time', s.get('simulation_time', 0)), 1) for s in stages if s['stage'] == name]
        pushes = []
        for a, ts in zip([a for a in r['actions'] if a['action'] == 'push'], t('push')):
            pr = a.get('prediction', {})
            pushes.append(dict(t=ts, obs=pr.get('obstacle_id'), dir=pr.get('direction'),
                               mm=round(1000 * (pr.get('distance_m') or 0)),
                               moved_mm=None if pr.get('predicted_motion_m') is None else round(1000 * pr['predicted_motion_m'], 1),
                               goal=pr.get('objective'), status=a.get('status')))
        obs = sum(1 for x in r['decisions'] if x.get('action') == 'target_observation')
        needs = [x['need']['purpose'] for x in r['decisions'] if x.get('action') == 'planning_need']
        gc = r.get('grasp_command')
        g = None
        if gc:
            gs = {s['stage']: round(s['time'], 1) for s in r['grasp_report']['stages']}
            g = dict(close_axis=axis(gc['pose']['rotation']), approach=gs.get('grasp_approach'), hold=gs.get('grasp_hold'),
                     evals=len(r.get('grasp_evaluations') or []))
        out[case][tag] = dict(status=r['status'], cpu=round(m['compute_wall_seconds']), sim=round(m['simulation_time'], 1),
                              scan_end=(t('assess') or [None])[0], first_seen=m.get('first_target_seen_simulation_time') and round(m['first_target_seen_simulation_time'], 1),
                              target_obs=obs, planning_needs=needs, pushes=pushes, grasp=g,
                              search_stop_t=None if not r.get('search_stop') else round(r['search_stop']['simulation_time'], 1))
json.dump(out, open(sys.argv[2], 'w'), ensure_ascii=False, indent=1)
for case, runs in out.items():
    print('=====', case)
    for tag, v in runs.items():
        ps = ' '.join(f"[{p['t']}s 障碍{p['obs']} {p['dir']} {p['mm']}mm/{p['moved_mm']} {p['goal']}]" for p in v['pushes'])
        g = v['grasp']
        print(f"{tag:4} {v['status']:24} sim={v['sim']} cpu={v['cpu']} 扫描完={v['scan_end']} 首见={v['first_seen']} 补观测={v['target_obs']} 需求={v['planning_needs']}")
        print(f"      推动: {ps or '-'}")
        if g: print(f"      抓取: 闭爪轴={g['close_axis']} 接近={g['approach']}s 保持={g['hold']}s")
