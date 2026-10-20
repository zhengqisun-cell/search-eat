"""对 replay_grasp.py 跑一组扰动；从 DUMP 逐步日志统计目标与非夹垫几何体的接触。
用法: sweep2.py <python> <runtime> <cases.json> <result.json> <case_id> <out.json> <workers>"""
import json, re, subprocess, sys, os, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
py, runtime, cases, result, case, out, workers, base_path = sys.argv[1:9]
base = json.load(open(base_path))
tool = Path(__file__).resolve().parents[2] / 'periodic-stop-fixes-20261020/diagnostics/replay_grasp.py'
variants = [{}] + [{'target_dx': s * v} for v in (.0005, .001) for s in (1, -1)] \
         + [{'target_dy': s * v} for v in (.0002, .0005, .001, .002) for s in (1, -1)] \
         + [{'target_yaw_deg': s * v} for v in (2., 5.) for s in (1, -1)]
def run(v):
    with tempfile.NamedTemporaryFile(suffix='.json', delete=False, dir=Path(out).parent) as f:
        dump = f.name
    env = dict(os.environ, DUMP=dump)
    p = subprocess.run([py, str(tool), runtime, cases, result, case, json.dumps({**base, **v})],
                       capture_output=True, text=True, timeout=1800, env=env)
    text = p.stdout + p.stderr
    status = re.search(r'RESULT: (\S+) ?(.*)', text)
    force = re.search(r'"maximum_contact_force": ([0-9.e-]+)', text)
    hold = re.search(r'"same_entity_hold_seconds": ([0-9.e-]+)', text)
    other = {}
    try:
        for e in json.load(open(dump)):
            for name, fz in e['other']:
                other[name] = max(other.get(name, 0.), fz)
        os.unlink(dump)
    except Exception as error:
        other = {'dump_error': repr(error)}
    return dict(perturbation=v, status=status.group(1) if status else None,
                reason=status.group(2) if status else text[-400:],
                max_force=float(force.group(1)) if force else None,
                same_entity_hold=float(hold.group(1)) if hold else None, other_target_contacts=other)
with ThreadPoolExecutor(int(workers)) as pool:
    rows = list(pool.map(run, variants))
json.dump(rows, open(out, 'w'), ensure_ascii=False, indent=1)
for r in rows:
    print(json.dumps(r, ensure_ascii=False), flush=True)
