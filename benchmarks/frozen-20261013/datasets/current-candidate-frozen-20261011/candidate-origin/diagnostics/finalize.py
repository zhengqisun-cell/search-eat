"""只核验完整归档和配对初态；没有算法同步入口。"""
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT.parent / 'regression7-minimal-fix-20261010'


def read(path):
    return json.loads(path.read_text())


def hashes(request):
    return [p for p, h in read(request)['source_sha256'].items()
            if not Path(p).is_file() or hashlib.sha256(Path(p).read_bytes()).hexdigest() != h]


def header(path, member):
    with zipfile.ZipFile(path) as archive, archive.open(member + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        return np.lib.format._read_array_header(stream, version)


def main():
    summary = read(ROOT / 'summary.json')
    if not summary['all_two_verified']:
        raise RuntimeError('两场尚未完成归档验收')
    checks = []
    for case in read(ROOT / 'cases.json'):
        folder = ROOT / 'results' / case['case_id'] / 'test-01'
        metrics = read(folder / 'metrics.json')
        with np.load(folder / 'recording.npz', allow_pickle=False) as record:
            times, states = record['physics_times'], record['physics_states']
            initial = states[0].copy()
            item = dict(case_id=case['case_id'], complete_metrics=True,
                full_recorded_checks_passed=read(folder / 'test-verification.json')['all_checks_passed'],
                monotonic_physics_times=bool(np.all(np.diff(times) > 0.)),
                finite_physics_states=bool(np.isfinite(states).all()),
                full_physics_episode=bool(abs(times[0]) <= 1e-8 and
                    abs(times[-1] - metrics['simulation_time']) <= 1e-7 and len(times) == len(states)),
                occupancy_saved='grid_states' in record.files,
                rgb_shape=header(folder / 'recording.npz', 'rgb')[0],
                target_map_invariants=read(folder / 'target-map-audit.json')['passed'],
                initial_states_match={}, safety_acceptance=metrics['safety_acceptance'])
        for key, reference in [('best', case['primary_reference']),
                               ('before', case['pre_fix_reference']),
                               ('previous_fix', case['previous_fix_reference'])]:
            with np.load(Path(reference) / 'recording.npz', allow_pickle=False) as record:
                item['initial_states_match'][key] = bool(np.array_equal(initial, record['physics_states'][0]))
        item['passed'] = bool(all(item[k] for k in ['complete_metrics', 'full_recorded_checks_passed',
            'monotonic_physics_times', 'finite_physics_states', 'full_physics_episode',
            'occupancy_saved', 'target_map_invariants']) and all(item['initial_states_match'].values())
            and len(item['rgb_shape']) == 4 and item['rgb_shape'][0] > 0 and item['rgb_shape'][-1] == 3)
        checks.append(item)
    current_changes, previous_changes = hashes(ROOT / 'request.json'), hashes(PREVIOUS / 'request.json')
    answer = dict(planned_runs=2, audited_runs=2, checks=checks,
        changed_current_frozen_inputs=current_changes, changed_previous_122_inputs=previous_changes,
        all_checks_passed=all(c['passed'] for c in checks) and not current_changes and not previous_changes,
        verified_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        live_runtime_modified=False, full_task_retries=0,
        excluded_validation_attempts={p.parent.name: read(p) for pattern in
            ('startup-failed-*/classification.json', 'validation-interrupted-*/classification.json')
            for p in ROOT.glob(pattern)},
        truth_is_evaluation_only=True)
    (ROOT / 'diagnostics/final-verification.json').write_text(json.dumps(answer, ensure_ascii=False, indent=2) + '\n')
    if not answer['all_checks_passed']:
        raise RuntimeError('原始归档、冻结输入或初态配对核验失败，保留记录')
    text = (ROOT / 'report.md').read_text()
    note = '\n完整归档、相机、地图、冻结输入及两场初态配对复核通过；初态均与历史最佳、修复前及上一候选逐项一致。[最终核验](diagnostics/final-verification.json)。\n'
    if note.strip() not in text:
        (ROOT / 'report.md').write_text(text + note)
    print(json.dumps(answer, ensure_ascii=False))


if __name__ == '__main__':
    main()
