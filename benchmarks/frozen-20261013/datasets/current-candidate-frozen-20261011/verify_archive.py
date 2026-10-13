"""当前候选冻结存档的只读核验；不导入算法、不启动仿真、不恢复文件。"""
from pathlib import Path
import argparse
import hashlib
import json
import time
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify(check_originals=False):
    manifest = read(ROOT / 'manifest.json')
    errors, checks, hashes = [], [], {}
    if digest(ROOT / 'manifest.json') != (ROOT / 'manifest.sha256').read_text().split()[0]:
        errors.append('manifest.json SHA256不一致')
    seal = ROOT / 'seal.sha256'
    if seal.exists():
        for line in seal.read_text().splitlines():
            expected, name = line.split(maxsplit=1)
            if digest(ROOT / name.lstrip('*')) != expected:
                errors.append('管理文件变化：' + name)
    for item in manifest['files']:
        path = ROOT / item['path']
        valid = path.is_file() and not path.is_symlink() and path.stat().st_size == item['size']
        hashes[item['path']] = digest(path) if valid else None
        if hashes[item['path']] != item['sha256']:
            errors.append('副本缺失或变化：' + item['path'])
        source = Path(item['source'])
        if check_originals and (not source.is_file() or digest(source) != item['sha256']):
            errors.append('来源变化：' + str(source))
        if path.exists() and source.exists() and (path.stat().st_dev, path.stat().st_ino) == (source.stat().st_dev, source.stat().st_ino):
            errors.append('副本与来源是硬链接：' + item['path'])
    for item in manifest['frozen_inputs']:
        if hashes.get(item['snapshot_path']) != item['original_expected_sha256']:
            errors.append('原212项冻结输入身份变化：' + item['original_path'])
    for item in manifest['candidate_byte_identity']:
        if hashes.get(item['candidate_snapshot']) != hashes.get(item['regression_snapshot']):
            errors.append('原候选与回归副本源码配置不一致：' + item['candidate_snapshot'])
    summary = read(ROOT / 'records/summary.json')
    counts = dict(localization=0, grasp=0, safety=0, joint=0, safe_grasp=0, timeout=0)
    for case in manifest['cases']:
        folder = ROOT / 'records/results' / case['case_id'] / 'test-01'
        metrics = read(folder / 'metrics.json')
        with np.load(folder / 'recording.npz', allow_pickle=False) as record:
            times, states = record['physics_times'], record['physics_states']
            initial_hash = hashlib.sha256(states[0].tobytes()).hexdigest()
            monotonic = bool(np.all(np.diff(times) > 0))
            finite = bool(np.isfinite(states).all())
            complete = bool(len(times) == len(states) and abs(times[0]) <= 1e-8
                            and abs(times[-1] - metrics['simulation_time']) <= 1e-7)
            occupancy = 'grid_states' in record.files
        with zipfile.ZipFile(folder / 'recording.npz') as archive:
            with archive.open('rgb.npy') as stream:
                version = np.lib.format.read_magic(stream)
                rgb_shape = np.lib.format._read_array_header(stream, version)[0]
            crc = archive.testzip() is None
        pairing = {}
        for name, ref in case['reference_archives'].items():
            expected = ref['initial_state_matches_pre_fix_81']
            match = None if 'recording.npz' in ref['missing_raw_files'] else initial_hash == ref['initial_state_sha256']
            pairing[name] = match == expected
        loc, grasp, safety = metrics['target_position_confirmed'], metrics['grasp_success'], metrics['safety_acceptance']['passed']
        for key, value in [('localization', loc), ('grasp', grasp), ('safety', safety),
                           ('joint', loc and grasp and safety), ('safe_grasp', grasp and safety), ('timeout', metrics['timed_out'])]:
            counts[key] += int(value)
        passed = bool(monotonic and finite and complete and occupancy and crc and all(pairing.values())
                      and read(folder / 'test-verification.json')['all_checks_passed']
                      and read(folder / 'target-map-audit.json')['passed']
                      and read(folder / 'result.json')['status'] == metrics['status']
                      and len(rgb_shape) == 4 and rgb_shape[0] > 0 and rgb_shape[-1] == 3)
        checks.append(dict(case_id=case['case_id'], passed=passed, monotonic_physics=monotonic,
                           finite_physics=finite, full_episode=complete, occupancy_saved=occupancy,
                           recording_zip_crc=crc, rgb_shape=rgb_shape, frozen_initial_pairing=pairing))
        if not passed:
            errors.append('物理、相机、地图或初态核验失败：' + case['case_id'])
    expected_counts = dict(localization=63, grasp=44, safety=80, joint=43, safe_grasp=44, timeout=9)
    if len(checks) != 81 or summary['finished_runs'] != 81 or counts != expected_counts:
        errors.append('场数或原指标变化')
    return dict(all_checks_passed=not errors, errors=errors, verified_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                files=len(manifest['files']), bytes=sum(x['size'] for x in manifest['files']), audited_runs=len(checks),
                frozen_inputs=len(manifest['frozen_inputs']), source_and_config_files=len(manifest['candidate_byte_identity']),
                counts=counts, checks=checks, original_files_rechecked=check_originals,
                no_simulations_started=True, no_algorithm_files_changed=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-originals', action='store_true')
    args = parser.parse_args()
    result = verify(args.check_originals)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['all_checks_passed'] else 1)
