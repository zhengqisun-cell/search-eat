"""历史最佳冻结副本的只读核验；不导入算法、不启动仿真、不恢复或覆盖文件。"""
from pathlib import Path
import argparse,hashlib,json,zipfile,time
import numpy as np
ROOT=Path(__file__).resolve().parent

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()

def read(path):return json.loads(path.read_text())

def verify(check_originals=False):
 manifest=read(ROOT/'manifest.json');expected_manifest=(ROOT/'manifest.sha256').read_text().split()[0]
 errors=[];checks=[]
 if digest(ROOT/'manifest.json')!=expected_manifest:errors.append('manifest.json SHA256不一致')
 for item in manifest['files']:
  f=ROOT/item['path']
  if not f.is_file() or f.is_symlink() or f.stat().st_size!=item['size'] or digest(f)!=item['sha256']:
   errors.append('副本缺失或变化：'+item['path'])
  if check_originals and item['source']:
   source=Path(item['source'])
   if not source.is_file() or digest(source)!=item['sha256']:errors.append('来源变化：'+item['source'])
   elif f.exists() and (source.stat().st_dev,source.stat().st_ino)==(f.stat().st_dev,f.stat().st_ino):errors.append('硬链接：'+item['path'])
 for batch,meta in manifest['baselines'].items():
  evidence=read(ROOT/batch/'evidence.json')
  original_request=read(ROOT/batch/'records/request.json')
  for item in meta['source_identity']:
   if original_request['source_sha256'][item['original_path']]!=item['original_expected_sha256'] or digest(ROOT/item['snapshot_path'])!=item['original_expected_sha256']:
    errors.append('历史源码身份不一致：'+item['original_path'])
  counts={'localization':0,'grasp':0,'safety':0,'joint':0}
  for case in evidence['paired_cases']:
   folder=ROOT/case['frozen_record_path'];metrics=read(folder/'metrics.json');cached=case['cached_metrics'];passed=True
   if any(cached.get(k)!=v for k,v in metrics.items()):passed=False
   for origin,h in case['metric_source_sha256'].items():
    if digest(folder/Path(origin).name)!=h:passed=False
   if digest(folder/'scene.mjb')!=case['scene_mjb_sha256']:passed=False
   with np.load(folder/'recording.npz',allow_pickle=False) as record:
    times=record['physics_times'];states=record['physics_states'];initial=states[0]
    monotonic=bool(np.all(np.diff(times)>0));finite=bool(np.isfinite(states).all())
    complete=bool(len(times)==len(states) and abs(times[0])<=1e-8 and abs(times[-1]-metrics['simulation_time'])<=1e-7)
    initial_ok=hashlib.sha256(initial.tobytes()).hexdigest()==case['initial_state_sha256']
    occupancy='grid_states' in record.files
   with zipfile.ZipFile(folder/'recording.npz') as archive:
    with archive.open('rgb.npy') as stream:
     version=np.lib.format.read_magic(stream);shape=np.lib.format._read_array_header(stream,version)[0]
    crc_ok=archive.testzip() is None
   maps=read(folder/'target-map-audit.json').get('passed') is True
   rgb_ok=len(shape)==4 and shape[0]>0 and shape[-1]==3
   passed=bool(passed and monotonic and finite and complete and initial_ok and occupancy and crc_ok and maps and rgb_ok)
   row=dict(case_id=case['case_id'],passed=passed,monotonic_physics=monotonic,finite_physics=finite,full_episode=complete,
    original_frozen_initial_state=initial_ok,occupancy_saved=occupancy,rgb_shape=shape,recording_zip_crc=crc_ok,target_map_invariants=maps)
   checks.append(row)
   if not passed:errors.append('物理、初态或指标核验失败：'+case['case_id'])
   loc=cached['target_position_confirmed'] is True;grasp=cached['grasp_success'] is True;safety=cached['safety_acceptance']['passed'] is True
   for k,v in [('localization',loc),('grasp',grasp),('safety',safety),('joint',loc and grasp and safety)]:counts[k]+=int(v)
  meta['verified_complete_counts']=counts
 return dict(all_checks_passed=not errors,errors=errors,verified_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
  files=len(manifest['files']),bytes=sum(i['size'] for i in manifest['files']),audited_complete_runs=len(checks),checks=checks,
  baselines={b:{k:v for k,v in m.items() if k not in ['source_identity']} for b,m in manifest['baselines'].items()},
  original_files_rechecked=check_originals,no_simulations_started=True,no_algorithm_files_changed=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check-originals',action='store_true');args=parser.parse_args()
 result=verify(args.check_originals);print(json.dumps(result,ensure_ascii=False,indent=2));raise SystemExit(0 if result['all_checks_passed'] else 1)
