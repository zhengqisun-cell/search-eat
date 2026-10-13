"""隔离GPU候选生成和可选栅格更新；推动控制与验收沿用CPU版本。"""
import argparse
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ROOT = BASE/'experiments/grasp-stage-20261003'
RUNTIME = HERE/'runtime'
sys.path.insert(0,str(RUNTIME))
from gpu_backend import serve,request

def probe(output):
    import simulation,planning
    source = ROOT/'long-first-clear-20261006'
    spec = importlib.util.spec_from_file_location('gpu_archived_probe',ROOT/'offline-online-push-20261005/probe.py')
    helper = importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    helper.SOURCE = source/'uniform-high'
    helper.Simulation = lambda **kw:simulation.Simulation(arm_motion='ideal',**kw)
    planner,robot,frame = helper.restore()
    saved = json.loads((source/'approach-budget-replay.json').read_text())
    pose = planning.PushStartPose(**saved['poses'][saved['selected_candidate_index']])
    selected = next(x for x in planner.obstacles if x.identifier==2)
    report = dict(source=str(helper.SOURCE),planner_uses_geometry_truth=False,environment_physics_included=False)
    try:
        started = time.monotonic()
        robot._planning_deadline = time.monotonic()+60.
        pool = robot._push_start_candidates(selected,pose.direction,.003,planner.vertices,
              planning.route_obstacles(planner.obstacles,planner.target),above=planner.target.center,
              seed_indices=[0,4,8,16])
        report.update(static_seconds=time.monotonic()-started,static_candidates=len(pool))
        robot._planning_deadline = None
        goal = robot._push_start_joints(pose)
        guard = lambda q,**kw:robot._start_pose_clearance(q,planner.vertices,
                              planning.route_obstacles(planner.obstacles,planner.target),**kw)
        tick = time.monotonic()
        path = robot._push_start_path(goal,guard,seconds=60.,tracking_error=robot.push_tracking_error,gpu=True)
        report.update(approach_seconds=time.monotonic()-tick,approach_found=path is not None,
                      approach_waypoints=0 if path is None else len(path))
        if path is not None:np.savez_compressed(output/'archived-gpu-path.npz',path=path,start=robot.joints,goal=goal)
        report['cpu_reference'] = json.loads((ROOT/'push-approach-budget60-20261006/archived-entry-replay.json').read_text())['route_calls'][0]
        print(json.dumps(report,ensure_ascii=False),flush=True)
    finally:
        robot.close();(output/'probe-result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

def full(case,output):
    # 先锁定隔离模块，再载入原夹具；多进程子进程同样优先导入隔离目录。
    import simulation,planning,observation,belief_motion,test_platform_scan
    spec = importlib.util.spec_from_file_location('gpu_mode_trial',ROOT/'arm-motion-switch-20261005/run_mode_trial.py')
    harness = importlib.util.module_from_spec(spec);spec.loader.exec_module(harness)
    harness.CODE = harness.trial.VARIANT = harness.trial.run_trial.CODE = RUNTIME
    sys.path.insert(0,str(RUNTIME))
    sys.argv = [str(HERE/'run_gpu.py'),'--case',case,'--arm-motion','ideal','--cpu-limit','12',
                '--output',str(output)]
    harness.main()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--action',choices=('probe','full'),required=True)
    parser.add_argument('--case',choices=('three','three-high','uniform-high'),default='three')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--gpu-grid',action='store_true',help='使用独立Warp依赖的GPU栅格更新；临界输入回CPU')
    args = parser.parse_args();args.output=args.output.resolve()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.action=='probe':args.output.mkdir(exist_ok=False)
    previous_grid = os.environ.get('SEARCH_EAT_GPU_GRID')
    if args.gpu_grid and importlib.util.find_spec('warp') is None:
        raise RuntimeError('GPU栅格需要通过PYTHONPATH显式提供隔离安装的Warp依赖')
    context = multiprocessing.get_context('spawn')
    ready,child = context.Pipe(duplex=False)
    auth = os.urandom(32);address = f'/tmp/search-eat-gpu-{os.getpid()}.sock'
    log_path = args.output.parent/(args.output.name+'-gpu-service.jsonl')
    audit_path = args.output.parent/(args.output.name+'-gpu-validation.jsonl')
    process = context.Process(target=serve,args=(address,auth,str(log_path),child),name='GPU candidate service')
    tick = time.monotonic();process.start();child.close()
    if not ready.poll(30.):
        process.terminate();process.join();raise RuntimeError('GPU初始化超时')
    status = ready.recv();ready.close()
    if not status['ready']:process.join();raise RuntimeError(status['error'])
    print('GPU_SERVICE',json.dumps(status),flush=True)
    os.environ['SEARCH_EAT_GPU_GRID'] = '1' if args.gpu_grid else '0'
    os.environ['SEARCH_EAT_GPU_ADDRESS'] = address
    os.environ['SEARCH_EAT_GPU_AUTH'] = auth.hex()
    os.environ['SEARCH_EAT_GPU_AUDIT'] = str(audit_path)
    try:
        probe(args.output) if args.action=='probe' else full(args.case,args.output)
    finally:
        try:request(dict(kind='close'))
        finally:
            process.join(timeout=10.)
            if process.is_alive():process.terminate();process.join()
            for name in ('SEARCH_EAT_GPU_ADDRESS','SEARCH_EAT_GPU_AUTH','SEARCH_EAT_GPU_AUDIT'):
                os.environ.pop(name,None)
            if previous_grid is None:os.environ.pop('SEARCH_EAT_GPU_GRID',None)
            else:os.environ['SEARCH_EAT_GPU_GRID']=previous_grid
            Path(address).unlink(missing_ok=True)
            summary = dict(backend='cuMotion 1.1.0 CUDA 13',single_gpu_service=True,
                           maximum_cpu_cores=12,gpu_grid=args.gpu_grid,case=args.case,action=args.action,
                           wall_seconds=time.monotonic()-tick,service_log=str(log_path),validation_log=str(audit_path))
            (args.output.parent/(args.output.name+'-gpu-run.json')).write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':main()
