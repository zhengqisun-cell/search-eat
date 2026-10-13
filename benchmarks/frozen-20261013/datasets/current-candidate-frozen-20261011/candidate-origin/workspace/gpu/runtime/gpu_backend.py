"""一个常驻GPU候选生成服务；仅接收自身关节和相机信念盒，不提供碰撞许可。"""
from collections import OrderedDict
import hashlib
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import pickle
import time

import numpy as np

def available():
    return bool(os.environ.get('SEARCH_EAT_GPU_ADDRESS'))

def audit(**row):
    path = os.environ.get('SEARCH_EAT_GPU_AUDIT')
    if path:
        row.update(pid=os.getpid())
        descriptor = os.open(path,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
        try:os.write(descriptor,(json.dumps(row)+'\n').encode())
        finally:os.close(descriptor)

def request(message, deadline=None):
    address = os.environ['SEARCH_EAT_GPU_ADDRESS']
    auth = bytes.fromhex(os.environ['SEARCH_EAT_GPU_AUTH'])
    with Client(address, family='AF_UNIX', authkey=auth) as connection:
        connection.send(dict(message, request_deadline=deadline))
        if deadline is not None:
            from planning import check_planning_deadline
            while not connection.poll(.05):
                check_planning_deadline(deadline)
            check_planning_deadline(deadline)
        answer = connection.recv()
    if answer.get('expired'):
        from planning import PlanningExpired
        raise PlanningExpired
    if 'error' in answer:
        raise RuntimeError('GPU候选计算失败：'+answer['error'])
    return answer

class Backend:
    def __init__(self):
        import cumotion as c
        self.c = c
        root = Path(__file__).resolve().parents[1]
        self.robot = c.load_robot_from_file(str(root/'so101.xrdf'),str(root/'so101.urdf'))
        self.world = c.create_world()
        self.view = self.world.add_world_view()
        self.handles = []
        config = c.create_default_collision_free_ik_solver_config(self.robot,'fixed_finger_push',self.view)
        for name,value in (('num_seeds',64),('max_reattempts',0),('task_space_position_tolerance',.0001)):
            assert config.set_param(name,value),name
        self.ik = c.create_collision_free_ik_solver(config)
        config = c.create_default_trajectory_optimizer_config(self.robot,'fixed_finger_push',self.view)
        for name,value in (('trajopt/num_seeds',12),('ik/max_reattempts',0)):
            assert config.set_param(name,value),name
        self.path = c.create_trajectory_optimizer(config)
        self.cache = OrderedDict()

    def update(self, boxes, extra=0.):
        c = self.c
        for handle in self.handles:self.world.remove_obstacle(handle)
        self.handles = []
        for low,high in boxes:
            low,high = np.asarray(low)-extra,np.asarray(high)+extra
            obstacle = c.create_obstacle(c.Obstacle.Type.CUBOID)
            obstacle.set_attribute(c.Obstacle.Attribute.SIDE_LENGTHS,np.maximum(high-low,1e-8))
            self.handles.append(self.world.add_obstacle(obstacle,c.Pose3.from_translation((low+high)/2)))
        self.view.update()

    def calculate(self, message):
        key = hashlib.sha256(pickle.dumps(message,protocol=5)).digest()
        if key in self.cache:
            self.cache.move_to_end(key)
            return dict(self.cache[key],cache_hit=True)
        tick = time.monotonic()
        self.update(message['boxes'],message.get('extra_margin',0.))
        c = self.c
        if message['kind']=='ik':
            points = [[np.asarray(point)] for point in message['points']]
            local = [[np.array([-1.,0.,0.])] for _ in points]
            world = [[np.asarray(message['direction'])] for _ in points]
            target = c.CollisionFreeIkSolver.TaskSpaceTargetArray(
                c.CollisionFreeIkSolver.TranslationConstraintArray.target(points),
                c.CollisionFreeIkSolver.OrientationConstraintArray.axis(local,world,np.deg2rad(13.)))
            answers = self.ik.solve_array(target)
            seeds = []
            for index in range(answers.num_problems()):
                result = answers.problem(index)
                for q in result.cspace_positions():
                    value = np.asarray(q).copy()
                    if all(np.linalg.norm(value-old)>.04 for old in seeds):seeds.append(value)
            answer = dict(seeds=seeds,problems=len(points),successful_problems=answers.num_successes())
        elif message['kind']=='path':
            result = self.path.plan_to_cspace_target(np.asarray(message['start'])[:5],
                     c.TrajectoryOptimizer.CSpaceTarget(np.asarray(message['goal'])[:5]))
            points = None
            if result.status()==c.TrajectoryOptimizer.Results.Status.SUCCESS:
                trajectory = result.trajectory();domain = trajectory.domain()
                sample = np.array([trajectory.eval(t) for t in np.linspace(domain.lower,domain.upper,129)])
                points = np.column_stack((sample,np.full(len(sample),message['start'][5])))
                # 最终交接与CPU原关节目标一致；连接段也交给原连续几何检查。
                points = np.vstack((message['start'],points,message['goal']))
            answer = dict(path=points,status=str(result.status()))
        else:raise ValueError('未知GPU请求种类')
        answer.update(compute_seconds=time.monotonic()-tick,cache_hit=False)
        self.cache[key] = answer
        while len(self.cache)>128:self.cache.popitem(last=False)
        return answer

def serve(address, auth, log_path, ready):
    os.umask(0o077)
    try:
        os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
        tick = time.monotonic();backend = Backend()
        with Listener(address,family='AF_UNIX',authkey=auth,backlog=64) as listener:
            ready.send(dict(ready=True,initialization_seconds=time.monotonic()-tick,pid=os.getpid()))
            ready.close()
            with Path(log_path).open('a',buffering=1) as log:
                while True:
                    with listener.accept() as connection:
                        message = connection.recv()
                        if message['kind']=='close':
                            connection.send(dict(closed=True));return
                        tick = time.monotonic()
                        request_deadline = message.pop('request_deadline',None)
                        try:
                            answer = (dict(expired=True) if request_deadline is not None and tick >= request_deadline
                                      else backend.calculate(message))
                        except Exception as error:answer = dict(error=repr(error))
                        row = dict(kind=message['kind'],compute_seconds=answer.get('compute_seconds'),
                                   cache_hit=answer.get('cache_hit'),wall_seconds=time.monotonic()-tick,
                                   seeds=len(answer.get('seeds',[])),path_points=0 if answer.get('path') is None
                                   else len(answer['path']),error=answer.get('error'))
                        row['expired'] = bool(answer.get('expired'))
                        log.write(json.dumps(row)+'\n')
                        try:connection.send(answer)
                        except (BrokenPipeError,EOFError,ConnectionResetError):pass
    except Exception as error:
        try:ready.send(dict(ready=False,error=repr(error)))
        except (BrokenPipeError,OSError):pass
        raise
    finally:
        Path(address).unlink(missing_ok=True)
