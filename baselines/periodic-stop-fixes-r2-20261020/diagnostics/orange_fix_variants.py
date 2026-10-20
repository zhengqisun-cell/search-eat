"""离线定位：在橙色首次 plan_grasp 的同一状态下，分别关闭修复 1/4/5 重算无其他障碍抓取预检。
不改变算法文件；只在本进程内临时替换，算完立即还原，再交回原 plan_grasp 继续运行。"""
import json, sys, time, traceback
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE / 'variants.json'

def install():
    import numpy as np
    import planning, simulation
    original_plan = planning.PlatformScan.plan_grasp
    original_close = simulation.Simulation._grasp_close_path
    original_bound = simulation._box_separation_lower_bound
    squeeze = simulation.GRASP_SQUEEZE
    done = {'flag': False}

    def no_anchor(self, start, pose, jaw_angle, anchor=None):
        return original_close(self, start, pose, jaw_angle, anchor=None)

    def lift_profile(robot, planner, pose, end, target):
        prepared = getattr(robot, '_prepared_grasp', None)
        return None

    def variant(name, planner, robot):
        if name in ('B_no_anchor', 'D_no_anchor_squeeze01'):
            simulation.Simulation._grasp_close_path = no_anchor
        if name in ('C_squeeze01', 'D_no_anchor_squeeze01'):
            simulation.GRASP_SQUEEZE = .0001
        if name == 'E_no_box_bound':
            simulation._box_separation_lower_bound = lambda *a, **k: -np.inf
        saved_eval = list(getattr(planner, 'grasp_evaluations', []) or [])
        saved_routes = list(getattr(planner, '_grasp_clearance_routes', []) or [])
        saved_prepared = getattr(robot, '_prepared_grasp', None)
        deadline = getattr(robot, '_planning_deadline', None)
        robot._planning_deadline = None
        tick = time.monotonic()
        try:
            command = original_plan(planner, robot)
            evals = planner.grasp_evaluations
            detail = []
            # 对每个候选姿态额外记录：合爪终点相对名义的偏移、抬升各路点静态间隙。
            target = planner.target
            end = target.center + .055 * planner.plane.normal
            forecast = __import__('copy').copy(planner)
            forecast.obstacles = [o for o in planner.obstacles if o.identifier == target.identifier]
            for pose in robot.grasp_pose_candidates(target):
                check = lambda q, **kw: forecast.check_grasp_route(robot, pose, target, q, **kw)
                r = robot.preview_grasp(pose, end, target, clearance=check)
                row = dict(status=r.status, reason=r.reason)
                p = getattr(robot, '_prepared_grasp', None)
                # preview 失败时 _prepared_grasp 不更新，自己重算 close/lift 只为记录。
                try:
                    interval = robot._grasp_patch_interval(target, pose.rotation, pose.position)
                    width = interval[1] - interval[0]
                    reference = robot._grasp_angle(width)
                    unc = float(abs(pose.rotation[:, 0]) @ target.error_xyz)
                    goal = robot._grasp_ik(pose.position, pose.rotation, robot.joints, reference_angle=reference,
                                           jaw_angle=reference, rotation_tolerance=.04)
                    opening = robot._grasp_angle(width + .006 + 2 * unc)
                    opened = robot._grasp_ik(pose.position, pose.rotation, goal, reference_angle=opening, jaw_angle=opening)
                    anchor = (interval, unc, width + .002)
                    close = simulation.Simulation._grasp_close_path(robot, opened, pose,
                                robot._grasp_angle(width - simulation.GRASP_SQUEEZE), anchor=anchor)
                    cend = close[-1].copy()
                    seated = robot._seat_grasp(cend, target)
                    point, _ = robot.grasp_reference(cend)
                    lift = robot._grasp_line(cend, end - (seated - point), reference_angle=reference)
                    row.update(width_mm=1000 * width, uncertainty_mm=1000 * unc,
                               close_end_point_offset_mm=(1000 * (point - pose.position)).tolist(),
                               seated_minus_point_mm=(1000 * (seated - point)).tolist(),
                               close_end_jaw=float(cend[5]), lift_jaw_first=float(lift[0][5]) if lift is not None else None,
                               lift_len=None if lift is None else len(lift))
                    if lift is not None:
                        stat = [float(check(q, motion=np.zeros(6), carrying=True, contact=True)) for q in lift]
                        row['lift_static_clearance_mm'] = [round(1000 * s, 4) for s in stat]
                        cstat = [float(check(q, motion=np.zeros(6), carrying=False, contact=True)) for q in close]
                        row['close_static_min_mm'] = round(1000 * min(cstat), 4)
                except Exception as error:
                    row['detail_error'] = repr(error)
                detail.append(row)
            return dict(variant=name, seconds=time.monotonic() - tick,
                        command_found=command is not None,
                        evaluations=[dict(status=e.get('status'), reason=e.get('reason'),
                                          obstacle_free_status=e.get('obstacle_free_status'),
                                          blocking_stages=e.get('blocking_stages')) for e in evals],
                        detail=detail)
        except Exception:
            return dict(variant=name, error=traceback.format_exc())
        finally:
            simulation.Simulation._grasp_close_path = original_close
            simulation.GRASP_SQUEEZE = squeeze
            simulation._box_separation_lower_bound = original_bound
            planner.grasp_evaluations, planner._grasp_clearance_routes = saved_eval, saved_routes
            robot._prepared_grasp = saved_prepared
            robot._planning_deadline = deadline

    def plan_grasp(self, robot, *, diagnose=True):
        if not done['flag'] and self.target is not None and not np.any(self.target.error_xyz > .001):
            done['flag'] = True
            rows = [dict(simulation_time=float(robot.data.time), joints=robot.joints.tolist(),
                         target=self.target.to_dict(), obstacle_ids=[o.identifier for o in self.obstacles])]
            for name in ('A_fixed', 'B_no_anchor', 'C_squeeze01', 'D_no_anchor_squeeze01', 'E_no_box_bound'):
                rows.append(variant(name, self, robot))
                OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
            print('DIAG_DONE', OUT, flush=True)
        return original_plan(self, robot, diagnose=diagnose)

    planning.PlatformScan.plan_grasp = plan_grasp

if __name__ == '__main__':
    sys.path[:0] = [str(HERE / 'workspace/gpu/runtime'), str(HERE / 'workspace/gpu'), str(HERE)]
    import run_suite
    import numpy as np  # noqa
    install()
    run_suite.one('target-control/orange')
