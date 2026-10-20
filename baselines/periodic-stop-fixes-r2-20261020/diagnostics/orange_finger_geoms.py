"""第1步：橙色首次可抓取评估的同一状态下，列出抬升路线上每个机器人几何体到持物盒的距离。
对比过盈 0.5mm / 0.1mm；只读计算，算完还原，再交回原 plan_grasp 继续。"""
import json, sys, copy
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE / 'geoms.json'

def install():
    import numpy as np, mujoco
    globals()["np"] = np
    import planning, simulation
    original_plan = planning.PlatformScan.plan_grasp
    done = {'flag': False}

    def probe(planner, robot, squeeze):
        simulation.GRASP_SQUEEZE = squeeze
        target = planner.target
        end = target.center + .055 * planner.plane.normal
        forecast = copy.copy(planner)
        forecast.obstacles = [o for o in planner.obstacles if o.identifier == target.identifier]
        rows = []
        for k, pose in enumerate(robot.grasp_pose_candidates(target)[:3]):
            check = lambda q, **kw: forecast.check_grasp_route(robot, pose, target, q, **kw)
            interval = robot._grasp_patch_interval(target, pose.rotation, pose.position)
            width = interval[1] - interval[0]
            reference = robot._grasp_angle(width)
            unc = float(abs(pose.rotation[:, 0]) @ target.error_xyz)
            goal = robot._grasp_ik(pose.position, pose.rotation, robot.joints, reference_angle=reference,
                                   jaw_angle=reference, rotation_tolerance=.04)
            opened = robot._grasp_ik(pose.position, pose.rotation, goal,
                                     reference_angle=robot._grasp_angle(width + .006 + 2 * unc),
                                     jaw_angle=robot._grasp_angle(width + .006 + 2 * unc))
            close = robot._grasp_close_path(opened, pose, robot._grasp_angle(width - squeeze),
                                            anchor=(interval, unc, width + .002))
            cend = close[-1].copy()
            robot._grasp_attachment = None
            seated = robot._seat_grasp(cend, target)
            attach = robot._grasp_attachment
            point, _ = robot.grasp_reference(cend)
            lift = robot._grasp_line(cend, end - (seated - point), reference_angle=reference)
            local_error = attach[3]
            half = np.full(3, target.side / 2) + local_error
            dm, dd, proxy = robot.distance_model, robot.distance_data, robot.distance_proxy
            worst = {}
            totals = []
            for q in lift:
                totals.append(float(check(q, motion=np.zeros(6), carrying=True, contact=True)))
                center, rotation = robot.grasp_geometry(q, pose, target)
                dd.qpos[:6] = q; dd.qvel[:] = 0.
                mujoco.mj_fwdPosition(dm, dd)
                dm.geom_size[proxy] = half
                dm.geom_rbound[proxy] = np.linalg.norm(half)
                dd.geom_xpos[proxy] = center
                dd.geom_xmat[proxy] = rotation.ravel()
                for g in robot.route_geoms:
                    dist = float(mujoco.mj_geomDistance(dm, dd, int(g), proxy, .01, None))
                    name = mujoco.mj_id2name(robot.model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or f'geom{int(g)}'
                    if dist < .002 and (name not in worst or dist < worst[name]):
                        worst[name] = dist
            rows.append(dict(pose_index=k, width_mm=1000 * width, close_end_jaw=float(cend[5]),
                             reference_jaw=float(reference), lift_jaw=float(lift[0][5]),
                             attachment_local_error_mm=(1000 * np.asarray(local_error)).tolist(),
                             target_error_xyz_mm=(1000 * target.error_xyz).tolist(),
                             total_check_min_mm=1000 * min(totals),
                             geoms_within_2mm={n: round(1000 * v, 4) for n, v in sorted(worst.items(), key=lambda x: x[1])}))
        return rows

    def plan_grasp(self, robot, *, diagnose=True):
        if not done['flag'] and self.target is not None and not np.any(self.target.error_xyz > .001):
            done['flag'] = True
            keep = (simulation.GRASP_SQUEEZE, getattr(robot, '_grasp_attachment', None),
                    getattr(robot, '_prepared_grasp', None), getattr(robot, '_planning_deadline', None))
            robot._planning_deadline = None
            out = dict(simulation_time=float(robot.data.time))
            try:
                for s in (.0005, .0001):
                    out[f'squeeze_{s*1000:.1f}mm'] = probe(self, robot, s)
                    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
            except Exception:
                import traceback; out['error'] = traceback.format_exc()
                OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
            finally:
                simulation.GRASP_SQUEEZE = keep[0]
                robot._grasp_attachment, robot._prepared_grasp, robot._planning_deadline = keep[1], keep[2], keep[3]
            print('DIAG_DONE', OUT, flush=True)
        return original_plan(self, robot, diagnose=diagnose)

    planning.PlatformScan.plan_grasp = plan_grasp

if __name__ == '__main__':
    sys.path[:0] = [str(HERE / 'workspace/gpu/runtime'), str(HERE / 'workspace/gpu'), str(HERE)]
    import numpy as np  # noqa
    import run_suite
    install()
    run_suite.one('target-control/orange')
