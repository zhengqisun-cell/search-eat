"""Spurious-zero rate of mj_geomDistance(box finger, box obstacle) along the 25.923 s route. Usage: <runtime>"""
import sys
sys.path.insert(0, sys.argv[1])
import mujoco, numpy as np
class _R:
    def __init__(self, *a, **k): pass
    def close(self): pass
mujoco.Renderer = _R
import simulation
robot = simulation.Simulation(planning_only=True, arm_motion="ideal")
m, d, proxy = robot.distance_model, robot.distance_data, robot.distance_proxy
g = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_GEOM, "moving_finger_col")
s = np.array([-0.011700834918143388, 0.8307019280655084, -1.0634646289451268, 1.6580627293335335, 2.841206309382605, 0.0])
gq = np.array([0.399491887302198, -1.25, 0.4, 1.65, 1.5707963267948966, 0.0])
lo = np.array([0.20699905490208523, -0.04000052116849736, 0.025001318663055216]); hi = np.array([0.2530007352056842, 0.04000094810728802, 0.0950010249026235])
n = len(robot.route_geometry(gq, start=s)[0])
q0 = s + 15 / n * (gq - s); q1 = s + 16 / n * (gq - s); mid = (q0 + q1) * 0.5
def dist(q, low, high, distmax):
    m.geom_size[proxy] = np.maximum((high - low) * 0.5, 1e-9); m.geom_rbound[proxy] = np.linalg.norm(m.geom_size[proxy])
    d.qpos[:6] = q; d.qvel[:] = 0; mujoco.mj_fwdPosition(m, d)
    d.geom_xpos[proxy] = (low + high) * 0.5; d.geom_xmat[proxy] = np.eye(3).ravel()
    return mujoco.mj_geomDistance(m, d, g, proxy, distmax, None)
limit = robot.obstacle_margin + robot.route_radius[49] * (robot.route_joint_mask[49] @ np.abs(q1 - q0)) * 0.5
print("exact REF recursion input:", round(dist(mid, lo, hi, limit + 1e-6) * 1000, 4), "mm (true ~26.66 mm)")
rng = np.random.default_rng(1)
for label, flag in (("default", None), ("NATIVECCD disabled", mujoco.mjtDisableBit.mjDSBL_NATIVECCD)):
    saved = m.opt.disableflags
    if flag is not None:
        m.opt.disableflags |= flag
    zeros = 0; N = 2000
    for _ in range(N):
        e = rng.normal(0, 1e-6, 3); qe = mid + rng.normal(0, 1e-7, 6) * np.r_[1, 1, 1, 1, 1, 0]
        zeros += dist(qe, lo + e, hi + e, limit + 1e-6) == 0
    m.opt.disableflags = saved
    print(f"{label}: spurious 0 in {zeros}/{N} micro-perturbed queries ({zeros/N:.1%})")
print("mujoco", mujoco.__version__)
