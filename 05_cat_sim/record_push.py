"""Record the arm sweeping every object off the platform to results/cat_sim.gif
(third-person). Reuses the push logic from push.py."""

import os

import numpy as np
import mujoco
from PIL import Image

import push as P

M = P.M
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
HH, WW, EVERY = 300, 400, 10

data = mujoco.MjData(M)
for _ in range(1000 * P.SCALE):
    mujoco.mj_step(M, data)

cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [0.20, 0.0, 0.04]; cam.distance = 0.6
cam.azimuth = 120; cam.elevation = -22
opt = mujoco.MjvOption()
frames = []


def shot(r, n=1):
    r.update_scene(data, camera=cam, scene_option=opt)
    frames.extend([r.render().copy()] * n)


def adr(name):
    return M.jnt_qposadr[M.body(name).jntadr[0]]


with mujoco.Renderer(M, HH, WW) as r:
    shot(r, 8)

    def run_path(wps, hold=120):
        for wp in wps:
            cur = data.ctrl[:6].copy(); tgt = np.asarray(wp)
            n = max(int(np.abs(tgt - cur).max() / 0.005), 1)
            for i in range(1, n + 1):
                rr = i / n; s = rr * rr * (3.0 - 2.0 * rr)   # smoothstep ease in/out
                data.ctrl[:6] = cur + (tgt - cur) * s
                for _ in range(P.SCALE):
                    mujoco.mj_step(M, data)
                if i % EVERY == 0:
                    shot(r)
        for k in range(hold * P.SCALE):
            mujoco.mj_step(M, data)
            if k % (EVERY * P.SCALE) == 0:
                shot(r)

    HOME = (0.0, -0.8, 0.6, 0.6, 0.0, P.GRIP_CLOSED)
    seed = HOME
    for name, gname in P.OBJS.items():
        a = adr(name)
        if data.qpos[a + 2] < 0.045:
            continue
        px, py = float(data.qpos[a]), float(data.qpos[a + 1])
        hh, rx, ry = P.obj_info(M.geom(gname).id)
        contact, pz, dirv, edge, dist = P.best_push_point(px, py, hh, rx, ry)
        edge_xy = {"+x": (P.PX1, py), "-x": (P.PX0, py),
                   "+y": (px, P.PY1), "-y": (px, P.PY0)}[edge]
        rr = rx if abs(dirv[0]) > 0 else ry
        end = np.array(edge_xy) + dirv * 0.04 - dirv * rr
        if np.linalg.norm(end) > 0.29:
            end = end / np.linalg.norm(end) * 0.29
        gap = 0.05; pre = contact - dirv * gap
        run_path([HOME, P.ik([*pre, pz + 0.07], seed),    # raise -> over stand-off point
                  P.ik([*pre, pz], seed)], hold=60)        # descend to contact height, clear
        run_path([P.ik([*contact, pz], seed),             # sweep in level to the surface...
                  P.ik([*end, pz], seed)], hold=200)       # ...and push it off the edge
    run_path([HOME], hold=40)
    shot(r, 12)

swept = sum(1 for n in P.OBJS if data.qpos[adr(n) + 2] < 0.045)
imgs = [Image.fromarray(f) for f in frames]
imgs[0].save(os.path.join(OUT, "cat_sim.gif"), save_all=True,
             append_images=imgs[1:], duration=45, loop=0)
print(f"wrote results/cat_sim.gif ({len(frames)} frames, swept {swept}/{len(P.OBJS)})")
