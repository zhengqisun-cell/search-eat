"""Record the interactive-perception sequence to a GIF from a fixed third-person
camera. Motion uses the same speed-limited joint interpolation as the viewer
(smooth, no jumps); the wall is pinned except during a deliberate push.

The arm DECIDES whether to push: if peeking already sees the whole target it
stops there; only a target left incomplete triggers the push. Pass a wall
half-height to compare:

    python record_reveal.py 0.065 reveal.gif        # tall wall  -> pushes
    python record_reveal.py 0.040 reveal_short.gif  # short wall -> no push
"""

import os
import sys

import numpy as np
import mujoco
from PIL import Image

import reveal as R

MODEL = R.MODEL
HH, WW = 240, 320
EVERY = 11
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

half = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10  # tall wall (FOV 29 needs it to occlude)
outfile = os.path.join(OUT_DIR, sys.argv[2] if len(sys.argv) > 2 else "reveal.gif")
MODEL.geom_size[R.WID][2] = half                       # set wall height
MODEL.body_pos[MODEL.body("wall_body").id][2] = half + 0.001

res = R.observe()

cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [0.18, -0.06, 0.05]
cam.distance = 0.85
cam.azimuth = 135
cam.elevation = -22
opt = mujoco.MjvOption()

data = mujoco.MjData(MODEL)
R._settle(data, res["scan"][0][0])
frames = []


def shot(r, n=1):
    r.update_scene(data, camera=cam, scene_option=opt)
    frames.extend([r.render().copy()] * n)


def run(r, target, wall_lock=None):
    for j, _ in enumerate(R.interp_steps(data, target, wall_lock=wall_lock)):
        if j % EVERY == 0:
            shot(r)


def run_fc(r, arm5, force, wy, speed=0.01):          # move arm holding a grip force
    cur = data.ctrl[:5].copy(); tgt = np.asarray(arm5[:5])
    n = max(int(np.abs(tgt - cur).max() / speed), 1)
    for i in range(1, n + 1):
        data.ctrl[:5] = cur + (tgt - cur) * (i / n)
        for _ in range(R.SCALE):
            data.qfrc_applied[R.GDOF] = force; mujoco.mj_step(MODEL, data)
            data.qpos[R.WALL_SLIDE_Q] = wy; data.qvel[R.WALL_SLIDE_V] = 0.0
        if i % EVERY == 0:
            shot(r)


with mujoco.Renderer(MODEL, HH, WW) as r:
    for f in res["scan"]:                            # OBSERVE (wall pinned)
        run(r, f[0], wall_lock=0.0)
    shot(r, 10)
    for f in res["peek"]:                            # PEEK (wall pinned)
        run(r, f[0], wall_lock=0.0)
    shot(r, 10)
    if res["pushed"]:                                # DECIDE -> push only if needed
        run(r, res["push"][0], wall_lock=0.0)
        for q in res["push"][1:]:                    # sweep (wall free)
            run(r, q)
        wy = float(data.qpos[R.WALL_SLIDE_Q])
        shot(r, 8)
        for f in res["rescan"]:                      # RESCAN (wall pinned aside)
            run(r, f[0], wall_lock=wy)
    else:
        wy = 0.0

    tp = res["target_pts"]                           # GRASP & carry away
    if res["final_assess"]["complete"] and tp is not None and len(tp) > 4:
        topf = tp[tp[:, 2] > tp[:, 2].max() - 0.01]
        cx, cy = float(np.median(topf[:, 0])), float(np.median(topf[:, 1]))
        cz = float(tp[:, 2].max() - 0.025)
        fx = cx - R.BH - 0.008
        run(r, [*R.ik_grasp([fx, cy, cz + 0.06], R.STRADDLE)[:5], R.STRADDLE], wall_lock=wy)
        run(r, [*R.ik_grasp([fx, cy, cz], R.STRADDLE)[:5], R.STRADDLE], wall_lock=wy)
        MODEL.actuator_gainprm[R.GACT][0] = 0.0      # force-controlled close
        MODEL.actuator_biasprm[R.GACT][1] = 0.0
        for k in range(600 * R.SCALE):
            data.qfrc_applied[R.GDOF] = R.GFC; mujoco.mj_step(MODEL, data)
            data.qpos[R.WALL_SLIDE_Q] = wy; data.qvel[R.WALL_SLIDE_V] = 0.0
            if k % (EVERY * R.SCALE) == 0:
                shot(r)
        seed = data.qpos[:6].copy()
        for wp in [(fx, cy, cz + 0.10), (fx, cy, cz + 0.24), (fx - 0.10, cy - 0.12, cz + 0.24)]:
            seed = R.ik_grasp(list(wp), data.qpos[5], seed=seed)
            run_fc(r, seed[:5], R.GFC, wy)
    else:
        run(r, [0.0, -0.4, 0.0, 1.2, R.ROLL, R.GRIP], wall_lock=wy)
    shot(r, 14)

imgs = [Image.fromarray(f) for f in frames]
imgs[0].save(outfile, save_all=True, append_images=imgs[1:], duration=40, loop=0)
print(f"wrote {outfile} ({len(frames)} frames, pushed={res['pushed']}, "
      f"final complete={res['final_assess']['complete']})")
