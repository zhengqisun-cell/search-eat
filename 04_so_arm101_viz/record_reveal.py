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
cam.lookat[:] = [0.21, -0.07, 0.06]
cam.distance = 0.80
cam.azimuth = 60                                       # side-on so the wall's -y push is clearly visible
cam.elevation = -28
opt = mujoco.MjvOption()

data = mujoco.MjData(MODEL)
R._settle(data, res["scan"][0][0])
frames = []


seen = {"wall": False, "target": False}            # perceived-box gates (same idea as the viewer)


def shot(r, n=1):
    r.update_scene(data, camera=cam, scene_option=opt)
    R.perception_boxes(r.scene, res["blind"]["wall_obb"] if seen["wall"] and res["blind"] else None,
                       res.get("target_obb") if seen["target"] else None)
    frames.extend([r.render().copy()] * n)


def run(r, target, wall_lock=None, speed=0.008):
    for j, _ in enumerate(R.interp_steps(data, target, speed=speed, wall_lock=wall_lock)):
        if j % EVERY == 0:
            shot(r)


def run_fc(r, arm5, force, wy, speed=R.LIFT_SPEED):  # move arm holding a grip force (slow carry)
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
    seen["wall"] = True                              # wall localized from the scan cloud
    shot(r, 10)
    for f in res["peek"]:                            # PEEK (wall pinned)
        run(r, f[0], wall_lock=0.0)
    shot(r, 10)
    if res["pushed"]:                                # 05-style perceive-driven push
        seen["wall"] = False                         # wall being shoved aside -> drop its box
        approach, sweep_q = res["push_plan"]
        for q in approach:                           # approach (Cartesian, NO wall contact)
            run(r, q, wall_lock=0.0)
        sn = [0]

        def vstep(pinned):                           # one force-adaptive tick, captures frames
            for _ in range(R.SCALE):
                mujoco.mj_step(MODEL, data)
                if pinned:
                    data.qpos[R.WALL_SLIDE_Q] = 0.0; data.qvel[R.WALL_SLIDE_V] = 0.0
            sn[0] += 1
            if sn[0] % EVERY == 0:
                shot(r)
            return R.felt_force(data)
        R.push_sweep(data, sweep_q, vstep, False, R.PUSH_STEP)   # force-adaptive shove (wall free)
        wy = float(data.qpos[R.WALL_SLIDE_Q])
        shot(r, 8)
        for f in res["rescan"]:                      # RESCAN (wall pinned aside)
            run(r, f[0], wall_lock=wy)
        seen["target"] = True                        # target now perceived -> show its box
    else:
        wy = 0.0
        seen["target"] = True

    ob = res.get("target_obb")                       # GRASP & carry away (target OBB drives the engage)
    if res["final_assess"]["complete"] and ob is not None:
        oc, oh, oR = ob
        th = np.abs(oR) @ oh                         # half-extents in world axes
        engage = np.array([oc[0], oc[1] - th[1] - R.GRASP_GAP, oc[2] - 0.015])  # off -y face (pads clear)
        qd = R.grasp_ik(engage, R.STRADDLE)                               # RRT goal: jaw straddling at engage
        approach = R._plan_approach(data.qpos[:5], qd[:5], wy, R.STRADDLE, R.GRASP_MARGINS)  # avoids target
        for q in approach:                                                # approach (collision-free, NO target contact)
            run(r, [*q, R.STRADDLE], wall_lock=wy, speed=R.GRASP_SPEED)
        MODEL.actuator_gainprm[R.GACT][0] = 0.0      # force-controlled close
        MODEL.actuator_biasprm[R.GACT][1] = 0.0
        for k in range(600 * R.SCALE):                # close until box reaction balances
            data.qfrc_applied[R.GDOF] = R.GFC; mujoco.mj_step(MODEL, data)
            data.qpos[R.WALL_SLIDE_Q] = wy; data.qvel[R.WALL_SLIDE_V] = 0.0
            if k % (EVERY * R.SCALE) == 0:
                shot(r)
        seed = data.qpos[:6].copy()
        for dz in (0.04, 0.10, 0.16, 0.22):                       # lift straight up (jaw + force held)
            seed = R.grasp_ik(engage + np.array([0.0, 0.0, dz]), data.qpos[5], seed=seed)
            run_fc(r, seed[:5], R.GFC, wy)
    else:
        run(r, [0.0, -0.4, 0.0, 1.2, R.ROLL, R.GRIP], wall_lock=wy)
    shot(r, 14)

imgs = [Image.fromarray(f) for f in frames]
imgs[0].save(outfile, save_all=True, append_images=imgs[1:], duration=40, loop=0)
print(f"wrote {outfile} ({len(frames)} frames, pushed={res['pushed']}, "
      f"final complete={res['final_assess']['complete']})")
