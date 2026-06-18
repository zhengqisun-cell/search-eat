"""Record the active-search sequence to a GIF from a fixed third-person camera, with the live
perception overlay drawn on every frame (obstacle OBBs, line-of-sight blind regions coloured by
exploration state, and the wrist-cam frustum). Reuses search.py's place_target/run; the step
callback grabs a frame every EVERY ticks.

    python record_search.py                 # default: search.gif, seed 0
    python record_search.py search.gif 2    # custom name + seed (which obstacle hides the target)
"""
import os
import sys
import random

import numpy as np  # noqa: F401  (kept for parity / interactive tweaks)
import mujoco
from PIL import Image

import search as S

MODEL = S.M
HH, WW = 240, 320
EVERY = 24                                              # grab a frame every EVERY control ticks
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

outfile = os.path.join(OUT_DIR, sys.argv[1] if len(sys.argv) > 1 else "search.gif")
rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
data = mujoco.MjData(MODEL)
data.qpos[:6] = S.HOME; data.ctrl[:6] = S.HOME
hidden = S.place_target(rng, data)                     # hide the target behind a random obstacle
mujoco.mj_forward(MODEL, data)

cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [0.22, 0.0, 0.07]; cam.distance = 0.85
cam.azimuth = 125; cam.elevation = -25                 # 3/4 view: sees the platform + the blind regions
opt = mujoco.MjvOption()
frames = []
sn = [0]
r = mujoco.Renderer(MODEL, HH, WW)


def step():
    for _ in range(S.SCALE):
        S._substep(data)                               # pin target (search) / grip+pin obstacles (grasp)
    sn[0] += 1
    if sn[0] % EVERY == 0:
        r.update_scene(data, camera=cam, scene_option=opt)
        S.draw_overlays(r.scene, data)                 # append the overlay onto the rendered scene
        frames.append(r.render().copy())
    return S.felt_force(data)


for _ in range(200):                                    # settle the obstacles
    step()
ok = S.run(data, step)
lifted = False
if ok:                                                  # search saw the target -> pick it up + lift
    S.grasp_and_lift(data, step)
    lifted = float(data.qpos[S.TADR + 2]) > 0.12
for _ in range(40):                                     # hold the final frame a beat
    step()

imgs = [Image.fromarray(f) for f in frames]
imgs[0].save(outfile, save_all=True, append_images=imgs[1:], duration=60, loop=0, optimize=True)
size_mb = os.path.getsize(outfile) / 1e6
print(f"wrote {outfile} ({len(frames)} frames, {size_mb:.1f} MB; target hid behind {hidden}; "
      f"captured={ok}; lifted={lifted})")
