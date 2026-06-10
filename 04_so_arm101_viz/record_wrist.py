"""Record the WRIST camera's first-person view through the whole run to
wrist_view.gif: left = RGB with the obstacle (wall) and target detected from the
*image itself*, right = the depth image (near = bright).

Recognition here is NOT privileged -- it does not read MuJoCo's segmentation
(which would hand over each pixel's true geom id, i.e. ground-truth identity even
for barely-visible objects). Instead it infers from visible pixels only:
  - target  -> magenta colour
  - obstacle-> a near, grayish foreground blob
and boxes only what is actually seen. So while the target is hidden the arm
genuinely can't recognise it; it only boxes the sliver it later glimpses. (Both
still use weak priors "target is magenta / obstacle is a gray near-wall"; fully
open-set recognition is the VLM's job -- the live path of the wider project.)

    python record_wrist.py
"""

import os

import numpy as np
import mujoco
from PIL import Image, ImageDraw

import reveal as R

MODEL = R.MODEL
HH, WW = 220, 290
EVERY = 14
NEAR, FAR = 0.05, 0.6                    # depth clip for the grayscale view
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

res = R.observe()

opt = mujoco.MjvOption()
opt.geomgroup[2] = 0                      # hide the camera marker from its own view
data = mujoco.MjData(MODEL)
R._settle(data, res["scan"][0][0])
frames = []


def _box(d, mask, color, label, min_px=25):
    ys, xs = np.where(mask)
    if len(xs) < min_px:
        return
    d.rectangle((xs.min(), ys.min(), xs.max(), ys.max()), outline=color, width=2)
    d.text((xs.min() + 1, max(0, ys.min() - 11)), label, fill=color)


def grab(r, phase):
    r.disable_depth_rendering()
    r.update_scene(data, camera="wrist_cam", scene_option=opt)
    rgb = r.render().copy()
    r.enable_depth_rendering()
    r.update_scene(data, camera="wrist_cam", scene_option=opt)
    depth = r.render()
    r.disable_depth_rendering()
    vis = np.clip((depth - NEAR) / (FAR - NEAR), 0, 1)
    gray = np.repeat((255 * (1 - vis)).astype(np.uint8)[:, :, None], 3, axis=2)

    # ---- recognition from the image only (no segmentation / no geom ids) ----
    Rr, Gg, Bb = (rgb[:, :, 0].astype(int), rgb[:, :, 1].astype(int),
                  rgb[:, :, 2].astype(int))
    seen = depth < FAR
    target = seen & (Rr - Gg > 40) & (Bb - Gg > 40) & (Rr > 90) & (Bb > 90)  # magenta
    obstacle = (seen & (depth < 0.40) & (np.abs(Rr - Gg) < 25)     # gray (R~=G~=B),
                & (np.abs(Rr - Bb) < 32) & (Rr > 65) & (Rr < 165)  # mid-bright, near,
                & (Bb < Rr + 20) & ~target)                        # not blue floor

    left = Image.fromarray(rgb)
    d = ImageDraw.Draw(left)
    _box(d, obstacle, (90, 160, 255), "obstacle?")
    _box(d, target, (255, 60, 220), "target?")
    d.text((4, 4), phase, fill=(255, 255, 0))
    right = Image.fromarray(gray)
    ImageDraw.Draw(right).text((4, 4), "depth", fill=(255, 255, 0))

    combo = Image.new("RGB", (WW * 2, HH))
    combo.paste(left, (0, 0)); combo.paste(right, (WW, 0))
    frames.append(np.asarray(combo))


def run(r, target, phase, wall_lock=None):
    for j, _ in enumerate(R.interp_steps(data, target, wall_lock=wall_lock)):
        if j % EVERY == 0:
            grab(r, phase)


with mujoco.Renderer(MODEL, HH, WW) as r:
    for f in res["scan"]:                          # OBSERVE
        run(r, f[0], "SCAN", wall_lock=0.0)
    for f in res["peek"]:                           # PEEK
        run(r, f[0], "PEEK", wall_lock=0.0)
    if res["pushed"]:
        run(r, res["push"][0], "PUSH", wall_lock=0.0)
        for q in res["push"][1:]:
            run(r, q, "PUSH")
        wy = float(data.qpos[R.WALL_SLIDE_Q])
        for f in res["rescan"]:                     # RESCAN
            run(r, f[0], "RESCAN", wall_lock=wy)
        run(r, [0.0, -0.4, 0.0, 1.2, R.ROLL, R.GRIP], "RESCAN", wall_lock=wy)
    for _ in range(12):                             # hold last frame
        frames.append(frames[-1])

imgs = [Image.fromarray(f) for f in frames]
imgs[0].save(os.path.join(OUT_DIR, "wrist_view.gif"), save_all=True,
             append_images=imgs[1:], duration=80, loop=0)
print(f"wrote results/wrist_view.gif ({len(frames)} frames)")
