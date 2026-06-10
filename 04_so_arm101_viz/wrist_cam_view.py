"""Render the SO-ARM101 wrist eye-in-hand depth camera (`wrist_cam`).

Poses the arm, then renders the wrist camera's RGB and DEPTH and saves them as
PNGs (depth shown as grayscale, nearer = brighter). The camera looks along the
gripper's approach axis, so this is what the gripper "sees" ahead of it.

    python wrist_cam_view.py
"""

import os

import mujoco
import numpy as np
from PIL import Image

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)

# pose the arm so the camera looks at something interesting (not all-zeros)
data.ctrl[:] = [0.3, -0.5, 0.6, 0.4, 0.0, 0.5]
for _ in range(400):
    mujoco.mj_step(model, data)
mujoco.mj_forward(model, data)

renderer = mujoco.Renderer(model, height=480, width=640)

# --- RGB ---
renderer.update_scene(data, camera="wrist_cam")
rgb = renderer.render()
Image.fromarray(rgb).save("wrist_rgb.png")

# --- depth (metres) -> grayscale PNG, clipped to a near range ---
renderer.enable_depth_rendering()
renderer.update_scene(data, camera="wrist_cam")
depth = renderer.render()
NEAR, FAR = 0.05, 1.5
vis = np.clip((depth - NEAR) / (FAR - NEAR), 0.0, 1.0)
Image.fromarray((255 * (1.0 - vis)).astype(np.uint8)).save("wrist_depth.png")

print(f"wrote wrist_rgb.png and wrist_depth.png "
      f"(depth range {depth.min():.3f}-{depth.max():.3f} m, "
      f"median {np.median(depth):.2f} m)")
