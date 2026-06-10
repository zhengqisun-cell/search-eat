"""Minimal viewer for the cat-sim scene (SO-ARM101 + a platform of objects).

    python view.py
Drag to orbit. The objects settle on the platform; the arm will (in push.py)
sweep them off the edge.
"""

import os

import mujoco
import mujoco.viewer

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
mujoco.viewer.launch(model, data)
