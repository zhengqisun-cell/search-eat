"""Minimal viewer for the SO-ARM101 (SO101) MuJoCo model.

Model: TheRobotStudio/SO-ARM100 -> Simulation/SO101 (new-calibration).
6 DOF: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.

    python view.py
Drag in the window to orbit; double-click a body and Ctrl-drag to push it.
"""

import os

import mujoco
import mujoco.viewer

# MuJoCo on Windows can't open ABSOLUTE paths containing non-ASCII characters
# (e.g. "桌面"). Work from the model dir and load a plain-ASCII relative path,
# which resolves via the process cwd and avoids the issue.
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)

# start from the model's "home" keyframe if it has one, else the default pose
if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)

# interactive viewer (simulates physics; position actuators hold the arm up)
mujoco.viewer.launch(model, data)
