"""Watch the (now working!) grasp in a viewer. Isolated grasp_scene.xml: arm +
a box on a low pedestal. The pipeline that finally works:
  - STRADDLE jaw angle so the two fingertips are at the same height and straddle
    the box,
  - descend gripping the box's SIDE face (not the top edge -> contact normal is
    horizontal, so the lift doesn't just peel the fingers off),
  - small timestep + elliptic friction cone (no tunnelling -> real friction),
  - FORCE CONTROL: disable the jaw's position servo, apply a constant closing
    torque -> the jaw stops where the box's reaction balances it, the squeeze
    becomes friction, and it holds through the lift,
  - lift vertically by IK while holding the closing torque.

    python grasp_view.py
"""

import time

import numpy as np
import mujoco
import mujoco.viewer

import grasp_test as G

M = G.M
SCALE = G.SCALE
GDOF = int(M.jnt_dofadr[M.joint("gripper").id])
FC = -1.5                                       # constant closing torque
data = mujoco.MjData(M)

# kinematic approach (fingertips above the box, straddling)
qa, _ = G.ik(np.array([0.25 - G.BH, 0.0, 0.082 + 0.06]), G.STRADDLE)
data.qpos[:6] = qa[:6]; data.qvel[:] = 0
mujoco.mj_forward(M, data)
data.ctrl[:5] = qa[:5]; data.ctrl[5] = G.STRADDLE
for _ in range(250 * SCALE):
    mujoco.mj_step(M, data)
tx, ty, tz0 = data.qpos[G.TADR], data.qpos[G.TADR + 1], data.qpos[G.TADR + 2]
print(f"box settled at ({tx:.3f},{ty:.3f},{tz0:.3f})")


def ncon():
    return sum(1 for i in range(data.ncon)
               if (data.contact[i].geom1 in G._FING or data.contact[i].geom2 in G._FING)
               and M.geom("target").id in (data.contact[i].geom1, data.contact[i].geom2))


with mujoco.viewer.launch_passive(M, data) as v:
    v.cam.lookat[:] = [0.25, 0.0, 0.10]; v.cam.distance = 0.5
    v.cam.azimuth = 100; v.cam.elevation = -12

    def step(force=None):
        if force is not None:
            data.qfrc_applied[GDOF] = force
        mujoco.mj_step(M, data); v.sync(); time.sleep(0.001)
        return v.is_running()

    def move_arm(q5, grip, force=None, speed=0.01):
        cur = data.ctrl[:5].copy(); tgt = np.asarray(q5[:5])
        n = max(int(np.abs(tgt - cur).max() / speed), 1)
        for i in range(1, n + 1):
            data.ctrl[:5] = cur + (tgt - cur) * (i / n)
            if grip is not None:
                data.ctrl[5] = grip
            if not step(force):
                return
        for _ in range(40 * SCALE):
            if not step(force):
                return

    if v.is_running():
        print("descend (straddle the box, aim at the side face)...")
        qd, _ = G.ik(np.array([tx - G.BH, ty, tz0]), G.STRADDLE)
        move_arm(qd[:5], G.STRADDLE)

        print("close (force control: constant squeeze, box reaction stops it)...")
        M.actuator_gainprm[G.GACT][0] = 0.0         # disable position servo
        M.actuator_biasprm[G.GACT][1] = 0.0
        for _ in range(600 * SCALE):
            if not step(FC):
                break
        print(f"  jaw_qpos={data.qpos[5]:+.3f} contacts={ncon()}")

        print("lift (hold the squeeze)...")
        seed = data.qpos[:6].copy()
        for dz in (0.02, 0.05, 0.09, 0.14, 0.20, 0.26):
            seed, _ = G.ik(np.array([tx - G.BH, ty, tz0 + dz]), data.qpos[5], seed=seed)
            move_arm(seed[:5], None, force=FC, speed=0.008)
            print(f"  dz={dz:.2f} contacts={ncon()} box_z={data.qpos[G.TADR+2]:.3f}")
        rose = (data.qpos[G.TADR + 2] - tz0) * 100
        print(f"  box rose {rose:.1f} cm -> {'PICKED UP' if rose > 3 else 'dropped'}")

    print("done -- close the window to exit")
    while v.is_running():
        step(FC)
        time.sleep(0.02)
