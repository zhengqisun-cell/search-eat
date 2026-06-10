"""Develop the grasp in an isolated scene (grasp_scene.xml: arm + a box lying
flat on a low pedestal). Fixes from the diagnosis that the failure was control,
not dynamics:
  - full-orientation IK: align the gripper frame to world (approach straight
    down AND the finger axis squared to the box faces, so both fingers contact),
  - over-close the gripper (drive past contact so position control keeps a real
    pinch force, not force->0 at the target angle),
  - configuration-continuous IK for the lift so the arm doesn't jump and twist
    the object loose.
Prints grip force / contacts so you can see the pinch actually load up.
"""

import os

import numpy as np
import mujoco

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
M = mujoco.MjModel.from_xml_path("grasp_scene.xml")
GB = M.body("gripper").id
TCP = M.site("tcp").id
GACT = M.actuator("gripper").id
TADR = M.jnt_qposadr[M.joint("target_free").id]
JLO, JHI = M.jnt_range[:6, 0], M.jnt_range[:6, 1]
_FING = [g for g in range(M.ngeom)
         if M.geom_dataid[g] >= 0
         and M.mesh(M.geom_dataid[g]).name in ("wrist_roll_follower_so101_v1",
                                               "moving_jaw_so101_v1")
         and M.geom_contype[g] != 0]
FIXED = next(g for g in _FING
             if M.mesh(M.geom_dataid[g]).name == "wrist_roll_follower_so101_v1")
MOVING = next(g for g in _FING
              if M.mesh(M.geom_dataid[g]).name == "moving_jaw_so101_v1")
BH = float(M.geom_size[M.geom("target").id][0])      # box half-width
_d = mujoco.MjData(M)
SCALE = max(1, round(0.002 / M.opt.timestep))  # keep physical durations as timestep shrinks

# STRADDLE is the jaw angle where the two fingertips are at the SAME height with
# a ~4.5 cm gap (wide enough to drop over the box); fully open (1.75) instead
# swings the moving jaw up out of plane. CLOSE pinches.
STRADDLE, CLOSE = 0.3, -0.17


def _tip(d, g):
    """World position of a finger's TIP (mean of the lowest-z fifth of its mesh
    vertices) -- the actual pinching part, not the geom centre buried in the
    finger structure."""
    mid = M.geom_dataid[g]
    v = (M.mesh_vert[M.mesh_vertadr[mid]:M.mesh_vertadr[mid] + M.mesh_vertnum[mid]]
         @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return v[v[:, 2] < np.percentile(v[:, 2], 20)].mean(0)


def pinch_world(d):
    """Midpoint between the two fingertips at the current jaw opening."""
    return 0.5 * (_tip(d, FIXED) + _tip(d, MOVING))


def ik(pos, grip, seed=(0.0, 0.4, 0.7, 0.7, 0.0, 0.0), iters=400, lam=0.08, w_rot=0.5):
    """IK so the fingertip-midpoint (real pinch point, at this jaw opening)
    reaches `pos`, gripper frame aligned to world (approach down + finger axis
    squared to the box). With the jaw fully OPEN this drops the box between the
    fingertips; closing then pinches it."""
    _d.qpos[:6] = seed; _d.qpos[5] = grip
    for _ in range(iters):
        mujoco.mj_forward(M, _d)
        pp = _tip(_d, FIXED)
        ep = pos - pp
        R = _d.xmat[GB].reshape(3, 3)
        eo = 0.5 * (np.cross(R[:, 0], [1, 0, 0]) + np.cross(R[:, 1], [0, 1, 0])
                    + np.cross(R[:, 2], [0, 0, 1]))
        jp = np.zeros((3, M.nv)); jr = np.zeros((3, M.nv))
        mujoco.mj_jac(M, _d, jp, None, pp, GB)
        mujoco.mj_jacBody(M, _d, None, jr, GB)
        J = np.vstack([jp[:, :6], w_rot * jr[:, :6]])
        e = np.concatenate([ep, w_rot * eo])
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
        _d.qpos[:6] = np.clip(_d.qpos[:6] + dq, JLO, JHI)
    mujoco.mj_forward(M, _d)
    q = _d.qpos[:6].copy(); q[5] = grip
    return q, float(np.linalg.norm(pos - _tip(_d, FIXED)))


def main():
    data = mujoco.MjData(M)
    # place the arm at the approach pose KINEMATICALLY (fingertips above the box
    # centre) so it doesn't sweep through the box from the home pose
    qa, _ = ik(np.array([0.25 - BH, 0.0, 0.072 + 0.06]), STRADDLE)
    data.qpos[:6] = qa[:6]; data.qvel[:] = 0
    mujoco.mj_forward(M, data)
    data.ctrl[:5] = qa[:5]; data.ctrl[5] = STRADDLE
    for _ in range(250 * SCALE):                    # settle box; arm holds approach
        mujoco.mj_step(M, data)
    tx, ty, tz0 = data.qpos[TADR], data.qpos[TADR + 1], data.qpos[TADR + 2]
    print(f"box at ({tx:.3f},{ty:.3f},{tz0:.3f})")
    jaw = set(_FING)

    def hold(q5, grip, n):
        data.ctrl[:5] = q5; data.ctrl[5] = grip
        for _ in range(n * SCALE):
            mujoco.mj_step(M, data)

    def ncon():
        return sum(1 for i in range(data.ncon)
                   if (data.contact[i].geom1 in jaw and data.contact[i].geom2 == M.geom("target").id)
                   or (data.contact[i].geom2 in jaw and data.contact[i].geom1 == M.geom("target").id))

    qd, ed = ik(np.array([tx - BH, ty, tz0]), STRADDLE)      # descend: fingertips straddle box centre
    hold(qd[:5], STRADDLE, 350)
    print(f"  descend perr={ed:.3f} contacts(open)={ncon()} box_z={data.qpos[TADR+2]:.3f}")
    # --- FORCE CONTROL: disable the jaw's position servo and apply a CONSTANT
    #     closing torque. The jaw closes until the box's reaction force balances
    #     it -> stops at the surface (no over-close, no tunnelling), the squeeze
    #     becomes friction, and the force stays constant through the lift. This
    #     is how a real (pneumatic/spring/torque) gripper works. ---
    gdof = int(M.jnt_dofadr[M.joint("gripper").id])
    M.actuator_gainprm[GACT][0] = 0.0               # kp = 0: no position force
    M.actuator_biasprm[GACT][1] = 0.0
    FC = -1.5                                        # constant closing torque (N*m)

    def hold_fc(arm5, n):
        data.ctrl[:5] = arm5
        for _ in range(n * SCALE):
            data.qfrc_applied[gdof] = FC
            mujoco.mj_step(M, data)
        data.qfrc_applied[gdof] = 0.0

    hold_fc(qd[:5], 500)                             # close onto the box
    print(f"  close   jaw_qpos={data.qpos[5]:+.3f} contacts={ncon()} box_z={data.qpos[TADR+2]:.3f}")
    seed = data.qpos[:6].copy()
    for dz in (0.01, 0.03, 0.06, 0.10, 0.15, 0.20, 0.26):       # lift; closing torque held constant
        seed, _ = ik(np.array([tx - BH, ty, tz0 + dz]), data.qpos[5], seed=seed)
        data.ctrl[:5] = seed[:5]
        for _ in range(300 * SCALE):
            data.qfrc_applied[gdof] = FC
            mujoco.mj_step(M, data)
        data.qfrc_applied[gdof] = 0.0
        print(f"  lift dz={dz:.2f} contacts={ncon()} jaw_qpos={data.qpos[5]:+.3f} "
              f"box_z={data.qpos[TADR+2]:.3f}")
    rose = (data.qpos[TADR + 2] - tz0) * 100
    print(f"  -> box rose {rose:.1f} cm: {'PICKED UP' if rose > 3 else 'NOT grasped'}")


if __name__ == "__main__":
    main()
