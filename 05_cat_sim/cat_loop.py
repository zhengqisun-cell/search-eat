"""Continuous cat-sim on a RAISED rig.

The platform starts empty. A single object is spawned with a RANDOM shape
(box / cylinder / sphere) and RANDOM mass; once the arm "detects" it, it pushes
it off the (high) platform -- it falls a long way to the floor. 3 s after it
falls, a new random object spawns. Repeats forever.

    python cat_loop.py        # live viewer
    python cat_loop.py test   # headless, a few fast cycles (for verification)
"""

import os
import sys
import time
import random

import numpy as np
import mujoco
import mujoco.viewer

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
M = mujoco.MjModel.from_xml_path("cat_loop_scene.xml")

H_BASE = 0.0                                     # robot keeps its normal posture; RIG is raised

SID = M.site("gripperframe").id
JLO, JHI = M.jnt_range[:6, 0], M.jnt_range[:6, 1]
SCALE = max(1, round(0.002 / M.opt.timestep))
_d = mujoco.MjData(M)

PLAT_TOP = 0.05
PX0, PX1, PY0, PY1 = 0.13, 0.27, -0.10, 0.10      # platform edges (14cm x 20cm)
GRIP_CLOSED = -0.1
HOME = (0.0, -0.8, 0.6, 0.6, 0.0, GRIP_CLOSED)    # raised; also the "look at platform" pose

SGID = M.geom("spawn").id
SBID = M.body("o_spawn").id
SQ = M.jnt_qposadr[M.joint("spawn_free").id]
SV = M.jnt_dofadr[M.joint("spawn_free").id]

FINGER = {g for g in range(M.ngeom)
          if M.body(M.geom_bodyid[g]).name in ("gripper", "moving_jaw_so101_v1")
          and M.geom_contype[g]}


def felt_force(data):
    buf = np.zeros(6); fmax = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        if (c.geom1 == SGID and c.geom2 in FINGER) or (c.geom2 == SGID and c.geom1 in FINGER):
            mujoco.mj_contactForce(M, data, i, buf)
            fmax = max(fmax, abs(float(buf[0])))
    return fmax


def ik(pos, push_dir=None, seed=HOME, iters=400, lam=0.1, w_rot=0.5):
    """Position IK; if push_dir is given, rotate the gripper so the jaw (open/close)
    axis is PERPENDICULAR to the push direction -- then BOTH fingers contact the
    object face side-by-side (a wide, stable pusher) instead of one finger leading.
    The fingers separate along site-x, so we align site-y to the push direction
    (which puts site-x's horizontal projection perpendicular to it)."""
    aim = np.array([push_dir[0], push_dir[1], 0.0]) if push_dir is not None else None
    _d.qpos[:6] = seed
    for _ in range(iters):
        mujoco.mj_forward(M, _d)
        ep = pos - _d.site_xpos[SID]
        er = np.cross(_d.site_xmat[SID].reshape(3, 3)[:, 1], aim) if aim is not None \
            else np.zeros(3)
        if np.linalg.norm(ep) < 8e-4 and np.linalg.norm(er) < 0.02:
            break
        jp = np.zeros((3, M.nv)); jr = np.zeros((3, M.nv))
        mujoco.mj_jacSite(M, _d, jp, jr, SID)
        J = np.vstack([jp[:, :6], w_rot * jr[:, :6]])
        e = np.concatenate([ep, w_rot * er])
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
        _d.qpos[:6] = np.clip(_d.qpos[:6] + dq, JLO, JHI)
    q = _d.qpos[:6].copy(); q[5] = GRIP_CLOSED
    return q


def obj_info(gid):
    t, s = M.geom_type[gid], M.geom_size[gid]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return float(s[2]), float(s[0]), float(s[1])
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return float(s[1]), float(s[0]), float(s[0])
    return float(s[0]), float(s[0]), float(s[0])


def best_push_point(px, py, hh, rx, ry):
    # Adaptive: push toward the nearest of the +x / +y / -y edges (not -x, which
    # folds the arm toward the base into a singularity). The gripper is re-oriented
    # per direction so its fingers face the object squarely.
    d_edge = {"+x": PX1 - px, "+y": PY1 - py, "-y": py - PY0}
    edge = min(d_edge, key=d_edge.get)
    dirv = np.array({"+x": (1, 0), "+y": (0, 1), "-y": (0, -1)}[edge], float)
    r = rx if abs(dirv[0]) > 0 else ry
    contact = np.array([px, py]) - dirv * r
    push_z = PLAT_TOP + min(hh, 0.012)
    return contact, push_z, dirv, edge


def randomize_spawn(rng):
    """Random shape + size + mass for the spawn geom; returns (shape, mass, half_height).
    Box (random extents -> flat / tall / cubic) and sphere only: both settle stably
    and don't tip, so the push point stays valid (capsule/cylinder tip or are
    unstable with the elliptic cone)."""
    shape = rng.choice(["box", "box", "sphere"])         # mostly boxes, some spheres
    if rng.random() < 0.75:                              # mostly light -> pushes off...
        mass = round(10 ** rng.uniform(-1.7, -0.45), 3)  # ~0.02 .. ~0.35 kg
    else:                                                # ...sometimes a heavy one -> resists
        mass = round(rng.uniform(0.7, 2.0), 2)           # ~0.7 .. 2.0 kg (felt as a big force)
    if shape == "box":
        sx, sy, sz = (rng.uniform(0.010, 0.018) for _ in range(3))
        M.geom_type[SGID] = mujoco.mjtGeom.mjGEOM_BOX
        M.geom_size[SGID] = [sx, sy, sz]
        hh = sz
        Ix, Iy, Iz = (mass / 3 * (sy*sy + sz*sz), mass / 3 * (sx*sx + sz*sz),
                      mass / 3 * (sx*sx + sy*sy))
        rbound = float(np.linalg.norm([sx, sy, sz]))
    else:
        r = rng.uniform(0.012, 0.018)
        M.geom_type[SGID] = mujoco.mjtGeom.mjGEOM_SPHERE
        M.geom_size[SGID] = [r, 0, 0]
        hh = r
        Ix = Iy = Iz = 0.4 * mass * r * r
        rbound = r
    M.geom_rbound[SGID] = rbound                          # broadphase bound NOT auto-updated
    M.body_mass[SBID] = mass
    M.body_inertia[SBID] = [Ix, Iy, Iz]
    M.body_ipos[SBID] = [0.0, 0.0, 0.0]
    t = min(mass / 1.5, 1.0)                              # heavier -> darker / greyer
    M.geom_rgba[SGID] = [0.85 - 0.55 * t, 0.55 - 0.30 * t, 0.30, 1.0]
    return shape, mass, hh


def move(wps, hold, data, step, track=False):
    """Smoothstep through joint waypoints (one fluid path); step() advances a frame."""
    fmax = 0.0
    for wp in wps:
        cur = data.ctrl[:6].copy(); tgt = np.asarray(wp)
        n = max(int(np.abs(tgt - cur).max() / 0.005), 1)
        for i in range(1, n + 1):
            r = i / n; s = r * r * (3.0 - 2.0 * r)
            data.ctrl[:6] = cur + (tgt - cur) * s
            f = step()
            if track and f:
                fmax = max(fmax, f)
    for _ in range(hold):
        f = step()
        if track and f:
            fmax = max(fmax, f)
    return fmax


def run_cycle(data, rng, step):
    """Spawn one random object, detect it, push it off. Returns True if it fell."""
    shape, mass, hh0 = randomize_spawn(rng)
    x = rng.uniform(0.195, 0.248); y = rng.uniform(-0.082, 0.082)  # random spot; pushed to nearest edge
    data.qpos[SQ:SQ + 3] = [x, y, PLAT_TOP + hh0 + 0.004]
    data.qpos[SQ + 3:SQ + 7] = [1, 0, 0, 0]
    data.qvel[SV:SV + 6] = 0.0
    mujoco.mj_forward(M, data)
    for _ in range(250):                                 # drop & settle
        step()

    px, py = float(data.qpos[SQ]), float(data.qpos[SQ + 1])
    if data.qpos[SQ + 2] < PLAT_TOP - 0.05:              # rolled off while settling
        print(f"detected {shape} {mass:.3f}kg -> rolled off on its own")
        return True
    print(f"detected {shape} {mass:.3f}kg at ({px:.3f},{py:.3f})")

    hh, rx, ry = obj_info(SGID)
    contact, pz, dirv, edge = best_push_point(px, py, hh, rx, ry)
    edge_xy = {"+x": (PX1, py), "-x": (PX0, py), "+y": (px, PY1), "-y": (px, PY0)}[edge]
    r = rx if abs(dirv[0]) > 0 else ry
    end = np.array(edge_xy) + dirv * 0.04 - dirv * r
    rel = np.array([end[0], end[1], pz - H_BASE])        # keep within reach (relative to base)
    if np.linalg.norm(rel) > 0.29:
        end = end * (0.29 / np.linalg.norm(rel))
    gap = 0.05
    pre = contact - dirv * gap
    # boxes: both fingers side-by-side (jaw axis perpendicular to push) -> a wide,
    # stable pusher. sphere: isotropic + small, so it slips out from between the two
    # fingers -> use the default (unconstrained) orientation instead.
    pd = None if shape == "sphere" else dirv
    move([HOME, ik([*pre, pz + 0.07], pd), ik([*pre, pz], pd)], 40, data, step)  # raise->stand-off->down
    fmax = move([ik([*contact, pz], pd), ik([*end, pz], pd)], 200, data, step, track=True)  # sweep & push
    move([HOME], 20, data, step)                          # retract

    fell = data.qpos[SQ + 2] < PLAT_TOP - 0.08
    print(f"  pushed {edge}, felt ~{fmax:.1f}N -> {'OFF' if fell else 'still on platform'}")
    return fell


def main():
    data = mujoco.MjData(M)
    rng = random.Random()
    mujoco.mj_forward(M, data)
    data.ctrl[:6] = HOME

    with mujoco.viewer.launch_passive(M, data) as viewer:
        def step():
            for _ in range(SCALE):
                mujoco.mj_step(M, data)
            if not viewer.is_running():
                raise SystemExit
            viewer.sync()
            time.sleep(0.001 * SCALE)                     # ~real time
            return felt_force(data)

        move([HOME], 30, data, step)
        try:
            while viewer.is_running():
                fell = run_cycle(data, rng, step)
                wait = 1.0 if fell else 1.5
                print(f"  {'fell -> ' if fell else ''}next object in {wait:.0f}s...")
                t0 = data.time
                while data.time - t0 < wait:
                    step()
        except SystemExit:
            pass


def _test():
    data = mujoco.MjData(M)
    rng = random.Random(0)
    mujoco.mj_forward(M, data)
    data.ctrl[:6] = HOME

    def step():
        for _ in range(SCALE):
            mujoco.mj_step(M, data)
        return felt_force(data)

    for _ in range(40):
        step()
    for _ in range(5):
        run_cycle(data, rng, step)
        t0 = data.time
        while data.time - t0 < 3.0:
            step()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        _test()
    else:
        main()
