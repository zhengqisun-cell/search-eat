"""Sweep every object off the platform, choosing a per-object BEST PUSH POINT.

best_push_point(): from the object's shape (type + size + height) decide
  - push DIRECTION  : toward the nearest platform edge,
  - contact POINT   : the object's surface on the upstream side,
  - contact HEIGHT  : LOW (min(centre, a safe low height)) so tall objects don't
                      tip over -- the key "understanding" of how to push each shape.

    python push.py
"""

import os

import numpy as np
import mujoco

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
M = mujoco.MjModel.from_xml_path("scene.xml")
SID = M.site("gripperframe").id
JLO, JHI = M.jnt_range[:6, 0], M.jnt_range[:6, 1]
SCALE = max(1, round(0.002 / M.opt.timestep))
_d = mujoco.MjData(M)

PLAT_TOP = 0.05
PX0, PX1, PY0, PY1 = 0.075, 0.285, -0.105, 0.105      # platform edges (21 cm wide)
OBJS = {"o_tall": "tall", "o_cube": "cube", "o_slab": "slab", "o_ball": "ball",
        "o_cyl": "cyl", "o_heavy": "heavy", "o_rock": "rock"}   # light first, heavy ones last
GRIP_CLOSED = -0.1

# feel how hard a push is from the contact REACTION force -- the arm doesn't need
# to know the object's mass / centre of mass beforehand, it senses it on contact
FINGER = {g for g in range(M.ngeom)
          if M.body(M.geom_bodyid[g]).name in ("gripper", "moving_jaw_so101_v1")
          and M.geom_contype[g]}
OBJG = {M.geom(n).id for n in OBJS.values()}


def felt_force(data):
    """Largest normal contact force between the gripper and any object, right now."""
    buf = np.zeros(6); fmax = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        if ((c.geom1 in FINGER and c.geom2 in OBJG)
                or (c.geom2 in FINGER and c.geom1 in OBJG)):
            mujoco.mj_contactForce(M, data, i, buf)
            fmax = max(fmax, abs(float(buf[0])))
    return fmax


def ik(pos, seed=(0.0, -0.8, 0.6, 0.6, 0.0, GRIP_CLOSED), iters=300, lam=0.1):
    """Position IK: gripperframe tip (closed jaw = solid pusher) to `pos`."""
    _d.qpos[:6] = seed
    for _ in range(iters):
        mujoco.mj_forward(M, _d)
        e = pos - _d.site_xpos[SID]
        if np.linalg.norm(e) < 8e-4:
            break
        jac = np.zeros((3, M.nv)); mujoco.mj_jacSite(M, _d, jac, None, SID)
        J = jac[:, :6]
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), e)
        _d.qpos[:6] = np.clip(_d.qpos[:6] + dq, JLO, JHI)
    q = _d.qpos[:6].copy(); q[5] = GRIP_CLOSED
    return q


def obj_info(gid):
    """(half_height, half_x, half_y) for the object's collision shape."""
    t, s = M.geom_type[gid], M.geom_size[gid]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return float(s[2]), float(s[0]), float(s[1])
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return float(s[1]), float(s[0]), float(s[0])
    return float(s[0]), float(s[0]), float(s[0])       # sphere


def best_push_point(px, py, hh, rx, ry):
    """Decide where/which-way to push this object to clear the nearest edge."""
    d_edge = {"+x": PX1 - px, "-x": px - PX0, "+y": PY1 - py, "-y": py - PY0}
    edge = min(d_edge, key=d_edge.get)             # nearest edge
    dirv = np.array({"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}[edge], float)
    r = rx if abs(dirv[0]) > 0 else ry             # object half-width along push dir
    contact = np.array([px, py]) - dirv * r        # surface on the upstream side
    push_z = PLAT_TOP + min(hh, 0.012)             # SHAPE only (object half-height +
    return contact, push_z, dirv, edge, d_edge[edge]  # platform top); no CoM read; LOW=no tip


def main():
    data = mujoco.MjData(M)
    for _ in range(1000 * SCALE):                  # settle objects on the platform
        mujoco.mj_step(M, data)

    def adr(name):
        return M.jnt_qposadr[M.body(name).jntadr[0]]

    def run_path(wps, hold=120):
        """Run the joint targets as ONE fluid path: smoothstep ease-in/out on each
        leg, and NO stop-and-settle between legs -> no jerky start/stop."""
        fmax = 0.0
        for wp in wps:
            cur = data.ctrl[:6].copy(); tgt = np.asarray(wp)
            n = max(int(np.abs(tgt - cur).max() / 0.005), 1)
            for i in range(1, n + 1):
                r = i / n; s = r * r * (3.0 - 2.0 * r)      # smoothstep (ease in/out)
                data.ctrl[:6] = cur + (tgt - cur) * s
                for _ in range(SCALE):
                    mujoco.mj_step(M, data); fmax = max(fmax, felt_force(data))
        for _ in range(hold * SCALE):
            mujoco.mj_step(M, data); fmax = max(fmax, felt_force(data))
        return fmax

    HOME = (0.0, -0.8, 0.6, 0.6, 0.0, GRIP_CLOSED)  # ARM RAISED (lift is negative-up)
    seed = HOME
    for name, gname in OBJS.items():
        a = adr(name)
        if data.qpos[a + 2] < 0.045:               # already off
            continue
        px, py = float(data.qpos[a]), float(data.qpos[a + 1])
        hh, rx, ry = obj_info(M.geom(gname).id)
        contact, pz, dirv, edge, dist = best_push_point(px, py, hh, rx, ry)
        print(f"{name}: at ({px:.3f},{py:.3f}) -> push {edge} (edge {dist*100:.1f}cm away), "
              f"contact z={pz:.3f} (h_half={hh:.3f})")
        edge_xy = {"+x": (PX1, py), "-x": (PX0, py),
                   "+y": (px, PY1), "-y": (px, PY0)}[edge]
        r = rx if abs(dirv[0]) > 0 else ry
        end = np.array(edge_xy) + dirv * 0.04 - dirv * r   # push obj well past the edge
        if np.linalg.norm(end) > 0.29:             # keep within arm reach
            end = end / np.linalg.norm(end) * 0.29
        gap = 0.05                                 # stand off this far on the upstream side
        pre = contact - dirv * gap                 # contact HEIGHT, but clear of the object
        run_path([                                 # fluid: raise -> over stand-off -> descend clear
            HOME,                                  # raise up from the previous spot
            ik([*pre, pz + 0.07], seed),           # move above the stand-off point (clear of object)
            ik([*pre, pz], seed),                  # descend to CONTACT HEIGHT, still gap away
        ], hold=60)                                # settle at height in the clear
        f = run_path([ik([*contact, pz], seed),         # sweep in level to the object surface...
                      ik([*end, pz], seed)], hold=220)  # ...then keep pushing it off the edge
        z = float(data.qpos[a + 2])
        print(f"  -> {name} z={z:.3f}: {'OFF' if z < 0.045 else 'still on platform'} "
              f"(felt push ~{f:.2f} N)")
    run_path([HOME], hold=40)                      # raise and settle at the end

    swept = sum(1 for n in OBJS if data.qpos[adr(n) + 2] < 0.045)
    print(f"swept {swept}/{len(OBJS)} objects off the platform")


if __name__ == "__main__":
    main()
