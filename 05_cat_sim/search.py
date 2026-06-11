"""Active-perception search: a magenta TARGET is hidden behind an obstacle. The arm
scans with its wrist camera; if it can't see the target it INFERS which obstacle is
occluding it (the obstacle sitting in front of the unseen far-platform region), pushes
that obstacle ASIDE (it stays on the platform), and re-scans -- until the camera sees
the target. Goal = SEE the target (no grasp).

    python search.py            # live viewer window (watch the search happen)
    python search.py headless   # no window, just print progress

Kinematics (tilt IK + gentle force-adaptive sweep) are reused from the cat_sim push
work; this file is self-contained on the new search_scene.xml model.
"""
import os
import sys
import time
import random

import numpy as np
import mujoco
import mujoco.viewer

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
M = mujoco.MjModel.from_xml_path("search_scene.xml")
_d = mujoco.MjData(M)
SID = M.site("gripperframe").id
JLO, JHI = M.jnt_range[:6, 0].copy(), M.jnt_range[:6, 1].copy()
SCALE = max(1, round(0.002 / M.opt.timestep))
GRIP_CLOSED = -0.1
HOME = (0.0, -0.8, 0.6, 0.6, 0.0, GRIP_CLOSED)
FINGER_OFFSET = 0.05
PLAT_TOP = 0.05
PX0, PX1, PY0, PY1 = 0.13, 0.33, -0.13, 0.13            # platform edges

FINGER = {g for g in range(M.ngeom)
          if M.body(M.geom_bodyid[g]).name in ("gripper", "moving_jaw_so101_v1")
          and M.geom_contype[g]}
OBST_GEOMS = {M.geom(n).id for n in ("ob_a", "ob_b", "ob_c")}
OBST_JOINTS = {"ob_a": "a_free", "ob_b": "b_free", "ob_c": "c_free"}
TARGET_GID = M.geom("target").id

# The target hides behind a RANDOM obstacle each run (its far +x side, where that
# obstacle occludes it from the base-side scan). The robot does NOT know which one --
# it must SEARCH: push obstacles aside one by one until the camera finds the target.
TARGET_HIDE_SPOTS = {
    "red":   (0.203, 0.106),     # behind A, on the base->A sightline (so A occludes it)
    "green": (0.300, 0.000),     # behind B
    "cyan":  (0.203, -0.106),    # behind C, on the base->C sightline
}

# scan poses: raised top-down + oblique pair (clears tall obstacles), swept across pan
SCAN_POSES = [
    (j0, -1.20, 0.60, 1.50, 0.0, GRIP_CLOSED) for j0 in (-0.35, 0.0, 0.35)
] + [
    (j0, -1.75, 1.00, 1.35, 0.0, GRIP_CLOSED) for j0 in (-0.30, 0.0, 0.30)
]

TARGET_SEEN_PX = 100         # magenta pixels that count as a CLEAR capture; partial leakage
                             # through an occluder (~50 px) doesn't count -- a real reveal is 270+


# ---------------------------------------------------------------- kinematics
def ik(pos, push_dir=None, theta=0.0, seed=HOME, iters=500, lam=0.1, w_rot=0.6):
    """Position IK with a continuous gripper-tilt constraint (see cat_loop.ik)."""
    if push_dir is not None:
        pd = np.array([push_dir[0], push_dir[1], 0.0])
        perp = np.array([push_dir[1], -push_dir[0], 0.0])
        tx = np.sin(theta) * pd + np.cos(theta) * np.array([0.0, 0.0, -1.0])
    _d.qpos[:6] = seed
    for _ in range(iters):
        mujoco.mj_forward(M, _d)
        ep = pos - _d.site_xpos[SID]
        if push_dir is not None:
            R = _d.site_xmat[SID].reshape(3, 3)
            tz = perp if np.dot(R[:, 2], perp) >= 0 else -perp
            er = 0.5 * (np.cross(R[:, 0], tx) + np.cross(R[:, 2], tz))
        else:
            er = np.zeros(3)
        if np.linalg.norm(ep) < 8e-4 and np.linalg.norm(er) < 0.03:
            break
        jp = np.zeros((3, M.nv)); jr = np.zeros((3, M.nv))
        mujoco.mj_jacSite(M, _d, jp, jr, SID)
        J = np.vstack([jp[:, :6], w_rot * jr[:, :6]])
        e = np.concatenate([ep, w_rot * er])
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
        _d.qpos[:6] = np.clip(_d.qpos[:6] + dq, JLO, JHI)
    q = _d.qpos[:6].copy(); q[5] = GRIP_CLOSED
    return q


def gf_for_fingertip(ft, z, push_dir, theta):
    s = FINGER_OFFSET * np.sin(theta)
    return np.array([ft[0] + push_dir[0] * s, ft[1] + push_dir[1] * s, z])


def tilt_for(ft, push_dir, pz):
    best = (np.deg2rad(90), 1e9)
    for deg in (0, 15, 30, 45, 60, 75, 90):
        th = np.deg2rad(deg)
        gt = gf_for_fingertip(ft, pz, push_dir, th)
        ik(gt, push_dir, th)
        perr = float(np.linalg.norm(gt - _d.site_xpos[SID]))
        if perr < 6e-3:
            return th, perr
        if perr < best[1]:
            best = (th, perr)
    return best


def felt_force(data):
    buf = np.zeros(6); fmax = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        a, b = c.geom1, c.geom2
        if (a in FINGER and b in OBST_GEOMS) or (b in FINGER and a in OBST_GEOMS):
            mujoco.mj_contactForce(M, data, i, buf)
            fmax = max(fmax, abs(float(buf[0])))
    return fmax


def move(wps, hold, data, step, step_size=0.005):
    fmax = 0.0
    for wp in wps:
        cur = data.ctrl[:6].copy(); tgt = np.asarray(wp)
        n = max(int(np.abs(tgt - cur).max() / step_size), 1)
        i = 0.0; adv = 1.0
        while i < n:
            i = min(i + adv, n)
            r = i / n; s = r * r * (3.0 - 2.0 * r)
            data.ctrl[:6] = cur + (tgt - cur) * s
            f = step(); fmax = max(fmax, f)
            adv = max(adv * 0.5, 0.1) if f > 6.0 else min(adv * 1.2, 1.0)
    for _ in range(hold):
        fmax = max(fmax, step())
    return fmax


# ---------------------------------------------------------------- perception
_rgb_r = mujoco.Renderer(M, 180, 240)
_dep_r = mujoco.Renderer(M, 180, 240)
_dep_r.enable_depth_rendering()
_opt = mujoco.MjvOption()


OBST_COLORS = {                                          # name -> rgb mask (0-255 ints)
    "red":   lambda r, g, b: (r > 140) & (g < 90) & (b < 90),
    "green": lambda r, g, b: (g > 130) & (r < 120) & (b < 120),
    "cyan":  lambda r, g, b: (g > 120) & (b > 120) & (r < 110),
}


def _view(data):
    """Render the wrist cam and FUSE rgb + depth: each obstacle is a DISTINCT colour,
    so RGB segmentation separates them cleanly (no xy-clustering needed), and depth
    back-projection places each one in 3D. Returns (magenta_pixel_count,
    {colour: world surface points of that obstacle})."""
    _rgb_r.update_scene(data, camera="wrist_cam", scene_option=_opt)
    rgb = _rgb_r.render()
    _dep_r.update_scene(data, camera="wrist_cam", scene_option=_opt)
    depth = _dep_r.render()
    r, g, b = rgb[:, :, 0].astype(int), rgb[:, :, 1].astype(int), rgb[:, :, 2].astype(int)
    magenta = (r > 150) & (g < 110) & (b > 150)
    cam_id = M.camera("wrist_cam").id
    fovy = np.deg2rad(float(M.cam_fovy[cam_id]))
    H, W = depth.shape
    f = 0.5 * H / np.tan(fovy / 2)
    cam_pos = data.cam_xpos[cam_id].copy()
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3).copy()
    ys, xs = np.mgrid[0:H, 0:W]
    valid = (depth > 0.04) & (depth < 1.0)
    xc = (xs - W / 2) / f * depth
    yc = -(ys - H / 2) / f * depth
    pts_world = cam_pos + np.stack([xc, yc, -depth], axis=-1) @ cam_mat.T
    on_plat = valid & (pts_world[:, :, 2] > PLAT_TOP - 0.01)
    cols = {}
    for name, mask_fn in OBST_COLORS.items():
        m = mask_fn(r, g, b) & on_plat                   # rgb colour AND on the platform (depth)
        if m.any():
            cols[name] = pts_world[m]
    return int(magenta.sum()), cols


def scan(data, step):
    """Sweep the scan poses; accumulate per-colour 3D points. Returns (max_magenta,
    obstacles) where obstacles = [(colour, centre_xy, n_pts, aabb)] and
    aabb = (xmin, xmax, ymin, ymax, top_z) from the depth point cloud -- used to plan a
    collision-free approach (lift above tops, descend clear of the others)."""
    mag = 0; acc = {}
    for pose in SCAN_POSES:
        move([pose], 8, data, step)
        m, cols = _view(data)
        mag = max(mag, m)
        for name, pts in cols.items():
            acc.setdefault(name, []).append(pts)
    obstacles = []
    for name, lst in acc.items():
        pts = np.vstack(lst)
        if len(pts) >= 30:
            center = np.median(pts[:, :2], axis=0)          # median centre = robust to depth outliers
            top = float(np.percentile(pts[:, 2], 90))        # 90th pct top, ignores stray high points
            obstacles.append((name, center, len(pts), top))
    return mag, obstacles


def pick_occluder(obstacles, pushed):
    """Target hidden behind one obstacle -> investigate the occluder most likely on the
    sightline to it: the most CENTRAL obstacle (smallest |y|, since a hidden target sits
    deep on the centre line), breaking ties by size. Skip already-pushed colours."""
    cands = [o for o in obstacles if o[0] not in pushed]
    if not cands:
        return None
    return min(cands, key=lambda o: (round(abs(o[1][1]), 2), -o[2]))


def _path_clear(q_from, q_to, centers, radius=0.045, n=8):
    """True if interpolating q_from->q_to keeps every gripper finger at least `radius`
    (xy) from each obstacle centre at every sampled config -- a robust point-cloud
    collision check that ignores depth outliers."""
    for i in range(n + 1):
        q = q_from + (q_to - q_from) * (i / n)
        _d.qpos[:6] = q
        mujoco.mj_forward(M, _d)
        for g in FINGER:
            p = _d.geom_xpos[g][:2]
            for c in centers:
                if np.linalg.norm(p - c) < radius:
                    return False
    return True


def push_aside(occ, obstacles, data, step):
    """Push the occluder OFF the platform toward its nearer y edge (drop-off is fine).
    COLLISION-AWARE from the depth point cloud: the approach descends BEHIND the target
    and the sweep runs toward the edge; before committing, the planned path is checked
    against the OTHER obstacles' centres, and if any segment would foul one the push is
    skipped (the search then tries a different occluder)."""
    name, occ_xy = occ[0], occ[1]
    others = [o[1] for o in obstacles if o[0] != name]      # the OTHER obstacles' centres
    side = 1.0 if occ_xy[1] >= 0 else -1.0                   # push toward the nearer y edge
    edge_y = PY1 if side > 0 else PY0
    dirv = np.array([0.0, side])
    pz = PLAT_TOP + 0.012
    r = 0.035
    cx = occ_xy[0] + 0.022                                  # detected front-face -> approx true centre x
    contact = np.array([cx, occ_xy[1] - side * r])
    end = np.array([cx, edge_y + side * 0.05])              # past the edge -> obstacle drops off
    theta, _ = tilt_for(end, dirv, pz)
    offd = FINGER_OFFSET * np.sin(theta)

    def gik(pt, z):
        return ik(gf_for_fingertip(pt, z, dirv, theta), dirv, theta)
    back = contact - dirv * (offd + 0.05)
    q_pre, q_desc = gik(back, pz + 0.07), gik(back, pz)
    q_con, q_end = gik(contact, pz), gik(end, pz)
    # point-cloud collision check: descend column + the whole sweep must clear the others
    if not (_path_clear(q_desc, q_con, others) and _path_clear(q_con, q_end, others)):
        print("    (planned push path would foul another obstacle -- skipping)")
        return
    move([q_pre, q_desc], 30, data, step)                   # raise-behind -> descend (clear of others)
    move([q_con, q_end], 160, data, step, step_size=0.0025)  # sweep the target off
    move([HOME], 20, data, step)


# ---------------------------------------------------------------- main loop
def place_target(rng):
    """Hide the target behind a RANDOM obstacle (its far +x side); return the colour it
    is behind (the robot is NOT told this -- it has to search for it)."""
    name = rng.choice(list(TARGET_HIDE_SPOTS))
    x, y = TARGET_HIDE_SPOTS[name]
    M.geom_pos[TARGET_GID] = [x, y, 0.0625]
    return name


def run(data, step, max_pushes=4):
    move([HOME], 30, data, step)
    pushed = []
    for attempt in range(max_pushes + 1):
        mag, obstacles = scan(data, step)
        print(f"scan {attempt}: target magenta px={mag}, obstacles="
              f"{[(o[0], tuple(np.round(o[1], 2))) for o in obstacles]}")
        if mag >= TARGET_SEEN_PX:
            print(f"  >>> TARGET CAPTURED (magenta px={mag}) after {attempt} push(es)")
            return True
        if attempt == max_pushes:
            break
        occ = pick_occluder(obstacles, pushed)
        if occ is None:
            print("  no new occluder to try -- giving up"); break
        name, c = occ[0], occ[1]
        print(f"  target hidden; pushing the {name} occluder at {tuple(np.round(c, 2))} aside")
        push_aside(occ, obstacles, data, step)
        pushed.append(name)
    print("  >>> FAILED to reveal the target")
    return False


def main(viewer_on=True, seed=None):
    rng = random.Random(seed)
    hidden = place_target(rng)
    print(f"[setup] target hidden behind the {hidden} obstacle (the robot doesn't know)")
    data = mujoco.MjData(M)
    data.qpos[:6] = HOME; data.ctrl[:6] = HOME
    mujoco.mj_forward(M, data)

    if not viewer_on:                                    # headless: just run + print
        for _ in range(400):
            mujoco.mj_step(M, data)

        def step():
            for _ in range(SCALE):
                mujoco.mj_step(M, data)
            return felt_force(data)
        run(data, step)
        return

    with mujoco.viewer.launch_passive(M, data) as viewer:
        def step():
            for _ in range(SCALE):
                mujoco.mj_step(M, data)
            if not viewer.is_running():
                raise SystemExit
            viewer.sync()
            time.sleep(0.001 * SCALE)                     # ~real time
            return felt_force(data)
        try:
            for _ in range(200):                          # settle the obstacles (visible)
                step()
            run(data, step)
            while viewer.is_running():                    # keep the window open after capture
                step()
        except SystemExit:
            pass


if __name__ == "__main__":
    main(viewer_on=("headless" not in sys.argv))
