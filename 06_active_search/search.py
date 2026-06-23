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

from config import *  # noqa: F401,F403  -- all tunable knobs live in config.py

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
M = mujoco.MjModel.from_xml_path("search_scene.xml")
_d = mujoco.MjData(M)
# Independent collision-planning world. Its obstacle/target poses and sizes are overwritten
# exclusively from perceived OBBs; live simulator qpos is never copied into it.
PM = mujoco.MjModel.from_xml_path("search_scene.xml")
_pd = mujoco.MjData(PM)
SID = M.site("gripperframe").id
JLO, JHI = M.jnt_range[:6, 0].copy(), M.jnt_range[:6, 1].copy()
SCALE = max(1, round(0.002 / M.opt.timestep))
# runtime perception state, written by scan()/run(), read by draw_overlays()
_perceived = {"obstacles": [], "target": None, "occluder": None, "explored": set(), "look_B": None}

FINGER = {g for g in range(M.ngeom)
          if M.body(M.geom_bodyid[g]).name in ("gripper", "moving_jaw_so101_v1")
          and M.geom_contype[g]}
OBST_GEOMS = {M.geom(n).id for n in ("ob_a", "ob_b", "ob_c")}
OBST_JOINTS = {"ob_a": "a_free", "ob_b": "b_free", "ob_c": "c_free"}
COLOR_GEOMS = {"red": M.geom("ob_a").id, "green": M.geom("ob_b").id, "cyan": M.geom("ob_c").id}
TARGET_GID = M.geom("target").id
TARGET_BID = M.body("target_body").id
TADR = int(M.jnt_qposadr[M.joint("target_free").id])   # target freejoint qpos address
TADR_V = int(M.jnt_dofadr[M.joint("target_free").id])  # ... and its dof (velocity) address
_pin_pos = [None]   # while searching, the target is pinned kinematically here; None = free (grasp)

# --- force-controlled grasp + lift (ported from 04_so_arm101_viz/reveal.py) ---
GB = M.body("gripper").id
GACT = M.actuator("gripper").id
GDOF = int(M.jnt_dofadr[M.joint("gripper").id])
CAM = M.camera("wrist_cam").id                          # eye-in-hand cam, rigidly on the gripper body
JAW_AXIS = np.array([0.0, 1.0, 0.0])    # the jaw opens along world +y -> the two fingers pinch the
#                                         target's -y / +y faces; only this axis is constrained, the
#                                         approach ANGLE stays free so the 5-DOF arm can reach it.


def _finger(name):
    """The VISUAL mesh geom for a finger (group 2) -- used only to read its tip vertices."""
    return next(g for g in range(M.ngeom) if M.geom_dataid[g] >= 0
                and M.mesh(M.geom_dataid[g]).name == name
                and M.geom_group[g] == 2)


FIXED, MOVING = _finger("wrist_roll_follower_so101_v1"), _finger("moving_jaw_so101_v1")


def _tip(d, g):
    """World position of a finger TIP (lowest-z fifth of its mesh)."""
    mid = M.geom_dataid[g]
    v = (M.mesh_vert[M.mesh_vertadr[mid]:M.mesh_vertadr[mid] + M.mesh_vertnum[mid]]
         @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return v[v[:, 2] < np.percentile(v[:, 2], 20)].mean(0)


def grasp_ik(pos, grip, jaw_axis=JAW_AXIS, seed=(0, 0.4, 0.7, 0.7, 0, 0.0), iters=900, lam=0.06, w_rot=0.7):
    """IK so the FIXED fingertip reaches `pos` with the JAW axis aligned to `jaw_axis` (a left-right
    pinch). Only the jaw axis is constrained -- the approach angle is free, which is what makes it
    reachable on the 5-DOF arm. `jaw_axis` follows the target's azimuth (tangential) so the wrist
    roll the arm must achieve stays small for off-centre targets. (Reuses the _d IK workspace.)"""
    _d.qpos[:6] = seed; _d.qpos[5] = grip
    for _ in range(iters):
        mujoco.mj_forward(M, _d)
        pp = _tip(_d, FIXED)
        ep = pos - pp
        R = _d.xmat[GB].reshape(3, 3)
        eo = np.cross(R[:, 0], jaw_axis)
        jp = np.zeros((3, M.nv)); jr = np.zeros((3, M.nv))
        mujoco.mj_jac(M, _d, jp, None, pp, GB)
        mujoco.mj_jacBody(M, _d, None, jr, GB)
        J = np.vstack([jp[:, :6], w_rot * jr[:, :6]])
        e = np.concatenate([ep, w_rot * eo])
        _d.qpos[:6] = np.clip(_d.qpos[:6] + J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e),
                              JLO, JHI)
    q = _d.qpos[:6].copy(); q[5] = grip
    return q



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


def tilt_for(ft, push_dir, pz, iters=500):
    best = (np.deg2rad(90), 1e9)
    for deg in (0, 15, 30, 45, 60, 75, 90):
        th = np.deg2rad(deg)
        gt = gf_for_fingertip(ft, pz, push_dir, th)
        ik(gt, push_dir, th, iters=iters)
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


def _obb(pts):
    """2-D oriented box of an obstacle's point cloud (PCA on xy, cat_loop-style). Returns
    (centre_xy, half_xy, R2, top, ymin_world, ymax_world): R2 is the box orientation (near-
    isotropic clouds fall back to no rotation so it doesn't spin); ymin/ymax_world give the
    world-y extent, used by the side-push which runs along world y."""
    p = pts[:, :2]
    centroid = np.median(p, axis=0)                          # robust centre (front-face dense), not the
    rel = p - centroid                                       # raw mean (skewed by depth outliers)
    cov = (rel.T @ rel) / max(len(rel) - 1, 1)
    w, v = np.linalg.eigh(cov); v = v[:, ::-1]               # column 0 = major axis
    if w[1] > 1e-12 and w[1] / max(w[0], 1e-12) < 2.25:      # near-isotropic -> no preferred axis
        v = np.eye(2)
    if np.linalg.det(v) < 0:
        v[:, 1] = -v[:, 1]                                   # keep right-handed
    proj = rel @ v
    pmin = np.percentile(proj, 10, axis=0)                   # robust extents -- drop the depth outliers
    pmax = np.percentile(proj, 90, axis=0)                   # (raw min/max pulled the box way off)
    centre = centroid + v @ ((pmin + pmax) / 2)
    half = np.maximum((pmax - pmin) / 2, 0.005)
    top = float(np.percentile(pts[:, 2], 90))
    return centre, half, v, top, float(np.percentile(p[:, 1], 10)), float(np.percentile(p[:, 1], 90))


def _fit_obstacles(acc):
    """Fit final obstacle OBBs from accumulated per-colour RGB-D point clouds."""
    obstacles = []
    for name, lst in acc.items():
        pts = np.vstack(lst)
        if len(pts) >= 30:
            obb = _obb(pts)                                  # (centre_xy, half_xy, R2, top, ymin_w, ymax_w)
            obstacles.append((name, obb[0], len(pts), obb[3], obb))
    return obstacles


def _target_obb_from_points(points):
    """Fit a target OBB from fused magenta RGB-D points, anchoring its bottom on the platform."""
    if not len(points):
        return None
    tp = points[points[:, 2] < PLAT_TOP + TARGET_MAX_H]       # drop spurious high back-projection points
    if len(tp) < 8:
        return None
    cxy, hxy, R2, _, _, _ = _obb(tp)                          # PCA xy footprint (cat_loop-style)
    ztop = min(float(np.percentile(tp[:, 2], 90)), PLAT_TOP + TARGET_MAX_H)
    centre = np.array([cxy[0], cxy[1], (PLAT_TOP + ztop) / 2])
    half = np.array([hxy[0], hxy[1], max((ztop - PLAT_TOP) / 2, 0.008)])
    R = np.eye(3); R[:2, :2] = R2
    return centre, half, R


def _floor_cells(data, res=COVERAGE_RES):
    """Grid cells (res m) of platform-floor surface DIRECTLY visible from the wrist cam right now:
    a proxy for how much of the line-of-sight blind region the current viewpoint has revealed.
    A depth pixel counts if it lands ON the platform top (not on an obstacle) and within bounds."""
    cam = M.camera("wrist_cam").id
    _dep_r.update_scene(data, camera="wrist_cam", scene_option=_opt)
    dep = _dep_r.render()
    fovy = np.deg2rad(float(M.cam_fovy[cam])); H, W = dep.shape; f = 0.5 * H / np.tan(fovy / 2)
    cp = data.cam_xpos[cam].copy(); cm = data.cam_xmat[cam].reshape(3, 3).copy()
    ys, xs = np.mgrid[0:H, 0:W]
    pw = cp + np.stack([(xs - W / 2) / f * dep, -(ys - H / 2) / f * dep, -dep], axis=-1) @ cm.T
    on = ((dep > 0.04) & (dep < 1.0) & (np.abs(pw[:, :, 2] - PLAT_TOP) < 0.012)
          & (pw[:, :, 0] > PX0) & (pw[:, :, 0] < PX1) & (pw[:, :, 1] > PY0) & (pw[:, :, 1] < PY1))
    return set(map(tuple, np.floor(pw[on][:, :2] / res).astype(int)))


def _look_ik(eye, look_at, seed=HOME, iters=600, lam=0.08, w_rot=0.5):
    """Pose IK that places the WRIST CAMERA at `eye` with its optical axis pointing at `look_at`
    (the camera is rigidly on the gripper body, so the gripper-body Jacobian moves it). Used to aim
    the eye-in-hand cam straight into a specific blind region. Returns (q, eye_err_m, aim_cos)."""
    d = _d; d.qpos[:6] = np.array(seed, float)
    for _ in range(iters):
        mujoco.mj_forward(M, d)
        cp = d.cam_xpos[CAM].copy(); cm = d.cam_xmat[CAM].reshape(3, 3)
        ep = eye - cp
        fwd = look_at - cp; fwd /= np.linalg.norm(fwd) + 1e-9
        eo = np.cross(-cm[:, 2], fwd)                    # rotate the optical axis (-Z cam) toward fwd
        jp = np.zeros((3, M.nv)); jr = np.zeros((3, M.nv))
        mujoco.mj_jac(M, d, jp, jr, cp, GB)
        J = np.vstack([jp[:, :6], w_rot * jr[:, :6]])
        e = np.concatenate([ep, w_rot * eo])
        d.qpos[:6] = np.clip(d.qpos[:6] + J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e), JLO, JHI)
    q = d.qpos[:6].copy()
    mujoco.mj_forward(M, d)
    fwd = look_at - d.cam_xpos[CAM]; fwd /= np.linalg.norm(fwd) + 1e-9
    return q, float(np.linalg.norm(eye - d.cam_xpos[CAM])), float(np.dot(-d.cam_xmat[CAM].reshape(3, 3)[:, 2], fwd))


def _blind_regions(seen, obstacles, res=COVERAGE_RES):
    """Cluster the platform grid cells that are NOT directly seen and NOT under a known obstacle
    footprint -- these are the line-of-sight blind regions that could hide the target. Returns the
    cluster centroids (xy) sorted largest-first, each with its cell count."""
    ix0, ix1 = int(np.floor(PX0 / res)), int(np.ceil(PX1 / res))
    iy0, iy1 = int(np.floor(PY0 / res)), int(np.ceil(PY1 / res))
    occ = set()
    for o in obstacles:
        c, h, R2 = o[4][0], o[4][1], o[4][2]
        for cx in range(ix0, ix1 + 1):
            for cy in range(iy0, iy1 + 1):
                p = np.array([(cx + 0.5) * res, (cy + 0.5) * res]) - c
                if np.all(np.abs(R2.T @ p) <= h + res):  # cell centre inside the obstacle OBB
                    occ.add((cx, cy))
    blind = {(cx, cy) for cx in range(ix0, ix1) for cy in range(iy0, iy1)} - seen - occ
    regions, todo = [], set(blind)
    while todo:                                          # 4-neighbour flood fill into clusters
        seed = todo.pop(); stack = [seed]; comp = [seed]
        while stack:
            cx, cy = stack.pop()
            for nb in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                if nb in todo:
                    todo.remove(nb); stack.append(nb); comp.append(nb)
        cen = np.mean([[(cx + 0.5) * res, (cy + 0.5) * res] for cx, cy in comp], axis=0)
        regions.append((cen, len(comp)))
    return sorted(regions, key=lambda r: -r[1])


def _region_seen_frac(B, seen, res=COVERAGE_RES, rad=0.045):
    """Fraction of grid cells within `rad` of B that are now in `seen` (how covered the region is)."""
    n = tot = 0
    span = int(np.ceil(rad / res))
    bx, by = int(np.floor(B[0] / res)), int(np.floor(B[1] / res))
    for cx in range(bx - span, bx + span + 1):
        for cy in range(by - span, by + span + 1):
            if abs((cx + 0.5) * res - B[0]) < rad and abs((cy + 0.5) * res - B[1]) < rad:
                tot += 1; n += (cx, cy) in seen
    return n / max(tot, 1)


def _goto_clear(q5, grip, data, step, ignore=frozenset(), label=None):
    """Move along an RRT path checked against the latest perceived OBB planning world.

    Live objects may separately be pinned by _OBS_Q while the camera repositions, but their
    simulator poses are not inputs to collision planning.
    """
    margins = {**{g: APPROACH_MARGIN for g in OBST_GEOMS}, M.geom("floor").id: GRASP_FLOOR_MARGIN}
    t0 = time.monotonic()
    if label:
        print(f"    planning route: {label}", flush=True)
    for seed in range(4):
        try:
            path = _plan_approach(data.qpos[:5], np.asarray(q5)[:5], grip, margins,
                                  ignore=ignore, seed=seed, max_iter=6000)
        except RuntimeError:
            continue
        move([[*q, grip] for q in path], 8, data, step)
        if label:
            print(f"    route complete: {label} ({time.monotonic() - t0:.1f}s)", flush=True)
        return True
    if label:
        print(f"    route failed: {label} ({time.monotonic() - t0:.1f}s)", flush=True)
    return False


def _look_into(B, seen, data, step):
    """Aim the wrist cam straight into the blind region centred at B from a set of OVERHEAD vantage
    points (above + slightly toward the base, so the line of sight clears the short occluder), and
    look. Each move is COLLISION-FREE (the obstacles are frozen + routed around). Returns
    (best_magenta, outcome): 'captured' if the target became visible, 'covered' if the region's floor
    got seen but holds no target, 'blocked' if no reachable, collision-free vantage could see in."""
    entry = data.qpos[:6].copy()
    look = np.array([B[0], B[1], PLAT_TOP])
    best = 0; covered = False
    for dx in LOOK_BACKOFFS:
        for h in LOOK_HEIGHTS:
            eye = np.array([B[0] - dx, B[1], PLAT_TOP + h])
            q, perr, aim = _look_ik(eye, look)
            if perr > LOOK_REACH_TOL or aim < 0.9:       # cam can't reach / can't aim there
                continue
            if _arm_collides(q[:5], GRIP_CLOSED, ignore={TARGET_GID}):
                continue                                 # vantage pose itself fouls an obstacle
            if not _goto_clear(q[:5], GRIP_CLOSED, data, step, ignore={TARGET_GID}):
                continue                                 # no collision-free path to this vantage
            m, _ = _view(data); seen |= _floor_cells(data)
            best = max(best, m)
            if m >= TARGET_SEEN_PX:
                return best, "captured"
            if _region_seen_frac(B, seen) >= LOOK_COVERED_FRAC:
                covered = True
                break
        if covered:
            break
    _goto_clear(entry[:5], entry[5], data, step, ignore={TARGET_GID})
    return best, ("covered" if covered else "blocked")


def _point_count(store, name=None):
    """Count stored point-cloud rows for one colour or for the target list."""
    if name is None:
        return sum(len(p) for p in store)
    return sum(len(p) for p in store.get(name, ()))


def _collect_scan_view(data, acc, target_pts, seen=None):
    """Collect all visible obstacle clouds plus magenta target cloud from the current wrist view."""
    m, cols = _view(data)
    if seen is not None:
        seen |= _floor_cells(data)
    for name, pts in cols.items():
        acc.setdefault(name, []).append(pts)
    if m:
        w = _grab_magenta(data)
        if len(w):
            target_pts.append(w)
    return m


def _refine_scan_views(data, step, acc, target_pts, seen):
    """Add focused camera views for every preliminary OBB so fused boxes are less single-view biased."""
    obstacles = _fit_obstacles(acc)
    if not SCAN_REFINE_ENABLED or not obstacles:
        return 0
    _perceived["obstacles"] = obstacles
    _perceived["target"] = _target_obb_from_points(np.vstack(target_pts)) if target_pts else None
    _set_plan_obstacles(obstacles)                            # route refinement views around perceived OBBs
    entry = data.qpos[:6].copy()
    _snapshot_obstacles(data)                                 # physical pinning only; planning uses OBBs above
    best_mag = 0

    def goto_refine(q):
        q = np.asarray(q, float)
        if _arm_collides(q[:5], GRIP_CLOSED, ignore={TARGET_GID}):
            return False
        if not _edge_clear(data.qpos[:5], q[:5], GRIP_CLOSED, res=0.04, ignore={TARGET_GID}):
            return False
        move([q], 4, data, step)
        return True

    def visit_focus(label, cxy, top):
        nonlocal best_mag
        accepted = 0
        look = np.array([cxy[0], cxy[1], min(max(top, PLAT_TOP + 0.025), PLAT_TOP + 0.08)])
        for ox, oy, h in SCAN_REFINE_OFFSETS:
            eye = np.array([cxy[0] + ox, cxy[1] + oy, PLAT_TOP + h])
            q, perr, aim = _look_ik(eye, look, seed=data.qpos[:6])
            if perr > LOOK_REACH_TOL * 1.5 or aim < 0.85:
                continue
            if _arm_collides(q[:5], GRIP_CLOSED, ignore={TARGET_GID}):
                continue
            if not goto_refine(q):
                continue
            before = _point_count(target_pts) if label == "target" else _point_count(acc, label)
            m = _collect_scan_view(data, acc, target_pts, None)
            best_mag = max(best_mag, m)
            after = _point_count(target_pts) if label == "target" else _point_count(acc, label)
            if after - before >= SCAN_REFINE_MIN_GAIN or m >= TARGET_SEEN_PX:
                accepted += 1
                if accepted >= SCAN_REFINE_MAX_VIEWS:
                    break

    try:
        for obstacle in obstacles:
            visit_focus(obstacle[0], obstacle[1], obstacle[3])
        target_ob = _target_obb_from_points(np.vstack(target_pts)) if target_pts else None
        if target_ob is not None:
            visit_focus("target", target_ob[0][:2], target_ob[0][2] + target_ob[1][2])
    finally:
        goto_refine(entry)
        _OBS_Q.clear()
    return best_mag


def _obstacle_by_name(name):
    for obstacle in _perceived.get("obstacles", ()):
        if obstacle[0] == name:
            return obstacle
    return None


def _publish_obstacle_update(updated):
    obstacles = [o for o in _perceived.get("obstacles", ()) if o[0] != updated[0]]
    obstacles.append(updated)
    _perceived["obstacles"] = obstacles
    _set_plan_obstacles(obstacles)


def _publish_predicted_obstacle_shift(name, delta_xy):
    obstacle = _obstacle_by_name(name)
    if obstacle is None:
        return False
    old_name, cxy, npts, top, obb = obstacle
    centre_xy, half_xy, R2, ymin_w, ymax_w = obb[0], obb[1], obb[2], obb[4], obb[5]
    delta_xy = np.asarray(delta_xy, float)
    new_cxy = np.asarray(cxy, float) + delta_xy
    new_obb = (np.asarray(centre_xy, float) + delta_xy, half_xy, R2, top, ymin_w + delta_xy[1], ymax_w + delta_xy[1])
    _publish_obstacle_update((old_name, new_cxy, npts, top, new_obb))
    return True


def _collect_named_obstacle_view(data, name, acc):
    """Collect only one obstacle colour from the current wrist-camera view."""
    _, cols = _view(data)
    if name in cols:
        acc.setdefault(name, []).append(cols[name])
        return len(cols[name])
    return 0


def _refine_one_obstacle(name, data, step, max_views=5):
    """Targeted multi-view refresh for exactly one obstacle OBB before/after pushing it."""
    obstacle = _obstacle_by_name(name)
    if obstacle is None:
        return False
    _set_plan_obstacles(_perceived["obstacles"])
    entry = data.qpos[:6].copy()
    _snapshot_obstacles(data)
    cxy, top = obstacle[1], obstacle[3]
    look = np.array([cxy[0], cxy[1], min(max(top, PLAT_TOP + 0.025), PLAT_TOP + 0.08)])
    offsets = tuple(SCAN_REFINE_OFFSETS) + (
        (-0.10,  0.00, 0.24),
        (-0.06,  0.13, 0.23),
        (-0.06, -0.13, 0.23),
        ( 0.03,  0.10, 0.24),
        ( 0.03, -0.10, 0.24),
    )
    acc = {}
    accepted = 0

    def goto_refine(q):
        q = np.asarray(q, float)
        if _arm_collides(q[:5], GRIP_CLOSED, ignore={TARGET_GID}):
            return False
        if not _edge_clear(data.qpos[:5], q[:5], GRIP_CLOSED, res=0.04, ignore={TARGET_GID}):
            return False
        move([q], 4, data, step)
        return True

    try:
        for ox, oy, h in offsets:
            eye = np.array([cxy[0] + ox, cxy[1] + oy, PLAT_TOP + h])
            q, perr, aim = _look_ik(eye, look, seed=data.qpos[:6])
            if perr > LOOK_REACH_TOL * 1.5 or aim < 0.85:
                continue
            if not goto_refine(q):
                continue
            if _collect_named_obstacle_view(data, name, acc) >= SCAN_REFINE_MIN_GAIN:
                accepted += 1
            if accepted >= max_views:
                break
    finally:
        goto_refine(entry)
        _OBS_Q.clear()

    if name not in acc or len(np.vstack(acc[name])) < 30:
        return False
    refined = _fit_obstacles({name: acc[name]})
    if not refined:
        return False
    _publish_obstacle_update(refined[0])
    print(f"  perception: refreshed {name} OBB from {accepted} targeted views", flush=True)
    return True


def scan(data, step, seen=None):
    """Sweep the scan poses; accumulate per-colour 3D points. Returns (max_magenta,
    obstacles) where obstacles = [(colour, centre_xy, n_pts, top_z, obb)] and obb is the
    PCA oriented box from `_obb` -- used for the overlay and the (world-y) side-push. If `seen`
    is given, the per-pose visible floor cells are added to it (for the active-look coverage)."""
    mag = 0; acc = {}; target_pts = []
    for pose in SCAN_POSES:
        move([pose], 8, data, step)
        mag = max(mag, _collect_scan_view(data, acc, target_pts, seen))
    _refine_scan_views(data, step, acc, target_pts, seen)      # improves OBBs/overlay; coarse scan still gates capture
    obstacles = _fit_obstacles(acc)
    target_ob = _target_obb_from_points(np.vstack(target_pts)) if target_pts else None
    _perceived["obstacles"] = obstacles                      # publish for the viewer overlay
    _perceived["target"] = target_ob
    _set_plan_obstacles(obstacles)                            # RRT world comes from these OBBs only
    _set_plan_target(target_ob if mag >= TARGET_SEEN_PX else None)
    return mag, obstacles


def _occluder_for(B, obstacles, pushed):
    """The obstacle most likely fronting blind region B: the un-pushed obstacle closest to the line
    of sight from the base (origin) to B, and nearer the base than B. Falls back to pick_occluder."""
    los = B / (np.linalg.norm(B) + 1e-9)
    cands = []
    for o in obstacles:
        if o[0] in pushed:
            continue
        c = o[1]
        along = float(c @ los); lateral = float(np.linalg.norm(c - along * los))
        if along < np.linalg.norm(B) + 0.02:             # in front of (or beside) the region
            cands.append((lateral, o))
    if not cands:
        return pick_occluder(obstacles, pushed)
    return min(cands, key=lambda t: t[0])[1]


def pick_occluder(obstacles, pushed):
    """Investigate the OUTER occluders first (largest |y|): a side obstacle nudges cleanly
    toward its empty outer edge, whereas a central one shoved sideways would land next to --
    and then block the push of -- its neighbour. Central obstacles are tried last, once the
    sides are already clear. Breaking ties by size. Skip already-pushed colours."""
    cands = [o for o in obstacles if o[0] not in pushed]
    if not cands:
        return None
    return max(cands, key=lambda o: (round(abs(o[1][1]), 2), o[2]))


# --- collision-aware grasp approach (RRT-connect, ported from reveal.py) -------------
# The approach is searched against OBB proxies reconstructed from RGB-D. The live simulator's
# obstacle/target qpos is never copied into the planning world.
_MARKERS = {M.geom("cam_body").id, M.geom("cam_lens").id}
_ARM_BODIES = {"base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper",
               "moving_jaw_so101_v1"}
# ARM_IDS = only the actual arm/gripper collision geoms (NOT the static platform/ped, which
# are neither arm nor obstacle -- they must not count as the arm hitting an obstacle).
ARM_IDS = {g for g in range(M.ngeom) if g not in _MARKERS and M.geom_contype[g]
           and M.body(M.geom_bodyid[g]).name in _ARM_BODIES}
_OBADR = {gid: int(M.jnt_qposadr[M.joint(OBST_JOINTS[M.geom(gid).name]).id]) for gid in OBST_GEOMS}
_OBS_Q = {}   # live freejoint snapshots used only to pin physical objects during execution
_PLAN_ACTIVE = set()
_PLAN_OBBS = {}
_PLAN_MARGINS = {}
_grasp_fc = [None]   # None during search; set to GFC during the force-close + lift (applied per substep)
_clear_skip = [None] # geom id of the obstacle currently being shoved clear (left free, not re-pinned)


def _repin_obstacles(data, skip=None):
    """Hold the shoved-aside obstacles where they were snapshotted (so they don't drift under the
    arm during the slow grasp). `skip` leaves one obstacle FREE (the one being shoved clear). The
    target is NOT pinned here -- it must be liftable."""
    for gid, adr in _OBADR.items():
        if gid == skip:
            continue
        data.qpos[adr:adr + 7] = _OBS_Q[gid]
        dof = int(M.jnt_dofadr[M.joint(OBST_JOINTS[M.geom(gid).name]).id])
        data.qvel[dof:dof + 6] = 0


def _yaw_quat(R):
    """MuJoCo wxyz quaternion for a yaw-only OBB rotation."""
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _set_plan_obb(gid, obb):
    """Write one perceived (centre, half, R) OBB into the independent planning model."""
    centre, half, R = obb
    pgid = PM.geom(M.geom(gid).name).id
    PM.geom_size[pgid] = np.maximum(np.asarray(half, float), 0.003)
    if gid == TARGET_GID:
        adr = int(PM.jnt_qposadr[PM.joint("target_free").id])
    else:
        adr = int(PM.jnt_qposadr[PM.joint(OBST_JOINTS[M.geom(gid).name]).id])
    _pd.qpos[adr:adr + 3] = centre
    _pd.qpos[adr + 3:adr + 7] = _yaw_quat(R)
    _PLAN_OBBS[gid] = (np.asarray(centre, float).copy(),
                       np.asarray(half, float).copy(),
                       np.asarray(R, float).copy())
    _PLAN_ACTIVE.add(gid)


def _set_plan_obstacles(obstacles):
    """Refresh planning obstacles from the latest RGB-D obstacle OBBs."""
    for gid in OBST_GEOMS:
        _PLAN_ACTIVE.discard(gid)
        _PLAN_OBBS.pop(gid, None)
    for obstacle in obstacles:
        name, _, _, top, ob = obstacle
        centre_xy, half_xy, R2 = ob[0], ob[1], ob[2]
        centre = np.array([centre_xy[0], centre_xy[1], (PLAT_TOP + top) / 2])
        half = np.array([half_xy[0], half_xy[1], max((top - PLAT_TOP) / 2, 0.005)])
        R = np.eye(3); R[:2, :2] = R2
        _set_plan_obb(COLOR_GEOMS[name], (centre, half, R))


def _set_plan_target(obb):
    """Refresh the target proxy from its magenta point-cloud OBB."""
    _PLAN_ACTIVE.discard(TARGET_GID)
    _PLAN_OBBS.pop(TARGET_GID, None)
    if obb is not None:
        _set_plan_obb(TARGET_GID, obb)


def _snapshot_obstacles(data):
    """Snapshot live poses only for physical pinning during slow execution.

    Collision planning does not consume these values; it uses _PLAN_OBBS from RGB-D.
    """
    _OBS_Q.clear()
    for gid, adr in _OBADR.items():
        _OBS_Q[gid] = data.qpos[adr:adr + 7].copy()


def _arm_collides(q5, grip, ignore=frozenset()):
    """Collision query against perceived OBB proxies, never live obstacle qpos.

    The static floor remains a known scene boundary. mj_geomDistance is used directly
    rather than broadphase contacts, so runtime OBB sizes are respected exactly.
    """
    _pd.qpos[:6] = [*q5, grip]
    mujoco.mj_forward(PM, _pd)
    env = ((_PLAN_ACTIVE | {M.geom("floor").id}) - set(ignore))
    for gid in env:
        pgid = gid
        margin = float(_PLAN_MARGINS.get(gid, 0.0))
        for arm_gid in ARM_IDS:
            if mujoco.mj_geomDistance(PM, _pd, arm_gid, pgid, margin + 0.05, None) <= margin:
                return True
    return False


def _edge_clear(a, b, grip, res=0.05, ignore=frozenset()):
    """True if the straight joint-space segment a->b is collision-free (sampled every `res` rad)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(int(np.abs(b - a).max() / res), 1)
    return not any(_arm_collides(a + (b - a) * (i / n), grip, ignore) for i in range(n + 1))


def _shortcut(path, grip, rng, ignore, rounds=200):
    """Shortcut-smooth: repeatedly replace a sub-path with a straight edge if it stays clear."""
    path = [np.asarray(p, float) for p in path]
    for _ in range(rounds):
        if len(path) <= 2:
            break
        i, j = sorted(int(x) for x in rng.integers(0, len(path), 2))
        if j - i >= 2 and _edge_clear(path[i], path[j], grip, ignore=ignore):
            path = path[:i + 1] + path[j:]
    return path


def _plan_approach(start5, goal5, grip, margins, ignore=frozenset(), **kw):
    """Plan a collision-free approach in the 5 arm joints (jaw held at `grip`), treating the
    obstacles/target/floor as obstacles, each inflated by margins[geom_id] so the executed
    dynamic path keeps a real gap despite controller lag. Env geoms in `ignore` are not treated
    as collisions (the grasp passes the target -- the goal is meant to straddle it)."""
    old = _PLAN_MARGINS.copy()
    _PLAN_MARGINS.clear()
    _PLAN_MARGINS.update(margins)
    try:
        return _rrt_connect(start5, goal5, grip, ignore=ignore, **kw)
    finally:
        _PLAN_MARGINS.clear()
        _PLAN_MARGINS.update(old)


def _rrt_connect(start5, goal5, grip, ignore=frozenset(), max_iter=4000, step=0.25, seed=0):
    """RRT-connect in the 5 arm joints from start to goal, with the (inflated) obstacles.
    Returns a collision-free, shortcut-smoothed path of 5-DOF configs ending at goal. Raises
    if the goal itself collides or no path is found within max_iter."""
    start5 = np.asarray(start5[:5], float); goal5 = np.asarray(goal5[:5], float)
    if _arm_collides(goal5, grip, ignore):
        raise RuntimeError("approach goal itself collides with an obstacle")
    if _edge_clear(start5, goal5, grip, ignore=ignore):
        return [goal5]
    rng = np.random.default_rng(seed)
    lo, hi = JLO[:5], JHI[:5]
    Ta, Pa = [start5], [-1]
    Tb, Pb = [goal5], [-1]

    def extend(T, P, q):
        i = int(np.argmin([np.linalg.norm(t - q) for t in T]))
        d = q - T[i]; dist = float(np.linalg.norm(d))
        if dist < 1e-6:
            return None
        qn = T[i] + d / dist * min(step, dist)
        if _arm_collides(qn, grip, ignore) or not _edge_clear(T[i], qn, grip, ignore=ignore):
            return None
        T.append(qn); P.append(i); return len(T) - 1

    def to_root(T, P, i):
        out = []
        while i != -1:
            out.append(T[i]); i = P[i]
        return out

    for _ in range(max_iter):
        ai = extend(Ta, Pa, rng.uniform(lo, hi))
        if ai is not None:
            bi = int(np.argmin([np.linalg.norm(t - Ta[ai]) for t in Tb]))
            if _edge_clear(Ta[ai], Tb[bi], grip, ignore=ignore):
                path = to_root(Ta, Pa, ai)[::-1] + to_root(Tb, Pb, bi)
                if np.linalg.norm(path[0] - start5) > np.linalg.norm(path[-1] - start5):
                    path = path[::-1]
                return _shortcut(path, grip, rng, ignore)
        Ta, Pa, Tb, Pb = Tb, Pb, Ta, Pa
    raise RuntimeError("no collision-free approach found")


def _grab_magenta(data):
    """Back-project the magenta TARGET pixels of the current wrist-cam view to world points (the
    same depth fusion as the obstacle clouds). Returns an Nx3 array (possibly empty)."""
    _rgb_r.update_scene(data, camera="wrist_cam", scene_option=_opt)
    rgb = _rgb_r.render()
    _dep_r.update_scene(data, camera="wrist_cam", scene_option=_opt)
    depth = _dep_r.render()
    r, g, b = rgb[:, :, 0].astype(int), rgb[:, :, 1].astype(int), rgb[:, :, 2].astype(int)
    mag = (r > 150) & (g < 110) & (b > 150)
    fovy = np.deg2rad(float(M.cam_fovy[CAM])); H, W = depth.shape; f = 0.5 * H / np.tan(fovy / 2)
    cam_pos = data.cam_xpos[CAM].copy(); cam_mat = data.cam_xmat[CAM].reshape(3, 3).copy()
    ys, xs = np.mgrid[0:H, 0:W]
    world = cam_pos + np.stack([(xs - W / 2) / f * depth, -(ys - H / 2) / f * depth, -depth], -1) @ cam_mat.T
    m = mag & (depth > 0.04) & (depth < 1.0) & (world[:, :, 2] > PLAT_TOP - 0.01)
    return world[m] if m.any() else np.empty((0, 3))


def _target_obb_now(data, step):
    """Look at the now-visible target, gather the magenta cloud, and fit an OBB (centre, half, R) in
    world axes. If the search captured the target by aiming the camera INTO a blind region (no push,
    so it's still occluded from the low scan poses), perceive it from those same OVERHEAD vantages;
    otherwise sweep the scan poses (the target is in the open after a push)."""
    pts = []
    B = _perceived.get("look_B")
    if B is not None:                                   # still behind the occluder -> overhead look-in
        look = np.array([B[0], B[1], PLAT_TOP])
        for dx in LOOK_BACKOFFS:
            for h in LOOK_HEIGHTS:
                q, perr, aim = _look_ik(np.array([B[0] - dx, B[1], PLAT_TOP + h]), look)
                if perr > LOOK_REACH_TOL or aim < 0.9:
                    continue
                if _arm_collides(q[:5], GRIP_CLOSED, ignore={TARGET_GID}):
                    continue
                if not _goto_clear(q[:5], GRIP_CLOSED, data, step, ignore={TARGET_GID}):
                    continue
                w = _grab_magenta(data)
                if len(w):
                    pts.append(w)
    if not pts:                                         # fallback / post-push: low scan sweep
        for pose in SCAN_POSES:
            move([pose], 8, data, step)
            w = _grab_magenta(data)
            if len(w):
                pts.append(w)
    if not pts:
        return _perceived.get("target")
    tp = np.vstack(pts)
    ob = _target_obb_from_points(tp)
    if ob is not None:
        _perceived["target"] = ob
        return ob
    return _perceived.get("target")


def _colliding_obs(q5, grip, geoms=None):
    """Perceived obstacle OBBs intersecting the arm at this pose, deepest first."""
    _pd.qpos[:6] = [*q5, grip]
    mujoco.mj_forward(PM, _pd)
    test_geoms = ARM_IDS if geoms is None else geoms
    depth = {}
    for gid in _PLAN_ACTIVE & OBST_GEOMS:
        for arm_gid in test_geoms:
            dist = float(mujoco.mj_geomDistance(PM, _pd, arm_gid, gid, 0.05, None))
            if dist <= 0.0:
                depth[gid] = min(depth.get(gid, 0.0), dist)
    return sorted(depth, key=depth.get)


def _segment_blocker_scores(a, b, grip, res=0.05, geoms=None):
    """Count which perceived obstacle OBBs block a sampled joint-space segment."""
    a, b = np.asarray(a[:5], float), np.asarray(b[:5], float)
    n = max(int(np.abs(b - a).max() / res), 1)
    scores = {}
    for i in range(n + 1):
        q = a + (b - a) * (i / n)
        for gid in _colliding_obs(q, grip, geoms=geoms):
            scores[gid] = scores.get(gid, 0) + 1
    return scores


def _obvious_grasp_blocker(start5, qd_hi, qd):
    """Return the obstacle that clearly blocks the grasp path, or None.

    A blocker near the target is treated aggressively: if the pre-engage pose, engage pose, or
    vertical descent corridor intersects an obstacle OBB, it is a real grasp-side obstruction.
    The longer approach from the current pose to pre-engage is left to RRT; a straight-line
    collision there is not necessarily a real obstruction because it may be easy to route around.
    """
    near = _segment_blocker_scores(qd_hi, qd, STRADDLE, res=0.025, geoms=FINGER)
    for q in (qd_hi, qd):
        for gid in _colliding_obs(q[:5], STRADDLE, geoms=FINGER):
            near[gid] = near.get(gid, 0) + 3
    if near:
        gid, hits = max(near.items(), key=lambda kv: kv[1])
        if hits >= 3:
            return gid
    return None


def _first_blocked_grasp_q(start5, qd_hi, qd, blocker):
    """First sampled grasp-path pose where `blocker` intersects the arm."""
    a, b = np.asarray(qd_hi[:5], float), np.asarray(qd[:5], float)
    n = max(int(np.abs(b - a).max() / 0.025), 1)
    for i in range(n + 1):
        q = a + (b - a) * (i / n)
        if blocker in _colliding_obs(q, STRADDLE, geoms=FINGER):
            return np.array([*q, STRADDLE])
    return None


def _obstacle_for_gid(gid, obstacles):
    """Map an obstacle geom id back to the latest perceived obstacle tuple used by push_aside()."""
    name = next((n for n, g in COLOR_GEOMS.items() if g == gid), None)
    if name is None:
        return None
    for obstacle in obstacles:
        if obstacle[0] == name:
            return obstacle
    return None


def _push_grasp_blocker(gid, data, step):
    """Use the regular search push program to clear an obstacle blocking the grasp path."""
    obstacles = list(_perceived.get("obstacles", ()))
    occ = _obstacle_for_gid(gid, obstacles)
    if occ is None:
        return False
    push_side = None
    if TARGET_GID in _PLAN_OBBS:
        dy = float(occ[1][1] - _PLAN_OBBS[TARGET_GID][0][1])
        if abs(dy) > 0.015:
            push_side = 1.0 if dy > 0 else -1.0              # move away from the target/corridor
    print(f"  grasp: {occ[0]} clearly blocks the grasp path -> pushing it aside")
    return push_aside(occ, obstacles, data, step, ignore={TARGET_GID}, push_side=push_side)


def _clear_grasp_side(oc, half_t, jaw, blocked_q, data, step):
    """Shove the obstacle ACTUALLY colliding with the gripper at the engage goal out of the grasp
    corridor -- pushed radially AWAY from the target (the reveal-only search push often leaves the
    occluder still crowding the approach). Pins everything else (incl. the target), frees that one,
    and pushes it with the same tilt-IK sweep as the search. False if it can't be cleared."""
    blockers = _colliding_obs(blocked_q[:5], STRADDLE, geoms=FINGER)
    if not blockers:
        return False
    blocker = blockers[0]
    blocker_name = next((n for n, g in COLOR_GEOMS.items() if g == blocker), M.geom(blocker).name)
    print(f"  grasp: re-observing {blocker_name} before physical push", flush=True)
    _refine_one_obstacle(blocker_name, data, step)              # targeted refresh before touching it
    _snapshot_obstacles(data)
    blockers = _colliding_obs(blocked_q[:5], STRADDLE, geoms=FINGER)  # use the refreshed OBBs
    if not blockers:
        return True
    blocker = blockers[0]
    blocker_name = next((n for n, g in COLOR_GEOMS.items() if g == blocker), M.geom(blocker).name)
    _snapshot_obstacles(data)
    jxy = jaw[:2]
    saved_obb = _PLAN_OBBS[blocker]
    bxy = saved_obb[0][:2].copy()
    engage_xy = oc[:2] - jxy * (half_t + GRASP_GAP)
    radial = oc[:2] / (np.linalg.norm(oc[:2]) + 1e-9)          # base -> target (toward the far edge)
    pz = PLAT_TOP + 0.012
    qd0 = blocked_q

    def _clears(dest):
        candidate = saved_obb[0].copy()
        candidate[:2] = dest
        _set_plan_obb(blocker, (candidate, saved_obb[1], saved_obb[2]))
        ok = not _arm_collides(qd0[:5], STRADDLE, ignore={TARGET_GID})
        _set_plan_obb(blocker, saved_obb)
        return ok

    def _on_plat(d):
        return PX0 - 0.01 < d[0] and PY0 - 0.01 < d[1] and d[1] < PY1 + 0.01 and d[0] < PX1 + 0.01

    # Candidate escape directions: away from the ENGAGE point, radially out toward the far edge, and
    # sideways toward each y edge. The blocker often sits between the base and the target (radially
    # inner), so a near-pure push toward the base (-x) would run off the NEAR edge and is dropped.
    # Shoves are tried SMALLEST-first across all directions, so the gentlest reliable clear wins
    # (a long shove to a far corner executes poorly -- the dynamic push overshoots/undershoots).
    dirs = []
    for cd in [bxy - engage_xy, radial, np.array([0.0, 1.0]), np.array([0.0, -1.0]),
               (bxy - engage_xy) + radial]:
        n = np.linalg.norm(cd)
        if n > 1e-6:
            dirs.append(cd / n)
    dirv = contact = end = None
    for shove in (0.035, 0.05, 0.07, 0.11, 0.16, 0.22):
        for cd in dirs:
            d = bxy + cd * shove
            if _on_plat(d) and _clears(d):
                dirv, contact, end = cd, bxy - cd * 0.03, d; break
        if dirv is not None:
            break
    if dirv is None:
        return False                                            # no destination clears the engage

    theta, _ = tilt_for(end, dirv, pz)
    offd = FINGER_OFFSET * np.sin(theta)

    def solve(pt, z, seed=HOME):
        goal = gf_for_fingertip(pt, z, dirv, theta)
        q = ik(goal, dirv, theta, seed=seed)
        return q, float(np.linalg.norm(goal - _d.site_xpos[SID]))

    approach = None
    for stand_off in (0.05, 0.07, 0.09, 0.12):
        back = contact - dirv * (offd + stand_off)
        q_desc, e_desc = solve(back, pz)
        if e_desc >= 6e-3 or _arm_collides(q_desc[:5], q_desc[5], ignore={TARGET_GID}):
            continue
        q_con, e_con = solve(contact, pz, seed=q_desc)
        q_end, e_end = solve(end, pz, seed=q_con)
        if max(e_con, e_end) >= 6e-3:
            continue
        if _arm_collides(q_con[:5], q_con[5], ignore={blocker, TARGET_GID}):
            continue
        if _arm_collides(q_end[:5], q_end[5], ignore={blocker, TARGET_GID}):
            continue
        for pre_h in (0.07, 0.10, 0.13):
            q_pre, e_pre = solve(back, pz + pre_h, seed=q_desc)
            if e_pre >= 6e-3 or _arm_collides(q_pre[:5], q_pre[5], ignore={TARGET_GID}):
                continue
            if not _edge_clear(q_pre[:5], q_desc[:5], q_desc[5], ignore={TARGET_GID}):
                continue
            approach = (q_pre, q_desc, q_con, q_end)
            break
        if approach is not None:
            break
    if approach is None:
        print("  grasp: no collision-free local push stand-off was found")
        return False
    q_pre, q_desc, q_con, q_end = approach

    _pin_pos[0] = data.qpos[TADR:TADR + 3].copy()              # hold the target still during this push
    pushed = False
    try:
        data.ctrl[:6] = data.qpos[:6]
        # Travel to the raised pre-push pose COLLISION-FREE around the blocker too; only the
        # final contact/sweep releases the blocker for deliberate pushing.
        if not _goto_clear(q_pre[:5], q_pre[5], data, step, ignore={TARGET_GID},
                           label=f"{M.geom(blocker).name} local-clear pre-push"):
            return False                                       # can't reach the push start safely
        if not _edge_clear(q_pre[:5], q_desc[:5], q_desc[5], ignore={TARGET_GID}):
            print("  grasp: pre-push descent would collide before contact -- aborting local clear")
            return False
        move([q_desc], 8, data, step, step_size=PUSH_STEP)
        _clear_skip[0] = blocker                                # release ONLY for the deliberate contact/push
        move([q_con], 12, data, step, step_size=PUSH_STEP)
        cur = data.ctrl[:6].copy(); tgt = np.asarray(q_end)
        n = max(int(np.abs(tgt - cur).max() / PUSH_STEP), 1)
        i = 0.0; adv = SWEEP_START_ADV
        while i < n:
            i = min(i + adv, n)
            data.ctrl[:6] = cur + (tgt - cur) * (i / n)
            f = step()
            adv = max(adv * SLOW_FACTOR, MIN_ADV) if f > PUSH_FORCE_THRESH else min(adv * RECOVER_FACTOR, 1.0)
        for _ in range(20):
            step()
        _clear_skip[0] = None
        move([q_con], 8, data, step, step_size=PUSH_STEP)
        _publish_predicted_obstacle_shift(blocker_name, end - bxy)
        _snapshot_obstacles(data)                              # keep the pushed obstacle at its NEW pose
        print("  grasp: local clear push complete; obstacle snapshot refreshed", flush=True)
        _refine_one_obstacle(blocker_name, data, step)          # update only the moved obstacle OBB
        pushed = True
    finally:
        _clear_skip[0] = None
        _pin_pos[0] = None                                     # release the target again for the grasp
    return pushed


def grasp_and_lift(data, step):
    """After the search SEES the target: perceive its OBB, plan a collision-free approach with the
    jaw straddling the engage face, force-close, and lift in stages. The target stays PINNED (from
    the search) through perception + approach so the light free box can't drift/tip and skew the
    perceived OBB; it is released only just before the force-close, where it must be liftable."""
    _snapshot_obstacles(data)                           # freeze the shoved-aside obstacles in place

    ob = _target_obb_now(data, step)
    if ob is None:
        print("  grasp: could not perceive the target OBB -- aborting")
        return False
    oc, oh, oR = ob
    _set_plan_target(ob)                                # target collision proxy is perception-derived
    th = np.abs(oR) @ oh                                # half-extents projected to WORLD axes
    print(f"  grasp: target OBB centre={np.round(oc, 3).tolist()} half={np.round(th, 3).tolist()}")

    def grasp_goal(target_ob, jaw_sign=1.0):
        # The fingers separate along the gripper's local x; constraining that to a horizontal `jaw`
        # direction makes a left-right pinch. The natural, reachable choice is the TANGENTIAL direction
        # at the target's azimuth (perpendicular to the base->target radial) -- for a target straight
        # ahead this is world +y, and for an off-centre target it rotates with it so the wrist roll the
        # 5-DOF arm must achieve stays small. The fixed finger sits on the -jaw side of the target and
        # the jaw closes across it; a pushed-aside occluder crowding that side gets shoved further -jaw.
        toc, toh, toR = target_ob
        az = np.arctan2(toc[1], toc[0])
        tjaw = float(jaw_sign) * np.array([-np.sin(az), np.cos(az), 0.0])
        thalf = float(np.sum(np.abs(toR.T @ tjaw) * toh))
        tengage = np.array([toc[0], toc[1], toc[2] - 0.015]) - tjaw * (thalf + GRASP_GAP)
        tengage_hi = tengage + np.array([0.0, 0.0, APPROACH_HEIGHT])
        tqd = grasp_ik(tengage, STRADDLE, jaw_axis=tjaw)
        return toc, toh, toR, az, tjaw, thalf, tengage, tengage_hi, tqd

    jaw_sign = 1.0
    tried_jaw_signs = {jaw_sign}
    oc, oh, oR, a, jaw, half_t, engage, engage_hi, qd = grasp_goal(ob, jaw_sign)
    margins = {**{g: APPROACH_MARGIN for g in OBST_GEOMS}, M.geom("floor").id: GRASP_FLOOR_MARGIN}
    grasp_push_counts = {}
    local_clear_failed = set()
    for attempt in range(3):                            # an occluder may still crowd the corridor
        qd_hi = grasp_ik(engage_hi, STRADDLE, jaw_axis=jaw, seed=qd)
        blocker = _obvious_grasp_blocker(data.qpos[:5], qd_hi, qd)
        if blocker is None:
            break

        alt_sign = -jaw_sign
        if alt_sign not in tried_jaw_signs:
            alt = grasp_goal(ob, alt_sign)
            alt_qd_hi = grasp_ik(alt[7], STRADDLE, jaw_axis=alt[4], seed=alt[8])
            alt_blocker = _obvious_grasp_blocker(data.qpos[:5], alt_qd_hi, alt[8])
            if alt_blocker is None:
                print("  grasp: current grasp side is blocked; switching to the opposite side")
                jaw_sign = alt_sign
                tried_jaw_signs.add(jaw_sign)
                oc, oh, oR, a, jaw, half_t, engage, engage_hi, qd = alt
                continue

        blocked_q = _first_blocked_grasp_q(data.qpos[:5], qd_hi, qd, blocker)
        if blocked_q is not None:
            print("  grasp: grasp path blocked by an obstacle -> pushing it clear")
            if blocker in local_clear_failed:
                print("  grasp: local clear already failed for this obstacle; using regular side push")
            elif not _clear_grasp_side(oc, half_t, jaw, blocked_q, data, step):
                local_clear_failed.add(blocker)
                print("  grasp: local clear failed; trying the regular side push")
            else:
                _snapshot_obstacles(data)
                ob = _target_obb_now(data, step)
                if ob is None:
                    print("  grasp: lost the target OBB after pushing the blocker -- aborting")
                    return False
                oc, oh, oR, a, jaw, half_t, engage, engage_hi, qd = grasp_goal(ob, jaw_sign)
                continue

        push_count = grasp_push_counts.get(blocker, 0)
        if push_count < GRASP_BLOCKER_PUSH_LIMIT:
            if push_count:
                name = next((n for n, g in COLOR_GEOMS.items() if g == blocker), M.geom(blocker).name)
                print(f"  grasp: {name} still blocks after {push_count} push; trying another side push")
            pushed = _push_grasp_blocker(blocker, data, step)
        else:
            pushed = False

        if pushed:
            grasp_push_counts[blocker] = push_count + 1
            blocker_name = next((n for n, g in COLOR_GEOMS.items() if g == blocker), None)
            if blocker_name is not None:
                _refine_one_obstacle(blocker_name, data, step)
            _snapshot_obstacles(data)
            ob = _target_obb_now(data, step)
            if ob is None:
                print("  grasp: lost the target OBB after pushing the blocker -- aborting")
                return False
            oc, oh, oR, a, jaw, half_t, engage, engage_hi, qd = grasp_goal(ob, jaw_sign)
            continue

        if blocked_q is None:
            print("  grasp: blocker still blocks only the approach; trying to route around it")
            break

        print("  grasp: could not clear the grasp side -- aborting")
        return False
    else:
        print("  grasp: engage still blocked after clearing -- aborting")
        return False
    print(f"  grasp: az={np.degrees(a):.1f} engage={np.round(engage, 3).tolist()}")

    # Plan the RRT to a pre-engage pose APPROACH_HEIGHT above the engage point (above the target,
    # so the lateral path can't jam the gripper against it), then descend STRAIGHT down to engage.
    # Both moves hold the target pinned: the descent would otherwise bulldoze the light free box,
    # and routing the RRT straight to the low engage (target ignored, so planned THROUGH it) jams
    # against the pinned box on the way in. A short, reachable pre-engage + vertical descent avoids
    # both. (A tall pre-engage leaves the workspace for edge targets, hence APPROACH_HEIGHT small.)
    try:
        approach5 = _plan_approach(data.qpos[:5], qd_hi[:5], STRADDLE, margins, ignore={TARGET_GID})
    except RuntimeError as e:
        print(f"  grasp: approach planning failed ({e}) -- aborting")
        return False

    _snapshot_obstacles(data)
    data.ctrl[:6] = data.qpos[:6]
    _pin_pos[0] = data.qpos[TADR:TADR + 3].copy()
    move([[*q, STRADDLE] for q in approach5], 10, data, step, step_size=GRASP_SPEED)
    data.ctrl[:6] = [*qd_hi[:5], STRADDLE]              # settle onto the pre-engage pose (servo lag)
    for _ in range(ENGAGE_SETTLE):
        step()
    data.ctrl[:6] = [*qd[:5], STRADDLE]                 # straight vertical descent to the engage face
    for _ in range(ENGAGE_SETTLE):
        step()
    _pin_pos[0] = None                                  # release -> the box is now free to be lifted

    # FORCE CONTROL: disable the gripper position servo, then have the step callback apply a
    # constant closing torque every substep (via _grasp_fc) until the box reaction balances.
    _gain0, _bias1 = M.actuator_gainprm[GACT][0], M.actuator_biasprm[GACT][1]
    M.actuator_gainprm[GACT][0] = 0.0
    M.actuator_biasprm[GACT][1] = 0.0
    _grasp_fc[0] = GFC
    try:
        for _ in range(600):                            # close (each step() = SCALE substeps of squeeze)
            step()
        seed = data.qpos[:6].copy()                     # lift straight up, jaw + force held
        for dz in (0.04, 0.10, 0.16, 0.22):
            seed = grasp_ik(engage + np.array([0.0, 0.0, dz]), data.qpos[5], jaw_axis=jaw, seed=seed)
            cur = data.ctrl[:5].copy(); tgt = seed[:5]
            n = max(int(np.abs(tgt - cur).max() / LIFT_SPEED), 1)
            for i in range(1, n + 1):
                data.ctrl[:5] = cur + (tgt - cur) * (i / n)
                step()
        lift_z = float(data.qpos[TADR + 2])
        min_z = lift_z
        hold_steps = max(int(POST_LIFT_HOLD_SEC / (M.opt.timestep * SCALE)), 1)
        for _ in range(hold_steps):
            step()
            min_z = min(min_z, float(data.qpos[TADR + 2]))
        final_z = float(data.qpos[TADR + 2])
        stable_z = max(POST_LIFT_MIN_Z, lift_z - POST_LIFT_DROP_TOL)
        stable = min_z >= stable_z
        print(f"  grasp: post-lift hold {POST_LIFT_HOLD_SEC:.1f}s "
              f"lift_z={lift_z:.3f} min_z={min_z:.3f} final_z={final_z:.3f} "
              f"-> {'stable' if stable else 'dropped'}")
        if not stable:
            return False
    finally:                                            # restore the servo so a re-run starts clean
        M.actuator_gainprm[GACT][0] = _gain0
        M.actuator_biasprm[GACT][1] = _bias1
        data.qfrc_applied[GDOF] = 0.0
    return True


def push_aside(occ, obstacles, data, step, ignore=frozenset(), push_side=None):
    """Nudge the occluder SIDEWAYS just enough to clear the blind region behind it -- it stays
    ON the platform (no need to shove it off). The travel from the live arm pose to the raised
    push start is planned by RRT against RGB-D OBB proxies; the descent to contact is also checked
    against those proxies. During the deliberate sweep only the chosen occluder is released, while
    all other physical obstacles stay pinned."""
    ignore = set(ignore)
    name, occ_xy = occ[0], occ[1]
    occ_gid = COLOR_GEOMS[name]
    t0 = time.monotonic()
    print(f"    planning push for {name}: centre={tuple(np.round(occ_xy, 3))}", flush=True)
    if push_side is None:
        if abs(occ_xy[1]) > 0.04:
            side = -1.0 if occ_xy[1] > 0 else 1.0            # side occluders move away from their hidden side
        else:
            side = 1.0 if occ_xy[1] >= 0 else -1.0           # middle occluder chooses a deterministic edge
    else:
        side = float(push_side)
    side = 1.0 if side >= 0 else -1.0                        # search pushes to edge; grasp may override away from target
    edge_y = PY1 if side > 0 else PY0
    dirv = np.array([0.0, side])
    ymin, ymax = occ[4][4], occ[4][5]                       # the obstacle's world-y extent (from the OBB)
    if push_side is None:
        pz = PLAT_TOP + 0.012
    else:
        pz = min(max(PLAT_TOP + 0.025, occ[3] - 0.025), PLAT_TOP + 0.045)
    near_y = ymin if side > 0 else ymax                    # near edge (push side)
    far_y = ymax if side > 0 else ymin                     # far edge
    desired_y = far_y + side * REVEAL_MARGIN
    desired_y = min(desired_y, edge_y - 0.03) if side > 0 else max(desired_y, edge_y + 0.03)
    print(f"    push direction: {'+y' if side > 0 else '-y'}, fingertip_z={pz:.3f}", flush=True)

    # The old code accepted tilt_for's least-bad result even when NO tilt was actually reachable;
    # a 2-3 cm IK residual then placed the fingers inside the obstacle. Search back from the ideal
    # endpoint toward the far face and commit only to a fully reachable sequence.
    _snapshot_obstacles(data)
    plan = None
    min_end_y = far_y + side * 0.002
    # A front-face-heavy cloud can bias the perceived x centre differently for each side.
    # Search several plausible centre corrections instead of assuming a fixed +22 mm offset.
    for cx_offset in (0.022, 0.015, 0.010, 0.005, 0.0, -0.005, -0.010):
        if time.monotonic() - t0 > PUSH_PLAN_TIMEOUT_SEC:
            _OBS_Q.clear()
            print(f"    (push trajectory search timed out after {PUSH_PLAN_TIMEOUT_SEC:.1f}s -- skipping)")
            return False
        cx = occ_xy[0] + cx_offset
        nominal_contact = np.array([cx, near_y - side * CONTACT_GAP])
        for end_y in np.linspace(desired_y, min_end_y, 14):
            if time.monotonic() - t0 > PUSH_PLAN_TIMEOUT_SEC:
                _OBS_Q.clear()
                print(f"    (push trajectory search timed out after {PUSH_PLAN_TIMEOUT_SEC:.1f}s -- skipping)")
                return False
            end = np.array([cx, end_y])
            theta, end_err = tilt_for(end, dirv, pz, iters=160)
            if end_err >= 6e-3:
                continue
            offd = FINGER_OFFSET * np.sin(theta)

            def solve(pt, z, seed=HOME):
                goal = gf_for_fingertip(pt, z, dirv, theta)
                q = ik(goal, dirv, theta, seed=seed, iters=160)
                return q, float(np.linalg.norm(goal - _d.site_xpos[SID]))

            q_end, e_end = solve(end, pz)
            if e_end >= 6e-3:
                continue

            # Back the nominal contact pose outward until the FULL gripper collision model
            # (including the new finger-root boxes) is clear. The sweep then closes this small
            # gap deliberately, instead of starting with an already-interpenetrating finger.
            for extra_gap in np.linspace(0.0, 0.045, 10):
                contact = nominal_contact - dirv * extra_gap
                q_con, e_con = solve(contact, pz, seed=q_end)
                if e_con >= 6e-3:
                    continue
                if _arm_collides(q_con[:5], q_con[5], ignore=ignore):
                    continue
                for stand_off in (0.015, 0.025, 0.04, 0.06):
                    back = contact - dirv * (offd + stand_off)
                    q_desc, e_desc = solve(back, pz, seed=q_con)
                    if e_desc >= 6e-3:
                        continue
                    if _arm_collides(q_desc[:5], q_desc[5], ignore=ignore):
                        continue
                    plan = (contact, end, q_desc, q_con, q_end)
                    break
                if plan is not None:
                    break
            if plan is not None:
                break
        if plan is not None:
            break
    if plan is None:
        _OBS_Q.clear()
        print("    (no reachable push trajectory clears the obstacle's far edge -- skipping)")
        return False
    contact, end, q_desc, q_con, q_end = plan
    print(f"    push plan found in {time.monotonic() - t0:.1f}s; routing to push start", flush=True)

    try:
        # Route the whole arm directly to the low stand-off behind the obstacle. A hand-coded
        # raised pose is not always reachable on this 5-DOF arm; RRT supplies whatever safe
        # over/around route the current scene permits.
        if not _goto_clear(q_desc[:5], q_desc[5], data, step, ignore=ignore, label=f"{name} push start"):
            print("    (no collision-free route to the push start -- skipping)")
            return False
        if not _edge_clear(q_desc[:5], q_con[:5], q_con[5], ignore=ignore):
            print("    (stand-off to contact path is not collision-free -- skipping)")
            return False
        if not _edge_clear(q_con[:5], q_end[:5], q_end[5], ignore={occ_gid, *ignore}):
            print("    (push sweep would collide with a different obstacle -- skipping)")
            return False

        print("    executing push sweep", flush=True)
        _clear_skip[0] = occ_gid                           # deliberate contact: release this obstacle only
        move([q_con], 8, data, step, step_size=PUSH_STEP)

        # Shove, but STOP the moment the gripper crosses the obstacle's far footprint edge.
        cur = data.ctrl[:6].copy(); tgt = np.asarray(q_end)
        n = max(int(np.abs(tgt - cur).max() / PUSH_STEP), 1)
        i = 0.0; adv = SWEEP_START_ADV
        while i < n:
            i = min(i + adv, n)
            data.ctrl[:6] = cur + (tgt - cur) * (i / n)
            f = step()
            adv = (max(adv * SLOW_FACTOR, MIN_ADV) if f > PUSH_FORCE_THRESH
                   else min(adv * RECOVER_FACTOR, 1.0))
            gy = float(data.site_xpos[SID][1])
            if (side > 0 and gy >= far_y) or (side < 0 and gy <= far_y):
                break
        for _ in range(20):
            step()

        # Separate from the moved obstacle along the known sweep corridor, then freeze the
        # new scene and plan the rest of the retreat collision-free.
        move([q_con], 8, data, step, step_size=PUSH_STEP)
        _clear_skip[0] = None
        old_obb = _PLAN_OBBS[occ_gid]
        predicted = old_obb[0].copy()
        predicted[:2] += end - contact
        _set_plan_obb(occ_gid, (predicted, old_obb[1], old_obb[2]))
        _publish_predicted_obstacle_shift(name, end - contact)
        _snapshot_obstacles(data)
        if not _goto_clear(HOME[:5], HOME[5], data, step, label="retreat HOME"):
            print("    (push succeeded, but no collision-free retreat to HOME was found)")
        print("    push complete", flush=True)
        return True
    finally:
        _clear_skip[0] = None
        _OBS_Q.clear()


# ---------------------------------------------------------------- viewer overlay
def draw_overlays(scn, data):
    """Per-frame perception overlay: a GREEN oriented box (OBB) per perceived obstacle, a coloured
    box for each blind region along the line of sight behind it (orange = currently probing,
    grey-violet = explored, blue = not yet), and a YELLOW wrist-cam frustum. Pass viewer.user_scn
    (live viewer) or a Renderer's scene (recording); the CALLER sets ngeom first -- 0 for the
    viewer's own overlay scene, or leave it post-update_scene to append onto a rendered frame."""
    if scn.maxgeom == 0:
        return
    if SHOW_PERCEIVED:
        for o in _perceived["obstacles"]:
            if scn.ngeom >= scn.maxgeom:
                break
            name = o[0]; centre_xy, half_xy, R2, top, _, _ = o[4]
            # GREEN: the obstacle's ORIENTED box (rotated to its PCA yaw)
            R3 = np.eye(3); R3[:2, :2] = R2
            c3 = np.array([centre_xy[0], centre_xy[1], (PLAT_TOP + top) / 2])
            h3 = np.array([half_xy[0], half_xy[1], max((top - PLAT_TOP) / 2, 0.005)])
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], type=int(mujoco.mjtGeom.mjGEOM_LINEBOX),
                                size=h3, pos=c3, mat=R3.flatten(),
                                rgba=np.asarray(OBST_SEEN_RGBA, np.float32))
            scn.ngeom += 1
            # blind region behind EVERY obstacle, as a box ALONG THE LINE OF SIGHT (base@origin ->
            # obstacle): from the obstacle's far face out to the platform +x edge. Coloured by
            # exploration state: orange = currently probing, grey-violet = explored, blue = not yet.
            if scn.ngeom < scn.maxgeom:
                los = centre_xy / max(np.linalg.norm(centre_xy), 1e-6)   # sightline direction (xy)
                perp = np.array([-los[1], los[0]])
                corners = np.array([centre_xy + R2 @ (np.array([sx, sy]) * half_xy)
                                    for sx in (-1, 1) for sy in (-1, 1)])
                s_los = (corners - centre_xy) @ los
                s_perp = (corners - centre_xy) @ perp
                back = float(s_los.max())                                # far edge along the sightline
                w = float((s_perp.max() - s_perp.min()) / 2)             # half-width across it
                t_far = (PX1 - centre_xy[0]) / los[0] if abs(los[0]) > 1e-6 else back
                depth = max(t_far - back, 0.0)
                if depth > 0.006:
                    bcen = centre_xy + los * (back + depth / 2)
                    Rb = np.eye(3); Rb[:2, 0] = los; Rb[:2, 1] = perp
                    bc3 = np.array([bcen[0], bcen[1], (PLAT_TOP + top) / 2])
                    bh3 = np.array([depth / 2, max(w, 0.005), max((top - PLAT_TOP) / 2, 0.005)])
                    brgba = (HIDDEN_ACTIVE_RGBA if name == _perceived["occluder"]
                             else HIDDEN_MEMORY_RGBA if name in _perceived["explored"]
                             else HIDDEN_NEW_RGBA)
                    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], type=int(mujoco.mjtGeom.mjGEOM_LINEBOX),
                                        size=bh3, pos=bc3, mat=Rb.flatten(), rgba=np.asarray(brgba, np.float32))
                    scn.ngeom += 1
        target_ob = _perceived.get("target")
        if target_ob is not None and scn.ngeom < scn.maxgeom:
            centre, half, R = target_ob
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], type=int(mujoco.mjtGeom.mjGEOM_LINEBOX),
                                size=half, pos=centre, mat=R.flatten(),
                                rgba=np.asarray(TARGET_OBB_RGBA, np.float32))
            scn.ngeom += 1
    if SHOW_CAM_FRUSTUM and scn.ngeom < scn.maxgeom:
        cam_id = M.camera("wrist_cam").id
        cam_pos = data.cam_xpos[cam_id].copy()
        cam_mat = data.cam_xmat[cam_id].reshape(3, 3).copy()
        fovy = float(M.cam_fovy[cam_id])
        ty = FRUSTUM_FAR * np.tan(np.deg2rad(fovy) / 2.0)
        tx = ty * (240 / 180)                                # render aspect W/H
        corners = np.array([[+tx, +ty, -FRUSTUM_FAR], [-tx, +ty, -FRUSTUM_FAR],
                            [-tx, -ty, -FRUSTUM_FAR], [+tx, -ty, -FRUSTUM_FAR]])
        cw = cam_pos + corners @ cam_mat.T
        edge = np.asarray(FRUSTUM_EDGE_RGBA, np.float32)
        for c in cw:
            if scn.ngeom >= scn.maxgeom:
                break
            mujoco.mjv_connector(scn.geoms[scn.ngeom], int(mujoco.mjtGeom.mjGEOM_LINE), 2.0, cam_pos, c)
            scn.geoms[scn.ngeom].rgba = edge
            scn.ngeom += 1
        if scn.ngeom < scn.maxgeom:
            far_c = cam_pos + cam_mat @ np.array([0.0, 0.0, -FRUSTUM_FAR])
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], type=int(mujoco.mjtGeom.mjGEOM_PLANE),
                                size=np.array([tx, ty, 0.005]), pos=far_c, mat=cam_mat.flatten(),
                                rgba=np.asarray(FRUSTUM_FACE_RGBA, np.float32))
            scn.ngeom += 1


# ---------------------------------------------------------------- main loop
def _target_xy_behind(ob_xy):
    """Target xy hidden behind an obstacle along the base->obstacle line of sight."""
    ob_xy = np.asarray(ob_xy, float)
    if abs(ob_xy[1]) < 0.06:
        return np.array([ob_xy[0] + TARGET_HIDE_DIST, ob_xy[1]])
    return np.array([max(ob_xy[0] + TARGET_HIDE_DIST, 0.25), np.sign(ob_xy[1]) * TARGET_SIDE_Y])


def _inside_target_bounds(xy):
    return (PX0 + TARGET_EDGE_MARGIN <= xy[0] <= PX1 - TARGET_EDGE_MARGIN
            and PY0 + TARGET_EDGE_MARGIN <= xy[1] <= PY1 - TARGET_EDGE_MARGIN)


def _sample_obstacle_layout(rng):
    """Random obstacle xy layout plus a target xy behind one of them."""
    names = list(COLOR_GEOMS)
    x_by_name = {"red": 0.19, "green": 0.24, "cyan": 0.19}
    slot_by_name = {"red": OBSTACLE_Y_SLOTS[2], "green": OBSTACLE_Y_SLOTS[1], "cyan": OBSTACLE_Y_SLOTS[0]}
    for _ in range(500):
        layout = {}
        for name in names:
            slot_y = slot_by_name[name]
            for _ in range(80):
                xy = np.array([np.clip(x_by_name[name] + rng.uniform(-OBSTACLE_X_JITTER, OBSTACLE_X_JITTER),
                                       OBSTACLE_X_RANGE[0], OBSTACLE_X_RANGE[1]),
                               np.clip(slot_y + rng.uniform(-OBSTACLE_Y_JITTER, OBSTACLE_Y_JITTER),
                                       OBSTACLE_Y_RANGE[0], OBSTACLE_Y_RANGE[1])])
                if all(np.linalg.norm(xy - other) >= OBSTACLE_MIN_SEP for other in layout.values()):
                    layout[name] = xy
                    break
            else:
                break
        if len(layout) != len(names):
            continue
        hidden_candidates = []
        for name, xy in layout.items():
            txy = _target_xy_behind(xy)
            if not _inside_target_bounds(txy):
                continue
            if any(other != name and np.linalg.norm(txy - oxy) < 0.065 for other, oxy in layout.items()):
                continue
            hidden_candidates.append((name, txy))
        if hidden_candidates:
            hidden, target_xy = rng.choice(hidden_candidates)
            return layout, hidden, target_xy

    layout = {"red": np.array([0.19, 0.16]), "green": np.array([0.24, 0.0]), "cyan": np.array([0.19, -0.16])}
    hidden = rng.choice(list(TARGET_HIDE_SPOTS))
    return layout, hidden, np.array(TARGET_HIDE_SPOTS[hidden], float)


def _place_obstacle(data, name, xy):
    gid = COLOR_GEOMS[name]
    adr = _OBADR[gid]
    z = PLAT_TOP + float(M.geom_size[gid][2])
    data.qpos[adr:adr + 3] = [xy[0], xy[1], z]
    data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    dof = int(M.jnt_dofadr[M.joint(OBST_JOINTS[M.geom(gid).name]).id])
    data.qvel[dof:dof + 6] = 0


def place_target(rng, data):
    """Randomise obstacle positions, then hide the target behind one of them.

    The robot is NOT told which obstacle hides it; it only sees the resulting scene through RGB-D.
    """
    _grasp_fc[0] = None                                  # fresh run: back to search-mode pinning
    _OBS_Q.clear()                                       # drop any obstacle snapshot from a prior grasp
    _set_plan_target(None)                               # unknown until magenta RGB-D confirms it
    _set_plan_obstacles([])
    _perceived["obstacles"] = []
    _perceived["target"] = None
    if RANDOMIZE_OBSTACLES:
        layout, name, target_xy = _sample_obstacle_layout(rng)
    else:
        layout = {"red": np.array([0.19, 0.16]), "green": np.array([0.24, 0.0]), "cyan": np.array([0.19, -0.16])}
        name = rng.choice(list(TARGET_HIDE_SPOTS))
        target_xy = np.array(TARGET_HIDE_SPOTS[name], float)
    for ob_name, xy in layout.items():
        _place_obstacle(data, ob_name, xy)
    x, y = target_xy
    _pin_pos[0] = [x, y, 0.0625]                          # pin it here during the search
    data.qpos[TADR:TADR + 3] = _pin_pos[0]
    data.qpos[TADR + 3:TADR + 7] = [1, 0, 0, 0]
    data.qvel[TADR_V:TADR_V + 6] = 0
    return name


def pin_target(data):
    """During the SEARCH the target is held kinematically in place (like 04 pins its wall except
    during a deliberate push), so a stray push contact can't fling the light freejoint box off the
    platform. Set _pin_pos[0] = None to release it for the grasp phase, where it must be liftable."""
    if _pin_pos[0] is not None:
        data.qpos[TADR:TADR + 3] = _pin_pos[0]
        data.qpos[TADR + 3:TADR + 7] = [1, 0, 0, 0]
        data.qvel[TADR_V:TADR_V + 6] = 0


def _substep(data):
    """One physics substep with the right kinematic constraints for the current phase. SEARCH:
    pin the target. CLEAR (_clear_skip set): pin the target + all obstacles EXCEPT the one being
    shoved clear of the grasp side. GRASP (_grasp_fc set): apply the constant closing torque +
    re-pin the shoved-aside obstacles, leaving the target free to be lifted."""
    if _grasp_fc[0] is not None:
        data.qfrc_applied[GDOF] = _grasp_fc[0]
        mujoco.mj_step(M, data)
        _repin_obstacles(data)
    elif _clear_skip[0] is not None:
        mujoco.mj_step(M, data)
        pin_target(data)
        _repin_obstacles(data, skip=_clear_skip[0])
    else:
        mujoco.mj_step(M, data)
        pin_target(data)
        if _OBS_Q:                                      # grasp approach: hold the shoved obstacles too
            _repin_obstacles(data)


def run(data, step, max_pushes=4):
    """Active-vision search. Each round: a wide scan, then -- CAMERA FIRST -- actively aim the wrist
    cam INTO each remaining blind region (over the short occluders) to look directly inside. Only a
    region the camera physically cannot see into (target wedged where no reachable viewpoint reaches)
    triggers a push; the push is targeted at the occluder fronting THAT region."""
    move([HOME], 30, data, step)
    pushed = []
    failed_pushes = set()
    _perceived["explored"] = set(); _perceived["occluder"] = None; _perceived["look_B"] = None
    for attempt in range(max_pushes + 1):
        seen = set()
        mag, obstacles = scan(data, step, seen)
        print(f"scan {attempt}: target magenta px={mag}, obstacles="
              f"{[(o[0], tuple(np.round(o[1], 2))) for o in obstacles]}")
        if mag >= TARGET_SEEN_PX:                            # already in the open (e.g. after a push)
            print(f"  >>> TARGET CAPTURED (magenta px={mag}) after {attempt} push(es)")
            return True
        # CAMERA FIRST: aim into each blind region, largest first, until the target is seen or every
        # region is either covered (no target there) or blocked (no viewpoint can see in -> push it).
        # Freeze the obstacles first so the look-in moves can be planned collision-free AND so a stray
        # arc can't knock one (they're pinned by _substep while _OBS_Q is populated).
        _snapshot_obstacles(data)
        blocked = None
        try:
            for B, n in _blind_regions(seen, obstacles):
                if n < BLIND_MIN_CELLS:
                    continue
                m, outcome = _look_into(B, seen, data, step)
                print(f"  look into blind region @ {tuple(np.round(B, 2))} ({n} cells): "
                      f"magenta={m} -> {outcome}")
                if outcome == "captured":
                    _perceived["look_B"] = B                 # remember where to re-aim for the grasp OBB
                    print(f"  >>> TARGET CAPTURED (magenta px={m}) by aiming the camera in, no push")
                    return True
                if outcome == "blocked":
                    blocked = B; break                       # camera can't see in -> must push here
        finally:
            _OBS_Q.clear()                                   # release the obstacles for the push / next scan
        if attempt == max_pushes:
            break
        excluded = set(pushed) | failed_pushes
        if blocked is not None:                              # push the occluder fronting that region
            occ = _occluder_for(blocked, obstacles, excluded)
        else:                                                # all regions covered, target unseen ->
            occ = pick_occluder(obstacles, excluded)         # fall back to the outer-first heuristic
        if occ is None:
            print("  no occluder left to clear -- giving up"); break
        name, c = occ[0], occ[1]
        _perceived["occluder"] = name                        # mark for the blue blind-volume overlay
        print(f"  camera could not see in; pushing the {name} occluder at {tuple(np.round(c, 2))} aside")
        if push_aside(occ, obstacles, data, step):
            pushed.append(name); _perceived["explored"].add(name)
        else:
            failed_pushes.add(name)
    print("  >>> FAILED to reveal the target")
    return False


def main(viewer_on=True, seed=None):
    rng = random.Random(seed)
    data = mujoco.MjData(M)
    data.qpos[:6] = HOME; data.ctrl[:6] = HOME
    hidden = place_target(rng, data)
    print(f"[setup] target hidden behind the {hidden} obstacle (the robot doesn't know)")
    mujoco.mj_forward(M, data)

    if not viewer_on:                                    # headless: just run + print
        for _ in range(400):
            mujoco.mj_step(M, data)

        def step():
            for _ in range(SCALE):
                _substep(data)
            return felt_force(data)
        if run(data, step):
            grasp_and_lift(data, step)
        return

    with mujoco.viewer.launch_passive(M, data) as viewer:
        def step():
            for _ in range(SCALE):
                _substep(data)
            if not viewer.is_running():
                raise SystemExit
            viewer.user_scn.ngeom = 0
            draw_overlays(viewer.user_scn, data)
            viewer.sync()
            time.sleep(0.001 * SCALE)                     # ~real time
            return felt_force(data)
        try:
            for _ in range(200):                          # settle the obstacles (visible)
                step()
            if run(data, step):                           # search saw the target -> pick it up
                grasp_and_lift(data, step)
            while viewer.is_running():                    # keep the window open after the lift
                step()
        except SystemExit:
            pass


if __name__ == "__main__":
    main(viewer_on=("headless" not in sys.argv))
