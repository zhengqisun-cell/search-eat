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

# All tunable knobs live in config.py -- edit there to adjust behaviour.
# 所有可调参数都集中在 config.py 里，调参直接改那里就好。
from config import *  # noqa: F401, F403

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
M = mujoco.MjModel.from_xml_path("cat_loop_scene.xml")

SID = M.site("gripperframe").id
JLO, JHI = M.jnt_range[:6, 0], M.jnt_range[:6, 1]
SCALE = max(1, round(0.002 / M.opt.timestep))
_d = mujoco.MjData(M)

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


def ik(pos, push_dir=None, theta=0.0, seed=HOME, iters=500, lam=0.1, w_rot=0.6):
    """Position IK with a continuous gripper-TILT constraint (only if push_dir given).

    theta = forward tilt of the finger long axis: 0 = VERTICAL (fingers point down),
    pi/2 = HORIZONTAL (fingers point forward along the push direction). At EVERY tilt
    the jaw open/close axis is held HORIZONTAL and perpendicular to the push direction,
    so the two fingers stay side-by-side (left-right) for good directional control.
    Larger tilt unfolds the wrist and extends reach (~0.30 vertical -> ~0.42 flat);
    run_cycle picks the SMALLEST tilt that reaches the target. The gripperframe sits
    ~FINGER_OFFSET*sin(theta) ahead of the fingertips along the push direction."""
    if push_dir is not None:
        pd = np.array([push_dir[0], push_dir[1], 0.0])
        perp = np.array([push_dir[1], -push_dir[0], 0.0])    # jaw axis is a LINE: +-perp both valid
        tx = np.sin(theta) * pd + np.cos(theta) * np.array([0.0, 0.0, -1.0])  # finger long axis
    _d.qpos[:6] = seed
    for _ in range(iters):
        mujoco.mj_forward(M, _d)
        ep = pos - _d.site_xpos[SID]
        if push_dir is not None:
            R = _d.site_xmat[SID].reshape(3, 3)
            # The two fingers are symmetric, so align the jaw axis to whichever of +-perp
            # is NEARER -- never flip 180 deg (which would spin the wrist roll a half turn,
            # e.g. +y vs -y differing by pi and the wrist whipping around between cycles).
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
    """Gripperframe target so the fingertip lands at (ft_xy, z). At tilt theta the
    gripperframe sits FINGER_OFFSET*sin(theta) ahead of the fingertip along the push
    direction (0 when vertical, full when horizontal); height is unchanged."""
    s = FINGER_OFFSET * np.sin(theta)
    return np.array([ft[0] + push_dir[0] * s, ft[1] + push_dir[1] * s, z])


def tilt_for(ft, push_dir, pz):
    """Smallest forward tilt (rad) whose IK reaches fingertip target `ft` (xy) at
    height `pz`, together with the residual position error. Tries vertical first; if
    NO tilt reaches it (target out of the workspace) returns the LEAST-error tilt and
    its (large) error, so the caller can tell this edge is unreachable instead of
    blindly committing to a 90 deg push it can't complete."""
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


def obj_info(gid):
    t, s = M.geom_type[gid], M.geom_size[gid]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return float(s[2]), float(s[0]), float(s[1])
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return float(s[1]), float(s[0]), float(s[0])
    return float(s[0]), float(s[0]), float(s[0])


# ---- Wrist-cam perception / 腕部相机感知 ------------------------------------
# All shape/pose info the agent uses comes through here -- no more reading
# M.geom_size or data.qpos[SQ]. The wrist cam renders TWO images at the scan
# pose: a segmentation (which geom owns each pixel?) and a depth (how far is
# that pixel?). The agent keeps only depth pixels whose geom is the spawn body,
# back-projects them to world space, returns the visible AABB.
# 物体形状/位置全部经此函数取得，不再读 M.geom_size 或 data.qpos[SQ]。
# 在扫描姿态下渲染两张图：分割图（每像素属哪个 geom）和深度图（距离）。
# 只保留分割值 == spawn 的像素，反投影到世界系，取 AABB。

_dep_renderer = None
_seg_renderer = None
_perceive_opt = None

# Latest perception (mutated by run_cycle after each scan, read by the viewer
# overlay):
#   _last_perceived  : the agent's interpretation (px, py, hh, rx, ry) -- what it
#                      believes the WHOLE object is, including the part below the
#                      visible top that it extrapolates down to PLAT_TOP.
#   _last_seen_bbox  : (mins, maxs) of the raw spawn-pixel point cloud -- ONLY
#                      the surfaces actually visible in the depth render. The gap
#                      between this and _last_perceived is the agent's guess.
# 最近一次感知，给 viewer 叠加用：
#   _last_perceived  = agent 推断的整个物体（含假设的下半截）
#   _last_seen_bbox  = 真正看到的点云原始 bbox（薄薄一层顶面）
#   二者之差就是 agent "猜" 出来的部分。
_last_perceived = [None]
_last_seen_bbox = [None]


def _ensure_perceive():
    global _dep_renderer, _seg_renderer, _perceive_opt
    if _dep_renderer is None:
        _dep_renderer = mujoco.Renderer(M, *PERCEIVE_HW)
        _dep_renderer.enable_depth_rendering()
        _seg_renderer = mujoco.Renderer(M, *PERCEIVE_HW)
        _seg_renderer.enable_segmentation_rendering()
        _perceive_opt = mujoco.MjvOption()                # hide arm (group 2/3) etc.
        for g in (1, 2, 3, 4, 5):                          # keep only group 0
            _perceive_opt.geomgroup[g] = 0


def _scan_points(data):
    """Render wrist_cam at the CURRENT arm pose, return Nx3 world points of pixels
    where seg == SGID AND depth is past the near-plane sentinel. Empty array
    if nothing is visible (returns shape (0, 3))."""
    _ensure_perceive()
    cam_name = "wrist_cam"
    _seg_renderer.update_scene(data, camera=cam_name, scene_option=_perceive_opt)
    seg = _seg_renderer.render()                            # (H, W, 2) int32 -- [...,0] = geom id
    _dep_renderer.update_scene(data, camera=cam_name, scene_option=_perceive_opt)
    depth = _dep_renderer.render()                          # (H, W) float32, metres

    # MuJoCo clamps surfaces nearer than the near plane (~9.4 cm) to that
    # distance, leaking arm-shaped phantom pixels. Skip them.
    near = float(depth.min()) + 0.003
    mask = (seg[..., 0] == SGID) & (depth > near) & (depth < 2.0)
    if not mask.any():
        return np.empty((0, 3))

    H, W = depth.shape
    cam_id = M.camera(cam_name).id
    fovy = float(M.cam_fovy[cam_id])
    fy = H / (2.0 * np.tan(np.deg2rad(fovy) / 2.0))
    fx = fy                                                  # square pixels
    cx, cy = W / 2.0, H / 2.0
    cam_pos = data.cam_xpos[cam_id].copy()
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3).copy()
    vs, us = np.where(mask)
    ds = depth[vs, us]
    xc = (us - cx) * ds / fx
    yc = -(vs - cy) * ds / fy
    zc = -ds
    return cam_pos + np.column_stack([xc, yc, zc]) @ cam_mat.T


def _aabb(pts):
    """Decision AABB + visualisation OBB of an Nx3 world point cloud.
    Returns (px, py, hh, rx, ry, mins, maxs, obb_centre, obb_half, obb_R) or None.

    Decision side  : the world-aligned AABB (rx, ry, hh, mins, maxs). All push
                     targeting still uses these.
    Visualisation  : an oriented box via 2-D PCA in xy. When the cloud is clearly
                     non-isotropic (eigenvalue ratio > 1.5) the OBB rotates with
                     the object's actual orientation; for near-isotropic clouds
                     (spheres, squares) we fall back to identity so the overlay
                     doesn't spin around randomly.
    """
    if len(pts) < 10:
        return None
    mins = pts.min(axis=0); maxs = pts.max(axis=0)
    px = float((mins[0] + maxs[0]) / 2)
    py = float((mins[1] + maxs[1]) / 2)
    hh = float(max((maxs[2] - PLAT_TOP) / 2.0, 0.003))
    rx = float(max((maxs[0] - mins[0]) / 2.0, 0.005))
    ry = float(max((maxs[1] - mins[1]) / 2.0, 0.005))

    # 2-D PCA on the xy projection for the orientation of the visualisation OBB.
    centroid = pts.mean(axis=0)
    rel_xy = pts[:, :2] - centroid[:2]
    cov = (rel_xy.T @ rel_xy) / max(len(rel_xy) - 1, 1)
    eig_w, eig_v = np.linalg.eigh(cov)                  # ascending eigenvalues
    eig_v = eig_v[:, ::-1]                              # column 0 = major axis
    if eig_w[1] > 1e-12 and (eig_w[1] / max(eig_w[0], 1e-12)) < 2.25:
        eig_v = np.eye(2)                               # near-isotropic -> no preferred axis
    if np.linalg.det(eig_v) < 0:
        eig_v[:, 1] = -eig_v[:, 1]                       # keep right-handed

    # Project onto the principal axes for the OBB extents
    proj = rel_xy @ eig_v
    p_mins, p_maxs = proj.min(axis=0), proj.max(axis=0)
    obb_centre_xy = centroid[:2] + eig_v @ ((p_mins + p_maxs) / 2)
    obb_half_xy = (p_maxs - p_mins) / 2
    obb_centre = np.array([obb_centre_xy[0], obb_centre_xy[1],
                           (mins[2] + maxs[2]) / 2])
    obb_half = np.array([obb_half_xy[0], obb_half_xy[1],
                         (maxs[2] - mins[2]) / 2])
    obb_R = np.eye(3)
    obb_R[:2, :2] = eig_v
    return (px, py, hh, rx, ry, mins, maxs, obb_centre, obb_half, obb_R)


def perceive_obj(data):
    """Single-pose perception at the CURRENT arm pose. Returns (px,py,hh,rx,ry) or None."""
    return _aabb(_scan_points(data))


def perceive_sweep(data, poses, visit,
                   min_confirmations=MIN_CONFIRMATIONS,
                   min_per_pose=MIN_PIXELS_PER_POSE):
    """Visit `poses` one by one (move via `visit(pose)`, render, accumulate spawn
    pixels). A pose "confirms" the object when it contributes >= `min_per_pose`
    pixels (filters out FOV-edge slivers / noise). Stop early once
    `min_confirmations` poses have confirmed.

    Returns (obs, n_conf) where obs is the merged-cloud 7-tuple AABB, or
    (None, n_conf) when fewer than min_confirmations poses agreed -- preventing
    the agent from committing to a partial sighting from a single angle.
    多角度确认：必须有 >=min_confirmations 个 SCAN 位姿各自看到物体；少于则
    返回 (None, n_conf) 让上层把该次 attempt 视为失败。"""
    clouds = []; n_conf = 0
    for pose in poses:
        visit(pose)
        pts = _scan_points(data)
        if len(pts):
            clouds.append(pts)
        if len(pts) >= min_per_pose:
            n_conf += 1
        if n_conf >= min_confirmations:
            break
    if n_conf < min_confirmations:
        return None, n_conf
    return _aabb(np.concatenate(clouds, axis=0)), n_conf


def draw_overlays(viewer, data):
    """Per-frame overlays on the 3rd-person viewer:
      * green LINEBOX = the AABB the agent currently believes is the object
        (the last perceived (px, py, hh, rx, ry));
      * translucent yellow pyramid = the wrist cam's FOV cone -- four lines from
        camera apex to the four image-plane corners, plus a translucent rectangle
        at the far end as the "screen".
    每帧叠加：绿色线框 = agent 当前对物体位置的理解（最近一次感知出的 AABB）；
    半透明黄色锥体 = 腕部相机视锥（4 条边 + 远端一块半透明矩形当画面）。
    Call once per frame before viewer.sync()."""
    scn = viewer.user_scn
    scn.ngeom = 0                                          # clear last frame's overlays
    if scn.maxgeom == 0:
        return

    # 1) perception overlay -- ORIENTED green/blue line boxes that follow the
    # object's actual yaw. The rotation comes from a 2-D PCA on the visible
    # point cloud; for near-isotropic clouds (spheres, square tops) PCA falls
    # back to identity inside _aabb so the overlay doesn't spin randomly.
    seen = _last_seen_bbox[0]
    if SHOW_PERCEIVED_OBB and seen is not None:
        centre, half, R = seen
        half_seen = half.copy().astype(np.float64)
        half_seen[2] = max(float(half_seen[2]), 0.001)
        mat_flat = R.astype(np.float64).flatten()
        # GREEN: the actually-seen slab (rotated to the object's yaw)
        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            type=int(mujoco.mjtGeom.mjGEOM_LINEBOX),
            size=half_seen,
            pos=centre.astype(np.float64),
            mat=mat_flat,
            rgba=np.asarray(OBB_SEEN_RGBA, dtype=np.float32),
        )
        scn.ngeom += 1
        # LIGHT BLUE: from PLAT_TOP up to the bottom of the seen slab, with the
        # SAME orientation -- agent assumes the hidden lower volume follows the
        # visible top's yaw.
        z_bot_seen = float(centre[2] - half[2])
        if z_bot_seen - PLAT_TOP > 0.001 and scn.ngeom < scn.maxgeom:
            guess_half = np.array([half[0], half[1], (z_bot_seen - PLAT_TOP) / 2.0],
                                  dtype=np.float64)
            guess_centre = np.array([centre[0], centre[1], (PLAT_TOP + z_bot_seen) / 2.0],
                                    dtype=np.float64)
            mujoco.mjv_initGeom(
                scn.geoms[scn.ngeom],
                type=int(mujoco.mjtGeom.mjGEOM_LINEBOX),
                size=guess_half,
                pos=guess_centre,
                mat=mat_flat,
                rgba=np.asarray(OBB_GUESS_RGBA, dtype=np.float32),
            )
            scn.ngeom += 1

    # 2) wrist-cam view frustum -- 4 apex->corner lines + a translucent far plane
    if SHOW_CAM_FRUSTUM:
        cam_id = M.camera("wrist_cam").id
        cam_pos = data.cam_xpos[cam_id].copy()
        cam_mat = data.cam_xmat[cam_id].reshape(3, 3).copy()
        fovy = float(M.cam_fovy[cam_id])
        aspect = PERCEIVE_HW[1] / PERCEIVE_HW[0]                # render aspect = W/H
        ty = FRUSTUM_FAR * np.tan(np.deg2rad(fovy) / 2.0)
        tx = ty * aspect
        corners_cam = np.array([                                # image-plane corners in cam frame
            [+tx, +ty, -FRUSTUM_FAR],
            [-tx, +ty, -FRUSTUM_FAR],
            [-tx, -ty, -FRUSTUM_FAR],
            [+tx, -ty, -FRUSTUM_FAR],
        ])
        corners_world = cam_pos + corners_cam @ cam_mat.T
        edge_rgba = np.asarray(FRUSTUM_EDGE_RGBA, dtype=np.float32)
        # four apex-to-corner edges
        for c in corners_world:
            if scn.ngeom >= scn.maxgeom: break
            mujoco.mjv_connector(scn.geoms[scn.ngeom],
                                 int(mujoco.mjtGeom.mjGEOM_LINE), 2.0, cam_pos, c)
            scn.geoms[scn.ngeom].rgba = edge_rgba
            scn.ngeom += 1
        # translucent far-plane rectangle (the "screen") -- aligned with camera xy
        if scn.ngeom < scn.maxgeom:
            far_centre = cam_pos + cam_mat @ np.array([0, 0, -FRUSTUM_FAR])
            mujoco.mjv_initGeom(
                scn.geoms[scn.ngeom],
                type=int(mujoco.mjtGeom.mjGEOM_PLANE),
                size=np.array([tx, ty, 0.005], dtype=np.float64),  # half-extents + grid spacing
                pos=far_centre,
                mat=cam_mat.flatten(),                             # plane's z-axis = cam's z-axis
                rgba=np.asarray(FRUSTUM_FACE_RGBA, dtype=np.float32),
            )
            scn.ngeom += 1


def best_push_point(px, py, hh, rx, ry, exclude=()):
    # Push toward +x / +y / -y (not -x, which folds the arm into a base singularity).
    # Pick the edge needing the LEAST gripper tilt -- a sideways push the VERTICAL
    # gripper can do is preferred over a far +x push that needs tilting forward --
    # breaking ties by distance. The gripper tilts only when an edge is out of the
    # vertical reach. Returns the contact point, push height, direction, edge, the
    # fingertip END target (past the edge, clamped to reach) and the chosen tilt theta.
    # exclude: edges already tried this cycle -> a failed direction triggers another on
    # retry (how the agent discovers a pinned "y-only" object: try +x, fail, retry +-y).
    pz = PLAT_TOP + min(hh, CONTACT_HEIGHT_CAP)
    cands = []
    for edge, dv, edge_xy in (("+x", (1.0, 0.0), (PX1, py)),
                              ("+y", (0.0, 1.0), (px, PY1)),
                              ("-y", (0.0, -1.0), (px, PY0))):
        if edge in exclude:
            continue
        dirv = np.array(dv)
        r = rx if abs(dv[0]) > 0 else ry
        contact = np.array([px, py]) - dirv * r
        end = np.array(edge_xy) + dirv * END_OVERSHOOT - dirv * r
        for _ in range(4):                               # clamp end within the max reach
            ge = gf_for_fingertip(end, pz, dirv, np.pi / 2)
            if np.linalg.norm([ge[0], ge[1], ge[2] - H_BASE]) <= HORIZ_REACH:
                break
            end = end - dirv * 0.02
        theta, perr = tilt_for(end, dirv, pz)
        dist = float(np.linalg.norm(np.array(edge_xy, float) - [px, py]))
        cands.append((perr > 6e-3, round(theta, 2), dist, edge, dirv, contact, end, theta))
    if not cands:                                        # all excluded -> allow any again
        return best_push_point(px, py, hh, rx, ry)
    # REACHABLE edges first (skip ones the arm can't actually complete -> no flailing
    # at an out-of-reach +x corner), then the least tilt, then the nearest edge.
    cands.sort(key=lambda c: (c[0], c[1], c[2]))
    _, _, _, edge, dirv, contact, end, theta = cands[0]
    return contact, pz, dirv, edge, end, theta


def randomize_spawn(rng):
    """Random shape + size + mass for the spawn geom; returns (shape, mass, half_height, kind).
    Box (random extents -> flat / tall / cubic) and sphere only: both settle stably
    and don't tip, so the push point stays valid (capsule/cylinder tip or are
    unstable with the elliptic cone).
    kind = "yonly" (P_YONLY) -> bright cyan; x translation is physically pinned at
    runtime in run_cycle. The agent has NO foreknowledge -- the cyan colour is just
    a visual cue for the human viewer; the agent discovers the constraint by trying
    +x, watching the object refuse to move, and then retrying with -+y."""
    kind = "yonly" if rng.random() < P_YONLY else "normal"
    shape = rng.choices(list(SHAPE_WEIGHTS.keys()),
                        weights=list(SHAPE_WEIGHTS.values()), k=1)[0]
    if rng.random() >= P_HEAVY:                                 # mostly light -> pushes off easily
        mass = round(10 ** rng.uniform(np.log10(MASS_LIGHT_LO), np.log10(MASS_LIGHT_HI)), 3)
    else:                                                       # ...sometimes heavier -> resists but still pushable
        mass = round(rng.uniform(MASS_HEAVY_LO, MASS_HEAVY_HI), 2)
    if shape == "box":
        sx, sy, sz = (rng.uniform(BOX_HALF_LO, BOX_HALF_HI) for _ in range(3))
        M.geom_type[SGID] = mujoco.mjtGeom.mjGEOM_BOX
        M.geom_size[SGID] = [sx, sy, sz]
        hh = sz
        Ix, Iy, Iz = (mass / 3 * (sy*sy + sz*sz), mass / 3 * (sx*sx + sz*sz),
                      mass / 3 * (sx*sx + sy*sy))
        rbound = float(np.linalg.norm([sx, sy, sz]))
    elif shape == "sphere":
        r = rng.uniform(SPHERE_R_LO, SPHERE_R_HI)
        M.geom_type[SGID] = mujoco.mjtGeom.mjGEOM_SPHERE
        M.geom_size[SGID] = [r, 0, 0]
        hh = r
        Ix = Iy = Iz = 0.4 * mass * r * r
        rbound = r
    else:
        # tetra / octa: fixed-size mesh defined in cat_loop_scene.xml. Size isn't
        # randomised because MuJoCo mesh geoms ignore geom_size. Inertia is
        # approximated as a uniform solid of equivalent radius.
        # 正四面体 / 正八面体走 XML 里预定义的 mesh；尺寸固定（mesh geom 不能改 size），
        # 惯量按等效球体近似。
        mesh_id = M.mesh(shape).id
        M.geom_type[SGID] = mujoco.mjtGeom.mjGEOM_MESH
        M.geom_dataid[SGID] = mesh_id
        if shape == "tetra":                          # mesh vertices at ±0.025 cube corners
            hh = 0.025; r_eq = 0.025; rbound = float(np.linalg.norm([0.025]*3))
        else:                                          # octa, vertices at ±0.028 on axes
            hh = 0.028; r_eq = 0.022; rbound = 0.028
        Ix = Iy = Iz = 0.4 * mass * r_eq * r_eq
    M.geom_rbound[SGID] = rbound                                # broadphase bound NOT auto-updated
    M.body_mass[SBID] = mass
    M.body_inertia[SBID] = [Ix, Iy, Iz]
    M.body_ipos[SBID] = [0.0, 0.0, 0.0]
    t = min(mass / 1.5, 1.0)                                    # heavier -> darker / greyer
    M.geom_rgba[SGID] = [0.85 - 0.55 * t, 0.55 - 0.30 * t, 0.30, 1.0]
    if kind == "yonly":
        M.geom_rgba[SGID] = list(CYAN_RGBA)                     # bright cyan -> visual cue for viewers
    return shape, mass, hh, kind


def move(wps, hold, data, step, track=False, step_size=0.005):
    """Smoothstep through joint waypoints (one fluid path); step() advances a frame.
    `step_size` = max joint advance per tick; SMALLER = slower, so the position
    actuators stay closer to qpos and build less force -> used to push objects gently.
    Force-adaptive: when felt_force > FORCE_SLOW_THRESH (heavy / high-friction object
    resisting), cut advance per tick down to MIN_ADV; recover when load eases. Effect:
    same path, but the arm naturally lingers on hard pushes."""
    fmax = 0.0
    for wp in wps:
        cur = data.ctrl[:6].copy(); tgt = np.asarray(wp)
        n = max(int(np.abs(tgt - cur).max() / step_size), 1)
        i = 0.0; adv = 1.0
        while i < n:
            i = min(i + adv, n)
            r = i / n; s = r * r * (3.0 - 2.0 * r)
            data.ctrl[:6] = cur + (tgt - cur) * s
            f = step()
            if track and f:
                fmax = max(fmax, f)
            adv = max(adv * SLOW_FACTOR, MIN_ADV) if f and f > FORCE_SLOW_THRESH else min(adv * RECOVER_FACTOR, 1.0)
    for _ in range(hold):
        f = step()
        if track and f:
            fmax = max(fmax, f)
    return fmax


def run_cycle(data, rng, step, max_attempts=MAX_ATTEMPTS):
    """Spawn one random object, detect it, push it off. If the object tilts/shifts
    but doesn't fall, retry up to `max_attempts` times -- position re-detected each
    time, since the object may have moved/rotated. Returns True if it fell."""
    shape, mass, hh0, kind = randomize_spawn(rng)
    tag = "cyan " if kind == "yonly" else ""             # printed label only, NOT a signal to the agent
    # Random spot, but REJECT spots outside the arm's push workspace. The platform's
    # far +x corners are out of reach (the workspace is a cone -- narrow in y when far
    # in x), so spawning there would make the arm flail at something it can't push.
    # Re-sample until best_push_point finds a genuinely reachable edge.
    x = rng.uniform(SPAWN_X_LO, SPAWN_X_HI); y = rng.uniform(SPAWN_Y_LO, SPAWN_Y_HI)
    for _ in range(40):
        _, _pz, _dv, _, _end, _th = best_push_point(x, y, hh0, 0.02, 0.02)
        _gt = gf_for_fingertip(_end, _pz, _dv, _th); ik(_gt, _dv, _th)
        if np.linalg.norm(_gt - _d.site_xpos[SID]) < 6e-3:
            break
        x = rng.uniform(SPAWN_X_LO, SPAWN_X_HI); y = rng.uniform(SPAWN_Y_LO, SPAWN_Y_HI)
    data.qpos[SQ:SQ + 3] = [x, y, PLAT_TOP + hh0 + 0.004]
    data.qpos[SQ + 3:SQ + 7] = [1, 0, 0, 0]
    data.qvel[SV:SV + 6] = 0.0
    mujoco.mj_forward(M, data)

    # Physical constraint for cyan ("y-only") objects: x translation is hard-pinned
    # every sim tick. The agent has NO direct knowledge -- it just sees the cyan
    # body and has to DISCOVER the constraint by trying its usual +x first, watching
    # the object refuse to move, then the existing retry-with-different-edge logic
    # naturally falls back to +y or -y.
    pin_x = x if kind == "yonly" else None
    def pstep():
        f = step()
        if pin_x is not None:
            data.qpos[SQ] = pin_x                        # freeze x position
            data.qvel[SV] = 0.0                          # zero x linear velocity each tick
        return f

    for _ in range(SETTLE_STEPS):                        # drop & settle
        pstep()

    if data.qpos[SQ + 2] < PLAT_TOP - 0.05:              # rolled off while settling
        print(f"detected {tag}{shape} {mass:.3f}kg -> rolled off on its own")
        return True

    tried = set()                                        # edges already attempted -> try a different one on retry
    for attempt in range(max_attempts):
        # Look at the platform with the wrist cam and derive the object's
        # position + half-extents from the visible point cloud. We re-perceive
        # every attempt so a partially-shifted object gets a fresh estimate.
        # Each attempt uses a DIFFERENT scan-pose pair so retries explore new
        # viewing geometry instead of repeating the same failure. See
        # SCAN_POSE_PAIRS in config.py.
        pair = SCAN_POSE_PAIRS[attempt % len(SCAN_POSE_PAIRS)]
        obs, n_conf = perceive_sweep(data, pair,
                                     lambda p: move([p], 30, data, pstep))
        if obs is None:
            if not PERCEIVE_FALLBACK_TO_GT:
                print(f"  attempt {attempt+1}: only {n_conf} angle(s) saw it "
                      f"(need {MIN_CONFIRMATIONS}) -> skip")
                _last_seen_bbox[0] = None                    # clear any stale overlay
                continue
            px, py = float(data.qpos[SQ]), float(data.qpos[SQ + 1])
            hh, rx, ry = obj_info(SGID)
            src = "gt"
            _last_seen_bbox[0] = None                        # gt path: nothing was actually "seen"
        else:
            (px, py, hh, rx, ry, mins, maxs,
             obb_centre, obb_half, obb_R) = obs
            src = f"cam x{n_conf}"
            _last_seen_bbox[0] = (obb_centre.copy(),       # centre, half-extents and a 3x3 rotation
                                  obb_half.copy(),
                                  obb_R.copy())
        _last_perceived[0] = (px, py, hh, rx, ry)            # decision-side AABB (unchanged)
        if attempt == 0:
            print(f"detected {tag}{shape} {mass:.3f}kg via {src} at ({px:+.3f},{py:+.3f}) "
                  f"[hh={hh:.3f}, rx={rx:.3f}, ry={ry:.3f}]")

        contact, pz, dirv, edge, end, theta = best_push_point(px, py, hh, rx, ry, exclude=tried)
        tried.add(edge)
        pd = dirv                                        # jaw axis perpendicular to push
        # best_push_point chose the edge needing the LEAST tilt; theta is that tilt
        # (0 = vertical, only as far forward as this edge needs). The jaw axis stays
        # horizontal so both fingers push side-by-side; the gripperframe sits
        # FINGER_OFFSET*sin(theta) ahead of the fingertips, and the approach comes in
        # BEHIND the object (raise-behind -> descend-behind -> sweep) so it never
        # sweeps across it.
        offd = FINGER_OFFSET * np.sin(theta)             # horizontal part of the offset (clearance)

        def gik(pt, z):                                  # gripperframe IK for a fingertip xy point
            return ik(gf_for_fingertip(pt, z, dirv, theta), pd, theta)
        back = contact - dirv * (offd + APPROACH_GAP)    # fingertip behind -> gripper clears the object
        move([gik(back, pz + APPROACH_LIFT), gik(back, pz)], 45, data, pstep)   # raise-behind -> descend-behind
        fmax = move([gik(contact, pz), gik(end, pz)], 210, data, pstep,
                    track=True, step_size=PUSH_STEP)             # GENTLE sweep (soft push)
        move([HOME], 20, data, pstep)                    # retract

        fell = data.qpos[SQ + 2] < PLAT_TOP - 0.08
        suffix = "" if attempt == 0 else f" [retry {attempt}]"
        print(f"  pushed {edge}, felt ~{fmax:.1f}N -> "
              f"{'OFF' if fell else 'still on platform'}{suffix}")
        if fell:
            return True
    return False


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
            draw_overlays(viewer, data)                   # AABB + camera frustum
            viewer.sync()
            time.sleep(0.001 * SCALE)                     # ~real time
            return felt_force(data)

        move([HOME], 30, data, step)
        try:
            while viewer.is_running():
                fell = run_cycle(data, rng, step)
                wait = WAIT_AFTER_FALL if fell else WAIT_AFTER_STUCK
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
