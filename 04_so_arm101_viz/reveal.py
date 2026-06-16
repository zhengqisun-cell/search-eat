"""Interactive perception: scan -> find an occluder hiding a target -> confirm
the target by aiming behind the wall -> realize a fixed-base arm can't see it
WHOLE by viewpoint alone -> PUSH the wall aside -> rescan the now-exposed target
until it's complete enough to grasp.

Pipeline:
  1. OBSERVE  steep top-down scan; the wall shadows the floor behind it.
  2. DETECT   locate the occluder and the blind region behind it.
  3. PEEK     aim the (narrow-FOV) camera precisely over the wall base to confirm
              SOMETHING is there -- but a fixed base only ever sees a sliver.
  4. ASSESS   the target cloud is incomplete (one half of the top face) -> a
              grasp needs more, and no reachable viewpoint can get it.
  5. PUSH     drive the gripper (IK) to the wall's +y end and shove it aside.
  6. RESCAN   orbit the exposed target; the cloud now covers the whole top face
              plus a side -> enough to estimate a graspable box.

Run:  python reveal.py   (a viewer replays the whole sequence)
"""

import itertools

import numpy as np
import mujoco

import scan_env as S          # reuse MODEL, back_project, H, W, VOX, _draw

MODEL = S.MODEL
CID = S.CAM
PITCH_STEEP = 1.5            # wrist_flex: steep top-down -> wall shadows behind
SCAN_PANS = np.linspace(-0.4, 0.4, 5)
WIDE_PANS = [-0.7, 0.7, -0.55, 0.55]               # extra wide angles, used if the wall isn't confirmed
LIFT, ELBOW, ROLL, GRIP = -1.0, 0.5, 0.0, 0.5
# multi-view confirmation: >= MIN_CONF camera angles must EACH see >= the pixel threshold
# of the object before we trust the perceived OBB (wall and target use different thresholds).
MIN_CONF, MIN_WALL_PX, MIN_TGT_PX = 2, 30, 4

# geom bookkeeping for collision tests
WID = MODEL.geom("wall").id
FID = MODEL.geom("floor").id
TID = MODEL.geom("target").id
WALL_SLIDE_Q = 6            # qpos index of the wall's slide joint
WALL_SLIDE_V = int(MODEL.jnt_dofadr[MODEL.joint("wall_slide").id])  # its dof index
_MARKERS = {MODEL.geom("cam_body").id, MODEL.geom("cam_lens").id}
ARM_IDS = set(range(MODEL.ngeom)) - {WID, FID, TID} - _MARKERS
ENV_IDS = {WID, TID, FID}   # things the arm must not hit (incl. the floor) -- observe + push

# the wall geom lives inside wall_body, so its world x is the body's pos, not
# geom_pos (which is body-local 0)
WALL_BACK = float(MODEL.body_pos[MODEL.body("wall_body").id][0] + MODEL.geom_size[WID][0])
WALL_HALF_Y = float(MODEL.geom_size[WID][1])

# aim search grid (narrow FOV must point precisely; see aim_poses)
AIM_GRID = dict(pan=np.linspace(-0.8, 0.8, 9), lift=[-1.0, -0.4, 0.2],
                elbow=[0.0, 0.4, 0.8, 1.2], wrist=np.linspace(0.2, 1.4, 5))


# inverse kinematics for the gripper tip (push planning)
SID = MODEL.site("gripperframe").id
JLO, JHI = MODEL.jnt_range[:6, 0], MODEL.jnt_range[:6, 1]
_IKD = mujoco.MjData(MODEL)
SCALE = max(1, round(0.002 / MODEL.opt.timestep))  # physics substeps per control tick
                                                   # (keep motion speed as timestep shrank)

# --- force-controlled grasp (see grasp_test.py for the development) ---
GB = MODEL.body("gripper").id
GACT = MODEL.actuator("gripper").id
GDOF = int(MODEL.jnt_dofadr[MODEL.joint("gripper").id])
TADR = int(MODEL.jnt_qposadr[MODEL.joint("target_free").id])
BH = float(MODEL.geom_size[TID][0])                # target half-width
STRADDLE, GFC = 0.5, -8.0                          # jaw straddle angle; closing torque. High target friction
#                                                   + stiff (priority) contact holds the lift. (The snug box
#                                                   collision hugs the visual face, so a modest opening suffices.)
GRASP_SPEED, LIFT_SPEED = 0.004, 0.005             # slow the end-effector while grasping/carrying: a fast
                                                   # descend knocks the light target out from under the jaw


def _finger(name):                                 # the VISUAL mesh geom (used only for _tip)
    return next(g for g in range(MODEL.ngeom) if MODEL.geom_dataid[g] >= 0
                and MODEL.mesh(MODEL.geom_dataid[g]).name == name
                and MODEL.geom_group[g] == 2)


FIXED, MOVING = _finger("wrist_roll_follower_so101_v1"), _finger("moving_jaw_so101_v1")


def _tip(d, g):
    """World position of a finger TIP (lowest-z fifth of its mesh)."""
    mid = MODEL.geom_dataid[g]
    v = (MODEL.mesh_vert[MODEL.mesh_vertadr[mid]:MODEL.mesh_vertadr[mid] + MODEL.mesh_vertnum[mid]]
         @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return v[v[:, 2] < np.percentile(v[:, 2], 20)].mean(0)


JAW_AXIS = np.array([0.0, 1.0, 0.0])    # the jaw opens along world +y, so the two fingers
                                        # pinch the object's LEFT/RIGHT (y) faces. ONLY the jaw
                                        # axis is constrained; the approach ANGLE is left free so
                                        # the 5-DOF arm can reach it (it dives in at a tilt). The
                                        # jaw-along-y opening (~4.5cm) clears the object width.


def grasp_ik(pos, grip, seed=(0, 0.4, 0.7, 0.7, 0, 0.0), iters=900, lam=0.06, w_rot=0.7):
    """IK so the FIXED fingertip reaches `pos` with the JAW axis aligned to world +y (a
    left-right pinch). Only the jaw axis is constrained -- the approach angle is free, which
    is what makes it reachable on the 5-DOF arm (locking a full orientation over-constrains
    it: 3 position + 3 orientation = 6 > 5 joints)."""
    _IKD.qpos[:6] = seed; _IKD.qpos[5] = grip
    for _ in range(iters):
        mujoco.mj_forward(MODEL, _IKD)
        pp = _tip(_IKD, FIXED)
        ep = pos - pp
        R = _IKD.xmat[GB].reshape(3, 3)
        eo = np.cross(R[:, 0], JAW_AXIS)
        jp = np.zeros((3, MODEL.nv)); jr = np.zeros((3, MODEL.nv))
        mujoco.mj_jac(MODEL, _IKD, jp, None, pp, GB)
        mujoco.mj_jacBody(MODEL, _IKD, None, jr, GB)
        J = np.vstack([jp[:, :6], w_rot * jr[:, :6]])
        e = np.concatenate([ep, w_rot * eo])
        _IKD.qpos[:6] = np.clip(_IKD.qpos[:6] + J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e),
                                JLO, JHI)
    q = _IKD.qpos[:6].copy(); q[5] = grip
    return q


def _settle(data, pose):
    # position actuators hold qpos==ctrl at steady state, so place the arm
    # kinematically -- deterministic and history-independent.
    data.qpos[:6] = pose[:6]
    data.qvel[:] = 0
    mujoco.mj_forward(MODEL, data)


def interp_steps(data, target, speed=0.008, wall_lock=None):
    """Drive ctrl from its current value to `target` by linear joint-space
    interpolation at a bounded per-step speed, stepping physics and yielding each
    frame -- so motion is smooth with no teleport-like jumps. If `wall_lock` is
    given, the wall is pinned there each step (so it isn't nudged except during
    the deliberate push). Yields once per physics step."""
    cur = data.ctrl[:6].copy()
    tgt = np.asarray(target[:6], float)
    n = max(int(np.abs(tgt - cur).max() / speed), 1)
    for i in list(range(1, n + 1)) + [n] * 12:      # ramp, then settle at target
        data.ctrl[:6] = cur + (tgt - cur) * (i / n)
        for _ in range(SCALE):
            mujoco.mj_step(MODEL, data)
            if wall_lock is not None:
                data.qpos[WALL_SLIDE_Q] = wall_lock
                data.qvel[WALL_SLIDE_V] = 0.0
        yield


def _collide(data):
    return any(((data.contact[i].geom1 in ENV_IDS and data.contact[i].geom2 in ARM_IDS)
                or (data.contact[i].geom2 in ENV_IDS and data.contact[i].geom1 in ARM_IDS))
               for i in range(data.ncon))


def _capture(data, r, opt, pose):
    """Settle to pose, render rgb+depth from the wrist cam, back-project."""
    _settle(data, pose)
    r.disable_depth_rendering()
    r.update_scene(data, camera="wrist_cam", scene_option=opt)
    rgb = r.render()
    r.enable_depth_rendering()
    r.update_scene(data, camera="wrist_cam", scene_option=opt)
    depth = r.render()
    p, c, dv = S.back_project(data, rgb, depth)
    ok = ((dv > 0.05) & (dv < 1.2) & (p[:, 2] > -0.01) & (p[:, 2] < 0.30)
          & (np.abs(p[:, 1]) < 0.6) & (p[:, 0] > -0.4) & (p[:, 0] < 0.6))
    return p[ok], c[ok]


def _behind_pts(p):
    """Points in the hard blind strip tucked right against the wall base."""
    return int(((p[:, 0] > WALL_BACK + 0.005) & (p[:, 0] < WALL_BACK + 0.09)
                & (np.abs(p[:, 1]) < WALL_HALF_Y) & (p[:, 2] > -0.01)
                & (p[:, 2] < 0.2)).sum())


def obb_of(pts, iso_ratio=2.25, keep_pct=90):
    """Oriented bounding box of a point cloud, from a 2-D PCA on its xy projection:
    returns (centre, half, R) with R a 3x3 yaw-only rotation. When the cloud is
    near-isotropic in xy (eigenvalue ratio < iso_ratio) the orientation falls back to
    identity so the box doesn't spin on a square/round footprint. keep_pct = the central
    %% of points (by xy distance to the median) kept before fitting -- trims stray voxels.
    None if too few points."""
    if len(pts) < 8:
        return None
    med = np.median(pts[:, :2], axis=0)                  # drop the farthest xy outliers (stray voxels)
    d = np.hypot(pts[:, 0] - med[0], pts[:, 1] - med[1])  # so strays don't skew the PCA or extents
    pts = pts[d <= np.percentile(d, keep_pct)]
    if len(pts) < 8:
        return None
    mins, maxs = pts.min(0), pts.max(0)
    centroid = pts.mean(0)
    rel = pts[:, :2] - centroid[:2]
    cov = (rel.T @ rel) / max(len(rel) - 1, 1)
    w, v = np.linalg.eigh(cov); v = v[:, ::-1]            # column 0 = major axis
    if w[1] > 1e-12 and (w[1] / max(w[0], 1e-12)) < iso_ratio:
        v = np.eye(2)                                     # near-isotropic -> no preferred yaw
    if np.linalg.det(v) < 0:
        v[:, 1] = -v[:, 1]                                # keep right-handed
    proj = rel @ v
    pmin, pmax = proj.min(0), proj.max(0)
    c_xy = centroid[:2] + v @ ((pmin + pmax) / 2)
    h_xy = (pmax - pmin) / 2
    centre = np.array([c_xy[0], c_xy[1], (mins[2] + maxs[2]) / 2])
    half = np.array([max(h_xy[0], 0.003), max(h_xy[1], 0.003), max((maxs[2] - mins[2]) / 2, 0.003)])
    R = np.eye(3); R[:2, :2] = v
    return centre, half, R


def detect_blind(pts):
    """Find the occluder and the un-observed strip behind it. The wall is
    localized entirely from the scan point cloud (the tall, non-floor points) --
    its x, y-centre, y-extent and height are PERCEIVED, never read from sim."""
    struct = pts[pts[:, 2] > 0.05]
    floor = pts[pts[:, 2] < 0.02]
    if len(struct) < 10:
        return None
    wx1 = struct[:, 0].max()
    cy = float(np.median(struct[:, 1]))
    h = float(struct[:, 2].max())
    bx0, bx1 = wx1 + 0.02, wx1 + 0.10
    behind = floor[(floor[:, 0] > bx0) & (floor[:, 0] < bx1)
                   & (np.abs(floor[:, 1] - cy) < WALL_HALF_Y)]
    oc, oh, oR = obb_of(struct)                          # PCA-oriented box from the visible slab
    oc[2] = h / 2.0; oh[2] = h / 2.0                     # extend the box down to the ground
    return {"wall_top_x": wx1, "center": np.array([(bx0 + bx1) / 2, cy, 0.03]),
            "behind_floor_pts": len(behind), "wall_pts": len(struct),
            "wall_y": cy, "wall_y_extent": (float(struct[:, 1].min()), float(struct[:, 1].max())),
            "wall_height": h, "wall_obb": (oc, oh, oR)}


def aim_poses(data, center, r, opt, k=3):
    """Aim the narrow FOV at the blind centre. Stage 1: collision-free poses
    ranked by camera proximity to directly-above the centre. Stage 2: render and
    keep those that actually recover the most hard-blind-strip points."""
    cands = []
    for pan, lift, elbow, wrist in itertools.product(
            AIM_GRID["pan"], AIM_GRID["lift"], AIM_GRID["elbow"], AIM_GRID["wrist"]):
        pose = [pan, lift, elbow, wrist, ROLL, GRIP]
        _settle(data, pose)
        if _collide(data):
            continue
        cam = data.cam_xpos[CID].copy()
        cands.append((np.hypot(cam[0] - center[0], cam[1] - center[1]), pose))
    cands.sort(key=lambda x: x[0])
    scored = []
    for _, pose in cands[:50]:
        p, _c = _capture(data, r, opt, pose)
        scored.append((_behind_pts(p), pose))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [pose for n, pose in scored[:k] if n > 30]


def _magenta(c):
    return (c[:, 0] > 0.5) & (c[:, 1] < 0.4) & (c[:, 2] > 0.4)


def rescan_aim(data, wall_y, r, opt, k=6):
    """Orbit-aim the narrow FOV at the exposed target from ONE fixed reaching-
    over posture (lift/elbow fixed), sweeping only pan and pitch -- so the replay
    glides smoothly instead of jerking between far-apart configurations. Keep the
    best target-covering views, ordered by pan."""
    cands = []
    for pan in np.linspace(-0.3, 0.5, 9):
        for elbow in (0.0, 0.4):                 # elbow reaches the camera out
            for wf in (1.0, 1.3):                # over the target, not just straight down
                pose = [pan, -0.4, elbow, wf, ROLL, GRIP]
                data.qpos[WALL_SLIDE_Q] = wall_y
                _settle(data, pose)
                if _collide(data):
                    continue
                p, c = _capture(data, r, opt, pose)
                cands.append((int(_magenta(c).sum()), pose, p, c))
    cands.sort(key=lambda x: x[0], reverse=True)
    top = [(pose, p, c) for n, pose, p, c in cands[:k] if n > 5]
    top.sort(key=lambda x: x[0][0])             # by pan -> smooth replay
    return top


def _target_pts(voxels):
    """Magenta (target) points accumulated so far."""
    if not voxels:
        return np.empty((0, 3))
    pts = np.array([v[0] for v in voxels.values()])
    cols = np.array([v[1] for v in voxels.values()])
    return pts[_magenta(cols)]


def assess(voxels):
    """Is the target seen completely enough to grasp? (enough points + a top
    face wide in both x and y, so a box pose can be estimated)."""
    tp = _target_pts(voxels)
    if len(tp) < 5:
        return {"n": len(tp), "bbox": (0.0, 0.0), "complete": False}
    bx = float(tp[:, 0].max() - tp[:, 0].min())
    by = float(tp[:, 1].max() - tp[:, 1].min())
    # a top-down grasp needs a well-defined footprint, not a huge cloud: enough
    # points to be reliable + a top face wide in both x and y
    return {"n": len(tp), "bbox": (bx, by),
            "complete": len(tp) > 10 and bx > 0.025 and by > 0.025}


def _target_obb(voxels):
    """Target OBB from the magenta cloud: the xy footprint is taken from the TOP face
    (robust -- a full-cloud PCA is inflated by side-face and accumulated-view noise), then
    the box is given the full perceived height. None if too few points."""
    tp = _target_pts(voxels)
    if len(tp) < 8:
        return None
    topf = tp[tp[:, 2] > tp[:, 2].max() - 0.025]       # upper slice -> a clean ~square footprint
    ob = obb_of(topf if len(topf) >= 10 else tp, keep_pct=80)  # small + noisy target -> trim harder
    if ob is None:
        return None
    c, h, Rm = ob
    c[2] = float((tp[:, 2].min() + tp[:, 2].max()) / 2)  # top face is thin -> restore full height
    h[2] = float(max((tp[:, 2].max() - tp[:, 2].min()) / 2, 0.003))
    return c, h, Rm


# --- obstacle push, ported from 05_cat_sim/cat_loop.py -------------------------------
# Replaces the old fixed push_trajectory with 05's perceive-driven skill: the gripper is
# turned into a wide flat pusher (jaw open/close axis held PERPENDICULAR to the push so
# both fingers contact side-by-side), it approaches from BEHIND the wall's upstream end,
# and the sweep is FORCE-ADAPTIVE (slows when the wall resists, recovers when it eases).
FINGER_OFFSET, APPROACH_GAP, PUSH_GRIP = 0.065, 0.13, 0.0   # large standoff so the grasp-pose body
#                                                              clears the wall in y while descending
APPROACH_MARGIN = 0.02                             # inflate wall/target by this during RRT planning so the
#                                                   executed (dynamic) path keeps a real gap despite lag
FLOOR_MARGIN = 0.008                               # smaller for the floor: the push start point is low
#                                                   (must reach near the ground), so don't over-inflate it
PUSH_MARGINS = {WID: APPROACH_MARGIN, TID: APPROACH_MARGIN, FID: FLOOR_MARGIN}
GRASP_GAP = 0.012                                  # engage offset on _tip; the box face protrudes ~8mm past
#                                                   _tip (curved tip), so this leaves the box just off the target
GRASP_MARGINS = {WID: APPROACH_MARGIN, TID: 0.003, FID: 0.006}  # tight: engage hugs the target at low z
PUSH_STEP = 0.0025                                  # gentle per-tick advance during the shove
FORCE_SLOW_THRESH, SLOW_FACTOR, MIN_ADV, RECOVER_FACTOR = 6.0, 0.5, 0.1, 1.2
PUSH_SEED = (0.0, -0.8, 0.6, 0.6, 0.0, PUSH_GRIP)  # arm raised, jaw closed -> solid pusher

_PUSHERS = {g for g in range(MODEL.ngeom)
            if MODEL.body(MODEL.geom_bodyid[g]).name in ("gripper", "moving_jaw_so101_v1")
            and MODEL.geom_contype[g]}


def felt_force(data):
    """Largest normal contact force between the gripper and the wall right now -- the arm
    senses how hard the wall resists on contact (no mass read)."""
    buf = np.zeros(6); fmax = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        if (c.geom1 in _PUSHERS and c.geom2 == WID) or (c.geom2 in _PUSHERS and c.geom1 == WID):
            mujoco.mj_contactForce(MODEL, data, i, buf)
            fmax = max(fmax, abs(float(buf[0])))
    return fmax


def push_ik(pos, push_dir, theta, seed=PUSH_SEED, iters=400, lam=0.1, w_rot=0.6):
    """Gripperframe position IK with a continuous TILT constraint: the jaw open/close axis
    is held horizontal and PERPENDICULAR to push_dir (both fingers side-by-side = a wide
    flat pusher); theta tilts the finger long axis forward (0 vertical, pi/2 horizontal,
    which also extends reach)."""
    pd = np.array([push_dir[0], push_dir[1], 0.0])
    perp = np.array([push_dir[1], -push_dir[0], 0.0])      # jaw axis is a line: +-perp both ok
    tx = np.sin(theta) * pd + np.cos(theta) * np.array([0.0, 0.0, -1.0])
    _IKD.qpos[:6] = seed
    for _ in range(iters):
        mujoco.mj_forward(MODEL, _IKD)
        ep = pos - _IKD.site_xpos[SID]
        R = _IKD.site_xmat[SID].reshape(3, 3)
        tz = perp if np.dot(R[:, 2], perp) >= 0 else -perp  # nearer of +-perp; never flip 180
        er = 0.5 * (np.cross(R[:, 0], tx) + np.cross(R[:, 2], tz))
        if np.linalg.norm(ep) < 8e-4 and np.linalg.norm(er) < 0.03:
            break
        jp = np.zeros((3, MODEL.nv)); jr = np.zeros((3, MODEL.nv))
        mujoco.mj_jacSite(MODEL, _IKD, jp, jr, SID)
        J = np.vstack([jp[:, :6], w_rot * jr[:, :6]])
        e = np.concatenate([ep, w_rot * er])
        _IKD.qpos[:6] = np.clip(_IKD.qpos[:6] + J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e),
                                JLO, JHI)
    q = _IKD.qpos[:6].copy(); q[5] = PUSH_GRIP
    return q


def gf_for_fingertip(ft, z, push_dir, theta):
    """Gripperframe target so the fingertip lands at (ft_xy, z): the frame sits
    FINGER_OFFSET*sin(theta) ahead of the fingertip along the push direction."""
    s = FINGER_OFFSET * np.sin(theta)
    return np.array([ft[0] + push_dir[0] * s, ft[1] + push_dir[1] * s, z])


def tilt_for(ft, push_dir, pz):
    """Smallest forward tilt whose IK reaches fingertip xy `ft` at height `pz`."""
    best = (np.deg2rad(90), 1e9)
    for deg in (0, 15, 30, 45, 60, 75, 90):
        th = np.deg2rad(deg)
        gt = gf_for_fingertip(ft, pz, push_dir, th)
        push_ik(gt, push_dir, th)
        perr = float(np.linalg.norm(gt - _IKD.site_xpos[SID]))
        if perr < 6e-3:
            return th, perr
        if perr < best[1]:
            best = (th, perr)
    return best


def plan_push(blind):
    """From the PERCEIVED wall OBB, plan a -y shove: contact its +y end face with the flat
    pusher and sweep toward -y until it clears the target line (y=0). Returns the gripper
    joint waypoints (q_top raise-behind, q_back descend-behind, sweep_q[...] the shove)."""
    centre, half, Rw = blind["wall_obb"]           # perceived OBB
    wh = np.abs(Rw) @ half                         # OBB half-extents projected onto WORLD axes
    yhi = float(centre[1] + wh[1])                 # the wall's +y end (world frame)
    wx = float(centre[0] + 0.012)                  # contact the +y end face, mid-thickness
    wall_top = float(2.0 * wh[2])                  # perceived wall top z
    dirv = np.array([0.0, -1.0])                   # wall is on a world-y slide -> push toward -y
    pz = min(wall_top, 0.06)                       # low-ish contact -> stable shove
    contact = np.array([wx, yhi])                  # +y end (upstream for a -y push)
    end = np.array([wx, -0.12])                    # sweep past y=0 so the wall clears the target
    theta, _ = tilt_for(end, dirv, pz)
    offd = FINGER_OFFSET * np.sin(theta)

    def gik(pt, z, seed):
        return push_ik(gf_for_fingertip(pt, z, dirv, theta), dirv, theta, seed=seed)
    back = contact - dirv * (offd + APPROACH_GAP)  # behind the +y end (on its +y side)
    sweep_q = [gik(back, pz, PUSH_SEED)]           # push-ready at the standoff: the grasp->push switch
    seed = sweep_q[0]                              #   happens HERE, still clear of the wall in y
    for t in np.linspace(0.0, 1.0, 15):
        seed = gik(contact + (end - contact) * t, pz, seed); sweep_q.append(seed.copy())
    return sweep_q


# --- collision-aware approach planning (RRT-connect) ---------------------------------
# Instead of a hand-coded "go over the top" path, the approach is SEARCHED: the perceived
# wall is treated as an obstacle (via _collide) and an RRT plans a path in the 5 arm joints
# that provably never touches it. Only the sweep is allowed to contact the wall.

def _arm_collides(q5, wy, grip):
    """True if the arm (jaw opened to `grip`) overlaps any ENV obstacle (wall/target/floor) at q5."""
    _IKD.qpos[:6] = [*q5, grip]
    _IKD.qpos[WALL_SLIDE_Q] = wy
    mujoco.mj_forward(MODEL, _IKD)
    return _collide(_IKD)


def _edge_clear(a, b, wy, grip, res=0.05):
    """True if the straight joint-space segment a->b is collision-free (sampled every `res` rad)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(int(np.abs(b - a).max() / res), 1)
    return not any(_arm_collides(a + (b - a) * (i / n), wy, grip) for i in range(n + 1))


def _shortcut(path, wy, grip, rng, rounds=200):
    """Shortcut-smooth: repeatedly replace a sub-path with a straight edge if it stays clear."""
    path = [np.asarray(p, float) for p in path]
    for _ in range(rounds):
        if len(path) <= 2:
            break
        i, j = sorted(int(x) for x in rng.integers(0, len(path), 2))
        if j - i >= 2 and _edge_clear(path[i], path[j], wy, grip):
            path = path[:i + 1] + path[j:]
    return path


def _plan_approach(start5, goal5, wy, grip, margins, **kw):
    """Plan a collision-free approach in the 5 arm joints (jaw held at `grip`), treating the
    perceived wall/target/floor as obstacles, each inflated by margins[geom_id] so the
    executed dynamic path keeps a real gap despite controller lag."""
    obst = list(ENV_IDS)
    old = MODEL.geom_margin[obst].copy()
    for gid, m in margins.items():
        MODEL.geom_margin[gid] = m
    try:
        return _rrt_connect(start5, goal5, wy, grip, **kw)
    finally:
        MODEL.geom_margin[obst] = old


def _rrt_connect(start5, goal5, wy, grip, max_iter=4000, step=0.25, seed=0):
    """RRT-connect in the 5 arm joints from start to goal, with the (inflated) obstacles.
    Returns a collision-free, shortcut-smoothed path of 5-DOF configs ending at goal. Raises
    if the goal itself collides or no path is found within max_iter."""
    start5 = np.asarray(start5[:5], float); goal5 = np.asarray(goal5[:5], float)
    if _arm_collides(goal5, wy, grip):
        raise RuntimeError("approach goal itself collides with an obstacle")
    if _edge_clear(start5, goal5, wy, grip):
        return [goal5]
    rng = np.random.default_rng(seed)
    lo, hi = JLO[:5], JHI[:5]
    Ta, Pa = [start5], [-1]
    Tb, Pb = [goal5], [-1]

    def extend(T, P, q):                               # grow tree T one step toward q
        i = int(np.argmin([np.linalg.norm(t - q) for t in T]))
        d = q - T[i]; dist = float(np.linalg.norm(d))
        if dist < 1e-6:
            return None
        qn = T[i] + d / dist * min(step, dist)
        if _arm_collides(qn, wy, grip) or not _edge_clear(T[i], qn, wy, grip):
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
            if _edge_clear(Ta[ai], Tb[bi], wy, grip):  # the two trees meet -> path found
                path = to_root(Ta, Pa, ai)[::-1] + to_root(Tb, Pb, bi)
                if np.linalg.norm(path[0] - start5) > np.linalg.norm(path[-1] - start5):
                    path = path[::-1]                  # orient start -> goal
                return _shortcut(path, wy, grip, rng)
        Ta, Pa, Tb, Pb = Tb, Pb, Ta, Pa                # swap trees (RRT-connect)
    raise RuntimeError("no collision-free approach found")


def push_sweep(data, wps, step, wall_pinned, step_size):
    """Smoothstep ctrl through `wps`, FORCE-ADAPTIVELY: slow the advance when the felt wall
    force is high (heavy / high-friction wall), recover when it eases (05's move()).
    `step(pinned) -> felt_force` advances one control tick (and may sync a viewer)."""
    for wp in wps:
        cur = data.ctrl[:6].copy(); tgt = np.asarray(wp)
        n = max(int(np.abs(tgt - cur).max() / step_size), 1)
        i = 0.0; adv = 1.0
        while i < n:
            i = min(i + adv, n)
            r = i / n; s = r * r * (3.0 - 2.0 * r)
            data.ctrl[:6] = cur + (tgt - cur) * s
            f = step(wall_pinned)
            adv = (max(adv * SLOW_FACTOR, MIN_ADV) if f > FORCE_SLOW_THRESH
                   else min(adv * RECOVER_FACTOR, 1.0))


def run_push(data, blind):
    """Shove the wall aside headless; the approach is built from the LIVE pose to clear the
    wall (no contact), then the sweep pushes. Returns (approach, sweep_q) for the viewer to
    replay, and the final wall position."""
    sweep_q = plan_push(blind)
    approach5 = _plan_approach(data.qpos[:5], sweep_q[0][:5], 0.0, PUSH_GRIP, PUSH_MARGINS)  # RRT
    approach = [[*q, PUSH_GRIP] for q in approach5]                     # 6-DOF ctrl waypoints
    data.ctrl[:6] = data.qpos[:6]

    def step(pinned):
        for _ in range(SCALE):
            mujoco.mj_step(MODEL, data)
            if pinned:
                data.qpos[WALL_SLIDE_Q] = 0.0; data.qvel[WALL_SLIDE_V] = 0.0
        return felt_force(data)
    push_sweep(data, approach, step, True, 0.008)           # approach (collision-free, no wall contact)
    push_sweep(data, sweep_q, step, False, PUSH_STEP)       # force-adaptive shove (wall free)
    return (approach, sweep_q), float(data.qpos[WALL_SLIDE_Q])


def observe():
    """Run the full pipeline headless; return phases for the viewer to replay."""
    data = mujoco.MjData(MODEL)
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 0
    voxels = {}

    def add(p, c):
        np_, nc_ = [], []
        for pp, cc in zip(p, c):
            k = tuple((pp / S.VOX).astype(int))
            if k not in voxels:
                voxels[k] = (pp, cc)
                np_.append(pp); nc_.append(cc)
        return np.array(np_).reshape(-1, 3), np.array(nc_).reshape(-1, 3)

    scan_fr, peek_fr, rescan_fr = [], [], []
    wall_v, tgt_v = [], []                                       # per-VIEW pixel counts (wall / target)
    with mujoco.Renderer(MODEL, S.H, S.W) as r:
        def cap(pose, frames):                                  # capture one view: accumulate + count it
            p, c = _capture(data, r, opt, pose)
            frames.append((np.array(pose), *add(p, c)))
            wall_v.append(int((p[:, 2] > 0.05).sum()))
            tgt_v.append(int(_magenta(c).sum()) if len(c) else 0)

        pans = list(SCAN_PANS); i = 0                           # 1. OBSERVE the wall from several angles;
        while i < len(pans):                                    #    widen the sweep until >=2 views confirm
            cap([pans[i], LIFT, ELBOW, PITCH_STEEP, ROLL, GRIP], scan_fr)
            i += 1
            if i == len(pans) and sum(w >= MIN_WALL_PX for w in wall_v) < MIN_CONF:
                pans += WIDE_PANS
                print(f"  wall seen from <{MIN_CONF} angles -> rescanning wider")
        n_wall = sum(w >= MIN_WALL_PX for w in wall_v)
        print(f"OBSERVE: wall confirmed from {n_wall} view(s)")

        blind = detect_blind(np.vstack([f[1] for f in scan_fr if len(f[1])]))  # 2. DETECT (PCA OBB)

        for pose in (aim_poses(data, blind["center"], r, opt) if blind else []):  # 3. PEEK
            cap(pose, peek_fr)
        peek_assess = assess(voxels)                            # 4. ASSESS

        if peek_assess["complete"]:                             # viewpoint alone exposed the target
            n_tgt = sum(t >= MIN_TGT_PX for t in tgt_v)
            print(f"DECIDE: no push needed; target confirmed from {n_tgt} view(s)")
            return {"scan": scan_fr, "blind": blind, "peek": peek_fr,
                    "peek_assess": peek_assess, "pushed": False, "push_plan": None,
                    "wall_y": 0.0, "rescan": [], "final_assess": peek_assess,
                    "target_pts": _target_pts(voxels), "target_obb": _target_obb(voxels),
                    "wall_views": n_wall, "tgt_views": n_tgt}

        push_plan, wall_y = run_push(data, blind)               # 5. PUSH (OBB-driven, 05-style)

        for pose, p, c in rescan_aim(data, wall_y, r, opt):     # 6. RESCAN the exposed target
            rescan_fr.append((np.array(pose), *add(p, c)))
            tgt_v.append(int(_magenta(c).sum()) if len(c) else 0)
        if sum(t >= MIN_TGT_PX for t in tgt_v) < MIN_CONF:      # not confirmed -> aim from more angles
            print(f"  target seen from <{MIN_CONF} angles -> extra rescan")
            for pose, p, c in rescan_aim(data, wall_y, r, opt, k=10):
                rescan_fr.append((np.array(pose), *add(p, c)))
                tgt_v.append(int(_magenta(c).sum()) if len(c) else 0)
        final_assess = assess(voxels)
        n_tgt = sum(t >= MIN_TGT_PX for t in tgt_v)
        print(f"RESCAN: target confirmed from {n_tgt} view(s)")

    return {"scan": scan_fr, "blind": blind, "peek": peek_fr,
            "peek_assess": peek_assess, "pushed": True,
            "push_plan": push_plan, "wall_y": wall_y,
            "rescan": rescan_fr, "final_assess": final_assess,
            "target_pts": _target_pts(voxels), "target_obb": _target_obb(voxels),
            "wall_views": n_wall, "tgt_views": n_tgt}


def _marker(scn, center, rgba, size=0.03):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([size, size, size]), center.astype(float),
                        np.eye(3).flatten(), np.array(rgba, dtype=float))
    scn.ngeom += 1


PERCEIVED_WALL_RGBA = (1.0, 0.85, 0.2, 0.9)    # yellow LINEBOX = obstacle wall, perceived from the cloud
PERCEIVED_TGT_RGBA = (0.2, 1.0, 0.3, 0.9)      # green  LINEBOX = target, perceived from the cloud


def perception_boxes(scn, wall_obb, target_obb):
    """05-style LINEBOX overlays for the robot's PERCEIVED OBBs (oriented bounding boxes
    from a PCA on the point cloud, NEVER sim truth): yellow = obstacle wall, green =
    target. Each box follows the measured yaw R; a small margin keeps the wireframe edges
    off the solid surface so they aren't depth-occluded."""
    for obb, rgba, margin in ((wall_obb, PERCEIVED_WALL_RGBA, 0.008),
                              (target_obb, PERCEIVED_TGT_RGBA, 0.004)):
        if obb is None or scn.ngeom >= scn.maxgeom:
            continue
        cen, half, R = obb
        h = (np.maximum(half, 0.004) + margin).astype(np.float64)
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], int(mujoco.mjtGeom.mjGEOM_LINEBOX),
                            h, cen.astype(np.float64), R.astype(np.float64).flatten(),
                            np.asarray(rgba, np.float32))
        scn.ngeom += 1


def main():
    import time
    import mujoco.viewer

    R = observe()
    pa, fa = R["peek_assess"], R["final_assess"]
    print(f"OBSERVE: {len(R['scan'])} steep views")
    if R["blind"]:
        b = R["blind"]
        print(f"DETECT : PERCEIVED obstacle from {b['wall_pts']} cloud pts -> "
              f"y={b['wall_y']:+.2f} extent={np.round(b['wall_y_extent'], 2).tolist()} "
              f"height={b['wall_height']:.2f}  (from the scan cloud, no sim truth)")
        print(f"         blind region behind it at {np.round(b['center'], 2).tolist()}")
    print(f"PEEK   : {len(R['peek'])} aimed views -> target "
          f"{pa['n']} pts, bbox {np.round(pa['bbox'], 3).tolist()}, "
          f"complete={pa['complete']}")
    if R["pushed"]:
        print(f"DECIDE : viewpoint alone is NOT enough -> push the wall")
        print(f"PUSH   : shoved wall aside to y={R['wall_y']:.2f}")
        print(f"RESCAN : {len(R['rescan'])} orbit views -> target now "
              f"{fa['n']} pts, bbox {np.round(fa['bbox'], 3).tolist()}, "
              f"GRASPABLE={fa['complete']}")
    else:
        print(f"DECIDE : viewpoint alone already sees the whole target -> "
              f"no push needed, GRASPABLE={fa['complete']}")

    data = mujoco.MjData(MODEL)
    _settle(data, R["scan"][0][0])                 # start cleanly at the first pose

    YELLOW, GREEN, CYAN = [1, .85, 0, .5], [.2, .9, .2, .45], [.1, .8, .9, .5]
    with mujoco.viewer.launch_passive(MODEL, data) as viewer:
        viewer.cam.distance = 1.0
        viewer.cam.lookat[:] = [0.21, -0.07, 0.06]
        viewer.cam.azimuth = 60                        # side-on so the wall's -y push is visible
        viewer.cam.elevation = -28
        scn = viewer.user_scn
        seen = {"wall": False, "target": False}        # gate the perceived boxes by what's been observed

        def redraw(marker=None, rgba=None):
            scn.ngeom = 0
            perception_boxes(scn, R["blind"]["wall_obb"] if seen["wall"] and R["blind"] else None,
                             R.get("target_obb") if seen["target"] else None)
            if marker is not None:
                _marker(scn, marker, rgba)

        def move_to(ctrl, marker=None, rgba=None, wall_lock=None, speed=0.008):
            for _ in interp_steps(data, ctrl, speed=speed, wall_lock=wall_lock):
                if not viewer.is_running():
                    raise SystemExit
                viewer.sync()
                time.sleep(0.002)
            redraw(marker, rgba)
            viewer.sync()
            time.sleep(0.1)

        bc = R["blind"]["center"] if R["blind"] else None
        try:
            for pose, *_ in R["scan"]:                             # OBSERVE (wall pinned)
                move_to(pose, wall_lock=0.0)
            if bc is not None:                                     # DETECT: show the perceived wall box
                seen["wall"] = True
                for _ in range(40):
                    redraw(bc, YELLOW); viewer.sync(); time.sleep(0.02)
                time.sleep(0.8)
            for pose, *_ in R["peek"]:                             # PEEK (wall pinned)
                move_to(pose, marker=bc, rgba=GREEN, wall_lock=0.0)
            time.sleep(0.6)
            if R["pushed"]:                                        # 05-style perceive-driven push
                seen["wall"] = False                              # wall being shoved aside -> drop its box
                approach, sweep_q = R["push_plan"]
                for q in approach:                                     # approach (Cartesian, NO wall contact)
                    move_to(q, marker=bc, rgba=GREEN, wall_lock=0.0)

                def vstep(pinned):                                # one force-adaptive viewer tick
                    for _ in range(SCALE):
                        mujoco.mj_step(MODEL, data)
                        if pinned:
                            data.qpos[WALL_SLIDE_Q] = 0.0; data.qvel[WALL_SLIDE_V] = 0.0
                    if not viewer.is_running():
                        raise SystemExit
                    redraw(bc, GREEN); viewer.sync(); time.sleep(0.001 * SCALE)
                    return felt_force(data)
                push_sweep(data, sweep_q, vstep, False, PUSH_STEP)     # force-adaptive shove (wall free)
                wy = float(data.qpos[WALL_SLIDE_Q])
                time.sleep(0.6)
                for pose, *_ in R["rescan"]:                       # RESCAN (wall pinned aside)
                    move_to(pose, marker=bc, rgba=CYAN, wall_lock=wy)
                seen["target"] = True                             # target now perceived -> show its box
            else:
                wy = 0.0
                seen["target"] = True                             # peek alone saw the whole target

            def step_fc(force):                                    # one tick, wall pinned, grip force
                data.qfrc_applied[GDOF] = force
                mujoco.mj_step(MODEL, data)
                data.qpos[WALL_SLIDE_Q] = wy; data.qvel[WALL_SLIDE_V] = 0.0

            def move_fc(arm5, force, speed=LIFT_SPEED):            # move arm holding the grip force (slow carry)
                cur = data.ctrl[:5].copy(); tgt = np.asarray(arm5[:5])
                n = max(int(np.abs(tgt - cur).max() / speed), 1)
                for i in range(1, n + 1):
                    data.ctrl[:5] = cur + (tgt - cur) * (i / n)
                    for _ in range(SCALE):
                        step_fc(force)
                    if not viewer.is_running():
                        raise SystemExit
                    redraw(None, CYAN); viewer.sync(); time.sleep(0.002)

            ob = R.get("target_obb")                               # 7. GRASP (target OBB drives the engage)
            if R["final_assess"]["complete"] and ob is not None:
                oc, oh, oR = ob                                    # perceived OBB
                th = np.abs(oR) @ oh                               # half-extents in WORLD axes
                engage = np.array([oc[0], oc[1] - th[1] - GRASP_GAP, oc[2] - 0.015])  # off the -y face so the
                #                            protruding finger pads stay clear until the jaw closes
                qd = grasp_ik(engage, STRADDLE)                       # RRT goal: jaw straddling at engage
                approach = _plan_approach(data.qpos[:5], qd[:5], wy, STRADDLE, GRASP_MARGINS)  # avoids the target
                for q in approach:                                    # approach (collision-free, NO target contact)
                    move_to([*q, STRADDLE], marker=bc, rgba=CYAN, wall_lock=wy, speed=GRASP_SPEED)
                MODEL.actuator_gainprm[GACT][0] = 0.0              # FORCE CONTROL: constant squeeze
                MODEL.actuator_biasprm[GACT][1] = 0.0
                for k in range(600 * SCALE):                       # close until box reaction balances
                    step_fc(GFC)
                    if not viewer.is_running():
                        raise SystemExit
                    if k % SCALE == 0:
                        redraw(None, CYAN); viewer.sync(); time.sleep(0.002)
                seed = data.qpos[:6].copy()                        # lift straight up (jaw + force held)
                for dz in (0.04, 0.10, 0.16, 0.22):
                    seed = grasp_ik(engage + np.array([0.0, 0.0, dz]), data.qpos[5], seed=seed)
                    move_fc(seed[:5], GFC)
                while viewer.is_running():                         # hold the lifted box
                    for _ in range(SCALE):
                        step_fc(GFC)
                    redraw(None, CYAN); viewer.sync(); time.sleep(0.005)
            else:                                                  # not graspable: just gaze
                move_to([0.0, -0.4, 0.0, 1.2, ROLL, GRIP], marker=bc, rgba=CYAN, wall_lock=wy)
                while viewer.is_running():
                    data.qpos[WALL_SLIDE_Q] = wy; data.qvel[WALL_SLIDE_V] = 0.0
                    redraw(bc, CYAN); viewer.sync(); time.sleep(0.05)
        except SystemExit:
            return


if __name__ == "__main__":
    main()
