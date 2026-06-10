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
LIFT, ELBOW, ROLL, GRIP = -1.0, 0.5, 0.0, 0.5

# geom bookkeeping for collision tests
WID = MODEL.geom("wall").id
FID = MODEL.geom("floor").id
TID = MODEL.geom("target").id
WALL_SLIDE_Q = 6            # qpos index of the wall's slide joint
WALL_SLIDE_V = int(MODEL.jnt_dofadr[MODEL.joint("wall_slide").id])  # its dof index
_MARKERS = {MODEL.geom("cam_body").id, MODEL.geom("cam_lens").id}
ARM_IDS = set(range(MODEL.ngeom)) - {WID, FID, TID} - _MARKERS
ENV_IDS = {WID, TID}        # things the arm must not hit while observing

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
STRADDLE, GFC = 0.3, -1.5                          # jaw straddle angle; closing torque


def _finger(name):
    return next(g for g in range(MODEL.ngeom) if MODEL.geom_dataid[g] >= 0
                and MODEL.mesh(MODEL.geom_dataid[g]).name == name
                and MODEL.geom_contype[g] != 0)


FIXED, MOVING = _finger("wrist_roll_follower_so101_v1"), _finger("moving_jaw_so101_v1")


def _tip(d, g):
    """World position of a finger TIP (lowest-z fifth of its mesh)."""
    mid = MODEL.geom_dataid[g]
    v = (MODEL.mesh_vert[MODEL.mesh_vertadr[mid]:MODEL.mesh_vertadr[mid] + MODEL.mesh_vertnum[mid]]
         @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return v[v[:, 2] < np.percentile(v[:, 2], 20)].mean(0)


def ik_grasp(pos, grip, seed=(0, 0.4, 0.7, 0.7, 0, 0.0), iters=400, lam=0.08, w_rot=0.5):
    """IK so the FIXED fingertip reaches `pos` with the gripper squared to world
    (approach down, finger axis aligned to the box face)."""
    _IKD.qpos[:6] = seed; _IKD.qpos[5] = grip
    for _ in range(iters):
        mujoco.mj_forward(MODEL, _IKD)
        pp = _tip(_IKD, FIXED)
        ep = pos - pp
        R = _IKD.xmat[GB].reshape(3, 3)
        eo = 0.5 * (np.cross(R[:, 0], [1, 0, 0]) + np.cross(R[:, 1], [0, 1, 0])
                    + np.cross(R[:, 2], [0, 0, 1]))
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


def ik(target, seed=(0.0, 0.2, 0.6, 0.4, 0.0, 0.0), iters=200, lam=0.05):
    """Damped-least-squares IK for the gripper tip; returns 6 joint targets with
    the gripper closed into a pusher."""
    _IKD.qpos[:6] = seed
    for _ in range(iters):
        mujoco.mj_forward(MODEL, _IKD)
        err = target - _IKD.site_xpos[SID]
        if np.linalg.norm(err) < 5e-4:
            break
        jac = np.zeros((3, MODEL.nv))
        mujoco.mj_jacSite(MODEL, _IKD, jac, None, SID)
        J = jac[:, :6]
        _IKD.qpos[:6] = np.clip(
            _IKD.qpos[:6] + J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), err),
            JLO, JHI)
    q = _IKD.qpos[:6].copy()
    q[5] = 0.0
    return q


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
    bx0, bx1 = wx1 + 0.02, wx1 + 0.10
    behind = floor[(floor[:, 0] > bx0) & (floor[:, 0] < bx1)
                   & (np.abs(floor[:, 1] - cy) < WALL_HALF_Y)]
    return {"wall_top_x": wx1, "center": np.array([(bx0 + bx1) / 2, cy, 0.03]),
            "behind_floor_pts": len(behind), "wall_pts": len(struct),
            "wall_y": cy, "wall_y_extent": (float(struct[:, 1].min()), float(struct[:, 1].max())),
            "wall_height": float(struct[:, 2].max())}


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


def push_trajectory():
    """Tip waypoints that go to the wall's +y end and sweep across to -y."""
    return ([np.array([0.235, 0.20, 0.12]), np.array([0.235, 0.18, 0.07])]
            + [np.array([0.235, y, 0.07]) for y in np.linspace(0.16, -0.18, 16)])


def run_push(data):
    """Dynamically shove the wall aside; return the ctrl waypoints executed (for
    replay) and the final wall position."""
    wps = push_trajectory()
    q0 = ik(wps[0])
    # start kinematically at the first waypoint (above the wall's +y end, clear
    # of everything) so the push is deterministic, not dependent on prior pose
    data.qpos[:6] = q0
    data.qvel[:] = 0
    data.qpos[WALL_SLIDE_Q] = 0.0
    mujoco.mj_forward(MODEL, data)
    data.ctrl[:6] = q0
    frames = []
    for wp in wps:
        q = ik(wp)
        data.ctrl[:6] = q
        for _ in range(45):
            mujoco.mj_step(MODEL, data)
        frames.append(q.copy())
    return frames, float(data.qpos[WALL_SLIDE_Q])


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
    with mujoco.Renderer(MODEL, S.H, S.W) as r:
        for i, pan in enumerate(SCAN_PANS):                     # 1. OBSERVE
            pose = [pan, LIFT, ELBOW, PITCH_STEEP, ROLL, GRIP]
            p, c = _capture(data, r, opt, pose)
            scan_fr.append((np.array(pose), *add(p, c)))
            cloud = np.array([v[0] for v in voxels.values()])  # accumulated so far
            st = cloud[cloud[:, 2] > 0.05]                      # real-time obstacle tracking:
            if len(st) > 10:                                   # re-estimate wall y each sweep frame
                print(f"  scan {i+1}/{len(SCAN_PANS)}: obstacle tracked from {len(st):4d} "
                      f"cloud pts, y={np.median(st[:, 1]):+.3f}")

        blind = detect_blind(np.vstack([f[1] for f in scan_fr if len(f[1])]))  # 2. DETECT

        for pose in (aim_poses(data, blind["center"], r, opt) if blind else []):  # 3. PEEK
            p, c = _capture(data, r, opt, pose)
            peek_fr.append((np.array(pose), *add(p, c)))
        peek_assess = assess(voxels)                            # 4. ASSESS

        # DECIDE: only push if viewpoint alone couldn't make the target complete.
        # If a short wall already let the camera see the whole target, skip it.
        if peek_assess["complete"]:
            return {"scan": scan_fr, "blind": blind, "peek": peek_fr,
                    "peek_assess": peek_assess, "pushed": False,
                    "push": [], "wall_y": 0.0, "rescan": [],
                    "final_assess": peek_assess, "target_pts": _target_pts(voxels)}

        push_fr, wall_y = run_push(data)                        # 5. PUSH (needed)

        for pose, p, c in rescan_aim(data, wall_y, r, opt):     # 6. RESCAN (aimed)
            rescan_fr.append((np.array(pose), *add(p, c)))
        final_assess = assess(voxels)

    return {"scan": scan_fr, "blind": blind, "peek": peek_fr,
            "peek_assess": peek_assess, "pushed": True,
            "push": push_fr, "wall_y": wall_y,
            "rescan": rescan_fr, "final_assess": final_assess,
            "target_pts": _target_pts(voxels)}


def _marker(scn, center, rgba, size=0.03):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([size, size, size]), center.astype(float),
                        np.eye(3).flatten(), np.array(rgba, dtype=float))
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

    shown_p, shown_c = [], []
    YELLOW, GREEN, CYAN = [1, .85, 0, .5], [.2, .9, .2, .45], [.1, .8, .9, .5]
    with mujoco.viewer.launch_passive(MODEL, data) as viewer:
        viewer.cam.distance = 1.4
        viewer.cam.lookat[:] = [0.2, -0.05, 0.06]
        viewer.cam.elevation = -22
        scn = viewer.user_scn

        def redraw(marker=None, rgba=None):
            S._draw(scn, shown_p, shown_c)
            if marker is not None:
                _marker(scn, marker, rgba)

        def move_to(ctrl, pts=None, marker=None, rgba=None, wall_lock=None):
            for _ in interp_steps(data, ctrl, wall_lock=wall_lock):
                if not viewer.is_running():
                    raise SystemExit
                viewer.sync()
                time.sleep(0.002)
            if pts is not None and len(pts[0]):
                shown_p.extend(pts[0]); shown_c.extend(pts[1])
            redraw(marker, rgba)
            viewer.sync()
            time.sleep(0.1)

        bc = R["blind"]["center"] if R["blind"] else None
        try:
            for pose, np_, nc_ in R["scan"]:                       # OBSERVE (wall pinned)
                move_to(pose, (np_, nc_), wall_lock=0.0)
            if bc is not None:                                     # DETECT marker
                for _ in range(40):
                    redraw(bc, YELLOW); viewer.sync(); time.sleep(0.02)
                time.sleep(0.8)
            for pose, np_, nc_ in R["peek"]:                       # PEEK (wall pinned)
                move_to(pose, (np_, nc_), marker=bc, rgba=GREEN, wall_lock=0.0)
            time.sleep(0.6)
            if R["pushed"]:                                        # only push if needed
                move_to(R["push"][0], marker=bc, rgba=GREEN, wall_lock=0.0)
                for q in R["push"][1:]:                            # sweep (wall free)
                    move_to(q, marker=bc, rgba=GREEN)
                wy = float(data.qpos[WALL_SLIDE_Q])
                time.sleep(0.6)
                for pose, np_, nc_ in R["rescan"]:                 # RESCAN (wall pinned aside)
                    move_to(pose, (np_, nc_), marker=bc, rgba=CYAN, wall_lock=wy)
            else:
                wy = 0.0

            def step_fc(force):                                    # one tick, wall pinned, grip force
                data.qfrc_applied[GDOF] = force
                mujoco.mj_step(MODEL, data)
                data.qpos[WALL_SLIDE_Q] = wy; data.qvel[WALL_SLIDE_V] = 0.0

            def move_fc(arm5, force, speed=0.01):                  # move arm holding the grip force
                cur = data.ctrl[:5].copy(); tgt = np.asarray(arm5[:5])
                n = max(int(np.abs(tgt - cur).max() / speed), 1)
                for i in range(1, n + 1):
                    data.ctrl[:5] = cur + (tgt - cur) * (i / n)
                    for _ in range(SCALE):
                        step_fc(force)
                    if not viewer.is_running():
                        raise SystemExit
                    redraw(None, CYAN); viewer.sync(); time.sleep(0.002)

            tp = R.get("target_pts")                               # 7. GRASP the exposed target
            if R["final_assess"]["complete"] and tp is not None and len(tp) > 4:
                topf = tp[tp[:, 2] > tp[:, 2].max() - 0.01]        # top-face -> robust xy centre
                cx, cy = float(np.median(topf[:, 0])), float(np.median(topf[:, 1]))
                cz = float(tp[:, 2].max() - 0.025)                 # side-face mid height
                fx = cx - BH - 0.008                               # margin absorbs perception error
                move_to([*ik_grasp([fx, cy, cz + 0.06], STRADDLE)[:5], STRADDLE],
                        marker=bc, rgba=CYAN, wall_lock=wy)         # approach above
                move_to([*ik_grasp([fx, cy, cz], STRADDLE)[:5], STRADDLE],
                        marker=bc, rgba=CYAN, wall_lock=wy)         # descend onto the side face
                MODEL.actuator_gainprm[GACT][0] = 0.0              # FORCE CONTROL: constant squeeze
                MODEL.actuator_biasprm[GACT][1] = 0.0
                for k in range(600 * SCALE):                       # close until box reaction balances
                    step_fc(GFC)
                    if not viewer.is_running():
                        raise SystemExit
                    if k % SCALE == 0:
                        redraw(None, CYAN); viewer.sync(); time.sleep(0.002)
                seed = data.qpos[:6].copy()                        # lift + carry aside (force held)
                for wp in [(fx, cy, cz + 0.10), (fx, cy, cz + 0.24),
                           (fx - 0.10, cy - 0.12, cz + 0.24)]:
                    seed = ik_grasp(list(wp), data.qpos[5], seed=seed)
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
