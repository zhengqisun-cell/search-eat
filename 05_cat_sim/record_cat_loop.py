"""Record a ~20s third-person GIF of the cat_loop perceive-and-push loop, WITH the
on-screen overlays drawn into the offscreen frames:
  * green  LINEBOX = the object AABB the agent currently perceives (visible top slab),
  * blue   LINEBOX = the guessed hidden volume below it,
  * yellow cone    = the wrist camera's view frustum (4 edges + translucent far plane).

    python record_cat_loop.py        # writes results/cat_loop.gif
"""
import os
import random

import numpy as np
import mujoco
from PIL import Image

import cat_loop as C

M = C.M
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
HH, WW = 480, 640
FPS = 20
N_FRAMES = FPS * 20                 # 20 seconds
CAPTURE_EVERY = 6                   # control-steps between captured frames


def add_overlays(scn, data):
    """Append the perceived-AABB boxes + wrist-cam frustum to an already-updated
    offscreen scene (mirrors cat_loop.draw_overlays but APPENDS instead of clearing)."""
    seen = C._last_seen_bbox[0]
    if C.SHOW_PERCEIVED_OBB and seen is not None and scn.ngeom < scn.maxgeom:
        centre, half, R = seen
        half_seen = half.copy().astype(np.float64)
        half_seen[2] = max(float(half_seen[2]), 0.001)
        mat_flat = R.astype(np.float64).flatten()
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], type=int(mujoco.mjtGeom.mjGEOM_LINEBOX),
                            size=half_seen, pos=centre.astype(np.float64), mat=mat_flat,
                            rgba=np.asarray(C.OBB_SEEN_RGBA, dtype=np.float32))
        scn.ngeom += 1
        z_bot = float(centre[2] - half[2])
        if z_bot - C.PLAT_TOP > 0.001 and scn.ngeom < scn.maxgeom:
            gh = np.array([half[0], half[1], (z_bot - C.PLAT_TOP) / 2.0], dtype=np.float64)
            gc = np.array([centre[0], centre[1], (C.PLAT_TOP + z_bot) / 2.0], dtype=np.float64)
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], type=int(mujoco.mjtGeom.mjGEOM_LINEBOX),
                                size=gh, pos=gc, mat=mat_flat,
                                rgba=np.asarray(C.OBB_GUESS_RGBA, dtype=np.float32))
            scn.ngeom += 1
    if C.SHOW_CAM_FRUSTUM:
        cam_id = M.camera("wrist_cam").id
        cam_pos = data.cam_xpos[cam_id].copy()
        cam_mat = data.cam_xmat[cam_id].reshape(3, 3).copy()
        fovy = float(M.cam_fovy[cam_id]); aspect = C.PERCEIVE_HW[1] / C.PERCEIVE_HW[0]
        ty = C.FRUSTUM_FAR * np.tan(np.deg2rad(fovy) / 2.0); tx = ty * aspect
        corners = np.array([[+tx, +ty, -C.FRUSTUM_FAR], [-tx, +ty, -C.FRUSTUM_FAR],
                            [-tx, -ty, -C.FRUSTUM_FAR], [+tx, -ty, -C.FRUSTUM_FAR]])
        cw = cam_pos + corners @ cam_mat.T
        for c in cw:
            if scn.ngeom >= scn.maxgeom:
                break
            mujoco.mjv_connector(scn.geoms[scn.ngeom], int(mujoco.mjtGeom.mjGEOM_LINE), 2.0, cam_pos, c)
            scn.geoms[scn.ngeom].rgba = np.asarray(C.FRUSTUM_EDGE_RGBA, dtype=np.float32)
            scn.ngeom += 1
        if scn.ngeom < scn.maxgeom:
            fc = cam_pos + cam_mat @ np.array([0, 0, -C.FRUSTUM_FAR])
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], type=int(mujoco.mjtGeom.mjGEOM_PLANE),
                                size=np.array([tx, ty, 0.005], dtype=np.float64), pos=fc,
                                mat=cam_mat.flatten(), rgba=np.asarray(C.FRUSTUM_FACE_RGBA, dtype=np.float32))
            scn.ngeom += 1


def main():
    data = mujoco.MjData(M); rng = random.Random(0)
    mujoco.mj_forward(M, data); data.ctrl[:6] = C.HOME
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.23, 0.0, 0.06]; cam.distance = 0.62; cam.azimuth = 125; cam.elevation = -22
    opt = mujoco.MjvOption()
    frames = []
    with mujoco.Renderer(M, HH, WW) as r:
        cnt = [0]

        def step():
            for _ in range(C.SCALE):
                mujoco.mj_step(M, data)
            cnt[0] += 1
            if cnt[0] % CAPTURE_EVERY == 0 and len(frames) < N_FRAMES:
                r.update_scene(data, camera=cam, scene_option=opt)
                add_overlays(r.scene, data)
                frames.append(r.render().copy())
            return C.felt_force(data)

        C.move([C.HOME], 30, data, step)
        while len(frames) < N_FRAMES:
            C.run_cycle(data, rng, step)
            t0 = data.time
            while data.time - t0 < 1.2 and len(frames) < N_FRAMES:
                step()

    path = os.path.join(OUT, "cat_loop.gif")
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / FPS), loop=0)
    print(f"wrote {path} ({len(frames)} frames, {len(frames) / FPS:.1f}s)")


if __name__ == "__main__":
    main()
