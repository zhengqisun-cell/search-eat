"""Most basic environment scan with the SO-ARM101 wrist depth camera.

The arm sweeps its base (shoulder_pan) so the wrist camera pans across the scene;
each view's depth image is back-projected to a world-frame point cloud and
coloured from the RGB image, then voxel-accumulated. After the sweep, a viewer
opens showing the reconstructed point cloud (drawn as dots) over the scene.

This is the 3D analogue of the 2D rotating scanner: move the camera -> build a
map of what it sees.

    python scan_env.py
"""

import os

import mujoco
import numpy as np

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
MODEL = mujoco.MjModel.from_xml_path("scene.xml")
CAM = MODEL.camera("wrist_cam").id
H, W = 180, 240
VOX = 0.008                      # voxel size for downsampling (m)
# Conservative scan pose: lift/elbow raise the camera high and keep it pulled
# IN (cam x~0.14, not reaching out over the objects), so the wrist arcs above
# the objects -- verified collision-free across the whole pan sweep. The camera
# looks forward-and-down; shoulder_pan scans azimuth, wrist_flex scans pitch.
LIFT, ELBOW, ROLL, GRIP = -1.0, 0.5, 0.0, 0.5
PANS = np.linspace(-1.6, 1.6, 13)        # azimuth sweep (~±90 deg)
PITCHES = [1.0, 1.5]                      # wrist_flex: shallow (far) -> steep (near)


def back_project(data, rgb, depth):
    """Depth + RGB image -> (world points Nx3, colours Nx3 in 0..1)."""
    fovy = np.deg2rad(MODEL.cam_fovy[CAM])
    f = (H / 2) / np.tan(fovy / 2)
    cx, cy = (W - 1) / 2, (H - 1) / 2
    v, u = np.mgrid[0:H, 0:W]
    Xc = (u - cx) / f * depth
    Yc = -(v - cy) / f * depth
    Zc = -depth                                  # camera looks along -z
    pts_cam = np.stack([Xc, Yc, Zc], -1).reshape(-1, 3)
    R, t = data.cam_xmat[CAM].reshape(3, 3), data.cam_xpos[CAM]
    pts_world = pts_cam @ R.T + t
    cols = rgb.reshape(-1, 3) / 255.0
    return pts_world, cols, depth.reshape(-1)


def scan():
    """Rotate the arm over an azimuth x pitch grid, accumulating a coloured
    voxel point cloud from the wrist depth camera.

    Returns a list of frames; each frame is (ctrl_pose, new_pts, new_cols) where
    new_pts are the voxels *first seen* at that pose -- so a viewer can replay
    the sweep and grow the cloud pose by pose.
    """
    data = mujoco.MjData(MODEL)
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 0                    # hide the camera marker geoms
    voxels = {}                             # all voxels seen so far (dedupe)
    frames = []
    with mujoco.Renderer(MODEL, H, W) as r:
        for pan in PANS:
            for pitch in PITCHES:
                pose = [pan, LIFT, ELBOW, pitch, ROLL, GRIP]
                data.ctrl[:] = pose
                for _ in range(80):         # let the arm reach the pose
                    mujoco.mj_step(MODEL, data)
                mujoco.mj_forward(MODEL, data)
                r.disable_depth_rendering()
                r.update_scene(data, camera="wrist_cam", scene_option=opt)
                rgb = r.render()
                r.enable_depth_rendering()
                r.update_scene(data, camera="wrist_cam", scene_option=opt)
                depth = r.render()
                pts, cols, dv = back_project(data, rgb, depth)
                # keep the scanned workspace (drop far background and the arm)
                ok = ((dv > 0.05) & (dv < 1.2) & (pts[:, 2] > -0.01)
                      & (pts[:, 2] < 0.30) & (np.abs(pts[:, 1]) < 0.5)
                      & (pts[:, 0] > -0.4) & (pts[:, 0] < 0.6))
                new_p, new_c = [], []
                for p, c in zip(pts[ok], cols[ok]):
                    key = tuple((p / VOX).astype(int))
                    if key not in voxels:
                        voxels[key] = True
                        new_p.append(p); new_c.append(c)
                frames.append((np.array(pose),
                               np.array(new_p).reshape(-1, 3),
                               np.array(new_c).reshape(-1, 3)))
    return frames


def _draw(scn, pts, cols):
    scn.ngeom = 0
    size = np.array([0.004, 0.004, 0.004])
    eye = np.eye(3).flatten()
    for p, c in zip(pts, cols):
        if scn.ngeom >= scn.maxgeom:
            break
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            size, p, eye, np.array([*c, 1.0]))
        scn.ngeom += 1


def main():
    import time
    import mujoco.viewer

    frames = scan()
    total = sum(len(f[1]) for f in frames)
    print(f"scanned {len(frames)} views, {total} voxel points -- "
          f"replaying the sweep in the viewer...")

    data = mujoco.MjData(MODEL)
    data.ctrl[:] = frames[0][0]
    for _ in range(200):                    # settle at the first pose
        mujoco.mj_step(MODEL, data)

    shown_p, shown_c = [], []               # cloud grown so far
    with mujoco.viewer.launch_passive(MODEL, data) as viewer:
        viewer.cam.distance = 1.4
        viewer.cam.lookat[:] = [0.2, 0.0, 0.05]
        viewer.cam.elevation = -25
        scn = viewer.user_scn

        for pose, new_p, new_c in frames:
            data.ctrl[:] = pose
            for _ in range(60):             # arm rotates to this pose, live
                if not viewer.is_running():
                    return
                mujoco.mj_step(MODEL, data)
                viewer.sync()
                time.sleep(0.004)
            if len(new_p):                  # add this view's new points
                shown_p.extend(new_p); shown_c.extend(new_c)
                _draw(scn, shown_p, shown_c)
            viewer.sync()
            time.sleep(0.15)                # pause so you see each view land

        while viewer.is_running():          # hold the final cloud
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
