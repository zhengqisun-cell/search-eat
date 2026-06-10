"""60-degree field-of-view scanner that rotates in place, driven by the point
cloud it is building -- not by compass bearing.

The robot is pinned at the origin with a single yaw hinge (it cannot translate)
and a 60 deg depth cone. It accumulates an occupancy map (free / occupied /
unknown) from each scan. It then turns toward the nearest *resolvable* occlusion
frontier -- an unexplained depth discontinuity whose hidden cell still has a
clear line of sight (so rotating the cone onto it will reveal it). Discontinuities
behind the obstacle have no clear sightline from this fixed point, so they are
never resolvable: the scan stops once only those remain.

    python scan.py
"""

import time
from collections import deque

import mujoco
import mujoco.viewer
import numpy as np

EYE_Z = 0.3
N_RAYS = 41                       # rays across the cone
HALF_FOV = np.deg2rad(30.0)       # 60 deg total field of view
VIEW_RANGE = 16.0
MAX_SPIN = 1.2                    # rad/s cap while slewing toward a frontier
FOV_GROUP = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)  # walls + obstacle

GRID_RES = 0.5
GRID_MAP = 9.0
GRID_N = int(round(2 * GRID_MAP / GRID_RES))

LIVE_RGBA = np.array([0.95, 0.85, 0.15, 0.45])  # current cone
SEEN_RGBA = np.array([0.85, 0.75, 0.20, 0.12])  # floor mapped so far
DONE_RGBA = np.array([0.20, 0.90, 0.40, 0.55])  # cone colour once complete
FRONT_RGBA = np.array([0.90, 0.20, 0.20, 1.0])  # unresolved depth discontinuities
OBST_RGBA = np.array([0.95, 0.15, 0.85, 1.0])   # the surface that blocks the view


def scan(model, data, origin, yaw):
    """Cast the 60 deg cone of rays around the current heading."""
    angles = yaw + np.linspace(-HALF_FOV, HALF_FOV, N_RAYS)
    pnt = np.array([origin[0], origin[1], EYE_Z])
    gid = np.array([-1], dtype=np.int32)
    depths = np.empty(N_RAYS)
    for k, a in enumerate(angles):
        vec = np.array([np.cos(a), np.sin(a), 0.0])
        d = mujoco.mj_ray(model, data, pnt, vec, FOV_GROUP, 1, -1, gid)
        depths[k] = VIEW_RANGE if (d < 0 or d > VIEW_RANGE) else d
    return angles, depths


def update_occ(free, occ, origin, angles, depths):
    """Fold the scan into the occupancy map: cells along a ray are FREE, the cell
    a ray stops on is OCCUPIED, untouched cells stay UNKNOWN."""
    rs = np.arange(0.0, VIEW_RANGE, GRID_RES)
    for a, depth in zip(angles, depths):
        rr = rs[rs < depth]
        if rr.size:
            ix = ((origin[0] + np.cos(a) * rr + GRID_MAP) / GRID_RES).astype(int)
            iy = ((origin[1] + np.sin(a) * rr + GRID_MAP) / GRID_RES).astype(int)
            ok = (ix >= 0) & (ix < GRID_N) & (iy >= 0) & (iy < GRID_N)
            free[ix[ok], iy[ok]] = True
        if depth < VIEW_RANGE - 1e-6:
            wx = int((origin[0] + np.cos(a) * depth + GRID_MAP) / GRID_RES)
            wy = int((origin[1] + np.sin(a) * depth + GRID_MAP) / GRID_RES)
            if 0 <= wx < GRID_N and 0 <= wy < GRID_N:
                occ[wx, wy] = True


def los_clear(model, data, origin, cx, cy):
    """Clear sightline from the robot to world point (cx, cy)?"""
    dx, dy = cx - origin[0], cy - origin[1]
    dist = np.hypot(dx, dy)
    if dist < 1e-6:
        return True
    gid = np.array([-1], dtype=np.int32)
    pnt = np.array([origin[0], origin[1], EYE_Z])
    hit = mujoco.mj_ray(model, data, pnt, np.array([dx / dist, dy / dist, 0.0]),
                        FOV_GROUP, 1, -1, gid)
    return hit < 0 or hit >= dist - 0.25


def open_frontiers(model, data, origin, free, occ):
    """Resolvable occlusion frontiers: UNKNOWN cells touching FREE space that the
    robot still has a clear sightline to (so turning the cone there reveals them).
    Cells hidden behind the obstacle fail the sightline test and are excluded."""
    unknown = ~free & ~occ
    nf = np.zeros_like(free)
    nf[1:, :] |= free[:-1, :]
    nf[:-1, :] |= free[1:, :]
    nf[:, 1:] |= free[:, :-1]
    nf[:, :-1] |= free[:, 1:]
    out = []
    for i, j in np.argwhere(unknown & nf):
        cx = (i + 0.5) * GRID_RES - GRID_MAP
        cy = (j + 0.5) * GRID_RES - GRID_MAP
        if np.hypot(cx - origin[0], cy - origin[1]) > VIEW_RANGE:
            continue
        if los_clear(model, data, origin, cx, cy):
            out.append((cx, cy))
    return out


def obstacle_cells(occ):
    """Cells of the surfaces that block the view, in world coords. The mapped
    walls form one big connected structure (room boundary); any *separate*
    occupied component is an obstacle standing inside the room.
    """
    nbr = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    lbl = -np.ones((GRID_N, GRID_N), dtype=int)
    comps = []
    cur = 0
    for i in range(GRID_N):
        for j in range(GRID_N):
            if occ[i, j] and lbl[i, j] < 0:
                q = deque([(i, j)])
                lbl[i, j] = cur
                cells = []
                while q:
                    x, y = q.popleft()
                    cells.append((x, y))
                    for dx, dy in nbr:
                        nx, ny = x + dx, y + dy
                        if (0 <= nx < GRID_N and 0 <= ny < GRID_N
                                and occ[nx, ny] and lbl[nx, ny] < 0):
                            lbl[nx, ny] = cur
                            q.append((nx, ny))
                comps.append(cells)
                cur += 1
    if not comps:
        return []
    boundary = max(range(len(comps)), key=lambda k: len(comps[k]))  # the walls
    return [((i + 0.5) * GRID_RES - GRID_MAP, (j + 0.5) * GRID_RES - GRID_MAP)
            for k in range(len(comps)) if k != boundary for i, j in comps[k]]


def draw_cone(viewer, origin, angles, depths, rgba, z):
    scn = viewer.user_scn
    for k in range(len(angles) - 1):
        if scn.ngeom >= scn.maxgeom:
            return
        r = min(depths[k], depths[k + 1])
        phi = 0.5 * (angles[k] + angles[k + 1])
        c, s = np.cos(phi), np.sin(phi)
        half_w = r * np.tan(0.5 * (angles[k + 1] - angles[k])) + 0.02
        size = np.array([r * 0.5, half_w, 0.004])
        pos = np.array([origin[0] + c * r * 0.5, origin[1] + s * r * 0.5, z])
        mat = np.array([c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0])
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX,
                            size, pos, mat, rgba)
        scn.ngeom += 1


def draw_tiles(viewer, free, rgba):
    scn = viewer.user_scn
    for i, j in np.argwhere(free):
        if scn.ngeom >= scn.maxgeom:
            return
        pos = np.array([(i + 0.5) * GRID_RES - GRID_MAP,
                        (j + 0.5) * GRID_RES - GRID_MAP, 0.015])
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX,
                            np.array([GRID_RES * 0.48, GRID_RES * 0.48, 0.003]),
                            pos, np.eye(3).flatten(), rgba)
        scn.ngeom += 1


def draw_points(viewer, pts, rgba, size=0.12):
    scn = viewer.user_scn
    for cx, cy in pts:
        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([size, size, size]),
                            np.array([cx, cy, 0.35]), np.eye(3).flatten(), rgba)
        scn.ngeom += 1


def main():
    model = mujoco.MjModel.from_xml_path("scan_scene.xml")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    free = np.zeros((GRID_N, GRID_N), dtype=bool)
    occ = np.zeros((GRID_N, GRID_N), dtype=bool)
    # group-2 box geoms (walls + obstacle); used only to recolour whichever the
    # robot identifies as the obstacle -- the identification itself is sensed
    boxes = [(i, model.geom_pos[i][:2].copy()) for i in range(model.ngeom)
             if model.geom_group[i] == 2
             and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX]
    last_log = -1.0
    done = False

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -89
        viewer.cam.distance = 22
        viewer.cam.lookat[:] = [0.0, 0.0, 0.0]

        while viewer.is_running():
            step_start = time.time()

            origin = data.body("robot").xpos[:2].copy()
            yaw = float(data.qpos[0])
            angles, depths = scan(model, data, origin, yaw)
            update_occ(free, occ, origin, angles, depths)
            frontiers = open_frontiers(model, data, origin, free, occ)

            # smart scan: turn toward the nearest unresolved discontinuity; stop
            # when the point cloud has no resolvable gaps left
            if not frontiers:
                data.ctrl[0] = 0.0
                if not done:
                    cells = np.array(obstacle_cells(occ))
                    if len(cells) and boxes:
                        cen = cells.mean(axis=0)
                        gid = min(boxes, key=lambda b: np.hypot(*(b[1] - cen)))[0]
                        model.geom_rgba[gid] = OBST_RGBA   # recolour the obstacle
                        print(f"[t={data.time:5.1f}s] SCAN COMPLETE -- "
                              f"{free.mean()*100:.1f}% of the floor mapped. The "
                              f"obstacle blocking the rest is recoloured magenta, "
                              f"around ({cen[0]:+.1f}, {cen[1]:+.1f}).")
                    done = True
            else:
                bearings = np.array([np.arctan2(cy - origin[1], cx - origin[0])
                                     for cx, cy in frontiers])
                err = (bearings - yaw + np.pi) % (2 * np.pi) - np.pi
                data.ctrl[0] = float(np.clip(err[np.argmin(np.abs(err))] * 3.0,
                                             -MAX_SPIN, MAX_SPIN))
                done = False

            scn = viewer.user_scn
            scn.ngeom = 0
            draw_tiles(viewer, free, SEEN_RGBA)
            draw_cone(viewer, origin, angles, depths,
                      DONE_RGBA if done else LIVE_RGBA, 0.05)
            draw_points(viewer, frontiers, FRONT_RGBA, 0.10)

            if not done and data.time - last_log >= 1.0:
                print(f"heading {np.degrees(yaw) % 360:5.1f} deg   "
                      f"{len(frontiers):3d} unresolved discontinuities   "
                      f"floor {free.mean()*100:4.1f}%")
                last_log = data.time

            mujoco.mj_step(model, data)
            viewer.sync()
            dt = model.opt.timestep - (time.time() - step_start)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
