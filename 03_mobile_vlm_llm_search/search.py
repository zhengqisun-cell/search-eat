"""Mobile 60-degree scanner that searches for a target hidden in a blind spot.

The robot can translate freely and spins its 60 deg cone to map the room into an
occupancy grid. The target starts in the blind spot behind the obstacle, so it is
invisible from the start point no matter how the robot turns -- the only way to
see it is to MOVE around the obstacle. The robot explores the occupancy frontier
(driving + map-based avoidance), and the moment the target enters its cone with a
clear line of sight, it homes in and picks it up.

    python search.py
"""

import time
from collections import deque

import mujoco
import mujoco.viewer
import numpy as np

EYE_Z = 0.3
N_RAYS = 41
HALF_FOV = np.deg2rad(30.0)       # 60 deg cone
VIEW_RANGE = 16.0
MAX_SPEED = 3.5
APPROACH_GAIN = 3.0
# differential drive: turn in place OR drive forward, never both. Camera faces
# the front (yaw), so the robot looks where it is about to go.
TURN_GAIN = 4.0
MAX_TURN = 2.5                    # rad/s in-place turn rate
TURN_DONE = np.radians(8.0)       # aim is good enough -> start driving
SCAN_RATE = 2.2                   # rad/s for the initial in-place 360 deg sweep
GRAB_DIST = 0.6
FOV_GROUP = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)

GRID_RES = 0.5
GRID_MAP = 9.0
GRID_N = int(round(2 * GRID_MAP / GRID_RES))

INFLATE = 2          # cells to grow walls/obstacle by when planning (clearance)
REACH = 0.6
STUCK_EPS = 0.08

SEEN_RGBA = np.array([0.85, 0.75, 0.20, 0.12])
LIVE_RGBA = np.array([0.95, 0.85, 0.15, 0.40])
FRONT_RGBA = np.array([0.30, 0.50, 1.00, 1.0])


def scan(model, data, origin, yaw):
    angles = yaw + np.linspace(-HALF_FOV, HALF_FOV, N_RAYS)
    pnt = np.array([origin[0], origin[1], EYE_Z])
    gid = np.array([-1], dtype=np.int32)
    depths = np.empty(N_RAYS)
    for k, a in enumerate(angles):
        d = mujoco.mj_ray(model, data, pnt, np.array([np.cos(a), np.sin(a), 0.0]),
                          FOV_GROUP, 1, -1, gid)
        depths[k] = VIEW_RANGE if (d < 0 or d > VIEW_RANGE) else d
    return angles, depths


def update_occ(free, occ, origin, angles, depths):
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


def los_clear(model, data, origin, pos):
    dx, dy = pos[0] - origin[0], pos[1] - origin[1]
    dist = np.hypot(dx, dy)
    if dist < 1e-6:
        return True
    gid = np.array([-1], dtype=np.int32)
    hit = mujoco.mj_ray(model, data, np.array([origin[0], origin[1], EYE_Z]),
                        np.array([dx / dist, dy / dist, 0.0]), FOV_GROUP, 1, -1, gid)
    return hit < 0 or hit >= dist - 0.25


def target_in_view(model, data, origin, yaw, tpos):
    """Target visible now: inside the 60 deg cone, in range, with clear sight."""
    dx, dy = tpos[0] - origin[0], tpos[1] - origin[1]
    dist = np.hypot(dx, dy)
    if dist > VIEW_RANGE:
        return False
    bearing = np.arctan2(dy, dx)
    if abs((bearing - yaw + np.pi) % (2 * np.pi) - np.pi) > HALF_FOV:
        return False
    return los_clear(model, data, origin, tpos)


def frontier_cells(free, occ):
    unknown = ~free & ~occ
    border = np.zeros_like(unknown)
    border[1:, :] |= unknown[:-1, :]
    border[:-1, :] |= unknown[1:, :]
    border[:, 1:] |= unknown[:, :-1]
    border[:, :-1] |= unknown[:, 1:]
    idx = np.argwhere(free & ~occ & border)
    if idx.size == 0:
        return np.empty((0, 2))
    return (idx + 0.5) * GRID_RES - GRID_MAP


def inflate(occ, r):
    """Grow the occupied region by r cells, so planned paths keep clear of walls
    (the robot can't strafe to dodge -- it drives straight between waypoints)."""
    out = occ.copy()
    for _ in range(r):
        s = out.copy()
        s[1:, :] |= out[:-1, :]
        s[:-1, :] |= out[1:, :]
        s[:, 1:] |= out[:, :-1]
        s[:, :-1] |= out[:, 1:]
        out = s
    return out


def _bfs(free, occ, robot_xy, goal_cell=None):
    walk = free & ~inflate(occ, INFLATE)
    sx = min(max(int((robot_xy[0] + GRID_MAP) / GRID_RES), 0), GRID_N - 1)
    sy = min(max(int((robot_xy[1] + GRID_MAP) / GRID_RES), 0), GRID_N - 1)
    if not walk[sx, sy]:
        wc = np.argwhere(walk)
        if len(wc) == 0:
            return None
        sx, sy = wc[int(np.argmin(np.hypot(*(wc - [sx, sy]).T)))]
    parent = {}
    visited = np.zeros((GRID_N, GRID_N), dtype=bool)
    visited[sx, sy] = True
    dq = deque([(sx, sy)])
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    border_unknown = None
    if goal_cell is None:
        unknown = ~free & ~occ
        border_unknown = np.zeros_like(unknown)
        border_unknown[1:, :] |= unknown[:-1, :]
        border_unknown[:-1, :] |= unknown[1:, :]
        border_unknown[:, 1:] |= unknown[:, :-1]
        border_unknown[:, :-1] |= unknown[:, 1:]
        border_unknown &= walk
    best, best_d = (sx, sy), 1e9
    goal = None
    while dq:
        x, y = dq.popleft()
        if goal_cell is None:
            if border_unknown[x, y]:
                goal = (x, y)
                break
        else:
            d = abs(x - goal_cell[0]) + abs(y - goal_cell[1])
            if d < best_d:
                best, best_d = (x, y), d
            if (x, y) == goal_cell:
                goal = (x, y)
                break
        for dx, dy in nbrs:
            nx, ny = x + dx, y + dy
            if (0 <= nx < GRID_N and 0 <= ny < GRID_N
                    and not visited[nx, ny] and walk[nx, ny]):
                visited[nx, ny] = True
                parent[(nx, ny)] = (x, y)
                dq.append((nx, ny))
    if goal is None:
        goal = best if goal_cell is not None else None
    if goal is None:
        return None
    cells = [goal]
    while cells[-1] != (sx, sy):
        cells.append(parent[cells[-1]])
    cells.reverse()
    return [(np.array(c) + 0.5) * GRID_RES - GRID_MAP for c in cells]


def plan_explore(free, occ, robot_xy):
    return _bfs(free, occ, robot_xy, goal_cell=None)


def plan_to(free, occ, robot_xy, goal_xy):
    gx = min(max(int((goal_xy[0] + GRID_MAP) / GRID_RES), 0), GRID_N - 1)
    gy = min(max(int((goal_xy[1] + GRID_MAP) / GRID_RES), 0), GRID_N - 1)
    return _bfs(free, occ, robot_xy, goal_cell=(gx, gy))


def draw_cone(viewer, origin, angles, depths, rgba):
    scn = viewer.user_scn
    for k in range(len(angles) - 1):
        if scn.ngeom >= scn.maxgeom:
            return
        r = min(depths[k], depths[k + 1])
        phi = 0.5 * (angles[k] + angles[k + 1])
        c, s = np.cos(phi), np.sin(phi)
        half_w = r * np.tan(0.5 * (angles[k + 1] - angles[k])) + 0.02
        size = np.array([r * 0.5, half_w, 0.004])
        pos = np.array([origin[0] + c * r * 0.5, origin[1] + s * r * 0.5, 0.05])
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


def draw_points(viewer, pts, rgba, size):
    scn = viewer.user_scn
    for cx, cy in pts:
        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([size, size, size]),
                            np.array([cx, cy, 0.4]), np.eye(3).flatten(), rgba)
        scn.ngeom += 1


def diff_drive(data, origin, yaw, waypoint, turning):
    """Two-wheel control toward one waypoint: first turn in place to aim at it,
    then drive straight -- and once driving, never turn again (no wobble). The
    caller flips `turning` back on only when it hands over a NEW waypoint.
    """
    if turning:
        direction = waypoint - origin
        herr = (np.arctan2(direction[1], direction[0]) - yaw + np.pi) \
            % (2 * np.pi) - np.pi
        if abs(herr) >= TURN_DONE:                             # still aiming
            data.ctrl[0] = data.ctrl[1] = 0.0
            data.ctrl[2] = float(np.clip(herr * TURN_GAIN, -MAX_TURN, MAX_TURN))
            return True
        turning = False                                        # aimed -> drive
    data.ctrl[2] = 0.0                                         # straight only
    speed = min(np.hypot(*(waypoint - origin)) * APPROACH_GAIN, MAX_SPEED)
    data.ctrl[0] = np.cos(yaw) * speed
    data.ctrl[1] = np.sin(yaw) * speed
    return False


def main():
    model = mujoco.MjModel.from_xml_path("search_scene.xml")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    target_pos = model.geom_pos[model.geom("target").id][:2].copy()

    free = np.zeros((GRID_N, GRID_N), dtype=bool)
    occ = np.zeros((GRID_N, GRID_N), dtype=bool)
    target_known = None        # set once the robot has actually seen it
    did_scan = False           # one full 360 sweep at the start, then just explore
    scan_accum = 0.0
    prev_yaw = float(data.qpos[2])
    waypoint = None
    stuck_pos = data.body("robot").xpos[:2].copy()
    stuck_t = 0.0
    found = False
    turning = True
    last_log = -1.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -89
        viewer.cam.distance = 22
        viewer.cam.lookat[:] = [0.0, 0.0, 0.0]

        while viewer.is_running():
            step_start = time.time()

            origin = data.body("robot").xpos[:2].copy()
            yaw = float(data.qpos[2])
            angles, depths = scan(model, data, origin, yaw)
            update_occ(free, occ, origin, angles, depths)

            if target_known is None and target_in_view(model, data, origin, yaw,
                                                        target_pos):
                target_known = target_pos.copy()
                turning = True             # aim at it once, then drive straight in
                print(f"[t={data.time:5.1f}s] TARGET SPOTTED at "
                      f"({target_known[0]:+.1f}, {target_known[1]:+.1f}) -- homing in")

            frontier_pts = []

            if found:
                data.ctrl[:] = 0.0

            elif (target_known is not None
                  and np.hypot(*(target_known - origin)) < GRAB_DIST):
                print(f"[t={data.time:5.1f}s] PICKED UP the target! It was in the "
                      f"blind spot behind the obstacle.")
                model.geom_rgba[model.geom("target").id] = [1.0, 1.0, 0.3, 1.0]
                found = True
                data.ctrl[:] = 0.0

            elif target_known is not None:
                # homing: turn-then-go along a planned route that keeps clear of
                # the obstacle, re-aiming at each waypoint
                if waypoint is None or np.hypot(*(waypoint - origin)) < REACH:
                    path = plan_to(free, occ, origin, target_known)
                    waypoint = (path[min(3, len(path) - 1)] if path
                                else target_known)
                    turning = True
                turning = diff_drive(data, origin, yaw, waypoint, turning)

            elif not did_scan:
                # one full 360 deg sweep at the start to map the surroundings
                data.ctrl[0] = data.ctrl[1] = 0.0
                data.ctrl[2] = SCAN_RATE
                scan_accum += abs((yaw - prev_yaw + np.pi) % (2 * np.pi) - np.pi)
                prev_yaw = yaw
                if scan_accum >= 2 * np.pi:
                    did_scan, waypoint, turning = True, None, True

            else:
                # explore: drive toward the nearest occlusion frontier. The cone
                # faces forward, so heading to a blind spot maps it on the way --
                # no need to stop and spin a full circle again.
                frontier_pts = frontier_cells(free, occ)
                stuck = False
                if data.time - stuck_t > 0.5:
                    stuck = np.hypot(*(origin - stuck_pos)) < STUCK_EPS
                    stuck_pos, stuck_t = origin.copy(), data.time
                if waypoint is None or np.hypot(*(waypoint - origin)) < REACH or stuck:
                    path = plan_explore(free, occ, origin)
                    waypoint = (path[min(3, len(path) - 1)] if path
                                else np.random.uniform(-7, 7, size=2))
                    turning = True                     # aim at the fresh waypoint
                turning = diff_drive(data, origin, yaw, waypoint, turning)

            scn = viewer.user_scn
            scn.ngeom = 0
            draw_tiles(viewer, free, SEEN_RGBA)
            draw_cone(viewer, origin, angles, depths, LIVE_RGBA)
            if len(frontier_pts):
                draw_points(viewer, frontier_pts, FRONT_RGBA, 0.10)

            if not found and data.time - last_log >= 1.0:
                state = "homing" if target_known is not None else "exploring"
                print(f"[t={data.time:5.1f}s] {state}  pos=({origin[0]:+.1f},"
                      f"{origin[1]:+.1f})  mapped {free.mean()*100:4.1f}%")
                last_log = data.time

            mujoco.mj_step(model, data)
            viewer.sync()
            dt = model.opt.timestep - (time.time() - step_start)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
