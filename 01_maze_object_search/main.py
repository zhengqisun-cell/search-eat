"""2D ball robot in MuJoCo: 360-degree vision with line-of-sight occlusion.

A wall sits between the robot and a yellow food ball. The robot's vision is
360 deg / unlimited range, but a ray-cast line-of-sight test means the wall can
*occlude* the food: when the food is hidden, the robot can't home in on it and
instead strafes sideways to peek around the obstacle until it reacquires sight,
then drives straight in and eats it.

The viewer camera is free: drag to orbit, right-drag to pan, scroll to zoom.

    python main.py
"""

import json
import time
from collections import deque

import mujoco
import mujoco.viewer
import numpy as np

EYE_Z = 0.3          # height of the line-of-sight ray (robot/food/wall centre)
MAX_SPEED = 4.0      # m/s cap
APPROACH_GAIN = 4.0  # ease off as the robot nears the food (P control)
FIELD = 7.0          # random-explore fallback samples within +/- FIELD metres

ENTER_NEAR = 3.0     # within this of a room, steer straight in (through curtain)
ENTER_DIST = 1.0     # within this of a room centre = inside, "checking" its contents
REACH = 0.6          # "arrived at the goal point" threshold (m)
EXPLORE_TIMEOUT = 5.0  # seconds before abandoning an exploration target
STUCK_EPS = 0.08     # min travel per 0.5 s before judged stuck against the wall
GRID_RES = 0.5       # occupancy-grid cell size (m)
GRID_MAP = 14.0      # occupancy grid spans +/-GRID_MAP (covers the arena)
GRID_N = int(round(2 * GRID_MAP / GRID_RES))
WALL_GROUP = 2       # solid: blocks vision and movement -> OCCUPIED in the grid
CURTAIN_GROUP = 4    # blocks vision but passable -> FREE in the grid
D_SAFE = 1.2         # depth below which the wall starts pushing the robot away
W_ATT = 1.0          # attraction-to-goal weight
W_REP = 2.5          # obstacle-repulsion weight

# target-point colours by behaviour state
COL_PURSUE = np.array([0.2, 1.0, 0.3, 1.0])   # green: approaching the chosen container
COL_GOTO = np.array([1.0, 0.55, 0.1, 1.0])    # orange: opening a container
COL_SEARCH = np.array([0.9, 0.2, 0.2, 1.0])   # red: exploring to find more containers
COL_FRONTIER = np.array([0.3, 0.5, 1.0, 1.0])  # blue: known/unknown frontier cells

N_RAYS = 120         # angular resolution of the visibility polygon
VIEW_RANGE = 30.0    # how far the painted field-of-view reaches (m)
# vision (radar / FOV / target line-of-sight) is blocked by walls AND curtains
FOV_GROUP = np.array([0, 0, 1, 0, 1, 0], dtype=np.uint8)
# recognising a container's class only needs to not be behind a solid wall --
# curtains hide contents, not the container itself
WALL_ONLY_GROUP = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)
FOV_RGBA = np.array([0.95, 0.85, 0.15, 0.22], dtype=np.float64)


def depth_scan(model, data, robot_xy):
    """360-degree depth radar: cast N_RAYS rays, return (angles, depths, hits).

    depth = distance to the first occluder (wall or curtain) along each bearing,
    or VIEW_RANGE if nothing blocks it. hits = the geom id struck (-1 if none),
    so callers can tell a solid wall from a passable curtain.
    """
    origin = np.array([robot_xy[0], robot_xy[1], EYE_Z])
    angles = np.linspace(0.0, 2.0 * np.pi, N_RAYS, endpoint=False)
    gid = np.array([-1], dtype=np.int32)
    depths = np.empty(N_RAYS)
    hits = np.full(N_RAYS, -1, dtype=int)
    for k, a in enumerate(angles):
        vec = np.array([np.cos(a), np.sin(a), 0.0])
        d = mujoco.mj_ray(model, data, origin, vec, FOV_GROUP, 1, -1, gid)
        if d < 0 or d > VIEW_RANGE:
            depths[k] = VIEW_RANGE
        else:
            depths[k] = d
            hits[k] = int(gid[0])
    return angles, depths, hits


def update_occupancy(model, free, occ, robot_xy, angles, depths, hits):
    """Fold this frame's depth scan into the occupancy grid (the vision memory).

    Cells a ray passes through become FREE. Where a ray stops: a solid wall cell
    becomes OCCUPIED, but a curtain cell becomes FREE -- it blocks vision yet the
    robot can walk through it. Cells never touched stay UNKNOWN.
    """
    rs = np.arange(0.0, VIEW_RANGE, GRID_RES)
    for a, depth, hid in zip(angles, depths, hits):
        rr = rs[rs < depth]
        if rr.size:
            ix = ((robot_xy[0] + np.cos(a) * rr + GRID_MAP) / GRID_RES).astype(int)
            iy = ((robot_xy[1] + np.sin(a) * rr + GRID_MAP) / GRID_RES).astype(int)
            ok = (ix >= 0) & (ix < GRID_N) & (iy >= 0) & (iy < GRID_N)
            free[ix[ok], iy[ok]] = True
        if depth < VIEW_RANGE - 1e-6:  # ray stopped on an occluder
            wx = int((robot_xy[0] + np.cos(a) * depth + GRID_MAP) / GRID_RES)
            wy = int((robot_xy[1] + np.sin(a) * depth + GRID_MAP) / GRID_RES)
            if 0 <= wx < GRID_N and 0 <= wy < GRID_N:
                if hid >= 0 and model.geom_group[hid] == CURTAIN_GROUP:
                    free[wx, wy] = True   # curtain: passable
                else:
                    occ[wx, wy] = True    # solid wall


def frontier_cells(free, occ):
    """Frontier = FREE cells bordering UNKNOWN cells -- the edge of the known map.

    These sit in already-seen free space, so they are reachable; the robot heads
    to the nearest one to push the boundary outward. (Contrast occlusion-edge
    frontiers, which can point at hidden pockets the robot can't actually get to.)
    """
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


def plan_path(free, occ, robot_xy):
    """BFS over the seen-free grid to the nearest *reachable* frontier.

    Distance is geodesic (along known free space), not straight-line, so the
    robot is routed through gaps in the wall instead of driving into one. Returns
    the path as world waypoints, or None if no frontier is reachable.
    """
    walk = free & ~occ
    unknown = ~free & ~occ
    border = np.zeros_like(unknown)
    border[1:, :] |= unknown[:-1, :]
    border[:-1, :] |= unknown[1:, :]
    border[:, 1:] |= unknown[:, :-1]
    border[:, :-1] |= unknown[:, 1:]
    frontier = walk & border
    if not frontier.any():
        return None

    sx = min(max(int((robot_xy[0] + GRID_MAP) / GRID_RES), 0), GRID_N - 1)
    sy = min(max(int((robot_xy[1] + GRID_MAP) / GRID_RES), 0), GRID_N - 1)
    if not walk[sx, sy]:  # snap start onto the nearest known-free cell
        wc = np.argwhere(walk)
        if len(wc) == 0:
            return None
        sx, sy = wc[int(np.argmin(np.hypot(*(wc - [sx, sy]).T)))]

    parent = {}
    visited = np.zeros((GRID_N, GRID_N), dtype=bool)
    visited[sx, sy] = True
    dq = deque([(sx, sy)])
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 4-connected: never cut a wall corner
    goal = None
    while dq:
        x, y = dq.popleft()
        if frontier[x, y]:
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
        return None

    cells = [goal]
    while cells[-1] != (sx, sy):
        cells.append(parent[cells[-1]])
    cells.reverse()
    return [(np.array(c) + 0.5) * GRID_RES - GRID_MAP for c in cells]


def plan_to(free, occ, robot_xy, goal_xy):
    """BFS over seen-free space toward a specific point (a container), returning
    world waypoints to the reachable free cell closest to it."""
    walk = free & ~occ
    sx = min(max(int((robot_xy[0] + GRID_MAP) / GRID_RES), 0), GRID_N - 1)
    sy = min(max(int((robot_xy[1] + GRID_MAP) / GRID_RES), 0), GRID_N - 1)
    if not walk[sx, sy]:
        wc = np.argwhere(walk)
        if len(wc) == 0:
            return None
        sx, sy = wc[int(np.argmin(np.hypot(*(wc - [sx, sy]).T)))]
    gx = min(max(int((goal_xy[0] + GRID_MAP) / GRID_RES), 0), GRID_N - 1)
    gy = min(max(int((goal_xy[1] + GRID_MAP) / GRID_RES), 0), GRID_N - 1)

    parent = {}
    visited = np.zeros((GRID_N, GRID_N), dtype=bool)
    visited[sx, sy] = True
    dq = deque([(sx, sy)])
    best, best_d = (sx, sy), abs(sx - gx) + abs(sy - gy)
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    while dq:
        x, y = dq.popleft()
        d = abs(x - gx) + abs(y - gy)
        if d < best_d:
            best, best_d = (x, y), d
        if (x, y) == (gx, gy):
            break
        for dx, dy in nbrs:
            nx, ny = x + dx, y + dy
            if (0 <= nx < GRID_N and 0 <= ny < GRID_N
                    and not visited[nx, ny] and walk[nx, ny]):
                visited[nx, ny] = True
                parent[(nx, ny)] = (x, y)
                dq.append((nx, ny))
    cells = [best]
    while cells[-1] != (sx, sy):
        cells.append(parent[cells[-1]])
    cells.reverse()
    return [(np.array(c) + 0.5) * GRID_RES - GRID_MAP for c in cells]


def load_containers(model):
    """Named 'obj_<class>' geoms = semantic containers (class, world pos)."""
    out = []
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
        if name and name.startswith("obj_"):
            out.append({"cls": name[4:], "pos": model.geom_pos[i][:2].copy()})
    return out


def load_priors(path="priors.json"):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def prior_of(priors, target, cls):
    """P(target is in/at this container class) from the LLM-derived knowledge."""
    return priors.get(target, {}).get(cls, priors.get("_default", 0.1))


def has_los(model, data, robot_xy, pos, mask):
    """Is `pos` in unobstructed line of sight, given a geom-group ray mask?

    mask=WALL_ONLY_GROUP recognises a container's class (curtains don't hide it);
    mask=FOV_GROUP checks contents (curtains hide them until you step inside).
    """
    d = np.array([pos[0] - robot_xy[0], pos[1] - robot_xy[1], 0.0])
    dist = np.linalg.norm(d)
    if dist < 1e-9:
        return True
    gid = np.array([-1], dtype=np.int32)
    pnt = np.array([robot_xy[0], robot_xy[1], EYE_Z])
    hit = mujoco.mj_ray(model, data, pnt, d / dist, mask, 1, -1, gid)
    return hit < 0 or hit >= dist - 0.3


def steer(robot_xy, goal, angles, depths):
    """Reactive steering from the depth scan: attraction to the goal plus a
    repulsion from every ray closer than D_SAFE. Returns a unit direction.

    Purely local -- it only uses what the radar sees right now, no global map.
    """
    to_goal = goal - robot_xy
    n = np.hypot(to_goal[0], to_goal[1])
    att = to_goal / n if n > 1e-9 else np.zeros(2)
    near = depths < D_SAFE
    if near.any():
        mag = ((D_SAFE - depths[near]) / D_SAFE) ** 2  # stronger the closer it is
        ux, uy = np.cos(angles[near]), np.sin(angles[near])
        rep = -np.array([np.sum(ux * mag), np.sum(uy * mag)])  # away from walls
    else:
        rep = np.zeros(2)
    v = att * W_ATT + rep * W_REP
    nn = np.hypot(v[0], v[1])
    return v / nn if nn > 1e-9 else att


def draw_fov(viewer, robot_xy, angles, depths):
    """Paint the visible floor area yellow from a depth scan, so the wall casts a
    clear unpainted shadow behind it."""
    scn = viewer.user_scn
    half_ang = np.pi / N_RAYS
    half_w = np.tan(half_ang)
    n = 0
    for k in range(N_RAYS):
        if n >= scn.maxgeom:
            break
        r = min(depths[k], depths[(k + 1) % N_RAYS])
        phi = angles[k] + half_ang
        c, s = np.cos(phi), np.sin(phi)
        size = np.array([r * 0.5, r * half_w, 0.001])
        pos = np.array([robot_xy[0] + c * r * 0.5,
                        robot_xy[1] + s * r * 0.5, 0.02])
        mat = np.array([c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0])
        mujoco.mjv_initGeom(scn.geoms[n], mujoco.mjtGeom.mjGEOM_BOX,
                            size, pos, mat, FOV_RGBA)
        n += 1
    scn.ngeom = n


def draw_points(viewer, points, rgba, size):
    """Append a small sphere for each point (used to show frontier candidates)."""
    scn = viewer.user_scn
    for p in points:
        i = scn.ngeom
        if i + 1 > scn.maxgeom:
            return
        mujoco.mjv_initGeom(scn.geoms[i], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([size, size, size]),
                            np.array([p[0], p[1], 0.3]),
                            np.eye(3).flatten(), rgba)
        scn.ngeom = i + 1


def draw_target(viewer, robot_xy, target_xy, rgba):
    """Mark where the robot is steering this instant: a line to the target point
    plus a sphere on it. Colour encodes the behaviour state."""
    scn = viewer.user_scn
    i = scn.ngeom
    if i + 2 > scn.maxgeom:
        return
    p_robot = np.array([robot_xy[0], robot_xy[1], 0.35])
    p_target = np.array([target_xy[0], target_xy[1], 0.35])

    mujoco.mjv_initGeom(scn.geoms[i], mujoco.mjtGeom.mjGEOM_LINE,
                        np.zeros(3), np.zeros(3), np.zeros(9), rgba)
    mujoco.mjv_connector(scn.geoms[i], mujoco.mjtGeom.mjGEOM_LINE,
                         4.0, p_robot, p_target)
    i += 1
    mujoco.mjv_initGeom(scn.geoms[i], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.13, 0.13, 0.13]), p_target,
                        np.eye(3).flatten(), rgba)
    scn.ngeom = i + 1


def draw_label(viewer, pos, text, rgba):
    """Floating text label at a world position (target banner / container names)."""
    scn = viewer.user_scn
    i = scn.ngeom
    if i + 1 > scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[i], mujoco.mjtGeom.mjGEOM_LABEL,
                        np.array([0.5, 0.5, 0.5]),
                        np.asarray(pos, dtype=float),
                        np.eye(3).flatten(), np.asarray(rgba, dtype=float))
    scn.geoms[i].label = text[:99]
    scn.ngeom = i + 1


def main():
    rng = np.random.default_rng()
    model = mujoco.MjModel.from_xml_path("scene.xml")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)  # populate geom positions before first ray-cast

    containers = load_containers(model)
    priors = load_priors()
    classes = [c["cls"] for c in containers]
    targets = [k for k, v in priors.items() if isinstance(v, dict)]  # cycle these
    food_gid = model.geom("food").id
    target_colour = {"ice cream": [0.95, 0.85, 0.15, 1.0],
                     "remote": [0.55, 0.55, 0.60, 1.0],
                     "plate": [0.92, 0.92, 0.95, 1.0]}
    # filler items each container holds (never the target) -- just to populate it
    decoys = {"fridge": ["milk", "eggs"], "tv_stand": ["dvd", "cable"],
              "cabinet": ["cup", "bowl"]}

    def new_episode(ep):
        # rotate the task target; hide it in a RANDOM container so the order the
        # robot enters rooms is driven by the prior, not the true location
        target = targets[ep % len(targets)]
        true_cls = rng.choice(classes)
        contents = {c: list(decoys.get(c, [])) for c in classes}
        contents[true_cls].append(target)        # the target sits among the fillers
        data.mocap_pos[0][:2] = next(c["pos"] for c in containers
                                     if c["cls"] == true_cls)
        model.geom_rgba[food_gid] = target_colour.get(target, [0.95, 0.85, 0.15, 1.0])
        ranked = ", ".join(f"{c}={prior_of(priors, target, c):.2f}" for c in classes)
        print(f"\n=== episode {ep}: find the {target!r}  (priors: {ranked}) ===")
        return target, contents

    episode = 1
    target, contents = new_episode(episode)
    last_log = -1.0
    prev_state = None
    prev_mode = None
    known = {}                # discovered containers: cls -> world pos (persists)
    checked = set()           # containers opened-and-empty this episode
    room_memory = {}          # rooms entered before: cls -> items seen inside
    last_report = None        # last printed perception snapshot
    explore_target = None     # current nav waypoint (approach or explore)
    explore_deadline = 0.0
    free = np.zeros((GRID_N, GRID_N), dtype=bool)  # vision memory: seen-free cells
    occ = np.zeros((GRID_N, GRID_N), dtype=bool)   # vision memory: seen-wall cells
    stuck_pos = data.body("robot").xpos[:2].copy()
    stuck_t = 0.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # free, mouse-controllable camera, starting from a near-top view
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -80
        viewer.cam.distance = 34
        viewer.cam.lookat[:] = [0.0, 0.0, 0.0]
        viewer.opt.geomgroup[3] = 1   # show container markers (group 3)
        viewer.opt.geomgroup[4] = 1   # show the curtains (group 4)

        while viewer.is_running():
            step_start = time.time()

            robot_xy = data.body("robot").xpos[:2].copy()
            angles, depths, hits = depth_scan(model, data, robot_xy)
            update_occupancy(model, free, occ, robot_xy, angles, depths, hits)
            # avoidance must ignore passable curtains: only solid walls push back
            avoid_depths = depths.copy()
            for k, h in enumerate(hits):
                if h >= 0 and model.geom_group[h] == CURTAIN_GROUP:
                    avoid_depths[k] = VIEW_RANGE

            # perception: recognise a container's class when it isn't behind a
            # solid wall (curtains hide the contents, not the container itself)
            vis_rooms = []
            inside = None
            for c in containers:
                if (np.hypot(*(c["pos"] - robot_xy)) < VIEW_RANGE
                        and has_los(model, data, robot_xy, c["pos"], WALL_ONLY_GROUP)):
                    vis_rooms.append(c["cls"])
                    if c["cls"] not in known:
                        known[c["cls"]] = c["pos"]
                        print(f"[t={data.time:5.1f}s] sees a {c['cls']} "
                              f"(prior {prior_of(priors, target, c['cls']):.2f})")
                # inside the room (past the curtain) -> its contents are visible
                if (np.hypot(*(c["pos"] - robot_xy)) < 4.0
                        and has_los(model, data, robot_xy, c["pos"], FOV_GROUP)):
                    inside = c["cls"]
                    room_memory[c["cls"]] = list(contents[c["cls"]])

            # real-time perception report: what the robot sees NOW vs recalls
            report = (inside, tuple(sorted(vis_rooms)),
                      tuple((k, tuple(v)) for k, v in sorted(room_memory.items())))
            if report != last_report:
                parts = []
                if inside:
                    items = ", ".join(it + ("*" if it == target else "")
                                      for it in contents[inside])
                    parts.append(f"INSIDE {inside} -> {{{items}}}")
                parts.append("rooms in view: " + (", ".join(sorted(vis_rooms)) or "-"))
                recalled = {k: v for k, v in room_memory.items() if k != inside}
                if recalled:
                    parts.append("MEMORY (looked inside): " + "; ".join(
                        f"{k}{{{', '.join(v)}}}" for k, v in sorted(recalled.items())))
                print(f"[t={data.time:5.1f}s] SEE " + "  |  ".join(parts))
                last_report = report

            target_xy = None
            target_col = None
            frontier_pts = []
            mode = None          # "approach" | "grab" | "explore" | None (standing)
            nav_goal = None      # where to head when approaching/grabbing

            # found-by-perception: the target is hidden until the robot is inside
            # the room holding it (then line of sight to it is clear). This fires
            # the instant it sees the target -- even a room it only wandered into.
            food_xy = data.mocap_pos[0][:2].copy()
            target_seen = (np.hypot(*(food_xy - robot_xy)) < 4.0
                           and has_los(model, data, robot_xy, food_xy, FOV_GROUP))

            known_unchecked = [c for c in known if c not in checked]
            unseen = [c for c in priors.get(target, {}) if c not in known]
            best_known = max((prior_of(priors, target, c) for c in known_unchecked),
                             default=-1.0)
            best_unseen = max((prior_of(priors, target, c) for c in unseen),
                              default=-1.0)

            if target_seen:
                # grab it, wherever we happened to spot it
                if np.hypot(*(food_xy - robot_xy)) < ENTER_DIST:
                    print(f"[t={data.time:5.1f}s] picked up the {target}!  "
                          f"(episode {episode})")
                    episode += 1
                    checked = set()
                    target, contents = new_episode(episode)
                    data.ctrl[:] = 0.0
                    state = "found"
                    target_xy, target_col = food_xy, COL_GOTO
                else:
                    mode, nav_goal = "grab", food_xy
                    state = "grab"
                    target_col = COL_GOTO
            elif known_unchecked and best_known >= best_unseen:
                # pure-prior choice among what we know: most likely container first
                chosen = max(known_unchecked,
                             key=lambda cls: prior_of(priors, target, cls))
                goal_pos = known[chosen]
                if np.hypot(*(goal_pos - robot_xy)) < ENTER_DIST:
                    # inside the chosen room but the target wasn't seen -> empty
                    print(f"[t={data.time:5.1f}s] checked {chosen} -> not here")
                    checked.add(chosen)
                    data.ctrl[:] = 0.0
                    state = "empty"
                    target_xy, target_col = goal_pos, COL_GOTO
                else:
                    mode, nav_goal = "approach", goal_pos
                    state = f"approach:{chosen}"
                    target_col = COL_PURSUE
            else:
                mode = "explore"          # no known container left -> go find more
                state = "explore"
                target_col = COL_SEARCH
                frontier_pts = frontier_cells(free, occ)

            if mode is not None:
                reached = (explore_target is not None
                           and np.hypot(*(explore_target - robot_xy)) < REACH)
                timed_out = data.time > explore_deadline
                stuck = False
                if data.time - stuck_t > 0.5:
                    stuck = np.hypot(*(robot_xy - stuck_pos)) < STUCK_EPS
                    stuck_pos = robot_xy.copy()
                    stuck_t = data.time
                if (explore_target is None or reached or timed_out or stuck
                        or mode != prev_mode):
                    if mode in ("approach", "grab"):
                        path = plan_to(free, occ, robot_xy, nav_goal)
                        explore_target = (path[min(3, len(path) - 1)] if path
                                          else nav_goal)
                    else:  # explore
                        path = plan_path(free, occ, robot_xy)
                        if path and len(path) > 4:
                            explore_target = path[3]          # frontier is far: follow path
                        elif path:
                            # frontier is close: aim *past* it so we cross the
                            # unknown boundary (curtain / corner) instead of stalling
                            tip = np.asarray(path[-1], dtype=float)
                            ref = np.asarray(path[-2], dtype=float) if len(path) >= 2 \
                                else robot_xy
                            step = tip - ref
                            nrm = np.hypot(step[0], step[1])
                            step = step / nrm if nrm > 1e-9 else tip - robot_xy
                            explore_target = tip + step * 1.5
                        else:
                            explore_target = rng.uniform(-FIELD, FIELD, size=2)
                    explore_deadline = data.time + EXPLORE_TIMEOUT
                    stuck_pos = robot_xy.copy()
                    stuck_t = data.time
                goal = explore_target
                # once near the room/target, head straight in (curtain is passable
                # and the room interior is still unknown to BFS)
                if mode in ("approach", "grab") and \
                        np.hypot(*(nav_goal - robot_xy)) < ENTER_NEAR:
                    goal = nav_goal
                direction = steer(robot_xy, goal, angles, avoid_depths)
                speed = min(np.hypot(*(goal - robot_xy)) * APPROACH_GAIN, MAX_SPEED)
                data.ctrl[:] = direction * speed
                target_xy = nav_goal if mode in ("approach", "grab") else goal
            prev_mode = mode

            if state != prev_state:
                print(f"[t={data.time:5.1f}s] state -> {state}")
                prev_state = state

            draw_fov(viewer, robot_xy, angles, depths)
            if len(frontier_pts):
                draw_points(viewer, frontier_pts, COL_FRONTIER, 0.12)
            if target_xy is not None:
                draw_target(viewer, robot_xy, target_xy, target_col)
            draw_label(viewer, [robot_xy[0], robot_xy[1], 1.6],
                       f"LOOKING FOR: {target}", target_colour.get(target, [1, 1, 1, 1]))
            # each room: class header + every item it holds (target item highlighted)
            for c in containers:
                cx, cy = c["pos"]
                draw_label(viewer, [cx, cy + 1.3, 0.6], c["cls"].upper(),
                           [0.75, 0.85, 1.0, 1.0])
                for j, item in enumerate(contents[c["cls"]]):
                    col = target_colour.get(item, [1, 1, 1, 1]) if item == target \
                        else [0.8, 0.8, 0.8, 1.0]
                    draw_label(viewer, [cx, cy + 0.5 - 0.6 * j, 0.6], item, col)

            mujoco.mj_step(model, data)
            viewer.sync()

            dt = model.opt.timestep - (time.time() - step_start)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
