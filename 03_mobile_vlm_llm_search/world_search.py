"""Semantic, world-understanding layer on top of the mobile diff-drive search.

The robot is told "find the <colour> target" and carries one piece of memory:
"a target of some colour is more likely to be near an obstacle of the same
colour". After its opening scan, if the target is not yet in view, it ranks the
obstacles it has mapped and heads for the blind spot behind the obstacle whose
colour matches the target -- regardless of how close the other obstacle is.

Two pieces are pluggable so a VLM / LLM can replace the built-in stubs:
  - perceive_obstacles(...)  : obstacle classes/colours from the scene
                               (stub: read the sim; real: VLM on the camera image)
  - rank_obstacles(...)      : which blind spot to search first
                               (stub: colour-match rule; real: LLM reasoning)

This file holds those pieces + verification; the control loop is wired in next.
"""

from collections import deque

import mujoco
import numpy as np

import search as base   # reuse scan / occupancy / planning / diff-drive helpers

GRID_N, GRID_RES, GRID_MAP = base.GRID_N, base.GRID_RES, base.GRID_MAP

# the robot's base memory (commonsense; could later be LLM-authored / expanded)
MEMORY = ("Objects are usually found near related furniture: a remote control near "
          "a TV stand, ice cream in a fridge, a plate in a cabinet.")

# stub commonsense (what the LLM does for real): target -> furniture it is near
STUB_KNOWLEDGE = {"remote": "tv_stand", "ice cream": "fridge", "plate": "cabinet"}

# named colour palette for classifying an obstacle's colour from its RGB
PALETTE = {
    "red":    (0.85, 0.20, 0.20),
    "orange": (0.85, 0.45, 0.20),
    "yellow": (0.90, 0.85, 0.20),
    "green":  (0.20, 0.85, 0.35),
    "cyan":   (0.45, 0.80, 0.85),
    "blue":   (0.20, 0.45, 0.90),
    "purple": (0.55, 0.30, 0.70),
    "brown":  (0.50, 0.32, 0.16),
}

# distinct obstacle colours stand in for object classes the robot recognises
OBJECT_BY_COLOUR = {"cyan": "fridge", "brown": "tv_stand"}


def colour_name(rgb):
    """Nearest named colour to an RGB triple."""
    rgb = np.asarray(rgb[:3], dtype=float)
    return min(PALETTE, key=lambda k: float(np.linalg.norm(np.asarray(PALETTE[k]) - rgb)))


CHROMA_MIN = 0.25    # min colour saturation to count as a coloured obstacle


def occupied_blobs(occ):
    """All occupied connected components as {cells, centroid} (walls included --
    they are separated from coloured obstacles later, by colour saturation)."""
    nbr = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    lbl = -np.ones((GRID_N, GRID_N), dtype=int)
    out = []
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
                pts = np.array([[(i2 + 0.5) * GRID_RES - GRID_MAP,
                                 (j2 + 0.5) * GRID_RES - GRID_MAP] for i2, j2 in cells])
                out.append({"cells": cells, "centroid": pts.mean(axis=0)})
                cur += 1
    return out


# --- pluggable perception ------------------------------------------------------

def perceive_obstacles(model, data, occ):
    """STUB perception: detect obstacle blobs and read each one's colour from the
    sim (nearest group-2 box geom). The VLM version will instead look at the
    rendered camera image and report colours. Returns blobs annotated with colour.
    """
    boxes = [(i, model.geom_pos[i][:2].copy(), model.geom_rgba[i][:3].copy())
             for i in range(model.ngeom)
             if model.geom_group[i] == 2
             and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX]
    out = []
    for b in occupied_blobs(occ):
        _, _, rgb = min(boxes, key=lambda bx: np.hypot(*(bx[1] - b["centroid"])))
        if float(rgb.max() - rgb.min()) < CHROMA_MIN:
            continue                       # grey -> boundary wall, not an obstacle
        b["rgb"] = rgb
        b["colour"] = colour_name(rgb)
        b["object"] = OBJECT_BY_COLOUR.get(b["colour"], b["colour"])
        out.append(b)
    return out


# --- pluggable reasoning -------------------------------------------------------

def rank_obstacles(wanted, obstacles):
    """STUB reasoning: put obstacles whose object/colour == `wanted` first. The
    LLM version reasons from the full command + memory for any relation (not just
    an exact match). Returns obstacles, best first.
    """
    return sorted(obstacles,
                  key=lambda o: 0 if o.get("object", o.get("colour")) == wanted else 1)


# --- blind-spot geometry -------------------------------------------------------

def _segment_hits(x0, y0, x1, y1, cellset):
    """Does the segment (x0,y0)->(x1,y1) pass through any grid cell in cellset?"""
    n = int(np.hypot(x1 - x0, y1 - y0) / (GRID_RES * 0.5)) + 1
    for t in np.linspace(0.0, 1.0, n):
        ci = int((x0 + (x1 - x0) * t + GRID_MAP) / GRID_RES)
        cj = int((y0 + (y1 - y0) * t + GRID_MAP) / GRID_RES)
        if (ci, cj) in cellset:
            return True
    return False


def shadow_frontiers(obstacle, free, occ, viewpoint):
    """Free cells that border UNKNOWN space lying in this obstacle's blind spot --
    i.e. the line from `viewpoint` to that unknown passes through the obstacle.
    These are where to go to look behind it. Empty once its shadow is resolved.
    """
    unknown = ~free & ~occ
    walk = free & ~occ
    cells = set(map(tuple, obstacle["cells"]))
    vx, vy = viewpoint
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    out = []
    for fi, fj in np.argwhere(walk):
        for dx, dy in nbrs:
            ni, nj = fi + dx, fj + dy
            if 0 <= ni < GRID_N and 0 <= nj < GRID_N and unknown[ni, nj]:
                ux = (ni + 0.5) * GRID_RES - GRID_MAP
                uy = (nj + 0.5) * GRID_RES - GRID_MAP
                if _segment_hits(vx, vy, ux, uy, cells):
                    out.append(((fi + 0.5) * GRID_RES - GRID_MAP,
                                (fj + 0.5) * GRID_RES - GRID_MAP))
                    break
    return out


def main():
    import os
    import time

    import mujoco.viewer

    model = "search_scene.xml"
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    target_pos = model.geom_pos[model.geom("target").id][:2].copy()

    TARGET_WORD = "remote"
    COMMAND = f"find the {TARGET_WORD}"
    wanted = STUB_KNOWLEDGE.get(TARGET_WORD, TARGET_WORD)   # stub's commonsense
    print(f"COMMAND: {COMMAND!r}\nMEMORY:  {MEMORY}")

    # perception/reasoning are pluggable: stubs by default, live VLM/LLM if asked
    use_vlm = os.environ.get("WS_USE_VLM") == "1"
    use_llm = os.environ.get("WS_USE_LLM") == "1"
    renderer = mujoco.Renderer(model, 480, 640) if use_vlm else None
    if use_vlm or use_llm:
        import vlm_llm
        print(f"perception={'VLM' if use_vlm else 'sim'}, "
              f"reasoning={'LLM' if use_llm else 'commonsense-rule'}")

    def perceive(robot_xy):
        if use_vlm:
            # interior + compact blobs = obstacles (the boundary wall is large)
            interior = [b for b in occupied_blobs(occ)
                        if abs(b["centroid"][0]) < 6.5 and abs(b["centroid"][1]) < 6.5
                        and len(b["cells"]) <= 25]
            obs = vlm_llm.perceive_obstacles_vlm(model, data, renderer, interior, robot_xy)
        else:
            obs = perceive_obstacles(model, data, occ)
        for o in obs:
            o["object"] = OBJECT_BY_COLOUR.get(o.get("colour"), o.get("colour"))
        return obs

    def rank(obs):
        if use_llm:
            return vlm_llm.rank_obstacles_llm(COMMAND, obs, MEMORY)
        return rank_obstacles(wanted, obs)

    free = np.zeros((GRID_N, GRID_N), dtype=bool)
    occ = np.zeros((GRID_N, GRID_N), dtype=bool)
    start = data.body("robot").xpos[:2].copy()      # viewpoint for blind spots
    did_scan = False
    scan_accum = 0.0
    prev_yaw = float(data.qpos[2])
    target_known = None
    waypoint = None
    goal = None
    chosen = None
    obstacles = []          # perceived once after the opening scan, then reused
    ranked = []
    stuck_pos = start.copy()
    stuck_t = 0.0
    found = False
    turning = True

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -89
        viewer.cam.distance = 22
        viewer.cam.lookat[:] = [0.0, 0.0, 0.0]

        while viewer.is_running():
            step_start = time.time()
            origin = data.body("robot").xpos[:2].copy()
            yaw = float(data.qpos[2])
            angles, depths = base.scan(model, data, origin, yaw)
            base.update_occ(free, occ, origin, angles, depths)

            if target_known is None and base.target_in_view(model, data, origin,
                                                            yaw, target_pos):
                target_known = target_pos.copy()
                turning = True
                print(f"[t={data.time:5.1f}s] TARGET SPOTTED -- homing in")

            def replan(g):
                path = base.plan_to(free, occ, origin, g)
                return path[min(3, len(path) - 1)] if path else g

            if found:
                data.ctrl[:] = 0.0

            elif target_known is not None and np.hypot(*(target_known - origin)) < base.GRAB_DIST:
                where = chosen["object"] if chosen else "an obstacle"
                print(f"[t={data.time:5.1f}s] PICKED UP the {TARGET_WORD} -- it was in "
                      f"the blind spot behind the {where}.")
                model.geom_rgba[model.geom("target").id] = [1.0, 1.0, 0.3, 1.0]
                found = True
                data.ctrl[:] = 0.0

            elif target_known is not None:
                if waypoint is None or np.hypot(*(waypoint - origin)) < base.REACH:
                    waypoint = replan(target_known)
                    turning = True
                turning = base.diff_drive(data, origin, yaw, waypoint, turning)

            elif not did_scan:
                data.ctrl[0] = data.ctrl[1] = 0.0
                data.ctrl[2] = base.SCAN_RATE
                scan_accum += abs((yaw - prev_yaw + np.pi) % (2 * np.pi) - np.pi)
                prev_yaw = yaw
                if scan_accum >= 2 * np.pi:
                    did_scan, waypoint, turning = True, None, True
                    obstacles = perceive(origin)     # one VLM/sim read per episode
                    ranked = rank(obstacles)         # one LLM/rule call per episode
                    print("[scan done] obstacles seen + search order: "
                          + " > ".join(o["object"] for o in ranked))

            else:
                # semantic search: head for the blind spot of the highest-ranked
                # obstacle (colour match) that still has unexplored shadow
                stuck = False
                if data.time - stuck_t > 0.5:
                    stuck = np.hypot(*(origin - stuck_pos)) < base.STUCK_EPS
                    stuck_pos, stuck_t = origin.copy(), data.time
                if waypoint is None or np.hypot(*(waypoint - origin)) < base.REACH or stuck:
                    goal = None
                    for o in ranked:                 # reuse cached perception/ranking
                        sf = shadow_frontiers(o, free, occ, start)
                        if sf:
                            chosen = o
                            goal = min(sf, key=lambda p: np.hypot(*(np.asarray(p) - origin)))
                            break
                    if goal is None:                      # all shadows resolved
                        fc = base.frontier_cells(free, occ)
                        goal = (min(fc, key=lambda p: np.hypot(*(p - origin)))
                                if len(fc) else np.random.uniform(-7, 7, 2))
                        chosen = None
                    waypoint = replan(np.asarray(goal))
                    turning = True
                turning = base.diff_drive(data, origin, yaw, waypoint, turning)

            scn = viewer.user_scn
            scn.ngeom = 0
            base.draw_tiles(viewer, free, base.SEEN_RGBA)
            base.draw_cone(viewer, origin, angles, depths, base.LIVE_RGBA)
            for o in obstacles:                                  # colour markers
                base.draw_points(viewer, [o["centroid"]],
                                 np.array([*o.get("rgb", [0.5, 0.5, 0.5]), 1.0]), 0.22)
            if goal is not None and not found and target_known is None:
                base.draw_points(viewer, [goal], np.array([0.1, 1.0, 0.2, 1.0]), 0.14)

            mujoco.mj_step(model, data)
            viewer.sync()
            dt = model.opt.timestep - (time.time() - step_start)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
