当前基线源码更新： [带周期形状停止的版本（2026-10-19）](baselines/periodic-stop-20261019/README.md)。验证状态和已知失败见该目录；旧冻结基准仍单独保留。

修复快照（2026-10-20，待原环境验证）：[`baselines/periodic-stop-fixes-20261020`](baselines/periodic-stop-fixes-20261020/README.md)。

# search&eat — Embodied Search & Manipulation Robots (MuJoCo)

A series of MuJoCo experiments where a robot **understands its environment and finds /
manipulates target objects** — evolving from "omnidirectional, infinite-vision foraging" to
"limited FOV + differential drive + VLM scene understanding + LLM commonsense reasoning"
semantic search, and on to a **6-DOF arm** that actively perceives, pushes obstacles aside,
and force-grasps.

The directory is split into **independently runnable** demo folders (each demo's `.py` and
its scene `.xml` live together, with self-contained relative paths / imports). The full
evolution, step by step, is in [开发日志.md](开发日志.md) (development log, in Chinese).

## Environment

Use any Python that has the project's dependencies (the commands below just call `python`):

```
mujoco 3.6, openai 2.30   # tested on Python 3.13
```

Run each demo **from its own folder** (scene XMLs use relative paths). The GUI uses
`mujoco.viewer`: left-drag to orbit, right-drag to pan, scroll to zoom.

> The author's local setup is a miniconda base env where `python` / `py` aren't on PATH, so the
> actual calls used `...\miniconda3\python.exe`; just substitute your own interpreter.

## The demos

### 01 — Maze semantic foraging [`01_maze_object_search/`](01_maze_object_search/)
An omnidirectional robot searches a 5×5 maze for a target hidden inside "containers"
(fridge / TV stand / cabinet). It is driven by a 360° depth lidar: field of view, occupancy-grid
memory, frontier exploration, BFS wall-following, and artificial-potential-field avoidance. An
upper layer uses **LLM-derived commonsense priors** (`priors.json`) to decide which container to
open first.
```powershell
cd 01_maze_object_search
python main.py
# regenerate priors (needs a valid OPENAI_API_KEY): python gen_priors.py --target "ice cream"
```
See [01's README](01_maze_object_search/README.md).

### 02 — Rotating scanner [`02_rotating_scanner/`](02_rotating_scanner/)
The robot is **fixed at the origin and can only rotate**, with a 60° FOV. It scans one full
turn to build an occupancy grid / point cloud, then **only resolves "unexplained depth
discontinuities" (occlusion frontiers)**, stopping when none remain; it also **identifies**
which obstacle blocks a full view of the room (connected-component analysis, recoloring the
culprit).
```powershell
cd 02_rotating_scanner
python scan.py
```

### 03 — Differential drive + VLM/LLM semantic search [`03_mobile_vlm_llm_search/`](03_mobile_vlm_llm_search/)
A **differential-drive (two-wheel) robot**: it cannot turn while driving, only when stopped, and
the camera faces forward. The target hides in an obstacle's **blind spot**, visible only by
moving to the side. `world_search.py` adds a semantic layer: given a command ("find the blue
one" / "find the remote") plus one memory cue, the robot **prioritizes the matching obstacle's
blind spot** (no matter how close the other one is).
```powershell
cd 03_mobile_vlm_llm_search
python search.py        # pure-geometry blind-spot search
python world_search.py  # semantic search (stub, no key)
# real VLM perception + LLM reasoning (needs a valid OPENAI_API_KEY; PowerShell shown,
# on bash use:  WS_USE_VLM=1 WS_USE_LLM=1 python world_search.py ):
$env:WS_USE_VLM="1"; $env:WS_USE_LLM="1"; python world_search.py
```
- `search.py` — the mobile differential-drive search base (lidar / occupancy grid / BFS /
  diff-drive control), reused by world_search
- `world_search.py` — the semantic-search main program (perception / reasoning behind interfaces)
- `vlm_llm.py` — real first-person VLM perception + LLM reasoning (env-var toggles; stub by default)

### 04 — Arm active perception · push-to-reveal · force grasp [`04_so_arm101_viz/`](04_so_arm101_viz/)
A **fixed-base 6-DOF arm** (SO-ARM101) with a wrist eye-in-hand depth camera, facing a wall that
occludes a target. Using **only the wrist camera**, it observes, infers the target is hidden,
**pushes the wall aside**, re-scans to see the target fully, and **force-grasps** it away — never
reading simulator ground truth. The `reveal.py` pipeline is:
**observe → detect blind spot → peek → assess completeness → (push if incomplete) → rescan → grasp.**
The force grasp disables the jaw position servo and applies a constant closing torque, so contact
forces self-balance and the hold adapts to object size / stiffness.

Recent work:
- **Multi-angle OBB** — observe each obstacle / target from ≥2 viewpoints and run PCA for a stable
  oriented bounding box before acting (borrowed from 05).
- **RRT collision-aware approach** for both push and grasp — the joint-space RRT-connect plan keeps
  the approach **contact-free** (obstacles = wall + target + floor); only the deliberate sweep /
  close makes contact. Pitfalls: the obstacle set first missed the floor (peek pierced the ground
  28mm); kinematic plans need **inflated geom margins** to survive dynamic-execution drift.
- **Face-box gripper collision** — MuJoCo compiles the curved finger mesh into a **convex hull**
  that bulges ~20mm past the visual face (a "transparent barrier": the block is gripped yet looks
  un-touched). Replaced with a snug box hugging the visual fingertip, plus a body box on the
  finger root so the whole finger is collidable during approach.

One **open bug** is logged (deferred as a likely MuJoCo limitation): the push approach physically
penetrates the pinned wall ~8.6mm — static physics == kinematics == clear, yet moving physics
penetrates. See the dev log (entry 35) and the project memory for the ruled-out hypotheses.
```powershell
cd 04_so_arm101_viz
python reveal.py          # full perceive -> push -> grasp
python record_reveal.py   # record a gif (wall height is a CLI arg)
```
See [04's intro](04_so_arm101_viz/项目介绍.md) (Chinese).

### 05 — General directional pushing · active search [`05_cat_sim/`](05_cat_sim/)
Generalizes 04's hard-coded "push the wall" into **pushing any obstacle in a perception-derived
direction**. `cat_loop.py` (mature): a randomly shaped / massed object spawns on a platform; using
**only the wrist camera** (2-view confirmation + PCA OBB) the arm computes the best push direction
and contact point, shoves the object off the nearest reachable edge, then repeats. Continuous-tilt
IK keeps the **jaw open/close axis perpendicular to the push direction** (the two tips stay
side-by-side, so the push direction stays controllable; horizontal extends reach from ~0.30 to
~0.42), with a force-adaptive gentle sweep. `search.py` (work in progress) reproduces 04's
push-to-reveal paradigm: a magenta target hides behind one of three colored obstacles each run;
the arm identifies obstacles by color + depth, pushes the most-suspicious occluder, and re-scans
until the camera catches the target.
```powershell
cd 05_cat_sim
python cat_loop.py          # live window (boxes + FOV cone)
python record_cat_loop.py   # record results/cat_loop.gif
python search.py            # push-to-reveal search (WIP)
```
See [05's intro](05_cat_sim/项目介绍.md) (Chinese). A long-hunted MuJoCo pitfall — a runtime-resized
geom keeps its **compile-time SAP broadphase bound**, so an enlarged object must sink several mm
into the platform before collision is detected — is documented in
[`05_cat_sim/MUJOCO_穿模排查笔记.md`](05_cat_sim/MUJOCO_穿模排查笔记.md) (the same pitfall haunted
04's wall-penetration debugging).

### 06 — Active search with OBB planning [`06_active_search/`](06_active_search/)
Splits the active-search thread into its own project. A fixed SO-ARM101 uses only its wrist RGB-D
camera to find a magenta target hidden behind one of three randomly placed coloured obstacles. The
robot fuses multi-view point clouds into rendered OBB proxies, probes line-of-sight blind regions
before pushing, pushes only the relevant blocker when needed, then plans a collision-aware grasp
from the perceived target OBB and verifies the lift with a 20s hold.
```powershell
cd 06_active_search
python search.py             # live viewer with OBB / blind-region / frustum overlays
python search.py headless    # log-only run
python record_search.py      # record results/search.gif
```
See [06's README](06_active_search/README.md) and
[06's intro](06_active_search/项目介绍.md) (Chinese).

## On VLM/LLM

Demo 03's semantic layer **defaults to a stub** (reads sim colors + a rule / commonsense table):
offline, deterministic, verified. Set `WS_USE_VLM` / `WS_USE_LLM=1` with a valid `OPENAI_API_KEY`
to switch to **real models**: the VLM identifies obstacle colors from the robot's **first-person**
view, and the LLM uses world commonsense to decide which blind spot to search first. The behavior
is identical — perception / reasoning just swap to large models — and it generalizes to arbitrary
commonsense relations (color match → "the remote is near the TV stand").
