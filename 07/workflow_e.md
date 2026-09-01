# Search-Eat 07 Strategy Workflow

## File Purpose

This document is the operator-facing English map of the current generalized
workflow. It explains which strategy is selected for each observed environment
without relying on scene names or MuJoCo object-pose truth.

## Inputs

- RGB-D images and segmentation from the wrist camera;
- fused target and obstacle point clouds;
- observed voxel occupancy and robust object bounds;
- camera pose, robot joint state, kinematics, and platform bounds;
- motor-effort feedback during a push.

## Outputs

- a guarded camera motion, push, compact-obstacle relocation, or target grasp;
- stage and telemetry logs;
- optional MP4/GIF recording and JSON result audit;
- a fail-closed reason when no observation-supported safe action exists.

## Complete Program Flow

```mermaid
flowchart TD
    A[main.py / run.sh] --> B[Load scene and robot]
    B --> C[Bootstrap RGB-D scan]
    C --> D[Build fused target cloud and observed obstacle occupancy]
    D --> E{Target sufficiently visible?}

    E -- No --> F[Generate active views from missing surface and occlusion]
    F --> G{Safe informative view exists?}
    G -- Yes --> H[Guarded wrist-camera move and rescan]
    H --> D
    G -- No --> I[Estimate hidden target workspace from observations]

    E -- Yes --> J[Build target-centred 60 mm work sphere]
    I --> J
    J --> K{Obstacle intrudes into work sphere or grasp corridor?}

    K -- No --> L[Generate and rank target grasps]
    L --> M[Open-path and bilateral-closure preflight]
    M --> N{Safe stable candidate?}
    N -- Yes --> O[Guarded close and lift]
    O --> P{Stable lift and no unintended disturbance?}
    P -- Yes --> Q[Success]
    P -- No --> R[Rescan and exclude similar grasp]
    R --> D
    N -- No --> S{More active views available?}
    S -- Yes --> F
    S -- No --> T[Fail closed: no safe grasp]

    K -- Yes --> U[Classify observed blocker geometry]
    U --> V{Two adjacent large blockers form a stable push group?}
    V -- Yes --> W[Contact taller blocker at side centre]
    W --> X[Segmented low-rate group push with effort limit]
    X --> Y{Clean motion confirmation?}
    Y -- Yes --> Z[Retreat and mandatory RGB-D verification]
    Y -- No, clean probe/force limit --> Z
    Y -- Illegal contact or instability --> AA[Abort and fail closed]
    Z --> D

    V -- No --> AB{Single blocker push-stable and corridor safe?}
    AB -- Yes --> AC[Closed-loop single-blocker push]
    AC --> Z
    AB -- No --> AD{Compact blocker safely graspable?}
    AD -- Yes --> AE[Pick, relocate, place, and verify blocker]
    AE --> D
    AD -- No --> AF[Fail closed: clearing unavailable]
```

## Environment-To-Strategy Map

| Observed environment | Preferred strategy | Required verification |
|---|---|---|
| Visible target, clear corridor | Direct guarded grasp | Bilateral pad support and stable lift |
| Partially occluded target | Active rescan, then grasp | New target surface and clear work sphere |
| Fully hidden target | Broad survey, active search, then reveal clearing | Target evidence must come from RGB-D |
| One large stable blocker | Push it outside the target work sphere | Post-push RGB-D occupancy |
| One compact controllable blocker | Relocate only when pushing is unsafe | Post-place RGB-D occupancy |
| Two adjacent large blockers | Treat as a translating group if height ratio is at least 0.50 | Taller member is the sole intended contact; verify both after every segment |
| Unequal adjacent blockers | Do not group-push when the shorter is below half the taller | Choose another safe action or fail closed |
| Multiple blockers with no safe push/relocation | Continue observation if informative views remain | Otherwise return an explicit clearing failure |

## Adjacent-Group Push Contract

1. Group membership is derived from segmented RGB-D occupancy only.
2. Both blockers must be large, adjacent, and have a height ratio of at least
   `0.50`.
3. The taller observed blocker is always the direct pad contact.
4. The fixed pad contacts near the vertical side centre; the gripper root may
   only graze that same blocker within the configured 4 mm bound.
5. Contact with the target or passive blocker is forbidden.
6. Motion uses lower controller rates, a 12 N force-proxy stop, and at most
   50 mm per closed-loop segment.
7. Motion-unconfirmed or force-limited clean probes are not successes. The arm
   retreats and RGB-D must verify the new geometry.
8. Any observed tipping, height collapse, unintended contact, or unsafe
   corridor terminates group pushing.

## Information Boundary

MuJoCo object body poses may be recorded for offline diagnosis, but they are
never policy inputs. Runtime decisions use only camera observations, robot
state, kinematics, platform bounds, and motor-effort feedback.

## Rollback

- Set `ADJACENT_GROUP_PUSH_ENABLED = False` in `core/config.py` to restore
  independent blocker planning.
- The source snapshot from before adjacent-group pushing is stored under
  `recycle/adjacent_group_push_20260721_191103/` with checksums and restore
  instructions.
