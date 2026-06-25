# GraspSight-07

GraspSight-07 is the 07 MuJoCo SO-101 grasping prototype for `search-eat`.
It connects wrist-camera RGB-D perception, ThinkGrasp GraspNet candidates, and
a geometry-aware SO-101 execution/ranking layer for multi-shape grasp tests.

ThinkGrasp uses two GraspNet variants:

- Simulation path: GraspNet-1Billion through `grasp_detetor.py` and
  `models/graspnet/graspnet_baseline.py`.
- Real-robot path: FGC-GraspNet under `models/FGC_graspnet/`.

For 07 we use the simulation path because the scene runs in MuJoCo. The current
default is non-privileged RGB-D perception: the wrist camera observes a magenta
target, builds a target point cloud, calls ThinkGrasp's
`Graspnet.grasp_detection()`, and ranks candidates with IK, center stability,
and fingertip pad-contact proxy metrics. MuJoCo target truth is kept for final
evaluation/logging, not for grasp planning.

Generate GraspNet candidates from the default scene:

```bash
cd /home/zhengqi-sun/桌面/search-eat/07
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python -m pip install mujoco
THINKGRASP_ROOT=/home/zhengqi-sun/桌面/ThinkGrasp-git \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python graspnet_from_mujoco.py
```

Output:

```text
results/grasp_candidates.json
```

Preview without an Open3D window:

```bash
THINKGRASP_ROOT=/home/zhengqi-sun/桌面/ThinkGrasp-git \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python graspnet_from_mujoco.py \
  --points-per-geom 3000 \
  --save-preview results/grasp_preview.png
```

Run the multi-shape SO-101 RGB-D grasp evaluation:

```bash
THINKGRASP_ROOT=/home/zhengqi-sun/桌面/ThinkGrasp-git \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python evaluate_grasp_shapes.py \
  --perception rgbd \
  --observation-mode active \
  --points-per-geom 2000 \
  --max-candidates 12 \
  --trials 3 \
  --output results/shape_eval_rgbd_padproxy_stability3.json \
  --summary-png results/shape_eval_rgbd_padproxy_stability3.png
```

Outputs:

```text
results/shape_eval.json
results/shape_eval.png
```

Latest verified RGB-D + pad-proxy result:

```text
box: 3/3
wide_box: 3/3
tall_box: 3/3
cylinder: 3/3
sphere: 3/3
overall: 15/15, avg attempted: 1.0
```

Enhanced realtime GUI inspection of one random attempt:

```bash
THINKGRASP_ROOT=/home/zhengqi-sun/桌面/ThinkGrasp-git \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python random_shape_best_grasp_gui.py \
  --enhanced-gui \
  --perception rgbd \
  --observation-mode active \
  --search-candidates 12
```
