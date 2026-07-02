# GraspSight-07 Commands

本文件记录 07 当前常用命令和后缀参数。以后在 07 中新增或修改运行命令时，同步追加到这里。

## Base

所有命令建议从 07 目录运行：

```bash
cd /home/zhengqi-sun/桌面/search-eat/07
```

统一环境前缀：

```bash
env MUJOCO_GL=egl WANDB_MODE=offline HF_HOME=/tmp/hf-thinkgrasp MPLCONFIGDIR=/tmp/matplotlib-graspsight \
CUDA_HOME=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50 \
PATH=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin:$PATH
```

Python 解释器：

```bash
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python
```

完整命令模板：

```bash
env MUJOCO_GL=egl WANDB_MODE=offline HF_HOME=/tmp/hf-thinkgrasp MPLCONFIGDIR=/tmp/matplotlib-graspsight \
CUDA_HOME=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50 \
PATH=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin:$PATH \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python SCRIPT.py [ARGS...]
```

不要直接用系统 `python`，当前机器上可能没有 `python` 命令。

## Quick Checks

语法检查：

```bash
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python -m py_compile \
  config.py evaluate_grasp_shapes.py random_shape_best_grasp_gui.py multi_object_target_gui.py graspnet_from_mujoco.py
```

查看 GUI 参数：

```bash
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python random_shape_best_grasp_gui.py --help
```

查看批量评估参数：

```bash
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python evaluate_grasp_shapes.py --help
```

Open3D 理解窗口单测：

```bash
env MUJOCO_GL=egl WANDB_MODE=offline HF_HOME=/tmp/hf-thinkgrasp MPLCONFIGDIR=/tmp/matplotlib-graspsight \
CUDA_HOME=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50 \
PATH=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin:$PATH \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python random_shape_best_grasp_gui.py \
  --test-understanding-window
```

## GUI

随机形状，RGB-D 多视角扫描，真实物理抓取：

```bash
env MUJOCO_GL=egl WANDB_MODE=offline HF_HOME=/tmp/hf-thinkgrasp MPLCONFIGDIR=/tmp/matplotlib-graspsight \
CUDA_HOME=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50 \
PATH=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin:$PATH \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python random_shape_best_grasp_gui.py \
  --shape random \
  --perception rgbd \
  --observation-mode active \
  --pose-mode jaw_only \
  --selection-mode physical \
  --search-candidates 12 \
  --no-target-obb \
  --log-observation-drift
```

左边缘目标测试：

```bash
env MUJOCO_GL=egl WANDB_MODE=offline HF_HOME=/tmp/hf-thinkgrasp MPLCONFIGDIR=/tmp/matplotlib-graspsight \
CUDA_HOME=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50 \
PATH=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin:$PATH \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python random_shape_best_grasp_gui.py \
  --shape box \
  --target-position-preset left-edge \
  --perception rgbd \
  --observation-mode active \
  --pose-mode jaw_only \
  --selection-mode physical \
  --search-candidates 12 \
  --no-target-obb \
  --log-observation-drift
```

只显示所有 GraspNet 候选，不执行抓取：

```bash
env MUJOCO_GL=egl WANDB_MODE=offline HF_HOME=/tmp/hf-thinkgrasp MPLCONFIGDIR=/tmp/matplotlib-graspsight \
CUDA_HOME=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50 \
PATH=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin:$PATH \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python random_shape_best_grasp_gui.py \
  --shape random \
  --target-position-preset left-edge \
  --perception rgbd \
  --observation-mode active \
  --candidate-view-only \
  --candidate-display-limit 0 \
  --candidate-axis-limit 24 \
  --no-target-obb \
  --log-observation-drift
```

显示 RGB-D 候选和特权完整几何候选的差异：

```bash
env MUJOCO_GL=egl WANDB_MODE=offline HF_HOME=/tmp/hf-thinkgrasp MPLCONFIGDIR=/tmp/matplotlib-graspsight \
CUDA_HOME=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50 \
PATH=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin:$PATH \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python random_shape_best_grasp_gui.py \
  --shape random \
  --target-position-preset left-edge \
  --perception rgbd \
  --observation-mode active \
  --candidate-view-only \
  --compare-privileged-candidates \
  --candidate-display-limit 40 \
  --candidate-axis-limit 8 \
  --no-target-obb
```

执行 RGB-D 实际选择，同时在 GUI/终端显示 privileged best 对照：

```bash
env MUJOCO_GL=egl WANDB_MODE=offline HF_HOME=/tmp/hf-thinkgrasp MPLCONFIGDIR=/tmp/matplotlib-graspsight \
CUDA_HOME=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50 \
PATH=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin:$PATH \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python random_shape_best_grasp_gui.py \
  --shape box \
  --target-position-preset left-edge \
  --perception rgbd \
  --observation-mode active \
  --selection-mode physical \
  --search-candidates 12 \
  --compare-privileged-candidates \
  --no-target-obb \
  --log-observation-drift
```

显示碰撞体：

```bash
  --show-collision
```

禁用 Open3D 理解窗口：

```bash
  --no-understanding-window
```

Wayland/X11 相关：

```bash
  --gui-glfw-platform x11
  --gui-glfw-platform wayland
  --gui-glfw-platform auto
```

## Headless Smoke

无 GUI 快速冒烟：

```bash
env MUJOCO_GL=egl WANDB_MODE=offline HF_HOME=/tmp/hf-thinkgrasp MPLCONFIGDIR=/tmp/matplotlib-graspsight \
CUDA_HOME=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50 \
PATH=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin:$PATH \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python random_shape_best_grasp_gui.py \
  --shape box \
  --trials 1 \
  --target-position-preset left-edge \
  --perception rgbd \
  --observation-mode active \
  --pose-mode jaw_only \
  --selection-mode physical \
  --search-candidates 4 \
  --observe-steps 30 \
  --hold-seconds 0.1 \
  --seed 9701 \
  --no-gui \
  --no-target-obb \
  --no-understanding-window \
  --log-observation-drift
```

无 GUI 候选查看冒烟：

```bash
env MUJOCO_GL=egl WANDB_MODE=offline HF_HOME=/tmp/hf-thinkgrasp MPLCONFIGDIR=/tmp/matplotlib-graspsight \
CUDA_HOME=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50 \
PATH=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin:$PATH \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python random_shape_best_grasp_gui.py \
  --shape box \
  --trials 1 \
  --target-position-preset left-edge \
  --perception rgbd \
  --observation-mode active \
  --candidate-view-only \
  --compare-privileged-candidates \
  --candidate-display-limit 12 \
  --candidate-axis-limit 3 \
  --candidate-view-hold-seconds 0.1 \
  --observe-steps 15 \
  --seed 9701 \
  --no-gui \
  --no-target-obb \
  --no-understanding-window
```

## Batch Evaluation

RGB-D 全形状快速测试：

```bash
env MUJOCO_GL=egl WANDB_MODE=offline HF_HOME=/tmp/hf-thinkgrasp MPLCONFIGDIR=/tmp/matplotlib-graspsight \
CUDA_HOME=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50 \
PATH=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin:$PATH \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python evaluate_grasp_shapes.py \
  --perception rgbd \
  --observation-mode active \
  --trials 3 \
  --max-candidates 12 \
  --points-per-geom 2000 \
  --no-target-obb \
  --output results/shape_eval_rgbd.json \
  --summary-png results/shape_eval_rgbd.png
```

指定形状测试：

```bash
env MUJOCO_GL=egl WANDB_MODE=offline HF_HOME=/tmp/hf-thinkgrasp MPLCONFIGDIR=/tmp/matplotlib-graspsight \
CUDA_HOME=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50 \
PATH=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin:$PATH \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python evaluate_grasp_shapes.py \
  --perception rgbd \
  --observation-mode active \
  --shapes cylinder \
  --trials 3 \
  --max-candidates 12 \
  --points-per-geom 2000 \
  --no-target-obb \
  --output results/shape_eval_cylinder.json \
  --summary-png results/shape_eval_cylinder.png
```

鲁棒性随机化测试：

```bash
env MUJOCO_GL=egl WANDB_MODE=offline HF_HOME=/tmp/hf-thinkgrasp MPLCONFIGDIR=/tmp/matplotlib-graspsight \
CUDA_HOME=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50 \
PATH=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin:$PATH \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python evaluate_grasp_shapes.py \
  --perception rgbd \
  --observation-mode active \
  --robust-randomization \
  --trials 20 \
  --max-candidates 12 \
  --points-per-geom 2000 \
  --no-target-obb \
  --output results/shape_eval_robust20.json \
  --summary-png results/shape_eval_robust20.png
```

录制 GIF：

```bash
env MUJOCO_GL=egl WANDB_MODE=offline HF_HOME=/tmp/hf-thinkgrasp MPLCONFIGDIR=/tmp/matplotlib-graspsight \
CUDA_HOME=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50 \
PATH=/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin:$PATH \
/home/zhengqi-sun/桌面/.micromamba-root/envs/thinkgrasp-rtx50/bin/python evaluate_grasp_shapes.py \
  --perception rgbd \
  --observation-mode active \
  --trials 3 \
  --max-candidates 12 \
  --record-dir results/gifs \
  --record-every 30 \
  --record-width 480 \
  --record-height 360 \
  --output results/shape_eval_recorded.json \
  --summary-png results/shape_eval_recorded.png
```

## Common Suffixes

形状：

```bash
  --shape random
  --shape box
  --shape wide_box
  --shape tall_box
  --shape cylinder
  --shape sphere
  --shape spindle
  --shape flat_ellipsoid
  --shape capsule
  --shape thin_cylinder
```

批量评估形状：

```bash
  --shapes box wide_box tall_box cylinder sphere spindle flat_ellipsoid capsule thin_cylinder
```

位置预设：

```bash
  --target-position-preset center
  --target-position-preset left-edge
  --target-position-preset right-edge
```

感知模式：

```bash
  --perception rgbd
  --perception privileged
```

观察模式：

```bash
  --observation-mode active
  --observation-mode single
```

候选选择：

```bash
  --selection-mode physical
  --selection-mode ik
  --search-candidates 12
  --rank-candidates
  --no-rank-candidates
```

执行姿态：

```bash
  --pose-mode jaw_only
  --pose-mode full_pose
```

候选查看：

```bash
  --candidate-view-only
  --candidate-display-limit 0
  --candidate-axis-limit 24
  --candidate-view-hold-seconds 0
  --compare-privileged-candidates
```

调试固定和旧行为对照：

```bash
  --pin-observation-objects
  --pin-execution-target
```

注意：默认不固定目标。以上两个 pin 开关只用于 debug 或复现旧假阳性行为。

OBB：

```bash
  --no-target-obb
  --use-target-obb
```

随机化：

```bash
  --robust-randomization
  --randomize-target-pose
  --randomize-physics
  --target-x-range 0.285 0.315
  --target-y-range -0.035 0.035
  --target-yaw-deg-range -60 60
```

日志和可视化：

```bash
  --log-observation-drift
  --log-obb-error
  --show-collision
  --understanding-window
  --no-understanding-window
```

抓取参数：

```bash
  --gfc -8.0
  --grip-open 0.55
  --close-steps 1000
  --grasp-gap 0.010
  --grasp-z-bias 0.004
  --move-step 0.006
  --lift-step 0.006
```

## Maintenance Rule

之后如果新增、修改、推荐 07 的运行命令，请把完整命令或新增后缀同步追加到本文件对应章节。若命令只是临时一次性调试，也至少在 `Common Suffixes` 或相关章节记录新增参数含义。
