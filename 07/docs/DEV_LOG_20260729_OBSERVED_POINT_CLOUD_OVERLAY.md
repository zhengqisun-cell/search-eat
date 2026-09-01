# Development Log: Observed Point-Cloud Overlay

Date: 2026-07-29

## Purpose / 目的

Add a lightweight, auditable visualization of the environment that the robot
has actually observed through wrist RGB-D scans.

增加一个轻量、可审计的环境理解视图，只显示腕部 RGB-D 相机已经真正
扫描到并完成融合的点云。

## Runtime Flow / 运行流程

1. `clutter_perception.perceive_current_view()` renders one aligned RGB,
   depth, and geom-id segmentation observation.
2. `clutter_perception.merge_views()` accumulates visible target surfaces,
   each blocker, and bare platform samples across successful views.
3. `workflow.perceive_easy_scene.capture_view()` calls
   `OffscreenRecorder.update_point_cloud()` immediately after a successful
   merge.
4. `point_cloud_overlay.build_observed_cloud_panel()` creates cached XY and XZ
   projections. It runs once per successful scan, not once per simulation step.
5. During robot motion, the recorder reuses the cached panel. The panel changes
   only after new RGB-D evidence arrives.

中文流程：

1. `clutter_perception.perceive_current_view()` 采集对齐的彩色图、深度图和
   geom-id 分割图。
2. `clutter_perception.merge_views()` 融合多视角中真正可见的目标表面、
   每个障碍和裸露平台点。
3. 每个视角成功融合后，`workflow.perceive_easy_scene.capture_view()` 立即
   调用 `OffscreenRecorder.update_point_cloud()`。
4. `point_cloud_overlay.build_observed_cloud_panel()` 生成并缓存 XY 俯视图
   与 XZ 侧视图。它每次扫描只运行一次，而不是每个仿真步都运行。
5. 机器人运动时录像器复用缓存面板；只有获得新 RGB-D 证据时面板才更新。

## Color Contract / 颜色约定

- Target / 目标：magenta / 洋红色。
- Platform / 平台：gray / 灰色。
- Blockers / 障碍：a deterministic palette indexed by observed `geom_id`;
  the legend includes the object name and geom id.
- Unobserved space / 未观测空间：empty dark background / 深色空白。

The colors are display-only. They never enter candidate ranking, path checks,
push control, or grasp selection.

颜色只用于显示，不会进入候选排序、路径检查、推动控制或抓取选择。

## Public Interface / 使用接口

```bash
MUJOCO_GL=egl ./run.sh \
  --case dual_full_occlusion \
  --no-gui --hold-seconds 0 \
  --stop-after-target-exposed \
  --show-collision \
  --point-cloud-overlay \
  --record-path results/videos/dual_full_occlusion_cloud_overlay.mp4 \
  --result-json results/diagnostics/dual_full_occlusion_cloud_overlay.json
```

Omit `--point-cloud-overlay` to retain the previous recording behavior.

不提供 `--point-cloud-overlay` 时，录像行为与改动前一致。

## Information Boundary / 信息边界

The panel consumes only point clouds and geom ids already produced by RGB-D
segmentation. It does not read MuJoCo body positions, object qpos, or contact
forces. The platform and target geom ids are copied from the observed
segmentation/model identity solely for the display legend.

面板只读取 RGB-D 分割已经生成的点云和 geom id，不读取 MuJoCo 物体位姿、
物体 qpos 或接触力。平台和目标的 geom id 只用于显示图例。

## Rollback / 回退

Pre-change files and SHA256 checksums are stored in:

`/home/zhengqi-sun/桌面/search-eat/.backups/07/point_cloud_overlay_20260729-165046/`

Restore only the listed files when rollback is explicitly requested; remove the
new `core/point_cloud_overlay.py` and this log at the same time.
