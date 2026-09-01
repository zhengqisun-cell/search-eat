# Observed Platform Boundary / 基于观测的平台边界

## Purpose / 目的

The online controller previously read the MuJoCo platform geometry to obtain
its exact position and size. This violated the project information boundary.
The controller now receives only a broad robot-reachable exploration envelope;
the platform plane, support domain, outside evidence, and final boundary are
reconstructed from wrist-camera RGB-D pixels labelled by platform geom-id.

在线控制器原先会读取 MuJoCo 平台几何体的精确位置和尺寸，这违反了项目信息
边界。现在控制器只获得由机械臂可达性定义的宽探索包络；平台顶面、支撑域、
平台外证据和最终边界全部由腕部 RGB-D 中带 platform geom-id 标签的像素重建。

## Inputs And Outputs / 输入与输出

`core/observed_platform.py` accepts aligned world-frame RGB-D points,
segmentation geom ids, camera calibration and pose, and a broad exploration
grid. The geom id answers only whether a visible pixel belongs to the platform.
It does not expose platform pose, dimensions, orientation, or boundary.

`core/observed_platform.py` 输入世界坐标 RGB-D 点、分割 geom-id、相机标定与
位姿，以及宽探索网格。geom-id 只回答当前可见像素是否属于平台，不提供平台
位姿、尺寸、方向或边界。

The fused output contains:

- measured platform-plane height;
- observed support cells and outside-platform cells;
- unresolved image-edge continuation cells;
- an observation-derived platform domain and XY bounds;
- a boundary-complete flag.

融合输出包括实测平台高度、已观察支撑网格、平台外网格、待探索画面边缘、
观测重建平台域与 XY 边界，以及边界是否闭合的标志。

## Runtime Contract / 运行时契约

1. HOME collects the first RGB-D frame.
2. Visible platform points estimate the support plane and support cells.
3. Continuous platform evidence at an image edge creates a frontier.
4. Background evidence beyond observed support helps close the boundary.
5. Multi-view support is fused and rasterized into the platform domain.
6. Coverage is divided by this observed domain, never by MJCF dimensions.
7. Neither the 80% full-survey gate nor the 75% clearing-only semantic gate
   can pass while the platform boundary remains unresolved.
8. Only after boundary closure are the observed bounds published to pushing,
   placement, and grasp-clearance planners.

1. HOME 采集第一帧 RGB-D。
2. 可见平台点用于估计支撑平面和支撑网格。
3. 平台证据连续到图像边缘时产生 frontier。
4. 支撑区之外的背景证据用于关闭平台边界。
5. 多视角支撑融合后栅格化为平台域。
6. 覆盖率分母只使用该观测域，不使用 MJCF 尺寸。
7. 平台边界未闭合时，80% 完整普查门槛和 75% 清障专用语义门槛均不能通过。
8. 只有边界闭合后，观测边界才会交给推动、放置和抓取净空规划器。

## Files / 文件职责

- `core/observed_platform.py`: per-view evidence and multi-view fusion.
- `core/clutter_perception.py`: RGB-D extraction and fused scan fields.
- `core/workspace_nbv.py`: persistent platform-map and coverage memory.
- `core/nbv_policy.py`: scan-to-action gate.
- `core/workspace_nbv_controller.py`: dynamic survey loop and diagnostics.
- `workflow.py`: broad-envelope setup and observed-geometry publication.
- `tests/test_observed_platform.py`: information-boundary and fusion tests.

## Rollback / 回退

The pre-change files and checksums are stored in:

```text
backups/platform_boundary_discovery_20260811-172043/
```

Restore only the required matching paths. The backup also contains a bilingual
README and SHA256 manifests. / 仅按需恢复同路径文件；备份内含双语说明与
SHA256 清单。

## Verification / 验证

- Targeted platform and NBV tests passed (`64 passed`), followed by the full
  regression suite (`346 passed`).
- A headless `partial_occlusion` smoke run reconstructed approximately
  `x=[0.128, 0.328]`, `y=[-0.268, 0.268]`, and `z=0.0496 m` from RGB-D evidence,
  closed the platform boundary, and reached 92.4% accounted coverage.
- The later clearing failure in that smoke run was an existing independent
  zero-motion/precontact issue, not a platform-discovery failure.

- 平台与 NBV 定向测试通过（`64 passed`），随后全量回归通过
  （`346 passed`）。
- 无头 `partial_occlusion` 烟测只用 RGB-D 重建出约
  `x=[0.128, 0.328]`、`y=[-0.268, 0.268]`、`z=0.0496 m`，成功闭合边界并达到
  92.4% 已解释覆盖率。
- 该烟测后续清障失败属于既有的零位移/接触前问题，与平台发现无关。

## Static Boundary And Directional Push Envelope / 静态边界与方向性推动包络

After a physical action, a narrow verification view may observe only a small
part of the platform. `WorkspaceCoverageMemory` now unions new RGB-D bounds
with all platform bounds already observed in the episode. Local coverage cells
can still be invalidated by a moved blocker, but rigid platform evidence never
shrinks merely because the current camera cannot see it.

物理动作后的局部验证视角可能只看到少量平台。`WorkspaceCoverageMemory`
现在将新 RGB-D 边界与本回合已观测平台边界取并集。障碍移动仍可以
让局部覆盖网格失效，但不会因为当前相机看不到而缩小刚性平台边界。

`push_platform_safety_gate()` keeps the nominal endpoint containment check.
Its observation uncertainty is now added only in front of the endpoint along
the commanded push direction. The unchanged transverse footprint uses the
measured occupancy and the normal platform margin. This checks the newly swept
segment without turning an already supported lateral footprint into a false
edge violation. A zero-length motion retains the conservative isotropic check.

`push_platform_safety_gate()` 仍保留名义终点包含判断。观测不确定性
现在只沿推动命令方向加到终点前方；未变化的横向轮廓使用实测占用
和普通平台余量。这样只审查新增扫掠段，不会把已受支撑的横向轮廓
误判为新的平台越界。零长度动作仍使用保守的各向同性判断。

Verification on `full_occlusion`, seed 123:

- post-push bounds retained the initial RGB-D extent instead of shrinking;
- the continued `+Y` clear changed from a pre-IK envelope rejection to a valid
  43.8 mm plan;
- measured motion was 47.1 mm with 2.4 mm lateral drift;
- the episode completed one grasp and stable lift;
- full regression: `411 passed, 3 subtests passed`.

`full_occlusion`、seed 123 验证结果：推动后平台边界保留首次 RGB-D
观测范围；继续 `+Y` 清障从 IK 前包络误拒绝变为有效的 43.8 mm
规划；实际移动 47.1 mm，横向漂移 2.4 mm；最终完成单次抓取和稳定
抬升；全量回归为 `411 passed, 3 subtests passed`。

Rollback / 回退：

```text
backups/20260819_platform_directional_sweep/
```
