"""Scene loading and runtime geometry adaptation.

中文：负责场景解析、MuJoCo 装载及由观测证据驱动的运行时平台几何配置。

Inputs / 输入:
    Parsed CLI options, a MuJoCo model/data pair, or one merged RGB-D scan.
    已解析参数、MuJoCo 模型/状态，或一份融合 RGB-D 扫描。

Outputs / 输出:
    Resolved scene paths, initialized simulation state, and conservative
    runtime geometry values. No task-stage transition is selected here.
    返回场景路径、初始化仿真状态和保守运行时几何；不在此决定任务阶段转换。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

import config as cfg
import clutter_perception
import evaluate_grasp_shapes as eval_shapes
import graspnet_from_mujoco as bridge
import push_clearance
import grasp_execution as shape_runner
from scenes.generate import CASES, build_case_xml, instantiate_case


def resolve_scene_xml(args: argparse.Namespace) -> tuple[str, Path]:
    """Resolve or generate the MJCF scene for this run.

    中文：解析自定义 XML，或根据场景名和可选随机种子生成本次 MJCF。

    Inputs / 输入:
        args.case or args.xml plus optional scene randomization fields.
        场景名/自定义 XML，以及可选的随机化开关和种子。

    Outputs / 输出:
        A display case name and an absolute MJCF path.
        用于日志的场景名和绝对 MJCF 路径，同时在 ``args`` 中保存离线元数据。
    """

    if args.xml is not None:
        xml_path = args.xml.expanduser().resolve()
        args.scene_instance_metadata = {
            "scene_instance_id": f"custom_xml__{xml_path.stem}",
            "scene_seed": None,
            "task_level": "custom",
            "task_family": "custom_xml",
            "randomized": False,
        }
        return xml_path.stem, xml_path
    case = CASES[args.case]
    if args.randomize_scene:
        scene_seed = args.scene_seed if args.scene_seed is not None else args.seed
        if scene_seed is None:
            raise SystemExit("--randomize-scene requires --scene-seed or --seed")
        instance = instantiate_case(case, int(scene_seed))
        out_dir = args.generated_scene_dir.expanduser().resolve()
        xml_path = build_case_xml(case, out_dir, instance=instance)
        args.scene_instance_metadata = instance.metadata()
        return case.name, xml_path.resolve()
    instance = instantiate_case(case)
    args.scene_instance_metadata = instance.metadata()
    xml_path = args.model_dir.expanduser().resolve() / f"{case.name}.xml"
    if not xml_path.exists():
        xml_path = build_case_xml(case, args.model_dir.expanduser().resolve(), instance=instance)
    return case.name, xml_path.resolve()


def load_scene(mujoco, xml_path: Path):
    """Load an easy-task scene and settle it at HOME.

    中文：加载一个任务场景，将机器人设置到 HOME，并等待物理状态稳定。

    Inputs / 输入:
        mujoco: imported MuJoCo module.
        xml_path: MJCF file generated under scenes/model or supplied by user.
        已导入的 MuJoCo 模块和待加载的 MJCF 路径。

    Outputs / 输出:
        Tuple of (MjModel, MjData) ready for perception.
        可直接用于感知的 ``(MjModel, MjData)``。
    """

    old_cwd = Path.cwd()
    try:
        os.chdir(xml_path.parent)
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)
        shape_runner.settle_home(mujoco, model, data)
    finally:
        os.chdir(old_cwd)
    return model, data


def configure_runtime_exploration_envelope(
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Reset planners to the calibrated robot-reachable search envelope.

    Inputs / 输入:
        None. The function deliberately accepts no scene model.
        无。该函数故意不接收场景模型。

    Outputs / 输出:
        Broad world-frame X/Y exploration ranges. They describe robot reach,
        not platform location or extent. / 用于探索的宽 XY 范围；
        它表示机械臂可达性，不表示平台位置或尺寸。

    Platform support and boundary are reconstructed later from RGB-D pixels
    labelled with the platform geom id.
    平台支撑域与边界稍后由带 platform geom-id 标签的 RGB-D
    像素自主重建。
    """
    x_range = tuple(float(value) for value in cfg.WORKPLANE_DISCOVERY_X_RANGE)
    y_range = tuple(float(value) for value in cfg.WORKPLANE_DISCOVERY_Y_RANGE)
    cfg.PLATFORM_X_RANGE = x_range
    cfg.PLATFORM_Y_RANGE = y_range
    return x_range, y_range


def apply_observed_platform_geometry(scan: dict[str, object]) -> bool:
    """Publish an observed or accepted inferred platform map to planners.

    Inputs / 输入:
        A fused scan containing observation-derived bounds and plane height.
        包含观测推导边界与高度的融合扫描。
    Output / 输出:
        ``True`` when direct closure or a high-confidence conservative RGB-D
        inference is available. No MJCF geom pose or size is read.
        直接边界闭合，或高置信的保守 RGB-D 推测可用时返回
        ``True``；不读取 MJCF geom 位姿或尺寸。
    """

    directly_complete = bool(scan.get("platform_boundary_complete", False))
    inference_ready = bool(scan.get("platform_boundary_inferred", False))
    if not (directly_complete or inference_ready):
        return False
    bounds = (
        scan.get("observed_platform_bounds_xy")
        if directly_complete
        else scan.get("inferred_platform_bounds_xy")
    )
    plane_z = scan.get("platform_plane_z")
    if not bounds or plane_z is None:
        return False
    # Directly measured bounds are expanded by half a raster cell. An inferred
    # boundary is already an inner approximation and is never expanded into
    # unseen space. / 直接边界补半个网格；推测边界本身就是
    # 保守内边界，不得向未观测空间扩张。
    padding = (
        0.5 * float(cfg.WORKPLANE_GRID_RESOLUTION)
        if directly_complete else 0.0
    )
    cfg.PLATFORM_X_RANGE = (
        float(bounds[0][0]) - padding,
        float(bounds[0][1]) + padding,
    )
    cfg.PLATFORM_Y_RANGE = (
        float(bounds[1][0]) - padding,
        float(bounds[1][1]) + padding,
    )
    cfg.PLAT_TOP = float(plane_z)
    # A few historical modules cache PLAT_TOP at import time. Keep those
    # compatibility aliases synchronized from observed evidence until they are
    # removed in a later API-only cleanup.
    # 少数历史模块在 import 时缓存 PLAT_TOP；在后续 API 清理前，
    # 这里只用观测值同步兼容别名。
    clutter_perception.PLAT_TOP = float(plane_z)
    eval_shapes.PLAT_TOP = float(plane_z)
    if hasattr(push_clearance, "_planning"):
        push_clearance._planning.PLAT_TOP = float(plane_z)
    return True


def clutter_geom_ids(model) -> set[int]:
    """Return non-target benchmark geom ids.

    中文：查找所有 ``clutter_*`` 非目标几何体 ID，供接触守卫和审计使用。

    Inputs / 输入:
        model: loaded easy-task MuJoCo model.
        已加载的 MuJoCo 模型。

    Outputs / 输出:
        Set of geom ids whose names start with ``clutter_``.
        名称以 ``clutter_`` 开头的几何体 ID 集合。
    """

    return {int(geom_id) for geom_id in range(model.ngeom) if model.geom(geom_id).name.startswith("clutter_")}


def clutter_body_positions(model, data) -> dict[str, np.ndarray]:
    """Snapshot visible non-target body positions for post-grasp scoring.

    中文：快照记录所有非目标物体的位置，用于执行后判断是否被意外移动。

    Inputs / 输入:
        model/data: current MuJoCo state.
        当前 MuJoCo 模型与状态。

    Outputs / 输出:
        Mapping from clutter body name to world position.
        障碍物 body 名称到世界坐标位置的映射。
    """

    positions: dict[str, np.ndarray] = {}
    for body_id in range(model.nbody):
        name = model.body(body_id).name
        if name.startswith("clutter_"):
            positions[name] = data.xpos[body_id].copy()
    return positions
