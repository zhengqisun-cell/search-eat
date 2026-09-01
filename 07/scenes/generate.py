"""生成确定性或带随机种子的 MJCF 基准场景。

输入：
    --out-dir：生成的 MJCF 文件目录。
    --case：可选场景名；省略时生成全部 Easy/Median 场景。
    --seed/--randomize：可复现地随机化目标和障碍几何。

输出：
    每个场景生成一个 XML。随机场景还会生成仅供离线审计的 scene.json。
    XML 引用 ../core/model 中的 SO-101，并保持 target/clutter 命名，
    以便感知和推动规划模块直接使用。

程序流程：
    CASES 定义场景模板 -> instantiate_case() 生成具体实例 ->
    build_case_xml() 修改基础 MJCF -> main() 写文件并打印实例标识。
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


SCENES_DIR = Path(__file__).resolve().parent
ROOT_07 = SCENES_DIR.parent
CORE_DIR = ROOT_07 / "core"
CORE_MODEL = CORE_DIR / "model"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

import config as cfg  # noqa: E402


PLAT_TOP = cfg.PLAT_TOP
TARGET_HALF = (0.012, 0.012, 0.0125)
TARGET_POS = (0.300, 0.000, PLAT_TOP + TARGET_HALF[2])
SIDE_TARGET_POS = (0.300, 0.150, PLAT_TOP + TARGET_HALF[2])
LARGE_BLOCK_HALF = (0.022, 0.024, 0.028)
PARTIAL_OCCLUSION_SCALE = 4.0 / 3.0
PARTIAL_TARGET_HALF = tuple(value * PARTIAL_OCCLUSION_SCALE for value in TARGET_HALF)
PARTIAL_BLOCK_HALF = tuple(value * PARTIAL_OCCLUSION_SCALE for value in LARGE_BLOCK_HALF)
PARTIAL_TARGET_POS = (TARGET_POS[0], TARGET_POS[1], PLAT_TOP + PARTIAL_TARGET_HALF[2])
BASE_XML = CORE_MODEL / "grasp_scene.xml"
INCLUDE_FROM_EASY_MODEL = "so101_new_calib.xml"
PLATFORM_CLUTTER_PAIR_CONDIM = "3"
PLATFORM_CLUTTER_PAIR_FRICTION = "0.3 0.3 0.005 0.0001 0.0001"


@dataclass(frozen=True)
class GeomSpec:
    """单个基准障碍物的几何定义。

    输入：
        geom_name/body_name：供 segmentation 和日志使用的稳定名称。
        pos/size：世界坐标位置和 MJCF box 半尺寸。
        rgba/mass：外观和质量；非目标颜色不能与洋红色目标混淆。

    输出：
        `_add_task_object()` 将其转换为带 freejoint 的 MuJoCo body/geom。
    """

    body_name: str
    geom_name: str
    pos: tuple[float, float, float]
    size: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    mass: float = 0.06


@dataclass(frozen=True)
class EasyTaskCase:
    """确定性基准场景模板。

    输入：
        name：命令行和输出文件使用的场景 ID。
        description：人类可读任务描述。
        level/family：仅用于数据集分组的标签。
        objects：非目标障碍；目标方块由生成器统一加入。
        target_size/target_pos：目标的 MJCF box 半尺寸和标准世界位置；默认
            保持中央原始小方块。
        platform_pos/platform_size：可选的场景平台中心和 MJCF 半尺寸；
            省略时保留基础场景的平台几何。

    输出：
        可由 `build_case_xml()` 写成一个带模拟器 segmentation 的 MJCF 场景。
    """

    name: str
    description: str
    objects: tuple[GeomSpec, ...]
    level: str = "easy"
    family: str = "visible"
    target_size: tuple[float, float, float] = TARGET_HALF
    target_pos: tuple[float, float, float] = TARGET_POS
    platform_pos: tuple[float, float, float] | None = None
    platform_size: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class SceneInstance:
    """由场景模板生成的具体、可复现实例。

    输入：
        case：来源模板。
        seed：随机种子；None 表示标准确定性场景。
        target_pos/target_size/objects：最终写入 MJCF 的具体几何。

    输出：
        `build_case_xml()` 写入实例；`metadata()` 只提供离线生成信息，
        运行时策略不会接收这些场景真值。
    """

    case: EasyTaskCase
    seed: int | None
    target_pos: tuple[float, float, float]
    target_size: tuple[float, float, float]
    objects: tuple[GeomSpec, ...]

    @property
    def scene_instance_id(self) -> str:
        suffix = "canonical" if self.seed is None else f"seed_{self.seed:06d}"
        return f"{self.case.name}__{suffix}"

    def metadata(self) -> dict[str, object]:
        """返回仅供数据分组和审计使用的离线来源信息。"""

        return {
            "scene_instance_id": self.scene_instance_id,
            "scene_seed": self.seed,
            "task_level": self.case.level,
            "task_family": self.case.family,
            "randomized": self.seed is not None,
            "target_size": list(self.target_size),
            "platform_pos": (
                list(self.case.platform_pos)
                if self.case.platform_pos is not None
                else None
            ),
            "platform_size": (
                list(self.case.platform_size)
                if self.case.platform_size is not None
                else None
            ),
        }


def _box_z(half_z: float) -> float:
    return PLAT_TOP + half_z


def _x_adjacent_pos(
    blocker_half: tuple[float, float, float],
    gap: float = 0.002,
    y: float = 0.0,
    *,
    target_half: tuple[float, float, float] = TARGET_HALF,
    target_pos: tuple[float, float, float] = TARGET_POS,
) -> tuple[float, float, float]:
    """沿世界 X 轴把障碍放到目标左侧。

    输入：
        blocker_half：障碍的 MJCF 半尺寸。
        gap：目标与障碍表面的物理间隙。
        y：可选横向偏移。

    输出：
        freejoint 障碍 body 的世界坐标。
    """

    return (target_pos[0] - target_half[0] - gap - blocker_half[0], target_pos[1] + y, _box_z(blocker_half[2]))


def _y_adjacent_pos(blocker_half: tuple[float, float, float], gap: float = 0.002, x: float = 0.0) -> tuple[float, float, float]:
    """沿世界正 Y 轴把障碍放到目标旁边。

    输入：
        blocker_half：障碍的 MJCF 半尺寸。
        gap：目标与障碍表面的物理间隙。
        x：可选前后偏移。

    输出：
        freejoint 障碍 body 的世界坐标。
    """

    return (TARGET_POS[0] + x, TARGET_POS[1] + TARGET_HALF[1] + gap + blocker_half[1], _box_z(blocker_half[2]))


def _negative_y_adjacent_pos(
    blocker_half: tuple[float, float, float],
    gap: float = 0.002,
    x: float = 0.0,
) -> tuple[float, float, float]:
    """把障碍放到目标负 Y 侧，并按半尺寸保证不重叠。"""

    # 负 Y 场景必须按两个物体的半尺寸计算间距，不能只把正 Y 坐标取反；
    # 这样即使障碍尺寸改变，也不会在 MuJoCo 初始稳定阶段与目标相互穿透。
    return (TARGET_POS[0] + x, TARGET_POS[1] - TARGET_HALF[1] - gap - blocker_half[1], _box_z(blocker_half[2]))


CASES: dict[str, EasyTaskCase] = {
    "single_cube": EasyTaskCase(
        name="single_cube",
        description="Pick up a visible cube with no nearby blocker.",
        objects=(),
        family="visible",
    ),
    "adjacent_touching": EasyTaskCase(
        name="adjacent_touching",
        description="Pick up a cube touching another cube without visual occlusion.",
        objects=(
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                pos=(TARGET_POS[0] - TARGET_HALF[0] - 0.012, TARGET_POS[1], _box_z(0.0125)),
                size=(0.012, 0.012, 0.0125),
                rgba=(0.10, 0.70, 0.40, 1.0),
            ),
        ),
        family="adjacent",
    ),
    "y_adjacent_touching": EasyTaskCase(
        name="y_adjacent_touching",
        description="Pick up a cube touching another cube along the common Y closing direction.",
        objects=(
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                pos=(TARGET_POS[0], TARGET_POS[1] + TARGET_HALF[1] + 0.012, _box_z(0.0125)),
                size=(0.012, 0.012, 0.0125),
                rgba=(0.10, 0.70, 0.40, 1.0),
            ),
        ),
        family="adjacent",
    ),
    "partial_occlusion": EasyTaskCase(
        name="partial_occlusion",
        description="Enlarged partial-occlusion scene for relocation and pushing validation.",
        objects=(
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                # 目标和障碍同比放大，保持 2 mm 主分离间隙与原有遮挡比例。
                # Scale both objects together while preserving the 2 mm surface gap.
                pos=_x_adjacent_pos(
                    PARTIAL_BLOCK_HALF,
                    y=0.022 * PARTIAL_OCCLUSION_SCALE,
                    target_half=PARTIAL_TARGET_HALF,
                    target_pos=PARTIAL_TARGET_POS,
                ),
                size=PARTIAL_BLOCK_HALF,
                rgba=(0.15, 0.55, 0.95, 1.0),
                mass=0.12,
            ),
        ),
        family="partial_single_occluder",
        target_size=PARTIAL_TARGET_HALF,
    ),
    "x_partial_occlusion": EasyTaskCase(
        name="x_partial_occlusion",
        description="Pick up a cube partly hidden by a larger cube adjacent along X.",
        objects=(
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                # 保留小物理间隙，同时让障碍比目标更高、更宽；这样能形成真实
                # 视觉遮挡，又不会让 MuJoCo 在稳定阶段弹开相互穿透的物体。
                pos=_x_adjacent_pos(LARGE_BLOCK_HALF, y=0.022),
                size=LARGE_BLOCK_HALF,
                rgba=(0.15, 0.55, 0.95, 1.0),
                mass=0.12,
            ),
        ),
        family="partial_single_occluder",
    ),
    "y_partial_occlusion": EasyTaskCase(
        name="y_partial_occlusion",
        description="Pick up a cube partly hidden by a larger cube adjacent along Y.",
        objects=(
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                pos=_y_adjacent_pos(LARGE_BLOCK_HALF, x=-0.006),
                size=LARGE_BLOCK_HALF,
                rgba=(0.15, 0.55, 0.95, 1.0),
                mass=0.12,
            ),
        ),
        family="partial_single_occluder",
        # Keep the robot-side edge at x=0.13 m and extend only the far edge
        # from x=0.33 m to x=0.45 m. This gives a face-normal push room without
        # changing target/blocker geometry or granting policy-side table truth.
        # 保持靠近机械臂的 x=0.13 m 边界不变，只将远端从
        # x=0.33 m 扩展到 x=0.45 m，为侧面法向正推留出足够空间。
        platform_pos=(0.29, 0.0, 0.025),
        platform_size=(0.16, 0.27, 0.025),
    ),
    "negative_y_partial_occlusion": EasyTaskCase(
        name="negative_y_partial_occlusion",
        description="Pick up a cube partly hidden by a larger cube in the negative-Y workspace.",
        objects=(
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                # 镜像已验证的 x_partial_occlusion：障碍仍位于目标左侧并保持
                # 2 mm 的 X 间隙，只把 Y 从 +22 mm 改到 -22 mm。这样既能验证
                # 负 Y 方位，又不会要求夹爪穿过目标去接触障碍内侧。
                pos=_x_adjacent_pos(LARGE_BLOCK_HALF, y=-0.022),
                size=LARGE_BLOCK_HALF,
                rgba=(0.15, 0.55, 0.95, 1.0),
                mass=0.12,
            ),
        ),
        family="partial_single_occluder",
    ),
    "full_occlusion": EasyTaskCase(
        name="full_occlusion",
        description="Pick up a cube fully hidden behind a larger non-target cube from the home view.",
        objects=(
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                # 在此距离上腕部相机射线会越过 5.6 cm 高障碍，因此使用 10 cm
                # 高方块，确保目标确实不出现在 HOME RGB-D 帧中。
                pos=_x_adjacent_pos((0.024, 0.040, 0.050), gap=0.003, y=0.012),
                size=(0.024, 0.040, 0.050),
                rgba=(0.95, 0.55, 0.12, 1.0),
                mass=0.14,
            ),
        ),
        family="full_single_occluder",
    ),
    "dual_full_occlusion": EasyTaskCase(
        name="dual_full_occlusion",
        description=(
            "Pick up a cube fully hidden from the home view by two touching "
            "large non-target cubes."
        ),
        level="median",
        family="full_multi_occluder_diagnostic",
        objects=(
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                # 两个高障碍沿 Y 方向首尾紧贴，共同覆盖单障碍全遮挡场景的
                # 视线宽度。两者 X 半尺寸相同，保证面向目标的一侧处于同一平面。
                # Two tall blockers touch along Y and jointly cover the same
                # home-camera sightline as the single full-occlusion blocker.
                pos=_x_adjacent_pos((0.022, 0.020, 0.052), gap=0.003, y=0.020),
                size=(0.022, 0.020, 0.052),
                rgba=(0.15, 0.55, 0.95, 1.0),
                mass=0.14,
            ),
            GeomSpec(
                body_name="clutter_01",
                geom_name="clutter_01",
                # 表面在 Y=0 处相接但不相互穿透；高度接近且略低，因此通用
                # 整体推动策略应选择 clutter_00 作为直接受力物体。
                # The surfaces meet at Y=0 without interpenetration. The nearly
                # equal, slightly shorter member remains the passive blocker.
                pos=_x_adjacent_pos((0.022, 0.020, 0.048), gap=0.003, y=-0.020),
                size=(0.022, 0.020, 0.048),
                rgba=(0.95, 0.62, 0.12, 1.0),
                mass=0.13,
            ),
        ),
    ),
    "separated_dual_full_occlusion": EasyTaskCase(
        name="separated_dual_full_occlusion",
        description=(
            "Pick up a cube hidden from the home view by the smaller of two "
            "spatially separated non-target cubes."
        ),
        level="median",
        family="full_multi_occluder_generalization",
        objects=(
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                # 较小障碍仍比目标更宽、更高，并放在 HOME 相机与目标之间。
                # 它是唯一直接遮挡目标的物体，不能依赖较大障碍共同形成遮挡。
                # The smaller blocker remains wider and taller than the target
                # and is the only object placed on the HOME-to-target sightline.
                pos=_x_adjacent_pos((0.020, 0.028, 0.046), gap=0.003),
                size=(0.020, 0.028, 0.046),
                rgba=(0.15, 0.55, 0.95, 1.0),
                mass=0.12,
            ),
            GeomSpec(
                body_name="clutter_01",
                geom_name="clutter_01",
                # 较大障碍与直接遮挡物分开放置在平台正 Y 侧。它会约束工作
                # 空间，但不参与遮挡目标，用于检验策略是否会选择真正相关的
                # 小障碍，而不是机械地优先处理体积最大的物体。
                # The larger blocker is detached on the positive-Y side. It
                # constrains the workspace without sharing the target sightline.
                pos=(0.215, 0.085, _box_z(0.055)),
                size=(0.030, 0.036, 0.055),
                rgba=(0.95, 0.62, 0.12, 1.0),
                mass=0.17,
            ),
        ),
    ),
    "separated_triple_full_occlusion": EasyTaskCase(
        name="separated_triple_full_occlusion",
        description=(
            "Pick up a cube hidden by the smallest of three spatially separated "
            "non-target cubes with independent pushing clearance."
        ),
        level="median",
        family="full_multi_occluder_generalization",
        objects=(
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                # 最小障碍独自覆盖 HOME 到目标的视线。三个障碍均保持独立
                # 推动空间，运行时策略不会收到哪个障碍负责遮挡的标签。
                # The smallest blocker alone covers the HOME-to-target
                # sightline. Runtime policy receives no occluder identity label.
                pos=_x_adjacent_pos((0.020, 0.028, 0.039), gap=0.003),
                size=(0.020, 0.028, 0.039),
                rgba=(0.15, 0.55, 0.95, 1.0),
                mass=0.12,
            ),
            GeomSpec(
                body_name="clutter_01",
                geom_name="clutter_01",
                # 正 Y 大障碍与中央障碍的表面间隙为 50 mm 以上，允许夹爪
                # 从其两侧接近和推动，同时不进入目标的直接视线。
                # Positive-Y distractor retains over 50 mm surface clearance.
                pos=(0.205, 0.107, _box_z(0.055)),
                size=(0.030, 0.025, 0.055),
                rgba=(0.95, 0.62, 0.12, 1.0),
                mass=0.17,
            ),
            GeomSpec(
                body_name="clutter_02",
                geom_name="clutter_02",
                # 第三个障碍继续沿正 Y 排列，并与前一个障碍保留 50 mm
                # 间隙。负 Y 侧完全留给机械臂接近和推出中央遮挡物。
                # The third blocker stays another 50 mm along positive Y,
                # leaving the negative-Y side clear for approach and pushing.
                pos=(0.165, 0.209, _box_z(0.050)),
                size=(0.020, 0.025, 0.050),
                rgba=(0.30, 0.78, 0.32, 1.0),
                mass=0.15,
            ),
        ),
    ),
    "separated_triple_second_largest_occlusion": EasyTaskCase(
        name="separated_triple_second_largest_occlusion",
        description=(
            "Pick up a cube hidden by the second-largest of three spatially "
            "separated non-target cubes with independent pushing clearance."
        ),
        level="median",
        family="full_multi_occluder_generalization",
        objects=(
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                # 最小障碍移到最远的正 Y 区域，不参与 HOME 视线遮挡。
                # The smallest blocker is detached on positive Y and does not
                # overlap the target projection from HOME.
                pos=(0.165, 0.212, _box_z(0.039)),
                size=(0.020, 0.028, 0.039),
                rgba=(0.15, 0.55, 0.95, 1.0),
                mass=0.12,
            ),
            GeomSpec(
                body_name="clutter_01",
                geom_name="clutter_01",
                # 最大障碍仍是独立干扰物；它不能仅凭体积获得遮挡物标签。
                # The largest blocker remains a detached distractor, so runtime
                # selection must still come from observation rather than size.
                pos=(0.205, 0.107, _box_z(0.055)),
                size=(0.030, 0.025, 0.055),
                rgba=(0.95, 0.62, 0.12, 1.0),
                mass=0.17,
            ),
            GeomSpec(
                body_name="clutter_02",
                geom_name="clutter_02",
                # 第二大障碍单独覆盖 HOME 到目标的视线。三个障碍仍保留至少
                # 50 mm 的 XY 表面距离，便于比较相同策略的清障选择。
                # The second-largest blocker alone covers the HOME-to-target
                # sightline while all blockers retain independent clearance.
                pos=_x_adjacent_pos((0.020, 0.025, 0.050), gap=0.003),
                size=(0.020, 0.025, 0.050),
                rgba=(0.30, 0.78, 0.32, 1.0),
                mass=0.15,
            ),
        ),
    ),
    "distributed_triple_second_largest_occlusion": EasyTaskCase(
        name="distributed_triple_second_largest_occlusion",
        description=(
            "Pick up a cube hidden by the second-largest of three blockers "
            "distributed across the full platform."
        ),
        level="median",
        family="full_multi_occluder_generalization",
        objects=(
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                # 最小障碍位于平台正 Y 远端，只充当空间搜索干扰物。
                # The smallest blocker occupies the far positive-Y region and
                # does not overlap the target projection from HOME.
                pos=(0.165, 0.212, _box_z(0.039)),
                size=(0.020, 0.028, 0.039),
                rgba=(0.15, 0.55, 0.95, 1.0),
                mass=0.12,
            ),
            GeomSpec(
                body_name="clutter_01",
                geom_name="clutter_01",
                # 最大障碍仍位于平台负 Y 远端，但沿 -X 向机械臂基座移动
                # 30 mm，用于隔离原问题是否来自远端可达性。其它场景几何不变。
                # The largest blocker remains at the far negative-Y side but
                # moves 30 mm toward the robot base along -X. This isolates
                # far-reach effects without changing any runtime policy.
                pos=(0.165, -0.205, _box_z(0.055)),
                size=(0.030, 0.025, 0.055),
                rgba=(0.95, 0.62, 0.12, 1.0),
                mass=0.17,
            ),
            GeomSpec(
                body_name="clutter_02",
                geom_name="clutter_02",
                # 第二大障碍仍是唯一覆盖 HOME 到目标视线的物体。运行时不会
                # 收到该标签，必须通过 RGB-D 扫描和空间探索自行识别。
                # The second-largest blocker remains the only HOME-view
                # occluder; runtime policy must infer this from RGB-D evidence.
                pos=_x_adjacent_pos((0.020, 0.025, 0.050), gap=0.003),
                size=(0.020, 0.025, 0.050),
                rgba=(0.30, 0.78, 0.32, 1.0),
                mass=0.15,
            ),
        ),
    ),
    "distributed_triple_clutter00_occlusion": EasyTaskCase(
        name="distributed_triple_clutter00_occlusion",
        description=(
            "Pick up a cube hidden by clutter_00 while the three blockers "
            "retain the distributed left-centre-right layout."
        ),
        level="median",
        family="full_multi_occluder_generalization",
        objects=(
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                # 最小障碍位于平台正 Y 外侧区域，挡在机器人可达观察区与目标
                # 之间。它横向较宽以封住斜视角、Y 向较薄以保持总体积最小；
                # 负 Y 侧保留充足行程，可向平台中央安全清理。
                # The smallest blocker occupies the outer positive-Y region.
                # It is wide across X to close oblique sightlines but shallow
                # along Y so its volume remains the smallest; the -Y side
                # retains ample travel for an inward clearing push.
                pos=(0.200, 0.190, _box_z(0.039)),
                size=(0.028, 0.018, 0.039),
                rgba=(0.15, 0.55, 0.95, 1.0),
                mass=0.12,
            ),
            GeomSpec(
                body_name="clutter_01",
                geom_name="clutter_01",
                # 与分布式基准完全相同：最大障碍保留在平台负 Y 侧。
                # Identical to the distributed baseline: the largest blocker
                # remains on the negative-Y side of the platform.
                pos=(0.165, -0.205, _box_z(0.055)),
                size=(0.030, 0.025, 0.055),
                rgba=(0.95, 0.62, 0.12, 1.0),
                mass=0.17,
            ),
            GeomSpec(
                body_name="clutter_02",
                geom_name="clutter_02",
                # 中央 clutter_02 的位置也不变；只移动目标，不移动障碍。
                # Central clutter_02 is unchanged; only the target is moved.
                pos=_x_adjacent_pos((0.020, 0.025, 0.050), gap=0.003),
                size=(0.020, 0.025, 0.050),
                rgba=(0.30, 0.78, 0.32, 1.0),
                mass=0.15,
            ),
        ),
        # 目标紧邻 clutter_00 的 +Y 表面并保留 0.5 mm 间隙，位于障碍和平台
        # +Y 边缘之间。目标完整 X 投影落在障碍后方，形成平台外侧阴影。
        # The target sits 0.5 mm beyond clutter_00 along +Y, between the blocker
        # and platform edge. Its full X projection lies inside the blocker
        # silhouette, forming an outward-facing occlusion shadow.
        target_pos=(0.200, 0.2205, PLAT_TOP + TARGET_HALF[2]),
    ),
    "distributed_triple_clutter01_occlusion": EasyTaskCase(
        name="distributed_triple_clutter01_occlusion",
        description=(
            "Pick up a cube hidden by clutter_01 while three blockers remain "
            "distributed across the full platform."
        ),
        level="median",
        family="full_multi_occluder_generalization",
        objects=(
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                # 最小障碍放到负 Y 远端，只作为空间搜索干扰物。
                # Place the smallest blocker at the far negative-Y location.
                pos=(0.165, -0.205, _box_z(0.039)),
                size=(0.020, 0.028, 0.039),
                rgba=(0.15, 0.55, 0.95, 1.0),
                mass=0.12,
            ),
            GeomSpec(
                body_name="clutter_01",
                geom_name="clutter_01",
                # 目标与 clutter_01 一起位于平台正 Y 侧；clutter_01 是唯一覆盖
                # HOME 到侧边目标视线的障碍，运行时不会收到这一身份标签。
                # The target/clutter_01 pair occupies the positive-Y side;
                # clutter_01 alone blocks the HOME view of that side target.
                pos=_x_adjacent_pos(
                    (0.030, 0.025, 0.055),
                    gap=0.003,
                    target_pos=SIDE_TARGET_POS,
                ),
                size=(0.030, 0.025, 0.055),
                rgba=(0.95, 0.62, 0.12, 1.0),
                mass=0.17,
            ),
            GeomSpec(
                body_name="clutter_02",
                geom_name="clutter_02",
                # 第二大障碍放在平台负 Y 中部，与另外两个障碍保持独立间距。
                # Place clutter_02 in the middle negative-Y region with
                # independent approach clearance from both other blockers.
                pos=(0.170, -0.070, _box_z(0.050)),
                size=(0.020, 0.025, 0.050),
                rgba=(0.30, 0.78, 0.32, 1.0),
                mass=0.15,
            ),
        ),
        target_pos=SIDE_TARGET_POS,
    ),
    "clutter02_only_full_occlusion": EasyTaskCase(
        name="clutter02_only_full_occlusion",
        description=(
            "Pick up a cube hidden by the unchanged clutter_02 blocker from "
            "the distributed three-blocker scene."
        ),
        level="diagnostic",
        family="single_occluder_isolation",
        objects=(
            GeomSpec(
                body_name="clutter_02",
                geom_name="clutter_02",
                # 该障碍的几何、位置、质量和材质与三障碍场景完全一致。
                # Geometry, pose, mass, and material exactly match clutter_02
                # in the distributed three-blocker scene.
                pos=_x_adjacent_pos((0.020, 0.025, 0.050), gap=0.003),
                size=(0.020, 0.025, 0.050),
                rgba=(0.30, 0.78, 0.32, 1.0),
                mass=0.15,
            ),
        ),
    ),
    "median_partial_multi_occlusion": EasyTaskCase(
        name="median_partial_multi_occlusion",
        description="Pick up a cube partly occluded by multiple larger cubes.",
        level="median",
        family="partial_multi_occluder",
        objects=(
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                pos=_x_adjacent_pos((0.020, 0.023, 0.027), gap=0.004, y=0.032),
                size=(0.020, 0.023, 0.027),
                rgba=(0.15, 0.55, 0.95, 1.0),
                mass=0.12,
            ),
            GeomSpec(
                body_name="clutter_01",
                geom_name="clutter_01",
                pos=_negative_y_adjacent_pos((0.019, 0.020, 0.025), gap=0.004, x=-0.018),
                size=(0.019, 0.020, 0.025),
                rgba=(0.95, 0.62, 0.12, 1.0),
                mass=0.11,
            ),
        ),
    ),
    "median_full_multi_occlusion": EasyTaskCase(
        name="median_full_multi_occlusion",
        description="Pick up a cube fully occluded from the home view by multiple larger cubes.",
        level="median",
        family="full_multi_occluder",
        objects=(
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                pos=_x_adjacent_pos((0.022, 0.028, 0.052), gap=0.003, y=0.032),
                size=(0.022, 0.028, 0.052),
                rgba=(0.15, 0.55, 0.95, 1.0),
                mass=0.14,
            ),
            GeomSpec(
                body_name="clutter_01",
                geom_name="clutter_01",
                pos=_x_adjacent_pos((0.021, 0.026, 0.048), gap=0.004, y=-0.036),
                size=(0.021, 0.026, 0.048),
                rgba=(0.95, 0.62, 0.12, 1.0),
                mass=0.13,
            ),
            GeomSpec(
                body_name="clutter_02",
                geom_name="clutter_02",
                pos=_y_adjacent_pos((0.018, 0.021, 0.026), gap=0.004, x=0.022),
                size=(0.018, 0.021, 0.026),
                rgba=(0.30, 0.78, 0.32, 1.0),
                mass=0.11,
            ),
        ),
        # Keep the robot-side edge at x=0.13 m and extend only the far edge
        # from x=0.33 m to x=0.45 m. Target and blocker poses stay unchanged;
        # the extra support area isolates platform-boundary planning from the
        # adaptive pre-contact experiment.
        # 保持机械臂一侧的 x=0.13 m 边界不变，只把远端从 x=0.33 m
        # 扩展到 x=0.45 m。目标和障碍位姿不变，新增支撑区域仅用于排除
        # 平台边界对自适应预接触实验的干扰。
        platform_pos=(0.29, 0.0, 0.025),
        platform_size=(0.16, 0.27, 0.025),
    ),
    "complex_five_occluders": EasyTaskCase(
        name="complex_five_occluders",
        description=(
            "Active-view demonstration with three large direct occluders and "
            "two farther large workspace obstacles."
        ),
        level="demo",
        family="five_large_occluders",
        objects=(
            # 三个高障碍在 HOME 腕部相机和目标之间形成不重叠的遮挡墙；
            # Y 方向保留小间隙，兼顾有效接触动力学和较强遮挡。
            GeomSpec(
                body_name="clutter_00",
                geom_name="clutter_00",
                pos=_x_adjacent_pos((0.022, 0.023, 0.050), gap=0.006, y=0.0),
                size=(0.022, 0.023, 0.050),
                rgba=(0.15, 0.55, 0.95, 1.0),
                mass=0.16,
            ),
            GeomSpec(
                body_name="clutter_01",
                geom_name="clutter_01",
                pos=_x_adjacent_pos((0.020, 0.020, 0.046), gap=0.007, y=0.048),
                size=(0.020, 0.020, 0.046),
                rgba=(0.95, 0.62, 0.12, 1.0),
                mass=0.14,
            ),
            GeomSpec(
                body_name="clutter_02",
                geom_name="clutter_02",
                pos=_x_adjacent_pos((0.020, 0.020, 0.046), gap=0.007, y=-0.048),
                size=(0.020, 0.020, 0.046),
                rgba=(0.30, 0.78, 0.32, 1.0),
                mass=0.14,
            ),
            # 远处障碍不直接遮住目标，但会约束侧视路径，使扫描任务不再简单。
            GeomSpec(
                body_name="clutter_03",
                geom_name="clutter_03",
                pos=(0.210, 0.150, _box_z(0.040)),
                size=(0.026, 0.030, 0.040),
                rgba=(0.68, 0.38, 0.90, 1.0),
                mass=0.16,
            ),
            GeomSpec(
                body_name="clutter_04",
                geom_name="clutter_04",
                pos=(0.205, -0.150, _box_z(0.038)),
                size=(0.028, 0.028, 0.038),
                rgba=(0.12, 0.72, 0.74, 1.0),
                mass=0.15,
            ),
        ),
    ),
}


DEFAULT_TRAINING_CASES = (
    "single_cube",
    "adjacent_touching",
    "y_adjacent_touching",
    "x_partial_occlusion",
    "y_partial_occlusion",
    "full_occlusion",
    "median_partial_multi_occlusion",
    "median_full_multi_occlusion",
)


def instantiate_case(case: EasyTaskCase, seed: int | None = None) -> SceneInstance:
    """实例化标准场景或可复现的随机场景。

    输入：
        case：CASES 中的 Easy/Median 模板。
        seed：None 保持标准几何；整数会施加小幅工作区平移、尺寸变化和
            不破坏任务语义的切向扰动。

    输出：
        可写入 MJCF 的 SceneInstance。随机化仅用于环境生成，不暴露给运行时策略。
    """

    canonical_target_pos = (
        case.target_pos[0],
        case.target_pos[1],
        _box_z(case.target_size[2]),
    )
    if seed is None:
        return SceneInstance(case, None, canonical_target_pos, case.target_size, case.objects)
    import numpy as np

    rng = np.random.default_rng(int(seed))
    target_pos = (
        canonical_target_pos[0] + float(rng.uniform(-0.008, 0.008)),
        canonical_target_pos[1] + float(rng.uniform(-0.018, 0.018)),
        canonical_target_pos[2],
    )
    objects: list[GeomSpec] = []
    for index, spec in enumerate(case.objects):
        scale_xy = float(rng.uniform(0.90, 1.10))
        scale_z = float(rng.uniform(0.92, 1.12))
        size = (spec.size[0] * scale_xy, spec.size[1] * scale_xy, spec.size[2] * scale_z)
        relative = [spec.pos[0] - canonical_target_pos[0], spec.pos[1] - canonical_target_pos[1]]
        # 切向扰动只改变可见边界，不允许障碍穿过目标；主分离轴保持不变，
        # 从而保留相邻和遮挡任务的语义。
        if abs(relative[0]) >= abs(relative[1]):
            sign = -1.0 if relative[0] < 0.0 else 1.0
            gap = max(0.002, abs(relative[0]) - case.target_size[0] - spec.size[0])
            relative[0] = sign * (case.target_size[0] + gap + size[0])
            relative[1] += float(rng.uniform(-0.006, 0.006))
        else:
            sign = -1.0 if relative[1] < 0.0 else 1.0
            gap = max(0.002, abs(relative[1]) - case.target_size[1] - spec.size[1])
            relative[1] = sign * (case.target_size[1] + gap + size[1])
            relative[0] += float(rng.uniform(-0.006, 0.006))
        pos = (
            target_pos[0] + relative[0],
            target_pos[1] + relative[1],
            _box_z(size[2]),
        )
        objects.append(
            GeomSpec(
                body_name=spec.body_name,
                geom_name=spec.geom_name,
                pos=pos,
                size=size,
                rgba=spec.rgba,
                mass=spec.mass * float(rng.uniform(0.9, 1.1)),
            )
        )
    return SceneInstance(case, int(seed), target_pos, case.target_size, tuple(objects))


def _fmt(values: tuple[float, ...]) -> str:
    return " ".join(f"{value:.6f}" for value in values)


def ensure_model_links(out_dir: Path) -> None:
    """创建本地模型链接，使 easy-task XML 的引用路径保持简单。

    输入：
        out_dir：生成 XML 的目录。

    输出：
        指向 core/model/so101_new_calib.xml 和 assets/ 的符号链接；
        已存在时保持不变。
    """

    out_dir.mkdir(parents=True, exist_ok=True)
    links = {
        out_dir / "so101_new_calib.xml": CORE_MODEL / "so101_new_calib.xml",
        out_dir / "assets": CORE_MODEL / "assets",
    }
    for link, target in links.items():
        if link.is_symlink():
            # Project cleanup may move ``core/model`` while leaving an old
            # absolute symlink in ``scenes/model``. Replace broken or stale
            # links so a generated scene remains directly runnable.
            # 项目整理可能移动 ``core/model``，但在 ``scenes/model`` 留下
            # 旧的绝对路径链接。重建失效或过期链接，保证生成场景可直接运行。
            if link.resolve(strict=False) == target.resolve(strict=False) and target.exists():
                continue
            link.unlink()
        elif link.exists():
            continue
        link.symlink_to(target, target_is_directory=target.is_dir())


def _remove_existing_task_objects(worldbody: ET.Element) -> None:
    for body in list(worldbody.findall("body")):
        name = body.get("name", "")
        if name in {"obst_a", "obst_b", "obst_c"} or name.startswith("clutter_"):
            worldbody.remove(body)


def _set_include(root: ET.Element) -> None:
    include = root.find("include")
    if include is None:
        include = ET.Element("include", {"file": INCLUDE_FROM_EASY_MODEL})
        root.insert(0, include)
    else:
        include.set("file", INCLUDE_FROM_EASY_MODEL)


def _set_platform_friction(worldbody: ET.Element) -> None:
    platform_geom = worldbody.find("./geom[@name='platform']")
    if platform_geom is not None:
        platform_geom.set("friction", cfg.PLATFORM_FRICTION)


def _set_platform_geometry(worldbody: ET.Element, case: EasyTaskCase) -> None:
    """Apply an optional scene-level platform override.

    Inputs / 输入:
        ``worldbody`` from the base MJCF and one reusable scene definition.
        基础 MJCF 的 ``worldbody`` 与通用场景定义。

    Output / 输出:
        Updates only the static ``platform`` geom when both optional fields are
        present. Target and obstacle poses are never changed here.
        仅在两个字段都存在时更新静态平台，不修改目标或障碍位姿。
    """

    if case.platform_pos is None and case.platform_size is None:
        return
    if case.platform_pos is None or case.platform_size is None:
        raise ValueError(
            f"case {case.name!r} must define platform_pos and platform_size together"
        )
    platform_geom = worldbody.find("./geom[@name='platform']")
    if platform_geom is None:
        raise RuntimeError("platform geom not found in base scene")
    platform_geom.set("pos", _fmt(case.platform_pos))
    platform_geom.set("size", _fmt(case.platform_size))


def _set_target_cube(
    worldbody: ET.Element,
    target_pos: tuple[float, float, float],
    target_size: tuple[float, float, float],
) -> None:
    target_body = worldbody.find("./body[@name='target_body']")
    if target_body is None:
        raise RuntimeError("target_body not found in base scene")
    target_body.set("pos", _fmt(target_pos))
    for geom in list(target_body.findall("geom")):
        if geom.get("name") != "target":
            target_body.remove(geom)
    target_geom = target_body.find("./geom[@name='target']")
    if target_geom is None:
        raise RuntimeError("target geom not found in base scene")
    target_geom.set("name", "target")
    target_geom.set("type", "box")
    target_geom.set("size", _fmt(target_size))
    target_geom.set("material", "targetmat")
    target_geom.set("mass", "0.060000")
    target_geom.set("friction", "6.0 0.1 0.003")
    target_geom.set("condim", "6")
    target_geom.set("priority", "1")
    target_geom.set("solref", "0.0025 1")
    target_geom.set("solimp", "0.995 0.999 0.0001")
    target_geom.attrib.pop("pos", None)
    target_geom.attrib.pop("quat", None)


def _add_task_object(worldbody: ET.Element, spec: GeomSpec) -> None:
    body = ET.SubElement(
        worldbody,
        "body",
        {
            "name": spec.body_name,
            "pos": _fmt(spec.pos),
        },
    )
    ET.SubElement(body, "freejoint", {"name": f"{spec.body_name}_free"})
    ET.SubElement(
        body,
        "geom",
        {
            "name": spec.geom_name,
            "type": "box",
            "size": _fmt(spec.size),
            "rgba": _fmt(spec.rgba),
            "mass": f"{spec.mass:.6f}",
            "friction": "1.5 0.03 0.001",
            "condim": "6",
            "priority": "1",
            "solref": "0.006 1",
            "solimp": "0.95 0.995 0.0005",
        },
    )


def _contact_element(root: ET.Element) -> ET.Element:
    """返回 MJCF contact 节点；不存在时创建。

    输入：解析后的 MJCF 根节点。

    输出：用于显式 geom-pair 覆盖的唯一 `<contact>` 节点。
    """

    contact = root.find("contact")
    if contact is None:
        contact = ET.Element("contact")
        worldbody = root.find("worldbody")
        if worldbody is None:
            root.append(contact)
        else:
            root.insert(list(root).index(worldbody), contact)
    return contact


def _set_platform_clutter_pairs(root: ET.Element, case: EasyTaskCase) -> None:
    """为平台与障碍接触设置明确的低摩擦测试参数。

    输入：
        root：解析后的 MJCF 根节点。
        case：需要写入障碍 contact pair 的确定性场景定义。

    输出：
        原地修改 MJCF。该 A/B 测试接口只影响平台与非目标物体的接触，
        夹爪/障碍和目标/障碍仍使用各自 geom 参数。
    """

    contact = _contact_element(root)
    existing = {
        (pair.get("geom1"), pair.get("geom2"))
        for pair in contact.findall("pair")
    }
    for spec in case.objects:
        key = ("platform", spec.geom_name)
        if key in existing:
            continue
        ET.SubElement(
            contact,
            "pair",
            {
                "geom1": "platform",
                "geom2": spec.geom_name,
                "condim": PLATFORM_CLUTTER_PAIR_CONDIM,
                "friction": PLATFORM_CLUTTER_PAIR_FRICTION,
                "solref": "0.006 1",
                "solimp": "0.95 0.995 0.0005",
            },
        )


def build_case_xml(
    case: EasyTaskCase,
    out_dir: Path,
    *,
    instance: SceneInstance | None = None,
) -> Path:
    """写入一个 easy-task MJCF 文件。

    输入：
        case：Easy/Median 场景模板。
        out_dir：输出目录。
        instance：可选随机实例；省略时使用标准几何。

    输出：
        生成 XML 的路径。
    """

    instance = instance or instantiate_case(case)
    ensure_model_links(out_dir)
    tree = ET.parse(BASE_XML)
    root = tree.getroot()
    _set_include(root)
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("worldbody not found in base scene")
    _remove_existing_task_objects(worldbody)
    _set_platform_friction(worldbody)
    _set_platform_geometry(worldbody, case)
    _set_target_cube(worldbody, instance.target_pos, instance.target_size)
    for spec in instance.objects:
        _add_task_object(worldbody, spec)
    concrete_case = EasyTaskCase(
        case.name,
        case.description,
        instance.objects,
        level=case.level,
        family=case.family,
        target_size=instance.target_size,
        target_pos=instance.target_pos,
        platform_pos=case.platform_pos,
        platform_size=case.platform_size,
    )
    _set_platform_clutter_pairs(root, concrete_case)
    root.set("model", f"benchmark_{instance.scene_instance_id}")
    filename = f"{case.name}.xml" if instance.seed is None else f"{instance.scene_instance_id}.xml"
    output = out_dir / filename
    tree.write(output, encoding="unicode")
    if instance.seed is not None:
        output.with_suffix(".scene.json").write_text(
            json.dumps(instance.metadata(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
    return output


def make_parser() -> argparse.ArgumentParser:
    """定义场景选择、输出目录和可复现随机化命令行接口。"""

    parser = argparse.ArgumentParser(description="Generate deterministic or seeded Easy/Median MJCF scenes.")
    parser.add_argument("--case", choices=sorted(CASES), help="Generate only one case.")
    parser.add_argument("--out-dir", type=Path, default=SCENES_DIR / "model")
    parser.add_argument("--randomize", action="store_true", help="Generate a seeded scene variation instead of the canonical XML.")
    parser.add_argument("--seed", type=int, default=0, help="Scene seed used with --randomize.")
    return parser


def main() -> int:
    """解析参数，实例化所选模板并写出 XML。"""

    args = make_parser().parse_args()
    selected = [CASES[args.case]] if args.case else [CASES[name] for name in sorted(CASES)]
    for case in selected:
        instance = instantiate_case(case, args.seed if args.randomize else None)
        path = build_case_xml(case, args.out_dir, instance=instance)
        print(f"{instance.scene_instance_id}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
