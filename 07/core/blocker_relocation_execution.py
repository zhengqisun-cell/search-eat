"""Execute observation-planned blocker pickup and relocation in MuJoCo.

在 MuJoCo 中执行由观测信息规划的障碍夹取与搬移。

Inputs:
    A :class:`blocker_relocation.RelocationPlan`, observed occupancies, current
    robot state, and segmentation-derived geom names.

Outputs:
    A JSON-compatible result describing IK errors, contacts, and failure stage.
    Object body/qpos truth is not used for action selection or verification.

输入：
    搬移计划、RGB-D/segmentation 构建的障碍占用、机器人状态与 geom 名称。
输出：
    JSON 可序列化的阶段、IK 误差、接触和夹持保持结果。决策不读取物体 qpos 真值。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

import config as cfg
import evaluate_grasp_shapes as eval_shapes
import observed_path_safety
from blocker_relocation import RelocationPlan, support_anchored_pickup_height
from clutter_perception import ClutterAABB, blocker_name_from_geom
from observed_occupancy import ObservedOccupancy, corridor_intersects


@dataclass
class _RelocationRuntime:
    """Prepared execution-only state shared by relocation phases.

    Inputs / 输入:
        Robot/model handles, observation-derived plan geometry, contact guards,
        and the selected blocker geom IDs.
    Output / 输出:
        One named context that prevents phase helpers from growing long,
        order-sensitive argument lists.
    """

    mujoco: object
    model: object
    data: object
    plan: RelocationPlan
    blocker: ClutterAABB
    viewer: object
    selected_ids: set[int]
    watched_ids: set[int]
    approach_guard: object
    transit_guard: object
    descend_guard: object
    placement_guard: object
    fixed_site_id: int
    gripper_body_id: int
    jaw: np.ndarray
    engage: np.ndarray
    approach: np.ndarray
    ik_errors: dict[str, float] = field(default_factory=dict)
    ik_rotation_errors: dict[str, float] = field(default_factory=dict)


@dataclass
class _PickupOutcome:
    """Successful pickup state required by transit, placement, and release."""

    q_lift: np.ndarray
    closed_grip: float
    selected_contacts: list[str]
    close_support: dict[str, object]
    lift_support: dict[str, object]
    pickup_touch: list[str]
    close_diagnostics: dict[str, object]


def blocker_geom_ids(model, blocker_name: str) -> set[int]:
    """Implement the module's blocker geom ids operation.

    实现本模块的障碍`geom``ids`功能。

    English contract / 英文契约:
        Purpose: ``blocker_geom_ids`` implements the blocker geom ids step.
        Inputs: ``model``, ``blocker_name``.
        Output: Returns ``set[int]``.
        Flow: directly calls ``set``, ``range``, ``model.geom``, ``name.startswith``, ``blocker_name_from_geom``, ``result.add``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``blocker_geom_ids`` 实现障碍`geom``ids`步骤。
        输入：``model``、``blocker_name``。
        输出：返回 ``set[int]``。
        流程：直接调用 ``set``、``range``、``model.geom``、``name.startswith``、``blocker_name_from_geom``、``result.add``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    result = set()
    for geom_id in range(model.ngeom):
        name = model.geom(geom_id).name or ""
        if name.startswith("clutter_") and blocker_name_from_geom(name) == blocker_name:
            result.add(int(geom_id))
    return result


def _guard_for_geoms(model, data, watched: set[int]):
    """Return the zero-argument guard required by move_to/settle.

    English contract / 英文契约:
        Purpose: ``_guard_for_geoms`` implements the guard for geoms step.
        Inputs: ``model``, ``data``, ``watched``.
        Output: Returns explicit-path values shaped as: referenced runtime value.
        Flow: directly calls no direct calls; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_guard_for_geoms`` 实现守卫`for``geoms`步骤。
        输入：``model``、``data``、``watched``。
        输出：返回显式路径产生的值，形式为：运行时引用值。
        流程：直接调用 无直接调用；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    def guard():
        """Implement the module's guard operation.

        实现本模块的守卫功能。

        English contract / 英文契约:
            Purpose: ``_guard_for_geoms.guard`` implements the guard step.
            Inputs: none.
            Output: Returns explicit-path values shaped as: called-function result.
            Flow: directly calls ``eval_shapes.robot_contacts_with_geoms``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``_guard_for_geoms.guard`` 实现守卫步骤。
            输入：无。
            输出：返回显式路径产生的值，形式为：函数调用结果。
            流程：直接调用 ``eval_shapes.robot_contacts_with_geoms``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return eval_shapes.robot_contacts_with_geoms(model, data, watched, max_distance=0.0)

    return guard


def _pickup_descend_guard(model, data, unsafe_ids: set[int], selected_ids: set[int]):
    """Stop at first blocker touch while rejecting every unsafe contact.

    Output is a zero-argument callback for ``move_to``. A dictionary with
    ``selected_contact`` means the pickup surface has been reached and closing
    may begin; ``unsafe_contact`` remains a hard failure.

    English contract / 英文契约:
        Purpose: ``_pickup_descend_guard`` implements the pickup descend guard step.
        Inputs: ``model``, ``data``, ``unsafe_ids``, ``selected_ids``.
        Output: Returns explicit-path values shaped as: referenced runtime value.
        Flow: directly calls no direct calls; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_pickup_descend_guard`` 实现`pickup``descend`守卫步骤。
        输入：``model``、``data``、``unsafe_ids``、``selected_ids``。
        输出：返回显式路径产生的值，形式为：运行时引用值。
        流程：直接调用 无直接调用；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    def guard():
        """Implement the module's guard operation.

        实现本模块的守卫功能。

        English contract / 英文契约:
            Purpose: ``_pickup_descend_guard.guard`` implements the guard step.
            Inputs: none.
            Output: Returns explicit-path values shaped as: dictionary, literal value.
            Flow: directly calls ``eval_shapes.robot_contacts_with_geoms``; contains 2 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``_pickup_descend_guard.guard`` 实现守卫步骤。
            输入：无。
            输出：返回显式路径产生的值，形式为：字典、常量值。
            流程：直接调用 ``eval_shapes.robot_contacts_with_geoms``；包含 2 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        unsafe = eval_shapes.robot_contacts_with_geoms(model, data, unsafe_ids, max_distance=0.0)
        if unsafe:
            return {"unsafe_contact": unsafe}
        selected = eval_shapes.robot_contacts_with_geoms(model, data, selected_ids, max_distance=0.0)
        if selected:
            return {"selected_contact": selected}
        return None

    return guard


def _selected_platform_contacts(model, data, selected_ids: set[int]) -> list[str]:
    """Return support contacts between the carried blocker and platform.

    English contract / 英文契约:
        Purpose: ``_selected_platform_contacts`` implements the selected platform contacts step.
        Inputs: ``model``, ``data``, ``selected_ids``.
        Output: Returns ``list[str]``.
        Flow: directly calls ``int``, ``model.geom``, ``range``, ``float``, ``labels.append``, ``sorted``; contains 3 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_selected_platform_contacts`` 实现`selected``platform``contacts`步骤。
        输入：``model``、``data``、``selected_ids``。
        输出：返回 ``list[str]``。
        流程：直接调用 ``int``、``model.geom``、``range``、``float``、``labels.append``、``sorted``；包含 3 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    platform_id = int(model.geom("platform").id)
    labels: list[str] = []
    for index in range(data.ncon):
        contact = data.contact[index]
        first, second = int(contact.geom1), int(contact.geom2)
        selected = second if first == platform_id and second in selected_ids else None
        if second == platform_id and first in selected_ids:
            selected = first
        if selected is None or float(contact.dist) > 0.0:
            continue
        labels.append(
            f"{model.geom(selected).name}<->platform dist={float(contact.dist):.6f}"
        )
    return sorted(set(labels))


def _placement_descend_guard(model, data, unsafe_ids: set[int], selected_ids: set[int]):
    """Stop placement descent on support while preserving collision guards.

    English contract / 英文契约:
        Purpose: ``_placement_descend_guard`` implements the placement descend guard step.
        Inputs: ``model``, ``data``, ``unsafe_ids``, ``selected_ids``.
        Output: Returns explicit-path values shaped as: referenced runtime value.
        Flow: directly calls no direct calls; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_placement_descend_guard`` 实现`placement``descend`守卫步骤。
        输入：``model``、``data``、``unsafe_ids``、``selected_ids``。
        输出：返回显式路径产生的值，形式为：运行时引用值。
        流程：直接调用 无直接调用；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    def guard():
        """Implement the module's guard operation.

        实现本模块的守卫功能。

        English contract / 英文契约:
            Purpose: ``_placement_descend_guard.guard`` implements the guard step.
            Inputs: none.
            Output: Returns explicit-path values shaped as: dictionary, literal value.
            Flow: directly calls ``eval_shapes.robot_contacts_with_geoms``, ``_selected_platform_contacts``; contains 2 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``_placement_descend_guard.guard`` 实现守卫步骤。
            输入：无。
            输出：返回显式路径产生的值，形式为：字典、常量值。
            流程：直接调用 ``eval_shapes.robot_contacts_with_geoms``、``_selected_platform_contacts``；包含 2 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        unsafe = eval_shapes.robot_contacts_with_geoms(model, data, unsafe_ids, max_distance=0.0)
        if unsafe:
            return {"unsafe_contact": unsafe}
        support = _selected_platform_contacts(model, data, selected_ids)
        if support:
            return {"placement_support": support}
        return None

    return guard


def pickup_pad_contact_is_tolerable(label: str) -> bool:
    """Allow only shallow selected-blocker contact on an actual finger pad.

    English contract / 英文契约:
        Purpose: ``pickup_pad_contact_is_tolerable`` implements the pickup pad contact is tolerable step.
        Inputs: ``label``.
        Output: Returns ``bool``.
        Flow: directly calls ``str``, ``any``, ``max``, ``float``, ``text.rsplit``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``pickup_pad_contact_is_tolerable`` 实现`pickup``pad`接触`is``tolerable`步骤。
        输入：``label``。
        输出：返回 ``bool``。
        流程：直接调用 ``str``、``any``、``max``、``float``、``text.rsplit``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    text = str(label)
    if not any(name in text for name in ("fixed_pad_col", "moving_pad_col")):
        return False
    try:
        penetration = max(0.0, -float(text.rsplit(" dist=", 1)[1]))
    except (IndexError, ValueError):
        return False
    return penetration <= max(0.0, -float(cfg.PRECLOSE_COLLISION_DISTANCE))


def _pickup_approach_guard(model, data, unsafe_ids: set[int], selected_ids: set[int]):
    """Guard pregrasp motion while tolerating numerical pad seating.

    Target and unrelated clutter remain zero-tolerance. On the selected blocker,
    only pad contact within the existing pre-close numerical tolerance is
    ignored; root/link contact and deeper pad penetration stop immediately.

    English contract / 英文契约:
        Purpose: ``_pickup_approach_guard`` implements the pickup approach guard step.
        Inputs: ``model``, ``data``, ``unsafe_ids``, ``selected_ids``.
        Output: Returns explicit-path values shaped as: referenced runtime value.
        Flow: directly calls no direct calls; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_pickup_approach_guard`` 实现`pickup`接近守卫步骤。
        输入：``model``、``data``、``unsafe_ids``、``selected_ids``。
        输出：返回显式路径产生的值，形式为：运行时引用值。
        流程：直接调用 无直接调用；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    def guard():
        """Implement the module's guard operation.

        实现本模块的守卫功能。

        English contract / 英文契约:
            Purpose: ``_pickup_approach_guard.guard`` implements the guard step.
            Inputs: none.
            Output: Returns explicit-path values shaped as: boolean expression, referenced runtime value.
            Flow: directly calls ``eval_shapes.robot_contacts_with_geoms``, ``pickup_pad_contact_is_tolerable``; contains 1 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``_pickup_approach_guard.guard`` 实现守卫步骤。
            输入：无。
            输出：返回显式路径产生的值，形式为：布尔表达式、运行时引用值。
            流程：直接调用 ``eval_shapes.robot_contacts_with_geoms``、``pickup_pad_contact_is_tolerable``；包含 1 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        unsafe = eval_shapes.robot_contacts_with_geoms(model, data, unsafe_ids, max_distance=0.0)
        if unsafe:
            return unsafe
        selected = eval_shapes.robot_contacts_with_geoms(model, data, selected_ids, max_distance=0.0)
        hard = [label for label in selected if not pickup_pad_contact_is_tolerable(label)]
        return hard or None

    return guard


def _pickup_geometry(
    occupancy: ObservedOccupancy,
    jaw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a side-centred blocker pickup from observed support geometry.

    A top-only RGB-D cloud can place the robust Z median near the top face.
    Blockers are known to rest on the robot-known platform, so the side grasp
    height is anchored halfway between that support plane and the highest
    observed surface. No simulator object pose or geometry size is used.

    仅观测到顶面时，robust Z 中位数会把抓取点误放到物体顶部。
    障碍放置在机器人已知的平台支撑面上，因此侧面中心高度由支撑面
    与最高观测表面估计，不读取仿真物体位姿或 geom 尺寸。

    English contract / 英文契约:
        Purpose: ``_pickup_geometry`` implements the pickup geometry step.
        Inputs: ``occupancy``, ``jaw``.
        Output: Returns ``tuple[np.ndarray, np.ndarray]``.
        Flow: directly calls ``np.asarray``, ``eval_shapes.target_extent_from_cloud``, ``float``, ``support_anchored_pickup_height``, ``np.array``, ``getattr``; contains 0 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_pickup_geometry`` 实现`pickup`几何步骤。
        输入：``occupancy``、``jaw``。
        输出：返回 ``tuple[np.ndarray, np.ndarray]``。
        流程：直接调用 ``np.asarray``、``eval_shapes.target_extent_from_cloud``、``float``、``support_anchored_pickup_height``、``np.array``、``getattr``；包含 0 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    points = np.asarray(occupancy.robust_points, dtype=np.float64)
    extent = eval_shapes.target_extent_from_cloud(points, jaw)
    center = np.asarray(extent["center"], dtype=np.float64)
    engage = center - jaw * (float(extent["half"]) + eval_shapes.GRASP_GAP + eval_shapes.PRECLOSE_CLEARANCE)
    engage[2] = support_anchored_pickup_height(occupancy)
    approach = engage + np.array(
        [0.0, 0.0, float(getattr(cfg, "BLOCKER_RELOCATION_APPROACH_DZ", 0.020))],
        dtype=np.float64,
    )
    return engage, approach


def blocker_pad_support(contact_labels: Iterable[str]) -> dict[str, object]:
    """Classify whether the selected blocker is supported by both finger pads.

    输入：`robot_contacts_with_geoms()` 返回的当前障碍接触文本。
    输出：定夹垫、动夹垫的接触列表以及双侧夹持布尔值。

    Root-link contact is deliberately excluded: touching ``fixed_root_col`` or
    ``moving_root_col`` cannot prove that the blocker is securely pinched.
    根部碰撞不算有效夹持；只有两个 pad 都接触才返回 bilateral=True。

    English contract / 英文契约:
        Purpose: ``blocker_pad_support`` implements the blocker pad support step.
        Inputs: ``contact_labels``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``str``, ``bool``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``blocker_pad_support`` 实现障碍`pad`支撑步骤。
        输入：``contact_labels``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``str``、``bool``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    labels = [str(label) for label in contact_labels]
    fixed = [label for label in labels if "fixed_pad_col" in label]
    moving = [label for label in labels if "moving_pad_col" in label]
    return {
        "bilateral": bool(fixed and moving),
        "fixed_pad_contacts": fixed,
        "moving_pad_contacts": moving,
    }


def _retention_result(model, data, selected_ids: set[int]) -> tuple[list[str], dict[str, object]]:
    """Read current selected-blocker contacts and summarize pad retention.

    English contract / 英文契约:
        Purpose: ``_retention_result`` implements the retention result step.
        Inputs: ``model``, ``data``, ``selected_ids``.
        Output: Returns ``tuple[list[str], dict[str, object]]``.
        Flow: directly calls ``eval_shapes.robot_contacts_with_geoms``, ``blocker_pad_support``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_retention_result`` 实现`retention`结果步骤。
        输入：``model``、``data``、``selected_ids``。
        输出：返回 ``tuple[list[str], dict[str, object]]``。
        流程：直接调用 ``eval_shapes.robot_contacts_with_geoms``、``blocker_pad_support``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    contacts = eval_shapes.robot_contacts_with_geoms(model, data, selected_ids, max_distance=0.0)
    return contacts, blocker_pad_support(contacts)


@contextmanager
def force_controlled_gripper(model):
    """Temporarily release the gripper position servo for force closure.

    输入：包含 ``gripper`` actuator 的 MuJoCo 模型。
    输出：上下文退出时恢复原 actuator gain/bias；异常时同样恢复。

    The normal position actuator otherwise keeps commanding ``GRIP_OPEN`` and
    opposes ``GFC``. Target grasp execution already uses this force-controlled
    interval; blocker pickup must use the same actuator semantics so the moving
    pad can seat the object against the fixed pad.

    普通位置伺服会继续维持 ``GRIP_OPEN``，与闭合力 ``GFC`` 对抗。目标抓取
    已采用该力控区间；障碍搬移也必须使用相同语义，才能让活动夹垫把物体
    稳定压向固定夹垫。

    English contract / 英文契约:
        Purpose: ``force_controlled_gripper`` implements the force controlled gripper step.
        Inputs: ``model``.
        Output: Returns ``None``.
        Flow: directly calls ``model.actuator``, ``float``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``force_controlled_gripper`` 实现`force``controlled``gripper`步骤。
        输入：``model``。
        输出：返回 ``None``。
        流程：直接调用 ``model.actuator``、``float``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    actuator_id = model.actuator("gripper").id
    gain = float(model.actuator_gainprm[actuator_id][0])
    bias = float(model.actuator_biasprm[actuator_id][1])
    model.actuator_gainprm[actuator_id][0] = 0.0
    model.actuator_biasprm[actuator_id][1] = 0.0
    try:
        yield
    finally:
        model.actuator_gainprm[actuator_id][0] = gain
        model.actuator_biasprm[actuator_id][1] = bias


def _gripper_close_diagnostics(model, data, jaw: np.ndarray) -> dict[str, float]:
    """Return observed robot-only jaw closure measurements / 返回夹口闭合量。

    English contract / 英文契约:
        Purpose: ``_gripper_close_diagnostics`` implements the gripper close diagnostics step.
        Inputs: ``model``, ``data``, ``jaw``.
        Output: Returns ``dict[str, float]``.
        Flow: directly calls ``np.asarray``, ``model.site``, ``np.linalg.norm``, ``float``, ``abs``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_gripper_close_diagnostics`` 实现`gripper`闭合`diagnostics`步骤。
        输入：``model``、``data``、``jaw``。
        输出：返回 ``dict[str, float]``。
        流程：直接调用 ``np.asarray``、``model.site``、``np.linalg.norm``、``float``、``abs``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    fixed = np.asarray(data.site_xpos[model.site("fixed_pad").id], dtype=np.float64)
    moving = np.asarray(data.site_xpos[model.site("moving_pad").id], dtype=np.float64)
    delta = moving - fixed
    axis = np.asarray(jaw, dtype=np.float64)
    axis /= np.linalg.norm(axis) + 1e-9
    return {
        "close_gripper_q": float(data.qpos[5]),
        "close_pad_distance": float(np.linalg.norm(delta)),
        "close_pad_jaw_distance": float(abs(delta @ axis)),
    }


def _move_holding_blocker(mujoco, model, data, q_target, guard, *, viewer=None):
    """Move a carried blocker slowly, then damp it under continued grip force.

    输入：目标关节姿态、非目标/目标碰撞守卫和可选 viewer。
    输出：首个安全守卫事件；无事件返回 ``None``。

    The gripper position servo is released for the complete motion and settling
    interval, matching target-grasp force retention. A relocation-specific
    joint step avoids abrupt horizontal acceleration of the held blocker.

    English contract / 英文契约:
        Purpose: ``_move_holding_blocker`` implements the move holding blocker step.
        Inputs: ``mujoco``, ``model``, ``data``, ``q_target``, ``guard``, ``viewer``.
        Output: Returns explicit-path values shaped as: called-function result, referenced runtime value.
        Flow: directly calls ``force_controlled_gripper``, ``eval_shapes.move_to``, ``float``, ``getattr``, ``eval_shapes.settle``, ``int``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_move_holding_blocker`` 实现移动`holding`障碍步骤。
        输入：``mujoco``、``model``、``data``、``q_target``、``guard``、``viewer``。
        输出：返回显式路径产生的值，形式为：函数调用结果、运行时引用值。
        流程：直接调用 ``force_controlled_gripper``、``eval_shapes.move_to``、``float``、``getattr``、``eval_shapes.settle``、``int``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    with force_controlled_gripper(model):
        contacts = eval_shapes.move_to(
            mujoco,
            model,
            data,
            q_target,
            stepscale=float(getattr(cfg, "BLOCKER_RELOCATION_MOVE_STEP", 0.002)),
            force_close=eval_shapes.GFC,
            viewer=viewer,
            guard=guard,
        )
        if contacts:
            return contacts
        return eval_shapes.settle(
            mujoco,
            model,
            data,
            int(getattr(cfg, "BLOCKER_RELOCATION_HOLD_STEPS", 80)),
            force_close=eval_shapes.GFC,
            viewer=viewer,
            guard=guard,
        )


def _close_until_bilateral(
    mujoco,
    model,
    data,
    selected_ids: set[int],
    guard,
    *,
    viewer=None,
) -> tuple[object | None, list[str], dict[str, object], int]:
    """Force-close only until bilateral pad support becomes stable.

    输入：选中障碍 geom、非目标安全守卫和可选 viewer。
    输出：守卫事件、最终接触、双侧支撑摘要、实际闭合仿真步数。

    This feedback stop is the simulation counterpart of halting on measured
    motor current/contact rather than applying a fixed-duration squeeze.

    English contract / 英文契约:
        Purpose: ``_close_until_bilateral`` implements the close until bilateral step.
        Inputs: ``mujoco``, ``model``, ``data``, ``selected_ids``, ``guard``, ``viewer``.
        Output: Returns ``tuple[object | None, list[str], dict[str, object], int]``.
        Flow: directly calls ``max``, ``int``, ``getattr``, ``blocker_pad_support``, ``range``, ``eval_shapes.settle``; contains 3 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_close_until_bilateral`` 实现闭合`until``bilateral`步骤。
        输入：``mujoco``、``model``、``data``、``selected_ids``、``guard``、``viewer``。
        输出：返回 ``tuple[object | None, list[str], dict[str, object], int]``。
        流程：直接调用 ``max``、``int``、``getattr``、``blocker_pad_support``、``range``、``eval_shapes.settle``；包含 3 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    stable_required = max(
        1, int(getattr(cfg, "BLOCKER_RELOCATION_BILATERAL_STABLE_STEPS", 5))
    )
    stable = 0
    selected_contacts: list[str] = []
    support: dict[str, object] = blocker_pad_support([])
    for step in range(1, int(eval_shapes.CLOSE_STEPS) + 1):
        guard_result = eval_shapes.settle(
            mujoco,
            model,
            data,
            1,
            force_close=eval_shapes.GFC,
            viewer=viewer,
            guard=guard,
        )
        if guard_result:
            return guard_result, selected_contacts, support, step
        selected_contacts, support = _retention_result(model, data, selected_ids)
        stable = stable + 1 if bool(support["bilateral"]) else 0
        if stable >= stable_required:
            return None, selected_contacts, support, step
    return None, selected_contacts, support, int(eval_shapes.CLOSE_STEPS)


def make_reachability_checker(
    mujoco,
    model,
    data,
    blocker: ObservedOccupancy,
    target: ObservedOccupancy,
    others: Iterable[ObservedOccupancy],
):
    """Return a robot-only IK and observed-occupancy path validator.

    同一 jaw 下的 pregrasp/pickup/lift 几何与放置点无关，因此在闭包
    生命周期内只计算一次。每个放置点仍独立计算 transit IK，不放宽任何
    位置、旋转或路径安全门限。

    For one jaw direction, pregrasp, pickup, and lift are placement-invariant.
    They are cached once; transit IK remains specific to every placement.

    English contract / 英文契约:
        Purpose: ``make_reachability_checker`` implements the make reachability checker step.
        Inputs: ``mujoco``, ``model``, ``data``, ``blocker``, ``target``, ``others``.
        Output: Returns explicit-path values shaped as: referenced runtime value.
        Flow: directly calls ``list``, ``model.site``, ``model.body``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``make_reachability_checker`` 实现`make``reachability``checker`步骤。
        输入：``mujoco``、``model``、``data``、``blocker``、``target``、``others``。
        输出：返回显式路径产生的值，形式为：运行时引用值。
        流程：直接调用 ``list``、``model.site``、``model.body``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    other_items = list(others)
    fixed_site_id = model.site("fixed_pad").id
    gripper_body_id = model.body("gripper").id
    pickup_chain_cache: dict[tuple[float, ...], dict[str, object]] = {}

    def check(pickup: np.ndarray, placement: np.ndarray, jaw: np.ndarray, transit_z: float):
        """Implement the module's check operation.

        实现本模块的检查功能。

        English contract / 英文契约:
            Purpose: ``make_reachability_checker.check`` implements the check step.
            Inputs: ``pickup``, ``placement``, ``jaw``, ``transit_z``.
            Output: Returns explicit-path values shaped as: tuple.
            Flow: directly calls ``np.asarray``, ``np.round(jaw, 6).tolist``, ``np.round``, ``round``, ``float``, ``pickup_chain_cache.get``; contains 8 decision/iteration nodes.
            Side effects: may update mutable inputs or runtime objects.

        中文契约：
            用途：``make_reachability_checker.check`` 实现检查步骤。
            输入：``pickup``、``placement``、``jaw``、``transit_z``。
            输出：返回显式路径产生的值，形式为：元组。
            流程：直接调用 ``np.asarray``、``np.round(jaw, 6).tolist``、``np.round``、``round``、``float``、``pickup_chain_cache.get``；包含 8 个判断或循环节点。
            副作用：可能更新可变输入或运行时对象。
        """
        del pickup
        jaw = np.asarray(jaw, dtype=np.float64)
        cache_key = (*np.round(jaw, 6).tolist(), round(float(transit_z), 6))
        cached = pickup_chain_cache.get(cache_key)
        cache_hit = cached is not None
        if cached is None:
            engage, approach = _pickup_geometry(blocker, jaw)
            path_reason = None
            for occupancy in [target, *other_items]:
                if occupancy.name == blocker.name:
                    continue
                if corridor_intersects(
                    occupancy,
                    approach,
                    engage,
                    0.012,
                    float(min(approach[2], engage[2]) - 0.03),
                    float(max(approach[2], engage[2]) + 0.04),
                ):
                    path_reason = f"pickup_corridor:{occupancy.name}"
                    break
            if path_reason is not None:
                cached = {
                    "reachable": False,
                    "engage": engage,
                    "lift": None,
                    "q_lift": None,
                    "errors": (),
                    "rotations": (),
                    "details": {"path_reason": path_reason, "failure_stage": "pickup_corridor"},
                }
            else:
                q_pre, pre_err, pre_rot = eval_shapes.ik_site_multiseed(
                    mujoco,
                    model,
                    data,
                    fixed_site_id,
                    gripper_body_id,
                    approach,
                    jaw,
                    eval_shapes.GRIP_OPEN,
                    data.qpos[:6],
                    cfg.GEOMETRIC_PREGRASP_MAX_ERR,
                )
                q_pick, pick_err, pick_rot = eval_shapes.ik_site_multiseed(
                    mujoco,
                    model,
                    data,
                    fixed_site_id,
                    gripper_body_id,
                    engage,
                    jaw,
                    eval_shapes.GRIP_OPEN,
                    q_pre,
                    cfg.GEOMETRIC_GRASP_MAX_ERR,
                )
                lift = engage.copy()
                lift[2] = float(transit_z)
                q_lift, lift_err, lift_rot = eval_shapes.ik_site_multiseed(
                    mujoco,
                    model,
                    data,
                    fixed_site_id,
                    gripper_body_id,
                    lift,
                    jaw,
                    eval_shapes.GRIP_OPEN,
                    q_pick,
                    cfg.GEOMETRIC_GRASP_MAX_ERR,
                )
                pickup_errors = (pre_err, pick_err, lift_err)
                pickup_rotations = (pre_rot, pick_rot, lift_rot)
                pickup_reachable = bool(
                    pre_err <= cfg.GEOMETRIC_PREGRASP_MAX_ERR
                    and pick_err <= cfg.GEOMETRIC_GRASP_MAX_ERR
                    and lift_err <= cfg.GEOMETRIC_GRASP_MAX_ERR
                    and all(error <= 0.40 for error in pickup_rotations)
                )
                cached = {
                    "reachable": pickup_reachable,
                    "engage": engage,
                    "lift": lift,
                    "q_pre": q_pre,
                    "q_pick": q_pick,
                    "q_lift": q_lift,
                    "errors": pickup_errors,
                    "rotations": pickup_rotations,
                    "details": {
                        "failure_stage": (
                            "pregrasp_ik"
                            if pre_err > cfg.GEOMETRIC_PREGRASP_MAX_ERR or pre_rot > 0.40
                            else "pickup_ik"
                            if pick_err > cfg.GEOMETRIC_GRASP_MAX_ERR or pick_rot > 0.40
                            else "lift_ik"
                            if lift_err > cfg.GEOMETRIC_GRASP_MAX_ERR or lift_rot > 0.40
                            else ""
                        )
                    },
                }
            pickup_chain_cache[cache_key] = cached

        details = dict(cached["details"])
        details["pickup_cache_hit"] = cache_hit
        if not bool(cached["reachable"]):
            pickup_errors = tuple(float(value) for value in cached["errors"])
            pickup_rotations = tuple(float(value) for value in cached["rotations"])
            if pickup_errors:
                details["ik_errors"] = list(pickup_errors)
                details["ik_rotation_errors"] = list(pickup_rotations)
                details["ik_cost"] = float(sum(pickup_errors))
            return False, details

        q_pre = np.asarray(cached["q_pre"], dtype=np.float64)
        q_pick = np.asarray(cached["q_pick"], dtype=np.float64)
        lift = np.asarray(cached["lift"], dtype=np.float64)
        q_lift = np.asarray(cached["q_lift"], dtype=np.float64)
        pickup_path = observed_path_safety.check_observed_qpose_chain(
            mujoco,
            model,
            (
                np.asarray(data.qpos[:6], dtype=np.float64),
                q_pre,
                q_pick,
                q_lift,
            ),
            (blocker, target, *other_items),
            margin=float(cfg.ACTIVE_VIEW_PATH_OCCUPANCY_MARGIN),
            allowed_robot_geoms_by_occupancy={
                blocker.name: ("fixed_pad_col", "moving_pad_col"),
            },
        )
        if not pickup_path.safe:
            details.update(
                {
                    "failure_stage": "pickup_full_robot_path",
                    "path_reason": pickup_path.reason,
                    "path_blocker": pickup_path.blocker,
                    "path_robot_geom": pickup_path.robot_geom,
                }
            )
            return False, details
        transit = lift + np.array([placement[0] - blocker.center[0], placement[1] - blocker.center[1], 0.0])
        q_transit, transit_err, transit_rot = eval_shapes.ik_site_multiseed(
            mujoco,
            model,
            data,
            fixed_site_id,
            gripper_body_id,
            transit,
            jaw,
            eval_shapes.GRIP_OPEN,
            q_lift,
            cfg.GEOMETRIC_GRASP_MAX_ERR,
        )
        errors = (*cached["errors"], transit_err)
        rotations = (*cached["rotations"], transit_rot)
        reachable = bool(
            transit_err <= cfg.GEOMETRIC_GRASP_MAX_ERR
            and transit_rot <= 0.40
        )
        details.update({
            "ik_errors": [float(value) for value in errors],
            "ik_rotation_errors": [float(value) for value in rotations],
            "ik_cost": float(sum(errors)),
        })
        if not reachable:
            details["failure_stage"] = "transit_ik"
            return False, details
        transit_path = observed_path_safety.check_observed_qpose_chain(
            mujoco,
            model,
            (q_lift, q_transit),
            (target, *other_items),
            margin=float(cfg.ACTIVE_VIEW_PATH_OCCUPANCY_MARGIN),
        )
        if not transit_path.safe:
            details.update(
                {
                    "failure_stage": "transit_full_robot_path",
                    "path_reason": transit_path.reason,
                    "path_blocker": transit_path.blocker,
                    "path_robot_geom": transit_path.robot_geom,
                }
            )
            return False, details
        return reachable, details

    return check


def _relocation_failure(
    status: str,
    runtime: _RelocationRuntime | None = None,
    *,
    stage: str | None = None,
    reason: str | None = None,
    contacts=None,
    **details,
) -> dict[str, object]:
    """Build one consistent JSON-compatible relocation failure record.

    English contract / 英文契约:
        Purpose: ``_relocation_failure`` implements the relocation failure step.
        Inputs: ``status``, ``runtime``, ``stage``, ``reason``, ``contacts``, ``**details``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``dict``, ``result.update``; contains 4 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_relocation_failure`` 实现搬移`failure`步骤。
        输入：``status``、``runtime``、``stage``、``reason``、``contacts``、``**details``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``dict``、``result.update``；包含 4 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    result: dict[str, object] = {"status": status}
    if stage is not None:
        result["stage"] = stage
    if reason is not None:
        result["reason"] = reason
    if contacts is not None:
        result["contacts"] = contacts
    if runtime is not None and runtime.ik_errors:
        result["ik_errors"] = dict(runtime.ik_errors)
    result.update(details)
    return result


def _prepare_relocation_runtime(
    mujoco,
    model,
    data,
    plan: RelocationPlan,
    blocker: ClutterAABB,
    all_clutter: list[ClutterAABB],
    viewer,
) -> _RelocationRuntime | dict[str, object]:
    """Resolve observed geometry and collision guards without moving the robot.

    English contract / 英文契约:
        Purpose: ``_prepare_relocation_runtime`` implements the prepare relocation runtime step.
        Inputs: ``mujoco``, ``model``, ``data``, ``plan``, ``blocker``, ``all_clutter``, ``viewer``.
        Output: Returns ``_RelocationRuntime | dict[str, object]``.
        Flow: directly calls ``_relocation_failure``, ``blocker_geom_ids``, ``set``, ``eval_shapes.target_geom_ids``, ``watched_ids.update``, ``np.asarray``; contains 3 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_prepare_relocation_runtime`` 实现`prepare`搬移`runtime`步骤。
        输入：``mujoco``、``model``、``data``、``plan``、``blocker``、``all_clutter``、``viewer``。
        输出：返回 ``_RelocationRuntime | dict[str, object]``。
        流程：直接调用 ``_relocation_failure``、``blocker_geom_ids``、``set``、``eval_shapes.target_geom_ids``、``watched_ids.update``、``np.asarray``；包含 3 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    occupancy = blocker.occupancy
    if occupancy is None:
        return _relocation_failure(
            "blocker_pick_unavailable",
            reason="missing_robust_occupancy",
        )
    selected_ids = blocker_geom_ids(model, blocker.name)
    watched_ids = set(eval_shapes.target_geom_ids(model))
    for item in all_clutter:
        if item.name != blocker.name:
            watched_ids.update(blocker_geom_ids(model, item.name))
    jaw = np.asarray(plan.pickup_jaw, dtype=np.float64)
    engage, approach = _pickup_geometry(occupancy, jaw)
    return _RelocationRuntime(
        mujoco=mujoco,
        model=model,
        data=data,
        plan=plan,
        blocker=blocker,
        viewer=viewer,
        selected_ids=selected_ids,
        watched_ids=watched_ids,
        approach_guard=_pickup_approach_guard(model, data, watched_ids, selected_ids),
        transit_guard=_guard_for_geoms(model, data, watched_ids),
        descend_guard=_pickup_descend_guard(model, data, watched_ids, selected_ids),
        placement_guard=_placement_descend_guard(model, data, watched_ids, selected_ids),
        fixed_site_id=int(model.site("fixed_pad").id),
        gripper_body_id=int(model.body("gripper").id),
        jaw=jaw,
        engage=engage,
        approach=approach,
    )


def _execute_pickup_and_lift(
    runtime: _RelocationRuntime,
) -> _PickupOutcome | dict[str, object]:
    """Approach, close on both pads, and lift the selected blocker.

    English contract / 英文契约:
        Purpose: ``_execute_pickup_and_lift`` implements the execute pickup and lift step.
        Inputs: ``runtime``.
        Output: Returns ``_PickupOutcome | dict[str, object]``.
        Flow: directly calls ``eval_shapes.ik_site_multiseed``, ``r.ik_errors.update``, ``r.ik_rotation_errors.update``, ``_relocation_failure``, ``eval_shapes.move_to``, ``isinstance``; contains 8 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_execute_pickup_and_lift`` 实现执行`pickup``and``lift`步骤。
        输入：``runtime``。
        输出：返回 ``_PickupOutcome | dict[str, object]``。
        流程：直接调用 ``eval_shapes.ik_site_multiseed``、``r.ik_errors.update``、``r.ik_rotation_errors.update``、``_relocation_failure``、``eval_shapes.move_to``、``isinstance``；包含 8 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    r = runtime
    q_pre, pre_err, pre_rot = eval_shapes.ik_site_multiseed(
        r.mujoco, r.model, r.data, r.fixed_site_id, r.gripper_body_id,
        r.approach, r.jaw, eval_shapes.GRIP_OPEN, r.data.qpos[:6],
        cfg.GEOMETRIC_PREGRASP_MAX_ERR,
    )
    q_pick, pick_err, pick_rot = eval_shapes.ik_site_multiseed(
        r.mujoco, r.model, r.data, r.fixed_site_id, r.gripper_body_id,
        r.engage, r.jaw, eval_shapes.GRIP_OPEN, q_pre,
        cfg.GEOMETRIC_GRASP_MAX_ERR,
    )
    r.ik_errors.update(pregrasp=pre_err, pickup=pick_err)
    r.ik_rotation_errors.update(pregrasp=pre_rot, pickup=pick_rot)
    if pre_err > cfg.GEOMETRIC_PREGRASP_MAX_ERR or pick_err > cfg.GEOMETRIC_GRASP_MAX_ERR:
        return _relocation_failure("blocker_pick_unavailable", r)

    contacts = eval_shapes.move_to(
        r.mujoco, r.model, r.data, q_pre, viewer=r.viewer, guard=r.approach_guard,
    )
    if contacts:
        return _relocation_failure(
            "relocation_pick_failed", r, stage="pregrasp", contacts=contacts,
        )
    contacts = eval_shapes.move_to(
        r.mujoco, r.model, r.data, q_pick, viewer=r.viewer, guard=r.descend_guard,
    )
    if isinstance(contacts, dict) and contacts.get("unsafe_contact"):
        return _relocation_failure(
            "relocation_pick_failed",
            r,
            stage="descend",
            contacts=contacts["unsafe_contact"],
        )
    pickup_touch = contacts.get("selected_contact", []) if isinstance(contacts, dict) else []

    # Position control is disabled only while force control seats both pads.
    # 仅在力控闭合、双夹垫贴合期间释放位置伺服。
    with force_controlled_gripper(r.model):
        contacts, selected_contacts, close_support, close_steps = _close_until_bilateral(
            r.mujoco,
            r.model,
            r.data,
            r.selected_ids,
            r.transit_guard,
            viewer=r.viewer,
        )
        r.data.ctrl[5] = float(r.data.qpos[5])
    close_diagnostics: dict[str, object] = _gripper_close_diagnostics(
        r.model, r.data, r.jaw,
    )
    close_diagnostics["hold_gripper_q"] = float(r.data.ctrl[5])
    close_diagnostics["close_steps_used"] = int(close_steps)
    if contacts:
        return _relocation_failure(
            "relocation_pick_failed",
            r,
            stage="close_guard",
            contacts=contacts,
            **close_diagnostics,
        )
    if not close_support["bilateral"]:
        return _relocation_failure(
            "relocation_pick_failed",
            r,
            stage="close_bilateral",
            reason="bilateral_pad_contact_required",
            contacts=selected_contacts,
            pad_support=close_support,
            **close_diagnostics,
        )

    closed_grip = float(r.data.qpos[5])
    lift = r.engage.copy()
    lift[2] = float(r.plan.transit_z)
    q_lift, lift_err, lift_rot = eval_shapes.ik_site_multiseed(
        r.mujoco, r.model, r.data, r.fixed_site_id, r.gripper_body_id,
        lift, r.jaw, closed_grip, r.data.qpos[:6],
        cfg.GEOMETRIC_GRASP_MAX_ERR,
    )
    r.ik_errors["lift"] = lift_err
    r.ik_rotation_errors["lift"] = lift_rot
    if lift_err > cfg.GEOMETRIC_GRASP_MAX_ERR:
        return _relocation_failure("relocation_pick_failed", r, stage="lift_ik")
    contacts = _move_holding_blocker(
        r.mujoco, r.model, r.data, q_lift, r.transit_guard, viewer=r.viewer,
    )
    if contacts:
        return _relocation_failure(
            "relocation_pick_failed", r, stage="lift", contacts=contacts,
        )
    lift_contacts, lift_support = _retention_result(r.model, r.data, r.selected_ids)
    if not lift_support["bilateral"]:
        return _relocation_failure(
            "relocation_pick_failed",
            r,
            stage="lift_retention",
            reason="blocker_not_retained",
            contacts=lift_contacts,
            pad_support=lift_support,
            **close_diagnostics,
        )
    return _PickupOutcome(
        q_lift=q_lift,
        closed_grip=closed_grip,
        selected_contacts=selected_contacts,
        close_support=close_support,
        lift_support=lift_support,
        pickup_touch=pickup_touch,
        close_diagnostics=close_diagnostics,
    )


def _execute_transit_place_release(
    runtime: _RelocationRuntime,
    pickup: _PickupOutcome,
) -> dict[str, object]:
    """Transit, place on observed support, detach, and return HOME.

    English contract / 英文契约:
        Purpose: ``_execute_transit_place_release`` implements the execute transit place release step.
        Inputs: ``runtime``, ``pickup``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``r.engage.copy``, ``float``, ``eval_shapes.ik_site_multiseed``, ``_relocation_failure``, ``_move_holding_blocker``, ``_retention_result``; contains 11 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_execute_transit_place_release`` 实现执行`transit`放置`release`步骤。
        输入：``runtime``、``pickup``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``r.engage.copy``、``float``、``eval_shapes.ik_site_multiseed``、``_relocation_failure``、``_move_holding_blocker``、``_retention_result``；包含 11 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    r = runtime
    lift = r.engage.copy()
    lift[2] = float(r.plan.transit_z)
    translated_lift = lift + r.plan.translation
    q_transit, transit_err, transit_rot = eval_shapes.ik_site_multiseed(
        r.mujoco, r.model, r.data, r.fixed_site_id, r.gripper_body_id,
        translated_lift, r.jaw, pickup.closed_grip, pickup.q_lift,
        cfg.GEOMETRIC_GRASP_MAX_ERR,
    )
    r.ik_errors["transit"] = transit_err
    r.ik_rotation_errors["transit"] = transit_rot
    if transit_err > cfg.GEOMETRIC_GRASP_MAX_ERR:
        return _relocation_failure("placement_unavailable", r, stage="transit_ik")
    contacts = _move_holding_blocker(
        r.mujoco, r.model, r.data, q_transit, r.transit_guard, viewer=r.viewer,
    )
    if contacts:
        return _relocation_failure(
            "relocation_pick_failed", r, stage="transit", contacts=contacts,
        )
    transit_contacts, transit_support = _retention_result(r.model, r.data, r.selected_ids)
    if not transit_support["bilateral"]:
        return _relocation_failure(
            "relocation_pick_failed",
            r,
            stage="transit_retention",
            reason="blocker_not_retained",
            contacts=transit_contacts,
            pad_support=transit_support,
            **pickup.close_diagnostics,
        )

    place = r.engage + r.plan.translation
    place[2] -= float(getattr(cfg, "BLOCKER_RELOCATION_PLACE_SEAT_DZ", 0.010))
    q_place, place_err, place_rot = eval_shapes.ik_site_multiseed(
        r.mujoco, r.model, r.data, r.fixed_site_id, r.gripper_body_id,
        place, r.jaw, pickup.closed_grip, q_transit,
        cfg.GEOMETRIC_GRASP_MAX_ERR,
    )
    r.ik_errors["place"] = place_err
    r.ik_rotation_errors["place"] = place_rot
    if place_err > cfg.GEOMETRIC_GRASP_MAX_ERR:
        return _relocation_failure("placement_unavailable", r, stage="place_ik")
    with force_controlled_gripper(r.model):
        contacts = eval_shapes.move_to(
            r.mujoco,
            r.model,
            r.data,
            q_place,
            stepscale=float(getattr(cfg, "BLOCKER_RELOCATION_MOVE_STEP", 0.002)),
            force_close=eval_shapes.GFC,
            viewer=r.viewer,
            guard=r.placement_guard,
        )
        if not contacts:
            contacts = eval_shapes.settle(
                r.mujoco,
                r.model,
                r.data,
                int(getattr(cfg, "BLOCKER_RELOCATION_HOLD_STEPS", 80)),
                force_close=eval_shapes.GFC,
                viewer=r.viewer,
                guard=r.placement_guard,
            )
    if isinstance(contacts, dict) and contacts.get("unsafe_contact"):
        return _relocation_failure(
            "relocation_pick_failed",
            r,
            stage="place",
            contacts=contacts["unsafe_contact"],
        )
    placement_support = (
        contacts.get("placement_support", [])
        if isinstance(contacts, dict)
        else _selected_platform_contacts(r.model, r.data, r.selected_ids)
    )
    if not placement_support:
        return _relocation_failure(
            "relocation_verification_failed",
            r,
            stage="place_support",
            reason="placement_support_not_detected",
            contacts=contacts or [],
        )

    q_open = r.data.qpos[:6].copy()
    q_open[5] = eval_shapes.GRIP_OPEN
    contacts = eval_shapes.move_to(
        r.mujoco,
        r.model,
        r.data,
        q_open,
        stepscale=float(getattr(cfg, "BLOCKER_RELOCATION_MOVE_STEP", 0.002)),
        viewer=r.viewer,
        guard=r.transit_guard,
    )
    if contacts:
        return _relocation_failure(
            "relocation_pick_failed", r, stage="release", contacts=contacts,
        )
    eval_shapes.settle(r.mujoco, r.model, r.data, 80, viewer=r.viewer)

    # Retreat vertically before HOME so high-friction pads cannot drag the
    # released blocker sideways. / 回 HOME 前先垂直退离，避免夹垫横向拖物。
    q_release_retreat = q_transit.copy()
    q_release_retreat[5] = eval_shapes.GRIP_OPEN
    contacts = eval_shapes.move_to(
        r.mujoco,
        r.model,
        r.data,
        q_release_retreat,
        stepscale=float(getattr(cfg, "BLOCKER_RELOCATION_MOVE_STEP", 0.002)),
        viewer=r.viewer,
        guard=r.approach_guard,
    )
    if contacts:
        return _relocation_failure(
            "relocation_verification_failed",
            r,
            stage="release_retreat",
            reason="release_retreat_collision",
            contacts=contacts,
        )
    eval_shapes.settle(r.mujoco, r.model, r.data, 80, viewer=r.viewer)
    release_contacts = eval_shapes.robot_contacts_with_geoms(
        r.model, r.data, r.selected_ids, max_distance=0.0,
    )
    if release_contacts:
        return _relocation_failure(
            "relocation_verification_failed",
            r,
            stage="release_detachment",
            reason="released_blocker_still_touches_gripper",
            contacts=release_contacts,
        )
    home_guard = _guard_for_geoms(r.model, r.data, r.watched_ids | r.selected_ids)
    contacts = eval_shapes.move_to(
        r.mujoco,
        r.model,
        r.data,
        eval_shapes.HOME,
        viewer=r.viewer,
        guard=home_guard,
    )
    if contacts:
        return _relocation_failure(
            "relocation_verification_failed",
            r,
            stage="release_home",
            reason="released_blocker_contact_on_retreat",
            contacts=contacts,
        )
    return {
        "status": "ok",
        "strategy": "blocker_relocation",
        "blocker": r.blocker.name,
        "planned_translation": np.asarray(r.plan.translation, dtype=float).tolist(),
        "placement_center": np.asarray(r.plan.placement_center, dtype=float).tolist(),
        "selected_contacts": pickup.selected_contacts,
        "close_pad_support": pickup.close_support,
        "lift_pad_support": pickup.lift_support,
        "transit_pad_support": transit_support,
        "pickup_touch": pickup.pickup_touch,
        "release_contacts": release_contacts,
        "placement_support": placement_support,
        "ik_errors": dict(r.ik_errors),
        **pickup.close_diagnostics,
        "ik_rotation_errors": {
            name: float(value) for name, value in r.ik_rotation_errors.items()
        },
    }


def execute_relocation_plan(
    mujoco,
    model,
    data,
    plan: RelocationPlan,
    blocker: ClutterAABB,
    all_clutter: list[ClutterAABB],
    *,
    viewer=None,
) -> dict[str, object]:
    """Run prepare -> pickup/lift -> transit/place/release.

    Input / 输入:
        An observation-derived relocation plan and current observed clutter.
    Output / 输出:
        A JSON-compatible success record or the first phase-specific failure.

    English contract / 英文契约:
        Purpose: ``execute_relocation_plan`` implements the execute relocation plan step.
        Inputs: ``mujoco``, ``model``, ``data``, ``plan``, ``blocker``, ``all_clutter``, ``viewer``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``_prepare_relocation_runtime``, ``isinstance``, ``_execute_pickup_and_lift``, ``_execute_transit_place_release``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``execute_relocation_plan`` 实现执行搬移规划步骤。
        输入：``mujoco``、``model``、``data``、``plan``、``blocker``、``all_clutter``、``viewer``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``_prepare_relocation_runtime``、``isinstance``、``_execute_pickup_and_lift``、``_execute_transit_place_release``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    runtime = _prepare_relocation_runtime(
        mujoco, model, data, plan, blocker, all_clutter, viewer,
    )
    if isinstance(runtime, dict):
        return runtime
    pickup = _execute_pickup_and_lift(runtime)
    if isinstance(pickup, dict):
        return pickup
    return _execute_transit_place_release(runtime, pickup)
