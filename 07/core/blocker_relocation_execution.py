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
from typing import Iterable

import numpy as np

import config as cfg
import evaluate_grasp_shapes as eval_shapes
from blocker_relocation import RelocationPlan, support_anchored_pickup_height
from clutter_perception import ClutterAABB, blocker_name_from_geom
from observed_occupancy import ObservedOccupancy, corridor_intersects


def blocker_geom_ids(model, blocker_name: str) -> set[int]:
    result = set()
    for geom_id in range(model.ngeom):
        name = model.geom(geom_id).name or ""
        if name.startswith("clutter_") and blocker_name_from_geom(name) == blocker_name:
            result.add(int(geom_id))
    return result


def _guard_for_geoms(model, data, watched: set[int]):
    """Return the zero-argument guard required by move_to/settle."""

    def guard():
        return eval_shapes.robot_contacts_with_geoms(model, data, watched, max_distance=0.0)

    return guard


def _pickup_descend_guard(model, data, unsafe_ids: set[int], selected_ids: set[int]):
    """Stop at first blocker touch while rejecting every unsafe contact.

    Output is a zero-argument callback for ``move_to``. A dictionary with
    ``selected_contact`` means the pickup surface has been reached and closing
    may begin; ``unsafe_contact`` remains a hard failure.
    """

    def guard():
        unsafe = eval_shapes.robot_contacts_with_geoms(model, data, unsafe_ids, max_distance=0.0)
        if unsafe:
            return {"unsafe_contact": unsafe}
        selected = eval_shapes.robot_contacts_with_geoms(model, data, selected_ids, max_distance=0.0)
        if selected:
            return {"selected_contact": selected}
        return None

    return guard


def _selected_platform_contacts(model, data, selected_ids: set[int]) -> list[str]:
    """Return support contacts between the carried blocker and platform."""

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
    """Stop placement descent on support while preserving collision guards."""

    def guard():
        unsafe = eval_shapes.robot_contacts_with_geoms(model, data, unsafe_ids, max_distance=0.0)
        if unsafe:
            return {"unsafe_contact": unsafe}
        support = _selected_platform_contacts(model, data, selected_ids)
        if support:
            return {"placement_support": support}
        return None

    return guard


def pickup_pad_contact_is_tolerable(label: str) -> bool:
    """Allow only shallow selected-blocker contact on an actual finger pad."""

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
    """

    def guard():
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
    """Read current selected-blocker contacts and summarize pad retention."""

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
    """Return observed robot-only jaw closure measurements / 返回夹口闭合量。"""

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
    """

    other_items = list(others)
    fixed_site_id = model.site("fixed_pad").id
    gripper_body_id = model.body("gripper").id
    pickup_chain_cache: dict[tuple[float, ...], dict[str, object]] = {}

    def check(pickup: np.ndarray, placement: np.ndarray, jaw: np.ndarray, transit_z: float):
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

        lift = np.asarray(cached["lift"], dtype=np.float64)
        q_lift = np.asarray(cached["q_lift"], dtype=np.float64)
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
        return reachable, details

    return check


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
    """Pick the selected blocker, move it high, place it, and retreat."""

    occupancy = blocker.occupancy
    if occupancy is None:
        return {"status": "blocker_pick_unavailable", "reason": "missing_robust_occupancy"}
    selected_ids = blocker_geom_ids(model, blocker.name)
    watched_ids = set(eval_shapes.target_geom_ids(model))
    for item in all_clutter:
        if item.name != blocker.name:
            watched_ids.update(blocker_geom_ids(model, item.name))
    approach_guard = _pickup_approach_guard(model, data, watched_ids, selected_ids)
    transit_guard = _guard_for_geoms(model, data, watched_ids)
    descend_guard = _pickup_descend_guard(model, data, watched_ids, selected_ids)
    placement_guard = _placement_descend_guard(model, data, watched_ids, selected_ids)
    fixed_site_id = model.site("fixed_pad").id
    gripper_body_id = model.body("gripper").id
    jaw = np.asarray(plan.pickup_jaw, dtype=np.float64)
    engage, approach = _pickup_geometry(occupancy, jaw)
    q_pre, pre_err, pre_rot = eval_shapes.ik_site_multiseed(
        mujoco, model, data, fixed_site_id, gripper_body_id, approach, jaw,
        eval_shapes.GRIP_OPEN, data.qpos[:6], cfg.GEOMETRIC_PREGRASP_MAX_ERR,
    )
    q_pick, pick_err, pick_rot = eval_shapes.ik_site_multiseed(
        mujoco, model, data, fixed_site_id, gripper_body_id, engage, jaw,
        eval_shapes.GRIP_OPEN, q_pre, cfg.GEOMETRIC_GRASP_MAX_ERR,
    )
    errors = {"pregrasp": pre_err, "pickup": pick_err}
    if pre_err > cfg.GEOMETRIC_PREGRASP_MAX_ERR or pick_err > cfg.GEOMETRIC_GRASP_MAX_ERR:
        return {"status": "blocker_pick_unavailable", "ik_errors": errors}
    contacts = eval_shapes.move_to(mujoco, model, data, q_pre, viewer=viewer, guard=approach_guard)
    if contacts:
        return {"status": "relocation_pick_failed", "stage": "pregrasp", "contacts": contacts, "ik_errors": errors}
    contacts = eval_shapes.move_to(mujoco, model, data, q_pick, viewer=viewer, guard=descend_guard)
    if isinstance(contacts, dict) and contacts.get("unsafe_contact"):
        return {
            "status": "relocation_pick_failed",
            "stage": "descend",
            "contacts": contacts["unsafe_contact"],
            "ik_errors": errors,
        }
    pickup_touch = contacts.get("selected_contact", []) if isinstance(contacts, dict) else []

    # Match the proven target-grasp closure: position control is disabled only
    # while GFC closes the moving jaw. / 与目标抓取一致：仅闭合期间释放位置伺服。
    with force_controlled_gripper(model):
        contacts, selected_contacts, close_support, close_steps = _close_until_bilateral(
            mujoco,
            model,
            data,
            selected_ids,
            transit_guard,
            viewer=viewer,
        )
        # Latch the measured seated aperture before restoring position control.
        # Otherwise the old GRIP_OPEN command reopens the jaw during transit.
        # 恢复位置伺服前锁存实际夹紧角，避免旧 GRIP_OPEN 指令在搬运时张开夹爪。
        data.ctrl[5] = float(data.qpos[5])
    close_diagnostics = _gripper_close_diagnostics(model, data, jaw)
    close_diagnostics["hold_gripper_q"] = float(data.ctrl[5])
    close_diagnostics["close_steps_used"] = int(close_steps)
    if contacts:
        return {
            "status": "relocation_pick_failed",
            "stage": "close_guard",
            "contacts": contacts,
            "ik_errors": errors,
            **close_diagnostics,
        }
    if not close_support["bilateral"]:
        return {
            "status": "relocation_pick_failed",
            "stage": "close_bilateral",
            "reason": "bilateral_pad_contact_required",
            "contacts": selected_contacts,
            "pad_support": close_support,
            "ik_errors": errors,
            **close_diagnostics,
        }

    closed_grip = float(data.qpos[5])
    lift = engage.copy()
    lift[2] = float(plan.transit_z)
    q_lift, lift_err, lift_rot = eval_shapes.ik_site_multiseed(
        mujoco, model, data, fixed_site_id, gripper_body_id, lift, jaw,
        closed_grip, data.qpos[:6], cfg.GEOMETRIC_GRASP_MAX_ERR,
    )
    errors["lift"] = lift_err
    if lift_err > cfg.GEOMETRIC_GRASP_MAX_ERR:
        return {"status": "relocation_pick_failed", "stage": "lift_ik", "ik_errors": errors}
    contacts = _move_holding_blocker(
        mujoco, model, data, q_lift, transit_guard, viewer=viewer,
    )
    if contacts:
        return {"status": "relocation_pick_failed", "stage": "lift", "contacts": contacts, "ik_errors": errors}
    lift_contacts, lift_support = _retention_result(model, data, selected_ids)
    if not lift_support["bilateral"]:
        return {
            "status": "relocation_pick_failed",
            "stage": "lift_retention",
            "reason": "blocker_not_retained",
            "contacts": lift_contacts,
            "pad_support": lift_support,
            "ik_errors": errors,
            **close_diagnostics,
        }

    translated_lift = lift + plan.translation
    q_transit, transit_err, transit_rot = eval_shapes.ik_site_multiseed(
        mujoco, model, data, fixed_site_id, gripper_body_id, translated_lift, jaw,
        closed_grip, q_lift, cfg.GEOMETRIC_GRASP_MAX_ERR,
    )
    errors["transit"] = transit_err
    if transit_err > cfg.GEOMETRIC_GRASP_MAX_ERR:
        return {"status": "placement_unavailable", "stage": "transit_ik", "ik_errors": errors}
    contacts = _move_holding_blocker(
        mujoco, model, data, q_transit, transit_guard, viewer=viewer,
    )
    if contacts:
        return {"status": "relocation_pick_failed", "stage": "transit", "contacts": contacts, "ik_errors": errors}
    transit_contacts, transit_support = _retention_result(model, data, selected_ids)
    if not transit_support["bilateral"]:
        return {
            "status": "relocation_pick_failed",
            "stage": "transit_retention",
            "reason": "blocker_not_retained",
            "contacts": transit_contacts,
            "pad_support": transit_support,
            "ik_errors": errors,
            **close_diagnostics,
        }

    place = engage + plan.translation
    place[2] -= float(getattr(cfg, "BLOCKER_RELOCATION_PLACE_SEAT_DZ", 0.010))
    q_place, place_err, place_rot = eval_shapes.ik_site_multiseed(
        mujoco, model, data, fixed_site_id, gripper_body_id, place, jaw,
        closed_grip, q_transit, cfg.GEOMETRIC_GRASP_MAX_ERR,
    )
    errors["place"] = place_err
    if place_err > cfg.GEOMETRIC_GRASP_MAX_ERR:
        return {"status": "placement_unavailable", "stage": "place_ik", "ik_errors": errors}
    with force_controlled_gripper(model):
        contacts = eval_shapes.move_to(
            mujoco,
            model,
            data,
            q_place,
            stepscale=float(getattr(cfg, "BLOCKER_RELOCATION_MOVE_STEP", 0.002)),
            force_close=eval_shapes.GFC,
            viewer=viewer,
            guard=placement_guard,
        )
        if not contacts:
            contacts = eval_shapes.settle(
                mujoco,
                model,
                data,
                int(getattr(cfg, "BLOCKER_RELOCATION_HOLD_STEPS", 80)),
                force_close=eval_shapes.GFC,
                viewer=viewer,
                guard=placement_guard,
            )
    if isinstance(contacts, dict) and contacts.get("unsafe_contact"):
        return {
            "status": "relocation_pick_failed",
            "stage": "place",
            "contacts": contacts["unsafe_contact"],
            "ik_errors": errors,
        }
    placement_support = (
        contacts.get("placement_support", [])
        if isinstance(contacts, dict)
        else _selected_platform_contacts(model, data, selected_ids)
    )
    if not placement_support:
        return {
            "status": "relocation_verification_failed",
            "stage": "place_support",
            "reason": "placement_support_not_detected",
            "contacts": contacts or [],
            "ik_errors": errors,
        }

    q_open = data.qpos[:6].copy()
    q_open[5] = eval_shapes.GRIP_OPEN
    contacts = eval_shapes.move_to(
        mujoco,
        model,
        data,
        q_open,
        stepscale=float(getattr(cfg, "BLOCKER_RELOCATION_MOVE_STEP", 0.002)),
        viewer=viewer,
        guard=transit_guard,
    )
    if contacts:
        return {"status": "relocation_pick_failed", "stage": "release", "contacts": contacts, "ik_errors": errors}
    eval_shapes.settle(mujoco, model, data, 80, viewer=viewer)

    # Retreat vertically before returning HOME. High-friction pads can retain a
    # just-released object and drag it sideways if HOME starts from the place
    # pose. Shallow pad separation is allowed only during this outward retreat.
    # 张开后先垂直退离；若直接回 HOME，高摩擦夹垫可能横向拖动刚放下的障碍。
    q_release_retreat = q_transit.copy()
    q_release_retreat[5] = eval_shapes.GRIP_OPEN
    contacts = eval_shapes.move_to(
        mujoco,
        model,
        data,
        q_release_retreat,
        stepscale=float(getattr(cfg, "BLOCKER_RELOCATION_MOVE_STEP", 0.002)),
        viewer=viewer,
        guard=approach_guard,
    )
    if contacts:
        return {
            "status": "relocation_verification_failed",
            "stage": "release_retreat",
            "reason": "release_retreat_collision",
            "contacts": contacts,
            "ik_errors": errors,
        }
    eval_shapes.settle(mujoco, model, data, 80, viewer=viewer)
    release_contacts = eval_shapes.robot_contacts_with_geoms(
        model, data, selected_ids, max_distance=0.0
    )
    if release_contacts:
        return {
            "status": "relocation_verification_failed",
            "stage": "release_detachment",
            "reason": "released_blocker_still_touches_gripper",
            "contacts": release_contacts,
            "ik_errors": errors,
        }
    home_guard = _guard_for_geoms(model, data, watched_ids | selected_ids)
    contacts = eval_shapes.move_to(
        mujoco, model, data, eval_shapes.HOME, viewer=viewer, guard=home_guard
    )
    if contacts:
        return {
            "status": "relocation_verification_failed",
            "stage": "release_home",
            "reason": "released_blocker_contact_on_retreat",
            "contacts": contacts,
            "ik_errors": errors,
        }
    return {
        "status": "ok",
        "strategy": "blocker_relocation",
        "blocker": blocker.name,
        "planned_translation": np.asarray(plan.translation, dtype=float).tolist(),
        "placement_center": np.asarray(plan.placement_center, dtype=float).tolist(),
        "selected_contacts": selected_contacts,
        "close_pad_support": close_support,
        "lift_pad_support": lift_support,
        "transit_pad_support": transit_support,
        "pickup_touch": pickup_touch,
        "release_contacts": release_contacts,
        "placement_support": placement_support,
        "ik_errors": errors,
        **close_diagnostics,
        "ik_rotation_errors": {
            "pregrasp": float(pre_rot),
            "pickup": float(pick_rot),
            "lift": float(lift_rot),
            "transit": float(transit_rot),
            "place": float(place_rot),
        },
    }
