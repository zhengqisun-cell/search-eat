"""Choose push versus pick-and-place from observed blocker geometry.

Inputs:
    :class:`observed_occupancy.ObservedOccupancy` records reconstructed from
    segmented wrist RGB-D point clouds, plus robot capability constants such as
    the maximum usable gripper width.

Outputs:
    :class:`BlockerActionAssessment` records containing the preferred clear
    action, fallback action, geometric measurements, and auditable reasons.

The policy deliberately accepts no MuJoCo body pose, qpos, mass, friction, or
case name.  Reachability, platform clearance, and collision checks remain the
responsibility of the concrete push and relocation planners.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

import config as cfg
from observed_occupancy import ObservedOccupancy


@dataclass(frozen=True)
class BlockerActionAssessment:
    """Observation-only recommendation for clearing one blocker."""

    blocker: str
    preferred_action: str
    fallback_action: str | None
    graspable: bool
    small: bool
    push_stable: bool
    min_grasp_width: float
    max_planar_extent: float
    height: float
    robust_height: float
    raw_height: float
    support_height: float
    footprint_area: float
    support_ratio: float
    confidence: float
    reasons: tuple[str, ...]

    def to_log(self) -> dict[str, object]:
        """Return stable scalar fields suitable for console/JSON logging.

        English contract / 英文契约:
            Purpose: ``BlockerActionAssessment.to_log`` implements the to log step.
            Inputs: ``self``.
            Output: Returns ``dict[str, object]``.
            Flow: directly calls ``round``, ``','.join``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``BlockerActionAssessment.to_log`` 实现`to``log`步骤。
            输入：``self``。
            输出：返回 ``dict[str, object]``。
            流程：直接调用 ``round``、``','.join``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """

        return {
            "blocker": self.blocker,
            "preferred": self.preferred_action,
            "fallback": self.fallback_action or "-",
            "graspable": self.graspable,
            "small": self.small,
            "push_stable": self.push_stable,
            "grasp_width": round(self.min_grasp_width, 4),
            "max_extent": round(self.max_planar_extent, 4),
            "height": round(self.height, 4),
            "robust_height": round(self.robust_height, 4),
            "raw_height": round(self.raw_height, 4),
            "support_height": round(self.support_height, 4),
            "support_ratio": round(self.support_ratio, 3),
            "confidence": round(self.confidence, 3),
            "reason": ",".join(self.reasons),
        }


def assess_blocker_action(
    occupancy: ObservedOccupancy,
    *,
    max_grasp_width: float = cfg.BLOCKER_MAX_GRASP_WIDTH,
    grasp_width_margin: float = cfg.BLOCKER_GRASP_WIDTH_MARGIN,
    small_extent_ratio: float = cfg.BLOCKER_SMALL_EXTENT_RATIO,
    push_stability_min: float = cfg.BLOCKER_PUSH_STABILITY_MIN,
) -> BlockerActionAssessment:
    """Recommend a clear action using gripper-relative observed dimensions.

    A compact blocker that fits comfortably between the pads is relocated.
    Larger blockers are pushed, including tall/narrow objects whose rotational
    stability is insufficient for reliable two-finger transport. Concrete
    planners may reject the recommendation; unsafe pushing then fails closed.

    紧凑且可夹取的障碍优先搬移；大型或高窄障碍只尝试受保护推动。后者即使
    夹口宽度足够，双指搬运仍容易倾倒；推动不可行时安全失败。

    English contract / 英文契约:
        Purpose: ``assess_blocker_action`` implements the assess blocker action step.
        Inputs: ``occupancy``, ``max_grasp_width``, ``grasp_width_margin``, ``small_extent_ratio``, ``push_stability_min``.
        Output: Returns ``BlockerActionAssessment``.
        Flow: directly calls ``np.maximum``, ``np.asarray``, ``float``, ``np.min``, ``np.max``, ``max``; contains 6 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``assess_blocker_action`` 实现`assess`障碍`action`步骤。
        输入：``occupancy``、``max_grasp_width``、``grasp_width_margin``、``small_extent_ratio``、``push_stability_min``。
        输出：返回 ``BlockerActionAssessment``。
        流程：直接调用 ``np.maximum``、``np.asarray``、``float``、``np.min``、``np.max``、``max``；包含 6 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    widths = np.maximum(2.0 * np.asarray(occupancy.obb_half_xy, dtype=np.float64), 1e-6)
    min_width = float(np.min(widths))
    max_extent = float(np.max(widths))
    robust_height = max(float(np.ptp(occupancy.z_range)), float(occupancy.voxel_size))
    raw_height = max(float(np.ptp(occupancy.raw_points[:, 2])), float(occupancy.voxel_size))
    support_height = max(float(occupancy.raw_maxs[2]) - float(cfg.PLAT_TOP), 0.0)
    height = max(robust_height, raw_height, support_height)
    footprint = float(np.prod(widths))
    half_height = max(height * 0.5, float(occupancy.voxel_size))
    support_ratio = float(np.min(occupancy.obb_half_xy) / half_height)
    graspable = bool(min_width <= float(max_grasp_width) * float(grasp_width_margin))
    max_object_extent = max(max_extent, height)
    small = bool(max_object_extent <= float(max_grasp_width) * float(small_extent_ratio))
    push_stable = bool(support_ratio >= float(push_stability_min))

    reasons: list[str] = []
    compact_only = bool(getattr(cfg, "BLOCKER_RELOCATION_COMPACT_ONLY", True))
    if graspable and small:
        preferred = "relocate"
        fallback = "push" if push_stable else None
        reasons.extend(["compact", "fits_gripper"])
    elif push_stable:
        preferred = "push"
        fallback = "relocate" if graspable and not compact_only else None
        reasons.append("broad_support")
        reasons.append("fits_gripper" if graspable else "too_wide_to_grasp")
    elif graspable:
        preferred = "push" if compact_only else "relocate"
        fallback = None
        reasons.extend(["tipping_risk", "fits_gripper"])
        if compact_only:
            reasons.extend(["large_relocation_disabled", "guarded_push_only"])
    else:
        preferred = "push"
        fallback = None
        reasons.extend(["tipping_risk", "too_wide_to_grasp", "push_only_available"])

    if occupancy.uncertain:
        reasons.append("occupancy_uncertain")
    if height > robust_height + occupancy.voxel_size:
        reasons.append("support_anchored_height")
    return BlockerActionAssessment(
        blocker=occupancy.name,
        preferred_action=preferred,
        fallback_action=fallback,
        graspable=graspable,
        small=small,
        push_stable=push_stable,
        min_grasp_width=min_width,
        max_planar_extent=max_extent,
        height=height,
        robust_height=robust_height,
        raw_height=raw_height,
        support_height=support_height,
        footprint_area=footprint,
        support_ratio=support_ratio,
        confidence=float(occupancy.confidence),
        reasons=tuple(reasons),
    )


def conservative_raw_push_stability(
    occupancy: ObservedOccupancy,
    *,
    push_stability_min: float = cfg.BLOCKER_PUSH_STABILITY_MIN,
    small_extent_limit: float | None = None,
) -> tuple[bool, dict[str, float | bool]]:
    """Recheck a surveyed uncertain blocker using conservative raw bounds.

    Inputs / 输入:
        occupancy: multi-view RGB-D occupancy already marked uncertain because
            cross-view surface centers disagree.
        push_stability_min: minimum footprint-width to support-height ratio.
        small_extent_limit: optional upper extent for objects that should be
            picked instead of pushed. The default follows gripper capability.

    Outputs / 输出:
        ``(stable_large_blocker, metrics)``. All metrics come from segmented
        RGB-D bounds and the known support-plane height; no simulator object
        pose, mass, or friction value is consumed.

    中文：仅用多视角原始 RGB-D 边界复核大型障碍的支撑稳定性。
    它只服务于已完成环境普查的保守回退，不改变常规 OBB 门控。

    English contract / 英文契约:
        Purpose: ``conservative_raw_push_stability`` implements the conservative raw push stability step.
        Inputs: ``occupancy``, ``push_stability_min``, ``small_extent_limit``.
        Output: Returns ``tuple[bool, dict[str, float | bool]]``.
        Flow: directly calls ``np.maximum``, ``np.asarray``, ``float``, ``max``, ``np.ptp``, ``np.min``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``conservative_raw_push_stability`` 实现`conservative``raw`推动`stability`步骤。
        输入：``occupancy``、``push_stability_min``、``small_extent_limit``。
        输出：返回 ``tuple[bool, dict[str, float | bool]]``。
        流程：直接调用 ``np.maximum``、``np.asarray``、``float``、``max``、``np.ptp``、``np.min``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    widths = np.maximum(
        np.asarray(occupancy.raw_maxs[:2], dtype=np.float64)
        - np.asarray(occupancy.raw_mins[:2], dtype=np.float64),
        float(occupancy.voxel_size),
    )
    support_height = max(
        float(occupancy.raw_maxs[2]) - float(cfg.PLAT_TOP),
        float(np.ptp(occupancy.raw_points[:, 2])),
        float(occupancy.voxel_size),
    )
    support_ratio = float(np.min(widths) / support_height)
    max_extent = max(float(np.max(widths)), support_height)
    if small_extent_limit is None:
        small_extent_limit = (
            float(cfg.BLOCKER_MAX_GRASP_WIDTH) * float(cfg.BLOCKER_SMALL_EXTENT_RATIO)
        )
    large = bool(max_extent > float(small_extent_limit))
    stable = bool(support_ratio >= float(push_stability_min))
    return bool(large and stable), {
        "raw_min_width": float(np.min(widths)),
        "raw_max_extent": max_extent,
        "support_height": support_height,
        "support_ratio": support_ratio,
        "large": large,
        "stable": stable,
    }


def rank_blocker_actions(
    blockers: Iterable[object],
    *,
    likely_occluders: Iterable[str] = (),
) -> list[tuple[object, BlockerActionAssessment]]:
    """Rank observed blockers, prioritizing those implicated by active search.

    Objects without robust occupancy are omitted because a safe size-aware
    decision cannot be made from an empty or legacy-only record.

    English contract / 英文契约:
        Purpose: ``rank_blocker_actions`` implements the rank blocker actions step.
        Inputs: ``blockers``, ``likely_occluders``.
        Output: Returns ``list[tuple[object, BlockerActionAssessment]]``.
        Flow: directly calls ``str``, ``enumerate``, ``getattr``, ``assess_blocker_action``, ``likely_order.get``, ``float``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``rank_blocker_actions`` 实现排序障碍`actions`步骤。
        输入：``blockers``、``likely_occluders``。
        输出：返回 ``list[tuple[object, BlockerActionAssessment]]``。
        流程：直接调用 ``str``、``enumerate``、``getattr``、``assess_blocker_action``、``likely_order.get``、``float``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    likely_order = {str(name): index for index, name in enumerate(likely_occluders)}
    ranked: list[tuple[tuple[object, ...], object, BlockerActionAssessment]] = []
    for blocker in blockers:
        occupancy = getattr(blocker, "occupancy", None)
        if occupancy is None:
            continue
        assessment = assess_blocker_action(occupancy)
        implicated = assessment.blocker in likely_order
        key = (
            0 if implicated else 1,
            likely_order.get(assessment.blocker, 10_000),
            0 if not occupancy.uncertain else 1,
            -float(occupancy.confidence),
            -assessment.footprint_area,
            assessment.blocker,
        )
        ranked.append((key, blocker, assessment))
    ranked.sort(key=lambda item: item[0])
    return [(blocker, assessment) for _, blocker, assessment in ranked]
