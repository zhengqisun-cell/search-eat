"""Own the lifecycle state shared by every obstacle-clear action.

This module is deliberately independent from MuJoCo execution.  The workflow
adapter supplies observation-derived blocker names and the measured action
result; the coordinator guarantees that an action is committed and verified
exactly once.

中文：统一管理所有清障动作共用的生命周期状态。本模块不执行 MuJoCo
动作；工作流只需提供观测到的障碍名称和执行结果。模块保证每个
动作只提交一次、只验证一次，避免多个工作流分支同时修改状态。

Inputs / 输入:
    Observation-derived blocker order, a pre-action RGB-D scan, clear-action
    telemetry, and a fresh post-action verification record.
    基于 RGB-D 的障碍排序、动作前扫描、清障遥测和动作后验证记录。

Outputs / 输出:
    ``ClearDirective`` values telling the workflow to select, rescan, refine,
    verify, continue, or fail, plus a JSON-safe episode state snapshot.
    返回统一指令，让工作流选择障碍、补扫、精修几何、验证、继续或失败。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Sequence

import numpy as np

import config as cfg
import workspace_nbv


class ClearPhase(str, Enum):
    """Single legal phase of the clear-action lifecycle. / 清障生命周期阶段。"""

    OBSERVE = "observe"
    SELECT_CLEAR = "select_clear"
    EXECUTE_CLEAR = "execute_clear"
    VERIFY_CLEAR = "verify_clear"
    DONE = "done"
    FAILED = "failed"


class ClearIntent(str, Enum):
    """Why the workflow requested physical clearing. / 清障动作的任务意图。"""

    TARGET_SEARCH = "target_search"
    TARGET_WORKSPACE = "target_workspace"
    REACTIVE = "reactive"


class DirectiveKind(str, Enum):
    """Commands returned through the coordinator interface. / 协调器输出指令。"""

    SELECT = "select"
    REFRESH_ALTERNATES = "refresh_alternates"
    VERIFY = "verify"
    REFINE_BLOCKER = "refine_blocker"
    CONTINUE = "continue"
    FAIL = "fail"


@dataclass(frozen=True)
class ClearDirective:
    """A JSON-friendly state-machine command. / 可序列化的状态机指令。"""

    kind: DirectiveKind
    reason: str
    action_id: int | None = None
    blocker_order: tuple[str, ...] = ()
    detail: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class PendingClearAction:
    """Immutable evidence required to verify one executed action.

    中文：某一已执行动作的不可变验证上下文。
    """

    action_id: int
    intent: ClearIntent
    kind: str
    blocker: str
    placement_center: object | None
    scene_epoch: int
    scene_changed: bool
    action_budget_cost: int
    completed_blockers: tuple[str, ...]
    required_observed_blockers: tuple[str, ...]
    verification: Mapping[str, object]

    def to_json(self) -> dict[str, object]:
        """Return the stable public audit form. / 返回稳定的审计字典。"""

        return {
            "action_id": self.action_id,
            "intent": self.intent.value,
            "kind": self.kind,
            "blocker": self.blocker,
            "placement_center": self.placement_center,
            "scene_epoch": self.scene_epoch,
            "scene_changed": self.scene_changed,
            "action_budget_cost": self.action_budget_cost,
            "completed_blockers": list(self.completed_blockers),
            "required_observed_blockers": list(self.required_observed_blockers),
            "verify_target_change": bool(
                self.verification.get("verify_target_change", False)
            ),
            "risk_mode": bool(self.verification.get("risk_mode", False)),
            "risky_clear_postcondition_passed": bool(
                self.verification.get(
                    "risky_clear_postcondition_passed",
                    False,
                )
            ),
            "target_revisit_view_count": len(
                self.verification.get("target_revisit_views", []) or []
            ),
            "blocker_reacquisition_hints": list(
                self.verification.get("blocker_reacquisition_hints", []) or []
            ),
        }

    def get(self, key: str, default: object = None) -> object:
        """Provide read-only mapping compatibility for workflow adapters.

        中文：为现有工作流适配层提供只读 ``dict.get`` 语义，避免适配层
        获得修改待验证状态的权限。
        """

        values = {
            "action_id": self.action_id,
            "intent": self.intent.value,
            "kind": self.kind,
            "blocker": self.blocker,
            "placement_center": self.placement_center,
            "scene_epoch": self.scene_epoch,
            "scene_changed": self.scene_changed,
            "action_budget_cost": self.action_budget_cost,
            "completed_blockers": list(self.completed_blockers),
            "required_observed_blockers": list(self.required_observed_blockers),
            **dict(self.verification),
        }
        return values.get(key, default)

    def __getitem__(self, key: str) -> object:
        """Return one audit field without exposing mutation. / 只读返回一个审计字段。"""

        marker = object()
        value = self.get(key, marker)
        if value is marker:
            raise KeyError(key)
        return value


def _unique_names(names: Sequence[object]) -> list[str]:
    """Normalize names while preserving order. / 按原顺序规范化并去重名称。"""

    return list(dict.fromkeys(str(name) for name in names if str(name)))


def rank_search_occluders(
    observed_order: Sequence[str],
    completed_counts: Mapping[str, int],
    forced_name: str | None = None,
) -> list[str]:
    """Rank current candidates by completion count, then observation order.

    中文：只排序本轮真实观测到的候选；已完成次数少者优先，同次数
    保持当前阴影收益顺序。诊断指定只能调整已观测对象的顺序。
    """

    observed = _unique_names(observed_order)
    observed_index = {name: index for index, name in enumerate(observed)}
    ordered = sorted(
        observed,
        key=lambda name: (
            max(0, int(completed_counts.get(name, 0))),
            observed_index[name],
        ),
    )
    requested = str(forced_name or "").strip()
    if requested in ordered:
        ordered.remove(requested)
        ordered.insert(0, requested)
    return ordered


def available_clear_blockers(
    ordered_names: Sequence[str],
    cooled_names: set[str],
    zero_motion_recoveries: int,
    recovery_budget: int = 2,
) -> list[str]:
    """Apply the bounded zero-motion cooldown to an existing order.

    中文：恢复预算用完前把刚空推过的障碍放在队尾；预算用完后不再
    让这些障碍进入执行器。
    """

    ordered = _unique_names(ordered_names)
    available = [name for name in ordered if name not in cooled_names]
    if int(zero_motion_recoveries) >= int(recovery_budget):
        return available
    return available + [name for name in ordered if name in cooled_names]


def remember_zero_motion_push_edges(
    exclusions: dict[str, set[str]],
    clear_result: Mapping[str, object],
) -> list[dict[str, str]]:
    """Remember only executed zero-motion blocker/edge pairs.

    中文：只保留“障碍名+失败规划边”，不保留过期点云或 OBB。
    """

    remembered: list[dict[str, str]] = []
    for push in clear_result.get("pushes", []) or []:
        if not isinstance(push, Mapping) or push_consumes_scene_action(push):
            continue
        blocker = str(
            push.get("direct_contact_blocker")
            or push.get("blocker")
            or clear_result.get("blocker")
            or ""
        ).strip()
        edge = str(push.get("edge") or "").strip()
        if not blocker or not edge:
            continue
        exclusions.setdefault(blocker, set()).add(edge)
        remembered.append({"blocker": blocker, "edge": edge})
    return remembered


def push_consumes_scene_action(result: Mapping[str, object]) -> bool:
    """Return whether measured push motion changes observed scene geometry.

    中文：只有观测到至少 1 mm 的有效推动、横漂或竖直位移，才认为
    场景几何发生变化。该定义与原工作流保持一致。
    """

    motion_keys = ("actual_push_distance", "lateral_drift", "vertical_drift")
    if not any(key in result for key in motion_keys):
        return True
    displacement = max(
        abs(float(result.get(key, 0.0) or 0.0)) for key in motion_keys
    )
    threshold = max(
        float(getattr(cfg, "SCENE_ACTION_MIN_EFFECTIVE_PUSH_DISTANCE", 0.001)),
        0.0,
    )
    return bool(displacement >= threshold)


def clear_result_changed_scene(clear_result: Mapping[str, object]) -> bool:
    """Classify scene change once for every action type. / 统一判定动作是否改变场景。"""

    pushes = clear_result.get("pushes", []) or []
    relocations = clear_result.get("relocations", []) or []
    return bool(
        any(
            push_consumes_scene_action(push)
            for push in pushes
            if isinstance(push, Mapping)
        )
        or relocations
    )


def clear_completion_blockers(
    clear_result: Mapping[str, object],
    *,
    scene_changed: bool,
) -> list[str]:
    """Return blockers eligible for completion after verification.

    中文：只有场景真正发生变化时，才返回直接障碍和群组成员；
    最终计数仍必须等待新 RGB-D 验证通过。
    """

    if not scene_changed:
        return []
    return _unique_names(
        [
            clear_result.get("blocker", ""),
            *(clear_result.get("group_members", []) or []),
        ]
    )


def predict_blocker_reacquisition_hints(
    pre_scan: Mapping[str, object],
    clear_result: Mapping[str, object],
) -> list[dict[str, object]]:
    """Propagate observed blocker OBBs through planned push translations.

    The hints are deliberately weak beliefs: they use the pre-push RGB-D OBB
    and commanded shove distance, never the simulator's measured object pose or
    ``actual_push_distance``. Consumers may aim a camera at the prediction, but
    must obtain fresh RGB-D before using the geometry for collision or pushing.

    中文：用推动前 RGB-D OBB 和规划推动量预测障碍的大致位置。
    该结果只是低置信度的重捕提示，不读取仿真物体位姿或
    ``actual_push_distance``；新 RGB-D 确认前不得用于避障或再次推动。

    Inputs / 输入:
        ``pre_scan`` is the last unchanged RGB-D scan. ``clear_result`` carries
        planned push records with blocker names, direction, and shove distance.
        / 动作前扫描与规划推动记录。

    Output / 输出:
        JSON-safe OBB pose hints marked ``reacquisition_only``. / 只能用于
        重新寻找障碍的可序列化 OBB 提示。
    """

    occupancies = dict(pre_scan.get("occupancies", {}) or {})
    blockers = {
        str(getattr(item, "name", "")): item
        for item in pre_scan.get("clutter", []) or []
        if str(getattr(item, "name", ""))
    }
    confidence_scale = float(
        getattr(cfg, "POST_CLEAR_REACQUISITION_CONFIDENCE_SCALE", 0.45)
    )
    minimum_uncertainty = float(
        getattr(cfg, "POST_CLEAR_REACQUISITION_MIN_UNCERTAINTY", 0.008)
    )
    hints: dict[str, dict[str, object]] = {}

    for push in clear_result.get("pushes", []) or []:
        if not isinstance(push, Mapping):
            continue
        direction = np.asarray(push.get("direction", ()), dtype=np.float64).reshape(-1)
        planned_distance = push.get("shove_distance")
        if (
            direction.size < 2
            or not np.all(np.isfinite(direction[:2]))
            or planned_distance is None
        ):
            continue
        norm = float(np.linalg.norm(direction[:2]))
        distance = abs(float(planned_distance))
        if norm <= 1e-9 or distance <= 1e-9:
            continue
        translation = direction[:2] / norm * distance
        names = _unique_names(
            [
                *(push.get("group_members", []) or []),
                push.get("direct_contact_blocker", ""),
                push.get("blocker", ""),
                clear_result.get("blocker", ""),
            ]
        )
        for name in names:
            prior_hint = hints.get(name)
            if prior_hint is not None:
                cumulative = np.asarray(
                    prior_hint["translation_xy"], dtype=np.float64
                ) + translation
                source_center = np.asarray(
                    prior_hint["source_center"], dtype=np.float64
                )
                prior_hint["translation_xy"] = cumulative.tolist()
                prior_hint["predicted_center"] = (
                    source_center + np.r_[cumulative, 0.0]
                ).tolist()
                prior_hint["confidence"] = float(prior_hint["confidence"]) * confidence_scale
                prior_hint["uncertainty_radius"] = max(
                    minimum_uncertainty,
                    float(np.linalg.norm(cumulative)) + minimum_uncertainty,
                )
                continue

            occupancy = occupancies.get(name)
            blocker = blockers.get(name)
            geometry = occupancy or getattr(blocker, "occupancy", None) or blocker
            if geometry is None:
                continue
            center = np.asarray(getattr(geometry, "center", ()), dtype=np.float64).reshape(-1)
            if center.size < 3 or not np.all(np.isfinite(center[:3])):
                continue
            if occupancy is not None:
                axes_xy = np.asarray(occupancy.obb_axes_xy, dtype=np.float64)
                half_xy = np.asarray(occupancy.obb_half_xy, dtype=np.float64)
                z_range = np.asarray(occupancy.z_range, dtype=np.float64)
                source_confidence = float(occupancy.confidence)
            else:
                half = np.asarray(getattr(geometry, "half", ()), dtype=np.float64).reshape(-1)
                mins = np.asarray(getattr(geometry, "mins", ()), dtype=np.float64).reshape(-1)
                maxs = np.asarray(getattr(geometry, "maxs", ()), dtype=np.float64).reshape(-1)
                if half.size < 2 or mins.size < 3 or maxs.size < 3:
                    continue
                axes_xy = np.eye(2, dtype=np.float64)
                half_xy = half[:2]
                z_range = np.array([mins[2], maxs[2]], dtype=np.float64)
                source_confidence = 0.25
            predicted = center[:3].copy()
            predicted[:2] += translation
            hints[name] = {
                "blocker": name,
                "source_center": center[:3].tolist(),
                "predicted_center": predicted.tolist(),
                "translation_xy": translation.tolist(),
                "obb_axes_xy": axes_xy.tolist(),
                "obb_half_xy": half_xy.tolist(),
                "z_range": z_range.tolist(),
                "source_confidence": source_confidence,
                "confidence": max(0.0, min(1.0, source_confidence * confidence_scale)),
                "uncertainty_radius": max(minimum_uncertainty, distance + minimum_uncertainty),
                "prediction_source": "observed_obb_plus_planned_push",
                "planning_use": "reacquisition_only",
            }
    return list(hints.values())


class ClearActionCoordinator:
    """The sole owner of cross-cycle clear-action state.

    The workflow may read properties for adapters and logs, but all mutation
    passes through this interface. / 工作流可读取属性用于执行和日志，
    但所有跨周期状态只能由本接口修改。
    """

    def __init__(self) -> None:
        """Create an empty episode state. / 创建空的回合状态。"""

        self.phase = ClearPhase.OBSERVE
        self.scene_epoch = 0
        self.coverage_memory = workspace_nbv.WorkspaceCoverageMemory()
        self.completed_counts: dict[str, int] = {}
        self.cooldown: set[str] = set()
        self.zero_motion_push_edge_exclusions: dict[str, set[str]] = {}
        self.zero_motion_recoveries = 0
        self.action_budget_used = 0
        self.known_occluders: list[str] = []
        self.pending: PendingClearAction | None = None
        self._pending_refinement: dict[str, object] | None = None
        self._next_action_id = 1
        self._verified_action_ids: set[int] = set()
        self._alternate_refresh_epoch: int | None = None

    def plan_search(self, observation: Mapping[str, object]) -> ClearDirective:
        """Rank current occluders and request one bounded alternate refresh.

        Inputs / 输入:
            ``observed_order``, optional ``forced_name`` and ``recovery_budget``.
        Output / 输出:
            A selection order or a one-shot online refresh request. The refresh
            never inserts an unobserved object into physical planning.
            返回当前可观测候选排序，或一次有界在线补扫请求。
        """

        if self.pending is not None:
            return ClearDirective(
                DirectiveKind.VERIFY,
                "clear_verification_pending",
                action_id=self.pending.action_id,
            )
        observed = _unique_names(observation.get("observed_order", []) or [])
        for name in observed:
            if name not in self.known_occluders:
                self.known_occluders.append(name)
        ordered = rank_search_occluders(
            observed,
            self.completed_counts,
            str(observation.get("forced_name", "") or ""),
        )
        budget = int(observation.get("recovery_budget", 2) or 2)
        available = available_clear_blockers(
            ordered,
            self.cooldown,
            self.zero_motion_recoveries,
            budget,
        )

        missing_unprocessed = [
            name
            for name in self.known_occluders
            if name not in observed and self.completed_counts.get(name, 0) == 0
        ]
        observed_all_revisited = bool(available) and all(
            self.completed_counts.get(name, 0) > 0 for name in available
        )
        if (
            missing_unprocessed
            and observed_all_revisited
            and self._alternate_refresh_epoch != self.scene_epoch
        ):
            self._alternate_refresh_epoch = self.scene_epoch
            self.phase = ClearPhase.OBSERVE
            return ClearDirective(
                DirectiveKind.REFRESH_ALTERNATES,
                "known_unprocessed_occluder_missing",
                blocker_order=tuple(missing_unprocessed),
            )
        self.phase = ClearPhase.SELECT_CLEAR
        return ClearDirective(
            DirectiveKind.SELECT,
            "least_completed_then_shadow_order",
            blocker_order=tuple(available),
        )

    def available_blockers(
        self,
        ordered_names: Sequence[str],
        *,
        recovery_budget: int = 2,
    ) -> list[str]:
        """Return currently executable names using coordinator-owned recovery.

        中文：根据协调器独占的冷却与空推计数，返回当前可以进入执行器的名称。
        """

        return available_clear_blockers(
            ordered_names,
            self.cooldown,
            self.zero_motion_recoveries,
            recovery_budget,
        )

    def record_execution(
        self,
        intent: ClearIntent | str,
        pre_scan: Mapping[str, object],
        clear_result: Mapping[str, object],
    ) -> ClearDirective:
        """Commit one execution result and create exactly one verification.

        ``clear_result`` keeps the existing public action fields and may carry
        ``verification`` metadata prepared by the workflow adapter.
        该方法统一处理场景变化、epoch、覆盖失效、空推冷却和待验证状态。
        """

        if self.pending is not None:
            return ClearDirective(
                DirectiveKind.FAIL,
                "clear_execution_while_verification_pending",
                action_id=self.pending.action_id,
            )
        normalized_intent = ClearIntent(str(getattr(intent, "value", intent)))
        acted = bool(clear_result.get("acted", False))
        refinement = clear_result.get("refinement_request")
        scene_changed = clear_result_changed_scene(clear_result)
        if not acted and not scene_changed:
            self.phase = ClearPhase.OBSERVE
            if isinstance(refinement, Mapping):
                self._pending_refinement = dict(refinement)
                return ClearDirective(
                    DirectiveKind.REFINE_BLOCKER,
                    "blocker_geometry_refinement_required",
                    detail=dict(refinement),
                )
            return ClearDirective(
                DirectiveKind.FAIL,
                str(clear_result.get("reason", "clear_action_unavailable")),
                detail={"detail": clear_result.get("detail")},
            )

        blocker = str(clear_result.get("blocker", "") or "")
        if scene_changed:
            pushes = clear_result.get("pushes", []) or []
            relocations = clear_result.get("relocations", []) or []
            action_budget_cost = sum(
                push_consumes_scene_action(item)
                for item in pushes
                if isinstance(item, Mapping)
            ) + len(relocations)
            next_epoch = self.scene_epoch + 1
            invalidated = workspace_nbv.clear_action_coverage_invalidation_cells(
                dict(pre_scan),
                dict(clear_result),
            )
            self.coverage_memory = self.coverage_memory.invalidate(
                invalidated,
                scene_epoch=next_epoch,
            )
            self.scene_epoch = next_epoch
            self.cooldown.clear()
            self.zero_motion_push_edge_exclusions.clear()
            self._alternate_refresh_epoch = None
        else:
            action_budget_cost = 0
            self.zero_motion_recoveries += 1
            if blocker:
                self.cooldown.add(blocker)
            remember_zero_motion_push_edges(
                self.zero_motion_push_edge_exclusions,
                clear_result,
            )

        action_id = self._next_action_id
        self._next_action_id += 1
        verification = dict(clear_result.get("verification", {}) or {})
        verification["blocker_reacquisition_hints"] = (
            predict_blocker_reacquisition_hints(pre_scan, clear_result)
            if scene_changed
            else []
        )
        completed = clear_completion_blockers(
            clear_result,
            scene_changed=scene_changed,
        )
        required = _unique_names(
            clear_result.get("required_observed_blockers", []) or []
        )
        self.pending = PendingClearAction(
            action_id=action_id,
            intent=normalized_intent,
            kind=str(clear_result.get("kind", "push")),
            blocker=blocker,
            placement_center=clear_result.get("placement_center"),
            scene_epoch=self.scene_epoch,
            scene_changed=scene_changed,
            action_budget_cost=action_budget_cost,
            completed_blockers=tuple(completed),
            required_observed_blockers=tuple(required),
            verification=verification,
        )
        self.phase = ClearPhase.VERIFY_CLEAR
        return ClearDirective(
            DirectiveKind.VERIFY,
            "fresh_rgbd_verification_required",
            action_id=action_id,
            detail={
                "scene_changed": scene_changed,
                "scene_epoch": self.scene_epoch,
                "invalidated_cells": (
                    len(invalidated) if scene_changed else 0
                ),
            },
        )

    def take_refinement_request(self) -> dict[str, object] | None:
        """Consume the one pending observation-only geometry refinement.

        中文：取出并清除唯一的几何补扫请求。该请求不是物理动作，
        因此不创建 ``PendingClearAction``。
        """

        request = self._pending_refinement
        self._pending_refinement = None
        return dict(request) if request is not None else None

    def accept_verification(
        self,
        observation: Mapping[str, object],
    ) -> ClearDirective:
        """Accept or reject the fresh RGB-D verification exactly once.

        Inputs / 输入:
            ``action_id``, ``scene_epoch``, ``accepted``, and currently observed
            blocker names. / 动作编号、场景版本、验证结论和新观测障碍。
        Output / 输出:
            Continue, verify again for missing evidence, or fail explicitly.
        """

        action_id = int(observation.get("action_id", -1))
        if action_id in self._verified_action_ids:
            return ClearDirective(
                DirectiveKind.FAIL,
                "duplicate_clear_verification",
                action_id=action_id,
            )
        if self.pending is None:
            return ClearDirective(
                DirectiveKind.FAIL,
                "clear_verification_without_pending_action",
                action_id=action_id,
            )
        if action_id != self.pending.action_id:
            return ClearDirective(
                DirectiveKind.FAIL,
                "stale_or_out_of_order_clear_verification",
                action_id=action_id,
                detail={"expected_action_id": self.pending.action_id},
            )
        observed_epoch = int(observation.get("scene_epoch", -1))
        if observed_epoch != self.pending.scene_epoch:
            return ClearDirective(
                DirectiveKind.FAIL,
                "clear_verification_epoch_mismatch",
                action_id=action_id,
                detail={"expected_scene_epoch": self.pending.scene_epoch},
            )
        observed = set(
            _unique_names(observation.get("observed_blockers", []) or [])
        )
        missing = sorted(set(self.pending.required_observed_blockers) - observed)
        if missing:
            return ClearDirective(
                DirectiveKind.VERIFY,
                "required_blocker_not_reobserved",
                action_id=action_id,
                blocker_order=tuple(missing),
            )
        if not bool(observation.get("accepted", False)):
            self.phase = ClearPhase.FAILED
            return ClearDirective(
                DirectiveKind.FAIL,
                str(observation.get("reason", "clear_verification_failed")),
                action_id=action_id,
            )

        finished = self.pending
        self.action_budget_used += finished.action_budget_cost
        if finished.scene_changed and finished.intent == ClearIntent.TARGET_SEARCH:
            for blocker in finished.completed_blockers:
                self.completed_counts[blocker] = self.completed_counts.get(blocker, 0) + 1
        self._verified_action_ids.add(action_id)
        self.pending = None
        self.phase = ClearPhase.OBSERVE
        return ClearDirective(
            DirectiveKind.CONTINUE,
            "clear_verification_accepted",
            action_id=action_id,
        )

    def observe_coverage(self, scan: Mapping[str, object]) -> dict[str, object]:
        """Merge one scan into persistent coverage and return the enriched scan.

        中文：把一次扫描合并进持久覆盖记忆，并返回写入覆盖结果的扫描字典。
        """

        self.coverage_memory = self.coverage_memory.observe(
            dict(scan),
            scene_epoch=self.scene_epoch,
        )
        return self.coverage_memory.apply_to_scan(dict(scan))

    def to_json(self) -> dict[str, object]:
        """Return the complete JSON-safe episode state. / 返回完整回合审计状态。"""

        return {
            "phase": self.phase.value,
            "scene_epoch": self.scene_epoch,
            "completed_counts": dict(self.completed_counts),
            "cooldown": sorted(self.cooldown),
            "zero_motion_recoveries": self.zero_motion_recoveries,
            "action_budget_used": self.action_budget_used,
            "zero_motion_push_edge_exclusions": {
                name: sorted(edges)
                for name, edges in sorted(
                    self.zero_motion_push_edge_exclusions.items()
                )
            },
            "known_occluders": list(self.known_occluders),
            "pending": self.pending.to_json() if self.pending is not None else None,
            "pending_refinement": (
                dict(self._pending_refinement)
                if self._pending_refinement is not None
                else None
            ),
            "coverage_memory": self.coverage_memory.to_json(),
        }
