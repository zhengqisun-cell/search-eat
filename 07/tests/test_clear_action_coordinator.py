"""State-transition tests for the obstacle-clear lifecycle coordinator.

Inputs are synthetic observation and execution records. Outputs are assertions
on phase ownership, scene epochs, verification ordering, and exploration
memory; no MuJoCo body truth or renderer is used.

中文：使用合成的观测与执行记录测试清障生命周期。测试只检查
阶段所有权、场景版本、验证顺序和探索记忆，不使用 MuJoCo 物体真值。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT_07 = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT_07 / "core"
for path in (ROOT_07, CORE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from clear_action_coordinator import (  # noqa: E402
    ClearActionCoordinator,
    ClearIntent,
    ClearPhase,
    DirectiveKind,
    predict_blocker_reacquisition_hints,
)


def changed_push(blocker: str = "clutter_02") -> dict[str, object]:
    """Build one effective observed push result. / 构造一次有效推动记录。"""

    return {
        "acted": True,
        "kind": "search_push",
        "blocker": blocker,
        "group_members": [blocker],
        "required_observed_blockers": [blocker],
        "pushes": [
            {
                "blocker": blocker,
                "group_members": [blocker],
                "edge": "reveal_0",
                "direction": [1.0, 0.0],
                "shove_distance": 0.035,
                "actual_push_distance": 0.025,
                "lateral_drift": 0.0,
                "vertical_drift": 0.0,
            }
        ],
    }


def accept_pending(coordinator: ClearActionCoordinator, blocker: str) -> None:
    """Accept the coordinator's current verification. / 接受当前待验证动作。"""

    assert coordinator.pending is not None
    directive = coordinator.accept_verification(
        {
            "action_id": coordinator.pending.action_id,
            "scene_epoch": coordinator.scene_epoch,
            "observed_blockers": [blocker],
            "accepted": True,
        }
    )
    assert directive.kind == DirectiveKind.CONTINUE


def test_scene_change_is_committed_once_and_verified_once() -> None:
    coordinator = ClearActionCoordinator()
    directive = coordinator.record_execution(
        ClearIntent.TARGET_SEARCH,
        {},
        changed_push(),
    )

    assert directive.kind == DirectiveKind.VERIFY
    assert coordinator.phase == ClearPhase.VERIFY_CLEAR
    assert coordinator.scene_epoch == 1
    assert coordinator.completed_counts == {}

    duplicate_execution = coordinator.record_execution(
        ClearIntent.TARGET_SEARCH,
        {},
        changed_push(),
    )
    assert duplicate_execution.reason == "clear_execution_while_verification_pending"
    assert coordinator.scene_epoch == 1

    action_id = coordinator.pending.action_id
    accept_pending(coordinator, "clutter_02")
    assert coordinator.completed_counts == {"clutter_02": 1}
    assert coordinator.pending is None

    duplicate_verification = coordinator.accept_verification(
        {
            "action_id": action_id,
            "scene_epoch": 1,
            "observed_blockers": ["clutter_02"],
            "accepted": True,
        }
    )
    assert duplicate_verification.reason == "duplicate_clear_verification"
    assert coordinator.completed_counts == {"clutter_02": 1}


def test_reacquisition_hint_uses_planned_push_and_reduces_confidence() -> None:
    """Predicted camera hints must not consume simulator object displacement.

    中文：重捕位置只用规划推动量，不得偷读仿真实际位移。
    """

    occupancy = SimpleNamespace(
        center=np.array([0.20, 0.10, 0.09]),
        obb_axes_xy=np.eye(2),
        obb_half_xy=np.array([0.03, 0.02]),
        z_range=np.array([0.05, 0.13]),
        confidence=0.80,
    )
    result = changed_push("clutter_02")
    result["pushes"][0]["actual_push_distance"] = 0.004

    hints = predict_blocker_reacquisition_hints(
        {"occupancies": {"clutter_02": occupancy}},
        result,
    )

    assert len(hints) == 1
    hint = hints[0]
    assert np.allclose(hint["translation_xy"], [0.035, 0.0])
    assert np.allclose(hint["predicted_center"], [0.235, 0.10, 0.09])
    assert hint["confidence"] < hint["source_confidence"]
    assert hint["planning_use"] == "reacquisition_only"

    coordinator = ClearActionCoordinator()
    coordinator.record_execution(
        ClearIntent.TARGET_SEARCH,
        {"occupancies": {"clutter_02": occupancy}},
        result,
    )
    assert coordinator.pending is not None
    assert coordinator.pending.get("blocker_reacquisition_hints") == hints
    assert coordinator.to_json()["pending"]["blocker_reacquisition_hints"] == hints


def test_zero_motion_does_not_advance_epoch_or_complete_shadow() -> None:
    coordinator = ClearActionCoordinator()
    result = changed_push()
    result["pushes"][0]["actual_push_distance"] = 0.0

    directive = coordinator.record_execution(
        ClearIntent.TARGET_SEARCH,
        {},
        result,
    )
    assert directive.kind == DirectiveKind.VERIFY
    assert coordinator.scene_epoch == 0
    assert coordinator.action_budget_used == 0
    assert coordinator.zero_motion_recoveries == 1
    assert coordinator.cooldown == {"clutter_02"}
    assert coordinator.zero_motion_push_edge_exclusions == {
        "clutter_02": {"reveal_0"}
    }

    accept_pending(coordinator, "clutter_02")
    assert coordinator.completed_counts == {}


def test_effective_actions_use_legacy_push_and_relocation_budget() -> None:
    """The owner preserves the existing public scene-action count."""

    coordinator = ClearActionCoordinator()
    result = changed_push()
    result["pushes"].append(
        {
            "blocker": "clutter_02",
            "actual_push_distance": 0.0,
        }
    )
    result["relocations"] = [{"status": "success"}]

    coordinator.record_execution(
        ClearIntent.TARGET_SEARCH,
        {},
        result,
    )

    assert coordinator.action_budget_used == 0
    accept_pending(coordinator, "clutter_02")
    assert coordinator.action_budget_used == 2


def test_stale_or_wrong_epoch_verification_cannot_commit() -> None:
    coordinator = ClearActionCoordinator()
    coordinator.record_execution(
        ClearIntent.TARGET_SEARCH,
        {},
        changed_push(),
    )
    assert coordinator.pending is not None

    stale = coordinator.accept_verification(
        {
            "action_id": coordinator.pending.action_id + 1,
            "scene_epoch": coordinator.scene_epoch,
            "observed_blockers": ["clutter_02"],
            "accepted": True,
        }
    )
    assert stale.reason == "stale_or_out_of_order_clear_verification"
    wrong_epoch = coordinator.accept_verification(
        {
            "action_id": coordinator.pending.action_id,
            "scene_epoch": coordinator.scene_epoch - 1,
            "observed_blockers": ["clutter_02"],
            "accepted": True,
        }
    )
    assert wrong_epoch.reason == "clear_verification_epoch_mismatch"
    assert coordinator.pending is not None
    assert coordinator.completed_counts == {}


def test_refinement_request_never_creates_pending_physical_action() -> None:
    coordinator = ClearActionCoordinator()
    directive = coordinator.record_execution(
        ClearIntent.TARGET_SEARCH,
        {},
        {
            "acted": False,
            "reason": "blocker_geometry_refinement_required",
            "refinement_request": {
                "blocker": "clutter_01",
                "trigger": "occupancy_uncertain",
            },
        },
    )
    assert directive.kind == DirectiveKind.REFINE_BLOCKER
    assert coordinator.pending is None
    assert coordinator.scene_epoch == 0


def test_missing_unprocessed_occluder_forces_one_bounded_refresh() -> None:
    coordinator = ClearActionCoordinator()
    initial = coordinator.plan_search(
        {"observed_order": ["clutter_02", "clutter_00"]}
    )
    assert initial.blocker_order == ("clutter_02", "clutter_00")

    coordinator.record_execution(
        ClearIntent.TARGET_SEARCH,
        {},
        changed_push("clutter_02"),
    )
    accept_pending(coordinator, "clutter_02")

    refresh = coordinator.plan_search({"observed_order": ["clutter_02"]})
    assert refresh.kind == DirectiveKind.REFRESH_ALTERNATES
    assert refresh.blocker_order == ("clutter_00",)

    revisit = coordinator.plan_search({"observed_order": ["clutter_02"]})
    assert revisit.kind == DirectiveKind.SELECT
    assert revisit.blocker_order == ("clutter_02",)


def test_fresh_unprocessed_occluder_precedes_completed_one() -> None:
    coordinator = ClearActionCoordinator()
    coordinator.plan_search(
        {"observed_order": ["clutter_02", "clutter_00"]}
    )
    coordinator.record_execution(
        ClearIntent.TARGET_SEARCH,
        {},
        changed_push("clutter_02"),
    )
    accept_pending(coordinator, "clutter_02")

    directive = coordinator.plan_search(
        {"observed_order": ["clutter_02", "clutter_00"]}
    )
    assert directive.kind == DirectiveKind.SELECT
    assert directive.blocker_order == ("clutter_00", "clutter_02")
