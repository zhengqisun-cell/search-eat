"""Local clear planning and execution orchestration.

中文：集中组织局部推动、障碍搬移、回撤、几何补扫请求和动作结果。

Inputs / 输入:
    Fresh observation-derived blocker geometry, target evidence, robot state,
    action budgets, and explicit allowed-contact rules.
    新鲜观测得到的障碍几何、目标证据、机器人状态、动作预算和接触规则。

Outputs / 输出:
    One clear-action result or an explicit planning/refinement failure. This
    module does not own the global task stage or commit scene epochs.
    返回一次清障结果或明确规划/补扫失败；不拥有全局任务阶段，也不提交 epoch。
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

import active_view_planning
import blocker_action_policy
import blocker_relocation
import blocker_relocation_execution
import clutter_perception
import config as cfg
import evaluate_grasp_shapes as eval_shapes
import graspnet_from_mujoco as bridge
import observed_path_safety
import push_clearance
import scan_motion
import grasp_execution as shape_runner
import workspace_nbv
from geometry_cloud import point_cloud
from graspnet_session import get_graspnet_session
from observed_occupancy import build_occupancy
from task_logic import preserve_corridor_refinement_request, target_workspace_anchor_ready


@dataclass(frozen=True)
class ClearWorkflowDependencies:
    """Collect replaceable policies used by clear-action orchestration.

    English contract:
        The root workflow may supply compatible callables for tests or an
        integration adapter. Production defaults always point to the canonical
        implementations in this module and ``task_logic``.

    中文契约：
        根工作流可为测试或集成适配器注入兼容函数；生产默认值始终
        指向本模块和 ``task_logic`` 中的唯一标准实现。
    """

    conservative_push_readiness: Callable[..., tuple[bool, str]]
    local_clear_executor: Callable[..., tuple[bool, dict[str, object]]]
    relocation_executor: Callable[..., tuple[bool, dict[str, object]]]
    workspace_anchor_ready: Callable[..., bool]
    clear_once_executor: Callable[..., tuple[bool, dict[str, object]]]


def hidden_target_conservative_push_readiness(
    scan: dict[str, object],
    blocker,
) -> tuple[bool, str]:
    """Gate the raw-bounds push fallback for one hidden-target occluder.

    中文：仅在广角环境普查已经完成、且障碍具有足够多视角
    与点云证据时，允许宽底大障碍使用保守原始边界执行推动。
    这包括普查后刚发现目标、但障碍 OBB 仍因多视角表面不一致而
    标记为 uncertain 的情况；未执行普查时不放宽常规清障。

    Inputs / 输入:
        scan: latest merged observation and environment-survey audit.
        blocker: selected segmented blocker with observed occupancy.

    Outputs / 输出:
        ``(allowed, reason)`` for logs, tests, and both clear-action gates.
    """

    if not bool(getattr(cfg, "TARGET_SEARCH_CONSERVATIVE_PUSH_ENABLED", False)):
        return False, "feature_disabled"
    survey = scan.get("environment_survey", {})
    if not isinstance(survey, dict) or not bool(survey.get("completed", False)):
        return False, "environment_survey_incomplete"
    occupancy = getattr(blocker, "occupancy", None)
    if occupancy is None:
        return False, "occupancy_missing"
    if not bool(occupancy.uncertain):
        return False, "occupancy_already_confident"
    minimum_views = max(1, int(getattr(cfg, "TARGET_SEARCH_CONSERVATIVE_PUSH_MIN_VIEWS", 2)))
    if len(occupancy.source_views) < minimum_views:
        return False, "insufficient_source_views"
    minimum_points = max(1, int(getattr(cfg, "TARGET_SEARCH_CONSERVATIVE_PUSH_MIN_POINTS", 200)))
    if len(occupancy.raw_points) < minimum_points:
        return False, "insufficient_observed_points"
    assessment = blocker_action_policy.assess_blocker_action(occupancy)
    raw_stable, _ = blocker_action_policy.conservative_raw_push_stability(
        occupancy,
        push_stability_min=float(
            getattr(
                cfg,
                "TARGET_SEARCH_CONSERVATIVE_PUSH_STABILITY_MIN",
                cfg.BLOCKER_PUSH_STABILITY_MIN,
            )
        ),
    )
    if not (
        (assessment.preferred_action == "push" and assessment.push_stable)
        or raw_stable
    ):
        return False, "blocker_not_push_stable_in_observed_bounds"
    target_visible = len(np.asarray(scan.get("target_points", np.empty((0, 3))), dtype=np.float64)) >= 3
    return True, (
        "survey_completed_conservative_raw_bounds"
        if target_visible
        else "survey_exhausted_conservative_raw_bounds"
    )


def surveyed_conservative_push_names(
    scan: dict[str, object],
    blockers: list[object],
    *,
    readiness_fn: Callable[..., tuple[bool, str]] | None = None,
) -> set[str]:
    """Return surveyed blockers independently approved for conservative push.

    English contract:
        Inputs are the latest observation-only scan and segmented blocker
        records. Each blocker is evaluated by
        ``hidden_target_conservative_push_readiness``. The returned names may
        support a selected blocker or an adjacent group plan, but do not alter
        blocker ranking or execute motion.

    中文契约：
        输入为最新纯观测扫描和分割障碍记录。函数逐个调用
        ``hidden_target_conservative_push_readiness``，返回独立通过普查、
        点数、多视角和原始边界稳定性门控的名称。该集合只为单体或相邻
        整组推动提供资格，不改变障碍排序，也不执行运动。
    """

    readiness_fn = readiness_fn or hidden_target_conservative_push_readiness
    approved: set[str] = set()
    for blocker in blockers:
        allowed, _ = readiness_fn(scan, blocker)
        if allowed:
            approved.add(str(blocker.name))
    return approved


def group_push_readiness_audit(
    scan: dict[str, object],
    members: tuple[object, ...],
    *,
    readiness_fn: Callable[..., tuple[bool, str]] | None = None,
) -> tuple[bool, dict[str, dict[str, object]]]:
    """Audit every adjacent-group member against the two observation gates.

    English contract:
        Inputs are the latest observation-only scan and the proposed adjacent
        blocker members. A member passes either the normal confident occupancy
        gate or the completed-survey conservative raw-bounds gate. The result
        contains only RGB-D occupancy metadata and never simulator body poses.

    中文契约：
        输入为最新纯观测扫描和候选相邻障碍成员。每个成员必须通过常规可信
        占用门控，或通过完成环境普查后的 raw-bounds 保守门控。输出只包含
        RGB-D 占用审计信息，不读取或记录 MuJoCo 物体真值位姿。

    Returns / 返回:
        ``(all_ready, audit_by_name)``. Each audit record reports the accepted
        gate, rejection reason, source-view count and observed-point count.
        返回整组是否可推，以及按障碍名称索引的逐成员门控详情。
    """

    readiness_fn = readiness_fn or hidden_target_conservative_push_readiness
    audit: dict[str, dict[str, object]] = {}
    all_ready = True
    for member in members:
        regular_ready, regular_reason = push_clearance.blocker_push_readiness(member)
        conservative_ready = False
        conservative_reason = "not_required"
        if not regular_ready:
            conservative_ready, conservative_reason = readiness_fn(
                scan,
                member,
            )
        accepted = bool(regular_ready or conservative_ready)
        occupancy = getattr(member, "occupancy", None)
        audit[str(member.name)] = {
            "accepted": accepted,
            "gate": (
                "confident_occupancy"
                if regular_ready
                else "surveyed_conservative_raw_bounds"
                if conservative_ready
                else "rejected"
            ),
            "regular_reason": regular_reason,
            "conservative_reason": conservative_reason,
            "source_views": len(occupancy.source_views) if occupancy is not None else 0,
            "observed_points": len(occupancy.raw_points) if occupancy is not None else 0,
        }
        all_ready = all_ready and accepted
    return all_ready, audit


def sparse_target_workspace_anchor(target_points: np.ndarray) -> np.ndarray | None:
    """Return a robust target center when any minimal 3D evidence exists.

    English contract:
        Input is the segmented RGB-D target cloud. Three or more points return
        their coordinate-wise median; fewer points return ``None``. The center
        is only an anchor for the conservative 60 mm keepout used by adjacent
        group clearing. It does not mark the target grasp-ready.

    中文契约：
        输入为 RGB-D 分割得到的目标点云。至少三个点时返回逐坐标中位中心，
        否则返回 ``None``。这个中心只用于相邻障碍整体清理时锚定保守的
        60 mm 目标保护区，不代表目标已经满足抓取或完整建模条件。
    """

    points = np.asarray(target_points, dtype=np.float64).reshape(-1, 3)
    if len(points) < 3:
        return None
    return np.median(points, axis=0)


@contextmanager
def collision_geoms_disabled(mujoco, model, data, geom_names: Sequence[str]):
    """Temporarily disable named nonphysical collision proxies.

    Inputs are explicit geom names. Original masks are restored in ``finally``
    even after a guarded stop. This helper is used only for proxies documented
    as absent from the physical SO-101.

    输入为明确的 geom 名称。即使运动守卫中止，``finally`` 也会恢复
    原始碰撞掩码。本工具只用于文档已声明在真实 SO-101 上不存在的代理体。
    """

    requested = {str(name) for name in geom_names}
    saved: list[tuple[int, int, int]] = []
    for geom_id in range(model.ngeom):
        if str(model.geom(geom_id).name) not in requested:
            continue
        saved.append(
            (
                int(geom_id),
                int(model.geom_contype[geom_id]),
                int(model.geom_conaffinity[geom_id]),
            )
        )
        model.geom_contype[geom_id] = 0
        model.geom_conaffinity[geom_id] = 0
    mujoco.mj_forward(model, data)
    try:
        yield
    finally:
        for geom_id, contype, conaffinity in saved:
            model.geom_contype[geom_id] = contype
            model.geom_conaffinity[geom_id] = conaffinity
        mujoco.mj_forward(model, data)


def verified_scan_return_route(
    scan: dict[str, object],
    current_qpose: np.ndarray,
    home_qpose: np.ndarray,
    *,
    terminal_tolerance: float = 0.01,
    home_tolerance: float = 0.02,
) -> tuple[np.ndarray, ...]:
    """Return a previously executed scan route in reverse order.

    English contract:
        Inputs are the latest scan audit, current measured joints, and HOME.
        The route is accepted only when the robot is still at the recorded
        terminal pose and the reversed edge sequence ends at HOME. Invalid,
        stale, non-finite, or discontinuous records return an empty tuple.
        No simulator object pose or newly inferred shortcut is used.

    中文契约：
        输入最新扫描审计、当前实测关节与 HOME。只有当机器人
        仍在记录终点，且倒序路线最后回到 HOME 时才返回路线。
        过期、非有限数、不连续或不完整的记录返回空元组；
        不使用仿真物体位姿，也不现场猜捷径。
    """

    terminal = scan.get("verified_scan_terminal_qpose")
    raw_route = scan.get("verified_scan_return_qposes", ())
    if terminal is None or raw_route is None:
        return ()
    try:
        route_count = len(raw_route)
    except TypeError:
        return ()
    if route_count == 0:
        return ()
    current = np.asarray(current_qpose, dtype=np.float64).reshape(-1)
    terminal_array = np.asarray(terminal, dtype=np.float64).reshape(-1)
    home = np.asarray(home_qpose, dtype=np.float64).reshape(-1)
    if min(len(current), len(terminal_array), len(home)) < 6:
        return ()
    if not all(np.all(np.isfinite(item[:6])) for item in (current, terminal_array, home)):
        return ()
    if float(np.max(np.abs(current[:6] - terminal_array[:6]))) > terminal_tolerance:
        return ()

    route: list[np.ndarray] = []
    previous = current[:6]
    for raw_qpose in raw_route:
        qpose = np.asarray(raw_qpose, dtype=np.float64).reshape(-1)
        if len(qpose) < 6 or not np.all(np.isfinite(qpose[:6])):
            return ()
        candidate = qpose[:6].copy()
        if float(np.max(np.abs(candidate - previous))) <= 1e-6:
            continue
        route.append(candidate)
        previous = candidate
    if not route or float(np.max(np.abs(route[-1] - home[:6]))) > home_tolerance:
        return ()
    return tuple(route)


def verified_scan_start_anchor(
    scan: dict[str, object],
    current_qpose: np.ndarray,
    *,
    terminal_tolerance: float = 0.01,
) -> np.ndarray | None:
    """Return the current scan terminal as a safe clear-action anchor.

    The terminal is accepted only while the measured joints still match it.
    This is robot-state evidence from a successfully executed scan, not a new
    collision shortcut. / 只有当前实测关节仍与扫描终点一致时，才把该终点
    作为清障锚点；这是成功扫描留下的机器人状态证据，不是新猜的捷径。
    """

    terminal = scan.get("verified_scan_terminal_qpose")
    if terminal is None:
        return None
    current = np.asarray(current_qpose, dtype=np.float64).reshape(-1)
    recorded = np.asarray(terminal, dtype=np.float64).reshape(-1)
    if min(len(current), len(recorded)) < 6:
        return None
    if not np.all(np.isfinite(current[:6])) or not np.all(np.isfinite(recorded[:6])):
        return None
    if float(np.max(np.abs(current[:6] - recorded[:6]))) > terminal_tolerance:
        return None
    return current[:6].copy()


def select_local_clear_start_anchor(
    scan: dict[str, object],
    current_qpose: np.ndarray,
    *,
    target_workspace_anchored: bool,
) -> tuple[np.ndarray | None, str]:
    """Choose a manipulation-safe planning anchor for one clear action.

    Inputs / 输入:
        Latest RGB-D scan, measured robot joints, and whether real target
        points already anchor the target-local workspace.
    Output / 输出:
        ``(qpose, mode)``. A verified scan terminal proves that the camera
        route was safe, but it does not prove that a manipulation approach
        starting there is safe. Every physical clear action therefore returns
        ``None`` so the caller retraces the verified scan route to HOME before
        planning.

        输入最新 RGB-D 扫描、机器人实测关节和目标工作区是否已由
        真实目标点云锚定。扫描终点只能证明相机路线安全，不能
        证明从该姿态开始推动也安全。因此所有物理清障都返回
        ``None``，要求调用者沿已验证扫描轨迹回到 HOME 后再规划。
    """

    if not target_workspace_anchored:
        return None, "home_target_reveal"
    return None, "home_target_workspace"


def recover_to_home_from_observation(
    mujoco,
    model,
    data,
    scan: dict[str, object],
    viewer=None,
) -> dict[str, object]:
    """Reach HOME by verified scan retrace, then generic safe fallback.

    Planning consumes only robot kinematics and the latest RGB-D occupancies.
    Runtime MuJoCo contact and object motion are used only as the permitted
    safety/verification layer. A contact stops the current segment immediately;
    the function never continues through an object.

    规划只使用机器人运动学和最新 RGB-D 占用。MuJoCo 接触与物体位移
    只用作允许的执行安全/验证层；一旦接触就停止当前路段，不会继续顶着物体运动。
    """

    home = np.clip(
        np.asarray(eval_shapes.HOME, dtype=np.float64),
        model.jnt_range[:6, 0],
        model.jnt_range[:6, 1],
    )
    occupancies = tuple(scan.get("occupancies", {}).values())
    ignored_proxies = tuple(
        getattr(cfg, "GLOBAL_VIEW_IGNORED_PROXY_GEOMS", ())
    )
    route_rejections: list[dict[str, object]] = []
    motion_audit: list[dict[str, object]] = []
    motion_failure_reason = ""
    selected_mode = None
    selected_route = None
    current = np.asarray(data.qpos[:6], dtype=np.float64).copy()
    verified_route = verified_scan_return_route(scan, current, home)
    if verified_route:
        # This exact route was executed successfully after the latest scene
        # change. Runtime target, clutter, platform, and pad contact guards stay
        # active while reversing it. / 这条路线是最新场景变化后
        # 真实成功执行过的路线；倒序返回时仍启用目标、障碍、
        # 平台和 pad 的实时接触守卫。
        selected_mode = "verified_scan_retrace"
        selected_route = verified_route
    else:
        for route_mode, route_qposes in workspace_nbv._workspace_route_candidates(
            model,
            current,
            home,
        ):
            check = observed_path_safety.check_observed_qpose_chain(
                mujoco,
                model,
                (current, *route_qposes),
                occupancies,
                ignored_robot_geoms=ignored_proxies,
            )
            if check.safe:
                selected_mode = str(route_mode)
                selected_route = tuple(route_qposes)
                break
            route_rejections.append({"route_mode": route_mode, **check.to_log()})
    if selected_route is None:
        return {
            "success": False,
            "reason": "observed_home_route_unavailable",
            "route_mode": None,
            "route_rejections": route_rejections,
            "contacts": [],
            "object_displacements": {},
        }

    watched_geom_ids = {
        int(geom_id)
        for geom_id in range(model.ngeom)
        if str(model.geom(geom_id).name) in {"target", "platform"}
        or str(model.geom(geom_id).name).startswith("clutter_")
    }
    watched_bodies = {
        str(model.body(model.geom_bodyid[geom_id]).name): int(model.geom_bodyid[geom_id])
        for geom_id in watched_geom_ids
        if str(model.body(model.geom_bodyid[geom_id]).name) not in {"world", "platform"}
    }
    starts = {
        name: np.asarray(data.xpos[body_id], dtype=np.float64).copy()
        for name, body_id in watched_bodies.items()
    }

    def contact_guard():
        """Return current robot contacts with watched task geoms.

        中文：返回机械臂当前与目标、平台或障碍的接触，用于回撤守卫。
        """

        return eval_shapes.robot_contacts_with_geoms(
            model,
            data,
            watched_geom_ids,
            max_distance=0.0,
        )

    contacts: list[str] = []
    with collision_geoms_disabled(
        mujoco,
        model,
        data,
        ignored_proxies,
    ):
        for waypoint_index, waypoint in enumerate(selected_route):
            motion_result = scan_motion.move_to_measured(
                mujoco,
                model,
                data,
                waypoint,
                viewer=viewer,
                guard=contact_guard,
                settle_steps=(30 if waypoint_index == len(selected_route) - 1 else 0),
            )
            motion_audit.append(
                {
                    "waypoint": int(waypoint_index),
                    **motion_result.to_log(),
                }
            )
            contacts = list(motion_result.contacts)
            if not motion_result.completed:
                motion_failure_reason = motion_result.reason
                break

    displacements = {
        name: float(
            np.linalg.norm(
                np.asarray(data.xpos[body_id], dtype=np.float64) - starts[name]
            )
        )
        for name, body_id in watched_bodies.items()
    }
    max_displacement = max(displacements.values(), default=0.0)
    return {
        "success": not motion_failure_reason and not contacts and max_displacement < 0.003,
        "reason": (
            motion_failure_reason
            if motion_failure_reason
            else "unplanned_object_motion"
            if max_displacement >= 0.003
            else "ok"
        ),
        "route_mode": selected_mode,
        "route_waypoints": len(selected_route),
        "route_rejections": route_rejections,
        "motion_audit": motion_audit,
        "contacts": contacts,
        "object_displacements": displacements,
        "max_object_displacement": max_displacement,
        "hard_motion_failure": max_displacement >= 0.005,
    }


def blocker_geometry_refinement_completed(
    scan: dict[str, object],
    blocker_name: str,
) -> bool:
    """Return whether one blocker was sufficiently rescanned this scene epoch.

    Inputs / 输入:
        The current scan and blocker name. Only records owned by the same
        ``scene_epoch`` are considered.
        当前扫描与障碍名称；仅认可同一 ``scene_epoch`` 的记录。

    Output / 输出:
        ``True`` only when a refinement view was captured and its resulting
        geometry evidence is sufficient. Stale, skipped, and insufficient
        records return ``False``.
        仅当补扫已执行且补扫后几何充分时返回 ``True``。
    """

    records = dict(scan.get("blocker_geometry_refinement_records", {}) or {})
    record = dict(records.get(str(blocker_name), {}) or {})
    after = dict(record.get("after", {}) or {})
    return bool(
        int(record.get("scene_epoch", -1)) == int(scan.get("scene_epoch", 0) or 0)
        and record.get("performed", False)
        and after.get("sufficient", False)
    )


def make_blocker_geometry_refinement_request(
    scan: dict[str, object],
    clear_info: dict[str, object],
    attempts: dict[str, int],
) -> dict[str, object] | None:
    """Create one bounded pre-push rescan request after a planning-only failure.

    Inputs / 输入:
        Latest observation, clear-planner failure details, and per-blocker
        refinement counts. Any physical push/relocation record disables reuse of
        the old cloud.
        最新观测、清障规划失败信息和逐障碍补扫次数；一旦已有任何
        物理推动或搬移记录，就禁止复用旧点云。

    Outputs / 输出:
        A request carrying the unchanged scan and selected blocker, or ``None``
        when geometry is already sufficient, the failure followed execution, or
        the one-shot budget was consumed.
        返回包含静态扫描和待推障碍的请求；若几何已充分、已执行
        物理动作或一次性预算已用完，则返回 ``None``。
    """

    if not bool(getattr(cfg, "PREPUSH_BLOCKER_REFINEMENT_ENABLED", False)):
        return None
    current_action_executed = clear_info.get("current_action_executed")
    if current_action_executed is None:
        # Backward-compatible fallback: older callers expose only action lists.
        # 新调用显式区分“本次尝试”和“本回合累计历史”；旧调用仍按动作列表判断。
        current_action_executed = bool(
            clear_info.get("pushes") or clear_info.get("relocations")
        )
    if bool(current_action_executed):
        return None
    if str(clear_info.get("reason", "")) not in {
        "clear_action_unavailable",
        "local_clear_unavailable",
        "blocker_occupancy_uncertain",
        "blocker_geometry_refinement_required",
    }:
        return None
    blocker_name = str(clear_info.get("blocker", "")).split(",", 1)[0].strip()
    if not blocker_name:
        return None
    scene_epoch = int(scan.get("scene_epoch", 0) or 0)
    attempt_key = f"{blocker_name}@epoch_{scene_epoch}"
    if attempts.get(attempt_key, attempts.get(blocker_name, 0)) >= int(
        getattr(cfg, "PREPUSH_BLOCKER_REFINEMENT_MAX_ATTEMPTS", 1)
    ):
        return None
    if not scan.get("_raw_view_outputs"):
        return None
    evidence = active_view_planning.blocker_geometry_evidence(scan, blocker_name)
    force_refinement = bool(clear_info.get("force_geometry_refinement", False))
    if evidence.get("sufficient", False) and not force_refinement:
        return None
    return {
        "blocker": blocker_name,
        "scene_epoch": scene_epoch,
        "attempt_key": attempt_key,
        "source_scan": scan,
        # Keep the short-clear intent under coordinator ownership. Coverage
        # adapters may rebuild scan dictionaries, so an incidental source-scan
        # field is not a reliable state-transition contract.
        # 短清障意图由协调器显式持有；覆盖记忆适配器可能重建 scan，
        # 因而不能把旧 scan 内的临时字段当作状态交接契约。
        "grasp_corridor_clear_request": dict(
            scan.get("grasp_corridor_clear_request", {}) or {}
        ),
        "force_refinement": force_refinement,
        "trigger": str(
            clear_info.get(
                "geometry_refinement_trigger",
                "planning_only_clear_failure_with_incomplete_geometry",
            )
        ),
        "evidence_before": evidence,
    }


def execute_local_clear(
    mujoco,
    model,
    data,
    scan: dict[str, object],
    args: argparse.Namespace,
    preferred_blocker_names: list[str] | None = None,
    excluded_push_edges: dict[str, set[str]] | None = None,
    viewer=None,
) -> tuple[bool, dict[str, object]]:
    """Push the nearest grasp blocker by the smallest observed local-clear plan.

    中文：根据最新观测占用，为最相关抓取阻挡物规划并执行最小的局部
    推动。占用不确定时默认拒绝推动；只有完成环境普查且原始观测
    边界能证明障碍宽底稳定时，才使用支撑平面锚定的保守高度回退。

    Inputs / 输入:
        scan: latest easy-task scan with target_points, clutter, and
            grasp_blockers.
        args: push enable/disable and runtime settings.
        最新扫描结果、运行参数、可选的首选障碍名称列表和 viewer。

    Outputs / 输出:
        (pushed, info). On failure, info["reason"] explains why no local clear
        action was taken. This function does not read target body truth; the
        caller verifies target movement by rescanning after the push.
        ``(是否已推动, 详情)``。失败时 ``info["reason"]`` 给出未执行或执行
        失败的原因。决策不读取目标真值位姿，推动后由调用者重新扫描验证。
    """

    target_points = np.asarray(
        scan.get("planning_target_points", scan.get("target_points", np.empty((0, 3)))),
        dtype=np.float64,
    )
    # Seven hundred observed target points are enough to anchor the 60 mm
    # workspace and choose a clearing endpoint. The stricter 70% surface gate
    # is intentionally reserved for the final grasp-ready decision.
    # 700 个真实目标点足以锚定 60 mm 工作区并选择清障终点；更严格的
    # 70% 表面门槛只用于最终可抓取判定，不再改变推动动作语义。
    target_workspace_anchored = target_workspace_anchor_ready(scan, args)
    corridor_request = dict(scan.get("grasp_corridor_clear_request", {}) or {})
    corridor_blocker = str(corridor_request.get("blocker", ""))
    blockers = (
        list(scan.get("grasp_blockers", []))
        if target_workspace_anchored
        else []
    )
    if target_workspace_anchored and preferred_blocker_names:
        preferred_set = {str(name) for name in preferred_blocker_names}
        # Workspace clearing is broader than one grasp corridor: include every
        # observed object selected by the target-centred workspace gate.
        # 工作区清障不只针对当前抓取通道：纳入所有被目标工作区门控
        # 选中的已观测物体。
        blockers = [item for item in scan.get("clutter", []) if item.name in preferred_set]
    if target_workspace_anchored and not blockers:
        blockers = clutter_perception.blockers_for_grasp(target_points, list(scan.get("clutter", [])))
    if not target_workspace_anchored:
        likely = set(str(name) for name in scan.get("likely_occluders", []))
        blockers = [item for item in scan.get("clutter", []) if not likely or item.name in likely]
    if preferred_blocker_names:
        preferred_set = {str(name) for name in preferred_blocker_names}
        blockers = [item for item in blockers if item.name in preferred_set]
    if corridor_blocker:
        blockers = [item for item in blockers if item.name == corridor_blocker]
    preferred_order = {str(name): index for index, name in enumerate(preferred_blocker_names or [])}
    blockers.sort(key=lambda item: (preferred_order.get(item.name, 10_000), item.name))
    if not blockers:
        return False, {"reason": "no_grasp_blocker_for_local_clear", "pushes": []}
    verified_by_name: dict[str, object] = {}
    for index, blocker in enumerate(blockers):
        prepared, evidence = blocker_with_verified_observed_obb(scan, blocker)
        blockers[index] = prepared
        verified_by_name[str(blocker.name)] = prepared
        if prepared is not blocker:
            shape_runner.print_stage(
                "blocker geometry accepted",
                {
                    "blocker": blocker.name,
                    "planning_geometry": "geometry_sufficient_observed_obb",
                    "center_shift_ratio": evidence.get("obb_center_shift_ratio"),
                    "size_change_ratio": evidence.get("obb_size_change_ratio"),
                    "surface_p90": evidence.get("obb_surface_residual_p90_m"),
                    "unconstrained": "+".join(
                        evidence.get("obb_unconstrained_directions", [])
                    )
                    or "-",
                },
            )
    conservative_push_names = surveyed_conservative_push_names(scan, blockers)
    uncertain_blockers: list[str] = []
    for blocker in blockers:
        ready, _ = push_clearance.blocker_push_readiness(blocker)
        if ready or blocker.name in conservative_push_names:
            continue
        uncertain_blockers.append(blocker.name)
    if uncertain_blockers:
        shape_runner.print_stage(
            "local clear unavailable",
            {
                "blocker": ",".join(uncertain_blockers),
                "reason": "blocker_occupancy_uncertain",
                "action": "reject_push_after_active_rescan",
            },
        )
        return False, {
            "reason": "blocker_occupancy_uncertain",
            "blocker": ",".join(uncertain_blockers),
            "pushes": [],
        }
    start_anchor, start_anchor_mode = select_local_clear_start_anchor(
        scan,
        data.qpos[:6],
        target_workspace_anchored=target_workspace_anchored,
    )
    if start_anchor is not None:
        recovery = {
            "success": True,
            "reason": "already_at_verified_scan_anchor",
            "route_mode": "verified_scan_anchor",
            "route_waypoints": 0,
            "contacts": [],
            "object_displacements": {},
            "max_object_displacement": 0.0,
        }
    else:
        recovery = recover_to_home_from_observation(
            mujoco,
            model,
            data,
            scan,
            viewer=viewer,
        )
        start_anchor = np.asarray(eval_shapes.HOME, dtype=np.float64).copy()
    shape_runner.print_stage(
        "local clear recovery",
        {
            "target": (
                "SCAN_ANCHOR"
                if start_anchor_mode == "verified_scan_anchor"
                else "HOME"
            ),
            "success": recovery.get("success", False),
            "route": recovery.get("route_mode") or "-",
            "contacts": ";".join(recovery.get("contacts", [])) or "-",
            "max_object_motion": f"{float(recovery.get('max_object_displacement', 0.0)):.4f}",
            "reason": recovery.get("reason", "unknown"),
        },
    )
    if not recovery.get("success", False):
        return False, {
            "reason": "local_clear_recovery_unavailable",
            "detail": recovery,
            "blocker": blockers[0].name,
            "pushes": [],
        }
    target_center = sparse_target_workspace_anchor(target_points)
    clutter = [
        verified_by_name.get(str(item.name), item)
        for item in scan.get("clutter", [])
    ]
    if not target_workspace_anchored:
        # A selected occluder may be physically coupled to a neighbouring
        # blocker. Approve that passive member only when it independently
        # passes the same completed-survey conservative gate.
        # 被选遮挡物可能与相邻障碍耦合。只有被动成员也独立通过相同的
        # 普查保守门控时，才允许它加入整体推动。
        conservative_push_names.update(
            surveyed_conservative_push_names(scan, clutter)
        )
    # A grasp-corridor request concerns one observed blocker and one candidate.
    # Do not silently turn it into a coupled-body action; if the short single
    # push is unsafe, the normal full-clear fallback below may still select the
    # existing group strategy.
    # 抓取通道请求只对应一个障碍和一个候选，不得静默升级成整体推动；
    # 短推不安全时，下方完整清障回退仍可使用既有整体策略。
    push_group = (
        None
        if corridor_blocker
        else push_clearance.select_adjacent_large_push_group(blockers, clutter)
    )
    excluded_edges: dict[str, set[str]] = {
        blocker.name: set((excluded_push_edges or {}).get(blocker.name, set()))
        for blocker in blockers
    }
    if push_group is not None:
        excluded_edges.setdefault(push_group.contact.name, set())
        shape_runner.print_stage(
            "adjacent group push candidate",
            {
                "members": ",".join(push_group.names),
                "direct_contact": push_group.contact.name,
                "passive_member": push_group.passive.name,
                "observed_gap": f"{push_group.gap:.3f}",
                "transfer_direction": np.round(push_group.transfer_direction, 3).tolist(),
                "decision_source": "observed_occupancy_only",
            },
        )
    diagnostics_by_blocker: dict[str, dict[str, object]] = {}
    attempted_results: list[dict[str, object]] = []
    max_attempts = max(1, int(getattr(cfg, "CLUTTER_LOCAL_CLEAR_PLAN_ATTEMPTS", 3)))

    for attempt_index in range(max_attempts):
        selected = None
        # Blocker rotation / 障碍轮换：受保护的接近失败后更换首选障碍，
        # 让多物体场景先尝试其他真正阻挡物，而不是反复接近同一拥挤侧。
        ordered = blockers[attempt_index % len(blockers) :] + blockers[: attempt_index % len(blockers)]
        if push_group is not None:
            group_diagnostics: dict[str, object] = {}
            # Sparse but non-empty target geometry already anchors the 60 mm
            # work sphere. For a coupled pair, planning both occupancies out of
            # that sphere is more informative than requiring one direction to
            # retreat from every per-blocker shadow axis. Truly unseen targets
            # still use the conservative reveal planner.
            # 稀疏但非空的目标点云已经足以锚定 60 mm 工作区。整体推动应让
            # 两个占用共同退出该工作区；只有目标完全不可见时才使用阴影揭露规则。
            group_target_located = bool(target_workspace_anchored)
            group_conservative, group_readiness = group_push_readiness_audit(
                scan,
                push_group.members,
            )
            shape_runner.print_stage(
                "adjacent group push readiness",
                {
                    "members": ",".join(push_group.names),
                    "all_ready": group_conservative,
                    "member_gates": ";".join(
                        (
                            f"{name}:{record['gate']}:"
                            f"{record['conservative_reason']}:"
                            f"views={record['source_views']}:"
                            f"points={record['observed_points']}"
                        )
                        for name, record in group_readiness.items()
                    ),
                },
            )
            if group_target_located:
                group_plan = push_clearance.plan_local_clear_push(
                    mujoco,
                    model,
                    push_group.contact,
                    target_points,
                    start_anchor.copy(),
                    clutter=clutter,
                    grasp_clearance=cfg.CLUTTER_GRASP_CLEARANCE,
                    engage_xy=target_center[:2],
                    avoid_clutter=True,
                    exclude_edges=excluded_edges[push_group.contact.name],
                    diagnostics=group_diagnostics,
                    allow_conservative_uncertain=group_conservative,
                    group_members=push_group.members,
                    position_only_approach=True,
                    geometry_refinement_completed=blocker_geometry_refinement_completed(
                        scan,
                        push_group.contact.name,
                    ),
                )
            else:
                group_plan = push_clearance.plan_target_reveal_push(
                    mujoco,
                    model,
                    push_group.contact,
                    start_anchor.copy(),
                    list(scan.get("target_search_hypotheses", [])),
                    clutter=clutter,
                    avoid_clutter=True,
                    diagnostics=group_diagnostics,
                    allow_conservative_uncertain=group_conservative,
                    group_members=push_group.members,
                    geometry_refinement_completed=blocker_geometry_refinement_completed(
                        scan,
                        push_group.contact.name,
                    ),
                )
            group_key = "group:" + "+".join(push_group.names)
            diagnostics_by_blocker[group_key] = group_diagnostics
            if group_plan is not None:
                selected = (push_group.contact, group_plan, group_plan.strategy)
            else:
                shape_runner.print_stage(
                    "adjacent group push unavailable",
                    {
                        "members": ",".join(push_group.names),
                        "direct_contact": push_group.contact.name,
                        "attempt": f"{attempt_index + 1}/{max_attempts}",
                        "reason": group_diagnostics.get("reason", "no_safe_group_plan"),
                        "blocked_edges": ",".join(
                            f"{edge}:{reason}"
                            for edge, reason in group_diagnostics.get("blocked_edges", {}).items()
                        )
                        or "-",
                        "best_ik": group_diagnostics.get("best_ik_by_edge", {}),
                        "ik_feasible": group_diagnostics.get("feasible_ik_attempts", []),
                        "rejection_counts": group_diagnostics.get("rejection_counts", {}),
                        "target_clearance": group_diagnostics.get(
                            "target_rejection_summary", {}
                        ),
                    },
                )
        for blocker in ordered if selected is None else []:
            diagnostics: dict[str, object] = {}
            if target_workspace_anchored:
                plan = push_clearance.plan_local_clear_push(
                    mujoco,
                    model,
                    blocker,
                    target_points,
                    start_anchor.copy(),
                    clutter=clutter,
                    grasp_clearance=cfg.CLUTTER_GRASP_CLEARANCE,
                    engage_xy=np.asarray(
                        corridor_request.get("engage_xy", target_center[:2]),
                        dtype=float,
                    )[:2],
                    jaw_axis=(
                        np.asarray(corridor_request.get("jaw_axis"), dtype=float)[:2]
                        if corridor_request.get("jaw_axis") is not None
                        else None
                    ),
                    avoid_clutter=True,
                    exclude_edges=excluded_edges[blocker.name],
                    diagnostics=diagnostics,
                    allow_conservative_uncertain=blocker.name in conservative_push_names,
                    position_only_approach=True,
                    geometry_refinement_completed=blocker_geometry_refinement_completed(
                        scan,
                        blocker.name,
                    ),
                    grasp_corridor_clear=bool(
                        corridor_blocker and blocker.name == corridor_blocker
                    ),
                )
                if plan is None and corridor_blocker and blocker.name == corridor_blocker:
                    corridor_diagnostics = dict(diagnostics)
                    if preserve_corridor_refinement_request(corridor_diagnostics):
                        diagnostics = corridor_diagnostics
                        diagnostics["grasp_corridor_fallback"] = {
                            "attempted": False,
                            "outcome": "refinement_required_first",
                        }
                    else:
                        # A bounded corridor request must remain bounded. If its
                        # guarded short push is unavailable after refinement,
                        # return control to the size-aware action policy instead
                        # of silently replacing 12-25 mm with a long workspace
                        # push. / 通道短推在补扫后仍不可用时，交还尺寸感知
                        # 策略；不得把 12-25 mm 意图静默扩张成长行程推动。
                        diagnostics = corridor_diagnostics
                        diagnostics["grasp_corridor_fallback"] = {
                            "attempted": False,
                            "outcome": "return_to_size_aware_policy",
                        }
            else:
                plan = push_clearance.plan_target_reveal_push(
                    mujoco,
                    model,
                    blocker,
                    start_anchor.copy(),
                    list(scan.get("target_search_hypotheses", [])),
                    clutter=clutter,
                    avoid_clutter=True,
                    diagnostics=diagnostics,
                    allow_conservative_uncertain=blocker.name in conservative_push_names,
                    geometry_refinement_completed=blocker_geometry_refinement_completed(
                        scan,
                        blocker.name,
                    ),
                )
                if (
                    plan is None
                    and bool(getattr(args, "allow_risky_clear_fallback", False))
                ):
                    safe_diagnostics = dict(diagnostics)
                    risk_diagnostics: dict[str, object] = {}
                    plan = push_clearance.plan_target_reveal_push(
                        mujoco,
                        model,
                        blocker,
                        start_anchor.copy(),
                        list(scan.get("target_search_hypotheses", [])),
                        clutter=clutter,
                        avoid_clutter=True,
                        diagnostics=risk_diagnostics,
                        allow_conservative_uncertain=(
                            blocker.name in conservative_push_names
                        ),
                        risk_mode=True,
                        geometry_refinement_completed=blocker_geometry_refinement_completed(
                            scan,
                            blocker.name,
                        ),
                    )
                    diagnostics = {
                        **risk_diagnostics,
                        "risk_fallback": {
                            "enabled": True,
                            "entered_after_safe_planning_exhausted": True,
                            "safe_failure": safe_diagnostics,
                            "outcome": (
                                "feasible" if plan is not None else "unavailable"
                            ),
                        },
                    }
                    shape_runner.print_stage(
                        "risky reveal fallback",
                        {
                            "blocker": blocker.name,
                            "safe_planning": "exhausted",
                            "outcome": (
                                "feasible" if plan is not None else "unavailable"
                            ),
                            "ik_tested": risk_diagnostics.get(
                                "tested_ik_configurations", 0
                            ),
                            "constraints": "no_tip,on_platform",
                        },
                    )
            if plan is None:
                diagnostics["terminal_diagnosis"] = (
                    push_clearance.summarize_push_planning_failure(diagnostics)
                )
            diagnostics_by_blocker[blocker.name] = diagnostics
            if plan is not None:
                selected = (blocker, plan, plan.strategy)
                break
            terminal_diagnosis = diagnostics.get("terminal_diagnosis", {})
            primary_evidence = diagnostics.get(
                "primary_rejection_details", diagnostics
            )
            shape_runner.print_stage(
                "local clear candidate unavailable",
                {
                    "blocker": blocker.name,
                    "attempt": f"{attempt_index + 1}/{max_attempts}",
                    "reason": diagnostics.get("reason", "candidate_filters_exhausted"),
                    "contact_fallback": (
                        "fixed_root->fixed_pad"
                        if diagnostics.get("root_to_pad_fallback", False)
                        else "-"
                    ),
                    "root_fallback_trigger": diagnostics.get(
                        "root_fallback_trigger",
                        "-",
                    ),
                    "fallback_outcome": diagnostics.get("fallback_outcome", "-"),
                    "ik_tested": diagnostics.get(
                        "tested_ik_configurations",
                        diagnostics.get("primary_tested_ik_configurations", 0),
                    ),
                    "fallback_ik_tested": diagnostics.get(
                        "fallback_tested_ik_configurations",
                        0,
                    ),
                    "blocked_edges": ",".join(
                        f"{edge}:{reason}" for edge, reason in diagnostics.get("blocked_edges", {}).items()
                    )
                    or "-",
                    "rejection_counts": ";".join(
                        f"{edge}[{','.join(f'{reason}={count}' for reason, count in sorted(counts.items()))}]"
                        for edge, counts in diagnostics.get(
                            "rejection_counts",
                            diagnostics.get("primary_rejection_counts", {}),
                        ).items()
                    )
                    or "-",
                    "ik_feasible": len(primary_evidence.get("feasible_ik_attempts", [])),
                    "best_ik": primary_evidence.get("best_ik_by_edge", {}),
                    "feasible_ik_details": primary_evidence.get(
                        "feasible_ik_attempts", []
                    ),
                    "target_clearance": primary_evidence.get(
                        "target_rejection_summary", {}
                    ),
                    "platform_clearance": primary_evidence.get(
                        "platform_rejection_summary", {}
                    ),
                    "terminal_diagnosis": terminal_diagnosis.get(
                        "summary", "-"
                    ),
                    "edge_diagnosis": terminal_diagnosis.get("edges", []),
                    "workspace_directions": diagnostics.get(
                        "direction_details",
                        diagnostics.get("primary_direction_details", {}),
                    ),
                    "direction_generation": diagnostics.get(
                        "direction_generation",
                        diagnostics.get("primary_direction_generation", {}),
                    ),
                    "primary_direction_generation": diagnostics.get(
                        "primary_direction_generation",
                        {},
                    ),
                    "fallback_direction_generation": diagnostics.get(
                        "fallback_direction_generation",
                        {},
                    ),
                },
            )
        if (
            selected is None
            and bool(getattr(args, "allow_risky_clear_fallback", False))
            and target_workspace_anchored
        ):
            # This is one explicit second tier, not a competing workflow.
            # Every normal blocker/contact candidate above must fail first.
            # 这是同一规划器的显式第二层，不是另一套工作流；只有上方所有
            # 普通障碍与接触候选均失败后才会进入。
            for blocker in ordered:
                risk_diagnostics: dict[str, object] = {}
                risk_plan = push_clearance.plan_local_clear_push(
                    mujoco,
                    model,
                    blocker,
                    target_points,
                    start_anchor.copy(),
                    clutter=clutter,
                    grasp_clearance=cfg.CLUTTER_GRASP_CLEARANCE,
                    engage_xy=np.asarray(
                        corridor_request.get("engage_xy", target_center[:2]),
                        dtype=float,
                    )[:2],
                    jaw_axis=(
                        np.asarray(corridor_request.get("jaw_axis"), dtype=float)[:2]
                        if corridor_request.get("jaw_axis") is not None
                        else None
                    ),
                    avoid_clutter=True,
                    exclude_edges=excluded_edges[blocker.name],
                    diagnostics=risk_diagnostics,
                    allow_conservative_uncertain=(
                        blocker.name in conservative_push_names
                    ),
                    position_only_approach=True,
                    geometry_refinement_completed=blocker_geometry_refinement_completed(
                        scan,
                        blocker.name,
                    ),
                    grasp_corridor_clear=bool(
                        corridor_blocker and blocker.name == corridor_blocker
                    ),
                    risk_mode=True,
                )
                safe_diagnostics = diagnostics_by_blocker.get(blocker.name, {})
                diagnostics_by_blocker[blocker.name] = {
                    **risk_diagnostics,
                    "risk_fallback": {
                        "enabled": True,
                        "entered_after_safe_planning_exhausted": True,
                        "safe_failure": safe_diagnostics,
                        "outcome": (
                            "feasible" if risk_plan is not None else "unavailable"
                        ),
                    },
                }
                shape_runner.print_stage(
                    "risky clear fallback",
                    {
                        "blocker": blocker.name,
                        "safe_planning": "exhausted",
                        "outcome": (
                            "feasible" if risk_plan is not None else "unavailable"
                        ),
                        "ik_tested": risk_diagnostics.get(
                            "tested_ik_configurations", 0
                        ),
                        "constraints": "no_tip,on_platform",
                    },
                )
                if risk_plan is not None:
                    selected = (blocker, risk_plan, risk_plan.strategy)
                    break
        if selected is None:
            break

        blocker, plan, strategy = selected
        plan.start_anchor_qpose = start_anchor.copy()
        plan.start_anchor_mode = start_anchor_mode
        selected_diagnostics = diagnostics_by_blocker.get(blocker.name, {})
        if not selected_diagnostics and plan.group_members:
            selected_diagnostics = diagnostics_by_blocker.get(
                "group:" + "+".join(plan.group_members),
                {},
            )
        joint_selection = selected_diagnostics.get(
            "joint_contact_selection",
            {},
        )
        joint_attempts = joint_selection.get("attempts", [])
        joint_attempt_summary = ";".join(
            (
                f"{attempt.get('contact_mode')}:{attempt.get('outcome')}"
                f":root_first={attempt.get('root_first_contact_fraction')}"
                f":pad_first={attempt.get('pad_first_contact_fraction')}"
            )
            for attempt in joint_attempts
        ) or "-"
        shape_runner.print_stage(
            "local clear push",
            {
                "blocker": blocker.name,
                "group_members": ",".join(plan.group_members) or "-",
                "direct_contact": plan.direct_contact_blocker or blocker.name,
                "attempt": f"{attempt_index + 1}/{max_attempts}",
                "strategy": plan.strategy,
                "risk_mode": bool(getattr(plan, "risk_mode", False)),
                "contact_mode": plan.contact_mode,
                "contact_selection_policy": joint_selection.get(
                    "policy",
                    "-",
                ),
                "contact_modes_tested": ",".join(
                    joint_selection.get("tested_modes", [])
                ) or "-",
                "contact_mode_attempts": joint_attempt_summary,
                "contact_fallback": (
                    "fixed_root->fixed_pad"
                    if selected_diagnostics.get("root_to_pad_fallback", False)
                    else "-"
                ),
                "root_fallback_trigger": selected_diagnostics.get(
                    "root_fallback_trigger",
                    "-",
                ),
                "contact_height": f"{plan.height - cfg.PLAT_TOP:.3f}",
                "blocker_height": f"{plan.blocker_height_estimate:.3f}",
                "edge": plan.edge,
                "shove_distance": f"{plan.shove_distance:.3f}" if plan.shove_distance is not None else "-",
                "incremental": plan.incremental,
                "grip_target": f"{plan.grip_target:.3f}" if plan.grip_target is not None else "default",
                "lateral_offset": f"{plan.lateral_offset:.3f}",
                "pad_contact_gap": f"{plan.pad_contact_gap:.3f}",
                "clearance_gap": (
                    f"{plan.clearance_gap_before:.3f}->{plan.clearance_gap_after:.3f}"
                    if plan.clearance_gap_before is not None and plan.clearance_gap_after is not None
                    else "-"
                ),
                "workspace_radius": (
                    f"{plan.workspace_radius:.3f}" if plan.workspace_radius is not None else "-"
                ),
                "workspace_planning_radius": (
                    f"{plan.workspace_planning_radius:.3f}"
                    if plan.workspace_planning_radius is not None
                    else "-"
                ),
                "workspace_distance": (
                    f"{plan.workspace_distance_before:.3f}->{plan.workspace_distance_after:.3f}"
                    if plan.workspace_distance_before is not None
                    and plan.workspace_distance_after is not None
                    else "-"
                ),
                "workspace_required_travel": (
                    f"{plan.workspace_required_travel:.3f}"
                    if plan.workspace_required_travel is not None
                    else "-"
                ),
                "lag_envelope": (
                    f"0..{plan.lag_bound:.3f}"
                    if plan.lag_bound is not None
                    else "stationary_worst_case"
                ),
                "lag_mode": plan.lag_mode,
                "direction": np.round(plan.direction, 3).tolist(),
                "approach_gap": f"{plan.approach_gap:.3f}" if plan.approach_gap is not None else "-",
                "approach_lift": f"{plan.approach_lift:.3f}" if plan.approach_lift is not None else "-",
                "high_approach_mode": plan.high_approach_mode,
                "waypoint_errors": [round(float(err), 4) for err in (plan.waypoint_errors or ())],
                "blocked_edges": ",".join(f"{edge}:{reason}" for edge, reason in plan.blocked_edges.items()) or "-",
            },
        )
        result = push_clearance.execute_push_plan(mujoco, model, data, plan, blocker.geom_id, viewer=viewer)
        result["pre_push_recovery"] = recovery
        result["return_anchor_qpose"] = start_anchor.tolist()
        result["return_anchor_mode"] = start_anchor_mode
        attempted_results.append(result)
        risky_postcondition = result.get("risky_clear_postcondition", {})
        if not isinstance(risky_postcondition, dict):
            risky_postcondition = {}
        shape_runner.print_stage(
            "local clear result",
            {
                "blocker": blocker.name,
                "group_members": ",".join(str(name) for name in result.get("group_members", [])) or "-",
                "direct_contact": result.get("direct_contact_blocker", blocker.name),
                "strategy": result.get("strategy", "-"),
                "risk_mode": bool(result.get("risk_mode", False)),
                "risk_postcondition": (
                    risky_postcondition.get("passed", "-")
                    if result.get("risk_mode", False)
                    else "-"
                ),
                "force": result.get("force", 0.0),
                "status": result.get("status", "-"),
                "contacts": ";".join(str(item) for item in result.get("contacts", [])) or "-",
                "approach_force": result.get("approach_force", 0.0),
                "push_force": result.get("push_force", 0.0),
                "motion_risk": (
                    f"{result.get('push_motion_risk'):.3f}"
                    if result.get("push_motion_risk") is not None
                    else "-"
                ),
                "leverage_ratio": (
                    f"{result.get('push_leverage_ratio'):.3f}"
                    if result.get("push_leverage_ratio") is not None
                    else "-"
                ),
                "advance_profile": (
                    f"{result.get('push_start_advance'):.3f}/"
                    f"{result.get('push_contact_advance'):.3f}/"
                    f"{result.get('push_minimum_advance'):.3f}"
                    if result.get("push_start_advance") is not None
                    else "-"
                ),
                "contact_ramp": (
                    f"{result.get('push_contact_ramp_distance'):.3f}"
                    if result.get("push_contact_ramp_distance") is not None
                    else "-"
                ),
                "effort_profile": (
                    f"{result.get('push_loading_ratio'):.3f}/"
                    f"{result.get('push_loading_delta'):.3f}/"
                    f"{result.get('push_loading_relax_blend'):.3f}"
                    if result.get("push_loading_ratio") is not None
                    else "-"
                ),
                "motion_state": result.get("motion_state", "unobserved"),
                "lag_bound": (
                    f"{result.get('lag_bound'):.3f}"
                    if result.get("lag_bound") is not None
                    else "stationary_worst_case"
                ),
                "lag_mode": result.get("lag_mode", "stationary_worst_case"),
                "stop_reason": result.get("stop_reason", "path_complete"),
                "effort_baseline": result.get("effort_baseline", "-"),
                "effort_peak": result.get("effort_peak", "-"),
                "effort_residual_peak": result.get(
                    "effort_residual_peak",
                    "-",
                ),
                "episode_effort_residual_peak": result.get(
                    "episode_effort_residual_peak",
                    "-",
                ),
                "shove_distance": f"{result.get('shove_distance'):.3f}" if result.get("shove_distance") is not None else "-",
                "actual_push_distance": f"{result.get('actual_push_distance', 0.0):.3f}",
                "push_distance_error": f"{result.get('distance_error', 0.0):.3f}",
                "lateral_drift": f"{result.get('lateral_drift', 0.0):.3f}",
                "pad_advance_peak": f"{result.get('telemetry_pad_advance_peak', 0.0):.3f}",
                "sliding_effort": result.get("sliding_effort_estimate", "-"),
                "terminal_effort": (
                    f"{result.get('terminal_effort_final'):.3f}/{result.get('terminal_effort_target'):.3f}"
                    if result.get("terminal_effort_final") is not None
                    and result.get("terminal_effort_target") is not None
                    else "-"
                ),
                "terminal_position_error": (
                    f"{result.get('terminal_position_error'):.4f}"
                    if result.get("terminal_position_error") is not None
                    else "-"
                ),
                "telemetry_source": result.get("telemetry_source", "-"),
                "target_motion": "scan_pending",
            },
        )
        if result.get("status") == "ok":
            return True, {
                "reason": (
                    "adjacent_group_push_done"
                    if strategy in {"adjacent_group_clear", "adjacent_group_reveal"}
                    else "target_reveal_push_done"
                    if strategy == "search_reveal_push"
                    else "local_clear_done"
                ),
                "blocker": blocker.name,
                "group_members": list(plan.group_members),
                "strategy": strategy,
                "pushes": attempted_results,
                "planning_diagnostics": diagnostics_by_blocker,
            }
        if interrupted_push_should_rescan(result):
            shape_runner.print_stage(
                "local clear rescan required",
                {
                    "blocker": blocker.name,
                    "reason": result.get("status"),
                    "decision_source": "safe_retreat_completion",
                    "action": "rgbd_rescan_workspace",
                },
            )
            return True, {
                "reason": "push_interrupted_rescan_required",
                "blocker": blocker.name,
                "group_members": list(plan.group_members),
                "strategy": strategy,
                "pushes": attempted_results,
                "planning_diagnostics": diagnostics_by_blocker,
            }
        return False, {
            "reason": result.get("status", "local_clear_failed"),
            "blocker": blocker.name,
            "contacts": result.get("contacts", []),
            "pushes": attempted_results,
            "planning_diagnostics": diagnostics_by_blocker,
        }

    refinement_diagnostic = push_clearance.first_geometry_refinement_signal(
        diagnostics_by_blocker
    )
    if refinement_diagnostic is not None:
        refinement_blocker = str(
            refinement_diagnostic.get("blocker", blockers[0].name)
        )
        shape_runner.print_stage(
            "local clear refinement required",
            {
                "blocker": refinement_blocker,
                "trigger": refinement_diagnostic.get(
                    "geometry_refinement_trigger",
                    "push_route_observation_margin",
                ),
                "action": "targeted_rgbd_rescan",
                "physical_action": False,
            },
        )
        return False, {
            "reason": "blocker_geometry_refinement_required",
            "blocker": refinement_blocker,
            "force_geometry_refinement": True,
            "geometry_refinement_trigger": refinement_diagnostic.get(
                "geometry_refinement_trigger",
                "push_route_observation_margin",
            ),
            "current_action_executed": False,
            "pushes": attempted_results,
            "planning_diagnostics": diagnostics_by_blocker,
        }

    blocker_names = ",".join(blocker.name for blocker in blockers)
    shape_runner.print_stage(
        "local clear unavailable",
        {
            "blocker": blocker_names,
            "reason": "no_safe_local_push",
            "attempted_plans": len(attempted_results),
        },
    )
    return False, {
        "reason": "local_clear_unavailable",
        "blocker": blocker_names,
        "pushes": attempted_results,
        "planning_diagnostics": diagnostics_by_blocker,
    }


def interrupted_push_should_rescan(result: dict[str, object]) -> bool:
    """Return whether the executor completed a safe retreat after interruption.

    The decision deliberately ignores status-specific contact labels, blocker
    names, simulator force, and object displacement. The executor first stops,
    performs one guarded retreat to HOME, and sets ``rescan_required`` only when
    that retreat succeeds. Fresh RGB-D perception then decides what moved and
    whether the workspace is clear.

    本判断刻意忽略具体接触标签、障碍名称、仿真接触力和物体位移。执行器先
    停止并受守卫回撤到 HOME；只有回撤成功才设置 ``rescan_required``。
    随后的 RGB-D 重扫负责判断什么发生了移动以及工作区是否已经清空。
    """

    return bool(
        result.get("safe_retreat_complete", False)
        and result.get("rescan_required", False)
    )


def target_search_proxy_points(scan: dict[str, object], blocker_name: str) -> np.ndarray:
    """Sample the possible target shadow behind one observed occluder.

    中文：当目标尚未被分割时，在指定遮挡物后方的可能目标阴影区域内
    采样保守规划点。

    The returned points are a conservative planning keepout derived from the
    wrist-camera pose and observed blocker bounds. They are not target truth and
    are used only when the target has not yet been segmented in any view.

    Inputs / 输入:
        scan: latest observation with target-search hypotheses.
        blocker_name: observed blocker whose shadow region is requested.
        含目标搜索假设的最新扫描与遮挡物名称。

    Outputs / 输出:
        Sampled ``N x 3`` keepout points, or an empty array when unavailable.
        ``N x 3`` 保守避让点；无对应假设时返回空数组。这些点不是目标真值。
    """

    chunks: list[np.ndarray] = []
    for item in scan.get("target_search_hypotheses", []):
        if str(item.get("blocker")) != str(blocker_name):
            continue
        mins = np.asarray(item["mins"], dtype=np.float64)
        maxs = np.asarray(item["maxs"], dtype=np.float64)
        axes = [np.linspace(mins[axis], maxs[axis], 4 if axis < 2 else 2) for axis in range(3)]
        chunks.append(np.asarray(np.meshgrid(*axes, indexing="ij")).reshape(3, -1).T)
    return np.vstack(chunks) if chunks else np.empty((0, 3), dtype=np.float64)


def execute_blocker_relocation(
    mujoco,
    model,
    data,
    scan: dict[str, object],
    args: argparse.Namespace,
    graspnet_class,
    preferred_blocker_names: list[str] | None = None,
    viewer=None,
) -> tuple[bool, dict[str, object]]:
    """Pick and place one observed blocker when short pushes are deadlocked.

    中文：当短距离推动不可行或多障碍互锁时，根据观测点云抓起一个
    阻挡物，并将其放到平台上最近的安全自由区域。

    Inputs / 输入:
        scan: latest observation-limited target and object clouds.
        graspnet_class: already imported ThinkGrasp class; the process-local
            session cache is shared with target inference.
        最新观测点云、运行参数、已导入的 ThinkGrasp 类、可选障碍顺序与 viewer。

    Outputs / 输出:
        `(relocated, info)` with a planned on-platform placement or an explicit
        observation/IK/path failure reason. No object body pose is consumed.
        ``(是否已搬移, 详情)``，其中包含平台内放置计划或明确的观测、IK、
        路径、抓取或验证失败原因。规划不使用物体 body 真值位姿。
    """

    if not cfg.BLOCKER_RELOCATION_ENABLED:
        return False, {"reason": "blocker_relocation_disabled", "relocations": []}
    occupancies = dict(scan.get("occupancies", {}))
    planning_target = np.asarray(
        scan.get("planning_target_points", scan.get("target_points", np.empty((0, 3)))),
        dtype=np.float64,
    )
    target_occupancy = None
    if len(planning_target) >= 3:
        target_occupancy = build_occupancy(
            "target_body",
            planning_target,
            source_views=tuple(view.get("name", "unknown") for view in scan.get("views", [])),
            voxel_size=cfg.OCCUPANCY_VOXEL_SIZE,
            center_spread_limit=cfg.OCCUPANCY_CENTER_SPREAD_LIMIT,
        )
    blockers = list(scan.get("grasp_blockers", [])) if target_occupancy is not None else []
    if target_occupancy is not None and preferred_blocker_names:
        preferred_set = {str(name) for name in preferred_blocker_names}
        blockers = [item for item in scan.get("clutter", []) if item.name in preferred_set]
    if target_occupancy is not None and not blockers:
        blockers = clutter_perception.blockers_for_grasp(planning_target, list(scan.get("clutter", [])))
    if target_occupancy is None:
        likely = set(str(name) for name in scan.get("likely_occluders", []))
        blockers = [item for item in scan.get("clutter", []) if not likely or item.name in likely]
    if preferred_blocker_names:
        preferred_order = {str(name): index for index, name in enumerate(preferred_blocker_names)}
        blockers = [item for item in blockers if item.name in preferred_order]
        blockers.sort(key=lambda item: preferred_order[item.name])
    if not blockers:
        return False, {"reason": "blocker_relocation_unavailable", "detail": "no_observed_blocker", "relocations": []}

    session = get_graspnet_session(graspnet_class, args.thinkgrasp_root, enabled=cfg.GRASPNET_SESSION_CACHE)
    all_clutter = list(scan.get("clutter", []))
    plans: list[tuple[float, object, object]] = []
    diagnostics: dict[str, object] = {}
    for blocker in blockers:
        occupancy = blocker.occupancy or occupancies.get(blocker.name)
        if occupancy is None:
            diagnostics[blocker.name] = {"reason": "missing_occupancy"}
            continue
        planning_keepout = target_occupancy
        if planning_keepout is None:
            proxy_points = target_search_proxy_points(scan, blocker.name)
            if len(proxy_points) < 3:
                diagnostics[blocker.name] = {"reason": "target_search_keepout_missing"}
                continue
            planning_keepout = build_occupancy(
                "target_search_region",
                proxy_points,
                source_views=("active_search_shadow",),
                voxel_size=cfg.OCCUPANCY_VOXEL_SIZE,
                center_spread_limit=cfg.OCCUPANCY_CENTER_SPREAD_LIMIT,
            )
        pose = np.eye(4, dtype=np.float64)
        pose[:3, 3] = np.median(occupancy.robust_points, axis=0)
        blocker_cloud = point_cloud(occupancy.robust_points)
        other_occupancies = [
            item.occupancy
            for item in all_clutter
            if item.name != blocker.name and item.occupancy is not None
        ]
        candidate_jaws: list[np.ndarray] = []
        try:
            grasp_poses = shape_runner.graspnet_candidates(session, blocker_cloud, pose, args.thinkgrasp_root)
            ranked = shape_runner.candidate_choices(
                mujoco,
                model,
                data,
                grasp_poses,
                occupancy.robust_points,
                args,
                (planning_keepout, *other_occupancies),
            )
            candidate_jaws = [choice.jaw for choice in ranked[:12] if choice.feasible]
        except (RuntimeError, ValueError) as exc:
            diagnostics[blocker.name] = {"graspnet": str(exc), "fallback": "obb_axes"}
        reachability = blocker_relocation_execution.make_reachability_checker(
            mujoco,
            model,
            data,
            occupancy,
            planning_keepout,
            other_occupancies,
        )
        planner_diagnostics: dict[str, object] = {}
        plan = blocker_relocation.plan_blocker_relocation(
            occupancy,
            planning_keepout,
            other_occupancies,
            data.qpos[:6],
            (cfg.PLATFORM_X_RANGE, cfg.PLATFORM_Y_RANGE),
            candidate_jaws=candidate_jaws,
            reachability=reachability,
            diagnostics=planner_diagnostics,
        )
        diagnostics.setdefault(blocker.name, {}).update(planner_diagnostics)
        if plan is None:
            diagnostics.setdefault(blocker.name, {})["planner"] = "no_safe_pick_and_place"
            shape_runner.print_stage(
                "blocker relocation candidate unavailable",
                {
                    "blocker": blocker.name,
                    "placements": planner_diagnostics.get("placement_candidates", 0),
                    "jaws": planner_diagnostics.get("jaw_candidates", 0),
                    "rejected": planner_diagnostics.get("rejected", {}),
                    "reason_counts": planner_diagnostics.get("reachability_reasons", {}),
                    "best_ik_errors": [
                        round(float(value), 4)
                        for value in planner_diagnostics.get("best_ik_errors", [])
                    ],
                },
            )
            continue
        plans.append((float(plan.score), blocker, plan))
    if not plans:
        return False, {
            "reason": "blocker_relocation_unavailable",
            "detail": "no_safe_pick_and_place",
            "planning_diagnostics": diagnostics,
            "relocations": [],
        }

    _, blocker, plan = min(plans, key=lambda item: item[0])
    shape_runner.print_stage(
        "blocker relocation",
        {
            "blocker": blocker.name,
            "strategy": "pick_and_place",
            "placement": np.round(plan.placement_center, 4).tolist(),
            "travel": f"{float(np.linalg.norm(plan.translation[:2])):.3f}",
            "transit_z": f"{plan.transit_z:.3f}",
            "score": f"{plan.score:.4f}",
        },
    )
    result = blocker_relocation_execution.execute_relocation_plan(
        mujoco,
        model,
        data,
        plan,
        blocker,
        all_clutter,
        viewer=viewer,
    )
    shape_runner.print_stage(
        "blocker relocation result",
        {
            "blocker": blocker.name,
            "status": result.get("status"),
            "stage": result.get("stage", "complete"),
            "contacts": len(result.get("contacts", [])),
        },
    )
    if result.get("status") != "ok":
        return False, {
            "reason": result.get("status", "relocation_pick_failed"),
            "blocker": blocker.name,
            "result": result,
            "planning_diagnostics": diagnostics,
            "relocations": [result],
        }
    result["verification_center"] = np.asarray(plan.placement_center, dtype=float).tolist()
    return True, {
        "reason": "blocker_relocation_done",
        "blocker": blocker.name,
        "placement_center": np.asarray(plan.placement_center, dtype=float),
        "planning_diagnostics": diagnostics,
        "relocations": [result],
    }


def clearable_blocker_candidates(
    scan: dict[str, object],
    ranked: list[tuple[object, object]],
    *,
    readiness_fn: Callable[..., tuple[bool, str]] | None = None,
) -> tuple[list[tuple[object, object, bool, str]], list[dict[str, object]]]:
    """Return every gate-approved blocker in policy rank order.

    Inputs / 输入:
        ``scan`` is the latest observation-only scene state. ``ranked`` contains
        blocker/action pairs ordered by unresolved-shadow relevance.
        ``scan`` 为最新纯观测场景状态；``ranked`` 按未解析阴影关联度排序。

    Outputs / 输出:
        Eligible candidates and occupancy-gate rejections. This function only
        evaluates observed geometry; it neither executes motion nor persists a
        blacklist across rescans.
        返回可执行候选及占用门控拒绝记录；不执行运动，也不会跨重扫永久拉黑。
    """

    readiness_fn = readiness_fn or hidden_target_conservative_push_readiness
    candidates: list[tuple[object, object, bool, str]] = []
    rejections: list[dict[str, object]] = []
    for blocker, assessment in ranked:
        blocker, geometry_evidence = blocker_with_verified_observed_obb(
            scan,
            blocker,
        )
        conservative_ready, conservative_reason = readiness_fn(
            scan,
            blocker,
        )
        occupancy = getattr(blocker, "occupancy", None)
        if occupancy is None or not bool(getattr(occupancy, "uncertain", False)) or conservative_ready:
            candidates.append(
                (
                    blocker,
                    assessment,
                    conservative_ready,
                    conservative_reason,
                )
            )
            continue
        assessment_log = assessment.to_log()
        rejections.append(
            {
                "blocker": str(blocker.name),
                "reason": "blocker_occupancy_uncertain",
                "gate_reason": conservative_reason,
                "geometry_evidence": geometry_evidence,
                "support_ratio": assessment_log.get("support_ratio"),
                "assessment": assessment_log,
            }
        )
    return candidates, rejections


def blocker_with_verified_observed_obb(
    scan: dict[str, object],
    blocker,
) -> tuple[object, dict[str, object]]:
    """Return a planning copy when observed geometry resolves old uncertainty.

    Inputs / 输入:
        Latest observation-only scan and one segmented blocker record.
        最新纯观测扫描和一个分割障碍记录。
    Outputs / 输出:
        The original blocker, or a shallow dataclass copy whose frozen
        occupancy differs only by ``uncertain=False``, plus the full geometry
        evidence. No point, bound, pose, or simulator truth is changed.
        返回原障碍，或仅把冻结占用的 ``uncertain`` 改为 ``False`` 的浅拷贝，
        并附带完整几何证据；点云、边界、位姿及仿真真值均不改变。
    """

    occupancy = getattr(blocker, "occupancy", None)
    if occupancy is None:
        return blocker, {"available": False, "sufficient": False}
    evidence = active_view_planning.blocker_geometry_evidence(
        scan,
        str(blocker.name),
    )
    if not bool(occupancy.uncertain) or not bool(evidence.get("sufficient", False)):
        return blocker, evidence
    verified_occupancy = replace(occupancy, uncertain=False)
    return (
        replace(
            blocker,
            occupancy=verified_occupancy,
            planning_geometry="geometry_sufficient_observed_obb",
        ),
        evidence,
    )


def alternate_blocker_geometry_gate(
    scan: dict[str, object],
    blocker_name: str,
    candidate_index: int,
) -> dict[str, object]:
    """Reject anomalous geometry and verify alternates before physical action.

    Inputs / 输入:
        The latest observation-only scan, the blocker's segmentation name, and
        its zero-based position in the current clear-action ranking.
        输入最新的纯观测扫描、障碍名和它在本轮清障排序中的序号。

    Outputs / 输出:
        A serializable gate record. Cross-view geometric anomalies apply to
        every ranked blocker, including the first one: one targeted refinement
        is requested, and a persistent anomaly denies physical action. A
        non-anomalous first blocker retains the existing planning-triggered
        refinement path. Later blockers still require targeted verification.
        返回可记录的门控结果。跨视角几何异常适用于所有排名中的障碍，
        包括首选障碍：先请求一次定向补扫，补扫后仍异常则禁止物理动作。
        几何正常的首选障碍保留原有“规划失败后补扫”逻辑；后续候选
        仍必须经过针对性几何验证。
    """

    if (
        not bool(getattr(cfg, "PREPUSH_BLOCKER_REFINEMENT_ENABLED", False))
        or not scan.get("_raw_view_outputs")
    ):
        return {
            "blocker": str(blocker_name),
            "candidate_index": int(candidate_index),
            "geometry_evidence": {"available": False, "sufficient": False},
            "allowed": True,
            "request_refinement": False,
            "reason": "not_required",
        }

    evidence = active_view_planning.blocker_geometry_evidence(scan, blocker_name)
    base = {
        "blocker": str(blocker_name),
        "candidate_index": int(candidate_index),
        "geometry_evidence": evidence,
    }
    refinement_records = dict(
        scan.get("blocker_geometry_refinement_records", {}) or {}
    )
    refinement = dict(
        refinement_records.get(str(blocker_name), {})
        or scan.get("blocker_geometry_refinement", {})
        or {}
    )
    refined_this_blocker = bool(refinement.get("requested", False)) and str(
        refinement.get("blocker", "")
    ) == str(blocker_name)
    if bool(evidence.get("geometry_anomalous", False)):
        if not refined_this_blocker:
            return {
                **base,
                "allowed": False,
                "request_refinement": True,
                "reason": "blocker_geometry_anomaly_requires_refinement",
                "refinement_trigger": "cross_view_geometry_anomaly",
            }
        return {
            **base,
            "allowed": False,
            "request_refinement": False,
            "reason": "blocker_geometry_anomaly_persists_after_refinement",
            "refinement": refinement,
        }
    if bool(evidence.get("sufficient", False)):
        return {
            **base,
            "allowed": True,
            "request_refinement": False,
            "reason": (
                "geometry_sufficient"
                if candidate_index <= 0
                else "alternate_blocker_geometry_sufficient"
            ),
        }
    if candidate_index <= 0:
        return {
            **base,
            "allowed": True,
            "request_refinement": False,
            "reason": "not_required",
        }
    if not refined_this_blocker:
        return {
            **base,
            "allowed": False,
            "request_refinement": True,
            "reason": "alternate_blocker_requires_targeted_geometry_verification",
        }
    if not bool(evidence.get("sufficient", False)):
        return {
            **base,
            "allowed": False,
            "request_refinement": False,
            "reason": "alternate_blocker_geometry_incomplete_after_refinement",
            "refinement": refinement,
        }
    return {
        **base,
        "allowed": True,
        "request_refinement": False,
        "reason": "alternate_blocker_geometry_verified",
        "refinement": refinement,
    }


def _execute_size_aware_clear_once(
    mujoco,
    model,
    data,
    scan: dict[str, object],
    args: argparse.Namespace,
    graspnet_class=None,
    preferred_blocker_names: list[str] | None = None,
    prefer_push: bool = False,
    excluded_push_edges: dict[str, set[str]] | None = None,
    viewer=None,
    *,
    dependencies: ClearWorkflowDependencies | None = None,
) -> tuple[bool, dict[str, object]]:
    """Execute one push-or-relocation selection from one observed blocker set.

    中文：根据一组观测障碍完成一次推动或搬移选择。该内部
    实现不处理“障碍挡住另一清障路线”；公开入口会统一编排。

    Inputs / 输入:
        scan: latest RGB-D/segmentation result, including robust occupancies and
            optional target-search shadow hypotheses.
        args: scene-action limits and ThinkGrasp root.
        preferred_blocker_names: optional observation-selected blocker subset.
        prefer_push: try push before size-aware relocation; used by the target
            workspace gate.
        最新 RGB-D/分割扫描、动作限制参数、可选的 GraspNet 类与 viewer。
        ``preferred_blocker_names`` 限定观测选中的障碍；``prefer_push``
        用于目标工作区门控，强制先尝试推动。

    Outputs / 输出:
        ``(acted, info)`` where ``info['kind']`` is ``push`` or ``relocation``.
        The preferred action is attempted first and the capability-compatible
        fallback second. Disabling ``SIZE_AWARE_CLEAR_ACTIONS`` restores the
        legacy fixed push-then-relocation order.
        ``(是否已整理场景, 详情)``，``info['kind']`` 标识推动、搜索推动或搬移。
        关闭 ``SIZE_AWARE_CLEAR_ACTIONS`` 可回退到固定的“先推后搬”顺序。
    """

    dependencies = dependencies or default_clear_workflow_dependencies()
    reveal_search = bool(scan.get("space_search", {}).get("reveal_required", False))
    corridor_request = dict(scan.get("grasp_corridor_clear_request", {}) or {})
    corridor_blocker = str(corridor_request.get("blocker", ""))
    if corridor_blocker:
        preferred_blocker_names = [corridor_blocker]
        prefer_push = True
    # Use the point-supported target anchor to select workspace clearing. The
    # final 70% surface requirement is checked later by the grasp-ready gate.
    # 用点云锚点决定是否清理目标工作区；最终 70% 表面要求仍由后续
    # 可抓取门槛单独检查。
    target_workspace_anchored = dependencies.workspace_anchor_ready(scan, args)
    blockers = (
        list(scan.get("grasp_blockers", []))
        if target_workspace_anchored
        else []
    )
    if preferred_blocker_names:
        preferred_set = {str(name) for name in preferred_blocker_names}
        blockers = [item for item in scan.get("clutter", []) if item.name in preferred_set]
    if not blockers:
        likely = set(str(name) for name in scan.get("likely_occluders", []))
        blockers = [
            item
            for item in scan.get("clutter", [])
            if target_workspace_anchored or not likely or item.name in likely
        ]
    ranked = blocker_action_policy.rank_blocker_actions(
        blockers,
        likely_occluders=scan.get("likely_occluders", ()),
    )
    if corridor_blocker:
        ranked = [
            (item, assessment)
            for item, assessment in ranked
            if item.name == corridor_blocker
        ]
    if not ranked:
        return False, {
            "reason": "clear_action_unavailable",
            "detail": "no_blocker_with_observed_occupancy",
            "pushes": [],
            "relocations": [],
        }

    candidates, blocker_rejections = clearable_blocker_candidates(
        scan,
        ranked,
        readiness_fn=dependencies.conservative_push_readiness,
    )
    for rejection in blocker_rejections:
        shape_runner.print_stage(
            "clear action unavailable",
            {
                "blocker": rejection["blocker"],
                "reason": "blocker_occupancy_uncertain",
                "gate_reason": rejection["gate_reason"],
                "support_ratio": rejection["support_ratio"],
                "action": "try_next_ranked_blocker",
            },
        )
    if not candidates:
        return False, {
            "reason": "blocker_occupancy_uncertain",
            "detail": blocker_rejections,
            "blocker": blocker_rejections[0]["blocker"],
            "assessment": blocker_rejections[0]["assessment"],
            "pushes": [],
            "relocations": [],
        }

    accumulated_pushes: list[dict[str, object]] = []
    accumulated_relocations: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    alternate_enabled = bool(
        getattr(cfg, "ALTERNATE_BLOCKER_ON_PLANNING_FAILURE", False)
    )
    candidate_limit = len(candidates) if alternate_enabled else 1
    for candidate_index, (
        blocker,
        assessment,
        conservative_ready,
        conservative_reason,
    ) in enumerate(candidates[:candidate_limit]):
        geometry_gate = alternate_blocker_geometry_gate(
            scan,
            blocker.name,
            candidate_index,
        )
        if not bool(geometry_gate["allowed"]):
            failure = {
                "blocker": blocker.name,
                "action": "geometry_verification",
                "reason": geometry_gate["reason"],
                "detail": geometry_gate,
                "planning_diagnostics": {},
            }
            failures.append(failure)
            shape_runner.print_stage(
                "alternate blocker geometry gate",
                {
                    "blocker": blocker.name,
                    "candidate_index": candidate_index,
                    "reason": geometry_gate["reason"],
                    "sufficient": geometry_gate["geometry_evidence"].get(
                        "sufficient", False
                    ),
                    "action": (
                        "targeted_rgbd_rescan"
                        if geometry_gate["request_refinement"]
                        else "reject_physical_action"
                    ),
                },
            )
            if bool(geometry_gate["request_refinement"]):
                return False, {
                    "reason": "blocker_geometry_refinement_required",
                    "detail": failures,
                    "blocker": blocker.name,
                    "assessment": assessment.to_log(),
                    "geometry_evidence": geometry_gate["geometry_evidence"],
                    "geometry_refinement_trigger": geometry_gate.get(
                        "refinement_trigger",
                        "alternate_blocker_selected_without_targeted_geometry_verification",
                    ),
                    "force_geometry_refinement": True,
                    "planning_failures": failures,
                    "pushes": accumulated_pushes,
                    "relocations": accumulated_relocations,
                }
            next_blocker = (
                candidates[candidate_index + 1][0].name
                if candidate_index + 1 < candidate_limit
                else "-"
            )
            shape_runner.print_stage(
                "alternate blocker",
                {
                    "failed_blocker": blocker.name,
                    "reason": geometry_gate["reason"],
                    "next_blocker": next_blocker,
                    "rescan_after_success": True,
                },
            )
            continue
        force_push_first = bool(prefer_push) and not (
            reveal_search
            and bool(getattr(cfg, "TARGET_SEARCH_RESPECT_SIZE_AWARE_ACTION", True))
        )
        if corridor_blocker:
            actions = ["push"]
            if "relocate" in {
                assessment.preferred_action,
                assessment.fallback_action,
            }:
                actions.append("relocate")
        elif conservative_ready:
            _, raw_metrics = blocker_action_policy.conservative_raw_push_stability(blocker.occupancy)
            shape_runner.print_stage(
                "conservative search push",
                {
                    "blocker": blocker.name,
                    "reason": conservative_reason,
                    "source_views": len(blocker.occupancy.source_views),
                    "observed_points": len(blocker.occupancy.raw_points),
                    "geometry": "raw_rgbd_bounds",
                    "raw_support_ratio": f"{float(raw_metrics['support_ratio']):.3f}",
                },
            )
            # A surveyed broad-support blocker stays on the push path even when
            # its uncertain OBB suggests relocation.
            actions = ["push"]
        elif force_push_first:
            actions = ["push"]
            fallback = assessment.fallback_action or assessment.preferred_action
            if fallback == "relocate":
                actions.append("relocate")
        elif cfg.SIZE_AWARE_CLEAR_ACTIONS:
            actions = [assessment.preferred_action]
            if assessment.fallback_action and assessment.fallback_action not in actions:
                actions.append(assessment.fallback_action)
        else:
            actions = ["push", "relocate"]
        shape_runner.print_stage("clear action decision", assessment.to_log())

        candidate_failures: list[dict[str, object]] = []
        for action_index, action in enumerate(actions):
            if action == "push":
                acted, result = dependencies.local_clear_executor(
                    mujoco,
                    model,
                    data,
                    scan,
                    args,
                    preferred_blocker_names=[blocker.name],
                    excluded_push_edges=excluded_push_edges,
                    viewer=viewer,
                )
                new_pushes = list(result.get("pushes", []))
                accumulated_pushes.extend(new_pushes)
                new_relocations: list[dict[str, object]] = []
                kind = (
                    "push"
                    if target_workspace_anchored
                    else "search_push"
                )
            elif action == "relocate":
                if graspnet_class is None:
                    _, graspnet_class = bridge.load_thinkgrasp(args.thinkgrasp_root)
                acted, result = dependencies.relocation_executor(
                    mujoco,
                    model,
                    data,
                    scan,
                    args,
                    graspnet_class,
                    preferred_blocker_names=[blocker.name],
                    viewer=viewer,
                )
                new_relocations = list(result.get("relocations", []))
                accumulated_relocations.extend(new_relocations)
                new_pushes = []
                kind = (
                    "relocation"
                    if target_workspace_anchored
                    else "search_relocation"
                )
            else:
                continue
            if acted:
                acted_blocker_name = str(result.get("blocker", blocker.name))
                acted_assessment = next(
                    (item_assessment for item, item_assessment in ranked if item.name == acted_blocker_name),
                    assessment,
                )
                return True, {
                    **result,
                    "kind": kind,
                    "blocker": acted_blocker_name,
                    "assessment": acted_assessment.to_log(),
                    "previous_blocker_failures": failures,
                    "pushes": accumulated_pushes,
                    "relocations": accumulated_relocations,
                }

            if (
                action == "push"
                and str(result.get("reason", ""))
                == "blocker_geometry_refinement_required"
                and not new_pushes
                and not new_relocations
            ):
                refinement_blocker = str(result.get("blocker", blocker.name))
                refinement = dict(
                    (scan.get("blocker_geometry_refinement_records", {}) or {}).get(
                        refinement_blocker, {}
                    ) or {}
                )
                # Preserve a new request; a same-epoch attempt that still cannot
                # satisfy the planner must not request itself indefinitely.
                # This rejects the current blocker, not the geometry guard.
                # 首次请求仍交给协调器；同场景已尝试但仍不满足规划要求时，
                # 拒绝当前障碍并检查替代者，不把零新帧补扫伪装成成功。
                if not (
                    refinement.get("requested", False)
                    and int(refinement.get("scene_epoch", -1))
                    == int(scan.get("scene_epoch", 0) or 0)
                ):
                    return False, {
                        **result,
                        "blocker": refinement_blocker,
                        "assessment": assessment.to_log(),
                        "previous_blocker_failures": failures,
                        "current_action_executed": False,
                        "pushes": accumulated_pushes,
                        "relocations": accumulated_relocations,
                    }
                result = {
                    **result,
                    "reason": "blocker_geometry_refinement_exhausted",
                    "detail": {
                        "planning": result.get("detail"),
                        "refinement": refinement,
                    },
                }

            failure = {
                "blocker": blocker.name,
                "action": action,
                "reason": result.get("reason"),
                "detail": result.get("detail"),
                "planning_diagnostics": result.get("planning_diagnostics", {}),
            }
            candidate_failures.append(failure)
            if result.get("reason") == "blocker_geometry_refinement_exhausted":
                # No physical action occurred. Keep the rejection evidence and
                # use the existing next-blocker loop, not a relocation shortcut.
                # 本次尚未执行物理动作；保留拒绝证据并转入既有替代障碍循环。
                break
            # Any failed execution attempt makes the observation state unsafe to
            # reuse. Whether the object actually moved is deliberately not
            # inferred from MuJoCo body pose: that value is offline telemetry.
            # Planning-only failures return no action record and may safely fall
            # through to another blocker. Interrupted actions that completed a
            # guarded retreat are returned as ``acted`` by the executor and are
            # handled by the caller's mandatory RGB-D rescan.
            #
            # 任何失败的物理执行都会使当前观测状态不再适合继续规划。这里刻意
            # 不读取 MuJoCo 物体位姿；它只属于离线遥测。纯规划失败没有动作记录，
            # 可以换下一个障碍。若中断动作已安全回撤，执行器会以 ``acted`` 返回，
            # 由外层强制 RGB-D 重扫。
            execution_attempted = bool(new_pushes or new_relocations)
            if execution_attempted:
                failures.extend(candidate_failures)
                return False, {
                    "reason": "clear_action_interrupted_without_safe_rescan",
                    "detail": failures,
                    "blocker": blocker.name,
                    "assessment": assessment.to_log(),
                    "pushes": accumulated_pushes,
                    "relocations": accumulated_relocations,
                }
            refinement_state = dict(
                scan.get("blocker_geometry_refinement", {}) or {}
            )
            geometry_evidence = active_view_planning.blocker_geometry_evidence(
                scan,
                blocker.name,
            )
            if (
                action == "push"
                and bool(
                    getattr(cfg, "PREPUSH_BLOCKER_REFINEMENT_ENABLED", False)
                )
                and bool(scan.get("_raw_view_outputs"))
                and not refinement_state.get("requested", False)
                and not geometry_evidence.get("sufficient", False)
                and str(result.get("reason", ""))
                in {
                    "local_clear_unavailable",
                    "blocker_occupancy_uncertain",
                }
            ):
                return False, {
                    "reason": "blocker_geometry_refinement_required",
                    "detail": candidate_failures,
                    "blocker": blocker.name,
                    "assessment": assessment.to_log(),
                    "geometry_evidence": geometry_evidence,
                    "planning_failures": candidate_failures,
                    "pushes": accumulated_pushes,
                    "relocations": accumulated_relocations,
                }
            next_action = actions[action_index + 1] if action_index + 1 < len(actions) else "-"
            shape_runner.print_stage(
                "clear action fallback",
                {
                    "blocker": blocker.name,
                    "failed_action": action,
                    "reason": result.get("reason", "unavailable"),
                    "next": next_action,
                },
            )

        failures.extend(candidate_failures)
        next_blocker = (
            candidates[candidate_index + 1][0].name
            if candidate_index + 1 < candidate_limit
            else "-"
        )
        shape_runner.print_stage(
            "alternate blocker",
            {
                "failed_blocker": blocker.name,
                "reason": "all_actions_unavailable_before_execution",
                "next_blocker": next_blocker,
                "rescan_after_success": True,
            },
        )
    return False, {
        "reason": "clear_action_unavailable",
        "detail": failures,
        "blocker": candidates[0][0].name,
        "assessment": candidates[0][1].to_log(),
        "attempted_blockers": [item[0].name for item in candidates[:candidate_limit]],
        "planning_failures": failures,
        "pushes": accumulated_pushes,
        "relocations": accumulated_relocations,
    }


def clear_route_blocker_dependencies(
    clear_result: dict[str, object],
    primary_blockers: Sequence[str],
    observed_blockers: Sequence[str],
) -> list[str]:
    """Return observed objects that blocked an otherwise evaluated clear route.

    Inputs / 输入:
        The structured failure returned by one clear-planning pass, the primary
        blockers requested by the target-workspace gate, and names present in
        the latest RGB-D observation. / 一次清障规划的结构化失败、
        目标工作区指定的主障碍，以及当前 RGB-D 已观测障碍名。

    Output / 输出:
        Observed dependency names ordered by repeated collision evidence. Only
        explicit ``clutter:<name>`` planner reasons are accepted; IK failures,
        platform limits, target keep-outs, and unknown names cannot create a
        prerequisite action. / 按路线碰撞证据排序的前置障碍。只接受
        规划器明确输出的 ``clutter:<name>``；IK、平台、目标保护区
        或未观测名称都不会触发物理动作。
    """

    primary = {str(name) for name in primary_blockers}
    observed_order = {
        str(name): index for index, name in enumerate(observed_blockers)
    }
    evidence: dict[str, int] = {}

    failures = clear_result.get("planning_failures")
    if not isinstance(failures, list):
        failures = clear_result.get("detail")
    if not isinstance(failures, list):
        return []

    def record_reason(reason: object, count: object = 1) -> None:
        """Accumulate one observed clutter collision reason.

        中文：累加一条由规划器输出的已观测障碍碰撞原因。
        """

        text = str(reason)
        if not text.startswith("clutter:"):
            return
        name = text.split(":", 1)[1]
        if name in primary or name not in observed_order:
            return
        try:
            amount = max(int(count), 1)
        except (TypeError, ValueError):
            amount = 1
        evidence[name] = evidence.get(name, 0) + amount

    for failure in failures:
        if not isinstance(failure, dict):
            continue
        planning = failure.get("planning_diagnostics", {})
        if not isinstance(planning, dict):
            continue
        for diagnostics in planning.values():
            if not isinstance(diagnostics, dict):
                continue
            blocked_edges = diagnostics.get("blocked_edges", {})
            if isinstance(blocked_edges, dict):
                for reason in blocked_edges.values():
                    record_reason(reason)
            rejection_counts = diagnostics.get("rejection_counts", {})
            if not isinstance(rejection_counts, dict):
                continue
            for per_edge in rejection_counts.values():
                if not isinstance(per_edge, dict):
                    continue
                for reason, count in per_edge.items():
                    record_reason(reason, count)

    return sorted(
        evidence,
        key=lambda name: (-evidence[name], observed_order[name], name),
    )


def execute_size_aware_clear(
    mujoco,
    model,
    data,
    scan: dict[str, object],
    args: argparse.Namespace,
    graspnet_class=None,
    preferred_blocker_names: list[str] | None = None,
    prefer_push: bool = False,
    excluded_push_edges: dict[str, set[str]] | None = None,
    viewer=None,
    *,
    dependencies: ClearWorkflowDependencies | None = None,
) -> tuple[bool, dict[str, object]]:
    """Execute one clear action, including one observed route dependency.

    The normal target-workspace blocker is always planned first. If that pass is
    planning-only, explicitly reports another observed clutter object as a route
    collision, and has not produced any action record, the same guarded short
    push machinery may clear one dependency. The caller still sees at most one
    physical action and remains the sole owner of rescan, epoch, and budget
    transitions.

    中文：始终先规划目标工作区的主障碍。只有当它尚未执行任何
    动作、并在结构化日志中明确报告另一个已观测障碍挡路时，
    才复用现有受保护短推清理一个前置障碍。对外仍最多执行一个
    物理动作，重扫、epoch 和预算仍只由原协调器提交。
    """

    dependencies = dependencies or default_clear_workflow_dependencies()
    acted, primary_result = dependencies.clear_once_executor(
        mujoco,
        model,
        data,
        scan,
        args,
        graspnet_class=graspnet_class,
        preferred_blocker_names=preferred_blocker_names,
        prefer_push=prefer_push,
        excluded_push_edges=excluded_push_edges,
        viewer=viewer,
    )
    if acted or primary_result.get("pushes") or primary_result.get("relocations"):
        return acted, primary_result
    if not preferred_blocker_names or not dependencies.workspace_anchor_ready(scan, args):
        return acted, primary_result

    observed_names = [str(item.name) for item in scan.get("clutter", [])]
    route_dependencies = clear_route_blocker_dependencies(
        primary_result,
        preferred_blocker_names,
        observed_names,
    )
    if not route_dependencies:
        return acted, primary_result

    dependency = route_dependencies[0]
    dependency_scan = dict(scan)
    dependency_scan["grasp_corridor_clear_request"] = {
        "blocker": dependency,
        "source": "clear_route_dependency",
    }
    audit = {
        "primary_blockers": [str(name) for name in preferred_blocker_names],
        "dependency_candidates": route_dependencies,
        "selected_dependency": dependency,
        "objective": "clear_primary_approach_route",
    }
    shape_runner.print_stage(
        "clear route dependency",
        {
            "primary": ",".join(audit["primary_blockers"]),
            "blocking_object": dependency,
            "candidates": ",".join(route_dependencies),
            "action": "guarded_short_push_then_rescan",
        },
    )
    dependency_acted, dependency_result = dependencies.clear_once_executor(
        mujoco,
        model,
        data,
        dependency_scan,
        args,
        graspnet_class=graspnet_class,
        preferred_blocker_names=[dependency],
        prefer_push=True,
        excluded_push_edges=excluded_push_edges,
        viewer=viewer,
    )
    audit["outcome"] = (
        "acted"
        if dependency_acted
        else str(dependency_result.get("reason", "unavailable"))
    )
    if dependency_acted:
        return True, {
            **dependency_result,
            "route_blocker_prerequisite": audit,
            "primary_planning_failure": primary_result,
        }
    if str(dependency_result.get("reason", "")) == "blocker_geometry_refinement_required":
        return False, {
            **dependency_result,
            "route_blocker_prerequisite": audit,
            "primary_planning_failure": primary_result,
        }
    return False, {
        **primary_result,
        "route_blocker_prerequisite": audit,
        "dependency_planning_failure": dependency_result,
    }


def default_clear_workflow_dependencies() -> ClearWorkflowDependencies:
    """Return the canonical production dependencies for clear orchestration.

    中文：返回清障编排正常运行时使用的唯一标准实现集合。
    """

    return ClearWorkflowDependencies(
        conservative_push_readiness=hidden_target_conservative_push_readiness,
        local_clear_executor=execute_local_clear,
        relocation_executor=execute_blocker_relocation,
        workspace_anchor_ready=target_workspace_anchor_ready,
        clear_once_executor=_execute_size_aware_clear_once,
    )
