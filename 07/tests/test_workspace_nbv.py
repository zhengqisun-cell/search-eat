"""Focused tests for measured workplane coverage and autonomous workspace NBV.

Inputs / 输入:
    Synthetic RGB-D plane points/coverage cells and the checked-in MuJoCo robot
    model for robot-only kinematic invariance checks.

Outputs / 输出:
    Regression assertions that coverage is measured rather than theoretical,
    frontiers react to current unknown space, easy scenes can stop early, and
    unsafe unknown-space motion cannot be rescued by a high score.
"""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


ROOT_07 = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT_07 / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

import active_view_planning
import clutter_perception
import config as cfg
import observed_path_safety
import push_execution
import robot_observation
import safe_workspace_exploration
import scan_motion
import workspace_nbv


class WorkplaneCoverageTests(unittest.TestCase):
    def test_safe_camera_routes_reuse_one_decision_session(self) -> None:
        """同一观测内的候选路线必须共享 FK、点索引和路线边缓存。"""

        model = object()
        scan: dict[str, object] = {}
        state = SimpleNamespace(scene_epoch=4)
        mujoco = SimpleNamespace(MjData=lambda _model: object())
        session = workspace_nbv.SafeCameraRoutePlanningSession.create(
            mujoco,
            model,
            scan,
            state,
        )
        empty_route = (None, None, float("inf"), [], ())

        with patch.object(
            workspace_nbv,
            "_select_safe_workspace_route",
            return_value=empty_route,
        ) as select_route:
            for offset in (0.0, 0.1):
                workspace_nbv.plan_safe_camera_route(
                    mujoco,
                    model,
                    SimpleNamespace(qpos=np.zeros(6)),
                    np.full(6, offset),
                    scan,
                    state,
                    route_policy="safe_roadmap",
                    planning_session=session,
                )

        self.assertEqual(2, select_route.call_count)
        for call in select_route.call_args_list:
            self.assertIs(
                session.path_audit_workspace,
                call.kwargs["path_audit_workspace"],
            )
            self.assertIs(session.edge_check_cache, call.kwargs["edge_check_cache"])
            self.assertIs(session.cache_stats, call.kwargs["cache_stats"])
        session.ik_cache[(0.0,)] = (np.zeros(6), 0.0, 0.0)
        session.visibility_cache[(0.0,)] = (
            np.zeros(3),
            np.eye(3),
            (None,),
            frozenset({1}),
        )
        session.cache_stats.update({"ik": 2, "visibility": 3, "route_edge": 4})
        evidence = session.to_json()
        self.assertEqual(1, evidence["ik_cache_entries"])
        self.assertEqual(1, evidence["visibility_cache_entries"])
        self.assertEqual(2, evidence["ik_cache_hits"])
        self.assertEqual(3, evidence["visibility_cache_hits"])
        self.assertEqual(4, evidence["edge_cache_hits"])

    def test_safe_camera_route_session_rejects_new_observation(self) -> None:
        """新 RGB-D 字典不得误用上一轮路线检查结果。"""

        model = object()
        scan: dict[str, object] = {}
        state = SimpleNamespace(scene_epoch=4)
        mujoco = SimpleNamespace(MjData=lambda _model: object())
        session = workspace_nbv.SafeCameraRoutePlanningSession.create(
            mujoco,
            model,
            scan,
            state,
        )

        with self.assertRaisesRegex(ValueError, "another decision"):
            session.validate(model, {}, state)

    def test_unfinished_platform_edge_remains_in_view_priority(self) -> None:
        """目标假设存在时也不能从 NBV 收益中丢掉开放平台边界。"""

        state = SimpleNamespace(
            search_priority_cells=frozenset({1, 2}),
            open_workplane_boundary_cells=frozenset({8, 9}),
            unknown_cells=frozenset({1, 2, 8, 9, 10}),
            platform_boundary_complete=False,
            platform_boundary_inferred=False,
        )
        self.assertEqual(
            {1, 2, 8, 9},
            workspace_nbv._workspace_view_priority_cells(state),
        )
        state.platform_boundary_inferred = True
        self.assertEqual(
            {1, 2},
            workspace_nbv._workspace_view_priority_cells(state),
        )

    def test_unfinished_platform_edge_generates_its_own_frontier(self) -> None:
        """缺失平台边必须在候选生成前进入 frontier，而非只参与评分。"""

        centers, shape = clutter_perception.workplane_grid()
        total = len(centers)
        target_region = {shape[1] + 1, shape[1] + 2, shape[1] + 3}
        open_edge = {
            (shape[0] - 2) * shape[1] + column
            for column in range(2, 5)
        }
        domain = set(range(total))
        accounted = domain - target_region - open_edge
        with patch.object(
            workspace_nbv,
            "_target_hypothesis_evidence",
            return_value=(
                frozenset(target_region),
                frozenset(target_region),
                frozenset(),
                frozenset(),
                (),
            ),
        ):
            state = workspace_nbv.build_workspace_coverage(
                {
                    "platform_domain_cells": domain,
                    "observed_plane_cells": accounted,
                    "confident_obstacle_footprint_cells": set(),
                    "open_workplane_boundary_cells": open_edge,
                    "platform_boundary_complete": False,
                    "platform_boundary_inferred": False,
                    "target_points": np.empty((0, 3)),
                    "coverage_source_views": {
                        str(cell): ("home",) for cell in accounted
                    },
                    "occupancies": {},
                    "views": [],
                },
                min_target_points=80,
            )

        frontier_cells = set().union(*(item.cells for item in state.frontiers))
        self.assertTrue(open_edge & frontier_cells)
        self.assertTrue(target_region & frontier_cells)

    def test_narrow_view_score_prefers_boundary_and_camera_diversity(self) -> None:
        """窄视场同收益候选应优先观察未闭合边界并改变相机视线。"""

        diverse, diverse_penalty = workspace_nbv._narrow_view_score_adjustment(
            visible_cell_count=20,
            boundary_ratio=0.80,
            selected_frontier_ratio=0.70,
            camera_diversity=0.85,
            joint_step_distance=0.20,
            enabled=True,
        )
        repeated, repeated_penalty = workspace_nbv._narrow_view_score_adjustment(
            visible_cell_count=20,
            boundary_ratio=0.10,
            selected_frontier_ratio=0.20,
            camera_diversity=0.05,
            joint_step_distance=0.03,
            enabled=True,
        )

        self.assertGreater(diverse, repeated)
        self.assertEqual(0.0, diverse_penalty)
        self.assertGreater(repeated_penalty, 0.0)
        self.assertEqual(
            (0.0, 0.0),
            workspace_nbv._narrow_view_score_adjustment(
                visible_cell_count=20,
                boundary_ratio=0.80,
                selected_frontier_ratio=0.70,
                camera_diversity=0.85,
                joint_step_distance=0.20,
                enabled=False,
            ),
        )

    def test_frontier_tangent_targets_are_online_and_symmetric(self) -> None:
        frontier = workspace_nbv.WorkspaceFrontier(
            frontier_id="frontier_00",
            cells=frozenset({1, 2, 3, 4}),
            boundary_cells=frozenset({1, 4}),
            center_xy=np.array([0.25, 0.02]),
            known_side_direction=np.array([-1.0, 0.0]),
            area=4.0 * 0.01**2,
            rgbd_edge_support_cells=2,
        )

        targets = workspace_nbv._frontier_tangent_look_targets(frontier)

        self.assertEqual([item[0] for item in targets], ["center", "tangent_left", "tangent_right"])
        np.testing.assert_allclose(targets[1][1] + targets[2][1], 2.0 * targets[0][1])
        self.assertGreater(np.linalg.norm(targets[1][1] - targets[0][1]), 0.0)

    def test_duplicate_joint_candidates_are_removed_before_route_checks(self) -> None:
        frontier = workspace_nbv.WorkspaceFrontier(
            frontier_id="frontier_00",
            cells=frozenset({1, 2, 3}),
            boundary_cells=frozenset({1, 3}),
            center_xy=np.array([0.25, 0.0]),
            known_side_direction=np.array([-1.0, 0.0]),
            area=3.0 * 0.01**2,
            rgbd_edge_support_cells=1,
        )
        qpose = np.zeros(6, dtype=np.float64)
        unique, removed = workspace_nbv._deduplicate_joint_candidates(
            [
                ("first", frontier, qpose),
                ("duplicate", frontier, qpose + 1e-6),
                ("different", frontier, qpose + np.array([0.01, 0, 0, 0, 0, 0])),
            ]
        )

        self.assertEqual([item[0] for item in unique], ["first", "different"])
        self.assertEqual(removed, 1)

    def test_safe_prefix_failure_suppresses_its_planner_family(self) -> None:
        """执行后缀不得让同一基础候选立即被重试。"""

        self.assertEqual(
            "nbv_workspace_frontier_00_bearing0_posture0",
            scan_motion.candidate_family_name(
                "nbv_workspace_frontier_00_bearing0_posture0__safe_prefix_17"
            ),
        )
        self.assertEqual(
            "nbv_workspace_frontier_00_roadmap_local_01",
            scan_motion.candidate_family_name(
                "nbv_workspace_frontier_00_roadmap_local_01"
            ),
        )

    def test_measured_scan_motion_tracks_slow_servos(self) -> None:
        """NBV 指令必须等待慢伺服追上，不得连续超前发送路径点。"""

        data = SimpleNamespace(
            qpos=np.zeros(6, dtype=np.float64),
            ctrl=np.zeros(6, dtype=np.float64),
        )
        model = SimpleNamespace(opt=SimpleNamespace(timestep=0.002))

        class SlowServoMujoco:
            """English: deterministic fake servo. 中文：确定性慢伺服仿真器。"""

            @staticmethod
            def mj_step(_model, live_data) -> None:
                """Move measured joints through one quarter of the remaining gap.

                中文：每步仅追赶剩余指令差的四分之一。
                """

                live_data.qpos[:] += 0.25 * (live_data.ctrl - live_data.qpos)

        target = np.zeros(6, dtype=np.float64)
        target[0] = 0.008
        result = scan_motion.move_to_measured(
            SlowServoMujoco,
            model,
            data,
            target,
            command_step=0.002,
            tracking_limit=0.001,
            wait_limit=80,
            minimum_history_delta=0.0001,
        )
        self.assertTrue(result.completed, result)
        self.assertLessEqual(result.peak_tracking_error, 0.001 + 1e-12)
        self.assertLessEqual(
            float(np.max(np.abs(data.ctrl[:5] - data.qpos[:5]))),
            0.001 + 1e-12,
        )
        self.assertEqual(0, result.wait_steps)
        self.assertGreater(result.lead_limited_steps, 0)

    def test_scan_tracking_hysteresis_escapes_one_mrad_boundary(self) -> None:
        """1 mrad 边界上的微小超差应被拉回，不得永久等待。"""

        data = SimpleNamespace(
            qpos=np.zeros(6, dtype=np.float64),
            ctrl=np.zeros(6, dtype=np.float64),
        )
        # Reproduce the measured seed-5006 failure: the stored command is only
        # 0.344 microradian above the 1 mrad acceptance gate.
        # 复现 seed 5006：旧指令仅比 1 毫弧度门限高 0.344 微弧度。
        data.ctrl[0] = 0.001000344
        model = SimpleNamespace(opt=SimpleNamespace(timestep=0.002))

        class SlowServoMujoco:
            @staticmethod
            def mj_step(_model, live_data) -> None:
                live_data.qpos[:] += 0.2 * (live_data.ctrl - live_data.qpos)

        target = np.zeros(6, dtype=np.float64)
        target[0] = 0.004
        result = scan_motion.move_to_measured(
            SlowServoMujoco,
            model,
            data,
            target,
            command_step=0.001,
            tracking_limit=0.001,
            wait_limit=40,
            minimum_history_delta=0.0001,
        )
        self.assertTrue(result.completed, result)
        self.assertLess(result.wait_steps, 40)
        self.assertEqual(cfg.PATH_TRACKING_RECOVERY_LEAD_RATIO, 0.80)
        self.assertEqual(cfg.PATH_TRACKING_RESUME_RATIO, 0.90)

    def test_scan_contact_retraces_measured_history(self) -> None:
        """接触中止后应倒放实测路径，而不是从旧 ctrl 直线回撤。"""

        data = SimpleNamespace(
            qpos=np.zeros(6, dtype=np.float64),
            ctrl=np.zeros(6, dtype=np.float64),
        )
        model = SimpleNamespace(opt=SimpleNamespace(timestep=0.002))

        class ExactServoMujoco:
            """English: exact fake position servo. 中文：精确位置伺服仿真器。"""

            @staticmethod
            def mj_step(_model, live_data) -> None:
                """Copy command to measured joints in one physics step.

                中文：在一个仿真步内使实测关节到达指令。
                """

                live_data.qpos[:] = live_data.ctrl

        target = np.zeros(6, dtype=np.float64)
        target[0] = 0.010

        def guard():
            """Return a contact after the measured route crosses 3 mm.

            中文：实测路径超过 3 mm 后返回接触。
            """

            return ["clutter_00<->fixed_pad_col"] if data.qpos[0] >= 0.003 else []

        result = scan_motion.move_to_measured(
            ExactServoMujoco,
            model,
            data,
            target,
            guard=guard,
            command_step=0.001,
            tracking_limit=0.001,
            wait_limit=20,
            minimum_history_delta=0.0001,
        )
        self.assertFalse(result.completed)
        self.assertEqual("contact_guard", result.reason)
        self.assertTrue(result.recovery_attempted)
        self.assertTrue(result.recovery_completed)
        self.assertEqual(("clutter_00<->fixed_pad_col",), result.contacts)
        self.assertAlmostEqual(0.0, float(data.qpos[0]), places=9)

    def test_normal_limited_progress_does_not_consume_wait_budget(self) -> None:
        """Normal servo progress must not be charged as abnormal waiting.

        正在接近目标的正常伺服跟随不得消耗异常等待预算。
        """

        data = SimpleNamespace(
            qpos=np.zeros(6, dtype=np.float64),
            ctrl=np.zeros(6, dtype=np.float64),
        )
        model = SimpleNamespace(opt=SimpleNamespace(timestep=0.002))

        class SlowServoMujoco:
            @staticmethod
            def mj_step(_model, live_data) -> None:
                live_data.qpos[:] += 0.08 * (live_data.ctrl - live_data.qpos)

        target = np.zeros(6, dtype=np.float64)
        target[0] = 0.010
        result = scan_motion.move_to_measured(
            SlowServoMujoco,
            model,
            data,
            target,
            command_step=0.001,
            tracking_limit=0.001,
            wait_limit=30,
            total_wait_limit=8,
            minimum_history_delta=0.0001,
        )
        self.assertTrue(result.completed, result)
        self.assertEqual(0, result.wait_steps)
        self.assertGreater(result.lead_limited_steps, 8)

    def test_scan_route_still_bounds_true_no_progress(self) -> None:
        """A servo with no measured progress must still stop and retrace.

        实测关节完全没有进展时，仍必须有界中止并回撤。
        """

        data = SimpleNamespace(
            qpos=np.zeros(6, dtype=np.float64),
            ctrl=np.zeros(6, dtype=np.float64),
        )
        model = SimpleNamespace(opt=SimpleNamespace(timestep=0.002))

        class StalledServoMujoco:
            @staticmethod
            def mj_step(_model, _live_data) -> None:
                return None

        target = np.zeros(6, dtype=np.float64)
        target[0] = 0.010
        result = scan_motion.move_to_measured(
            StalledServoMujoco,
            model,
            data,
            target,
            command_step=0.001,
            tracking_limit=0.001,
            wait_limit=30,
            total_wait_limit=8,
            minimum_history_delta=0.0001,
        )
        self.assertFalse(result.completed)
        self.assertEqual("path_tracking_total_wait_budget", result.reason)
        self.assertEqual(9, result.wait_steps)
        self.assertGreaterEqual(result.lead_limited_steps, 9)
        self.assertTrue(result.recovery_attempted)
        self.assertTrue(result.recovery_completed)

    def test_scan_interpolation_step_adapts_to_joint_travel(self) -> None:
        """Long routes use fewer targets without increasing command lead.

        长路线应减少内部目标数，但不得放宽真实指令超前量。
        """

        class ExactServoMujoco:
            @staticmethod
            def mj_step(_model, live_data) -> None:
                live_data.qpos[:] = live_data.ctrl

        model = SimpleNamespace(opt=SimpleNamespace(timestep=0.002))
        expected = (
            (0.10, 0.001, 100),
            (0.40, 0.003, 134),
            (1.80, 0.005, 360),
        )
        for distance, step, target_count in expected:
            with self.subTest(distance=distance):
                data = SimpleNamespace(
                    qpos=np.zeros(6, dtype=np.float64),
                    ctrl=np.zeros(6, dtype=np.float64),
                )
                target = np.zeros(6, dtype=np.float64)
                target[0] = distance
                result = scan_motion.move_to_measured(
                    ExactServoMujoco,
                    model,
                    data,
                    target,
                    command_step=0.001,
                    tracking_limit=0.001,
                    wait_limit=30,
                    minimum_history_delta=0.0001,
                )
                self.assertTrue(result.completed, result)
                self.assertAlmostEqual(step, result.interpolation_step)
                self.assertEqual(target_count, result.interpolation_targets)
                self.assertLessEqual(result.peak_tracking_error, 0.0008 + 1e-12)

    def test_scan_fast_profile_requires_clearance_and_long_route(self) -> None:
        """Fast motion needs both a long route and expanded-clearance proof.

        快速扫描必须同时满足长距离与扩张净空认证。
        """

        self.assertEqual(
            ("guarded", cfg.ARM_PATH_TRACKING_MAX),
            scan_motion.select_scan_tracking_profile(0.4, False),
        )
        self.assertEqual(
            ("guarded", cfg.ARM_PATH_TRACKING_MAX),
            scan_motion.select_scan_tracking_profile(0.05, True),
        )
        self.assertEqual(
            ("clearance_fast", cfg.GLOBAL_VIEW_FAST_TRACKING_MAX),
            scan_motion.select_scan_tracking_profile(0.4, True),
        )

    def test_scan_result_reports_selected_speed_profile(self) -> None:
        """执行日志必须记录实际使用的速度档。"""

        data = SimpleNamespace(
            qpos=np.zeros(6, dtype=np.float64),
            ctrl=np.zeros(6, dtype=np.float64),
        )
        model = SimpleNamespace(opt=SimpleNamespace(timestep=0.002))

        class ExactServoMujoco:
            @staticmethod
            def mj_step(_model, live_data) -> None:
                live_data.qpos[:] = live_data.ctrl

        target = np.zeros(6, dtype=np.float64)
        target[0] = 0.2
        result = scan_motion.move_to_measured(
            ExactServoMujoco,
            model,
            data,
            target,
            tracking_limit=cfg.GLOBAL_VIEW_FAST_TRACKING_MAX,
            speed_profile="clearance_fast",
        )

        self.assertTrue(result.completed)
        self.assertEqual("clearance_fast", result.speed_profile)
        self.assertEqual(
            cfg.GLOBAL_VIEW_FAST_TRACKING_MAX,
            result.tracking_limit,
        )

    def test_roadmap_memory_backtracks_only_after_commit(self) -> None:
        """路线图必须保留父节点，且只在安全回退成功后移除死路。"""

        memory = workspace_nbv.WorkspaceRoadmapMemory()
        home = np.zeros(6, dtype=np.float64)
        branch = home.copy()
        branch[0] = 0.2
        dead_end = branch.copy()
        dead_end[1] = -0.2

        memory.record(home)
        memory.record(branch)
        memory.record(dead_end)
        self.assertTrue(np.allclose(branch, memory.parent))
        self.assertEqual(3, len(memory.nodes))

        memory.commit_backtrack()
        self.assertEqual(2, len(memory.nodes))
        self.assertEqual(1, memory.backtrack_count)
        self.assertTrue(np.allclose(branch, memory.nodes[-1]))

    def test_roadmap_memory_deduplicates_consecutive_nodes(self) -> None:
        """重复记录同一安全节点不应伪造可回退深度。"""

        memory = workspace_nbv.WorkspaceRoadmapMemory()
        home = np.asarray(robot_observation.HOME, dtype=np.float64)
        memory.record(home)
        memory.record(home.copy())
        self.assertEqual(1, len(memory.nodes))
        self.assertIsNone(memory.parent)

    def test_roadmap_keeps_graph_and_attempted_branches_after_backtrack(self) -> None:
        """回退只改变活动路径，已验证节点和已尝试分支必须保留。"""

        memory = workspace_nbv.WorkspaceRoadmapMemory()
        home = np.zeros(6, dtype=np.float64)
        child = home.copy()
        child[0] = 0.1
        memory.record(home)
        memory.record(child)
        memory.mark_attempted(("candidate_a", "candidate_b"))
        memory.commit_backtrack()

        self.assertEqual([0], memory.active_node_ids)
        self.assertEqual(2, len(memory.graph_nodes))
        self.assertEqual(
            {"candidate_a", "candidate_b"},
            memory.graph_nodes[1].attempted_signatures,
        )

    def test_roadmap_reverses_the_recorded_successful_edge(self) -> None:
        """回退必须逆序复用成功路点，不得重新拉直线。"""

        memory = workspace_nbv.WorkspaceRoadmapMemory()
        home = np.zeros(6, dtype=np.float64)
        transit = home.copy()
        transit[1] = -0.3
        child = transit.copy()
        child[0] = 0.2
        memory.record(home)
        memory.record(child, edge_qposes=(transit, child))

        reverse = memory.reverse_edge_qposes
        self.assertEqual(2, len(reverse))
        self.assertTrue(np.allclose(transit, reverse[0]))
        self.assertTrue(np.allclose(home, reverse[1]))

    def test_roadmap_exposes_verified_prefixes_to_all_ancestors(self) -> None:
        """路线图应提供逐级增长的精确回退前缀供下一视角复用。"""

        memory = workspace_nbv.WorkspaceRoadmapMemory()
        home = np.zeros(6, dtype=np.float64)
        first_mid = home.copy()
        first_mid[1] = -0.1
        first = first_mid.copy()
        first[0] = 0.2
        second_mid = first.copy()
        second_mid[2] = 0.1
        second = second_mid.copy()
        second[0] = 0.3
        memory.record(home)
        memory.record(first, edge_qposes=(first_mid, first))
        memory.record(second, edge_qposes=(second_mid, second))

        prefixes = memory.verified_backtrack_prefixes
        self.assertEqual(2, len(prefixes))
        np.testing.assert_allclose(prefixes[0][-1], first)
        np.testing.assert_allclose(prefixes[1][-1], home)

    def test_target_search_candidates_are_grouped_by_hard_shadow_tier(self) -> None:
        """路径代价和视角质量不得把低阴影收益障碍提到高收益层之前。"""

        def candidate(name: str, blocker: str, rank: int, score: float):
            return active_view_planning.ActiveViewCandidate(
                name=name,
                qpos=np.zeros(6, dtype=np.float64),
                score=score,
                expected_gain=score,
                face="shadow_face",
                reason="target_search_behind_clutter",
                workspace_gain=0.0,
                occlusion_gain=0.0,
                repeat_penalty=0.0,
                frustum_target_overlap=0.0,
                frustum_boundary_overlap=0.0,
                visibility_score=score,
                target_surface_frustum_ratio=0.0,
                line_of_sight_score=score,
                expected_visible_surface_ratio=score,
                occluded_sample_ratio=0.0,
                path_safety_overlap=0.0,
                occluding_blockers=(),
                occlusion_geometry="voxel",
                blocker_name=blocker,
                hypothesis_cells=100 - 50 * rank,
                shadow_priority_rank=rank,
                within_blocker_score=score,
            )

        tiers = active_view_planning.target_search_candidate_tiers(
            (
                candidate("low_but_easy", "clutter_01", 1, 0.99),
                candidate("top_second", "clutter_00", 0, 0.40),
                candidate("top_best", "clutter_00", 0, 0.70),
            )
        )
        self.assertEqual(2, len(tiers))
        self.assertEqual(["top_best", "top_second"], [item.name for item in tiers[0]])
        self.assertEqual("low_but_easy", tiers[1][0].name)

    def test_safe_camera_route_json_reports_unavailable(self) -> None:
        """公共路线接口必须明确区分无动作，不能伪造完成路线。"""

        route = workspace_nbv.SafeCameraRoute(
            qposes=(),
            mode=None,
            cost=float("inf"),
            rejections=({"reason": "observed_occupancy_collision"},),
            warnings=(),
        )
        self.assertFalse(route.available)
        self.assertFalse(route.to_json()["available"])
        self.assertEqual([], route.to_json()["qposes"])

    def test_route_endpoint_validator_skips_safe_but_uninformative_route(self) -> None:
        """几何安全但看向无价值区域的路线不得提前结束路由搜索。"""

        current = np.zeros(6, dtype=np.float64)
        first = current.copy()
        first[0] = 0.1
        second = current.copy()
        second[0] = 0.2
        safe = observed_path_safety.ObservedPathCheck(safe=True)
        state = SimpleNamespace(observed_plane_cells=frozenset())
        data = SimpleNamespace(qpos=current.copy())
        with (
            patch.object(
                workspace_nbv,
                "_workspace_route_candidates",
                return_value=(("direct", (first,)), ("via_home", (second,))),
            ),
            patch.object(
                observed_path_safety,
                "check_observed_qpose_chain",
                return_value=safe,
            ),
            patch.object(
                observed_path_safety,
                "check_known_free_qpose_chain",
                return_value=safe,
            ),
        ):
            route = workspace_nbv._select_safe_workspace_route(
                object(),
                SimpleNamespace(),
                data,
                second,
                {"occupancies": {}},
                state,
                route_policy="safe_roadmap",
                endpoint_validator=lambda qpose: (
                    "frontier_not_visible" if qpose[0] < 0.15 else None
                ),
            )
        self.assertEqual("via_home", route[1])
        self.assertTrue(
            any(item.get("reason") == "frontier_not_visible" for item in route[3])
        )

    def test_route_audit_reuses_shared_occupancy_segments(self) -> None:
        """多条候选路线的相同公共段只能执行一次占用审计。"""

        current = np.zeros(6, dtype=np.float64)
        shared = current.copy()
        shared[0] = 0.1
        blocked = shared.copy()
        blocked[1] = 0.2
        goal = shared.copy()
        goal[1] = -0.2
        calls: list[tuple[tuple[float, ...], ...]] = []

        def observed_check(_mujoco, _model, qposes, _occupancies, **_kwargs):
            key = tuple(tuple(np.asarray(item).round(5)) for item in qposes)
            calls.append(key)
            if np.allclose(qposes[-1], blocked):
                return observed_path_safety.ObservedPathCheck(
                    safe=False,
                    reason="observed_occupancy_collision",
                    sample_index=1,
                    sample_count=2,
                    minimum_signed_clearance=-0.001,
                )
            return observed_path_safety.ObservedPathCheck(
                safe=True,
                sample_count=2,
            )

        safe = observed_path_safety.ObservedPathCheck(safe=True)
        with (
            patch.object(
                workspace_nbv,
                "_workspace_route_candidates",
                return_value=(
                    ("first", (shared, blocked)),
                    ("second", (shared, goal)),
                ),
            ),
            patch.object(
                observed_path_safety,
                "check_observed_qpose_chain",
                side_effect=observed_check,
            ),
            patch.object(
                observed_path_safety,
                "check_known_free_qpose_chain",
                return_value=safe,
            ),
        ):
            route = workspace_nbv._select_safe_workspace_route(
                object(),
                SimpleNamespace(),
                SimpleNamespace(qpos=current.copy()),
                goal,
                {"occupancies": {}},
                SimpleNamespace(observed_plane_cells=frozenset(), scene_epoch=0),
                route_policy="compatibility",
                edge_check_cache={},
            )

        self.assertEqual("second", route[1])
        shared_edge = tuple(tuple(item.round(5)) for item in (current, shared))
        self.assertEqual(1, calls.count(shared_edge))

    def test_unresolved_start_escape_falls_back_to_whole_chain(self) -> None:
        """首段仍欠起点余量时必须保留原整链恢复语义。"""

        current = np.zeros(6, dtype=np.float64)
        middle = current.copy()
        middle[0] = 0.1
        goal = middle.copy()
        goal[1] = 0.2
        calls: list[int] = []

        def observed_check(_mujoco, _model, qposes, _occupancies, **_kwargs):
            calls.append(len(qposes))
            if len(qposes) == 2 and np.allclose(qposes[-1], middle):
                return observed_path_safety.ObservedPathCheck(
                    safe=False,
                    reason="observed_occupancy_collision",
                    sample_index=1,
                    sample_count=2,
                    minimum_signed_clearance=0.0005,
                    safety_margin=0.001,
                )
            return observed_path_safety.ObservedPathCheck(safe=True, sample_count=3)

        safe = observed_path_safety.ObservedPathCheck(safe=True)
        with (
            patch.object(
                workspace_nbv,
                "_workspace_route_candidates",
                return_value=(("via_middle", (middle, goal)),),
            ),
            patch.object(
                observed_path_safety,
                "check_observed_qpose_chain",
                side_effect=observed_check,
            ),
            patch.object(
                observed_path_safety,
                "check_known_free_qpose_chain",
                return_value=safe,
            ),
        ):
            route = workspace_nbv._select_safe_workspace_route(
                object(),
                SimpleNamespace(),
                SimpleNamespace(qpos=current.copy()),
                goal,
                {"occupancies": {}},
                SimpleNamespace(observed_plane_cells=frozenset(), scene_epoch=0),
                route_policy="compatibility",
                edge_check_cache={},
            )

        self.assertEqual("via_middle", route[1])
        self.assertIn(3, calls)

    def test_route_audit_reuses_shared_known_free_segments(self) -> None:
        """公共路线段的已知自由空间检查也只能执行一次。"""

        current = np.zeros(6, dtype=np.float64)
        shared = current.copy()
        shared[0] = 0.1
        blocked = shared.copy()
        blocked[1] = 0.2
        goal = shared.copy()
        goal[1] = -0.2
        known_calls: list[tuple[tuple[float, ...], ...]] = []

        def known_check(_mujoco, _model, qposes, _known, **_kwargs):
            key = tuple(tuple(np.asarray(item).round(5)) for item in qposes)
            known_calls.append(key)
            if np.allclose(qposes[-1], blocked):
                return observed_path_safety.ObservedPathCheck(
                    safe=False,
                    reason="unknown_workplane_path",
                    sample_index=1,
                    sample_count=2,
                )
            return observed_path_safety.ObservedPathCheck(
                safe=True,
                sample_count=2,
            )

        with (
            patch.object(
                workspace_nbv,
                "_workspace_route_candidates",
                return_value=(
                    ("first", (shared, blocked)),
                    ("second", (shared, goal)),
                ),
            ),
            patch.object(
                observed_path_safety,
                "check_observed_qpose_chain",
                return_value=observed_path_safety.ObservedPathCheck(safe=True),
            ),
            patch.object(
                observed_path_safety,
                "check_known_free_qpose_chain",
                side_effect=known_check,
            ),
        ):
            route = workspace_nbv._select_safe_workspace_route(
                object(),
                SimpleNamespace(),
                SimpleNamespace(qpos=current.copy()),
                goal,
                {"occupancies": {}},
                SimpleNamespace(observed_plane_cells=frozenset(), scene_epoch=0),
                route_policy="compatibility",
                edge_check_cache={},
            )

        self.assertEqual("second", route[1])
        shared_edge = tuple(tuple(item.round(5)) for item in (current, shared))
        self.assertEqual(1, known_calls.count(shared_edge))

    def test_external_route_planner_keeps_existing_final_safety_audit(self) -> None:
        """cuRobo 候选必须继续通过现有占用与未知空间复核。"""

        current = np.zeros(6, dtype=np.float64)
        goal = current.copy()
        goal[0] = 0.2

        class FakeResult:
            success = True
            qposes = (goal.copy(),)

            @staticmethod
            def to_log() -> dict[str, object]:
                return {"planner": "fake", "wall_s": 0.001}

        planner = SimpleNamespace(
            name="curobo",
            plan=lambda start, target, scan, state=None, frontier=(): FakeResult(),
        )
        unsafe = observed_path_safety.ObservedPathCheck(
            safe=False,
            reason="unknown_workplane_path",
            sample_index=1,
            sample_count=3,
            joint_fraction=0.5,
        )
        state = SimpleNamespace(observed_plane_cells=frozenset())
        with (
            patch.object(
                workspace_nbv,
                "_workspace_route_candidates",
                side_effect=AssertionError("legacy routes must not run"),
            ),
            patch.object(
                observed_path_safety,
                "check_observed_qpose_chain",
                return_value=observed_path_safety.ObservedPathCheck(safe=True),
            ),
            patch.object(
                observed_path_safety,
                "check_known_free_qpose_chain",
                return_value=unsafe,
            ),
            patch.object(
                safe_workspace_exploration,
                "build_safe_route_prefix",
                return_value=None,
            ),
        ):
            route = workspace_nbv._select_safe_workspace_route(
                object(),
                SimpleNamespace(),
                SimpleNamespace(qpos=current.copy()),
                goal,
                {"occupancies": {}},
                state,
                route_policy="safe_roadmap",
                route_planner=planner,
            )
        self.assertIsNone(route[0])
        self.assertTrue(
            any(item.get("reason") == "unknown_workplane_path" for item in route[3])
        )

    def test_preplanned_external_route_does_not_repeat_planner_call(self) -> None:
        """批量求解结果进入安全复核时不得再串行规划。"""

        current = np.zeros(6, dtype=np.float64)
        goal = current.copy()
        goal[0] = 0.2

        class FakeResult:
            success = True
            qposes = (goal.copy(),)

            @staticmethod
            def to_log() -> dict[str, object]:
                return {"planner": "fake", "wall_s": 0.001}

        planner = SimpleNamespace(
            name="curobo",
            plan=lambda *args: (_ for _ in ()).throw(
                AssertionError("batch result must prevent a serial plan call")
            ),
        )
        safe = observed_path_safety.ObservedPathCheck(safe=True)
        with (
            patch.object(
                observed_path_safety,
                "check_observed_qpose_chain",
                return_value=safe,
            ),
            patch.object(
                observed_path_safety,
                "check_known_free_qpose_chain",
                return_value=safe,
            ),
        ):
            route = workspace_nbv._select_safe_workspace_route(
                object(),
                SimpleNamespace(),
                SimpleNamespace(qpos=current.copy()),
                goal,
                {"occupancies": {}},
                SimpleNamespace(observed_plane_cells=frozenset()),
                route_policy="safe_roadmap",
                route_planner=planner,
                preplanned_route_result=FakeResult(),
            )
        self.assertEqual("curobo", route[1])
        self.assertTrue(np.allclose(route[0][-1], goal))

    def test_local_roadmap_candidates_are_bounded_and_scene_independent(self) -> None:
        """局部扩展只能在当前姿态附近移动，且不读取场景名称。"""

        frontier = workspace_nbv.WorkspaceFrontier(
            frontier_id="frontier_00",
            cells=frozenset({1, 2, 3}),
            boundary_cells=frozenset({1}),
            center_xy=np.array([0.24, 0.0]),
            known_side_direction=np.array([-1.0, 0.0]),
            area=0.001,
        )
        state = SimpleNamespace(frontiers=(frontier,))
        current = np.asarray(robot_observation.HOME, dtype=np.float64)
        data = SimpleNamespace(qpos=current.copy())
        model = SimpleNamespace(
            jnt_range=np.column_stack(
                [np.full(6, -2.0), np.full(6, 2.0)]
            )
        )
        candidates = workspace_nbv._local_roadmap_joint_candidates(
            model,
            data,
            state,
        )
        self.assertEqual(
            min(
                10 + int(workspace_nbv.cfg.SAFE_ROADMAP_LOCAL_COMBINATION_SAMPLES),
                int(workspace_nbv.cfg.GLOBAL_CANDIDATE_MAX_IK),
            ),
            len(candidates),
        )
        changed_joint_counts: set[int] = set()
        encoded_steps: set[str] = set()
        for name, selected_frontier, qpose in candidates:
            self.assertIn("roadmap_local", name)
            self.assertIs(frontier, selected_frontier)
            changed = np.abs(qpose[:5] - current[:5])
            changed_joint_counts.add(int(np.count_nonzero(changed > 1e-9)))
            encoded_steps.update(
                token for token in ("step_040", "step_070", "step_100") if token in name
            )
            self.assertLessEqual(
                float(np.max(changed)),
                max(
                    float(workspace_nbv.cfg.SAFE_ROADMAP_LOCAL_JOINT_STEP),
                    float(workspace_nbv.cfg.SAFE_ROADMAP_LOCAL_ROLL_STEP),
                )
                + 1e-9,
            )
        self.assertIn(1, changed_joint_counts)
        self.assertTrue(any(count >= 2 for count in changed_joint_counts))
        self.assertEqual({"step_040", "step_070", "step_100"}, encoded_steps)

    def test_short_roadmap_steps_use_a_smaller_repeat_gate(self) -> None:
        """0.04/0.07 rad 中间节点不得被 0.10 rad 完整视角门槛消灭。"""

        self.assertAlmostEqual(
            0.02,
            workspace_nbv._repeat_distance_for_candidate(
                "nbv_workspace_frontier_00_roadmap_local_gaze_step_040_node_x"
            ),
        )
        self.assertAlmostEqual(
            float(workspace_nbv.cfg.GLOBAL_VIEW_REPEAT_JOINT_DISTANCE),
            workspace_nbv._repeat_distance_for_candidate("cartesian_view"),
        )

    def test_safe_prefix_backs_off_and_preserves_transit_waypoint(self) -> None:
        """严格路线末端未知时，应保留高位中转并提前停下观测。"""

        start = np.zeros(6, dtype=np.float64)
        high = start.copy()
        high[0] = 0.30
        goal = start.copy()
        goal[0] = 0.60
        rejection = observed_path_safety.ObservedPathCheck(
            safe=False,
            robot_geom="fixed_pad_col",
            sample_index=6,
            sample_count=7,
            joint_fraction=1.0,
            reason="unknown_workplane_path",
        )
        prefix = safe_workspace_exploration.build_safe_route_prefix(
            (start, high, goal),
            rejection,
            sample_step=0.10,
            backoff_samples=1,
            max_route_fraction=0.75,
            min_joint_distance=0.01,
        )
        self.assertIsNotNone(prefix)
        assert prefix is not None
        self.assertTrue(np.allclose(prefix.qposes[0], high))
        self.assertLess(float(prefix.qposes[-1][0]), float(goal[0]))
        self.assertAlmostEqual(4.0 / 6.0, prefix.route_progress)
        self.assertTrue(prefix.to_log()["rescan_required"])

        target = goal.copy()
        target[3] = 0.80
        variants = safe_workspace_exploration.gaze_aligned_prefix_variants(
            prefix,
            target,
            joint_indices=(3,),
            blend_factors=(1.0, 0.5, 0.0),
        )
        self.assertEqual([item[0] for item in variants], ["gaze_100", "gaze_050", "gaze_000"])
        self.assertAlmostEqual(0.80, float(variants[0][1][-1][3]))
        self.assertTrue(np.allclose(variants[0][1][0], high))

    def test_safe_prefix_rejects_non_unknown_space_failure(self) -> None:
        """实体碰撞不能被截短逻辑伪装成安全探索动作。"""

        rejection = observed_path_safety.ObservedPathCheck(
            safe=False,
            reason="observed_occupancy_collision",
            sample_index=4,
            sample_count=8,
        )
        self.assertIsNone(
            safe_workspace_exploration.build_safe_route_prefix(
                (np.zeros(6), np.ones(6)),
                rejection,
            )
        )

    def test_safe_prefix_rejects_tiny_progress_near_collision(self) -> None:
        """已知碰撞边界前的极短前缀视差太小，不应执行。"""

        start = np.zeros(6, dtype=np.float64)
        goal = np.zeros(6, dtype=np.float64)
        goal[0] = 1.0
        rejection = observed_path_safety.ObservedPathCheck(
            safe=False,
            blocker="clutter_00",
            robot_geom="fixed_pad_col",
            sample_index=4,
            sample_count=11,
            reason="observed_occupancy_collision",
        )
        self.assertIsNone(
            safe_workspace_exploration.build_safe_route_prefix(
                (start, goal),
                rejection,
                sample_step=0.1,
                backoff_samples=3,
                min_route_fraction=0.12,
                min_joint_distance=0.01,
                accepted_reasons=("observed_occupancy_collision",),
            )
        )
    def test_safe_roadmap_prefix_can_stop_before_observed_occupancy(self) -> None:
        """新后端可在障碍前安全停下，但必须由调用方再次完整复检。"""

        start = np.zeros(6, dtype=np.float64)
        goal = np.zeros(6, dtype=np.float64)
        goal[0] = 0.8
        rejection = observed_path_safety.ObservedPathCheck(
            safe=False,
            blocker="clutter_00",
            robot_geom="fixed_pad_col",
            sample_index=7,
            sample_count=9,
            reason="observed_occupancy_collision",
        )
        prefix = safe_workspace_exploration.build_safe_route_prefix(
            (start, goal),
            rejection,
            sample_step=0.1,
            backoff_samples=2,
            max_route_fraction=0.9,
            min_joint_distance=0.01,
            accepted_reasons=("observed_occupancy_collision",),
        )
        self.assertIsNotNone(prefix)
        assert prefix is not None
        self.assertLess(float(prefix.qposes[-1][0]), float(goal[0]))
        self.assertEqual("clutter_00", prefix.to_log()["blocked_object"])
        self.assertEqual("fixed_pad_col", prefix.to_log()["blocked_robot_geom"])

    def test_workplane_cells_require_real_point_support(self) -> None:
        resolution = float(clutter_perception.cfg.WORKPLANE_GRID_RESOLUTION)
        x = clutter_perception.cfg.PLATFORM_X_RANGE[0] + 0.5 * resolution
        y = clutter_perception.cfg.PLATFORM_Y_RANGE[0] + 0.5 * resolution
        one = np.array([[x, y, clutter_perception.cfg.PLAT_TOP]])
        two = np.vstack([one, one + np.array([0.001, 0.001, 0.0])])
        self.assertEqual(set(), clutter_perception.workplane_cells_from_points(one))
        self.assertEqual({0}, clutter_perception.workplane_cells_from_points(two))

    def test_merge_keeps_theoretical_and_measured_coverage_separate(self) -> None:
        view = {
            "name": "home",
            "target_points": np.empty((0, 3)),
            "target_colors": np.empty((0, 3)),
            "clutter": [],
            "workspace_cells": {0, 1, 2, 3},
            "observed_plane_cells": {1, 2},
            "workplane_points": np.empty((0, 3)),
        }
        scan = clutter_perception.merge_views([view])
        self.assertEqual({0, 1, 2, 3}, scan["workspace_cells"])
        self.assertEqual({1, 2}, scan["observed_plane_cells"])
        self.assertNotEqual(
            len(scan["workspace_cells"]),
            len(scan["accounted_workspace_cells"]),
        )

    def test_merge_replaces_repeated_source_view_target_evidence(self) -> None:
        """同一相机方向的重拍不得把相同目标表面重复计数。"""

        def view(name: str, source: str, x: float) -> dict[str, object]:
            return {
                "name": name,
                "source_view_name": source,
                "target_points": np.asarray([[x, 0.0, 0.1]], dtype=np.float64),
                "target_colors": np.asarray([[1.0, 0.0, 1.0]], dtype=np.float64),
                "clutter": [],
                "workspace_cells": set(),
                "observed_plane_cells": set(),
                "workplane_points": np.empty((0, 3)),
            }

        scan = clutter_perception.merge_views(
            [
                view("home_before", "home", 0.10),
                view("home_after", "home", 0.11),
                view("side", "side", 0.20),
            ]
        )

        self.assertEqual(2, len(scan["target_points"]))
        self.assertTrue(
            np.allclose(
                np.asarray(scan["target_points"])[:, 0],
                np.asarray([0.11, 0.20]),
            )
        )

    def test_frontier_moves_when_unknown_geometry_changes(self) -> None:
        shape = (6, 6)
        first = workspace_nbv.build_workspace_frontiers(
            {7, 8, 9},
            shape,
            0.008,
            accounted_cells={1, 2, 3},
        )
        second = workspace_nbv.build_workspace_frontiers(
            {25, 26, 27},
            shape,
            0.008,
            accounted_cells={19, 20, 21},
        )
        self.assertTrue(first)
        self.assertTrue(second)
        self.assertFalse(np.allclose(first[0].center_xy, second[0].center_xy))

    def test_unobstructed_target_completion_views_are_distinct_and_symmetric(self) -> None:
        """清障后目标点不足时，应生成不同于当前相机方向的补全视角。"""

        target = np.asarray([0.25, 0.02, 0.07], dtype=np.float64)
        camera = np.asarray([0.10, 0.02, 0.22], dtype=np.float64)
        specs = active_view_planning.unobstructed_target_completion_specs(
            target,
            camera,
        )

        self.assertEqual(3, len(specs))
        by_name = {name: position for name, position, _ in specs}
        midpoint = 0.5 * (
            by_name["completion_left"] + by_name["completion_right"]
        )
        self.assertAlmostEqual(float(midpoint[1]), float(target[1]), places=9)
        for _, _, look_at in specs:
            self.assertTrue(np.allclose(look_at, target))

    def test_rgbd_open_edge_prioritizes_adjacent_unknown_frontier(self) -> None:
        """同等大小未知区域中，紧邻连续台面边缘者应优先。"""

        frontiers = workspace_nbv.build_workspace_frontiers(
            {1, 6, 11, 3, 8, 13},
            (5, 5),
            0.008,
            accounted_cells={0, 5, 10, 4, 9, 14},
            open_boundary_cells={4},
        )
        self.assertTrue(frontiers)
        self.assertIn(3, frontiers[0].cells)
        self.assertGreater(frontiers[0].rgbd_edge_support_cells, 0)

    def test_direct_target_evidence_skips_global_exploration(self) -> None:
        scan = {"target_points": np.zeros((80, 3), dtype=np.float64)}
        self.assertFalse(workspace_nbv.global_exploration_required(scan, 80))
        self.assertTrue(
            workspace_nbv.global_exploration_required(
                {"target_points": np.zeros((79, 3), dtype=np.float64)},
                80,
            )
        )

    def test_scene_epoch_is_preserved_in_coverage_state(self) -> None:
        state = workspace_nbv.build_workspace_coverage(
            {
                "observed_plane_cells": {0, 1},
                "confident_obstacle_footprint_cells": {2},
                "coverage_source_views": {"0": ("home",)},
            },
            scene_epoch=4,
        )
        self.assertEqual(4, state.scene_epoch)
        self.assertEqual(frozenset({0, 1, 2}), state.accounted_cells)

    def test_coverage_memory_preserves_cells_without_stale_geometry(self) -> None:
        """历史覆盖可以复用，但旧点云和 OBB 不得进入新扫描。"""

        memory = workspace_nbv.WorkspaceCoverageMemory().observe(
            {
                "observed_plane_cells": {1, 2},
                "accounted_workspace_cells": {1, 2, 3},
                "open_workplane_boundary_cells": {2},
                "coverage_source_views": {
                    "1": ("home",),
                    "2": ("nbv_1",),
                },
                "occupancies": {"stale": object()},
            },
            scene_epoch=0,
        )
        fresh_occupancies = {"current": object()}
        merged = memory.apply_to_scan(
            {
                "observed_plane_cells": {4},
                "confident_obstacle_footprint_cells": {2, 5},
                "occupancies": fresh_occupancies,
                "clutter": ["fresh_only"],
            }
        )

        self.assertEqual({1, 2, 3, 4, 5}, merged["accounted_workspace_cells"])
        self.assertEqual({1, 4}, merged["observed_plane_cells"])
        self.assertIs(fresh_occupancies, merged["occupancies"])
        self.assertEqual(["fresh_only"], merged["clutter"])
        self.assertEqual(("home", "nbv_1"), merged["persistent_coverage_view_names"])

    def test_coverage_memory_keeps_static_platform_boundary_union(self) -> None:
        """A narrow post-push view must not shrink prior platform evidence."""

        memory = workspace_nbv.WorkspaceCoverageMemory().observe(
            {
                "observed_platform_bounds_xy": (
                    (0.124, 0.332),
                    (-0.272, 0.280),
                ),
                "platform_boundary_complete": True,
            },
            scene_epoch=0,
        ).invalidate(set(), scene_epoch=1)

        updated = memory.observe(
            {
                "observed_platform_bounds_xy": (
                    (0.220, 0.340),
                    (-0.144, 0.288),
                ),
                "platform_boundary_complete": True,
            },
            scene_epoch=1,
        )
        merged = updated.apply_to_scan(
            {
                "observed_platform_bounds_xy": (
                    (0.240, 0.320),
                    (-0.100, 0.200),
                )
            }
        )

        self.assertEqual(
            ((0.124, 0.340), (-0.272, 0.288)),
            updated.observed_platform_bounds_xy,
        )
        self.assertEqual(
            ((0.124, 0.340), (-0.272, 0.288)),
            merged["observed_platform_bounds_xy"],
        )

    def test_clear_action_invalidates_only_swept_blocker_neighborhood(self) -> None:
        """推动后只删除旧/新障碍足迹之间的局部覆盖。"""

        centers, _ = clutter_perception.workplane_grid()
        blocker = SimpleNamespace(
            name="clutter_00",
            mins=np.array([0.18, -0.02, 0.05]),
            maxs=np.array([0.22, 0.02, 0.10]),
        )
        invalidated = workspace_nbv.clear_action_coverage_invalidation_cells(
            {"clutter": [blocker]},
            {
                "blocker": "clutter_00",
                "pushes": [
                    {
                        "blocker": "clutter_00",
                        "direction": [1.0, 0.0],
                        "actual_push_distance": 0.04,
                        "lateral_drift": 0.0,
                    }
                ],
            },
            padding=0.0,
        )

        self.assertTrue(invalidated)
        invalidated_xy = centers[np.asarray(sorted(invalidated), dtype=int)]
        self.assertGreaterEqual(float(invalidated_xy[:, 0].min()), 0.18)
        self.assertLessEqual(float(invalidated_xy[:, 0].max()), 0.26)
        self.assertGreaterEqual(float(invalidated_xy[:, 1].min()), -0.02)
        self.assertLessEqual(float(invalidated_xy[:, 1].max()), 0.02)
        self.assertLess(len(invalidated), len(centers) // 5)

    def test_invalidated_cells_require_fresh_observation_before_returning(self) -> None:
        """失效网格不能凭历史记忆恢复，只能由新 RGB-D 重新加入。"""

        memory = workspace_nbv.WorkspaceCoverageMemory(
            observed_plane_cells=frozenset({1, 2, 3}),
            accounted_cells=frozenset({1, 2, 3, 4}),
            source_view_names=frozenset({"home", "nbv_1", "nbv_2"}),
        ).invalidate({2, 4}, scene_epoch=1)
        stale_removed = memory.apply_to_scan(
            {
                "observed_plane_cells": set(),
                "confident_obstacle_footprint_cells": set(),
            }
        )
        self.assertEqual({1, 3}, stale_removed["accounted_workspace_cells"])

        refreshed = memory.observe(
            {
                "observed_plane_cells": {2},
                "accounted_workspace_cells": {2},
                "coverage_source_views": {"2": ("post_clear",)},
            },
            scene_epoch=1,
        )
        self.assertIn(2, refreshed.accounted_cells)
        self.assertNotIn(4, refreshed.accounted_cells)

    def test_target_evidence_does_not_bypass_hard_coverage_goal(self) -> None:
        """目标提前可见时，低于 80% 覆盖仍必须继续动态 NBV。"""

        scan = {"target_points": np.zeros((1200, 3), dtype=np.float64)}
        incomplete = SimpleNamespace(
            accounted_coverage_ratio=0.799,
            free_space_coverage_ratio=0.799,
            successful_distinct_views=4,
            unresolved_target_regions=0,
            unattributed_target_regions=0,
        )
        complete = SimpleNamespace(
            accounted_coverage_ratio=0.80,
            free_space_coverage_ratio=0.80,
            successful_distinct_views=3,
            unresolved_target_regions=0,
            unattributed_target_regions=0,
        )
        self.assertTrue(
            workspace_nbv.global_exploration_required(
                scan,
                80,
                incomplete,
                accounted_coverage_goal=0.80,
                minimum_distinct_views=3,
            )
        )
        self.assertFalse(
            workspace_nbv.global_exploration_required(
                scan,
                80,
                complete,
                accounted_coverage_goal=0.80,
                minimum_distinct_views=3,
            )
        )

    def test_fragmented_target_hypothesis_uses_global_unknown_before_gate(self) -> None:
        """即使未达覆盖门槛，零散目标假设也不得让动态视角无候选。"""

        with patch.object(
            workspace_nbv,
            "_target_hypothesis_evidence",
            return_value=(
                frozenset({100, 300, 700, 1100}),
                frozenset({100, 300, 700, 1100}),
                frozenset(),
                frozenset(),
                (),
            ),
        ):
            centers, shape = clutter_perception.workplane_grid()
            total = shape[0] * shape[1]
            accounted_count = int(np.ceil(total * 0.61))
            state = workspace_nbv.build_workspace_coverage(
                {
                    "target_points": np.empty((0, 3)),
                    "observed_plane_cells": set(range(accounted_count)),
                    "confident_obstacle_footprint_cells": set(),
                    "coverage_source_views": {
                        str(cell): ("home", "nbv_1")
                        for cell in range(accounted_count)
                    },
                    "occupancies": {},
                    "views": [],
                },
                min_target_points=80,
            )
        self.assertEqual(len(state.search_priority_cells), 4)
        self.assertTrue(state.frontiers)
        self.assertGreater(
            sum(len(frontier.cells) for frontier in state.frontiers),
            len(state.search_priority_cells),
        )

    def test_dynamic_workspace_routes_keep_home_as_late_recovery(self) -> None:
        """直达失败后先试动态恢复，HOME 不再是频繁中转点。"""

        model = SimpleNamespace(
            jnt_range=np.tile(np.array([[-3.0, 3.0]], dtype=float), (6, 1))
        )
        current = robot_observation.HOME.copy()
        target = current.copy()
        target[0] += 0.45
        routes = workspace_nbv._workspace_route_candidates(
            model,
            current,
            target,
        )
        route_names = [name for name, _ in routes]
        self.assertEqual(
            route_names[:4],
            [
                "direct",
                "via_dynamic_high",
                "via_home",
                "via_home_dynamic_high",
            ],
        )
        self.assertIn("via_dynamic_high_detour_0", route_names)
        self.assertIn("via_home_dynamic_high_detour_0", route_names)
        route_map = dict(routes)
        self.assertEqual(len(route_map["via_dynamic_high"]), 3)
        self.assertEqual(len(route_map["via_home_dynamic_high"]), 4)
        self.assertAlmostEqual(
            float(route_map["via_dynamic_high"][0][0]),
            float(current[0]),
        )
        self.assertAlmostEqual(
            float(route_map["via_dynamic_high"][1][0]),
            float(target[0]),
        )
        self.assertEqual(len(route_map["via_dynamic_high_detour_0"]), 4)
        self.assertEqual(len(route_map["via_home_dynamic_high_detour_0"]), 5)
        self.assertTrue(
            np.allclose(
                route_map["via_dynamic_high_detour_0"][-1],
                target,
            )
        )

    def test_verified_route_prefix_precedes_high_and_home_recovery(self) -> None:
        """相邻视角必须先复用已成功路线节点，再考虑高位或 HOME。"""

        model = SimpleNamespace(
            jnt_range=np.tile(np.array([[-3.0, 3.0]], dtype=float), (6, 1))
        )
        current = robot_observation.HOME.copy()
        target = current.copy()
        target[0] += 0.45
        parent = current.copy()
        parent[1] -= 0.20
        routes = workspace_nbv._workspace_route_candidates(
            model,
            current,
            target,
            verified_route_prefixes=((parent,),),
        )
        route_names = [name for name, _ in routes]
        self.assertEqual(
            route_names[:5],
            [
                "direct",
                "via_verified_node_0",
                "via_dynamic_high",
                "via_home",
                "via_home_dynamic_high",
            ],
        )
        np.testing.assert_allclose(routes[1][1][0], parent)
        np.testing.assert_allclose(routes[1][1][-1], target)

    def test_low_confidence_reacquisition_prefers_transit_over_direct(self) -> None:
        """障碍新位置未确认时，先走安全中转，直达仅作最后备选。"""

        model = SimpleNamespace(
            jnt_range=np.tile(np.array([[-3.0, 3.0]], dtype=float), (6, 1))
        )
        current = robot_observation.HOME.copy()
        target = current.copy()
        target[0] += 0.30

        routes = workspace_nbv._workspace_route_candidates(
            model,
            current,
            target,
            prefer_transit=True,
        )

        route_names = [name for name, _ in routes]
        self.assertEqual("via_dynamic_high", route_names[0])
        self.assertEqual("direct", route_names[-1])

    def test_target_fit_rejects_unknown_sliver_smaller_than_target(self) -> None:
        """A thin unseen strip must not keep the hidden-target search alive."""

        cells = {row * 8 + 3 for row in range(8)}
        fitted = workspace_nbv._target_fit_cells(
            cells,
            (8, 8),
            0.008,
            (0.024, 0.024),
        )
        self.assertEqual(set(), fitted)

    def test_unattributed_cells_are_reported_as_connected_regions(self) -> None:
        """语义交接使用连通区域数，不能把一块区域的多个网格误当成多个目标。"""

        self.assertEqual(
            2,
            workspace_nbv.count_connected_regions({0, 1, 4, 5, 15}, (4, 4)),
        )

    def test_camera_ray_attributes_unknown_region_to_observed_blocker(self) -> None:
        occupancy = SimpleNamespace(
            obb_center_xy=np.array([0.23, 0.0]),
            obb_axes_xy=np.eye(2),
            obb_half_xy=np.array([0.02, 0.04]),
            z_range=np.array([0.05, 0.15]),
        )
        self.assertTrue(
            workspace_nbv._segment_shadowed_by_occupancy(
                np.array([0.10, 0.0, 0.25]),
                np.array([0.30, 0.0, 0.0625]),
                occupancy,
            )
        )
        low_occupancy = SimpleNamespace(
            obb_center_xy=occupancy.obb_center_xy,
            obb_axes_xy=occupancy.obb_axes_xy,
            obb_half_xy=occupancy.obb_half_xy,
            z_range=np.array([0.05, 0.07]),
        )
        self.assertFalse(
            workspace_nbv._segment_shadowed_by_occupancy(
                np.array([0.10, 0.0, 0.25]),
                np.array([0.30, 0.0, 0.0625]),
                low_occupancy,
            )
        )

    def test_resolved_blocker_shadow_completes_global_target_search(self) -> None:
        centers, shape = clutter_perception.workplane_grid()
        occupancy = SimpleNamespace(
            obb_center_xy=np.array([0.23, 0.0]),
            obb_axes_xy=np.eye(2),
            obb_half_xy=np.array([0.016, 0.035]),
            z_range=np.array([0.05, 0.15]),
            source_views=("home", "side"),
            confidence=0.9,
        )
        obstacle_cells = {
            index
            for index, center in enumerate(centers)
            if workspace_nbv._point_in_occupancy_xy(center, occupancy)
        }
        shadow_cells = {
            index
            for index, center in enumerate(centers)
            if 0.27 <= center[0] <= 0.31 and -0.028 <= center[1] <= 0.028
        }
        all_cells = set(range(shape[0] * shape[1]))
        observed = all_cells - obstacle_cells - shadow_cells
        scan = {
            "target_points": np.empty((0, 3)),
            "observed_plane_cells": observed,
            "confident_obstacle_footprint_cells": obstacle_cells,
            "coverage_source_views": {
                str(cell): ("home", "side")
                for cell in observed
            },
            "occupancies": {"clutter_00": occupancy},
            "views": [
                {
                    "name": "home",
                    "camera_position": [0.10, 0.0, 0.25],
                    "visible_workplane_cells": sorted(all_cells),
                },
                {
                    "name": "side",
                    "camera_position": [0.10, 0.01, 0.25],
                    "visible_workplane_cells": sorted(all_cells),
                },
            ],
        }
        state = workspace_nbv.build_workspace_coverage(scan, min_target_points=80)
        self.assertTrue(state.target_hypothesis_cells)
        self.assertTrue(state.resolved_shadow_hypothesis_cells)
        self.assertFalse(state.search_priority_cells)
        self.assertTrue(state.target_search_complete)
        self.assertEqual("clutter_00", state.likely_occluders[0][0])
        self.assertFalse(workspace_nbv.global_exploration_required(scan, 80, state))

    def test_unseen_target_sized_region_still_requires_global_search(self) -> None:
        state = workspace_nbv.build_workspace_coverage(
            {
                "target_points": np.empty((0, 3)),
                "observed_plane_cells": set(),
                "confident_obstacle_footprint_cells": set(),
                "coverage_source_views": {},
                "occupancies": {},
                "views": [],
            },
            min_target_points=80,
        )
        self.assertTrue(state.unattributed_target_hypothesis_cells)
        self.assertFalse(state.target_search_complete)
        self.assertTrue(
            workspace_nbv.global_exploration_required(
                {"target_points": np.empty((0, 3))},
                80,
                state,
            )
        )

    def test_joint_fallback_interleaves_multiple_frontiers_before_limit(self) -> None:
        """有限候选池必须覆盖多个未知区域，而非被首个 frontier 占满。"""

        frontiers = tuple(
            workspace_nbv.WorkspaceFrontier(
                frontier_id=f"frontier_{index}",
                cells=frozenset({index}),
                boundary_cells=frozenset({index}),
                center_xy=np.array([0.20 + 0.03 * index, -0.05 + 0.05 * index]),
                known_side_direction=np.array([1.0, 0.0]),
                area=0.001,
            )
            for index in range(3)
        )
        state = workspace_nbv.WorkspaceCoverageState(
            scene_epoch=0,
            resolution=0.008,
            shape=(10, 10),
            observed_plane_cells=frozenset(),
            obstacle_footprint_cells=frozenset(),
            accounted_cells=frozenset(),
            unknown_cells=frozenset({0, 1, 2}),
            plane_coverage_ratio=0.0,
            accounted_coverage_ratio=0.0,
            free_space_coverage_ratio=0.0,
            frontiers=frontiers,
            successful_distinct_views=1,
        )
        model = SimpleNamespace(
            jnt_range=np.tile(np.array([[-1.5, 1.5]], dtype=np.float64), (6, 1))
        )

        candidates = workspace_nbv._frontier_joint_candidates(model, state)

        self.assertEqual(len(candidates), workspace_nbv.cfg.GLOBAL_CANDIDATE_MAX_IK)
        self.assertEqual(
            {candidate[1].frontier_id for candidate in candidates[:3]},
            {"frontier_0", "frontier_1", "frontier_2"},
        )

    def test_workspace_view_requires_optical_axis_to_hit_platform(self) -> None:
        """主光轴看向空气时，即使画面边缘能看到平台也必须拒绝。"""

        downward = np.eye(3, dtype=np.float64)
        self.assertIsNone(
            workspace_nbv.workspace_view_framing_reason(
                np.array([0.23, 0.0, 0.25]),
                downward,
                np.array([0.23, 0.0]),
            )
        )

        horizontal = np.array(
            [
                [0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        self.assertEqual(
            "optical_axis_not_downward",
            workspace_nbv.workspace_view_framing_reason(
                np.array([0.23, 0.0, 0.25]),
                horizontal,
                np.array([0.23, 0.0]),
            ),
        )
        self.assertEqual(
            "optical_axis_misses_platform",
            workspace_nbv.workspace_view_framing_reason(
                np.array([0.60, 0.0, 0.25]),
                downward,
                np.array([0.23, 0.0]),
            ),
        )

    def test_workspace_view_keeps_frontier_near_image_center(self) -> None:
        """候选不能只让待探索区域擦到画面边缘。"""

        reason = workspace_nbv.workspace_view_framing_reason(
            np.array([0.23, 0.0, 0.25]),
            np.eye(3, dtype=np.float64),
            np.array([0.23, 0.27]),
        )
        self.assertEqual("frontier_outside_central_image", reason)

    def test_workspace_candidate_budget_covers_all_vantage_variants(self) -> None:
        """三组 frontier 的 24 个几何候选不应被旧的 12 槽位截断。"""

        self.assertEqual(24, workspace_nbv.cfg.GLOBAL_CANDIDATE_MAX_IK)

    def test_workspace_nbv_uses_deterministic_candidate_budgets(self) -> None:
        """录像负载不得通过墙钟时间改变正常 NBV 工作量。"""

        self.assertEqual(
            workspace_nbv.cfg.GLOBAL_CANDIDATE_MAX_IK,
            workspace_nbv.cfg.GLOBAL_VIEW_CARTESIAN_CANDIDATE_BUDGET,
        )
        self.assertEqual(
            2 * workspace_nbv.cfg.GLOBAL_CANDIDATE_MAX_IK,
            workspace_nbv.cfg.GLOBAL_VIEW_JOINT_CANDIDATE_BUDGET,
        )
        self.assertGreaterEqual(
            workspace_nbv.cfg.GLOBAL_VIEW_PLANNING_WATCHDOG_SECONDS,
            300.0,
        )
        self.assertFalse(hasattr(workspace_nbv.cfg, "GLOBAL_VIEW_PLANNING_TIME_BUDGET"))
        self.assertFalse(hasattr(workspace_nbv.cfg, "GLOBAL_VIEW_CARTESIAN_BUDGET_FRACTION"))

    def test_observation_joint_candidates_use_current_and_verified_anchors(self) -> None:
        """5DOF 候选应在当前与历史安全节点周围生成。"""

        frontier = workspace_nbv.WorkspaceFrontier(
            frontier_id="frontier_00",
            cells=frozenset({1}),
            boundary_cells=frozenset({1}),
            center_xy=np.array([0.24, 0.05]),
            known_side_direction=np.array([1.0, 0.0]),
            area=0.001,
        )
        state = SimpleNamespace(frontiers=(frontier,))
        model = SimpleNamespace(
            jnt_range=np.tile(np.array([[-1.5, 1.5]], dtype=np.float64), (6, 1))
        )
        current = np.zeros(6, dtype=np.float64)
        parent = np.array([0.4, -0.2, 0.1, 0.2, -0.3, 0.0], dtype=np.float64)
        data = SimpleNamespace(qpos=current.copy())

        with patch.object(
            active_view_planning,
            "camera_look_at_ik",
            side_effect=lambda _mj, _model, _data, _camera, _look, seed, **_kwargs: (
                np.asarray(seed, dtype=np.float64).copy(),
                0.0,
            ),
        ):
            candidates = workspace_nbv._observation_constrained_joint_candidates(
                object(),
                model,
                data,
                0,
                state,
                anchor_qposes=(parent,),
            )

        names = {name for name, _, _ in candidates}
        self.assertTrue(any("_a0_" in name for name in names))
        self.assertTrue(any("_a1_" in name for name in names))
        self.assertTrue(any("_s3" in name for name in names))
        self.assertTrue(any("_s4" in name for name in names))
        self.assertTrue(
            all(
                np.max(
                    np.abs(
                        qpose[:5]
                        - (current if "_a0_" in name else parent)[:5]
                    )
                )
                <= workspace_nbv.cfg.GLOBAL_VIEW_OBSERVATION_JOINT_RADIUS + 1e-9
                for name, _, qpose in candidates
            )
        )

    def test_observation_joint_route_shortlist_is_bounded(self) -> None:
        """FK 终点可以广泛采样，昂贵路线检查必须有确定上限。"""

        self.assertGreater(
            workspace_nbv.cfg.GLOBAL_VIEW_OBSERVATION_JOINT_RADIUS,
            workspace_nbv.cfg.SAFE_ROADMAP_LOCAL_JOINT_STEP,
        )
        self.assertGreater(
            workspace_nbv.cfg.GLOBAL_VIEW_OBSERVATION_JOINT_ROUTE_BUDGET,
            0,
        )
        self.assertLess(
            workspace_nbv.cfg.GLOBAL_VIEW_OBSERVATION_JOINT_ROUTE_BUDGET,
            workspace_nbv.cfg.GLOBAL_VIEW_JOINT_CANDIDATE_BUDGET,
        )

    def test_exact_route_audit_budgets_are_smaller_than_generation_budgets(self) -> None:
        """候选可广泛生成，整机扫掠审计必须使用更小的确定性短名单。"""

        self.assertGreater(
            workspace_nbv.cfg.GLOBAL_VIEW_CARTESIAN_ROUTE_AUDIT_BUDGET,
            0,
        )
        self.assertLess(
            workspace_nbv.cfg.GLOBAL_VIEW_CARTESIAN_ROUTE_AUDIT_BUDGET,
            workspace_nbv.cfg.GLOBAL_VIEW_CARTESIAN_CANDIDATE_BUDGET,
        )
        self.assertGreater(
            workspace_nbv.cfg.GLOBAL_VIEW_JOINT_ROUTE_AUDIT_BUDGET,
            0,
        )
        self.assertLess(
            workspace_nbv.cfg.GLOBAL_VIEW_JOINT_ROUTE_AUDIT_BUDGET,
            workspace_nbv.cfg.GLOBAL_VIEW_JOINT_CANDIDATE_BUDGET,
        )

    def test_route_shortlist_prefers_informative_high_score_endpoints(self) -> None:
        """短名单先选有信息收益的高分终点，且不依赖墙钟时间。"""

        frontier = workspace_nbv.WorkspaceFrontier(
            frontier_id="frontier_00",
            cells=frozenset({1}),
            boundary_cells=frozenset({1}),
            center_xy=np.array([0.2, 0.0]),
            known_side_direction=np.array([1.0, 0.0]),
            area=0.001,
        )

        def proposal(name: str, score: float, reason: str | None):
            return workspace_nbv._WorkspaceRouteProposal(
                source="joint",
                name=name,
                frontier=frontier,
                qpose=np.zeros(6, dtype=np.float64),
                look_at=np.zeros(3, dtype=np.float64),
                position_error=0.0,
                angular_error=0.0,
                allow_edge_continuation=False,
                preliminary_score=score,
                endpoint_reason=reason,
            )

        shortlist = workspace_nbv._shortlist_workspace_route_proposals(
            (
                proposal("invalid_high", 9.0, "optical_axis_misses_platform"),
                proposal("valid_low", 1.0, None),
                proposal("valid_high", 2.0, None),
            ),
            2,
        )
        self.assertEqual(["valid_high", "valid_low"], [item.name for item in shortlist])

    def test_workspace_decision_serializes_deterministic_work_counts(self) -> None:
        """审计记录必须能直接比较录像与无录像的规划工作量。"""

        decision = workspace_nbv.WorkspaceViewDecision(
            selected=None,
            candidates=(),
            rejected=(),
            planning_time_s=1.0,
            stop_reason="no_safe_dynamic_candidate",
            cartesian_candidates_tested=24,
            joint_candidates_tested=48,
            cartesian_route_audits=8,
            joint_route_audits=16,
        )
        payload = decision.to_json()
        self.assertEqual(24, payload["cartesian_candidates_tested"])
        self.assertEqual(48, payload["joint_candidates_tested"])
        self.assertEqual(8, payload["cartesian_route_audits"])
        self.assertEqual(16, payload["joint_route_audits"])


class WorkspacePathSafetyTests(unittest.TestCase):
    def test_positive_clearance_start_may_escape_to_full_margin(self) -> None:
        """起点只欠保守余量时，只允许沿净空增大路线离开。"""

        class FakeWorkspace:
            def __init__(self, results):
                self.results = iter(results)

            def point_index_for(self, occupancy):
                return None

            def evaluate_pose(self, *args, **kwargs):
                return next(self.results)

        start = np.asarray(robot_observation.HOME, dtype=np.float64).copy()
        goal = start.copy()
        goal[0] += 0.002
        occupancy = SimpleNamespace(
            name="clutter_02",
            voxel_points=np.zeros((1, 3), dtype=np.float64),
            voxel_size=0.004,
        )
        guarded = lambda clearance: observed_path_safety.ObservedPathCheck(
            safe=False,
            blocker="clutter_02",
            robot_geom="fixed_finger_col",
            reason="observed_occupancy_collision",
            minimum_signed_clearance=clearance,
            safety_margin=0.006,
        )
        workspace = FakeWorkspace(
            [guarded(0.00555), guarded(0.00580), observed_path_safety.ObservedPathCheck(safe=True)]
        )

        result = observed_path_safety.check_observed_qpose_chain(
            self.mujoco,
            self.model,
            (start, goal),
            (occupancy,),
            sample_step=0.001,
            check_known_environment=False,
            audit_workspace=workspace,
            allow_start_margin_escape=True,
            start_margin_escape_max_debt=0.001,
        )

        self.assertTrue(result.safe)

    def test_start_margin_escape_requires_safe_endpoint(self) -> None:
        """若终点仍欠安全余量，不得把单调改善冒充完整安全路线。"""

        class FakeWorkspace:
            def __init__(self, results):
                self.results = iter(results)

            def point_index_for(self, occupancy):
                return None

            def evaluate_pose(self, *args, **kwargs):
                return next(self.results)

        start = np.asarray(robot_observation.HOME, dtype=np.float64).copy()
        goal = start.copy()
        goal[0] += 0.002
        occupancy = SimpleNamespace(
            name="clutter_02",
            voxel_points=np.zeros((1, 3), dtype=np.float64),
            voxel_size=0.004,
        )
        results = [
            observed_path_safety.ObservedPathCheck(
                safe=False,
                blocker="clutter_02",
                robot_geom="fixed_finger_col",
                reason="observed_occupancy_collision",
                minimum_signed_clearance=value,
                safety_margin=0.006,
            )
            for value in (0.00555, 0.00570, 0.00580)
        ]

        result = observed_path_safety.check_observed_qpose_chain(
            self.mujoco,
            self.model,
            (start, goal),
            (occupancy,),
            sample_step=0.001,
            check_known_environment=False,
            audit_workspace=FakeWorkspace(results),
            allow_start_margin_escape=True,
            start_margin_escape_max_debt=0.001,
        )

        self.assertFalse(result.safe)
        self.assertEqual(result.sample_index, 2)

    @classmethod
    def setUpClass(cls) -> None:
        import mujoco

        cls.mujoco = mujoco
        cls.model = mujoco.MjModel.from_xml_path(
            str(ROOT_07 / "scenes" / "model" / "full_occlusion.xml")
        )

    def _home_data(self):
        data = self.mujoco.MjData(self.model)
        data.qpos[:6] = robot_observation.HOME
        data.ctrl[:6] = robot_observation.HOME
        self.mujoco.mj_forward(self.model, data)
        return data

    def test_default_scan_geometry_includes_complete_finger_proxies(self) -> None:
        """NBV 整机碰撞集合必须包含爪根、爪指中段和爪尖。"""

        self.assertEqual((), workspace_nbv.cfg.GLOBAL_VIEW_IGNORED_PROXY_GEOMS)
        guarded_names = {
            self.model.geom(geom_id).name
            for geom_id in observed_path_safety.robot_collision_geom_ids(
                self.model,
                ignored_geom_names=workspace_nbv.cfg.GLOBAL_VIEW_IGNORED_PROXY_GEOMS,
            )
        }
        self.assertTrue(
            {
                "fixed_root_col",
                "fixed_finger_col",
                "fixed_pad_col",
                "moving_root_col",
                "moving_finger_col",
                "moving_pad_col",
            }.issubset(guarded_names)
        )
        self.assertTrue(
            {"fixed_pad_col", "moving_pad_col"}.issubset(
                set(workspace_nbv.cfg.GLOBAL_VIEW_EXPLORATORY_DESCENT_GEOMS)
            )
        )

    def test_finger_shaft_proxies_bridge_root_to_pad_gaps(self) -> None:
        """爪指中段碰撞体不得在爪根和爪垫之间留下穿透缝隙。"""

        fixed_root = self.model.geom("fixed_root_col")
        fixed_finger = self.model.geom("fixed_finger_col")
        fixed_pad = self.model.geom("fixed_pad_col")
        fixed_finger_z = (
            float(fixed_finger.pos[2] - fixed_finger.size[2]),
            float(fixed_finger.pos[2] + fixed_finger.size[2]),
        )
        self.assertLessEqual(
            fixed_finger_z[0], float(fixed_pad.pos[2] + fixed_pad.size[2])
        )
        self.assertGreaterEqual(
            fixed_finger_z[1], float(fixed_root.pos[2] - fixed_root.size[2])
        )

        moving_root = self.model.geom("moving_root_col")
        moving_finger = self.model.geom("moving_finger_col")
        moving_pad = self.model.geom("moving_pad_col")
        moving_finger_y = (
            float(moving_finger.pos[1] - moving_finger.size[1]),
            float(moving_finger.pos[1] + moving_finger.size[1]),
        )
        self.assertLessEqual(
            moving_finger_y[0], float(moving_pad.pos[1] + moving_pad.size[1])
        )
        self.assertGreaterEqual(
            moving_finger_y[1], float(moving_root.pos[1] - moving_root.size[1])
        )

    def test_target_overlap_with_finger_shaft_triggers_runtime_guard(self) -> None:
        """目标进入爪指中段时必须产生真实接触并被执行守卫报告。"""

        target = self.model.geom("target")
        target_body = int(self.model.geom_bodyid[target.id])
        target_joint = int(self.model.body_jntadr[target_body])
        target_qpos_adr = int(self.model.jnt_qposadr[target_joint])
        target_ids = {int(target.id)}

        for finger_name in ("fixed_finger_col", "moving_finger_col"):
            data = self._home_data()
            finger_id = int(self.model.geom(finger_name).id)
            data.qpos[target_qpos_adr : target_qpos_adr + 3] = data.geom_xpos[
                finger_id
            ]
            data.qpos[target_qpos_adr + 3 : target_qpos_adr + 7] = (
                1.0,
                0.0,
                0.0,
                0.0,
            )
            self.mujoco.mj_forward(self.model, data)
            contacts = push_execution.guarded_robot_contacts(
                self.model,
                data,
                target_ids,
            )
            self.assertTrue(
                any(finger_name in contact for contact in contacts),
                (finger_name, contacts),
            )

    def test_pad_only_observed_collision_rejects_scan_route(self) -> None:
        """即使其他连杆安全，仅 pad 穿过观测占用也必须拒绝扫描路线。"""

        data = self._home_data()
        start = np.asarray(robot_observation.HOME, dtype=np.float64).copy()
        goal = start.copy()
        goal[0] += 1e-4
        for pad_name in ("fixed_pad_col", "moving_pad_col"):
            pad_point = np.asarray(
                data.geom_xpos[self.model.geom(pad_name).id],
                dtype=np.float64,
            ).reshape(1, 3)
            occupancy = SimpleNamespace(
                name=f"{pad_name}_probe",
                voxel_points=pad_point,
                voxel_size=0.004,
            )
            result = observed_path_safety.check_observed_qpose_chain(
                self.mujoco,
                self.model,
                (start, goal),
                (occupancy,),
                check_known_environment=False,
                margin=0.0,
            )
            self.assertFalse(result.safe)
            self.assertEqual("observed_occupancy_collision", result.reason)
            self.assertEqual(pad_name, result.robot_geom)

    def test_path_audit_workspace_reuses_fk_without_changing_result(self) -> None:
        """同一场景与位姿的重复检查应命中缓存，且拒绝语义不变。"""

        start = np.asarray(robot_observation.HOME, dtype=np.float64).copy()
        goal = start.copy()
        goal[0] += 1e-4
        data = self._home_data()
        pad_name = "fixed_pad_col"
        occupancy = SimpleNamespace(
            name="cached_pad_probe",
            voxel_points=np.asarray(
                data.geom_xpos[self.model.geom(pad_name).id],
                dtype=np.float64,
            ).reshape(1, 3),
            voxel_size=0.004,
        )
        workspace = observed_path_safety.PathAuditWorkspace.create(
            self.mujoco,
            self.model,
            scene_epoch=7,
        )
        first = observed_path_safety.check_observed_qpose_chain(
            self.mujoco,
            self.model,
            (start, goal),
            (occupancy,),
            check_known_environment=False,
            margin=0.0,
            audit_workspace=workspace,
            cache_namespace=("test_scan",),
        )
        evaluations_after_first = workspace.fk_evaluations
        second = observed_path_safety.check_observed_qpose_chain(
            self.mujoco,
            self.model,
            (start, goal),
            (occupancy,),
            check_known_environment=False,
            margin=0.0,
            audit_workspace=workspace,
            cache_namespace=("test_scan",),
        )

        self.assertEqual(first, second)
        self.assertEqual(evaluations_after_first, workspace.fk_evaluations)
        self.assertGreater(workspace.pose_cache_hits, 0)
        self.assertEqual(1, workspace.point_query_stats()["index_builds"])

    def test_observed_obb_broad_phase_skips_far_points_and_reuses_index(self) -> None:
        """OBB 可排除远处占用，同一决策中不得重建索引。"""

        data = self._home_data()
        occupancy = SimpleNamespace(
            name="far_observed_blocker",
            voxel_points=np.array(
                [
                    [5.0, 5.0, 5.0],
                    [5.1, 5.0, 5.0],
                    [5.0, 5.1, 5.1],
                ],
                dtype=np.float64,
            ),
            voxel_size=0.004,
            obb_axes_xy=np.eye(2),
        )
        workspace = observed_path_safety.PathAuditWorkspace.create(
            self.mujoco,
            self.model,
            scene_epoch=9,
        )
        first_index = workspace.point_index_for(occupancy)
        second_index = workspace.point_index_for(occupancy)
        result = observed_path_safety.check_robot_pose_against_points(
            self.mujoco,
            self.model,
            data,
            occupancy.name,
            occupancy.voxel_points,
            voxel_size=occupancy.voxel_size,
            robot_geom_ids=[self.model.geom("fixed_pad_col").id],
            point_index=first_index,
        )

        self.assertIs(first_index, second_index)
        self.assertTrue(result.safe)
        self.assertEqual(
            {
                "index_builds": 1,
                "queries": 1,
                "obb_skips": 1,
                "points_examined": 0,
            },
            workspace.point_query_stats(),
        )

    def test_local_voxel_query_preserves_exact_collision_result(self) -> None:
        """局部体素查询不得改变原精确碰撞结论。"""

        data = self._home_data()
        pad_name = "fixed_pad_col"
        pad_id = self.model.geom(pad_name).id
        pad_point = np.asarray(data.geom_xpos[pad_id], dtype=np.float64).reshape(1, 3)
        far_noise = np.column_stack(
            (
                np.linspace(2.0, 4.0, 2000),
                np.full(2000, 3.0),
                np.full(2000, 2.0),
            )
        )
        occupancy = SimpleNamespace(
            name="mixed_observed_blocker",
            voxel_points=np.vstack((far_noise, pad_point)),
            voxel_size=0.004,
            # Deliberately tiny robust-style metadata: the index must refit a
            # conservative extent from all points and retain the collision.
            obb_center_xy=np.array([3.0, 3.0]),
            obb_axes_xy=np.eye(2),
            obb_half_xy=np.array([0.01, 0.01]),
        )
        full = observed_path_safety.check_robot_pose_against_points(
            self.mujoco,
            self.model,
            data,
            occupancy.name,
            occupancy.voxel_points,
            voxel_size=occupancy.voxel_size,
            robot_geom_ids=[pad_id],
        )
        workspace = observed_path_safety.PathAuditWorkspace.create(
            self.mujoco,
            self.model,
            scene_epoch=10,
        )
        indexed = observed_path_safety.check_robot_pose_against_points(
            self.mujoco,
            self.model,
            data,
            occupancy.name,
            occupancy.voxel_points,
            voxel_size=occupancy.voxel_size,
            robot_geom_ids=[pad_id],
            point_index=workspace.point_index_for(occupancy),
        )

        self.assertEqual(full, indexed)
        self.assertFalse(indexed.safe)
        self.assertEqual(pad_name, indexed.robot_geom)
        self.assertLess(
            workspace.point_query_stats()["points_examined"],
            len(occupancy.voxel_points),
        )

    def test_path_audit_cache_keeps_chain_local_progress(self) -> None:
        """缓存的碰撞位姿必须使用当前路线的进度，不复用旧索引。"""

        home = np.asarray(robot_observation.HOME, dtype=np.float64).copy()
        shifted = home.copy()
        shifted[0] += 1e-4
        data = self._home_data()
        occupancy = SimpleNamespace(
            name="progress_probe",
            voxel_points=np.asarray(
                data.geom_xpos[self.model.geom("fixed_pad_col").id],
                dtype=np.float64,
            ).reshape(1, 3),
            voxel_size=0.004,
        )
        workspace = observed_path_safety.PathAuditWorkspace.create(
            self.mujoco,
            self.model,
            scene_epoch=8,
        )
        direct = observed_path_safety.check_observed_qpose_chain(
            self.mujoco,
            self.model,
            (home, shifted),
            (occupancy,),
            check_known_environment=False,
            margin=0.0,
            audit_workspace=workspace,
            cache_namespace=("progress",),
        )
        repeated = observed_path_safety.check_observed_qpose_chain(
            self.mujoco,
            self.model,
            (shifted, home, shifted),
            (occupancy,),
            check_known_environment=False,
            margin=0.0,
            audit_workspace=workspace,
            cache_namespace=("progress",),
        )

        self.assertFalse(direct.safe)
        self.assertFalse(repeated.safe)
        self.assertEqual(0, direct.sample_index)
        self.assertEqual(0, repeated.sample_index)
        self.assertNotEqual(direct.sample_count, repeated.sample_count)

    def test_top_only_observation_guards_pad_against_support_prism(self) -> None:
        """只看到障碍顶面时，pad 仍不得穿过其 OBB 下方支撑体积。"""

        data = self._home_data()
        pad_name = "fixed_pad_col"
        pad_position = np.asarray(
            data.geom_xpos[self.model.geom(pad_name).id],
            dtype=np.float64,
        )
        top_z = pad_position[2] + 0.040
        occupancy = SimpleNamespace(
            name="top_only_blocker",
            voxel_points=np.array([[pad_position[0], pad_position[1], top_z]]),
            voxel_size=0.004,
            obb_center_xy=pad_position[:2].copy(),
            obb_axes_xy=np.eye(2),
            obb_half_xy=np.array([0.020, 0.020]),
            raw_maxs=np.array([pad_position[0], pad_position[1], top_z]),
            robust_maxs=np.array([pad_position[0], pad_position[1], top_z]),
        )
        point_only = observed_path_safety.check_robot_pose_against_points(
            self.mujoco,
            self.model,
            data,
            occupancy.name,
            occupancy.voxel_points,
            margin=0.0,
            voxel_size=occupancy.voxel_size,
            robot_geom_ids=[self.model.geom(pad_name).id],
        )
        self.assertTrue(point_only.safe)
        prism = observed_path_safety.check_gripper_envelope_against_occupancy(
            self.model,
            data,
            occupancy,
            geom_names=("fixed_pad_col", "moving_pad_col"),
            margin=0.0,
            robot_geom_ids=[self.model.geom(pad_name).id],
        )
        self.assertFalse(prism.safe)
        self.assertEqual(pad_name, prism.robot_geom)

    def test_top_only_observation_guards_gripper_root_against_support_prism(self) -> None:
        """只看到顶面时，NBV 也不得让爪根穿过障碍背面。"""

        data = self._home_data()
        root_name = "fixed_root_col"
        root_position = np.asarray(
            data.geom_xpos[self.model.geom(root_name).id],
            dtype=np.float64,
        )
        top_z = root_position[2] + 0.050
        occupancy = SimpleNamespace(
            name="top_only_blocker",
            voxel_points=np.array([[root_position[0], root_position[1], top_z]]),
            voxel_size=0.004,
            obb_center_xy=root_position[:2].copy(),
            obb_axes_xy=np.eye(2),
            obb_half_xy=np.array([0.020, 0.020]),
            raw_maxs=np.array([root_position[0], root_position[1], top_z]),
            robust_maxs=np.array([root_position[0], root_position[1], top_z]),
        )
        prism = observed_path_safety.check_gripper_envelope_against_occupancy(
            self.model,
            data,
            occupancy,
            margin=0.0,
            robot_geom_ids=[self.model.geom(root_name).id],
        )
        self.assertFalse(prism.safe)
        self.assertEqual(root_name, prism.robot_geom)

    def test_rotated_gripper_box_uses_its_own_separating_axis(self) -> None:
        """目标轴上投影重叠时，旋转爪根自身的分离轴仍应放行。"""

        angle = np.pi / 4.0
        rotation = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        class FakeModel:
            geom_size = np.array([[0.030, 0.003, 0.010]], dtype=np.float64)
            geom_rbound = np.array([0.032], dtype=np.float64)

            @staticmethod
            def geom(key):
                if key in (0, "fixed_root_col"):
                    return SimpleNamespace(id=0, name="fixed_root_col")
                raise KeyError(key)

        probe = SimpleNamespace(
            geom_xpos=np.array([[-0.025, 0.025, 0.070]], dtype=np.float64),
            geom_xmat=rotation.reshape(1, 9),
        )
        occupancy = SimpleNamespace(
            name="target",
            voxel_size=0.004,
            obb_center_xy=np.zeros(2, dtype=np.float64),
            obb_axes_xy=np.eye(2, dtype=np.float64),
            obb_half_xy=np.array([0.020, 0.020], dtype=np.float64),
            raw_maxs=np.array([0.020, 0.020, 0.090], dtype=np.float64),
            robust_maxs=np.array([0.020, 0.020, 0.090], dtype=np.float64),
        )

        safe = observed_path_safety.check_gripper_envelope_against_occupancy(
            FakeModel(),
            probe,
            occupancy,
            margin=0.0,
            robot_geom_ids=[0],
        )
        self.assertTrue(safe.safe)

        guarded = observed_path_safety.check_gripper_envelope_against_occupancy(
            FakeModel(),
            probe,
            occupancy,
            total_margin=0.0041,
            robot_geom_ids=[0],
        )
        self.assertFalse(guarded.safe)
        self.assertGreater(guarded.minimum_signed_clearance, 0.0)
        self.assertEqual(guarded.safety_margin, 0.0041)

    def test_obb_sat_still_rejects_real_rotated_box_overlap(self) -> None:
        """完整 SAT 只消除误报，真实旋转盒重叠仍必须拒绝。"""

        angle = np.pi / 4.0
        rotation = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        nominal, guarded = observed_path_safety._obb_sat_signed_separation(
            np.array([-0.020, 0.020, 0.070], dtype=np.float64),
            rotation,
            np.array([0.030, 0.003, 0.010], dtype=np.float64),
            np.array([0.0, 0.0, 0.070], dtype=np.float64),
            np.eye(3, dtype=np.float64),
            np.array([0.020, 0.020, 0.020], dtype=np.float64),
            safety_margin=0.0,
        )
        self.assertLessEqual(nominal, 0.0)
        self.assertLessEqual(guarded, 0.0)

    def test_unknown_workplane_motion_is_a_hard_rejection(self) -> None:
        data = self._home_data()
        probe = self.mujoco.MjData(self.model)
        active_view_planning.set_robot_only_state(
            self.mujoco,
            self.model,
            probe,
            robot_observation.HOME,
        )
        start_cells = {
            observed_path_safety._workplane_cell_id(probe.geom_xpos[geom_id])
            for geom_id in observed_path_safety.robot_collision_geom_ids(self.model)
            if (self.model.geom(geom_id).name or "")
            in {"fixed_pad_col", "moving_pad_col"}
        }
        goal = robot_observation.HOME.copy()
        goal[0] += 0.8
        result = observed_path_safety.check_known_free_joint_path(
            self.mujoco,
            self.model,
            data,
            goal,
            {cell for cell in start_cells if cell is not None},
        )
        self.assertFalse(result.safe)
        self.assertEqual("unknown_workplane_path", result.reason)

    def test_camera_ik_does_not_depend_on_live_object_qpos(self) -> None:
        data_a = self._home_data()
        data_b = self._home_data()
        if self.model.nq > 6:
            data_b.qpos[6:] = data_a.qpos[6:]
            data_b.qpos[6] += 0.07
        camera_id = int(self.model.camera("wrist_cam").id)
        kwargs = {
            "camera_position": np.array([0.17, 0.03, 0.25]),
            "look_at": np.array([0.24, 0.03, 0.05]),
            "seed": robot_observation.HOME,
            "iters": 20,
        }
        result_a = active_view_planning.camera_pose_ik(
            self.mujoco,
            self.model,
            data_a,
            camera_id,
            **kwargs,
        )
        result_b = active_view_planning.camera_pose_ik(
            self.mujoco,
            self.model,
            data_b,
            camera_id,
            **kwargs,
        )
        np.testing.assert_allclose(result_a[0], result_b[0], atol=1e-12)
        self.assertAlmostEqual(result_a[1], result_b[1], places=12)
        self.assertAlmostEqual(result_a[2], result_b[2], places=12)


if __name__ == "__main__":
    unittest.main()
