"""Unit tests for the Easy/Median end-to-end acceptance orchestrator.

Inputs:
    Synthetic runner logs and in-memory RunResult records.

Outputs:
    Validation of command safety boundaries, parsing, and acceptance metrics.
    No MuJoCo process or GPU model is started by these tests.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools import evaluate_end_to_end as e2e


class EndToEndAcceptanceTests(unittest.TestCase):
    def test_scene_seed_never_changes_runtime_seed(self) -> None:
        """Change scene geometry only; keep sampler settings identical. / 只改变场景随机性。"""
        args = e2e.make_parser().parse_args([])
        for seed in (None, 5000, 5019):
            command = e2e.build_command(args, "single_cube", seed)
            self.assertEqual(command[command.index("--seed") + 1], "0")
            self.assertEqual("--scene-seed" in command, seed is not None)
            self.assertEqual(command[command.index("--max-active-views") + 1], "12")
            self.assertEqual(command[command.index("--max-scene-actions") + 1], "5")

    def test_json_and_real_lift_required_for_success(self) -> None:
        """JSON, process and physical lift must agree. / JSON、进程和抬升证据必须一致。"""
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"
            result_json = Path(directory) / "run.json"
            status = "success=True, reason=stable_lift, contacts=2, non_target_contacts=0, non_target_motion=0, pushes=0\n"
            payload = {"success": True, "result": {"reason": "stable_lift", "timings": [{"stage": "graspnet_inference", "elapsed_s": 1, "generated_candidates": 50}], "episode_attempts": [{"success": True, "reason": "stable_lift", "lift_delta": 0.08, "required_lift": 0.04, "target_finger_contacts": 2}]}}
            for variant, category in (("valid", "success"), ("no_lift", "evidence_error"), ("disagreement", "evidence_error"), ("gpu_error", "environment_error"), ("crash", "process_error")):
                with self.subTest(variant=variant):
                    log.write_text(status)
                    p = json.loads(json.dumps(payload))
                    if variant == "no_lift":
                        p["result"]["episode_attempts"] = []
                    if variant == "disagreement":
                        p["success"] = False
                    result_json.write_text(json.dumps(p))
                    if variant == "gpu_error":
                        log.write_text(log.read_text() + "pointnet2_cpu_backend_unsupported\n")
                    result = e2e.result_from_log(case="single_cube", seed=None, log_path=log, command=[], returncode=139 if variant == "crash" else 0, runtime_seconds=2, timed_out=False, reused=False, result_json_path=result_json)
                    self.assertEqual(result.category, category)
                    self.assertEqual(result.success, variant == "valid")
                    self.assertFalse(result.motion_audit["pregrasp_target_displacement"]["sufficient_samples"])
                    self.assertIsNone(result.motion_audit["pregrasp_target_displacement"]["sampled_max_displacement_m"])

    def test_pregrasp_target_displacement_cannot_hide_behind_successful_lift(self) -> None:
        """清障造成的目标位移须被验收发现，真实抓取后的移动不能误算。"""

        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"
            result_json = Path(directory) / "run.json"
            log.write_text("success=True, reason=stable_lift, contacts=2, non_target_contacts=0, non_target_motion=0, pushes=1\n")
            for displacement, shifted_cycle, category in (
                (0.0049, 2, "success"), (0.005, 2, "safety_failure"),
                (0.00757, 3, "safety_failure"), (0.15, 4, "success"),
            ):
                with self.subTest(displacement=displacement, shifted_cycle=shifted_cycle):
                    payload = {"success": True, "result": {
                        "reason": "stable_lift",
                        "timings": [
                            {"stage": "graspnet_inference", "elapsed_s": 1},
                            {"stage": "grasp_attempt", "elapsed_s": 1, "cycle": 3},
                        ],
                        "episode_attempts": [{"success": True, "reason": "stable_lift", "lift_delta": 0.08, "required_lift": 0.04, "target_finger_contacts": 2}],
                        "offline_observed_obb_audit": [
                            {"cycle": 1, "objects": {"target": {"actual_center_xyz": [0, 0, 0.06]}}},
                            {"cycle": 2, "objects": {"target": {"actual_center_xyz": [0, 0, 0.06]}}},
                            {"cycle": shifted_cycle, "objects": {"target": {"actual_center_xyz": [displacement, 0, 0.06]}}},
                        ],
                    }}
                    result_json.write_text(json.dumps(payload))
                    result = e2e.result_from_log(case="partial_occlusion", seed=5000, log_path=log, command=[], returncode=0, runtime_seconds=2, timed_out=False, reused=False, result_json_path=result_json)
                    self.assertEqual(result.category, category)
                    self.assertEqual(result.success, category == "success")
                    audit = result.motion_audit["pregrasp_target_displacement"]
                    self.assertTrue(audit["sufficient_samples"])
                    self.assertEqual(audit["exceeds_limit"], category == "safety_failure")
                    self.assertEqual(result_json.read_text(), json.dumps(payload))
                    self.assertTrue(result.lift_evidence[0]["success"])
                    if category == "safety_failure":
                        self.assertEqual(result.reason, "pregrasp_target_motion_limit")
                        summary = e2e.summarize([result], e2e.make_parser().parse_args([]))
                        self.assertFalse(summary["checks"]["no_offline_safety_failures"])
                    else:
                        self.assertEqual(result.reason, "stable_lift")

    def test_exposure_is_not_complete_grasp(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"
            log.write_text("success=True, reason=target_exposed, contacts=0, non_target_contacts=0, non_target_motion=0, pushes=0\n")
            result = e2e.result_from_log(case="single_cube", seed=None, log_path=log, command=[], returncode=0, runtime_seconds=1, timed_out=False, reused=False)
            self.assertFalse(result.success)

    def test_initial_audit_rejects_overlap_not_overhang(self) -> None:
        """Audit box intersections without using truth for planning. / 真值仅用于初始状态审计。"""
        with tempfile.TemporaryDirectory() as directory:
            xml = Path(directory) / "scene.xml"
            for x, valid in ((0.19, True), (0.005, False)):
                xml.write_text(f'<mujoco><worldbody><geom name="platform" pos="0 0 0" size="0.1 0.1 0.02"/><body pos="0 0 0.03"><geom name="target" type="box" size="0.01 0.01 0.01"/></body><body pos="{x} 0 0.03"><geom name="clutter_00" type="box" size="0.02 0.02 0.01"/></body></worldbody></mujoco>')
                audit = e2e.audit_initial_scene(xml)
                self.assertEqual(audit["valid"], valid)
                self.assertEqual(bool(audit["overhangs"]), valid)

    def test_resume_requires_matching_hashes_and_preserves_runtime(self) -> None:
        """Reuse complete matching evidence only. / 仅复用指纹一致的完整证据。"""
        args = e2e.make_parser().parse_args([])
        args.code_fingerprint = {"sha256": "fixed"}
        args.environment = {"cuda_available": True}
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "logs" / "single_cube.log"
            with patch.object(e2e, "runtime_fingerprint", return_value=args.code_fingerprint), patch.object(e2e, "audit_initial_scene", return_value={"valid": False, "penetrations": ["test"]}):
                first = e2e.run_one(args, "single_cube", None, log)
                repeated = e2e.run_one(args, "single_cube", None, log)
                self.assertTrue(repeated.reused)
                self.assertEqual(first.runtime_seconds, repeated.runtime_seconds)
                log.write_text(log.read_text() + "changed\n")
                self.assertFalse(e2e.run_one(args, "single_cube", None, log).reused)
                args.max_active_views = 13
                self.assertFalse(e2e.run_one(args, "single_cube", None, log).reused)

    def test_completed_result_resume_checks_json_integrity(self) -> None:
        """A matching log cannot authorize reuse of a damaged JSON. / 日志完整不足以复用损坏的 JSON。"""
        args = e2e.make_parser().parse_args([])
        args.code_fingerprint = {"sha256": "fixed"}
        args.environment = {"cuda_available": True}

        def fake_child(command, **kwargs):
            kwargs["stdout"].write("success=False, reason=clear_action_unavailable, contacts=0, non_target_contacts=0, non_target_motion=0, pushes=0\n")
            Path(command[command.index("--result-json") + 1]).write_text(json.dumps({"success": False, "result": {"reason": "clear_action_unavailable"}}))
            return SimpleNamespace(wait=lambda **_: 1, poll=lambda: 1)

        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "logs" / "single_cube.log"
            with patch.object(e2e, "runtime_fingerprint", return_value=args.code_fingerprint), patch.object(e2e.subprocess, "Popen", side_effect=fake_child) as launch:
                first = e2e.run_one(args, "single_cube", None, log)
                self.assertEqual(first.category, "task_failure")
                self.assertTrue(e2e.run_one(args, "single_cube", None, log).reused)
                self.assertEqual(launch.call_count, 1)
                Path(first.result_json_path).write_text("{}")
                self.assertFalse(e2e.run_one(args, "single_cube", None, log).reused)
                self.assertEqual(launch.call_count, 2)

    def test_timeout_kills_child_group_without_changing_policy(self) -> None:
        """The wall watchdog is external and cleans up its child. / 墙钟看门狗在策略之外清理子进程。"""
        args = e2e.make_parser().parse_args([])
        args.code_fingerprint = {"sha256": "fixed"}
        args.environment = {"cuda_available": True}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(e2e, "runtime_fingerprint", return_value=args.code_fingerprint), patch.object(e2e.subprocess, "Popen") as launch, patch.object(e2e.os, "killpg") as kill:
                child = launch.return_value
                child.poll.return_value = None
                child.pid = 123
                child.wait.side_effect = [subprocess.TimeoutExpired("runner", 900), 0]
                result = e2e.run_one(args, "single_cube", None, Path(directory) / "logs" / "single_cube.log")
                self.assertEqual(result.category, "timeout")
                self.assertFalse(result.crashed)
                self.assertFalse(result.success)
                kill.assert_called_once_with(123, e2e.signal.SIGTERM)

    def test_parse_final_result_uses_last_status(self) -> None:
        parsed = e2e.parse_final_result(
            "success=False, reason=first_failure, contacts=0, non_target_contacts=1, non_target_motion=0, pushes=0\n"
            "success=True, reason=stable_lift, contacts=3, non_target_contacts=0, non_target_motion=0, pushes=1\n"
        )
        self.assertIsNotNone(parsed)
        self.assertTrue(parsed["success"])
        self.assertEqual(parsed["reason"], "stable_lift")
        self.assertEqual(parsed["pushes"], 1)

    def test_parse_extended_final_result(self) -> None:
        parsed = e2e.parse_final_result(
            "success=True, reason=stable_lift, contacts=2, non_target_contacts=0, "
            "non_target_motion=0, pushes=1, relocations=2, grasp_attempts=3\n"
        )
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["relocations"], 2)
        self.assertEqual(parsed["grasp_attempts"], 3)

    def test_parse_episode_audit_fields_from_current_runner(self) -> None:
        parsed = e2e.parse_final_result(
            "success=False, reason=clear_action_unavailable, contacts=0, "
            "non_target_contacts=0, non_target_motion=0, "
            "episode_non_target_contacts=0, episode_non_target_motion=0, "
            "pushes=1, relocations=0, grasp_attempts=0, close_attempts=0, "
            "one_shot_grasp=False\n"
        )

        self.assertIsNotNone(parsed)
        self.assertFalse(parsed["success"])
        self.assertEqual(parsed["reason"], "clear_action_unavailable")
        self.assertEqual(parsed["pushes"], 1)

    def test_command_is_end_to_end_observation_limited(self) -> None:
        args = argparse.Namespace(
            search_candidates=96,
            max_active_views=4,
            max_easy_pushes=2,
            extra_runner_arg=[],
        )
        command = e2e.build_command(args, "single_cube", 400)
        self.assertIn("geometric", command)
        self.assertNotIn("gain_predictor", command)
        self.assertNotIn("--active-view-only", command)
        self.assertNotIn("--counterfactual-top-k", command)

    def test_missing_final_result_is_a_crash(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "run.log"
            log_path.write_text("process stopped before final status\n", encoding="utf-8")
            result = e2e.result_from_log(
                case="single_cube",
                seed=1,
                log_path=log_path,
                command=["runner"],
                returncode=139,
                runtime_seconds=1.0,
                timed_out=False,
                reused=False,
            )
        self.assertTrue(result.crashed)
        self.assertEqual(result.reason, "missing_final_result")

    def test_attempt_disturbance_survives_clean_final_result(self) -> None:
        text = (
            "[gui stage] attempt failed | reason=no_grasp_contact, "
            "non_target_contacts=2, non_target_motion=1\n"
            "success=True, reason=stable_lift, contacts=3, "
            "non_target_contacts=0, non_target_motion=0, pushes=1\n"
        )
        self.assertEqual(e2e.parse_attempt_disturbance(text), (2, 1))

    def test_summary_keeps_task_failure_and_safety_separate(self) -> None:
        args = argparse.Namespace(
            min_overall_success_rate=0.5,
            min_case_success_rate=0.0,
            max_crashes=0,
            max_non_target_violations=0,
        )
        records = [
            e2e.RunResult("case", 1, True, "stable_lift", 3, 0, 0, 0, 0, 0, 0, 1.0, False, False, False, "a", []),
            e2e.RunResult("case", 2, False, "dropped_or_not_lifted", 1, 0, 0, 0, 0, 0, 1, 1.0, False, False, False, "b", []),
        ]
        summary = e2e.summarize(records, args)
        self.assertTrue(summary["accepted"])
        self.assertEqual(summary["crashes"], 0)
        self.assertEqual(summary["failure_reasons"], {"dropped_or_not_lifted": 1})

    def test_attempt_motion_fails_safety_check(self) -> None:
        args = argparse.Namespace(
            min_overall_success_rate=1.0,
            min_case_success_rate=1.0,
            max_crashes=0,
            max_non_target_violations=0,
        )
        records = [
            e2e.RunResult("case", 1, True, "stable_lift", 3, 0, 0, 0, 1, 0, 0, 1.0, False, False, False, "a", []),
        ]
        summary = e2e.summarize(records, args)
        self.assertFalse(summary["accepted"])
        self.assertEqual(summary["unplanned_non_target_motion_runs"], 1)


if __name__ == "__main__":
    unittest.main()
