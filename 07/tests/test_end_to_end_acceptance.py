"""Unit tests for the Easy/Median end-to-end acceptance orchestrator.

Inputs:
    Synthetic runner logs and in-memory RunResult records.

Outputs:
    Validation of command safety boundaries, parsing, and acceptance metrics.
    No MuJoCo process or GPU model is started by these tests.
"""

from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path

from tools import evaluate_end_to_end as e2e


class EndToEndAcceptanceTests(unittest.TestCase):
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
