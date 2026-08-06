"""Tests for the Search-Eat 07 active runtime boundary.

Inputs:
    The checked-out 07 source tree.

Outputs:
    Assertions that default runtime code does not import learning modules and
    that historical or superseded modules do not remain in the active tree.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path
import sys


ROOT_07 = Path(__file__).resolve().parents[1]
if str(ROOT_07) not in sys.path:
    sys.path.insert(0, str(ROOT_07))

import workflow


class StructureBoundaryTests(unittest.TestCase):
    def test_push_execution_is_split_without_breaking_legacy_imports(self) -> None:
        """Require focused implementations behind the stable push interface."""

        core_dir = ROOT_07 / "core"
        if str(core_dir) not in sys.path:
            sys.path.insert(0, str(core_dir))

        import push_clearance
        import push_execution
        import push_path_controller
        import push_plan_executor

        self.assertIs(
            push_clearance.run_joint_path,
            push_path_controller.run_joint_path,
        )
        self.assertIs(
            push_clearance.execute_push_plan,
            push_plan_executor.execute_push_plan,
        )
        self.assertIs(
            push_execution.run_joint_path,
            push_path_controller.run_joint_path,
        )
        self.assertIs(
            push_execution.execute_push_plan,
            push_plan_executor.execute_push_plan,
        )
        self.assertNotIn(
            "def run_joint_path(",
            (core_dir / "push_execution.py").read_text(encoding="utf-8"),
        )
        self.assertNotIn(
            "def execute_push_plan(",
            (core_dir / "push_execution.py").read_text(encoding="utf-8"),
        )

    def test_every_core_function_has_bilingual_contract(self) -> None:
        """Require an auditable bilingual contract on every core function."""

        missing: list[str] = []
        for module_path in sorted((ROOT_07 / "core").glob("*.py")):
            tree = ast.parse(module_path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                doc = ast.get_docstring(node, clean=False) or ""
                has_english = any("A" <= char <= "Z" or "a" <= char <= "z" for char in doc)
                has_chinese = any("\u4e00" <= char <= "\u9fff" for char in doc)
                if not (has_english and has_chinese):
                    missing.append(f"{module_path.name}:{node.lineno}:{node.name}")
        self.assertEqual([], missing, "Missing bilingual function contracts")

    def test_runtime_runner_has_no_learning_dependency(self) -> None:
        source = (ROOT_07 / "workflow.py").read_text(encoding="utf-8")
        forbidden = (
            "rl_active_view_",
            "gain_predictor",
            "record-active-view-episode-dir",
            "counterfactual-top-k",
        )
        for token in forbidden:
            self.assertNotIn(token, source)

    def test_historical_modules_are_outside_active_tree(self) -> None:
        """Keep inactive code out while allowing manifest-backed rollback data."""

        for inactive_root in ("research_archive", ".venv", "current_stack", "easy_tasks"):
            self.assertFalse((ROOT_07 / inactive_root).exists())

        current_backups = sorted((ROOT_07 / "backups").glob("triple_dynamic_clear_*"))
        self.assertTrue(current_backups, "Current optimization needs a rollback backup")
        for backup_dir in current_backups:
            self.assertTrue((backup_dir / "MANIFEST.md").is_file(), backup_dir)

        core_dir = ROOT_07 / "core"
        self.assertEqual([], list(core_dir.glob("rl_active_view_*.py")))
        for superseded_tool in (
            "record_candidate_field_gif.py",
            "record_shape_visualizations.py",
            "sweep_grasp_params.py",
            "tune_grasp_params.py",
        ):
            self.assertFalse((core_dir / superseded_tool).exists())

    def test_single_public_entrypoint_is_obvious(self) -> None:
        self.assertTrue((ROOT_07 / "main.py").is_file())
        self.assertTrue((ROOT_07 / "run.sh").is_file())
        self.assertTrue((ROOT_07 / "workflow.py").is_file())
        self.assertFalse(any(ROOT_07.glob("run-*.sh")))
        for module_path in (ROOT_07 / "core").glob("*.py"):
            source = module_path.read_text(encoding="utf-8")
            self.assertNotIn('if __name__ == "__main__"', source, module_path.name)

    def test_default_recording_fits_standard_offscreen_framebuffer(self) -> None:
        """默认 MP4/GIF 命令不得超过标准场景的离屏 framebuffer。"""

        import mujoco

        args = workflow.make_parser().parse_args([])
        model = mujoco.MjModel.from_xml_path(
            str(ROOT_07 / "scenes" / "model" / "partial_occlusion.xml")
        )
        self.assertLessEqual(args.record_width, model.vis.global_.offwidth)
        self.assertLessEqual(args.record_height, model.vis.global_.offheight)
        self.assertEqual((args.record_width, args.record_height), (640, 480))


if __name__ == "__main__":
    unittest.main()
