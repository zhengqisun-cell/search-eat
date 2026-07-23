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
    def test_every_core_function_has_bilingual_contract(self) -> None:
        """Require an auditable bilingual contract on every core function."""

        marker = "English contract / 英文契约:"
        missing: list[str] = []
        for module_path in sorted((ROOT_07 / "core").glob("*.py")):
            tree = ast.parse(module_path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if marker not in (ast.get_docstring(node, clean=False) or ""):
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
        for inactive_root in ("research_archive", "backups", ".venv", "current_stack", "easy_tasks"):
            self.assertFalse((ROOT_07 / inactive_root).exists())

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
