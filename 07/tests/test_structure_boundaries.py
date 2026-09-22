"""Tests for the Search-Eat 07 active runtime boundary.

Inputs:
    The checked-out 07 source tree.

Outputs:
    Assertions that default runtime code does not import learning modules and
    that historical or superseded modules do not remain in the active tree.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import unittest
from pathlib import Path
import sys


ROOT_07 = Path(__file__).resolve().parents[1]
if str(ROOT_07) not in sys.path:
    sys.path.insert(0, str(ROOT_07))

import workflow


class StructureBoundaryTests(unittest.TestCase):
    def test_root_workflow_is_a_small_compatibility_facade(self) -> None:
        """Keep algorithms out of the public workflow entry module.

        中文：根 ``workflow.py`` 只保留公开接口和显式依赖适配，
        算法与回合主循环必须位于 ``core`` 专用模块。
        """

        workflow_path = ROOT_07 / "workflow.py"
        source = workflow_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        local_functions = [
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        self.assertLessEqual(len(source.splitlines()), 450)
        self.assertNotIn("run", local_functions)
        self.assertNotIn("perceive_easy_scene", local_functions)
        self.assertNotIn("execute_local_clear", local_functions)
        self.assertIn("from task_runtime import run_episode as run", source)

    def test_consolidated_helpers_have_one_active_definition(self) -> None:
        """Prevent removed helper copies from returning. / 防止已清理的辅助函数副本回流。"""

        definitions: dict[str, list[str]] = {
            name: []
            for name in (
                "set_robot_only_state",
                "contact_penetration",
                "xy_aabb_gap",
            )
        }
        for path in [ROOT_07 / "workflow.py", *(ROOT_07 / "core").glob("*.py")]:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name in definitions:
                        definitions[node.name].append(f"{path.name}:{node.lineno}")
        self.assertEqual(
            {name: 1 for name in definitions},
            {name: len(locations) for name, locations in definitions.items()},
            definitions,
        )

    def test_collision_mask_helper_remains_a_context_manager(self) -> None:
        """Protect the clear-recovery collision-mask lifecycle.

        中文：确保清障回撤中的碰撞掩码工具仍是可用的上下文管理器。
        """

        manager = workflow.collision_geoms_disabled(None, None, None, ())
        self.assertIsInstance(manager, contextlib.AbstractContextManager)
        self.assertTrue(
            hasattr(workflow.collision_geoms_disabled, "__wrapped__")
        )

    def test_core_module_import_graph_is_acyclic(self) -> None:
        """Keep core module ownership one-way. / 保持核心模块依赖单向。"""

        module_paths = {
            path.stem: path for path in (ROOT_07 / "core").glob("*.py")
        }
        graph: dict[str, set[str]] = {name: set() for name in module_paths}
        for name, path in module_paths.items():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    candidates = [alias.name.split(".")[-1] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    candidates = [node.module.split(".")[-1]]
                else:
                    continue
                graph[name].update(
                    candidate for candidate in candidates if candidate in module_paths
                )

        cycles: list[str] = []
        for origin in graph:
            pending = list(graph[origin])
            visited: set[str] = set()
            while pending:
                current = pending.pop()
                if current == origin:
                    cycles.append(origin)
                    break
                if current in visited:
                    continue
                visited.add(current)
                pending.extend(graph[current])
        self.assertEqual([], cycles, "Core import cycles")

    def test_push_execution_is_split_behind_one_stable_interface(self) -> None:
        """Require focused implementations without duplicate execution entry points."""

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
        self.assertFalse(hasattr(push_execution, "run_joint_path"))
        self.assertFalse(hasattr(push_execution, "execute_push_plan"))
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
        source = (ROOT_07 / "core" / "task_runtime.py").read_text(
            encoding="utf-8"
        )
        forbidden = (
            "rl_active_view_",
            "gain_predictor",
            "record-active-view-episode-dir",
            "counterfactual-top-k",
        )
        for token in forbidden:
            self.assertNotIn(token, source)

    def test_task_supervisor_is_the_only_high_level_state_owner(self) -> None:
        """Reject legacy dual decision paths. / 拒绝旧高层决策与监督器并行运行。"""

        workflow_source = (
            ROOT_07 / "core" / "task_runtime.py"
        ).read_text(encoding="utf-8")
        supervisor_source = (
            ROOT_07 / "core" / "task_supervisor.py"
        ).read_text(encoding="utf-8")
        self.assertEqual(3, workflow_source.count("task_controller.decide("))
        self.assertNotIn(
            "clear_action_coordinator.ClearActionCoordinator()",
            workflow_source,
        )
        self.assertNotIn("def can_reactive_clear(", workflow_source)
        self.assertNotIn("shadow_mode", workflow_source)
        self.assertNotIn("shadow_mode", supervisor_source)
        self.assertIn(
            "self.clear = clear_action_coordinator.ClearActionCoordinator()",
            supervisor_source,
        )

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
        self.assertEqual(args.max_scene_actions, 5)
        self.assertEqual(args.max_easy_pushes, 5)

    def test_workspace_survey_audit_exit_is_opt_in(self) -> None:
        """工作区 NBV 诊断退出必须由命令行显式开启。"""

        parser = workflow.make_parser()
        self.assertFalse(parser.parse_args([]).stop_after_workspace_survey)
        self.assertTrue(
            parser.parse_args(
                ["--stop-after-workspace-survey"]
            ).stop_after_workspace_survey
        )
        perception_source = inspect.getsource(workflow.perceive_easy_scene)
        self.assertIn(
            'not bool(getattr(args, "stop_after_workspace_survey", False))',
            perception_source,
        )


if __name__ == "__main__":
    unittest.main()
