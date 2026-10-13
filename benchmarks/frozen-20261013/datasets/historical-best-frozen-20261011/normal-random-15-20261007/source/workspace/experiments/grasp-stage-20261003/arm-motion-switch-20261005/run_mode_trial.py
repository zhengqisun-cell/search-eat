"""只切换机械臂执行模式；复用近底座场景、整场验收与两张地图录像归档。"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CODE = ROOT / "experiments/push-pose-search-20261002/candidate"
sys.path.insert(0, str(CODE))
import simulation
import belief_motion  # 在归档夹具调整搜索路径前锁定当前运行模块。

loader = importlib.util.spec_from_file_location("motion_mode_trial", HERE.parent /
    "planning-fixes-20261004/approach-control-20261005/run_control_trial.py")
trial = importlib.util.module_from_spec(loader)
loader.loader.exec_module(trial)
trial.VARIANT = trial.run_trial.CODE = CODE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("near", "single", "three", "three-high", "uniform-high"), required=True)
    parser.add_argument("--arm-motion", choices=("dynamic", "ideal"), default="dynamic")
    parser.add_argument("--cpu-limit", type=int, choices=(6, 12), default=12)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--dynamic-gripper-probe", action="store_true",
                        help="仅测试对照：五臂轴理想运动，夹爪沿用力反馈动力学")
    parser.add_argument("--kinematic-contact-probe", action="store_true",
                        help="仅测试对照：在接触求解中将被规定运动的关节视为高惯量")
    args = parser.parse_args()
    args.output = args.output.resolve()
    selected_case = "three-high" if args.case == "uniform-high" else args.case
    if args.case == "uniform-high":
        original_scene = trial.full_trial.scene
        def uniform_scene(case):
            spec = original_scene(case)
            for body in spec.worldbody.bodies:
                if body.name.startswith("obstacle_"):
                    index = int(body.name.rsplit("_", 1)[1])
                    body.pos[:] = [.230, (-.180, 0., .180)[index], .130]
                    body.geoms[0].size[:] = [.023, .040, .105]
                    body.geoms[0].rgba[:] = (*trial.run_trial.OBSTACLE_CASES['multiple'][index][2], 1.)
                elif body.name == "target":
                    body.pos[:] = [.265, 0., .034]
            return spec
        trial.full_trial.scene = uniform_scene
        trial.run_trial.CASES["three-high"] = "均匀三高障碍·隐藏目标"
    original_task, original_robot = simulation.run_task, simulation.Simulation
    trace = dict(steps=0, peak_reference_error_degrees=[0.] * 6)
    class AuditedRobot(original_robot):
        def __init__(self, *values, **kwargs):
            super().__init__(*values, **kwargs)
            if args.kinematic_contact_probe and self.arm_motion == "ideal":
                self.model.dof_armature[:6] += 1e6
                mujoco.mj_setConst(self.model, self.data)
                mujoco.mj_forward(self.model, self.data)
        def _push_start_error(self, pose, goal, *, clearance=None):
            error = super()._push_start_error(pose, goal, clearance=clearance)
            trace.setdefault("push_start_checks", []).append(dict(
                time=float(self.data.time), error=error,
                actual_minus_recomputed_ik_degrees=np.rad2deg(self.joints - goal).tolist()))
            return error
        def _step(self, reference=None):
            expected = self.joints if reference is None else np.asarray(reference).copy()
            if args.dynamic_gripper_probe and self.arm_motion == "ideal":
                velocity = (expected[:5] - self.data.qpos[:5]) / self.model.opt.timestep
                self.data.qvel[:5] = velocity
                mujoco.mj_step(self.model, self.data)
                self.data.qpos[:5] = expected[:5]
                self.data.qvel[:5] = velocity
                self.data.qacc_warmstart[:5] = 0.
                mujoco.mj_forward(self.model, self.data)
            else:
                super()._step(reference)
            trace["steps"] += 1
            trace["peak_reference_error_degrees"] = np.maximum(
                trace["peak_reference_error_degrees"], np.rad2deg(abs(self.joints - expected))).tolist()
    def mode_task(*values, **kwargs):
        kwargs["arm_motion"] = args.arm_motion
        return original_task(*values, **kwargs)
    simulation.run_task, simulation.Simulation = mode_task, AuditedRobot
    try:
        trial.main(argparse.Namespace(case=selected_case, cpu_limit=args.cpu_limit, output=args.output))
        result_path = args.output / "result.json"
        result = json.loads(result_path.read_text())
        result.update(arm_motion=args.arm_motion, motion_mode_case=args.case, arm_reference_audit=trace,
                      diagnostic_dynamic_gripper=args.dynamic_gripper_probe,
                      diagnostic_kinematic_contact=args.kinematic_contact_probe)
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({key: result.get(key) for key in
            ("arm_motion", "motion_mode_case", "status", "reason", "strict_task_success", "pushes", "arm_reference_audit")},
            ensure_ascii=False), flush=True)
        if args.render:
            trial.run_trial.render(args.output)
    finally:
        simulation.run_task, simulation.Simulation = original_task, original_robot


if __name__ == "__main__":
    main()
