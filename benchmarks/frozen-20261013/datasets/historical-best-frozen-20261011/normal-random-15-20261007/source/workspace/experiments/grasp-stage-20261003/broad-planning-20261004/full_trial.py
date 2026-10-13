"""复用既有完整RGB-D测试与录像；只复现上一轮近底座测试布局。"""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import run_trial
from planning import _planning_cpus

ORIGINAL_SCENE = run_trial.scene
POSITIONS = ((.250, -.080), (.170, .055), (.130, .135))


def scene(case):
    spec = ORIGINAL_SCENE(case)
    if case in ('three', 'three-high', 'single'):
        for body in spec.worldbody.bodies:
            if body.name.startswith('obstacle_'):
                index = int(body.name.split('_')[-1])
                body.pos[:2] = POSITIONS[index]
                if case == 'single':
                    # 单障碍验收保留三高布局中的首个障碍，避免通用夹具尺寸造成初始交叠。
                    body.geoms[0].size[:2] = run_trial.OBSTACLE_CASES['multiple'][0][1][:2]
            elif body.name == 'target':
                body.pos[:2] = (.285, -.080)
    return spec


def main(args):
    cpus = _planning_cpus(6)
    os.sched_setaffinity(0, set(cpus))
    run_trial.scene = scene
    original_planner = run_trial.runtime.PlatformScan
    class AuditedPlanner(original_planner):
        def plan_push(self, *values, **kwargs):
            command = super().plan_push(*values, **kwargs)
            index = getattr(self, '_test_push_round', 0) + 1
            self._test_push_round = index
            run_trial.save(args.output / f'push-evaluations-{index:02}.json', self.push_evaluations)
            return command
    run_trial.runtime.PlatformScan = AuditedPlanner
    try:
        run_trial.capture(args.case, args.output)
    finally:
        run_trial.runtime.PlatformScan = original_planner
    if args.case in ('three', 'three-high', 'single'):
        setup = dict(case=args.case, obstacle_xy_m=POSITIONS[:1] if args.case == 'single' else POSITIONS,
                     target_xy_m=(.285, -.080), geometry_changes_only=True,
                     maximum_task_cpu_cores=6, allowed_cpus=cpus,
                     target_visibility_audit_is_not_planner_input=True)
        (args.output / 'setup.json').write_text(json.dumps(setup, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', choices=('near', 'single', 'three', 'three-high'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
