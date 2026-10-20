"""render_english.py 的加载入口：与 run_suite.one 相同的方式载入 r2 运行时和原录像模块。只供离线渲染。"""
import importlib.util
import os
from pathlib import Path
import sys

RUN = Path(os.environ['SEARCH_EAT_RUN_DIR']).resolve()
WS = RUN.parents[1]
GPU = RUN / 'workspace/gpu'
RUNTIME = GPU / 'runtime'
sys.path[:0] = [str(RUNTIME), str(GPU)]
import run_gpu
run_gpu.ROOT = WS / 'experiments/grasp-stage-20261003'


def harness():
    import simulation, planning, observation, belief_motion, test_platform_scan  # noqa: F401
    path = run_gpu.ROOT / 'arm-motion-switch-20261005/run_mode_trial.py'
    spec = importlib.util.spec_from_file_location('render_mode_trial', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CODE = module.trial.VARIANT = module.trial.run_trial.CODE = RUNTIME
    sys.path.insert(0, str(RUNTIME))
    return module
