"""Record one GIF per saved shape-evaluation trial.

The MuJoCo offscreen renderer is more stable when each recording runs in a fresh
process. This script reads a previous evaluation JSON and replays the candidate
that produced each trial's final result.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import evaluate_grasp_shapes as eval_shapes


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ENV = SCRIPT_DIR.parent / ".micromamba-root" / "envs" / "thinkgrasp-rtx50"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=Path, default=SCRIPT_DIR / "results" / "shape_eval_all_shapes.json")
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "results" / "shape_viz_all")
    parser.add_argument("--trials-seed", type=int, default=7)
    parser.add_argument("--points-per-geom", type=int, default=2000)
    parser.add_argument("--record-every", type=int, default=36)
    parser.add_argument("--record-width", type=int, default=480)
    parser.add_argument("--record-height", type=int, default=360)
    parser.add_argument("--show-collision", action="store_true")
    args = parser.parse_args()

    payload = json.loads(args.eval_json.read_text(encoding="utf-8"))
    shape_order = list(eval_shapes.SHAPES)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env_root = env.get("THINKGRASP_ENV")
    python = Path(env_root) / "bin" / "python" if env_root else Path(sys.executable)
    env["PATH"] = f"{python.parent}:{env.get('PATH', '')}"
    env.setdefault("CUDA_HOME", str(python.parent.parent))
    env.setdefault("THINKGRASP_ROOT", str(Path.home() / "桌面" / "ThinkGrasp-git"))
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-thinkgrasp")

    for row in payload["trials"]:
        shape = str(row["shape"])
        trial = int(row.get("trial", 0))
        attempts = row.get("attempts") or [{"candidate_index": 0}]
        candidate_index = int(attempts[-1].get("candidate_index", 0))
        shape_index = shape_order.index(shape)
        seed = args.trials_seed + shape_index * 1000 + trial
        label = f"{shape}-trial{trial + 1:02d}"
        record_dir = (args.out_dir / label).resolve()
        cmd = [
            str(python),
            str(SCRIPT_DIR / "evaluate_grasp_shapes.py"),
            "--shapes",
            shape,
            "--trials",
            "1",
            "--seed",
            str(seed),
            "--candidate-index",
            str(candidate_index),
            "--max-candidates",
            str(candidate_index + 1),
            "--points-per-geom",
            str(args.points_per_geom),
            "--record-dir",
            str(record_dir),
            "--record-every",
            str(args.record_every),
            "--record-width",
            str(args.record_width),
            "--record-height",
            str(args.record_height),
            "--hold-seconds",
            "1",
            "--output",
            str((args.out_dir / f"{label}.json").resolve()),
            "--summary-png",
            str((args.out_dir / f"{label}.png").resolve()),
        ]
        if args.show_collision:
            cmd.append("--show-collision")
        print(f"recording {label} candidate {candidate_index}")
        subprocess.run(cmd, cwd=SCRIPT_DIR, env=env, check=True)

    print(f"saved GIFs under {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
