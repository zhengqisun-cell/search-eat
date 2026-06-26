"""Grid-search grasp execution parameters for the 07 SO-101 shape tests."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results" / "tuning"
DEFAULT_PARAMS = {
    "gfc": -8.0,
    "grip_open": 0.55,
    "close_steps": 1000,
    "grasp_gap": 0.010,
    "grasp_z_bias": 0.004,
    "move_step": 0.006,
    "lift_step": 0.006,
}


def _run_eval(
    params: dict[str, float | int],
    *,
    shapes: list[str] | None,
    trials: int,
    max_candidates: int,
    points_per_geom: int,
    output: Path,
    summary_png: Path,
    extra_env: dict[str, str],
) -> dict:
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "evaluate_grasp_shapes.py"),
        "--trials",
        str(trials),
        "--max-candidates",
        str(max_candidates),
        "--points-per-geom",
        str(points_per_geom),
        "--gfc",
        str(params["gfc"]),
        "--grip-open",
        str(params["grip_open"]),
        "--close-steps",
        str(params["close_steps"]),
        "--grasp-gap",
        str(params["grasp_gap"]),
        "--grasp-z-bias",
        str(params["grasp_z_bias"]),
        "--move-step",
        str(params["move_step"]),
        "--lift-step",
        str(params["lift_step"]),
        "--output",
        str(output),
        "--summary-png",
        str(summary_png),
    ]
    if shapes:
        cmd.extend(["--shapes", *shapes])

    env = os.environ.copy()
    env.update(extra_env)
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-graspsight")
    subprocess.run(cmd, cwd=SCRIPT_DIR, env=env, check=True)
    return json.loads(output.read_text(encoding="utf-8"))


def _score_payload(payload: dict, params: dict[str, float | int], phase: str, run_id: str) -> dict:
    summary = payload["summary"]
    trials = payload["trials"]
    successes = {row["shape"]: int(row["successes"]) for row in summary}
    total_trials = sum(int(row["trials"]) for row in summary)
    total_successes = sum(successes.values())
    attempted_avg = sum(float(row.get("attempted", 0)) for row in trials) / max(len(trials), 1)
    candidate_avg = sum(float(row.get("candidate_count", 0)) for row in trials) / max(len(trials), 1)
    return {
        "phase": phase,
        "run_id": run_id,
        **params,
        "total_successes": total_successes,
        "total_trials": total_trials,
        "success_rate": total_successes / max(total_trials, 1),
        "cylinder_successes": successes.get("cylinder", 0),
        "attempted_avg": attempted_avg,
        "candidate_avg": candidate_avg,
        "successes_by_shape": successes,
    }


def _sort_key(row: dict) -> tuple:
    param_distance = (
        abs(float(row["grasp_gap"]) - DEFAULT_PARAMS["grasp_gap"])
        + abs(float(row["grasp_z_bias"]) - DEFAULT_PARAMS["grasp_z_bias"])
    )
    return (
        -int(row["total_successes"]),
        -int(row["cylinder_successes"]),
        float(row["attempted_avg"]),
        abs(float(row["gfc"])),
        param_distance,
    )


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = [
        "phase",
        "run_id",
        "gfc",
        "grip_open",
        "close_steps",
        "grasp_gap",
        "grasp_z_bias",
        "move_step",
        "lift_step",
        "total_successes",
        "total_trials",
        "success_rate",
        "cylinder_successes",
        "attempted_avg",
        "candidate_avg",
        "successes_by_shape",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = row.copy()
            out["successes_by_shape"] = json.dumps(out["successes_by_shape"], sort_keys=True)
            writer.writerow(out)


def _global_grid() -> list[dict[str, float | int]]:
    rows = []
    for gfc, gap, z_bias in itertools.product(
        (-7.0, -8.0, -9.0),
        (0.008, 0.010, 0.012),
        (0.003, 0.004, 0.005),
    ):
        params = DEFAULT_PARAMS.copy()
        params.update({"gfc": gfc, "grasp_gap": gap, "grasp_z_bias": z_bias})
        rows.append(params)
    return rows


def _cylinder_grid() -> list[tuple[dict[str, float | int], int]]:
    rows = []
    for gfc, gap, z_bias, max_candidates in itertools.product(
        (-8.0, -9.0, -10.0),
        (0.008, 0.010, 0.012, 0.014),
        (0.004, 0.006, 0.008),
        (12, 24),
    ):
        params = DEFAULT_PARAMS.copy()
        params.update({"gfc": gfc, "grasp_gap": gap, "grasp_z_bias": z_bias})
        rows.append((params, max_candidates))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--max-candidates", type=int, default=12)
    parser.add_argument("--points-per-geom", type=int, default=2000)
    parser.add_argument("--skip-cylinder-special", action="store_true")
    parser.add_argument("--limit-global", type=int, default=0)
    parser.add_argument("--limit-cylinder", type=int, default=0)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    runs_dir = out_dir / "runs"
    extra_env = {}
    global_rows = []

    global_grid = _global_grid()
    if args.limit_global:
        global_grid = global_grid[: args.limit_global]
    for idx, params in enumerate(global_grid, 1):
        run_id = f"global_{idx:03d}"
        print(f"\n=== {run_id}: {params} ===", flush=True)
        payload = _run_eval(
            params,
            shapes=None,
            trials=args.trials,
            max_candidates=args.max_candidates,
            points_per_geom=args.points_per_geom,
            output=runs_dir / f"{run_id}.json",
            summary_png=runs_dir / f"{run_id}.png",
            extra_env=extra_env,
        )
        row = _score_payload(payload, params, "global", run_id)
        global_rows.append(row)
        _write_rows(out_dir / "global_sweep.json", sorted(global_rows, key=_sort_key))
        _write_csv(out_dir / "global_sweep.csv", sorted(global_rows, key=_sort_key))

    ranked_global = sorted(global_rows, key=_sort_key)
    if not ranked_global:
        raise RuntimeError("No global sweep rows were produced")
    best_global = ranked_global[0]
    print(f"\nBest global: {best_global}", flush=True)

    cylinder_rows = []
    if best_global["total_successes"] < best_global["total_trials"] and not args.skip_cylinder_special:
        cylinder_grid = _cylinder_grid()
        if args.limit_cylinder:
            cylinder_grid = cylinder_grid[: args.limit_cylinder]
        for idx, (params, max_candidates) in enumerate(cylinder_grid, 1):
            run_id = f"cylinder_{idx:03d}"
            print(f"\n=== {run_id}: {params}, max_candidates={max_candidates} ===", flush=True)
            payload = _run_eval(
                params,
                shapes=["cylinder"],
                trials=args.trials,
                max_candidates=max_candidates,
                points_per_geom=args.points_per_geom,
                output=runs_dir / f"{run_id}.json",
                summary_png=runs_dir / f"{run_id}.png",
                extra_env=extra_env,
            )
            row = _score_payload(payload, params, "cylinder", run_id)
            row["max_candidates"] = max_candidates
            if row["total_successes"] < row["total_trials"]:
                row["note"] = "candidate/execution issue remains; keep default global params unless confirmed with full-shape validation"
            cylinder_rows.append(row)
            _write_rows(out_dir / "cylinder_sweep.json", sorted(cylinder_rows, key=_sort_key))
            _write_csv(out_dir / "cylinder_sweep.csv", sorted(cylinder_rows, key=_sort_key))

    best = {
        "best_global": best_global,
        "best_cylinder": sorted(cylinder_rows, key=_sort_key)[0] if cylinder_rows else None,
        "selection_rule": "max total successes, then cylinder successes, attempted_avg, abs(gfc), distance from defaults",
    }
    (out_dir / "best_params.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(f"\nWrote tuning outputs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
