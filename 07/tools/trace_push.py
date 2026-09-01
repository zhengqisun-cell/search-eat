"""Trace one observation-limited local-clear push in an easy-task scene.

Inputs:
    CLI options choose an easy task case, output directory, and sampling rate.
    The script uses RGB-D/segmentation perception to find target and clutter
    occupancies, then plans the same local-clear push used by workflow.py.

Outputs:
    A CSV time series of blocker, gripper, moving jaw, force, and contacts, a
    JSON summary, and optionally an MP4/GIF with live push telemetry burned in.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT_07 = Path(__file__).resolve().parent.parent
if str(ROOT_07) not in sys.path:
    sys.path.insert(0, str(ROOT_07))

import workflow as easy  # noqa: E402


def make_parser() -> argparse.ArgumentParser:
    """Create the trace CLI.

    Inputs:
        Command-line arguments supplied by the operator.

    Output:
        Parsed arguments for scene selection and trace output.
    """

    parser = argparse.ArgumentParser(description="Trace local-clear push poses for an easy task.")
    parser.add_argument("--case", choices=sorted(easy.CASES), default="partial_occlusion")
    parser.add_argument("--xml", type=Path, help="Direct MJCF scene path. Overrides --case.")
    parser.add_argument("--model-dir", type=Path, default=easy.SCENES_DIR / "model")
    parser.add_argument("--out-dir", type=Path, default=easy.ROOT_07 / "results" / "push_traces")
    parser.add_argument("--tag", default="", help="Optional suffix for output files.")
    parser.add_argument("--sample-every", type=int, default=5, help="Record one row every N simulation steps.")
    parser.add_argument("--record-path", type=Path, help="Optional .mp4 or .gif push-only recording path.")
    parser.add_argument("--record-every", type=int, default=8, help="Capture one frame every N simulation steps.")
    parser.add_argument("--record-width", type=int, default=640)
    parser.add_argument("--record-height", type=int, default=480)
    parser.add_argument("--observe-steps", type=int, default=easy.cfg.OBSERVE_STEPS)
    parser.add_argument("--observation-mode", choices=("active", "single"), default=easy.cfg.OBSERVATION_MODE)
    parser.add_argument("--min-target-points", type=int, default=easy.cfg.MIN_TARGET_POINTS)
    return parser


def body_pos(model, data, name: str) -> np.ndarray:
    """Return one body world position.

    Inputs:
        model/data: MuJoCo model and state.
        name: body name to query.

    Output:
        World XYZ position as a NumPy array.
    """

    return data.xpos[model.body(name).id].copy()


def contact_labels(model, data, limit: int = 5) -> list[str]:
    """Return compact contact labels for the current MuJoCo state.

    Inputs:
        model/data: MuJoCo model and state.
        limit: maximum number of labels to include.

    Output:
        Human-readable contact labels with signed contact distance.
    """

    labels: list[str] = []
    for idx in range(min(data.ncon, limit)):
        contact = data.contact[idx]
        g1 = model.geom(int(contact.geom1)).name
        g2 = model.geom(int(contact.geom2)).name
        labels.append(f"{g1}<->{g2}:{float(contact.dist):.6f}")
    return labels


def trace_row(mujoco, model, data, plan, blocker_geom_id: int, blocker_start: np.ndarray, phase: str, step: int) -> dict[str, object]:
    """Sample the current push state.

    Inputs:
        plan/blocker_geom_id: active local-clear plan and watched geom.
        blocker_start: initial blocker body position for displacement.
        phase/step: trace labels.

    Output:
        CSV-compatible row with poses, force, and contacts.
    """

    blocker = body_pos(model, data, plan.blocker)
    gripper = body_pos(model, data, "gripper")
    moving = body_pos(model, data, "moving_jaw_so101_v1")
    delta = blocker - blocker_start
    force = easy.push_clearance.felt_force(mujoco, model, data, blocker_geom_id)
    effort_l2, effort_max = easy.push_clearance.motor_effort_proxy(data)
    tracking_l2, tracking_max = easy.push_clearance.joint_tracking_error(data)
    pad_projection = float(
        np.asarray(data.site_xpos[model.site(plan.contact_site).id], dtype=float)[:2]
        @ np.asarray(plan.direction, dtype=float)[:2]
    )
    labels = contact_labels(model, data)
    return {
        "phase": phase,
        "step": step,
        "sim_time": float(data.time),
        "blocker_x": float(blocker[0]),
        "blocker_y": float(blocker[1]),
        "blocker_z": float(blocker[2]),
        "blocker_dx": float(delta[0]),
        "blocker_dy": float(delta[1]),
        "blocker_dz": float(delta[2]),
        "gripper_x": float(gripper[0]),
        "gripper_y": float(gripper[1]),
        "gripper_z": float(gripper[2]),
        "moving_jaw_x": float(moving[0]),
        "moving_jaw_y": float(moving[1]),
        "moving_jaw_z": float(moving[2]),
        "force": float(force),
        "motor_effort_l2": effort_l2,
        "motor_effort_max": effort_max,
        "joint_error_l2": tracking_l2,
        "joint_error_max": tracking_max,
        "pad_projection": pad_projection,
        "ncon": int(data.ncon),
        "contacts": ";".join(labels),
    }


def execute_traced_push(
    mujoco,
    model,
    data,
    plan,
    blocker_geom_id: int,
    sample_every: int,
    viewer=None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Execute the production local-clear controller and sample its motion.

    Inputs:
        plan: PushPlan returned by core/push_clearance.py.
        blocker_geom_id: watched clutter geom id.
        sample_every: trace decimation interval.
        viewer: optional OffscreenRecorder or live MuJoCo viewer.

    Output:
        (rows, summary) for CSV and JSON serialization.
    """

    blocker_start = body_pos(model, data, plan.blocker)
    rows: list[dict[str, object]] = []
    rows.append(trace_row(mujoco, model, data, plan, blocker_geom_id, blocker_start, "start", 0))
    simulation_step = 0

    def sample(telemetry) -> None:
        nonlocal simulation_step
        if simulation_step % max(int(sample_every), 1) == 0:
            rows.append(
                trace_row(
                    mujoco,
                    model,
                    data,
                    plan,
                    blocker_geom_id,
                    blocker_start,
                    telemetry.phase,
                    simulation_step,
                )
            )
        simulation_step += 1

    result = easy.push_clearance.execute_push_plan(
        mujoco,
        model,
        data,
        plan,
        blocker_geom_id,
        viewer=viewer,
        telemetry_callback=sample,
    )
    blocker_end = body_pos(model, data, plan.blocker)
    rows.append(
        trace_row(
            mujoco,
            model,
            data,
            plan,
            blocker_geom_id,
            blocker_start,
            "final",
            simulation_step,
        )
    )
    moving_rows = [
        row
        for row in rows
        if abs(float(row["blocker_dx"])) > 0.001 or abs(float(row["blocker_dy"])) > 0.001
    ]
    sampled_phase_force: dict[str, float] = {}
    for row in rows:
        phase = str(row["phase"])
        sampled_phase_force[phase] = max(sampled_phase_force.get(phase, 0.0), float(row["force"]))
    summary = {
        **result,
        "blocker": plan.blocker,
        "edge": plan.edge,
        "strategy": plan.strategy,
        "shove_distance": plan.shove_distance,
        "approach_gap": plan.approach_gap,
        "approach_lift": plan.approach_lift,
        "direction": plan.direction.tolist(),
        "contact": plan.contact.tolist(),
        "end": plan.end.tolist(),
        "height": plan.height,
        "force_max": float(result.get("force", 0.0)),
        "phase_force_max": sampled_phase_force,
        "sampled_phase_force_max": sampled_phase_force,
        "first_blocker_motion_phase": moving_rows[0]["phase"] if moving_rows else None,
        "first_blocker_motion_row": moving_rows[0] if moving_rows else None,
        "blocker_start": blocker_start.tolist(),
        "blocker_end": blocker_end.tolist(),
        "blocker_delta": (blocker_end - blocker_start).tolist(),
        "trace_rows": len(rows),
        "max_ncon": max((int(row["ncon"]) for row in rows), default=0),
        "max_force_row": max(rows, key=lambda row: float(row["force"])) if rows else {},
    }
    return rows, summary


def main() -> int:
    """Run the trace and write CSV/JSON outputs."""

    args = make_parser().parse_args()
    run_args = easy.make_parser().parse_args(
        [
            "--case",
            args.case,
            "--observation-mode",
            args.observation_mode,
            "--min-target-points",
            str(args.min_target_points),
            "--observe-steps",
            str(args.observe_steps),
            "--no-gui",
            "--hold-seconds",
            "0",
        ]
    )
    run_args.model_dir = args.model_dir.expanduser().resolve()
    run_args.xml = args.xml.expanduser().resolve() if args.xml is not None else None
    case_name, xml_path = easy.resolve_scene_xml(run_args)
    mujoco = easy.bridge.require_mujoco()
    model, data = easy.load_scene(mujoco, xml_path)
    scan = easy.perceive_easy_scene(mujoco, model, data, run_args, viewer=None)
    target_points = np.asarray(scan["target_points"], dtype=np.float64)
    blockers = list(scan.get("grasp_blockers", []))
    if not blockers:
        raise RuntimeError("no grasp blocker found in scan")
    blocker = blockers[0]
    # 正式 easy-task 清障会在主动扫描后先回 HOME，再从稳定姿态规划推动。
    # 追踪工具必须保持相同流程，否则最后一个扫描姿态会污染 IK 可达性诊断。
    easy.eval_shapes.move_to(mujoco, model, data, easy.eval_shapes.HOME, viewer=None)
    target_center = (target_points.min(axis=0) + target_points.max(axis=0)) / 2.0
    # 保留规划器给出的观测和运动学拒绝原因，便于比较不同障碍方位。
    # 诊断信息不包含 MuJoCo 物体真值，也不会改变规划器的候选排序。
    plan_diagnostics: dict[str, object] = {}
    plan = easy.push_clearance.plan_local_clear_push(
        mujoco,
        model,
        blocker,
        target_points,
        easy.eval_shapes.HOME.copy(),
        clutter=list(scan.get("clutter", [])),
        grasp_clearance=easy.cfg.CLUTTER_GRASP_CLEARANCE,
        engage_xy=target_center[:2],
        avoid_clutter=True,
        diagnostics=plan_diagnostics,
    )
    if plan is None:
        raise RuntimeError(
            f"no local-clear plan for {blocker.name}: "
            f"{json.dumps(plan_diagnostics, ensure_ascii=False, sort_keys=True)}"
        )
    recorder = None
    if args.record_path is not None:
        recorder = easy.eval_shapes.OffscreenRecorder(
            mujoco,
            model,
            args.record_path.expanduser().resolve(),
            width=args.record_width,
            height=args.record_height,
            every=args.record_every,
            show_collision=True,
        )
    try:
        rows, summary = execute_traced_push(
            mujoco,
            model,
            data,
            plan,
            blocker.geom_id,
            max(1, args.sample_every),
            viewer=recorder,
        )
    finally:
        if recorder is not None:
            recorder.close()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    stem = f"{case_name}_local_clear{suffix}"
    csv_path = args.out_dir / f"{stem}.csv"
    json_path = args.out_dir / f"{stem}.json"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary.update(
        {
            "case": case_name,
            "xml": str(xml_path),
            "csv": str(csv_path),
            "json": str(json_path),
            "target_points": int(len(target_points)),
            "clutter_seen": len(scan.get("clutter", [])),
            "grasp_blockers": [item.name for item in blockers],
            "record_path": str(args.record_path.expanduser().resolve()) if args.record_path is not None else None,
        }
    )
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
