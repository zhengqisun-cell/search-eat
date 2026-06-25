"""Fast pure-physics grasp sweep for the 07 SO-101 gripper.

This bypasses GraspNet and tests whether the MuJoCo gripper can physically lift
the target with different side-pinch parameters.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

import evaluate_grasp_shapes as eg
import graspnet_from_mujoco as bridge


SCRIPT_DIR = Path(__file__).resolve().parent
OUT = SCRIPT_DIR / "results" / "grasp_param_sweep.json"


def run_case(
    mujoco,
    xml_path: Path,
    gap: float,
    z_bias: float,
    force: float,
    grip_open: float,
    lift_dz: float,
    close_mode: str,
    close_target: float,
    lift_only: bool = False,
) -> dict:
    os.chdir(xml_path.parent)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    data.qpos[:6] = eg.HOME
    data.ctrl[:6] = eg.HOME
    mujoco.mj_forward(model, data)
    eg.settle(mujoco, model, data)

    fixed = model.site("fixed_pad").id
    gripper = model.body("gripper").id
    target_gid = model.geom("target").id
    target_joint = model.joint("target_free").id
    target_qadr = int(model.jnt_qposadr[target_joint])
    start_z = float(data.qpos[target_qadr + 2])
    center = data.geom_xpos[target_gid].copy()

    best = None
    for jaw in (
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, -1.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([-1.0, 0.0, 0.0]),
    ):
        half = eg.target_half_along(model, data, mujoco, jaw)
        engage = center - jaw * (half + gap)
        engage[2] = max(eg.PLAT_TOP + 0.004, center[2] + z_bias)
        approach = engage + np.array([0.0, 0.0, eg.APPROACH_DZ])
        q_pre, pre_err, pre_rot = eg.ik_site(mujoco, model, data, fixed, gripper, approach, jaw, grip_open, eg.HOME)
        q_grasp, grasp_err, grasp_rot = eg.ik_site(mujoco, model, data, fixed, gripper, engage, jaw, grip_open, q_pre)
        score = pre_err + grasp_err + 0.02 * (pre_rot + grasp_rot)
        option = (score, jaw, engage, q_pre, q_grasp, pre_err, grasp_err)
        if best is None or score < best[0]:
            best = option

    _, jaw, engage, q_pre, q_grasp, pre_err, grasp_err = best
    if pre_err > 0.055 or grasp_err > 0.040:
        return {
            "success": False,
            "reason": "ik_failed",
            "gap": gap,
            "z_bias": z_bias,
            "force": force,
            "grip_open": grip_open,
            "lift_dz": lift_dz,
            "pre_err": pre_err,
            "grasp_err": grasp_err,
        }

    pin = (target_qadr, data.qpos[target_qadr:target_qadr + 3].copy())
    eg.move_to(mujoco, model, data, q_pre, pin=pin)
    eg.settle(mujoco, model, data, 80, pin=pin)
    eg.move_to(mujoco, model, data, q_grasp, pin=pin)
    eg.settle(mujoco, model, data, 120, pin=pin)

    gact = model.actuator("gripper").id
    gain0 = float(model.actuator_gainprm[gact][0])
    bias1 = float(model.actuator_biasprm[gact][1])
    try:
        if close_mode == "force":
            model.actuator_gainprm[gact][0] = 0.0
            model.actuator_biasprm[gact][1] = 0.0
            eg.settle(mujoco, model, data, 500, force_close=force)
        else:
            data.ctrl[5] = close_target
            eg.settle(mujoco, model, data, 500)
        contacts = eg.target_finger_contact_count(model, data)
        seed = data.qpos[:6].copy()
        for dz in (0.03, lift_dz * 0.55, lift_dz):
            q_lift, _, _ = eg.ik_site(
                mujoco,
                model,
                data,
                fixed,
                gripper,
                engage + np.array([0.0, 0.0, dz]),
                jaw,
                float(data.qpos[5]),
                seed,
            )
            if close_mode == "force":
                eg.move_to(mujoco, model, data, q_lift, stepscale=eg.LIFT_STEP, force_close=force)
            else:
                q_lift[5] = close_target
                eg.move_to(mujoco, model, data, q_lift, stepscale=eg.LIFT_STEP)
                data.ctrl[5] = close_target
            seed = q_lift
        lifted_z = float(data.qpos[target_qadr + 2])
        min_z = lifted_z
        if not lift_only:
            for _ in range(300):
                if close_mode == "force":
                    eg.settle(mujoco, model, data, 1, force_close=force)
                else:
                    data.ctrl[5] = close_target
                    eg.settle(mujoco, model, data, 1)
                min_z = min(min_z, float(data.qpos[target_qadr + 2]))
        final_z = float(data.qpos[target_qadr + 2])
    finally:
        model.actuator_gainprm[gact][0] = gain0
        model.actuator_biasprm[gact][1] = bias1
        data.qfrc_applied[:] = 0.0

    return {
        "success": min_z > start_z + 0.04,
        "reason": "stable_lift" if min_z > start_z + 0.04 else "not_lifted",
        "gap": gap,
        "z_bias": z_bias,
        "force": force,
        "close_mode": close_mode,
        "close_target": close_target,
        "grip_open": grip_open,
        "lift_dz": lift_dz,
        "contacts": contacts,
        "start_z": start_z,
        "lifted_z": lifted_z,
        "min_z": min_z,
        "final_z": final_z,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", choices=sorted(eg.SHAPES), default="box")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--lift-only", action="store_true")
    parser.add_argument("--close-mode", choices=("force", "servo"), default="servo")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()

    mujoco = bridge.require_mujoco()
    xml_path = eg.make_shape_xml(args.shape, eg.SHAPES[args.shape], SCRIPT_DIR / "model")

    cases = []
    for gap in (-0.006, -0.003, 0.0, 0.002, 0.005, 0.008):
        for z_bias in (-0.014, -0.010, -0.006, 0.0, 0.004, 0.008, 0.012):
            for force in (-6.0, -10.0, -14.0, -20.0):
                for grip_open in (0.45, 0.60, 0.80):
                    for close_target in (-0.10, -0.16, -0.22):
                        cases.append((gap, z_bias, force, grip_open, 0.14, args.close_mode, close_target))
    if args.limit:
        cases = cases[:args.limit]

    rows = []
    for idx, params in enumerate(cases, 1):
        row = run_case(mujoco, xml_path, *params, lift_only=args.lift_only)
        rows.append(row)
        print(
            f"{idx:03d}/{len(cases)} success={row['success']} "
            f"gap={row['gap']} z={row['z_bias']} mode={row['close_mode']} "
            f"force={row['force']} close={row['close_target']} open={row['grip_open']} "
            f"contacts={row.get('contacts')} "
            f"lift={row.get('lifted_z')}"
        )
        if row["success"]:
            break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
