"""Diagnose RGB-D OBB orientation against MuJoCo truth for evaluation only."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

import config as cfg
import evaluate_grasp_shapes as eval_shapes
import graspnet_from_mujoco as bridge


SCRIPT_DIR = Path(__file__).resolve().parent


def wrap_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def axis_yaw(axis: np.ndarray) -> float:
    axis = np.asarray(axis, dtype=float)
    return float(np.arctan2(axis[1], axis[0]))


def unsigned_axis_error(est: float, truth: float) -> float:
    # OBB axes have a 180 degree sign ambiguity.
    return float(abs((est - truth + np.pi / 2.0) % np.pi - np.pi / 2.0))


def geom_yaw(mujoco, model, data) -> float:
    gid = model.geom("target").id
    rot = data.geom_xmat[gid].reshape(3, 3)
    return axis_yaw(rot[:, 0])


def xy_anisotropy(spec: dict[str, object]) -> float:
    values = [float(value) for value in str(spec["size"]).split()]
    typ = str(spec["type"])
    if typ == "box" and len(values) >= 2:
        return max(values[0], values[1]) / max(min(values[0], values[1]), 1e-9)
    if typ == "ellipsoid" and len(values) >= 2:
        return max(values[0], values[1]) / max(min(values[0], values[1]), 1e-9)
    return 1.0


def pca_xy(points: np.ndarray) -> dict[str, object]:
    pts = np.asarray(points, dtype=float)
    xy = pts[:, :2]
    anchor = np.median(xy, axis=0)
    if len(pts) < 3:
        return {
            "ok": False,
            "yaw": None,
            "eigen_ratio": None,
            "eigenvalues": None,
            "raw_extent": None,
        }
    cov = np.cov((xy - anchor).T)
    if not np.all(np.isfinite(cov)):
        return {
            "ok": False,
            "yaw": None,
            "eigen_ratio": None,
            "eigenvalues": None,
            "raw_extent": None,
        }
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    if np.linalg.det(vecs) < 0:
        vecs[:, 1] *= -1.0
    local = (xy - anchor) @ vecs
    extent = np.percentile(local, 95, axis=0) - np.percentile(local, 5, axis=0)
    return {
        "ok": True,
        "yaw": axis_yaw(np.array([vecs[0, 0], vecs[1, 0], 0.0])),
        "eigen_ratio": float(vals[0] / max(vals[1], 1e-12)),
        "eigenvalues": vals.tolist(),
        "raw_extent": extent.tolist(),
    }


def diagnose_cause(shape: str, anisotropy: float, pca_ratio: float | None, error_deg: float | None) -> str:
    if anisotropy < 1.12:
        return "shape_xy_symmetric_yaw_unobservable"
    if pca_ratio is None:
        return "too_few_or_invalid_points"
    if pca_ratio < 1.25:
        return "visible_cloud_nearly_isotropic_pca_axis_unstable"
    if error_deg is not None and error_deg > 25.0:
        return "visible_surfaces_bias_pca_or_partial_occlusion"
    return "orientation_estimate_consistent"


def make_xml(shape: str, yaw_deg: float, seed: int) -> Path:
    class Args:
        randomize_target_pose = False
        randomize_physics = False
        target_x_range = cfg.RANDOM_TARGET_X_RANGE
        target_y_range = cfg.RANDOM_TARGET_Y_RANGE
        target_yaw_deg_range = cfg.RANDOM_TARGET_YAW_DEG_RANGE
        target_mass_range = cfg.RANDOM_TARGET_MASS_RANGE
        target_friction_slide_range = cfg.RANDOM_TARGET_FRICTION_SLIDE_RANGE
        target_friction_torsion_range = cfg.RANDOM_TARGET_FRICTION_TORSION_RANGE
        target_friction_roll_range = cfg.RANDOM_TARGET_FRICTION_ROLL_RANGE

    spec = eval_shapes.SHAPES[shape]
    setup = eval_shapes.default_trial_setup(spec)
    setup.update(
        {
            "target_x": 0.30,
            "target_y": 0.0,
            "target_yaw": float(np.deg2rad(yaw_deg)),
            "target_yaw_deg": float(yaw_deg),
        }
    )
    return eval_shapes.make_shape_xml(
        shape,
        spec,
        SCRIPT_DIR / "model",
        trial_setup=setup,
        xml_stem=f"obb_diag_{shape}_{seed}",
    )


def run_diagnostic(args) -> dict[str, object]:
    mujoco = bridge.require_mujoco()
    xml = make_xml(args.shape, args.yaw_deg, args.seed)
    old_cwd = Path.cwd()
    try:
        os.chdir(xml.parent)
        model = mujoco.MjModel.from_xml_path(str(xml))
        data = mujoco.MjData(model)
    finally:
        os.chdir(old_cwd)

    data.qpos[:6] = eval_shapes.HOME
    data.ctrl[:6] = eval_shapes.HOME
    mujoco.mj_forward(model, data)
    eval_shapes.settle(mujoco, model, data, steps=300)

    renderer = bridge.WristRgbdRenderer(mujoco, model)
    all_points = []
    all_colors = []
    rows = []
    true_yaw = geom_yaw(mujoco, model, data)
    shape_anisotropy = xy_anisotropy(eval_shapes.SHAPES[args.shape])
    try:
        for index, (view_name, q) in enumerate(bridge.observation_qposes(model)):
            if args.scan_mode == "snapshot":
                qpos0 = data.qpos.copy()
                qvel0 = data.qvel.copy()
                ctrl0 = data.ctrl.copy()
                data.qpos[:6] = q
                data.ctrl[:6] = q
                data.qvel[:] = 0.0
                mujoco.mj_forward(model, data)
            elif index == 0:
                data.qpos[:6] = q
                data.ctrl[:6] = q
                mujoco.mj_forward(model, data)
                eval_shapes.settle(mujoco, model, data, steps=max(args.observe_steps // 2, 1))
            else:
                eval_shapes.move_to(mujoco, model, data, q)
                eval_shapes.settle(mujoco, model, data, steps=max(args.observe_steps // 3, 1))

            out = bridge.rgbd_target_point_cloud(mujoco, model, data, renderer=renderer)
            pts = np.asarray(out["points"], dtype=np.float64)
            colors = np.asarray(out["colors"], dtype=np.float64)
            if len(pts):
                all_points.append(pts)
                all_colors.append(colors)
            fused = np.vstack(all_points) if all_points else np.empty((0, 3), dtype=float)
            overlay = eval_shapes.target_overlay_from_points(fused)
            pca = pca_xy(fused)
            if overlay is not None:
                axes = np.asarray(overlay["box_axes"], dtype=float).reshape(3, 3)
                obb_yaw = axis_yaw(axes[:, 0])
                error = unsigned_axis_error(obb_yaw, true_yaw)
                half = np.asarray(overlay["box_half"], dtype=float)
            else:
                obb_yaw = None
                error = None
                half = None
            error_deg = None if error is None else float(np.rad2deg(error))
            rows.append(
                {
                    "view_index": index + 1,
                    "view": view_name,
                    "view_points": int(len(pts)),
                    "fused_points": int(len(fused)),
                    "true_yaw_deg": float(np.rad2deg(true_yaw)),
                    "obb_yaw_deg": None if obb_yaw is None else float(np.rad2deg(obb_yaw)),
                    "axis_error_deg": error_deg,
                    "pca_yaw_deg": None if pca["yaw"] is None else float(np.rad2deg(float(pca["yaw"]))),
                    "pca_eigen_ratio": pca["eigen_ratio"],
                    "pca_eigenvalues": pca["eigenvalues"],
                    "pca_raw_extent": pca["raw_extent"],
                    "obb_half": None if half is None else half.tolist(),
                    "cause": diagnose_cause(args.shape, shape_anisotropy, pca["eigen_ratio"], error_deg),
                }
            )
            if args.scan_mode == "snapshot":
                data.qpos[:] = qpos0
                data.qvel[:] = qvel0
                data.ctrl[:] = ctrl0
                mujoco.mj_forward(model, data)
    finally:
        renderer.close()

    payload = {
        "shape": args.shape,
        "yaw_deg": float(args.yaw_deg),
        "scan_mode": args.scan_mode,
        "shape_xy_anisotropy": shape_anisotropy,
        "xml": str(xml),
        "rows": rows,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", choices=sorted(eval_shapes.SHAPES), default="wide_box")
    parser.add_argument("--yaw-deg", type=float, default=35.0)
    parser.add_argument("--scan-mode", choices=("active", "snapshot"), default="active")
    parser.add_argument("--observe-steps", type=int, default=220)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, default=SCRIPT_DIR / "results" / "obb_orientation_diagnostic.json")
    args = parser.parse_args()
    args.output = args.output.resolve() if args.output is not None else None
    payload = run_diagnostic(args)
    print(f"shape={payload['shape']} yaw={payload['yaw_deg']} mode={payload['scan_mode']} anisotropy={payload['shape_xy_anisotropy']:.3f}")
    for row in payload["rows"]:
        print(
            f"[{row['view_index']}] {row['view']} points={row['view_points']} fused={row['fused_points']} "
            f"true={row['true_yaw_deg']:.2f} obb={row['obb_yaw_deg']} err={row['axis_error_deg']} "
            f"ratio={row['pca_eigen_ratio']} cause={row['cause']}"
        )
    if args.output is not None:
        print(f"saved={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
