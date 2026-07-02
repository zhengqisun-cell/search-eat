"""Evaluate GraspNet candidates on the 07 SO-101 arm with simple target shapes."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

import config as cfg
import graspnet_from_mujoco as bridge


SCRIPT_DIR = Path(__file__).resolve().parent
BASE_XML = SCRIPT_DIR / "model" / "grasp_scene.xml"
RESULTS_DIR = SCRIPT_DIR / "results"
PLAT_TOP = cfg.PLAT_TOP
HOME = np.array(cfg.HOME, dtype=float)
GRIP_OPEN = cfg.GRIP_OPEN
GFC = cfg.GFC
CLOSE_STEPS = cfg.CLOSE_STEPS
APPROACH_DZ = cfg.APPROACH_DZ
GRASP_GAP = cfg.GRASP_GAP
GRASP_Z_BIAS = cfg.GRASP_Z_BIAS
MOVE_STEP = cfg.MOVE_STEP
LIFT_STEP = cfg.LIFT_STEP
SOFT_GRIP_MARGIN = 0.0006
SOFT_GRIP_GAP = 0.0001
SOFT_GRIP_SOLREF = "0.006 1"
SOFT_GRIP_SOLIMP = "0.94 0.995 0.0005"


SHAPES = {
    "box": {"type": "box", "size": "0.012 0.012 0.0125", "half_z": 0.0125},
    "wide_box": {"type": "box", "size": "0.020 0.014 0.010", "half_z": 0.010},
    "tall_box": {"type": "box", "size": "0.010 0.010 0.025", "half_z": 0.025},
    "cylinder": {"type": "cylinder", "size": "0.014 0.018", "half_z": 0.018},
    "sphere": {"type": "sphere", "size": "0.016", "half_z": 0.016},
    "spindle": {"type": "ellipsoid", "size": "0.010 0.010 0.030", "half_z": 0.030},
    "flat_ellipsoid": {"type": "ellipsoid", "size": "0.022 0.014 0.010", "half_z": 0.010},
    "capsule": {"type": "capsule", "size": "0.010 0.020", "half_z": 0.030},
    "thin_cylinder": {"type": "cylinder", "size": "0.009 0.026", "half_z": 0.026},
}


@dataclass
class PerceivedTarget:
    mode: str
    target_cloud: object
    target_points: np.ndarray
    scene_cloud: object | None
    center: np.ndarray | None
    top: float | None
    bottom: float | None
    extent: list[float] | None
    visible_point_count: int
    rgb: np.ndarray | None = None
    mask: np.ndarray | None = None


@dataclass
class CandidateRank:
    index: int
    pose: np.ndarray
    jaw: np.ndarray
    engage: np.ndarray
    gripper_rot: np.ndarray | None
    approach: np.ndarray | None
    binormal: np.ndarray | None
    pose_mode: str
    score: float
    base_score: float
    center_penalty: float
    z_penalty: float
    pad_proxy_contacts_fixed: int
    pad_proxy_contacts_moving: int
    pad_proxy_min_dist_fixed: float
    pad_proxy_min_dist_moving: float
    pad_proxy_penalty: float
    pad_proxy_entry_penalty: float
    pad_proxy_column_like: bool
    path_proxy_hits: int
    path_proxy_min_dist: float
    path_proxy_penalty: float
    center_distance: float
    center_distance_norm: float
    feasible: bool
    pre_err: float
    pre_rot: float
    grasp_err: float
    grasp_rot: float
    micro_inward_offset: float = 0.0
    micro_z_offset: float = 0.0


def runtime_params() -> dict[str, float | int]:
    return {
        "gfc": GFC,
        "grip_open": GRIP_OPEN,
        "close_steps": CLOSE_STEPS,
        "grasp_gap": GRASP_GAP,
        "grasp_z_bias": GRASP_Z_BIAS,
        "move_step": MOVE_STEP,
        "lift_step": LIFT_STEP,
    }


def apply_runtime_params(args) -> None:
    global GFC, GRIP_OPEN, CLOSE_STEPS, GRASP_GAP, GRASP_Z_BIAS, MOVE_STEP, LIFT_STEP

    GFC = float(args.gfc)
    GRIP_OPEN = float(args.grip_open)
    CLOSE_STEPS = int(args.close_steps)
    GRASP_GAP = float(args.grasp_gap)
    GRASP_Z_BIAS = float(args.grasp_z_bias)
    MOVE_STEP = float(args.move_step)
    LIFT_STEP = float(args.lift_step)


DEFAULT_TARGET_MASS = 0.015
DEFAULT_TARGET_FRICTION = (20.0, 0.5, 0.01)


def apply_target_position_preset(args) -> None:
    preset = getattr(args, "target_position_preset", "none")
    if preset == "none":
        return
    y_by_preset = {
        "center": 0.0,
        "left-edge": 0.135,
        "right-edge": -0.135,
    }
    y = float(y_by_preset[preset])
    args.randomize_target_pose = True
    args.target_x_range = (0.30, 0.30)
    args.target_y_range = (y, y)


def _yaw_quat_wxyz(yaw: float) -> tuple[float, float, float, float]:
    qx, qy, qz, qw = R.from_euler("z", yaw).as_quat()
    return float(qw), float(qx), float(qy), float(qz)


def default_trial_setup(spec: dict[str, object]) -> dict[str, object]:
    return {
        "target_x": 0.30,
        "target_y": 0.0,
        "target_z": PLAT_TOP + float(spec["half_z"]),
        "target_yaw": 0.0,
        "target_mass": DEFAULT_TARGET_MASS,
        "target_friction": list(DEFAULT_TARGET_FRICTION),
        "randomized_pose": False,
        "randomized_physics": False,
    }


def sample_trial_setup(args, spec: dict[str, object], rng: np.random.Generator) -> dict[str, object]:
    setup = default_trial_setup(spec)
    if args.randomize_target_pose:
        yaw_deg = float(rng.uniform(float(args.target_yaw_deg_range[0]), float(args.target_yaw_deg_range[1])))
        setup.update(
            {
                "target_x": float(rng.uniform(float(args.target_x_range[0]), float(args.target_x_range[1]))),
                "target_y": float(rng.uniform(float(args.target_y_range[0]), float(args.target_y_range[1]))),
                "target_yaw": float(np.deg2rad(yaw_deg)),
                "target_yaw_deg": yaw_deg,
                "randomized_pose": True,
            }
        )
    else:
        setup["target_yaw_deg"] = 0.0

    if args.randomize_physics:
        setup.update(
            {
                "target_mass": float(rng.uniform(float(args.target_mass_range[0]), float(args.target_mass_range[1]))),
                "target_friction": [
                    float(rng.uniform(float(args.target_friction_slide_range[0]), float(args.target_friction_slide_range[1]))),
                    float(rng.uniform(float(args.target_friction_torsion_range[0]), float(args.target_friction_torsion_range[1]))),
                    float(rng.uniform(float(args.target_friction_roll_range[0]), float(args.target_friction_roll_range[1]))),
                ],
                "randomized_physics": True,
            }
        )

    return setup


def make_shape_xml(
    shape_name: str,
    spec: dict[str, object],
    out_dir: Path,
    soft_grip_contact: bool = False,
    trial_setup: dict[str, object] | None = None,
    xml_stem: str | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(BASE_XML)
    root = tree.getroot()
    include = root.find("include")
    if include is not None:
        include.set("file", "so101_new_calib.xml")
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("worldbody not found")

    for body in list(worldbody.findall("body")):
        if body.get("name") in {"obst_a", "obst_b", "obst_c"}:
            worldbody.remove(body)

    target_body = worldbody.find("./body[@name='target_body']")
    if target_body is None:
        raise RuntimeError("target_body not found")
    setup = default_trial_setup(spec)
    if trial_setup is not None:
        setup.update(trial_setup)
    target_body.set(
        "pos",
        f"{float(setup['target_x']):.6f} {float(setup['target_y']):.6f} {float(setup['target_z']):.6f}",
    )
    yaw = float(setup.get("target_yaw", 0.0))
    if abs(yaw) > 1e-12:
        qw, qx, qy, qz = _yaw_quat_wxyz(yaw)
        target_body.set("quat", f"{qw:.9f} {qx:.9f} {qy:.9f} {qz:.9f}")
    else:
        target_body.attrib.pop("quat", None)

    target_geom = target_body.find("./geom[@name='target']")
    if target_geom is None:
        raise RuntimeError("target geom not found")
    target_geom.set("type", str(spec["type"]))
    target_geom.set("size", str(spec["size"]))
    target_geom.set("mass", f"{float(setup['target_mass']):.6f}")
    target_friction = [float(value) for value in setup["target_friction"]]
    target_geom.set("friction", " ".join(f"{value:.6f}" for value in target_friction))
    target_geom.set("condim", "6")

    if soft_grip_contact:
        contact = root.find("contact")
        if contact is None:
            contact = ET.SubElement(root, "contact")
        for old_pair in list(contact.findall("pair")):
            if old_pair.get("geom1") == "target" and old_pair.get("geom2") in {"fixed_pad_col", "moving_pad_col"}:
                contact.remove(old_pair)
        for pad_name in ("fixed_pad_col", "moving_pad_col"):
            ET.SubElement(
                contact,
                "pair",
                {
                    "geom1": "target",
                    "geom2": pad_name,
                    "condim": "6",
                    "margin": f"{SOFT_GRIP_MARGIN:.6f}",
                    "gap": f"{SOFT_GRIP_GAP:.6f}",
                    "solref": SOFT_GRIP_SOLREF,
                    "solimp": SOFT_GRIP_SOLIMP,
                },
            )

    xml_path = out_dir / f"generated_{xml_stem or shape_name}.xml"
    tree.write(xml_path, encoding="unicode")
    return xml_path


def ik_tcp(mujoco, model, data, tcp_id, gripper_body_id, pos, jaw_axis, grip, seed, iters=700, lam=0.06):
    q = np.asarray(seed, dtype=float).copy()
    q[5] = grip
    data.qpos[:6] = q
    for _ in range(iters):
        mujoco.mj_forward(model, data)
        ep = np.asarray(pos) - data.site_xpos[tcp_id]
        body_rot = data.xmat[gripper_body_id].reshape(3, 3)
        eo = np.cross(body_rot[:, 0], jaw_axis)
        jp = np.zeros((3, model.nv))
        jr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jp, jr, tcp_id)
        mujoco.mj_jacBody(model, data, None, jr, gripper_body_id)
        J = np.vstack([jp[:, :6], 0.65 * jr[:, :6]])
        e = np.concatenate([ep, 0.65 * eo])
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
        q[:6] = np.clip(q[:6] + dq, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
        q[5] = grip
        data.qpos[:6] = q
        if np.linalg.norm(ep) < 0.004 and np.linalg.norm(eo) < 0.04:
            break
    mujoco.mj_forward(model, data)
    pos_err = float(np.linalg.norm(np.asarray(pos) - data.site_xpos[tcp_id]))
    rot_err = float(np.linalg.norm(np.cross(data.xmat[gripper_body_id].reshape(3, 3)[:, 0], jaw_axis)))
    return q.copy(), pos_err, rot_err


def visual_finger_geom(model, mesh_name: str) -> int:
    for geom_id in range(model.ngeom):
        mesh_id = model.geom_dataid[geom_id]
        if mesh_id >= 0 and model.mesh(mesh_id).name == mesh_name and model.geom_group[geom_id] == 2:
            return geom_id
    raise RuntimeError(f"visual finger mesh not found: {mesh_name}")


def finger_tip(model, data, geom_id: int) -> np.ndarray:
    mesh_id = model.geom_dataid[geom_id]
    verts = model.mesh_vert[model.mesh_vertadr[mesh_id]:model.mesh_vertadr[mesh_id] + model.mesh_vertnum[mesh_id]]
    world = verts @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]
    return world[world[:, 2] < np.percentile(world[:, 2], 20)].mean(axis=0)


def ik_fixed_tip(
    mujoco,
    model,
    data,
    fixed_geom_id: int,
    gripper_body_id: int,
    pos: np.ndarray,
    jaw_axis: np.ndarray,
    grip: float,
    seed: np.ndarray,
    iters: int = 900,
    lam: float = 0.06,
):
    q = np.asarray(seed, dtype=float).copy()
    q[5] = grip
    data.qpos[:6] = q
    for _ in range(iters):
        mujoco.mj_forward(model, data)
        tip = finger_tip(model, data, fixed_geom_id)
        ep = np.asarray(pos) - tip
        body_rot = data.xmat[gripper_body_id].reshape(3, 3)
        eo = np.cross(body_rot[:, 0], jaw_axis)
        jp = np.zeros((3, model.nv))
        jr = np.zeros((3, model.nv))
        mujoco.mj_jac(model, data, jp, None, tip, gripper_body_id)
        mujoco.mj_jacBody(model, data, None, jr, gripper_body_id)
        J = np.vstack([jp[:, :6], 0.70 * jr[:, :6]])
        e = np.concatenate([ep, 0.70 * eo])
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
        q[:6] = np.clip(q[:6] + dq, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
        q[5] = grip
        data.qpos[:6] = q
        if np.linalg.norm(ep) < 0.004 and np.linalg.norm(eo) < 0.04:
            break
    mujoco.mj_forward(model, data)
    tip = finger_tip(model, data, fixed_geom_id)
    pos_err = float(np.linalg.norm(np.asarray(pos) - tip))
    rot_err = float(np.linalg.norm(np.cross(data.xmat[gripper_body_id].reshape(3, 3)[:, 0], jaw_axis)))
    return q.copy(), pos_err, rot_err


def ik_site(
    mujoco,
    model,
    data,
    site_id: int,
    gripper_body_id: int,
    pos: np.ndarray,
    jaw_axis: np.ndarray,
    grip: float,
    seed: np.ndarray,
    iters: int = 900,
    lam: float = 0.06,
):
    qpos0 = data.qpos.copy()
    qvel0 = data.qvel.copy()
    q = np.asarray(seed, dtype=float).copy()
    q[5] = grip
    try:
        q[5] = grip
        data.qpos[:6] = q
        for _ in range(iters):
            mujoco.mj_forward(model, data)
            ep = np.asarray(pos) - data.site_xpos[site_id]
            body_rot = data.xmat[gripper_body_id].reshape(3, 3)
            eo = np.cross(body_rot[:, 0], jaw_axis)
            jp = np.zeros((3, model.nv))
            jr = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, data, jp, None, site_id)
            mujoco.mj_jacBody(model, data, None, jr, gripper_body_id)
            J = np.vstack([jp[:, :6], 0.70 * jr[:, :6]])
            e = np.concatenate([ep, 0.70 * eo])
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            q[:6] = np.clip(q[:6] + dq, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
            q[5] = grip
            data.qpos[:6] = q
            if np.linalg.norm(ep) < 0.004 and np.linalg.norm(eo) < 0.04:
                break
        mujoco.mj_forward(model, data)
        pos_err = float(np.linalg.norm(np.asarray(pos) - data.site_xpos[site_id]))
        rot_err = float(np.linalg.norm(np.cross(data.xmat[gripper_body_id].reshape(3, 3)[:, 0], jaw_axis)))
    finally:
        data.qpos[:] = qpos0
        data.qvel[:] = qvel0
        mujoco.mj_forward(model, data)
    return q.copy(), pos_err, rot_err


def _rotation_error(current: np.ndarray, desired: np.ndarray) -> np.ndarray:
    current = np.asarray(current, dtype=float).reshape(3, 3)
    desired = np.asarray(desired, dtype=float).reshape(3, 3)
    return 0.5 * (
        np.cross(current[:, 0], desired[:, 0])
        + np.cross(current[:, 1], desired[:, 1])
        + np.cross(current[:, 2], desired[:, 2])
    )


def ik_site_pose(
    mujoco,
    model,
    data,
    site_id: int,
    gripper_body_id: int,
    pos: np.ndarray,
    desired_rot: np.ndarray,
    grip: float,
    seed: np.ndarray,
    iters: int = 1000,
    lam: float = 0.07,
):
    qpos0 = data.qpos.copy()
    qvel0 = data.qvel.copy()
    q = np.asarray(seed, dtype=float).copy()
    q[5] = grip
    desired_rot = np.asarray(desired_rot, dtype=float).reshape(3, 3)
    weight = float(cfg.FULL_POSE_ORIENTATION_WEIGHT)
    try:
        data.qpos[:6] = q
        for _ in range(iters):
            mujoco.mj_forward(model, data)
            ep = np.asarray(pos, dtype=float) - data.site_xpos[site_id]
            body_rot = data.xmat[gripper_body_id].reshape(3, 3)
            eo = _rotation_error(body_rot, desired_rot)
            jp = np.zeros((3, model.nv))
            jr = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, data, jp, None, site_id)
            mujoco.mj_jacBody(model, data, None, jr, gripper_body_id)
            J = np.vstack([jp[:, :6], weight * jr[:, :6]])
            e = np.concatenate([ep, weight * eo])
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            q[:6] = np.clip(q[:6] + dq, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
            q[5] = grip
            data.qpos[:6] = q
            if np.linalg.norm(ep) < 0.004 and np.linalg.norm(eo) < 0.05:
                break
        mujoco.mj_forward(model, data)
        pos_err = float(np.linalg.norm(np.asarray(pos, dtype=float) - data.site_xpos[site_id]))
        rot_err = float(np.linalg.norm(_rotation_error(data.xmat[gripper_body_id].reshape(3, 3), desired_rot)))
    finally:
        data.qpos[:] = qpos0
        data.qvel[:] = qvel0
        mujoco.mj_forward(model, data)
    return q.copy(), pos_err, rot_err


def target_half_along(model, data, mujoco, jaw_axis: np.ndarray) -> float:
    gid = model.geom("target").id
    size = model.geom_size[gid]
    geom_type = model.geom_type[gid]
    if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(size[0])
    if geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
        # Cylinder axis is local z. The radial extent dominates a horizontal pinch.
        return float(size[0])
    if geom_type == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        rot = data.geom_xmat[gid].reshape(3, 3)
        local_axis = rot.T @ jaw_axis
        return float(np.sqrt(np.sum((local_axis * size) ** 2)))
    if geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
        rot = data.geom_xmat[gid].reshape(3, 3)
        local_axis = rot.T @ jaw_axis
        return float(size[0] + abs(local_axis[2]) * size[1])
    if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
        rot = data.geom_xmat[gid].reshape(3, 3)
        return float(np.sum(np.abs(rot.T @ jaw_axis) * size))
    return 0.014


def _clamp_projection(point: np.ndarray, axis: np.ndarray, lo: float, hi: float, margin: float) -> np.ndarray:
    value = float(point @ axis)
    clipped = float(np.clip(value, lo - margin, hi + margin))
    return point + axis * (clipped - value)


def target_extent_from_cloud(
    points: np.ndarray,
    jaw_axis: np.ndarray,
    candidate_center: np.ndarray | None = None,
) -> dict[str, float | list[float]]:
    if len(points) < 3:
        raise ValueError("target point cloud is too small")
    jaw = np.asarray(jaw_axis, dtype=float)
    jaw = jaw / (np.linalg.norm(jaw) + 1e-9)
    pts = np.asarray(points, dtype=float)
    proj = pts @ jaw
    lo, hi = np.percentile(proj, [5, 95])
    zlo, zhi = np.percentile(pts[:, 2], [5, 95])
    center = np.median(pts, axis=0)
    center = center + jaw * (((lo + hi) / 2.0) - float(center @ jaw))
    visible_half = float((hi - lo) / 2.0)
    if candidate_center is not None and cfg.GRASPNET_CENTER_GUIDES_EXECUTION:
        cand = np.asarray(candidate_center, dtype=float).copy()
        cand[2] = float(np.clip(cand[2], zlo - float(cfg.GRASPNET_CENTER_Z_MARGIN), zhi + float(cfg.GRASPNET_CENTER_Z_MARGIN)))
        side = np.array([-jaw[1], jaw[0], 0.0], dtype=float)
        side_norm = float(np.linalg.norm(side))
        if side_norm > 1e-6:
            side /= side_norm
            side_lo, side_hi = np.percentile(pts @ side, [5, 95])
            cand = _clamp_projection(cand, side, float(side_lo), float(side_hi), float(cfg.GRASPNET_CENTER_SIDE_MARGIN))
        center = cand + jaw * (((lo + hi) / 2.0) - float(cand @ jaw))
    volume = target_overlay_from_points(pts) if cfg.TARGET_VOLUME_GUIDES_EXECUTION else None
    if volume is not None:
        box_center = np.asarray(volume["box_center"], dtype=float)
        box_axes = np.asarray(volume["box_axes"], dtype=float).reshape(3, 3)
        box_half = np.asarray(volume["box_half"], dtype=float)
        volume_half = float(np.sum(np.abs(box_axes.T @ jaw) * box_half))
        blend = float(np.clip(cfg.TARGET_VOLUME_CENTER_BLEND, 0.0, 1.0))
        center = (1.0 - blend) * box_center + blend * center
        half = max(volume_half, float(cfg.TARGET_CLOUD_MIN_HALF))
        zlo = float(box_center[2] - box_half[2])
        zhi = float(box_center[2] + box_half[2])
    elif cfg.TARGET_BOX_CONSERVATIVE_COMPLETION:
        half = max(
            visible_half * float(cfg.TARGET_CLOUD_HALF_SCALE) + float(cfg.TARGET_CLOUD_HALF_MARGIN),
            float(cfg.TARGET_CLOUD_MIN_HALF),
        )
    else:
        half = max(visible_half, 0.004)
    return {
        "center": center.tolist(),
        "half": float(half),
        "z_low": float(zlo),
        "z_high": float(zhi),
        "grasp_z": float(max(PLAT_TOP + 0.004, (zlo + zhi) / 2.0 + GRASP_Z_BIAS)),
    }


def side_approach_point(engage: np.ndarray, jaw_axis: np.ndarray) -> np.ndarray:
    jaw = np.asarray(jaw_axis, dtype=float)
    jaw = jaw / (np.linalg.norm(jaw) + 1e-9)
    return np.asarray(engage, dtype=float) + np.array([0.0, 0.0, APPROACH_DZ]) - jaw * float(cfg.SIDE_APPROACH_RETRACT)


def candidate_center_metrics(
    pose: np.ndarray,
    target_points: np.ndarray | None,
    target_center: np.ndarray | None = None,
) -> dict[str, float]:
    if target_points is not None and len(target_points) >= 3:
        pts = np.asarray(target_points, dtype=float)
        volume = target_overlay_from_points(pts) if cfg.TARGET_VOLUME_GUIDES_EXECUTION else None
        if volume is not None:
            center = np.asarray(volume["box_center"], dtype=float)
            extent = np.maximum(np.asarray(volume["extent"], dtype=float), 1e-6)
            half = np.asarray(volume["box_half"], dtype=float)
            zlo, zhi = float(center[2] - half[2]), float(center[2] + half[2])
        else:
            center = np.median(pts, axis=0)
            extent = np.maximum(np.percentile(pts, 95, axis=0) - np.percentile(pts, 5, axis=0), 1e-6)
            zlo, zhi = np.percentile(pts[:, 2], [5, 95])
    elif target_center is not None:
        center = np.asarray(target_center, dtype=float)
        extent = np.array([0.03, 0.03, 0.03], dtype=float)
        zlo, zhi = center[2] - 0.015, center[2] + 0.015
    else:
        return {
            "center_distance": 0.0,
            "center_distance_norm": 0.0,
            "center_penalty": 0.0,
            "z_penalty": 0.0,
        }

    point = np.asarray(pose, dtype=float)[:3]
    xy_scale = max(float(np.linalg.norm(extent[:2]) / 2.0), 0.008)
    center_distance = float(np.linalg.norm(point[:2] - center[:2]))
    center_norm = center_distance / xy_scale
    center_penalty = max(0.0, center_norm - cfg.CANDIDATE_CENTER_DEADZONE) ** 2

    z_center = float((zlo + zhi) / 2.0)
    z_scale = max(float((zhi - zlo) / 2.0), 0.008)
    z_norm = abs(float(point[2]) - z_center) / z_scale
    z_penalty = max(0.0, z_norm - cfg.CANDIDATE_Z_DEADZONE) ** 2
    return {
        "center_distance": center_distance,
        "center_distance_norm": float(center_norm),
        "center_penalty": float(center_penalty),
        "z_penalty": float(z_penalty),
    }


def _box_point_metrics(
    points: np.ndarray,
    center: np.ndarray,
    rot: np.ndarray,
    half_size: np.ndarray,
    margin: float,
) -> tuple[int, float]:
    if len(points) == 0:
        return 0, float("inf")
    local = (np.asarray(points, dtype=float) - center) @ rot
    outside = np.maximum(np.abs(local) - half_size, 0.0)
    distances = np.linalg.norm(outside, axis=1)
    expanded = np.all(np.abs(local) <= half_size + margin, axis=1)
    return int(np.count_nonzero(expanded)), float(np.min(distances))


def target_volume_proxy_points(points: np.ndarray | None) -> np.ndarray:
    if points is None or len(points) < 3:
        return np.empty((0, 3), dtype=float)
    pts = np.asarray(points, dtype=float)
    if not cfg.TARGET_VOLUME_GUIDES_EXECUTION:
        return pts
    volume = target_overlay_from_points(pts)
    if volume is None:
        return pts
    center = np.asarray(volume["box_center"], dtype=float)
    axes = np.asarray(volume["box_axes"], dtype=float).reshape(3, 3)
    half = np.asarray(volume["box_half"], dtype=float)
    samples = []
    grid = np.linspace(-1.0, 1.0, 4)
    for axis in range(3):
        for sign in (-1.0, 1.0):
            for u in grid:
                for v in grid:
                    local = np.zeros(3, dtype=float)
                    other = [idx for idx in range(3) if idx != axis]
                    local[axis] = sign * half[axis]
                    local[other[0]] = u * half[other[0]]
                    local[other[1]] = v * half[other[1]]
                    samples.append(center + axes @ local)
    if len(pts) > 400:
        rng = np.random.default_rng(0)
        pts = pts[rng.choice(len(pts), size=400, replace=False)]
    return np.vstack([pts, np.asarray(samples, dtype=float)])


def path_proxy_metrics(
    mujoco,
    model,
    data,
    q_target: np.ndarray,
    target_points: np.ndarray | None,
) -> dict[str, float | int]:
    if not cfg.PATH_PROXY_RANKING or target_points is None or len(target_points) < 3:
        return {"hits": 0, "min_dist": 1e6, "penalty": 0.0}
    proxy_points = target_volume_proxy_points(target_points)
    if len(proxy_points) == 0:
        return {"hits": 0, "min_dist": 1e6, "penalty": 0.0}

    qpos0 = data.qpos.copy()
    qvel0 = data.qvel.copy()
    q_start = data.ctrl[:6].copy()
    q_end = np.asarray(q_target, dtype=float)[:6]
    hits = 0
    min_dist = float("inf")
    try:
        sample_count = max(int(cfg.PATH_PROXY_SAMPLES), 2)
        for alpha in np.linspace(0.0, 1.0, sample_count + 1)[1:]:
            q = q_start + (q_end - q_start) * float(alpha)
            data.qpos[:6] = q
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            sample_hit = False
            for geom_name in cfg.PATH_PROXY_GEOMS:
                gid = model.geom(geom_name).id
                center = data.geom_xpos[gid].copy()
                rot = data.geom_xmat[gid].reshape(3, 3).copy()
                size = model.geom_size[gid].copy()
                contacts, dist = _box_point_metrics(proxy_points, center, rot, size, cfg.PATH_PROXY_MARGIN)
                min_dist = min(min_dist, dist)
                if contacts > 0:
                    sample_hit = True
            if sample_hit:
                hits += 1
    finally:
        data.qpos[:] = qpos0
        data.qvel[:] = qvel0
        mujoco.mj_forward(model, data)

    if not np.isfinite(min_dist):
        min_dist = 1e6
    near_term = max(0.0, float(cfg.PATH_PROXY_MARGIN) - min_dist)
    penalty = float(cfg.PATH_PROXY_HIT_PENALTY) * hits + float(cfg.PATH_PROXY_MIN_DIST_WEIGHT) * near_term
    return {"hits": int(hits), "min_dist": float(min_dist), "penalty": float(penalty)}


def _cloud_column_like(points: np.ndarray | None) -> bool:
    if points is None or len(points) < 3:
        return False
    pts = np.asarray(points, dtype=float)
    extent = np.maximum(np.percentile(pts, 95, axis=0) - np.percentile(pts, 5, axis=0), 1e-6)
    xy_min = float(min(extent[0], extent[1]))
    xy_max = float(max(extent[0], extent[1]))
    xy_mean = float((extent[0] + extent[1]) / 2.0)
    xy_ratio = xy_min / max(xy_max, 1e-6)
    z_ratio = float(extent[2] / max(xy_mean, 1e-6))
    return (
        xy_ratio >= cfg.PAD_PROXY_COLUMN_XY_RATIO_MIN
        and cfg.PAD_PROXY_COLUMN_Z_RATIO_MIN <= z_ratio <= cfg.PAD_PROXY_COLUMN_Z_RATIO_MAX
    )


def pad_proxy_metrics(
    mujoco,
    model,
    data,
    q_grasp: np.ndarray,
    target_points: np.ndarray | None,
    jaw_axis: np.ndarray,
) -> dict[str, float | int]:
    if not cfg.PAD_PROXY_RANKING or target_points is None or len(target_points) < 3:
        return {
            "fixed_contacts": 0,
            "moving_contacts": 0,
            "fixed_min_dist": 1e6,
            "moving_min_dist": 1e6,
            "penalty": 0.0,
            "entry_penalty": 0.0,
            "column_like": False,
        }

    qpos0 = data.qpos.copy()
    qvel0 = data.qvel.copy()
    try:
        q = np.asarray(q_grasp, dtype=float).copy()
        q[5] = float(model.jnt_range[model.joint("gripper").id, 0])
        data.qpos[:6] = q
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        results = {}
        for key, geom_name in (("fixed", "fixed_pad_col"), ("moving", "moving_pad_col")):
            gid = model.geom(geom_name).id
            center = data.geom_xpos[gid].copy()
            rot = data.geom_xmat[gid].reshape(3, 3).copy()
            size = data.model.geom_size[gid].copy() if hasattr(data, "model") else model.geom_size[gid].copy()
            contacts, min_dist = _box_point_metrics(
                np.asarray(target_points, dtype=float),
                center,
                rot,
                size,
                cfg.PAD_PROXY_MARGIN,
            )
            near_contacts, _ = _box_point_metrics(
                np.asarray(target_points, dtype=float),
                center,
                rot,
                size,
                cfg.PAD_PROXY_NEAR_MARGIN,
            )
            results[f"{key}_contacts"] = contacts
            results[f"{key}_near_contacts"] = near_contacts
            results[f"{key}_min_dist"] = min_dist
    finally:
        data.qpos[:] = qpos0
        data.qvel[:] = qvel0
        mujoco.mj_forward(model, data)

    fixed_contacts = int(results["fixed_contacts"])
    moving_contacts = int(results["moving_contacts"])
    fixed_near = int(results["fixed_near_contacts"])
    moving_near = int(results["moving_near_contacts"])
    has_fixed = fixed_contacts > 0 or float(results["fixed_min_dist"]) <= cfg.PAD_PROXY_NEAR_MARGIN
    has_moving = moving_contacts > 0 or float(results["moving_min_dist"]) <= cfg.PAD_PROXY_NEAR_MARGIN

    column_like = _cloud_column_like(target_points)
    if not has_fixed and not has_moving:
        penalty = cfg.PAD_PROXY_NO_CONTACT_PENALTY
    elif not has_fixed or not has_moving:
        penalty = cfg.PAD_PROXY_SINGLE_PAD_PENALTY
    else:
        balance = abs(fixed_near - moving_near) / max(fixed_near + moving_near, 1)
        penalty = cfg.PAD_PROXY_BALANCE_WEIGHT * balance

    min_pair_dist = max(0.0, min(float(results["fixed_min_dist"]), cfg.PAD_PROXY_NEAR_MARGIN)) + max(
        0.0, min(float(results["moving_min_dist"]), cfg.PAD_PROXY_NEAR_MARGIN)
    )
    penalty += cfg.PAD_PROXY_MIN_DIST_WEIGHT * min_pair_dist

    jaw = np.asarray(jaw_axis, dtype=float)
    jaw = jaw / (np.linalg.norm(jaw) + 1e-9)
    entry_penalty = cfg.PAD_PROXY_COLUMN_POSITIVE_JAW_Y_PENALTY if column_like and jaw[1] > 0.0 else 0.0
    penalty += entry_penalty

    return {
        "fixed_contacts": fixed_contacts,
        "moving_contacts": moving_contacts,
        "fixed_min_dist": float(results["fixed_min_dist"]),
        "moving_min_dist": float(results["moving_min_dist"]),
        "penalty": float(penalty),
        "entry_penalty": float(entry_penalty),
        "column_like": bool(column_like),
    }


def _micro_offsets() -> list[tuple[float, float]]:
    options = []
    for inward in cfg.MICRO_SEARCH_INWARD_OFFSETS:
        for z_offset in cfg.MICRO_SEARCH_Z_OFFSETS:
            options.append((float(inward), float(z_offset)))
    return options[: max(int(cfg.MICRO_SEARCH_MAX_OPTIONS), 1)]


def _contact_proxy_score(pad_proxy: dict[str, float | int]) -> float:
    fixed = int(pad_proxy["fixed_contacts"])
    moving = int(pad_proxy["moving_contacts"])
    fixed_min = float(pad_proxy["fixed_min_dist"])
    moving_min = float(pad_proxy["moving_min_dist"])
    has_fixed = fixed > 0 or fixed_min <= cfg.PAD_PROXY_NEAR_MARGIN
    has_moving = moving > 0 or moving_min <= cfg.PAD_PROXY_NEAR_MARGIN
    if not has_fixed and not has_moving:
        score = cfg.MICRO_SEARCH_NO_CONTACT_PENALTY
    elif not has_fixed or not has_moving:
        score = cfg.MICRO_SEARCH_SINGLE_PAD_PENALTY
    else:
        balance = abs(fixed - moving) / max(fixed + moving, 1)
        score = cfg.MICRO_SEARCH_BALANCE_WEIGHT * balance
    score += cfg.PAD_PROXY_MIN_DIST_WEIGHT * (
        min(fixed_min, cfg.PAD_PROXY_NEAR_MARGIN) + min(moving_min, cfg.PAD_PROXY_NEAR_MARGIN)
    )
    return float(score)


def plan_candidate_execution(
    mujoco,
    model,
    data,
    pose: np.ndarray,
    target_points: np.ndarray | None,
    perception_mode: str,
    jaw: np.ndarray,
    target_center: np.ndarray | None,
    micro_search: bool | None = None,
    pose_mode: str | None = None,
) -> dict[str, object] | None:
    fixed_site_id = model.site("fixed_pad").id
    gripper_body_id = model.body("gripper").id
    jaw = np.asarray(jaw, dtype=float)
    jaw = jaw / (np.linalg.norm(jaw) + 1e-9)
    pose_mode = str(pose_mode or cfg.POSE_MODE)
    gripper_rot = gripper_rot_for_pose_mode(pose, jaw, pose_mode)
    if pose_mode == "full_pose" and gripper_rot is None:
        return None
    axes = graspnet_pose_axes(pose)

    if perception_mode == "rgbd":
        if target_points is None or len(target_points) < 3:
            return None
        extent = target_extent_from_cloud(target_points, jaw, candidate_center=np.asarray(pose[:3], dtype=float))
        observed_center = np.asarray(extent["center"], dtype=float)
        half = float(extent["half"])
        base_engage = observed_center - jaw * (half + GRASP_GAP)
        if cfg.GRASPNET_POSE_GUIDES_ENGAGE_Z and cfg.GRASPNET_CENTER_GUIDES_EXECUTION:
            base_engage[2] = max(PLAT_TOP + 0.006, float(base_engage[2]))
        else:
            base_engage[2] = float(extent["grasp_z"])
        use_micro = cfg.EXECUTION_MICRO_SEARCH if micro_search is None else bool(micro_search)
        offsets = _micro_offsets() if use_micro else [(0.0, 0.0)]
    else:
        if target_center is None:
            return None
        half = target_half_along(model, data, mujoco, jaw)
        base_engage = np.asarray(target_center, dtype=float) - jaw * (half + GRASP_GAP)
        base_engage[2] = max(PLAT_TOP + 0.004, float(target_center[2]) + GRASP_Z_BIAS)
        observed_center = np.asarray(target_center, dtype=float)
        offsets = [(0.0, 0.0)]

    best = None
    for inward_offset, z_offset in offsets:
        engage = base_engage + jaw * inward_offset
        engage = engage.copy()
        engage[2] = max(PLAT_TOP + 0.006, float(base_engage[2]) + z_offset)
        if gripper_rot is None:
            pregrasp = engage + np.array([0.0, 0.0, APPROACH_DZ])
            q_pre, pre_err, pre_rot = ik_site(
                mujoco, model, data, fixed_site_id, gripper_body_id, pregrasp, jaw, GRIP_OPEN, HOME
            )
            q_grasp, grasp_err, grasp_rot = ik_site(
                mujoco, model, data, fixed_site_id, gripper_body_id, engage, jaw, GRIP_OPEN, q_pre
            )
            pre_rot_limit = 0.40
            grasp_rot_limit = 0.40
        else:
            pregrasp = engage - axes["approach"] * APPROACH_DZ
            q_pre, pre_err, pre_rot = ik_site_pose(
                mujoco, model, data, fixed_site_id, gripper_body_id, pregrasp, gripper_rot, GRIP_OPEN, HOME
            )
            q_grasp, grasp_err, grasp_rot = ik_site_pose(
                mujoco, model, data, fixed_site_id, gripper_body_id, engage, gripper_rot, GRIP_OPEN, q_pre
            )
            pre_rot_limit = float(cfg.FULL_POSE_MAX_PRE_ROT)
            grasp_rot_limit = float(cfg.FULL_POSE_MAX_GRASP_ROT)
        ik_score = pre_err + grasp_err + 0.02 * (pre_rot + grasp_rot)
        pad_proxy = pad_proxy_metrics(mujoco, model, data, q_grasp, target_points, jaw)
        path_proxy = path_proxy_metrics(mujoco, model, data, q_pre, target_points if perception_mode == "rgbd" else None)
        feasible = (
            pre_err <= 0.055
            and pre_rot <= pre_rot_limit
            and grasp_err <= 0.040
            and grasp_rot <= grasp_rot_limit
            and int(path_proxy["hits"]) == 0
        )
        contact_score = _contact_proxy_score(pad_proxy) if perception_mode == "rgbd" else float(pad_proxy["penalty"])
        score = (
            cfg.MICRO_SEARCH_IK_WEIGHT * ik_score
            + cfg.MICRO_SEARCH_CONTACT_WEIGHT * contact_score
            + float(path_proxy["penalty"])
        )
        option = {
            "jaw": jaw,
            "engage": engage,
            "gripper_rot": None if gripper_rot is None else gripper_rot.copy(),
            "approach": axes["approach"].copy(),
            "binormal": axes["binormal"].copy(),
            "pose_mode": pose_mode,
            "q_pre": q_pre,
            "q_grasp": q_grasp,
            "pre_err": float(pre_err),
            "pre_rot": float(pre_rot),
            "grasp_err": float(grasp_err),
            "grasp_rot": float(grasp_rot),
            "feasible": bool(feasible),
            "base_score": float(ik_score),
            "score": float(score),
            "pad_proxy": pad_proxy,
            "path_proxy": path_proxy,
            "observed_half": float(half),
            "candidate_center": np.asarray(pose[:3], dtype=float).tolist(),
            "observed_center": observed_center.tolist(),
            "center_shift": float(np.linalg.norm(observed_center - np.asarray(pose[:3], dtype=float))),
            "micro_inward_offset": float(inward_offset),
            "micro_z_offset": float(z_offset),
        }
        if best is None or (option["feasible"], -option["score"]) > (best["feasible"], -best["score"]):
            best = option
    return best


def score_candidate_for_stability(
    mujoco,
    model,
    data,
    pose: np.ndarray,
    target_points: np.ndarray | None,
    perception_mode: str,
    index: int,
    micro_search: bool | None = None,
    pose_mode: str | None = None,
) -> CandidateRank | None:
    fixed_site_id = model.site("fixed_pad").id
    gripper_body_id = model.body("gripper").id
    target_center = data.geom_xpos[model.geom("target").id].copy() if perception_mode == "privileged" else None
    best: CandidateRank | None = None
    metrics = candidate_center_metrics(pose, target_points, target_center)

    for jaw in candidate_jaw_axes(np.asarray(pose, dtype=float))[: max(int(cfg.CANDIDATE_MAX_JAW_AXES), 1)]:
        plan = plan_candidate_execution(
            mujoco,
            model,
            data,
            pose,
            target_points,
            perception_mode,
            jaw,
            target_center,
            micro_search=micro_search,
            pose_mode=pose_mode,
        )
        if plan is None:
            continue
        engage = np.asarray(plan["engage"], dtype=float)
        pre_err = float(plan["pre_err"])
        pre_rot = float(plan["pre_rot"])
        grasp_err = float(plan["grasp_err"])
        grasp_rot = float(plan["grasp_rot"])
        feasible = bool(plan["feasible"])
        base_score = float(plan["base_score"])
        pad_proxy = plan["pad_proxy"]
        path_proxy = plan["path_proxy"]
        score = (
            float(plan["score"])
            + cfg.CANDIDATE_CENTER_WEIGHT * metrics["center_penalty"]
            + cfg.CANDIDATE_Z_CENTER_WEIGHT * metrics["z_penalty"]
            + float(pad_proxy["penalty"])
            + cfg.CANDIDATE_ORDER_WEIGHT * index
        )
        rank = CandidateRank(
            index=index,
            pose=np.asarray(pose, dtype=float),
            jaw=jaw,
            engage=engage,
            gripper_rot=None if plan["gripper_rot"] is None else np.asarray(plan["gripper_rot"], dtype=float),
            approach=np.asarray(plan["approach"], dtype=float),
            binormal=np.asarray(plan["binormal"], dtype=float),
            pose_mode=str(plan["pose_mode"]),
            score=float(score),
            base_score=float(base_score),
            center_penalty=float(metrics["center_penalty"]),
            z_penalty=float(metrics["z_penalty"]),
            pad_proxy_contacts_fixed=int(pad_proxy["fixed_contacts"]),
            pad_proxy_contacts_moving=int(pad_proxy["moving_contacts"]),
            pad_proxy_min_dist_fixed=float(pad_proxy["fixed_min_dist"]),
            pad_proxy_min_dist_moving=float(pad_proxy["moving_min_dist"]),
            pad_proxy_penalty=float(pad_proxy["penalty"]),
            pad_proxy_entry_penalty=float(pad_proxy["entry_penalty"]),
            pad_proxy_column_like=bool(pad_proxy["column_like"]),
            path_proxy_hits=int(path_proxy["hits"]),
            path_proxy_min_dist=float(path_proxy["min_dist"]),
            path_proxy_penalty=float(path_proxy["penalty"]),
            center_distance=float(metrics["center_distance"]),
            center_distance_norm=float(metrics["center_distance_norm"]),
            feasible=feasible,
            pre_err=float(pre_err),
            pre_rot=float(pre_rot),
            grasp_err=float(grasp_err),
            grasp_rot=float(grasp_rot),
            micro_inward_offset=float(plan["micro_inward_offset"]),
            micro_z_offset=float(plan["micro_z_offset"]),
        )
        if best is None or (rank.feasible, -rank.score) > (best.feasible, -best.score):
            best = rank
    return best


def rank_grasp_candidates(
    mujoco,
    model,
    data,
    poses,
    target_points: np.ndarray | None,
    perception_mode: str,
    max_candidates: int,
    pose_mode: str | None = None,
) -> list[CandidateRank]:
    limit = len(poses) if max_candidates <= 0 else min(max_candidates, len(poses))
    quick_ranks = []
    for index, pose in enumerate(poses[:limit]):
        rank = score_candidate_for_stability(
            mujoco,
            model,
            data,
            np.asarray(pose),
            target_points,
            perception_mode,
            index,
            micro_search=False,
            pose_mode=pose_mode,
        )
        if rank is not None:
            quick_ranks.append(rank)
    quick_ranks = sorted(quick_ranks, key=lambda item: (not item.feasible, item.score))
    if perception_mode != "rgbd" or not cfg.EXECUTION_MICRO_SEARCH:
        return quick_ranks

    rerank_count = min(max(int(cfg.MICRO_SEARCH_RERANK_TOP), 1), len(quick_ranks))
    refined: list[CandidateRank] = []
    refined_indices = set()
    for quick in quick_ranks[:rerank_count]:
        rank = score_candidate_for_stability(
            mujoco,
            model,
            data,
            np.asarray(quick.pose),
            target_points,
            perception_mode,
            quick.index,
            micro_search=True,
            pose_mode=pose_mode,
        )
        if rank is not None:
            refined.append(rank)
            refined_indices.add(rank.index)
    merged = refined + [rank for rank in quick_ranks if rank.index not in refined_indices]
    return sorted(merged, key=lambda item: (not item.feasible, item.score))


def _cloud_stats(points: np.ndarray) -> dict[str, object]:
    if len(points) == 0:
        return {"center": None, "top": None, "bottom": None, "extent": None}
    pts = np.asarray(points, dtype=float)
    volume = target_overlay_from_points(pts) if cfg.TARGET_VOLUME_GUIDES_EXECUTION else None
    if volume is not None:
        center = np.asarray(volume["box_center"], dtype=float)
        half = np.asarray(volume["box_half"], dtype=float)
        return {
            "center": center.tolist(),
            "top": float(center[2] + half[2]),
            "bottom": float(center[2] - half[2]),
            "extent": np.asarray(volume["extent"], dtype=float).tolist(),
        }
    return {
        "center": np.median(pts, axis=0).tolist(),
        "top": float(np.percentile(pts[:, 2], 95)),
        "bottom": float(np.percentile(pts[:, 2], 5)),
        "extent": (np.percentile(pts, 95, axis=0) - np.percentile(pts, 5, axis=0)).tolist(),
    }


def _object_pose_from_center(center: np.ndarray) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 3] = np.asarray(center, dtype=np.float64)
    return pose


def _preview_path(base: Path, shape_name: str, trial: int) -> Path:
    if base.suffix:
        return base.with_name(f"{base.stem}-{shape_name}-trial{trial + 1:02d}{base.suffix}")
    return base / f"{shape_name}-trial{trial + 1:02d}.png"


def _pin_freejoint(data, qadr: int, pose: np.ndarray) -> None:
    pose = np.asarray(pose, dtype=float)
    data.qpos[qadr:qadr + 3] = pose[:3]
    if len(pose) >= 7:
        data.qpos[qadr + 3:qadr + 7] = pose[3:7]


def _apply_pin(data, pin) -> None:
    if pin is None:
        return
    if isinstance(pin, tuple) and len(pin) == 2 and np.isscalar(pin[0]):
        _pin_freejoint(data, int(pin[0]), pin[1])
        return
    for item in pin:
        _pin_freejoint(data, int(item[0]), item[1])


def _mat_to_mj_quat(mat: np.ndarray) -> np.ndarray:
    quat_xyzw = R.from_matrix(mat).as_quat()
    return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])


def target_finger_contact_count(model, data) -> int:
    summary = target_pad_contact_summary(model, data)
    return int(summary["total_contacts"])


def target_pad_contact_summary(model, data) -> dict[str, object]:
    target_gid = model.geom("target").id
    pad_names = {"fixed_pad_col": "fixed", "moving_pad_col": "moving"}
    sides = {"fixed": 0, "moving": 0}
    details = []
    for idx in range(data.ncon):
        contact = data.contact[idx]
        if contact.geom1 == target_gid:
            other = contact.geom2
        elif contact.geom2 == target_gid:
            other = contact.geom1
        else:
            continue
        geom_name = model.geom(int(other)).name
        side = pad_names.get(geom_name)
        if side is None:
            continue
        sides[side] += 1
        details.append(f"target<->{geom_name}")
    return {
        "fixed": int(sides["fixed"]),
        "moving": int(sides["moving"]),
        "total_contacts": int(sides["fixed"] + sides["moving"]),
        "both_pads": bool(sides["fixed"] > 0 and sides["moving"] > 0),
        "details": sorted(set(details)),
    }


def contact_details(model, data) -> list[str]:
    details = []
    for idx in range(data.ncon):
        contact = data.contact[idx]
        g1 = int(contact.geom1)
        g2 = int(contact.geom2)
        b1 = model.body(model.geom_bodyid[g1]).name
        b2 = model.body(model.geom_bodyid[g2]).name
        n1 = model.geom(g1).name or f"geom{g1}"
        n2 = model.geom(g2).name or f"geom{g2}"
        if (
            n1 == "target"
            or n2 == "target"
            or b1 in {"gripper", "moving_jaw_so101_v1"}
            or b2 in {"gripper", "moving_jaw_so101_v1"}
        ):
            details.append(f"{n1}:{b1}<->{n2}:{b2}")
    return sorted(set(details))


def make_grasp_latch(model, data) -> dict[str, np.ndarray | int]:
    target_body_id = model.body("target_body").id
    gripper_body_id = model.body("gripper").id
    target_joint = model.joint("target_free").id
    gripper_rot = data.xmat[gripper_body_id].reshape(3, 3).copy()
    target_rot = data.xmat[target_body_id].reshape(3, 3).copy()
    return {
        "qadr": int(model.jnt_qposadr[target_joint]),
        "vadr": int(model.jnt_dofadr[target_joint]),
        "gripper_body_id": gripper_body_id,
        "rel_pos": gripper_rot.T @ (data.xpos[target_body_id] - data.xpos[gripper_body_id]),
        "rel_rot": gripper_rot.T @ target_rot,
    }


def apply_grasp_latch(model, data, latch) -> None:
    if latch is None:
        return
    body_id = int(latch["gripper_body_id"])
    qadr = int(latch["qadr"])
    vadr = int(latch["vadr"])
    gripper_rot = data.xmat[body_id].reshape(3, 3)
    target_pos = data.xpos[body_id] + gripper_rot @ latch["rel_pos"]
    target_rot = gripper_rot @ latch["rel_rot"]
    data.qpos[qadr:qadr + 3] = target_pos
    data.qpos[qadr + 3:qadr + 7] = _mat_to_mj_quat(target_rot)
    data.qvel[vadr:vadr + 6] = 0.0


STAGE_COLORS = {stage: np.array(rgba, dtype=float) for stage, rgba in cfg.STAGE_COLORS.items()}


def make_grasp_overlay(
    pose: np.ndarray | None,
    jaw: np.ndarray | None,
    *,
    stage: str = "pregrasp",
    candidate_pose: np.ndarray | None = None,
    candidate_poses: list[dict[str, object]] | None = None,
    approach: np.ndarray | None = None,
    binormal: np.ndarray | None = None,
    gripper_rot: np.ndarray | None = None,
    target_center: np.ndarray | None = None,
    target_extent: np.ndarray | None = None,
    target_box_min: np.ndarray | None = None,
    target_box_max: np.ndarray | None = None,
    target_box_center: np.ndarray | None = None,
    target_box_axes: np.ndarray | None = None,
    target_box_half: np.ndarray | None = None,
    camera_frustum: dict[str, np.ndarray] | None = None,
    status_lines: list[str] | None = None,
) -> dict[str, object]:
    return {
        "pose": None if pose is None else np.asarray(pose, dtype=float).copy(),
        "jaw": None if jaw is None else np.asarray(jaw, dtype=float).copy(),
        "candidate_pose": None if candidate_pose is None else np.asarray(candidate_pose, dtype=float).copy(),
        "candidate_poses": list(candidate_poses or []),
        "approach": None if approach is None else np.asarray(approach, dtype=float).copy(),
        "binormal": None if binormal is None else np.asarray(binormal, dtype=float).copy(),
        "gripper_rot": None if gripper_rot is None else np.asarray(gripper_rot, dtype=float).copy(),
        "stage": stage,
        "target_center": None if target_center is None else np.asarray(target_center, dtype=float).copy(),
        "target_extent": None if target_extent is None else np.asarray(target_extent, dtype=float).copy(),
        "target_box_min": None if target_box_min is None else np.asarray(target_box_min, dtype=float).copy(),
        "target_box_max": None if target_box_max is None else np.asarray(target_box_max, dtype=float).copy(),
        "target_box_center": None if target_box_center is None else np.asarray(target_box_center, dtype=float).copy(),
        "target_box_axes": None if target_box_axes is None else np.asarray(target_box_axes, dtype=float).copy(),
        "target_box_half": None if target_box_half is None else np.asarray(target_box_half, dtype=float).copy(),
        "camera_frustum": camera_frustum,
        "status_lines": list(status_lines or []),
    }


def target_overlay_from_points(points: np.ndarray | None) -> dict[str, np.ndarray] | None:
    if points is None or len(points) == 0:
        return None
    pts = np.asarray(points, dtype=float)
    lo_pct, hi_pct = cfg.TARGET_BOX_PERCENTILES
    box_min = np.percentile(pts, lo_pct, axis=0)
    box_max = np.percentile(pts, hi_pct, axis=0)
    xy = pts[:, :2]
    xy_anchor = np.median(xy, axis=0)
    axes2 = np.eye(2, dtype=float)
    if len(pts) >= 3:
        centered = xy - xy_anchor
        cov = np.cov(centered.T)
        if np.all(np.isfinite(cov)):
            vals, vecs = np.linalg.eigh(cov)
            order = np.argsort(vals)[::-1]
            axes2 = vecs[:, order]
            if np.linalg.det(axes2) < 0:
                axes2[:, 1] *= -1.0
    local_xy = (xy - xy_anchor) @ axes2
    local_min = np.percentile(local_xy, lo_pct, axis=0)
    local_max = np.percentile(local_xy, hi_pct, axis=0)
    z_min = float(box_min[2])
    z_max = float(box_max[2])
    if cfg.TARGET_BOX_ANCHOR_BOTTOM:
        box_min[2] = PLAT_TOP
        box_max[2] = min(max(float(box_max[2]), PLAT_TOP + 0.006), PLAT_TOP + cfg.TARGET_MAX_H)
        z_min = PLAT_TOP
        z_max = float(box_max[2])
    local_center = (local_min + local_max) / 2.0
    raw_half_xy = np.maximum((local_max - local_min) / 2.0, 0.001)
    half_xy = raw_half_xy
    if cfg.TARGET_BOX_CONSERVATIVE_COMPLETION:
        half_xy = np.maximum(
            raw_half_xy * float(cfg.TARGET_BOX_XY_COMPLETION_SCALE) + float(cfg.TARGET_BOX_XY_COMPLETION_MARGIN),
            float(cfg.TARGET_BOX_MIN_HALF_XY),
        )
        if cfg.TARGET_BOX_ANCHOR_BOTTOM:
            z_max = min(
                max(z_max + float(cfg.TARGET_BOX_Z_COMPLETION_MARGIN), z_min + float(cfg.TARGET_BOX_MIN_HEIGHT)),
                PLAT_TOP + cfg.TARGET_MAX_H,
            )
    center_xy = xy_anchor + axes2 @ local_center
    z_center = (z_min + z_max) / 2.0
    box_axes = np.array(
        [
            [axes2[0, 0], axes2[0, 1], 0.0],
            [axes2[1, 0], axes2[1, 1], 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    box_half = np.maximum(
        np.array([half_xy[0], half_xy[1], (z_max - z_min) / 2.0]),
        0.001,
    )
    box_center = np.array([center_xy[0], center_xy[1], z_center], dtype=float)
    completed_local_min = local_center - box_half[:2]
    completed_local_max = local_center + box_half[:2]
    xy_corners = np.array(
        [
            [completed_local_min[0], completed_local_min[1]],
            [completed_local_max[0], completed_local_min[1]],
            [completed_local_max[0], completed_local_max[1]],
            [completed_local_min[0], completed_local_max[1]],
        ],
        dtype=float,
    )
    world_xy = xy_anchor + xy_corners @ axes2.T
    box_min = np.array([float(np.min(world_xy[:, 0])), float(np.min(world_xy[:, 1])), z_min], dtype=float)
    box_max = np.array([float(np.max(world_xy[:, 0])), float(np.max(world_xy[:, 1])), z_max], dtype=float)
    return {
        "center": box_center,
        "extent": np.maximum(2.0 * box_half, 0.002),
        "box_min": box_min,
        "box_max": box_max,
        "box_center": box_center,
        "box_axes": box_axes,
        "box_half": box_half,
    }


def _overlay_dict(overlay) -> dict[str, object]:
    if isinstance(overlay, dict):
        return overlay
    if isinstance(overlay, (tuple, list)) and len(overlay) >= 2:
        return make_grasp_overlay(overlay[0], overlay[1])
    return make_grasp_overlay(None, None)


def _add_sphere(mujoco, scene, point: np.ndarray, radius: float, rgba: np.ndarray) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, radius, radius]),
        point,
        np.eye(3).reshape(-1),
        rgba,
    )
    scene.ngeom += 1


def _add_capsule(mujoco, scene, p0: np.ndarray, p1: np.ndarray, radius: float, rgba: np.ndarray) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_connector(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CAPSULE, radius, p0, p1)
    scene.geoms[scene.ngeom].rgba[:] = rgba
    scene.ngeom += 1


def _add_wire_box(mujoco, scene, box_min: np.ndarray, box_max: np.ndarray, radius: float, rgba: np.ndarray) -> None:
    x0, y0, z0 = np.asarray(box_min, dtype=float)
    x1, y1, z1 = np.asarray(box_max, dtype=float)
    corners = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=float,
    )
    for a, b in (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ):
        _add_capsule(mujoco, scene, corners[a], corners[b], radius, rgba)


def _add_wire_obb(
    mujoco,
    scene,
    center: np.ndarray,
    axes: np.ndarray,
    half: np.ndarray,
    radius: float,
    rgba: np.ndarray,
) -> None:
    center = np.asarray(center, dtype=float)
    axes = np.asarray(axes, dtype=float).reshape(3, 3)
    half = np.asarray(half, dtype=float)
    corners = []
    for sx, sy, sz in (
        (-1, -1, -1),
        (1, -1, -1),
        (1, 1, -1),
        (-1, 1, -1),
        (-1, -1, 1),
        (1, -1, 1),
        (1, 1, 1),
        (-1, 1, 1),
    ):
        local = np.array([sx * half[0], sy * half[1], sz * half[2]], dtype=float)
        corners.append(center + axes @ local)
    corners = np.asarray(corners)
    for a, b in (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ):
        _add_capsule(mujoco, scene, corners[a], corners[b], radius, rgba)


def _add_camera_frustum(mujoco, scene, frustum: dict[str, np.ndarray], radius: float, rgba: np.ndarray) -> None:
    origin = np.asarray(frustum.get("origin"), dtype=float)
    corners = np.asarray(frustum.get("corners"), dtype=float)
    if origin.shape != (3,) or corners.shape != (4, 3):
        return
    _add_sphere(mujoco, scene, origin, radius * 2.4, np.array(cfg.FRUSTUM_CENTER_RGBA, dtype=float))
    for corner in corners:
        _add_capsule(mujoco, scene, origin, corner, radius, rgba)
    for idx in range(4):
        _add_capsule(mujoco, scene, corners[idx], corners[(idx + 1) % 4], radius, rgba)


def draw_scene_overlay(mujoco, viewer, overlay, reset: bool = True) -> None:
    if viewer is None or overlay is None:
        return

    scene = viewer.user_scn
    if reset:
        scene.ngeom = 0
    info = _overlay_dict(overlay)
    stage = str(info.get("stage") or "pregrasp")
    stage_rgba = STAGE_COLORS.get(stage, np.array([0.95, 0.95, 0.95, 0.9]))

    target_center = info.get("target_center")
    target_extent = info.get("target_extent")
    if target_center is not None and cfg.SHOW_TARGET_UNDERSTANDING:
        center = np.asarray(target_center, dtype=float)
        _add_sphere(mujoco, scene, center, 0.006, np.array(cfg.TARGET_CENTER_RGBA, dtype=float))
        obb_center = info.get("target_box_center")
        obb_axes = info.get("target_box_axes")
        obb_half = info.get("target_box_half")
        if obb_center is not None and obb_axes is not None and obb_half is not None:
            _add_wire_obb(
                mujoco,
                scene,
                np.asarray(obb_center, dtype=float),
                np.asarray(obb_axes, dtype=float),
                np.asarray(obb_half, dtype=float),
                cfg.OVERLAY_RADIUS,
                np.array(cfg.TARGET_BOX_RGBA, dtype=float),
            )
        box_min = info.get("target_box_min")
        box_max = info.get("target_box_max")
        if obb_center is None and box_min is not None and box_max is not None:
            _add_wire_box(
                mujoco,
                scene,
                np.asarray(box_min, dtype=float),
                np.asarray(box_max, dtype=float),
                cfg.OVERLAY_RADIUS,
                np.array(cfg.TARGET_BOX_RGBA, dtype=float),
            )
        if target_extent is not None and cfg.SHOW_TARGET_EXTENT_AXES:
            extent = np.maximum(np.asarray(target_extent, dtype=float), 0.002)
            axes = np.asarray(obb_axes, dtype=float) if obb_axes is not None else np.eye(3)
            _add_capsule(
                mujoco,
                scene,
                center - axes[:, 0] * extent[0] / 2.0,
                center + axes[:, 0] * extent[0] / 2.0,
                cfg.OVERLAY_RADIUS,
                np.array(cfg.TARGET_EXTENT_X_RGBA, dtype=float),
            )
            _add_capsule(
                mujoco,
                scene,
                center - axes[:, 1] * extent[1] / 2.0,
                center + axes[:, 1] * extent[1] / 2.0,
                cfg.OVERLAY_RADIUS,
                np.array(cfg.TARGET_EXTENT_Y_RGBA, dtype=float),
            )
            _add_capsule(
                mujoco,
                scene,
                center - axes[:, 2] * extent[2] / 2.0,
                center + axes[:, 2] * extent[2] / 2.0,
                cfg.OVERLAY_RADIUS,
                np.array(cfg.TARGET_EXTENT_Z_RGBA, dtype=float),
            )

    frustum = info.get("camera_frustum")
    if frustum is not None and cfg.SHOW_CAM_FRUSTUM:
        _add_camera_frustum(
            mujoco,
            scene,
            frustum,
            cfg.OVERLAY_RADIUS,
            np.array(cfg.FRUSTUM_EDGE_RGBA, dtype=float),
        )

    pose = info.get("pose")
    if pose is not None:
        point = np.asarray(pose, dtype=float)[:3]
        _add_sphere(mujoco, scene, point, 0.008, np.array(cfg.BEST_GRASP_CENTER_RGBA, dtype=float))

        jaw = info.get("jaw")
        if jaw is not None:
            jaw = np.asarray(jaw, dtype=float)
            jaw = jaw / (np.linalg.norm(jaw) + 1e-9)
            _add_capsule(
                mujoco,
                scene,
                point - 0.045 * jaw,
                point + 0.045 * jaw,
                0.003,
                np.array(cfg.BEST_GRASP_JAW_RGBA, dtype=float),
            )

        approach = info.get("approach")
        if approach is not None:
            approach = np.asarray(approach, dtype=float)
            approach = approach / (np.linalg.norm(approach) + 1e-9)
            _add_capsule(
                mujoco,
                scene,
                point - 0.035 * approach,
                point + 0.035 * approach,
                0.0025,
                np.array(cfg.BEST_GRASP_APPROACH_RGBA, dtype=float),
            )

        binormal = info.get("binormal")
        if binormal is not None:
            binormal = np.asarray(binormal, dtype=float)
            binormal = binormal / (np.linalg.norm(binormal) + 1e-9)
            _add_capsule(
                mujoco,
                scene,
                point - 0.030 * binormal,
                point + 0.030 * binormal,
                0.0022,
                np.array(cfg.BEST_GRASP_BINORMAL_RGBA, dtype=float),
            )

    candidate_pose = info.get("candidate_pose")
    if candidate_pose is not None:
        candidate_pose = np.asarray(candidate_pose, dtype=float)
        raw_center = candidate_pose[:3]
        raw_axes = graspnet_pose_axes(candidate_pose)
        raw_alpha = float(cfg.BEST_GRASP_RAW_AXIS_ALPHA)
        _add_sphere(mujoco, scene, raw_center, 0.005, np.array([1.0, 0.05, 0.05, raw_alpha], dtype=float))
        for axis_name, rgba_name, scale in (
            ("jaw", "BEST_GRASP_JAW_RGBA", 0.035),
            ("approach", "BEST_GRASP_APPROACH_RGBA", 0.035),
            ("binormal", "BEST_GRASP_BINORMAL_RGBA", 0.030),
        ):
            axis = raw_axes[axis_name]
            rgba = np.array(getattr(cfg, rgba_name), dtype=float)
            rgba[3] = raw_alpha
            _add_capsule(mujoco, scene, raw_center - scale * axis, raw_center + scale * axis, 0.0016, rgba)

    candidate_poses = info.get("candidate_poses") or []
    for item in candidate_poses:
        if not isinstance(item, dict):
            continue
        raw_pose = item.get("pose")
        if raw_pose is None:
            continue
        raw_pose = np.asarray(raw_pose, dtype=float)
        if raw_pose.shape[0] < 3:
            continue
        center = raw_pose[:3]
        feasible = bool(item.get("feasible", False))
        source = str(item.get("source") or "rgbd")
        if source == "privileged":
            rgba = np.array(
                cfg.PRIVILEGED_CANDIDATE_FEASIBLE_CENTER_RGBA if feasible else cfg.PRIVILEGED_CANDIDATE_CENTER_RGBA,
                dtype=float,
            )
        else:
            rgba = np.array(cfg.CANDIDATE_FEASIBLE_CENTER_RGBA if feasible else cfg.CANDIDATE_CENTER_RGBA, dtype=float)
        _add_sphere(mujoco, scene, center, float(cfg.CANDIDATE_CENTER_RADIUS), rgba)
        if not bool(item.get("draw_axes", False)):
            continue
        axes = graspnet_pose_axes(raw_pose)
        alpha = float(cfg.CANDIDATE_AXIS_ALPHA)
        length = float(cfg.CANDIDATE_AXIS_LENGTH)
        radius = float(cfg.CANDIDATE_AXIS_RADIUS)
        for axis_name, rgba_name in (
            ("jaw", "BEST_GRASP_JAW_RGBA"),
            ("approach", "BEST_GRASP_APPROACH_RGBA"),
            ("binormal", "BEST_GRASP_BINORMAL_RGBA"),
        ):
            axis = axes[axis_name]
            axis_rgba = np.array(getattr(cfg, rgba_name), dtype=float)
            axis_rgba[3] = alpha
            _add_capsule(mujoco, scene, center - length * axis, center + length * axis, radius, axis_rgba)

    beacon = np.array(cfg.STAGE_BEACON_POS, dtype=float)
    _add_sphere(mujoco, scene, beacon, 0.012, stage_rgba)
    _add_capsule(mujoco, scene, beacon, beacon + np.array([0.0, 0.0, cfg.STAGE_BEACON_HEIGHT]), 0.003, stage_rgba)


def draw_grasp_overlay(mujoco, viewer, pose: np.ndarray | None, jaw: np.ndarray | None, reset: bool = True) -> None:
    draw_scene_overlay(mujoco, viewer, make_grasp_overlay(pose, jaw), reset=reset)


class OffscreenRecorder:
    def __init__(self, mujoco, model, path: Path, width: int = 480, height: int = 360, every: int = 40, show_collision: bool = False):
        self.mujoco = mujoco
        self.path = Path(path)
        self.every = max(int(every), 1)
        self.step = 0
        self.frames = []
        self.renderer = mujoco.Renderer(model, height, width)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = cfg.GUI_VIEWER_LOOKAT
        self.camera.distance = cfg.GUI_VIEWER_DISTANCE
        self.camera.azimuth = cfg.GUI_VIEWER_AZIMUTH
        self.camera.elevation = cfg.GUI_VIEWER_ELEVATION
        self.opt = mujoco.MjvOption()
        if show_collision:
            self.opt.geomgroup[3] = 1

    @property
    def user_scn(self):
        return self.renderer.scene

    def is_running(self) -> bool:
        return True

    def capture(self, data, overlay=None) -> bool:
        self.step += 1
        if self.step % self.every:
            return True
        self.renderer.update_scene(data, camera=self.camera, scene_option=self.opt)
        if overlay is not None:
            draw_scene_overlay(self.mujoco, self, overlay, reset=False)
        self.frames.append(self.renderer.render().copy())
        return True

    def close(self) -> None:
        if not self.frames:
            return
        from PIL import Image

        self.path.parent.mkdir(parents=True, exist_ok=True)
        imgs = [Image.fromarray(frame) for frame in self.frames]
        imgs[0].save(self.path, save_all=True, append_images=imgs[1:], duration=60, loop=0, optimize=True)
        self.renderer.close()


def sync_viewer(viewer, mujoco=None, overlay=None, data=None) -> bool:
    if viewer is None:
        return True
    active_overlay = overlay() if callable(overlay) else overlay
    if hasattr(viewer, "capture"):
        return viewer.capture(data, active_overlay)
    if not viewer.is_running():
        return False
    if active_overlay is not None and mujoco is not None:
        draw_scene_overlay(mujoco, viewer, active_overlay)
    viewer.sync()
    time.sleep(0.001)
    return True


def move_to(mujoco, model, data, q, stepscale=MOVE_STEP, force_close=None, pin=None, latch=None, viewer=None, overlay=None):
    cur = data.ctrl[:6].copy()
    tgt = np.asarray(q, dtype=float)
    n = max(int(np.abs(tgt - cur).max() / stepscale), 1)
    for i in range(1, n + 1):
        data.ctrl[:6] = cur + (tgt - cur) * (i / n)
        for _ in range(max(1, round(0.002 / model.opt.timestep))):
            if force_close is not None:
                data.qfrc_applied[:] = 0.0
                data.qfrc_applied[int(model.jnt_dofadr[model.joint("gripper").id])] = force_close
            mujoco.mj_step(model, data)
            _apply_pin(data, pin)
            apply_grasp_latch(model, data, latch)
            if not sync_viewer(viewer, mujoco, overlay, data):
                return


def settle(mujoco, model, data, steps=350, force_close=None, pin=None, latch=None, viewer=None, overlay=None):
    for _ in range(steps):
        if force_close is not None:
            data.qfrc_applied[:] = 0.0
            data.qfrc_applied[int(model.jnt_dofadr[model.joint("gripper").id])] = force_close
        mujoco.mj_step(model, data)
        _apply_pin(data, pin)
        apply_grasp_latch(model, data, latch)
        if not sync_viewer(viewer, mujoco, overlay, data):
            return


def _horizontal_axis(axis: np.ndarray) -> np.ndarray | None:
    axis = axis.copy()
    axis[2] = 0.0
    norm = np.linalg.norm(axis)
    if norm <= float(cfg.GRASPNET_JAW_MIN_NORM):
        return None
    return axis / norm


def _graspnet_jaw_axis(axis: np.ndarray) -> np.ndarray | None:
    axis = np.asarray(axis, dtype=float).copy()
    if not cfg.GRASPNET_3D_JAW_AXES:
        return _horizontal_axis(axis)
    norm = float(np.linalg.norm(axis))
    if norm <= float(cfg.GRASPNET_JAW_MIN_NORM):
        return None
    axis /= norm
    if abs(float(axis[2])) > float(cfg.GRASPNET_JAW_MAX_ABS_Z):
        return None
    return axis


def graspnet_pose_rotation(pose: np.ndarray) -> np.ndarray:
    return R.from_quat(np.asarray(pose, dtype=float)[3:]).as_matrix()


def graspnet_pose_axes(pose: np.ndarray) -> dict[str, np.ndarray]:
    rot = graspnet_pose_rotation(pose)
    return {
        "jaw": rot[:, 0].copy(),
        "binormal": rot[:, 1].copy(),
        "approach": rot[:, 2].copy(),
    }


def _orthonormal_gripper_rot(jaw_axis: np.ndarray, approach_axis: np.ndarray) -> np.ndarray | None:
    x_axis = np.asarray(jaw_axis, dtype=float).copy()
    x_norm = float(np.linalg.norm(x_axis))
    if x_norm <= 1e-6:
        return None
    x_axis /= x_norm

    approach = np.asarray(approach_axis, dtype=float).copy()
    app_norm = float(np.linalg.norm(approach))
    if app_norm <= 1e-6:
        return None
    approach /= app_norm

    # In the SO-101 model the gripper body x-axis is the jaw/closing axis, and
    # body -z points from the wrist body toward the fingertip contact region.
    z_axis = -approach
    z_axis = z_axis - x_axis * float(np.dot(z_axis, x_axis))
    z_norm = float(np.linalg.norm(z_axis))
    if z_norm <= 1e-6:
        return None
    z_axis /= z_norm
    y_axis = np.cross(z_axis, x_axis)
    y_norm = float(np.linalg.norm(y_axis))
    if y_norm <= 1e-6:
        return None
    y_axis /= y_norm
    rot = np.column_stack([x_axis, y_axis, z_axis])
    if np.linalg.det(rot) < 0.0:
        y_axis *= -1.0
        rot = np.column_stack([x_axis, y_axis, z_axis])
    return rot


def gripper_rot_for_pose_mode(pose: np.ndarray, jaw_axis: np.ndarray, pose_mode: str) -> np.ndarray | None:
    if pose_mode != "full_pose":
        return None
    axes = graspnet_pose_axes(pose)
    return _orthonormal_gripper_rot(jaw_axis, axes["approach"])


def candidate_jaw_axes(pose: np.ndarray) -> list[np.ndarray]:
    rot = graspnet_pose_rotation(pose)
    axes = []
    for axis in (rot[:, 0], rot[:, 1], -rot[:, 0], -rot[:, 1]):
        jaw_axis = _graspnet_jaw_axis(axis)
        if jaw_axis is not None:
            axes.append(jaw_axis)

    az = np.arctan2(float(pose[1]), float(pose[0]))
    tangent = np.array([-np.sin(az), np.cos(az), 0.0])
    axes.extend([tangent, -tangent, np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0])])

    unique = []
    for axis in axes:
        if not any(float(np.dot(axis, old)) > 0.98 for old in unique):
            unique.append(axis)
    return unique


def attempt_candidate(
    mujoco,
    model,
    pose: np.ndarray,
    target_points: np.ndarray | None = None,
    perception_mode: str = "privileged",
    preferred_jaw: np.ndarray | None = None,
    preferred_engage: np.ndarray | None = None,
    preferred_gripper_rot: np.ndarray | None = None,
    pose_mode: str | None = None,
    overlay_context: dict[str, object] | None = None,
    status_callback=None,
    gui: bool = False,
    hold_seconds: float = 3.0,
    latch_grasp: bool = False,
    pin_execution_target: bool = False,
    show_collision: bool = False,
    record_path: Path | None = None,
    record_every: int = 40,
    record_width: int = 480,
    record_height: int = 360,
) -> tuple[bool, dict[str, object]]:
    data = mujoco.MjData(model)
    data.qpos[:6] = HOME
    data.ctrl[:6] = HOME
    mujoco.mj_forward(model, data)
    viewer_cm = None
    viewer = None
    if gui:
        import mujoco.viewer

        viewer_cm = mujoco.viewer.launch_passive(model, data)
        viewer = viewer_cm.__enter__()
        if hasattr(viewer, "cam"):
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [0.25, 0.0, 0.08]
            viewer.cam.distance = 0.75
            viewer.cam.azimuth = 125
            viewer.cam.elevation = -25
        if show_collision:
            viewer.opt.geomgroup[3] = 1
    elif record_path is not None:
        viewer = OffscreenRecorder(
            mujoco,
            model,
            record_path,
            width=record_width,
            height=record_height,
            every=record_every,
            show_collision=show_collision,
        )

    try:
        return _attempt_candidate_live(
            mujoco,
            model,
            data,
            pose,
            target_points=target_points,
            perception_mode=perception_mode,
            preferred_jaw=preferred_jaw,
            preferred_engage=preferred_engage,
            preferred_gripper_rot=preferred_gripper_rot,
            pose_mode=pose_mode,
            overlay_context=overlay_context,
            status_callback=status_callback,
            viewer=viewer,
            hold_seconds=hold_seconds,
            latch_grasp=latch_grasp,
            pin_execution_target=pin_execution_target,
        )
    finally:
        if viewer_cm is not None:
            viewer_cm.__exit__(None, None, None)
        elif hasattr(viewer, "close"):
            viewer.close()


def _attempt_candidate_live(
    mujoco,
    model,
    data,
    pose: np.ndarray,
    target_points: np.ndarray | None = None,
    perception_mode: str = "privileged",
    preferred_jaw: np.ndarray | None = None,
    preferred_engage: np.ndarray | None = None,
    preferred_gripper_rot: np.ndarray | None = None,
    pose_mode: str | None = None,
    overlay_context: dict[str, object] | None = None,
    status_callback=None,
    viewer=None,
    hold_seconds: float = 3.0,
    latch_grasp: bool = False,
    pin_execution_target: bool = False,
) -> tuple[bool, dict[str, object]]:
    overlay_context = dict(overlay_context or {})
    pose_mode = str(pose_mode or cfg.POSE_MODE)

    def emit(stage: str, **fields) -> None:
        if status_callback is not None:
            status_callback(stage, fields)

    def stage_overlay(stage: str, overlay_pose=None, overlay_jaw=None):
        return make_grasp_overlay(
            overlay_pose,
            overlay_jaw,
            stage=stage,
            target_center=overlay_context.get("target_center"),
            target_extent=overlay_context.get("target_extent"),
            target_box_min=overlay_context.get("target_box_min"),
            target_box_max=overlay_context.get("target_box_max"),
            target_box_center=overlay_context.get("target_box_center"),
            target_box_axes=overlay_context.get("target_box_axes"),
            target_box_half=overlay_context.get("target_box_half"),
            candidate_pose=pose,
            approach=overlay_context.get("approach"),
            binormal=overlay_context.get("binormal"),
            gripper_rot=overlay_context.get("gripper_rot"),
            camera_frustum=overlay_context.get("camera_frustum"),
            status_lines=[str(line) for line in overlay_context.get("status_lines", [])],
        )

    emit("observe")
    settle(mujoco, model, data, viewer=viewer, overlay=stage_overlay("observe"))

    fixed_site_id = model.site("fixed_pad").id
    gripper_body_id = model.body("gripper").id
    target_geom_id = model.geom("target").id
    target_joint = model.joint("target_free").id
    target_qadr = int(model.jnt_qposadr[target_joint])
    start_z = float(data.qpos[target_qadr + 2])
    start_target_pos = data.qpos[target_qadr:target_qadr + 3].copy()
    start_target_pose = data.qpos[target_qadr:target_qadr + 7].copy()
    pin = (target_qadr, start_target_pose.copy()) if pin_execution_target else None

    def target_xy_drift() -> float:
        return float(np.linalg.norm(data.qpos[target_qadr:target_qadr + 2] - start_target_pos[:2]))

    if preferred_jaw is None:
        jaws = candidate_jaw_axes(np.asarray(pose))[: max(int(cfg.CANDIDATE_MAX_JAW_AXES), 1)]
    else:
        jaw = np.asarray(preferred_jaw, dtype=float)
        jaws = [jaw / (np.linalg.norm(jaw) + 1e-9)]
    if not jaws:
        return False, {"reason": "bad_candidate_axis"}

    if perception_mode == "rgbd" and (target_points is None or len(target_points) < 3):
        return False, {"reason": "target_cloud_too_small"}
    target_center = data.geom_xpos[target_geom_id].copy() if perception_mode == "privileged" else None

    best = None
    for jaw_index, jaw in enumerate(jaws):
        if preferred_engage is not None and preferred_jaw is not None:
            engage = np.asarray(preferred_engage, dtype=float).copy()
            half = 0.0
            gripper_rot = None if preferred_gripper_rot is None else np.asarray(preferred_gripper_rot, dtype=float).reshape(3, 3)
            if gripper_rot is None and pose_mode == "full_pose":
                gripper_rot = gripper_rot_for_pose_mode(pose, jaw, pose_mode)
            axes = graspnet_pose_axes(pose)
            if gripper_rot is None:
                pregrasp = engage + np.array([0.0, 0.0, APPROACH_DZ])
                q_pre, pre_err, pre_rot = ik_site(
                    mujoco, model, data, fixed_site_id, gripper_body_id, pregrasp, jaw, GRIP_OPEN, HOME
                )
                q_grasp, grasp_err, grasp_rot = ik_site(
                    mujoco, model, data, fixed_site_id, gripper_body_id, engage, jaw, GRIP_OPEN, q_pre
                )
            else:
                pregrasp = engage - axes["approach"] * APPROACH_DZ
                q_pre, pre_err, pre_rot = ik_site_pose(
                    mujoco, model, data, fixed_site_id, gripper_body_id, pregrasp, gripper_rot, GRIP_OPEN, HOME
                )
                q_grasp, grasp_err, grasp_rot = ik_site_pose(
                    mujoco, model, data, fixed_site_id, gripper_body_id, engage, gripper_rot, GRIP_OPEN, q_pre
                )
            score = pre_err + grasp_err + 0.02 * (pre_rot + grasp_rot)
        else:
            plan = plan_candidate_execution(
                mujoco,
                model,
                data,
                pose,
                target_points,
                perception_mode,
                jaw,
                target_center,
                pose_mode=pose_mode,
            )
            if plan is None:
                continue
            engage = np.asarray(plan["engage"], dtype=float)
            gripper_rot = None if plan["gripper_rot"] is None else np.asarray(plan["gripper_rot"], dtype=float)
            q_pre = np.asarray(plan["q_pre"], dtype=float)
            q_grasp = np.asarray(plan["q_grasp"], dtype=float)
            pre_err = float(plan["pre_err"])
            pre_rot = float(plan["pre_rot"])
            grasp_err = float(plan["grasp_err"])
            grasp_rot = float(plan["grasp_rot"])
            half = float(plan["observed_half"])
            score = float(plan["score"])
        option = (score, jaw_index, jaw, engage, gripper_rot, q_pre, q_grasp, pre_err, pre_rot, grasp_err, grasp_rot, half)
        if best is None or score < best[0]:
            best = option
        pre_limit = float(cfg.FULL_POSE_MAX_PRE_ROT) if gripper_rot is not None else 0.40
        grasp_limit = float(cfg.FULL_POSE_MAX_GRASP_ROT) if gripper_rot is not None else 0.40
        if pre_err <= 0.055 and pre_rot <= pre_limit and grasp_err <= 0.040 and grasp_rot <= grasp_limit:
            break

    if best is None:
        return False, {"reason": "bad_candidate_axis"}
    _, jaw_index, jaw, engage, gripper_rot, q_pre, q_grasp, pre_err, pre_rot, grasp_err, grasp_rot, observed_half = best
    pre_rot_limit = float(cfg.FULL_POSE_MAX_PRE_ROT) if gripper_rot is not None else 0.40
    grasp_rot_limit = float(cfg.FULL_POSE_MAX_GRASP_ROT) if gripper_rot is not None else 0.40
    if pre_err > 0.055 or pre_rot > pre_rot_limit:
        return False, {"reason": "pre_ik_failed", "pre_err": pre_err, "pre_rot": pre_rot, "jaw_axis_index": jaw_index}
    if grasp_err > 0.040 or grasp_rot > grasp_rot_limit:
        return False, {"reason": "grasp_ik_failed", "grasp_err": grasp_err, "grasp_rot": grasp_rot, "jaw_axis_index": jaw_index}

    overlay_pose = np.asarray(pose).copy()
    overlay_pose[:3] = engage
    print(
        f"  candidate grasp centre={np.round(pose[:3], 4).tolist()} "
        f"engage={np.round(engage, 4).tolist()} jaw={np.round(jaw, 4).tolist()} pose_mode={pose_mode}"
    )

    if cfg.SIDE_APPROACH_ENABLED and gripper_rot is None:
        side_point = side_approach_point(engage, jaw)
        side_seed = data.qpos[:6].copy()
        q_side, side_err, side_rot = ik_site(
            mujoco,
            model,
            data,
            fixed_site_id,
            gripper_body_id,
            side_point,
            jaw,
            GRIP_OPEN,
            side_seed,
        )
        if side_err <= 0.075 and side_rot <= 0.50:
            side_pose = np.asarray(pose).copy()
            side_pose[:3] = side_point
            overlay = stage_overlay("side approach", side_pose, jaw)
            emit("side approach", side_err=side_err, side_rot=side_rot)
            move_to(mujoco, model, data, q_side, pin=pin, viewer=viewer, overlay=overlay)
            settle(mujoco, model, data, int(cfg.SIDE_APPROACH_SETTLE_STEPS), pin=pin, viewer=viewer, overlay=overlay)
            side_approach_target_xy = target_xy_drift()
            approach = engage + np.array([0.0, 0.0, APPROACH_DZ])
            q_pre, pre_err, pre_rot = ik_site(
                mujoco,
                model,
                data,
                fixed_site_id,
                gripper_body_id,
                approach,
                jaw,
                GRIP_OPEN,
                q_side,
            )
            q_grasp, grasp_err, grasp_rot = ik_site(
                mujoco,
                model,
                data,
                fixed_site_id,
                gripper_body_id,
                engage,
                jaw,
                GRIP_OPEN,
                q_pre,
            )
        else:
            emit("side approach skipped", side_err=side_err, side_rot=side_rot)
            side_approach_target_xy = target_xy_drift()
    else:
        side_approach_target_xy = target_xy_drift()

    overlay = stage_overlay("pregrasp", overlay_pose, jaw)
    emit("pregrasp", pre_err=pre_err, grasp_err=grasp_err)
    move_to(mujoco, model, data, q_pre, pin=pin, viewer=viewer, overlay=overlay)
    settle(mujoco, model, data, 80, pin=pin, viewer=viewer, overlay=overlay)
    pregrasp_target_xy = target_xy_drift()
    emit("pregrasp drift", target_xy=pregrasp_target_xy)

    if cfg.NEAR_FIELD_REOBSERVE and perception_mode == "rgbd" and viewer is None:
        try:
            near_raw = bridge.rgbd_target_point_cloud(mujoco, model, data)
            near_points = np.asarray(near_raw["points"], dtype=float)
        except Exception as exc:
            near_points = np.empty((0, 3), dtype=float)
            emit("near_reobserve_failed", error=str(exc))
        if len(near_points) >= int(cfg.NEAR_FIELD_MIN_TARGET_POINTS):
            near_plan = plan_candidate_execution(
                mujoco,
                model,
                data,
                pose,
                near_points,
                perception_mode,
                jaw,
                None,
                micro_search=True,
                pose_mode=pose_mode,
            )
            if near_plan is not None and bool(near_plan["feasible"]):
                target_points = near_points
                engage = np.asarray(near_plan["engage"], dtype=float)
                q_grasp = np.asarray(near_plan["q_grasp"], dtype=float)
                gripper_rot = None if near_plan["gripper_rot"] is None else np.asarray(near_plan["gripper_rot"], dtype=float)
                pre_err = float(near_plan["pre_err"])
                pre_rot = float(near_plan["pre_rot"])
                grasp_err = float(near_plan["grasp_err"])
                grasp_rot = float(near_plan["grasp_rot"])
                observed_half = float(near_plan["observed_half"])
                overlay_pose = np.asarray(pose).copy()
                overlay_pose[:3] = engage
                overlay = stage_overlay("pregrasp", overlay_pose, jaw)
                emit(
                    "near_reobserve",
                    points=len(near_points),
                    inward=float(near_plan["micro_inward_offset"]),
                    z_offset=float(near_plan["micro_z_offset"]),
                    grasp_err=grasp_err,
                )
        else:
            emit("near_reobserve_skipped", points=len(near_points))

    overlay = stage_overlay("descend", overlay_pose, jaw)
    emit("descend", pre_err=pre_err, grasp_err=grasp_err)
    move_to(mujoco, model, data, q_grasp, pin=pin, viewer=viewer, overlay=overlay)
    settle(mujoco, model, data, 120, pin=pin, viewer=viewer, overlay=overlay)
    descend_target_xy = target_xy_drift()
    emit("descend drift", target_xy=descend_target_xy)

    gact = model.actuator("gripper").id
    gain0 = float(model.actuator_gainprm[gact][0])
    bias1 = float(model.actuator_biasprm[gact][1])
    model.actuator_gainprm[gact][0] = 0.0
    model.actuator_biasprm[gact][1] = 0.0
    try:
        overlay = stage_overlay("close", overlay_pose, jaw)
        emit("close")
        close_pre_target_xy = target_xy_drift()
        settle(mujoco, model, data, CLOSE_STEPS, force_close=GFC, viewer=viewer, overlay=overlay)
        close_post_target_xy = target_xy_drift()
        emit("close drift", pre_xy=close_pre_target_xy, post_xy=close_post_target_xy)
        pad_contact_summary = target_pad_contact_summary(model, data)
        contact_count = int(pad_contact_summary["total_contacts"])
        close_contacts = contact_details(model, data)
        fixed_pos = data.site_xpos[fixed_site_id].copy()
        moving_pos = data.site_xpos[model.site("moving_pad").id].copy()
        close_pad_distance = float(np.linalg.norm(moving_pos - fixed_pos))
        close_pad_jaw_distance = float(abs((moving_pos - fixed_pos) @ jaw))
        close_gripper_q = float(data.qpos[5])
        latch = make_grasp_latch(model, data) if latch_grasp and bool(pad_contact_summary["both_pads"]) else None
        if latch is not None:
            print(f"  grasp latch active: target-finger contacts={contact_count}")
        else:
            print(f"  grasp latch inactive: target-finger contacts={contact_count}")
        emit(
            "lift",
            contacts=contact_count,
            fixed_pad_contacts=int(pad_contact_summary["fixed"]),
            moving_pad_contacts=int(pad_contact_summary["moving"]),
        )
        overlay = stage_overlay("lift", overlay_pose, jaw)
        seed = data.qpos[:6].copy()
        for dz in (0.04, 0.09, 0.14):
            q_lift, _, _ = ik_site(
                mujoco,
                model,
                data,
                fixed_site_id,
                gripper_body_id,
                engage + np.array([0.0, 0.0, dz]),
                jaw,
                float(data.qpos[5]),
                seed,
            ) if gripper_rot is None else ik_site_pose(
                mujoco,
                model,
                data,
                fixed_site_id,
                gripper_body_id,
                engage + np.array([0.0, 0.0, dz]),
                gripper_rot,
                float(data.qpos[5]),
                seed,
            )
            move_to(mujoco, model, data, q_lift, stepscale=LIFT_STEP, force_close=GFC, latch=latch, viewer=viewer, overlay=overlay)
            seed = q_lift
        lifted_z = float(data.qpos[target_qadr + 2])
        min_z = lifted_z
        for _ in range(900):
            settle(mujoco, model, data, 1, force_close=GFC, latch=latch, viewer=viewer, overlay=overlay)
            min_z = min(min_z, float(data.qpos[target_qadr + 2]))
        final_z = float(data.qpos[target_qadr + 2])
        final_target_xy = target_xy_drift()
        final_contacts = contact_details(model, data)
    finally:
        model.actuator_gainprm[gact][0] = gain0
        model.actuator_biasprm[gact][1] = bias1
        data.qfrc_applied[:] = 0.0

    lifted_enough = bool(min_z > start_z + cfg.SUCCESS_MIN_LIFT)
    both_pad_contact = bool(pad_contact_summary["both_pads"])
    strict_pad_contact = bool(both_pad_contact or not cfg.SUCCESS_REQUIRE_BOTH_PADS)
    has_grasp_contact = bool(strict_pad_contact and contact_count >= cfg.SUCCESS_MIN_CLOSE_CONTACTS)
    sane_height = bool(np.isfinite(final_z) and np.isfinite(min_z) and final_z <= cfg.SUCCESS_MAX_FINAL_Z)
    success = lifted_enough and has_grasp_contact and sane_height
    disturbed_threshold = float(cfg.TARGET_DISTURB_XY_THRESHOLD)
    approach_disturbed = bool(max(side_approach_target_xy, pregrasp_target_xy) > disturbed_threshold)
    descend_disturbed = bool(descend_target_xy > disturbed_threshold)
    if approach_disturbed:
        success = False
        reason = "approach_disturbed_target"
    elif descend_disturbed:
        success = False
        reason = "descend_disturbed_target"
    elif success:
        reason = "stable_lift"
    elif not sane_height:
        reason = "unstable_sim_bounce"
    elif contact_count > 0 and not strict_pad_contact:
        reason = "single_pad_lift_artifact"
    elif not has_grasp_contact:
        reason = "no_grasp_contact"
    else:
        reason = "dropped_or_not_lifted"
    emit(
        "result" if success else "failed",
        success=success,
        contacts=contact_count,
        fixed_pad_contacts=int(pad_contact_summary["fixed"]),
        moving_pad_contacts=int(pad_contact_summary["moving"]),
        final_z=final_z,
        target_xy=final_target_xy,
        reason=reason,
    )
    overlay = stage_overlay("result" if success else "failed", overlay_pose, jaw)
    if viewer is not None:
        if hasattr(viewer, "capture"):
            for _ in range(max(1, int(hold_seconds * 30))):
                if not sync_viewer(viewer, mujoco, overlay, data):
                    break
        else:
            end = time.time() + hold_seconds
            while time.time() < end and sync_viewer(viewer, mujoco, overlay, data):
                pass
    return success, {
        "reason": reason,
        "jaw_axis_index": jaw_index,
        "perception_mode": perception_mode,
        "pose_mode": pose_mode,
        "pin_execution_target": bool(pin_execution_target),
        "gripper_rot": None if gripper_rot is None else gripper_rot.tolist(),
        "graspnet_approach": graspnet_pose_axes(pose)["approach"].tolist(),
        "graspnet_binormal": graspnet_pose_axes(pose)["binormal"].tolist(),
        "observed_half_along_jaw": float(observed_half),
        "engage": engage.tolist(),
        "lifted_enough": lifted_enough,
        "has_grasp_contact": has_grasp_contact,
        "both_pad_contact": both_pad_contact,
        "success_require_both_pads": bool(cfg.SUCCESS_REQUIRE_BOTH_PADS),
        "target_fixed_pad_contacts": int(pad_contact_summary["fixed"]),
        "target_moving_pad_contacts": int(pad_contact_summary["moving"]),
        "target_pad_contact_details": pad_contact_summary["details"],
        "sane_height": sane_height,
        "approach_disturbed": approach_disturbed,
        "descend_disturbed": descend_disturbed,
        "target_disturb_xy_threshold": disturbed_threshold,
        "side_approach_target_xy": side_approach_target_xy,
        "pregrasp_target_xy": pregrasp_target_xy,
        "descend_target_xy": descend_target_xy,
        "close_pre_target_xy": close_pre_target_xy,
        "close_post_target_xy": close_post_target_xy,
        "final_target_xy": final_target_xy,
        "target_finger_contacts": contact_count,
        "close_contacts": close_contacts,
        "final_contacts": final_contacts,
        "close_gripper_q": close_gripper_q,
        "close_pad_distance": close_pad_distance,
        "close_pad_jaw_distance": close_pad_jaw_distance,
        "latched": latch is not None,
        "start_z": start_z,
        "lifted_z": lifted_z,
        "min_z": min_z,
        "final_z": final_z,
    }


def evaluate_shape(mujoco, Graspnet, shape_name: str, xml_path: Path, args) -> dict[str, object]:
    old_cwd = Path.cwd()
    try:
        os.chdir(xml_path.parent)
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)
        data.qpos[:6] = HOME
        data.ctrl[:6] = HOME
        mujoco.mj_forward(model, data)
        settle(mujoco, model, data)
    finally:
        os.chdir(old_cwd)

    if args.perception == "rgbd":
        if args.observation_mode == "active":
            perceived_raw = bridge.rgbd_target_point_cloud_multiview(mujoco, model, data)
        else:
            perceived_raw = bridge.rgbd_target_point_cloud(mujoco, model, data)
        target_points = np.asarray(perceived_raw["points"], dtype=float)
        stats = _cloud_stats(target_points)
        center = np.asarray(stats["center"], dtype=float) if stats["center"] is not None else None
        perceived = PerceivedTarget(
            mode=args.perception,
            target_cloud=perceived_raw["cloud"],
            target_points=target_points,
            scene_cloud=None,
            center=center,
            top=stats["top"],
            bottom=stats["bottom"],
            extent=stats["extent"],
            visible_point_count=int(len(target_points)),
            rgb=np.asarray(perceived_raw["rgb"]),
            mask=np.asarray(perceived_raw["mask"]),
        )
        if args.save_perception_preview is not None:
            preview = _preview_path(args.save_perception_preview, shape_name, getattr(args, "current_trial", 0))
            bridge.save_perception_preview(
                preview,
                perceived.rgb,
                perceived.mask,
                perceived.target_points,
            )
        if perceived.visible_point_count < args.min_target_points:
            return {
                "shape": shape_name,
                "xml": str(xml_path),
                "trial_seed": getattr(args, "current_trial_seed", None),
                "trial_setup": getattr(args, "current_trial_setup", None),
                "perception_mode": perceived.mode,
                "visible_point_count": perceived.visible_point_count,
                "observed_center": stats["center"],
                "observed_top": perceived.top,
                "observed_bottom": perceived.bottom,
                "observed_extent": perceived.extent,
                "observation_mode": args.observation_mode,
                "pose_mode": args.pose_mode,
                "pin_observation_objects": bool(args.pin_observation_objects),
                "pin_execution_target": bool(args.pin_execution_target),
                "view_count": int(perceived_raw.get("view_count", 1)),
                "views": perceived_raw.get("views", []),
                "candidate_count": 0,
                "attempted": 0,
                "success": False,
                "attempts": [{"reason": "target_not_visible"}],
            }
        cloud = perceived.target_cloud
        target_pose = _object_pose_from_center(perceived.center)
        execution_points = perceived.target_points
    else:
        cloud = bridge.scene_point_cloud(mujoco, model, data, ["target"], args.points_per_geom)
        target_pose = bridge.body_pose(mujoco, model, data, "target_body")
        target_points = np.asarray(cloud.points)
        stats = _cloud_stats(target_points)
        perceived = PerceivedTarget(
            mode=args.perception,
            target_cloud=cloud,
            target_points=target_points,
            scene_cloud=None,
            center=np.asarray(stats["center"], dtype=float) if stats["center"] is not None else None,
            top=stats["top"],
            bottom=stats["bottom"],
            extent=stats["extent"],
            visible_point_count=int(len(target_points)),
        )
        execution_points = None

    graspnet = Graspnet()
    poses, _, _ = graspnet.grasp_detection(cloud, {"target": target_pose})

    attempts = []
    success = False
    if args.candidate_index is None:
        if args.rank_candidates:
            ranked = rank_grasp_candidates(
                mujoco,
                model,
                data,
                poses,
                execution_points,
                args.perception,
                args.max_candidates,
                pose_mode=args.pose_mode,
            )
            candidates = [(rank.index, rank.pose, rank) for rank in ranked]
        else:
            candidates = [(index, np.asarray(pose), None) for index, pose in enumerate(poses[: args.max_candidates])]
    elif args.candidate_index < len(poses):
        candidates = [(args.candidate_index, np.asarray(poses[args.candidate_index]), None)]
    else:
        candidates = []
    for index, pose, rank in candidates:
        record_path = None
        if args.record_dir is not None:
            record_path = args.record_dir / f"{shape_name}-trial{getattr(args, 'current_trial', 0) + 1:02d}-candidate{index:02d}.gif"
        ok, info = attempt_candidate(
            mujoco,
            model,
            np.asarray(pose),
            target_points=execution_points,
            perception_mode=args.perception,
            preferred_jaw=None if rank is None else rank.jaw,
            preferred_engage=None if rank is None else rank.engage,
            preferred_gripper_rot=None if rank is None else rank.gripper_rot,
            pose_mode=args.pose_mode,
            gui=args.gui,
            hold_seconds=args.hold_seconds,
            latch_grasp=args.latch_grasp,
            pin_execution_target=args.pin_execution_target,
            show_collision=args.show_collision,
            record_path=record_path,
            record_every=args.record_every,
            record_width=args.record_width,
            record_height=args.record_height,
        )
        info["candidate_index"] = index
        if rank is not None:
            info.update(
                {
                    "ranking_score": rank.score,
                    "ranking_base_score": rank.base_score,
                    "ranking_center_penalty": rank.center_penalty,
                    "ranking_z_penalty": rank.z_penalty,
                    "ranking_pad_proxy_contacts_fixed": rank.pad_proxy_contacts_fixed,
                    "ranking_pad_proxy_contacts_moving": rank.pad_proxy_contacts_moving,
                    "ranking_pad_proxy_min_dist_fixed": rank.pad_proxy_min_dist_fixed,
                    "ranking_pad_proxy_min_dist_moving": rank.pad_proxy_min_dist_moving,
                    "ranking_pad_proxy_penalty": rank.pad_proxy_penalty,
                    "ranking_pad_proxy_entry_penalty": rank.pad_proxy_entry_penalty,
                    "ranking_pad_proxy_column_like": rank.pad_proxy_column_like,
                    "ranking_path_proxy_hits": rank.path_proxy_hits,
                    "ranking_path_proxy_min_dist": rank.path_proxy_min_dist,
                    "ranking_path_proxy_penalty": rank.path_proxy_penalty,
                    "ranking_center_distance": rank.center_distance,
                    "ranking_center_distance_norm": rank.center_distance_norm,
                    "ranking_feasible": rank.feasible,
                    "ranking_engage": rank.engage.tolist(),
                    "ranking_pose_mode": rank.pose_mode,
                    "ranking_gripper_rot": None if rank.gripper_rot is None else rank.gripper_rot.tolist(),
                    "ranking_approach": None if rank.approach is None else rank.approach.tolist(),
                    "ranking_binormal": None if rank.binormal is None else rank.binormal.tolist(),
                    "ranking_micro_inward_offset": rank.micro_inward_offset,
                    "ranking_micro_z_offset": rank.micro_z_offset,
                }
            )
        attempts.append(info)
        if ok:
            success = True
            break

    return {
        "shape": shape_name,
        "xml": str(xml_path),
        "trial_seed": getattr(args, "current_trial_seed", None),
        "trial_setup": getattr(args, "current_trial_setup", None),
        "perception_mode": perceived.mode,
        "visible_point_count": perceived.visible_point_count,
        "observed_center": stats["center"],
        "observed_top": perceived.top,
        "observed_bottom": perceived.bottom,
        "observed_extent": perceived.extent,
        "observation_mode": args.observation_mode,
        "pose_mode": args.pose_mode,
        "pin_observation_objects": bool(args.pin_observation_objects),
        "pin_execution_target": bool(args.pin_execution_target),
        "view_count": int(perceived_raw.get("view_count", 1)) if args.perception == "rgbd" else 0,
        "views": perceived_raw.get("views", []) if args.perception == "rgbd" else [],
        "candidate_count": len(poses),
        "rank_candidates": bool(args.rank_candidates) if args.candidate_index is None else False,
        "attempted": len(attempts),
        "success": success,
        "attempts": attempts,
    }


def aggregate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    names = []
    for row in rows:
        if row["shape"] not in names:
            names.append(row["shape"])
    summary = []
    for name in names:
        group = [row for row in rows if row["shape"] == name]
        wins = sum(1 for row in group if row["success"])
        summary.append({
            "shape": name,
            "trials": len(group),
            "successes": wins,
            "success_rate": wins / max(len(group), 1),
            "candidate_count_avg": float(np.mean([row["candidate_count"] for row in group])),
            "attempted_avg": float(np.mean([row["attempted"] for row in group])),
        })
    return summary


def write_summary_png(path: Path, rows: list[dict[str, object]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    summary = aggregate_rows(rows)
    names = [str(row["shape"]) for row in summary]
    values = [float(row["success_rate"]) for row in summary]
    colors = ["#2ca25f" if v > 0.5 else "#de2d26" for v in values]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(names, values, color=colors)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("success rate")
    ax.set_title("07 SO-101 GraspNet shape grasp test")
    for idx, row in enumerate(summary):
        label = f"{row['successes']}/{row['trials']}"
        ax.text(idx, 0.08 if values[idx] else 0.02, label, ha="center", va="bottom", rotation=90, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graspnet-root", type=Path, default=Path(os.environ.get("GRASPNET_ROOT", bridge.DEFAULT_GRASPNET_ROOT)))
    parser.add_argument(
        "--graspnet-checkpoint",
        type=Path,
        default=Path(os.environ.get("GRASPNET_CHECKPOINT", bridge.DEFAULT_GRASPNET_CHECKPOINT)),
    )
    parser.add_argument("--points-per-geom", type=int, default=3000)
    parser.add_argument("--max-candidates", type=int, default=12)
    parser.add_argument("--candidate-index", type=int)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--shapes", nargs="+", choices=sorted(SHAPES), default=list(SHAPES))
    parser.add_argument("--perception", choices=("rgbd", "privileged"), default=cfg.PERCEPTION_MODE)
    parser.add_argument("--observation-mode", choices=("active", "single"), default=cfg.OBSERVATION_MODE)
    parser.add_argument("--pose-mode", choices=("jaw_only", "full_pose"), default=cfg.POSE_MODE)
    parser.add_argument("--min-target-points", type=int, default=cfg.MIN_TARGET_POINTS)
    parser.add_argument(
        "--target-position-preset",
        choices=("none", "center", "left-edge", "right-edge"),
        default="none",
        help="Convenience target placement preset for single-object edge tests.",
    )
    parser.add_argument(
        "--use-target-obb",
        action="store_true",
        default=cfg.TARGET_VOLUME_GUIDES_EXECUTION,
        help="Use the estimated target OBB for execution/ranking and draw it in overlays.",
    )
    parser.add_argument(
        "--no-target-obb",
        action="store_false",
        dest="use_target_obb",
        help="Disable estimated OBB guidance; use only the raw RGB-D target cloud.",
    )
    parser.add_argument("--rank-candidates", action="store_true", default=cfg.RANK_CANDIDATES_BY_STABILITY)
    parser.add_argument("--no-rank-candidates", action="store_false", dest="rank_candidates")
    parser.add_argument("--save-perception-preview", type=Path)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--show-collision", action="store_true")
    parser.add_argument("--hold-seconds", type=float, default=3.0)
    parser.add_argument("--latch-grasp", action="store_true")
    parser.add_argument(
        "--pin-observation-objects",
        action="store_true",
        help="Recorded for parity with GUI; evaluate multiview does not step physics during observation.",
    )
    parser.add_argument(
        "--pin-execution-target",
        action="store_true",
        help="Debug only: keep the target freejoint fixed during approach/descend before closing.",
    )
    parser.add_argument("--soft-grip-contact", action="store_true")
    parser.add_argument(
        "--robust-randomization",
        action="store_true",
        help="Enable randomized target initial pose and slight target physics perturbations.",
    )
    parser.add_argument("--randomize-target-pose", action="store_true")
    parser.add_argument("--randomize-physics", action="store_true")
    parser.add_argument("--target-x-range", nargs=2, type=float, default=cfg.RANDOM_TARGET_X_RANGE)
    parser.add_argument("--target-y-range", nargs=2, type=float, default=cfg.RANDOM_TARGET_Y_RANGE)
    parser.add_argument("--target-yaw-deg-range", nargs=2, type=float, default=cfg.RANDOM_TARGET_YAW_DEG_RANGE)
    parser.add_argument("--target-mass-range", nargs=2, type=float, default=cfg.RANDOM_TARGET_MASS_RANGE)
    parser.add_argument(
        "--target-friction-slide-range",
        nargs=2,
        type=float,
        default=cfg.RANDOM_TARGET_FRICTION_SLIDE_RANGE,
    )
    parser.add_argument(
        "--target-friction-torsion-range",
        nargs=2,
        type=float,
        default=cfg.RANDOM_TARGET_FRICTION_TORSION_RANGE,
    )
    parser.add_argument(
        "--target-friction-roll-range",
        nargs=2,
        type=float,
        default=cfg.RANDOM_TARGET_FRICTION_ROLL_RANGE,
    )
    parser.add_argument("--gfc", type=float, default=GFC)
    parser.add_argument("--grip-open", type=float, default=GRIP_OPEN)
    parser.add_argument("--close-steps", type=int, default=CLOSE_STEPS)
    parser.add_argument("--grasp-gap", type=float, default=GRASP_GAP)
    parser.add_argument("--grasp-z-bias", type=float, default=GRASP_Z_BIAS)
    parser.add_argument("--move-step", type=float, default=MOVE_STEP)
    parser.add_argument("--lift-step", type=float, default=LIFT_STEP)
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--record-every", type=int, default=40)
    parser.add_argument("--record-width", type=int, default=480)
    parser.add_argument("--record-height", type=int, default=360)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "shape_eval.json")
    parser.add_argument("--summary-png", type=Path, default=RESULTS_DIR / "shape_eval.png")
    args = parser.parse_args()
    if args.robust_randomization:
        args.randomize_target_pose = True
        args.randomize_physics = True
    apply_target_position_preset(args)
    if args.robust_randomization and args.perception != "rgbd":
        raise SystemExit("--robust-randomization is only allowed with --perception rgbd")
    cfg.TARGET_VOLUME_GUIDES_EXECUTION = bool(args.use_target_obb)
    cfg.TARGET_OBB_OVERLAY = bool(args.use_target_obb)
    apply_runtime_params(args)
    output_path = args.output.resolve()
    summary_png = args.summary_png.resolve()
    if args.record_dir is not None:
        args.record_dir = args.record_dir.resolve()
    if args.save_perception_preview is not None:
        args.save_perception_preview = args.save_perception_preview.resolve()

    mujoco = bridge.require_mujoco()
    _, Graspnet = bridge.load_graspnet(args.graspnet_root.resolve(), args.graspnet_checkpoint.resolve())

    scene_dir = SCRIPT_DIR / "model"
    rows = []
    for shape_index, shape in enumerate(args.shapes):
        for trial in range(args.trials):
            trial_seed = int(args.seed + shape_index * 1000 + trial)
            np.random.seed(trial_seed)
            rng = np.random.default_rng(trial_seed)
            trial_setup = sample_trial_setup(args, SHAPES[shape], rng)
            randomized = bool(args.randomize_target_pose or args.randomize_physics)
            xml_stem = f"{shape}_trial{trial + 1:03d}" if randomized else shape
            xml_path = make_shape_xml(
                shape,
                SHAPES[shape],
                scene_dir,
                soft_grip_contact=args.soft_grip_contact,
                trial_setup=trial_setup,
                xml_stem=xml_stem,
            )
            args.current_trial = trial
            args.current_trial_seed = trial_seed
            args.current_trial_setup = trial_setup
            print(f"\n=== {shape} trial {trial + 1}/{args.trials} ===")
            row = evaluate_shape(mujoco, Graspnet, shape, xml_path, args)
            row["trial"] = trial
            rows.append(row)
            print(
                f"{shape} trial {trial + 1}: success={row['success']} "
                f"candidates={row['candidate_count']} attempted={row['attempted']}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "params": runtime_params(),
        "perception_mode": args.perception,
        "observation_mode": args.observation_mode,
        "pose_mode": args.pose_mode,
        "pin_observation_objects": bool(args.pin_observation_objects),
        "pin_execution_target": bool(args.pin_execution_target),
        "min_target_points": args.min_target_points,
        "randomization": {
            "robust_randomization": bool(args.robust_randomization),
            "randomize_target_pose": bool(args.randomize_target_pose),
            "randomize_physics": bool(args.randomize_physics),
            "target_x_range": list(args.target_x_range),
            "target_y_range": list(args.target_y_range),
            "target_yaw_deg_range": list(args.target_yaw_deg_range),
            "target_mass_range": list(args.target_mass_range),
            "target_friction_slide_range": list(args.target_friction_slide_range),
            "target_friction_torsion_range": list(args.target_friction_torsion_range),
            "target_friction_roll_range": list(args.target_friction_roll_range),
        },
        "trials": rows,
        "summary": aggregate_rows(rows),
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary_png(summary_png, rows)
    print("\nSummary:")
    for row in payload["summary"]:
        print(f"  {row['shape']}: {row['successes']}/{row['trials']} = {row['success_rate']:.2f}")
    print(f"\nSaved: {output_path}")
    print(f"Summary: {summary_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
