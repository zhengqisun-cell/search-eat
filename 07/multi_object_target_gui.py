"""Multi-object target grasp demo for GraspSight-07.

The selected target is colored magenta so the current RGB-D perception path can
identify it without privileged geometry. Other objects are differently colored
distractors. MuJoCo target truth is used only for final success/disturbance
evaluation.
"""

from __future__ import annotations

import argparse
import os
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import config as cfg
import evaluate_grasp_shapes as eval_shapes
import graspnet_from_mujoco as bridge
import random_shape_best_grasp_gui as gui_demo


SCRIPT_DIR = Path(__file__).resolve().parent
BASE_XML = SCRIPT_DIR / "model" / "grasp_scene.xml"


DISTRACTOR_MATERIALS = [
    ("obj_red", "0.85 0.10 0.10 1"),
    ("obj_green", "0.10 0.72 0.18 1"),
    ("obj_blue", "0.08 0.22 0.90 1"),
    ("obj_yellow", "0.95 0.82 0.08 1"),
    ("obj_cyan", "0.05 0.75 0.80 1"),
    ("obj_orange", "0.95 0.42 0.08 1"),
    ("obj_white", "0.88 0.88 0.82 1"),
    ("obj_purple", "0.45 0.18 0.80 1"),
]


@dataclass
class ObjectSpec:
    name: str
    shape: str
    material: str
    pos: np.ndarray
    yaw: float
    radius: float


def make_parser() -> argparse.ArgumentParser:
    parser = gui_demo.make_runtime_parser()
    parser.description = "Random multi-object target grasp demo."
    parser.set_defaults(shape="random", trials=1, randomize_target_pose=False, randomize_physics=False)
    parser.add_argument("--object-count", type=int, default=7, help="Total objects in the scene, including the target.")
    parser.add_argument("--workspace-x-range", nargs=2, type=float, default=(0.245, 0.325))
    parser.add_argument("--workspace-y-range", nargs=2, type=float, default=(-0.145, 0.145))
    parser.add_argument("--min-object-gap", type=float, default=0.012)
    parser.add_argument("--disturb-threshold", type=float, default=0.018, help="Max allowed non-target xy displacement in meters.")
    parser.add_argument("--multi-seed", type=int, default=None, help="Scene layout seed. Defaults to --seed/base seed.")
    return parser


def shape_radius(spec: dict[str, object]) -> float:
    values = [float(value) for value in str(spec["size"]).split()]
    typ = str(spec["type"])
    if typ == "box":
        return float(np.linalg.norm(values[:2]))
    if typ == "sphere":
        return values[0]
    if typ in {"cylinder", "capsule"}:
        return values[0]
    if typ == "ellipsoid":
        return float(max(values[0], values[1]))
    return 0.02


def sample_layout(args, rng: np.random.Generator) -> tuple[str, list[ObjectSpec]]:
    count = max(int(args.object_count), 6)
    shape_names = list(eval_shapes.SHAPES)
    rng.shuffle(shape_names)
    while len(shape_names) < count:
        shape_names.extend(list(eval_shapes.SHAPES))
    target_shape = str(args.shape if args.shape != "random" else shape_names[0])
    selected_shapes = [target_shape] + [name for name in shape_names if name != target_shape][: count - 1]
    objects: list[ObjectSpec] = []
    for index, shape_name in enumerate(selected_shapes):
        spec = eval_shapes.SHAPES[shape_name]
        radius = shape_radius(spec)
        half_z = float(spec["half_z"])
        for _ in range(400):
            if index == 0:
                x = rng.uniform(float(args.target_x_range[0]), float(args.target_x_range[1]))
                y = rng.uniform(float(args.target_y_range[0]), float(args.target_y_range[1]))
            else:
                x = rng.uniform(float(args.workspace_x_range[0]), float(args.workspace_x_range[1]))
                y = rng.uniform(float(args.workspace_y_range[0]), float(args.workspace_y_range[1]))
            pos = np.array([x, y, cfg.PLAT_TOP + half_z + 0.001], dtype=float)
            if all(np.linalg.norm(pos[:2] - obj.pos[:2]) >= radius + obj.radius + float(args.min_object_gap) for obj in objects):
                break
        else:
            raise RuntimeError("could not sample a non-overlapping multi-object layout")
        material = "targetmat" if index == 0 else DISTRACTOR_MATERIALS[(index - 1) % len(DISTRACTOR_MATERIALS)][0]
        objects.append(
            ObjectSpec(
                name="target" if index == 0 else f"distractor_{index:02d}",
                shape=shape_name,
                material=material,
                pos=pos,
                yaw=float(rng.uniform(-np.pi, np.pi)),
                radius=radius,
            )
        )
    rng.shuffle(objects)
    objects.sort(key=lambda item: 0 if item.name == "target" else 1)
    return target_shape, objects


def add_materials(root) -> None:
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    existing = {mat.get("name") for mat in asset.findall("material")}
    for name, rgba in DISTRACTOR_MATERIALS:
        if name not in existing:
            ET.SubElement(asset, "material", {"name": name, "rgba": rgba})


def add_object_body(worldbody, obj: ObjectSpec, body_name: str, geom_name: str, joint_name: str) -> None:
    spec = eval_shapes.SHAPES[obj.shape]
    body = ET.SubElement(
        worldbody,
        "body",
        {
            "name": body_name,
            "pos": f"{obj.pos[0]:.6f} {obj.pos[1]:.6f} {obj.pos[2]:.6f}",
        },
    )
    qw, qx, qy, qz = eval_shapes._yaw_quat_wxyz(obj.yaw)
    body.set("quat", f"{qw:.9f} {qx:.9f} {qy:.9f} {qz:.9f}")
    ET.SubElement(body, "freejoint", {"name": joint_name})
    ET.SubElement(
        body,
        "geom",
        {
            "name": geom_name,
            "type": str(spec["type"]),
            "size": str(spec["size"]),
            "material": obj.material,
            "mass": "0.060000" if obj.name == "target" else "0.075000",
            "friction": "6.0 0.1 0.003" if obj.name == "target" else "3.0 0.05 0.002",
            "priority": "1",
            "condim": "6",
            "solref": "0.0025 1",
            "solimp": "0.995 0.999 0.0001",
        },
    )


def make_multi_object_xml(args, trial_index: int) -> tuple[Path, str, list[ObjectSpec]]:
    seed = int((args.multi_seed if args.multi_seed is not None else args.base_seed) + trial_index)
    rng = np.random.default_rng(seed)
    target_shape, objects = sample_layout(args, rng)
    tree = ET.parse(BASE_XML)
    root = tree.getroot()
    include = root.find("include")
    if include is not None:
        include.set("file", "so101_new_calib.xml")
    add_materials(root)
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("worldbody not found")
    for body in list(worldbody.findall("body")):
        name = body.get("name")
        if name == "target_body" or str(name).startswith("obst_") or str(name).startswith("distractor_body_"):
            worldbody.remove(body)
    for obj in objects:
        if obj.name == "target":
            add_object_body(worldbody, obj, "target_body", "target", "target_free")
        else:
            suffix = obj.name.removeprefix("distractor_")
            add_object_body(worldbody, obj, f"distractor_body_{suffix}", f"distractor_geom_{suffix}", f"distractor_free_{suffix}")
    path = SCRIPT_DIR / "model" / f"generated_multi_trial{trial_index + 1:03d}.xml"
    tree.write(path, encoding="unicode")
    return path, target_shape, objects


def freejoint_positions(model, data, names: list[str]) -> dict[str, np.ndarray]:
    positions = {}
    for name in names:
        joint_id = model.joint(name).id
        qadr = int(model.jnt_qposadr[joint_id])
        positions[name] = data.qpos[qadr:qadr + 3].copy()
    return positions


def max_distractor_displacement(initial: dict[str, np.ndarray], final: dict[str, np.ndarray]) -> float:
    if not initial:
        return 0.0
    return float(max(np.linalg.norm(final[name][:2] - initial[name][:2]) for name in initial))


def run_trial(mujoco, Graspnet, args, trial_index: int) -> bool:
    xml_path, target_shape, objects = make_multi_object_xml(args, trial_index)
    gui_demo.print_stage(
        "multi setup",
        {
            "trial": f"{trial_index + 1}/{args.trials}",
            "target_shape": target_shape,
            "objects": len(objects),
        },
    )
    for obj in objects:
        gui_demo.print_stage(
            "object",
            {
                "role": obj.name,
                "shape": obj.shape,
                "material": obj.material,
                "x": float(obj.pos[0]),
                "y": float(obj.pos[1]),
            },
        )

    old_cwd = Path.cwd()
    try:
        os.chdir(xml_path.parent)
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)
        gui_demo.settle_home(mujoco, model, data)
    finally:
        os.chdir(old_cwd)

    viewer_cm = None
    viewer = None
    understanding = None
    if not args.no_gui:
        if args.understanding_window:
            understanding = gui_demo.UnderstandingWindow(enabled=True)
            if understanding.enabled:
                understanding.update(stage="init")
        viewer_cm, viewer = gui_demo.launch_live_viewer(mujoco, model, data, args)

    distractor_joints = [f"distractor_free_{obj.name.removeprefix('distractor_')}" for obj in objects if obj.name != "target"]
    initial_distractors = freejoint_positions(model, data, distractor_joints)
    try:
        cloud, target_pose, target_points, visible_points, views = gui_demo.perceive_target(
            mujoco,
            model,
            data,
            args,
            viewer=viewer,
            understanding=understanding,
        )
        gui_demo.print_stage("compute candidates", {"visible_points": visible_points})
        poses = gui_demo.graspnet_candidates(Graspnet, cloud, target_pose)
        if not poses:
            raise RuntimeError("GraspNet produced no candidates")
        choice = gui_demo.select_candidate_with_physics(mujoco, model, data, poses, target_points, args)
        context = gui_demo.overlay_context(
            f"multi:{target_shape}",
            args,
            visible_points,
            len(poses),
            choice,
            target_points,
            cloud,
            views,
        )

        def status_callback(stage: str, fields: dict[str, object] | None = None) -> None:
            gui_demo.print_stage(stage, fields)
            if understanding is not None:
                colors = np.asarray(cloud.colors, dtype=float) if hasattr(cloud, "colors") else None
                understanding.update(
                    stage=stage,
                    points=target_points,
                    colors=colors,
                    frustums=gui_demo.view_frustums(mujoco, model, data, views),
                    choice=choice,
                )

        ok, info = eval_shapes._attempt_candidate_live(
            mujoco,
            model,
            data,
            choice.pose,
            target_points=target_points,
            perception_mode=args.perception,
            preferred_jaw=choice.jaw,
            preferred_engage=choice.engage,
            preferred_gripper_rot=choice.gripper_rot,
            pose_mode=args.pose_mode,
            overlay_context=context,
            status_callback=status_callback if args.enhanced_gui else None,
            viewer=viewer,
            hold_seconds=args.hold_seconds,
            latch_grasp=args.latch_grasp,
            pin_execution_target=args.pin_execution_target,
        )
        final_distractors = freejoint_positions(model, data, distractor_joints)
        disturbance = max_distractor_displacement(initial_distractors, final_distractors)
        undisturbed = disturbance <= float(args.disturb_threshold)
        gui_demo.print_stage(
            "multi result",
            {
                "grasp_success": ok,
                "reason": info.get("reason"),
                "max_distractor_xy": disturbance,
                "undisturbed": undisturbed,
            },
        )
        return bool(ok and undisturbed)
    finally:
        if viewer_cm is not None:
            viewer_cm.__exit__(None, None, None)
        if understanding is not None:
            understanding.close()


def main() -> int:
    parser = make_parser()
    args = parser.parse_args()
    args.graspnet_root = args.graspnet_root.resolve()
    args.graspnet_checkpoint = args.graspnet_checkpoint.resolve()
    if args.gui_glfw_platform != "auto":
        os.environ["GLFW_PLATFORM"] = args.gui_glfw_platform
    if args.trials < 1:
        raise SystemExit("--trials must be >= 1")
    if args.object_count < 6:
        raise SystemExit("--object-count must be >= 6")
    args.base_seed = int(args.seed if args.seed is not None else random.SystemRandom().randrange(1, 2**31))
    eval_shapes.apply_runtime_params(args)
    gui_demo.prepare_gui_gl_env(args)
    np.random.seed(args.base_seed)
    mujoco = bridge.require_mujoco()
    _, Graspnet = bridge.load_graspnet(args.graspnet_root, args.graspnet_checkpoint)
    results = []
    for trial_index in range(args.trials):
        results.append(run_trial(mujoco, Graspnet, args, trial_index))
    successes = sum(bool(ok) for ok in results)
    gui_demo.print_stage("multi summary", {"successes": successes, "trials": args.trials, "rate": successes / len(results)})
    if args.trials == 1:
        return 0 if results[0] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
