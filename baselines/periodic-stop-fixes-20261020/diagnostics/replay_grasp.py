"""Diagnostic replay of the grasp descend+close phase only (no planner, no GPU).

Usage: python -I replay_grasp.py <runtime_dir> <cases.json> <result.json> <case_id> [obstacle_shift_json]
Arm is teleported to the start of the recorded grasp descent; the approach is skipped.
Clearance is stubbed (always clear) - only the physical close is under test.
"""
import json
import sys
from pathlib import Path

runtime, cases_path, result_path, case_id = sys.argv[1:5]
shifts = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
sys.path.insert(0, runtime)

import mujoco
import numpy as np


class _NoRenderer:
    def __init__(self, *a, **k):
        pass

    def close(self):
        pass


mujoco.Renderer = _NoRenderer
import simulation  # noqa: E402
from planning import GraspPose, TargetBelief  # noqa: E402

case = next(c for c in json.load(open(cases_path)) if c["case_id"] == case_id)
result = json.load(open(result_path))

spec = mujoco.MjSpec.from_file(str(Path(runtime) / "scene.xml"))
for g in case["environment"]["geoms"]:
    if g["body"] == "world":
        geom = spec.geom(g["name"])
        geom.pos, geom.size, geom.friction = g["pos"], g["size"], g["friction"]
        geom.solref, geom.solimp = g["solref"], g["solimp"]
        continue
    body = spec.worldbody.add_body(name=g["body"], pos=g["body_pos"], quat=g["body_quat"])
    body.mass = g["mass"]
    body.inertia = g["inertia"]
    body.ipos = g["inertial_pos"]
    body.iquat = g["inertial_quat"]
    body.explicitinertial = True
    for j in g["joints"]:
        if j["type"] == 0:
            body.add_freejoint(name=j["name"])
        else:
            body.add_joint(name=j["name"], type=j["type"], axis=j["axis"], pos=j["pos"])
    body.add_geom(name=g["name"], type=g["type"], size=g["size"], rgba=g["rgba"], friction=g["friction"],
                  solref=g["solref"], solimp=g["solimp"], condim=g["condim"], contype=g["contype"],
                  conaffinity=g["conaffinity"], margin=g["margin"], gap=g["gap"], priority=g["priority"],
                  solmix=g["solmix"], group=g["group"])

robot = simulation.Simulation(spec, arm_motion="ideal")
m, d = robot.model, robot.data
tq = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "target_free")]
for name, value in shifts.items():  # e.g. pushed obstacle displacement, target perturbation
    if name == "target_dx":
        d.qpos[tq] += value
    elif name == "target_dy":
        d.qpos[tq + 1] += value
    elif name == "target_yaw_deg":
        a = np.deg2rad(value) / 2
        d.qpos[tq + 3:tq + 7] = [np.cos(a), 0, 0, np.sin(a)]
    else:
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)]] = value
mujoco.mj_forward(m, d)
# let free target settle
for _ in range(500):
    simulation.step_arm(m, d, d.qpos[:6].copy(), arm_motion="ideal")

gc = result["grasp_command"]
pose = GraspPose(np.array(gc["pose"]["position"]), np.array(gc["pose"]["rotation"]))
t = gc["target"]
target = TargetBelief(t["identifier"], np.array(t["center"]), np.array(t["rotation"]), t["side"],
                      t["position_error"], t["timestamp"], np.array(t["position_error_xyz"]))
end = np.array(gc["end"])
clear = lambda q, **kw: 1.0

# Plan once from the folded pose to obtain the descent start, then teleport there.
status = robot.preview_grasp(pose, end, target, clearance=clear)
print("preview:", status.status, status.reason)
start = robot._prepared_grasp["descent"][0].copy()
d.qpos[:6] = start
d.ctrl[:] = start
mujoco.mj_forward(m, d)
status = robot.preview_grasp(pose, end, target, clearance=clear)
print("preview@descent:", status.status, status.reason, "approach len", len(robot._prepared_grasp["approach"]))
prep = robot._prepared_grasp
print("jaw angles: opened %.5f  reference %.5f  close_end %.5f" % (prep["close"][0, 5], prep["reference"], prep["close"][-1, 5]))

ids = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("fixed_pad_col", "moving_pad_col", "target_col")}
pad_name = {ids["fixed_pad_col"]: "fixed", ids["moving_pad_col"]: "moving"}
tbody = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target")
log = []
orig_step = robot._step


def logged_step(reference=None):
    orig_step(reference)
    f = np.empty(6)
    forces = {"fixed": 0.0, "moving": 0.0}
    other = []
    for i in range(d.ncon):
        c = d.contact[i]
        pair = {int(c.geom1), int(c.geom2)}
        mujoco.mj_contactForce(m, d, i, f)
        if ids["target_col"] in pair:
            o = (pair - {ids["target_col"]}).pop() if len(pair) > 1 else None
            if o in pad_name:
                forces[pad_name[o]] += max(0.0, f[0])
            else:
                other.append((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, o), round(float(f[0]), 4)))
    robot_pairs = []
    for i in range(d.ncon):
        c = d.contact[i]
        if ids["target_col"] in (int(c.geom1), int(c.geom2)):
            o = int(c.geom2) if int(c.geom1) == ids["target_col"] else int(c.geom1)
            robot_pairs.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, o))
    log.append(dict(t=float(d.time), jaw=float(d.qpos[5]), cmd=float(d.ctrl[5]), **forces, other=other,
                    pairs=sorted(set(robot_pairs)), target=d.xpos[tbody].copy().tolist(),
                    tquat=d.xquat[tbody].copy().tolist()))


robot._step = logged_step
target0 = d.xpos[tbody].copy()
res = robot.move_grasp(pose, end, target, clearance=clear)
import os
if os.environ.get("DUMP"):
    json.dump(log, open(os.environ["DUMP"], "w"))
print("RESULT:", res.status, res.reason)
print("report:", json.dumps(robot.grasp_report, ensure_ascii=False, default=str)[:600])
closes = [e for e in robot.grasp_report["stages"] if e["stage"] == "grasp_close"]
tc = closes[0]["time"] if closes else None
print("target start", np.round(target0 * 1000, 3), "belief center", np.round(np.array(t["center"]) * 1000, 3))
if tc is not None:
    sub = [e for e in log if e["t"] >= tc - 1e-9]
    for k in range(0, len(sub), max(1, len(sub) // 40)):
        e = sub[k]
        print("t+%.3f jaw=%.5f fixed=%.4f moving=%.4f tgt(mm)=%s other=%s" % (
            e["t"] - tc, e["jaw"], e["fixed"], e["moving"], np.round(np.array(e["target"]) * 1000, 3), e["other"][:2]))
    e = sub[-1]
    print("END t+%.3f jaw=%.5f fixed=%.4f moving=%.4f tgt(mm)=%s" % (e["t"] - tc, e["jaw"], e["fixed"], e["moving"], np.round(np.array(e["target"]) * 1000, 3)))
    pre = [e for e in log if e["t"] < tc]
    touch = [e for e in pre if e["fixed"] > 0 or e["moving"] > 0 or e["other"]]
    print("contacts before close:", len(touch), touch[:3])
    print("target moved during descent (mm):", np.round((np.array(pre[-1]["target"]) - target0) * 1000, 3) if pre else None)
