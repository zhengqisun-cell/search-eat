"""Run run_task on a case scene until a simulated-time limit or the first push, logging every scan decision.

Usage: MUJOCO_GL=osmesa python -I run_until.py <runtime_dir> <cases.json> <case_id> <stop_sim_s> <out.jsonl>
Logs one row per PlatformScan.update call (time, decision status, view key, phase, target, candidates)
plus run_task events. No algorithm changes; only wrappers that record arguments/returns.
"""
import hashlib
import json
import sys
from pathlib import Path

if __name__ != "__main__":
    raise ImportError("diagnostic script; do not import (multiprocessing spawn guard)")
runtime, cases_path, case_id, stop_at, out_path = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
sys.path.insert(0, runtime)
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import planning  # noqa: E402
import simulation  # noqa: E402

case = next(c for c in json.load(open(cases_path)) if c["case_id"] == case_id)
spec = mujoco.MjSpec.from_file(str(Path(runtime) / "scene.xml"))
for g in case["environment"]["geoms"]:
    if g["body"] == "world":
        geom = spec.geom(g["name"])
        geom.pos, geom.size, geom.friction = g["pos"], g["size"], g["friction"]
        geom.solref, geom.solimp, geom.rgba = g["solref"], g["solimp"], g["rgba"]
        if g.get("material"):
            geom.material = g["material"]["name"]
        continue
    body = spec.worldbody.add_body(name=g["body"], pos=g["body_pos"], quat=g["body_quat"])
    body.mass, body.inertia = g["mass"], g["inertia"]
    body.ipos, body.iquat, body.explicitinertial = g["inertial_pos"], g["inertial_quat"], True
    for j in g["joints"]:
        if j["type"] == 0:
            body.add_freejoint(name=j["name"])
        else:
            body.add_joint(name=j["name"], type=j["type"], axis=j["axis"], pos=j["pos"])
    body.add_geom(name=g["name"], type=g["type"], size=g["size"], rgba=g["rgba"], friction=g["friction"],
                  solref=g["solref"], solimp=g["solimp"], condim=g["condim"], contype=g["contype"],
                  conaffinity=g["conaffinity"], margin=g["margin"], gap=g["gap"], priority=g["priority"],
                  solmix=g["solmix"], group=g["group"])

out = open(out_path, "w")


def emit(row):
    out.write(json.dumps(row, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    out.flush()


class Stop(Exception):
    pass


original_update = planning.PlatformScan.update


def update(self, observation, motion=None):
    decision = original_update(self, observation, motion)
    t = float(observation.timestamp)
    tc = getattr(self, "_target_cells", None)
    emit(dict(kind="update", t=round(t, 4), phase=self.phase, status=decision.status,
              view=getattr(decision, "view_key", None), reason=decision.reason,
              goal=None if decision.joint_goal is None else np.round(decision.joint_goal, 6).tolist(),
              target=None if self.target is None else np.round(self.target.center, 6).tolist(),
              candidates=len(self.target_candidates or []),
              grid_sha=None if self.grid is None else hashlib.sha256(np.asarray(self.grid.states).tobytes()).hexdigest()[:12],
              tcells_sha=None if tc is None else hashlib.sha256(np.asarray(tc).tobytes()).hexdigest()[:12],
              coverage=round(float(self.coverage), 6) if self.coverage is not None else None,
              obstacles=[(o.identifier, np.round(o.minimum, 5).tolist(), np.round(o.maximum, 5).tolist())
                         for o in self.obstacles]))
    if t >= stop_at:
        raise Stop()
    return decision


planning.PlatformScan.update = update
simulation.PlatformScan = planning.PlatformScan


def on_event(stage, payload):
    emit(dict(kind="event", stage=stage, payload=str(payload)[:300]))
    if stage in ("push_planning", "push_approach", "grasp_planned"):
        raise Stop()


try:
    simulation.run_task(scene=spec, arm_motion="ideal", max_pushes=6, max_planning_attempts=6, on_event=on_event)
except Stop:
    emit(dict(kind="stopped"))
