#!/usr/bin/env python3
"""Run resumable end-to-end acceptance tests for Easy/Median tasks.

Input contract:
    One or more named benchmark cases and a deterministic seed range. Each
    child run uses the observation-limited geometric and heuristic active-view
    policies, then executes perception, GraspNet, optional clear actions, and
    physical grasping.

Output contract:
    The output directory contains one console log per case/seed, run_records.json,
    summary.json, summary.csv, and summary.md. Per-run JSON, source/scene hashes,
    lift evidence, and process status are required for resumable results.
    输入场景及场景种子，固定运行种子；输出逐回合日志、JSON、指纹和汇总。
    只有真实稳定抬升才算完整成功，曝光成功不算；模型异常会暂停整个批次。

This evaluator never enables --active-view-only or physical/oracle candidate
selection. MuJoCo truth remains available only to the child runner's offline
failure attribution and is not a policy input.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Iterable
import xml.etree.ElementTree as ET

ROOT_07 = Path(__file__).resolve().parent.parent
if str(ROOT_07) not in sys.path:
    sys.path.insert(0, str(ROOT_07))

from scenes.generate import CASES, build_case_xml, instantiate_case  # noqa: E402
from core import config as cfg  # noqa: E402


DEFAULT_OUTPUT_ROOT = ROOT_07 / "results" / "end_to_end"
FINAL_RESULT_RE = re.compile(
    r"^success=(?P<success>True|False),\s*"
    r"reason=(?P<reason>[^,]+),\s*"
    r"contacts=(?P<contacts>[^,]+),\s*"
    r"non_target_contacts=(?P<non_target_contacts>\d+),\s*"
    r"non_target_motion=(?P<non_target_motion>\d+),\s*"
    r"(?:episode_non_target_contacts=\d+,\s*"
    r"episode_non_target_motion=\d+,\s*)?"
    r"pushes=(?P<pushes>\d+)"
    r"(?:,\s*relocations=(?P<relocations>\d+),\s*grasp_attempts=(?P<grasp_attempts>\d+))?"
    r"(?:,\s*close_attempts=\d+,\s*one_shot_grasp=(?:True|False))?\s*$",
    re.MULTILINE,
)
ATTEMPT_RESULT_RE = re.compile(
    r"^\[gui stage\] attempt failed \| .*?"
    r"non_target_contacts=(?P<non_target_contacts>\d+),\s*"
    r"non_target_motion=(?P<non_target_motion>\d+)\s*$",
    re.MULTILINE,
)


@dataclass(frozen=True)
class RunResult:
    """Machine-readable result for one complete case/seed execution."""

    case: str
    seed: int | None
    success: bool
    reason: str
    contacts: int | None
    non_target_contacts: int
    non_target_motion: int
    attempt_non_target_contacts: int
    attempt_non_target_motion: int
    pushes: int
    returncode: int | None
    runtime_seconds: float
    crashed: bool
    timed_out: bool
    reused: bool
    log_path: str
    command: list[str]
    relocations: int = 0
    grasp_attempts: int = 0
    runtime_seed: int = 0
    category: str = "task_failure"
    result_json_path: str = ""
    fingerprint: str = ""
    json_sha256: str = ""
    scene_sha256: str = ""
    scene_audit: dict = field(default_factory=dict)
    stage_seconds: dict = field(default_factory=dict)
    scan_count: int = 0
    retreat_count: int = 0
    generated_candidates: int = 0
    lift_evidence: list = field(default_factory=list)
    geometry_audit: list = field(default_factory=list)
    platform_audit: list = field(default_factory=list)
    motion_audit: dict = field(default_factory=dict)
    failure_stage: str = ""


def file_sha256(path: Path) -> str:
    """Hash file content without loading large diagnostics into memory. / 分块计算文件校验和。"""

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def runtime_fingerprint() -> dict:
    """Identify the actual production tree, including dirty changes. / 标识实际运行代码及未提交修改。"""

    files = [ROOT_07 / name for name in ("main.py", "workflow.py", "run.sh")]
    for directory in ("core", "scenes"):
        files.extend((ROOT_07 / directory).glob("*.py"))
    files.extend(p for p in (ROOT_07 / "core" / "model").rglob("*") if p.is_file())
    hashes = {str(p.relative_to(ROOT_07)): file_sha256(p) for p in sorted(files)}
    hashes["tools/evaluate_end_to_end.py"] = file_sha256(Path(__file__))
    return {
        "files": hashes,
        "sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
    }


def audit_initial_scene(xml_path: Path) -> dict:
    """Audit initial box overlap offline; overhang alone is not invalid. / 离线审计初始穿透，单纯悬边不算无效。"""

    root = ET.parse(xml_path).getroot()
    platform = root.find("./worldbody/geom[@name='platform']")
    if platform is None:
        raise ValueError("generated scene has no platform")
    pp = [float(v) for v in platform.get("pos").split()]
    ph = [float(v) for v in platform.get("size").split()]
    objects = []
    overhangs = []
    for body in root.findall("./worldbody/body"):
        for geom in body.findall("geom"):
            name = geom.get("name", "")
            if name != "target" and not name.startswith("clutter_"):
                continue
            if geom.get("type") != "box" or body.get("quat") or geom.get("quat"):
                raise ValueError("initial audit requires the frozen axis-aligned box generator")
            pos = [float(v) for v in body.get("pos").split()]
            half = [float(v) for v in geom.get("size").split()]
            objects.append((name, pos, half))
            outside = max(max(pp[k] - ph[k] - (pos[k] - half[k]), pos[k] + half[k] - pp[k] - ph[k]) for k in (0, 1))
            if outside > 1e-6:
                overhangs.append({"object": name, "overhang_m": outside})
    penetrations = []
    for index, (name, pos, half) in enumerate(objects):
        for other, op, oh in objects[index + 1:]:
            depths = [min(pos[k] + half[k], op[k] + oh[k]) - max(pos[k] - half[k], op[k] - oh[k]) for k in range(3)]
            if min(depths) > 1e-6:
                penetrations.append({"objects": [name, other], "overlap_xyz_m": depths})
    return {"valid": not penetrations, "penetrations": penetrations, "overhangs": overhangs, "truth_usage": "offline_initial_audit_only"}


def gpu_preflight(thinkgrasp_root: Path, runtime_seed: int) -> dict:
    """Exercise CUDA and the real GraspNet proposal path once. / 执行 CUDA 与真实 GraspNet 候选预检。"""

    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT_07 / "core"))
    from graspnet_from_mujoco import load_thinkgrasp
    from graspnet_session import get_graspnet_session

    if not torch.cuda.is_available():
        raise RuntimeError("cuda_unavailable")
    np.random.seed(runtime_seed)
    torch.manual_seed(runtime_seed)
    torch.ones(1, device="cuda").sum().item()
    o3d, graspnet_class = load_thinkgrasp(thinkgrasp_root)
    axis = np.linspace(-0.012, 0.012, 25)
    a, b = np.meshgrid(axis, axis)
    faces = []
    for fixed in range(3):
        free = [k for k in range(3) if k != fixed]
        for side in (-0.012, 0.012):
            points = np.empty((a.size, 3))
            points[:, fixed] = side
            points[:, free[0]], points[:, free[1]] = a.ravel(), b.ravel()
            faces.append(points)
    center = np.array([0.3, 0.0, 0.075])
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.vstack(faces) + center)
    cloud.paint_uniform_color([0.6, 0.2, 0.6])
    pose = np.eye(4)
    pose[:3, 3] = center
    session = get_graspnet_session(graspnet_class, thinkgrasp_root, enabled=False)
    count = len(session.detect(cloud, pose))
    del session
    torch.cuda.empty_cache()
    if count == 0:
        raise RuntimeError("graspnet_preflight_no_candidates")
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True).strip()
    external = [thinkgrasp_root / "grasp_detetor.py", thinkgrasp_root / "utils.py"]
    external.extend((thinkgrasp_root / "models" / "graspnet").rglob("*.py"))
    external.append(thinkgrasp_root / "models/graspnet/logs/log_rs/checkpoint.tar")
    return {"cuda_available": True, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": driver, "generated_candidates": count, "python": sys.executable,
        "thinkgrasp_root": str(thinkgrasp_root),
        "packages": {name: importlib.metadata.version(name) for name in ("mujoco", "numpy", "scipy", "open3d")},
        "graspnet_files": {str(p.relative_to(thinkgrasp_root)): file_sha256(p) for p in sorted(external)},
    }


def parse_final_result(text: str) -> dict[str, object] | None:
    """Parse the final runner status line, returning the last complete match."""

    matches = list(FINAL_RESULT_RE.finditer(text))
    if not matches:
        return None
    values = matches[-1].groupdict()
    contacts_text = values["contacts"].strip()
    try:
        contacts = int(contacts_text)
    except ValueError:
        contacts = None
    return {
        "success": values["success"] == "True",
        "reason": values["reason"].strip(),
        "contacts": contacts,
        "non_target_contacts": int(values["non_target_contacts"]),
        "non_target_motion": int(values["non_target_motion"]),
        "pushes": int(values["pushes"]),
        "relocations": int(values.get("relocations") or 0),
        "grasp_attempts": int(values.get("grasp_attempts") or 0),
    }


def parse_attempt_disturbance(text: str) -> tuple[int, int]:
    """Return maximum unplanned clutter disturbance from real grasp attempts.

    Planned local-clear movement is intentionally excluded because its log line
    has a different stage name. These metrics capture failed grasp attempts that
    touched or moved non-target objects before the final result was produced.
    """

    matches = list(ATTEMPT_RESULT_RE.finditer(text))
    if not matches:
        return 0, 0
    return (
        max(int(match.group("non_target_contacts")) for match in matches),
        max(int(match.group("non_target_motion")) for match in matches),
    )


def build_command(args: argparse.Namespace, case: str, seed: int | None) -> list[str]:
    """Build one hand-tuned, observation-limited end-to-end command."""

    command = [
        str(ROOT_07 / "run.sh"),
        "--case",
        case,
        "--seed",
        str(getattr(args, "runtime_seed", 0)),
        "--perception", "rgbd",
        "--active-view-planning",
        "--workspace-scan-policy", "dynamic_only",
        "--nbv-backend", "safe_roadmap",
        "--nbv-route-planner", "safe_roadmap",
        "--selection-mode",
        "geometric",
        "--search-candidates",
        str(args.search_candidates),
        "--max-active-views",
        str(args.max_active_views),
        "--max-easy-pushes",
        str(args.max_easy_pushes),
        "--max-scene-actions",
        str(getattr(args, "max_scene_actions", getattr(args, "max_easy_pushes", 3))),
        "--max-grasp-attempts", str(getattr(args, "max_grasp_attempts", 3)),
        "--no-gui",
        "--hold-seconds",
        "0",
    ]
    if seed is not None:
        command.extend(["--scene-seed", str(seed), "--randomize-scene"])
    if getattr(args, "thinkgrasp_root", None):
        command.extend(["--thinkgrasp-root", str(args.thinkgrasp_root.resolve())])
    if args.extra_runner_arg:
        command.extend(args.extra_runner_arg)
    return command


def result_from_log(
    *,
    case: str,
    seed: int | None,
    log_path: Path,
    command: list[str],
    returncode: int | None,
    runtime_seconds: float,
    timed_out: bool,
    reused: bool,
    result_json_path: Path | None = None,
) -> RunResult:
    """Convert a runner log and process status into one acceptance record."""

    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    parsed = parse_final_result(text)
    attempt_contacts, attempt_motion = parse_attempt_disturbance(text)
    crashed = not timed_out and (returncode not in (0, 1) or parsed is None)
    if parsed is None:
        reason = "timeout" if timed_out else "missing_final_result"
        parsed = {
            "success": False,
            "reason": reason,
            "contacts": None,
            "non_target_contacts": 0,
            "non_target_motion": 0,
            "pushes": 0,
            "relocations": 0,
            "grasp_attempts": 0,
        }
    result = RunResult(
        case=case,
        seed=seed,
        success=bool(parsed["success"]) and parsed["reason"] == "stable_lift" and not crashed and not timed_out,
        reason=str(parsed["reason"]),
        contacts=parsed["contacts"],
        non_target_contacts=int(parsed["non_target_contacts"]),
        non_target_motion=int(parsed["non_target_motion"]),
        attempt_non_target_contacts=attempt_contacts,
        attempt_non_target_motion=attempt_motion,
        pushes=int(parsed["pushes"]),
        relocations=int(parsed.get("relocations", 0)),
        grasp_attempts=int(parsed.get("grasp_attempts", 0)),
        returncode=returncode,
        runtime_seconds=runtime_seconds,
        crashed=crashed,
        timed_out=timed_out,
        reused=reused,
        log_path=str(log_path.resolve()),
        command=command,
    )
    if result_json_path is None:
        return result
    payload = None
    try:
        payload = json.loads(result_json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    info = payload.get("result", {}) if isinstance(payload, dict) else {}
    timings = info.get("timings", [])
    stages = Counter()
    for entry in timings:
        stages[entry["stage"]] += float(entry.get("elapsed_s", 0))
    attempts = info.get("episode_attempts", [])
    lift = [
        {k: attempt.get(k) for k in ("attempt", "success", "reason", "candidate_source", "lift_delta", "required_lift", "target_finger_contacts")}
        for attempt in attempts
    ]
    lifted = any(
        a.get("success") and a.get("reason") == "stable_lift"
        and a.get("lift_delta") is not None and a.get("required_lift") is not None
        and a["lift_delta"] >= a["required_lift"] > 0
        and (a.get("target_finger_contacts") or 0) > 0
        for a in lift
    )
    environment_error = any(token in text for token in (
        "pointnet2_cpu_backend_unsupported", "CUDA error:", "CUDA out of memory",
        "Found no NVIDIA driver", "cuda_unavailable", "Failed to initialize EGL",
        "GLADloadGL error", "cannot open shared object file",
    ))
    category = "success" if result.success else "task_failure"
    reason = result.reason
    if environment_error:
        category = "environment_error"
    elif timed_out:
        category, reason = "timeout", "timeout"
    elif crashed:
        category = "process_error"
    elif payload is None:
        category, reason = "process_error", "missing_result_json"
    elif bool(payload.get("success")) != bool(parsed["success"]) or info.get("reason") != parsed["reason"]:
        category, reason = "evidence_error", "json_log_disagreement"
    elif result.success and (returncode != 0 or not lifted or "graspnet_inference" not in stages):
        category, reason = "evidence_error", "stable_lift_evidence_missing"
    push_results = info.get("pushes", [])
    # Compare settled observation checkpoints only before the first physical
    # grasp. Object-object contact may move the target without producing a
    # robot-contact event. This is offline evidence, never a control input.
    # 仅比较首次真实抓取前的观测检查点；物体间接触也可能移动目标却没有
    # 机器人接触事件。以下只用于离线验收，不参与机器人控制。
    grasp_cycles = [
        int(t["cycle"]) for t in timings
        if t.get("stage") == "grasp_attempt" and t.get("cycle") is not None
    ]
    cutoff_cycle = min(grasp_cycles, default=math.inf)
    checkpoints = []
    for audit in info.get("offline_observed_obb_audit", []):
        cycle = audit.get("cycle")
        position = audit.get("objects", {}).get("target", {}).get("actual_center_xyz")
        if (cycle is None or cycle > cutoff_cycle
                or (attempts and not grasp_cycles)
                or not isinstance(position, list) or len(position) != 3
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in position)):
            continue
        checkpoints.append({"cycle": int(cycle), "position": position})
    checkpoints.sort(key=lambda entry: entry["cycle"])
    for entry in checkpoints:
        entry["displacement_m"] = math.dist(entry["position"], checkpoints[0]["position"])
    sufficient_samples = len(checkpoints) >= 2
    sampled_max = max((entry["displacement_m"] for entry in checkpoints), default=None)
    target_motion_limit = float(cfg.UNPLANNED_CONTACT_HARD_DISPLACEMENT)
    target_motion_exceeded = bool(
        sufficient_samples and sampled_max + 1e-12 >= target_motion_limit
    )
    target_motion_audit = {
        "source": "offline_observed_obb_audit",
        "scope": "before_first_grasp_attempt",
        "sufficient_samples": sufficient_samples,
        "sampled_max_displacement_m": sampled_max if sufficient_samples else None,
        "threshold_m": target_motion_limit,
        "exceeds_limit": target_motion_exceeded if sufficient_samples else None,
        "samples": checkpoints,
    }
    if category == "success" and target_motion_exceeded:
        category, reason = "safety_failure", "pregrasp_target_motion_limit"
    motion = info.get("episode_object_motion", {})
    motion = {**motion,
        "pregrasp_target_displacement": target_motion_audit,
        "episode_max_non_target_displacement": info.get("episode_max_non_target_displacement"),
        "episode_non_target_motion_failures": info.get("episode_non_target_motion_failures", []),
        "push_unplanned_contact_events": [e for p in push_results for e in p.get("unplanned_contact_events", [])],
    }
    return replace(
        result, success=category == "success", reason=reason, category=category,
        result_json_path=str(result_json_path),
        json_sha256=file_sha256(result_json_path) if result_json_path.exists() else "",
        stage_seconds=dict(stages),
        scan_count=len(re.findall(r"^\[gui stage\] observe result \|", text, re.MULTILINE)),
        retreat_count=len(re.findall(r"^\[gui stage\] workspace nbv backtrack \|.*returned", text, re.MULTILINE)) + sum(bool(p.get("safe_retreat_complete")) for p in push_results),
        generated_candidates=sum(int(t.get("generated_candidates", 0)) for t in timings if t.get("stage") == "graspnet_inference"),
        lift_evidence=lift, geometry_audit=info.get("offline_observed_obb_audit", []),
        platform_audit=info.get("offline_platform_boundary_audit", []), motion_audit=motion,
        failure_stage=next((t["stage"] for t in reversed(timings) if t["stage"] not in {"episode_total", "viewer_close"}), "process_start") if category != "success" else "",
    )


def run_one(
    args: argparse.Namespace,
    case: str,
    seed: int | None,
    log_path: Path,
) -> RunResult:
    """Execute or resume one case/seed run."""

    output_dir = log_path.parent.parent
    scene_path = build_case_xml(CASES[case], output_dir / "scenes", instance=instantiate_case(CASES[case], seed))
    audit = audit_initial_scene(scene_path)
    json_path = output_dir / "json" / f"{log_path.stem}.json"
    record_path = output_dir / "records" / f"{log_path.stem}.json"
    command = build_command(args, case, seed) + ["--xml", str(scene_path), "--result-json", str(json_path)]
    current = runtime_fingerprint()
    if current["sha256"] != args.code_fingerprint["sha256"]:
        raise RuntimeError("source_changed_during_batch")
    identity = {
        "command": command, "code": current["sha256"], "scene_sha256": file_sha256(scene_path),
        "environment": args.environment,
    }
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if args.resume and record_path.exists():
        old = json.loads(record_path.read_text())
        record = old.get("record", {})
        if (record.get("fingerprint") == fingerprint
            and record.get("category") in {"success", "task_failure", "invalid_initial_state"}
            and log_path.exists() and file_sha256(log_path) == old.get("log_sha256")
            and (record["category"] == "invalid_initial_state" or (json_path.exists() and file_sha256(json_path) == record.get("json_sha256")))):
            return replace(RunResult(**record), reused=True)
    if record_path.exists() or log_path.exists() or json_path.exists():
        archive = output_dir / "superseded" / f"{log_path.stem}_{time.time_ns()}"
        archive.mkdir(parents=True)
        for path in (record_path, log_path, json_path):
            if path.exists():
                path.rename(archive / (path.parent.name + "_" + path.name))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    header = f"command: {shlex.join(command)}\n"
    timed_out = False
    returncode = None
    with log_path.open("w", encoding="utf-8") as log:
        log.write(header)
        log.flush()
        if audit["valid"]:
            env = {**os.environ, "MUJOCO_GL": "egl", "PYTHONHASHSEED": str(args.runtime_seed), "PYTHONUNBUFFERED": "1"}
            child = subprocess.Popen(command, cwd=ROOT_07, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                returncode = child.wait(timeout=args.timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                log.write(f"\nacceptance timeout after {args.timeout_seconds}s\n")
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
        else:
            log.write("invalid_initial_state: " + json.dumps(audit) + "\n")
    runtime = time.monotonic() - started
    if runtime_fingerprint()["sha256"] != current["sha256"]:
        raise RuntimeError("source_changed_during_batch")
    result = result_from_log(
        case=case,
        seed=seed,
        log_path=log_path,
        command=command,
        returncode=returncode,
        runtime_seconds=runtime,
        timed_out=timed_out,
        reused=False,
        result_json_path=json_path,
    )
    if not audit["valid"]:
        result = replace(result, success=False, reason="initial_object_interpenetration", category="invalid_initial_state", crashed=False, failure_stage="scene_initialization")
    result = replace(result, runtime_seed=args.runtime_seed, fingerprint=fingerprint, scene_sha256=identity["scene_sha256"], scene_audit=audit)
    record_path.write_text(json.dumps({"identity": identity, "log_sha256": file_sha256(log_path), "record": asdict(result)}, indent=2, ensure_ascii=False))
    return result


def summarize(results: Iterable[RunResult], args: argparse.Namespace) -> dict[str, object]:
    """Aggregate task completion, safety, and process reliability metrics."""

    all_records = list(results)
    records = [r for r in all_records if r.category != "invalid_initial_state"]
    by_case: dict[str, dict[str, object]] = {}
    for case in sorted({record.case for record in records}):
        subset = [record for record in records if record.case == case]
        successes = sum(record.success for record in subset)
        by_case[case] = {
            "runs": len(subset),
            "successes": successes,
            "success_rate": successes / len(subset) if subset else 0.0,
            "mean_pushes": sum(record.pushes for record in subset) / len(subset) if subset else 0.0,
            "mean_relocations": sum(record.relocations for record in subset) / len(subset) if subset else 0.0,
            "failure_reasons": dict(Counter(record.reason for record in subset if not record.success)),
        }

    total = len(records)
    successes = sum(record.success for record in records)
    crashes = sum(record.crashed for record in records)
    unplanned_motion_runs = sum(
        record.non_target_motion > 0 or record.attempt_non_target_motion > 0 for record in records
    )
    contact_runs = sum(
        record.non_target_contacts > 0 or record.attempt_non_target_contacts > 0 for record in records
    )
    success_rate = successes / total if total else 0.0
    case_rates = [float(metrics["success_rate"]) for metrics in by_case.values()]
    checks = {
        "all_runs_produced_final_status": all(not record.crashed for record in records),
        "no_environment_or_evidence_errors": all(r.category not in {"environment_error", "evidence_error", "timeout", "process_error"} for r in records),
        "no_offline_safety_failures": all(
            not r.motion_audit.get("pregrasp_target_displacement", {}).get("exceeds_limit")
            for r in records
        ),
        "crashes_within_limit": crashes <= args.max_crashes,
        "overall_success_rate": success_rate >= args.min_overall_success_rate,
        "each_case_success_rate": bool(case_rates) and min(case_rates) >= args.min_case_success_rate,
        "unplanned_non_target_motion_within_limit": unplanned_motion_runs <= args.max_non_target_violations,
    }
    return {
        "accepted": all(checks.values()),
        "policy": {
            "selection_mode": "geometric",
            "active_view_ranking": "heuristic",
            "probe": "disabled",
            "runtime_truth": "offline_eval_only",
        },
        "runs": total,
        "total_records": len(all_records),
        "invalid_initial_states": len(all_records) - total,
        "categories": dict(Counter(r.category for r in all_records)),
        "successes": successes,
        "success_rate": success_rate,
        "crashes": crashes,
        "timeouts": sum(record.timed_out for record in records),
        "non_target_contact_runs": contact_runs,
        "unplanned_non_target_motion_runs": unplanned_motion_runs,
        "mean_pushes": sum(record.pushes for record in records) / total if total else 0.0,
        "mean_relocations": sum(record.relocations for record in records) / total if total else 0.0,
        "mean_grasp_attempts": sum(record.grasp_attempts for record in records) / total if total else 0.0,
        "mean_runtime_seconds": sum(record.runtime_seconds for record in records) / max(1, total),
        "failure_reasons": dict(Counter(record.reason for record in records if not record.success)),
        "by_case": by_case,
        "thresholds": {
            "min_overall_success_rate": args.min_overall_success_rate,
            "min_case_success_rate": args.min_case_success_rate,
            "max_crashes": args.max_crashes,
            "max_non_target_violations": args.max_non_target_violations,
        },
        "checks": checks,
    }


def summary_markdown(summary: dict[str, object], results: Iterable[RunResult] = ()) -> str:
    """Render a concise human-readable acceptance report."""

    lines = [
        "# End-to-End Acceptance Summary",
        "",
        f"- Accepted: **{summary['accepted']}**",
        f"- Policy: geometric + heuristic active view (clone probe disabled)",
        f"- Runs: {summary['runs']}",
        f"- Success rate: {float(summary['success_rate']):.3f}",
        f"- Invalid initial states (初始穿透，单独审计): {summary.get('invalid_initial_states', 0)}",
        f"- Crashes/timeouts: {summary['crashes']}/{summary['timeouts']}",
        f"- Runs with non-target contact: {summary['non_target_contact_runs']}",
        f"- Runs with unplanned non-target motion: {summary['unplanned_non_target_motion_runs']}",
        f"- Mean pushes: {float(summary['mean_pushes']):.3f}",
        f"- Mean blocker relocations: {float(summary['mean_relocations']):.3f}",
        f"- Mean grasp attempts: {float(summary['mean_grasp_attempts']):.3f}",
        "",
        "## Per Case",
        "",
        "| Case | Success | Rate | Mean pushes | Mean relocations | Failures |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for case, metrics in summary["by_case"].items():
        failure_text = json.dumps(metrics["failure_reasons"], ensure_ascii=False)
        lines.append(
            f"| {case} | {metrics['successes']}/{metrics['runs']} | "
            f"{float(metrics['success_rate']):.3f} | {float(metrics['mean_pushes']):.2f} | "
            f"{float(metrics['mean_relocations']):.2f} | {failure_text} |"
        )
    lines.extend(["", "## Checks", ""])
    for name, passed in summary["checks"].items():
        lines.append(f"- [{'x' if passed else ' '}] {name}")
    lines.extend(["", "## Episodes / 逐例结果", "", "| Case | Scene seed | State / 状态 | Reason / 原因 | Total s | Observe s | Clear s | Grasp plan s | Lift s | Push/relocate | Scans/retraces |", "|---|---|---|---|---:|---:|---:|---:|---:|---|---|"])
    explanations = {
        "stable_lift": "目标稳定抬起", "grasp_ready": "只完成曝光与清障，未抓取",
        "dynamic_coverage_unreachable": "安全动态视角耗尽，普查证据仍不足",
        "blocker_geometry_refinement_required": "障碍几何尚不足以授权动作",
        "clear_action_unavailable": "当前候选未形成可执行清障计划",
        "physical_action_before_survey_gate": "普查证据尚未授权物理动作",
        "initial_object_interpenetration": "场景开始时物体已相互穿透",
        "timeout": "超过外部回合看门狗", "no_candidate_satisfied_non_target_constraints": "抓取候选未通过约束",
        "missing_result_json": "进程没有产生完整结果JSON",
        "pregrasp_target_motion_limit": "抓取前目标非预期位移达到离线验收上限",
    }
    for r in results:
        s = r.stage_seconds
        lines.append(f"| {r.case} | {r.seed if r.seed is not None else 'canonical'} | {r.category} | `{r.reason}` ({explanations.get(r.reason, '详见失败阶段及原始日志')}) | {r.runtime_seconds:.2f} | {s.get('perception', 0):.2f} | {s.get('clear_action', 0):.2f} | {s.get('graspnet_inference', 0) + s.get('candidate_selection', 0):.2f} | {s.get('grasp_attempt', 0):.2f} | {r.pushes}/{r.relocations} | {r.scan_count}/{r.retreat_count} |")
    return "\n".join(lines) + "\n"


def write_report(output_dir: Path, records: list[RunResult], args: argparse.Namespace, expected_jobs: int) -> dict:
    """Persist progress after every child, using existing episode audits. / 每个子进程后保存进度，复用回合审计。"""

    summary = summarize(records, args)
    summary["selected_jobs"] = expected_jobs
    summary["checks"]["all_selected_jobs_completed"] = len(records) == expected_jobs
    summary["accepted"] = all(summary["checks"].values())
    (output_dir / "run_records.json").write_text(json.dumps([asdict(r) for r in records], indent=2, ensure_ascii=False))
    if args.compare_to:
        old_records = json.loads((args.compare_to / "run_records.json").read_text())
        old = {(r["case"], r["seed"], r.get("runtime_seed", 0), r.get("scene_sha256")): r for r in old_records}
        paired = []
        regressions = []
        for r in records:
            before = old.get((r.case, r.seed, r.runtime_seed, r.scene_sha256))
            if before and before["success"]:
                if not r.success:
                    regressions.append({"case": r.case, "scene_seed": r.seed, "reason": r.reason})
                else:
                    paired.append({"case": r.case, "scene_seed": r.seed, "old_seconds": before["runtime_seconds"], "new_seconds": r.runtime_seconds, "ratio": r.runtime_seconds / max(before["runtime_seconds"], 1e-9)})
        ratios = sorted(p["ratio"] for p in paired)
        summary["comparison"] = {"matched_successes": paired, "regressions": regressions,
            "median_time_ratio": statistics.median(ratios) if ratios else None,
            "p95_time_ratio": ratios[min(len(ratios)-1, int(0.95 * len(ratios)))] if ratios else None}
        summary["checks"]["no_success_regression"] = not regressions
        summary["accepted"] = all(summary["checks"].values())
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (output_dir / "summary.md").write_text(summary_markdown(summary, records), encoding="utf-8")
    stage_names = sorted({k for r in records for k in r.stage_seconds})
    fields = ["case", "scene_seed", "runtime_seed", "category", "reason", "failure_stage", "runtime_seconds", "pushes", "relocations", "scan_count", "retreat_count", "generated_candidates", "result_json_path"]
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + [f"stage_{s}_seconds" for s in stage_names])
        writer.writeheader()
        for r in records:
            row = {k: getattr(r, k) for k in fields if k != "scene_seed"}
            row["scene_seed"] = r.seed if r.seed is not None else "canonical"
            row.update({f"stage_{s}_seconds": r.stage_seconds.get(s, 0) for s in stage_names})
            writer.writerow(row)
    return summary


def make_parser() -> argparse.ArgumentParser:
    """Create the batch acceptance command-line interface."""

    parser = argparse.ArgumentParser(description="Run observation-limited end-to-end Easy/Median acceptance.")
    parser.add_argument("--cases", nargs="+", choices=sorted(CASES), default=list(CASES))
    parser.add_argument("--seed-start", type=int, default=5000, help="First scene seed; runtime sampling stays fixed.")
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument("--runtime-seed", type=int, default=0)
    parser.add_argument("--include-canonical", action="store_true")
    parser.add_argument("--canonical-only", action="store_true")
    parser.add_argument("--search-candidates", type=int, default=96)
    parser.add_argument("--max-active-views", type=int, default=12)
    parser.add_argument("--max-easy-pushes", type=int, default=5)
    parser.add_argument("--max-scene-actions", type=int, default=5)
    parser.add_argument("--max-grasp-attempts", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=float, default=900.0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--extra-runner-arg", action="append", default=[])
    parser.add_argument("--min-overall-success-rate", type=float, default=1.0)
    parser.add_argument("--min-case-success-rate", type=float, default=1.0)
    parser.add_argument("--max-crashes", type=int, default=0)
    parser.add_argument("--max-non-target-violations", type=int, default=0)
    parser.add_argument("--require-pass", action="store_true", help="Return exit code 1 when acceptance checks fail.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--compare-to", type=Path)
    parser.add_argument("--thinkgrasp-root", type=Path, default=Path(os.environ.get("THINKGRASP_ROOT", "/home/zhengqi-sun/桌面/ThinkGrasp-git")))
    return parser


def main() -> int:
    parser = make_parser()
    args = parser.parse_args()
    if args.canonical_only:
        args.include_canonical, args.seed_count = True, 0
    if args.seed_count < 0 or (args.seed_count == 0 and not args.include_canonical):
        parser.error("select canonical cases or a positive scene-seed count")
    reserved = {"--seed", "--scene-seed", "--xml", "--case", "--perception", "--selection-mode", "--stop-after-target-exposed", "--stop-after-workspace-survey", "--disable-active-view-planning", "--workspace-scan-policy", "--nbv-backend", "--nbv-route-planner", "--allow-risky-clear-fallback", "--latch-grasp", "--force-search-clear-blocker", "--result-json"}
    if any(arg.split("=", 1)[0] in reserved for arg in args.extra_runner_arg):
        parser.error("extra runner arguments cannot override the complete-task benchmark contract")
    if args.timeout_seconds <= 0:
        parser.error("timeout must be positive")
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else (DEFAULT_OUTPUT_ROOT / timestamp).resolve()
    )
    jobs = [
        (case, seed)
        for case in args.cases
        for seed in ([None] if args.include_canonical else []) + list(range(args.seed_start, args.seed_start + args.seed_count))
    ]
    if args.dry_run:
        print(f"output_dir={output_dir}")
        for index, (case, seed) in enumerate(jobs, 1):
            print(f"[{index}/{len(jobs)}] {shlex.join(build_command(args, case, seed))}")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    args.code_fingerprint = runtime_fingerprint()
    try:
        args.environment = gpu_preflight(args.thinkgrasp_root.resolve(), args.runtime_seed)
    except Exception as exc:
        (output_dir / "environment.json").write_text(json.dumps({"ready": False, "error": str(exc), "type": type(exc).__name__}, indent=2))
        print(f"batch paused: GPU/GraspNet preflight failed: {exc}", flush=True)
        return 2
    (output_dir / "environment.json").write_text(json.dumps(args.environment, indent=2))
    (output_dir / "manifest.json").write_text(json.dumps({"code": args.code_fingerprint, "environment": args.environment, "jobs": jobs}, indent=2))
    print(f"preflight passed: generated_candidates={args.environment['generated_candidates']}", flush=True)
    if args.preflight_only:
        return 0

    results: list[RunResult] = []
    for index, (case, seed) in enumerate(jobs, 1):
        print(f"[{index}/{len(jobs)}] case={case} seed={seed}", flush=True)
        stem = f"{case}_seed{seed}" if seed is not None else f"{case}_canonical"
        try:
            result = run_one(args, case, seed, output_dir / "logs" / f"{stem}.log")
        except (RuntimeError, KeyboardInterrupt) as exc:
            print(f"batch paused: {exc}", flush=True)
            write_report(output_dir, results, args, len(jobs))
            return 2
        results.append(result)
        status = "PASS" if result.success else ("CRASH" if result.crashed else "FAIL")
        print(
            f"  {status} reason={result.reason} pushes={result.pushes} relocations={result.relocations} "
            f"non_target_final={result.non_target_contacts}/{result.non_target_motion} "
            f"attempt_max={result.attempt_non_target_contacts}/{result.attempt_non_target_motion} "
            f"seconds={result.runtime_seconds:.1f}{' reused' if result.reused else ''}",
            flush=True,
        )
        summary = write_report(output_dir, results, args, len(jobs))
        if result.category in {"environment_error", "evidence_error"}:
            print(f"batch paused: {result.category}: {result.reason}", flush=True)
            return 2
    print(f"accepted={summary['accepted']}")
    print(f"summary={output_dir / 'summary.json'}")
    return 1 if args.require_pass and not summary["accepted"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
