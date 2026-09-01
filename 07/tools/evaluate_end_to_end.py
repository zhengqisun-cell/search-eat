#!/usr/bin/env python3
"""Run resumable end-to-end acceptance tests for Easy/Median tasks.

Input contract:
    One or more named benchmark cases and a deterministic seed range. Each
    child run uses the observation-limited geometric and heuristic active-view
    policies, then executes perception, GraspNet, optional clear actions, and
    physical grasping.

Output contract:
    The output directory contains one console log per case/seed, run_records.json,
    summary.json, and summary.md. Task failures are kept separate from process
    crashes, timeouts, and missing final result records. Existing completed logs
    may be reused with --resume.

This evaluator never enables --active-view-only or physical/oracle candidate
selection. MuJoCo truth remains available only to the child runner's offline
failure attribution and is not a policy input.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

ROOT_07 = Path(__file__).resolve().parent.parent
if str(ROOT_07) not in sys.path:
    sys.path.insert(0, str(ROOT_07))

from scenes.generate import DEFAULT_TRAINING_CASES  # noqa: E402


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
    seed: int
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


def build_command(args: argparse.Namespace, case: str, seed: int) -> list[str]:
    """Build one hand-tuned, observation-limited end-to-end command."""

    command = [
        str(ROOT_07 / "run.sh"),
        "--case",
        case,
        "--seed",
        str(seed),
        "--scene-seed",
        str(seed),
        "--randomize-scene",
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
        "--no-gui",
        "--hold-seconds",
        "0",
    ]
    if args.extra_runner_arg:
        command.extend(args.extra_runner_arg)
    return command


def result_from_log(
    *,
    case: str,
    seed: int,
    log_path: Path,
    command: list[str],
    returncode: int | None,
    runtime_seconds: float,
    timed_out: bool,
    reused: bool,
) -> RunResult:
    """Convert a runner log and process status into one acceptance record."""

    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    parsed = parse_final_result(text)
    attempt_contacts, attempt_motion = parse_attempt_disturbance(text)
    crashed = timed_out or returncode not in (0, 1) or parsed is None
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
    return RunResult(
        case=case,
        seed=seed,
        success=bool(parsed["success"]) and not crashed,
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


def run_one(
    args: argparse.Namespace,
    case: str,
    seed: int,
    log_path: Path,
) -> RunResult:
    """Execute or resume one case/seed run."""

    command = build_command(args, case, seed)
    if args.resume and log_path.exists() and parse_final_result(log_path.read_text(encoding="utf-8", errors="replace")):
        return result_from_log(
            case=case,
            seed=seed,
            log_path=log_path,
            command=command,
            returncode=0,
            runtime_seconds=0.0,
            timed_out=False,
            reused=True,
        )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    header = f"command: {shlex.join(command)}\n"
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT_07,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=args.timeout_seconds,
            check=False,
        )
        output = completed.stdout or ""
        returncode: int | None = completed.returncode
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
        output += f"\nacceptance timeout after {args.timeout_seconds}s\n"
        returncode = None
        timed_out = True
    runtime = time.monotonic() - started
    log_path.write_text(header + output, encoding="utf-8")
    return result_from_log(
        case=case,
        seed=seed,
        log_path=log_path,
        command=command,
        returncode=returncode,
        runtime_seconds=runtime,
        timed_out=timed_out,
        reused=False,
    )


def summarize(results: Iterable[RunResult], args: argparse.Namespace) -> dict[str, object]:
    """Aggregate task completion, safety, and process reliability metrics."""

    records = list(results)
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
        "successes": successes,
        "success_rate": success_rate,
        "crashes": crashes,
        "timeouts": sum(record.timed_out for record in records),
        "non_target_contact_runs": contact_runs,
        "unplanned_non_target_motion_runs": unplanned_motion_runs,
        "mean_pushes": sum(record.pushes for record in records) / total if total else 0.0,
        "mean_relocations": sum(record.relocations for record in records) / total if total else 0.0,
        "mean_grasp_attempts": sum(record.grasp_attempts for record in records) / total if total else 0.0,
        "mean_runtime_seconds": sum(record.runtime_seconds for record in records if not record.reused)
        / max(1, sum(not record.reused for record in records)),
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


def summary_markdown(summary: dict[str, object]) -> str:
    """Render a concise human-readable acceptance report."""

    lines = [
        "# End-to-End Acceptance Summary",
        "",
        f"- Accepted: **{summary['accepted']}**",
        f"- Policy: geometric + heuristic active view (clone probe disabled)",
        f"- Runs: {summary['runs']}",
        f"- Success rate: {float(summary['success_rate']):.3f}",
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
    return "\n".join(lines) + "\n"


def make_parser() -> argparse.ArgumentParser:
    """Create the batch acceptance command-line interface."""

    parser = argparse.ArgumentParser(description="Run observation-limited end-to-end Easy/Median acceptance.")
    parser.add_argument("--cases", nargs="+", default=list(DEFAULT_TRAINING_CASES))
    parser.add_argument("--seed-start", type=int, default=400)
    parser.add_argument("--seed-count", type=int, default=3)
    parser.add_argument("--search-candidates", type=int, default=96)
    parser.add_argument("--max-active-views", type=int, default=4)
    parser.add_argument("--max-easy-pushes", type=int, default=2)
    parser.add_argument("--max-scene-actions", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=float, default=600.0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--extra-runner-arg", action="append", default=[])
    parser.add_argument("--min-overall-success-rate", type=float, default=0.75)
    parser.add_argument("--min-case-success-rate", type=float, default=0.50)
    parser.add_argument("--max-crashes", type=int, default=0)
    parser.add_argument("--max-non-target-violations", type=int, default=0)
    parser.add_argument("--require-pass", action="store_true", help="Return exit code 1 when acceptance checks fail.")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = make_parser().parse_args()
    if args.seed_count <= 0:
        raise SystemExit("--seed-count must be positive")
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else (DEFAULT_OUTPUT_ROOT / timestamp).resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        (case, seed)
        for case in args.cases
        for seed in range(args.seed_start, args.seed_start + args.seed_count)
    ]
    if args.dry_run:
        print(f"output_dir={output_dir}")
        for index, (case, seed) in enumerate(jobs, 1):
            print(f"[{index}/{len(jobs)}] {shlex.join(build_command(args, case, seed))}")
        return 0

    results: list[RunResult] = []
    for index, (case, seed) in enumerate(jobs, 1):
        print(f"[{index}/{len(jobs)}] case={case} seed={seed}", flush=True)
        result = run_one(args, case, seed, output_dir / "logs" / f"{case}_seed{seed}.log")
        results.append(result)
        status = "PASS" if result.success else ("CRASH" if result.crashed else "FAIL")
        print(
            f"  {status} reason={result.reason} pushes={result.pushes} relocations={result.relocations} "
            f"non_target_final={result.non_target_contacts}/{result.non_target_motion} "
            f"attempt_max={result.attempt_non_target_contacts}/{result.attempt_non_target_motion} "
            f"seconds={result.runtime_seconds:.1f}{' reused' if result.reused else ''}",
            flush=True,
        )
        (output_dir / "run_records.json").write_text(
            json.dumps([asdict(record) for record in results], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    summary = summarize(results, args)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    print(f"accepted={summary['accepted']}")
    print(f"summary={output_dir / 'summary.json'}")
    return 1 if args.require_pass and not summary["accepted"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
