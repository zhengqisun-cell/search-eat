#!/usr/bin/env bash
set -euo pipefail

# Run the resumable Easy/Median end-to-end acceptance suite.
#
# Inputs:
#   Arguments are forwarded to evaluate_end_to_end.py. The evaluator always
#   uses the 07 observation-limited heuristic active-view policy.
#
# Outputs:
#   results/end_to_end/<timestamp>/{logs,run_records.json,summary.json,summary.md}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_07="$(cd "$SCRIPT_DIR/.." && pwd)"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-search-eat}"
export THINKGRASP_ROOT="${THINKGRASP_ROOT:-/home/zhengqi-sun/桌面/ThinkGrasp-git}"

exec "$ROOT_07/.venv-gpu/bin/python" "$SCRIPT_DIR/evaluate_end_to_end.py" "$@"
