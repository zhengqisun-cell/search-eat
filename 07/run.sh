#!/usr/bin/env bash
set -euo pipefail

# Search-Eat 07 的唯一用户启动入口。
#
# 输入：所有参数原样交给 main.py，例如：
#   ./run.sh --case partial_occlusion
#   ./run.sh --case complex_five_occluders --no-gui --hold-seconds 0
#
# 输出：扫描、清障、重扫和目标夹取日志，以及可选的 MP4/GIF/JSON 文件。

ROOT_07="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

no_gui=0
for arg in "$@"; do
  if [[ "${arg}" == "--no-gui" ]]; then
    no_gui=1
    break
  fi
done

if [[ -z "${MUJOCO_GL:-}" ]]; then
  if [[ "${no_gui}" -eq 1 ]]; then
    export MUJOCO_GL=egl
  else
    export MUJOCO_GL=glfw
  fi
elif [[ "${MUJOCO_GL}" == "egl" && "${no_gui}" -eq 0 ]]; then
  printf '%s\n' 'error: MUJOCO_GL=egl requires --no-gui; use glfw for the viewer.' >&2
  exit 2
fi

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-search-eat}"
export THINKGRASP_ROOT="${THINKGRASP_ROOT:-/home/zhengqi-sun/桌面/ThinkGrasp-git}"

exec "${ROOT_07}/.venv-gpu/bin/python" "${ROOT_07}/main.py" "$@"
