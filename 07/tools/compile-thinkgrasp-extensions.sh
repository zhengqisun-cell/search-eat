#!/usr/bin/env bash
set -euo pipefail

STACK_DIR="$(cd "$(dirname "$0")" && pwd)"
SEARCH_EAT_07="$(cd "${STACK_DIR}/.." && pwd)"
THINKGRASP_ROOT="${THINKGRASP_ROOT:-/home/zhengqi-sun/桌面/ThinkGrasp-git}"
PYTHON="${SEARCH_EAT_07}/.venv-gpu/bin/python"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="${CUDA_HOME}/bin:${PATH}"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc was not found. Run tools/setup-gpu-system-deps.sh first." >&2
  exit 1
fi

if ! "${PYTHON}" - <<'PY'
import torch
raise SystemExit(0 if torch.cuda.is_available() else 1)
PY
then
  echo "PyTorch cannot see CUDA yet. Fix nvidia-smi before compiling." >&2
  exit 1
fi

export TORCH_CUDA_ARCH_LIST="$("${PYTHON}" - <<'PY'
import torch
print(".".join(map(str, torch.cuda.get_device_capability(0))))
PY
)"

cd "${THINKGRASP_ROOT}/models/graspnet/pointnet2"
"${PYTHON}" setup.py install

cd "${THINKGRASP_ROOT}/models/graspnet/knn"
"${PYTHON}" setup.py install

"${PYTHON}" - <<'PY'
import torch
import pointnet22._ext
import knn_pytorch
print("extensions ok")
PY
