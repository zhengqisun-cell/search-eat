#!/usr/bin/env bash
set -euo pipefail

# Install the system pieces that cannot be installed from the project venv.
# This script intentionally installs the CUDA toolkit package, not the broad
# "cuda" metapackage, so it does not replace the selected NVIDIA driver.

if [[ "${EUID}" -ne 0 ]]; then
  exec sudo -E bash "$0" "$@"
fi

apt update
apt install -y nvidia-modprobe nvidia-compute-utils-595

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="${CUDA_HOME}/bin:/usr/local/cuda/bin:${PATH}"

nvidia-modprobe -u -c=0
modprobe nvidia_uvm

echo "NVIDIA device nodes:"
ls -l /dev/nvidia*

echo "nvidia-smi:"
nvidia-smi

if ! command -v nvcc >/dev/null 2>&1; then
  tmp_deb="/tmp/cuda-keyring_1.1-1_all.deb"
  wget -O "${tmp_deb}" https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
  dpkg -i "${tmp_deb}"
  apt update
  apt install -y cuda-toolkit-12-8
  export PATH="${CUDA_HOME}/bin:/usr/local/cuda/bin:${PATH}"
fi

echo "nvcc:"
nvcc --version
