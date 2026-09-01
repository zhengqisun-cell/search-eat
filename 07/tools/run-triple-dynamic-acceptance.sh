#!/usr/bin/env bash
set -uo pipefail

# Run the three-scene dynamic-only grasp-ready acceptance matrix.
# 运行三个场景的纯动态 NBV grasp-ready 验收矩阵。
#
# Inputs / 输入:
#   --runs N       Repetitions per scene; default 5. / 每场景重复次数，默认 5。
#   --output DIR   Result directory. / 日志和 JSON 结果目录。
#   --timeout-seconds N  Per-episode timeout; default 900. / 单回合超时，默认 900 秒。
#
# Outputs / 输出:
#   One log and result JSON per episode plus summary.tsv. The script returns
#   non-zero when any episode fails. No GraspNet checkpoint is loaded.
#   每回合生成一份日志和 JSON，并汇总到 summary.tsv。任一回合失败时
#   脚本返回非零；该验收不加载 GraspNet。

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_07="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
RUNS=5
TIMEOUT_SECONDS=900
OUTPUT="${ROOT_07}/results/triple_dynamic_acceptance/$(date +%Y%m%d-%H%M%S)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runs)
      RUNS="$2"
      shift 2
      ;;
    --output)
      OUTPUT="$2"
      shift 2
      ;;
    --timeout-seconds)
      TIMEOUT_SECONDS="$2"
      shift 2
      ;;
    *)
      printf 'unknown argument: %s\n' "$1" >&2
      exit 2
      ;;
  esac
done

if ! [[ "${RUNS}" =~ ^[1-9][0-9]*$ ]]; then
  printf '%s\n' '--runs must be a positive integer' >&2
  exit 2
fi
if ! [[ "${TIMEOUT_SECONDS}" =~ ^[1-9][0-9]*$ ]]; then
  printf '%s\n' '--timeout-seconds must be a positive integer' >&2
  exit 2
fi

mkdir -p "${OUTPUT}"
SUMMARY="${OUTPUT}/summary.tsv"
printf 'case\trun\texit_code\tresult_json\tlog\n' >"${SUMMARY}"

cases=(
  distributed_triple_clutter00_occlusion
  distributed_triple_clutter01_occlusion
  distributed_triple_second_largest_occlusion
)
failures=0
for case_name in "${cases[@]}"; do
  for ((run_index = 1; run_index <= RUNS; run_index += 1)); do
    stem="${case_name}_run$(printf '%02d' "${run_index}")"
    result_json="${OUTPUT}/${stem}.json"
    log_path="${OUTPUT}/${stem}.log"
    printf '[%s %d/%d] dynamic-only grasp-ready acceptance\n' \
      "${case_name}" "${run_index}" "${RUNS}"

    set +e
    timeout "${TIMEOUT_SECONDS}s" env MUJOCO_GL=egl "${ROOT_07}/run.sh" \
      --case "${case_name}" \
      --no-gui \
      --hold-seconds 0 \
      --workspace-scan-policy dynamic_only \
      --max-active-views 6 \
      --stop-after-target-exposed \
      --min-exposure-surface-ratio 0.70 \
      --result-json "${result_json}" \
      2>&1 | tee "${log_path}"
    exit_code=${PIPESTATUS[0]}
    set -e

    printf '%s\t%d\t%d\t%s\t%s\n' \
      "${case_name}" "${run_index}" "${exit_code}" \
      "${result_json}" "${log_path}" >>"${SUMMARY}"
    if [[ "${exit_code}" -ne 0 ]]; then
      failures=$((failures + 1))
    fi
  done
done

printf 'summary=%s\nfailures=%d\n' "${SUMMARY}" "${failures}"
[[ "${failures}" -eq 0 ]]
