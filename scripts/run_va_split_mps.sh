#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-5555}"
# Local N1.7 checkpoint; override with MODEL_PATH=...
MODEL_PATH="${MODEL_PATH:-/data1/miliang/models/GR00T-N1.7-3B}"
DATA_CONFIG="${DATA_CONFIG:-checkpoint_processor}"
EMBODIMENT_TAG="${EMBODIMENT_TAG:-real_g1_relative_eef_relative_joints}"
DEVICE="${DEVICE:-cuda}"
RUN_MODE="${RUN_MODE:-profile}"
# ours: split-mps
# baseline: monolithic-batch
PROFILE_MODE="${PROFILE_MODE:-split-mps}"
RUN_TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"
LOG_ROOT="${LOG_ROOT:-logs/V-A}"
RUN_LOG_DIR="${RUN_LOG_DIR:-${LOG_ROOT}/${RUN_TS}}"
MPS_PIPE_DIR="${MPS_PIPE_DIR:-${RUN_LOG_DIR}/mps-pipe}"
MPS_LOG_DIR="${MPS_LOG_DIR:-${RUN_LOG_DIR}}"
AE_SM_PERCENT="${AE_SM_PERCENT:-0}"
VLM_SM_PERCENT="${VLM_SM_PERCENT:-0}"
MAX_AE_BATCH_SIZE="${MAX_AE_BATCH_SIZE:-999}"
MAX_VLM_BATCH_SIZE="${MAX_VLM_BATCH_SIZE:-8}"
MAX_VLM_WAIT_MS="${MAX_VLM_WAIT_MS:-1.0}"
BASELINE_BATCH_SIZE="${BASELINE_BATCH_SIZE:-8}"
BASELINE_WAIT_MS="${BASELINE_WAIT_MS:-1.0}"
DENOISING_STEPS="${DENOISING_STEPS:-5}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
PYTORCH_COMPILE_MODE="${PYTORCH_COMPILE_MODE:-}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "PYTHON_BIN=${PYTHON_BIN} is missing or not executable" >&2
  exit 1
fi
if [[ ! -e "${MODEL_PATH}" ]]; then
  echo "MODEL_PATH=${MODEL_PATH} does not exist" >&2
  exit 1
fi

append_pytorch_compile_mode_arg() {
  local -n cmd_ref="$1"
  local compile_mode_lc="${PYTORCH_COMPILE_MODE,,}"
  case "${compile_mode_lc}" in
    ""|none|null|off|false)
      return 0
      ;;
  esac
  cmd_ref+=(--pytorch-compile-mode "${PYTORCH_COMPILE_MODE}")
}

case "${RUN_MODE}" in
  server|profile|smoke) ;;
  *)
    echo "Unsupported RUN_MODE=${RUN_MODE}; expected server|profile|smoke" >&2
    exit 1
    ;;
esac

case "${PROFILE_MODE}" in
  monolithic|monolithic-batch|split-no-mps|split-mps) ;;
  *)
    echo "Unsupported PROFILE_MODE=${PROFILE_MODE}; expected monolithic|monolithic-batch|split-no-mps|split-mps" >&2
    exit 1
    ;;
esac

if [[ "${RUN_MODE}" == "smoke" ]]; then
  NUM_REQUESTS="${NUM_REQUESTS:-2}"
  REQUEST_RATE_HZ="${REQUEST_RATE_HZ:-1}"
  ARRIVAL_SEED="${ARRIVAL_SEED:-0}"
  MAX_INFLIGHT="${MAX_INFLIGHT:-1}"
  WARMUP_REQUESTS="${WARMUP_REQUESTS:-0}"
  TIMEOUT_S="${TIMEOUT_S:-120}"
else
  NUM_REQUESTS="${NUM_REQUESTS:-200}"
  REQUEST_RATE_HZ="${REQUEST_RATE_HZ:-8}"
  ARRIVAL_SEED="${ARRIVAL_SEED:-0}"
  MAX_INFLIGHT="${MAX_INFLIGHT:-999}"
  WARMUP_REQUESTS="${WARMUP_REQUESTS:-2}"
  TIMEOUT_S="${TIMEOUT_S:-600}"
fi

mkdir -p "${RUN_LOG_DIR}"

NEEDS_MPS=0
if [[ "${PROFILE_MODE}" == "split-mps" ]]; then
  NEEDS_MPS=1
fi

if ! GPU_UUID="$(nvidia-smi -i "${GPU_ID}" --query-gpu=uuid --format=csv,noheader | tr -d '[:space:]')"; then
  echo "Failed to resolve UUID for GPU_ID=${GPU_ID}" >&2
  exit 1
fi
if [[ -z "${GPU_UUID}" || "${GPU_UUID}" == *"No devices were found"* ]]; then
  echo "GPU_ID=${GPU_ID} is not visible to nvidia-smi" >&2
  exit 1
fi
GPU_NAME="$(nvidia-smi -i "${GPU_ID}" --query-gpu=name --format=csv,noheader | sed 's/^ *//')"

export CUDA_VISIBLE_DEVICES="${GPU_UUID}"
# Profiling CUDA barriers around VLM/AE timed sections (default on).
# Set GR00T_VA_SPLIT_CUDA_SYNC=0 to skip sync for ablation; ae_step_ms then
# under-reports GPU time (launch-only) but CB numerics stay correct.
export GR00T_VA_SPLIT_CUDA_SYNC="${GR00T_VA_SPLIT_CUDA_SYNC:-1}"
if [[ "${NEEDS_MPS}" -eq 1 ]]; then
  mkdir -p "${MPS_PIPE_DIR}" "${MPS_LOG_DIR}"
  export CUDA_MPS_PIPE_DIRECTORY="${MPS_PIPE_DIR}"
  export CUDA_MPS_LOG_DIRECTORY="${MPS_LOG_DIR}"
else
  unset CUDA_MPS_PIPE_DIRECTORY
  unset CUDA_MPS_LOG_DIRECTORY
fi
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

cleanup_mps_pipe_dir() {
  local pipe_dir="$1"
  rm -f \
    "${pipe_dir}/control" \
    "${pipe_dir}/control_privileged" \
    "${pipe_dir}/control_lock" \
    "${pipe_dir}/log" \
    "${pipe_dir}/nvidia-cuda-mps-control.pid" \
    2>/dev/null || true
}

MPS_STARTED=0
cleanup() {
  if [[ "${MPS_STARTED}" -eq 1 ]]; then
    export CUDA_MPS_PIPE_DIRECTORY="${MPS_PIPE_DIR}"
    echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true
    cleanup_mps_pipe_dir "${MPS_PIPE_DIR}"
  fi
}
trap cleanup EXIT

if [[ "${NEEDS_MPS}" -eq 1 ]]; then
  cleanup_mps_pipe_dir "${MPS_PIPE_DIR}"
  nvidia-cuda-mps-control -d || true
  mps_ready=0
  for _ in $(seq 1 50); do
    if [[ -S "${MPS_PIPE_DIR}/control" ]]; then
      mps_ready=1
      break
    fi
    sleep 0.2
  done
  if [[ "${mps_ready}" -ne 1 ]]; then
    echo "Failed to start MPS control daemon" >&2
    cat "${MPS_LOG_DIR}/control.log" >&2 || true
    exit 1
  fi
  MPS_STARTED=1
fi

{
  echo "RUN_TS=${RUN_TS}"
  echo "RUN_MODE=${RUN_MODE}"
  echo "PROFILE_MODE=${PROFILE_MODE}"
  echo "GPU_ID=${GPU_ID}"
  echo "GPU_UUID=${GPU_UUID}"
  echo "GPU_NAME=${GPU_NAME}"
  echo "DEVICE=${DEVICE}"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  echo "CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY:-}"
  echo "CUDA_MPS_LOG_DIRECTORY=${CUDA_MPS_LOG_DIRECTORY:-}"
  echo "MODEL_PATH=${MODEL_PATH}"
  echo "DATA_CONFIG=${DATA_CONFIG}"
  echo "EMBODIMENT_TAG=${EMBODIMENT_TAG}"
  echo "MAX_AE_BATCH_SIZE=${MAX_AE_BATCH_SIZE}"
  echo "MAX_VLM_BATCH_SIZE=${MAX_VLM_BATCH_SIZE}"
  echo "MAX_VLM_WAIT_MS=${MAX_VLM_WAIT_MS}"
  echo "BASELINE_BATCH_SIZE=${BASELINE_BATCH_SIZE}"
  echo "BASELINE_WAIT_MS=${BASELINE_WAIT_MS}"
  echo "PYTORCH_COMPILE_MODE=${PYTORCH_COMPILE_MODE:-disabled}"
} | tee "${RUN_LOG_DIR}/gpu_binding.log"

if [[ "${RUN_MODE}" == "server" ]]; then
  server_cmd=(
    "${PYTHON_BIN}" -m gr00t.eval.run_gr00t_server
    --port "${PORT}"
    --model-path "${MODEL_PATH}"
    --embodiment-tag "${EMBODIMENT_TAG}"
    --device "${DEVICE}"
    --denoising-steps "${DENOISING_STEPS}"
    --result-timeout-s "${TIMEOUT_S}"
  )
  case "${PROFILE_MODE}" in
    monolithic) ;;
    monolithic-batch)
      server_cmd+=(--monolithic-batch --max-batch-size "${BASELINE_BATCH_SIZE}" --max-wait-ms "${BASELINE_WAIT_MS}")
      ;;
    split-no-mps|split-mps)
      server_cmd+=(
        --va-split
        --va-split-max-ae-batch-size "${MAX_AE_BATCH_SIZE}"
        --va-split-max-vlm-batch-size "${MAX_VLM_BATCH_SIZE}"
        --va-split-max-vlm-wait-ms "${MAX_VLM_WAIT_MS}"
        --ae-sm-percent "${AE_SM_PERCENT}"
        --vlm-sm-percent "${VLM_SM_PERCENT}"
      )
      ;;
  esac
  append_pytorch_compile_mode_arg server_cmd
  "${server_cmd[@]}" "$@" 2>&1 | tee "${RUN_LOG_DIR}/run_gr00t_server.log"
else
  json_output="${RUN_LOG_DIR}/profile.json"
  profile_cmd=(
    "${PYTHON_BIN}" scripts/profile_va_split.py
    --model-path "${MODEL_PATH}"
    --data-config "${DATA_CONFIG}"
    --embodiment-tag "${EMBODIMENT_TAG}"
    --device "${DEVICE}"
    --mode "${PROFILE_MODE}"
    --num-requests "${NUM_REQUESTS}"
    --request-rate-hz "${REQUEST_RATE_HZ}"
    --arrival-seed "${ARRIVAL_SEED}"
    --max-inflight "${MAX_INFLIGHT}"
    --batch-size "${BASELINE_BATCH_SIZE}"
    --denoising-steps "${DENOISING_STEPS}"
    --warmup-requests "${WARMUP_REQUESTS}"
    --timeout-s "${TIMEOUT_S}"
    --max-ae-batch-size "${MAX_AE_BATCH_SIZE}"
    --max-vlm-batch-size "${MAX_VLM_BATCH_SIZE}"
    --max-vlm-wait-ms "${MAX_VLM_WAIT_MS}"
    --max-wait-ms "${BASELINE_WAIT_MS}"
    --ae-sm-percent "${AE_SM_PERCENT}"
    --vlm-sm-percent "${VLM_SM_PERCENT}"
    --json-output "${json_output}"
  )
  append_pytorch_compile_mode_arg profile_cmd
  if [[ "${PROFILE_MODE}" != "split-mps" ]]; then
    profile_cmd+=(--no-require-mps-env)
  fi
  "${profile_cmd[@]}" "$@" 2>&1 | tee "${RUN_LOG_DIR}/profile.log"
fi
