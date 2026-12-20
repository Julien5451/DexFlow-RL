#!/usr/bin/env bash
# =============================================================================
# Track 8 — Stage 3 (Part C): Zero-Shot OOD Physics Robustness + Demo MP4 Videos
#
# Runs:
#   1) Unified 7-regime OOD physics robustness matrix across ALL Part A & Part B
#      checkpoints (`2048 envs x 1200 steps`, ~12 min).
#   2) Records 6-second 720x720 MP4 demo videos of best PPO vs best FPO++ (~3 min).
#
# Supports AUTO_SHUTDOWN=1 (default) + timeout + nvidia-smi monitoring.
# =============================================================================
set -euo pipefail

NUM_ENVS="${NUM_ENVS:-2048}"
EVAL_STEPS="${EVAL_STEPS:-1200}"
VIDEO_LENGTH="${VIDEO_LENGTH:-360}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

ROOT_DIR="/root/autodl-tmp/FPO++"
ISAAC_DIR="${ROOT_DIR}/fpo-control/isaaclab_experiments"
EXT_DIR="${ROOT_DIR}/extensions"
RUNS_ROOT="${ROOT_DIR}/storage/runs/track8_shadow_hand"
OUT_DIR="${RUNS_ROOT}/partC_robustness"
VID_DIR="${OUT_DIR}/videos"
GPU_CSV="${ROOT_DIR}/track8_stage3_partC_gpu.csv"
mkdir -p "${OUT_DIR}" "${VID_DIR}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  if [[ -n "${GPU_MON_PID}" ]]; then
    kill "${GPU_MON_PID}" 2>/dev/null || true
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 8 Stage 3 (Part C) exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  if [[ -f "${OUT_DIR}/track8_robustness_summary.md" ]]; then
    cat "${OUT_DIR}/track8_robustness_summary.md"
  fi
  ls -lh "${VID_DIR}"/*.mp4 2>/dev/null || true
  df -h / /root/autodl-tmp || true
  sync
  if [[ "${AUTO_SHUTDOWN}" == "1" ]]; then
    echo "[$(date '+%F %T')] AUTO_SHUTDOWN=1 -> shutting down AutoDL instance in 10s..."
    sleep 10
    /usr/bin/shutdown || shutdown -h now || true
  fi
}
trap cleanup_and_shutdown EXIT

# shellcheck disable=SC1091
source "${ROOT_DIR}/activate_isaaclab.sh"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export WANDB_MODE=offline
cd "${ISAAC_DIR}"

nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,nounits -l 5 > "${GPU_CSV}" 2>/dev/null &
GPU_MON_PID=$!

if [[ ! -f "${OUT_DIR}/track8_robustness_summary.md" ]]; then
  echo "============================================================"
  echo "[$(date '+%F %T')] Part C.1: Running 7-Regime OOD Physics Robustness Matrix..."
  echo "============================================================"
  timeout 3600 python "${EXT_DIR}/track8_eval_robustness.py" \
    --headless \
    --num_envs "${NUM_ENVS}" \
    --eval_steps "${EVAL_STEPS}" \
    --runs_root "${RUNS_ROOT}" \
    --output_dir "${OUT_DIR}"
else
  echo "[SKIP] Robustness matrix already exists at ${OUT_DIR}/track8_robustness_summary.md"
fi

echo "============================================================"
echo "[$(date '+%F %T')] Part C.2: Recording Shadow Hand MP4 Demo Videos..."
echo "============================================================"
rec_vid() {
  local name="$1"
  local kind="$2"
  local ckpt="$3"
  if [[ ! -f "${ckpt}" ]]; then
    echo "[SKIP] Missing ckpt ${ckpt} for video ${name}"
    return 0
  fi
  if ls "${VID_DIR}/${name}"*.mp4 >/dev/null 2>&1; then
    echo "[SKIP] Video ${name} already recorded."
    return 0
  fi
  timeout 600 python "${EXT_DIR}/track8_record_videos.py" \
    --headless \
    --kind "${kind}" \
    --ckpt "${ckpt}" \
    --name "${name}" \
    --video_length "${VIDEO_LENGTH}" \
    --output_dir "${VID_DIR}"
}

rec_vid "A1_PPO_s0" "rsl_ppo" "${RUNS_ROOT}/shadow_ppo_scratch_s0/model_2500.pt"
rec_vid "B3_BC_to_PPO" "rsl_ppo" "${RUNS_ROOT}/partB/B3_shadow_bc_to_ppo/model_final.pt"
rec_vid "B4_BC_to_FPO_PPO_eps001" "fpo_rl" "${RUNS_ROOT}/partB/B4_shadow_bc_to_fpo_ppo_eps001/model_final.pt"
rec_vid "B5b_BC_to_FPO_ASPO_eps005" "fpo_rl" "${RUNS_ROOT}/partB/B5b_shadow_bc_to_fpo_aspo_eps005/model_final.pt"

echo "[$(date '+%F %T')] Track 8 Stage 3 (Part C) COMPLETED!"
