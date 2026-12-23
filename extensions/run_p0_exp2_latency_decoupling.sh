#!/usr/bin/env bash
# =============================================================================
# P0 Experiment 2 — Control Latency Phase-Alignment vs. Replanning Frequency Decoupling
# Pure evaluation on existing frozen checkpoints (~35-50 min on 1x RTX 4090).
#
# Fixed H_pred=16, compares [0:16] vs [0:14] (replan freq only) vs [2:16] (skip-2 align)
# + [0:15] vs [1:16] across 6 latency regimes (0ms, 50ms, 100ms, random, jitter, jitter+framedrop).
#
# Usage:
#   MODE=full NUM_EPISODES=100 AUTO_SHUTDOWN=1 bash extensions/run_p0_exp2_latency_decoupling.sh
#   MODE=smoke NUM_EPISODES=10 AUTO_SHUTDOWN=0 bash extensions/run_p0_exp2_latency_decoupling.sh
# =============================================================================
set -euo pipefail

MODE="${MODE:-full}"
NUM_EPISODES="${NUM_EPISODES:-100}"
NUM_ENVS="${NUM_ENVS:-15}"
SEED="${SEED:-0}"
TIMEOUT_SEC="${TIMEOUT_SEC:-18000}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

ROOT_DIR="/root/autodl-tmp/FPO++"
MANIP_DIR="${ROOT_DIR}/fpo-control/manipulation_experiments"
EXT_DIR="${ROOT_DIR}/extensions"
OUT_DIR="${ROOT_DIR}/storage/runs/p0_exp2_latency_decoupling"
GPU_CSV="${ROOT_DIR}/p0_exp2_latency_${MODE}_gpu.csv"
mkdir -p "${OUT_DIR}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  [[ -n "${GPU_MON_PID}" ]] && kill "${GPU_MON_PID}" 2>/dev/null || true
  echo "============================================================"
  echo "[$(date '+%F %T')] P0 Exp 2 (MODE=${MODE}) exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  if [[ "${MODE}" == "smoke" && -f "${OUT_DIR}_smoke/latency_decoupling_summary.md" ]]; then
    cat "${OUT_DIR}_smoke/latency_decoupling_summary.md"
  elif [[ -f "${OUT_DIR}/latency_decoupling_summary.md" ]]; then
    cat "${OUT_DIR}/latency_decoupling_summary.md"
  fi
  sync
  if [[ "${AUTO_SHUTDOWN}" == "1" ]]; then
    echo "[$(date '+%F %T')] AUTO_SHUTDOWN=1 -> shutting down AutoDL instance in 10s..."
    sleep 10
    /usr/bin/shutdown || shutdown -h now || true
  fi
}
trap cleanup_and_shutdown EXIT

# shellcheck disable=SC1091
source "${ROOT_DIR}/activate.sh"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export FPO_MANIP_DIR="${MANIP_DIR}"
export PYTHONPATH="${MANIP_DIR}:${EXT_DIR}:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MUJOCO_GL=egl
cd "${MANIP_DIR}"

nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,nounits -l 5 > "${GPU_CSV}" 2>/dev/null &
GPU_MON_PID=$!

POL_960K="FPO++_960k::${ROOT_DIR}/saved_policies/boxcleanup_fpo++_960k::False"
POL_168M="Sim2Real_DR_1.68M::${ROOT_DIR}/saved_policies/boxcleanup_sim2real_fpo++_1.68M::False"

if [[ "${MODE}" == "smoke" ]]; then
  timeout 1200 python "${EXT_DIR}/eval_latency_decoupling.py" \
    --policies "${POL_960K}" \
    --strategies orig_0_16 freq_0_14 align_2_16 \
    --conditions delay_0ms delay_100ms delay_100ms_jitter_framedrop \
    --num_episodes "${NUM_EPISODES}" \
    --num_envs 6 \
    --output_dir "${OUT_DIR}_smoke" \
    --seed "${SEED}"
  python "${EXT_DIR}/plot_p0_latency_decoupling.py" \
    --json "${OUT_DIR}_smoke/latency_decoupling_results.json" \
    --out "${OUT_DIR}_smoke/fig_p0_exp2_latency_decoupling.svg"
  exit 0
fi

timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_latency_decoupling.py" \
  --policies "${POL_960K}" "${POL_168M}" \
  --strategies orig_0_16 freq_0_14 align_2_16 freq_0_15 align_1_16 \
  --num_episodes "${NUM_EPISODES}" \
  --num_envs "${NUM_ENVS}" \
  --output_dir "${OUT_DIR}" \
  --resume_existing True \
  --seed "${SEED}"

python "${EXT_DIR}/plot_p0_latency_decoupling.py" \
  --json "${OUT_DIR}/latency_decoupling_results.json" \
  --out "${OUT_DIR}/fig_p0_exp2_latency_decoupling.svg"

echo "[$(date '+%F %T')] P0 Exp 2 COMPLETE! Results in ${OUT_DIR}"
