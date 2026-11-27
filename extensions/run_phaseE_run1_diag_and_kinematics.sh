#!/usr/bin/env bash
# =============================================================================
# Phase E — GPU Run 1 (~25-30 min on RTX 4090)
#   Stage 1: Track 2B Zero-Training Sim2Real 14-Condition Diagnostic Battery
#            (Physical, Motor Kp/Lag, 50/100ms Latency Raw vs Chunk-Aligned,
#             Proprioceptive Noise+Bias, Agentview 24px Patch / Full Blackout,
#             Wrist0 Patch) for Base BC (H=8) & Nominal FPO++ 960k (H=16).
#   Stage 2: Track 4 Post-Hoc 24-DoF Bimanual Inspire Hand Kinematics,
#            Counterfactual State-Matched Wrist-vs-Finger Drift & Synergy PCA.
#
# Single-script with hard timeout + optional trap EXIT cloud shutdown.
# NEVER sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
#
# Usage:
#   tmux new -d -s phaseE_run1 'bash extensions/run_phaseE_run1_diag_and_kinematics.sh 2>&1 | tee phaseE_run1.log'
# =============================================================================
set -euo pipefail

SEED="${SEED:-0}"
NUM_EPISODES_SIM2REAL="${NUM_EPISODES_SIM2REAL:-50}"
NUM_EPISODES_KINEMATICS="${NUM_EPISODES_KINEMATICS:-50}"
NUM_ENVS_SIM2REAL="${NUM_ENVS_SIM2REAL:-15}"
NUM_ENVS_KINEMATICS="${NUM_ENVS_KINEMATICS:-10}"
SAVE_VIDEOS="${SAVE_VIDEOS:-True}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${FPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
MANIP_DIR="${FPO_MANIP_DIR:-${ROOT_DIR}/fpo-control/manipulation_experiments}"
EXT_DIR="${ROOT_DIR}/extensions"
RUN_ROOT="${ROOT_DIR}/storage/runs"

BC_CKPT="downloaded_checkpoints/lainyisy_step_10000"
FPO_CKPT="${RUN_ROOT}/phaseB_fpo++_boxcleanup_s0/checkpoints/step_960000"

OUT_SIM2REAL="${RUN_ROOT}/track2b_sim2real_diag"
OUT_KINEMATICS="${RUN_ROOT}/track4_inspire_kinematics"
GPU_CSV="${ROOT_DIR}/phaseE_run1_gpu.csv"

mkdir -p "${OUT_SIM2REAL}" "${OUT_KINEMATICS}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  if [[ -n "${GPU_MON_PID}" ]]; then
    kill "${GPU_MON_PID}" 2>/dev/null || true
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Phase E Run 1 exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  if [[ -f "${OUT_SIM2REAL}/sim2real_summary.md" ]]; then
    echo "=== Track 2B Sim2Real Summary ==="
    cat "${OUT_SIM2REAL}/sim2real_summary.md"
  fi
  if [[ -f "${OUT_KINEMATICS}/kinematics_summary.md" ]]; then
    echo "=== Track 4 Kinematics Summary ==="
    cat "${OUT_KINEMATICS}/kinematics_summary.md"
  fi
  df -h "${ROOT_DIR}" || true
  sync
  if [[ "${AUTO_SHUTDOWN}" == "1" ]]; then
    echo "[$(date '+%F %T')] AUTO_SHUTDOWN=1 -> shutting down cloud instance in 10s..."
    sleep 10
    /usr/bin/shutdown || shutdown -h now || true
  else
    echo "[$(date '+%F %T')] AUTO_SHUTDOWN=0 -> leaving instance running."
  fi
}
trap cleanup_and_shutdown EXIT

if [[ -f "${ROOT_DIR}/activate.sh" ]]; then
  source "${ROOT_DIR}/activate.sh"
elif [[ -f "${MANIP_DIR}/source_env.sh" ]]; then
  source "${MANIP_DIR}/source_env.sh"
fi
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export FPO_MANIP_DIR="${MANIP_DIR}"
export PYTHONPATH="${MANIP_DIR}:${EXT_DIR}:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-offline}"
cd "${MANIP_DIR}"

if [[ ! -d "${BC_CKPT}" ]]; then
  echo "ERROR: Base BC checkpoint not found at ${MANIP_DIR}/${BC_CKPT}"
  exit 1
fi
if [[ ! -d "${FPO_CKPT}" ]]; then
  echo "ERROR: Nominal FPO++ checkpoint not found at ${FPO_CKPT}"
  exit 1
fi

nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,nounits -l 5 > "${GPU_CSV}" 2>/dev/null &
GPU_MON_PID=$!

echo "============================================================"
echo "[$(date '+%F %T')] Stage 1/2: Track 2B 14-Condition Sim2Real Diagnostics + Latency Alignment (resume-aware)"
echo "============================================================"
timeout 5400 python "${EXT_DIR}/eval_sim2real.py" \
  --env_name TwoArmBoxCleanup \
  --policies \
    "Base_BC::${BC_CKPT}::True::8" \
    "FPO++_960k::${FPO_CKPT}::False::16" \
  --num_episodes "${NUM_EPISODES_SIM2REAL}" \
  --num_envs "${NUM_ENVS_SIM2REAL}" \
  --save_sample_videos "${SAVE_VIDEOS}" \
  --resume_existing True \
  --output_dir "${OUT_SIM2REAL}" \
  --seed "${SEED}"

echo "============================================================"
echo "[$(date '+%F %T')] Stage 2/2: Track 4 24-DoF Inspire Hand Kinematics & Synergy PCA"
echo "============================================================"
timeout 1800 python "${EXT_DIR}/analyze_inspire_kinematics.py" \
  --env_name TwoArmBoxCleanup \
  --bc_checkpoint "${BC_CKPT}" \
  --fpo_checkpoint "${FPO_CKPT}" \
  --bc_horizon 8 \
  --fpo_horizon 16 \
  --num_episodes "${NUM_EPISODES_KINEMATICS}" \
  --num_envs "${NUM_ENVS_KINEMATICS}" \
  --output_dir "${OUT_KINEMATICS}" \
  --seed "${SEED}"

echo "[$(date '+%F %T')] Phase E Run 1 (Stage 1 + Stage 2) completed cleanly!"
