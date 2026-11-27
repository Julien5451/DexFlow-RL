#!/usr/bin/env bash
# =============================================================================
# Track 3A-v3 — Surgical Beta-Calibration Verification on Existing Ensemble_K5_MC
#
# Zero data collection & zero retraining! Reuses already-trained:
#   storage/runs/track3a_boxcleanup_bc/critic_ensemble_k5_mc/q_critic.pt
#
# Tests our quantitative prediction (EnsStd ~ 0.060 vs CandQStd ~ 0.023):
#   1. Ensemble_K5_MC with score_mode=mean (beta=0.0)   on N in {16, 32, 64} [~15 min]
#   2. Ensemble_K5_MC with score_mode=lcb  (beta=0.25)  on N in {16, 32, 64} [~15 min]
#
# Total runtime: ~28-32 min on RTX 4090 (15 envs, 80 eps/point).
#
# Usage:
#   tmux new -d -s track3a_v3 'bash extensions/run_track3a_v3_beta_check.sh 2>&1 | tee track3a_v3.log'
# =============================================================================
set -euo pipefail

AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"
EVAL_EPISODES="${EVAL_EPISODES:-80}"
TIMEOUT_SEC="${TIMEOUT_SEC:-3600}"  # 1h hard ceiling

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${FPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
MANIP_DIR="${FPO_MANIP_DIR:-${ROOT_DIR}/fpo-control/manipulation_experiments}"
EXT_DIR="${ROOT_DIR}/extensions"
OUT_DIR="${ROOT_DIR}/storage/runs/track3a_boxcleanup_bc"
ENS_CKPT="${OUT_DIR}/critic_ensemble_k5_mc/q_critic.pt"

if [[ ! -f "${ENS_CKPT}" ]]; then
  echo "ERROR: Existing Ensemble_K5_MC checkpoint not found at ${ENS_CKPT}"
  exit 1
fi

cleanup_and_shutdown() {
  local rc=$?
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 3A-v3 exiting with code ${rc}"
  for sub in eval_ensemble_mc_mean eval_ensemble_mc_lcb025; do
    if [[ -f "${OUT_DIR}/${sub}/best_of_n_summary.md" ]]; then
      echo "=== ${sub} ==="
      cat "${OUT_DIR}/${sub}/best_of_n_summary.md"
    fi
  done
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
export WANDB_MODE="${WANDB_MODE:-offline}"
cd "${MANIP_DIR}"

echo "============================================================"
echo "[$(date '+%F %T')] Starting Track 3A-v3 Beta-Calibration Check"
echo "  CKPT=${ENS_CKPT} | EVAL_EPISODES=${EVAL_EPISODES}"
echo "============================================================"

# 1. Pure Ensemble Mean (beta = 0.0) on N in {16, 32, 64}
echo "[$(date '+%F %T')] Part 1/2: Ensemble_K5_MC (score_mode=mean, beta=0.0) on N in {16, 32, 64}..."
timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_best_of_n.py" \
  --task TwoArmBoxCleanup \
  --checkpoint_path downloaded_checkpoints/lainyisy_step_10000 \
  --use_ema True \
  --critic_checkpoint_path "${ENS_CKPT}" \
  --critic_label Ensemble_K5_MC_Mean \
  --score_mode mean \
  --lcb_beta 0.0 \
  --n_action_steps 8 \
  --n_candidates_list 16 32 64 \
  --eval_zero_sampling False \
  --num_episodes "${EVAL_EPISODES}" \
  --num_envs 15 \
  --max_microbatch 256 \
  --latency_trials 40 \
  --seed 42 \
  --output_dir "${OUT_DIR}/eval_ensemble_mc_mean" \
  --save_videos True

# 2. Calibrated Mild LCB (beta = 0.25, ~0.25 * 0.060 = 0.015 < CandQStd 0.023) on N in {16, 32, 64}
echo "[$(date '+%F %T')] Part 2/2: Ensemble_K5_MC (score_mode=lcb, beta=0.25) on N in {16, 32, 64}..."
timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_best_of_n.py" \
  --task TwoArmBoxCleanup \
  --checkpoint_path downloaded_checkpoints/lainyisy_step_10000 \
  --use_ema True \
  --critic_checkpoint_path "${ENS_CKPT}" \
  --critic_label Ensemble_K5_MC_LCB025 \
  --score_mode lcb \
  --lcb_beta 0.25 \
  --n_action_steps 8 \
  --n_candidates_list 16 32 64 \
  --eval_zero_sampling False \
  --num_episodes "${EVAL_EPISODES}" \
  --num_envs 15 \
  --max_microbatch 256 \
  --latency_trials 40 \
  --seed 42 \
  --output_dir "${OUT_DIR}/eval_ensemble_mc_lcb025" \
  --save_videos True

echo "[$(date '+%F %T')] Track 3A-v3 Beta-Calibration Check finished successfully!"
