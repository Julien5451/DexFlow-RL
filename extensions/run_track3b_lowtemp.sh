#!/usr/bin/env bash
# =============================================================================
# Track 3B-v2 — Low-Temperature Proposal (x_1 ~ N(0, sigma^2 I)) + Best-of-N
#
# Zero data collection & zero retraining! Reuses already-trained:
#   storage/runs/track3b_threading_vfpo_7.2M/critic_ensemble_k5_fulldata/q_critic.pt
#
# Tests whether shrinking Flow Matching proposal temperature sigma in {0.25, 0.50}
# eliminates millimeter-jitter outliers on TwoArmThreading (Vanilla FPO @ 7.20M) and
# allows Best-of-N to beat zero_sampling (70.0%):
#   Part 1: sigma=0.25, Ensemble_K5_FullData (mean)       on N in {1, 16, 32} [~12 min]
#   Part 2: sigma=0.50, Ensemble_K5_FullData (mean)       on N in {1, 16, 32} [~12 min]
#   Part 3: sigma=0.25, Ensemble_K5_FullData (LCB b=0.25) on N in {16, 32}    [~8 min]
#
# Total runtime: ~32-36 min on RTX 4090 (15 envs, 100 eps/point).
# =============================================================================
set -euo pipefail

EVAL_EPISODES="${EVAL_EPISODES:-100}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"
TIMEOUT_SEC="${TIMEOUT_SEC:-4200}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${FPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
MANIP_DIR="${FPO_MANIP_DIR:-${ROOT_DIR}/fpo-control/manipulation_experiments}"
EXT_DIR="${ROOT_DIR}/extensions"
OUT_DIR="${ROOT_DIR}/storage/runs/track3b_threading_vfpo_7.2M"
POLICY_CKPT="${ROOT_DIR}/storage/runs/track1_threading_vanilla_fpo_s0/checkpoints/step_7200000"
ENS_CKPT="${OUT_DIR}/critic_ensemble_k5_fulldata/q_critic.pt"

if [[ ! -f "${ENS_CKPT}" ]]; then
  echo "ERROR: Missing critic checkpoint at ${ENS_CKPT}"
  exit 1
fi

cleanup_and_shutdown() {
  local rc=$?
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 3B Low-Temp exiting with code ${rc}"
  for sub in eval_lowtemp_s025_mean eval_lowtemp_s050_mean eval_lowtemp_s025_lcb025; do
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
echo "[$(date '+%F %T')] Starting Track 3B-v2 Low-Temperature Best-of-N (Vanilla FPO @ 7.20M)"
echo "  ENS_CKPT=${ENS_CKPT} | EVAL_EPISODES=${EVAL_EPISODES}"
echo "============================================================"

# Part 1: sigma = 0.25, Ensemble Mean on N in {1, 16, 32}
echo "[$(date '+%F %T')] Part 1/3: sigma=0.25 | Ensemble Mean | N in {1, 16, 32}..."
timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_best_of_n.py" \
  --task TwoArmThreading \
  --checkpoint_path "${POLICY_CKPT}" \
  --use_ema False \
  --critic_checkpoint_path "${ENS_CKPT}" \
  --critic_label Ens_K5_Full_Mean_s025 \
  --score_mode mean \
  --lcb_beta 0.0 \
  --noise_std 0.25 \
  --n_action_steps 16 \
  --n_candidates_list 1 16 32 \
  --eval_zero_sampling False \
  --num_episodes "${EVAL_EPISODES}" \
  --num_envs 15 \
  --max_microbatch 256 \
  --latency_trials 20 \
  --seed 42 \
  --output_dir "${OUT_DIR}/eval_lowtemp_s025_mean" \
  --save_videos False

# Part 2: sigma = 0.50, Ensemble Mean on N in {1, 16, 32}
echo "[$(date '+%F %T')] Part 2/3: sigma=0.50 | Ensemble Mean | N in {1, 16, 32}..."
timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_best_of_n.py" \
  --task TwoArmThreading \
  --checkpoint_path "${POLICY_CKPT}" \
  --use_ema False \
  --critic_checkpoint_path "${ENS_CKPT}" \
  --critic_label Ens_K5_Full_Mean_s050 \
  --score_mode mean \
  --lcb_beta 0.0 \
  --noise_std 0.50 \
  --n_action_steps 16 \
  --n_candidates_list 1 16 32 \
  --eval_zero_sampling False \
  --num_episodes "${EVAL_EPISODES}" \
  --num_envs 15 \
  --max_microbatch 256 \
  --latency_trials 20 \
  --seed 42 \
  --output_dir "${OUT_DIR}/eval_lowtemp_s050_mean" \
  --save_videos False

# Part 3: sigma = 0.25, Ensemble LCB (beta = 0.25) on N in {16, 32}
echo "[$(date '+%F %T')] Part 3/3: sigma=0.25 | Ensemble LCB (beta=0.25) | N in {16, 32}..."
timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_best_of_n.py" \
  --task TwoArmThreading \
  --checkpoint_path "${POLICY_CKPT}" \
  --use_ema False \
  --critic_checkpoint_path "${ENS_CKPT}" \
  --critic_label Ens_K5_Full_LCB025_s025 \
  --score_mode lcb \
  --lcb_beta 0.25 \
  --noise_std 0.25 \
  --n_action_steps 16 \
  --n_candidates_list 16 32 \
  --eval_zero_sampling False \
  --num_episodes "${EVAL_EPISODES}" \
  --num_envs 15 \
  --max_microbatch 256 \
  --latency_trials 20 \
  --seed 42 \
  --output_dir "${OUT_DIR}/eval_lowtemp_s025_lcb025" \
  --save_videos False

echo "[$(date '+%F %T')] Track 3B Low-Temp finished cleanly!"
