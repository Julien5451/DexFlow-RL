#!/usr/bin/env bash
# =============================================================================
# Track 3A-v2 — Best-of-N Q-Critic Ablation & Large-N Scaling (Zero Re-Collection!)
#
# Reuses existing 500-ep q_dataset.pt from Track 3A Pilot:
#   Stage 1: Train Conservative Ensemble Q (K=5, MC gamma=0.96, bootstrapped)   [~1.5 min]
#   Stage 2: Train IQL Expectile Ensemble Q (K=5, td_expectile tau=0.7, 80 ep)  [~2.5 min]
#   Stage 3: Extend existing Single_MSE_Q to N in {64, 128} (Goodhart check!)   [~10 min]
#   Stage 4: Evaluate Ensemble_K5_MC (LCB beta=1.0) on N in {4, 8, 16, 32, 64}  [~26 min]
#   Stage 5: Evaluate Ensemble_K5_IQL (LCB beta=0.5) on N in {8, 16, 32, 64}    [~21 min]
#
# Total runtime: ~60-65 min on RTX 4090 (15 envs, 80 eps/point).
#
# Usage:
#   # Quick train-only check (~4 min):
#   TRAIN_ONLY=1 bash extensions/run_track3a_v2.sh
#
#   # Full Track 3A-v2 (~62 min):
#   tmux new -d -s track3a_v2 'bash extensions/run_track3a_v2.sh 2>&1 | tee track3a_v2.log'
# =============================================================================
set -euo pipefail

AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"
TRAIN_ONLY="${TRAIN_ONLY:-0}"
EVAL_EPISODES="${EVAL_EPISODES:-80}"
TIMEOUT_SEC="${TIMEOUT_SEC:-7200}"  # 2h hard ceiling

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${FPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
MANIP_DIR="${FPO_MANIP_DIR:-${ROOT_DIR}/fpo-control/manipulation_experiments}"
EXT_DIR="${ROOT_DIR}/extensions"
OUT_DIR="${ROOT_DIR}/storage/runs/track3a_boxcleanup_bc"
DATASET_PATH="${OUT_DIR}/q_dataset.pt"
SINGLE_CKPT="${OUT_DIR}/critic_single_mse/q_critic.pt"

if [[ ! -f "${DATASET_PATH}" ]]; then
  echo "ERROR: Existing dataset not found at ${DATASET_PATH}"
  exit 1
fi
if [[ ! -f "${SINGLE_CKPT}" ]]; then
  echo "ERROR: Existing Single MSE Q checkpoint not found at ${SINGLE_CKPT}"
  exit 1
fi

cleanup_and_shutdown() {
  local rc=$?
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 3A-v2 exiting with code ${rc}"
  for sub in eval_single_mse eval_single_mse_largeN eval_ensemble_mc_lcb eval_ensemble_iql_lcb; do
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

# Activate env & clean proxy/CUDA env (NEVER set expandable_segments:True on Docker!)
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
echo "[$(date '+%F %T')] Starting Track 3A-v2 (Reusing 500-ep ${DATASET_PATH})"
echo "  EVAL_EPISODES=${EVAL_EPISODES} | TRAIN_ONLY=${TRAIN_ONLY}"
echo "============================================================"

# Print existing Single MSE Q diagnostics for reference
if [[ -f "${OUT_DIR}/critic_single_mse/train_diagnostics.json" ]]; then
  echo "--- Reference: Existing Single_MSE_Q best_val_metrics ---"
  python -c "import json; d=json.load(open('${OUT_DIR}/critic_single_mse/train_diagnostics.json')); print(json.dumps({'dataset_sr': d['dataset_metadata']['random_n1_success_rate'], 'best_val_metrics': d['best_val_metrics']}, indent=2))"
fi

ENS_MC_DIR="${OUT_DIR}/critic_ensemble_k5_mc"
ENS_IQL_DIR="${OUT_DIR}/critic_ensemble_k5_iql"

# Stage 1: Train Conservative Ensemble Q (K=5, MC returns, bootstrapped)
echo "[$(date '+%F %T')] Stage 1: Training Ensemble_K5_MC (K=5, MC gamma=0.96, 40 epochs)..."
python "${EXT_DIR}/train_q_critic.py" \
  --dataset_path "${DATASET_PATH}" \
  --output_dir "${ENS_MC_DIR}" \
  --target_mode mc \
  --loss_type mse \
  --gamma 0.96 \
  --num_ensembles 5 \
  --bootstrap_ensemble True \
  --epochs 40 \
  --batch_size 256 \
  --lr 3e-4 \
  --seed 0

# Stage 2: Train IQL Expectile Ensemble Q (K=5, td_expectile tau=0.7, 80 epochs)
echo "[$(date '+%F %T')] Stage 2: Training Ensemble_K5_IQL (K=5, td_expectile tau=0.7, 80 epochs)..."
python "${EXT_DIR}/train_q_critic.py" \
  --dataset_path "${DATASET_PATH}" \
  --output_dir "${ENS_IQL_DIR}" \
  --target_mode td_expectile \
  --expectile_tau 0.7 \
  --polyak_tau 0.005 \
  --loss_type mse \
  --gamma 0.96 \
  --num_ensembles 5 \
  --bootstrap_ensemble True \
  --epochs 80 \
  --batch_size 256 \
  --lr 3e-4 \
  --seed 0

if [[ "${TRAIN_ONLY}" == "1" ]]; then
  echo "[$(date '+%F %T')] TRAIN_ONLY=1 -> stopping after critic training & diagnostics."
  exit 0
fi

# Stage 3: Extend existing Single_MSE_Q to N in {64, 128} (test Goodhart overoptimization!)
echo "[$(date '+%F %T')] Stage 3: Extending Single_MSE_Q to N in {64, 128} (${EVAL_EPISODES} eps/point)..."
timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_best_of_n.py" \
  --task TwoArmBoxCleanup \
  --checkpoint_path downloaded_checkpoints/lainyisy_step_10000 \
  --use_ema True \
  --critic_checkpoint_path "${SINGLE_CKPT}" \
  --critic_label Single_MSE_Q_LargeN \
  --score_mode mean \
  --n_action_steps 8 \
  --n_candidates_list 64 128 \
  --eval_zero_sampling False \
  --num_episodes "${EVAL_EPISODES}" \
  --num_envs 15 \
  --max_microbatch 256 \
  --latency_trials 40 \
  --seed 42 \
  --output_dir "${OUT_DIR}/eval_single_mse_largeN" \
  --save_videos True

# Stage 4: Evaluate Ensemble_K5_MC (LCB beta=1.0) on N in {4, 8, 16, 32, 64}
echo "[$(date '+%F %T')] Stage 4: Evaluating Ensemble_K5_MC (LCB beta=1.0) on N in {4, 8, 16, 32, 64}..."
timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_best_of_n.py" \
  --task TwoArmBoxCleanup \
  --checkpoint_path downloaded_checkpoints/lainyisy_step_10000 \
  --use_ema True \
  --critic_checkpoint_path "${ENS_MC_DIR}/q_critic.pt" \
  --critic_label Ensemble_K5_MC_LCB \
  --score_mode lcb \
  --lcb_beta 1.0 \
  --n_action_steps 8 \
  --n_candidates_list 4 8 16 32 64 \
  --eval_zero_sampling False \
  --num_episodes "${EVAL_EPISODES}" \
  --num_envs 15 \
  --max_microbatch 256 \
  --latency_trials 40 \
  --seed 42 \
  --output_dir "${OUT_DIR}/eval_ensemble_mc_lcb" \
  --save_videos True

# Stage 5: Evaluate Ensemble_K5_IQL (LCB beta=0.5) on N in {8, 16, 32, 64}
echo "[$(date '+%F %T')] Stage 5: Evaluating Ensemble_K5_IQL (LCB beta=0.5) on N in {8, 16, 32, 64}..."
timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_best_of_n.py" \
  --task TwoArmBoxCleanup \
  --checkpoint_path downloaded_checkpoints/lainyisy_step_10000 \
  --use_ema True \
  --critic_checkpoint_path "${ENS_IQL_DIR}/q_critic.pt" \
  --critic_label Ensemble_K5_IQL_LCB \
  --score_mode lcb \
  --lcb_beta 0.5 \
  --n_action_steps 8 \
  --n_candidates_list 8 16 32 64 \
  --eval_zero_sampling False \
  --num_episodes "${EVAL_EPISODES}" \
  --num_envs 15 \
  --max_microbatch 256 \
  --latency_trials 40 \
  --seed 42 \
  --output_dir "${OUT_DIR}/eval_ensemble_iql_lcb" \
  --save_videos True

echo "[$(date '+%F %T')] Track 3A-v2 pipeline finished successfully!"
