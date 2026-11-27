#!/usr/bin/env bash
# =============================================================================
# Track 3A — Best-of-N Q-Critic Test-Time Scaling Pilot (TwoArmBoxCleanup Base BC)
#
# Single-script pipeline with optional cloud shutdown on EXIT:
#   Stage 1: Collect offline stochastic rollouts (zero_sampling=False) + frozen obs_cond
#   Stage 2: Train Single MSE Q-Critic (TwoStreamQCritic) + print held-out diagnostics
#   Stage 3: Evaluate zero_sampling=True reference + Best-of-N (N in {1,2,4,8,16,32})
#            + single-robot (B=1) CUDA latency benchmark
#   Optional (RUN_ENSEMBLE=1): Also train & eval Conservative Ensemble Q (K=5, LCB)
#
# Usage:
#   # 1. Fast smoke test (~2 min):
#   SMOKE_ONLY=1 bash extensions/run_track3a_pilot.sh
#
#   # 2. Full Track 3A Pilot (~70 min):
#   tmux new -d -s track3a 'bash extensions/run_track3a_pilot.sh 2>&1 | tee track3a_pilot.log'
# =============================================================================
set -euo pipefail

AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"
SMOKE_ONLY="${SMOKE_ONLY:-0}"
FORCE_RECOLLECT="${FORCE_RECOLLECT:-0}"
RUN_ENSEMBLE="${RUN_ENSEMBLE:-0}"
COLLECT_EPISODES="${COLLECT_EPISODES:-500}"
EVAL_EPISODES="${EVAL_EPISODES:-80}"
TIMEOUT_SEC="${TIMEOUT_SEC:-7200}"  # 2h hard ceiling

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${FPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
MANIP_DIR="${FPO_MANIP_DIR:-${ROOT_DIR}/fpo-control/manipulation_experiments}"
EXT_DIR="${ROOT_DIR}/extensions"
OUT_DIR="${ROOT_DIR}/storage/runs/track3a_boxcleanup_bc"
if [[ "${SMOKE_ONLY}" == "1" ]]; then
  OUT_DIR="${ROOT_DIR}/storage/runs/track3a_smoke"
fi
mkdir -p "${OUT_DIR}"

cleanup_and_shutdown() {
  local rc=$?
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 3A exiting with code ${rc}"
  if [[ -f "${OUT_DIR}/eval_single_mse/best_of_n_summary.md" ]]; then
    echo "=== SINGLE MSE Q SUMMARY ==="
    cat "${OUT_DIR}/eval_single_mse/best_of_n_summary.md"
  fi
  if [[ -f "${OUT_DIR}/eval_ensemble_lcb/best_of_n_summary.md" ]]; then
    echo "=== ENSEMBLE LCB Q SUMMARY ==="
    cat "${OUT_DIR}/eval_ensemble_lcb/best_of_n_summary.md"
  fi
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

# Activate environment & clean proxy/CUDA env (NEVER set expandable_segments:True on Docker!)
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

DATASET_PATH="${OUT_DIR}/q_dataset.pt"
SINGLE_DIR="${OUT_DIR}/critic_single_mse"
EVAL_SINGLE_DIR="${OUT_DIR}/eval_single_mse"

if [[ "${SMOKE_ONLY}" == "1" ]]; then
  echo "[$(date '+%F %T')] === Running Track 3A SMOKE TEST (2 envs) ==="
  python "${EXT_DIR}/collect_q_data.py" \
    --task TwoArmBoxCleanup \
    --checkpoint_path downloaded_checkpoints/lainyisy_step_10000 \
    --use_ema True \
    --n_action_steps 8 \
    --num_episodes 12 \
    --num_envs 2 \
    --seed 0 \
    --output_path "${DATASET_PATH}"

  python "${EXT_DIR}/train_q_critic.py" \
    --dataset_path "${DATASET_PATH}" \
    --output_dir "${SINGLE_DIR}" \
    --target_mode mc \
    --loss_type mse \
    --gamma 0.96 \
    --num_ensembles 1 \
    --epochs 6 \
    --batch_size 64 \
    --seed 0

  python "${EXT_DIR}/eval_best_of_n.py" \
    --task TwoArmBoxCleanup \
    --checkpoint_path downloaded_checkpoints/lainyisy_step_10000 \
    --use_ema True \
    --critic_checkpoint_path "${SINGLE_DIR}/q_critic.pt" \
    --critic_label Single_MSE_Q_Smoke \
    --score_mode mean \
    --n_action_steps 8 \
    --n_candidates_list 1 4 \
    --eval_zero_sampling True \
    --num_episodes 4 \
    --num_envs 2 \
    --latency_trials 10 \
    --seed 42 \
    --output_dir "${EVAL_SINGLE_DIR}" \
    --save_videos True
  exit 0
fi

echo "============================================================"
echo "[$(date '+%F %T')] Starting Track 3A Full Pilot (TwoArmBoxCleanup Base BC)"
echo "  COLLECT_EPISODES=${COLLECT_EPISODES} | EVAL_EPISODES=${EVAL_EPISODES} | RUN_ENSEMBLE=${RUN_ENSEMBLE}"
echo "  OUT_DIR=${OUT_DIR}"
echo "============================================================"

# Stage 1: Collect offline stochastic rollouts + precomputed obs_cond
if [[ ! -f "${DATASET_PATH}" || "${FORCE_RECOLLECT}" == "1" ]]; then
  echo "[$(date '+%F %T')] Stage 1: Collecting ${COLLECT_EPISODES} stochastic episodes (15 envs)..."
  timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/collect_q_data.py" \
    --task TwoArmBoxCleanup \
    --checkpoint_path downloaded_checkpoints/lainyisy_step_10000 \
    --use_ema True \
    --n_action_steps 8 \
    --num_episodes "${COLLECT_EPISODES}" \
    --num_envs 15 \
    --seed 0 \
    --output_path "${DATASET_PATH}"
else
  echo "[$(date '+%F %T')] Stage 1: Reusing existing dataset at ${DATASET_PATH}"
fi

# Stage 2: Train Single MSE Q-Critic
echo "[$(date '+%F %T')] Stage 2: Training Single MSE Q-Critic (K=1, MC gamma=0.96)..."
python "${EXT_DIR}/train_q_critic.py" \
  --dataset_path "${DATASET_PATH}" \
  --output_dir "${SINGLE_DIR}" \
  --target_mode mc \
  --loss_type mse \
  --gamma 0.96 \
  --num_ensembles 1 \
  --epochs 40 \
  --batch_size 256 \
  --lr 3e-4 \
  --seed 0

# Stage 3: Evaluate Zero-Sampling Reference + Best-of-N Scaling Curve (Single MSE Q)
echo "[$(date '+%F %T')] Stage 3: Evaluating Best-of-N (Single MSE Q, ${EVAL_EPISODES} eps/point)..."
timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_best_of_n.py" \
  --task TwoArmBoxCleanup \
  --checkpoint_path downloaded_checkpoints/lainyisy_step_10000 \
  --use_ema True \
  --critic_checkpoint_path "${SINGLE_DIR}/q_critic.pt" \
  --critic_label Single_MSE_Q \
  --score_mode mean \
  --n_action_steps 8 \
  --n_candidates_list 1 2 4 8 16 32 \
  --eval_zero_sampling True \
  --num_episodes "${EVAL_EPISODES}" \
  --num_envs 15 \
  --latency_trials 40 \
  --seed 42 \
  --output_dir "${EVAL_SINGLE_DIR}" \
  --save_videos True

# Optional Stage 4: Conservative Ensemble Q (K=5, LCB beta=1.0) on the SAME dataset
if [[ "${RUN_ENSEMBLE}" == "1" ]]; then
  ENS_DIR="${OUT_DIR}/critic_ensemble_k5"
  EVAL_ENS_DIR="${OUT_DIR}/eval_ensemble_lcb"
  echo "[$(date '+%F %T')] Stage 4a: Training Conservative Ensemble Q (K=5, bootstrapped)..."
  python "${EXT_DIR}/train_q_critic.py" \
    --dataset_path "${DATASET_PATH}" \
    --output_dir "${ENS_DIR}" \
    --target_mode mc \
    --loss_type mse \
    --gamma 0.96 \
    --num_ensembles 5 \
    --bootstrap_ensemble True \
    --epochs 40 \
    --batch_size 256 \
    --lr 3e-4 \
    --seed 0

  echo "[$(date '+%F %T')] Stage 4b: Evaluating Best-of-N (Ensemble K=5 LCB beta=1.0)..."
  timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_best_of_n.py" \
    --task TwoArmBoxCleanup \
    --checkpoint_path downloaded_checkpoints/lainyisy_step_10000 \
    --use_ema True \
    --critic_checkpoint_path "${ENS_DIR}/q_critic.pt" \
    --critic_label Ensemble_K5_LCB \
    --score_mode lcb \
    --lcb_beta 1.0 \
    --n_action_steps 8 \
    --n_candidates_list 2 4 8 16 32 \
    --eval_zero_sampling False \
    --num_episodes "${EVAL_EPISODES}" \
    --num_envs 15 \
    --latency_trials 40 \
    --seed 42 \
    --output_dir "${EVAL_ENS_DIR}" \
    --save_videos True
fi

echo "[$(date '+%F %T')] Track 3A pipeline finished successfully!"
