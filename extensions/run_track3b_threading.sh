#!/usr/bin/env bash
# =============================================================================
# Track 3B — Best-of-N Q-Critic Test-Time Scaling on TwoArmThreading RL Policies
#
# Supports TARGET=vanilla_fpo (default) or TARGET=fpo++ (both @ 7.20M, H=16, use_ema=False).
# Applies Track 3A-v3 lesson: compares Single_MSE_Q vs NON-BOOTSTRAPPED Full-Data
# Ensemble (K=5, bootstrap_ensemble=False) under both Mean (beta=0) and Mild LCB (beta=0.25).
#
# Pipeline (~95-105 min total on RTX 4090, 15 envs):
#   Stage 1: Collect 600 stochastic episodes (~12,000 chunks, ~750 MB)       [~22 min]
#   Stage 2: Train Single_MSE_Q (K=1) & Ensemble_K5_FullData (K=5, no boot)  [~2 min]
#   Stage 3: Eval zero_sampling + Single_MSE_Q on N in {1,2,4,8,16,32,64}    [~40 min]
#   Stage 4: Eval Ensemble_K5_FullData (mean & LCB beta=0.25) on {16,32,64}  [~30 min]
#
# Usage:
#   # 1. Fast 2-min smoke check (2 envs):
#   SMOKE_ONLY=1 TARGET=vanilla_fpo bash extensions/run_track3b_threading.sh
#
#   # 2. Full Track 3B on Vanilla FPO @ 7.20M (~1.7h):
#   tmux new -d -s track3b_vfpo 'TARGET=vanilla_fpo bash extensions/run_track3b_threading.sh 2>&1 | tee track3b_vfpo.log'
#
#   # 3. Full Track 3B on FPO++ @ 7.20M (~1.7h):
#   tmux new -d -s track3b_fpo 'TARGET=fpo++ bash extensions/run_track3b_threading.sh 2>&1 | tee track3b_fpo.log'
# =============================================================================
set -euo pipefail

TARGET="${TARGET:-vanilla_fpo}"         # "vanilla_fpo" or "fpo++"
CKPT_STEP="${CKPT_STEP:-step_7200000}"  # or "best"
COLLECT_EPISODES="${COLLECT_EPISODES:-600}"
EVAL_EPISODES="${EVAL_EPISODES:-100}"
GAMMA="${GAMMA:-0.92}"                  # H=16 -> ~20 chunks/ep, 0.92^20 ~ 0.19
SMOKE_ONLY="${SMOKE_ONLY:-0}"
FORCE_RECOLLECT="${FORCE_RECOLLECT:-0}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"
TIMEOUT_SEC="${TIMEOUT_SEC:-10800}"     # 3h hard ceiling

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${FPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
MANIP_DIR="${FPO_MANIP_DIR:-${ROOT_DIR}/fpo-control/manipulation_experiments}"
EXT_DIR="${ROOT_DIR}/extensions"
RUN_ROOT="${ROOT_DIR}/storage/runs"

case "${TARGET}" in
  vanilla_fpo)
    POLICY_CKPT="${RUN_ROOT}/track1_threading_vanilla_fpo_s0/checkpoints/${CKPT_STEP}"
    OUT_DIR="${RUN_ROOT}/track3b_threading_vfpo_7.2M"
    ;;
  fpo++)
    POLICY_CKPT="${RUN_ROOT}/track1_threading_fpo++_s0/checkpoints/${CKPT_STEP}"
    OUT_DIR="${RUN_ROOT}/track3b_threading_fpo++_7.2M"
    ;;
  *)
    echo "ERROR: Invalid TARGET='${TARGET}'. Expected 'vanilla_fpo' or 'fpo++'."
    exit 1
    ;;
esac

if [[ "${SMOKE_ONLY}" == "1" ]]; then
  OUT_DIR="${OUT_DIR}_smoke"
fi
mkdir -p "${OUT_DIR}"

if [[ ! -d "${POLICY_CKPT}" ]]; then
  echo "ERROR: Policy checkpoint not found at ${POLICY_CKPT}"
  exit 1
fi

cleanup_and_shutdown() {
  local rc=$?
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 3B (TARGET=${TARGET}) exiting with code ${rc}"
  for sub in eval_single_mse eval_ensemble_mc_mean eval_ensemble_mc_lcb025; do
    if [[ -f "${OUT_DIR}/${sub}/best_of_n_summary.md" ]]; then
      echo "=== ${sub} ==="
      cat "${OUT_DIR}/${sub}/best_of_n_summary.md"
    fi
  done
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
export WANDB_MODE="${WANDB_MODE:-offline}"
cd "${MANIP_DIR}"

DATASET_PATH="${OUT_DIR}/q_dataset.pt"
SINGLE_DIR="${OUT_DIR}/critic_single_mse"
ENS_DIR="${OUT_DIR}/critic_ensemble_k5_fulldata"

if [[ "${SMOKE_ONLY}" == "1" ]]; then
  echo "[$(date '+%F %T')] === Track 3B SMOKE TEST (TARGET=${TARGET}, H=16, 2 envs) ==="
  python "${EXT_DIR}/collect_q_data.py" \
    --task TwoArmThreading \
    --checkpoint_path "${POLICY_CKPT}" \
    --use_ema False \
    --n_action_steps 16 \
    --num_episodes 12 \
    --num_envs 2 \
    --seed 0 \
    --output_path "${DATASET_PATH}"

  python "${EXT_DIR}/train_q_critic.py" \
    --dataset_path "${DATASET_PATH}" \
    --output_dir "${SINGLE_DIR}" \
    --target_mode mc \
    --loss_type mse \
    --gamma "${GAMMA}" \
    --num_ensembles 1 \
    --epochs 6 \
    --batch_size 64 \
    --seed 0

  python "${EXT_DIR}/eval_best_of_n.py" \
    --task TwoArmThreading \
    --checkpoint_path "${POLICY_CKPT}" \
    --use_ema False \
    --critic_checkpoint_path "${SINGLE_DIR}/q_critic.pt" \
    --critic_label "Single_MSE_Q_Smoke_${TARGET}" \
    --score_mode mean \
    --n_action_steps 16 \
    --n_candidates_list 1 4 \
    --eval_zero_sampling True \
    --num_episodes 4 \
    --num_envs 2 \
    --latency_trials 10 \
    --seed 42 \
    --output_dir "${OUT_DIR}/eval_single_mse" \
    --save_videos False
  exit 0
fi

echo "============================================================"
echo "[$(date '+%F %T')] Starting Track 3B (TARGET=${TARGET} | CKPT=${CKPT_STEP} | H=16)"
echo "  POLICY_CKPT=${POLICY_CKPT}"
echo "  COLLECT_EPISODES=${COLLECT_EPISODES} | EVAL_EPISODES=${EVAL_EPISODES} | GAMMA=${GAMMA}"
echo "============================================================"

# Stage 1: Collect offline stochastic rollouts (H=16, use_ema=False)
if [[ ! -f "${DATASET_PATH}" || "${FORCE_RECOLLECT}" == "1" ]]; then
  echo "[$(date '+%F %T')] Stage 1: Collecting ${COLLECT_EPISODES} stochastic episodes (15 envs)..."
  timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/collect_q_data.py" \
    --task TwoArmThreading \
    --checkpoint_path "${POLICY_CKPT}" \
    --use_ema False \
    --n_action_steps 16 \
    --num_episodes "${COLLECT_EPISODES}" \
    --num_envs 15 \
    --seed 0 \
    --output_path "${DATASET_PATH}"
else
  echo "[$(date '+%F %T')] Stage 1: Reusing existing dataset at ${DATASET_PATH}"
fi

# Stage 2a: Train Single MSE Q (K=1, 100% full data)
echo "[$(date '+%F %T')] Stage 2a: Training Single_MSE_Q (K=1, MC gamma=${GAMMA})..."
python "${EXT_DIR}/train_q_critic.py" \
  --dataset_path "${DATASET_PATH}" \
  --output_dir "${SINGLE_DIR}" \
  --target_mode mc \
  --loss_type mse \
  --gamma "${GAMMA}" \
  --num_ensembles 1 \
  --epochs 40 \
  --batch_size 256 \
  --lr 3e-4 \
  --seed 0

# Stage 2b: Train Non-Bootstrapped Full-Data Ensemble Q (K=5, bootstrap_ensemble=False!)
echo "[$(date '+%F %T')] Stage 2b: Training Ensemble_K5_FullData (K=5, NO bootstrap, MC gamma=${GAMMA})..."
python "${EXT_DIR}/train_q_critic.py" \
  --dataset_path "${DATASET_PATH}" \
  --output_dir "${ENS_DIR}" \
  --target_mode mc \
  --loss_type mse \
  --gamma "${GAMMA}" \
  --num_ensembles 5 \
  --bootstrap_ensemble False \
  --epochs 40 \
  --batch_size 256 \
  --lr 3e-4 \
  --seed 0

# Stage 3: Eval Zero-Sampling Reference + Single_MSE_Q on N in {1, 2, 4, 8, 16, 32, 64}
echo "[$(date '+%F %T')] Stage 3: Evaluating Single_MSE_Q (${EVAL_EPISODES} eps/point)..."
timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_best_of_n.py" \
  --task TwoArmThreading \
  --checkpoint_path "${POLICY_CKPT}" \
  --use_ema False \
  --critic_checkpoint_path "${SINGLE_DIR}/q_critic.pt" \
  --critic_label "Single_MSE_Q_${TARGET}" \
  --score_mode mean \
  --n_action_steps 16 \
  --n_candidates_list 1 2 4 8 16 32 64 \
  --eval_zero_sampling True \
  --num_episodes "${EVAL_EPISODES}" \
  --num_envs 15 \
  --max_microbatch 256 \
  --latency_trials 40 \
  --seed 42 \
  --output_dir "${OUT_DIR}/eval_single_mse" \
  --save_videos True

# Stage 4a: Eval Ensemble_K5_FullData (Mean, beta=0.0) on N in {16, 32, 64}
echo "[$(date '+%F %T')] Stage 4a: Evaluating Ensemble_K5_FullData (mean, beta=0.0)..."
timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_best_of_n.py" \
  --task TwoArmThreading \
  --checkpoint_path "${POLICY_CKPT}" \
  --use_ema False \
  --critic_checkpoint_path "${ENS_DIR}/q_critic.pt" \
  --critic_label "Ens_K5_Full_Mean_${TARGET}" \
  --score_mode mean \
  --lcb_beta 0.0 \
  --n_action_steps 16 \
  --n_candidates_list 16 32 64 \
  --eval_zero_sampling False \
  --num_episodes "${EVAL_EPISODES}" \
  --num_envs 15 \
  --max_microbatch 256 \
  --latency_trials 40 \
  --seed 42 \
  --output_dir "${OUT_DIR}/eval_ensemble_mc_mean" \
  --save_videos True

# Stage 4b: Eval Ensemble_K5_FullData (Mild LCB, beta=0.25) on N in {16, 32, 64}
echo "[$(date '+%F %T')] Stage 4b: Evaluating Ensemble_K5_FullData (LCB, beta=0.25)..."
timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_best_of_n.py" \
  --task TwoArmThreading \
  --checkpoint_path "${POLICY_CKPT}" \
  --use_ema False \
  --critic_checkpoint_path "${ENS_DIR}/q_critic.pt" \
  --critic_label "Ens_K5_Full_LCB025_${TARGET}" \
  --score_mode lcb \
  --lcb_beta 0.25 \
  --n_action_steps 16 \
  --n_candidates_list 16 32 64 \
  --eval_zero_sampling False \
  --num_episodes "${EVAL_EPISODES}" \
  --num_envs 15 \
  --max_microbatch 256 \
  --latency_trials 40 \
  --seed 42 \
  --output_dir "${OUT_DIR}/eval_ensemble_mc_lcb025" \
  --save_videos True

echo "[$(date '+%F %T')] Track 3B (TARGET=${TARGET}) finished cleanly!"
