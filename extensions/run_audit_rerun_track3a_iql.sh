#!/usr/bin/env bash
# =============================================================================
# Audit Remediation Round 2 — Rerun 2: Track 3A IQL Q-Critic (`TwoArmBoxCleanup`)
#
# Resolves Module 4 audit findings without overwriting historical results:
#   - Keeps `target_critic.eval()` and `value_net.eval()` during TD/expectile
#     target computation (no Dropout=0.1 variance injected into Bellman targets).
#   - Uses Clipped Double-Q subset size `M=2` (`--iql_target_subset_size 2`)
#     instead of overly pessimistic `min` over all `K=5` ensemble members.
#   - Trains a matched `Ensemble_K5_MC` reference on the exact same 500-ep dataset
#     and evaluates both `lcb (beta=0.5)` and `mean` scoring modes.
#
# Runtime: ~15-20 min if `q_dataset.pt` exists; ~30-35 min if re-collecting 500 eps.
# Outputs: /root/autodl-tmp/FPO++/storage/runs/track3a_iql_audit_clean/
# =============================================================================
set -euo pipefail

SEED="${SEED:-0}"
COLLECT_EPISODES="${COLLECT_EPISODES:-500}"
EVAL_EPISODES="${EVAL_EPISODES:-80}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
TIMEOUT_SEC="${TIMEOUT_SEC:-7200}"

ROOT_DIR="/root/autodl-tmp/FPO++"
MANIP_DIR="${ROOT_DIR}/fpo-control/manipulation_experiments"
EXT_DIR="${ROOT_DIR}/extensions"
OUT_DIR="${ROOT_DIR}/storage/runs/track3a_iql_audit_clean"
LEGACY_DS="${ROOT_DIR}/storage/runs/track3a_boxcleanup_bc/q_dataset.pt"
DATASET_PATH="${OUT_DIR}/q_dataset.pt"
BASE_BC_CKPT="downloaded_checkpoints/lainyisy_step_10000"
GPU_CSV="${ROOT_DIR}/audit_rerun_track3a_gpu.csv"
mkdir -p "${OUT_DIR}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  if [[ -n "${GPU_MON_PID}" ]]; then
    kill "${GPU_MON_PID}" 2>/dev/null || true
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Audit Rerun Track 3A IQL exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  for sub in critic_ensemble_k5_iql_cdq2 critic_ensemble_k5_mc_ref; do
    if [[ -f "${OUT_DIR}/${sub}/train_diagnostics.json" ]]; then
      echo "=== ${sub} best_val_metrics ==="
      python -c "import json; d=json.load(open('${OUT_DIR}/${sub}/train_diagnostics.json')); print(json.dumps(d.get('best_val_metrics', {}), indent=2))" || true
    fi
  done
  for sub in eval_iql_cdq2_lcb eval_iql_cdq2_mean; do
    if [[ -f "${OUT_DIR}/${sub}/best_of_n_summary.md" ]]; then
      echo "=== ${sub} ==="
      cat "${OUT_DIR}/${sub}/best_of_n_summary.md"
    fi
  done
  df -h / /root/autodl-tmp || true
  sync
  if [[ "${AUTO_SHUTDOWN}" == "1" ]]; then
    echo "[$(date '+%F %T')] AUTO_SHUTDOWN=1 -> shutting down AutoDL instance in 10s..."
    sleep 10
    /usr/bin/shutdown || shutdown -h now || true
  else
    echo "[$(date '+%F %T')] AUTO_SHUTDOWN=0 -> leaving instance running."
  fi
}
trap cleanup_and_shutdown EXIT

# NEVER set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True on Docker!
# shellcheck disable=SC1091
source "${ROOT_DIR}/activate.sh"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export FPO_MANIP_DIR="${MANIP_DIR}"
export PYTHONPATH="${MANIP_DIR}:${EXT_DIR}:${PYTHONPATH:-}"
export WANDB_MODE=offline
cd "${MANIP_DIR}"

if [[ ! -d "${BASE_BC_CKPT}" ]]; then
  echo "ERROR: Base BC checkpoint not found at ${MANIP_DIR}/${BASE_BC_CKPT}"
  exit 1
fi

nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,nounits -l 5 > "${GPU_CSV}" 2>/dev/null &
GPU_MON_PID=$!

# Stage 1: Reuse or collect 500 stochastic episodes
if [[ -f "${DATASET_PATH}" ]]; then
  echo "[SKIP] Reusing dataset at ${DATASET_PATH}"
elif [[ -f "${LEGACY_DS}" ]]; then
  echo "[SKIP] Reusing legacy dataset at ${LEGACY_DS}"
  DATASET_PATH="${LEGACY_DS}"
else
  echo "[$(date '+%F %T')] Stage 1: Collecting ${COLLECT_EPISODES} stochastic episodes (15 envs)..."
  timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/collect_q_data.py" \
    --task TwoArmBoxCleanup \
    --checkpoint_path "${BASE_BC_CKPT}" \
    --use_ema True \
    --n_action_steps 8 \
    --num_episodes "${COLLECT_EPISODES}" \
    --num_envs 15 \
    --seed "${SEED}" \
    --output_path "${DATASET_PATH}"
  [[ -f "${DATASET_PATH}" ]] || { echo "ERROR: Missing ${DATASET_PATH}"; exit 1; }
fi

IQL_DIR="${OUT_DIR}/critic_ensemble_k5_iql_cdq2"
MC_DIR="${OUT_DIR}/critic_ensemble_k5_mc_ref"

# Stage 2A: Train clean IQL (K=5, Clipped Double-Q subset M=2, .eval() targets)
if [[ -f "${IQL_DIR}/q_critic.pt" ]]; then
  echo "[SKIP] ${IQL_DIR}/q_critic.pt already exists."
else
  echo "[$(date '+%F %T')] Stage 2A: Training clean Ensemble_K5_IQL_CDQ2..."
  timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/train_q_critic.py" \
    --dataset_path "${DATASET_PATH}" \
    --output_dir "${IQL_DIR}" \
    --target_mode td_expectile \
    --expectile_tau 0.7 \
    --polyak_tau 0.005 \
    --iql_target_subset_size 2 \
    --loss_type mse \
    --gamma 0.96 \
    --num_ensembles 5 \
    --bootstrap_ensemble True \
    --epochs 80 \
    --batch_size 256 \
    --lr 3e-4 \
    --seed "${SEED}"
  [[ -f "${IQL_DIR}/q_critic.pt" ]] || { echo "ERROR: Missing ${IQL_DIR}/q_critic.pt"; exit 1; }
fi

# Stage 2B: Train matched MC reference (~1.5 min)
if [[ -f "${MC_DIR}/q_critic.pt" ]]; then
  echo "[SKIP] ${MC_DIR}/q_critic.pt already exists."
else
  echo "[$(date '+%F %T')] Stage 2B: Training matched Ensemble_K5_MC reference..."
  timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/train_q_critic.py" \
    --dataset_path "${DATASET_PATH}" \
    --output_dir "${MC_DIR}" \
    --target_mode mc \
    --loss_type mse \
    --gamma 0.96 \
    --num_ensembles 5 \
    --bootstrap_ensemble True \
    --epochs 40 \
    --batch_size 256 \
    --lr 3e-4 \
    --seed "${SEED}"
  [[ -f "${MC_DIR}/q_critic.pt" ]] || { echo "ERROR: Missing ${MC_DIR}/q_critic.pt"; exit 1; }
fi

# Stage 3A: Evaluate clean IQL (LCB beta=0.5)
if [[ -f "${OUT_DIR}/eval_iql_cdq2_lcb/best_of_n_summary.md" ]]; then
  echo "[SKIP] eval_iql_cdq2_lcb already completed."
else
  echo "[$(date '+%F %T')] Stage 3A: Evaluating Ensemble_K5_IQL_CDQ2 (LCB beta=0.5, ${EVAL_EPISODES} eps/pt)..."
  timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_best_of_n.py" \
    --task TwoArmBoxCleanup \
    --checkpoint_path "${BASE_BC_CKPT}" \
    --use_ema True \
    --critic_checkpoint_path "${IQL_DIR}/q_critic.pt" \
    --critic_label Ensemble_K5_IQL_CDQ2_LCB \
    --score_mode lcb \
    --lcb_beta 0.5 \
    --n_action_steps 8 \
    --n_candidates_list 1 4 8 16 32 64 \
    --eval_zero_sampling True \
    --num_episodes "${EVAL_EPISODES}" \
    --num_envs 15 \
    --max_microbatch 256 \
    --latency_trials 40 \
    --seed 42 \
    --output_dir "${OUT_DIR}/eval_iql_cdq2_lcb" \
    --save_videos False
  [[ -f "${OUT_DIR}/eval_iql_cdq2_lcb/best_of_n_summary.md" ]] || { echo "ERROR: Missing eval_iql_cdq2_lcb summary"; exit 1; }
fi

# Stage 3B: Evaluate clean IQL (mean scoring, decoupling LCB penalty)
if [[ -f "${OUT_DIR}/eval_iql_cdq2_mean/best_of_n_summary.md" ]]; then
  echo "[SKIP] eval_iql_cdq2_mean already completed."
else
  echo "[$(date '+%F %T')] Stage 3B: Evaluating Ensemble_K5_IQL_CDQ2 (mean, ${EVAL_EPISODES} eps/pt)..."
  timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_best_of_n.py" \
    --task TwoArmBoxCleanup \
    --checkpoint_path "${BASE_BC_CKPT}" \
    --use_ema True \
    --critic_checkpoint_path "${IQL_DIR}/q_critic.pt" \
    --critic_label Ensemble_K5_IQL_CDQ2_Mean \
    --score_mode mean \
    --n_action_steps 8 \
    --n_candidates_list 8 16 32 \
    --eval_zero_sampling False \
    --num_episodes "${EVAL_EPISODES}" \
    --num_envs 15 \
    --max_microbatch 256 \
    --latency_trials 20 \
    --seed 42 \
    --output_dir "${OUT_DIR}/eval_iql_cdq2_mean" \
    --save_videos False
  [[ -f "${OUT_DIR}/eval_iql_cdq2_mean/best_of_n_summary.md" ]] || { echo "ERROR: Missing eval_iql_cdq2_mean summary"; exit 1; }
fi

echo "[$(date '+%F %T')] Audit Rerun Track 3A IQL completed cleanly!"
