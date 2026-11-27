#!/usr/bin/env bash
# =============================================================================
# Phase E — GPU Run 2 (~1.5-2.0h on RTX 4090)
#   Stage 1: Track 2B.3 Sim2Real DR + Multi-View Camera Dropout FPO++ Fine-Tuning
#            Resumes from Phase B TwoArmBoxCleanup checkpoints/latest (iter 20, 960k)
#            and runs +15 iterations (960k -> 1,680k steps) under:
#              - agentview random/center patch cutout (p=0.25, 20-36px) + full blackout (p=0.12)
#              - wrist camera random patch (p=0.10)
#              - friction U[0.30, 1.20], lid mass U[0.70, 3.50], motor Kp U[0.65, 1.30],
#                motor lag U[0.0, 0.35], proprioceptive noise + calibration bias (p=0.50)
#   Stage 2: Post-FT 14-Condition Sim2Real Evaluation (`eval_sim2real.py`, 50 eps/cond)
#            on `Sim2Real_FPO++_latest` (and `Sim2Real_FPO++_best` if saved).
#
# Single-script with disk-cache hygiene, hard timeout, and optional trap EXIT cloud shutdown.
# NEVER sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
#
# Usage:
#   tmux new -d -s phaseE_run2 'bash extensions/run_phaseE_run2_sim2real_ft.sh 2>&1 | tee phaseE_run2.log'
# =============================================================================
set -euo pipefail

SEED="${SEED:-0}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-1680000}"   # Resume iter 20 (960k) -> iter 35 (1.68M) = +15 iters
ROLLOUT_FREQ="${ROLLOUT_FREQ:-5}"
EVAL_EPISODES="${EVAL_EPISODES:-45}"            # 45 = 3 waves of 15 envs (fast in-training DR check)
SAVE_FREQ="${SAVE_FREQ:-5}"
EVAL_POST_EPISODES="${EVAL_POST_EPISODES:-50}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"
TIMEOUT_TRAIN_SEC="${TIMEOUT_TRAIN_SEC:-12600}" # 3.5h safety cap for 15 iters (~2.2-2.5h expected)
TIMEOUT_EVAL_SEC="${TIMEOUT_EVAL_SEC:-6000}"    # 100 min safety cap for post-FT 14-cond eval (1 or 2 ckpts)

# Tunable DR knobs (calibrated directly from Run 1 diagnostics!)
DR_CLEAN_EP_PROB="${DR_CLEAN_EP_PROB:-0.20}"
DR_AV_PATCH_PROB="${DR_AV_PATCH_PROB:-0.30}"
DR_AV_DROP_PROB="${DR_AV_DROP_PROB:-0.15}"
DR_WRIST_PATCH_PROB="${DR_WRIST_PATCH_PROB:-0.15}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${FPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
MANIP_DIR="${FPO_MANIP_DIR:-${ROOT_DIR}/fpo-control/manipulation_experiments}"
EXT_DIR="${ROOT_DIR}/extensions"
RUN_ROOT="${ROOT_DIR}/storage/runs"

BASE_BC_CKPT="downloaded_checkpoints/lainyisy_step_10000"
RESUME_DIR="${RESUME_DIR:-${RUN_ROOT}/phaseB_fpo++_boxcleanup_s0/checkpoints/latest}"
OUT_FT_DIR="${RUN_ROOT}/track2b_boxcleanup_sim2real_dr_s${SEED}"
OUT_EVAL_DIR="${RUN_ROOT}/track2b_sim2real_after_ft"
GPU_CSV="${ROOT_DIR}/phaseE_run2_gpu.csv"

mkdir -p "${OUT_FT_DIR}" "${OUT_EVAL_DIR}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  if [[ -n "${GPU_MON_PID}" ]]; then
    kill "${GPU_MON_PID}" 2>/dev/null || true
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Phase E Run 2 exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  if [[ -f "${OUT_FT_DIR}/aspo_diag.jsonl" ]]; then
    echo "=== LAST 5 LINES OF DR Fine-Tuning aspo_diag.jsonl ==="
    tail -n 5 "${OUT_FT_DIR}/aspo_diag.jsonl"
  fi
  if [[ -f "${OUT_EVAL_DIR}/sim2real_summary.md" ]]; then
    echo "=== Post-FT Track 2B Sim2Real Summary ==="
    cat "${OUT_EVAL_DIR}/sim2real_summary.md"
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

# Clear redundant W&B offline artifact cache (never touches checkpoints/runs)
if [[ -d "${ROOT_DIR}/.cache/wandb_data" ]]; then
  echo "[Disk Hygiene] Clearing ${ROOT_DIR}/.cache/wandb_data ..."
  rm -rf "${ROOT_DIR}/.cache/wandb_data"/* || true
fi
df -h "${ROOT_DIR}" || true

if [[ ! -d "${BASE_BC_CKPT}" ]]; then
  echo "ERROR: Base BC checkpoint not found at ${MANIP_DIR}/${BASE_BC_CKPT}"
  exit 1
fi
if [[ ! -f "${RESUME_DIR}/ppo_state.pt" || ! -f "${RESUME_DIR}/policy/model.safetensors" ]]; then
  echo "ERROR: Complete resume checkpoint not found at ${RESUME_DIR} (need policy/model.safetensors, optimizer.pt, ppo_state.pt)"
  exit 1
fi

nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,nounits -l 5 > "${GPU_CSV}" 2>/dev/null &
GPU_MON_PID=$!

echo "============================================================"
echo "[$(date '+%F %T')] Stage 1/2: Track 2B Sim2Real DR + Multi-View Dropout FPO++ Fine-Tuning"
echo "  Resume: ${RESUME_DIR} -> Target: ${TOTAL_TIMESTEPS} steps"
echo "  DR probs: agentview_patch=${DR_AV_PATCH_PROB}, agentview_drop=${DR_AV_DROP_PROB}, wrist_patch=${DR_WRIST_PATCH_PROB}"
echo "============================================================"

# Disable W&B artifact duplication during short DR fine-tuning (local JSONL + checkpoints are authoritative)
timeout "${TIMEOUT_TRAIN_SEC}" torchrun --nproc_per_node=1 "${EXT_DIR}/finetune_sim2real_dr.py" \
  --distributed True \
  --base_policy_local_path "${BASE_BC_CKPT}" \
  --load-ema True \
  --resume_from_dir "${RESUME_DIR}" \
  --reset_best_sr_on_resume True \
  --wandb_enable False \
  --experiment "track2b-sim2real-dr-boxcleanup-s${SEED}" \
  --task TwoArmBoxCleanup \
  --eval_env TwoArmBoxCleanup \
  --discount 0.999 \
  --gae_lambda 0.99 \
  --num_envs 15 \
  --data_collection_steps 3200 \
  --num_minibatches 24 \
  --gradient_accumulation_steps 3 \
  --do_chunk_level_ppo True \
  --eval_ema False \
  --exploration_noise_std None \
  --freeze_vision_encoder True \
  --n_action_samples 8 \
  --n_action_steps 16 \
  --sampling_steps 10 \
  --sde_sigma 0 \
  --trust_region_mode ppo \
  --cfm_loss_average_group_size 1 \
  --cfm_loss_use_huber True \
  --cfm_loss_huber_delta 0.1 \
  --clip_coef 0.01 \
  --spo_clip_coef 0.01 \
  --max_grad_norm 1 \
  --clamp_logratio 5 \
  --clamp_old_cfm_loss 4 \
  --zero_sampling True \
  --total_timesteps "${TOTAL_TIMESTEPS}" \
  --rollout_freq "${ROLLOUT_FREQ}" \
  --eval_num_episodes "${EVAL_EPISODES}" \
  --save_freq "${SAVE_FREQ}" \
  --log_freq 1 \
  --seed "${SEED}" \
  --output_dir "${OUT_FT_DIR}" \
  --dr_clean_episode_prob "${DR_CLEAN_EP_PROB}" \
  --dr_agentview_patch_prob "${DR_AV_PATCH_PROB}" \
  --dr_agentview_drop_prob "${DR_AV_DROP_PROB}" \
  --dr_wrist_patch_prob "${DR_WRIST_PATCH_PROB}" \
  --dr_patch_max 42 \
  --dr_mass_max 4.0 \
  --dr_kp_min 0.60 \
  --dr_motor_lag_max 0.40

echo "============================================================"
echo "[$(date '+%F %T')] Stage 2/2: Post-FT 14-Condition Sim2Real Evaluation"
echo "============================================================"

EVAL_POLICIES=("Sim2Real_FPO++_latest::${OUT_FT_DIR}/checkpoints/latest::False::16")
if [[ -f "${OUT_FT_DIR}/checkpoints/best/policy/model.safetensors" ]]; then
  if ! cmp -s "${OUT_FT_DIR}/checkpoints/latest/policy/model.safetensors" "${OUT_FT_DIR}/checkpoints/best/policy/model.safetensors"; then
    EVAL_POLICIES+=("Sim2Real_FPO++_best::${OUT_FT_DIR}/checkpoints/best::False::16")
  else
    echo "[Stage 2] checkpoints/best matches checkpoints/latest bit-for-bit; skipping duplicate eval."
  fi
fi

timeout "${TIMEOUT_EVAL_SEC}" python "${EXT_DIR}/eval_sim2real.py" \
  --env_name TwoArmBoxCleanup \
  --policies "${EVAL_POLICIES[@]}" \
  --num_episodes "${EVAL_POST_EPISODES}" \
  --num_envs 15 \
  --save_sample_videos True \
  --resume_existing True \
  --output_dir "${OUT_EVAL_DIR}" \
  --seed "${SEED}"

echo "[$(date '+%F %T')] Phase E Run 2 (DR Fine-Tuning + Post-FT Eval) completed cleanly!"
