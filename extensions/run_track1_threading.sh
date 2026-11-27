#!/usr/bin/env bash
# =============================================================================
# Track 1 — TwoArmThreading Phase C & ASPO Mechanism Diagnosis Runner
#
# Supports 4 modes via MODE=...:
#   MODE=profile      : 5-ep Base BC eval + 2-iter FPO++ diag profiling (~15-20 min)
#   MODE=fpo++        : Official TwoArmThreading FPO++ (ppo, per-sample, Huber+STE)
#   MODE=aspo         : Official TwoArmThreading ASPO  (aspo, per-sample, Huber+STE — 1-flag diff vs fpo++!)
#   MODE=vanilla_fpo  : Official TwoArmThreading Vanilla FPO (ppo, per-action, MSE, no clamps)
#
# Single-script exact --total_timesteps + timeout + optional trap EXIT cloud shutdown.
# NEVER uses external watcher / pkill. NEVER sets expandable_segments:True.
#
# Examples:
#   # 1. Preflight profiling (~18 min):
#   MODE=profile bash extensions/run_track1_threading.sh 2>&1 | tee track1_profile.log
#
#   # 2. Full run in tmux:
#   tmux new -d -s track1_fpo 'MODE=fpo++ SEED=0 TOTAL_TIMESTEPS=7200000 bash extensions/run_track1_threading.sh 2>&1 | tee track1_fpo++_s0.log'
# =============================================================================
set -euo pipefail

MODE="${MODE:-profile}"
SEED="${SEED:-0}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-1920000}"  # 40 iters * 48k/iter (override as needed, e.g. 7200000)
ROLLOUT_FREQ="${ROLLOUT_FREQ:-5}"
EVAL_EPISODES="${EVAL_EPISODES:-60}"
SAVE_FREQ="${SAVE_FREQ:-10}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"
TIMEOUT_SEC="${TIMEOUT_SEC:-28800}"           # 8h hard safety ceiling (bump to 54000 for 100-iter resume)
RESUME_FROM="${RESUME_FROM:-}"                # Optional: path to checkpoints/latest for exact zero-loss resume
WANDB_ENTITY="${WANDB_ENTITY:-your-wandb-entity}"
WANDB_PROJECT="${WANDB_PROJECT:-FPO++}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${FPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
MANIP_DIR="${FPO_MANIP_DIR:-${ROOT_DIR}/fpo-control/manipulation_experiments}"
EXT_DIR="${ROOT_DIR}/extensions"
BASE_CKPT="downloaded_checkpoints/6vqrn614_step_10000"
RUN_ROOT="${ROOT_DIR}/storage/runs"
GPU_CSV="${ROOT_DIR}/track1_${MODE}_s${SEED}_gpu.csv"

case "${MODE}" in
  profile)
    OUT_DIR="${RUN_ROOT}/track1_threading_profile"
    ;;
  fpo++|aspo|vanilla_fpo)
    OUT_DIR="${RUN_ROOT}/track1_threading_${MODE}_s${SEED}"
    ;;
  *)
    echo "ERROR: Invalid MODE='${MODE}'. Expected one of: profile, fpo++, aspo, vanilla_fpo"
    exit 1
    ;;
esac
mkdir -p "${OUT_DIR}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  if [[ -n "${GPU_MON_PID}" ]]; then
    kill "${GPU_MON_PID}" 2>/dev/null || true
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 1 (MODE=${MODE}, SEED=${SEED}) exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  if [[ -f "${OUT_DIR}/aspo_diag.jsonl" ]]; then
    echo "=== LAST 5 LINES OF aspo_diag.jsonl ==="
    tail -n 5 "${OUT_DIR}/aspo_diag.jsonl"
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

# Activate env & clean proxy/CUDA env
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

if [[ ! -d "${BASE_CKPT}" ]]; then
  echo "ERROR: Pretrained TwoArmThreading checkpoint not found at ${MANIP_DIR}/${BASE_CKPT}"
  exit 1
fi

# Lightweight GPU VRAM/util sampler (every 5s)
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,nounits -l 5 > "${GPU_CSV}" 2>/dev/null &
GPU_MON_PID=$!

# Mathematically equivalent RTX 4090 shared args (48,000 env steps/iter, 3,000 chunks/iter, effective MB=375)
SHARED_ARGS=(
  --distributed True
  --base_policy_local_path "${BASE_CKPT}"
  --load-ema True
  --wandb_enable True
  --wandb_entity "${WANDB_ENTITY}"
  --wandb_project "${WANDB_PROJECT}"
  --task TwoArmThreading
  --eval_env TwoArmThreading
  --discount 0.999
  --gae_lambda 0.99
  --num_envs 15
  --data_collection_steps 3200
  --num_minibatches 24
  --gradient_accumulation_steps 3
  --do_chunk_level_ppo True
  --eval_ema False
  --exploration_noise_std None
  --freeze_vision_encoder True
  --n_action_samples 8
  --n_action_steps 16
  --sampling_steps 10
  --sde_sigma 0
  --spo_clip_coef 0.01
  --zero_sampling True
  --log_freq 1
  --seed "${SEED}"
  --output_dir "${OUT_DIR}"
)

if [[ "${MODE}" == "profile" ]]; then
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 1 Preflight 1/2: 5-ep Base BC eval on TwoArmThreading (H=8, zero_sampling=True)"
  echo "============================================================"
  timeout 600 python eval_checkpoint.py \
    --local_checkpoint_path "${BASE_CKPT}" \
    --load_ema True \
    --eval_env TwoArmThreading \
    --zero_sampling True \
    --eval_num_episodes 5 \
    --eval_num_envs 2 \
    --save_video True \
    --wandb_enable False \
    --output_dir "${OUT_DIR}/base_bc_eval5"

  echo "============================================================"
  echo "[$(date '+%F %T')] Track 1 Preflight 2/2: 2-iter FPO++ diag profiling (15 envs, 96k steps)"
  echo "============================================================"
  timeout 2400 torchrun --nproc_per_node=1 "${EXT_DIR}/finetune_online_rl_diag.py" \
    "${SHARED_ARGS[@]}" \
    --experiment "track1-profile-fpo++-threading" \
    --total_timesteps 96000 \
    --rollout_freq 1 \
    --eval_num_episodes 30 \
    --save_freq 2 \
    --trust_region_mode ppo \
    --cfm_loss_average_group_size 1 \
    --cfm_loss_use_huber True \
    --cfm_loss_huber_delta 0.1 \
    --clip_coef 0.01 \
    --max_grad_norm 1 \
    --clamp_logratio 5 \
    --clamp_old_cfm_loss 4
  exit 0
fi

# Official per-variant TwoArmThreading hyperparameters (run_main_benchmark.sh & run_fpo_ablation.sh)
if [[ "${MODE}" == "fpo++" ]]; then
  VARIANT_ARGS=(
    --experiment "track1-fpo++-threading-s${SEED}"
    --trust_region_mode ppo
    --cfm_loss_average_group_size 1
    --cfm_loss_use_huber True
    --cfm_loss_huber_delta 0.1
    --clip_coef 0.01
    --max_grad_norm 1
    --clamp_logratio 5
    --clamp_old_cfm_loss 4
  )
elif [[ "${MODE}" == "aspo" ]]; then
  # Strictly 1-flag diff from FPO++ (--trust_region_mode aspo)
  VARIANT_ARGS=(
    --experiment "track1-aspo-threading-s${SEED}"
    --trust_region_mode aspo
    --cfm_loss_average_group_size 1
    --cfm_loss_use_huber True
    --cfm_loss_huber_delta 0.1
    --clip_coef 0.01
    --max_grad_norm 1
    --clamp_logratio 5
    --clamp_old_cfm_loss 4
  )
elif [[ "${MODE}" == "vanilla_fpo" ]]; then
  VARIANT_ARGS=(
    --experiment "track1-vanilla-fpo-threading-s${SEED}"
    --trust_region_mode ppo
    --cfm_loss_average_group_size -1
    --cfm_loss_use_huber False
    --cfm_loss_huber_delta 0.5
    --clip_coef 0.01
    --max_grad_norm 25
    --clamp_logratio None
    --clamp_old_cfm_loss None
  )
fi

RESUME_ARGS=()
if [[ -n "${RESUME_FROM}" ]]; then
  RESUME_ARGS+=(--resume_from_dir "${RESUME_FROM}")
fi

echo "============================================================"
echo "[$(date '+%F %T')] Starting Track 1: MODE=${MODE} | SEED=${SEED} | TOTAL_TIMESTEPS=${TOTAL_TIMESTEPS}"
echo "  OUT_DIR=${OUT_DIR} | ROLLOUT_FREQ=${ROLLOUT_FREQ} | EVAL_EPS=${EVAL_EPISODES} | SAVE_FREQ=${SAVE_FREQ}"
echo "  RESUME_FROM=${RESUME_FROM:-<none>}"
echo "============================================================"

timeout "${TIMEOUT_SEC}" torchrun --nproc_per_node=1 "${EXT_DIR}/finetune_online_rl_diag.py" \
  "${SHARED_ARGS[@]}" \
  "${VARIANT_ARGS[@]}" \
  "${RESUME_ARGS[@]}" \
  --total_timesteps "${TOTAL_TIMESTEPS}" \
  --rollout_freq "${ROLLOUT_FREQ}" \
  --eval_num_episodes "${EVAL_EPISODES}" \
  --save_freq "${SAVE_FREQ}"

echo "[$(date '+%F %T')] Track 1 (MODE=${MODE}, SEED=${SEED}) finished cleanly!"
