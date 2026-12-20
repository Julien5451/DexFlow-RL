#!/usr/bin/env bash
# =============================================================================
# Phase F — GPU Run 3: Track 5B Under-Trained (step_1000) vs Over-Trained (step_6000)
#                      BC-to-RL Plasticity Analysis (`Can`, Official FPO++ Hyperparams)
#
# Supports MODE=probe | early | late | both (default: both):
#   - Pre-RL Probe (~3 min): Multi-sample action diversity, self-CFM scale, H=8/16 Zero/Rand SR
#   - Run 5B-Early: FPO++ on Can from step_1000 (40 iters = 1.92M steps, ~1.5h on RTX 4090)
#   - Run 5B-Late : FPO++ on Can from step_6000 (40 iters = 1.92M steps, ~1.5h on RTX 4090)
#
# Uses Track 5A's apple-to-apple `can_mlp_u_aug/checkpoints/step_{1000,6000}` by default
# (can be overridden via EARLY_CKPT / LATE_CKPT env vars).
#
# Single-script exact --total_timesteps + timeout + guaranteed trap EXIT auto-shutdown.
# NEVER sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
#
# Usage on AutoDL:
#   tmux new -d -s phaseF_5b 'MODE=both bash /root/autodl-tmp/FPO++/extensions/run_phaseF_track5b_plasticity.sh 2>&1 | tee /root/autodl-tmp/FPO++/phaseF_track5b.log'
# =============================================================================
set -euo pipefail

MODE="${MODE:-both}"
SEED="${SEED:-0}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-1920000}"  # 40 iters * 48k/iter (Can converges fast!)
ROLLOUT_FREQ="${ROLLOUT_FREQ:-5}"
EVAL_EPISODES="${EVAL_EPISODES:-60}"
SAVE_FREQ="${SAVE_FREQ:-10}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
TIMEOUT_PER_RL="${TIMEOUT_PER_RL:-10800}"      # 3h safety cap per RL run (~1.3-1.8h expected)

ROOT_DIR="/root/autodl-tmp/FPO++"
MANIP_DIR="${ROOT_DIR}/fpo-control/manipulation_experiments"
EXT_DIR="${ROOT_DIR}/extensions"
RUN_ROOT="${ROOT_DIR}/storage/runs"

TRACK5A_BASE="${RUN_ROOT}/track5a_il_ablation/can_mlp_u_aug/checkpoints"
EARLY_CKPT="${EARLY_CKPT:-${TRACK5A_BASE}/step_1000}"
LATE_CKPT="${LATE_CKPT:-${TRACK5A_BASE}/step_6000}"

OUT_BASE="${RUN_ROOT}/track5b_can_plasticity"
GPU_CSV="${ROOT_DIR}/phaseF_track5b_${MODE}_gpu.csv"
mkdir -p "${OUT_BASE}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  if [[ -n "${GPU_MON_PID}" ]]; then
    kill "${GPU_MON_PID}" 2>/dev/null || true
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Phase F Track 5B (MODE=${MODE}) exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  for sub in fpo++_can_early_step1000_s${SEED} fpo++_can_late_step6000_s${SEED}; do
    if [[ -f "${OUT_BASE}/${sub}/aspo_diag.jsonl" ]]; then
      echo "=== LAST 3 LINES: ${sub}/aspo_diag.jsonl ==="
      tail -n 3 "${OUT_BASE}/${sub}/aspo_diag.jsonl"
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

source "${ROOT_DIR}/activate.sh"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export FPO_MANIP_DIR="${MANIP_DIR}"
export PYTHONPATH="${MANIP_DIR}:${EXT_DIR}:${PYTHONPATH:-}"
export WANDB_MODE=offline
cd "${MANIP_DIR}"

if [[ -d "${ROOT_DIR}/.cache/wandb_data" ]]; then
  rm -rf "${ROOT_DIR}/.cache/wandb_data"/* || true
fi

if [[ ! -d "${EARLY_CKPT}/policy" ]]; then
  echo "ERROR: Early BC checkpoint not found at ${EARLY_CKPT}/policy (run Track 5A first or set EARLY_CKPT)"
  exit 1
fi
if [[ ! -d "${LATE_CKPT}/policy" ]]; then
  echo "ERROR: Late BC checkpoint not found at ${LATE_CKPT}/policy (run Track 5A first or set LATE_CKPT)"
  exit 1
fi

df -h /root/autodl-tmp
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,nounits -l 5 > "${GPU_CSV}" 2>/dev/null &
GPU_MON_PID=$!

# Step 1: Pre-RL Plasticity Diagnostic Probe (skip if already saved during split early/late runs)
PROBE_JSON="${OUT_BASE}/pre_rl_probe/pre_rl_plasticity_probe.json"
if [[ "${MODE}" == "probe" || ! -f "${PROBE_JSON}" ]]; then
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 5B Step 1: Pre-RL Plasticity Probe (step_1000 vs step_6000)"
  echo "============================================================"
  timeout 900 python "${EXT_DIR}/probe_bc_plasticity.py" \
    --env_name Can \
    --checkpoints \
      "BC_step1000_early::${EARLY_CKPT}::True" \
      "BC_step6000_late::${LATE_CKPT}::True" \
    --eval_episodes 50 \
    --num_envs 15 \
    --output_dir "${OUT_BASE}/pre_rl_probe" \
    --seed "${SEED}"
else
  echo "[SKIP] Pre-RL probe already exists at ${PROBE_JSON}"
fi

if [[ "${MODE}" == "probe" ]]; then
  exit 0
fi

# Official Can FPO++ hyperparameters (from scripts/run_checkpoint_ablation.sh, 4090-equivalent 15x3200 mb24/ga3)
run_can_fpo() {
  local tag="$1"
  local ckpt_path="$2"
  local out_dir="${OUT_BASE}/${tag}"
  mkdir -p "${out_dir}"
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 5B RL Run: ${tag} (from ${ckpt_path})"
  echo "============================================================"
  timeout "${TIMEOUT_PER_RL}" torchrun --nproc_per_node=1 "${EXT_DIR}/finetune_online_rl_diag.py" \
    --distributed True \
    --base_policy_local_path "${ckpt_path}" \
    --load-ema True \
    --wandb_enable False \
    --experiment "track5b-${tag}" \
    --task Can \
    --eval_env Can \
    --discount 0.99 \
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
    --cfm_loss_huber_delta 0.5 \
    --clip_coef 0.02 \
    --spo_clip_coef 0.01 \
    --max_grad_norm 5 \
    --clamp_logratio 5 \
    --clamp_old_cfm_loss 4 \
    --zero_sampling True \
    --total_timesteps "${TOTAL_TIMESTEPS}" \
    --rollout_freq "${ROLLOUT_FREQ}" \
    --eval_num_episodes "${EVAL_EPISODES}" \
    --save_freq "${SAVE_FREQ}" \
    --log_freq 1 \
    --seed "${SEED}" \
    --output_dir "${out_dir}"
}

if [[ "${MODE}" == "early" || "${MODE}" == "both" ]]; then
  run_can_fpo "fpo++_can_early_step1000_s${SEED}" "${EARLY_CKPT}"
fi

if [[ "${MODE}" == "late" || "${MODE}" == "both" ]]; then
  run_can_fpo "fpo++_can_late_step6000_s${SEED}" "${LATE_CKPT}"
fi

echo "[$(date '+%F %T')] Phase F Track 5B (MODE=${MODE}) completed cleanly!"
