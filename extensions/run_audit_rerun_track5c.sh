#!/usr/bin/env bash
# =============================================================================
# Audit Remediation Round 2 — Rerun 3: Track 5C RL-to-BC Distillation (`TwoArmThreading`)
#
# Resolves Module 5 audit findings without overwriting historical results:
#   - Explicit `EMAModel(decay=0.995, use_ema_warmup=False)` (fixes `diffusers==0.34`
#     silently defaulting `power=0.995` to `decay=0.9999`, which anchored 3k-step
#     students ~74% to initial weights!).
#   - Per-sample independent GPU affine + photometric augmentation (not batch-shared).
#   - Corrects upstream `flow_model.py:640-642` `action_is_pad` loss division by `D=14`.
#
# Runtime: ~55-70 min on 1x RTX 4090 (collect 300 eps + 3 students + full eval).
# Outputs: /root/autodl-tmp/FPO++/storage/runs/track5c_threading_distill_audit_clean/
# =============================================================================
set -euo pipefail

SEED="${SEED:-0}"
TARGET_ZERO_EPS="${TARGET_ZERO_EPS:-200}"
TARGET_LOWTEMP_EPS="${TARGET_LOWTEMP_EPS:-100}"
TRAIN_STEPS="${TRAIN_STEPS:-3000}"
EVAL_MAIN_EPS="${EVAL_MAIN_EPS:-100}"
EVAL_SWEEP_EPS="${EVAL_SWEEP_EPS:-60}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
TIMEOUT_SEC="${TIMEOUT_SEC:-10800}"

ROOT_DIR="/root/autodl-tmp/FPO++"
MANIP_DIR="${ROOT_DIR}/fpo-control/manipulation_experiments"
EXT_DIR="${ROOT_DIR}/extensions"
RUN_ROOT="${ROOT_DIR}/storage/runs"

TEACHER_SAVED="${ROOT_DIR}/saved_policies/threading_fpo++_7.2M"
TEACHER_RUN="${RUN_ROOT}/track1_threading_fpo++_s0/checkpoints/step_7200000"
if [[ -f "${TEACHER_SAVED}/policy/model.safetensors" ]]; then
  TEACHER_CKPT="${TEACHER_SAVED}"
elif [[ -f "${TEACHER_RUN}/policy/model.safetensors" ]]; then
  TEACHER_CKPT="${TEACHER_RUN}"
else
  echo "ERROR: Threading FPO++ 7.2M teacher not found!"
  echo "  Checked: ${TEACHER_SAVED}"
  echo "  Checked: ${TEACHER_RUN}"
  echo "  Please upload saved_policies/threading_fpo++_7.2M from local WSL2 before running."
  exit 1
fi

BASE_BC_CKPT="downloaded_checkpoints/6vqrn614_step_10000"
OUT_DIR="${RUN_ROOT}/track5c_threading_distill_audit_clean"
GPU_CSV="${ROOT_DIR}/audit_rerun_track5c_gpu.csv"
mkdir -p "${OUT_DIR}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  if [[ -n "${GPU_MON_PID}" ]]; then
    kill "${GPU_MON_PID}" 2>/dev/null || true
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Audit Rerun Track 5C exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  if [[ -f "${OUT_DIR}/distill_summary.md" ]]; then
    echo "=== Track 5C Clean Self-Distillation Summary ==="
    cat "${OUT_DIR}/distill_summary.md"
  fi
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

if [[ -f "${OUT_DIR}/distill_summary.md" ]]; then
  echo "[SKIP] Track 5C clean distillation already completed (${OUT_DIR}/distill_summary.md)."
  exit 0
fi

df -h /root/autodl-tmp
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,nounits -l 5 > "${GPU_CSV}" 2>/dev/null &
GPU_MON_PID=$!

echo "============================================================"
echo "[$(date '+%F %T')] Audit Rerun Track 5C (Teacher=${TEACHER_CKPT})"
echo "============================================================"

timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/distill_rl_to_bc.py" \
  --env_name TwoArmThreading \
  --teacher_checkpoint "${TEACHER_CKPT}" \
  --base_bc_checkpoint "${BASE_BC_CKPT}" \
  --output_dir "${OUT_DIR}" \
  --target_zero_eps "${TARGET_ZERO_EPS}" \
  --target_lowtemp_eps "${TARGET_LOWTEMP_EPS}" \
  --lowtemp_sigma 0.25 \
  --reuse_dataset_if_exists True \
  --train_steps "${TRAIN_STEPS}" \
  --batch_size 256 \
  --lr 1e-4 \
  --lr_backbone 1e-5 \
  --grad_clip_norm 10.0 \
  --ema_power 0.995 \
  --enable_geo_aug True \
  --num_envs 15 \
  --eval_episodes_main "${EVAL_MAIN_EPS}" \
  --eval_episodes_sweep "${EVAL_SWEEP_EPS}" \
  --seed "${SEED}"

[[ -f "${OUT_DIR}/distill_summary.md" ]] || { echo "ERROR: Missing ${OUT_DIR}/distill_summary.md"; exit 1; }
echo "[$(date '+%F %T')] Audit Rerun Track 5C completed cleanly!"
