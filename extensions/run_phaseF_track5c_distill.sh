#!/usr/bin/env bash
# =============================================================================
# Phase F — GPU Run 1: Track 5C RL-to-BC Policy Self-Distillation & Data Flywheel
#                      (`TwoArmThreading`, ~50-65 min on RTX 4090)
#
# Zero external HF Hub downloads required! Uses existing AutoDL checkpoints:
#   - Teacher: track1_threading_fpo++_s0/checkpoints/step_7200000 (92.5% Zero / 52.5% Rand)
#   - Base BC: downloaded_checkpoints/6vqrn614_step_10000 (24.5% Zero / 12.0% Rand)
#
# Runs all 3 stages cleanly in one script with hard timeout & guaranteed trap EXIT auto-shutdown:
#   Stage 1: Collect 300 verified 100%-success episodes (200 zero + 100 sigma=0.25)
#   Stage 2: Train 3 distilled students (3,000 CFM steps each, EMA=0.995, geo aug)
#   Stage 3: Multi-axis eval (Zero/Random gap, H=8 vs H=16 recovery, K in {1,2,5,10} ODE speed)
#
# Usage on AutoDL:
#   tmux new -d -s phaseF_5c 'bash /root/autodl-tmp/FPO++/extensions/run_phaseF_track5c_distill.sh 2>&1 | tee /root/autodl-tmp/FPO++/phaseF_track5c.log'
# =============================================================================
set -euo pipefail

SEED="${SEED:-0}"
TARGET_ZERO_EPS="${TARGET_ZERO_EPS:-200}"
TARGET_LOWTEMP_EPS="${TARGET_LOWTEMP_EPS:-100}"
TRAIN_STEPS="${TRAIN_STEPS:-3000}"
EVAL_MAIN_EPS="${EVAL_MAIN_EPS:-100}"
EVAL_SWEEP_EPS="${EVAL_SWEEP_EPS:-60}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
TIMEOUT_SEC="${TIMEOUT_SEC:-10800}" # 3h safety cap (~65-80 min expected)

ROOT_DIR="/root/autodl-tmp/FPO++"
MANIP_DIR="${ROOT_DIR}/fpo-control/manipulation_experiments"
EXT_DIR="${ROOT_DIR}/extensions"
RUN_ROOT="${ROOT_DIR}/storage/runs"

TEACHER_CKPT="${RUN_ROOT}/track1_threading_fpo++_s0/checkpoints/step_7200000"
BASE_BC_CKPT="downloaded_checkpoints/6vqrn614_step_10000"
OUT_DIR="${RUN_ROOT}/track5c_threading_distill"
GPU_CSV="${ROOT_DIR}/phaseF_track5c_gpu.csv"

mkdir -p "${OUT_DIR}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  if [[ -n "${GPU_MON_PID}" ]]; then
    kill "${GPU_MON_PID}" 2>/dev/null || true
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Phase F Track 5C exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  if [[ -f "${OUT_DIR}/distill_summary.md" ]]; then
    echo "=== Track 5C Self-Distillation Summary ==="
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

source "${ROOT_DIR}/activate.sh"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export FPO_MANIP_DIR="${MANIP_DIR}"
export PYTHONPATH="${MANIP_DIR}:${EXT_DIR}:${PYTHONPATH:-}"
export WANDB_MODE=offline
cd "${MANIP_DIR}"

if [[ ! -d "${TEACHER_CKPT}" ]]; then
  echo "ERROR: FPO++ Teacher checkpoint not found at ${TEACHER_CKPT}"
  exit 1
fi
if [[ ! -d "${BASE_BC_CKPT}" ]]; then
  echo "ERROR: Base BC checkpoint not found at ${MANIP_DIR}/${BASE_BC_CKPT}"
  exit 1
fi

df -h /root/autodl-tmp
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,nounits -l 5 > "${GPU_CSV}" 2>/dev/null &
GPU_MON_PID=$!

echo "============================================================"
echo "[$(date '+%F %T')] Phase F Track 5C: RL-to-BC Self-Distillation & Data Flywheel"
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

echo "[$(date '+%F %T')] Phase F Track 5C completed cleanly!"
