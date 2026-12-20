#!/usr/bin/env bash
# =============================================================================
# Track 7 (Phase H) — Unified Single-GPU Pipeline Runner (RTX 4090, 15x3200 mb24/ga3)
#
# Modes (MODE=...):
#   smoke   : 1-iter Arm C smoke test (verifies Iter-0 bit-for-bit equivalence, VRAM,
#             AsyncVectorEnv tactile/torque IPC, and non-zero tac_proj_0/1 gradient growth, ~6 min)
#   rl_arms : Full 15-iter (720k) controlled training of Arm A, Arm B, and Arm C (~3.5-4.0h)
#   distill : Arm D Stage 1 (300 compound-DR eps from Arm C) + Stage 2 (Arm D1 & D2, ~25 min)
#   eval    : Unified 5-Arm + Tactile Blackout + H=8 Closed-Loop 8-scenario eval (~35-45 min)
#   all     : Runs rl_arms -> distill -> eval seamlessly with resume-skip and auto-shutdown!
#
# NEVER sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
# Always uses timeout + guaranteed trap EXIT auto-shutdown (AUTO_SHUTDOWN=1).
# =============================================================================
set -euo pipefail

MODE="${MODE:-smoke}"
SEED="${SEED:-0}"
RL_STEPS="${RL_STEPS:-720000}"    # 15 iterations * 48,000 steps/iter
EVAL_EPS="${EVAL_EPS:-50}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
TIMEOUT_PER_ARM="${TIMEOUT_PER_ARM:-9000}"

ROOT_DIR="/root/autodl-tmp/FPO++"
MANIP_DIR="${ROOT_DIR}/fpo-control/manipulation_experiments"
EXT_DIR="${ROOT_DIR}/extensions"
RUN_ROOT="${ROOT_DIR}/storage/runs/track7_visuotactile_rl"
BASE_CKPT="${ROOT_DIR}/saved_policies/boxcleanup_fpo++_960k"
GPU_CSV="${ROOT_DIR}/track7_${MODE}_gpu.csv"
mkdir -p "${RUN_ROOT}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  if [[ -n "${GPU_MON_PID}" ]]; then
    kill "${GPU_MON_PID}" 2>/dev/null || true
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 7 (MODE=${MODE}) exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  if [[ -f "${RUN_ROOT}/eval_unified/track7_eval_summary.md" ]]; then
    cat "${RUN_ROOT}/eval_unified/track7_eval_summary.md"
  fi
  df -h / /root/autodl-tmp || true
  sync
  if [[ "${AUTO_SHUTDOWN}" == "1" ]]; then
    echo "[$(date '+%F %T')] AUTO_SHUTDOWN=1 -> shutting down AutoDL instance in 10s..."
    sleep 10
    /usr/bin/shutdown || shutdown -h now || true
  fi
}
trap cleanup_and_shutdown EXIT

source "${ROOT_DIR}/activate.sh"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export FPO_MANIP_DIR="${MANIP_DIR}"
export PYTHONPATH="${MANIP_DIR}:${EXT_DIR}:${PYTHONPATH:-}"
export WANDB_MODE=offline
cd "${MANIP_DIR}"

nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,nounits -l 5 > "${GPU_CSV}" 2>/dev/null &
GPU_MON_PID=$!

run_rl_arm() {
  local arm="$1"
  local dir_name="$2"
  local steps="$3"
  local out_dir="${RUN_ROOT}/${dir_name}"
  if [[ -f "${out_dir}/checkpoints/latest/policy/model.safetensors" && "${MODE}" != "smoke" ]]; then
    local lines
    lines=$(wc -l < "${out_dir}/aspo_diag.jsonl" 2>/dev/null || echo 0)
    local target_iters=$(( steps / 48000 ))
    if [[ "${lines}" -ge "${target_iters}" ]]; then
      echo "[SKIP] ${arm} already completed (${lines}/${target_iters} iters)."
      return 0
    fi
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Launching RL Arm: ${arm} (${steps} steps)"
  echo "============================================================"
  timeout "${TIMEOUT_PER_ARM}" torchrun --nproc_per_node=1 "${EXT_DIR}/finetune_visuotactile_rl.py" \
    --arm "${arm}" \
    --base_policy_local_path "${BASE_CKPT}" \
    --load_ema False \
    --task TwoArmBoxCleanup \
    --output_dir "${out_dir}" \
    --num_envs 15 \
    --data_collection_steps 3200 \
    --total_timesteps "${steps}" \
    --num_minibatches 24 \
    --gradient_accumulation_steps 3 \
    --eval_freq 5 \
    --eval_episodes 30 \
    --save_freq 5 \
    --seed "${SEED}" \
    --distributed True
}

if [[ "${MODE}" == "smoke" ]]; then
  run_rl_arm "C_visuotactile_dr" "smoke_armC_1iter" 48000
  echo "[$(date '+%F %T')] Track 7 1-Iter Smoke PASSED!"
  exit 0
fi

if [[ "${MODE}" == "rl_arms" || "${MODE}" == "all" ]]; then
  run_rl_arm "A_vision_dr"       "armA_vision_dr"       "${RL_STEPS}"
  run_rl_arm "B_asym_critic"     "armB_asym_critic"     "${RL_STEPS}"
  run_rl_arm "C_visuotactile_dr" "armC_visuotactile_dr" "${RL_STEPS}"
fi

if [[ "${MODE}" == "distill" || "${MODE}" == "all" ]]; then
  TEACHER_CKPT="${RUN_ROOT}/armC_visuotactile_dr/checkpoints/best"
  if [[ ! -f "${TEACHER_CKPT}/policy/model.safetensors" ]]; then
    TEACHER_CKPT="${RUN_ROOT}/armC_visuotactile_dr/checkpoints/latest"
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Launching Arm D Cross-Modal Distillation (Teacher=${TEACHER_CKPT})"
  echo "============================================================"
  timeout 5400 python "${EXT_DIR}/distill_visuotactile_to_student.py" \
    --teacher_checkpoint "${TEACHER_CKPT}" \
    --student_init_checkpoint "${BASE_CKPT}" \
    --output_dir "${RUN_ROOT}/armD_distill" \
    --collect_num_envs 12 \
    --target_zero_episodes 200 \
    --target_sigma_episodes 100 \
    --train_steps 3000 \
    --batch_size 256 \
    --seed "${SEED}"
fi

if [[ "${MODE}" == "eval" || "${MODE}" == "all" ]]; then
  echo "============================================================"
  echo "[$(date '+%F %T')] Launching Unified 5-Arm + Blackout + H=8 Stress Evaluation"
  echo "============================================================"
  timeout 7200 python "${EXT_DIR}/eval_visuotactile.py" \
    --run_root "${RUN_ROOT}" \
    --nominal_ckpt "${BASE_CKPT}" \
    --output_dir "${RUN_ROOT}/eval_unified" \
    --num_episodes "${EVAL_EPS}" \
    --num_envs 10 \
    --seed "${SEED}"
fi

echo "[$(date '+%F %T')] Track 7 (MODE=${MODE}) completed cleanly!"
