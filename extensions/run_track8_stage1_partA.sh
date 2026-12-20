#!/usr/bin/env bash
# =============================================================================
# Track 8 — Stage 1 (Part A): Shadow Hand From-Scratch RL Batch Runner
#
# Modes (MODE=...):
#   smoke : 50-iter PPO + 50-iter FPO++ (ASPO) throughput, Nucleus USD asset &
#           VRAM verification (~4-5 min total, AUTO_SHUTDOWN defaults to 0 for smoke).
#   partA : Full Part A from-scratch comparison on Isaac-Repose-Cube-Shadow-Direct-v0:
#             1) shadow_ppo_scratch_s0      (Native RSL-RL Gaussian PPO, seed=0)
#             2) shadow_ppo_scratch_s1      (Native RSL-RL Gaussian PPO, seed=1)
#             3) shadow_fpo_aspo_scratch_s0 (FPO++ ASPO, clip_param=0.05, seed=0)
#             4) shadow_fpo_ppo_scratch_s0  (FPO++ PPO,  clip_param=0.05, seed=0)
#           Supports automatic [SKIP] checkpoint resume, timeout, nvidia-smi
#           monitoring, and guaranteed trap EXIT auto-shutdown (AUTO_SHUTDOWN=1).
# =============================================================================
set -euo pipefail

MODE="${MODE:-smoke}"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITERS="${MAX_ITERS:-2500}"
SAVE_INTERVAL="${SAVE_INTERVAL:-250}"
EVAL_STEPS="${EVAL_STEPS:-1200}"
TIMEOUT_PER_RUN="${TIMEOUT_PER_RUN:-7200}"
if [[ -z "${AUTO_SHUTDOWN:-}" ]]; then
  if [[ "${MODE}" == "smoke" ]]; then
    AUTO_SHUTDOWN=0
  else
    AUTO_SHUTDOWN=1
  fi
fi

ROOT_DIR="/root/autodl-tmp/FPO++"
ISAAC_DIR="${ROOT_DIR}/fpo-control/isaaclab_experiments"
EXT_DIR="${ROOT_DIR}/extensions"
OUT_ROOT="${ROOT_DIR}/storage/runs/track8_shadow_hand"
GPU_CSV="${ROOT_DIR}/track8_stage1_${MODE}_gpu.csv"
mkdir -p "${OUT_ROOT}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  if [[ -n "${GPU_MON_PID}" ]]; then
    kill "${GPU_MON_PID}" 2>/dev/null || true
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 8 Stage 1 (MODE=${MODE}) exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  for f in "${OUT_ROOT}"/*/track8_eval_summary.json; do
    if [[ -f "$f" ]]; then
      echo "=== $f ==="
      cat "$f"
    fi
  done
  df -h / /root/autodl-tmp || true
  sync
  if [[ "${AUTO_SHUTDOWN}" == "1" ]]; then
    echo "[$(date '+%F %T')] AUTO_SHUTDOWN=1 -> shutting down AutoDL instance in 10s..."
    sleep 10
    /usr/bin/shutdown || shutdown -h now || true
  fi
}
trap cleanup_and_shutdown EXIT

# shellcheck disable=SC1091
source "${ROOT_DIR}/activate_isaaclab.sh"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export WANDB_MODE=offline
cd "${ISAAC_DIR}"

nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,nounits -l 5 > "${GPU_CSV}" 2>/dev/null &
GPU_MON_PID=$!

run_shadow() {
  local name="$1"
  local algo="$2"
  local seed="$3"
  local iters="$4"
  local save_int="$5"
  local eval_st="$6"
  shift 6
  local rdir="${OUT_ROOT}/${name}"
  if [[ -f "${rdir}/track8_eval_summary.json" ]]; then
    echo "[SKIP] ${name} already completed (${rdir}/track8_eval_summary.json exists)."
    return 0
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 8 Run: ${name} (algo=${algo}, seed=${seed}, iters=${iters})"
  echo "============================================================"
  timeout "${TIMEOUT_PER_RUN}" python "${EXT_DIR}/track8_train_shadow_rl.py" \
    --algo "${algo}" \
    --task "Isaac-Repose-Cube-Shadow-Direct-v0" \
    --headless \
    --num_envs "${NUM_ENVS}" \
    --seed "${seed}" \
    --max_iterations "${iters}" \
    --save_interval "${save_int}" \
    --eval_steps "${eval_st}" \
    --output_dir "${rdir}" \
    "$@"
}

if [[ "${MODE}" == "smoke" ]]; then
  run_shadow "smoke_shadow_ppo_s0" "ppo" 0 50 50 600
  run_shadow "smoke_shadow_fpo_aspo_s0" "fpo" 0 50 50 600 \
    --trust_region_mode aspo \
    --clip_param 0.05 \
    --sampling_steps 16 \
    --diag_every 5
  echo "[$(date '+%F %T')] Track 8 Stage 1 SMOKE PASSED!"
elif [[ "${MODE}" == "partA" ]]; then
  # Run A1 (2 seeds: baseline + multimodal expert source for Part B)
  run_shadow "shadow_ppo_scratch_s0" "ppo" 0 "${MAX_ITERS}" "${SAVE_INTERVAL}" "${EVAL_STEPS}"
  run_shadow "shadow_ppo_scratch_s1" "ppo" 1 "${MAX_ITERS}" "${SAVE_INTERVAL}" "${EVAL_STEPS}"

  # Run A2: FPO++ From-Scratch (ASPO, clip_param=0.05)
  run_shadow "shadow_fpo_aspo_scratch_s0" "fpo" 0 "${MAX_ITERS}" "${SAVE_INTERVAL}" "${EVAL_STEPS}" \
    --trust_region_mode aspo \
    --clip_param 0.05 \
    --learning_rate 1e-4 \
    --schedule fixed \
    --sampling_steps 16 \
    --n_samples_per_action 16 \
    --num_learning_epochs 16 \
    --diag_every 5

  # Run A3: FPO++ Single-Variable Trust-Region Ablation (PPO, clip_param=0.05)
  run_shadow "shadow_fpo_ppo_scratch_s0" "fpo" 0 "${MAX_ITERS}" "${SAVE_INTERVAL}" "${EVAL_STEPS}" \
    --trust_region_mode ppo \
    --clip_param 0.05 \
    --learning_rate 1e-4 \
    --schedule fixed \
    --sampling_steps 16 \
    --n_samples_per_action 16 \
    --num_learning_epochs 16 \
    --diag_every 5

  echo "[$(date '+%F %T')] Track 8 Stage 1 (Part A) ALL 4 RUNS COMPLETED!"
else
  echo "ERROR: Unknown MODE=${MODE} (expected smoke or partA)"
  exit 1
fi
