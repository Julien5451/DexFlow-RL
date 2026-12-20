#!/usr/bin/env bash
# =============================================================================
# Phase G — Track 6.2 & 6.3 Unified GPU Runner (Isaac Lab + RSL-RL)
#
# Modes (MODE=...):
#   go2_bench         : Full 1500-iter Unitree-Go2 locomotion (ASPO default, ~15 min)
#   go2_aspo_ablation : Controlled 500-iter Go2 ASPO vs PPO (+ clip_param=0.01 stiffness
#                       test!) with per-iter split A+/A- gradient diagnostics (~15 min)
#   g1_track          : 1000-iter Tracking-Flat-G1-v0 (walk1_subject1, ASPO vs PPO, ~20 min)
#   all               : Runs go2_bench -> go2_aspo_ablation -> g1_track (~45-55 min total)
#
# Always uses timeout + guaranteed trap EXIT auto-shutdown (AUTO_SHUTDOWN=1).
# =============================================================================
set -euo pipefail

MODE="${MODE:-go2_suite}"
SEED="${SEED:-0}"
NUM_ENVS="${NUM_ENVS:-4096}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
TIMEOUT_PER_RUN="${TIMEOUT_PER_RUN:-7200}"

ROOT_DIR="/root/autodl-tmp/FPO++"
ISAAC_DIR="${ROOT_DIR}/fpo-control/isaaclab_experiments"
EXT_DIR="${ROOT_DIR}/extensions"
OUT_ROOT="${ROOT_DIR}/storage/runs/track6_isaaclab"
GPU_CSV="${ROOT_DIR}/phaseG_track6_${MODE}_gpu.csv"
mkdir -p "${OUT_ROOT}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  if [[ -n "${GPU_MON_PID}" ]]; then
    kill "${GPU_MON_PID}" 2>/dev/null || true
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Phase G Track 6 (MODE=${MODE}) exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  for f in "${OUT_ROOT}"/*/track6_eval_summary.json; do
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

run_diag() {
  local name="$1"
  local task="$2"
  local iters="$3"
  local eval_steps="$4"
  shift 4
  local rdir="${OUT_ROOT}/${name}"
  if [[ -f "${rdir}/track6_eval_summary.json" ]]; then
    echo "[SKIP] ${name} already completed."
    return 0
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 6 Run: ${name} (${task}, ${iters} iters)"
  echo "============================================================"
  timeout "${TIMEOUT_PER_RUN}" python "${EXT_DIR}/train_isaaclab_diag.py" \
    --task "${task}" \
    --headless \
    --num_envs "${NUM_ENVS}" \
    --max_iterations "${iters}" \
    --seed "${SEED}" \
    --eval_steps "${eval_steps}" \
    --output_dir "${rdir}" \
    "$@"
}

if [[ "${MODE}" == "go2_suite" || "${MODE}" == "all" ]]; then
  # 1. Full Go2 ASPO benchmark (clip_param=0.05 -> 1/eps=20, 1000 iters = 98.3M steps, ~42 min)
  run_diag "go2_aspo_eps005_1000_s${SEED}" "Isaac-Velocity-Flat-Unitree-Go2-v0" 1000 1000 \
    --diag_every 2 \
    agent.algorithm.trust_region_mode=aspo \
    agent.algorithm.clip_param=0.05

  # 2. Strict 1-flag controlled Go2 PPO (clip_param=0.05, 600 iters = 59.0M steps, ~25 min)
  run_diag "go2_ppo_eps005_600_s${SEED}" "Isaac-Velocity-Flat-Unitree-Go2-v0" 600 1000 \
    --diag_every 2 \
    agent.algorithm.trust_region_mode=ppo \
    agent.algorithm.clip_param=0.05

  # 3. High-stiffness Go2 ASPO (clip_param=0.01 -> 1/eps=100, matching Track 1 manipulation!, 600 iters, ~25 min)
  run_diag "go2_aspo_eps001_600_s${SEED}" "Isaac-Velocity-Flat-Unitree-Go2-v0" 600 1000 \
    --diag_every 2 \
    agent.algorithm.trust_region_mode=aspo \
    agent.algorithm.clip_param=0.01

  # 4. Native IsaacLab Humanoid G1 locomotion (ASPO, 600 iters, ~35 min)
  run_diag "g1_loco_aspo_600_s${SEED}" "Isaac-Velocity-Flat-G1-v0" 600 1000 \
    --diag_every 5 \
    agent.algorithm.trust_region_mode=aspo
fi

echo "[$(date '+%F %T')] Phase G Track 6 (MODE=${MODE}) completed cleanly!"
