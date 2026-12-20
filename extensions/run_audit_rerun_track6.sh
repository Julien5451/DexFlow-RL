#!/usr/bin/env bash
# =============================================================================
# Audit Remediation Round 2 — Rerun 1: Track 6 (Isaac Lab Unitree Go2)
#
# Resolves Module 6 audit findings without overwriting historical results:
#   1. Runs missing `go2_ppo_eps001_600_s0` (600 iters, 59.0M steps, ~25 min)
#      to decouple "tight clip_param=0.01" from "ASPO quadratic stiffness 1/eps=100".
#   2. Runs 200-iter clean diagnostic checks for the other 3 cells of the 2x2
#      {PPO, ASPO} x {0.01, 0.05} grid using the fixed POST-UPDATE probe,
#      clean `env.reset()` evaluation (`eval_steps=1005`), and EMA evaluation.
#
# Total runtime: ~45-50 min on 1x RTX 4090 (4096 envs).
# Outputs: /root/autodl-tmp/FPO++/storage/runs/track6_isaaclab_audit_clean/
# =============================================================================
set -euo pipefail

MODE="${MODE:-core}"
SEED="${SEED:-0}"
NUM_ENVS="${NUM_ENVS:-4096}"
EVAL_STEPS="${EVAL_STEPS:-1005}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
TIMEOUT_PER_RUN="${TIMEOUT_PER_RUN:-7200}"

ROOT_DIR="/root/autodl-tmp/FPO++"
ISAAC_DIR="${ROOT_DIR}/fpo-control/isaaclab_experiments"
EXT_DIR="${ROOT_DIR}/extensions"
OUT_ROOT="${ROOT_DIR}/storage/runs/track6_isaaclab_audit_clean"
GPU_CSV="${ROOT_DIR}/audit_rerun_track6_${MODE}_gpu.csv"
mkdir -p "${OUT_ROOT}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  if [[ -n "${GPU_MON_PID}" ]]; then
    kill "${GPU_MON_PID}" 2>/dev/null || true
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Audit Rerun Track 6 (MODE=${MODE}) exiting with code ${rc}"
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
  else
    echo "[$(date '+%F %T')] AUTO_SHUTDOWN=0 -> leaving instance running."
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
  shift 3
  local rdir="${OUT_ROOT}/${name}"
  local summary="${rdir}/track6_eval_summary.json"
  if [[ -f "${summary}" ]]; then
    echo "[SKIP] ${name} already completed (${summary})."
    return 0
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 6 Clean Run: ${name} (${task}, ${iters} iters)"
  echo "============================================================"
  timeout "${TIMEOUT_PER_RUN}" python "${EXT_DIR}/train_isaaclab_diag.py" \
    --task "${task}" \
    --headless \
    --num_envs "${NUM_ENVS}" \
    --max_iterations "${iters}" \
    --seed "${SEED}" \
    --eval_steps "${EVAL_STEPS}" \
    --output_dir "${rdir}" \
    "$@"

  # Omniverse Kit can exit 0 even after a Python traceback; verify output artifact exists!
  if [[ ! -f "${summary}" ]]; then
    echo "ERROR: Expected summary missing after ${name}: ${summary}"
    return 1
  fi
}

# 1. Missing 600-iter ablation: tight-clip PPO (eps=0.01) vs existing ASPO (eps=0.01)
run_diag "go2_ppo_eps001_600_s${SEED}" "Isaac-Velocity-Flat-Unitree-Go2-v0" 600 \
  --diag_every 2 \
  agent.algorithm.trust_region_mode=ppo \
  agent.algorithm.clip_param=0.01

# 2. Clean 200-iter post-update diagnostic checks completing the 2x2 {PPO, ASPO} x {0.01, 0.05} grid
run_diag "go2_aspo_eps001_diag_200_s${SEED}" "Isaac-Velocity-Flat-Unitree-Go2-v0" 200 \
  --diag_every 2 \
  agent.algorithm.trust_region_mode=aspo \
  agent.algorithm.clip_param=0.01

run_diag "go2_aspo_eps005_diag_200_s${SEED}" "Isaac-Velocity-Flat-Unitree-Go2-v0" 200 \
  --diag_every 2 \
  agent.algorithm.trust_region_mode=aspo \
  agent.algorithm.clip_param=0.05

run_diag "go2_ppo_eps005_diag_200_s${SEED}" "Isaac-Velocity-Flat-Unitree-Go2-v0" 200 \
  --diag_every 2 \
  agent.algorithm.trust_region_mode=ppo \
  agent.algorithm.clip_param=0.05

if [[ "${MODE}" == "full" ]]; then
  run_diag "g1_loco_aspo_diag_200_s${SEED}" "Isaac-Velocity-Flat-G1-v0" 200 \
    --diag_every 2 \
    agent.algorithm.trust_region_mode=aspo
fi

echo "[$(date '+%F %T')] Audit Rerun Track 6 (MODE=${MODE}) completed cleanly!"
