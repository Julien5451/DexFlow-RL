#!/usr/bin/env bash
# Track 2: Clean Zero-Shot Physical Perturbation, Occlusion & Execution-Horizon Evaluation
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${FPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
MANIP_DIR="${FPO_MANIP_DIR:-${ROOT_DIR}/fpo-control/manipulation_experiments}"

AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/storage/runs/track2_robustness_boxcleanup}"
LOG_FILE="${LOG_FILE:-${ROOT_DIR}/track2_robustness.log}"
mkdir -p "$OUT_DIR"

cleanup_and_shutdown() {
  local EXIT_CODE=$?
  echo "[$(date '+%F %T')] Track 2 script exiting with code=$EXIT_CODE. Syncing filesystem..." | tee -a "$LOG_FILE"
  df -h "$ROOT_DIR" | tee -a "$LOG_FILE" || true
  sync
  if [ "$AUTO_SHUTDOWN" = "1" ]; then
    echo "[$(date '+%F %T')] AUTO_SHUTDOWN=1 => Shutting down cloud instance in 10s..." | tee -a "$LOG_FILE"
    sleep 10
    /usr/bin/shutdown || shutdown -h now
  fi
}
trap cleanup_and_shutdown EXIT

if [ -f "${ROOT_DIR}/activate.sh" ]; then
  source "${ROOT_DIR}/activate.sh"
elif [ -f "${MANIP_DIR}/source_env.sh" ]; then
  source "${MANIP_DIR}/source_env.sh"
fi
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export FPO_MANIP_DIR="$MANIP_DIR"
export PYTHONPATH="$FPO_MANIP_DIR:${ROOT_DIR}/extensions:${PYTHONPATH:-}"
cd "$MANIP_DIR"

# Step 1: 60-second smoke test (2 AsyncVectorEnv workers, 2 eps across all 5 conditions) to verify spawn + perturbed bodies!
if [ "${SMOKE_ONLY:-0}" = "1" ]; then
  echo "[$(date '+%F %T')] Running Track 2 Smoke Test (2 AsyncVectorEnv workers, 2 eps)..." | tee "$LOG_FILE"
  timeout 300 python -m eval_robustness \
    --num_episodes 2 \
    --num_envs 2 \
    --horizons 8 \
    --conditions nominal low_friction_0.2x high_mass_5.0x occlude_agentview_24px occlude_wrist0_24px \
    --save_sample_videos False \
    --output_dir "${OUT_DIR}_smoke" \
    --debug False \
    2>&1 | tee -a "$LOG_FILE"
  exit $?
fi

# Step 2: Full Track 2 Evaluation (5 conditions x 2 policies x 3 horizons x 50 eps = 1,500 eps, ~40-55 min)
echo "[$(date '+%F %T')] Starting Full Track 2 Robustness Matrix (50 eps/cell, 15 envs)..." | tee "$LOG_FILE"
timeout 5400 python -m eval_robustness \
  --num_episodes 50 \
  --num_envs 15 \
  --horizons 4 8 16 \
  --save_sample_videos True \
  --video_horizon 8 \
  --output_dir "$OUT_DIR" \
  --seed 0 \
  2>&1 | tee -a "$LOG_FILE"
