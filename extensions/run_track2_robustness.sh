#!/usr/bin/env bash
# Track 2: Clean Zero-Shot Physical Perturbation, Occlusion & Execution-Horizon Evaluation
# Guaranteed auto-shutdown on ANY exit path (normal finish, error, or 90-min timeout).
set -u

AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
OUT_DIR="/root/autodl-tmp/FPO++/storage/runs/track2_robustness_boxcleanup"
LOG_FILE="/root/autodl-tmp/FPO++/track2_robustness.log"
mkdir -p "$OUT_DIR"

cleanup_and_shutdown() {
  local EXIT_CODE=$?
  echo "[$(date '+%F %T')] Track 2 script exiting with code=$EXIT_CODE. Syncing filesystem..." | tee -a "$LOG_FILE"
  df -h / /root/autodl-tmp | tee -a "$LOG_FILE"
  sync
  if [ "$AUTO_SHUTDOWN" = "1" ]; then
    echo "[$(date '+%F %T')] AUTO_SHUTDOWN=1 => Shutting down AutoDL instance in 10s..." | tee -a "$LOG_FILE"
    sleep 10
    /usr/bin/shutdown || shutdown -h now
  fi
}
trap cleanup_and_shutdown EXIT

source /root/autodl-tmp/FPO++/activate.sh
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export FPO_MANIP_DIR="/root/autodl-tmp/FPO++/fpo-control/manipulation_experiments"
export PYTHONPATH="$FPO_MANIP_DIR:/root/autodl-tmp/FPO++/extensions:${PYTHONPATH:-}"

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
