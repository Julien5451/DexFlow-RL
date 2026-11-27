#!/usr/bin/env bash
# =============================================================================
# Track 1 — Unified 200-Episode Dual-Mode Evaluation Runner (TwoArmThreading)
#
# Suites (SUITE=...):
#   SUITE=main      : Base BC (H=8 & H=16), FPO++ @ 7.20M, Vanilla FPO @ 7.20M (~70 min)
#   SUITE=ablation  : FPO++ @ 2.40M, ASPO @ 2.40M, Vanilla FPO @ 2.40M         (~55 min)
#   SUITE=all       : Both tables together                                      (~2.0 h)
#
# Usage:
#   # Fast 2-min smoke check (2 envs, 4 eps):
#   SMOKE_ONLY=1 bash extensions/run_track1_eval200.sh
#
#   # Full 200-ep evaluation (all 7 checkpoints x 2 modes, ~2h):
#   tmux new -d -s track1_eval200 'SUITE=all bash extensions/run_track1_eval200.sh 2>&1 | tee track1_eval200.log'
# =============================================================================
set -euo pipefail

SUITE="${SUITE:-all}"
NUM_EPISODES="${NUM_EPISODES:-200}"
SMOKE_ONLY="${SMOKE_ONLY:-0}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"
TIMEOUT_SEC="${TIMEOUT_SEC:-12600}"  # 3.5h ceiling

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${FPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
MANIP_DIR="${FPO_MANIP_DIR:-${ROOT_DIR}/fpo-control/manipulation_experiments}"
EXT_DIR="${ROOT_DIR}/extensions"
OUT_DIR="${ROOT_DIR}/storage/runs/track1_threading_eval200"
if [[ "${SMOKE_ONLY}" == "1" ]]; then
  OUT_DIR="${ROOT_DIR}/storage/runs/track1_threading_eval200_smoke"
fi
mkdir -p "${OUT_DIR}"

cleanup_and_shutdown() {
  local rc=$?
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 1 Eval200 exiting with code ${rc}"
  if [[ -f "${OUT_DIR}/track1_eval200_summary.md" ]]; then
    cat "${OUT_DIR}/track1_eval200_summary.md"
  fi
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

if [[ "${SMOKE_ONLY}" == "1" ]]; then
  echo "[$(date '+%F %T')] === Track 1 Eval200 SMOKE TEST (2 envs, 4 eps) ==="
  python "${EXT_DIR}/eval_track1_200ep.py" \
    --suite "${SUITE}" \
    --num_episodes 4 \
    --num_envs 2 \
    --save_videos False \
    --output_dir "${OUT_DIR}" \
    --seed 0
  exit 0
fi

echo "============================================================"
echo "[$(date '+%F %T')] Starting Track 1 Unified ${NUM_EPISODES}-Ep Eval (SUITE=${SUITE})"
echo "  OUT_DIR=${OUT_DIR}"
echo "============================================================"

timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/eval_track1_200ep.py" \
  --suite "${SUITE}" \
  --num_episodes "${NUM_EPISODES}" \
  --num_envs 15 \
  --save_videos True \
  --output_dir "${OUT_DIR}" \
  --seed 0

echo "[$(date '+%F %T')] Track 1 Eval200 finished cleanly!"
