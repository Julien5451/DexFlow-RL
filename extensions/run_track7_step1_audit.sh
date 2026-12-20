#!/usr/bin/env bash
# =============================================================================
# Track 7 (Phase H) — Step 1: Zero-Training MuJoCo Contact Dynamics Audit (~6 min)
# =============================================================================
set -euo pipefail

NUM_EPISODES="${NUM_EPISODES:-50}"
NUM_ENVS="${NUM_ENVS:-10}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

ROOT_DIR="/root/autodl-tmp/FPO++"
MANIP_DIR="${ROOT_DIR}/fpo-control/manipulation_experiments"
EXT_DIR="${ROOT_DIR}/extensions"
OUT_DIR="${ROOT_DIR}/storage/runs/track7_step1_contact_audit"
mkdir -p "${OUT_DIR}"

cleanup_and_shutdown() {
  local rc=$?
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 7 Step 1 Audit exiting with code ${rc}"
  if [[ -f "${OUT_DIR}/contact_dynamics_summary.md" ]]; then
    cat "${OUT_DIR}/contact_dynamics_summary.md"
  fi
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

timeout 1200 python "${EXT_DIR}/audit_inspire_contacts.py" \
  --env_name TwoArmBoxCleanup \
  --bc_checkpoint downloaded_checkpoints/lainyisy_step_10000 \
  --fpo_checkpoint "${ROOT_DIR}/saved_policies/boxcleanup_fpo++_960k" \
  --num_episodes "${NUM_EPISODES}" \
  --num_envs "${NUM_ENVS}" \
  --output_dir "${OUT_DIR}"
