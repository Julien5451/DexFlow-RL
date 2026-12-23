#!/usr/bin/env bash
# =============================================================================
# P0 Experiment 3 — Hardware-Deployable 6-Tier Tactile Observation Ablation &
# Sensor Non-Ideality Stress Suite (`TwoArmBoxCleanup`).
#
# Removes all simulation cheats (no true mu, no object geom ID, no exact 3D xyz):
#   T0_vision_prop -> T1_torque_only -> T2_normal_only -> T3_normal_shear
#                  -> T4_tactile_array (2x2) -> T5_oracle_privileged
#
# Compute-efficient & zero-confounder design:
#   - Collects ONE shared 300-ep teacher dataset recording all 6 tiers (~15 min).
#   - Trains matched students across all 6 tiers x 3 seeds (~70 min total on RTX 4090!).
#   - Evaluates all 6 tiers x 3 seeds across 9 scenarios (nominal, occ+slip, unseen 0.15x mu,
#     5x mass, async 50/100ms, 30N sat+drift, 25% dropout, 1x1 resolution degradation) (~2-3h).
#
# Usage:
#   MODE=seed0 AUTO_SHUTDOWN=1 bash extensions/run_p0_exp3_deployable_tactile.sh
#   MODE=full3seeds AUTO_SHUTDOWN=1 bash extensions/run_p0_exp3_deployable_tactile.sh
#   MODE=smoke AUTO_SHUTDOWN=0 bash extensions/run_p0_exp3_deployable_tactile.sh
# =============================================================================
set -euo pipefail

MODE="${MODE:-seed0}"
EVAL_EPS="${EVAL_EPS:-50}"
EVAL_NUM_ENVS="${EVAL_NUM_ENVS:-12}"
TIMEOUT_SEC="${TIMEOUT_SEC:-43200}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

ROOT_DIR="/root/autodl-tmp/FPO++"
MANIP_DIR="${ROOT_DIR}/fpo-control/manipulation_experiments"
EXT_DIR="${ROOT_DIR}/extensions"
OUT_DIR="${ROOT_DIR}/storage/runs/p0_exp3_deployable_tactile"
TEACHER_CKPT="${ROOT_DIR}/storage/runs/track7_visuotactile_audit_clean/armC_visuotactile_dr/checkpoints/best"
INIT_CKPT="${ROOT_DIR}/saved_policies/boxcleanup_fpo++_960k"
GPU_CSV="${ROOT_DIR}/p0_exp3_${MODE}_gpu.csv"
mkdir -p "${OUT_DIR}"

if [[ ! -f "${TEACHER_CKPT}/policy/model.safetensors" ]]; then
  TEACHER_CKPT="${ROOT_DIR}/saved_policies/boxcleanup_armC_visuotactile"
fi

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  [[ -n "${GPU_MON_PID}" ]] && kill "${GPU_MON_PID}" 2>/dev/null || true
  echo "============================================================"
  echo "[$(date '+%F %T')] P0 Exp 3 (MODE=${MODE}) exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  if [[ "${MODE}" == "smoke" && -f "${OUT_DIR}_smoke/eval/deployable_tactile_summary.md" ]]; then
    cat "${OUT_DIR}_smoke/eval/deployable_tactile_summary.md"
  elif [[ -f "${OUT_DIR}/eval/deployable_tactile_summary.md" ]]; then
    cat "${OUT_DIR}/eval/deployable_tactile_summary.md"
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

# shellcheck disable=SC1091
source "${ROOT_DIR}/activate.sh"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export FPO_MANIP_DIR="${MANIP_DIR}"
export PYTHONPATH="${MANIP_DIR}:${EXT_DIR}:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MUJOCO_GL=egl
cd "${MANIP_DIR}"

nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,nounits -l 5 > "${GPU_CSV}" 2>/dev/null &
GPU_MON_PID=$!

if [[ "${MODE}" == "smoke" ]]; then
  timeout 1800 python "${EXT_DIR}/train_eval_deployable_tactile.py" \
    --stage all \
    --teacher_checkpoint "${TEACHER_CKPT}" \
    --student_init_checkpoint "${INIT_CKPT}" \
    --output_dir "${OUT_DIR}_smoke" \
    --tiers T0_vision_prop T2_normal_only T4_tactile_array \
    --seeds 0 \
    --target_nominal_eps 4 \
    --target_dr_zero_eps 4 \
    --target_dr_sigma_eps 2 \
    --collect_num_envs 4 \
    --train_steps 100 \
    --batch_size 64 \
    --eval_episodes 4 \
    --eval_num_envs 4 \
    --scenarios nominal compound_occlude_slip sensor_sat30N_drift
  echo "[$(date '+%F %T')] P0 Exp 3 Smoke PASSED!"
  exit 0
fi

SEEDS_ARGS=(0)
if [[ "${MODE}" == "full3seeds" ]]; then
  SEEDS_ARGS=(0 1 2)
fi

timeout "${TIMEOUT_SEC}" python "${EXT_DIR}/train_eval_deployable_tactile.py" \
  --stage all \
  --teacher_checkpoint "${TEACHER_CKPT}" \
  --student_init_checkpoint "${INIT_CKPT}" \
  --output_dir "${OUT_DIR}" \
  --seeds "${SEEDS_ARGS[@]}" \
  --target_nominal_eps 100 \
  --target_dr_zero_eps 140 \
  --target_dr_sigma_eps 60 \
  --train_steps 3000 \
  --batch_size 256 \
  --eval_episodes "${EVAL_EPS}" \
  --eval_num_envs "${EVAL_NUM_ENVS}" \
  --resume_existing True

python "${EXT_DIR}/plot_p0_deployable_tactile.py" \
  --agg_json "${OUT_DIR}/eval/deployable_tactile_agg.json" \
  --out "${OUT_DIR}/eval/fig_p0_exp3_deployable_tactile.svg"

echo "[$(date '+%F %T')] P0 Exp 3 COMPLETE! Results in ${OUT_DIR}"
