#!/usr/bin/env bash
# =============================================================================
# P0 Experiment 1 — Independent Tactile vs. Joint-Torque Critic Ablation
# Strictly fixed TwoStreamTactileCritic(31142, 156) width & budget across all arms:
#   B0_vis_only      : [0, 0]       (Critic architecture control)
#   BT_tactile_only  : [tactile, 0] (Pure tactile gain)
#   BQ_torque_only   : [0, torque]  (Pure torque gain)
#   BTQ_tactile_trq  : [tac, trq]   (Complementarity)
#   B_shuffle        : [shuf, shuf] (Zero-MI matched-distribution control)
#   BTQ_clean30      : [tac, trq] w/ clean_episode_prob=0.30 (Nominal-drop cure probe)
#
# Smart Staged Multi-Seed Protocol (recommended to maximize scientific ROI per GPU-hr):
#   STAGE=smoke          : 2-iter B_shuffle + BT check (~15 min)
#   STAGE=seed0          : All 5 arms + BTQ_clean30 on seed=0 (~16.5h; full causal read + nominal cure!)
#   STAGE=multiseed_core : Seeds 1 & 2 on core 4 arms (B0, BT, BQ, BTQ) (~22h; yields 3-seed mean ± SD)
#   STAGE=eval           : Unified 8-scenario eval across all completed arms/seeds (best_balanced + latest)
#
# Usage:
#   STAGE=seed0 AUTO_SHUTDOWN=1 bash extensions/run_p0_exp1_tactile_torque_ablation.sh
#   STAGE=multiseed_core AUTO_SHUTDOWN=1 bash extensions/run_p0_exp1_tactile_torque_ablation.sh
#   STAGE=eval AUTO_SHUTDOWN=1 bash extensions/run_p0_exp1_tactile_torque_ablation.sh
# =============================================================================
set -euo pipefail

STAGE="${STAGE:-seed0}"
RL_STEPS="${RL_STEPS:-720000}"  # 15 iters = 2 critic warmup + 13 actor iters
EVAL_EPS="${EVAL_EPS:-50}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
TIMEOUT_PER_ARM="${TIMEOUT_PER_ARM:-14400}"

ROOT_DIR="/root/autodl-tmp/FPO++"
MANIP_DIR="${ROOT_DIR}/fpo-control/manipulation_experiments"
EXT_DIR="${ROOT_DIR}/extensions"
RUN_ROOT="${ROOT_DIR}/storage/runs/p0_exp1_tactile_ablation"
BASE_CKPT="${ROOT_DIR}/saved_policies/boxcleanup_fpo++_960k"
GPU_CSV="${ROOT_DIR}/p0_exp1_${STAGE}_gpu.csv"
mkdir -p "${RUN_ROOT}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  [[ -n "${GPU_MON_PID}" ]] && kill "${GPU_MON_PID}" 2>/dev/null || true
  echo "============================================================"
  echo "[$(date '+%F %T')] P0 Exp 1 (STAGE=${STAGE}) exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  if [[ -f "${RUN_ROOT}/eval_merged/tactile_ablation_summary.md" ]]; then
    cat "${RUN_ROOT}/eval_merged/tactile_ablation_summary.md"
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
export WANDB_MODE=offline
cd "${MANIP_DIR}"

nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,nounits -l 5 > "${GPU_CSV}" 2>/dev/null &
GPU_MON_PID=$!

run_arm() {
  local arm="$1"
  local dir_tag="$2"
  local seed="$3"
  local clean_prob="$4"
  local steps="${5:-${RL_STEPS}}"
  local warmup="${6:-2}"
  local out_dir="${RUN_ROOT}/${dir_tag}_s${seed}"
  local target_iters=$(( steps / 48000 ))

  if [[ -f "${out_dir}/checkpoints/latest/policy/model.safetensors" && "${STAGE}" != "smoke" ]]; then
    local lines
    lines=$(wc -l < "${out_dir}/aspo_diag.jsonl" 2>/dev/null || echo 0)
    if [[ "${lines}" -ge "${target_iters}" ]]; then
      echo "[SKIP] ${dir_tag}_s${seed} already complete (${lines}/${target_iters} iters)."
      return 0
    fi
  fi

  echo "============================================================"
  echo "[$(date '+%F %T')] Launching ${dir_tag}_s${seed} (arm=${arm}, clean_prob=${clean_prob}, steps=${steps})"
  echo "============================================================"
  timeout "${TIMEOUT_PER_ARM}" torchrun --nproc_per_node=1 "${EXT_DIR}/finetune_tactile_ablation.py" \
    --arm "${arm}" \
    --base_policy_local_path "${BASE_CKPT}" \
    --load_ema False \
    --task TwoArmBoxCleanup \
    --output_dir "${out_dir}" \
    --num_envs 15 \
    --data_collection_steps 3200 \
    --total_timesteps "${steps}" \
    --clean_episode_prob "${clean_prob}" \
    --critic_warmup_iters "${warmup}" \
    --eval_freq 5 \
    --eval_episodes 30 \
    --save_freq 5 \
    --seed "${seed}" \
    --distributed True
}

if [[ "${STAGE}" == "smoke" ]]; then
  run_arm "B_shuffle" "smoke_B_shuffle" 0 0.15 96000 1
  echo "[$(date '+%F %T')] P0 Exp 1 Smoke PASSED!"
  cat "${RUN_ROOT}/smoke_B_shuffle_s0/aspo_diag.jsonl"
  exit 0
fi

if [[ "${STAGE}" == "seed0" ]]; then
  run_arm "B0_vis_only"     "B0_vis_only"     0 0.15
  run_arm "BT_tactile_only" "BT_tactile_only" 0 0.15
  run_arm "BQ_torque_only"  "BQ_torque_only"  0 0.15
  run_arm "BTQ_tactile_trq" "BTQ_tactile_trq" 0 0.15
  run_arm "B_shuffle"       "B_shuffle"       0 0.15
  # Nominal-drop cure probe (30% clean anchor episodes)
  run_arm "BTQ_tactile_trq" "BTQ_clean30"     0 0.30
fi

if [[ "${STAGE}" == "multiseed_core" ]]; then
  # Seeds 1 & 2 on the 4 core causal arms (skip B_shuffle if seed0 already confirmed zero-MI null)
  for sd in 1 2; do
    run_arm "B0_vis_only"     "B0_vis_only"     "${sd}" 0.15
    run_arm "BT_tactile_only" "BT_tactile_only" "${sd}" 0.15
    run_arm "BQ_torque_only"  "BQ_torque_only"  "${sd}" 0.15
    run_arm "BTQ_tactile_trq" "BTQ_tactile_trq" "${sd}" 0.15
  done
fi

if [[ "${STAGE}" == "eval" || "${STAGE}" == "seed0" || "${STAGE}" == "multiseed_core" ]]; then
  python "${EXT_DIR}/eval_tactile_ablation.py" \
    --run_root "${RUN_ROOT}" \
    --output_dir "${RUN_ROOT}/eval_merged" \
    --num_episodes "${EVAL_EPS}" \
    --num_envs 10 \
    --resume_existing True
  python "${EXT_DIR}/plot_p0_tactile_ablation.py" \
    --agg_json "${RUN_ROOT}/eval_merged/tactile_ablation_agg.json" \
    --out "${RUN_ROOT}/eval_merged/fig_p0_exp1_tactile_ablation.svg" \
    --ckpt_tag best_balanced
fi
