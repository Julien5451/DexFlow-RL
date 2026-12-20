#!/usr/bin/env bash
# =============================================================================
# Track 8 — Stage 2 (Part B): Multimodal BC Pretraining + Online RL Fine-Tuning
#
# Modes (MODE=...):
#   prep_and_pilot :
#     1) Collect 200k multimodal transitions from Part A mid-checkpoints (CKPT_S0, CKPT_S1)
#     2) Pretrain B1 (Gaussian BC) & B2 (Flow BC) for 40k steps (bs=1024)
#     3) Run 50-iter diagnostic pilots (+10-iter critic warmup) for B4 (PPO eps=0.01),
#        B5a (ASPO eps=0.01), B5b (ASPO eps=0.05) to verify active log_ratio / clip_frac /
#        neg_spo_pullback_frac / g(A-)/g(A+) before launching full 1,000-iter Part B!
#        (AUTO_SHUTDOWN defaults to 0 for prep_and_pilot)
#
#   partB :
#     Full 1,000-iter (+10-iter critic warmup) BC->RL fine-tuning suite:
#       - B3  : shadow_bc_to_ppo               (Gaussian BC -> RSL-RL PPO)
#       - B4  : shadow_bc_to_fpo_ppo_eps001    (Flow BC -> FPO++ PPO,  eps=0.01, Modified Huber)
#       - B5a : shadow_bc_to_fpo_aspo_eps001   (Flow BC -> FPO++ ASPO, eps=0.01, Modified Huber)
#       - B5b : shadow_bc_to_fpo_aspo_eps005   (Flow BC -> FPO++ ASPO, eps=0.05, Modified Huber)
#     (AUTO_SHUTDOWN defaults to 1 for partB)
# =============================================================================
set -euo pipefail

MODE="${MODE:-prep_and_pilot}"
NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-0}"
FT_ITERS="${FT_ITERS:-1000}"
PILOT_ITERS="${PILOT_ITERS:-50}"
WARMUP_ITERS="${WARMUP_ITERS:-10}"
BC_STEPS="${BC_STEPS:-40000}"
EVAL_STEPS="${EVAL_STEPS:-1200}"
TIMEOUT_PER_RUN="${TIMEOUT_PER_RUN:-10800}"

ROOT_DIR="/root/autodl-tmp/FPO++"
ISAAC_DIR="${ROOT_DIR}/fpo-control/isaaclab_experiments"
EXT_DIR="${ROOT_DIR}/extensions"
OUT_ROOT="${ROOT_DIR}/storage/runs/track8_shadow_hand"
PARTB_ROOT="${OUT_ROOT}/partB"
DATA_DIR="${PARTB_ROOT}/dataset"
BC_DIR="${PARTB_ROOT}/bc_models"

# Default mid-training checkpoints from Part A (override via env vars after inspecting Part A curve!)
CKPT_S0="${CKPT_S0:-${OUT_ROOT}/shadow_ppo_scratch_s0/model_750.pt}"
CKPT_S1="${CKPT_S1:-${OUT_ROOT}/shadow_ppo_scratch_s1/model_750.pt}"

if [[ -z "${AUTO_SHUTDOWN:-}" ]]; then
  if [[ "${MODE}" == "prep_and_pilot" ]]; then
    AUTO_SHUTDOWN=0
  else
    AUTO_SHUTDOWN=1
  fi
fi

GPU_CSV="${ROOT_DIR}/track8_stage2_${MODE}_gpu.csv"
mkdir -p "${PARTB_ROOT}" "${DATA_DIR}" "${BC_DIR}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  if [[ -n "${GPU_MON_PID}" ]]; then
    kill "${GPU_MON_PID}" 2>/dev/null || true
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 8 Stage 2 (MODE=${MODE}) exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  for f in "${PARTB_ROOT}"/*/track8_eval_summary.json; do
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

# Step 1: Collect 200k multimodal dataset (auto-skip if done)
if [[ ! -f "${DATA_DIR}/multimodal_bc_dataset.pt" ]]; then
  echo "============================================================"
  echo "[$(date '+%F %T')] Step B.1: Collecting 200k multimodal dataset..."
  echo "  CKPT_S0=${CKPT_S0}"
  echo "  CKPT_S1=${CKPT_S1}"
  echo "============================================================"
  timeout 1800 python "${EXT_DIR}/track8_collect_bc_data.py" \
    --headless \
    --num_envs "${NUM_ENVS}" \
    --ckpt_s0 "${CKPT_S0}" \
    --ckpt_s1 "${CKPT_S1}" \
    --transitions_per_expert 100000 \
    --eval_steps "${EVAL_STEPS}" \
    --output_dir "${DATA_DIR}"
else
  echo "[SKIP] Multimodal dataset already exists at ${DATA_DIR}/multimodal_bc_dataset.pt"
fi

# Step 2: Pretrain B1 (Gaussian BC) & B2 (Flow BC) (auto-skip if done)
if [[ ! -f "${BC_DIR}/shadow_bc_gaussian/bc_gaussian.pt" || ! -f "${BC_DIR}/shadow_bc_flow/bc_flow.pt" ]]; then
  echo "============================================================"
  echo "[$(date '+%F %T')] Step B.2: Pretraining B1 (Gaussian) & B2 (Flow) BC (${BC_STEPS} steps)..."
  echo "============================================================"
  timeout 1800 python "${EXT_DIR}/track8_pretrain_bc.py" \
    --dataset "${DATA_DIR}/multimodal_bc_dataset.pt" \
    --output_root "${BC_DIR}" \
    --steps "${BC_STEPS}" \
    --batch_size 1024 \
    --lr 3e-4 \
    --ema_decay 0.995 \
    --seed "${SEED}"
else
  echo "[SKIP] Pretrained B1/B2 BC checkpoints already exist under ${BC_DIR}"
fi

run_ft() {
  local name="$1"
  local algo="$2"
  local bc_ckpt="$3"
  local iters="$4"
  shift 4
  local rdir="${PARTB_ROOT}/${name}"
  if [[ -f "${rdir}/track8_eval_summary.json" ]]; then
    echo "[SKIP] ${name} already completed."
    return 0
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 8 Part B Run: ${name} (algo=${algo}, iters=${iters})"
  echo "============================================================"
  timeout "${TIMEOUT_PER_RUN}" python "${EXT_DIR}/track8_finetune_rl.py" \
    --algo "${algo}" \
    --bc_ckpt "${bc_ckpt}" \
    --headless \
    --num_envs "${NUM_ENVS}" \
    --seed "${SEED}" \
    --critic_warmup_iters "${WARMUP_ITERS}" \
    --max_iterations "${iters}" \
    --save_interval 200 \
    --eval_steps "${EVAL_STEPS}" \
    --output_dir "${rdir}" \
    "$@"
}

if [[ "${MODE}" == "prep_and_pilot" ]]; then
  # 50-iter pilots for B4 (PPO eps=0.01), B5a (ASPO eps=0.01), B5b (ASPO eps=0.05)
  run_ft "pilot_B4_fpo_ppo_eps001" "fpo" "${BC_DIR}/shadow_bc_flow/bc_flow.pt" "${PILOT_ITERS}" \
    --trust_region_mode ppo --clip_param 0.01 --cfm_loss_type modified_huber --learning_rate 5e-5 --diag_every 1
  run_ft "pilot_B5a_fpo_aspo_eps001" "fpo" "${BC_DIR}/shadow_bc_flow/bc_flow.pt" "${PILOT_ITERS}" \
    --trust_region_mode aspo --clip_param 0.01 --cfm_loss_type modified_huber --learning_rate 5e-5 --diag_every 1
  run_ft "pilot_B5b_fpo_aspo_eps005" "fpo" "${BC_DIR}/shadow_bc_flow/bc_flow.pt" "${PILOT_ITERS}" \
    --trust_region_mode aspo --clip_param 0.05 --cfm_loss_type modified_huber --learning_rate 5e-5 --diag_every 1

  # Print concise pilot diagnostic summary table
  python - "${PARTB_ROOT}" << 'PYEOF'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
print("\n=== Track 8 Part B 50-Iter Pilot Diagnostics (Finetune Phase Means) ===")
print(f"{'Run':<28} | {'Iter0 Zero':>10} | {'End Zero':>8} | {'pos_clip':>8} | {'spo_pb':>8} | {'g-/g+':>7} | {'cos':>7} | {'logR_std':>8} | {'drift':>7}")
print("-" * 112)
for name in ["pilot_B4_fpo_ppo_eps001", "pilot_B5a_fpo_aspo_eps001", "pilot_B5b_fpo_aspo_eps005"]:
    d = root / name
    s = json.loads((d / "track8_eval_summary.json").read_text())
    rows = [json.loads(l) for l in (d / "track8_diag.jsonl").read_text().splitlines() if l.strip()]
    ft = [r for r in rows if r.get("phase") == "finetune" and "diag/pos_clip_frac" in r]
    def avg(k): return sum(r[k] for r in ft) / max(len(ft), 1)
    print(
        f"{name:<28} | {s['iter0_bc_eval']['zero']['consecutive_successes']:10.2f} | "
        f"{s['eval']['zero']['consecutive_successes']:8.2f} | "
        f"{avg('diag/pos_clip_frac'):8.4f} | {avg('diag/neg_spo_pullback_frac'):8.4f} | "
        f"{avg('diag/grad_neg_to_pos_ratio'):7.3f} | {avg('diag/grad_cos_pos_neg'):+7.3f} | "
        f"{avg('diag/log_ratio_std'):8.5f} | {s['final_bc_drift_l2']:7.3f}"
    )
PYEOF
  echo "[$(date '+%F %T')] Track 8 Stage 2 PREP & PILOT COMPLETED!"

elif [[ "${MODE}" == "partB" ]]; then
  # B3: Gaussian BC -> Native RSL-RL PPO
  run_ft "B3_shadow_bc_to_ppo" "ppo" "${BC_DIR}/shadow_bc_gaussian/bc_gaussian.pt" "${FT_ITERS}" \
    --ppo_lr 1e-4 --ppo_clip_param 0.2 --init_std_floor 0.25

  # B4: Flow BC -> FPO++ (PPO, clip_param=0.01, Modified Huber)
  run_ft "B4_shadow_bc_to_fpo_ppo_eps001" "fpo" "${BC_DIR}/shadow_bc_flow/bc_flow.pt" "${FT_ITERS}" \
    --trust_region_mode ppo --clip_param 0.01 --cfm_loss_type modified_huber --learning_rate 5e-5 --diag_every 2

  # B5a: Flow BC -> FPO++ (ASPO, clip_param=0.01, Modified Huber) [Strict 1-var control vs B4]
  run_ft "B5a_shadow_bc_to_fpo_aspo_eps001" "fpo" "${BC_DIR}/shadow_bc_flow/bc_flow.pt" "${FT_ITERS}" \
    --trust_region_mode aspo --clip_param 0.01 --cfm_loss_type modified_huber --learning_rate 5e-5 --diag_every 2

  # B5b: Flow BC -> FPO++ (ASPO, clip_param=0.05, Modified Huber) [Decoupling stiffness vs optimal eps]
  run_ft "B5b_shadow_bc_to_fpo_aspo_eps005" "fpo" "${BC_DIR}/shadow_bc_flow/bc_flow.pt" "${FT_ITERS}" \
    --trust_region_mode aspo --clip_param 0.05 --cfm_loss_type modified_huber --learning_rate 5e-5 --diag_every 2

  echo "[$(date '+%F %T')] Track 8 Stage 2 (Part B) ALL 4 RUNS COMPLETED!"
else
  echo "ERROR: Unknown MODE=${MODE} (expected prep_and_pilot or partB)"
  exit 1
fi
