#!/usr/bin/env bash
# =============================================================================
# Phase F — GPU Run 2: Track 5A Generative IL Objective, Augmentation & Backbone Ablation
#                      (`Can`, `ankile/robomimic-mh-can-image`, ~75-100 min on RTX 4090)
#
# Runs 6 full 6,000-step controlled models + 1 full-size 153M UNet [256,512,1024] benchmark:
#   1. can_mlp_u_aug        (Official baseline: MLP [1024]*3, u/u, geo_aug=True)
#                           -> ALSO saves checkpoints/step_1000 & step_6000 for Track 5B!
#   2. can_mlp_x0_aug       (Clean-action parameterization: x0/x0, tests 1/tau near tau->0)
#   3. can_mlp_eps_aug      (DDPM noise target: u/eps)
#   4. can_mlp_u_noaug      (No geometric augmentations: u/u, geo_aug=False)
#   5. can_resmlp_u_aug     (Residual MLP [1024]*3, u/u, geo_aug=True)
#   6. can_unet_128_u_aug   (Compact 1D-UNet [128,256,512] ~76M params, u/u, geo_aug=True)
#   7. can_unet_256_profile (Default 1D-UNet [256,512,1024] ~153M params, 50-step speed/VRAM/FiLM audit)
#
# Resume-safe: skips any run whose `track5a_run_summary.json` already exists!
# Supports HF mirror fallback (HF_ENDPOINT=https://hf-mirror.com) for AutoDL China nodes.
#
# Usage on AutoDL:
#   tmux new -d -s phaseF_5a 'bash /root/autodl-tmp/FPO++/extensions/run_phaseF_track5a_il_ablation.sh 2>&1 | tee /root/autodl-tmp/FPO++/phaseF_track5a.log'
# =============================================================================
set -euo pipefail

SEED="${SEED:-3}"
STEPS="${STEPS:-6000}"
BATCH_SIZE="${BATCH_SIZE:-512}"
EVAL_EPS="${EVAL_EPS:-50}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
TIMEOUT_PER_RUN="${TIMEOUT_PER_RUN:-2400}" # 40 min max per 6k model (~12-18 min expected)

ROOT_DIR="/root/autodl-tmp/FPO++"
MANIP_DIR="${ROOT_DIR}/fpo-control/manipulation_experiments"
EXT_DIR="${ROOT_DIR}/extensions"
OUT_ROOT="${ROOT_DIR}/storage/runs/track5a_il_ablation"
GPU_CSV="${ROOT_DIR}/phaseF_track5a_gpu.csv"

mkdir -p "${OUT_ROOT}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  if [[ -n "${GPU_MON_PID}" ]]; then
    kill "${GPU_MON_PID}" 2>/dev/null || true
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Phase F Track 5A exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  python - "${OUT_ROOT}" << 'PYEOF' || true
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = []
for p in sorted(root.glob("*/track5a_run_summary.json")):
    d = json.loads(p.read_text())
    ev6 = d["eval_history"][-1] if d["eval_history"] else {}
    z_sr = f"{ev6['zero']['success_rate']*100:.1f}%" if "zero" in ev6 else "prof"
    r_sr = f"{ev6['random']['success_rate']*100:.1f}%" if "random" in ev6 else "prof"
    rows.append((d["run_name"], d["params"]["total_params"]/1e6, d["params"]["film_params"]/1e6, d["peak_vram_gb"], d["mean_step_ms"], d["ode_10step_b1_latency_ms"], z_sr, r_sr))
print("\n=== Track 5A Completed Runs Summary ===")
print(f"{'Run':24s} | {'Params':>7s} | {'FiLM':>6s} | {'VRAM':>6s} | {'StepMs':>7s} | {'ODEms':>6s} | {'ZeroSR':>7s} | {'RandSR':>7s}")
print("-" * 92)
for r in rows:
    print(f"{r[0]:24s} | {r[1]:6.1f}M | {r[2]:5.1f}M | {r[3]:5.2f}G | {r[4]:7.1f} | {r[5]:6.2f} | {r[6]:>7s} | {r[7]:>7s}")
PYEOF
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

source "${ROOT_DIR}/activate.sh"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export FPO_MANIP_DIR="${MANIP_DIR}"
export PYTHONPATH="${MANIP_DIR}:${EXT_DIR}:${PYTHONPATH:-}"
export HF_HOME="${ROOT_DIR}/.cache/huggingface"
export HF_HUB_ENABLE_HF_TRANSFER=0
# Use hf-mirror if direct huggingface.co is unreachable on AutoDL China nodes
if [[ -z "${HF_ENDPOINT:-}" ]]; then
  if ! curl -sI --connect-timeout 5 https://huggingface.co >/dev/null 2>&1; then
    echo "[HF Mirror] huggingface.co unreachable -> using HF_ENDPOINT=https://hf-mirror.com"
    export HF_ENDPOINT="https://hf-mirror.com"
  fi
fi
export WANDB_MODE=offline
cd "${MANIP_DIR}"

df -h /root/autodl-tmp
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,nounits -l 5 > "${GPU_CSV}" 2>/dev/null &
GPU_MON_PID=$!

run_one() {
  local name="$1"
  shift
  local rdir="${OUT_ROOT}/${name}"
  if [[ -f "${rdir}/track5a_run_summary.json" ]]; then
    echo "[SKIP] ${name} already completed (${rdir}/track5a_run_summary.json exists)."
    return 0
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Track 5A Run: ${name}"
  echo "============================================================"
  timeout "${TIMEOUT_PER_RUN}" python "${EXT_DIR}/pretrain_flow_bc_ext.py" \
    --run_name "${name}" \
    --dataset ankile/robomimic-mh-can-image \
    --eval_env Can \
    --image_observation_keys robot0_eye_in_hand_image \
    --steps "${STEPS}" \
    --batch_size "${BATCH_SIZE}" \
    --eval_num_envs 15 \
    --eval_num_episodes "${EVAL_EPS}" \
    --seed "${SEED}" \
    --output_dir "${rdir}" \
    "$@"
}

# 1. Official baseline MLP + u + geo_aug (saves step_1000 & step_6000 for Track 5B!)
run_one "can_mlp_u_aug" \
  --network_architecture mlp --mlp_dims 1024 1024 1024 \
  --flow_network_output_param u --cfm_loss_mode u \
  --enable_geometric_augmentations True \
  --eval_steps 1000 3000 6000 --save_steps 1000 6000

# 2. Clean-action x0 parameterization (tests 1/tau numerical amplification near tau->0)
run_one "can_mlp_x0_aug" \
  --network_architecture mlp --mlp_dims 1024 1024 1024 \
  --flow_network_output_param x0 --cfm_loss_mode x0 \
  --enable_geometric_augmentations True \
  --eval_steps 1000 3000 6000 --save_steps 6000

# 3. DDPM-style noise prediction target (eps)
run_one "can_mlp_eps_aug" \
  --network_architecture mlp --mlp_dims 1024 1024 1024 \
  --flow_network_output_param u --cfm_loss_mode eps \
  --enable_geometric_augmentations True \
  --eval_steps 1000 3000 6000 --save_steps 6000

# 4. Geometric augmentation ablation (geo_aug=False)
run_one "can_mlp_u_noaug" \
  --network_architecture mlp --mlp_dims 1024 1024 1024 \
  --flow_network_output_param u --cfm_loss_mode u \
  --enable_geometric_augmentations False \
  --eval_steps 1000 3000 6000 --save_steps 6000

# 5. Residual MLP architecture
run_one "can_resmlp_u_aug" \
  --network_architecture residual_mlp --mlp_dims 1024 1024 1024 \
  --flow_network_output_param u --cfm_loss_mode u \
  --enable_geometric_augmentations True \
  --eval_steps 1000 3000 6000 --save_steps 6000

# 6. Compact 1D Temporal Conv U-Net [128, 256, 512] (~76M params)
run_one "can_unet_128_u_aug" \
  --network_architecture unet --down_dims 128 256 512 \
  --flow_network_output_param u --cfm_loss_mode u \
  --enable_geometric_augmentations True \
  --eval_steps 1000 3000 6000 --save_steps 6000

# 7. Default 1D Temporal Conv U-Net [256, 512, 1024] (~153M params) — 50-step throughput/VRAM/FiLM audit
run_one "can_unet_256_profile" \
  --network_architecture unet --down_dims 256 512 1024 \
  --flow_network_output_param u --cfm_loss_mode u \
  --enable_geometric_augmentations True \
  --profile_only_steps 50

echo "[$(date '+%F %T')] Phase F Track 5A completed cleanly!"
