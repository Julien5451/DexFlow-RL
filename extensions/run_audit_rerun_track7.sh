#!/usr/bin/env bash
# =============================================================================
# Audit Remediation Round 2 — Rerun 4: Track 7 Step 3 (`TwoArmBoxCleanup`)
#
# Resolves Module 7 audit findings without overwriting historical results:
#   - Clean noiseless, zero-delay `observation.privileged_{tactile,torque}` fed
#     to `TwoStreamTactileCritic` (stripped cleanly from all actor inputs).
#   - `flag == 0` empty tactile slots masked strictly to `0.0` (no noise/bias leakage).
#   - True bias-free counterfactual blackout (`tac_proj_{0,1}` bypassed completely).
#   - Official `TwoArmBoxCleanup` FPO++ defaults (`lr_actor=1e-5`, `lr_adapter=3e-5`,
#     `clip_coef=0.01`, `gamma=0.995`, `max_grad_norm=1.0`, `critic_warmup_iters=2`,
#     `lr_warmup_steps=5`), DDP-safe skipped actor forward during critic warmup,
#     preserved `next_done` boundaries, and fixed `chunk_done[1:]` invalid mask.
#   - Arm D distillation with explicit `EMAModel(decay=0.995, use_ema_warmup=False)`,
#     per-sample GPU aug, and balanced mixed dataset (100 nominal + 140 DR zero + 60 DR sigma=0.25).
#   - Unified 8-scenario x 9-policy eval split into 2 resumable 4-scenario halves.
#
# Modes (MODE=...):
#   smoke   : 2-iter Arm C check (1 critic warmup + 1 active actor update, ~15 min)
#   rl_arms : Full 15-iter (720k) Arm A, Arm B, and Arm C (~4-5 h)
#   distill : Arm D Stage 1 (300 mixed eps) + Stage 2 (D1 & D2, ~25-35 min)
#   eval    : 2-part resumable 8-scenario x 9-policy unified eval + merge (~60-75 min)
#   all     : rl_arms -> distill -> eval seamlessly with [SKIP] resume
#
# NEVER sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
# Outputs: /root/autodl-tmp/FPO++/storage/runs/track7_visuotactile_audit_clean/
# =============================================================================
set -euo pipefail

MODE="${MODE:-smoke}"
SEED="${SEED:-0}"
RL_STEPS="${RL_STEPS:-720000}"  # 15 iters = 2 critic warmup + 13 actor update iters
EVAL_EPS="${EVAL_EPS:-50}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
TIMEOUT_PER_ARM="${TIMEOUT_PER_ARM:-10800}"

ROOT_DIR="/root/autodl-tmp/FPO++"
MANIP_DIR="${ROOT_DIR}/fpo-control/manipulation_experiments"
EXT_DIR="${ROOT_DIR}/extensions"
RUN_ROOT="${ROOT_DIR}/storage/runs/track7_visuotactile_audit_clean"
BASE_CKPT="${ROOT_DIR}/saved_policies/boxcleanup_fpo++_960k"
GPU_CSV="${ROOT_DIR}/audit_rerun_track7_${MODE}_gpu.csv"
mkdir -p "${RUN_ROOT}"

GPU_MON_PID=""
cleanup_and_shutdown() {
  local rc=$?
  if [[ -n "${GPU_MON_PID}" ]]; then
    kill "${GPU_MON_PID}" 2>/dev/null || true
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Audit Rerun Track 7 (MODE=${MODE}) exiting with code ${rc}"
  if [[ -f "${GPU_CSV}" ]]; then
    awk -F',' 'NR>1 {if($1+0>maxm) maxm=$1+0; if($2+0>maxu) maxu=$2+0} END {printf "Peak GPU VRAM: %d MiB | Peak GPU Util: %d%%\n", maxm, maxu}' "${GPU_CSV}" || true
  fi
  if [[ -f "${RUN_ROOT}/eval_unified/track7_eval_summary.md" ]]; then
    cat "${RUN_ROOT}/eval_unified/track7_eval_summary.md"
  fi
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
source "${ROOT_DIR}/activate.sh"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export FPO_MANIP_DIR="${MANIP_DIR}"
export PYTHONPATH="${MANIP_DIR}:${EXT_DIR}:${PYTHONPATH:-}"
export WANDB_MODE=offline
cd "${MANIP_DIR}"

if [[ ! -f "${BASE_CKPT}/policy/model.safetensors" ]]; then
  echo "ERROR: Base policy not found at ${BASE_CKPT}/policy/model.safetensors"
  echo "  Please upload saved_policies/boxcleanup_fpo++_960k from local WSL2 before running."
  exit 1
fi

nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,nounits -l 5 > "${GPU_CSV}" 2>/dev/null &
GPU_MON_PID=$!

run_rl_arm() {
  local arm="$1"
  local dir_name="$2"
  local steps="$3"
  local warmup_iters="${4:-2}"
  local out_dir="${RUN_ROOT}/${dir_name}"
  local target_iters=$(( steps / 48000 ))
  if [[ -f "${out_dir}/checkpoints/latest/policy/model.safetensors" && "${MODE}" != "smoke" ]]; then
    local lines
    lines=$(wc -l < "${out_dir}/aspo_diag.jsonl" 2>/dev/null || echo 0)
    if [[ "${lines}" -ge "${target_iters}" ]]; then
      echo "[SKIP] ${arm} already completed (${lines}/${target_iters} iters)."
      return 0
    fi
  fi
  echo "============================================================"
  echo "[$(date '+%F %T')] Launching Clean RL Arm: ${arm} (${steps} steps, warmup=${warmup_iters})"
  echo "============================================================"
  timeout "${TIMEOUT_PER_ARM}" torchrun --nproc_per_node=1 "${EXT_DIR}/finetune_visuotactile_rl.py" \
    --arm "${arm}" \
    --base_policy_local_path "${BASE_CKPT}" \
    --load_ema False \
    --task TwoArmBoxCleanup \
    --output_dir "${out_dir}" \
    --num_envs 15 \
    --data_collection_steps 3200 \
    --total_timesteps "${steps}" \
    --discount 0.995 \
    --gae_lambda 0.95 \
    --num_minibatches 24 \
    --gradient_accumulation_steps 3 \
    --learning_rate_actor 1e-5 \
    --learning_rate_adapter 3e-5 \
    --learning_rate_critic 3e-4 \
    --critic_warmup_iters "${warmup_iters}" \
    --lr_warmup_steps 5 \
    --clip_coef 0.01 \
    --max_grad_norm 1.0 \
    --eval_freq 5 \
    --eval_episodes 30 \
    --save_freq 5 \
    --seed "${SEED}" \
    --distributed True

  local done_lines
  done_lines=$(wc -l < "${out_dir}/aspo_diag.jsonl" 2>/dev/null || echo 0)
  if [[ "${done_lines}" -lt "${target_iters}" ]]; then
    echo "ERROR: ${arm} ended with ${done_lines}/${target_iters} diag lines!"
    return 1
  fi
}

if [[ "${MODE}" == "smoke" ]]; then
  # 2 iters: iter 1 = critic warmup (checks DDP safety), iter 2 = active actor+adapter update
  run_rl_arm "C_visuotactile_dr" "smoke_armC_2iter_clean" 96000 1
  echo "[$(date '+%F %T')] Track 7 Clean 2-Iter Smoke PASSED!"
  cat "${RUN_ROOT}/smoke_armC_2iter_clean/aspo_diag.jsonl"
  exit 0
fi

if [[ "${MODE}" == "rl_arms" || "${MODE}" == "all" ]]; then
  run_rl_arm "A_vision_dr"       "armA_vision_dr"       "${RL_STEPS}" 2
  run_rl_arm "B_asym_critic"     "armB_asym_critic"     "${RL_STEPS}" 2
  run_rl_arm "C_visuotactile_dr" "armC_visuotactile_dr" "${RL_STEPS}" 2
fi

if [[ "${MODE}" == "distill" || "${MODE}" == "all" ]]; then
  DISTILL_OUT="${RUN_ROOT}/armD_distill"
  if [[ -f "${DISTILL_OUT}/armD_distill_summary.json" ]]; then
    echo "[SKIP] Arm D clean distillation already completed."
  else
    TEACHER_CKPT="${RUN_ROOT}/armC_visuotactile_dr/checkpoints/best"
    if [[ ! -f "${TEACHER_CKPT}/policy/model.safetensors" ]]; then
      TEACHER_CKPT="${RUN_ROOT}/armC_visuotactile_dr/checkpoints/latest"
    fi
    [[ -f "${TEACHER_CKPT}/policy/model.safetensors" ]] || { echo "ERROR: Missing Arm C teacher at ${TEACHER_CKPT}"; exit 1; }
    echo "============================================================"
    echo "[$(date '+%F %T')] Launching Arm D Clean Distillation (Teacher=${TEACHER_CKPT})"
    echo "  Mixed dataset: 100 nominal + 140 DR-zero + 60 DR-sigma0.25 = 300 episodes"
    echo "============================================================"
    timeout 7200 python "${EXT_DIR}/distill_visuotactile_to_student.py" \
      --teacher_checkpoint "${TEACHER_CKPT}" \
      --student_init_checkpoint "${BASE_CKPT}" \
      --output_dir "${DISTILL_OUT}" \
      --collect_num_envs 12 \
      --target_nominal_episodes 100 \
      --target_zero_episodes 140 \
      --target_sigma_episodes 60 \
      --train_steps 3000 \
      --batch_size 256 \
      --seed "${SEED}"
    [[ -f "${DISTILL_OUT}/armD_distill_summary.json" ]] || { echo "ERROR: Missing armD_distill_summary.json"; exit 1; }
  fi
fi

if [[ "${MODE}" == "eval" || "${MODE}" == "all" ]]; then
  P1_DIR="${RUN_ROOT}/eval_unified_part1"
  P2_DIR="${RUN_ROOT}/eval_unified_part2"
  MERGED_DIR="${RUN_ROOT}/eval_unified"
  mkdir -p "${MERGED_DIR}"

  if [[ -f "${P1_DIR}/track7_eval_summary.md" ]]; then
    echo "[SKIP] eval_unified_part1 already completed."
  else
    echo "============================================================"
    echo "[$(date '+%F %T')] Unified Eval Part 1/2 (4 scenarios, ${EVAL_EPS} eps/arm)"
    echo "============================================================"
    timeout 7200 python "${EXT_DIR}/eval_visuotactile.py" \
      --run_root "${RUN_ROOT}" \
      --nominal_ckpt "${BASE_CKPT}" \
      --output_dir "${P1_DIR}" \
      --num_episodes "${EVAL_EPS}" \
      --num_envs 10 \
      --seed "${SEED}" \
      --scenarios nominal occlude_agentview_24px occlude_wrist0_24px high_mass_5.0x
    [[ -f "${P1_DIR}/track7_eval_summary.md" ]] || { echo "ERROR: Missing part1 eval summary"; exit 1; }
  fi

  if [[ -f "${P2_DIR}/track7_eval_summary.md" ]]; then
    echo "[SKIP] eval_unified_part2 already completed."
  else
    echo "============================================================"
    echo "[$(date '+%F %T')] Unified Eval Part 2/2 (4 scenarios, ${EVAL_EPS} eps/arm)"
    echo "============================================================"
    timeout 7200 python "${EXT_DIR}/eval_visuotactile.py" \
      --run_root "${RUN_ROOT}" \
      --nominal_ckpt "${BASE_CKPT}" \
      --output_dir "${P2_DIR}" \
      --num_episodes "${EVAL_EPS}" \
      --num_envs 10 \
      --seed "${SEED}" \
      --scenarios low_friction_0.2x slip_heavy_f0.2_m3.0 compound_occlude_slip sensor_noise_drift_delay_slip
    [[ -f "${P2_DIR}/track7_eval_summary.md" ]] || { echo "ERROR: Missing part2 eval summary"; exit 1; }
  fi

  python - "${P1_DIR}/track7_eval_results.json" "${P2_DIR}/track7_eval_results.json" "${MERGED_DIR}" <<'PYEOF'
import csv, json, sys
from pathlib import Path

p1, p2, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rows = json.loads(p1.read_text(encoding="utf-8")) + json.loads(p2.read_text(encoding="utf-8"))
(out_dir / "track7_eval_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
if rows:
    with open(out_dir / "track7_eval_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

scens, pols, seen_s, seen_p = [], [], set(), set()
lookup = {}
for r in rows:
    if r["scenario"] not in seen_s:
        seen_s.add(r["scenario"]); scens.append(r["scenario"])
    if r["policy"] not in seen_p:
        seen_p.add(r["policy"]); pols.append(r["policy"])
    lookup[(r["scenario"], r["policy"])] = r

md = ["# Track 7 Audit-Clean — Merged 8-Scenario x 9-Policy Evaluation", ""]
md.append("| Scenario | " + " | ".join(pols) + " |")
md.append("|---|" + "|".join(["---:"] * len(pols)) + "|")
for sc in scens:
    md.append(f"| `{sc}` | " + " | ".join(f"{lookup[(sc, pl)]['success_rate']*100:.1f}%" if (sc, pl) in lookup else "-" for pl in pols) + " |")
stress = [s for s in scens if s != "nominal"]
md.extend(["", "## Mean Across 7 Stress Scenarios"])
for pl in pols:
    vals = [lookup[(sc, pl)]["success_rate"] for sc in stress if (sc, pl) in lookup]
    if vals:
        md.append(f"- `{pl}`: **{sum(vals)/len(vals)*100:.1f}%**")
(out_dir / "track7_eval_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print(f"Merged {len(rows)} rows into {out_dir}")
PYEOF
fi

echo "[$(date '+%F %T')] Audit Rerun Track 7 (MODE=${MODE}) completed cleanly!"
