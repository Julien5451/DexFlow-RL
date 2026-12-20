#!/usr/bin/env python
"""
Track 7 (Phase H) — Unified 5-Arm + Counterfactual Tactile Blackout + H=8 Closed-Loop
+ Contact Dynamics Evaluator (`TwoArmBoxCleanup`).

Evaluates across the canonical 8-scenario contact-rich & occlusion stress suite (50 eps/cell):
  - Nominal_FPO++_960k (Reference baseline before Track 7 DR)
  - ArmA_VisionDR      (Vision-Only DR FPO++)
  - ArmB_AsymCritic    (Asymmetric Tactile Critic FPO++, Vision-Only Actor)
  - ArmC_VisuoTactile  (Full Visuo-Tactile FPO++ Teacher)
  - ArmC_TactileBlackout (Causal Probe: Arm C with tactile & torque forced to ZERO!)
  - ArmD1_VisionStudent_H16 & _H8 (Distilled Vision-Only Student)
  - ArmD2_TorqueStudent_H16 & _H8 (Distilled Vision + Noisy Joint-Torque Student)

Reports SR +/- SE, AvgLen, Action Jerk, Bimanual Force-Closure Symmetry, Both-Hands Contact %,
Mean Slip Ratio, Exploration Breakthrough (Arm D1 - Arm A), Causal Blackout Drop (Arm C - Blackout),
and Sensor Downgrade Retention Ratio (Arm D2 / Arm C).
"""

from __future__ import annotations

import copy
import csv
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import tyro

EXT_DIR = str(Path(__file__).resolve().parent)
if EXT_DIR not in sys.path:
    sys.path.insert(0, EXT_DIR)

REPO_MANIP_DIR = os.environ.get(
    "FPO_MANIP_DIR",
    str(Path(__file__).resolve().parent.parent / "fpo-control" / "manipulation_experiments"),
)
if REPO_MANIP_DIR not in sys.path:
    sys.path.insert(0, REPO_MANIP_DIR)

from tactile_env import (
    TactileSim2RealSpec,
    build_track7_eval_specs,
    create_tactile_vectorized_env,
)
from tactile_policy import VisuoTactileFlowMatchingModel, load_visuotactile_policy

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)


@torch.no_grad()
def evaluate_policy_on_env(
    policy,
    env,
    num_episodes: int,
    n_action_steps: int,
    zero_sampling: bool = True,
    force_blackout: bool = False,
) -> Dict[str, Any]:
    policy.eval()
    policy.config.n_action_steps = int(n_action_steps)
    is_vt = isinstance(policy.model, VisuoTactileFlowMatchingModel)
    if is_vt:
        policy.model.force_blackout = bool(force_blackout)

    num_envs = env.num_envs
    obs, _ = env.reset()
    queues = [deque() for _ in range(num_envs)]
    ep_steps = [0] * num_envs
    ep_acts = [[] for _ in range(num_envs)]
    ep_cmetrics = [[] for _ in range(num_envs)]

    succs, lens, jerks = [], [], []
    lift_fn_totals, lift_sym_vals, lift_both_vals, lift_slip_vals, lift_qfrc_vals = [], [], [], [], []
    t0 = time.perf_counter()

    while len(succs) < num_episodes:
        need = [i for i in range(num_envs) if len(queues[i]) == 0]
        if need:
            sub = {}
            for k, v in obs.items():
                if k in ("observation.contact_metrics", "observation.privileged_tactile", "observation.privileged_torque"):
                    continue
                if (not is_vt) and k in ("observation.tactile", "observation.torque"):
                    continue
                sub[k] = v[need]
            chunks, _ = policy.predict_action_chunk(sub, zero_sampling=zero_sampling, sde_sampling=False)
            for li, eid in enumerate(need):
                queues[eid].extend(chunks[li, :n_action_steps, :])

        action = torch.stack([queues[i].popleft() for i in range(num_envs)], dim=0)
        act_np = action.detach().cpu().numpy()
        cm_np = obs["observation.contact_metrics"].detach().cpu().numpy() if "observation.contact_metrics" in obs else None

        for i in range(num_envs):
            ep_acts[i].append(act_np[i])
            if cm_np is not None:
                ep_cmetrics[i].append(cm_np[i])

        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated | truncated
        for i in range(num_envs):
            ep_steps[i] += 1
            if bool(done[i].item()):
                queues[i].clear()
                if len(succs) < num_episodes:
                    succs.append(1 if float(reward[i].item()) == 1.0 else 0)
                    lens.append(ep_steps[i])
                    a_arr = np.asarray(ep_acts[i], dtype=np.float32)
                    if a_arr.shape[0] >= 3:
                        d2 = np.diff(a_arr, n=2, axis=0)
                        jerks.append(float(np.linalg.norm(d2, axis=1).mean()))
                    if ep_cmetrics[i]:
                        cm = np.asarray(ep_cmetrics[i], dtype=np.float32)  # (T, 6): [fn_R, fn_L, slots, both, slip, qfrc]
                        T = cm.shape[0]
                        lift = cm[int(0.60 * T) :]  # Lift phase (last 40%)
                        fn_r, fn_l = lift[:, 0], lift[:, 1]
                        tot = fn_r + fn_l
                        lift_fn_totals.append(float(tot.mean()))
                        lift_both_vals.append(float(lift[:, 3].mean()))
                        lift_qfrc_vals.append(float(lift[:, 5].mean()))
                        any_c = tot > 1e-2
                        if any_c.any():
                            sym = 1.0 - np.abs(fn_r[any_c] - fn_l[any_c]) / (tot[any_c] + 1e-6)
                            lift_sym_vals.append(float(sym.mean()))
                        sl_valid = lift[:, 4] >= 0.0
                        if sl_valid.any():
                            lift_slip_vals.append(float(lift[sl_valid, 4].mean()))
                ep_steps[i] = 0
                ep_acts[i] = []
                ep_cmetrics[i] = []

    if is_vt:
        policy.model.force_blackout = False

    sr = float(np.mean(succs))
    se = float(np.sqrt(sr * (1.0 - sr) / max(1, len(succs))))
    return {
        "episodes": len(succs),
        "successes": int(sum(succs)),
        "success_rate": round(sr, 4),
        "success_rate_se": round(se, 4),
        "avg_len": round(float(np.mean(lens)), 1),
        "action_jerk": round(float(np.mean(jerks)) if jerks else 0.0, 4),
        "lift_total_fn": round(float(np.mean(lift_fn_totals)) if lift_fn_totals else 0.0, 2),
        "lift_both_hands_pct": round(float(np.mean(lift_both_vals) * 100.0) if lift_both_vals else 0.0, 1),
        "lift_force_symmetry": round(float(np.mean(lift_sym_vals)) if lift_sym_vals else 0.0, 3),
        "lift_slip_ratio": round(float(np.mean(lift_slip_vals)) if lift_slip_vals else 0.0, 3),
        "lift_qfrc_abs": round(float(np.mean(lift_qfrc_vals)) if lift_qfrc_vals else 0.0, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


@dataclass
class EvalTrack7Config:
    run_root: str = "/root/autodl-tmp/FPO++/storage/runs/track7_visuotactile_rl"
    nominal_ckpt: str = "/root/autodl-tmp/FPO++/saved_policies/boxcleanup_fpo++_960k"
    output_dir: str = "/root/autodl-tmp/FPO++/storage/runs/track7_visuotactile_rl/eval_unified"
    scenarios: Optional[List[str]] = None  # Optional subset of scenario names to run
    num_episodes: int = 50
    num_envs: int = 10
    seed: int = 0
    device: str = "cuda"


def main(cfg: EvalTrack7Config):
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_root = Path(cfg.run_root)

    # Candidate policy registry: (label, ckpt_path, horizon, force_blackout)
    def _pick_ckpt(base: Path) -> Optional[Path]:
        for sub in ("checkpoints/best", "checkpoints/latest", ""):
            p = base / sub if sub else base
            if (p / "policy" / "model.safetensors").exists():
                return p
        return None

    arm_specs_raw = [
        ("Nominal_FPO++_960k", Path(cfg.nominal_ckpt), 16, False),
        ("ArmA_VisionDR", _pick_ckpt(run_root / "armA_vision_dr"), 16, False),
        ("ArmB_AsymCritic", _pick_ckpt(run_root / "armB_asym_critic"), 16, False),
        ("ArmC_VisuoTactile", _pick_ckpt(run_root / "armC_visuotactile_dr"), 16, False),
        ("ArmC_TactileBlackout", _pick_ckpt(run_root / "armC_visuotactile_dr"), 16, True),
        ("ArmD1_VisionStudent_H16", _pick_ckpt(run_root / "armD_distill/students/ArmD1_VisionOnly_Student"), 16, False),
        ("ArmD1_VisionStudent_H8", _pick_ckpt(run_root / "armD_distill/students/ArmD1_VisionOnly_Student"), 8, False),
        ("ArmD2_TorqueStudent_H16", _pick_ckpt(run_root / "armD_distill/students/ArmD2_VisionTorque_Student"), 16, False),
        ("ArmD2_TorqueStudent_H8", _pick_ckpt(run_root / "armD_distill/students/ArmD2_VisionTorque_Student"), 8, False),
    ]
    active_arms = [(lbl, p, h, blk) for (lbl, p, h, blk) in arm_specs_raw if p is not None and (p / "policy").exists()]
    logger.info(f"[Track 7 Eval] Found {len(active_arms)} active policies to evaluate: {[a[0] for a in active_arms]}")

    expected_image_keys = ["agentview_image", "robot0_eye_in_hand_image", "robot1_eye_in_hand_image"]
    eval_specs = build_track7_eval_specs(emit_contact_metrics=True)
    if cfg.scenarios:
        wanted = set(cfg.scenarios)
        eval_specs = [s for s in eval_specs if s.name in wanted]
        logger.info(f"[Track 7 Eval] Filtered to {len(eval_specs)} scenarios: {[s.name for s in eval_specs]}")

    # Pre-load policies by unique checkpoint path to avoid repeated disk I/O
    loaded_cache: Dict[str, Any] = {}
    all_rows: List[Dict[str, Any]] = []

    for spec in eval_specs:
        logger.info("=" * 84)
        logger.info(f"[Track 7 Eval] Scenario: {spec.name} ({cfg.num_episodes} eps/arm)")
        logger.info("=" * 84)
        env = create_tactile_vectorized_env(
            env_name="TwoArmBoxCleanup",
            num_envs=cfg.num_envs,
            spec=spec,
            device=cfg.device,
            camera_size=84,
            expected_image_keys=expected_image_keys,
            rng_seed=cfg.seed + 500,
        )
        try:
            for lbl, ckpt_p, horizon, blk in active_arms:
                key_str = str(ckpt_p)
                if key_str not in loaded_cache:
                    loaded_cache[key_str] = load_visuotactile_policy(ckpt_p, device=cfg.device, load_ema=False)
                pol = loaded_cache[key_str]
                res = evaluate_policy_on_env(
                    policy=pol,
                    env=env,
                    num_episodes=cfg.num_episodes,
                    n_action_steps=horizon,
                    zero_sampling=True,
                    force_blackout=blk,
                )
                row = {"scenario": spec.name, "policy": lbl, "horizon": horizon, "blackout": blk, **res}
                all_rows.append(row)
                logger.info(
                    f"  [{spec.name:28s} | {lbl:25s}] SR={res['success_rate']*100:5.1f}% +/- {res['success_rate_se']*100:4.1f}% "
                    f"| Len={res['avg_len']:5.1f} | Jerk={res['action_jerk']:.3f} | "
                    f"LiftFn={res['lift_total_fn']:5.1f}N | Both={res['lift_both_hands_pct']:4.1f}% | "
                    f"Sym={res['lift_force_symmetry']:.3f} | Slip={res['lift_slip_ratio']:.3f}"
                )
        finally:
            env.close()
        # Incremental checkpoint save after every scenario so progress is never lost
        (out_dir / "track7_eval_results.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    # Save JSON, CSV, and structured Markdown summary
    (out_dir / "track7_eval_results.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    if all_rows:
        with open(out_dir / "track7_eval_results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)

    # Build summary Markdown matrix + headline metrics
    pol_order = [a[0] for a in active_arms]
    scen_order = [s.name for s in eval_specs]
    lookup = {(r["scenario"], r["policy"]): r for r in all_rows}

    md = ["# Track 7 (Phase H) — Unified 5-Arm Visuo-Tactile & Cross-Modal Distillation Evaluation", ""]
    header = "| Scenario | " + " | ".join(pol_order) + " |"
    sep = "|---|" + "|".join(["---:"] * len(pol_order)) + "|"
    md.extend([header, sep])
    for sc in scen_order:
        cells = []
        for pl in pol_order:
            r = lookup.get((sc, pl))
            cells.append(f"{r['success_rate']*100:.1f}%" if r else "-")
        md.append(f"| `{sc}` | " + " | ".join(cells) + " |")

    # Aggregate mean across stress scenarios (excluding nominal)
    stress_scens = [s for s in scen_order if s != "nominal"]
    mean_stress = {}
    for pl in pol_order:
        vals = [lookup[(sc, pl)]["success_rate"] for sc in stress_scens if (sc, pl) in lookup]
        if vals:
            mean_stress[pl] = float(np.mean(vals))

    md.append("")
    md.append("## Headline Derived Metrics (Mean Across 7 Stress Scenarios)")
    for pl in pol_order:
        if pl in mean_stress:
            md.append(f"- `{pl}`: **{mean_stress[pl]*100:.1f}%** mean stress SR")
    if "ArmC_VisuoTactile" in mean_stress and "ArmC_TactileBlackout" in mean_stress:
        drop = (mean_stress["ArmC_VisuoTactile"] - mean_stress["ArmC_TactileBlackout"]) * 100.0
        md.append(f"- **Tactile Causal Drop (`Arm C - Arm C_Blackout`)**: **`{drop:+.1f}%`**")
    if "ArmD1_VisionStudent_H16" in mean_stress and "ArmA_VisionDR" in mean_stress:
        gain = (mean_stress["ArmD1_VisionStudent_H16"] - mean_stress["ArmA_VisionDR"]) * 100.0
        md.append(f"- **Exploration Breakthrough (`Arm D1 H16 - Arm A`)**: **`{gain:+.1f}%`**")
    if "ArmD2_TorqueStudent_H16" in mean_stress and "ArmC_VisuoTactile" in mean_stress:
        ret = mean_stress["ArmD2_TorqueStudent_H16"] / max(mean_stress["ArmC_VisuoTactile"], 1e-6) * 100.0
        md.append(f"- **Sensor Downgrade Retention Ratio (`Arm D2 H16 / Arm C`)**: **`{ret:.1f}%`**")
    if "ArmD2_TorqueStudent_H8" in mean_stress and "ArmC_VisuoTactile" in mean_stress:
        ret8 = mean_stress["ArmD2_TorqueStudent_H8"] / max(mean_stress["ArmC_VisuoTactile"], 1e-6) * 100.0
        md.append(f"- **Sensor Downgrade Retention Ratio (`Arm D2 H8 / Arm C`)**: **`{ret8:.1f}%`**")

    (out_dir / "track7_eval_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.info("\n" + "\n".join(md))


if __name__ == "__main__":
    cfg = tyro.cli(EvalTrack7Config, config=(tyro.conf.FlagConversionOff,))
    main(cfg)
