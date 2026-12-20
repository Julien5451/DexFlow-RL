#!/usr/bin/env python
"""
P0 Experiment 1 — Multi-Seed Unified Evaluator for Independent Tactile vs. Joint-Torque Ablation.

Evaluates all completed seeds of `{B0_vis_only, BT_tactile_only, BQ_torque_only, BTQ_tactile_trq, B_shuffle}`
(plus optional `BTQ_clean30` nominal-anchor probe) across the canonical 8-scenario Track 7 suite,
testing BOTH `best_balanced` AND `latest` checkpoints to directly diagnose nominal regression!

Aggregates Mean ± Seed-SD across seeds and computes exact paired causal deltas:
  - Tactile gain:         BT - B0
  - Torque gain:          BQ - B0
  - Complementarity:      BTQ - max(BT, BQ)
  - Capacity/noise check: B_shuffle - B0
"""

from __future__ import annotations

import csv
import json
import logging
import multiprocessing as mp
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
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

from eval_visuotactile import evaluate_policy_on_env
from tactile_env import build_track7_eval_specs, create_tactile_vectorized_env
from tactile_policy import load_visuotactile_policy

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", force=True)
logger = logging.getLogger(__name__)


@dataclass
class EvalTactileAblationCfg:
    run_root: str = "/root/autodl-tmp/FPO++/storage/runs/p0_exp1_tactile_ablation"
    output_dir: str = "/root/autodl-tmp/FPO++/storage/runs/p0_exp1_tactile_ablation/eval_merged"
    arms: List[str] = field(
        default_factory=lambda: ["B0_vis_only", "BT_tactile_only", "BQ_torque_only", "BTQ_tactile_trq", "B_shuffle", "BTQ_clean30"]
    )
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    ckpt_tags: List[str] = field(default_factory=lambda: ["best_balanced", "latest"])
    scenarios: Optional[List[str]] = None
    num_episodes: int = 50
    num_envs: int = 10
    resume_existing: bool = True
    device: str = "cuda"
    eval_seed: int = 100


def aggregate_and_write_summary(rows: List[dict], out_dir: Path) -> None:
    """Group by (arm, ckpt_tag, scenario) across seeds and emit summary JSON + Markdown."""
    grouped: Dict[tuple, List[float]] = defaultdict(list)
    seeds_seen = defaultdict(set)
    for r in rows:
        k = (r["arm"], r["ckpt_tag"], r["scenario"])
        grouped[k].append(float(r["success_rate"]))
        seeds_seen[(r["arm"], r["ckpt_tag"])].add(int(r["seed"]))

    arms = list(dict.fromkeys(r["arm"] for r in rows))
    tags = list(dict.fromkeys(r["ckpt_tag"] for r in rows))
    scens = list(dict.fromkeys(r["scenario"] for r in rows))
    stress_scens = [s for s in scens if s != "nominal"]
    occ_scens = [s for s in ("occlude_agentview_24px", "occlude_wrist0_24px", "compound_occlude_slip", "sensor_noise_drift_delay_slip") if s in scens]

    agg_records = []
    md = ["# P0 Experiment 1 — Independent Tactile vs. Joint-Torque Critic Ablation (Fixed TwoStreamTactileCritic)", ""]
    for tag in tags:
        md.append(f"## Checkpoint Selection: `{tag}`")
        md.append("")
        md.append("| Arm (Seeds) | `nominal` | `occ_agentview` | `occ_wrist0` | `5x_mass` | `0.2x_fric` | `slip_heavy` | `occ+slip` | `noise+slip` | **All-7 Stress** | **4-Occ/Comp** |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        arm_stress_means: Dict[str, List[float]] = {}
        arm_nom_means: Dict[str, List[float]] = {}
        for arm in arms:
            sd_list = sorted(seeds_seen.get((arm, tag), set()))
            if not sd_list:
                continue
            def _fmt(sc: str) -> str:
                vs = grouped.get((arm, tag, sc), [])
                if not vs:
                    return "-"
                m = np.mean(vs) * 100.0
                if len(vs) > 1:
                    return f"{m:.1f}% ±{np.std(vs, ddof=1)*100:.1f}%"
                return f"{m:.1f}%"

            # Per-seed aggregate stress SR so seed SD is exact
            per_seed_stress, per_seed_occ, per_seed_nom = [], [], []
            for sd in sd_list:
                s_vals = [r["success_rate"] for r in rows if r["arm"] == arm and r["ckpt_tag"] == tag and r["seed"] == sd and r["scenario"] in stress_scens]
                o_vals = [r["success_rate"] for r in rows if r["arm"] == arm and r["ckpt_tag"] == tag and r["seed"] == sd and r["scenario"] in occ_scens]
                n_vals = [r["success_rate"] for r in rows if r["arm"] == arm and r["ckpt_tag"] == tag and r["seed"] == sd and r["scenario"] == "nominal"]
                if s_vals:
                    per_seed_stress.append(float(np.mean(s_vals)))
                if o_vals:
                    per_seed_occ.append(float(np.mean(o_vals)))
                if n_vals:
                    per_seed_nom.append(float(np.mean(n_vals)))

            arm_stress_means[arm] = per_seed_stress
            arm_nom_means[arm] = per_seed_nom

            def _fmt_vec(vs: List[float]) -> str:
                if not vs:
                    return "-"
                m = np.mean(vs) * 100.0
                return f"**{m:.1f}% ±{np.std(vs, ddof=1)*100:.1f}%**" if len(vs) > 1 else f"**{m:.1f}%**"

            cols = [
                _fmt("nominal"),
                _fmt("occlude_agentview_24px"),
                _fmt("occlude_wrist0_24px"),
                _fmt("high_mass_5.0x"),
                _fmt("low_friction_0.2x"),
                _fmt("slip_heavy_f0.2_m3.0"),
                _fmt("compound_occlude_slip"),
                _fmt("sensor_noise_drift_delay_slip"),
                _fmt_vec(per_seed_stress),
                _fmt_vec(per_seed_occ),
            ]
            md.append(f"| `{arm}` (n={len(sd_list)}) | " + " | ".join(cols) + " |")
            agg_records.append({
                "arm": arm,
                "ckpt_tag": tag,
                "n_seeds": len(sd_list),
                "nominal_mean": round(float(np.mean(per_seed_nom)), 4) if per_seed_nom else None,
                "nominal_sd": round(float(np.std(per_seed_nom, ddof=1)), 4) if len(per_seed_nom) > 1 else 0.0,
                "stress7_mean": round(float(np.mean(per_seed_stress)), 4) if per_seed_stress else None,
                "stress7_sd": round(float(np.std(per_seed_stress, ddof=1)), 4) if len(per_seed_stress) > 1 else 0.0,
                "occ4_mean": round(float(np.mean(per_seed_occ)), 4) if per_seed_occ else None,
                "occ4_sd": round(float(np.std(per_seed_occ, ddof=1)), 4) if len(per_seed_occ) > 1 else 0.0,
            })

        md.append("")
        # Causal decomposition summary
        if "B0_vis_only" in arm_stress_means and arm_stress_means["B0_vis_only"]:
            b0 = float(np.mean(arm_stress_means["B0_vis_only"])) * 100.0
            md.append("### Causal Decomposition (All-7 Stress Mean vs. `B0_vis_only`)")
            for k_arm, desc in (
                ("BT_tactile_only", "Pure Tactile Gain (`BT - B0`)"),
                ("BQ_torque_only", "Pure Torque Gain (`BQ - B0`)"),
                ("BTQ_tactile_trq", "Combined Tactile+Torque (`BTQ - B0`)"),
                ("B_shuffle", "Shuffle Capacity/Noise Control (`Shuffle - B0`)"),
                ("BTQ_clean30", "Nominal-Anchor Cure (`BTQ_clean30 - B0`)"),
            ):
                if k_arm in arm_stress_means and arm_stress_means[k_arm]:
                    val = float(np.mean(arm_stress_means[k_arm])) * 100.0
                    nom_v = float(np.mean(arm_nom_means.get(k_arm, [0.0]))) * 100.0
                    md.append(f"- **{desc}**: `{val - b0:+.1f}%` ({val:.1f}% vs {b0:.1f}%; nominal `{nom_v:.1f}%`)")
            md.append("")

    (out_dir / "tactile_ablation_agg.json").write_text(json.dumps(agg_records, indent=2), encoding="utf-8")
    (out_dir / "tactile_ablation_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main(cfg: EvalTactileAblationCfg) -> None:
    run_root = Path(cfg.run_root)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "tactile_ablation_eval.json"
    csv_path = out_dir / "tactile_ablation_eval.csv"

    # Discover available checkpoints: <run_root>/<arm>_s<seed>/checkpoints/<ckpt_tag>
    targets = []
    for arm in cfg.arms:
        for sd in cfg.seeds:
            for tag in cfg.ckpt_tags:
                ckpt_p = run_root / f"{arm}_s{sd}" / "checkpoints" / tag
                if (ckpt_p / "policy" / "model.safetensors").exists():
                    targets.append((arm, sd, tag, ckpt_p))
    logger.info(f"[P0 Exp 1 Eval] Discovered {len(targets)} checkpoints under {run_root}")
    if not targets:
        raise FileNotFoundError(f"No checkpoints found under {run_root}")

    eval_specs = build_track7_eval_specs(emit_contact_metrics=True)
    if cfg.scenarios:
        wanted = set(cfg.scenarios)
        eval_specs = [s for s in eval_specs if s.name in wanted]

    rows: List[dict] = []
    done = set()
    if cfg.resume_existing and json_path.exists():
        rows = json.loads(json_path.read_text(encoding="utf-8"))
        done = {(r["arm"], int(r["seed"]), r["ckpt_tag"], r["scenario"]) for r in rows}

    expected_image_keys = ["agentview_image", "robot0_eye_in_hand_image", "robot1_eye_in_hand_image"]
    pol_cache = {}

    for spec in eval_specs:
        pending = [t for t in targets if (t[0], t[1], t[2], spec.name) not in done]
        if not pending:
            logger.info(f"[SKIP] Scenario {spec.name} already complete.")
            continue
        logger.info("=" * 84)
        logger.info(f"[P0 Exp 1 Eval] Scenario: {spec.name} ({len(pending)} ckpts x {cfg.num_episodes} eps)")
        logger.info("=" * 84)
        env = create_tactile_vectorized_env(
            env_name="TwoArmBoxCleanup",
            num_envs=cfg.num_envs,
            spec=spec,
            device=cfg.device,
            camera_size=84,
            expected_image_keys=expected_image_keys,
            rng_seed=cfg.eval_seed + 500,
        )
        try:
            for arm, sd, tag, ckpt_p in pending:
                ckey = str(ckpt_p)
                if ckey not in pol_cache:
                    pol_cache[ckey] = load_visuotactile_policy(ckpt_p, device=cfg.device, load_ema=False)
                res = evaluate_policy_on_env(
                    policy=pol_cache[ckey],
                    env=env,
                    num_episodes=cfg.num_episodes,
                    n_action_steps=16,
                    zero_sampling=True,
                    force_blackout=False,
                )
                row = {"arm": arm, "seed": sd, "ckpt_tag": tag, "scenario": spec.name, **res}
                rows.append(row)
                done.add((arm, sd, tag, spec.name))
                logger.info(
                    f"  [{spec.name:28s} | {arm:16s} s{sd} ({tag:13s})] "
                    f"SR={res['success_rate']*100:5.1f}% ±{res['success_rate_se']*100:4.1f}% | Jerk={res['action_jerk']:.3f}"
                )
                json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        finally:
            env.close()

    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    aggregate_and_write_summary(rows, out_dir)
    logger.info(f"[P0 Exp 1 Eval] Complete! Summary written to {out_dir / 'tactile_ablation_summary.md'}")


if __name__ == "__main__":
    main(tyro.cli(EvalTactileAblationCfg, config=(tyro.conf.FlagConversionOff,)))
