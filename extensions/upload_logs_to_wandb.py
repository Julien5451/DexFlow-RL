#!/usr/bin/env python3
"""
Replay all remaining local training logs, evaluation tables, GPU telemetry, and SVG figures
into Weights & Biases (entity=${WANDB_ENTITY}, project=FPO++).

Covers:
  - Track 1 unified stitched diagnostics (0 -> 7.20M for FPO++ & Vanilla FPO, 0 -> 2.40M for ASPO + 200-ep table)
  - Track 2 (TwoArmBoxCleanup zero-shot robustness & horizon sweep)
  - Track 2B (Sim2Real DR fine-tuning curve iters 21..35 + 14-condition before/after table)
  - Track 3A & 3B (Chunk-level Q-critic 40/80-epoch curves + Best-of-N / low-temp scaling curves)
  - Track 4 (24-DoF Inspire Hand kinematics & synergy PCA summary)
  - Track 5A (Can IL 7 runs: 6k-step loss/grad_norm curves + eval_history)
  - Track 5B (Can BC-to-RL plasticity: early step_1000 vs late step_6000 RL curves)
  - Track 5C (TwoArmThreading RL->BC distillation curves + multi-axis eval table)
  - Track 6 (Isaac Lab 4 runs: 600/1000-iter locomotion & ASPO stiffness curves)
  - Supplementary Diagnostics (cross-track GPU utilization + supplementary SVGs & analysis doc)

Idempotent: checks existing runs by name and skips any already-finished run unless --force is passed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import wandb

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENTITY = os.environ.get("WANDB_ENTITY", "<your-wandb-entity>")
DEFAULT_PROJECT = "FPO++"


def load_jsonl(path: Path) -> List[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def svg_html(svg_path: Path) -> wandb.Html:
    content = svg_path.read_text(encoding="utf-8")
    return wandb.Html(f'<div style="background:#fff;padding:8px;">{content}</div>', inject=False)


def clean_metrics(d: Dict[str, Any], exclude: Iterable[str] = ()) -> Dict[str, float]:
    ex = set(exclude)
    out: Dict[str, float] = {}
    for k, v in d.items():
        if k in ex or v is None:
            continue
        if isinstance(v, bool):
            out[k] = float(int(v))
        elif isinstance(v, (int, float)):
            out[k] = float(v)
    return out


def make_table(rows: List[dict]) -> Optional[wandb.Table]:
    if not rows:
        return None
    cols = list(dict.fromkeys(k for r in rows for k in r.keys()))
    tbl = wandb.Table(columns=cols)
    for r in rows:
        row_vals = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, (dict, list)):
                v = json.dumps(v, ensure_ascii=False)
            row_vals.append(v)
        tbl.add_data(*row_vals)
    return tbl


class Uploader:
    def __init__(self, entity: str, project: str, force: bool = False):
        self.entity = entity
        self.project = project
        self.force = force
        api = wandb.Api()
        self.existing = {
            r.name: r.state for r in api.runs(f"{entity}/{project}")
        }

    def should_skip(self, name: str) -> bool:
        return (not self.force) and self.existing.get(name) == "finished"

    def run_once(
        self,
        name: str,
        group: str,
        config: Dict[str, Any],
        steps: List[Dict[str, Any]],
        step_key: Optional[str] = None,
        summary: Optional[Dict[str, Any]] = None,
        tables: Optional[Dict[str, List[dict]]] = None,
        svgs: Optional[Dict[str, Path]] = None,
        files: Optional[List[Path]] = None,
    ) -> None:
        if self.should_skip(name):
            print(f"[SKIP] {name} (already finished on W&B)")
            return

        run = wandb.init(
            entity=self.entity,
            project=self.project,
            name=name,
            group=group,
            job_type="log-replay",
            config=config,
            reinit=True,
        )
        try:
            for idx, row in enumerate(steps):
                s = int(row[step_key]) if (step_key and step_key in row) else idx
                metrics = clean_metrics(row, exclude={step_key} if step_key else ())
                if metrics:
                    run.log(metrics, step=s)

            extra_log: Dict[str, Any] = {}
            if tables:
                for tk, trows in tables.items():
                    tbl = make_table(trows)
                    if tbl is not None:
                        extra_log[tk] = tbl
            if svgs:
                for sk, spath in svgs.items():
                    if spath.exists():
                        extra_log[sk] = svg_html(spath)
            if extra_log:
                run.log(extra_log)

            if summary:
                for k, v in summary.items():
                    run.summary[k] = v

            if files:
                for fpath in files:
                    if fpath.exists():
                        run.save(str(fpath), base_path=str(ROOT), policy="now")
            print(f"[UPLOADED] {name} (group={group}, steps={len(steps)})")
        finally:
            run.finish()


def upload_track1_unified(up: Uploader) -> None:
    specs = [
        ("track1_diag_fpo++_0_7.2M", "results/track1_threading_fpo++_s0/aspo_diag.jsonl", {"algo": "FPO++", "task": "TwoArmThreading"}),
        ("track1_diag_vanilla_fpo_0_7.2M", "results/track1_threading_vanilla_fpo_s0/aspo_diag.jsonl", {"algo": "Vanilla FPO", "task": "TwoArmThreading"}),
        ("track1_diag_aspo_0_2.4M", "results/track1_threading_aspo_s0/aspo_diag.jsonl", {"algo": "ASPO", "task": "TwoArmThreading"}),
    ]
    eval200 = json.loads((ROOT / "results/track1_threading_eval200/track1_eval200_results.json").read_text())
    eval_rows = eval200.get("rows", eval200) if isinstance(eval200, dict) else eval200
    for name, rel, cfg in specs:
        rows = load_jsonl(ROOT / rel)
        svgs = {}
        tables = {}
        if "fpo++" in name:
            svgs = {
                "figures/fig1_learning_curves": ROOT / "results/track1_figures/fig1_track1_learning_curves.svg",
                "figures/fig2_aspo_diagnosis": ROOT / "results/track1_figures/fig2_aspo_mechanism_diagnosis.svg",
            }
            if isinstance(eval_rows, list):
                tables["eval/track1_200ep_table"] = eval_rows
        up.run_once(name, "track1-diag-stitched", cfg, rows, step_key="global_step", tables=tables, svgs=svgs)


def upload_track2(up: Uploader) -> None:
    res = json.loads((ROOT / "results/track2_robustness_boxcleanup/robustness_results.json").read_text())
    rows = res.get("results", res.get("rows", [])) if isinstance(res, dict) else res
    up.run_once(
        name="track2_boxcleanup_robustness_horizon_sweep",
        group="track2-robustness",
        config={"task": "TwoArmBoxCleanup", "eval": "zero-shot robustness & horizon sweep"},
        steps=[],
        summary={"total_conditions": len(rows) if isinstance(rows, list) else 0},
        tables={"eval/robustness_results": rows if isinstance(rows, list) else []},
        svgs={
            "figures/fig1_native_horizon": ROOT / "results/track2_robustness_boxcleanup/figures/fig1_native_horizon_comparison.svg",
            "figures/fig2_horizon_sweep_grid": ROOT / "results/track2_robustness_boxcleanup/figures/fig2_horizon_sweep_grid.svg",
            "figures/fig3_robustness_heatmap": ROOT / "results/track2_robustness_boxcleanup/figures/fig3_robustness_heatmap.svg",
        },
    )


def upload_track2b(up: Uploader) -> None:
    diag_rows = load_jsonl(ROOT / "results/track2b_boxcleanup_sim2real_dr_s0/aspo_diag.jsonl")
    dr_spec = json.loads((ROOT / "results/track2b_boxcleanup_sim2real_dr_s0/sim2real_dr_spec.json").read_text())
    before = json.loads((ROOT / "results/track2b_sim2real_diag/sim2real_results.json").read_text())
    after = json.loads((ROOT / "results/track2b_sim2real_after_ft/sim2real_results.json").read_text())
    b_rows = before.get("results", before.get("rows", [])) if isinstance(before, dict) else before
    a_rows = after.get("results", after.get("rows", [])) if isinstance(after, dict) else after
    up.run_once(
        name="track2b_boxcleanup_sim2real_dr_960k_1.68M",
        group="track2b-sim2real",
        config={"task": "TwoArmBoxCleanup", "dr_spec": dr_spec},
        steps=diag_rows,
        step_key="global_step",
        tables={
            "eval/sim2real_before_ft": b_rows if isinstance(b_rows, list) else [],
            "eval/sim2real_after_ft": a_rows if isinstance(a_rows, list) else [],
        },
        svgs={
            "figures/fig1_sim2real_pipeline": ROOT / "results/track2b_sim2real_after_ft/figures/fig1_sim2real_architecture_pipeline.svg",
            "figures/fig2_before_after_comparison": ROOT / "results/track2b_sim2real_after_ft/figures/fig2_sim2real_before_after_comparison.svg",
        },
    )


def upload_track3(up: Uploader) -> None:
    # Track 3A critics
    t3a_dir = ROOT / "results/track3a_boxcleanup_bc"
    for cdir in sorted(t3a_dir.glob("critic_*")):
        d = json.loads((cdir / "train_diagnostics.json").read_text())
        up.run_once(
            name=f"track3a_{cdir.name}",
            group="track3a-boxcleanup-qcritic",
            config=d.get("train_config", {}),
            steps=d.get("history", []),
            step_key="epoch",
            summary={"best_val_metrics": d.get("best_val_metrics", {}), "elapsed_sec": d.get("elapsed_sec")},
        )
    # Track 3A eval scaling
    t3a_eval_rows = []
    for edir in sorted(t3a_dir.glob("eval_*")):
        r = json.loads((edir / "best_of_n_results.json").read_text())
        rows = r.get("results", r.get("rows", [])) if isinstance(r, dict) else r
        for item in rows:
            t3a_eval_rows.append({"eval_suite": edir.name, **item})
    up.run_once(
        name="track3a_best_of_n_eval_summary",
        group="track3a-boxcleanup-qcritic",
        config={"task": "TwoArmBoxCleanup", "policy": "Base_BC_H8"},
        steps=[],
        tables={"eval/best_of_n": t3a_eval_rows},
        svgs={"figures/fig_bon_scaling": t3a_dir / "figures/fig_bon_scaling_curve.svg"},
    )

    # Track 3B critics & evals
    t3b_dir = ROOT / "results/track3b_threading_vfpo_7.2M"
    for cdir in sorted(t3b_dir.glob("critic_*")):
        d = json.loads((cdir / "train_diagnostics.json").read_text())
        up.run_once(
            name=f"track3b_{cdir.name}",
            group="track3b-threading-qcritic",
            config=d.get("train_config", {}),
            steps=d.get("history", []),
            step_key="epoch",
            summary={"best_val_metrics": d.get("best_val_metrics", {}), "elapsed_sec": d.get("elapsed_sec")},
        )
    t3b_eval_rows = []
    for edir in sorted(t3b_dir.glob("eval_*")):
        r = json.loads((edir / "best_of_n_results.json").read_text())
        rows = r.get("results", r.get("rows", [])) if isinstance(r, dict) else r
        for item in rows:
            t3b_eval_rows.append({"eval_suite": edir.name, **item})
    up.run_once(
        name="track3b_best_of_n_lowtemp_eval_summary",
        group="track3b-threading-qcritic",
        config={"task": "TwoArmThreading", "policy": "Vanilla_FPO_7.2M_H16"},
        steps=[],
        tables={"eval/best_of_n_lowtemp": t3b_eval_rows},
        svgs={
            "figures/fig_bon_scaling": t3b_dir / "figures/fig_bon_scaling_curve.svg",
            "figures/fig_lowtemp_bon": t3b_dir / "figures/fig_lowtemp_bon.svg",
        },
    )


def upload_track4(up: Uploader) -> None:
    k_sum = json.loads((ROOT / "results/track4_inspire_kinematics/kinematics_summary.json").read_text())
    audit = json.loads((ROOT / "results/track4_inspire_kinematics/mujoco_kinematics_audit.json").read_text())
    up.run_once(
        name="track4_inspire_hand_kinematics_pca",
        group="track4-inspire-kinematics",
        config={"task": "TwoArmBoxCleanup", "dof": 24},
        steps=[],
        summary={"kinematics_summary": k_sum, "mujoco_audit": audit},
        svgs={"figures/fig_inspire_kinematics_pca": ROOT / "results/track4_inspire_kinematics/figures/fig_inspire_kinematics_pca.svg"},
    )


def upload_track5a(up: Uploader) -> None:
    t5a_dir = ROOT / "results/track5a_il_ablation"
    for rdir in sorted(t5a_dir.glob("can_*")):
        mfile = rdir / "train_metrics.jsonl"
        sfile = rdir / "track5a_run_summary.json"
        if not mfile.exists():
            continue
        rows = load_jsonl(mfile)
        summ = json.loads(sfile.read_text()) if sfile.exists() else {}
        eval_rows = []
        for eh in summ.get("eval_history", []):
            flat = {"step": eh.get("step"), "ode_10step_b1_latency_ms": eh.get("ode_10step_b1_latency_ms")}
            for mode in ["zero", "random"]:
                if mode in eh:
                    for k, v in eh[mode].items():
                        flat[f"{mode}_{k}"] = v
            eval_rows.append(flat)
        svgs = {}
        if rdir.name == "can_mlp_x0_aug":
            svgs["figures/fig_track5a_il_ablation"] = t5a_dir / "figures/fig_track5a_il_architecture_ablation.svg"
        up.run_once(
            name=f"track5a_{rdir.name}",
            group="track5a-il-ablation",
            config=summ.get("config", {"run_name": rdir.name}),
            steps=rows,
            step_key="step",
            summary={k: v for k, v in summ.items() if k not in ("config", "eval_history")},
            tables={"eval/eval_history": eval_rows} if eval_rows else None,
            svgs=svgs or None,
        )


def upload_track5b(up: Uploader) -> None:
    t5b_dir = ROOT / "results/track5b_can_plasticity"
    probe = json.loads((t5b_dir / "pre_rl_probe/pre_rl_plasticity_probe.json").read_text())
    for rname in ["fpo++_can_early_step1000_s0", "fpo++_can_late_step6000_s0"]:
        rows = load_jsonl(t5b_dir / rname / "aspo_diag.jsonl")
        svgs = None
        if "late" in rname:
            svgs = {"figures/fig_track5b_plasticity": t5b_dir / "figures/fig_track5b_bc_plasticity_vs_rl.svg"}
        up.run_once(
            name=f"track5b_{rname}",
            group="track5b-can-plasticity",
            config={"task": "Can", "checkpoint": rname},
            steps=rows,
            step_key="global_step",
            summary={"pre_rl_probe": probe} if "late" in rname else None,
            svgs=svgs,
        )


def upload_track5c(up: Uploader) -> None:
    t5c_dir = ROOT / "results/track5c_threading_distill"
    d5c = json.loads((t5c_dir / "distill_results.json").read_text())
    eval_rows = d5c.get("eval_rows", [])
    for meta in d5c.get("train_metas", []):
        svgs = None
        tables = None
        if meta["name"] == "Student_FPOInit_UnfrozenViT":
            svgs = {"figures/fig_track5c_distill": t5c_dir / "figures/fig_track5c_rl_to_bc_distillation_flywheel.svg"}
            tables = {"eval/distill_eval_rows": eval_rows}
        up.run_once(
            name=f"track5c_{meta['name']}",
            group="track5c-threading-distill",
            config={k: v for k, v in meta.items() if k != "loss_curve"},
            steps=meta.get("loss_curve", []),
            step_key="step",
            summary={"collect_stats": d5c.get("collect_stats")} if tables else None,
            tables=tables,
            svgs=svgs,
        )


def upload_track6(up: Uploader) -> None:
    t6_dir = ROOT / "results/track6_isaaclab"
    for rname in ["go2_aspo_eps005_1000_s0", "go2_ppo_eps005_600_s0", "go2_aspo_eps001_600_s0", "g1_loco_aspo_600_s0"]:
        rdir = t6_dir / rname
        rows = load_jsonl(rdir / "track6_diag.jsonl")
        summ = json.loads((rdir / "track6_eval_summary.json").read_text())
        svgs = None
        if rname == "go2_ppo_eps005_600_s0":
            svgs = {"figures/fig_track6_cross_paradigm": t6_dir / "figures/fig_track6_cross_paradigm_aspo.svg"}
        up.run_once(
            name=f"track6_{rname}",
            group="track6-isaaclab",
            config={"run_name": rname, **summ.get("config", {})},
            steps=rows,
            step_key="iteration",
            summary=summ,
            svgs=svgs,
        )


def upload_supplementary(up: Uploader) -> None:
    sdir = ROOT / "results/supplementary_diagnostics"
    gpu_rows = []
    for label, rel in [
        ("Track5A_Can_IL", "results/track5a_il_ablation/phaseF_track5a_gpu.csv"),
        ("Track5B_Can_MuJoCo_RL", "results/track5b_can_plasticity/phaseF_track5b_both_gpu.csv"),
        ("Track6_Go2_IsaacLab_GPU", "results/track6_isaaclab/phaseG_track6_go2_suite_gpu.csv"),
    ]:
        rows = list(csv.DictReader((ROOT / rel).open()))
        utils = [float(r[" utilization.gpu [%]"].replace("%", "").strip()) for r in rows]
        mems = [float(r["memory.used [MiB]"].strip()) / 1024.0 for r in rows]
        gpu_rows.append({
            "track": label,
            "samples": len(rows),
            "mean_gpu_util_pct": round(sum(utils) / len(utils), 2),
            "max_gpu_util_pct": round(max(utils), 2),
            "mean_vram_gib": round(sum(mems) / len(mems), 2),
            "max_vram_gib": round(max(mems), 2),
        })
    up.run_once(
        name="supplementary_cross_track_diagnostics",
        group="supplementary-diagnostics",
        config={"scope": "All Tracks secondary log analysis"},
        steps=[],
        tables={"hardware/gpu_utilization_summary": gpu_rows},
        svgs={
            "figures/supp_fig1_rl_critic_ratio_dynamics": sdir / "fig1_rl_critic_ratio_dynamics.svg",
            "figures/supp_fig2_il_critic_gpu_diagnostics": sdir / "fig2_il_critic_and_gpu_diagnostics.svg",
        },
        files=[sdir / "TRAINING_LOG_ANALYSIS.md", ROOT / "FINAL_REPORT.md", ROOT / "PROGRESS.md"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entity", default=DEFAULT_ENTITY)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    up = Uploader(args.entity, args.project, force=args.force)
    upload_track1_unified(up)
    upload_track2(up)
    upload_track2b(up)
    upload_track3(up)
    upload_track4(up)
    upload_track5a(up)
    upload_track5b(up)
    upload_track5c(up)
    upload_track6(up)
    upload_supplementary(up)
    print("ALL TRACKS W&B REPLAY COMPLETE!")


if __name__ == "__main__":
    main()
