#!/usr/bin/env python3
"""
Generate publication-grade vector SVG figures for Track 3:
Best-of-N Q-Critic Test-Time Scaling (Success Rate vs. N & Latency Pareto Frontier).

Zero third-party dependencies (pure Python stdlib + strict XML escaping).

Usage:
    python3 extensions/plot_best_of_n.py \
        --run_dir results/track3a_boxcleanup_bc \
        --out_dir results/track3a_boxcleanup_bc/figures
"""

from __future__ import annotations

import argparse
import csv
import html
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple


COLORS = {
    "single_mc": "#2563EB",      # Royal blue
    "ens_mc_mean": "#DC2626",    # Crimson red
    "ens_mc_lcb025": "#D97706",  # Amber gold
    "ens_mc": "#EA580C",         # Deep orange (beta=1.0)
    "ens_iql": "#059669",        # Emerald green
    "zero_ref": "#6B7280",       # Neutral slate
    "fpo_ref": "#7C3AED",        # Violet
    "grid": "#E5E7EB",
    "axis": "#374151",
    "text": "#111827",
    "muted": "#6B7280",
    "bg": "#FFFFFF",
}


def load_csv(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "critic_label": r["critic_label"],
                    "score_mode": r["score_mode"],
                    "sampling_mode": r["sampling_mode"],
                    "N": int(r["N"]),
                    "sr": float(r["success_rate"]) * 100.0,
                    "se": float(r["success_rate_se"]) * 100.0,
                    "avg_len": float(r["avg_episode_length"]),
                    "total_chunk_ms": float(r["total_chunk_ms"]),
                    "effective_ctrl_hz": float(r["effective_ctrl_hz"]),
                    "chosen_q": float(r["chosen_q_mean"]),
                    "q_gain": float(r["q_gain_over_mean"]),
                }
            )
    return rows


def _svg_header(w: int, h: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f'<defs><style>\n'
        f'  text {{ font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif; fill: {COLORS["text"]}; }}\n'
        f'  .title {{ font-size: 16px; font-weight: 700; }}\n'
        f'  .subtitle {{ font-size: 11.5px; fill: {COLORS["muted"]}; }}\n'
        f'  .panel-title {{ font-size: 13px; font-weight: 700; }}\n'
        f'  .axis-label {{ font-size: 12px; font-weight: 600; fill: {COLORS["axis"]}; }}\n'
        f'  .tick {{ font-size: 10.5px; fill: {COLORS["axis"]}; }}\n'
        f'  .val {{ font-size: 9.5px; font-weight: 700; }}\n'
        f'  .legend {{ font-size: 11px; font-weight: 600; }}\n'
        f'</style></defs>\n'
        f'<rect width="{w}" height="{h}" fill="{COLORS["bg"]}" />\n'
    )


def build_curves(run_dir: Path) -> Tuple[Optional[dict], Dict[str, List[dict]]]:
    """Merge Pilot + v2 CSVs into clean per-method sorted curves."""
    single_base = load_csv(run_dir / "eval_single_mse" / "best_of_n_results.csv")
    single_large = load_csv(run_dir / "eval_single_mse_largeN" / "best_of_n_results.csv")
    ens_mc_mean = load_csv(run_dir / "eval_ensemble_mc_mean" / "best_of_n_results.csv")
    ens_mc_lcb025 = load_csv(run_dir / "eval_ensemble_mc_lcb025" / "best_of_n_results.csv")
    ens_mc = load_csv(run_dir / "eval_ensemble_mc_lcb" / "best_of_n_results.csv")
    ens_iql = load_csv(run_dir / "eval_ensemble_iql_lcb" / "best_of_n_results.csv")

    zero_ref = next((r for r in single_base if r["sampling_mode"] == "zero_sampling"), None)
    n1_ref = next((r for r in single_base if r["sampling_mode"] == "best_of_n" and r["N"] == 1), None)

    def _merge(rows: List[dict], include_n1: bool = False) -> List[dict]:
        by_n: Dict[int, dict] = {}
        if include_n1 and n1_ref is not None:
            by_n[1] = n1_ref
        for r in rows:
            if r["sampling_mode"] == "best_of_n":
                by_n[r["N"]] = r
        return [by_n[n] for n in sorted(by_n.keys())]

    curves: Dict[str, List[dict]] = {}
    s_merged = _merge(single_base + single_large, include_n1=False)
    if s_merged:
        curves["single_mc"] = s_merged
    if ens_mc_mean:
        curves["ens_mc_mean"] = _merge(ens_mc_mean, include_n1=False)
    if ens_mc_lcb025:
        curves["ens_mc_lcb025"] = _merge(ens_mc_lcb025, include_n1=False)
    e_mc = _merge(ens_mc, include_n1=True)
    if len(e_mc) > (1 if n1_ref else 0):
        curves["ens_mc"] = e_mc
    e_iql = _merge(ens_iql, include_n1=True)
    if len(e_iql) > (1 if n1_ref else 0):
        curves["ens_iql"] = e_iql

    return zero_ref, curves


def render_scaling_figure(
    zero_ref: Optional[dict],
    curves: Dict[str, List[dict]],
    out_path: Path,
    title: str = "Track 3A: Best-of-N Q-Critic Test-Time Scaling on Frozen TwoArmBoxCleanup Base BC",
    subtitle: str = "Frozen Flow Matching Policy | Nominal Physics | Error bars = ±1 SE | RTX 4090 B=1 Latency",
    fpo_ref_sr: Optional[float] = 98.3,
    fpo_ref_label: str = "FPO++ 960k (Online RL)",
) -> None:
    W, H = 1180, 485
    parts = [_svg_header(W, H)]

    parts.append(
        f'<text x="590" y="28" class="title" text-anchor="middle">{html.escape(title)}</text>'
    )
    parts.append(
        f'<text x="590" y="47" class="subtitle" text-anchor="middle">{html.escape(subtitle)}</text>'
    )

    # Legend (auto-wraps cleanly across 2 rows when >3 curves)
    meta = [
        ("single_mc", "Single Q (MC)", COLORS["single_mc"], "circle"),
        ("ens_mc_mean", "Ens K=5 (MC Mean)", COLORS["ens_mc_mean"], "circle"),
        ("ens_mc_lcb025", "Ens K=5 (LCB β=0.25)", COLORS["ens_mc_lcb025"], "square"),
        ("ens_mc", "Ens K=5 (LCB β=1.0)", COLORS["ens_mc"], "square"),
        ("ens_iql", "Ens K=5 (IQL β=0.5)", COLORS["ens_iql"], "diamond"),
    ]
    active_meta = [m for m in meta if m[0] in curves]
    lx, ly = 65, 70
    for idx_m, (key, label, col, shape) in enumerate(active_meta):
        parts.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+18}" y2="{ly-4}" stroke="{col}" stroke-width="2.5" />')
        if shape == "circle":
            parts.append(f'<circle cx="{lx+9}" cy="{ly-4}" r="3.8" fill="{col}" />')
        elif shape == "square":
            parts.append(f'<rect x="{lx+5.5}" y="{ly-7.5}" width="7" height="7" fill="{col}" />')
        else:
            parts.append(f'<polygon points="{lx+9},{ly-8.5} {lx+13.5},{ly-4} {lx+9},{ly+0.5} {lx+4.5},{ly-4}" fill="{col}" />')
        parts.append(f'<text x="{lx+23}" y="{ly}" class="legend">{html.escape(label)}</text>')
        lx += 165

    parts.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+18}" y2="{ly-4}" stroke="{COLORS["zero_ref"]}" stroke-width="2" stroke-dasharray="6,4" />')
    parts.append(f'<text x="{lx+23}" y="{ly}" class="legend">Zero Ref</text>')
    lx += 105
    if fpo_ref_sr is not None:
        parts.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+18}" y2="{ly-4}" stroke="{COLORS["fpo_ref"]}" stroke-width="2" stroke-dasharray="2,3" />')
        parts.append(f'<text x="{lx+23}" y="{ly}" class="legend">{html.escape(fpo_ref_label)} ({fpo_ref_sr:.1f}%)</text>')

    # ---------------- Panel A: SR vs log2(N) ----------------
    ax0, ay0, aw, ah = 75, 108, 520, 300
    parts.append(f'<text x="{ax0 + aw/2:.1f}" y="{ay0 - 12}" class="panel-title" text-anchor="middle">(A) Success Rate vs. Candidate Budget N</text>')
    parts.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="#FAFAFA" stroke="#D1D5DB" stroke-width="1" />')

    all_ns = sorted({r["N"] for pts in curves.values() for r in pts})
    max_n = max(all_ns) if all_ns else 32
    log_max = math.log2(max(max_n, 2))
    y_min, y_max = 25.0, 105.0

    def map_x_a(n: int) -> float:
        u = math.log2(max(n, 1)) / log_max
        return ax0 + 26 + u * (aw - 52)

    def map_y(sr: float) -> float:
        return ay0 + ah - ((sr - y_min) / (y_max - y_min)) * ah

    for pct in [30, 40, 50, 60, 70, 80, 90, 100]:
        gy = map_y(pct)
        parts.append(f'<line x1="{ax0}" y1="{gy:.1f}" x2="{ax0+aw}" y2="{gy:.1f}" stroke="{COLORS["grid"]}" stroke-width="1" />')
        parts.append(f'<text x="{ax0-8}" y="{gy+4:.1f}" class="tick" text-anchor="end">{pct}%</text>')

    for n in all_ns:
        gx = map_x_a(n)
        parts.append(f'<line x1="{gx:.1f}" y1="{ay0}" x2="{gx:.1f}" y2="{ay0+ah}" stroke="{COLORS["grid"]}" stroke-width="0.8" />')
        parts.append(f'<text x="{gx:.1f}" y="{ay0+ah+18}" class="tick" text-anchor="middle">N={n}</text>')

    # Reference lines
    if zero_ref is not None:
        yz = map_y(zero_ref["sr"])
        y_hi = map_y(min(100.0, zero_ref["sr"] + zero_ref["se"]))
        y_lo = map_y(max(y_min, zero_ref["sr"] - zero_ref["se"]))
        parts.append(f'<rect x="{ax0}" y="{y_hi:.1f}" width="{aw}" height="{y_lo - y_hi:.1f}" fill="{COLORS["zero_ref"]}" opacity="0.10" />')
        parts.append(f'<line x1="{ax0}" y1="{yz:.1f}" x2="{ax0+aw}" y2="{yz:.1f}" stroke="{COLORS["zero_ref"]}" stroke-width="1.8" stroke-dasharray="6,4" />')
        parts.append(f'<text x="{ax0+8}" y="{yz-6:.1f}" class="val" fill="{COLORS["zero_ref"]}">zero_sampling: {zero_ref["sr"]:.1f}%</text>')

    if fpo_ref_sr is not None:
        yf = map_y(fpo_ref_sr)
        parts.append(f'<line x1="{ax0}" y1="{yf:.1f}" x2="{ax0+aw}" y2="{yf:.1f}" stroke="{COLORS["fpo_ref"]}" stroke-width="1.8" stroke-dasharray="2,3" />')
        parts.append(f'<text x="{ax0+aw-8}" y="{yf+13:.1f}" class="val" text-anchor="end" fill="{COLORS["fpo_ref"]}">{html.escape(fpo_ref_label)}: {fpo_ref_sr:.1f}%</text>')

    # Plot each curve
    for key, _, col, shape in meta:
        if key not in curves:
            continue
        pts = curves[key]
        poly = " ".join(f"{map_x_a(r['N']):.1f},{map_y(r['sr']):.1f}" for r in pts)
        parts.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.6" />')
        for r in pts:
            tx, ty = map_x_a(r["N"]), map_y(r["sr"])
            y_hi = map_y(min(100.0, r["sr"] + r["se"]))
            y_lo = map_y(max(y_min, r["sr"] - r["se"]))
            parts.append(f'<line x1="{tx:.1f}" y1="{y_hi:.1f}" x2="{tx:.1f}" y2="{y_lo:.1f}" stroke="{col}" stroke-width="1.3" opacity="0.7" />')
            if shape == "circle":
                parts.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.5" fill="{col}" stroke="#FFF" stroke-width="1.2" />')
            elif shape == "square":
                parts.append(f'<rect x="{tx-4.2:.1f}" y="{ty-4.2:.1f}" width="8.4" height="8.4" fill="{col}" stroke="#FFF" stroke-width="1.2" />')
            else:
                parts.append(f'<polygon points="{tx:.1f},{ty-5.2:.1f} {tx+5.2:.1f},{ty:.1f} {tx:.1f},{ty+5.2:.1f} {tx-5.2:.1f},{ty:.1f}" fill="{col}" stroke="#FFF" stroke-width="1.2" />')
            parts.append(f'<text x="{tx:.1f}" y="{ty-9:.1f}" class="val" text-anchor="middle" fill="{col}">{r["sr"]:.1f}%</text>')

    parts.append(f'<text x="{ax0 + aw/2:.1f}" y="{ay0 + ah + 38}" class="axis-label" text-anchor="middle">Number of Stochastic Candidates N (log2 scale)</text>')
    parts.append(f'<text x="20" y="{ay0 + ah/2:.1f}" class="axis-label" text-anchor="middle" transform="rotate(-90 20 {ay0 + ah/2:.1f})">Success Rate (%)</text>')

    # ---------------- Panel B: SR vs Latency (ms) Pareto ----------------
    bx0, by0, bw, bh = 660, 108, 490, 300
    parts.append(f'<text x="{bx0 + bw/2:.1f}" y="{by0 - 12}" class="panel-title" text-anchor="middle">(B) Compute-Accuracy Pareto Frontier (RTX 4090, B=1)</text>')
    parts.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#FAFAFA" stroke="#D1D5DB" stroke-width="1" />')

    all_ms = [r["total_chunk_ms"] for pts in curves.values() for r in pts]
    if zero_ref is not None:
        all_ms.append(zero_ref["total_chunk_ms"])
    ms_min = max(0.0, math.floor(min(all_ms) - 1.0)) if all_ms else 5.0
    ms_max = math.ceil(max(all_ms) + 1.5) if all_ms else 15.0

    def map_x_b(ms: float) -> float:
        u = (ms - ms_min) / max(ms_max - ms_min, 1e-6)
        return bx0 + 24 + u * (bw - 48)

    for pct in [30, 40, 50, 60, 70, 80, 90, 100]:
        gy = map_y(pct)
        parts.append(f'<line x1="{bx0}" y1="{gy:.1f}" x2="{bx0+bw}" y2="{gy:.1f}" stroke="{COLORS["grid"]}" stroke-width="1" />')
        parts.append(f'<text x="{bx0-8}" y="{gy+4:.1f}" class="tick" text-anchor="end">{pct}%</text>')

    n_ticks = 6
    for i in range(n_ticks):
        ms_val = ms_min + i * (ms_max - ms_min) / (n_ticks - 1)
        gx = map_x_b(ms_val)
        parts.append(f'<line x1="{gx:.1f}" y1="{by0}" x2="{gx:.1f}" y2="{by0+bh}" stroke="{COLORS["grid"]}" stroke-width="0.8" />')
        parts.append(f'<text x="{gx:.1f}" y="{by0+bh+18}" class="tick" text-anchor="middle">{ms_val:.1f}ms</text>')

    if zero_ref is not None:
        zx, zy = map_x_b(zero_ref["total_chunk_ms"]), map_y(zero_ref["sr"])
        parts.append(f'<line x1="{bx0}" y1="{zy:.1f}" x2="{bx0+bw}" y2="{zy:.1f}" stroke="{COLORS["zero_ref"]}" stroke-width="1.5" stroke-dasharray="6,4" />')
        parts.append(f'<circle cx="{zx:.1f}" cy="{zy:.1f}" r="6" fill="none" stroke="{COLORS["zero_ref"]}" stroke-width="2.2" />')
        parts.append(f'<text x="{zx+9:.1f}" y="{zy-7:.1f}" class="val" fill="{COLORS["zero_ref"]}">Zero ({zero_ref["total_chunk_ms"]:.1f}ms)</text>')

    for key, _, col, shape in meta:
        if key not in curves:
            continue
        pts = curves[key]
        poly = " ".join(f"{map_x_b(r['total_chunk_ms']):.1f},{map_y(r['sr']):.1f}" for r in pts)
        parts.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.4" />')
        for r in pts:
            tx, ty = map_x_b(r["total_chunk_ms"]), map_y(r["sr"])
            if shape == "circle":
                parts.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.5" fill="{col}" stroke="#FFF" stroke-width="1.2" />')
            elif shape == "square":
                parts.append(f'<rect x="{tx-4.2:.1f}" y="{ty-4.2:.1f}" width="8.4" height="8.4" fill="{col}" stroke="#FFF" stroke-width="1.2" />')
            else:
                parts.append(f'<polygon points="{tx:.1f},{ty-5.2:.1f} {tx+5.2:.1f},{ty:.1f} {tx:.1f},{ty+5.2:.1f} {tx-5.2:.1f},{ty:.1f}" fill="{col}" stroke="#FFF" stroke-width="1.2" />')
            if r["N"] in (1, 16, 32, 64, 128):
                parts.append(f'<text x="{tx:.1f}" y="{ty-8:.1f}" class="val" text-anchor="middle" fill="{col}">N={r["N"]}</text>')

    parts.append(f'<text x="{bx0 + bw/2:.1f}" y="{by0 + bh + 38}" class="axis-label" text-anchor="middle">Total Chunk Inference Latency (ms; ViT + Flow ODE + Q)</text>')
    parts.append(
        f'<text x="590" y="{H - 14}" class="subtitle" text-anchor="middle">'
        'Single-pass ViT + GPU-batched ODE denoising keeps latency nearly flat while Best-of-N Q-Critic unlocks large SR gains.'
        '</text>'
    )
    parts.append("</svg>\n")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, default=Path("results/track3a_boxcleanup_bc"))
    parser.add_argument("--out_dir", type=Path, default=Path("results/track3a_boxcleanup_bc/figures"))
    parser.add_argument("--title", type=str, default="Track 3A: Best-of-N Q-Critic Test-Time Scaling on Frozen TwoArmBoxCleanup Base BC")
    parser.add_argument("--subtitle", type=str, default="Frozen Flow Matching Policy | Nominal Physics | Error bars = ±1 SE | RTX 4090 B=1 Latency")
    parser.add_argument("--fpo_ref_sr", type=float, default=98.3)
    parser.add_argument("--no_fpo_ref", action="store_true")
    parser.add_argument("--fpo_ref_label", type=str, default="FPO++ 960k (Online RL)")
    args = parser.parse_args()

    zero_ref, curves = build_curves(args.run_dir)
    if not curves:
        raise SystemExit(f"No best_of_n_results.csv files found under {args.run_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_svg = args.out_dir / "fig_bon_scaling_curve.svg"
    render_scaling_figure(
        zero_ref,
        curves,
        out_svg,
        title=args.title,
        subtitle=args.subtitle,
        fpo_ref_sr=None if args.no_fpo_ref else args.fpo_ref_sr,
        fpo_ref_label=args.fpo_ref_label,
    )
    print(f"Generated: {out_svg}")


if __name__ == "__main__":
    main()
