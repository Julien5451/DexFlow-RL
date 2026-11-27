#!/usr/bin/env python3
"""
Generate publication-grade vector SVG figure for Track 3B-v2:
Proposal Temperature (sigma in {0.0, 0.25, 0.50, 1.0}) x Conservative Best-of-N
on TwoArmThreading Vanilla FPO @ 7.20M.

Zero third-party dependencies (pure Python stdlib + strict XML escaping).
"""

from __future__ import annotations

import argparse
import csv
import html
from pathlib import Path
from typing import Dict, List


COLORS = {
    "n1": "#4B5563",       # Charcoal (no critic)
    "mean": "#2563EB",     # Blue (Ensemble Mean)
    "lcb": "#059669",      # Emerald (Ensemble LCB beta=0.25)
    "zero": "#7C3AED",     # Violet (zero_sampling ref)
    "grid": "#E5E7EB",
    "axis": "#374151",
    "text": "#111827",
    "muted": "#6B7280",
    "bg": "#FFFFFF",
}


def _load(path: Path) -> Dict[int, dict]:
    out: Dict[int, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["sampling_mode"] == "zero_sampling":
                out[0] = {"sr": float(r["success_rate"]) * 100.0, "se": float(r["success_rate_se"]) * 100.0}
            else:
                out[int(r["N"])] = {"sr": float(r["success_rate"]) * 100.0, "se": float(r["success_rate_se"]) * 100.0}
    return out


def main() -> None:
    default_root = Path(__file__).resolve().parent.parent / "results" / "track3b_threading_vfpo_7.2M"
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, default=default_root)
    parser.add_argument("--out_dir", type=Path, default=None)
    args = parser.parse_args()

    root = args.run_dir
    out_svg = (args.out_dir if args.out_dir is not None else (root / "figures")) / "fig_lowtemp_bon.svg"
    out_svg.parent.mkdir(parents=True, exist_ok=True)

    s1_single = _load(root / "eval_single_mse" / "best_of_n_results.csv")
    s1_mean = _load(root / "eval_ensemble_mc_mean" / "best_of_n_results.csv")
    s1_lcb = _load(root / "eval_ensemble_mc_lcb025" / "best_of_n_results.csv")
    s050_mean = _load(root / "eval_lowtemp_s050_mean" / "best_of_n_results.csv")
    s025_mean = _load(root / "eval_lowtemp_s025_mean" / "best_of_n_results.csv")
    s025_lcb = _load(root / "eval_lowtemp_s025_lcb025" / "best_of_n_results.csv")

    zero_rec = s1_single[0]

    W, H = 1180, 470
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
        f'<defs><style>\n'
        f'  text {{ font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif; fill: {COLORS["text"]}; }}\n'
        f'  .title {{ font-size: 16px; font-weight: 700; }}\n'
        f'  .subtitle {{ font-size: 11.5px; fill: {COLORS["muted"]}; }}\n'
        f'  .panel-title {{ font-size: 13px; font-weight: 700; }}\n'
        f'  .axis-label {{ font-size: 11.5px; font-weight: 600; fill: {COLORS["axis"]}; }}\n'
        f'  .tick {{ font-size: 10.5px; fill: {COLORS["axis"]}; }}\n'
        f'  .val {{ font-size: 9.8px; font-weight: 700; }}\n'
        f'  .legend {{ font-size: 11px; font-weight: 600; }}\n'
        f'</style></defs>\n'
        f'<rect width="{W}" height="{H}" fill="{COLORS["bg"]}" />\n'
    ]

    parts.append(
        '<text x="590" y="28" class="title" text-anchor="middle">'
        'Track 3B-v2: Proposal Temperature (sigma) &amp; Conservative Full-Data Ensemble on TwoArmThreading'
        '</text>'
    )
    parts.append(
        '<text x="590" y="47" class="subtitle" text-anchor="middle">'
        'Frozen Vanilla FPO @ 7.20M (H=16) | 100 episodes/point | Non-bootstrapped Ensemble K=5 (0 retraining) | Error bars = ±1 SE'
        '</text>'
    )

    # Legend
    lx, ly = 195, 72
    for label, col in [
        ("No Critic (N=1)", COLORS["n1"]),
        ("Ens K=5 Full (Mean, N=32)", COLORS["mean"]),
        ("Ens K=5 Full (LCB β=0.25, N=32)", COLORS["lcb"]),
        ("Zero-Sampling Ref (σ=0.0)", COLORS["zero"]),
    ]:
        parts.append(f'<rect x="{lx}" y="{ly-10}" width="14" height="11" rx="2" fill="{col}" />')
        parts.append(f'<text x="{lx+20}" y="{ly}" class="legend">{html.escape(label)}</text>')
        lx += 205

    # ---------------- Panel A: Temperature Sweep ----------------
    ax0, ay0, aw, ah = 74, 108, 515, 290
    parts.append(f'<text x="{ax0 + aw/2:.1f}" y="{ay0 - 12}" class="panel-title" text-anchor="middle">(A) Success Rate vs. Flow Proposal Temperature (σ)</text>')
    parts.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="#FAFAFA" stroke="#D1D5DB" stroke-width="1" />')

    y_min, y_max = 15.0, 90.0

    def map_y(sr: float) -> float:
        return ay0 + ah - ((sr - y_min) / (y_max - y_min)) * ah

    for pct in [20, 30, 40, 50, 60, 70, 80]:
        gy = map_y(pct)
        parts.append(f'<line x1="{ax0}" y1="{gy:.1f}" x2="{ax0+aw}" y2="{gy:.1f}" stroke="{COLORS["grid"]}" stroke-width="1" />')
        parts.append(f'<text x="{ax0-8}" y="{gy+4:.1f}" class="tick" text-anchor="end">{pct}%</text>')

    # Zero reference line
    yz = map_y(zero_rec["sr"])
    parts.append(f'<line x1="{ax0}" y1="{yz:.1f}" x2="{ax0+aw}" y2="{yz:.1f}" stroke="{COLORS["zero"]}" stroke-width="1.8" stroke-dasharray="6,4" />')
    parts.append(f'<text x="{ax0+aw-8}" y="{yz-6:.1f}" class="val" text-anchor="end" fill="{COLORS["zero"]}">zero_sampling (σ=0.0): {zero_rec["sr"]:.1f}%</text>')

    sigmas = [0.0, 0.25, 0.50, 1.0]

    def map_x_s(s: float) -> float:
        return ax0 + 38 + (s / 1.0) * (aw - 76)

    for s in sigmas:
        gx = map_x_s(s)
        parts.append(f'<line x1="{gx:.1f}" y1="{ay0}" x2="{gx:.1f}" y2="{ay0+ah}" stroke="{COLORS["grid"]}" stroke-width="0.9" />')
        parts.append(f'<text x="{gx:.1f}" y="{ay0+ah+18}" class="tick" text-anchor="middle">σ={s:.2f}</text>')

    # Curve 1: N=1 (no critic)
    n1_pts = [(0.0, zero_rec), (0.25, s025_mean[1]), (0.50, s050_mean[1]), (1.0, s1_single[1])]
    poly_n1 = " ".join(f"{map_x_s(s):.1f},{map_y(r['sr']):.1f}" for s, r in n1_pts)
    parts.append(f'<polyline points="{poly_n1}" fill="none" stroke="{COLORS["n1"]}" stroke-width="2.6" />')
    for s, r in n1_pts:
        tx, ty = map_x_s(s), map_y(r["sr"])
        parts.append(f'<line x1="{tx:.1f}" y1="{map_y(r["sr"]+r["se"]):.1f}" x2="{tx:.1f}" y2="{map_y(r["sr"]-r["se"]):.1f}" stroke="{COLORS["n1"]}" stroke-width="1.3" opacity="0.7" />')
        parts.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.5" fill="{COLORS["n1"]}" stroke="#FFF" stroke-width="1.2" />')
        off = -10 if s in (0.0, 1.0) else 16
        parts.append(f'<text x="{tx:.1f}" y="{ty+off:.1f}" class="val" text-anchor="middle" fill="{COLORS["n1"]}">{r["sr"]:.0f}%</text>')

    # Curve 2: Ens Mean (N=32)
    m_pts = [(0.25, s025_mean[32]), (0.50, s050_mean[32]), (1.0, s1_mean[32])]
    poly_m = " ".join(f"{map_x_s(s):.1f},{map_y(r['sr']):.1f}" for s, r in m_pts)
    parts.append(f'<polyline points="{poly_m}" fill="none" stroke="{COLORS["mean"]}" stroke-width="2.4" stroke-dasharray="4,2" />')
    for s, r in m_pts:
        tx, ty = map_x_s(s), map_y(r["sr"])
        parts.append(f'<rect x="{tx-4:.1f}" y="{ty-4:.1f}" width="8" height="8" fill="{COLORS["mean"]}" stroke="#FFF" stroke-width="1.2" />')
        off = 15 if s == 0.25 else (-9 if s == 0.50 else 15)
        parts.append(f'<text x="{tx:.1f}" y="{ty+off:.1f}" class="val" text-anchor="middle" fill="{COLORS["mean"]}">{r["sr"]:.0f}%</text>')

    # Curve 3: Ens LCB (beta=0.25, N=32)
    l_pts = [(0.25, s025_lcb[32]), (1.0, s1_lcb[32])]
    poly_l = " ".join(f"{map_x_s(s):.1f},{map_y(r['sr']):.1f}" for s, r in l_pts)
    parts.append(f'<polyline points="{poly_l}" fill="none" stroke="{COLORS["lcb"]}" stroke-width="2.8" />')
    for s, r in l_pts:
        tx, ty = map_x_s(s), map_y(r["sr"])
        parts.append(f'<line x1="{tx:.1f}" y1="{map_y(r["sr"]+r["se"]):.1f}" x2="{tx:.1f}" y2="{map_y(r["sr"]-r["se"]):.1f}" stroke="{COLORS["lcb"]}" stroke-width="1.5" />')
        parts.append(f'<polygon points="{tx:.1f},{ty-5.8:.1f} {tx+5.8:.1f},{ty:.1f} {tx:.1f},{ty+5.8:.1f} {tx-5.8:.1f},{ty:.1f}" fill="{COLORS["lcb"]}" stroke="#FFF" stroke-width="1.2" />')
        lbl = f'{r["sr"]:.0f}% ★' if s == 0.25 else f'{r["sr"]:.0f}%'
        off = -11 if s == 0.25 else -11
        parts.append(f'<text x="{tx:.1f}" y="{ty+off:.1f}" class="val" text-anchor="middle" fill="{COLORS["lcb"]}">{lbl}</text>')

    parts.append(f'<text x="{ax0 + aw/2:.1f}" y="{ay0 + ah + 38}" class="axis-label" text-anchor="middle">Flow Proposal Noise Scale σ (x_1 ~ N(0, σ²I))</text>')
    parts.append(f'<text x="20" y="{ay0 + ah/2:.1f}" class="axis-label" text-anchor="middle" transform="rotate(-90 20 {ay0 + ah/2:.1f})">Success Rate (%)</text>')

    # ---------------- Panel B: Paired Mean vs LCB (5 out of 5 wins!) ----------------
    bx0, by0, bw, bh = 655, 108, 495, 290
    parts.append(f'<text x="{bx0 + bw/2:.1f}" y="{by0 - 12}" class="panel-title" text-anchor="middle">(B) Non-Bootstrapped Ens K=5: Mean vs. Mild LCB (β=0.25)</text>')
    parts.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#FAFAFA" stroke="#D1D5DB" stroke-width="1" />')

    for pct in [20, 30, 40, 50, 60, 70, 80]:
        gy = map_y(pct)
        parts.append(f'<line x1="{bx0}" y1="{gy:.1f}" x2="{bx0+bw}" y2="{gy:.1f}" stroke="{COLORS["grid"]}" stroke-width="1" />')
        parts.append(f'<text x="{bx0-8}" y="{gy+4:.1f}" class="tick" text-anchor="end">{pct}%</text>')
    parts.append(f'<line x1="{bx0}" y1="{yz:.1f}" x2="{bx0+bw}" y2="{yz:.1f}" stroke="{COLORS["zero"]}" stroke-width="1.5" stroke-dasharray="6,4" />')

    pairs = [
        ("σ=1.0\nN=16", s1_mean[16], s1_lcb[16]),
        ("σ=1.0\nN=32", s1_mean[32], s1_lcb[32]),
        ("σ=1.0\nN=64", s1_mean[64], s1_lcb[64]),
        ("σ=0.25\nN=16", s025_mean[16], s025_lcb[16]),
        ("σ=0.25\nN=32", s025_mean[32], s025_lcb[32]),
    ]
    col_w = bw / len(pairs)
    bar_w = 30.0
    gap = 6.0
    y_base = by0 + bh
    for idx, (lbl, rm, rl) in enumerate(pairs):
        cx = bx0 + (idx + 0.5) * col_w
        for b_i, (rec, col) in enumerate([(rm, COLORS["mean"]), (rl, COLORS["lcb"])]):
            bx = cx - bar_w - gap / 2 if b_i == 0 else cx + gap / 2
            by = map_y(rec["sr"])
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(y_base - by, 2.0):.1f}" rx="2" fill="{col}" />')
            parts.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 5:.1f}" class="val" text-anchor="middle" fill="{col}">{rec["sr"]:.0f}%</text>')
        lines = lbl.split("\n")
        parts.append(
            f'<text x="{cx:.1f}" y="{by0+bh+16}" class="tick" text-anchor="middle">'
            f'<tspan x="{cx:.1f}" dy="0">{html.escape(lines[0])}</tspan>'
            f'<tspan x="{cx:.1f}" dy="13">{html.escape(lines[1])}</tspan></text>'
        )

    parts.append(
        f'<text x="590" y="{H - 12}" class="subtitle" text-anchor="middle">'
        'Key Finding: Shrinking proposal temp σ: 1.0-&gt;0.25 lifts N=1 from 37%-&gt;71%; adding LCB β=0.25 (N=32) reaches 74.0% (+4% over zero_sampling) '
        'and beats Mean in 5/5 paired configs.'
        '</text>'
    )
    parts.append("</svg>\n")
    out_svg.write_text("\n".join(parts), encoding="utf-8")
    print(f"Generated: {out_svg}")


if __name__ == "__main__":
    main()
