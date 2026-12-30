#!/usr/bin/env python3
"""
Generate publication-grade vector SVG figures for Track 1 (TwoArmThreading):
  1. fig1_track1_learning_curves.svg   — Main learning curves (Zero & Random Eval SR, 0 -> 7.20M)
  2. fig2_aspo_mechanism_diagnosis.svg — 2x2 controlled ASPO vs FPO++ mechanism diagnosis (0 -> 2.40M)

Automatically loads any available runs under `results/`:
  - track1_threading_fpo++_s0/aspo_diag.jsonl
  - track1_threading_aspo_s0/aspo_diag.jsonl
  - track1_threading_vanilla_fpo_s0/aspo_diag.jsonl

Zero third-party dependencies (pure Python stdlib + strict XML escaping).

Usage:
    python3 extensions/plot_track1_aspo.py \
        --results_root results \
        --out_dir results/track1_figures
"""

from __future__ import annotations

import argparse
import html
import json
import math
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Tuple


COLORS = {
    "fpo++": "#0284C7",        # Paper-matching sky/cerulean blue
    "vanilla_fpo": "#4B5563",  # Paper-matching charcoal grey
    "aspo": "#DC2626",         # Vivid crimson red
    "grid": "#E5E7EB",
    "axis": "#374151",
    "text": "#111827",
    "muted": "#6B7280",
    "bg": "#FFFFFF",
    "panel_bg": "#FAFAFA",
}

LABELS = {
    "fpo++": "FPO++ (ppo, per-sample)",
    "vanilla_fpo": "Vanilla FPO (ppo, per-action)",
    "aspo": "ASPO (aspo, per-sample)",
}


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    # Deduplicate by iteration in case of overlapping resumes, keeping latest
    by_iter = {int(r["iteration"]): r for r in rows}
    return [by_iter[k] for k in sorted(by_iter.keys())]


def load_all_runs(results_root: Path) -> Dict[str, List[dict]]:
    aspo_clean = results_root / "track1_threading_aspo_7.2M_clean_s0" / "aspo_diag.jsonl"
    aspo_legacy = results_root / "track1_threading_aspo_s0" / "aspo_diag.jsonl"
    candidates = {
        "fpo++": results_root / "track1_threading_fpo++_s0" / "aspo_diag.jsonl",
        "vanilla_fpo": results_root / "track1_threading_vanilla_fpo_s0" / "aspo_diag.jsonl",
        "aspo": aspo_clean if aspo_clean.exists() else aspo_legacy,
    }
    runs: Dict[str, List[dict]] = {}
    for key, p in candidates.items():
        data = load_jsonl(p)
        if data:
            runs[key] = data
    return runs


def rolling_mean(vals: List[float], window: int = 3) -> List[float]:
    out = []
    for i in range(len(vals)):
        lo = max(0, i - window + 1)
        out.append(sum(vals[lo : i + 1]) / (i - lo + 1))
    return out


def _svg_header(w: int, h: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f'<defs><style>\n'
        f'  text {{ font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif; fill: {COLORS["text"]}; }}\n'
        f'  .title {{ font-size: 16px; font-weight: 700; }}\n'
        f'  .subtitle {{ font-size: 11.5px; fill: {COLORS["muted"]}; }}\n'
        f'  .panel-title {{ font-size: 13px; font-weight: 700; }}\n'
        f'  .axis-label {{ font-size: 11.5px; font-weight: 600; fill: {COLORS["axis"]}; }}\n'
        f'  .tick {{ font-size: 10.5px; fill: {COLORS["axis"]}; }}\n'
        f'  .val {{ font-size: 9.5px; font-weight: 700; }}\n'
        f'  .legend {{ font-size: 11px; font-weight: 600; }}\n'
        f'</style></defs>\n'
        f'<rect width="{w}" height="{h}" fill="{COLORS["bg"]}" />\n'
    )


def _draw_legend(parts: List[str], active_keys: List[str], y: float, w: int) -> None:
    item_w = 270
    total_w = len(active_keys) * item_w
    lx = (w - total_w) / 2.0 + 10
    for key in active_keys:
        col = COLORS[key]
        parts.append(f'<line x1="{lx:.1f}" y1="{y-4:.1f}" x2="{lx+24:.1f}" y2="{y-4:.1f}" stroke="{col}" stroke-width="2.8" />')
        parts.append(f'<circle cx="{lx+12:.1f}" cy="{y-4:.1f}" r="3.8" fill="{col}" />')
        parts.append(f'<text x="{lx+30:.1f}" y="{y:.1f}" class="legend">{html.escape(LABELS[key])}</text>')
        lx += item_w


def render_learning_curves(runs: Dict[str, List[dict]], out_path: Path) -> None:
    """Two-panel figure: (A) Zero-Sampling Eval SR, (B) Random-Sampling Eval SR."""
    W, H = 1180, 475
    parts = [_svg_header(W, H)]
    active_keys = [k for k in ("fpo++", "vanilla_fpo", "aspo") if k in runs]

    max_step_m = max(r["global_step"] / 1e6 for rows in runs.values() for r in rows)
    x_max = max(2.5, math.ceil(max_step_m * 1.03 * 2) / 2.0)

    parts.append(
        '<text x="590" y="28" class="title" text-anchor="middle">'
        'Track 1: TwoArmThreading Learning Curves (FPO++ vs. Vanilla FPO vs. ASPO)'
        '</text>'
    )
    parts.append(
        '<text x="590" y="47" class="subtitle" text-anchor="middle">'
        'Pretrained Base BC (6vqrn614_step_10000) | 60-ep eval every 5 iters (240k steps) | RTX 4090 (15 envs x 3200, mb24/ga3, seed=0)'
        '</text>'
    )
    _draw_legend(parts, active_keys, 72, W)

    panels = [
        ("eval_zero_sr", "(A) Zero-Sampling Eval Success Rate (%)", 72, 108, 500, 295),
        ("eval_random_sr", "(B) Random-Sampling Eval Success Rate (%)", 648, 108, 500, 295),
    ]

    for field, ptitle, x0, y0, pw, ph in panels:
        parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 - 12}" class="panel-title" text-anchor="middle">{html.escape(ptitle)}</text>')
        parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="{COLORS["panel_bg"]}" stroke="#D1D5DB" stroke-width="1" />')

        def map_x(step_m: float) -> float:
            return x0 + (step_m / x_max) * pw

        def map_y(pct: float) -> float:
            return y0 + ph - (pct / 105.0) * ph

        # Y grid
        for pct in [0, 20, 40, 60, 80, 100]:
            gy = map_y(pct)
            parts.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0+pw}" y2="{gy:.1f}" stroke="{COLORS["grid"]}" stroke-width="1" />')
            parts.append(f'<text x="{x0-8}" y="{gy+4:.1f}" class="tick" text-anchor="end">{pct}%</text>')

        # X grid
        tick_step = 1.0 if x_max >= 5.0 else 0.5
        t = 0.0
        while t <= x_max + 1e-6:
            gx = map_x(t)
            parts.append(f'<line x1="{gx:.1f}" y1="{y0}" x2="{gx:.1f}" y2="{y0+ph}" stroke="{COLORS["grid"]}" stroke-width="0.9" />')
            parts.append(f'<text x="{gx:.1f}" y="{y0+ph+18}" class="tick" text-anchor="middle">{t:.1f}M</text>')
            t += tick_step

        # Highlight 2.40M midpoint ablation reference when max > 3M
        if x_max > 3.0:
            x24 = map_x(2.4)
            parts.append(f'<line x1="{x24:.1f}" y1="{y0}" x2="{x24:.1f}" y2="{y0+ph}" stroke="#9CA3AF" stroke-width="1.1" stroke-dasharray="4,4" />')
            parts.append(f'<text x="{x24+4:.1f}" y="{y0+14:.1f}" class="val" fill="#6B7280">2.4M midpoint</text>')

        # Plot curves (raw faint + 3-pt smoothed bold)
        for key in active_keys:
            col = COLORS[key]
            pts = [(r["global_step"] / 1e6, r[field] * 100.0) for r in runs[key] if r.get(field) is not None]
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ys_sm = rolling_mean(ys, window=3)

            raw_poly = " ".join(f"{map_x(x):.1f},{map_y(y):.1f}" for x, y in zip(xs, ys))
            sm_poly = " ".join(f"{map_x(x):.1f},{map_y(y):.1f}" for x, y in zip(xs, ys_sm))
            parts.append(f'<polyline points="{raw_poly}" fill="none" stroke="{col}" stroke-width="1.3" opacity="0.32" />')
            parts.append(f'<polyline points="{sm_poly}" fill="none" stroke="{col}" stroke-width="2.7" />')

            for x, y in zip(xs, ys):
                parts.append(f'<circle cx="{map_x(x):.1f}" cy="{map_y(y):.1f}" r="2.7" fill="{col}" opacity="0.65" />')

            # Annotate final raw value
            fx, fy = map_x(xs[-1]), map_y(ys[-1])
            parts.append(f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="4.5" fill="{col}" stroke="#FFF" stroke-width="1.4" />')
            anchor = "end" if xs[-1] > x_max * 0.85 else "start"
            dx = -7 if anchor == "end" else 7
            parts.append(f'<text x="{fx+dx:.1f}" y="{fy-7:.1f}" class="val" text-anchor="{anchor}" fill="{col}">{ys[-1]:.1f}%</text>')

        parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 + ph + 38}" class="axis-label" text-anchor="middle">Environment Steps (Millions)</text>')

    parts.append(
        f'<text x="20" y="255" class="axis-label" text-anchor="middle" transform="rotate(-90 20 255)">Success Rate (%)</text>'
    )
    parts.append(
        f'<text x="590" y="{H - 14}" class="subtitle" text-anchor="middle">'
        'Bold lines = 3-eval moving average; faint lines &amp; dots = raw 60-ep eval points. '
        '200-ep @ 7.20M: FPO++ 92.5%/52.5% &gt; FPO-ASPO 85.0%/44.5% &gt; Vanilla FPO 68.0%/34.0%.'
        '</text>'
    )
    parts.append("</svg>\n")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def render_aspo_mechanism(runs: Dict[str, List[dict]], out_path: Path, max_iter: int = 150) -> None:
    """
    2x2 Mechanism Diagnosis Figure over Iterations 1..max_iter (0 -> 7.20M):
      (A) Rollout Training SR (%) — ~120 eps/iter low-noise learning speed
      (B) Pre-clip Actor Grad Norm
      (C) SPO Pullback Fraction Pr(r < 0.99 | A <= 0)
      (D) Policy Parameter Drift from Frozen Base BC ||theta - theta_BC||_2
    """
    W, H = 1200, 760
    parts = [_svg_header(W, H)]
    active_keys = [k for k in ("fpo++", "aspo", "vanilla_fpo") if k in runs]

    # Restrict to 1..max_iter for strict apples-to-apples mechanism comparison
    sub: Dict[str, List[dict]] = {
        k: [r for r in runs[k] if int(r["iteration"]) <= max_iter] for k in active_keys
    }
    max_m = max_iter * 0.048

    parts.append(
        f'<text x="600" y="28" class="title" text-anchor="middle">'
        f'Track 1 Mechanism Diagnosis: FPO++ vs. ASPO vs. Vanilla FPO (0 -&gt; {max_m:.2f}M)'
        '</text>'
    )
    parts.append(
        '<text x="600" y="47" class="subtitle" text-anchor="middle">'
        'TwoArmThreading | FPO++ (ppo) vs. FPO-ASPO (aspo, 0 -&gt; 7.2M) | Exact split-gradient &amp; ratio telemetry'
        '</text>'
    )
    _draw_legend(parts, active_keys, 72, W)

    # Panel geometry (2x2)
    pw, ph = 500, 265
    coords = [
        (78, 110),
        (662, 110),
        (78, 442),
        (662, 442),
    ]

    def draw_panel_frame(x0: float, y0: float, title: str, ylabel: str, y_ticks: List[Tuple[float, str]], y_min: float, y_max: float):
        parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 - 11}" class="panel-title" text-anchor="middle">{html.escape(title)}</text>')
        parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="{COLORS["panel_bg"]}" stroke="#D1D5DB" stroke-width="1" />')
        for val, lbl in y_ticks:
            gy = y0 + ph - ((val - y_min) / (y_max - y_min)) * ph
            dash = ' stroke-dasharray="3,3"' if val == 0 and y_min < 0 else ""
            scol = "#9CA3AF" if val == 0 and y_min < 0 else COLORS["grid"]
            parts.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0+pw}" y2="{gy:.1f}" stroke="{scol}" stroke-width="1"{dash} />')
            parts.append(f'<text x="{x0-8}" y="{gy+4:.1f}" class="tick" text-anchor="end">{html.escape(lbl)}</text>')
        x_ticks = [0, 30, 60, 90, 120, 150] if max_iter >= 100 else [0, 10, 20, 30, 40, 50]
        for it in x_ticks:
            gx = x0 + (it / max_iter) * pw
            parts.append(f'<line x1="{gx:.1f}" y1="{y0}" x2="{gx:.1f}" y2="{y0+ph}" stroke="{COLORS["grid"]}" stroke-width="0.8" />')
            parts.append(f'<text x="{gx:.1f}" y="{y0+ph+17}" class="tick" text-anchor="middle">{it} ({it*0.048:.1f}M)</text>')
        parts.append(f'<text x="{x0 - 50:.1f}" y="{y0 + ph/2:.1f}" class="axis-label" text-anchor="middle" transform="rotate(-90 {x0 - 50:.1f} {y0 + ph/2:.1f})">{html.escape(ylabel)}</text>')

    def map_pt(x0: float, y0: float, it: int, val: float, y_min: float, y_max: float) -> Tuple[float, float]:
        vc = max(y_min, min(y_max, val))
        px = x0 + (it / max_iter) * pw
        py = y0 + ph - ((vc - y_min) / (y_max - y_min)) * ph
        return px, py

    # ---- Panel (A): Rollout Train SR (%) ----
    x0, y0 = coords[0]
    y_min, y_max = 0.0, 65.0 if max_iter >= 100 else 38.0
    y_ticks_a = [(0, "0%"), (20, "20%"), (40, "40%"), (60, "60%")] if max_iter >= 100 else [(0, "0%"), (10, "10%"), (20, "20%"), (30, "30%")]
    draw_panel_frame(x0, y0, "(A) Rollout Training SR (~120 eps/iter)", "Train SR (%)",
                     y_ticks_a, y_min, y_max)
    for key in active_keys:
        col = COLORS[key]
        rows = sub[key]
        xs = [int(r["iteration"]) for r in rows]
        ys = [r["train_sr"] * 100.0 for r in rows]
        ys_sm = rolling_mean(ys, window=5)
        raw = " ".join(f"{map_pt(x0, y0, x, y, y_min, y_max)[0]:.1f},{map_pt(x0, y0, x, y, y_min, y_max)[1]:.1f}" for x, y in zip(xs, ys))
        sm = " ".join(f"{map_pt(x0, y0, x, y, y_min, y_max)[0]:.1f},{map_pt(x0, y0, x, y, y_min, y_max)[1]:.1f}" for x, y in zip(xs, ys_sm))
        parts.append(f'<polyline points="{raw}" fill="none" stroke="{col}" stroke-width="1.1" opacity="0.30" />')
        parts.append(f'<polyline points="{sm}" fill="none" stroke="{col}" stroke-width="2.6" />')
        mean_sr = statistics.mean(ys[1:]) if len(ys) > 1 else ys[0]
        fx, fy = map_pt(x0, y0, xs[-1], ys_sm[-1], y_min, y_max)
        parts.append(f'<text x="{fx-4:.1f}" y="{fy-8:.1f}" class="val" text-anchor="end" fill="{col}">mean {mean_sr:.1f}%</text>')

    # ---- Panel (B): Pre-Clip Actor Gradient Norm ----
    x0, y0 = coords[1]
    all_gn = [r["diag/actor_grad_norm_mean"] for k in active_keys for r in sub[k] if int(r["iteration"]) >= 2]
    y_min = 0.0
    y_max = max(1.4, math.ceil(max(all_gn, default=1.2) * 1.12 * 2) / 2.0)
    y_ticks_b = [(v, f"{v:.1f}") for v in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0] if v <= y_max + 1e-6]
    draw_panel_frame(x0, y0, "(B) Pre-Clip Actor Grad Norm (FPO++ / ASPO clip = 1.0)", "Mean ||grad||_2",
                     y_ticks_b, y_min, y_max)
    # Clip threshold reference line at 1.0
    _, y10 = map_pt(x0, y0, 0, 1.0, y_min, y_max)
    parts.append(f'<line x1="{x0}" y1="{y10:.1f}" x2="{x0+pw}" y2="{y10:.1f}" stroke="#EF4444" stroke-width="1.2" stroke-dasharray="5,4" />')
    parts.append(f'<text x="{x0+8}" y="{y10-5:.1f}" class="val" fill="#B91C1C">max_grad_norm = 1.0 clipping threshold</text>')
    for key in active_keys:
        col = COLORS[key]
        rows = [r for r in sub[key] if int(r["iteration"]) >= 2]
        xs = [int(r["iteration"]) for r in rows]
        ys = [r["diag/actor_grad_norm_mean"] for r in rows]
        ys_sm = rolling_mean(ys, window=3)
        raw = " ".join(f"{map_pt(x0, y0, x, y, y_min, y_max)[0]:.1f},{map_pt(x0, y0, x, y, y_min, y_max)[1]:.1f}" for x, y in zip(xs, ys))
        sm = " ".join(f"{map_pt(x0, y0, x, y, y_min, y_max)[0]:.1f},{map_pt(x0, y0, x, y, y_min, y_max)[1]:.1f}" for x, y in zip(xs, ys_sm))
        parts.append(f'<polyline points="{raw}" fill="none" stroke="{col}" stroke-width="1.1" opacity="0.30" />')
        parts.append(f'<polyline points="{sm}" fill="none" stroke="{col}" stroke-width="2.6" />')
        m_gn = statistics.mean(ys)
        fx, fy = map_pt(x0, y0, xs[-1], ys_sm[-1], y_min, y_max)
        parts.append(f'<text x="{fx-4:.1f}" y="{fy-8:.1f}" class="val" text-anchor="end" fill="{col}">mean {m_gn:.2f}</text>')

    # ---- Panel (C): SPO Pullback Fraction Pr(r < 0.99 | A <= 0) ----
    x0, y0 = coords[2]
    y_min, y_max = 0.0, 95.0 if max_iter >= 100 else 75.0
    y_ticks_c = [(0, "0%"), (20, "20%"), (40, "40%"), (60, "60%"), (80, "80%")] if max_iter >= 100 else [(0, "0%"), (20, "20%"), (40, "40%"), (60, "60%")]
    draw_panel_frame(x0, y0, "(C) Rubber-Band Pinning: Pr(r < 0.99 | A <= 0)", "Fraction (%)",
                     y_ticks_c, y_min, y_max)
    for key in active_keys:
        col = COLORS[key]
        rows = [r for r in sub[key] if int(r["iteration"]) >= 2]
        xs = [int(r["iteration"]) for r in rows]
        ys = [r["diag/neg_spo_pullback_frac"] * 100.0 for r in rows]
        ys_sm = rolling_mean(ys, window=3)
        raw = " ".join(f"{map_pt(x0, y0, x, y, y_min, y_max)[0]:.1f},{map_pt(x0, y0, x, y, y_min, y_max)[1]:.1f}" for x, y in zip(xs, ys))
        sm = " ".join(f"{map_pt(x0, y0, x, y, y_min, y_max)[0]:.1f},{map_pt(x0, y0, x, y, y_min, y_max)[1]:.1f}" for x, y in zip(xs, ys_sm))
        parts.append(f'<polyline points="{raw}" fill="none" stroke="{col}" stroke-width="1.1" opacity="0.30" />')
        parts.append(f'<polyline points="{sm}" fill="none" stroke="{col}" stroke-width="2.6" />')
        m_pb = statistics.mean(ys)
        fx, fy = map_pt(x0, y0, xs[-1], ys_sm[-1], y_min, y_max)
        parts.append(f'<text x="{fx-4:.1f}" y="{fy-8:.1f}" class="val" text-anchor="end" fill="{col}">mean {m_pb:.1f}%</text>')
    parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 + ph + 36}" class="axis-label" text-anchor="middle">Training Iteration (Env Steps)</text>')

    # ---- Panel (D): Parameter Drift from Initial Base BC ||theta - theta_BC||_2 ----
    x0, y0 = coords[3]
    max_d = max((r["diag/bc_param_l2_drift"] for rows in sub.values() for r in rows), default=2.5)
    y_min, y_max = 0.0, math.ceil(max_d * 1.15 * 2) / 2.0
    ticks_d = [(v, f"{v:.1f}") for v in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0] if v <= y_max + 1e-6]
    draw_panel_frame(x0, y0, "(D) Policy Parameter Drift ||theta - theta_BC||_2", "L2 Drift",
                     ticks_d, y_min, y_max)
    for key in active_keys:
        col = COLORS[key]
        rows = sub[key]
        xs = [int(r["iteration"]) for r in rows]
        ys = [r["diag/bc_param_l2_drift"] for r in rows]
        poly = " ".join(f"{map_pt(x0, y0, x, y, y_min, y_max)[0]:.1f},{map_pt(x0, y0, x, y, y_min, y_max)[1]:.1f}" for x, y in zip(xs, ys))
        parts.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.7" />')
        fx, fy = map_pt(x0, y0, xs[-1], ys[-1], y_min, y_max)
        parts.append(f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="4" fill="{col}" stroke="#FFF" stroke-width="1.2" />')
        parts.append(f'<text x="{fx-6:.1f}" y="{fy-7:.1f}" class="val" text-anchor="end" fill="{col}">{ys[-1]:.3f}</text>')
    parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 + ph + 36}" class="axis-label" text-anchor="middle">Training Iteration (Env Steps)</text>')

    # Bottom takeaway
    parts.append(
        f'<text x="600" y="{H - 14}" class="subtitle" text-anchor="middle">'
        'Over-Damped Pullback (0-&gt;7.20M): ASPO generates 1.88x larger pre-clip actor gradients (B) with 2.99x median ||g-||/||g+||, '
        'yet moves 31.7% LESS from Base BC (2.86 vs 4.19, D) and trails FPO++ by -7.5% Zero / -8.0% Rand at 7.20M.'
        '</text>'
    )
    parts.append("</svg>\n")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", type=Path, default=Path("results"))
    parser.add_argument("--out_dir", type=Path, default=Path("results/track1_figures"))
    args = parser.parse_args()

    runs = load_all_runs(args.results_root)
    if not runs:
        raise SystemExit(f"No Track 1 aspo_diag.jsonl files found under {args.results_root}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    f1 = args.out_dir / "fig1_track1_learning_curves.svg"
    f2 = args.out_dir / "fig2_aspo_mechanism_diagnosis.svg"
    render_learning_curves(runs, f1)
    render_aspo_mechanism(runs, f2, max_iter=150)

    print(f"Loaded runs: { {k: len(v) for k, v in runs.items()} }")
    print(f"Generated:\n  - {f1}\n  - {f2}")


if __name__ == "__main__":
    main()
