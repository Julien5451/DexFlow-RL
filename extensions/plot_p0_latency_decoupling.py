#!/usr/bin/env python3
"""
Pure-Python XML-validated SVG plotter for P0 Experiment 2:
Control Latency Phase-Alignment vs. Replanning Frequency Decoupling.
"""

from __future__ import annotations

import argparse
import html
import json
import xml.etree.ElementTree as ET
from pathlib import Path


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def plot_latency_decoupling(json_path: Path, out_svg: Path) -> None:
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    policies = list(dict.fromkeys(r["policy"] for r in rows))
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    strats = ["orig_0_16", "freq_0_14", "align_2_16"]
    strat_meta = {
        "orig_0_16": ("Original [0:16] (exec 16)", "#94a3b8"),
        "freq_0_14": ("Replan Freq Only [0:14] (exec 14)", "#f59e0b"),
        "align_2_16": ("Phase Aligned [2:16] (exec 14)", "#0284c7"),
    }
    lookup = {(r["policy"], r["condition"], r["strategy"]): r for r in rows}

    n_pol = max(1, len(policies))
    W = 1280
    panel_h = 340
    H = 120 + n_pol * panel_h

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    s.append("""<style>
      .bg { fill: #ffffff; }
      .title { font: 700 20px "DejaVu Sans", Arial, sans-serif; fill: #0f172a; }
      .sub { font: 400 13px "DejaVu Sans", Arial, sans-serif; fill: #475569; }
      .ptitle { font: 700 15px "DejaVu Sans", Arial, sans-serif; fill: #1e293b; }
      .lbl { font: 600 11px "DejaVu Sans", Arial, sans-serif; fill: #334155; }
      .val { font: 700 10.5px "DejaVu Sans", Arial, sans-serif; fill: #0f172a; }
      .tick { font: 400 11px "DejaVu Sans", Arial, sans-serif; fill: #64748b; }
      .grid { stroke: #e2e8f0; stroke-width: 1; }
      .axis { stroke: #64748b; stroke-width: 1.4; }
      .card { fill: #f8fafc; stroke: #cbd5e1; stroke-width: 1.2; rx: 8; }
    </style>""")
    s.append(f'<rect class="bg" x="0" y="0" width="{W}" height="{H}"/>')
    s.append('<text class="title" x="36" y="38">P0 Exp 2: Control Latency Phase-Alignment vs. Replanning Frequency Decoupling</text>')
    s.append('<text class="sub" x="36" y="60">Fixed H_pred=16 chunk: comparing [0:16] vs. [0:14] (higher replanning freq only) vs. [2:16] (stale-action phase alignment)</text>')

    # Legend
    lx = 36
    for st in strats:
        lbl, col = strat_meta[st]
        s.append(f'<rect x="{lx}" y="76" width="16" height="12" rx="3" fill="{col}"/>')
        s.append(f'<text class="lbl" x="{lx+22}" y="86">{esc(lbl)}</text>')
        lx += 270

    for p_idx, pol in enumerate(policies):
        cy = 104 + p_idx * panel_h
        s.append(f'<rect class="card" x="36" y="{cy}" width="{W-72}" height="{panel_h-18}"/>')
        s.append(f'<text class="ptitle" x="56" y="{cy+28}">Policy: {esc(pol)}</text>')

        px0, py0, pw, ph = 96, cy + 48, W - 156, panel_h - 116
        for t in (0, 25, 50, 75, 100):
            y = py0 + ph - (t / 100.0) * ph
            s.append(f'<line class="grid" x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}"/>')
            s.append(f'<text class="tick" x="{px0-8}" y="{y+4:.1f}" text-anchor="end">{t}%</text>')
        s.append(f'<line class="axis" x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0+ph}"/>')
        s.append(f'<line class="axis" x1="{px0}" y1="{py0+ph}" x2="{px0+pw}" y2="{py0+ph}"/>')

        gw = pw / max(1, len(conds))
        bw = min(36.0, (gw - 24.0) / 3.0)
        for ci, cond in enumerate(conds):
            gx = px0 + (ci + 0.5) * gw
            for si, st in enumerate(strats):
                r = lookup.get((pol, cond, st))
                if not r:
                    continue
                sr = r["success_rate"] * 100.0
                se = r["success_rate_se"] * 100.0
                bh = (sr / 100.0) * ph
                bx = gx + (si - 1.5) * (bw + 4) + 2
                by = py0 + ph - bh
                _, col = strat_meta[st]
                s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(bh, 1.5):.1f}" rx="3" fill="{col}"/>')
                # Error bar
                eh = (se / 100.0) * ph
                y_hi = max(py0, by - eh)
                y_lo = min(py0 + ph, by + eh)
                s.append(f'<line x1="{bx+bw/2:.1f}" y1="{y_hi:.1f}" x2="{bx+bw/2:.1f}" y2="{y_lo:.1f}" stroke="#0f172a" stroke-width="1.3"/>')
                s.append(f'<text class="val" x="{bx+bw/2:.1f}" y="{max(py0+10, y_hi-4):.1f}" text-anchor="middle">{sr:.0f}%</text>')
            short = cond.replace("delay_", "").replace("_0_50_100ms", " 0/50/100").replace("_jitter_framedrop", "+jit+drop")
            s.append(f'<text class="lbl" x="{gx:.1f}" y="{py0+ph+22:.1f}" text-anchor="middle">{esc(short)}</text>')

    s.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    svg_txt = "\n".join(s)
    ET.fromstring(svg_txt)
    out_svg.write_text(svg_txt, encoding="utf-8")
    print(f"[SVG OK] {out_svg}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    plot_latency_decoupling(args.json, args.out)


if __name__ == "__main__":
    main()
