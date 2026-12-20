#!/usr/bin/env python3
"""
Pure-Python XML-validated SVG plotter for P0 Experiment 1:
Independent Tactile vs. Joint-Torque Critic Ablation (B0 / BT / BQ / BTQ / Shuffle).
"""

from __future__ import annotations

import argparse
import html
import json
import xml.etree.ElementTree as ET
from pathlib import Path


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def plot_ablation(agg_json: Path, out_svg: Path, ckpt_tag: str = "best_balanced") -> None:
    records = [r for r in json.loads(agg_json.read_text(encoding="utf-8")) if r["ckpt_tag"] == ckpt_tag]
    if not records:
        records = json.loads(agg_json.read_text(encoding="utf-8"))

    arm_order = ["B0_vis_only", "B_shuffle", "BQ_torque_only", "BT_tactile_only", "BTQ_tactile_trq", "BTQ_clean30"]
    arm_labels = {
        "B0_vis_only": "B0\n(Vis+Prop)",
        "B_shuffle": "Shuffle\n(Zero-MI)",
        "BQ_torque_only": "BQ\n(+Torque)",
        "BT_tactile_only": "BT\n(+Tactile)",
        "BTQ_tactile_trq": "BTQ\n(+Tac+Trq)",
        "BTQ_clean30": "BTQ*\n(Clean 30%)",
    }
    recs = [next((r for r in records if r["arm"] == a), None) for a in arm_order]
    recs = [r for r in recs if r is not None]

    W, H = 1280, 520
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    s.append("""<style>
      .bg { fill: #ffffff; }
      .title { font: 700 20px "DejaVu Sans", Arial, sans-serif; fill: #0f172a; }
      .sub { font: 400 13px "DejaVu Sans", Arial, sans-serif; fill: #475569; }
      .lbl { font: 600 12px "DejaVu Sans", Arial, sans-serif; fill: #1e293b; }
      .val { font: 700 11px "DejaVu Sans", Arial, sans-serif; fill: #0f172a; }
      .tick { font: 400 11px "DejaVu Sans", Arial, sans-serif; fill: #64748b; }
      .grid { stroke: #e2e8f0; stroke-width: 1; }
      .axis { stroke: #64748b; stroke-width: 1.5; }
      .card { fill: #f8fafc; stroke: #cbd5e1; stroke-width: 1.2; rx: 8; }
    </style>""")
    s.append(f'<rect class="bg" x="0" y="0" width="{W}" height="{H}"/>')
    s.append('<text class="title" x="36" y="38">P0 Exp 1: Independent Tactile vs. Joint-Torque Privileged Critic Ablation</text>')
    s.append(f'<text class="sub" x="36" y="60">Fixed TwoStreamTactileCritic(31142, 156) width &amp; capacity across all arms (ckpt={esc(ckpt_tag)})</text>')

    metrics = [
        ("Nominal (Clean)", "nominal_mean", "nominal_sd", "#64748b"),
        ("All-7 Stress Mean", "stress7_mean", "stress7_sd", "#0284c7"),
        ("4-Occ/Compound Mean", "occ4_mean", "occ4_sd", "#059669"),
    ]
    lx = 36
    for mlbl, _, _, col in metrics:
        s.append(f'<rect x="{lx}" y="76" width="16" height="12" rx="3" fill="{col}"/>')
        s.append(f'<text class="lbl" x="{lx+22}" y="86">{esc(mlbl)}</text>')
        lx += 210

    s.append(f'<rect class="card" x="36" y="102" width="{W-72}" height="{H-122}"/>')
    px0, py0, pw, ph = 96, 132, W - 156, H - 216
    for t in (0, 20, 40, 60, 80, 100):
        y = py0 + ph - (t / 100.0) * ph
        s.append(f'<line class="grid" x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}"/>')
        s.append(f'<text class="tick" x="{px0-8}" y="{y+4:.1f}" text-anchor="end">{t}%</text>')
    s.append(f'<line class="axis" x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0+ph}"/>')
    s.append(f'<line class="axis" x1="{px0}" y1="{py0+ph}" x2="{px0+pw}" y2="{py0+ph}"/>')

    gw = pw / max(1, len(recs))
    bw = min(38.0, (gw - 26.0) / 3.0)
    for i, r in enumerate(recs):
        gx = px0 + (i + 0.5) * gw
        for mi, (_, mk, sdk, col) in enumerate(metrics):
            v = r.get(mk)
            if v is None:
                continue
            sr = float(v) * 100.0
            sd = float(r.get(sdk) or 0.0) * 100.0
            bh = (sr / 100.0) * ph
            bx = gx + (mi - 1.5) * (bw + 4) + 2
            by = py0 + ph - bh
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(bh, 1.5):.1f}" rx="3" fill="{col}"/>')
            if sd > 0:
                eh = (sd / 100.0) * ph
                s.append(f'<line x1="{bx+bw/2:.1f}" y1="{max(py0, by-eh):.1f}" x2="{bx+bw/2:.1f}" y2="{min(py0+ph, by+eh):.1f}" stroke="#0f172a" stroke-width="1.4"/>')
            s.append(f'<text class="val" x="{bx+bw/2:.1f}" y="{max(py0+12, by-5):.1f}" text-anchor="middle">{sr:.1f}%</text>')
        lbl_lines = arm_labels.get(r["arm"], r["arm"]).split("\n")
        for li, line in enumerate(lbl_lines):
            s.append(f'<text class="lbl" x="{gx:.1f}" y="{py0+ph+22+li*16:.1f}" text-anchor="middle">{esc(line)}</text>')

    s.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    svg_txt = "\n".join(s)
    ET.fromstring(svg_txt)
    out_svg.write_text(svg_txt, encoding="utf-8")
    print(f"[SVG OK] {out_svg}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agg_json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt_tag", type=str, default="best_balanced")
    args = ap.parse_args()
    plot_ablation(args.agg_json, args.out, args.ckpt_tag)


if __name__ == "__main__":
    main()
