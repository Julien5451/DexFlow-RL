#!/usr/bin/env python3
"""
Pure-Python XML-validated SVG plotter for P0 Experiment 3:
Hardware-Deployable 6-Tier Tactile Observation Ladder & Sensor Non-Ideality Stress Matrix.
"""

from __future__ import annotations

import argparse
import html
import json
import xml.etree.ElementTree as ET
from pathlib import Path


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def plot_deployable_ladder(agg_json: Path, out_svg: Path) -> None:
    agg = json.loads(agg_json.read_text(encoding="utf-8"))
    tier_labels = {
        "T0_vision_prop": ("T0: Vision+Prop", "No tactile"),
        "T1_torque_only": ("T1: +Joint Torque", "Motor current"),
        "T2_normal_only": ("T2: +Normal Force", "Pressure-only"),
        "T3_normal_shear": ("T3: +Normal/Shear", "3-axis, no mu"),
        "T4_tactile_array": ("T4: +Taxel Array", "2x2 grid, no xyz"),
        "T5_oracle_privileged": ("T5: Sim Oracle", "True mu+ID+xyz"),
    }

    W, H = 1280, 560
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    s.append("""<style>
      .bg { fill: #ffffff; }
      .title { font: 700 20px "DejaVu Sans", Arial, sans-serif; fill: #0f172a; }
      .sub { font: 400 13px "DejaVu Sans", Arial, sans-serif; fill: #475569; }
      .lbl { font: 600 11.5px "DejaVu Sans", Arial, sans-serif; fill: #1e293b; }
      .sublbl { font: 400 10.5px "DejaVu Sans", Arial, sans-serif; fill: #64748b; }
      .val { font: 700 10.5px "DejaVu Sans", Arial, sans-serif; fill: #0f172a; }
      .tick { font: 400 11px "DejaVu Sans", Arial, sans-serif; fill: #64748b; }
      .grid { stroke: #e2e8f0; stroke-width: 1; }
      .axis { stroke: #64748b; stroke-width: 1.5; }
      .card { fill: #f8fafc; stroke: #cbd5e1; stroke-width: 1.2; rx: 8; }
    </style>""")
    s.append(f'<rect class="bg" x="0" y="0" width="{W}" height="{H}"/>')
    s.append('<text class="title" x="36" y="38">P0 Exp 3: Hardware-Deployable 6-Tier Tactile Ladder &amp; Sensor Non-Ideality Robustness</text>')
    s.append('<text class="sub" x="36" y="60">Progressively removing sim-privileged cheats (true friction mu, object geom ID, exact 3D contact xyz) under identical teacher distillation</text>')

    bars = [
        ("Nominal (Clean)", "nominal_mean", "#64748b"),
        ("Core Stress (Occ+Slip & Unseen Materials)", "core_stress_mean", "#0284c7"),
        ("5 Sensor Non-Idealities (Async/Sat/Drift/Drop/1x1)", "sensor_stress_mean", "#059669"),
    ]
    lx = 36
    for bl, _, col in bars:
        s.append(f'<rect x="{lx}" y="76" width="16" height="12" rx="3" fill="{col}"/>')
        s.append(f'<text class="lbl" x="{lx+22}" y="86">{esc(bl)}</text>')
        lx += 360

    s.append(f'<rect class="card" x="36" y="104" width="{W-72}" height="{H-124}"/>')
    px0, py0, pw, ph = 96, 134, W - 156, H - 230
    for t in (0, 20, 40, 60, 80, 100):
        y = py0 + ph - (t / 100.0) * ph
        s.append(f'<line class="grid" x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}"/>')
        s.append(f'<text class="tick" x="{px0-8}" y="{y+4:.1f}" text-anchor="end">{t}%</text>')
    s.append(f'<line class="axis" x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0+ph}"/>')
    s.append(f'<line class="axis" x1="{px0}" y1="{py0+ph}" x2="{px0+pw}" y2="{py0+ph}"/>')

    gw = pw / max(1, len(agg))
    bw = min(36.0, (gw - 26.0) / 3.0)
    for i, r in enumerate(agg):
        gx = px0 + (i + 0.5) * gw
        for bi, (_, key, col) in enumerate(bars):
            v = float(r.get(key, 0.0)) * 100.0
            bh = (v / 100.0) * ph
            bx = gx + (bi - 1.5) * (bw + 4) + 2
            by = py0 + ph - bh
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(bh, 1.5):.1f}" rx="3" fill="{col}"/>')
            s.append(f'<text class="val" x="{bx+bw/2:.1f}" y="{max(py0+12, by-5):.1f}" text-anchor="middle">{v:.1f}%</text>')
        l1, l2 = tier_labels.get(r["tier"], (r["tier"], ""))
        s.append(f'<text class="lbl" x="{gx:.1f}" y="{py0+ph+22:.1f}" text-anchor="middle">{esc(l1)}</text>')
        s.append(f'<text class="sublbl" x="{gx:.1f}" y="{py0+ph+38:.1f}" text-anchor="middle">{esc(l2)}</text>')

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
    args = ap.parse_args()
    plot_deployable_ladder(args.agg_json, args.out)


if __name__ == "__main__":
    main()
