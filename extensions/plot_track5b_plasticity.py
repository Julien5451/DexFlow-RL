#!/usr/bin/env python3
"""
Pure-Python publication-grade SVG figure generator for Phase F — Track 5B:
Under-Trained (step_1000) vs Converged (step_6000) BC-to-RL Plasticity Analysis on Can.

Reads:
  results/track5b_can_plasticity/pre_rl_probe/pre_rl_plasticity_probe.json
  results/track5b_can_plasticity/fpo++_can_early_step1000_s0/aspo_diag.jsonl
  results/track5b_can_plasticity/fpo++_can_late_step6000_s0/aspo_diag.jsonl
Writes:
  results/track5b_can_plasticity/figures/fig_track5b_bc_plasticity_vs_rl.svg
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IN_DIR = ROOT / "results" / "track5b_can_plasticity"
OUT_SVG = IN_DIR / "figures" / "fig_track5b_bc_plasticity_vs_rl.svg"


def esc(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    probe = json.loads(
        (IN_DIR / "pre_rl_probe" / "pre_rl_plasticity_probe.json").read_text(encoding="utf-8")
    )
    early = load_jsonl(IN_DIR / "fpo++_can_early_step1000_s0" / "aspo_diag.jsonl")
    late = load_jsonl(IN_DIR / "fpo++_can_late_step6000_s0" / "aspo_diag.jsonl")

    # Align on iterations 1..30 (early has 34, late has 29)
    early_c = [r for r in early if r["iteration"] <= 30]
    late_c = [r for r in late if r["iteration"] <= 30]
    max_it = 30

    W, H = 1480, 560
    svg = []
    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
    )
    svg.append(
        """<defs>
  <style>
    .bg { fill: #ffffff; }
    .title { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 18px; font-weight: 700; fill: #0f172a; }
    .subtitle { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 12px; fill: #475569; }
    .ptitle { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 14px; font-weight: 700; fill: #0f172a; }
    .psub { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 11px; fill: #64748b; }
    .axis { stroke: #334155; stroke-width: 1.2; }
    .grid { stroke: #e2e8f0; stroke-width: 1; stroke-dasharray: 3,3; }
    .tick { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10.5px; fill: #475569; }
    .label { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 11px; font-weight: 600; fill: #1e293b; }
    .val { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10px; font-weight: 700; }
    .note { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10px; fill: #334155; }
    .badge { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10px; font-weight: 700; }
  </style>
</defs>"""
    )
    svg.append(f'<rect class="bg" x="0" y="0" width="{W}" height="{H}"/>')

    svg.append(
        '<text class="title" x="28" y="34">Track 5B: Under-Trained (step_1000) vs. Converged (step_6000) BC-to-RL Plasticity Analysis (Can, FPO++)</text>'
    )
    svg.append(
        '<text class="subtitle" x="28" y="54">6k BC compresses action spread 3.14x yet loses ZERO RL plasticity (bc_drift 1.44 vs 1.37), lifting online Train SR to 86.7% &amp; Eval Rand SR to 88.3% (+56.6% over 1k BC).</text>'
    )

    C_EARLY = "#d97706"  # amber (step_1000)
    C_LATE = "#047857"   # emerald (step_6000)
    C_BLUE = "#1d4ed8"   # blue accent
    C_RED = "#dc2626"    # crimson

    # =========================================================================
    # PANEL A: Pre-RL Plasticity Probe (step_1000 vs step_6000)
    # =========================================================================
    px, py, pw, ph = 30, 80, 410, 450
    svg.append(
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    svg.append(
        f'<text class="ptitle" x="{px+16}" y="{py+24}">(A) Pre-RL Prior Sharpness Probe (64 States)</text>'
    )
    svg.append(
        f'<text class="psub" x="{px+16}" y="{py+40}">16 stochastic draws/state; normalized to step_1000 = 1.0x</text>'
    )

    p_early = probe[0]["plasticity_probe"]
    p_late = probe[1]["plasticity_probe"]
    j_early = probe[0]["eval_h16_random"]["action_jerk"]
    j_late = probe[1]["eval_h16_random"]["action_jerk"]

    metrics = [
        ("Action Coord Std", p_early["action_chunk_coord_std"], p_late["action_chunk_coord_std"], f"{p_early['action_chunk_coord_std']:.3f}", f"{p_late['action_chunk_coord_std']:.3f}"),
        ("Pairwise L2 Spread", p_early["chunk_pairwise_l2_spread"], p_late["chunk_pairwise_l2_spread"], f"{p_early['chunk_pairwise_l2_spread']:.2f}", f"{p_late['chunk_pairwise_l2_spread']:.2f}"),
        ("Self-CFM Scale", p_early["self_cfm_loss_mean"], p_late["self_cfm_loss_mean"], f"{p_early['self_cfm_loss_mean']:.2f}", f"{p_late['self_cfm_loss_mean']:.2f}"),
        ("Random Action Jerk", j_early, j_late, f"{j_early:.2f}", f"{j_late:.2f}"),
    ]

    gx, gy, gw = px + 122, py + 72, pw - 146
    row_h = 62
    for idx, (mname, ve, vl, se_str, sl_str) in enumerate(metrics):
        y0 = gy + idx * row_h
        ratio = ve / max(vl, 1e-6)
        svg.append(f'<text class="label" x="{gx-8}" y="{y0+22}" text-anchor="end">{esc(mname)}</text>')
        # Early = full width (0.78 * gw so label fits)
        w_max = gw * 0.72
        w_l = w_max * (vl / ve)
        svg.append(f'<rect x="{gx}" y="{y0+2}" width="{w_max:.1f}" height="16" rx="3" fill="{C_EARLY}"/>')
        svg.append(f'<text class="val" x="{gx+w_max+5:.1f}" y="{y0+14}" fill="{C_EARLY}">{se_str} (1.0x)</text>')
        svg.append(f'<rect x="{gx}" y="{y0+22}" width="{w_l:.1f}" height="16" rx="3" fill="{C_LATE}"/>')
        svg.append(f'<text class="val" x="{gx+w_l+5:.1f}" y="{y0+34}" fill="{C_LATE}">{sl_str} ({ratio:.2f}x lower)</text>')

    # Legend & insight card in Panel A
    cy = gy + len(metrics) * row_h + 12
    svg.append(f'<rect x="{px+16}" y="{cy}" width="{pw-32}" height="102" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')
    svg.append(f'<rect x="{px+28}" y="{cy+12}" width="12" height="10" rx="2" fill="{C_EARLY}"/>')
    svg.append(f'<text class="note" x="{px+44}" y="{cy+21}">BC step_1000 (H=16: 86% Z / 20% R)</text>')
    svg.append(f'<rect x="{px+28}" y="{cy+28}" width="12" height="10" rx="2" fill="{C_LATE}"/>')
    svg.append(f'<text class="note" x="{px+44}" y="{cy+37}">BC step_6000 (H=16: 90% Z / 48% R)</text>')
    svg.append(f'<text class="note" x="{px+28}" y="{cy+58}" font-weight="700" fill="#0f172a">Key Falsification:</text>')
    svg.append(f'<text class="note" x="{px+28}" y="{cy+74}">Wide 1k spread (6.36) is high-jerk noise (2.41),</text>')
    svg.append(f'<text class="note" x="{px+28}" y="{cy+89}">starving RL (9.6% train SR vs 59.5% for 6k!).</text>')

    # =========================================================================
    # PANEL B: Online FPO++ Learning Curves (Train SR, Eval Zero & Eval Rand)
    # =========================================================================
    px2, py2, pw2, ph2 = 460, 80, 520, 450
    svg.append(
        f'<rect x="{px2}" y="{py2}" width="{pw2}" height="{ph2}" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    svg.append(
        f'<text class="ptitle" x="{px2+16}" y="{py2+24}">(B) Online FPO++ Learning Curves (0 -&gt; 1.44M Steps)</text>'
    )
    svg.append(
        f'<text class="psub" x="{px2+16}" y="{py2+40}">Solid thick = Eval Zero, Dashed = Eval Rand (60 eps), Faint = Online Train SR</text>'
    )

    gx2, gy2, gw2, gh2 = px2 + 52, py2 + 68, pw2 - 74, 285
    for pct in [0, 20, 40, 60, 80, 100]:
        yy = gy2 + gh2 - (pct / 100.0) * gh2
        cls = "axis" if pct == 0 else "grid"
        svg.append(f'<line class="{cls}" x1="{gx2}" y1="{yy:.1f}" x2="{gx2+gw2}" y2="{yy:.1f}"/>')
        svg.append(f'<text class="tick" x="{gx2-8}" y="{yy+4:.1f}" text-anchor="end">{pct}%</text>')
    svg.append(f'<line class="axis" x1="{gx2}" y1="{gy2}" x2="{gx2}" y2="{gy2+gh2}"/>')

    def x_it(it):
        return gx2 + ((it - 1) / (max_it - 1)) * gw2

    for it in [1, 5, 10, 15, 20, 25, 30]:
        xx = x_it(it)
        svg.append(f'<line class="grid" x1="{xx:.1f}" y1="{gy2}" x2="{xx:.1f}" y2="{gy2+gh2}"/>')
        svg.append(f'<text class="tick" x="{xx:.1f}" y="{gy2+gh2+16}" text-anchor="middle">it {it}</text>')
    svg.append(f'<text class="tick" x="{gx2+gw2/2:.1f}" y="{gy2+gh2+32}" text-anchor="middle">FPO++ Iteration (48k env steps / iter)</text>')

    # Faint online train_sr curves
    for rows_c, col in [(early_c, C_EARLY), (late_c, C_LATE)]:
        d_tr = " ".join(
            f"{'M' if i==0 else 'L'}{x_it(r['iteration']):.1f},{gy2+gh2-r['train_sr']*gh2:.1f}"
            for i, r in enumerate(rows_c)
        )
        svg.append(f'<path d="{d_tr}" fill="none" stroke="{col}" stroke-width="1.6" opacity="0.45"/>')

    # Eval Zero & Eval Random curves
    for rows_c, col in [(early_c, C_EARLY), (late_c, C_LATE)]:
        ev_rows = [r for r in rows_c if r["eval_zero_sr"] is not None]
        d_z = " ".join(
            f"{'M' if i==0 else 'L'}{x_it(r['iteration']):.1f},{gy2+gh2-r['eval_zero_sr']*gh2:.1f}"
            for i, r in enumerate(ev_rows)
        )
        d_r = " ".join(
            f"{'M' if i==0 else 'L'}{x_it(r['iteration']):.1f},{gy2+gh2-r['eval_random_sr']*gh2:.1f}"
            for i, r in enumerate(ev_rows)
        )
        svg.append(f'<path d="{d_z}" fill="none" stroke="{col}" stroke-width="2.6"/>')
        svg.append(f'<path d="{d_r}" fill="none" stroke="{col}" stroke-width="2.4" stroke-dasharray="6,4"/>')
        for r in ev_rows:
            xx = x_it(r["iteration"])
            yz = gy2 + gh2 - r["eval_zero_sr"] * gh2
            yr = gy2 + gh2 - r["eval_random_sr"] * gh2
            svg.append(f'<circle cx="{xx:.1f}" cy="{yz:.1f}" r="4.2" fill="{col}" stroke="#ffffff" stroke-width="1.1"/>')
            svg.append(f'<rect x="{xx-3.6:.1f}" y="{yr-3.6:.1f}" width="7.2" height="7.2" fill="#ffffff" stroke="{col}" stroke-width="2"/>')

    # Annotations Panel B
    svg.append(f'<text class="val" x="{x_it(10):.1f}" y="{gy2 - 5:.1f}" text-anchor="middle" fill="{C_LATE}">6k Zero: 100.0%!</text>')
    svg.append(f'<text class="val" x="{x_it(25):.1f}" y="{gy2+gh2-0.883*gh2+14:.1f}" text-anchor="middle" fill="{C_LATE}">6k Rand: 88.3% (+36.6%)</text>')
    svg.append(f'<text class="val" x="{x_it(29):.1f}" y="{gy2+gh2-0.867*gh2-6:.1f}" text-anchor="end" fill="{C_LATE}">6k Train: 86.7%</text>')
    svg.append(f'<text class="val" x="{x_it(30):.1f}" y="{gy2+gh2-0.917*gh2+15:.1f}" text-anchor="end" fill="{C_EARLY}">1k Zero: 91.7%</text>')
    svg.append(f'<text class="val" x="{x_it(30):.1f}" y="{gy2+gh2-0.317*gh2-8:.1f}" text-anchor="end" fill="{C_EARLY}">1k Rand: 31.7% (-56.6%)</text>')

    # Legend Panel B
    ly2 = py2 + ph2 - 36
    svg.append(f'<line x1="{gx2}" y1="{ly2-3}" x2="{gx2+20}" y2="{ly2-3}" stroke="{C_LATE}" stroke-width="2.6"/>')
    svg.append(f'<text class="note" x="{gx2+25}" y="{ly2}">Late step_6000 (Zero / Rand dashed / Train faint)</text>')
    svg.append(f'<line x1="{gx2}" y1="{ly2+14}" x2="{gx2+20}" y2="{ly2+14}" stroke="{C_EARLY}" stroke-width="2.6"/>')
    svg.append(f'<text class="note" x="{gx2+25}" y="{ly2+17}">Early step_1000 (Zero / Rand dashed / Train faint)</text>')

    # =========================================================================
    # PANEL C: Plasticity & Gradient Mechanism Diagnostics
    # =========================================================================
    px3, py3, pw3, ph3 = 1000, 80, 450, 450
    svg.append(
        f'<rect x="{px3}" y="{py3}" width="{pw3}" height="{ph3}" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    svg.append(
        f'<text class="ptitle" x="{px3+16}" y="{py3+24}">(C) Parameter Plasticity &amp; Gradient Diagnostics</text>'
    )
    svg.append(
        f'<text class="psub" x="{px3+16}" y="{py3+40}">BC Parameter L2 Drift (top) &amp; Mean Mechanism Contrast (bottom)</text>'
    )

    # Top sub-chart: bc_param_l2_drift vs iteration
    gx3, gy3, gw3, gh3 = px3 + 52, py3 + 66, pw3 - 76, 150
    max_dr = 1.6
    for dv in [0.0, 0.4, 0.8, 1.2, 1.6]:
        yy = gy3 + gh3 - (dv / max_dr) * gh3
        cls = "axis" if dv == 0 else "grid"
        svg.append(f'<line class="{cls}" x1="{gx3}" y1="{yy:.1f}" x2="{gx3+gw3}" y2="{yy:.1f}"/>')
        svg.append(f'<text class="tick" x="{gx3-8}" y="{yy+4:.1f}" text-anchor="end">{dv:.1f}</text>')
    svg.append(f'<line class="axis" x1="{gx3}" y1="{gy3}" x2="{gx3}" y2="{gy3+gh3}"/>')
    svg.append(f'<text class="tick" x="{gx3+gw3/2:.1f}" y="{gy3+gh3+18}" text-anchor="middle">Iteration (1 -&gt; 30) | ||theta_t - theta_BC||_2</text>')

    def x_it3(it):
        return gx3 + ((it - 1) / (max_it - 1)) * gw3

    for rows_c, col in [(early_c, C_EARLY), (late_c, C_LATE)]:
        d_dr = " ".join(
            f"{'M' if i==0 else 'L'}{x_it3(r['iteration']):.1f},{gy3+gh3-(r['diag/bc_param_l2_drift']/max_dr)*gh3:.1f}"
            for i, r in enumerate(rows_c)
        )
        svg.append(f'<path d="{d_dr}" fill="none" stroke="{col}" stroke-width="2.5"/>')

    svg.append(f'<text class="val" x="{x_it3(29)-2:.1f}" y="{gy3+gh3-(1.439/max_dr)*gh3-6:.1f}" text-anchor="end" fill="{C_LATE}">6k Drift: 1.44 (No Freezing!)</text>')
    svg.append(f'<text class="val" x="{x_it3(30)-2:.1f}" y="{gy3+gh3-(1.369/max_dr)*gh3+14:.1f}" text-anchor="end" fill="{C_EARLY}">1k Drift: 1.37</text>')

    # Bottom summary table card in Panel C
    ty = gy3 + gh3 + 34
    svg.append(f'<rect x="{px3+16}" y="{ty}" width="{pw3-32}" height="178" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')
    svg.append(f'<text class="label" x="{px3+28}" y="{ty+20}" fill="#0f172a">Mechanism Summary (Iterations 2..29 Mean)</text>')

    # Table headers
    svg.append(f'<text class="tick" x="{px3+28}" y="{ty+40}" font-weight="700">Diagnostic Metric</text>')
    svg.append(f'<text class="tick" x="{px3+252}" y="{ty+40}" text-anchor="middle" font-weight="700" fill="{C_EARLY}">step_1000</text>')
    svg.append(f'<text class="tick" x="{px3+358}" y="{ty+40}" text-anchor="middle" font-weight="700" fill="{C_LATE}">step_6000</text>')
    svg.append(f'<line x1="{px3+26}" y1="{ty+46}" x2="{px3+pw3-26}" y2="{ty+46}" stroke="#cbd5e1" stroke-width="1"/>')

    trows = [
        ("On-Policy Train SR (start -> end)", "9.6% -> 35.1%", "59.5% -> 86.7%"),
        ("Eval Rand SR (start -> peak)", "15.0% -> 31.7%", "51.7% -> 88.3%"),
        ("Mean Grad Ratio g(A-)/g(A+)", "1.58 (imbalanced)", "1.07 (balanced)"),
        ("Mean Grad Cosine cos(g+, g-)", "+0.040", "+0.078 (cleaner)"),
        ("Old CFM Loss (iter 1 -> end)", "14.06 -> 9.62", "5.96 -> 2.90"),
        ("BC Param L2 Drift (end)", "1.369", "1.439 (full plasticity)"),
    ]
    for ri, (k, ve, vl) in enumerate(trows):
        ry = ty + 64 + ri * 19
        svg.append(f'<text class="note" x="{px3+28}" y="{ry}">{esc(k)}</text>')
        svg.append(f'<text class="val" x="{px3+252}" y="{ry}" text-anchor="middle" fill="{C_EARLY}">{esc(ve)}</text>')
        svg.append(f'<text class="val" x="{px3+358}" y="{ry}" text-anchor="middle" fill="{C_LATE}">{esc(vl)}</text>')

    svg.append("</svg>")

    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text("\n".join(svg), encoding="utf-8")
    ET.parse(OUT_SVG)
    print(f"OK: Wrote & XML-validated {OUT_SVG} ({OUT_SVG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
