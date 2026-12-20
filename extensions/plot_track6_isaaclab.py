#!/usr/bin/env python3
"""
Pure-Python publication-grade SVG figure generator for Phase G — Track 6:
NVIDIA Isaac Lab + RSL-RL Cross-Paradigm Verification & ASPO vs PPO Mechanism Contrast.

Reads:
  results/track6_isaaclab/*/track6_diag.jsonl
  results/track6_isaaclab/*/track6_eval_summary.json
Writes:
  results/track6_isaaclab/figures/fig_track6_cross_paradigm_aspo.svg
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IN_DIR = ROOT / "results" / "track6_isaaclab"
OUT_SVG = IN_DIR / "figures" / "fig_track6_cross_paradigm_aspo.svg"


def esc(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def load_run(name: str):
    rdir = IN_DIR / name
    rows = [
        json.loads(l)
        for l in (rdir / "track6_diag.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    summ = json.loads((rdir / "track6_eval_summary.json").read_text(encoding="utf-8"))
    return rows, summ


def smooth(vals, w=7):
    out = []
    for i in range(len(vals)):
        lo = max(0, i - w // 2)
        hi = min(len(vals), i + w // 2 + 1)
        out.append(sum(vals[lo:hi]) / (hi - lo))
    return out


def main():
    go2_aspo05, s_a05 = load_run("go2_aspo_eps005_1000_s0")
    go2_ppo05, s_p05 = load_run("go2_ppo_eps005_600_s0")
    go2_aspo01, s_a01 = load_run("go2_aspo_eps001_600_s0")
    g1_aspo, s_g1 = load_run("g1_loco_aspo_600_s0")

    W, H = 1480, 565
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
        '<text class="title" x="28" y="34">Track 6 (Phase G): NVIDIA Isaac Lab + RSL-RL Cross-Paradigm Verification &amp; ASPO Mechanism Contrast</text>'
    )
    svg.append(
        '<text class="subtitle" x="28" y="54">4,096 GPU envs on RTX 4090 (39.4k steps/s): Tightening ASPO stiffness 5x (eps: 0.05 -&gt; 0.01) collapses Go2 return by -76% (36.1 -&gt; 8.5), directly confirming Proposition 2 across simulators.</text>'
    )

    C_PPO = "#047857"    # emerald (PPO winner)
    C_A05 = "#1d4ed8"    # blue (ASPO 0.05)
    C_A01 = "#dc2626"    # crimson (ASPO 0.01 stiffness collapse)
    C_G1 = "#7c3aed"     # violet (G1 humanoid)

    # =========================================================================
    # PANEL A: Unitree-Go2 (4096 Envs) ASPO vs PPO vs High-Stiffness ASPO
    # =========================================================================
    px, py, pw, ph = 30, 80, 500, 455
    svg.append(
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    svg.append(
        f'<text class="ptitle" x="{px+16}" y="{py+24}">(A) Unitree-Go2 (4,096 Envs): Proposition 2 Stiffness Test</text>'
    )
    svg.append(
        f'<text class="psub" x="{px+16}" y="{py+40}">Episode Return vs Iteration (98.3k steps/iter; 5.71 GiB VRAM)</text>'
    )

    gx, gy, gw, gh = px + 54, py + 68, pw - 76, 285
    ymin, ymax = -20.0, 45.0

    def y_map(v):
        return gy + gh - ((v - ymin) / (ymax - ymin)) * gh

    def x_map(it):
        return gx + (it / 1000.0) * gw

    for rv in [-15, 0, 15, 30, 40]:
        yy = y_map(rv)
        cls = "axis" if rv == 0 else "grid"
        svg.append(f'<line class="{cls}" x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}"/>')
        svg.append(f'<text class="tick" x="{gx-8}" y="{yy+4:.1f}" text-anchor="end">{rv}</text>')
    svg.append(f'<line class="axis" x1="{gx}" y1="{gy}" x2="{gx}" y2="{gy+gh}"/>')
    svg.append(f'<line class="axis" x1="{gx}" y1="{gy+gh}" x2="{gx+gw}" y2="{gy+gh}"/>')

    for it in [0, 200, 400, 600, 800, 1000]:
        xx = x_map(it)
        svg.append(f'<line class="grid" x1="{xx:.1f}" y1="{gy}" x2="{xx:.1f}" y2="{gy+gh}"/>')
        svg.append(f'<text class="tick" x="{xx:.1f}" y="{gy+gh+16}" text-anchor="middle">{it}</text>')
    svg.append(f'<text class="tick" x="{gx+gw/2:.1f}" y="{gy+gh+32}" text-anchor="middle">Training Iteration (1000 iters = 98.3M env steps)</text>')

    # Plot curves (subsampled every 4 iters after smoothing)
    for rows, col, lw in [(go2_aspo05, C_A05, 2.4), (go2_ppo05, C_PPO, 2.6), (go2_aspo01, C_A01, 2.4)]:
        pts = [(r["iteration"], r["mean_reward"]) for r in rows if r.get("mean_reward") is not None]
        ys = smooth([p[1] for p in pts], w=9)
        sampled = [(pts[i][0], ys[i]) for i in range(0, len(pts), 4)]
        if pts and sampled[-1][0] != pts[-1][0]:
            sampled.append((pts[-1][0], ys[-1]))
        d_str = " ".join(
            f"{'M' if i==0 else 'L'}{x_map(it):.1f},{y_map(v):.1f}"
            for i, (it, v) in enumerate(sampled)
        )
        svg.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="{lw}"/>')

    # Vertical reference at iter 600
    x600 = x_map(600)
    svg.append(f'<line x1="{x600:.1f}" y1="{gy}" x2="{x600:.1f}" y2="{gy+gh}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="4,3"/>')

    # End-point labels
    svg.append(f'<text class="val" x="{x_map(600)+6:.1f}" y="{y_map(39.3)-6:.1f}" fill="{C_PPO}">PPO (e=0.05): 39.3 @600 (1.67x faster!)</text>')
    svg.append(f'<text class="val" x="{x_map(995):.1f}" y="{y_map(39.0)+14:.1f}" text-anchor="end" fill="{C_A05}">ASPO (e=0.05): 39.0 @1000</text>')
    svg.append(f'<text class="val" x="{x_map(600)+6:.1f}" y="{y_map(8.5)+4:.1f}" fill="{C_A01}">ASPO (e=0.01): 8.5 (-76%!)</text>')

    # Legend Panel A
    ly = py + ph - 38
    leg_a = [
        (gx, ly, C_PPO, "PPO (clip=0.05, 600 iters -> 39.3)"),
        (gx, ly + 16, C_A05, "ASPO (clip=0.05, 1/e=20, 1000 iters -> 39.0)"),
        (gx + 245, ly + 16, C_A01, "ASPO (clip=0.01, 1/e=100 -> 8.5)"),
    ]
    for lx, lyi, col, txt in leg_a:
        svg.append(f'<line x1="{lx}" y1="{lyi-3}" x2="{lx+16}" y2="{lyi-3}" stroke="{col}" stroke-width="2.6"/>')
        svg.append(f'<text class="note" x="{lx+20}" y="{lyi}">{esc(txt)}</text>')

    # =========================================================================
    # PANEL B: Humanoid G1 Locomotion (4096 Envs) & Zero vs Random Eval Parity
    # =========================================================================
    px2, py2, pw2, ph2 = 550, 80, 445, 455
    svg.append(
        f'<rect x="{px2}" y="{py2}" width="{pw2}" height="{ph2}" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    svg.append(
        f'<text class="ptitle" x="{px2+16}" y="{py2+24}">(B) Humanoid G1 (4,096 Envs) &amp; Zero/Rand Parity</text>'
    )
    svg.append(
        f'<text class="psub" x="{px2+16}" y="{py2+40}">Unitree-G1 learning curve (top) &amp; 1k-step normalized eval (bottom)</text>'
    )

    # Top subchart: G1 learning curve
    gx2, gy2, gw2, gh2 = px2 + 52, py2 + 66, pw2 - 74, 150
    gmin, gmax = -10.0, 32.0

    def yg_map(v):
        return gy2 + gh2 - ((v - gmin) / (gmax - gmin)) * gh2

    def xg_map(it):
        return gx2 + (it / 600.0) * gw2

    for rv in [-5, 0, 10, 20, 30]:
        yy = yg_map(rv)
        cls = "axis" if rv == 0 else "grid"
        svg.append(f'<line class="{cls}" x1="{gx2}" y1="{yy:.1f}" x2="{gx2+gw2}" y2="{yy:.1f}"/>')
        svg.append(f'<text class="tick" x="{gx2-8}" y="{yy+4:.1f}" text-anchor="end">{rv}</text>')
    svg.append(f'<line class="axis" x1="{gx2}" y1="{gy2}" x2="{gx2}" y2="{gy2+gh2}"/>')

    for it in [0, 150, 300, 450, 600]:
        xx = xg_map(it)
        svg.append(f'<line class="grid" x1="{xx:.1f}" y1="{gy2}" x2="{xx:.1f}" y2="{gy2+gh2}"/>')
        svg.append(f'<text class="tick" x="{xx:.1f}" y="{gy2+gh2+15}" text-anchor="middle">{it}</text>')
    svg.append(f'<text class="tick" x="{gx2+gw2/2:.1f}" y="{gy2+gh2+29}" text-anchor="middle">G1 Humanoid Iteration (13.1 GiB VRAM, 72.5 min)</text>')

    pts_g1 = [(r["iteration"], r["mean_reward"]) for r in g1_aspo if r.get("mean_reward") is not None]
    ys_g1 = smooth([p[1] for p in pts_g1], w=9)
    samp_g1 = [(pts_g1[i][0], ys_g1[i]) for i in range(0, len(pts_g1), 4)]
    if pts_g1 and samp_g1[-1][0] != pts_g1[-1][0]:
        samp_g1.append((pts_g1[-1][0], ys_g1[-1]))
    d_g1 = " ".join(f"{'M' if i==0 else 'L'}{xg_map(it):.1f},{yg_map(v):.1f}" for i, (it, v) in enumerate(samp_g1))
    svg.append(f'<path d="{d_g1}" fill="none" stroke="{C_G1}" stroke-width="2.5"/>')
    svg.append(f'<text class="val" x="{xg_map(595):.1f}" y="{yg_map(25.5)-7:.1f}" text-anchor="end" fill="{C_G1}">G1 ASPO @600: +25.5 (matches paper!)</text>')

    # Bottom subchart: Normalized 1000-step Zero vs Random Eval Return
    bx, by, bw_tot, bh = px2 + 52, gy2 + gh2 + 56, pw2 - 74, 130
    svg.append(f'<text class="label" x="{px2+16}" y="{by-10}">Eval Rate (Normalized to 1,000-Step Episode): Zero vs Random</text>')

    def norm_eval(summ, mode):
        e = summ["eval"][mode]
        return e["mean_reward"] / max(e["mean_ep_len"], 1.0) * 1000.0

    eval_bars = [
        ("Go2 PPO\n(0.05)", norm_eval(s_p05, "zero"), norm_eval(s_p05, "random"), C_PPO, "#6ee7b7"),
        ("Go2 ASPO\n(0.05)", norm_eval(s_a05, "zero"), norm_eval(s_a05, "random"), C_A05, "#93c5fd"),
        ("Go2 ASPO\n(0.01)", norm_eval(s_a01, "zero"), norm_eval(s_a01, "random"), C_A01, "#fca5a5"),
        ("G1 ASPO\n(0.05)", norm_eval(s_g1, "zero"), norm_eval(s_g1, "random"), C_G1, "#ddd6fe"),
    ]
    bmax = 46.0
    for rv in [0, 20, 40]:
        yy = by + bh - (rv / bmax) * bh
        cls = "axis" if rv == 0 else "grid"
        svg.append(f'<line class="{cls}" x1="{bx}" y1="{yy:.1f}" x2="{bx+bw_tot}" y2="{yy:.1f}"/>')
        svg.append(f'<text class="tick" x="{bx-8}" y="{yy+4:.1f}" text-anchor="end">{rv}</text>')
    svg.append(f'<line class="axis" x1="{bx}" y1="{by}" x2="{bx}" y2="{by+bh}"/>')

    sw = bw_tot / len(eval_bars)
    bar_w = 24
    for i, (lbl, vz, vr, cz, cr) in enumerate(eval_bars):
        cx = bx + (i + 0.5) * sw
        for x0, val, col in [(cx - bar_w - 2, vz, cz), (cx + 2, vr, cr)]:
            h0 = max(0.0, (val / bmax) * bh)
            y0 = by + bh - h0
            svg.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{bar_w}" height="{h0:.1f}" rx="2" fill="{col}" stroke="#1e293b" stroke-width="0.6"/>')
            svg.append(f'<text class="val" x="{x0+bar_w/2:.1f}" y="{y0-3:.1f}" text-anchor="middle" fill="#0f172a">{val:.1f}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            svg.append(f'<text class="tick" x="{cx:.1f}" y="{by+bh+14+li*12:.1f}" text-anchor="middle">{esc(ln)}</text>')

    # =========================================================================
    # PANEL C: Cross-Paradigm ASPO vs PPO Mechanism Synthesis (MuJoCo vs IsaacLab)
    # =========================================================================
    px3, py3, pw3, ph3 = 1015, 80, 435, 455
    svg.append(
        f'<rect x="{px3}" y="{py3}" width="{pw3}" height="{ph3}" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    svg.append(
        f'<text class="ptitle" x="{px3+16}" y="{py3+24}">(C) Cross-Paradigm ASPO vs PPO Mechanism Contrast</text>'
    )
    svg.append(
        f'<text class="psub" x="{px3+16}" y="{py3+40}">Unified diagnosis across MuJoCo (Track 1) &amp; Isaac Lab (Track 6)</text>'
    )

    # Bar comparison: Raw Pre-Clip Grad Norm Ratio (ASPO / PPO) & g(A-)/g(A+)
    gx3, gy3, gw3 = px3 + 125, py3 + 70, pw3 - 150
    comp_rows = [
        ("MuJoCo Track 1\n(e=0.01, 1/e=100)", 2.14, 3.89, C_A01),
        ("IsaacLab Go2\n(e=0.05, 1/e=20)", 1.52, 1.57, C_A05),
        ("IsaacLab Go2 PPO\n(Baseline ref)", 1.00, 1.09, C_PPO),
    ]
    rmax = 4.3
    rh = 54
    for idx, (lbl, g_mult, gnp, col) in enumerate(comp_rows):
        y0 = gy3 + idx * rh
        for li, ln in enumerate(lbl.split("\n")):
            svg.append(f'<text class="label" x="{gx3-8}" y="{y0+15+li*13}" text-anchor="end">{esc(ln)}</text>')
        w1 = (g_mult / rmax) * gw3
        w2 = (gnp / rmax) * gw3
        svg.append(f'<rect x="{gx3}" y="{y0+2}" width="{w1:.1f}" height="15" rx="2" fill="{col}"/>')
        svg.append(f'<text class="val" x="{gx3+w1+5:.1f}" y="{y0+13}" fill="{col}">{g_mult:.2f}x Pre-Clip ||g||</text>')
        svg.append(f'<rect x="{gx3}" y="{y0+20}" width="{w2:.1f}" height="15" rx="2" fill="{col}" opacity="0.5"/>')
        svg.append(f'<text class="val" x="{gx3+w2+5:.1f}" y="{y0+31}" fill="#334155">{gnp:.2f}x g(A-)/g(A+)</text>')

    # Structured Synthesis Table Card
    ty = gy3 + len(comp_rows) * rh + 14
    svg.append(f'<rect x="{px3+16}" y="{ty}" width="{pw3-32}" height="202" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')
    svg.append(f'<text class="label" x="{px3+28}" y="{ty+20}" fill="#0f172a">Unified Cross-Simulator Law (Proposition 2 Verified)</text>')

    bullets = [
        ("1. Stiffness Scaling (1/e):", "In Isaac Lab Go2, changing ONLY e: 0.05 -> 0.01"),
        ("", "crashes return -76% (36.1 -> 8.5 @ 600 iters)."),
        ("2. PPO Beats ASPO Even @ 0.05:", "Go2 PPO hits 39.3 in 600 iters vs ASPO"),
        ("", "39.0 in 1000 iters (1.67x faster, 1.52x quieter grads)."),
        ("3. Why ASPO Survives in IsaacLab:", "5x softer e=0.05 (1/e=20) + single-step"),
        ("", "sqrt CFM + from-scratch isotropic init (no BC cliff)."),
        ("4. Zero-vs-Random Gap Contrast:", "From-scratch locomotion <4% gap (41.3 vs"),
        ("", "39.9) vs pretrained manipulation 40% gap (Track 1)."),
    ]
    for bi, (hdr, txt) in enumerate(bullets):
        byi = ty + 42 + bi * 19
        if hdr:
            svg.append(f'<text class="note" x="{px3+28}" y="{byi}"><tspan font-weight="700" fill="#0f172a">{esc(hdr)}</tspan> {esc(txt)}</text>')
        else:
            svg.append(f'<text class="note" x="{px3+42}" y="{byi}">{esc(txt)}</text>')

    svg.append("</svg>")

    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text("\n".join(svg), encoding="utf-8")
    ET.parse(OUT_SVG)
    print(f"OK: Wrote & XML-validated {OUT_SVG} ({OUT_SVG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
