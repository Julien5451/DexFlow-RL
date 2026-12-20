#!/usr/bin/env python3
"""
Pure-Python publication-grade SVG figure generator for Phase F — Track 5A:
Generative IL Objective, Augmentation & Temporal Backbone Ablation on Can.

Reads:
  results/track5a_il_ablation/*/track5a_run_summary.json
Writes:
  results/track5a_il_ablation/figures/fig_track5a_il_architecture_ablation.svg
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IN_DIR = ROOT / "results" / "track5a_il_ablation"
OUT_SVG = IN_DIR / "figures" / "fig_track5a_il_architecture_ablation.svg"


def esc(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def load_run(name: str):
    return json.loads((IN_DIR / name / "track5a_run_summary.json").read_text(encoding="utf-8"))


def get_ev(d, step):
    for e in d.get("eval_history", []):
        if e["step"] == step:
            return e
    raise KeyError(f"Missing step {step} in {d['run_name']}")


def main():
    runs = {
        k: load_run(k)
        for k in [
            "can_mlp_u_aug",
            "can_mlp_x0_aug",
            "can_mlp_eps_aug",
            "can_mlp_u_noaug",
            "can_resmlp_u_aug",
            "can_unet_128_u_aug",
            "can_unet_256_profile",
        ]
    }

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

    # Main Title
    svg.append(
        '<text class="title" x="28" y="34">Track 5A: Generative IL Parameterization, Augmentation &amp; Temporal Backbone Ablation (Can, 6k Steps)</text>'
    )
    svg.append(
        '<text class="subtitle" x="28" y="54">x0-prediction reaches 96%/96% (zero Zero-Rand gap) at 3k steps; geo-aug cuts jerk 1.94x; 1D-UNet suffers 71-83% FiLM bloat &amp; 10x ODE latency penalty.</text>'
    )

    C_U = "#1d4ed8"      # blue (u/u baseline)
    C_X0 = "#047857"     # emerald (x0/x0 winner)
    C_EPS = "#dc2626"    # crimson (u/eps)
    C_NOAUG = "#d97706"  # amber (no aug)
    C_RES = "#7c3aed"    # violet (resmlp)
    C_U128 = "#0e7490"   # cyan (unet 128)
    C_U256 = "#475569"   # slate (unet 256)

    # =========================================================================
    # PANEL A: Objective Parameterization Trajectory (1k -> 3k -> 6k)
    # =========================================================================
    px, py, pw, ph = 30, 80, 465, 455
    svg.append(
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    svg.append(
        f'<text class="ptitle" x="{px+16}" y="{py+24}">(A) Flow Target Parameterization (1k -&gt; 6k)</text>'
    )
    svg.append(
        f'<text class="psub" x="{px+16}" y="{py+40}">Solid = Zero-init (x0=0), Dashed = Random-init (x0~N(0,I)), 50 eps</text>'
    )

    gx, gy, gw, gh = px + 52, py + 70, pw - 76, 275
    for pct in [0, 20, 40, 60, 80, 100]:
        yy = gy + gh - (pct / 100.0) * gh
        cls = "axis" if pct == 0 else "grid"
        svg.append(f'<line class="{cls}" x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}"/>')
        svg.append(f'<text class="tick" x="{gx-8}" y="{yy+4:.1f}" text-anchor="end">{pct}%</text>')
    svg.append(f'<line class="axis" x1="{gx}" y1="{gy}" x2="{gx}" y2="{gy+gh}"/>')

    steps = [1000, 3000, 6000]
    s_pos = {1000: 0.10, 3000: 0.50, 6000: 0.90}
    for st in steps:
        xx = gx + s_pos[st] * gw
        svg.append(f'<line class="grid" x1="{xx:.1f}" y1="{gy}" x2="{xx:.1f}" y2="{gy+gh}"/>')
        svg.append(f'<text class="label" x="{xx:.1f}" y="{gy+gh+18}" text-anchor="middle">{st//1000}k steps</text>')

    param_series = [
        ("can_mlp_x0_aug", "zero", C_X0, "", "circle"),
        ("can_mlp_x0_aug", "random", C_X0, "5,4", "square"),
        ("can_mlp_u_aug", "zero", C_U, "", "circle"),
        ("can_mlp_u_aug", "random", C_U, "5,4", "square"),
        ("can_mlp_eps_aug", "zero", C_EPS, "", "circle"),
        ("can_mlp_eps_aug", "random", C_EPS, "5,4", "square"),
    ]
    for rkey, mode, col, dash, mkr in param_series:
        pts = []
        for st in steps:
            ev = get_ev(runs[rkey], st)[mode]
            xx = gx + s_pos[st] * gw
            yy = gy + gh - ev["success_rate"] * gh
            pts.append((xx, yy, ev["success_rate"], ev["success_rate_se"]))
        d_str = " ".join(f"{'M' if i==0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y, _, _) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="2.4"{da}/>')
        for x, y, val, se in pts:
            eh = se * gh
            svg.append(f'<line x1="{x:.1f}" y1="{max(gy, y-eh):.1f}" x2="{x:.1f}" y2="{min(gy+gh, y+eh):.1f}" stroke="{col}" stroke-width="1" opacity="0.45"/>')
            if mkr == "circle":
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
            else:
                svg.append(f'<rect x="{x-4:.1f}" y="{y-4:.1f}" width="8" height="8" fill="#ffffff" stroke="{col}" stroke-width="2"/>')

    # Clean non-overlapping callouts for Panel A
    ann_a = [
        (gx + s_pos[3000]*gw, gy + gh - 0.96*gh - 10, "x0/x0: 96% / 96% (0% gap!)", C_X0, "middle"),
        (gx + s_pos[6000]*gw - 4, gy + gh - 0.90*gh - 8, "u/u Zero: 90%", C_U, "end"),
        (gx + s_pos[6000]*gw - 4, gy + gh - 0.82*gh + 14, "x0: 82%/84%", C_X0, "end"),
        (gx + s_pos[6000]*gw - 4, gy + gh - 0.54*gh - 8, "u/u Rand: 54%", C_U, "end"),
        (gx + s_pos[6000]*gw - 4, gy + gh - 0.48*gh + 14, "u/eps Zero: 48%", C_EPS, "end"),
        (gx + s_pos[6000]*gw - 4, gy + gh - 0.06*gh - 8, "u/eps Rand: 6%", C_EPS, "end"),
    ]
    for ax, ay, txt, col, anc in ann_a:
        svg.append(f'<text class="val" x="{ax:.1f}" y="{ay:.1f}" text-anchor="{anc}" fill="{col}">{esc(txt)}</text>')

    # Legend for Panel A
    ly = py + ph - 52
    leg_a = [
        (gx, ly, C_X0, "", "x0/x0 (Clean Action)"),
        (gx + 150, ly, C_U, "", "u/u (Velocity, Official)"),
        (gx, ly + 18, C_EPS, "", "u/eps (Noise Target)"),
        (gx + 150, ly + 18, "#334155", "5,4", "Dashed = Random-init"),
    ]
    for lx, lyi, col, dash, txt in leg_a:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{lx}" y1="{lyi-3}" x2="{lx+20}" y2="{lyi-3}" stroke="{col}" stroke-width="2.4"{da}/>')
        svg.append(f'<text class="note" x="{lx+25}" y="{lyi}">{txt}</text>')
    svg.append(
        f'<text class="note" x="{gx}" y="{ly+38}" fill="#475569">Note: x0/x0 eliminates Zero-Rand gap, but has slightly lower straightness (0.974 vs 0.990).</text>'
    )

    # =========================================================================
    # PANEL B: Peak vs 6k SR Across All 6 Controlled Arms
    # =========================================================================
    px2, py2, pw2, ph2 = 515, 80, 480, 455
    svg.append(
        f'<rect x="{px2}" y="{py2}" width="{pw2}" height="{ph2}" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    svg.append(
        f'<text class="ptitle" x="{px2+16}" y="{py2+24}">(B) All 6 Arms @ 6k Steps (Zero vs Random SR)</text>'
    )
    svg.append(
        f'<text class="psub" x="{px2+16}" y="{py2+40}">Bars = 6k SR (+/-1 SE); Diamond = Peak Zero SR (at 3k if higher)</text>'
    )

    gx2, gy2, gw2, gh2 = px2 + 50, py2 + 70, pw2 - 68, 275
    for pct in [0, 20, 40, 60, 80, 100]:
        yy = gy2 + gh2 - (pct / 100.0) * gh2
        cls = "axis" if pct == 0 else "grid"
        svg.append(f'<line class="{cls}" x1="{gx2}" y1="{yy:.1f}" x2="{gx2+gw2}" y2="{yy:.1f}"/>')
        svg.append(f'<text class="tick" x="{gx2-8}" y="{yy+4:.1f}" text-anchor="end">{pct}%</text>')
    svg.append(f'<line class="axis" x1="{gx2}" y1="{gy2}" x2="{gx2}" y2="{gy2+gh2}"/>')

    bar_specs = [
        ("MLP\nu/u\nAug", "can_mlp_u_aug", C_U, "#93c5fd"),
        ("MLP\nx0/x0\nAug", "can_mlp_x0_aug", C_X0, "#6ee7b7"),
        ("MLP\nu/eps\nAug", "can_mlp_eps_aug", C_EPS, "#fca5a5"),
        ("MLP\nu/u\nNoAug", "can_mlp_u_noaug", C_NOAUG, "#fde68a"),
        ("ResMLP\nu/u\nAug", "can_resmlp_u_aug", C_RES, "#ddd6fe"),
        ("UNet128\nu/u\nAug", "can_unet_128_u_aug", C_U128, "#a5f3fc"),
    ]
    slot_w = gw2 / len(bar_specs)
    bw = 22
    gap = 4
    for i, (lbl, rkey, cz, cr) in enumerate(bar_specs):
        d = runs[rkey]
        ev6 = get_ev(d, 6000)
        vz, sez = ev6["zero"]["success_rate"], ev6["zero"]["success_rate_se"]
        vr, ser = ev6["random"]["success_rate"], ev6["random"]["success_rate_se"]
        peak_z = max(e["zero"]["success_rate"] for e in d["eval_history"])

        cx = gx2 + (i + 0.5) * slot_w
        xz = cx - bw - gap / 2
        xr = cx + gap / 2
        for x0, val, se, col in [(xz, vz, sez, cz), (xr, vr, ser, cr)]:
            bh = val * gh2
            y0 = gy2 + gh2 - bh
            svg.append(
                f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{col}" stroke="#1e293b" stroke-width="0.6"/>'
            )
            eh = se * gh2
            ey1 = max(gy2, y0 - eh)
            ey2 = min(gy2 + gh2, y0 + eh)
            mx = x0 + bw / 2
            svg.append(f'<line x1="{mx:.1f}" y1="{ey1:.1f}" x2="{mx:.1f}" y2="{ey2:.1f}" stroke="#0f172a" stroke-width="1.1"/>')
            svg.append(
                f'<text class="val" x="{mx:.1f}" y="{ey1 - 4:.1f}" text-anchor="middle" fill="#0f172a">{int(round(val*100))}%</text>'
            )

        # Peak diamond if peak_z > vz + 0.01
        if peak_z > vz + 0.015:
            mx = xz + bw / 2
            yp = gy2 + gh2 - peak_z * gh2
            svg.append(
                f'<polygon points="{mx:.1f},{yp-5:.1f} {mx+5:.1f},{yp:.1f} {mx:.1f},{yp+5:.1f} {mx-5:.1f},{yp:.1f}" fill="#f59e0b" stroke="#0f172a" stroke-width="1"/>'
            )
            svg.append(
                f'<text class="badge" x="{mx:.1f}" y="{yp-8:.1f}" text-anchor="middle" fill="#b45309">{int(round(peak_z*100))}%</text>'
            )

        for li, line in enumerate(lbl.split("\n")):
            svg.append(
                f'<text class="tick" x="{cx:.1f}" y="{gy2+gh2+16+li*12:.1f}" text-anchor="middle">{esc(line)}</text>'
            )

    # Bottom note in Panel B
    ly2 = py2 + ph2 - 36
    svg.append(f'<text class="note" x="{gx2}" y="{ly2}">• Geo-Aug lifts Zero SR +14% (76% -&gt; 90%) &amp; cuts Jerk 1.94x (0.241 -&gt; 0.124).</text>')
    svg.append(f'<text class="note" x="{gx2}" y="{ly2+16}">• ResMLP &amp; x0 peak at 3k (90%, 96%) then dip by 6k -&gt; over-training plasticity risk!</text>')

    # =========================================================================
    # PANEL C: Architecture Compute & FiLM Parameter Bloat Audit
    # =========================================================================
    px3, py3, pw3, ph3 = 1015, 80, 435, 455
    svg.append(
        f'<rect x="{px3}" y="{py3}" width="{pw3}" height="{ph3}" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    svg.append(
        f'<text class="ptitle" x="{px3+16}" y="{py3+24}">(C) Backbone Parameter Bloat &amp; ODE Latency Audit</text>'
    )
    svg.append(
        f'<text class="psub" x="{px3+16}" y="{py3+40}">Stacked parameter breakdown (FiLM conditioning vs core) &amp; B=1 ODE ms</text>'
    )

    arch_rows = [
        ("MLP [1024]x3\n(Official)", runs["can_mlp_u_aug"], C_U),
        ("ResMLP [1024]x3", runs["can_resmlp_u_aug"], C_RES),
        ("UNet [128,256,512]\n(Compact)", runs["can_unet_128_u_aug"], C_U128),
        ("UNet [256,512,1024]\n(Default)", runs["can_unet_256_profile"], C_U256),
    ]
    gx3, gy3, gw3 = px3 + 118, py3 + 76, pw3 - 142
    max_params = 225.0  # Million
    row_h = 56
    ch3 = len(arch_rows) * row_h

    for pv in [0, 50, 100, 150, 200]:
        xx = gx3 + (pv / max_params) * gw3
        cls = "axis" if pv == 0 else "grid"
        svg.append(f'<line class="{cls}" x1="{xx:.1f}" y1="{gy3-4}" x2="{xx:.1f}" y2="{gy3+ch3}"/>')
        svg.append(f'<text class="tick" x="{xx:.1f}" y="{gy3+ch3+15}" text-anchor="middle">{pv}M</text>')
    svg.append(f'<line class="axis" x1="{gx3}" y1="{gy3+ch3}" x2="{gx3+gw3}" y2="{gy3+ch3}"/>')
    svg.append(f'<text class="tick" x="{gx3+gw3/2:.1f}" y="{gy3+ch3+30}" text-anchor="middle">Total Parameters (Millions)</text>')

    for idx, (aname, d, col) in enumerate(arch_rows):
        tot = d["params"]["total_params"] / 1e6
        film = d["params"]["film_params"] / 1e6
        core = tot - film
        vram = d["peak_vram_gb"]
        ode_ms = d["ode_10step_b1_latency_ms"]
        step_ms = d["mean_step_ms"]

        y0 = gy3 + idx * row_h + 6
        lines = aname.split("\n")
        for li, ln in enumerate(lines):
            svg.append(f'<text class="label" x="{gx3-8}" y="{y0 + 13 + li*13}" text-anchor="end">{esc(ln)}</text>')

        w_core = (core / max_params) * gw3
        w_film = (film / max_params) * gw3
        svg.append(f'<rect x="{gx3}" y="{y0+2}" width="{w_core:.1f}" height="20" rx="2" fill="{col}"/>')
        if film > 0.1:
            svg.append(f'<rect x="{gx3+w_core:.1f}" y="{y0+2}" width="{w_film:.1f}" height="20" rx="2" fill="#ef4444" opacity="0.88"/>')
        lbl_x = gx3 + w_core + w_film + 5
        if tot > 180:
            # Place inside bar to avoid clipping right border
            svg.append(
                f'<text class="val" x="{gx3+w_core+w_film-5:.1f}" y="{y0+15}" text-anchor="end" fill="#ffffff">{tot:.1f}M ({film/tot*100:.0f}% FiLM)</text>'
            )
        elif film > 0.1:
            svg.append(
                f'<text class="val" x="{lbl_x:.1f}" y="{y0+15}" fill="#b91c1c">{tot:.1f}M ({film/tot*100:.0f}% FiLM)</text>'
            )
        else:
            svg.append(f'<text class="val" x="{lbl_x:.1f}" y="{y0+15}" fill="{col}">{tot:.1f}M (0% FiLM)</text>')

        # Second line: VRAM + Step ms + ODE ms
        svg.append(
            f'<text class="tick" x="{gx3+2}" y="{y0+36}">ODE B=1: <tspan font-weight="700" fill="#0f172a">{ode_ms:.1f} ms</tspan> | Train: {step_ms:.1f} ms/st | VRAM: {vram:.2f} GB</text>'
        )

    # Legend & Key Takeaway Card in Panel C
    cy = gy3 + ch3 + 46
    svg.append(f'<rect x="{px3+16}" y="{cy}" width="{pw3-32}" height="96" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')
    svg.append(f'<rect x="{px3+28}" y="{cy+12}" width="12" height="10" rx="2" fill="{C_U}"/>')
    svg.append(f'<text class="note" x="{px3+45}" y="{cy+21}">Core Network + ViT (0.38M)</text>')
    svg.append(f'<rect x="{px3+208}" y="{cy+12}" width="12" height="10" rx="2" fill="#ef4444" opacity="0.88"/>')
    svg.append(f'<text class="note" x="{px3+225}" y="{cy+21}">FiLM Conditioning Bloat</text>')

    takeaways = [
        "• UNet [256,512,1024]: 210.6M params (149.2M FiLM = 71%!), 9.9x slower ODE",
        "• UNet [128,256,512]: 90.3M (83% FiLM!), 10.4x slower ODE, -16% Zero SR",
        "• MLP [1024]x3: Pareto-optimal for online RL (13.4M, 5.7ms ODE, 0.92 GB)",
    ]
    for bi, btxt in enumerate(takeaways):
        svg.append(f'<text class="note" x="{px3+28}" y="{cy+42 + bi*16}">{esc(btxt)}</text>')

    svg.append("</svg>")

    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text("\n".join(svg), encoding="utf-8")
    ET.parse(OUT_SVG)
    print(f"OK: Wrote & XML-validated {OUT_SVG} ({OUT_SVG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
