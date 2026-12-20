#!/usr/bin/env python3
"""
Pure-Python publication-grade SVG figure generator for Phase F — Track 5C:
RL-to-BC Policy Self-Distillation & Data Flywheel on TwoArmThreading.

Reads:
  results/track5c_threading_distill/distill_results.json
Writes:
  results/track5c_threading_distill/figures/fig_track5c_rl_to_bc_distillation_flywheel.svg
"""

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IN_JSON = ROOT / "results" / "track5c_threading_distill" / "distill_results.json"
OUT_SVG = (
    ROOT
    / "results"
    / "track5c_threading_distill"
    / "figures"
    / "fig_track5c_rl_to_bc_distillation_flywheel.svg"
)


def esc(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def find_row(rows, policy, horizon, k, mode):
    for r in rows:
        if (
            r["policy"] == policy
            and r["n_action_steps"] == horizon
            and r["sampling_steps"] == k
            and r["sampling_mode"] == mode
        ):
            return r
    raise KeyError(f"Missing row: {(policy, horizon, k, mode)}")


def main():
    data = json.loads(IN_JSON.read_text(encoding="utf-8"))
    rows = data["eval_rows"]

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

    # Main Title
    svg.append(
        '<text class="title" x="28" y="34">Track 5C: RL-to-BC Policy Self-Distillation &amp; Data Flywheel (TwoArmThreading, 300 Filtered RL Episodes)</text>'
    )
    svg.append(
        '<text class="subtitle" x="28" y="54">Distilling FPO++ (7.2M) into a clean supervised CFM student breaks RL&apos;s H=16 horizon lock-in (+66% Zero / +60% Rand at H=8) and cuts action jerk by 8.2x (253s, 2.05 GiB VRAM).</text>'
    )

    # Colors
    C_TEACH_Z = "#1d4ed8"   # deep blue
    C_TEACH_R = "#93c5fd"   # light blue
    C_STUD_Z = "#047857"    # emerald
    C_STUD_R = "#6ee7b7"    # mint
    C_FLY_Z = "#b45309"     # amber
    C_FLY_R = "#fcd34d"     # light amber
    C_BASE_Z = "#64748b"    # slate
    C_BASE_R = "#cbd5e1"    # light slate
    C_ALERT = "#dc2626"     # crimson

    # =========================================================================
    # PANEL A: Horizon Recovery & Data Flywheel (Grouped Bar Chart)
    # =========================================================================
    px, py, pw, ph = 30, 80, 540, 445
    svg.append(
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    svg.append(
        f'<text class="ptitle" x="{px+16}" y="{py+24}">(A) Horizon Recovery (H=16 vs H=8) &amp; Data Flywheel</text>'
    )
    svg.append(
        f'<text class="psub" x="{px+16}" y="{py+40}">100 episodes/mode (K=10 ODE steps); error bars show +/-1 SE</text>'
    )

    gx, gy, gw, gh = px + 52, py + 70, pw - 72, 275
    # Grid lines 0..100%
    for pct in [0, 20, 40, 60, 80, 100]:
        yy = gy + gh - (pct / 100.0) * gh
        cls = "axis" if pct == 0 else "grid"
        svg.append(f'<line class="{cls}" x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}"/>')
        svg.append(f'<text class="tick" x="{gx-8}" y="{yy+4:.1f}" text-anchor="end">{pct}%</text>')
    svg.append(f'<line class="axis" x1="{gx}" y1="{gy}" x2="{gx}" y2="{gy+gh}"/>')

    # Groups for Panel A
    groups = [
        ("Base BC\n(H=16)", 0.16, 0.0367, 0.05, 0.0218, C_BASE_Z, C_BASE_R, False),
        (
            "BC-Init\nStudent\n(H=16)",
            find_row(rows, "Student_BCInit_UnfrozenViT", 16, 10, "zero")["success_rate"],
            find_row(rows, "Student_BCInit_UnfrozenViT", 16, 10, "zero")["success_rate_se"],
            find_row(rows, "Student_BCInit_UnfrozenViT", 16, 10, "random")["success_rate"],
            find_row(rows, "Student_BCInit_UnfrozenViT", 16, 10, "random")["success_rate_se"],
            C_FLY_Z,
            C_FLY_R,
            False,
        ),
        (
            "Teacher\nFPO++\n(H=16)",
            find_row(rows, "Teacher_FPO++_7.2M", 16, 10, "zero")["success_rate"],
            find_row(rows, "Teacher_FPO++_7.2M", 16, 10, "zero")["success_rate_se"],
            find_row(rows, "Teacher_FPO++_7.2M", 16, 10, "random")["success_rate"],
            find_row(rows, "Teacher_FPO++_7.2M", 16, 10, "random")["success_rate_se"],
            C_TEACH_Z,
            C_TEACH_R,
            False,
        ),
        (
            "Student\nUnf-ViT\n(H=16)",
            find_row(rows, "Student_FPOInit_UnfrozenViT", 16, 10, "zero")["success_rate"],
            find_row(rows, "Student_FPOInit_UnfrozenViT", 16, 10, "zero")["success_rate_se"],
            find_row(rows, "Student_FPOInit_UnfrozenViT", 16, 10, "random")["success_rate"],
            find_row(rows, "Student_FPOInit_UnfrozenViT", 16, 10, "random")["success_rate_se"],
            C_STUD_Z,
            C_STUD_R,
            False,
        ),
        (
            "Teacher\nFPO++\n(H=8)",
            find_row(rows, "Teacher_FPO++_7.2M", 8, 10, "zero")["success_rate"],
            find_row(rows, "Teacher_FPO++_7.2M", 8, 10, "zero")["success_rate_se"],
            find_row(rows, "Teacher_FPO++_7.2M", 8, 10, "random")["success_rate"],
            find_row(rows, "Teacher_FPO++_7.2M", 8, 10, "random")["success_rate_se"],
            C_TEACH_Z,
            C_TEACH_R,
            True,
        ),
        (
            "Student\nUnf-ViT\n(H=8)",
            find_row(rows, "Student_FPOInit_UnfrozenViT", 8, 10, "zero")["success_rate"],
            find_row(rows, "Student_FPOInit_UnfrozenViT", 8, 10, "zero")["success_rate_se"],
            find_row(rows, "Student_FPOInit_UnfrozenViT", 8, 10, "random")["success_rate"],
            find_row(rows, "Student_FPOInit_UnfrozenViT", 8, 10, "random")["success_rate_se"],
            C_STUD_Z,
            C_STUD_R,
            True,
        ),
    ]

    # Divider between H=16 and H=8
    slot_w = gw / len(groups)
    div_x = gx + 4 * slot_w
    svg.append(
        f'<rect x="{div_x + 2:.1f}" y="{gy-6}" width="{2*slot_w - 4:.1f}" height="{gh+6}" rx="6" fill="#ecfdf5" opacity="0.65"/>'
    )
    svg.append(
        f'<line x1="{div_x:.1f}" y1="{gy-8}" x2="{div_x:.1f}" y2="{gy+gh+4}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,3"/>'
    )
    svg.append(
        f'<text class="badge" x="{div_x + slot_w:.1f}" y="{gy+10}" text-anchor="middle" fill="#047857">H=8 Closed-Loop</text>'
    )

    bw = 23
    gap = 4
    for i, (lbl, vz, sez, vr, ser, cz, cr, is_h8) in enumerate(groups):
        cx = gx + (i + 0.5) * slot_w
        xz = cx - bw - gap / 2
        xr = cx + gap / 2
        for x0, val, se, col in [(xz, vz, sez, cz), (xr, vr, ser, cr)]:
            bh = val * gh
            y0 = gy + gh - bh
            svg.append(
                f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{col}" stroke="#1e293b" stroke-width="0.6"/>'
            )
            # Error bar
            eh = se * gh
            ey1 = max(gy, y0 - eh)
            ey2 = min(gy + gh, y0 + eh)
            mx = x0 + bw / 2
            svg.append(f'<line x1="{mx:.1f}" y1="{ey1:.1f}" x2="{mx:.1f}" y2="{ey2:.1f}" stroke="#0f172a" stroke-width="1.2"/>')
            svg.append(f'<line x1="{mx-3:.1f}" y1="{ey1:.1f}" x2="{mx+3:.1f}" y2="{ey1:.1f}" stroke="#0f172a" stroke-width="1.2"/>')
            svg.append(f'<line x1="{mx-3:.1f}" y1="{ey2:.1f}" x2="{mx+3:.1f}" y2="{ey2:.1f}" stroke="#0f172a" stroke-width="1.2"/>')
            # Value text
            svg.append(
                f'<text class="val" x="{mx:.1f}" y="{ey1 - 4:.1f}" text-anchor="middle" fill="#0f172a">{int(round(val*100))}%</text>'
            )

        # Multi-line x label
        lines = lbl.split("\n")
        for li, line in enumerate(lines):
            svg.append(
                f'<text class="tick" x="{cx:.1f}" y="{gy + gh + 16 + li*12:.1f}" text-anchor="middle">{esc(line)}</text>'
            )

    # Callout badge on H=8 jump
    svg.append(
        f'<rect x="{div_x + 8:.1f}" y="{gy + 16}" width="144" height="20" rx="4" fill="#047857"/>'
    )
    svg.append(
        f'<text class="badge" x="{div_x + 80:.1f}" y="{gy + 30}" text-anchor="middle" fill="#ffffff">+66% Zero / +60% Rand!</text>'
    )

    # Legend for Panel A
    ly = py + ph - 26
    svg.append(f'<rect x="{gx}" y="{ly-9}" width="11" height="11" rx="2" fill="{C_TEACH_Z}" stroke="#1e293b" stroke-width="0.5"/>')
    svg.append(f'<text class="note" x="{gx+15}" y="{ly}">Dark = Zero-Init (x0=0)</text>')
    svg.append(f'<rect x="{gx+158}" y="{ly-9}" width="11" height="11" rx="2" fill="{C_TEACH_R}" stroke="#1e293b" stroke-width="0.5"/>')
    svg.append(f'<text class="note" x="{gx+173}" y="{ly}">Light = Random-Init (x0~N(0,I))</text>')
    svg.append(f'<rect x="{gx+352}" y="{ly-9}" width="11" height="11" rx="2" fill="{C_FLY_Z}" stroke="#1e293b" stroke-width="0.5"/>')
    svg.append(f'<text class="note" x="{gx+367}" y="{ly}">Pure BC Flywheel</text>')

    # =========================================================================
    # PANEL B: Few-Step ODE Acceleration (K in {1, 2, 5, 10}, H=16)
    # =========================================================================
    px2, py2, pw2, ph2 = 590, 80, 445, 445
    svg.append(
        f'<rect x="{px2}" y="{py2}" width="{pw2}" height="{ph2}" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    svg.append(
        f'<text class="ptitle" x="{px2+16}" y="{py2+24}">(B) Few-Step ODE Sweep (K = 1, 2, 5, 10; H=16)</text>'
    )
    svg.append(
        f'<text class="psub" x="{px2+16}" y="{py2+40}">60 eps (K=1,2,5) &amp; 100 eps (K=10); B=1 latency 3.4 -&gt; 7.4 ms</text>'
    )

    gx2, gy2, gw2, gh2 = px2 + 52, py2 + 70, pw2 - 76, 275
    for pct in [0, 20, 40, 60, 80, 100]:
        yy = gy2 + gh2 - (pct / 100.0) * gh2
        cls = "axis" if pct == 0 else "grid"
        svg.append(f'<line class="{cls}" x1="{gx2}" y1="{yy:.1f}" x2="{gx2+gw2}" y2="{yy:.1f}"/>')
        svg.append(f'<text class="tick" x="{gx2-8}" y="{yy+4:.1f}" text-anchor="end">{pct}%</text>')
    svg.append(f'<line class="axis" x1="{gx2}" y1="{gy2}" x2="{gx2}" y2="{gy2+gh2}"/>')

    ks = [1, 2, 5, 10]
    k_pos = {1: 0.08, 2: 0.36, 5: 0.66, 10: 0.94}
    k_lat = {1: "3.4 ms", 2: "3.8 ms", 5: "5.1 ms", 10: "7.4 ms"}
    for k in ks:
        xx = gx2 + k_pos[k] * gw2
        svg.append(f'<line class="grid" x1="{xx:.1f}" y1="{gy2}" x2="{xx:.1f}" y2="{gy2+gh2}"/>')
        svg.append(f'<text class="label" x="{xx:.1f}" y="{gy2+gh2+16}" text-anchor="middle">K={k}</text>')
        svg.append(f'<text class="tick" x="{xx:.1f}" y="{gy2+gh2+30}" text-anchor="middle">{k_lat[k]}</text>')

    series_specs = [
        ("Teacher_FPO++_7.2M", "zero", C_TEACH_Z, "", "circle", "Teacher Zero"),
        ("Teacher_FPO++_7.2M", "random", C_TEACH_Z, "5,4", "square", "Teacher Rand"),
        ("Student_FPOInit_UnfrozenViT", "zero", C_STUD_Z, "", "circle", "Student Zero"),
        ("Student_FPOInit_UnfrozenViT", "random", C_STUD_Z, "5,4", "square", "Student Rand"),
    ]

    for pol, mode, col, dash, marker, _ in series_specs:
        pts = []
        for k in ks:
            r = find_row(rows, pol, 16, k, mode)
            xx = gx2 + k_pos[k] * gw2
            yy = gy2 + gh2 - r["success_rate"] * gh2
            pts.append((xx, yy, r["success_rate"], r["success_rate_se"], k))
        d_str = " ".join(f"{'M' if idx==0 else 'L'}{x:.1f},{y:.1f}" for idx, (x, y, _, _, _) in enumerate(pts))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="2.4"{dash_attr}/>')
        for x, y, val, se, k in pts:
            eh = se * gh2
            svg.append(f'<line x1="{x:.1f}" y1="{max(gy2, y-eh):.1f}" x2="{x:.1f}" y2="{min(gy2+gh2, y+eh):.1f}" stroke="{col}" stroke-width="1" opacity="0.55"/>')
            if marker == "circle":
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
            else:
                svg.append(f'<rect x="{x-4:.1f}" y="{y-4:.1f}" width="8" height="8" fill="#ffffff" stroke="{col}" stroke-width="2"/>')

    # Smart non-overlapping annotations on key points
    annots = [
        (gx2 + k_pos[1]*gw2 + 8, gy2 + gh2 - 0.633*gh2 - 6, "63.3% (+18.3%)", C_STUD_Z, "start"),
        (gx2 + k_pos[1]*gw2 + 8, gy2 + gh2 - 0.45*gh2 + 12, "45.0%", C_TEACH_Z, "start"),
        (gx2 + k_pos[2]*gw2, gy2 + gh2 - 0.883*gh2 - 10, "88.3%", C_TEACH_Z, "middle"),
        (gx2 + k_pos[2]*gw2 + 8, gy2 + gh2 - 0.717*gh2 - 8, "71.7% (K=2 peak)", C_TEACH_Z, "start"),
        (gx2 + k_pos[2]*gw2 + 8, gy2 + gh2 - 0.65*gh2 + 14, "65.0% (5% gap)", C_STUD_Z, "start"),
        (gx2 + k_pos[10]*gw2 - 6, gy2 + gh2 - 0.89*gh2 - 8, "89%", C_TEACH_Z, "end"),
        (gx2 + k_pos[10]*gw2 - 6, gy2 + gh2 - 0.81*gh2 + 14, "81%", C_STUD_Z, "end"),
    ]
    for ax, ay, txt, col, anc in annots:
        svg.append(f'<text class="val" x="{ax:.1f}" y="{ay:.1f}" text-anchor="{anc}" fill="{col}">{esc(txt)}</text>')

    # Legend for Panel B
    ly2 = py2 + ph2 - 38
    leg_b = [
        (gx2, ly2, C_TEACH_Z, "", "Teacher Zero"),
        (gx2 + 120, ly2, C_TEACH_Z, "5,4", "Teacher Rand"),
        (gx2, ly2 + 18, C_STUD_Z, "", "Student Zero"),
        (gx2 + 120, ly2 + 18, C_STUD_Z, "5,4", "Student Rand"),
    ]
    for lx, lyi, col, dash, txt in leg_b:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{lx}" y1="{lyi-3}" x2="{lx+22}" y2="{lyi-3}" stroke="{col}" stroke-width="2.4"{da}/>')
        svg.append(f'<text class="note" x="{lx+27}" y="{lyi}">{txt}</text>')

    # =========================================================================
    # PANEL C: Trajectory Smoothness (Action Jerk) & Flow Straightness
    # =========================================================================
    px3, py3, pw3, ph3 = 1055, 80, 395, 445
    svg.append(
        f'<rect x="{px3}" y="{py3}" width="{pw3}" height="{ph3}" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    svg.append(
        f'<text class="ptitle" x="{px3+16}" y="{py3+24}">(C) Trajectory Smoothness &amp; Flow Straightness</text>'
    )
    svg.append(
        f'<text class="psub" x="{px3+16}" y="{py3+40}">Zero-init Action Jerk ||d2a/dt2|| (lower is smoother) &amp; ODE Straightness</text>'
    )

    # Horizontal grouped bar chart for Action Jerk across 4 regimes
    regimes = [
        ("H=16, K=10", 16, 10),
        ("H=8, K=10", 8, 10),
        ("H=16, K=2", 16, 2),
        ("H=16, K=1", 16, 1),
    ]
    gx3, gy3, gw3 = px3 + 88, py3 + 74, pw3 - 114
    max_jerk = 1.65

    # X-axis grid for jerk
    row_h = 54
    chart_h = len(regimes) * row_h
    for jv in [0.0, 0.4, 0.8, 1.2, 1.6]:
        xx = gx3 + (jv / max_jerk) * gw3
        cls = "axis" if jv == 0.0 else "grid"
        svg.append(f'<line class="{cls}" x1="{xx:.1f}" y1="{gy3-4}" x2="{xx:.1f}" y2="{gy3+chart_h}"/>')
        svg.append(f'<text class="tick" x="{xx:.1f}" y="{gy3+chart_h+15}" text-anchor="middle">{jv:.1f}</text>')
    svg.append(f'<line class="axis" x1="{gx3}" y1="{gy3+chart_h}" x2="{gx3+gw3}" y2="{gy3+chart_h}"/>')
    svg.append(f'<text class="tick" x="{gx3+gw3/2:.1f}" y="{gy3+chart_h+30}" text-anchor="middle">Mean Action Jerk (Zero-Init)</text>')

    for idx, (rname, hh, kk) in enumerate(regimes):
        rt = find_row(rows, "Teacher_FPO++_7.2M", hh, kk, "zero")
        rs = find_row(rows, "Student_FPOInit_UnfrozenViT", hh, kk, "zero")
        jt, js = rt["action_jerk"], rs["action_jerk"]
        st, ss = rt["ode_straightness"], rs["ode_straightness"]
        ratio = jt / max(js, 1e-6)

        y_top = gy3 + idx * row_h + 6
        svg.append(f'<text class="label" x="{gx3-8}" y="{y_top+20}" text-anchor="end">{rname}</text>')

        # Teacher bar
        wt = (jt / max_jerk) * gw3
        svg.append(f'<rect x="{gx3}" y="{y_top}" width="{wt:.1f}" height="15" rx="3" fill="{C_TEACH_Z}"/>')
        svg.append(f'<text class="val" x="{gx3+wt+5:.1f}" y="{y_top+11}" fill="{C_TEACH_Z}">{jt:.2f} (S={st:.3f})</text>')

        # Student bar
        ws = (js / max_jerk) * gw3
        svg.append(f'<rect x="{gx3}" y="{y_top+19}" width="{ws:.1f}" height="15" rx="3" fill="{C_STUD_Z}"/>')
        svg.append(
            f'<text class="val" x="{gx3+ws+5:.1f}" y="{y_top+30}" fill="{C_STUD_Z}">{js:.2f} ({ratio:.1f}x lower, S={ss:.3f})</text>'
        )

    # Bottom summary card inside Panel C
    cy = gy3 + chart_h + 46
    svg.append(
        f'<rect x="{px3+16}" y="{cy}" width="{pw3-32}" height="96" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>'
    )
    svg.append(
        f'<text class="label" x="{px3+28}" y="{cy+20}" fill="#0f172a">Distillation Compute &amp; Flywheel Summary</text>'
    )
    bullets = [
        "• Dataset: 300 filtered RL eps (89.5k frames; 200 Zero + 100 s=0.25)",
        "• Training: 3,000 CFM steps (bs=256), 253s wall-time, 2.05 GiB VRAM",
        "• Best Overall: Student Unf-ViT @ H=8 -> 84% Zero / 71% Rand",
        "• Pure Flywheel (BC-Init): 16%/5% Base BC -> 67%/52% (+51%/+47%)",
    ]
    for bi, btxt in enumerate(bullets):
        svg.append(f'<text class="note" x="{px3+28}" y="{cy+38 + bi*15}">{esc(btxt)}</text>')

    svg.append("</svg>")

    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text("\n".join(svg), encoding="utf-8")
    # XML validation
    ET.parse(OUT_SVG)
    print(f"OK: Wrote & XML-validated {OUT_SVG} ({OUT_SVG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
