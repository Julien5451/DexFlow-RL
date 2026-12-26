#!/usr/bin/env python3
"""
Pure-Python XML-validated SVG generator for Track 7 (Phase H):
  1. fig1_track7_contact_dynamics_audit.svg
  2. fig2_track7_5arm_stress_and_distill.svg
"""

import html
import json
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "track7_visuotactile_rl"
FIG_DIR = ROOT / "figures"
MERGED_JSON = ROOT / "eval_unified/track7_eval_merged_72cells.json"
AGG_JSON = ROOT / "eval_unified/track7_eval_aggregates.json"


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def make_fig1() -> Path:
    W, H = 1280, 560
    s = []
    s.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    s.append("""<style>
      .bg { fill: #ffffff; }
      .title { font: 700 20px "DejaVu Sans", Arial, sans-serif; fill: #0f172a; }
      .subtitle { font: 400 13px "DejaVu Sans", Arial, sans-serif; fill: #475569; }
      .panel-title { font: 700 15px "DejaVu Sans", Arial, sans-serif; fill: #1e293b; }
      .axis-label { font: 600 12px "DejaVu Sans", Arial, sans-serif; fill: #334155; }
      .tick { font: 400 11px "DejaVu Sans", Arial, sans-serif; fill: #475569; }
      .val { font: 700 11px "DejaVu Sans", Arial, sans-serif; fill: #0f172a; }
      .legend { font: 600 12px "DejaVu Sans", Arial, sans-serif; fill: #1e293b; }
      .note { font: 600 11px "DejaVu Sans", Arial, sans-serif; fill: #0f766e; }
      .grid { stroke: #e2e8f0; stroke-width: 1; }
      .axis { stroke: #64748b; stroke-width: 1.5; }
      .card { fill: #f8fafc; stroke: #cbd5e1; stroke-width: 1.2; rx: 8; }
    </style>""")
    s.append(f'<rect class="bg" x="0" y="0" width="{W}" height="{H}"/>')

    # Header
    s.append('<text class="title" x="36" y="38">Track 7 Step 1: 24-DoF Inspire Hand Contact Dynamics Audit (TwoArmBoxCleanup, 50 Independent Eps Each)</text>')
    s.append('<text class="subtitle" x="36" y="60">Base BC (EMA, H=8, 68.0% SR) vs. Nominal FPO++ (960k, H=16, 100.0% SR) — Upgrading Track 4 Kinematics to MuJoCo Contact Physics</text>')

    # Legend
    c_bc = "#94a3b8"
    c_fpo = "#0284c7"
    s.append(f'<rect x="860" y="24" width="16" height="14" rx="3" fill="{c_bc}"/>')
    s.append('<text class="legend" x="884" y="36">Base BC (68.0% SR)</text>')
    s.append(f'<rect x="1040" y="24" width="16" height="14" rx="3" fill="{c_fpo}"/>')
    s.append('<text class="legend" x="1064" y="36">FPO++ 960k (100.0% SR)</text>')

    # ---------------- Left Panel: Phase-Wise Normal Force f_n (N) ----------------
    lx, ly, lw, lh = 36, 84, 590, 440
    s.append(f'<rect class="card" x="{lx}" y="{ly}" width="{lw}" height="{lh}"/>')
    s.append(f'<text class="panel-title" x="{lx+20}" y="{ly+30}">A. Phase-Wise Total Normal Contact Force f_n (N)</text>')

    px0, py0, pw, ph = lx + 72, ly + 60, lw - 102, lh - 130
    ymax = 250.0
    for tick in [0, 50, 100, 150, 200, 250]:
        y = py0 + ph - (tick / ymax) * ph
        s.append(f'<line class="grid" x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}"/>')
        s.append(f'<text class="tick" x="{px0-10}" y="{y+4:.1f}" text-anchor="end">{tick}</text>')
    s.append(f'<line class="axis" x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0+ph}"/>')
    s.append(f'<line class="axis" x1="{px0}" y1="{py0+ph}" x2="{px0+pw}" y2="{py0+ph}"/>')
    s.append(f'<text class="axis-label" x="{lx+22}" y="{py0+ph/2:.1f}" transform="rotate(-90 {lx+22} {py0+ph/2:.1f})" text-anchor="middle">Total Normal Force f_n (N)</text>')

    phases = [
        ("Approach", 19.24, 0.56, "34x less collision"),
        ("Contact Grasp", 115.32, 98.26, "Cleaner wrap"),
        ("Bimanual Lift", 115.33, 224.60, "1.95x closure"),
        ("Full Episode", 81.58, 107.69, "+32% avg f_n"),
    ]
    gw = pw / len(phases)
    bw = 38
    for i, (name, v_bc, v_fpo, tag) in enumerate(phases):
        cx = px0 + (i + 0.5) * gw
        h_bc = (v_bc / ymax) * ph
        h_fpo = (v_fpo / ymax) * ph
        x_bc = cx - bw - 4
        x_fpo = cx + 4
        y_bc = py0 + ph - h_bc
        y_fpo = py0 + ph - h_fpo
        s.append(f'<rect x="{x_bc:.1f}" y="{y_bc:.1f}" width="{bw}" height="{max(h_bc, 2):.1f}" rx="3" fill="{c_bc}"/>')
        s.append(f'<rect x="{x_fpo:.1f}" y="{y_fpo:.1f}" width="{bw}" height="{max(h_fpo, 2):.1f}" rx="3" fill="{c_fpo}"/>')
        s.append(f'<text class="val" x="{x_bc+bw/2:.1f}" y="{y_bc-6:.1f}" text-anchor="middle">{v_bc:.1f}</text>')
        s.append(f'<text class="val" x="{x_fpo+bw/2:.1f}" y="{y_fpo-6:.1f}" text-anchor="middle" fill="#0369a1">{v_fpo:.1f}</text>')
        s.append(f'<text class="axis-label" x="{cx:.1f}" y="{py0+ph+22:.1f}" text-anchor="middle">{esc(name)}</text>')
        s.append(f'<text class="note" x="{cx:.1f}" y="{py0+ph+40:.1f}" text-anchor="middle">{esc(tag)}</text>')

    # ---------------- Right Panel: Lift-Phase Force Closure & Torque ----------------
    rx, ry, rw, rh = 650, 84, 594, 440
    s.append(f'<rect class="card" x="{rx}" y="{ry}" width="{rw}" height="{rh}"/>')
    s.append(f'<text class="panel-title" x="{rx+20}" y="{ry+30}">B. Bimanual Lift-Phase Force Closure &amp; Torque Profile</text>')

    metrics = [
        ("Both-Hands Contact (%)", 56.1, 95.3, 100.0, "%", "+39.2% closure"),
        ("Active Hand Slots (/12)", 4.70, 7.85, 12.0, "", "1.67x fingers"),
        ("Force Symmetry (0-1)", 0.551, 0.645, 1.0, "", "+0.094 balance"),
        ("Finger |qfrc| (N*m)", 0.252, 0.515, 0.65, " Nm", "2.05x torque"),
        ("Friction Slip Ratio", 0.713, 0.773, 1.0, "", "Near cone edge"),
    ]
    bx0 = rx + 185
    bw_max = rw - 295
    row_h = 68
    by_start = ry + 68
    for idx, (label, v_bc, v_fpo, vmax, unit, badge) in enumerate(metrics):
        y_top = by_start + idx * row_h
        s.append(f'<text class="axis-label" x="{bx0-12}" y="{y_top+19}" text-anchor="end">{esc(label)}</text>')
        # background track
        s.append(f'<rect x="{bx0}" y="{y_top}" width="{bw_max}" height="15" rx="3" fill="#e2e8f0"/>')
        s.append(f'<rect x="{bx0}" y="{y_top+20}" width="{bw_max}" height="15" rx="3" fill="#e2e8f0"/>')
        w_bc = (v_bc / vmax) * bw_max
        w_fpo = (v_fpo / vmax) * bw_max
        s.append(f'<rect x="{bx0}" y="{y_top}" width="{w_bc:.1f}" height="15" rx="3" fill="{c_bc}"/>')
        s.append(f'<rect x="{bx0}" y="{y_top+20}" width="{w_fpo:.1f}" height="15" rx="3" fill="{c_fpo}"/>')
        fmt_bc = f"{v_bc:.1f}{unit}" if vmax >= 10 else f"{v_bc:.3f}{unit}"
        fmt_fpo = f"{v_fpo:.1f}{unit}" if vmax >= 10 else f"{v_fpo:.3f}{unit}"
        s.append(f'<text class="tick" x="{bx0+w_bc+6:.1f}" y="{y_top+12}">{esc(fmt_bc)}</text>')
        s.append(f'<text class="val" x="{bx0+w_fpo+6:.1f}" y="{y_top+32}" fill="#0369a1">{esc(fmt_fpo)}</text>')
        s.append(f'<text class="note" x="{rx+rw-14}" y="{y_top+22}" text-anchor="end">{esc(badge)}</text>')

    # Footer calibration summary
    s.append('<text class="subtitle" x="36" y="544">Calibrated MuJoCo mapping: 26 hand collision geoms (12 finger/palm slots) + 7 box/lid geoms + 24 finger DOFs (qfrc p95=1.14 N*m, f_n p95=70.3 N).</text>')
    s.append('</svg>')

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig1_track7_contact_dynamics_audit.svg"
    out.write_text("\n".join(s), encoding="utf-8")
    ET.parse(out)
    return out


def make_fig2() -> Path:
    data = json.loads(MERGED_JSON.read_text(encoding="utf-8"))
    agg = json.loads(AGG_JSON.read_text(encoding="utf-8"))
    lookup = {(d["scenario"], d["policy"]): d for d in data}

    W, H = 1420, 820
    s = []
    s.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    s.append("""<style>
      .bg { fill: #ffffff; }
      .title { font: 700 20px "DejaVu Sans", Arial, sans-serif; fill: #0f172a; }
      .subtitle { font: 400 13px "DejaVu Sans", Arial, sans-serif; fill: #475569; }
      .panel-title { font: 700 15px "DejaVu Sans", Arial, sans-serif; fill: #1e293b; }
      .axis-label { font: 600 11.5px "DejaVu Sans", Arial, sans-serif; fill: #334155; }
      .tick { font: 400 11px "DejaVu Sans", Arial, sans-serif; fill: #475569; }
      .val-sm { font: 700 9.5px "DejaVu Sans", Arial, sans-serif; fill: #0f172a; }
      .val { font: 700 11px "DejaVu Sans", Arial, sans-serif; fill: #0f172a; }
      .legend { font: 600 11.5px "DejaVu Sans", Arial, sans-serif; fill: #1e293b; }
      .kpi-title { font: 700 12px "DejaVu Sans", Arial, sans-serif; fill: #0f172a; }
      .kpi-body { font: 400 11.5px "DejaVu Sans", Arial, sans-serif; fill: #334155; }
      .grid { stroke: #e2e8f0; stroke-width: 1; }
      .axis { stroke: #64748b; stroke-width: 1.5; }
      .card { fill: #f8fafc; stroke: #cbd5e1; stroke-width: 1.2; rx: 8; }
      .callout { fill: #eff6ff; stroke: #93c5fd; stroke-width: 1.2; rx: 6; }
    </style>""")
    s.append(f'<rect class="bg" x="0" y="0" width="{W}" height="{H}"/>')

    # Header
    s.append('<text class="title" x="32" y="36">Track 7 (Phase H): 5-Arm Visuo-Tactile FPO++ &amp; Cross-Modal Distillation (8 Scenarios x 9 Policies = 3,600 Episodes)</text>')
    s.append('<text class="subtitle" x="32" y="57">Controlled 720k-step RL Ablation (Arm A/B/C) + Tactile Blackout Causal Probe + 300-Episode Compound-DR Cross-Modal Students (Arm D1/D2)</text>')

    # Policies to show in Top Panel (7 primary policies)
    plot_pols = [
        ("Nominal_FPO++_960k", "Nominal 960k", "#94a3b8"),
        ("ArmA_VisionDR", "Arm A: Vision DR", "#64748b"),
        ("ArmB_AsymCritic", "Arm B: Asym Critic", "#2563eb"),
        ("ArmC_VisuoTactile", "Arm C: Visuo-Tactile", "#ea580c"),
        ("ArmC_TactileBlackout", "Arm C: Blackout", "#f59e0b"),
        ("ArmD1_VisionStudent_H16", "Arm D1: Vision Stu", "#059669"),
        ("ArmD2_TorqueStudent_H16", "Arm D2: Torque Stu", "#7c3aed"),
    ]

    # Legend bar
    lx_cur = 32
    for _, label, col in plot_pols:
        s.append(f'<rect x="{lx_cur}" y="70" width="13" height="13" rx="3" fill="{col}"/>')
        s.append(f'<text class="legend" x="{lx_cur+18}" y="81">{esc(label)}</text>')
        lx_cur += 192

    # ---------------- Top Panel: 8 Scenarios Grouped Bars ----------------
    tx, ty, tw, th = 32, 96, 1356, 360
    s.append(f'<rect class="card" x="{tx}" y="{ty}" width="{tw}" height="{th}"/>')
    s.append(f'<text class="panel-title" x="{tx+18}" y="{ty+26}">A. Per-Scenario Success Rate Across All 8 Evaluation Regimes (50 Indep. Eps/Cell, Unpaired)</text>')

    px0, py0, pw, ph = tx + 62, ty + 48, tw - 84, th - 110
    for tick in [0, 20, 40, 60, 80, 100]:
        y = py0 + ph - (tick / 100.0) * ph
        s.append(f'<line class="grid" x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}"/>')
        s.append(f'<text class="tick" x="{px0-8}" y="{y+4:.1f}" text-anchor="end">{tick}%</text>')
    s.append(f'<line class="axis" x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0+ph}"/>')
    s.append(f'<line class="axis" x1="{px0}" y1="{py0+ph}" x2="{px0+pw}" y2="{py0+ph}"/>')

    scenarios = [
        ("nominal", "Nominal", "(Clean)"),
        ("occlude_agentview_24px", "Occlude", "Agentview"),
        ("occlude_wrist0_24px", "Occlude", "Wrist0"),
        ("high_mass_5.0x", "High Mass", "5.0x (OOD)"),
        ("low_friction_0.2x", "Low Fric", "0.2x"),
        ("slip_heavy_f0.2_m3.0", "Slip+Heavy", "0.2x / 3.0x"),
        ("compound_occlude_slip", "Compound", "Occ+Slip"),
        ("sensor_noise_drift_delay_slip", "Sensor Noise", "+Drift+Delay"),
    ]

    gw = pw / len(scenarios)
    n_p = len(plot_pols)
    bw = 17.5
    gap = 2.5
    group_w = n_p * bw + (n_p - 1) * gap

    for si, (sc_key, l1, l2) in enumerate(scenarios):
        gx_center = px0 + (si + 0.5) * gw
        gx_start = gx_center - group_w / 2.0
        # Subtle divider between scenarios
        if si > 0:
            div_x = px0 + si * gw
            s.append(f'<line x1="{div_x:.1f}" y1="{py0}" x2="{div_x:.1f}" y2="{py0+ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        # Highlight OOD column
        if sc_key == "high_mass_5.0x":
            s.append(f'<rect x="{px0 + si*gw + 3:.1f}" y="{py0}" width="{gw-6:.1f}" height="{ph}" fill="#fef2f2" opacity="0.55"/>')

        for pi, (pol_key, _, col) in enumerate(plot_pols):
            sr = lookup[(sc_key, pol_key)]["success_rate"] * 100.0
            bh = (sr / 100.0) * ph
            bx = gx_start + pi * (bw + gap)
            by = py0 + ph - bh
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(bh, 1.5):.1f}" rx="2" fill="{col}"/>')
            # Label only highest / notable bars to avoid clutter
            s.append(f'<text class="val-sm" x="{bx+bw/2:.1f}" y="{by-3:.1f}" text-anchor="middle">{sr:.0f}</text>')

        s.append(f'<text class="axis-label" x="{gx_center:.1f}" y="{py0+ph+20:.1f}" text-anchor="middle">{esc(l1)}</text>')
        s.append(f'<text class="tick" x="{gx_center:.1f}" y="{py0+ph+36:.1f}" text-anchor="middle">{esc(l2)}</text>')

    # ---------------- Bottom-Left Panel: Aggregate Stress Robustness ----------------
    blx, bly, blw, blh = 32, 472, 668, 326
    s.append(f'<rect class="card" x="{blx}" y="{bly}" width="{blw}" height="{blh}"/>')
    s.append(f'<text class="panel-title" x="{blx+18}" y="{bly+26}">B. Aggregate Stress Robustness Across Policy Families</text>')

    apx, apy, apw, aph = blx + 56, bly + 50, blw - 78, blh - 108
    for tick in [0, 20, 40, 60, 80]:
        y = apy + aph - (tick / 85.0) * aph
        s.append(f'<line class="grid" x1="{apx}" y1="{y:.1f}" x2="{apx+apw}" y2="{y:.1f}"/>')
        s.append(f'<text class="tick" x="{apx-8}" y="{y+4:.1f}" text-anchor="end">{tick}%</text>')
    s.append(f'<line class="axis" x1="{apx}" y1="{apy}" x2="{apx}" y2="{apy+aph}"/>')
    s.append(f'<line class="axis" x1="{apx}" y1="{apy+aph}" x2="{apx+apw}" y2="{apy+aph}"/>')

    agg_groups = [
        ("stress_all7", "All 7 Stress", "(incl. 5x OOD)"),
        ("stress_in_dist6", "6 In-Dist Stress", "(excl. 5x OOD)"),
        ("stress_occ_comp4", "4 Occ / Compound", "(Hardest Vision+Slip)"),
    ]
    agw = apw / len(agg_groups)
    abw = 21.0
    agap = 3.0
    ag_total = n_p * abw + (n_p - 1) * agap
    for gi, (akey, l1, l2) in enumerate(agg_groups):
        gc = apx + (gi + 0.5) * agw
        gs = gc - ag_total / 2.0
        for pi, (pol_key, _, col) in enumerate(plot_pols):
            val = agg[pol_key][akey]
            bh = (val / 85.0) * aph
            bx = gs + pi * (abw + agap)
            by = apy + aph - bh
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{abw:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            s.append(f'<text class="val-sm" x="{bx+abw/2:.1f}" y="{by-4:.1f}" text-anchor="middle">{val:.1f}</text>')
        s.append(f'<text class="axis-label" x="{gc:.1f}" y="{apy+aph+20:.1f}" text-anchor="middle">{esc(l1)}</text>')
        s.append(f'<text class="tick" x="{gc:.1f}" y="{apy+aph+36:.1f}" text-anchor="middle">{esc(l2)}</text>')

    # ---------------- Bottom-Right Panel: Jerk vs Robustness + Key Findings ----------------
    brx, bry, brw, brh = 716, 472, 672, 326
    s.append(f'<rect class="card" x="{brx}" y="{bry}" width="{brw}" height="{brh}"/>')
    s.append(f'<text class="panel-title" x="{brx+18}" y="{bry+26}">C. Smoothness (Action Jerk) vs. Occlusion/Compound Stress SR</text>')

    # Scatter plot on left half of Bottom-Right card
    sx0, sy0, sw, sh = brx + 58, bry + 50, 290, 212
    for tick in [20, 40, 60, 80]:
        y = sy0 + sh - ((tick - 15) / 70.0) * sh
        s.append(f'<line class="grid" x1="{sx0}" y1="{y:.1f}" x2="{sx0+sw}" y2="{y:.1f}"/>')
        s.append(f'<text class="tick" x="{sx0-8}" y="{y+4:.1f}" text-anchor="end">{tick}%</text>')
    for xtick in [0.0, 0.5, 1.0, 1.5]:
        x = sx0 + (xtick / 1.65) * sw
        s.append(f'<line class="grid" x1="{x:.1f}" y1="{sy0}" x2="{x:.1f}" y2="{sy0+sh}"/>')
        s.append(f'<text class="tick" x="{x:.1f}" y="{sy0+sh+16:.1f}" text-anchor="middle">{xtick:.1f}</text>')
    s.append(f'<line class="axis" x1="{sx0}" y1="{sy0}" x2="{sx0}" y2="{sy0+sh}"/>')
    s.append(f'<line class="axis" x1="{sx0}" y1="{sy0+sh}" x2="{sx0+sw}" y2="{sy0+sh}"/>')
    s.append(f'<text class="axis-label" x="{sx0+sw/2:.1f}" y="{sy0+sh+36:.1f}" text-anchor="middle">Mean Action Jerk (Lower = Smoother)</text>')
    s.append(f'<text class="axis-label" x="{brx+18}" y="{sy0+sh/2:.1f}" transform="rotate(-90 {brx+18} {sy0+sh/2:.1f})" text-anchor="middle">4-Occ/Comp SR (%)</text>')

    # Ideal corner shading
    s.append(f'<rect x="{sx0}" y="{sy0}" width="110" height="75" fill="#ecfdf5" opacity="0.7" rx="4"/>')
    s.append(f'<text class="tick" x="{sx0+6}" y="{sy0+14}" fill="#047857">Ideal: High SR + Low Jerk</text>')

    label_offsets = {
        "Nominal_FPO++_960k": (8, 4),
        "ArmA_VisionDR": (-48, 16),
        "ArmB_AsymCritic": (-65, -8),
        "ArmC_VisuoTactile": (-60, 15),
        "ArmC_TactileBlackout": (-72, -10),
        "ArmD1_VisionStudent_H16": (10, -4),
        "ArmD2_TorqueStudent_H16": (10, 4),
    }
    short_names = {
        "Nominal_FPO++_960k": "Nominal",
        "ArmA_VisionDR": "Arm A",
        "ArmB_AsymCritic": "Arm B",
        "ArmC_VisuoTactile": "Arm C",
        "ArmC_TactileBlackout": "Arm C (Blk)",
        "ArmD1_VisionStudent_H16": "Arm D1 (5.5x)",
        "ArmD2_TorqueStudent_H16": "Arm D2 (3.3x)",
    }
    for pol_key, _, col in plot_pols:
        jk = agg[pol_key]["mean_jerk_stress7"]
        sr4 = agg[pol_key]["stress_occ_comp4"]
        cx = sx0 + (jk / 1.65) * sw
        cy = sy0 + sh - ((sr4 - 15) / 70.0) * sh
        s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="{col}" stroke="#ffffff" stroke-width="1.5"/>')
        dx, dy = label_offsets[pol_key]
        s.append(f'<text class="val-sm" x="{cx+dx:.1f}" y="{cy+dy:.1f}" fill="{col}">{esc(short_names[pol_key])}</text>')

    # Right half of Bottom-Right card: Structured Scientific Takeaways
    kx, ky, kw = brx + 365, bry + 46, 290
    callouts = [
        ("1. Asymmetric Critic Wins Overall", "Arm B = 70.6% (All-7) / 75.0% (In-Dist-6), +15.0% over Arm A on Occ/Comp without tactile shift."),
        ("2. Tactile Blackout Causal Proof", "Arm C Blackout = 77.3% (In-Dist-6) vs Arm C 61.3% (-16.0%): Critic shapes trunk; raw 3D force shifts Actor."),
        ("3. Cross-Modal Distillation Wins", "Arm D1 hits 96% (wrist occ) &amp; 86% (noise+slip) with 5.5x lower jerk; Arm D2 hits #1 (80%) on Occ+Slip."),
        ("4. Sensor Downgrade Retention", "Arm D2 / Arm C = 103.8% (All-7): dropping 3D tactile for noisy motor torque surpasses Teacher."),
    ]
    for idx, (ctitle, cbody) in enumerate(callouts):
        cy_box = ky + idx * 66
        s.append(f'<rect class="callout" x="{kx}" y="{cy_box}" width="{kw}" height="58"/>')
        s.append(f'<text class="kpi-title" x="{kx+10}" y="{cy_box+18}">{ctitle}</text>')
        # Simple 2-line wrap
        mid = len(cbody) // 2
        sp = cbody.find(" ", mid)
        if sp == -1:
            sp = mid
        line1 = cbody[:sp]
        line2 = cbody[sp + 1:]
        s.append(f'<text class="kpi-body" x="{kx+10}" y="{cy_box+35}">{line1}</text>')
        s.append(f'<text class="kpi-body" x="{kx+10}" y="{cy_box+50}">{line2}</text>')

    s.append('<text class="subtitle" x="32" y="812">All checkpoints evaluated with 50 independent episodes/cell (unpaired initial states). Arm D1/D2 H8 (omitted from bars): D1_H8=56.6% (70% low_fric, 36% 5x mass), D2_H8=42.0%.</text>')
    s.append('</svg>')

    out = FIG_DIR / "fig2_track7_5arm_stress_and_distill.svg"
    out.write_text("\n".join(s), encoding="utf-8")
    ET.parse(out)
    return out


def make_fig2_audit_clean() -> Path:
    """Generate publication SVG from Audit-Clean Track 7 72-cell JSON (results/track7_visuotactile_audit_clean)."""
    clean_root = ROOT.parent / "track7_visuotactile_audit_clean"
    clean_json = clean_root / "eval_unified" / "track7_eval_results.json"
    if not clean_json.exists():
        raise FileNotFoundError(f"Missing audit-clean JSON: {clean_json}")
    data = json.loads(clean_json.read_text(encoding="utf-8"))
    lookup = {(d["scenario"], d["policy"]): d for d in data}

    stress7_keys = [
        "occlude_agentview_24px", "occlude_wrist0_24px", "high_mass_5.0x",
        "low_friction_0.2x", "slip_heavy_f0.2_m3.0", "compound_occlude_slip",
        "sensor_noise_drift_delay_slip",
    ]
    indist6_keys = [k for k in stress7_keys if k != "high_mass_5.0x"]
    occ4_keys = ["occlude_agentview_24px", "occlude_wrist0_24px", "compound_occlude_slip", "sensor_noise_drift_delay_slip"]

    def _agg(pol: str) -> dict:
        s7 = sum(lookup[(k, pol)]["success_rate"] for k in stress7_keys) / len(stress7_keys) * 100.0
        s6 = sum(lookup[(k, pol)]["success_rate"] for k in indist6_keys) / len(indist6_keys) * 100.0
        o4 = sum(lookup[(k, pol)]["success_rate"] for k in occ4_keys) / len(occ4_keys) * 100.0
        jk = sum(lookup[(k, pol)]["action_jerk"] for k in stress7_keys) / len(stress7_keys)
        return {"stress_all7": s7, "stress_in_dist6": s6, "stress_occ_comp4": o4, "mean_jerk_stress7": jk}

    plot_pols = [
        ("Nominal_FPO++_960k", "Nominal 960k", "#94a3b8"),
        ("ArmA_VisionDR", "Arm A: Vision DR", "#64748b"),
        ("ArmB_AsymCritic", "Arm B: Asym Critic", "#2563eb"),
        ("ArmC_VisuoTactile", "Arm C: Visuo-Tactile", "#ea580c"),
        ("ArmC_TactileBlackout", "Arm C: Blackout", "#f59e0b"),
        ("ArmD1_VisionStudent_H16", "Arm D1: Vision Stu", "#059669"),
        ("ArmD2_TorqueStudent_H16", "Arm D2: Torque Stu", "#7c3aed"),
    ]
    agg = {pk: _agg(pk) for pk, _, _ in plot_pols}

    W, H = 1420, 820
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    s.append("""<style>
      .bg { fill: #ffffff; }
      .title { font: 700 20px "DejaVu Sans", Arial, sans-serif; fill: #0f172a; }
      .subtitle { font: 400 13px "DejaVu Sans", Arial, sans-serif; fill: #475569; }
      .panel-title { font: 700 15px "DejaVu Sans", Arial, sans-serif; fill: #1e293b; }
      .axis-label { font: 600 11.5px "DejaVu Sans", Arial, sans-serif; fill: #334155; }
      .tick { font: 400 11px "DejaVu Sans", Arial, sans-serif; fill: #475569; }
      .val-sm { font: 700 9.5px "DejaVu Sans", Arial, sans-serif; fill: #0f172a; }
      .legend { font: 600 11.5px "DejaVu Sans", Arial, sans-serif; fill: #1e293b; }
      .kpi-title { font: 700 12px "DejaVu Sans", Arial, sans-serif; fill: #0f172a; }
      .kpi-body { font: 400 11px "DejaVu Sans", Arial, sans-serif; fill: #334155; }
      .grid { stroke: #e2e8f0; stroke-width: 1; }
      .axis { stroke: #64748b; stroke-width: 1.5; }
      .card { fill: #f8fafc; stroke: #cbd5e1; stroke-width: 1.2; rx: 8; }
      .callout { fill: #eff6ff; stroke: #93c5fd; stroke-width: 1.2; rx: 6; }
    </style>""")
    s.append(f'<rect class="bg" x="0" y="0" width="{W}" height="{H}"/>')
    s.append('<text class="title" x="32" y="36">Track 7 (Audit-Clean): 5-Arm Visuo-Tactile FPO++ &amp; Cross-Modal Distillation (3,600 Episodes)</text>')
    s.append('<text class="subtitle" x="32" y="57">Clean privileged Critic + masked empty slots + bias-free blackout + official FPO++ defaults (50 indep. eps/cell, unpaired)</text>')

    lx_cur = 32
    for _, label, col in plot_pols:
        s.append(f'<rect x="{lx_cur}" y="70" width="13" height="13" rx="3" fill="{col}"/>')
        s.append(f'<text class="legend" x="{lx_cur+18}" y="81">{esc(label)}</text>')
        lx_cur += 192

    # Panel A
    tx, ty, tw, th = 32, 96, 1356, 360
    s.append(f'<rect class="card" x="{tx}" y="{ty}" width="{tw}" height="{th}"/>')
    s.append(f'<text class="panel-title" x="{tx+18}" y="{ty+26}">A. Per-Scenario Success Rate Across All 8 Evaluation Regimes (Audit-Clean)</text>')
    px0, py0, pw, ph = tx + 62, ty + 48, tw - 84, th - 110
    for tick in [0, 20, 40, 60, 80, 100]:
        y = py0 + ph - (tick / 100.0) * ph
        s.append(f'<line class="grid" x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}"/>')
        s.append(f'<text class="tick" x="{px0-8}" y="{y+4:.1f}" text-anchor="end">{tick}%</text>')
    s.append(f'<line class="axis" x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0+ph}"/>')
    s.append(f'<line class="axis" x1="{px0}" y1="{py0+ph}" x2="{px0+pw}" y2="{py0+ph}"/>')

    scenarios = [
        ("nominal", "Nominal", "(Clean)"),
        ("occlude_agentview_24px", "Occlude", "Agentview"),
        ("occlude_wrist0_24px", "Occlude", "Wrist0"),
        ("high_mass_5.0x", "High Mass", "5.0x (OOD)"),
        ("low_friction_0.2x", "Low Fric", "0.2x"),
        ("slip_heavy_f0.2_m3.0", "Slip+Heavy", "0.2x / 3.0x"),
        ("compound_occlude_slip", "Compound", "Occ+Slip"),
        ("sensor_noise_drift_delay_slip", "Sensor Noise", "+Drift+Delay"),
    ]
    gw = pw / len(scenarios)
    n_p = len(plot_pols)
    bw, gap = 17.5, 2.5
    group_w = n_p * bw + (n_p - 1) * gap
    for si, (sc_key, l1, l2) in enumerate(scenarios):
        gx_center = px0 + (si + 0.5) * gw
        gx_start = gx_center - group_w / 2.0
        if si > 0:
            div_x = px0 + si * gw
            s.append(f'<line x1="{div_x:.1f}" y1="{py0}" x2="{div_x:.1f}" y2="{py0+ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        if sc_key == "high_mass_5.0x":
            s.append(f'<rect x="{px0 + si*gw + 3:.1f}" y="{py0}" width="{gw-6:.1f}" height="{ph}" fill="#fef2f2" opacity="0.55"/>')
        for pi, (pol_key, _, col) in enumerate(plot_pols):
            sr = lookup[(sc_key, pol_key)]["success_rate"] * 100.0
            bh = (sr / 100.0) * ph
            bx = gx_start + pi * (bw + gap)
            by = py0 + ph - bh
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(bh, 1.5):.1f}" rx="2" fill="{col}"/>')
            s.append(f'<text class="val-sm" x="{bx+bw/2:.1f}" y="{by-3:.1f}" text-anchor="middle">{sr:.0f}</text>')
        s.append(f'<text class="axis-label" x="{gx_center:.1f}" y="{py0+ph+20:.1f}" text-anchor="middle">{esc(l1)}</text>')
        s.append(f'<text class="tick" x="{gx_center:.1f}" y="{py0+ph+36:.1f}" text-anchor="middle">{esc(l2)}</text>')

    # Panel B
    blx, bly, blw, blh = 32, 472, 668, 326
    s.append(f'<rect class="card" x="{blx}" y="{bly}" width="{blw}" height="{blh}"/>')
    s.append(f'<text class="panel-title" x="{blx+18}" y="{bly+26}">B. Aggregate Stress Robustness (Audit-Clean)</text>')
    apx, apy, apw, aph = blx + 56, bly + 50, blw - 78, blh - 108
    for tick in [0, 20, 40, 60, 80]:
        y = apy + aph - (tick / 85.0) * aph
        s.append(f'<line class="grid" x1="{apx}" y1="{y:.1f}" x2="{apx+apw}" y2="{y:.1f}"/>')
        s.append(f'<text class="tick" x="{apx-8}" y="{y+4:.1f}" text-anchor="end">{tick}%</text>')
    s.append(f'<line class="axis" x1="{apx}" y1="{apy}" x2="{apx}" y2="{apy+aph}"/>')
    s.append(f'<line class="axis" x1="{apx}" y1="{apy+aph}" x2="{apx+apw}" y2="{apy+aph}"/>')

    agg_groups = [
        ("stress_all7", "All 7 Stress", "(incl. 5x OOD)"),
        ("stress_in_dist6", "6 In-Dist Stress", "(excl. 5x OOD)"),
        ("stress_occ_comp4", "4 Occ / Compound", "(Vision + Slip)"),
    ]
    agw = apw / len(agg_groups)
    abw, agap = 21.0, 3.0
    ag_total = n_p * abw + (n_p - 1) * agap
    for gi, (akey, l1, l2) in enumerate(agg_groups):
        gc = apx + (gi + 0.5) * agw
        gs = gc - ag_total / 2.0
        for pi, (pol_key, _, col) in enumerate(plot_pols):
            val = agg[pol_key][akey]
            bh = (val / 85.0) * aph
            bx = gs + pi * (abw + agap)
            by = apy + aph - bh
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{abw:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            s.append(f'<text class="val-sm" x="{bx+abw/2:.1f}" y="{by-4:.1f}" text-anchor="middle">{val:.1f}</text>')
        s.append(f'<text class="axis-label" x="{gc:.1f}" y="{apy+aph+20:.1f}" text-anchor="middle">{esc(l1)}</text>')
        s.append(f'<text class="tick" x="{gc:.1f}" y="{apy+aph+36:.1f}" text-anchor="middle">{esc(l2)}</text>')

    # Panel C
    brx, bry, brw, brh = 716, 472, 672, 326
    s.append(f'<rect class="card" x="{brx}" y="{bry}" width="{brw}" height="{brh}"/>')
    s.append(f'<text class="panel-title" x="{brx+18}" y="{bry+26}">C. Smoothness (Action Jerk) vs. 4-Occ/Comp Stress SR</text>')
    sx0, sy0, sw, sh = brx + 58, bry + 50, 290, 212
    for tick in [20, 40, 60]:
        y = sy0 + sh - ((tick - 15) / 55.0) * sh
        s.append(f'<line class="grid" x1="{sx0}" y1="{y:.1f}" x2="{sx0+sw}" y2="{y:.1f}"/>')
        s.append(f'<text class="tick" x="{sx0-8}" y="{y+4:.1f}" text-anchor="end">{tick}%</text>')
    for xtick in [0.0, 0.5, 1.0, 1.5]:
        x = sx0 + (xtick / 1.90) * sw
        s.append(f'<line class="grid" x1="{x:.1f}" y1="{sy0}" x2="{x:.1f}" y2="{sy0+sh}"/>')
        s.append(f'<text class="tick" x="{x:.1f}" y="{sy0+sh+16:.1f}" text-anchor="middle">{xtick:.1f}</text>')
    s.append(f'<line class="axis" x1="{sx0}" y1="{sy0}" x2="{sx0}" y2="{sy0+sh}"/>')
    s.append(f'<line class="axis" x1="{sx0}" y1="{sy0+sh}" x2="{sx0+sw}" y2="{sy0+sh}"/>')
    s.append(f'<text class="axis-label" x="{sx0+sw/2:.1f}" y="{sy0+sh+36:.1f}" text-anchor="middle">Mean Action Jerk (Lower = Smoother)</text>')
    s.append(f'<text class="axis-label" x="{brx+18}" y="{sy0+sh/2:.1f}" transform="rotate(-90 {brx+18} {sy0+sh/2:.1f})" text-anchor="middle">4-Occ/Comp SR (%)</text>')
    s.append(f'<rect x="{sx0}" y="{sy0}" width="110" height="75" fill="#ecfdf5" opacity="0.7" rx="4"/>')
    s.append(f'<text class="tick" x="{sx0+6}" y="{sy0+14}" fill="#047857">Ideal: High SR + Low Jerk</text>')

    offsets = {
        "Nominal_FPO++_960k": (8, 4),
        "ArmA_VisionDR": (-48, -10),
        "ArmB_AsymCritic": (-62, -10),
        "ArmC_VisuoTactile": (10, -6),
        "ArmC_TactileBlackout": (10, 12),
        "ArmD1_VisionStudent_H16": (10, -4),
        "ArmD2_TorqueStudent_H16": (10, 12),
    }
    shorts = {
        "Nominal_FPO++_960k": "Nominal",
        "ArmA_VisionDR": "Arm A",
        "ArmB_AsymCritic": "Arm B (#1)",
        "ArmC_VisuoTactile": "Arm C",
        "ArmC_TactileBlackout": "Arm C (Blk)",
        "ArmD1_VisionStudent_H16": "D1 (6.8x)",
        "ArmD2_TorqueStudent_H16": "D2 (4.2x)",
    }
    for pol_key, _, col in plot_pols:
        jk = agg[pol_key]["mean_jerk_stress7"]
        sr4 = agg[pol_key]["stress_occ_comp4"]
        cx = sx0 + (jk / 1.90) * sw
        cy = sy0 + sh - ((sr4 - 15) / 55.0) * sh
        s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="{col}" stroke="#ffffff" stroke-width="1.5"/>')
        dx, dy = offsets[pol_key]
        s.append(f'<text class="val-sm" x="{cx+dx:.1f}" y="{cy+dy:.1f}" fill="{col}">{esc(shorts[pol_key])}</text>')

    kx, ky, kw = brx + 365, bry + 46, 290
    callouts = [
        ("1. Arm B Asym Critic Wins #1", "67.1% All-7 / 54.5% 4-Occ (+20.5% vs Arm A), 84% Occ+Slip; P0 Exp 1 isolates Critic vs tactile."),
        ("2. Bias-Free Blackout Flips +2.9%", "Arm C 65.7% vs Blackout 62.9% (+18% heavy slip, +14% agentview occ); 5x mass 4% -> 88%."),
        ("3. Cross-Modal Distillation", "D1 retains 96.1% &amp; D2 91.7% (84% #1 noise+slip) while slashing jerk 4.2-6.8x (0.261)."),
        ("4. Mixed Distill Cures Nominal", "D1 H8 recovers 92.0% nominal; H=8 wins pure physics (89.3%) while H=16 wins occlusion (47.5%)."),
    ]
    for idx, (ctitle, cbody) in enumerate(callouts):
        cy_box = ky + idx * 66
        s.append(f'<rect class="callout" x="{kx}" y="{cy_box}" width="{kw}" height="58"/>')
        s.append(f'<text class="kpi-title" x="{kx+10}" y="{cy_box+18}">{ctitle}</text>')
        mid = len(cbody) // 2
        sp = cbody.find(" ", mid)
        if sp == -1:
            sp = mid
        s.append(f'<text class="kpi-body" x="{kx+10}" y="{cy_box+35}">{cbody[:sp]}</text>')
        s.append(f'<text class="kpi-body" x="{kx+10}" y="{cy_box+50}">{cbody[sp+1:]}</text>')

    s.append('<text class="subtitle" x="32" y="812">Audit-Clean Track 7 (3,600 eps). D1/D2 H8 omitted from bars: D1_H8 = 92% nominal / 61.1% stress (89.3% physics); D2_H8 = 80% nominal / 53.7% stress.</text>')
    s.append('</svg>')

    out_dir = clean_root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "fig2_track7_audit_clean_5arm.svg"
    out.write_text("\n".join(s), encoding="utf-8")
    ET.parse(out)
    return out


def main():
    f1 = make_fig1()
    f2 = make_fig2()
    f2c = make_fig2_audit_clean()
    print(f"Generated & XML-validated:\n  - {f1}\n  - {f2}\n  - {f2c}")


if __name__ == "__main__":
    main()
