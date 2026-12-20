#!/usr/bin/env python
"""
Generate publication-grade pure-Python vector SVG figure for Track 4:
  24-DoF Bimanual Inspire Hand Kinematics, Counterfactual Wrist-vs-Finger RL Drift,
  and Postural Hand Synergy PCA (TwoArmBoxCleanup: Base BC vs. FPO++ 960k).

Zero external plotting dependencies (pure stdlib + XML validation).
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple


def esc(s: str) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def build_track4_svg(data: Dict, out_path: Path) -> None:
    W, H = 1260, 820
    elems: List[str] = []

    def add(s: str):
        elems.append(s)

    # Background & typography
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    add("""<defs>
      <style>
        .title { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 18px; font-weight: 700; fill: #0f172a; }
        .subtitle { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 12px; fill: #475569; }
        .ptitle { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 13.5px; font-weight: 700; fill: #0f172a; }
        .psub { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10.5px; fill: #64748b; }
        .axis { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10.5px; fill: #334155; }
        .tick { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 9.8px; fill: #475569; }
        .val { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 9.8px; font-weight: 700; fill: #0f172a; }
        .leg { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10.5px; fill: #1e293b; }
        .note { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10px; fill: #334155; }
      </style>
    </defs>""")
    add(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')

    # Main header
    add(
        f'<text x="{W/2:.1f}" y="28" text-anchor="middle" class="title">'
        f'Track 4: 24-DoF Bimanual Inspire Hand Kinematics, Counterfactual RL Drift &amp; Synergy PCA (TwoArmBoxCleanup)</text>'
    )
    add(
        f'<text x="{W/2:.1f}" y="47" text-anchor="middle" class="subtitle">'
        f'Zero-Training Post-Hoc Audit (50 Independent Zero-Sampling Rollouts Each) — Base BC (H=8, SR=86%) vs. FPO++ 960k (H=16, SR=98%)</text>'
    )

    # Colors
    C_BC = "#64748b"      # Slate gray
    C_FPO = "#2563eb"     # Royal blue
    C_WRIST = "#0f766e"   # Teal
    C_FING = "#dc2626"    # Crimson
    C_THUMB = "#d97706"   # Amber
    C_POS = "#2563eb"     # Left hand positive
    C_NEG = "#dc2626"     # Right hand negative

    # 2x2 Panel boxes
    panels = [
        (56, 70, 560, 325),    # A: Top-Left
        (664, 70, 560, 325),   # B: Top-Right
        (56, 445, 560, 330),   # C: Bottom-Left
        (664, 445, 560, 330),  # D: Bottom-Right
    ]
    for (px, py, pw, ph) in panels:
        add(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    # =========================================================================
    # PANEL A: Phase-Resolved Counterfactual Drift (Wrist vs Fingers at identical s_t)
    # =========================================================================
    px, py, pw, ph = panels[0]
    add(f'<text x="{px+14}" y="{py+22}" class="ptitle">(a) Counterfactual State-Matched Policy Drift ||a_FPO(s_t) - a_BC(s_t)||</text>')
    add(f'<text x="{px+14}" y="{py+37}" class="psub">Chunk-8 overlap L2 drift at identical FPO++ observations: Fingers double (+97%) during Grasp &amp; Lift</text>')

    gx, gy, gw, gh = px + 56, py + 56, pw - 82, ph - 102
    add(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')

    # Phase background bands
    for u0, u1, bg, lbl in [
        (0.0, 0.35, "#f1f5f9", "Approach"),
        (0.35, 0.65, "#fef3c7", "Contact / Grasp"),
        (0.65, 1.0, "#dcfce7", "Bimanual Lift"),
    ]:
        bx0 = gx + u0 * gw
        bx1 = gx + u1 * gw
        add(f'<rect x="{bx0:.1f}" y="{gy}" width="{bx1-bx0:.1f}" height="{gh}" fill="{bg}" opacity="0.45"/>')
        add(f'<text x="{(bx0+bx1)/2:.1f}" y="{gy+13}" text-anchor="middle" class="tick" font-weight="600">{esc(lbl)}</text>')

    fpo_bins = data["phase_profiles"]["fpo_pp"]["bins"]
    u_centers = data["phase_profiles"]["fpo_pp"]["bin_centers"]
    w_all = fpo_bins["cf_drift_chunk8_wrist_all"]["mean"]
    f_all = fpo_bins["cf_drift_chunk8_fingers_all"]["mean"]
    w_pos = fpo_bins["cf_drift_chunk8_wrist_pos"]["mean"]
    f_4f = fpo_bins["cf_drift_chunk8_four_finger_flex"]["mean"]

    ymax_a = 0.60
    for yv in [0.0, 0.15, 0.30, 0.45, 0.60]:
        yy = gy + gh - (yv / ymax_a) * gh
        add(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        add(f'<text x="{gx-7}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv:.2f}</text>')

    for xv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        xx = gx + xv * gw
        add(f'<line x1="{xx:.1f}" y1="{gy}" x2="{xx:.1f}" y2="{gy+gh}" stroke="#e2e8f0" stroke-width="0.7" stroke-dasharray="2,2"/>')
        add(f'<text x="{xx:.1f}" y="{gy+gh+14}" text-anchor="middle" class="tick">{xv:.1f}</text>')

    add(f'<text x="{gx+gw/2:.1f}" y="{gy+gh+31}" text-anchor="middle" class="axis">Normalized Episode Progress u ∈ [0, 1]</text>')
    add(f'<text x="{px+16}" y="{gy+gh/2:.1f}" text-anchor="middle" class="axis" transform="rotate(-90 {px+16} {gy+gh/2:.1f})">Counterfactual L2 Drift</text>')

    def draw_line(vals, color, width=2.4, dash=""):
        pts = []
        for u, v in zip(u_centers, vals):
            if v is None:
                continue
            xx = gx + u * gw
            yy = gy + gh - min(v, ymax_a) / ymax_a * gh
            pts.append(f"{xx:.1f},{yy:.1f}")
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        add(f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{dash_attr} points="{" ".join(pts)}"/>')
        for u, v in zip(u_centers, vals):
            if v is None:
                continue
            xx = gx + u * gw
            yy = gy + gh - min(v, ymax_a) / ymax_a * gh
            add(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.6" fill="{color}"/>')

    draw_line(w_all, C_WRIST, 2.5)
    draw_line(f_all, C_FING, 2.5)
    draw_line(f_4f, C_THUMB, 1.8, "4,3")

    # Legend inside Panel A (top-left clear area)
    lx, ly = gx + 10, gy + 24
    add(f'<rect x="{lx}" y="{ly}" width="215" height="60" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1"/>')
    for idx_l, (col, lbl, dsh) in enumerate([
        (C_WRIST, "Wrist 12D L2 (0.29 → 0.44)", ""),
        (C_FING, "Fingers 12D L2 (0.22 → 0.44)", ""),
        (C_THUMB, "4-Finger Flex 8D L2 (×2.04)", "4,3"),
    ]):
        ry = ly + 15 + idx_l * 17
        da = f' stroke-dasharray="{dsh}"' if dsh else ""
        add(f'<line x1="{lx+8}" y1="{ry}" x2="{lx+28}" y2="{ry}" stroke="{col}" stroke-width="2.4"{da}/>')
        add(f'<text x="{lx+34}" y="{ry+3.5}" class="tick">{esc(lbl)}</text>')

    # =========================================================================
    # PANEL B: Physical Trajectory Kinematics (Mean Finger Closure qpos & Wrist Depth z)
    # =========================================================================
    px, py, pw, ph = panels[1]
    add(f'<text x="{px+14}" y="{py+22}" class="ptitle">(b) Physical Kinematic Execution: Finger Closure &amp; Wrist Seating Depth</text>')
    add(f'<text x="{px+14}" y="{py+37}" class="psub">FPO++ seats wrists 6.1 cm deeper at contact (0.885 vs 0.946 m) &amp; closes fingers +32% firmer (0.60 vs 0.46 rad)</text>')

    gx, gy, gw, gh = px + 56, py + 56, pw - 112, ph - 102
    add(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')

    bc_bins = data["phase_profiles"]["base_bc"]["bins"]
    bc_fq = bc_bins["finger_qpos_mean"]["mean"]
    fpo_fq = fpo_bins["finger_qpos_mean"]["mean"]
    bc_z = bc_bins["eef_z_mean"]["mean"]
    fpo_z = fpo_bins["eef_z_mean"]["mean"]

    # Left Y axis: finger qpos (0.0 .. 0.70 rad)
    qmax = 0.70
    for qv in [0.0, 0.175, 0.35, 0.525, 0.70]:
        yy = gy + gh - (qv / qmax) * gh
        add(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        add(f'<text x="{gx-7}" y="{yy+3.5:.1f}" text-anchor="end" class="tick" fill="{C_FPO}">{qv:.2f}</text>')

    # Right Y axis: wrist z (0.85 .. 1.15 m)
    zmin, zmax = 0.85, 1.15
    for zv in [0.85, 0.925, 1.00, 1.075, 1.15]:
        yy = gy + gh - ((zv - zmin) / (zmax - zmin)) * gh
        add(f'<text x="{gx+gw+7}" y="{yy+3.5:.1f}" text-anchor="start" class="tick" fill="{C_WRIST}">{zv:.2f}</text>')

    for xv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        xx = gx + xv * gw
        add(f'<text x="{xx:.1f}" y="{gy+gh+14}" text-anchor="middle" class="tick">{xv:.1f}</text>')

    add(f'<text x="{gx+gw/2:.1f}" y="{gy+gh+31}" text-anchor="middle" class="axis">Normalized Episode Progress u ∈ [0, 1]</text>')
    add(f'<text x="{px+15}" y="{gy+gh/2:.1f}" text-anchor="middle" class="axis" fill="{C_FPO}" transform="rotate(-90 {px+15} {gy+gh/2:.1f})">Mean Finger qpos (rad)</text>')
    add(f'<text x="{px+pw-12}" y="{gy+gh/2:.1f}" text-anchor="middle" class="axis" fill="{C_WRIST}" transform="rotate(90 {px+pw-12} {gy+gh/2:.1f})">Mean Wrist Height z (m)</text>')

    def draw_series(vals, vmin, vmax, col, w=2.4, dash=""):
        pts = []
        for u, v in zip(u_centers, vals):
            if v is None:
                continue
            xx = gx + u * gw
            yy = gy + gh - ((v - vmin) / (vmax - vmin)) * gh
            pts.append(f"{xx:.1f},{yy:.1f}")
        da = f' stroke-dasharray="{dash}"' if dash else ""
        add(f'<polyline fill="none" stroke="{col}" stroke-width="{w}"{da} points="{" ".join(pts)}"/>')

    draw_series(bc_fq, 0.0, qmax, C_BC, 2.2, "5,3")
    draw_series(fpo_fq, 0.0, qmax, C_FPO, 2.7, "")
    draw_series(bc_z, zmin, zmax, "#94a3b8", 1.9, "2,3")
    draw_series(fpo_z, zmin, zmax, C_WRIST, 2.4, "")

    # Annotate +32% firmer closure & -6.1 cm wrist dip
    add(f'<text x="{gx+gw*0.86:.1f}" y="{gy+gh-(0.603/qmax)*gh-9:.1f}" text-anchor="middle" class="val" fill="{C_FPO}">0.60 rad (+32%)</text>')
    add(f'<text x="{gx+gw*0.86:.1f}" y="{gy+gh-(0.457/qmax)*gh+15:.1f}" text-anchor="middle" class="tick" fill="{C_BC}">BC: 0.46 rad</text>')
    add(f'<text x="{gx+gw*0.44:.1f}" y="{gy+gh-((0.885-zmin)/(zmax-zmin))*gh+14:.1f}" text-anchor="middle" class="val" fill="{C_WRIST}">FPO++ z=0.885m (-6.1cm)</text>')

    lx, ly = gx + 8, gy + 8
    add(f'<rect x="{lx}" y="{ly}" width="222" height="58" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1"/>')
    for idx_l, (col, lbl, dsh) in enumerate([
        (C_FPO, "FPO++ Finger qpos (left axis)", ""),
        (C_BC, "Base BC Finger qpos (left axis)", "5,3"),
        (C_WRIST, "FPO++ Wrist z / BC z (right)", ""),
    ]):
        ry = ly + 14 + idx_l * 16
        da = f' stroke-dasharray="{dsh}"' if dsh else ""
        add(f'<line x1="{lx+8}" y1="{ry}" x2="{lx+26}" y2="{ry}" stroke="{col}" stroke-width="2.4"{da}/>')
        add(f'<text x="{lx+32}" y="{ry+3.5}" class="tick">{esc(lbl)}</text>')

    # =========================================================================
    # PANEL C: Postural Synergy PCA Spectrum (Bimanual 12D Action & 24D qpos)
    # =========================================================================
    px, py, pw, ph = panels[2]
    add(f'<text x="{px+14}" y="{py+22}" class="ptitle">(c) Postural Hand Synergy PCA: Bimanual Desynchronization Collapse</text>')
    add(f'<text x="{px+14}" y="{py+37}" class="psub">Single-hand is ~95% 1D for both; in 12D/24D bimanual space, FPO++ slashes PC2 (R−L lag) by 7.5×</text>')

    gx, gy, gw, gh = px + 56, py + 58, pw - 80, ph - 108
    add(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')

    for yv in [0, 25, 50, 75, 100]:
        yy = gy + gh - (yv / 100.0) * gh
        add(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        add(f'<text x="{gx-7}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')

    p6_bc = data["pca"]["single_hand_6dof_action"]["base_bc"]["explained_variance_ratio"]
    p6_fpo = data["pca"]["single_hand_6dof_action"]["fpo_pp"]["explained_variance_ratio"]
    p12_bc = data["pca"]["bimanual_12dof_action"]["base_bc"]["explained_variance_ratio"]
    p12_fpo = data["pca"]["bimanual_12dof_action"]["fpo_pp"]["explained_variance_ratio"]
    p24_bc = data["pca"]["bimanual_24dof_qpos"]["base_bc"]["explained_variance_ratio"]
    p24_fpo = data["pca"]["bimanual_24dof_qpos"]["fpo_pp"]["explained_variance_ratio"]

    groups_c = [
        ("6D Single\nAction", p6_bc[0]*100, p6_bc[1]*100, p6_fpo[0]*100, p6_fpo[1]*100, 1.08, 1.12),
        ("12D Bimanual\nAction", p12_bc[0]*100, p12_bc[1]*100, p12_fpo[0]*100, p12_fpo[1]*100, 1.38, 1.09),
        ("24D Bimanual\nFinger qpos", p24_bc[0]*100, p24_bc[1]*100, p24_fpo[0]*100, p24_fpo[1]*100, 1.41, 1.12),
    ]
    n_g = len(groups_c)
    slot_w = gw / n_g
    bw = 38
    for gi, (glabel, b1, b2, f1, f2, ed_b, ed_f) in enumerate(groups_c):
        cx = gx + (gi + 0.5) * slot_w
        # Base BC stacked bar (PC1 + PC2)
        x_bc = cx - bw - 8
        h_b1 = (b1 / 100.0) * gh
        h_b2 = (b2 / 100.0) * gh
        add(f'<rect x="{x_bc:.1f}" y="{gy+gh-h_b1:.1f}" width="{bw}" height="{h_b1:.1f}" fill="{C_BC}" rx="2"/>')
        add(f'<rect x="{x_bc:.1f}" y="{gy+gh-h_b1-h_b2:.1f}" width="{bw}" height="{h_b2:.1f}" fill="#f59e0b" rx="2"/>')
        add(f'<text x="{x_bc+bw/2:.1f}" y="{gy+gh-h_b1/2+4:.1f}" text-anchor="middle" class="val" fill="#ffffff">{b1:.1f}%</text>')
        if b2 >= 6.0:
            add(f'<text x="{x_bc+bw/2:.1f}" y="{gy+gh-h_b1-h_b2/2+3.5:.1f}" text-anchor="middle" class="val" fill="#0f172a">{b2:.1f}%</text>')
        else:
            add(f'<text x="{x_bc+bw/2:.1f}" y="{gy+gh-h_b1-h_b2-4:.1f}" text-anchor="middle" class="tick" fill="#b45309">{b2:.1f}%</text>')

        # FPO++ stacked bar (PC1 + PC2)
        x_f = cx + 8
        h_f1 = (f1 / 100.0) * gh
        h_f2 = (f2 / 100.0) * gh
        add(f'<rect x="{x_f:.1f}" y="{gy+gh-h_f1:.1f}" width="{bw}" height="{h_f1:.1f}" fill="{C_FPO}" rx="2"/>')
        add(f'<rect x="{x_f:.1f}" y="{gy+gh-h_f1-h_f2:.1f}" width="{bw}" height="{h_f2:.1f}" fill="#f59e0b" rx="2"/>')
        add(f'<text x="{x_f+bw/2:.1f}" y="{gy+gh-h_f1/2+4:.1f}" text-anchor="middle" class="val" fill="#ffffff">{f1:.1f}%</text>')
        add(f'<text x="{x_f+bw/2:.1f}" y="{gy+gh-h_f1-h_f2-4:.1f}" text-anchor="middle" class="tick" fill="#b45309">{f2:.1f}%</text>')

        lines_lbl = glabel.split("\n")
        add(f'<text x="{cx:.1f}" y="{gy+gh+15}" text-anchor="middle" class="axis" font-weight="600">{esc(lines_lbl[0])}</text>')
        add(f'<text x="{cx:.1f}" y="{gy+gh+28}" text-anchor="middle" class="tick">{esc(lines_lbl[1])} (PR: {ed_b:.2f}→{ed_f:.2f})</text>')

    add(f'<text x="{px+16}" y="{gy+gh/2:.1f}" text-anchor="middle" class="axis" transform="rotate(-90 {px+16} {gy+gh/2:.1f})">Explained Variance (%)</text>')

    # Legend at top of Panel C
    lx, ly = gx + 10, gy + 6
    add(f'<rect x="{lx}" y="{ly}" width="350" height="22" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1"/>')
    add(f'<rect x="{lx+8}" y="{ly+6}" width="12" height="10" fill="{C_BC}"/>')
    add(f'<text x="{lx+24}" y="{ly+15}" class="tick">Base BC PC1</text>')
    add(f'<rect x="{lx+106}" y="{ly+6}" width="12" height="10" fill="{C_FPO}"/>')
    add(f'<text x="{lx+122}" y="{ly+15}" class="tick">FPO++ PC1</text>')
    add(f'<rect x="{lx+198}" y="{ly+6}" width="12" height="10" fill="#f59e0b"/>')
    add(f'<text x="{lx+214}" y="{ly+15}" class="tick">PC2 (Anti-Phase R−L)</text>')

    # =========================================================================
    # PANEL D: Bimanual 12-DoF Action PC2 Loadings (Proof that PC2 = R - L Asymmetry)
    # =========================================================================
    px, py, pw, ph = panels[3]
    add(f'<text x="{px+14}" y="{py+22}" class="ptitle">(d) Proof of Bimanual Synchronization: 12-DoF Base BC PC2 Loadings</text>')
    add(f'<text x="{px+14}" y="{py+37}" class="psub">Base BC PC2 (14.3% var) is pure anti-phase R(−) vs L(+); thumb opposition a[5] is locked at π/2 (0 var)</text>')

    gx, gy, gw, gh = px + 56, py + 58, pw - 80, ph - 108
    add(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')

    # Y axis: -0.50 to +0.50
    ym = 0.50
    for yv in [-0.50, -0.25, 0.0, 0.25, 0.50]:
        yy = gy + gh / 2.0 - (yv / ym) * (gh / 2.0)
        sw = "1.4" if yv == 0.0 else "0.9"
        sc = "#475569" if yv == 0.0 else "#e2e8f0"
        add(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="{sc}" stroke-width="{sw}"/>')
        add(f'<text x="{gx-7}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv:+.2f}</text>')

    pc2_bc = data["pca"]["bimanual_12dof_action"]["base_bc"]["top_loadings"]["PC2"]
    pc1_fpo = data["pca"]["bimanual_12dof_action"]["fpo_pp"]["top_loadings"]["PC1"]
    dims_order = [
        ("R_pinky_flex", "R-Pnk"),
        ("R_ring_flex", "R-Rng"),
        ("R_middle_flex", "R-Mid"),
        ("R_index_flex", "R-Idx"),
        ("R_thumb_flex", "R-ThF"),
        ("R_thumb_opp", "R-Opp"),
        ("L_pinky_flex", "L-Pnk"),
        ("L_ring_flex", "L-Rng"),
        ("L_middle_flex", "L-Mid"),
        ("L_index_flex", "L-Idx"),
        ("L_thumb_flex", "L-ThF"),
        ("L_thumb_opp", "L-Opp"),
    ]
    # Divider between Right and Left hands
    x_mid = gx + gw / 2.0
    add(f'<line x1="{x_mid:.1f}" y1="{gy}" x2="{x_mid:.1f}" y2="{gy+gh}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,3"/>')
    add(f'<text x="{gx + gw*0.25:.1f}" y="{gy+14}" text-anchor="middle" class="tick" font-weight="700" fill="{C_NEG}">Right Hand (All Negative in PC2)</text>')
    add(f'<text x="{gx + gw*0.75:.1f}" y="{gy+14}" text-anchor="middle" class="tick" font-weight="700" fill="{C_POS}">Left Hand (All Positive in PC2)</text>')

    step_x = gw / len(dims_order)
    y0_line = gy + gh / 2.0
    for idx_d, (dkey, short_lbl) in enumerate(dims_order):
        cx = gx + (idx_d + 0.5) * step_x
        v_pc2 = pc2_bc[dkey]
        v_pc1 = pc1_fpo[dkey]

        # Plot Base BC PC2 bar (wide)
        bh = abs(v_pc2) / ym * (gh / 2.0)
        by = y0_line - bh if v_pc2 >= 0 else y0_line
        bcol = C_POS if v_pc2 >= 0 else C_NEG
        add(f'<rect x="{cx-11:.1f}" y="{by:.1f}" width="14" height="{max(bh, 1.0):.1f}" fill="{bcol}" opacity="0.88" rx="1.5"/>')

        # Plot FPO++ PC1 loading dot/bar (narrow teal) for contrast: all positive synchronized!
        bh1 = abs(v_pc1) / ym * (gh / 2.0)
        by1 = y0_line - bh1 if v_pc1 >= 0 else y0_line
        add(f'<rect x="{cx+4:.1f}" y="{by1:.1f}" width="7" height="{max(bh1, 1.0):.1f}" fill="{C_WRIST}" opacity="0.72" rx="1"/>')

        add(f'<text x="{cx:.1f}" y="{gy+gh+14}" text-anchor="middle" class="tick" font-size="8.8">{esc(short_lbl)}</text>')

    add(f'<text x="{gx+gw/2:.1f}" y="{gy+gh+32}" text-anchor="middle" class="axis">12 Active Inspire Hand Actuator Drives (Right 6D | Left 6D)</text>')
    add(f'<text x="{px+16}" y="{gy+gh/2:.1f}" text-anchor="middle" class="axis" transform="rotate(-90 {px+16} {gy+gh/2:.1f})">PCA Loading Weight</text>')

    # Mini legend bottom-left of Panel D
    lx, ly = gx + 8, gy + gh - 28
    add(f'<rect x="{lx}" y="{ly}" width="256" height="22" rx="4" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1"/>')
    add(f'<rect x="{lx+8}" y="{ly+6}" width="10" height="10" fill="{C_NEG}"/>')
    add(f'<rect x="{lx+20}" y="{ly+6}" width="10" height="10" fill="{C_POS}"/>')
    add(f'<text x="{lx+34}" y="{ly+15}" class="tick">BC PC2 (14.3% R−L)</text>')
    add(f'<rect x="{lx+148}" y="{ly+6}" width="8" height="10" fill="{C_WRIST}"/>')
    add(f'<text x="{lx+160}" y="{ly+15}" class="tick">FPO++ PC1 (95.6% R+L)</text>')

    add("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    svg_text = "\n".join(elems)
    out_path.write_text(svg_text, encoding="utf-8")
    # Strict XML validation
    ET.parse(str(out_path))
    print(f"Saved & XML-validated: {out_path} ({len(svg_text):,} bytes)")


def main():
    root = Path(__file__).resolve().parent.parent
    src = root / "results" / "track4_inspire_kinematics" / "kinematics_summary.json"
    out = root / "results" / "track4_inspire_kinematics" / "figures" / "fig_inspire_kinematics_pca.svg"
    data = json.loads(src.read_text(encoding="utf-8"))
    build_track4_svg(data, out)


if __name__ == "__main__":
    main()
