#!/usr/bin/env python
"""
Generate publication-grade pure-Python vector SVG figures for Track 2B:
  1. fig1_sim2real_architecture_pipeline.svg — Closed-Loop Sim2Real Diagnosis & Mitigation Architecture
  2. fig2_sim2real_before_after_comparison.svg — Unified Before-vs-After Sim2Real Performance Comparison
     (Base BC vs. Nominal FPO++ 960k vs. Sim2Real-FPO++ 1.68M across all perturbation, latency-alignment,
      and multi-view occlusion regimes, plus DR fine-tuning progression panel).

Zero external plotting dependencies (pure stdlib + strict XML validation).
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List


def esc(s: str) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def build_architecture_svg(out_path: Path) -> None:
    W, H = 1240, 560
    elems: List[str] = []
    add = elems.append

    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    add("""<defs>
      <style>
        .title { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 18px; font-weight: 700; fill: #0f172a; }
        .sub { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 11.5px; fill: #475569; }
        .colh { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 13px; font-weight: 700; fill: #ffffff; }
        .bh { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 11.5px; font-weight: 700; fill: #0f172a; }
        .bt { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10.2px; fill: #334155; }
        .metric { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10.8px; font-weight: 700; fill: #047857; }
        .warn { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10.4px; font-weight: 700; fill: #b91c1c; }
      </style>
      <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
    </defs>""")
    add(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')

    # Header
    add(f'<text x="{W/2:.1f}" y="30" text-anchor="middle" class="title">Track 2B: Closed-Loop Sim2Real Diagnosis &amp; Two-Prong Mitigation Architecture (TwoArmBoxCleanup)</text>')
    add(f'<text x="{W/2:.1f}" y="49" text-anchor="middle" class="sub">24-DoF Bimanual Inspire Dexterous Hands (3×84×84 Cameras + 38D Proprioception, Frozen ViT Encoder, H=16 Flow Matching Policy)</text>')

    # 3 Stage Containers
    stages = [
        (30, 72, 340, 456, "#1e293b", "#f8fafc", "Stage 1: 14-Condition Sim2Real Audit"),
        (430, 72, 390, 456, "#1d4ed8", "#eff6ff", "Stage 2: Two-Prong Mitigation Mechanisms"),
        (880, 72, 330, 456, "#047857", "#ecfdf5", "Stage 3: Verified Recovery (50 eps/cond)"),
    ]
    for (sx, sy, sw, sh, hcol, bg, htxt) in stages:
        add(f'<rect x="{sx}" y="{sy}" width="{sw}" height="{sh}" rx="10" fill="{bg}" stroke="{hcol}" stroke-width="1.6"/>')
        add(f'<rect x="{sx}" y="{sy}" width="{sw}" height="34" rx="10" fill="{hcol}"/>')
        add(f'<rect x="{sx}" y="{sy+20}" width="{sw}" height="14" fill="{hcol}"/>')
        add(f'<text x="{sx+sw/2:.1f}" y="{sy+22}" text-anchor="middle" class="colh">{esc(htxt)}</text>')

    # Stage 1 cards (4 perturbation axes)
    s1_cards = [
        ("1. Physical &amp; Actuator Mismatch", [
            "Friction 0.2× | Lid Mass 5.0×",
            "Wrist OSC + Inspire Finger Kp: 0.5×, 1.3×",
            "1st-Order Motor EMA Lag (α = 0.50)",
        ], "Nominal FPO++: 66% mass | 84% lag | 88% Kp0.5"),
        ("2. Communication &amp; Perception Latency", [
            "Δt_obs = 1 step (50 ms @ 20 Hz)",
            "Δt_obs=1 + Δt_act=1 (100 ms closed-loop)",
            "Fast H=16 chunks desynchronize at boundaries",
        ], "Nominal FPO++ drops 100% → 82% (50ms) / 58% (100ms)"),
        ("3. Proprioceptive Noise &amp; Drift", [
            "38D state: eef_pos (±5mm), quat, 24D qpos",
            "Per-step Gaussian jitter + per-episode bias",
            "Unit-quaternion re-normalization enforced",
        ], "Nominal FPO++: 92% (-8%) vs Base BC 68%"),
        ("4. Multi-View Visual Occlusion (Critical)", [
            "agentview 24×24 center patch (8.2% area)",
            "agentview 100% blackout (wrist+proprio only)",
            "robot0_eye_in_hand 24×24 wrist patch",
        ], "CATACLYSM: 100% → 14% patch / 2% blackout!"),
    ]
    for i, (ch, lines, tag) in enumerate(s1_cards):
        cy = 118 + i * 99
        add(f'<rect x="46" y="{cy}" width="308" height="88" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')
        add(f'<text x="58" y="{cy+18}" class="bh">{ch}</text>')
        for j, ln in enumerate(lines):
            add(f'<text x="58" y="{cy+34+j*13}" class="bt">• {esc(ln)}</text>')
        cls = "warn" if i in (1, 3) else "bt"
        add(f'<text x="58" y="{cy+79}" class="{cls}">{esc(tag)}</text>')

    # Stage 2 cards (Two-Prong Mitigation)
    # Prong A: Zero-Training Latency Alignment
    add('<rect x="448" y="122" width="354" height="160" rx="8" fill="#ffffff" stroke="#2563eb" stroke-width="1.4"/>')
    add('<rect x="448" y="122" width="354" height="26" rx="8" fill="#dbeafe"/>')
    add('<text x="460" y="139" class="bh" fill="#1e3a8a">Prong A: Zero-Training Chunk-Boundary Latency Alignment</text>')
    prong_a_lines = [
        "Exploits Flow Matching H=16 (800 ms) action-chunk lookahead:",
        "• On step t=0 (stationary): execute full a[0 : 16]",
        "• On replan boundaries (t &gt; 0) under total delay δ = Δt_obs + Δt_act:",
        "    Discard stale prefix a[0 : δ], dispatch phase-aligned a[δ : 16]",
        "    Shorten open-loop cycle to (16 − δ) steps before replanning",
        "• Cost: 0 GPU training steps, 0 extra parameters!",
        "• Key condition: requires RL-induced unimodality (FPO++ ✓, BC ✗)",
    ]
    for j, ln in enumerate(prong_a_lines):
        add(f'<text x="460" y="{164+j*16}" class="bt">{ln}</text>')

    # Prong B: Short DR + Multi-View Camera Dropout Fine-Tuning
    add('<rect x="448" y="302" width="354" height="208" rx="8" fill="#ffffff" stroke="#2563eb" stroke-width="1.4"/>')
    add('<rect x="448" y="302" width="354" height="26" rx="8" fill="#dbeafe"/>')
    add('<text x="460" y="319" class="bh" fill="#1e3a8a">Prong B: 15-Iter Sim2Real DR + Multi-View Dropout FPO++</text>')
    prong_b_lines = [
        "Resumed from Nominal FPO++ (step 960k → 1.68M, +720k steps):",
        "• 20% Clean Nominal Anchor episodes (preserves 98–100% clean SR)",
        "• 80% Compound DR episodes (Frozen ViT + trainable Flow Actor):",
        "    - agentview 20–42px patch (p=0.30) + full blackout (p=0.15)",
        "    - wrist camera 20–42px patch (p=0.15, L/R random)",
        "    - Friction U[0.3, 1.2], Lid Mass U[0.7, 4.0]",
        "    - Arm OSC &amp; Inspire Hand Kp U[0.6, 1.3], EMA Lag U[0, 0.4]",
        "    - Proprioceptive noise + episode calibration bias (p=0.50)",
        "• Outcome: DR Train SR 38.8% → 62.3% (Eval Rand 44.4% → 62.2%)",
    ]
    for j, ln in enumerate(prong_b_lines):
        add(f'<text x="460" y="{344+j*17.5:.1f}" class="bt">{ln}</text>')

    # Stage 3 cards (Verified Results)
    s3_cards = [
        ("Latency Alignment (Zero Training)", [
            "50ms:  82.0% → 92.0% (Nom) | 98.0% (DR)",
            "100ms: 58.0% → 98.0% (+40.0%, z=5.4σ!)",
            "AvgLen restored: 305.9 → 196.5 steps",
        ], "vs. Base BC (H=8): 74% → 48% (-26%)"),
        ("Agentview Occlusion Cured (+66%!)", [
            "occlude_agentview_24px: 14.0% → 80.0%!",
            "5.7× recovery (AvgLen 379.5 → 247.9)",
            "Frozen ViT + Flow UNet fuses wrist+periphery",
        ], "Nominal retention: 98.0% (only -2% cost)"),
        ("Physical, Motor &amp; Proprio Boosted", [
            "low_friction 0.2×: 98% → 100.0%",
            "high_mass 5.0×:    66% → 70.0% (best: 86%)",
            "motor_lag α=0.5:   84% → 90.0% (+6%)",
            "proprio_noise:     92% → 98.0% (+6%)",
        ], "motor_kp 0.5× / 1.3×: 88–94% / 100%"),
        ("Honest Boundary Identified", [
            "drop_agentview_full (100% blackout): 0%",
            "Sparse R=0 desert + initial wrist blindspot",
            "Needs progressive mask curriculum / DAgger",
        ], "Clear roadmap for next-gen blind fusion"),
    ]
    for i, (ch, lines, tag) in enumerate(s3_cards):
        cy = 118 + i * 99
        add(f'<rect x="896" y="{cy}" width="298" height="88" rx="6" fill="#ffffff" stroke="#a7f3d0" stroke-width="1.2"/>')
        add(f'<text x="908" y="{cy+17}" class="bh">{ch}</text>')
        for j, ln in enumerate(lines):
            add(f'<text x="908" y="{cy+32+j*12.5:.1f}" class="bt">• {esc(ln)}</text>')
        cls = "warn" if i == 3 else "metric"
        add(f'<text x="908" y="{cy+80}" class="{cls}">{esc(tag)}</text>')

    # Connecting Arrows Stage 1 -> Stage 2 -> Stage 3
    add('<line x1="370" y1="220" x2="428" y2="200" stroke="#475569" stroke-width="2" marker-end="url(#arrow)"/>')
    add('<line x1="370" y1="395" x2="428" y2="395" stroke="#475569" stroke-width="2" marker-end="url(#arrow)"/>')
    add('<line x1="820" y1="200" x2="878" y2="170" stroke="#475569" stroke-width="2" marker-end="url(#arrow)"/>')
    add('<line x1="820" y1="395" x2="878" y2="320" stroke="#475569" stroke-width="2" marker-end="url(#arrow)"/>')

    add("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    svg_text = "\n".join(elems)
    out_path.write_text(svg_text, encoding="utf-8")
    ET.parse(str(out_path))
    print(f"Saved & XML-validated: {out_path} ({len(svg_text):,} bytes)")


def build_comparison_svg(diag_rows: List[dict], after_rows: List[dict], dr_rows: List[dict], out_path: Path) -> None:
    W, H = 1280, 760
    elems: List[str] = []
    add = elems.append

    # Index SR by (policy, condition)
    sr_map: Dict[tuple, float] = {}
    se_map: Dict[tuple, float] = {}
    for r in diag_rows + after_rows:
        sr_map[(r["policy"], r["condition"])] = r["success_rate"] * 100.0
        se_map[(r["policy"], r["condition"])] = r["success_rate_se"] * 100.0

    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    add("""<defs>
      <style>
        .title { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 18px; font-weight: 700; fill: #0f172a; }
        .sub { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 11.5px; fill: #475569; }
        .ptitle { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 13px; font-weight: 700; fill: #0f172a; }
        .psub { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10.3px; fill: #64748b; }
        .axis { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10.5px; fill: #334155; }
        .tick { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 9.5px; fill: #475569; }
        .val { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 9.0px; font-weight: 700; fill: #0f172a; }
        .badge { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 9.2px; font-weight: 700; fill: #047857; }
      </style>
    </defs>""")
    add(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')

    add(f'<text x="{W/2:.1f}" y="28" text-anchor="middle" class="title">Track 2B: Sim2Real Before-vs-After Performance Recovery (TwoArmBoxCleanup, 50 eps/cell)</text>')
    add(f'<text x="{W/2:.1f}" y="47" text-anchor="middle" class="sub">Deterministic Zero-Sampling Evaluation Across Physical, Actuator/Motor, Latency, Proprioceptive Noise &amp; Multi-View Occlusion Regimes</text>')

    C_BC = "#94a3b8"     # Slate gray
    C_NOM = "#2563eb"    # Royal blue (Nominal FPO++ 960k)
    C_SIM = "#059669"    # Emerald green (Sim2Real-FPO++ 1.68M)
    C_BEST = "#d97706"   # Amber accent

    # =========================================================================
    # TOP PANEL (Full Width): Grouped Bar Chart across 13 Key Conditions
    # =========================================================================
    px, py, pw, ph = 42, 66, 1196, 392
    add(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    add(f'<text x="{px+16}" y="{py+22}" class="ptitle">(a) Full 13-Condition Sim2Real Benchmark: Base BC (H=8) vs. Nominal FPO++ (960k) vs. Sim2Real-FPO++ (1.68M)</text>')
    add(f'<text x="{px+16}" y="{py+37}" class="psub">Chunk-Boundary Alignment lifts 100ms latency 58% → 98% (0 GPU); 15-iter DR + Camera Dropout lifts agentview 24px occlusion 14% → 80% (+66%, 5.7×) at -2% nominal cost</text>')

    # Legend top-right of panel A
    lx, ly = px + pw - 430, py + 10
    add(f'<rect x="{lx}" y="{ly}" width="414" height="24" rx="4" fill="#ffffff" stroke="#cbd5e1"/>')
    for idx_l, (col, lbl, xo) in enumerate([
        (C_BC, "Base BC (H=8)", 10),
        (C_NOM, "Nominal FPO++ (960k)", 118),
        (C_SIM, "Sim2Real-FPO++ (1.68M)", 268),
    ]):
        add(f'<rect x="{lx+xo}" y="{ly+7}" width="11" height="10" fill="{col}" rx="1.5"/>')
        add(f'<text x="{lx+xo+15}" y="{ly+16}" class="tick" font-weight="600">{esc(lbl)}</text>')

    gx, gy, gw, gh = px + 52, py + 56, pw - 74, ph - 116
    add(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')

    for yv in [0, 20, 40, 60, 80, 100]:
        yy = gy + gh - (yv / 100.0) * gh
        add(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        add(f'<text x="{gx-7}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    add(f'<text x="{px+16}" y="{gy+gh/2:.1f}" text-anchor="middle" class="axis" transform="rotate(-90 {px+16} {gy+gh/2:.1f})">Success Rate (%)</text>')

    conds = [
        ("nominal", "Nominal\n(Clean)"),
        ("low_friction_0.2x", "Friction\n0.2×"),
        ("high_mass_5.0x", "Lid Mass\n5.0×"),
        ("motor_kp_0.5x", "Motor Kp\n0.5×"),
        ("motor_kp_1.3x", "Motor Kp\n1.3×"),
        ("motor_lag_a0.5", "Motor Lag\nα=0.5"),
        ("proprio_noise_bias", "Proprio\nNoise+Bias"),
        ("latency_50ms_raw", "Latency\n50ms Raw"),
        ("latency_50ms_aligned", "Latency\n50ms Align"),
        ("latency_100ms_raw", "Latency\n100ms Raw"),
        ("latency_100ms_aligned", "Latency\n100ms Align"),
        ("occlude_agentview_24px", "Agentview\n24px Patch"),
        ("occlude_wrist0_24px", "Wrist0\n24px Patch"),
    ]

    # Subtle category bands
    cat_bands = [
        (0, 3, "#f1f5f9", "Physics"),
        (3, 6, "#eff6ff", "Motor / Actuator"),
        (6, 7, "#fefce8", "Proprio"),
        (7, 11, "#f0fdf4", "Latency (Raw vs Chunk-Aligned)"),
        (11, 13, "#fef2f2", "Visual Occlusion"),
    ]
    slot_w = gw / len(conds)
    for c0, c1, bcol, blbl in cat_bands:
        bx0 = gx + c0 * slot_w
        bx1 = gx + c1 * slot_w
        add(f'<rect x="{bx0:.1f}" y="{gy}" width="{bx1-bx0:.1f}" height="{gh}" fill="{bcol}" opacity="0.45"/>')
        add(f'<text x="{(bx0+bx1)/2:.1f}" y="{gy+13}" text-anchor="middle" class="tick" font-weight="700">{esc(blbl)}</text>')

    bw = 18
    gap = 4
    for ci, (ckey, clbl) in enumerate(conds):
        cx = gx + (ci + 0.5) * slot_w
        v_bc = sr_map.get(("Base_BC", ckey), 0.0)
        v_nom = sr_map.get(("FPO++_960k", ckey), 0.0)
        v_sim = sr_map.get(("Sim2Real_FPO++_latest", ckey), 0.0)
        s_bc = se_map.get(("Base_BC", ckey), 0.0)
        s_nom = se_map.get(("FPO++_960k", ckey), 0.0)
        s_sim = se_map.get(("Sim2Real_FPO++_latest", ckey), 0.0)

        bars = [
            (cx - bw * 1.5 - gap, v_bc, s_bc, C_BC),
            (cx - bw * 0.5, v_nom, s_nom, C_NOM),
            (cx + bw * 0.5 + gap, v_sim, s_sim, C_SIM),
        ]
        for bx, val, se, col in bars:
            bh = (val / 100.0) * gh
            by = gy + gh - bh
            add(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{max(bh, 1.5):.1f}" fill="{col}" rx="1.5"/>')
            # Error bar
            if se > 0.1:
                y_hi = gy + gh - min(100.0, val + se) / 100.0 * gh
                y_lo = gy + gh - max(0.0, val - se) / 100.0 * gh
                add(f'<line x1="{bx+bw/2:.1f}" y1="{y_hi:.1f}" x2="{bx+bw/2:.1f}" y2="{y_lo:.1f}" stroke="#1e293b" stroke-width="1"/>')
            # Value label on top of bar (compact)
            if val >= 6 or col == C_SIM:
                add(f'<text x="{bx+bw/2:.1f}" y="{max(gy+22, by-4):.1f}" text-anchor="middle" class="val">{val:.0f}</text>')

        # Highlight huge delta on agentview 24px
        if ckey == "occlude_agentview_24px":
            add(f'<rect x="{cx-30:.1f}" y="{gy+22}" width="64" height="17" rx="4" fill="#d1fae5" stroke="#059669"/>')
            add(f'<text x="{cx+2:.1f}" y="{gy+34}" text-anchor="middle" class="badge">+66% (5.7×)</text>')
        elif ckey == "latency_100ms_aligned":
            add(f'<rect x="{cx-32:.1f}" y="{gy+22}" width="68" height="17" rx="4" fill="#dbeafe" stroke="#2563eb"/>')
            add(f'<text x="{cx+2:.1f}" y="{gy+34}" text-anchor="middle" class="badge" fill="#1d4ed8">+40% Zero-FT</text>')

        l1, l2 = clbl.split("\n")
        add(f'<text x="{cx:.1f}" y="{gy+gh+14}" text-anchor="middle" class="tick" font-weight="600">{esc(l1)}</text>')
        add(f'<text x="{cx:.1f}" y="{gy+gh+26}" text-anchor="middle" class="tick">{esc(l2)}</text>')

    # =========================================================================
    # BOTTOM-LEFT PANEL: Zero-Training Latency Alignment Interaction (BC vs FPO++)
    # =========================================================================
    px, py, pw, ph = 42, 476, 580, 260
    add(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    add(f'<text x="{px+14}" y="{py+22}" class="ptitle">(b) Zero-Training Chunk-Boundary Latency Alignment: RL vs. BC</text>')
    add(f'<text x="{px+14}" y="{py+37}" class="psub">At 100ms delay, unimodal FPO++ surges +40% (58%→98%) while multimodal BC drops -26% (74%→48%)</text>')

    gx, gy, gw, gh = px + 54, py + 54, pw - 80, ph - 98
    add(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')
    for yv in [0, 25, 50, 75, 100]:
        yy = gy + gh - (yv / 100.0) * gh
        add(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        add(f'<text x="{gx-7}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')

    lat_x_labels = ["0 ms\n(Nominal)", "50 ms\nRaw", "50 ms\nAligned (δ=1)", "100 ms\nRaw", "100 ms\nAligned (δ=2)"]
    lat_keys = ["nominal", "latency_50ms_raw", "latency_50ms_aligned", "latency_100ms_raw", "latency_100ms_aligned"]
    xs_lat = [gx + (i + 0.5) * (gw / len(lat_keys)) for i in range(len(lat_keys))]
    for xx, lbl in zip(xs_lat, lat_x_labels):
        l1, l2 = lbl.split("\n")
        add(f'<text x="{xx:.1f}" y="{gy+gh+14}" text-anchor="middle" class="tick" font-weight="600">{esc(l1)}</text>')
        add(f'<text x="{xx:.1f}" y="{gy+gh+26}" text-anchor="middle" class="tick">{esc(l2)}</text>')

    for pol, col, dash, yoff in [
        ("Base_BC", C_BC, "5,3", 13),
        ("FPO++_960k", C_NOM, "", -8),
        ("Sim2Real_FPO++_latest", C_SIM, "", -17),
    ]:
        pts = []
        for xx, ck in zip(xs_lat, lat_keys):
            v = sr_map.get((pol, ck), 0.0)
            yy = gy + gh - (v / 100.0) * gh
            pts.append(f"{xx:.1f},{yy:.1f}")
        da = f' stroke-dasharray="{dash}"' if dash else ""
        add(f'<polyline fill="none" stroke="{col}" stroke-width="2.6"{da} points="{" ".join(pts)}"/>')
        for idx_p, (xx, ck) in enumerate(zip(xs_lat, lat_keys)):
            v = sr_map.get((pol, ck), 0.0)
            yy = gy + gh - (v / 100.0) * gh
            add(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.0" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
            # Avoid clutter on overlapping 0ms/100ms points
            if pol == "Sim2Real_FPO++_latest" and idx_p in (0, 4):
                continue
            add(f'<text x="{xx:.1f}" y="{yy+yoff:.1f}" text-anchor="middle" class="val" fill="{col}">{v:.0f}%</text>')

    add(f'<text x="{px+16}" y="{gy+gh/2:.1f}" text-anchor="middle" class="axis" transform="rotate(-90 {px+16} {gy+gh/2:.1f})">Success Rate (%)</text>')

    # =========================================================================
    # BOTTOM-RIGHT PANEL: 15-Iter Sim2Real DR + Camera Dropout Training Curve
    # =========================================================================
    px, py, pw, ph = 650, 476, 588, 260
    add(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    add(f'<text x="{px+14}" y="{py+22}" class="ptitle">(c) 15-Iter Sim2Real DR + Camera Dropout RL Fine-Tuning Curve</text>')
    add(f'<text x="{px+14}" y="{py+37}" class="psub">Resumed from Nominal FPO++ (iter 20, 960k → 1.68M): Compound DR Train SR 38.8% → 62.3%; Agentview Patch 14%→30%→80%</text>')

    gx, gy, gw, gh = px + 54, py + 54, pw - 80, ph - 98
    add(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')
    for yv in [0, 20, 40, 60, 80, 100]:
        yy = gy + gh - (yv / 100.0) * gh
        add(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        add(f'<text x="{gx-7}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')

    it_min, it_max = 20, 35
    for itv in [20, 23, 26, 29, 32, 35]:
        xx = gx + ((itv - it_min) / (it_max - it_min)) * gw
        add(f'<text x="{xx:.1f}" y="{gy+gh+14}" text-anchor="middle" class="tick">Iter {itv}</text>')
    add(f'<text x="{gx+gw/2:.1f}" y="{gy+gh+30}" text-anchor="middle" class="axis">Fine-Tuning Iteration (48k env steps / iter; 960k → 1.68M)</text>')
    add(f'<text x="{px+16}" y="{gy+gh/2:.1f}" text-anchor="middle" class="axis" transform="rotate(-90 {px+16} {gy+gh/2:.1f})">Success Rate (%)</text>')

    # Plot Compound DR Train SR
    pts_tr = []
    for r in dr_rows:
        xx = gx + ((r["iteration"] - it_min) / (it_max - it_min)) * gw
        yy = gy + gh - (r["train_sr"]) * gh
        pts_tr.append(f"{xx:.1f},{yy:.1f}")
    add(f'<polyline fill="none" stroke="{C_SIM}" stroke-width="2.4" points="{" ".join(pts_tr)}"/>')
    for r in dr_rows:
        xx = gx + ((r["iteration"] - it_min) / (it_max - it_min)) * gw
        yy = gy + gh - (r["train_sr"]) * gh
        add(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.0" fill="{C_SIM}"/>')

    # Plot agentview_24px milestone progression: iter 20 (14%) -> iter 25 (30%) -> iter 35 (80%)
    av_pts = [(20, 14.0), (25, 30.0), (35, 80.0)]
    pts_av = [
        f"{gx + ((it - it_min)/(it_max - it_min))*gw:.1f},{gy + gh - (v/100.0)*gh:.1f}"
        for it, v in av_pts
    ]
    add(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.6" stroke-dasharray="6,3" points="{" ".join(pts_av)}"/>')
    for it, v in av_pts:
        xx = gx + ((it - it_min) / (it_max - it_min)) * gw
        yy = gy + gh - (v / 100.0) * gh
        add(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.5" fill="#dc2626" stroke="#ffffff" stroke-width="1.2"/>')
        dx = 14 if it == 20 else (-16 if it == 35 else 0)
        dy = -9 if it != 25 else 15
        add(f'<text x="{xx+dx:.1f}" y="{yy+dy:.1f}" text-anchor="middle" class="val" fill="#dc2626">{v:.0f}%</text>')

    # Plot Compound DR Eval Random points (iters 25, 30, 35)
    ev_pts = [(r["iteration"], r["eval_random_sr"] * 100.0) for r in dr_rows if r["eval_random_sr"] is not None]
    pts_ev = [
        f"{gx + ((it - it_min)/(it_max - it_min))*gw:.1f},{gy + gh - (v/100.0)*gh:.1f}"
        for it, v in ev_pts
    ]
    add(f'<polyline fill="none" stroke="{C_BEST}" stroke-width="2.0" stroke-dasharray="3,2" points="{" ".join(pts_ev)}"/>')
    for it, v in ev_pts:
        xx = gx + ((it - it_min) / (it_max - it_min)) * gw
        yy = gy + gh - (v / 100.0) * gh
        add(f'<rect x="{xx-3.5:.1f}" y="{yy-3.5:.1f}" width="7" height="7" fill="{C_BEST}"/>')

    # Legend inside Panel C (top-left)
    lx, ly = gx + 8, gy + 6
    add(f'<rect x="{lx}" y="{ly}" width="265" height="54" rx="4" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1"/>')
    for idx_l, (col, lbl, dsh) in enumerate([
        (C_SIM, "Compound DR Train SR (38.8% → 62.3%)", ""),
        ("#dc2626", "agentview 24px Eval SR (14% → 30% → 80%)", "6,3"),
        (C_BEST, "Compound DR Eval Rand SR (44% → 62%)", "3,2"),
    ]):
        ry = ly + 13 + idx_l * 16
        da = f' stroke-dasharray="{dsh}"' if dsh else ""
        add(f'<line x1="{lx+8}" y1="{ry}" x2="{lx+26}" y2="{ry}" stroke="{col}" stroke-width="2.4"{da}/>')
        add(f'<text x="{lx+32}" y="{ry+3.5}" class="tick">{esc(lbl)}</text>')

    add("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    svg_text = "\n".join(elems)
    out_path.write_text(svg_text, encoding="utf-8")
    ET.parse(str(out_path))
    print(f"Saved & XML-validated: {out_path} ({len(svg_text):,} bytes)")


def main():
    root = Path(__file__).resolve().parent.parent
    diag_rows = json.loads((root / "results" / "track2b_sim2real_diag" / "sim2real_results.json").read_text())
    after_rows = json.loads((root / "results" / "track2b_sim2real_after_ft" / "sim2real_results.json").read_text())
    dr_rows = [
        json.loads(line)
        for line in (root / "results" / "track2b_boxcleanup_sim2real_dr_s0" / "aspo_diag.jsonl").read_text().splitlines()
        if line.strip()
    ]
    fig_dir = root / "results" / "track2b_sim2real_after_ft" / "figures"
    build_architecture_svg(fig_dir / "fig1_sim2real_architecture_pipeline.svg")
    build_comparison_svg(diag_rows, after_rows, dr_rows, fig_dir / "fig2_sim2real_before_after_comparison.svg")


if __name__ == "__main__":
    main()
