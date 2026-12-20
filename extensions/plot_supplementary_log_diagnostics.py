#!/usr/bin/env python3
"""
Generate supplementary diagnostic SVG figures from raw local training logs:
  1. fig1_rl_critic_ratio_dynamics.svg  — Track 1 & Track 6 Critic/Ratio/Cosine/Surrogate dynamics
  2. fig2_il_critic_and_gpu_diagnostics.svg — Track 3 Critic epochs, Track 5A/5C IL loss curves, and GPU utilization

Zero third-party dependencies; strictly XML-validated via ElementTree.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "supplementary_diagnostics"


def esc(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def load_jsonl(path: Path) -> List[dict]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return rows


def smooth(vals: List[float], w: int = 5) -> List[float]:
    out: List[float] = []
    for i in range(len(vals)):
        lo = max(0, i - w // 2)
        hi = min(len(vals), i + w // 2 + 1)
        out.append(sum(vals[lo:hi]) / (hi - lo))
    return out


class Canvas:
    def __init__(self, width: int, height: int, title: str, subtitle: str):
        self.w = width
        self.h = height
        self.parts: List[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            """<defs>
  <style>
    .bg { fill: #ffffff; }
    .panel { fill: #fafafa; stroke: #e2e8f0; stroke-width: 1; rx: 6; }
    .title { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 18px; font-weight: 700; fill: #0f172a; }
    .subtitle { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 12px; fill: #475569; }
    .ptitle { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 13.5px; font-weight: 700; fill: #0f172a; }
    .psub { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10.5px; fill: #64748b; }
    .axis { stroke: #334155; stroke-width: 1.2; }
    .grid { stroke: #e2e8f0; stroke-width: 1; stroke-dasharray: 3,3; }
    .zero { stroke: #94a3b8; stroke-width: 1; stroke-dasharray: 5,3; }
    .tick { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10px; fill: #475569; }
    .axlab { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10.5px; font-weight: 600; fill: #1e293b; }
    .legend { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10px; fill: #1e293b; }
    .note { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10px; fill: #334155; }
    .val { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10px; font-weight: 700; }
  </style>
</defs>""",
            f'<rect class="bg" x="0" y="0" width="{width}" height="{height}"/>',
            f'<text class="title" x="28" y="34">{esc(title)}</text>',
            f'<text class="subtitle" x="28" y="54">{esc(subtitle)}</text>',
        ]

    def add(self, elem: str) -> None:
        self.parts.append(elem)

    def write(self, path: Path) -> None:
        self.parts.append("</svg>")
        xml_str = "\n".join(self.parts)
        ET.fromstring(xml_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(xml_str, encoding="utf-8")


def draw_panel_frame(
    cv: Canvas,
    box: Tuple[int, int, int, int],
    title: str,
    sub: str,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    x_ticks: Sequence[Tuple[float, str]],
    y_ticks: Sequence[Tuple[float, str]],
    x_label: str,
    y_label: str,
) -> Callable[[float, float], Tuple[float, float]]:
    px, py, pw, ph = box
    cv.add(f'<rect class="panel" x="{px}" y="{py}" width="{pw}" height="{ph}"/>')
    cv.add(f'<text class="ptitle" x="{px+14}" y="{py+22}">{esc(title)}</text>')
    cv.add(f'<text class="psub" x="{px+14}" y="{py+38}">{esc(sub)}</text>')

    gx, gy = px + 58, py + 52
    gw, gh = pw - 78, ph - 92

    def map_pt(x: float, y: float) -> Tuple[float, float]:
        tx = (x - x_min) / max(x_max - x_min, 1e-12)
        ty = (y - y_min) / max(y_max - y_min, 1e-12)
        return gx + tx * gw, gy + gh - ty * gh

    for yv, ytxt in y_ticks:
        _, yy = map_pt(x_min, yv)
        cls = "zero" if abs(yv) < 1e-9 else "grid"
        cv.add(f'<line class="{cls}" x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}"/>')
        cv.add(f'<text class="tick" x="{gx-6}" y="{yy+3.5:.1f}" text-anchor="end">{esc(ytxt)}</text>')

    for xv, xtxt in x_ticks:
        xx, _ = map_pt(xv, y_min)
        cv.add(f'<line class="grid" x1="{xx:.1f}" y1="{gy}" x2="{xx:.1f}" y2="{gy+gh}"/>')
        cv.add(f'<text class="tick" x="{xx:.1f}" y="{gy+gh+15}" text-anchor="middle">{esc(xtxt)}</text>')

    cv.add(f'<line class="axis" x1="{gx}" y1="{gy+gh}" x2="{gx+gw}" y2="{gy+gh}"/>')
    cv.add(f'<line class="axis" x1="{gx}" y1="{gy}" x2="{gx}" y2="{gy+gh}"/>')
    cv.add(f'<text class="axlab" x="{gx+gw/2:.1f}" y="{gy+gh+32}" text-anchor="middle">{esc(x_label)}</text>')
    cv.add(
        f'<text class="axlab" transform="rotate(-90 {px+16} {gy+gh/2:.1f})" x="{px+16}" y="{gy+gh/2:.1f}" text-anchor="middle">{esc(y_label)}</text>'
    )
    return map_pt


def plot_polyline(
    cv: Canvas,
    map_pt: Callable[[float, float], Tuple[float, float]],
    xs: Sequence[float],
    ys: Sequence[float],
    color: str,
    width: float = 2.0,
    dash: str = "",
    opacity: float = 1.0,
) -> None:
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (map_pt(xv, yv) for xv, yv in zip(xs, ys)))
    d_attr = f' stroke-dasharray="{dash}"' if dash else ""
    cv.add(
        f'<polyline fill="none" stroke="{color}" stroke-width="{width}" stroke-opacity="{opacity}"{d_attr} points="{pts}"/>'
    )


def draw_legend(cv: Canvas, x: int, y: int, items: Sequence[Tuple[str, str, str]]) -> None:
    for i, (label, color, dash) in enumerate(items):
        yy = y + i * 16
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        cv.add(f'<line x1="{x}" y1="{yy}" x2="{x+18}" y2="{yy}" stroke="{color}" stroke-width="2.4"{d_attr}/>')
        cv.add(f'<text class="legend" x="{x+24}" y="{yy+3.5}">{esc(label)}</text>')


def build_fig1() -> None:
    fpo = load_jsonl(ROOT / "results/track1_threading_fpo++_s0/aspo_diag.jsonl")
    vfpo = load_jsonl(ROOT / "results/track1_threading_vanilla_fpo_s0/aspo_diag.jsonl")
    aspo = load_jsonl(ROOT / "results/track1_threading_aspo_s0/aspo_diag.jsonl")

    g_a05 = load_jsonl(ROOT / "results/track6_isaaclab/go2_aspo_eps005_1000_s0/track6_diag.jsonl")
    g_p05 = load_jsonl(ROOT / "results/track6_isaaclab/go2_ppo_eps005_600_s0/track6_diag.jsonl")
    g_a01 = load_jsonl(ROOT / "results/track6_isaaclab/go2_aspo_eps001_600_s0/track6_diag.jsonl")
    g1_a = load_jsonl(ROOT / "results/track6_isaaclab/g1_loco_aspo_600_s0/track6_diag.jsonl")

    C_FPO = "#0284c7"
    C_VFPO = "#475569"
    C_ASPO = "#dc2626"
    C_PPO = "#059669"

    cv = Canvas(
        1480,
        920,
        "Supplementary Diagnostics 1: Critic Quality, Gradient Alignment, Ratio Tails & Cross-Paradigm Surrogate",
        "Extracted from raw local logs (aspo_diag.jsonl & track6_diag.jsonl) — highlighting unplotted value-function, gradient cosine, and ratio tail behaviors.",
    )

    # Panel A: Track 1 Explained Variance
    mA = draw_panel_frame(
        cv,
        (24, 74, 706, 395),
        "A. Track 1 Critic Explained Variance (TwoArmThreading)",
        "FPO++ climbs monotonically (0.533 in iter 101-150); Vanilla FPO plateaus at 0.392",
        1,
        150,
        -0.1,
        0.7,
        [(1, "1"), (25, "25"), (50, "50"), (75, "75"), (100, "100"), (125, "125"), (150, "150")],
        [(-0.1, "-0.1"), (0.0, "0.0"), (0.2, "0.2"), (0.4, "0.4"), (0.6, "0.6")],
        "RL Iteration (48k steps / iter)",
        "Explained Variance",
    )
    for rows, color, lbl in [(vfpo, C_VFPO, "Vanilla FPO"), (aspo, C_ASPO, "ASPO"), (fpo, C_FPO, "FPO++")]:
        xs = [r["iteration"] for r in rows]
        ys = [r["explained_var"] for r in rows]
        plot_polyline(cv, mA, xs, ys, color, 1.0, opacity=0.25)
        plot_polyline(cv, mA, xs, smooth(ys, 7), color, 2.5)
    draw_legend(
        cv,
        445,
        140,
        [
            ("FPO++ (last=0.563, peak=0.611)", C_FPO, ""),
            ("Vanilla FPO (last=0.490, stalls ~0.39)", C_VFPO, ""),
            ("ASPO 50it (last=0.262)", C_ASPO, ""),
        ],
    )
    cv.add('<text class="note" x="95" y="422">Iter 101-150 mean: FPO++ 0.533 vs Vanilla FPO 0.392 (+0.141 critic gap)</text>')

    # Panel B: Track 1 grad_cos_pos_neg
    mB = draw_panel_frame(
        cv,
        (750, 74, 706, 395),
        "B. Track 1 Pos/Neg Advantage Gradient Cosine (diag/grad_cos_pos_neg)",
        "FPO++ turns negative (-0.362 by iter 150) cleanly separating good vs bad chunks; ASPO stays locked > +0.20",
        2,
        150,
        -0.45,
        0.45,
        [(2, "2"), (25, "25"), (50, "50"), (75, "75"), (100, "100"), (125, "125"), (150, "150")],
        [(-0.4, "-0.4"), (-0.2, "-0.2"), (0.0, "0.0"), (0.2, "+0.2"), (0.4, "+0.4")],
        "RL Iteration",
        "cos(g_pos, g_neg)",
    )
    for rows, color in [(vfpo, C_VFPO), (aspo, C_ASPO), (fpo, C_FPO)]:
        sub = [r for r in rows if r["iteration"] >= 2]
        xs = [r["iteration"] for r in sub]
        ys = [r["diag/grad_cos_pos_neg"] for r in sub]
        plot_polyline(cv, mB, xs, ys, color, 1.0, opacity=0.25)
        plot_polyline(cv, mB, xs, smooth(ys, 7), color, 2.5)
    draw_legend(
        cv,
        1140,
        136,
        [
            ("FPO++ (mean -0.084, final -0.362)", C_FPO, ""),
            ("Vanilla FPO (mean +0.042)", C_VFPO, ""),
            ("ASPO (mean +0.221, fighting self)", C_ASPO, ""),
        ],
    )

    # Panel C: Track 1 Log10(pos_ratio_max)
    mC = draw_panel_frame(
        cv,
        (24, 492, 706, 395),
        "C. Track 1 Extreme Ratio Tail (log10 diag/pos_ratio_max)",
        "Per-action MSE ratio explodes to 10.46x in Vanilla FPO vs Huber-bounded <= 1.30x in FPO++",
        1,
        150,
        0.0,
        1.1,
        [(1, "1"), (25, "25"), (50, "50"), (75, "75"), (100, "100"), (125, "125"), (150, "150")],
        [(0.0, "1.0x"), (math.log10(2.0), "2.0x"), (math.log10(5.0), "5.0x"), (1.0, "10.0x")],
        "RL Iteration",
        "Max Pos Ratio (log scale)",
    )
    for rows, color in [(vfpo, C_VFPO), (aspo, C_ASPO), (fpo, C_FPO)]:
        xs = [r["iteration"] for r in rows]
        ys = [math.log10(max(r["diag/pos_ratio_max"], 1.0)) for r in rows]
        plot_polyline(cv, mC, xs, ys, color, 1.8 if color == C_VFPO else 2.2, opacity=0.85)
    draw_legend(
        cv,
        410,
        558,
        [
            ("Vanilla FPO (max=10.46x, clipfrac=86.2%)", C_VFPO, ""),
            ("FPO++ (max=1.30x, mean cfm_delta=0.012)", C_FPO, ""),
            ("ASPO 50it (max=1.15x)", C_ASPO, ""),
        ],
    )

    # Panel D: Track 6 Surrogate Loss Contrast
    mD = draw_panel_frame(
        cv,
        (750, 492, 706, 395),
        "D. Track 6 Isaac Lab Surrogate Loss Trajectory (4,096 Envs)",
        "PPO stays purely negative (-0.002) while ASPO penalty turns surrogate positive (+0.011 Go2, +0.022 G1)",
        1,
        600,
        -0.004,
        0.016,
        [(1, "1"), (100, "100"), (200, "200"), (300, "300"), (400, "400"), (500, "500"), (600, "600")],
        [(-0.003, "-0.003"), (0.0, "0.000"), (0.005, "+0.005"), (0.010, "+0.010"), (0.015, "+0.015")],
        "Isaac Lab Iteration (up to 600)",
        "Surrogate Loss",
    )
    for rows, color, dash in [
        (g_p05, C_PPO, ""),
        (g_a05[:600], C_FPO, ""),
        (g_a01, C_ASPO, "5,3"),
        (g1_a, "#9333ea", ""),
    ]:
        xs = [r["iteration"] for r in rows]
        ys = [min(max(r["surrogate_loss"], -0.004), 0.016) for r in rows]
        plot_polyline(cv, mD, xs, smooth(ys, 11), color, 2.2, dash=dash)
    draw_legend(
        cv,
        1120,
        556,
        [
            ("Go2 PPO eps=0.05 (rew 39.31)", C_PPO, ""),
            ("Go2 ASPO eps=0.05 (rew 36.11@600)", C_FPO, ""),
            ("Go2 ASPO eps=0.01 (rew 8.54, stalled)", C_ASPO, "5,3"),
            ("G1 ASPO eps=0.05 (peak surr +0.022)", "#9333ea", ""),
        ],
    )

    cv.write(OUT_DIR / "fig1_rl_critic_ratio_dynamics.svg")


def build_fig2() -> None:
    # Load Track 3
    t3a_s = json.loads((ROOT / "results/track3a_boxcleanup_bc/critic_single_mse/train_diagnostics.json").read_text())["history"]
    t3a_e = json.loads((ROOT / "results/track3a_boxcleanup_bc/critic_ensemble_k5_mc/train_diagnostics.json").read_text())["history"]
    t3a_i = json.loads((ROOT / "results/track3a_boxcleanup_bc/critic_ensemble_k5_iql/train_diagnostics.json").read_text())["history"]
    t3b_s = json.loads((ROOT / "results/track3b_threading_vfpo_7.2M/critic_single_mse/train_diagnostics.json").read_text())["history"]
    t3b_e = json.loads((ROOT / "results/track3b_threading_vfpo_7.2M/critic_ensemble_k5_fulldata/train_diagnostics.json").read_text())["history"]

    # Load Track 5A
    t5a_x0 = load_jsonl(ROOT / "results/track5a_il_ablation/can_mlp_x0_aug/train_metrics.jsonl")
    t5a_u = load_jsonl(ROOT / "results/track5a_il_ablation/can_mlp_u_aug/train_metrics.jsonl")
    t5a_noaug = load_jsonl(ROOT / "results/track5a_il_ablation/can_mlp_u_noaug/train_metrics.jsonl")
    t5a_unet = load_jsonl(ROOT / "results/track5a_il_ablation/can_unet_128_u_aug/train_metrics.jsonl")

    # Load Track 5C
    d5c = json.loads((ROOT / "results/track5c_threading_distill/distill_results.json").read_text())["train_metas"]

    # Load GPU CSVs
    def gpu_mean(csv_path: Path) -> Tuple[float, float, float]:
        rows = list(csv.DictReader(csv_path.open()))
        utils = [float(r[" utilization.gpu [%]"].replace("%", "").strip()) for r in rows]
        mems = [float(r["memory.used [MiB]"].strip()) / 1024.0 for r in rows]
        return statistics.mean(utils), max(utils), max(mems)

    u5a, u5a_m, m5a = gpu_mean(ROOT / "results/track5a_il_ablation/phaseF_track5a_gpu.csv")
    u5b, u5b_m, m5b = gpu_mean(ROOT / "results/track5b_can_plasticity/phaseF_track5b_both_gpu.csv")
    u6, u6_m, m6 = gpu_mean(ROOT / "results/track6_isaaclab/phaseG_track6_go2_suite_gpu.csv")

    cv = Canvas(
        1480,
        920,
        "Supplementary Diagnostics 2: Q-Critic Overfitting Epochs, IL Loss Curves & Cross-Track GPU Utilization",
        "Uncovers Track 3A/3B epoch-3/4 val_mse minimum vs overfitting, Track 5A loss-vs-SR divergence, Track 5C distillation curves, and CPU-vs-GPU bottlenecks.",
    )

    # Panel A: Track 3 val_mse curves
    mA = draw_panel_frame(
        cv,
        (24, 74, 706, 395),
        "A. Track 3A & 3B Q-Critic Validation MSE Across Training Epochs",
        "MC critics reach min val_mse at Epoch 3-4 then overfit; IQL stagnates high (act_sens 0.96 -> 0.18)",
        1,
        40,
        0.050,
        0.095,
        [(1, "1"), (4, "4"), (10, "10"), (20, "20"), (30, "30"), (40, "40")],
        [(0.055, "0.055"), (0.065, "0.065"), (0.075, "0.075"), (0.085, "0.085"), (0.095, "0.095")],
        "Training Epoch",
        "Validation MSE",
    )
    plot_polyline(cv, mA, [x["epoch"] for x in t3a_s], [x["val_mse"] for x in t3a_s], "#0284c7", 2.2)
    plot_polyline(cv, mA, [x["epoch"] for x in t3a_e], [x["val_mse"] for x in t3a_e], "#059669", 2.2)
    plot_polyline(cv, mA, [x["epoch"] for x in t3a_i[:40]], [x["val_mse"] for x in t3a_i[:40]], "#dc2626", 2.0, dash="4,3")
    plot_polyline(cv, mA, [x["epoch"] for x in t3b_s], [x["val_mse"] for x in t3b_s], "#7c3aed", 2.0, dash="6,3")
    plot_polyline(cv, mA, [x["epoch"] for x in t3b_e], [x["val_mse"] for x in t3b_e], "#ea580c", 2.2)
    draw_legend(
        cv,
        400,
        135,
        [
            ("3A Single MSE (min ep4=0.055 -> ep40=0.071)", "#0284c7", ""),
            ("3A Ensemble K5 MC (min ep3=0.053 -> 0.062)", "#059669", ""),
            ("3A Ensemble K5 IQL (stuck 0.075-0.097)", "#dc2626", "4,3"),
            ("3B Single MSE (ep3=0.059 -> picked ep9=0.075!)", "#7c3aed", "6,3"),
            ("3B Ensemble K5 Full (ep4=0.059 -> 0.072)", "#ea580c", ""),
        ],
    )

    # Panel B: Track 5A train loss curves
    mB = draw_panel_frame(
        cv,
        (750, 74, 706, 395),
        "B. Track 5A Can Generative IL Training Loss vs Eval SR Divergence",
        "x0/x0 drops lowest (0.74@5k) yet peaks in Eval SR at 3k (96%->82%); u_noaug has lower loss than u_aug yet -14% SR",
        0,
        6000,
        0.0,
        14.5,
        [(0, "0"), (1000, "1k"), (2000, "2k"), (3000, "3k"), (4000, "4k"), (5000, "5k"), (6000, "6k")],
        [(0, "0"), (3, "3"), (6, "6"), (9, "9"), (12, "12"), (14, "14")],
        "Training Step",
        "Training Loss",
    )
    plot_polyline(cv, mB, [r["step"] for r in t5a_u], [r["loss"] for r in t5a_u], "#475569", 2.2)
    plot_polyline(cv, mB, [r["step"] for r in t5a_noaug], [r["loss"] for r in t5a_noaug], "#dc2626", 2.0, dash="5,3")
    plot_polyline(cv, mB, [r["step"] for r in t5a_unet], [r["loss"] for r in t5a_unet], "#9333ea", 2.0)
    plot_polyline(cv, mB, [r["step"] for r in t5a_x0], [r["loss"] for r in t5a_x0], "#0284c7", 2.5)
    draw_legend(
        cv,
        1075,
        138,
        [
            ("u/u + aug (loss 4.23, 90% / 54% SR)", "#475569", ""),
            ("u/u noaug (loss 2.94, 76% / 44% overfit)", "#dc2626", "5,3"),
            ("UNet-128 u/u (loss 2.05, 74% / 66% SR)", "#9333ea", ""),
            ("x0/x0 + aug (loss 0.89, 96%/96%@3k -> 82%/84%@6k)", "#0284c7", ""),
        ],
    )

    # Panel C: Track 5C distill curves
    mC = draw_panel_frame(
        cv,
        (24, 492, 706, 395),
        "C. Track 5C RL-to-BC Distillation CFM Loss (TwoArmThreading)",
        "BCInit starts lower (9.86) yet finishes worse (6.59, 67% SR) than FPOInit UnfrozenViT (6.45, 81% SR)",
        0,
        3000,
        6.0,
        12.8,
        [(0, "0"), (600, "600"), (1200, "1200"), (1800, "1800"), (2400, "2400"), (3000, "3000")],
        [(6.0, "6"), (8.0, "8"), (10.0, "10"), (12.0, "12")],
        "Distillation Step (300 filtered RL episodes)",
        "CFM Loss",
    )
    c_map = {
        "Student_FPOInit_FrozenViT": ("#059669", "5,3"),
        "Student_FPOInit_UnfrozenViT": ("#0284c7", ""),
        "Student_BCInit_UnfrozenViT": ("#dc2626", ""),
    }
    for m in d5c:
        col, dsh = c_map[m["name"]]
        pts = m["loss_curve"]
        plot_polyline(cv, mC, [p["step"] for p in pts], [p["cfm_loss"] for p in pts], col, 2.3, dash=dsh)
    draw_legend(
        cv,
        385,
        558,
        [
            ("FPOInit + UnfrozenViT (6.45, H=8: 84%/71%)", "#0284c7", ""),
            ("FPOInit + FrozenViT (6.66, 80%/48%, 1.09G)", "#059669", "5,3"),
            ("BCInit + UnfrozenViT (6.59, 67%/52%)", "#dc2626", ""),
        ],
    )

    # Panel D: Cross-Track GPU Utilization Bar Chart
    px, py, pw, ph = 750, 492, 706, 395
    cv.add(f'<rect class="panel" x="{px}" y="{py}" width="{pw}" height="{ph}"/>')
    cv.add(f'<text class="ptitle" x="{px+14}" y="{py+22}">D. Hardware Bottleneck Audit: Mean GPU Utilization &amp; Peak VRAM</text>')
    cv.add(f'<text class="psub" x="{px+14}" y="{py+38}">CPU MuJoCo RL keeps RTX 4090 idle 91.7% of the time; Isaac Lab GPU sim hits 74.3% mean (97% peak)</text>')
    gx, gy, gw, gh = px + 68, py + 62, pw - 96, ph - 115
    for v in [0, 25, 50, 75, 100]:
        yy = gy + gh - (v / 100.0) * gh
        cv.add(f'<line class="grid" x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}"/>')
        cv.add(f'<text class="tick" x="{gx-8}" y="{yy+3.5:.1f}" text-anchor="end">{v}%</text>')
    cv.add(f'<line class="axis" x1="{gx}" y1="{gy+gh}" x2="{gx+gw}" y2="{gy+gh}"/>')
    cv.add(f'<line class="axis" x1="{gx}" y1="{gy}" x2="{gx}" y2="{gy+gh}"/>')

    bars = [
        ("Track 5B: Can RL (MuJoCo CPU)", u5b, u5b_m, m5b, "#dc2626"),
        ("Track 5A: Can IL (RAM-Cached)", u5a, u5a_m, m5a, "#f59e0b"),
        ("Track 6: Go2 RL (Isaac Lab GPU)", u6, u6_m, m6, "#059669"),
    ]
    bw = 115
    gap = (gw - len(bars) * bw) / (len(bars) + 1)
    for i, (lbl, mean_u, peak_u, peak_gb, col) in enumerate(bars):
        bx = gx + gap + i * (bw + gap)
        bh = (mean_u / 100.0) * gh
        by = gy + gh - bh
        ph_y = gy + gh - (peak_u / 100.0) * gh
        cv.add(f'<rect x="{bx:.1f}" y="{ph_y:.1f}" width="{bw}" height="{(peak_u/100.0)*gh:.1f}" fill="{col}" fill-opacity="0.16" stroke="{col}" stroke-dasharray="4,3"/>')
        cv.add(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" fill-opacity="0.88"/>')
        cv.add(f'<text class="val" x="{bx+bw/2:.1f}" y="{by-6:.1f}" text-anchor="middle" fill="{col}">Mean {mean_u:.1f}%</text>')
        cv.add(f'<text class="note" x="{bx+bw/2:.1f}" y="{ph_y-6:.1f}" text-anchor="middle">Peak {peak_u:.0f}% | {peak_gb:.1f}G</text>')
        cv.add(f'<text class="axlab" x="{bx+bw/2:.1f}" y="{gy+gh+18}" text-anchor="middle">{esc(lbl)}</text>')

    cv.write(OUT_DIR / "fig2_il_critic_and_gpu_diagnostics.svg")


def main() -> None:
    build_fig1()
    build_fig2()
    print("Generated SVGs successfully in", OUT_DIR)


if __name__ == "__main__":
    main()
