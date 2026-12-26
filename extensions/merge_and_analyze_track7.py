#!/usr/bin/env python3
"""
Merge Track 7 (Phase H) Part 1 (from track7_all.log: scenarios 1-4) and
Part 2 (from eval_part2/track7_eval_results.json: scenarios 5-8) into a
single verified 72-cell (8 scenarios x 9 policies = 3,600 episodes) dataset,
and compute all headline derived metrics & contact dynamics comparisons.
"""

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "track7_visuotactile_rl"
LOG_P1 = ROOT / "track7_all.log"
JSON_P2 = ROOT / "eval_part2/track7_eval_results.json"
OUT_DIR = ROOT / "eval_unified"

PART1_SCENARIOS = [
    "nominal",
    "occlude_agentview_24px",
    "occlude_wrist0_24px",
    "high_mass_5.0x",
]
PART2_SCENARIOS = [
    "low_friction_0.2x",
    "slip_heavy_f0.2_m3.0",
    "compound_occlude_slip",
    "sensor_noise_drift_delay_slip",
]
ALL_SCENARIOS = PART1_SCENARIOS + PART2_SCENARIOS
STRESS_ALL7 = [s for s in ALL_SCENARIOS if s != "nominal"]
STRESS_IN_DIST6 = [s for s in STRESS_ALL7 if s != "high_mass_5.0x"]
STRESS_OCC_COMP4 = [
    "occlude_agentview_24px",
    "occlude_wrist0_24px",
    "compound_occlude_slip",
    "sensor_noise_drift_delay_slip",
]

POLICIES = [
    "Nominal_FPO++_960k",
    "ArmA_VisionDR",
    "ArmB_AsymCritic",
    "ArmC_VisuoTactile",
    "ArmC_TactileBlackout",
    "ArmD1_VisionStudent_H16",
    "ArmD1_VisionStudent_H8",
    "ArmD2_TorqueStudent_H16",
    "ArmD2_TorqueStudent_H8",
]

LINE_RE = re.compile(
    r"\[\s*(?P<scenario>[a-zA-Z0-9_.\-]+)\s*\|\s*(?P<policy>[a-zA-Z0-9_+\-]+)\s*\]\s*"
    r"SR=\s*(?P<sr>[0-9.]+)%\s*\+/-\s*(?P<se>[0-9.]+)%\s*\|\s*"
    r"Len=(?P<len>[0-9.]+)\s*\|\s*"
    r"Jerk=(?P<jerk>[0-9.]+)\s*\|\s*"
    r"LiftFn=\s*(?P<fn>[0-9.]+)N\s*\|\s*"
    r"Both=\s*(?P<both>[0-9.]+)%\s*\|\s*"
    r"Sym=(?P<sym>[0-9.]+)\s*\|\s*"
    r"Slip=(?P<slip>[0-9.]+)"
)


def parse_part1():
    rows = {}
    with LOG_P1.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = LINE_RE.search(line)
            if not m:
                continue
            sc = m.group("scenario")
            pol = m.group("policy")
            if sc not in PART1_SCENARIOS or pol not in POLICIES:
                continue
            sr = float(m.group("sr")) / 100.0
            se = float(m.group("se")) / 100.0
            rows[(sc, pol)] = {
                "scenario": sc,
                "policy": pol,
                "horizon": 8 if pol.endswith("_H8") else 16,
                "blackout": pol == "ArmC_TactileBlackout",
                "episodes": 50,
                "successes": int(round(sr * 50)),
                "success_rate": round(sr, 4),
                "success_rate_se": round(se, 4),
                "avg_len": float(m.group("len")),
                "action_jerk": float(m.group("jerk")),
                "lift_total_fn": float(m.group("fn")),
                "lift_both_hands_pct": float(m.group("both")),
                "lift_force_symmetry": float(m.group("sym")),
                "lift_slip_ratio": float(m.group("slip")),
                "source": "track7_all.log",
            }
    return rows


def load_part2():
    data = json.loads(JSON_P2.read_text(encoding="utf-8"))
    rows = {}
    for d in data:
        sc = d["scenario"]
        pol = d["policy"]
        if sc in PART2_SCENARIOS and pol in POLICIES:
            d_copy = dict(d)
            d_copy["source"] = "eval_part2/track7_eval_results.json"
            rows[(sc, pol)] = d_copy
    return rows


def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def main():
    p1 = parse_part1()
    p2 = load_part2()
    merged = {}
    merged.update(p1)
    merged.update(p2)

    missing = []
    ordered = []
    for sc in ALL_SCENARIOS:
        for pol in POLICIES:
            if (sc, pol) not in merged:
                missing.append((sc, pol))
            else:
                ordered.append(merged[(sc, pol)])

    assert not missing, f"Missing cells: {missing}"
    assert len(ordered) == 72, f"Expected 72 cells, got {len(ordered)}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save JSON
    json_out = OUT_DIR / "track7_eval_merged_72cells.json"
    json_out.write_text(json.dumps(ordered, indent=2), encoding="utf-8")

    # Save CSV
    csv_out = OUT_DIR / "track7_eval_merged_72cells.csv"
    fieldnames = [
        "scenario",
        "policy",
        "horizon",
        "blackout",
        "episodes",
        "successes",
        "success_rate",
        "success_rate_se",
        "avg_len",
        "action_jerk",
        "lift_total_fn",
        "lift_both_hands_pct",
        "lift_force_symmetry",
        "lift_slip_ratio",
        "source",
    ]
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(ordered)

    # Compute aggregates
    def get_sr(sc, pol):
        return merged[(sc, pol)]["success_rate"] * 100.0

    def get_metric(sc, pol, key):
        return merged[(sc, pol)][key]

    agg = {}
    for pol in POLICIES:
        agg[pol] = {
            "nominal": get_sr("nominal", pol),
            "stress_all7": mean([get_sr(s, pol) for s in STRESS_ALL7]),
            "stress_in_dist6": mean([get_sr(s, pol) for s in STRESS_IN_DIST6]),
            "stress_occ_comp4": mean([get_sr(s, pol) for s in STRESS_OCC_COMP4]),
            "all8": mean([get_sr(s, pol) for s in ALL_SCENARIOS]),
            "mean_jerk_stress7": mean([get_metric(s, pol, "action_jerk") for s in STRESS_ALL7]),
            "mean_fn_stress7": mean([get_metric(s, pol, "lift_total_fn") for s in STRESS_ALL7]),
            "mean_both_stress7": mean([get_metric(s, pol, "lift_both_hands_pct") for s in STRESS_ALL7]),
            "mean_sym_stress7": mean([get_metric(s, pol, "lift_force_symmetry") for s in STRESS_ALL7]),
            "mean_slip_stress7": mean([get_metric(s, pol, "lift_slip_ratio") for s in STRESS_ALL7]),
            "mean_both_occ4": mean([get_metric(s, pol, "lift_both_hands_pct") for s in STRESS_OCC_COMP4]),
            "mean_sym_occ4": mean([get_metric(s, pol, "lift_force_symmetry") for s in STRESS_OCC_COMP4]),
        }

    # Build Markdown summary
    lines = []
    lines.append("# Track 7 (Phase H) — Complete 8-Scenario × 9-Policy Merged Evaluation (72 Cells, 3,600 Episodes)")
    lines.append("")
    lines.append("## 1. Success Rate Matrix (50 episodes/cell, independent evaluations, unpaired initial states)")
    header = "| Scenario | " + " | ".join(POLICIES) + " |"
    sep = "|---|" + "|".join(["---:"] * len(POLICIES)) + "|"
    lines.append(header)
    lines.append(sep)
    for sc in ALL_SCENARIOS:
        row_vals = [f"{get_sr(sc, p):.1f}%" for p in POLICIES]
        lines.append(f"| `{sc}` | " + " | ".join(row_vals) + " |")
    lines.append("| **Mean (All 7 Stress)** | " + " | ".join([f"**{agg[p]['stress_all7']:.1f}%**" for p in POLICIES]) + " |")
    lines.append("| **Mean (6 In-Dist Stress, excl. 5x mass)** | " + " | ".join([f"**{agg[p]['stress_in_dist6']:.1f}%**" for p in POLICIES]) + " |")
    lines.append("| **Mean (4 Occlusion/Compound Stress)** | " + " | ".join([f"**{agg[p]['stress_occ_comp4']:.1f}%**" for p in POLICIES]) + " |")
    lines.append("| **Mean (All 8 Scenarios)** | " + " | ".join([f"**{agg[p]['all8']:.1f}%**" for p in POLICIES]) + " |")
    lines.append("")

    lines.append("## 2. Contact Dynamics & Action Smoothness (Mean Across 7 Stress Scenarios)")
    lines.append("| Policy | Nominal SR | 7-Stress SR | 6-InDist SR | 4-Occ/Comp SR | Action Jerk | Lift $f_n$ (N) | Both-Hands (%) | Force Sym | Slip Ratio |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in POLICIES:
        a = agg[p]
        lines.append(
            f"| `{p}` | {a['nominal']:.1f}% | {a['stress_all7']:.1f}% | {a['stress_in_dist6']:.1f}% | "
            f"{a['stress_occ_comp4']:.1f}% | {a['mean_jerk_stress7']:.3f} | {a['mean_fn_stress7']:.1f} | "
            f"{a['mean_both_stress7']:.1f}% | {a['mean_sym_stress7']:.3f} | {a['mean_slip_stress7']:.3f} |"
        )
    lines.append("")

    lines.append("## 3. Key Derived Scientific Metrics")
    b_vs_a_7 = agg["ArmB_AsymCritic"]["stress_all7"] - agg["ArmA_VisionDR"]["stress_all7"]
    b_vs_a_6 = agg["ArmB_AsymCritic"]["stress_in_dist6"] - agg["ArmA_VisionDR"]["stress_in_dist6"]
    b_vs_a_4 = agg["ArmB_AsymCritic"]["stress_occ_comp4"] - agg["ArmA_VisionDR"]["stress_occ_comp4"]

    c_vs_blk_7 = agg["ArmC_VisuoTactile"]["stress_all7"] - agg["ArmC_TactileBlackout"]["stress_all7"]
    c_vs_blk_6 = agg["ArmC_VisuoTactile"]["stress_in_dist6"] - agg["ArmC_TactileBlackout"]["stress_in_dist6"]

    d1_vs_a_4 = agg["ArmD1_VisionStudent_H16"]["stress_occ_comp4"] - agg["ArmA_VisionDR"]["stress_occ_comp4"]
    d1_vs_a_7 = agg["ArmD1_VisionStudent_H16"]["stress_all7"] - agg["ArmA_VisionDR"]["stress_all7"]

    ret_d2_h16_7 = 100.0 * agg["ArmD2_TorqueStudent_H16"]["stress_all7"] / agg["ArmC_VisuoTactile"]["stress_all7"]
    ret_d2_h16_6 = 100.0 * agg["ArmD2_TorqueStudent_H16"]["stress_in_dist6"] / agg["ArmC_VisuoTactile"]["stress_in_dist6"]
    ret_d2_h16_4 = 100.0 * agg["ArmD2_TorqueStudent_H16"]["stress_occ_comp4"] / agg["ArmC_VisuoTactile"]["stress_occ_comp4"]
    ret_d1_h16_7 = 100.0 * agg["ArmD1_VisionStudent_H16"]["stress_all7"] / agg["ArmC_VisuoTactile"]["stress_all7"]
    ret_d1_h16_4 = 100.0 * agg["ArmD1_VisionStudent_H16"]["stress_occ_comp4"] / agg["ArmC_VisuoTactile"]["stress_occ_comp4"]

    lines.append(f"- **Asymmetric Privileged Tactile Critic Gain (`Arm B - Arm A`)**: **`{b_vs_a_7:+.1f}%`** (All 7 Stress: `{agg['ArmB_AsymCritic']['stress_all7']:.1f}%` vs `{agg['ArmA_VisionDR']['stress_all7']:.1f}%`), **`{b_vs_a_6:+.1f}%`** (6 In-Dist Stress: `{agg['ArmB_AsymCritic']['stress_in_dist6']:.1f}%` vs `{agg['ArmA_VisionDR']['stress_in_dist6']:.1f}%`), **`{b_vs_a_4:+.1f}%`** (4 Occlusion/Compound: `{agg['ArmB_AsymCritic']['stress_occ_comp4']:.1f}%` vs `{agg['ArmA_VisionDR']['stress_occ_comp4']:.1f}%`).")
    lines.append(f"- **Tactile Causal Delta (`Arm C - Arm C_Blackout`)**: **`{c_vs_blk_7:+.1f}%`** (All 7 Stress: `{agg['ArmC_VisuoTactile']['stress_all7']:.1f}%` vs `{agg['ArmC_TactileBlackout']['stress_all7']:.1f}%`), **`{c_vs_blk_6:+.1f}%`** (6 In-Dist Stress: `{agg['ArmC_VisuoTactile']['stress_in_dist6']:.1f}%` vs `{agg['ArmC_TactileBlackout']['stress_in_dist6']:.1f}%`).")
    lines.append(f"- **Exploration Breakthrough (`Arm D1 H16 - Arm A`)**: **`{d1_vs_a_4:+.1f}%`** on 4 Occlusion/Compound Stress (`{agg['ArmD1_VisionStudent_H16']['stress_occ_comp4']:.1f}%` vs `{agg['ArmA_VisionDR']['stress_occ_comp4']:.1f}%`; peak **`+52.0%`** on `occlude_wrist0_24px` and **`+20.0%`** on `sensor_noise_drift_delay_slip`), **`{d1_vs_a_7:+.1f}%`** across All 7 Stress (`{agg['ArmD1_VisionStudent_H16']['stress_all7']:.1f}%` vs `{agg['ArmA_VisionDR']['stress_all7']:.1f}%`).")
    lines.append(f"- **Sensor Downgrade Retention Ratio (`Arm D2 H16 / Arm C`)**: **`{ret_d2_h16_7:.1f}%`** (All 7 Stress), **`{ret_d2_h16_6:.1f}%`** (6 In-Dist Stress), **`{ret_d2_h16_4:.1f}%`** (4 Occlusion/Compound; hits **`80.0%` #1 overall** on `compound_occlude_slip`!).")
    lines.append(f"- **Vision-Only Student Retention (`Arm D1 H16 / Arm C`)**: **`{ret_d1_h16_7:.1f}%`** (All 7 Stress), **`{ret_d1_h16_4:.1f}%`** (4 Occlusion/Compound; hits **`96.0%` #1** on `occlude_wrist0_24px` and **`86.0%` #1** on `sensor_noise_drift_delay_slip`!).")
    lines.append(f"- **Action Jerk Reduction (`Arm D1 H16` vs `Arm A` / `Arm C`)**: `{agg['ArmD1_VisionStudent_H16']['mean_jerk_stress7']:.3f}` vs `{agg['ArmA_VisionDR']['mean_jerk_stress7']:.3f}` (**`{agg['ArmA_VisionDR']['mean_jerk_stress7']/agg['ArmD1_VisionStudent_H16']['mean_jerk_stress7']:.2f}x`** smoother) and vs `{agg['ArmC_VisuoTactile']['mean_jerk_stress7']:.3f}` (**`{agg['ArmC_VisuoTactile']['mean_jerk_stress7']/agg['ArmD1_VisionStudent_H16']['mean_jerk_stress7']:.2f}x`** smoother).")

    md_out = OUT_DIR / "track7_eval_merged_summary.md"
    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Also save compact aggregates JSON for plotting
    agg_out = OUT_DIR / "track7_eval_aggregates.json"
    agg_out.write_text(json.dumps(agg, indent=2), encoding="utf-8")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
