<div align="center">

# DexFlow-RL | FPO++ Dexterous Manipulation: Single-GPU Reproduction, Optimization Theory, Sim2Real, Visuo-Tactile RL & Shadow Hand

**English** | **[简体中文](README_zh.md)**

[![Flow Matching](https://img.shields.io/badge/Policy-Flow_Matching_ODE-0284C7)](#)
[![Online RL](https://img.shields.io/badge/Fine--Tuning-Online_RL_(FPO++)-059669)](#)
[![Dexterous Hands](https://img.shields.io/badge/Control-24--DoF_Inspire_%2B_20--DoF_Shadow_Hand-7C3AED)](#)
[![Visuo-Tactile](https://img.shields.io/badge/Tactile-Asymmetric_Critic_%2B_Distillation-EA580C)](#)
[![Sim2Real](https://img.shields.io/badge/Sim2Real-Latency_Alignment_%2B_DR-D97706)](#)
[![Hardware](https://img.shields.io/badge/Hardware-1×_RTX_4090_(24GB)-334155)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[**50s Demo Video**](assets/demo_dexflow_rl.mp4) · [**Success vs. Failure**](docs/CASE_STUDIES.md) · [**Upstream vs. Contributions**](docs/UPSTREAM_VS_CONTRIBUTIONS.md) · [**Master Summary**](results/SUMMARY_MASTER.md) · [**Final Report**](docs/FINAL_REPORT.md) · [**P0 Ablation Results**](docs/P0_FOLLOWUP_EXPERIMENTS.md)

</div>

---

> **One-Line Positioning:** A single-GPU (`1× RTX 4090`), audit-verified **8-track research & systems extension** of [**FPO++** (*Flow Policy Gradients for Robot Control*, arXiv:2602.02481)](https://arxiv.org/abs/2602.02481) spanning **24-DoF bimanual Inspire dexterous hands**, **14-DoF sub-millimeter threading**, **20-DoF Shadow Hand in-hand reorientation**, **flow-RL trust-region theory**, **Sim2Real latency & occlusion recovery**, **visuo-tactile RL & cross-modal distillation**, and **test-time $Q$-critic scaling**—while keeping upstream [`amazon-far/fpo-control`](https://github.com/amazon-far/fpo-control) (`8f460e4`) **100% unmodified**.

---

## Project Demo (< 1 Min) & Success vs. Failure Preview

<p align="center">
  <img src="assets/demo_preview.gif" width="88%" alt="DexFlow-RL 50-Second Showcase Preview"/>
</p>

<p align="center">
  <b>▶ Watch Full Videos &amp; Direct Stress-Test Clips:</b>
  <a href="assets/demo_dexflow_rl.mp4"><b>50s Project Showcase (4.2 MB)</b></a> &nbsp;|&nbsp;
  <a href="assets/success_vs_failure_comparison.mp4"><b>39s Side-by-Side Success vs. Failure (3.7 MB)</b></a> &nbsp;|&nbsp;
  <a href="docs/CASE_STUDIES.md"><b>Full Failure Taxonomy</b></a><br>
  <b>Extra Stress-Test Rollout Clips (<code>assets/clips/</code>):</b>
  <a href="assets/clips/track2b_dr_occ24_pass.mp4">Track 2B 24px Occ Recovery</a> ·
  <a href="assets/clips/track2b_lat100_raw.mp4">100ms Raw (Fail)</a> vs. <a href="assets/clips/track2b_lat100_aligned.mp4">100ms Aligned (Pass)</a> ·
  Track 7 Occ+Slip: <a href="assets/clips/track7_armA_occ_slip.mp4">Arm A</a> / <a href="assets/clips/track7_armB_occ_slip.mp4">Arm B</a> / <a href="assets/clips/track7_armC_occ_slip.mp4">Arm C</a> / <a href="assets/clips/track7_armD1_occ_slip.mp4">Arm D1</a>
</p>

---

## Upstream FPO++ vs. Personal Contributions (Clean Boundary)

Upstream [`amazon-far/fpo-control`](https://github.com/amazon-far/fpo-control) (`8f460e4`) is **never vendored or modified** (`git status` clean). All original research, diagnostics, wrappers, models, and figures live under [`extensions/`](extensions/), [`configs/`](configs/), [`docs/`](docs/), and [`results/`](results/). See the complete file-by-file matrix in [**`docs/UPSTREAM_VS_CONTRIBUTIONS.md`**](docs/UPSTREAM_VS_CONTRIBUTIONS.md).

| Layer | Upstream `amazon-far/fpo-control` | Personal Contributions in `DexFlow-RL` |
| :--- | :--- | :--- |
| **Base Models & Checkpoints** | `FlowMatchingPolicy`, `ViT`, `isaaclab_fpo`, pretrained Flow-BC checkpoints | **Unmodified.** Reused strictly as baseline/init; documented paper-vs-code quirks ([`REPO_ARCHITECTURE.md`](docs/REPO_ARCHITECTURE.md)). |
| **Single-GPU Systems** | Official `30×1600, mb=8` (48 GB L40S; OOMs at `21.14 GiB` EGL on 24 GB) | Mathematically equivalent **`15×3200, mb24/ga3`** (`16.7 GiB` VRAM), out-of-tree texture fix, & 7-module audit remediation (`*_audit_clean/`). |
| **Theory & Diagnostics (Tracks 1 & 6)** | `ppo` / `aspo` trust-region flags | Split $A^+/A^-$ ratio & gradient probes (`aspo_diag.jsonl`), **Propositions 1 & 2**, **ASPO Gradient Paradox**, & cross-simulator Isaac Lab `Go2` proof (`PPO 2.71× ASPO` at `ε=0.01`). |
| **Sim2Real, Kinematics & BoN (Tracks 2–4)** | Clean-sim nominal eval only | `sim2real_env.py`, Zero-Training Latency Alignment (`58%→98%`), 15-iter DR (`14%→80%`), `TwoStreamQCritic` Best-of-$N$ (`+1.0 ms`), & 24-DoF Santello Synergy PCA (`7.5×↓` hand desync). |
| **IL, Plasticity & Flywheel (Track 5)** | Basic `u/u` BC pretraining | `33×` RAM-cached IL ablation (`x0/x0` `96%/96%`, UNet FiLM bloat audit), BC→RL plasticity falsification (`+56.6%`), & RL→BC Distillation (**`89%` Zero @ `H=8`**, `9.3×↓` jerk). |
| **Visuo-Tactile RL & Distillation (Track 7 + P0)** | Not in upstream | MuJoCo 26-geom contact audit, **Zero-Init Residual Tactile Adapter** (`max \|Δa\|=0.0`), `TwoStreamTactileCritic`, 3,600-ep audit-clean matrix, & **P0 Exp 1–3 complete empirical verification (`25,300` eval eps)** decoupling latency phase vs. frequency, deployable 6-tier sensors (3-seed), & 3-seed Critic/tactile/torque attribution. |
| **20-DoF Shadow Hand BC→RL (Track 8)** | Not in upstream (locomotion-only) | Ported `isaaclab_fpo` to Shadow Hand cube reorientation, diagnosed shared-clipping critic starvation (`value_loss_coef=1e-3`), & built 2-seed multimodal BC→RL + `~280k`-ep OOD suite (**7/7 sweep**, **`2.72×`** vs `Gauss BC→PPO`). |

---

## Executive Summary (All 8 Tracks — Audit-Clean Verified)

Full machine-readable ledger: [`results/SUMMARY_MASTER.md`](results/SUMMARY_MASTER.md) · [`SUMMARY_MASTER.csv`](results/SUMMARY_MASTER.csv) · [`SUMMARY_MASTER.json`](results/SUMMARY_MASTER.json) · [`configs/training_configs_master.json`](configs/training_configs_master.json).

| Track | Task & Embodiment | Headline Quantitative Result (Audit-Clean) | Core Scientific & Engineering Insight |
| :--- | :--- | :--- | :--- |
| **Phase B**<br>Single-GPU Repro | `TwoArmBoxCleanup`<br>*(24-DoF Inspire, 3×84×84 ViT)* | **98.3%–100.0%** Zero SR, **88.3%** Rand SR (`480k–960k`, from `25%` init / `74%` BC) | `15×3200, mb24/ga3` fits **16.7 GiB VRAM** with identical `375` effective minibatch size, matching paper Fig. 5. |
| **Track 1**<br>Theory & ASPO | `TwoArmThreading`<br>*(14-DoF Insertion, `0→7.20M`, **2,800** eps)* | **`FPO++` 92.5% Zero / 52.5% Rand** vs. `Vanilla FPO` **68.0% / 34.0%** ($+24.5\%, z=6.4\sigma$); `ASPO @ 2.4M`: **45.0% / 16.0%** | Proved **Two-Act Stability–Speed Tradeoff** & **ASPO Gradient Paradox** (`2.14×` larger pre-clip grad yet `-30%` BC drift via $O(1/\epsilon_{\text{spo}})$ pinning). |
| **Track 2 & 2B**<br>Sim2Real & Latency | `TwoArmBoxCleanup`<br>*(14 Sim2Real conds, **2,900+** eps)* | `100 ms` align (0 GPU): `58% →` **`98.0%`**; 15-iter DR: `agentview 24px occ` `14% →` **`80.0%`** (`98%` nom) | Discovered **Physical-vs-Visual Dissociation**, **Zero-Training Chunk Latency Alignment** *(verified vs. replanning frequency in P0 Exp 2)*, and **Frozen-ViT Multi-View Fusion Recovery**. |
| **Track 3A & 3B**<br>Best-of-$N$ $Q$-Critic | `BoxCleanup` Base BC & `Threading` VFPO | `BoxCleanup`: `41.2% →` **`72.5%`** (`N=32`, `+1.0 ms`); Audit-Clean CDQ2 IQL `26.2% →` **`46.2%`**; `Threading`: `37% →` **`74.0%`** (`σ=0.25, N=32, LCB`) | `TwoStreamQCritic` (`985–1,880 Hz`); exposed **Goodhart cliff** (`N=64`), sparse TD attenuation (`2.3×`), and **low-temp proposal rescue**. |
| **Track 4**<br>Hand Kinematics | `TwoArmBoxCleanup`<br>*(24-DoF Inspire, 0 GPU)* | Bimanual anti-phase **`PC2` crushed `7.5×`** (`14.3% → 1.9%`); Lift finger drift **`+97%`**; `-6.1 cm` wrist dip; `+32%` closure | Ground-truth MuJoCo audit + counterfactual drift + Santello PCA explaining *how* RL confers `+60%–74%` zero-DR load/stiffness robustness. |
| **Track 5A/5B/5C**<br>IL, Plasticity & Distill | `Can` & `TwoArmThreading`<br>*(Audit-Clean Rerun)* | `5A`: **`x0/x0` 96%/96%**; `5B`: converged BC crushes early BC in RL (**`+56.6%`**); `5C` *(Clean)*: **`89.0% Zero / 58.0% Rand @ H=8`** (`9.3×↓` jerk, `56s`) | Exposed `71–83%` UNet FiLM bloat, falsified "converged BC loses plasticity", and broke `H=8` Horizon Lock-In (`11% → 89%`). |
| **Track 6**<br>Isaac Lab Proof | `Unitree-Go2` & `G1`<br>*(4,096 envs, Audit-Clean)* | Tight `ε=0.01`: **`PPO +23.18`** vs. **`ASPO +8.54`** (**`2.71×`**!); `ε=0.05`: `PPO 39.31` (600 it) > `ASPO 38.95` (1000 it); `G1 25.47` | Cross-simulator proof of **Proposition 2** with post-update ratio probes (`1.79×` smaller `logR_std`, `+35%` $g_-/g_+$ skew). |
| **Track 7**<br>Visuo-Tactile RL | `TwoArmBoxCleanup`<br>*(Audit-Clean, **3,600** eps)* | Contact audit: Approach `34×↓`, Lift $f_n$ `1.95×`; **`Arm B` #1 RL (`67.1%` All-7, `84%` Occ+Slip, `74%` nom)**; **`Arm C` (`65.7%`, `+2.9%` bias-free blackout)**; **`D1/D2`** `92–96%` ret., **`4.2–6.8×↓` jerk** | Zero-Init Tactile Adapter (`max \|Δa\|=0.0`), positive bias-free blackout (`+18%` heavy slip), & cross-modal distillation (`D2` `#1` `84%` noise+slip). *(Expanded in P0 Exp 1 & 3 below.)* |
| **Track 8**<br>20-DoF Shadow Hand | `Isaac-Repose-Cube-Shadow`<br>*(`~280k` OOD eval eps)* | **Scratch (`163.8M`):** `PPO 25.71–26.00` (`12.61` OOD) > `FPO-PPO 16.25`. **Generative BC→RL (`65.5M`, core problem):** **`Flow BC→FPO-ASPO ε=0.01`** sweeps **7/7** (**`16.18` nom / `7.53` OOD**, **`2.72×`** `Gauss BC→PPO` `2.77`) | **Reframed core question:** *Given a pretrained generative manipulation policy, how to improve nominal & OOD skill via online RL without catastrophic forgetting?* Proved **ASPO Double-Edged Sword**. |
| **P0 Exp 2**<br>Latency Decoupling | `TwoArmBoxCleanup`<br>*(60 cells × 100 = **6,000** eps)* | `0ms` `[2:16]-[0:14]`: `-6%/-9%`; 5 delayed regimes: pure freq `[0:14]-[0:16]` hurts **9/10** (`-2.6%/-9.6%`), phase align `[2:16]-[0:14]` wins **10/10** (**`+27.4%/+29.0%`**, `100ms` **`95%/97%`**, jitter+framedrop **`86%/89%`**) | Clean **double dissociation** (`Peak VRAM 23,881 MiB`): latency gains come strictly from chunk phase alignment, not shorter replanning periods. |
| **P0 Exp 3**<br>Deployable Tactile | `TwoArmBoxCleanup`<br>*(6 tiers × 3 seeds = **8,100** eps)* | Core Stress: `T0 65.1% → T1 68.9% / T2 68.4% →` **`T3 70.4%`** (`#1` `occ+slip 82.7%`) → **`T4 71.3%`** (`#1` Core) > `T5 Oracle 69.8%`; `T4` drops to `64.0%` at `30N` sat+drift | Zero-privilege real sensors beat Sim Oracle (`Peak VRAM 15,265 MiB`); **`T3_normal_shear`** is the overall Pareto winner (Core `70.4%` / Sensor `76.3%`: `80.7%` sat+drift, `80.0%` dropout). |
| **P0 Exp 1 (3-Seed)**<br>Tactile vs. Torque | `TwoArmBoxCleanup`<br>*(14 runs, 224 cells = **11,200** eps)* | `best_balanced` (`n=3`): `B0 52.9%` → `BQ 59.1% (+6.3%)` → `BT 60.7% (+7.8%)` << **`BTQ 74.6% (+21.7%)`** All-7 & **`65.3% (+38.8%)`** 4-Occ (`latest`: **`75.0%`** / **`61.7%`**, Nom **`97.3%`**); `BTQ_clean30` **`100.0%`** nom | Fixed-width `TwoStreamTactileCritic` (`Peak 17,650 MiB`): **strictly monotonic + super-additive complementarity (`B0 < BQ < BT << BTQ`)** exceeding sum of single-modality gains by **`+7.6%~+9.1%`** (All-7) & **`+20.8%~+22.5%`** (4-Occ)! |

---

## Visual Highlights

### 1. Track 7 (Audit-Clean): Contact-Rich Visuo-Tactile Flow RL & Cross-Modal Distillation (`3,600` Episodes)

<p align="center">
  <img src="results/track7_visuotactile_audit_clean/figures/fig2_track7_audit_clean_5arm.svg" width="100%" alt="Track 7 Audit-Clean 5-Arm Evaluation"/>
</p>

> **Key Insight & Resolved Attribution (Track 7 → P0 Exp 1 & 3):** Eliminating all 5 v1 confounders lifted `Arm C` from `53.1% → 65.7%` (`5×` mass `4% → 88%`) and flipped bias-free tactile blackout positive (`+2.9%` All-7, `+18%` heavy slip, `+14%` agentview occ), while `Arm B` (`67.1%` All-7, `84%` Occ+Slip) won `#1` overall RL and distilled students `D1/D2` retained `92–96%` of Teacher performance at `4.2–6.8×` lower action jerk (`D1 H8` `92%` nominal). Follow-up **P0 Exp 1 (3-seed complete, `11,200` eps)** and **P0 Exp 3 (3-seed complete, `8,100` eps)** below directly isolate fixed-width Critic/tactile/torque super-additive complementarity (`B0 < BQ < BT << BTQ`), cure nominal regression (`100.0%`), and prove zero-privilege hardware-deployable sensors outperform the sim oracle. See [`docs/P0_FOLLOWUP_EXPERIMENTS.md`](docs/P0_FOLLOWUP_EXPERIMENTS.md).

---

### 1B. P0 Follow-Up Rigor Suite: Latency Decoupling, 3-Seed Deployable Tactile & 3-Seed Fixed-Width Critic Ablation (`25,300` Eval Episodes)

<p align="center">
  <img src="results/p0_exp2_latency_decoupling/fig_p0_exp2_latency_decoupling.svg" width="100%" alt="P0 Exp 2 Latency Phase-Alignment vs Replanning Frequency"/>
</p>
<p align="center">
  <img src="results/p0_exp3_deployable_tactile/eval/fig_p0_exp3_deployable_tactile.svg" width="100%" alt="P0 Exp 3 Hardware-Deployable 6-Tier Tactile Ladder"/>
</p>
<p align="center">
  <img src="results/p0_exp1_tactile_ablation/eval_merged/fig_p0_exp1_tactile_ablation.svg" width="100%" alt="P0 Exp 1 Complete 3-Seed Independent Tactile vs Torque Critic Ablation"/>
</p>

> **Three Verified P0 Takeaways ([full report](docs/P0_FOLLOWUP_EXPERIMENTS.md)):**
> 1. **P0 Exp 2 (`6,000` eps, Complete):** Pure replanning frequency `[0:14]-[0:16]` hurts in **9/10** delayed policy×condition pairs (`-2.6% / -9.6%` mean), whereas matched-period phase alignment `[2:16]-[0:14]` wins **10/10** (`+12% ~ +46%`, mean **`+27.4% / +29.0%`**; `100ms` **`95% / 97%`**; `100ms+jitter+15% framedrop` **`86% / 89%`**) while hurting at `0 ms` (`-6% / -9%`).
> 2. **P0 Exp 3 (`8,100` eps, 3-Seed Complete):** Stripping true `μ`, object `geom_id`, and exact 3D `con.pos`, Core Stress climbs `T0 (65.1%) → T1_torque (68.9%) / T2_normal (68.4%) → T3_normal_shear (70.4%, #1 occ+slip 82.7%) → T4_array_2x2 (71.3%, #1 Core)` > `T5_oracle (69.8%)`. Under realistic sensor degradation, `T4` drops to `64.0%` at `30N` saturation+drift, making **`T3_normal_shear`** the best deployable sweet spot (Core `70.4%` / Sensor `76.3%`).
> 3. **P0 Exp 1 (`11,200` eps, 3-Seed Core Complete):** On fixed-width `TwoStreamTactileCritic`, 3-seed evaluation proves **strict monotonic ordering + super-additive complementarity (`B0 < BQ < BT << BTQ`)**: on `best_balanced` (`n=3`), `B0 (52.9% ±10.0%) < BQ (59.1% ±18.9%, +6.3%) < BT (60.7% ±11.3%, +7.8%) <<` **`BTQ (74.6% ±16.6%, +21.7%)`** All-7 and `26.5% < 35.2% < 35.8% <<` **`65.3% ±18.3% (+38.8%)`** 4-Occ (`latest`: **`75.0% ±16.6%` / `61.7% ±24.3%`**, Nom **`97.3% ±2.3%`**)—beating the sum of single-modality gains by **`+7.6% ~ +9.1%`** (All-7) and **`+20.8% ~ +22.5%`** (4-Occ/Comp), while `B_shuffle` stays at `10%/14%` on `occ_agentview` (vs `BTQ 52.7%/51.3%`) and `BTQ_clean30` hits **`100.0%`** nominal on both ckpts.

---

### 2. Track 8: 20-DoF Shadow Hand — Multimodal Generative BC→RL & 7-Regime OOD Robustness (`~280k` Episodes)

<p align="center">
  <img src="results/track8_shadow_hand/figures/fig2_track8_partB_bc_to_rl.svg" width="100%" alt="Track 8 Part B Multimodal BC to RL"/>
</p>
<p align="center">
  <img src="results/track8_shadow_hand/figures/fig3_track8_partC_robustness.svg" width="100%" alt="Track 8 Part C 7-Regime OOD Robustness"/>
</p>

> **Framing Track 8 Clearly (Why Not Just From-Scratch PPO?):** From scratch (`163.8M` steps, Part A), native RSL-RL Gaussian PPO remains the strongest unconstrained simulation solver (`25.71–26.00` nominal, `12.53–12.61` 6-OOD). Part B & C (`65.5M` steps) study the **generative foundation-policy post-training problem**: *given a multimodal pretrained manipulation policy (`200k` 2-seed dataset, cross-seed `L2 = 3.707`), how can online RL improve both nominal and OOD performance without destroying existing skills?* Here, `Gaussian BC → PPO` collapses (`14.45 → 2.62 → 7.64`, `2.77` OOD, `61.6%` drop), whereas **`Flow BC → FPO-ASPO (ε=0.01)`** sweeps **7/7** Part B regimes (**`16.18` nominal / `7.53` 6-OOD**, **`2.72×`** Gaussian BC→PPO, **`16.9%` drop**)—the *only* Part B RL policy improving both nominal and every OOD physics regime over BC.

---

### 3. Success vs. Failure Visual Case Studies (24-DoF Inspire Hands & 14-DoF Threading)

<p align="center">
  <img src="assets/fig_success_vs_failure_grid.png" width="100%" alt="Success vs Failure Visual Keyframe Grid"/>
</p>

*(See [`docs/CASE_STUDIES.md`](docs/CASE_STUDIES.md) for the full 8-failure-mode diagnostic taxonomy & recovery matrix, and watch [`assets/success_vs_failure_comparison.mp4`](assets/success_vs_failure_comparison.mp4).)*

---

### 4. Sim2Real Latency Alignment, Multi-View DR Recovery & Optimization Theory (Tracks 1, 2B, 4, 6)

<p align="center">
  <img src="results/track2b_sim2real_after_ft/figures/fig2_sim2real_before_after_comparison.svg" width="100%" alt="Track 2B Sim2Real Before-vs-After Recovery"/>
</p>

<details>
<summary><b>Click to expand 15 additional publication-grade vector SVGs (Tracks 1, 2, 3A/3B, 4, 5A/5B/5C, 6, 7 Step 1, 8 Part A & Supplementary Diagnostics)</b></summary>
<br>

- **Track 1 Learning Curves (`0 → 7.20M`):** ![](results/track1_figures/fig1_track1_learning_curves.svg)
- **Track 1 ASPO Mechanism Diagnosis (Propositions 1 & 2):** ![](results/track1_figures/fig2_aspo_mechanism_diagnosis.svg)
- **Track 2B Sim2Real Pipeline Architecture:** ![](results/track2b_sim2real_after_ft/figures/fig1_sim2real_architecture_pipeline.svg)
- **Track 2 Horizon Sweep & Robustness Heatmap:** ![](results/track2_robustness_boxcleanup/figures/fig3_robustness_heatmap.svg)
- **Track 3A `BoxCleanup` Best-of-$N$ Goodhart Curve:** ![](results/track3a_boxcleanup_bc/figures/fig_bon_scaling_curve.svg)
- **Track 3B `Threading` Low-Temp Best-of-$N$ Rescue:** ![](results/track3b_threading_vfpo_7.2M/figures/fig_lowtemp_bon.svg)
- **Track 4 24-DoF Inspire Hand Synergy PCA (`7.5×↓` PC2):** ![](results/track4_inspire_kinematics/figures/fig_inspire_kinematics_pca.svg)
- **Track 5A Generative IL & FiLM Bloat Audit:** ![](results/track5a_il_ablation/figures/fig_track5a_il_architecture_ablation.svg)
- **Track 5B BC-to-RL Plasticity Analysis:** ![](results/track5b_can_plasticity/figures/fig_track5b_bc_plasticity_vs_rl.svg)
- **Track 5C RL-to-BC Distillation Flywheel:** ![](results/track5c_threading_distill/figures/fig_track5c_rl_to_bc_distillation_flywheel.svg)
- **Track 6 Cross-Paradigm Isaac Lab ASPO Contrast:** ![](results/track6_isaaclab/figures/fig_track6_cross_paradigm_aspo.svg)
- **Track 7 Step 1 24-DoF Inspire Contact Dynamics Audit:** ![](results/track7_visuotactile_rl/figures/fig1_track7_contact_dynamics_audit.svg)
- **Track 8 Part A From-Scratch Shadow Hand PPO vs FPO++:** ![](results/track8_shadow_hand/figures/fig1_track8_partA_scratch.svg)
- **Supplementary RL & IL Diagnostics:** ![](results/supplementary_diagnostics/fig1_rl_critic_ratio_dynamics.svg) ![](results/supplementary_diagnostics/fig2_il_critic_and_gpu_diagnostics.svg)

</details>

---

## Repository Structure

```text
DexFlow-RL/
├── README.md                              # English showcase (this file)
├── README_zh.md                           # Simplified Chinese edition (中文完整版)
├── LICENSE                                # MIT License + upstream attribution notice
├── assets/
│   ├── demo_dexflow_rl.mp4                # 50s project showcase video (1280x720, 4.2 MB)
│   ├── success_vs_failure_comparison.mp4  # 39s side-by-side Failure vs Success reel (3.7 MB)
│   ├── demo_preview.gif                   # Lightweight README autoplay highlight preview
│   ├── fig_success_vs_failure_grid.png    # 4-case annotated chronological keyframe board
│   └── clips/                             # 7 extra stress-test clips (Track 2B occ/100ms & Track 7 Arms A-D1, 6.4 MB)
├── configs/
│   ├── README.md                          # Config & reproducibility index
│   └── training_configs_master.json       # Consolidated hyperparams for Phase B, Tracks 1-8 & P0
├── docs/
│   ├── FINAL_REPORT.md                    # Complete technical report (Propositions 1-2, Tracks 1-8)
│   ├── UPSTREAM_VS_CONTRIBUTIONS.md       # Strict upstream vs personal contribution matrix
│   ├── CASE_STUDIES.md                    # Quantitative failure taxonomy & recovery paths
│   ├── P0_FOLLOWUP_EXPERIMENTS.md         # P0 Exp 1-3 complete empirical results, 3-seed tables & 3 SVGs (25,300 eps)
│   ├── REPO_ARCHITECTURE.md               # Code-to-math mapping & paper-vs-code quirk audit
│   ├── ENVIRONMENT.md                     # Dependencies, EGL setup & RTX 4090 VRAM/SPS profiling
│   └── EXPERIMENTS.md                     # Smoke tests & CLI commands across Tracks 1-8
├── extensions/                            # 80 decoupled Python & Bash scripts (zero upstream edits)
│   ├── finetune_online_rl_diag.py         # Track 1 split A+/A- probes + clean resume
│   ├── sim2real_env.py / eval_sim2real.py # Track 2B Sim2Real wrapper + latency alignment
│   ├── q_critic_model.py / train_q_critic.py / eval_best_of_n.py # Track 3 Best-of-N (CDQ2 IQL)
│   ├── analyze_inspire_kinematics.py      # Track 4 MuJoCo kinematics & synergy PCA
│   ├── pretrain_flow_bc_ext.py / probe_bc_plasticity.py / distill_rl_to_bc.py # Track 5
│   ├── setup_isaaclab_autodl.sh / train_isaaclab_diag.py         # Track 6 Isaac Lab
│   ├── audit_inspire_contacts.py / tactile_env.py / tactile_policy.py         # Track 7
│   ├── finetune_visuotactile_rl.py / distill_visuotactile_to_student.py / eval_visuotactile.py
│   ├── track8_*.py / run_track8_*.sh      # Track 8 Shadow Hand (Scratch, BC->RL, 7-OOD)
│   ├── eval_latency_decoupling.py / run_p0_exp2_latency_decoupling.sh         # P0 Exp 2
│   ├── finetune_tactile_ablation.py / eval_tactile_ablation.py / run_p0_exp1_*# P0 Exp 1
│   ├── deployable_tactile_env.py / train_eval_deployable_tactile.py / run_p0_exp3_* # P0 Exp 3
│   ├── build_demo_videos.py / record_demo_clips_autodl.py                     # Media builders
│   └── plot_*.py / run_*.sh               # Pure-Python SVG plotters & single-GPU launchers
└── results/                               # Master summary + Tracks 1-8, *_audit_clean/ & P0 telemetry + 26 SVGs
    ├── SUMMARY_MASTER.{md,csv,json}       # Consolidated headline benchmark ledger
    ├── track7_visuotactile_audit_clean/   # 72-cell (3,600 ep) Audit-Clean Track 7 data + SVG
    ├── track8_shadow_hand/                # Track 8 report, Part A/B/C logs, 7-OOD CSV + 3 SVGs
    ├── p0_exp2_latency_decoupling/        # P0 Exp 2 (60 cells, 6,000 eps) CSV/JSON/MD + SVG
    ├── p0_exp3_deployable_tactile/        # P0 Exp 3 (3-seed, 8,100 eps) CSV/JSON/MD + SVG
    └── p0_exp1_tactile_ablation/          # P0 Exp 1 Complete (14 runs, 3-seed core, 11,200 eps) diags + eval + SVG
```

---

## Quickstart & Reproducibility (`1× RTX 4090 24 GB`)

### 1. Regenerate Vector Figures Locally (CPU-Only, Python 3 Stdlib, `< 3s`)
```bash
git clone https://github.com/Julien5451/DexFlow-RL.git
cd DexFlow-RL
python3 extensions/plot_track1_aspo.py --results_root results --out_dir results/track1_figures
python3 extensions/plot_sim2real_recovery.py
python3 extensions/plot_track7_visuotactile.py
python3 extensions/track8_plot_and_report.py
```

### 2. Full Environment Setup & Track Reproduction (Tracks 1–8 + P0 Exp 1–3)
Clone unmodified upstream `amazon-far/fpo-control` at commit `8f460e4415a2a6debfbeb689093f5e36140bd178` alongside `DexFlow-RL` (see [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) & [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for step-by-step commands):
```bash
# Track 7 (Audit-Clean 5-Arm Visuo-Tactile RL + Distillation + 3,600-ep Eval)
MODE=all AUTO_SHUTDOWN=1 bash extensions/run_audit_rerun_track7.sh

# Track 8 (20-DoF Shadow Hand: Part A Scratch -> Part B BC->RL -> Part C 7-OOD)
bash extensions/run_track8_stage1_partA.sh
bash extensions/run_track8_stage2_partB.sh
bash extensions/run_track8_stage3_partC.sh

# P0 Follow-Up Rigor Suite (see docs/P0_FOLLOWUP_EXPERIMENTS.md)
MODE=full  NUM_EPISODES=100 bash extensions/run_p0_exp2_latency_decoupling.sh   # ~45m (pure eval)
STAGE=seed0                 bash extensions/run_p0_exp1_tactile_torque_ablation.sh # ~16.5h (B0/BT/BQ/BTQ/Shuffle)
MODE=full3seeds             bash extensions/run_p0_exp3_deployable_tactile.sh   # ~3.5h (6-tier real sensors)
```

---

## Acknowledgments & Citation

This work builds upon unmodified upstream [**FPO++ (`amazon-far/fpo-control`)**](https://github.com/amazon-far/fpo-control) by Amazon FAR, UC Berkeley, Stanford, HKU, and CMU, together with [Robosuite](https://github.com/ARISE-Initiative/robosuite), [DexMimicGen](https://github.com/NVlabs/dexmimicgen), [LeRobot](https://github.com/huggingface/lerobot), [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab), and [RSL-RL](https://github.com/leggedrobotics/rsl_rl).

```bibtex
@article{yi2026fpo,
  title   = {Flow Policy Gradients for Robot Control},
  author  = {Yi, Brent and Choi, Hongsuk and Singh, Himanshu Gaurav and Huang, Xiaoyu and Truong, Takara E. and Sferrazza, Carmelo and Ma, Yi and Duan, Rocky and Abbeel, Pieter and Shi, Guanya and Liu, Karen and Kanazawa, Angjoo},
  journal = {arXiv preprint arXiv:2602.02481},
  year    = {2026}
}
```
