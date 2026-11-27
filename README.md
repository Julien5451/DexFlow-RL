<div align="center">

# FPO++ Dexterous Manipulation: Single-GPU Reproduction, Optimization Theory, Sim2Real & Test-Time Scaling

**English** | **[简体中文](README_zh.md)**

[![Flow Matching](https://img.shields.io/badge/Policy-Flow_Matching_ODE-0284C7)](#)
[![Online RL](https://img.shields.io/badge/Fine--Tuning-Online_RL_(FPO++)-059669)](#)
[![Dexterous Hands](https://img.shields.io/badge/Control-24--DoF_Bimanual_Inspire_Hands-7C3AED)](#)
[![Sim2Real](https://img.shields.io/badge/Sim2Real-Latency_Alignment_%2B_DR-D97706)](#)
[![Test-Time Scaling](https://img.shields.io/badge/Inference-Best--of--N_Q--Critic-2563EB)](#)
[![Hardware](https://img.shields.io/badge/Hardware-1×_RTX_4090_(24GB)-334155)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[**Final Technical Report**](docs/FINAL_REPORT.md) · [**Codebase & Math Walkthrough**](docs/REPO_ARCHITECTURE.md) · [**Hardware Profiling & Setup**](docs/ENVIRONMENT.md) · [**Reproduce & CLI Guide**](docs/EXPERIMENTS.md)

</div>

---

> **One-Line Positioning:** A rigorous single-GPU (`1× RTX 4090`) reproduction and **four-track research extension** of [**FPO++** (*Flow Policy Gradients for Robot Control*, arXiv:2602.02481)](https://arxiv.org/abs/2602.02481) across **24-DoF bimanual Inspire dexterous hands** (`TwoArmBoxCleanup`) and **14-DoF sub-millimeter bimanual insertion** (`TwoArmThreading`)—spanning **flow-RL trust-region theory**, **closed-loop Sim2Real latency & occlusion recovery**, **chunk-level $Q$-Critic test-time scaling**, and **postural hand synergy PCA**, while keeping upstream [`amazon-far/fpo-control`](https://github.com/amazon-far/fpo-control) (`8f460e4`) **100% unmodified**.

---

## Executive Summary

| Workstream | Task & Embodiment | Headline Quantitative Result | Core Scientific & Engineering Contribution |
| :--- | :--- | :--- | :--- |
| **Phase B**<br>Single-GPU Reproduction | `TwoArmBoxCleanup`<br>*(24-DoF Bimanual Inspire Hands, 3×84×84 ViT)* | **98.3%–100.0%** Zero SR, **88.3%** Random SR at `480k–960k` steps *(from 25% RL init / 74% BC)* | Mathematically equivalent `15×3200, mb24/ga3` fits **16.7 GiB VRAM** (solving `30`-env `21.14 GiB` EGL OOM) and matches paper Fig. 5 pixel-for-pixel. |
| **Track 1**<br>Benchmark, ASPO Diagnosis & Propositions 1–2 | `TwoArmThreading`<br>*(14-DoF Bimanual Needle Insertion, `0 → 7.20M`, **2,800** eval eps)* | **`FPO++` 92.5% Zero / 52.5% Rand** vs. `Vanilla FPO` **68.0% / 34.0%** ($+24.5\%, z=6.4\sigma$);<br>`ASPO @ 2.40M`: **45.0% / 16.0%** vs. `FPO++` `50.5% / 25.0%` | Proved the **Two-Act Stability–Speed Tradeoff** and **ASPO Gradient Paradox** (`2.14×` larger grad norm yet **-30%** BC drift) via formal **Propositions 1 & 2** aligned to `aspo_diag.jsonl` (`9.8×` MSE ratio std; $O(1/\epsilon_{\text{spo}})$ quadratic pinning + `6.1×` $g_-$ starvation). |
| **Track 2 & 2B**<br>Sim2Real Audit, Latency Alignment & DR Recovery | `TwoArmBoxCleanup`<br>*(14 Sim2Real conditions, **2,900+** eval eps)* | **100 ms Latency Alignment (0 GPU):** `58.0% →` **`98.0%`** (`+40.0%`, vs. BC `74% → 48%`);<br>**15-Iter DR + Camera Dropout:** `agentview` 24px occlusion `14.0% →` **`80.0%`** (**5.7×**, $z=8.7\sigma$) at **`98.0%`** nominal | Discovered **RL-Unimodality–Enabled Zero-Training Chunk Latency Alignment** and **Frozen-ViT Multi-View Fusion Recovery** (`100%` low friction, `98%` proprio noise, `90%` motor lag), plus honest boundary analysis on `100%` third-person blackout (`0%`). |
| **Track 3A & 3B**<br>Best-of-$N$ $Q$-Critic Test-Time Scaling | `BoxCleanup` Base BC (`H=8`) & `Threading` Vanilla FPO (`H=16`) | `BoxCleanup`: `41.2% →` **`72.5%` (`N=32`)** > `zero_sampling` (`67.5%`, **`+1.0 ms`**);<br>`Threading`: `37.0% →` **`74.0%` (`σ=0.25, N=32, LCB`)** > `zero_sampling` (`70.0%`, **`+2.5 ms`**) | Designed balanced `TwoStreamQCritic` (`985–1,880 Hz`); exposed **Goodhart's Law cliff** (`72.5% → 51.2%` at `N=64/128`), sparse **1-step IQL collapse**, and rescued precision `Threading` via **low-temp (`σ=0.25`) + full-data LCB ensemble** (`LCB` wins **5/5**). |
| **Track 4**<br>24-DoF Dexterous Kinematics & Synergy PCA | `TwoArmBoxCleanup`<br>*(50 paired rollouts + counterfactual queries, **0 GPU training**)* | **Bimanual `R−L` anti-phase PC2 crushed `7.5×`** (`14.3% → 1.9%` action; `10.9% → 2.1%` `qpos`); Lift finger drift **`+97%`**; `-6.1 cm` wrist dip & `+32%` firmer closure | Ground-truth MuJoCo audit + counterfactual state-matched drift + Santello synergy PCA explaining *how* online RL eliminates bimanual hand desynchronization to confer `+60%–74%` zero-DR mass & stiffness robustness. |

---

## Visual Highlights

### 1. Closed-Loop Sim2Real Diagnosis, Zero-Training Latency Alignment & 15-Iter DR Recovery (Track 2B)

<p align="center">
  <img src="results/track2b_sim2real_after_ft/figures/fig2_sim2real_before_after_comparison.svg" width="100%" alt="Track 2B Sim2Real Before-vs-After Recovery"/>
</p>
<p align="center">
  <img src="results/track2b_sim2real_after_ft/figures/fig1_sim2real_architecture_pipeline.svg" width="100%" alt="Track 2B Sim2Real System Architecture"/>
</p>

> **Key Insight (Track 2 & 2B):** Clean-sim `FPO++` acquires massive **zero-DR physical & actuator robustness** (`5×` lid mass: `66%` vs. BC `6%`; `0.5×` motor stiffness: `88%` vs. BC `14%`), yet overfits tightly to clean third-person pixels (`occlude_agentview_24px`: `14%`) and desynchronizes under `100 ms` delay (`58%`). **Prong A** discards stale chunk prefixes $a_{0:\delta-1}$ on moving replan boundaries, restoring `100 ms` SR from **`58% → 98.0%` at zero training cost** (whereas multimodal BC drops `74% → 48%`). **Prong B** resumes FPO++ for just **15 iterations** (`960k → 1.68M`, frozen ViT) under compound DR + camera dropout, lifting `occlude_agentview_24px` from **`14.0% → 80.0%` (`5.7×`)** while maintaining **`98.0%`** clean nominal SR.

---

### 2. Optimization Theory & The ASPO Gradient Paradox on Flow-BC Manifolds (Track 1)

<p align="center">
  <img src="results/track1_figures/fig2_aspo_mechanism_diagnosis.svg" width="100%" alt="Track 1 ASPO Mechanism Diagnosis"/>
</p>

> **Key Insight (Propositions 1 & 2):** On `TwoArmThreading` (`0 → 7.20M`), `Vanilla FPO` sprints ahead early (`73.0%` @ `2.40M`) via unclipped per-action MSE gradients (`9.8×` heavier ratio tail, `90.6%` clip saturation), then destabilizes (`68.0%` @ `7.20M`), whereas per-sample Huber **`FPO++` climbs monotonically to `92.5%` Zero / `52.5%` Random SR** ($+24.5\%, z=6.4\sigma$). Meanwhile, **ASPO** (`--trust_region_mode aspo`, strictly 1-flag diff, post-`8f460e4`) exhibits the **ASPO Gradient Paradox**: its quadratic SPO penalty on $A \le 0$ has curvature $1/\epsilon_{\text{spo}} = 100$, flipping gradient sign below $\hat{\rho} < 0.99$ (`spo_pb` pinned `54.1% → 29.5%`, $\cos(g_+, g_-) = +0.226$) and inflating $g_-$ by **`6.1×`**, which starves $A > 0$ updates under `max_grad_norm = 1.0`—burning **`2.14×` larger pre-clip gradients while drifting `30%` LESS far from $\pi_{\text{BC}}$**.

---

### 3. 24-DoF Bimanual Inspire Hand Kinematics & Synergy Synchronization (Track 4)

<p align="center">
  <img src="results/track4_inspire_kinematics/figures/fig_inspire_kinematics_pca.svg" width="100%" alt="Track 4 24-DoF Inspire Hand Kinematics & Synergy PCA"/>
</p>

> **Key Insight (Track 4):** Querying frozen `Base BC` counterfactually at the **exact states visited by `FPO++`** shows finger modifications surge **`+97%`** from Approach to Lift (`4-finger flex ×2.04`), seating wrists **`6.1 cm` deeper** and closing fingers **`+32%` firmer**. Postural synergy PCA reveals that while single-hand closure is already ~95% 1D, `Base BC`'s bimanual `PC2` (`14.3%` action / `10.9%` `qpos` variance) is a pure **anti-phase `Right(−) vs. Left(+)` desynchronization mode**—which online RL (`FPO++`) crushes by **`7.5×` (`14.3% → 1.9%`)**.

---

### 4. Chunk-Level $Q$-Critic Best-of-$N$ Test-Time Scaling & Proposal Temperature Rescue (Track 3A & 3B)

<p align="center">
  <img src="results/track3b_threading_vfpo_7.2M/figures/fig_lowtemp_bon.svg" width="100%" alt="Track 3B Low-Temperature Best-of-N Scaling"/>
</p>

> **Key Insight (Track 3A & 3B):** Single-pass frozen ViT encoding + GPU-batched 10-step Euler ODE denoising + `TwoStreamQCritic` scoring evaluates `N=32` action chunks in **`8.1–8.5 ms` (`+1.0–2.5 ms` overhead, `985–1,880 Hz`)**. On `BoxCleanup` Base BC, `Single_MSE_Q (N=32)` lifts stochastic `N=1` from **`41.2% → 72.5%`** (beating deterministic `zero_sampling` `67.5%`) before hitting a textbook **Goodhart's Law cliff** at `N=64/128` (`51.2%`). On millimeter-precision `Threading` (`84×84` observability bottleneck), shrinking proposal noise $\sigma: 1.0 \to 0.25$ plus a **non-bootstrapped full-data $K=5$ LCB ensemble (`β=0.25, N=32`)** reaches **`74.0%`** (beating `zero_sampling` `70.0%`, with `LCB` outperforming `Mean` in **5/5** paired evaluations).

<details>
<summary><b>Click to expand the remaining 6 publication-grade SVG figures (Track 1 Learning Curves, Track 2 Horizon Sweep & Heatmap, Track 3A/3B Latency Pareto Curves)</b></summary>
<br>

- **Track 1 Main Learning Curves (`0 → 7.20M`):**
  ![](results/track1_figures/fig1_track1_learning_curves.svg)
- **Track 2 Native-Horizon Physical vs. Visual Dissociation:**
  ![](results/track2_robustness_boxcleanup/figures/fig1_native_horizon_comparison.svg)
- **Track 2 Execution-Horizon Lock-In Sweep (`H ∈ {4, 8, 16}`):**
  ![](results/track2_robustness_boxcleanup/figures/fig2_horizon_sweep_grid.svg)
- **Track 2 Complete 30-Cell Robustness Matrix (`1,500` episodes):**
  ![](results/track2_robustness_boxcleanup/figures/fig3_robustness_heatmap.svg)
- **Track 3A `TwoArmBoxCleanup` 5-Curve Scaling & Latency Pareto Frontier:**
  ![](results/track3a_boxcleanup_bc/figures/fig_bon_scaling_curve.svg)
- **Track 3B `TwoArmThreading` (`σ = 1.0`) Scaling & Latency Pareto Frontier:**
  ![](results/track3b_threading_vfpo_7.2M/figures/fig_bon_scaling_curve.svg)

</details>

---

## Repository Structure & Clean Upstream Boundary

This repository contains **100% original research extensions, diagnostics, curated telemetry, vector figures, and documentation**. We do **not** vendor or modify upstream [`amazon-far/fpo-control`](https://github.com/amazon-far/fpo-control); all scripts dynamically import `fpo-control/manipulation_experiments/` via `FPO_MANIP_DIR` (or `<repo_root>/fpo-control/manipulation_experiments`).

```text
fpo-manipulation-extensions/
├── README.md                          # Primary English showcase & quickstart
├── README_zh.md                       # Complete Simplified Chinese edition (中文完整版)
├── LICENSE                            # MIT License + upstream attribution notice
├── docs/
│   ├── FINAL_REPORT.md                # Full technical report (Propositions 1 & 2, all tables & stats)
│   ├── REPO_ARCHITECTURE.md           # Code-to-math mapping & paper-vs-code quirk audit
│   ├── ENVIRONMENT.md                 # Dependencies, EGL setup & RTX 4090 VRAM/SPS profiling
│   └── EXPERIMENTS.md                 # Smoke tests & CLI commands for Phase B + Tracks 1–4
├── extensions/                        # 27 decoupled Python & Bash scripts (zero upstream edits)
│   ├── finetune_online_rl_diag.py     # Split A+/A- ratio & grad probes + zero-loss ckpt resume
│   ├── eval_track1_200ep.py           # Unified 200-ep dual-mode evaluator (TwoArmThreading)
│   ├── eval_robustness.py             # Track 2 physical/visual perturbation & horizon evaluator
│   ├── sim2real_env.py                # Spawn/reset-safe Sim2Real wrapper (motor Kp/lag, delay, noise, DR)
│   ├── eval_sim2real.py               # 14-condition evaluator + Zero-Training Latency Alignment
│   ├── finetune_sim2real_dr.py        # Track 2B compound Sim2Real DR + camera-dropout FPO++ trainer
│   ├── q_critic_model.py              # Balanced TwoStreamQCritic, EnsembleQCritic & batched ODE sampler
│   ├── collect_q_data.py              # Compact FP16 frozen-ViT rollout collector
│   ├── train_q_critic.py              # Episode-split MC & IQL-expectile ensemble trainer
│   ├── eval_best_of_n.py              # Best-of-N scaling & B=1 CUDA latency benchmarker
│   ├── analyze_inspire_kinematics.py  # MuJoCo Inspire audit, counterfactual drift & synergy PCA
│   ├── plot_*.py                      # 6 zero-dependency pure-Python vector SVG generators
│   └── run_*.sh                       # 10 reproducible single-GPU pipeline launchers
└── results/                           # Curated CSV/JSON/MD summaries, aspo_diag.jsonl & 11 XML-valid SVGs
```

---

## Quickstart & Reproducibility (`1× RTX 4090 24 GB`)

### 1. Regenerate All 11 Publication SVGs Instantly (CPU-Only, Python 3 Stdlib, `< 2s`)
All 6 plotting scripts use **zero external dependencies** and read directly from the curated telemetry in [`results/`](results/):
```bash
git clone https://github.com/Julien5451/fpo-manipulation-extensions.git
cd fpo-manipulation-extensions

python3 extensions/plot_track1_aspo.py --results_root results --out_dir results/track1_figures
python3 extensions/plot_robustness.py --csv results/track2_robustness_boxcleanup/robustness_results.csv --out_dir results/track2_robustness_boxcleanup/figures
python3 extensions/plot_sim2real_recovery.py
python3 extensions/plot_best_of_n.py --run_dir results/track3a_boxcleanup_bc --out_dir results/track3a_boxcleanup_bc/figures
python3 extensions/plot_best_of_n.py --run_dir results/track3b_threading_vfpo_7.2M --out_dir results/track3b_threading_vfpo_7.2M/figures --title "Track 3B: Best-of-N Q-Critic on TwoArmThreading Vanilla FPO @ 7.20M (sigma=1.0)" --no_fpo_ref
python3 extensions/plot_track3b_lowtemp.py
python3 extensions/plot_inspire_kinematics.py
```

### 2. Full Simulation & RL Environment Setup (Unmodified Upstream `fpo-control` @ `8f460e4`)
```bash
export FPO_ROOT="$PWD"

# 1) Clone upstream amazon-far/fpo-control WITHOUT --recursive (skips ~2 GB IsaacLab submodules)
git clone https://github.com/amazon-far/fpo-control.git
git -C fpo-control checkout 8f460e4415a2a6debfbeb689093f5e36140bd178

# 2) Run official isolated manipulation conda setup (installs Python 3.10 + PyTorch 2.7.1 + MuJoCo 3.3.3)
cd fpo-control/manipulation_experiments
bash setup_env.sh
source source_env.sh

# 3) Restore missing upstream robosuite .png textures cleanly outside fpo-control/
cd "$FPO_ROOT"
git clone https://github.com/ARISE-Initiative/robosuite.git
git -C robosuite checkout 75a4c9f4
pip install -e "$FPO_ROOT/robosuite" --no-deps

# 4) Download official pretrained Flow-BC base checkpoints (~1.5 GB)
cd "$FPO_ROOT/fpo-control/manipulation_experiments"
gdown --folder https://drive.google.com/drive/folders/1vQ3Tv-mwNZIFipp5Bv0SQlfYfIhlf8_t -O downloaded_checkpoints
cd "$FPO_ROOT"
```

### 3. Single-GPU RTX 4090 Equivalence & One-Command Track Reproduction
Official `30 envs × 1600 steps, mb=8, ga=1` allocates `30 × 721.45 MiB = 21.14 GiB` in MuJoCo EGL contexts alone and OOMs on 24 GB GPUs. All scripts in [`extensions/`](extensions/) use **`15 envs × 3200 steps, mb=24, ga=3`**, preserving exact `48,000` steps/iter, `3,000` chunks/iter, `375` effective minibatch size, and 8 optimizer updates/epoch at **`16.7 GiB` peak VRAM**:

```bash
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
export OMP_NUM_THREADS=1
export WANDB_MODE=offline   # or set WANDB_ENTITY="<your-wandb-entity>" for online logging

# Track 1: TwoArmThreading FPO++ / Vanilla FPO (7.20M) / ASPO (2.40M) + 200-ep evaluation
MODE=fpo++       SEED=0 TOTAL_TIMESTEPS=7200000 bash extensions/run_track1_threading.sh
MODE=vanilla_fpo SEED=0 TOTAL_TIMESTEPS=7200000 bash extensions/run_track1_threading.sh
MODE=aspo        SEED=0 TOTAL_TIMESTEPS=2400000 bash extensions/run_track1_threading.sh
SUITE=all NUM_EPISODES=200 bash extensions/run_track1_eval200.sh

# Track 2, 2B & Track 4: Robustness sweep, 14-cond Sim2Real + Latency Alignment, Inspire PCA & 15-iter DR FT
bash extensions/run_track2_robustness.sh
bash extensions/run_phaseE_run1_diag_and_kinematics.sh
bash extensions/run_phaseE_run2_sim2real_ft.sh

# Track 3A & 3B: Chunk-level Q-Critic Best-of-N scaling & low-temperature proposal sweep
bash extensions/run_track3a_pilot.sh && bash extensions/run_track3a_v2.sh && bash extensions/run_track3a_v3_beta_check.sh
TARGET=vanilla_fpo bash extensions/run_track3b_threading.sh && bash extensions/run_track3b_lowtemp.sh
```
*(See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for fast 2-minute `SMOKE_ONLY=1` verification commands and Phase B standalone CLI flags.)*

---

## Archived Policy Checkpoints (`saved_policies/`)

To keep this Git repository lightweight (`< 2 MB`), the 4 final fine-tuned `.safetensors` policy checkpoints (`~536 MB` total) are excluded via `.gitignore` and archived locally under `saved_policies/<name>/policy/{config.json, model.safetensors}`:

| Policy Archive ID | Task & Horizon | Key Verified Performance | Size | Download Links |
| :--- | :--- | :--- | :---: | :---: |
| `boxcleanup_fpo++_960k` | `TwoArmBoxCleanup` (`H=16`, 24-DoF Inspire) | **98.3%–100.0%** Nominal Zero SR; **98.0%** `100ms` latency-aligned; **100%** `0.2×` friction | `135 MB` | `[HuggingFace (TBD)]` · `[ModelScope (TBD)]` |
| `boxcleanup_sim2real_fpo++_1.68M` | `TwoArmBoxCleanup` (`H=16`, +15-iter DR) | **98.0%** Nominal; **80.0%** `agentview` 24px occlusion (`+66%`); **98.0%** proprio noise; **90.0%** motor lag | `135 MB` | `[HuggingFace (TBD)]` · `[ModelScope (TBD)]` |
| `threading_fpo++_7.2M` | `TwoArmThreading` (`H=16`, 14-DoF Bimanual) | **92.5% ±1.9%** Zero SR / **52.5% ±3.5%** Random SR (200 eps) | `133 MB` | `[HuggingFace (TBD)]` · `[ModelScope (TBD)]` |
| `threading_vfpo_7.2M` | `TwoArmThreading` (`H=16`, Vanilla FPO) | **68.0% ±3.3%** Zero SR / **34.0% ±3.3%** Random SR; **74.0%** with Track 3B-v2 BoN (`σ=0.25, N=32`) | `133 MB` | `[HuggingFace (TBD)]` · `[ModelScope (TBD)]` |

---

## Acknowledgments & Citation

This work builds directly upon the official [**FPO++ (`amazon-far/fpo-control`)**](https://github.com/amazon-far/fpo-control) codebase released by Amazon FAR, UC Berkeley, Stanford, HKU, and CMU, as well as [Robosuite](https://github.com/ARISE-Initiative/robosuite), [DexMimicGen](https://github.com/NVlabs/dexmimicgen), [LeRobot](https://github.com/huggingface/lerobot), and [DPPO](https://github.com/irom-lab/dppo). We gratefully thank the authors for open-sourcing their training code and pretrained Flow-BC checkpoints.

```bibtex
@article{yi2026fpo,
  title   = {Flow Policy Gradients for Robot Control},
  author  = {Yi, Brent and Choi, Hongsuk and Singh, Himanshu Gaurav and Huang, Xiaoyu and Truong, Takara E. and Sferrazza, Carmelo and Ma, Yi and Duan, Rocky and Abbeel, Pieter and Shi, Guanya and Liu, Karen and Kanazawa, Angjoo},
  journal = {arXiv preprint arXiv:2602.02481},
  year    = {2026}
}
```
