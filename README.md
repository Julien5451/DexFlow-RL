<div align="center">

# DexFlow-RL: Flow Matching Online RL Post-Training, Visuo-Tactile Fusion & Sim2Real Dexterous Manipulation

**English** | **[简体中文](README_zh.md)**

[![Project Page](https://img.shields.io/badge/Project_Page-GitHub_Pages-D9381E)](https://julien5451.github.io/DexFlow-RL/)
[![Flow Matching](https://img.shields.io/badge/Policy-Flow_Matching_ODE-18181B)](#)
[![Online RL](https://img.shields.io/badge/Post--Training-Online_RL_%26_Distillation-3F3F46)](#)
[![Dexterous Hands](https://img.shields.io/badge/Control-24--DoF_Inspire_%2B_20--DoF_Shadow_Hand-52525B)](#)
[![Simulators](https://img.shields.io/badge/Platform-MuJoCo_%2B_IsaacLab_(4096_Envs)-71717A)](#)
[![Hardware](https://img.shields.io/badge/GPU-Single_RTX_4090_(24GB)-71717A)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-18181B.svg)](LICENSE)

[**Project Page**](https://julien5451.github.io/DexFlow-RL/) · [**50s Demo Video**](assets/demo_dexflow_rl.mp4) · [**Failure vs. Recovery Cases**](docs/CASE_STUDIES.md) · [**Master Results Ledger**](results/SUMMARY_MASTER.md) · [**Technical Report**](docs/FINAL_REPORT.md) · [**Reproduction Guide**](docs/EXPERIMENTS.md)

</div>

---

**DexFlow-RL** investigates the full post-training and deployment lifecycle of generative **Flow Matching** policies across bimanual dexterous manipulation (`TwoArmBoxCleanup` with 24-DoF Inspire hands, `TwoArmThreading` sub-millimeter insertion, `PickPlaceCan`), quadruped/humanoid locomotion (`Unitree-Go2`, `Unitree-G1`), and multi-fingered in-hand manipulation (`24-DoF / 20-actuated Shadow Hand` cube reorientation) in **MuJoCo/Robosuite** and **NVIDIA IsaacLab**—built upon the open-source [`amazon-far/fpo-control`](https://github.com/amazon-far/fpo-control) codebase on a single **RTX 4090 (24 GB)** GPU.

<p align="center">
  <img src="assets/demo_preview.gif" width="88%" alt="DexFlow-RL 50-Second Showcase Preview"/>
</p>

<p align="center">
  <b>▶ Rollout Videos:</b>
  <a href="assets/demo_dexflow_rl.mp4"><b>50s Project Overview (4.2 MB)</b></a> &nbsp;·&nbsp;
  <a href="assets/success_vs_failure_comparison.mp4"><b>39s Side-by-Side Failure vs. Recovery (3.7 MB)</b></a><br>
  <b>Stress-Test Clips:</b>
  <a href="assets/clips/track2b_dr_occ24_pass.mp4">Main-Camera Occlusion Recovery</a> ·
  <a href="assets/clips/track2b_lat100_raw.mp4">100ms Delay Raw (Fail)</a> vs. <a href="assets/clips/track2b_lat100_aligned.mp4">100ms Skip-Aligned (Pass)</a> ·
  Occlusion+Slip: <a href="assets/clips/track7_armA_occ_slip.mp4">Vision RL</a> / <a href="assets/clips/track7_armB_occ_slip.mp4">Asym. Tactile Critic</a> / <a href="assets/clips/track7_armC_occ_slip.mp4">Visuo-Tactile</a> / <a href="assets/clips/track7_armD1_occ_slip.mp4">Distilled Student</a>
</p>

---

## Executive Summary

| Research Direction | Tasks & Platforms | Key Quantitative Findings | Core Scientific & Engineering Takeaway |
| :--- | :--- | :--- | :--- |
| **1. Online Flow RL & Trust-Region Diagnostics** | `TwoArmBoxCleanup`, `TwoArmThreading` (MuJoCo); `Go2`, `G1`, `Shadow Hand` (IsaacLab `4,096` envs) | `BoxCleanup`: **`76.5% → 99.5%`** (`16.7 GB` VRAM); `Threading`: **`16.0% → 92.5%`** (vs. `Vanilla FPO 68.0%`, `ASPO 45.0%`); `Shadow Hand` BC→RL: **`Flow BC + ASPO 16.18` std / `7.53` OOD** (**`2.72×`** `Gauss BC + PPO` `2.77`) | Modified Huber + per-sample clipping bounds ratio spikes (`[0.88, 1.30]`, `4.4×` lower grad norm). `ASPO`'s `~3×` negative-advantage pullback stalls weak/scratch priors (`Go2 ε=0.01`: `PPO 2.71× ASPO`) but acts as an anti-forgetting regularizer on strong multimodal BC priors. |
| **2. Sim2Real Robustness, Latency Skip & Grasp PCA** | `TwoArmBoxCleanup` (24-DoF Bimanual Inspire Hands, 14 perturbations) | **14-cond DR mean:** `42.1% →` **`78.6%`** (`24px` main occlusion `14% →` **`80.0%`**); **`100ms` zero-train skip:** `~60% →` **`95%–98%`** (`86%–89%` w/ jitter + `15%` frame drop, **`+27.4%–29.0%`** vs. pure replanning); **12D sync `PC1`:** `84.1% →` **`95.6%`** (`PC2 ↓ 7.5×`) | Zero-training action-chunk prefix skipping compensates communication latency strictly via phase alignment rather than replanning frequency; RL deepens wrist seating (`-2.4 cm`), tightens finger flexion (`+26.4%`), and eliminates left-right hand desynchronization (`14.3% → 1.9%`). |
| **3. Visuo-Tactile RL, Distillation & Deployable Sensing** | `TwoArmBoxCleanup` (`108D` regional contact + `48D` joint torque; 6 hardware sensor tiers) | **Asym. Tactile Critic:** **`67.1%`** 7-stress mean (vs. `Vision RL 61.1%`; `5×` mass **`88%`** w/ visuo-tactile actor); **Distilled students:** **`92%–96%`** retention, **`4.2–6.8×`↓ jerk**; **Critic ablation:** `52.9% < 59.1% < 60.7% <<` **`74.6%`**; **72D Normal+Shear:** **`70.4%`** (vs. `69.8%` privileged oracle) | `mj_contactForce` reveals `1.95×` lift force and `55%–56%` near-slip frames; tactile and joint-torque cues exhibit super-additive critic synergy, and privilege-free 72D normal+shear sensing matches/surpasses sim-privileged features while resisting `30N` saturation + drift (`80.7%`). |
| **4. Flow Pretraining & BC Convergence Plasticity** | `PickPlaceCan` (7-DoF Panda, `1k` vs. `6k` BC → online FPO++) | **Endpoint $x_0$:** **`96% / 96%`** zero/stochastic SR (vs. velocity $u$ `92% / 46%`); **1D-UNet:** **`82.6%`** params in FiLM layers (`10×` slower ODE); **`6k` vs. `1k` BC → RL:** **`100.0% / 88.3%`** vs. `86.7%–91.7% / 31.7%` | Direct $x_0$ prediction closes the stochastic sampling gap; flattened ViT tokens cause massive FiLM parameter bloat in 1D-UNet; converged low-spread BC provides a *higher*, not lower, online RL fine-tuning ceiling. |
| **5. Test-Time Reranking vs. RL-to-BC Distillation** | `TwoArmBoxCleanup` & `TwoArmThreading` (`300` filtered RL rollouts) | **Best-of-$N$ ($Q$-Critic):** `BoxCleanup` `41.2% →` **`72.5%`** (`N=32`, `+1 ms`, drops to `51.2%` @ `N=64`); `Threading` $\sigma_0=0.25$ `37% →` **`71%–74%`**; **RL-to-BC Distillation:** `H=8` SR `11% →` **`89.0%`**, **jerk `↓ 9.3×`**, 2-step ODE **`76.7% > 71.7%`** | Offline $Q$-reranking suffers value overoptimization at large $N$ and weak early observability (`AUC 0.53`) on precision insertion, motivating **RL-to-BC distillation**—which restores high-frequency (`H=8`) closed-loop control, slashes physical jerk `9.3×`, and accelerates 2-step ODE inference. |

---

## 1. Flow Policy Online RL & Trust-Region Gradient Diagnostics (MuJoCo & IsaacLab)

### 1.1 Single-GPU Reproduction & Trust-Region Stability (`TwoArmBoxCleanup` & `TwoArmThreading`)
- **24 GB Single-GPU Equivalence (`16.7 GB` Peak VRAM):** Official `TwoArmBoxCleanup` training targets 48 GB L40S GPUs (`30 envs × 1600 steps, grad_accum=1`), where 30 headless EGL workers alone allocate `21.1 GB`. Rebalancing to **`15 envs × 3200 steps, num_minibatches=24, grad_accum=3`** preserves the exact `48,000` steps/iteration and `375`-chunk effective minibatch within **`16.7 GB` VRAM**, lifting `TwoArmBoxCleanup` from **`76.5%` (`153/200` pretrained BC) to `99.5%` (`199/200`)**.
- **Clipped Ratio & Split-Gradient Diagnostics (`TwoArmThreading`, `200` Episodes/Model):** Fine-tuning from `16.0%` (`32/200`) pretrained BC to `7.2M` steps reaches **`92.5%` with `FPO++`**, outperforming **`Vanilla FPO` (`68.0%`)** and **`ASPO` (`45.0%` @ `2.4M`)**:
  - **Why `FPO++` prevents `Vanilla FPO`'s mid-training collapse:** Per-action MSE averaging in `Vanilla FPO` produces heavy-tailed likelihood-ratio spikes (max `10.46`, `90.6%` clip saturation) and **`4.4–5.5×` larger pre-clip actor gradients** (`1.70` vs. `0.31`), causing oscillation and regression after `3.1M` steps. `FPO++`'s per-sample Modified Huber loss bounds surrogate ratios tightly within **`[0.88, 1.30]`** for monotonic improvement.
  - **Why `ASPO` stalls on weak priors:** Recording positive-advantage ($A_t > 0$) and negative-advantage ($A_t \le 0$) gradients separately reveals that under $\epsilon = 0.01$, `ASPO`'s quadratic SPO penalty amplifies negative-advantage pullback gradients to **`3.06×` (median; `3.89×` mean)** the positive gradient norm—pulling the policy back toward failed BC prefixes and reducing parameter exploration by `30%` (intentionally early-stopped at `2.4M` steps once stagnation was diagnosed to conserve single-GPU budget).

<p align="center">
  <img src="assets/figures/fig01_threading_rl_and_trust_region.svg" width="100%" alt="TwoArmThreading Online RL and Trust-Region Gradient Diagnostics"/>
</p>

### 1.2 Scaling to IsaacLab (`4,096` Parallel Envs) & 20-DoF Shadow Hand In-Hand Reorientation
- **Legged Locomotion Verification (`Unitree-Go2` & `Unitree-G1`, `39.4k steps/s`):** Replicating `FPO++` vs. `FPO-ASPO` across `{ε = 0.05, 0.01}` on `Unitree-Go2` confirms that tightening $\epsilon: 0.05 \to 0.01$ collapses `ASPO` return by `-76%` (`36.10 → 8.54`), where **`FPO++` achieves `2.71×` higher return (`23.18` vs. `8.54`)** (`39.31` at `ε=0.05`; `Unitree-G1` reaches `25.47`).
- **24-DoF (20-Actuated) `Shadow Hand` Cube Reorientation (`From-Scratch` vs. `Multimodal BC → RL`):**
  - *Critic Starvation Fix:* Under `Shadow Hand`'s `+250` goal bonus, shared global `clip_grad_norm_(all_params, 1.0)` causes large value losses (`~2,000`) to starve actor updates; scaling `value_loss_coef = 1e-3` restores balanced policy gradients.
  - *From-Scratch vs. Pretrained BC Post-Training:* From scratch (`163.8M` steps), unconstrained diagonal `Gaussian PPO` reaches `26.0` consecutive rotations (vs. `FPO++ 16.25`). However, when starting from a **multimodal 2-expert BC dataset** (`200k` transitions, `14.45` Gaussian BC / `14.03–14.52` Flow BC) and evaluating across **standard + 6 physical perturbation regimes** (`2×` heavy, `0.5×` light, `0.4×` low friction, `2×` damping, 1-step delay, compound stress; `~280k` episodes), **`Gaussian BC → PPO` suffers severe forgetting (`14.45 → 7.64` std, `2.77` perturbation mean)**, whereas **`Flow BC → FPO-ASPO (ε=0.01)` leads all 7/7 regimes (`16.18` std, `7.53` perturbation mean — `2.72×` Gaussian PPO)**, showing that `ASPO`'s pullback acts as an effective anti-forgetting constraint when initialized from a strong BC prior.

<p align="center">
  <img src="assets/figures/fig02_isaaclab_locomotion_and_shadow_hand.svg" width="100%" alt="IsaacLab Go2 Stiffness and 20-DoF Shadow Hand BC to RL"/>
</p>

---

## 2. Sim2Real Robustness, Zero-Training Latency Compensation & Grasp Behavior Analysis

### 2.1 14-Condition Perturbation Benchmark & Domain-Randomized Fine-Tuning (`TwoArmBoxCleanup`)
- Evaluating `Pretrained BC` and clean-sim `FPO++` across **14 realistic deployment perturbations** (`0.2×` friction, `5.0×` lid mass, `0.5× / 1.3×` arm & hand $K_p$, 1st-order actuator lag, `50 / 100 ms` delay, proprioceptive noise + episode bias, `24×24` main/wrist camera occlusion, and full camera drop) shows that clean-sim `FPO++` is highly resilient to heavy/slippery dynamics (`5×` mass `66%` vs. BC `6%`, `0.5×` $K_p$ `88%` vs. `14%`) but drops sharply under **visual occlusion (`14.0%`)** and **`100 ms` latency (`58.0%`)**.
- Fine-tuning for 15 iterations with `20%` nominal + `80%` compound domain randomization (frozen ViT) raises the **14-condition mean success rate from `42.1%` (BC) / `72.0%` (clean `FPO++`) to `78.6%`**, lifting main-camera `24×24` occlusion from **`14.0% → 80.0%`** by shifting reliance toward the bimanual wrist cameras.

### 2.2 Zero-Training Action-Chunk Skip Alignment & Replanning Frequency Decoupling
- **Zero-Training `100 ms` Latency Recovery:** Skipping the first $\delta = 2$ stale actions of each `16`-step predicted chunk (`[2:16]`) restores `100 ms` delayed execution from **`58%–61%` to `95%–98%`** without any retraining.
- **Controlled Phase vs. Frequency Decoupling (`6,000` Episodes):** Comparing `[0:16]` (raw), `[0:14]` (matched replanning period without phase shift), and `[2:16]` (phase-aligned skip) across 6 latency regimes proves that pure replanning frequency `[0:14]` **degrades performance in 9/10 delayed pairs** (`-2.6%` / `-9.6%` mean), whereas `[2:16]` **wins 10/10 delayed pairs by `+27.4%` / `+29.0%` on average**—maintaining **`86.0%–89.0%`** even under **`100 ms` delay + latency jitter + `15%` camera frame drop**.

<p align="center">
  <img src="assets/figures/fig03_sim2real_robustness_and_latency.svg" width="100%" alt="Sim2Real 14-Condition Recovery and Action-Chunk Latency Decoupling"/>
</p>

### 2.3 Post-RL 24-DoF Dexterous Grasp Kinematics & Postural Synergy PCA
Comparing `50` rollouts each of `Pretrained BC` (`86%` SR, `242.9` steps) and `FPO++` (`98%` SR, `192.9` steps) across approach, contact, and lift phases explains *how* online RL reshapes bimanual hand coordination:
- **Deeper Seating & Firmer Closure:** Minimum wrist height dips **`2.4 cm` lower** (`0.909 → 0.885 m`), peak 4-finger flexion increases **`+26.4%`** (`0.485 → 0.613 rad`), and minimum inter-wrist clearance widens **`+3.2 cm`** (`0.327 → 0.359 m`) to prevent hand collision.
- **7.5× Reduction in Bimanual Desynchronization:** PCA over 12D bimanual finger commands shows synchronous grasp `PC1` increasing from **`84.1% → 95.6%`** with only a **`0.71°`** subspace angle shift (preserving natural human grasp posture), while the anti-phase left-right lag mode `PC2` is compressed **`7.5×` (`14.3% → 1.9%`**; `10.9% → 2.1%` on 24D physical joint angles).

<p align="center">
  <img src="assets/figures/fig04_dexterous_grasp_kinematics_pca.svg" width="100%" alt="24-DoF Dexterous Grasp Kinematics and Bimanual Synergy PCA"/>
</p>

---

## 3. Visuo-Tactile RL, Cross-Modal Distillation & Privilege-Free Deployable Sensing

### 3.1 Physical Contact Motivation (`mj_contactForce`) & Visuo-Tactile Architectures
- **Contact Force Audit:** Native MuJoCo `mj_contactForce` profiling across 26 hand collision geoms (grouped into **12 anatomical regions**: 5 fingers + palm per hand) shows `FPO++` exerts **`1.95×` higher lift normal force** (`224.6 N` vs. `115.3 N`) with **`95.3%` dual-hand contact** (vs. `56.1%`), while **`55.2%–56.3%` of lift frames exceed a `0.8` tangential-to-normal slip ratio**, operating near frictional slip limits.
- **Zero-Initialized Residual Tactile Policy & Two-Stream Privileged Critic (`3,600` Episodes):** Combining `108D` regional contact features (`12 × 9D`) and `48D` joint actuator torques (`qfrc_actuator`), we compare four training/deployment paradigms across 7 stress regimes:
  - **Asymmetric Privileged Tactile Critic (`67.1%` 7-stress mean, `#1` overall):** Giving clean tactile+torque signals only to the Critic during training improves the pure-vision deployment policy from **`61.1% → 67.1%`** (`84.0%` vs. `30.0%` on compound occlusion + slip).
  - **Visuo-Tactile Actor-Critic (`65.7%` mean, `88.0%` on `5×` heavy mass):** Feeding tactile residuals (zero-initialized so Iter-0 outputs match vision policy identically) directly into the Actor excels on extreme `5×` payload (`88.0%` vs. `66.0%`).
  - **Cross-Modal Distilled Vision / Torque Students (`92%–96%` retention, `4.2–6.8×` lower jerk):** Distilling `300` visuo-tactile trajectories into pure-vision (`63.1%`, jerk `0.261`) and vision+torque (`60.3%`, **`#1` `84.0%` under sensor noise + drift + delay + slip**, jerk `0.420`) students retains `92%–96%` robustness without requiring 3D tactile skins at deployment.

<p align="center">
  <img src="assets/figures/fig05_visuotactile_rl_and_distillation.svg" width="100%" alt="Contact Physics, Visuo-Tactile RL and Cross-Modal Distillation"/>
</p>

### 3.2 Fixed-Width Critic Modality Ablation & Privilege-Free Hardware Sensor Ladder
- **3-Seed Critic Modality Ablation (`11,200` Episodes):** Holding the two-stream Critic width and LayerNorm strictly constant reveals monotonic and **super-additive complementarity**: **`Vision Only (52.9% ±10.0%) < + Torque (59.1% ±18.9%) < + Tactile (60.7% ±11.3%) << + Tactile & Torque (74.6% ±16.6%)`** (`65.3%` on 4-occlusion regimes, exceeding the sum of individual modality gains by **`+20.8%–+22.5%`**; raising the clean-episode anchor to `30%` restores **`100.0%`** nominal SR).
- **6-Tier Privilege-Free Hardware Sensor Ladder (`3` Seeds, `8,100` Episodes):** Stripping all three simulation-only privileges—true friction coefficient $\mu$, target object geom IDs, and exact 3D contact coordinates—across 6 progressive hardware specs shows that **`72D Normal + Shear Force` (`70.4%` Core Stress, `82.7%` occlusion+slip)** slightly outperforms the `156D` privileged oracle (`69.8%`) while avoiding the `30N` saturation + zero-drift vulnerability of dense `2×2` taxel arrays (`80.7%` vs. `64.0%`).

<p align="center">
  <img src="assets/figures/fig06_critic_modality_and_deployable_sensors.svg" width="100%" alt="3-Seed Critic Modality Ablation and 6-Tier Hardware Sensor Ladder"/>
</p>

---

## 4. Flow Matching Pretraining & BC Convergence Plasticity (`PickPlaceCan`)

- **Prediction Target & 1D-UNet FiLM Redundancy:** On `PickPlaceCan`, predicting clean action endpoints **$x_0$ reaches `96.0% / 96.0%`** (zero-noise / stochastic SR at `3k` steps, closing the `46%` gap of standard velocity prediction $u$ `92.0% / 46.0%`, while noise prediction $\epsilon$ trails at `48.0% / 6.0%`). Profiling `1D-UNet` backbones (`90.3M` / `210.6M` params, `56–59 ms` inference vs. `13.4M` MLP at `5.7 ms`) identifies the exact bottleneck: **`82.6%` (`74.6M / 90.3M`) of `1D-UNet-128` parameters reside in FiLM conditioning projections** over unpooled ViT patch tokens.
- **Does Over-Converged BC Hurt RL Fine-Tuning?** Comparing an under-trained `1k`-step BC checkpoint (`28%` `H=8` stochastic SR, wide noisy spread) against a converged `6k`-step BC checkpoint (`60%` stochastic SR, `3.1×` narrower action spread) under identical online `FPO++` fine-tuning falsifies plasticity loss: the **`6k` BC base climbs from `96.7%/51.7%` to `100.0%` zero-noise / `88.3%` stochastic SR**, outperforming the `1k` base (`81.7%/15.0% → 91.7%` final / `86.7%` iter-30 / `31.7%` stochastic) with balanced `1:1` positive/negative gradient norms.

<p align="center">
  <img src="assets/figures/fig07_flow_pretraining_and_plasticity.svg" width="100%" alt="Flow Pretraining Targets, 1D-UNet FiLM Bloat and BC-to-RL Plasticity"/>
</p>

---

## 5. Test-Time Reranking vs. RL-to-BC High-Frequency Policy Distillation

- **Value & Limits of Test-Time Best-of-$N$ Reranking:** Training an offline two-stream $Q$-Critic (`256D` observation + `256D` action chunk fusion) on `TwoArmBoxCleanup` BC rollouts lifts stochastic sampling from **`41.25%` (`N=1`) to `72.50%` (`N=32`, `+1.0 ms` batched GPU overhead)**, matching zero-noise inference; however, scaling to `N=64 / 128` drops SR back to **`51.25% / 52.50%`** as extreme candidates exploit critic estimation errors (and 1-step IQL attenuates to `46.25%`). On `TwoArmThreading`, standard $\sigma_0 = 1.0$ reranking fails (`26%–38%`, early ranking `AUC = 0.52–0.54`), whereas simply reducing initial flow noise to **$\sigma_0 = 0.25$ raises single-sample `N=1` from `37.0% → 71.0%`** (`74.0%` at `N=32`, non-significant)—demonstrating low ROI for test-time critic search compared to direct policy refinement.
- **Closing the Loop via RL-to-BC Policy Distillation (`TwoArmThreading`):** Although `FPO++` reaches `~90%` in simulation at `H=16` (`0.8 s` open-loop chunks at `20 Hz`), its high action jerk (`1.164`) risks real-robot actuator oscillation, and forcing higher-frequency `H=8` (`0.4 s`) closed-loop replanning collapses the RL teacher from **`89.0% → 11.0%`**. Distilling `300` successful RL trajectories into a supervised Flow-BC student (**`< 100 s` training**) restores **`H=8` closed-loop success to `89.0%`**, slashes **action jerk by `9.3×` (`1.164 → 0.125`)**, and achieves **`76.7%` stochastic SR with 2-step fast ODE inference** (surpassing the teacher's `71.7%`).

<p align="center">
  <img src="assets/figures/fig08_test_time_reranking_and_distillation.svg" width="100%" alt="Test-Time Best-of-N Reranking vs RL-to-BC Policy Distillation"/>
</p>

---

## 6. Repository Layout & Reproducibility

```text
DexFlow-RL/
├── index.html                             # Bilingual academic project page (GitHub Pages)
├── README.md                              # English overview (this file)
├── README_zh.md                           # Simplified Chinese overview (中文版)
├── assets/
│   ├── figures/                           # 8 multi-panel publication SVGs (generated from raw telemetry)
│   ├── clips/                             # 7 stress-test rollout clips (occlusion, 100ms delay, visuo-tactile)
│   ├── demo_dexflow_rl.mp4                # 50s project overview video
│   ├── success_vs_failure_comparison.mp4  # 39s side-by-side failure vs. recovery reel
│   └── fig_success_vs_failure_grid.png    # Chronological visual failure-to-recovery board
├── configs/
│   └── training_configs_master.json       # Consolidated hyperparameters across all experiments
├── docs/
│   ├── FINAL_REPORT.md                    # Full mathematical derivations & experimental tables
│   ├── CASE_STUDIES.md                    # Failure mode taxonomy & qualitative rollout diagnostics
│   ├── ENVIRONMENT.md                     # Single-GPU RTX 4090 setup, EGL & IsaacLab environment guide
│   ├── EXPERIMENTS.md                     # End-to-end training & evaluation CLI commands
│   └── REPO_ARCHITECTURE.md               # Codebase mapping & implementation notes
├── extensions/                            # Core algorithm & experiment source code (81 Python/Bash files)
│   ├── finetune_online_rl_diag.py         # Online Flow RL trainer w/ split A+/A- gradient & ratio probes
│   ├── eval_track1_200ep.py               # 200-episode dual-mode (zero-noise & stochastic) evaluator
│   ├── sim2real_env.py                    # 14-perturbation physics, stiffness, lag, delay & occlusion wrapper
│   ├── finetune_sim2real_dr.py            # Multi-view & physical domain-randomized online RL trainer
│   ├── eval_sim2real.py / eval_latency_decoupling.py # 14-cond evaluator & phase-skip vs. replanning-freq suite
│   ├── analyze_inspire_kinematics.py      # 24-DoF Inspire hand 3-phase kinematics & Santello synergy PCA
│   ├── audit_inspire_contacts.py          # Native MuJoCo mj_contactForce 12-region force & slip profiler
│   ├── tactile_env.py / tactile_policy.py # Zero-init residual tactile policy & two-stream privileged critic
│   ├── finetune_visuotactile_rl.py        # Visuo-tactile online Flow RL trainer
│   ├── finetune_tactile_ablation.py / eval_tactile_ablation.py # Fixed-width 3-seed critic modality ablation
│   ├── deployable_tactile_env.py / train_eval_deployable_tactile.py # Privilege-free 6-tier hardware sensor suite
│   ├── distill_visuotactile_to_student.py # Cross-modal teacher-to-vision/torque trajectory distillation
│   ├── pretrain_flow_bc_ext.py / probe_bc_plasticity.py # Flow target/backbone ablation & BC plasticity probe
│   ├── q_critic_model.py / train_q_critic.py / eval_best_of_n.py # Two-stream Q-Critic & Best-of-N reranking
│   ├── distill_rl_to_bc.py                # High-frequency (H=8) low-jerk RL-to-BC policy distillation
│   ├── train_isaaclab_diag.py             # IsaacLab 4096-env Go2/G1 Flow RL trainer & stiffness diagnostics
│   ├── track8_models.py / track8_pretrain_bc.py / track8_finetune_rl.py / track8_eval_robustness.py # 20-DoF Shadow Hand suite
│   └── generate_paper_figures.py / build_demo_videos.py # Zero-dependency vector figure & showcase video builders
└── results/                               # Raw JSON, CSV, JSONL & Markdown summaries for all experiments
    └── SUMMARY_MASTER.{md,csv,json}       # Consolidated quantitative ledger
```

### Quickstart Commands

```bash
# 1. Regenerate all 8 vector figures directly from raw results/ telemetry (Python 3 stdlib, < 2s)
python3 extensions/generate_paper_figures.py --repo_root .

# 2. Clone upstream amazon-far/fpo-control alongside DexFlow-RL for full GPU training/evaluation
#    (see docs/ENVIRONMENT.md and docs/EXPERIMENTS.md for environment setup & per-experiment CLIs)
```

---

## Acknowledgments & Citation

Built upon the open-source [**FPO++ (`amazon-far/fpo-control`)**](https://github.com/amazon-far/fpo-control) codebase, [Robosuite](https://github.com/ARISE-Initiative/robosuite), [DexMimicGen](https://github.com/NVlabs/dexmimicgen), [LeRobot](https://github.com/huggingface/lerobot), [NVIDIA IsaacLab](https://github.com/isaac-sim/IsaacLab), and [RSL-RL](https://github.com/leggedrobotics/rsl_rl).

```bibtex
@article{yi2026fpo,
  title   = {Flow Policy Gradients for Robot Control},
  author  = {Yi, Brent and Choi, Hongsuk and Singh, Himanshu Gaurav and Huang, Xiaoyu and Truong, Takara E. and Sferrazza, Carmelo and Ma, Yi and Duan, Rocky and Abbeel, Pieter and Shi, Guanya and Liu, Karen and Kanazawa, Angjoo},
  journal = {arXiv preprint arXiv:2602.02481},
  year    = {2026}
}
```
