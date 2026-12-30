<div align="center">

# DexFlow-RL: Post-Training Flow Policies for Dexterous Manipulation in Simulation

**English** | **[简体中文](README_zh.md)** &nbsp;·&nbsp; [**Project Page**](https://julien5451.github.io/DexFlow-RL/) &nbsp;·&nbsp; [**Technical Report**](docs/FINAL_REPORT.md) &nbsp;·&nbsp; [**Reproduction Guide**](docs/EXPERIMENTS.md)

</div>

---

**DexFlow-RL** investigates the post-training and perturbation-robustness lifecycle of generative **Flow Matching** policies across bimanual dexterous manipulation (`TwoArmBoxCleanup` with 24-DoF Inspire hands, `TwoArmThreading` sub-millimeter insertion, `PickPlaceCan`), quadruped/humanoid locomotion (`Unitree-Go2`, `Unitree-G1`), and multi-fingered in-hand manipulation (`24-DoF / 20-actuated Shadow Hand` cube rotation) in **MuJoCo/Robosuite** and **NVIDIA IsaacLab**—built upon the open-source [`amazon-far/fpo-control`](https://github.com/amazon-far/fpo-control) codebase on a single **RTX 4090 (24 GB)** GPU.

<p align="center">
  <img src="assets/demo_preview.gif" width="88%" alt="DexFlow-RL 50-Second Simulation Rollout Preview"/>
</p>

---

## Executive Summary

| Research Direction | Tasks & Platforms | Key Quantitative Findings | Findings & Takeaways |
| :--- | :--- | :--- | :--- |
| **1. Algorithmic Trust-Region & Gradient Diagnostics** | `TwoArmBoxCleanup`, `TwoArmThreading` (MuJoCo); `Go2`, `G1`, `Shadow Hand` (IsaacLab) | `BoxCleanup`: **`76.5% → 99.5%`**; `Threading` (`7.2M`): **`FPO++ 92.5%`** > **`FPO-ASPO 85.0%`** > `Vanilla FPO 68.0%` (BC `16.0%`); `Shadow Hand` shared-`Flow BC` RL: **`6.62 → 7.53` goals/ep** across 6 shifts (vs. `FPO++ 6.16`, `Gauss BC + PPO 2.77`) | `Vanilla FPO` rises fastest early (`73.0%` @ `2.4M`) before oscillating; `FPO-ASPO` avoids collapse and climbs to `85.0%` (`+17.0 pp` over `Vanilla FPO`), but its `2.99×` neg/pos gradient ratio cuts parameter drift `31.7%` and slows learning (`-7.5 pp` behind `FPO++`, `p=0.017`)—while acting as an anti-forgetting constraint on strong multimodal BC priors. |
| **2. Simulated Perturbations, Latency Offset & Grasp PCA** | `TwoArmBoxCleanup` (24-DoF Bimanual Inspire Hands, 14 simulated conditions) | **14-cond mean:** `BC 42.1% → Clean RL 72.0% →` **`DR-RL 78.6%`** (`24×24` main-cam patch `14.0% →` **`80.0%`**, ~72% of net DR gain); **`100ms` fixed-length `[0:14]→[2:16]`:** DR **`60% → 97%`** / `FPO++` **`51% → 95%`** (`86%–89%` w/ jitter + `15%` frame hold); **12D `PC1`:** `84.1% →` **`95.6%`** | Holding execution length fixed at 14 steps with no retraining shows latency recovery comes from skipping stale prefix actions (`+27.4 / +29.0 pp` across 5 delayed regimes); post-RL trajectories show `-2.4 cm` lower wrist seating, `+26.4%` finger flexion, `+3.2 cm` wrist clearance, and `14.3% → 1.9%` `PC2` variance share. |
| **3. Contact & Torque in Training vs. Inference** | `TwoArmBoxCleanup` (`108D` regional contact + `48D` joint torque; 6 simulated feature sets) | **Critic-only contact:** **`67.1%`** 7-shift mean (vs. `Vision RL 61.1%`; `5×` mass **`88%`** w/ Actor-Critic contact); **Distilled students:** `63.1% / 60.3%` mean, command **`\|\|Δ²a\|\|` `0.261 / 0.420`**; **Fixed-Critic 3-seed ablation:** `52.9% → 59.1% → 60.7% →` **`74.6%`**; **72D Normal+Shear:** **`70.4%`** (vs. `69.8%` 156D privileged) | Lift-phase summed normal force rises `1.95×` with `55.2%` active region-steps exceeding `0.8` slip proxy; combined touch+torque adds `+21.7 pp` in a fixed-architecture Critic (`65.3%` across 4 occlusion shifts, `+20.8 pp` interaction); without true `μ`, object ID, or 3D coords, 72D normal+shear holds `80.7%` under `30N` saturation+drift (vs. `64.0%` `2×2` array). |
| **4. Flow Pretraining Targets & BC Checkpoints** | `PickPlaceCan` (7-DoF Panda, `3k`/`6k` BC & `1k` vs. `6k` BC → `FPO++`) | **Endpoint x₀:** **`96% / 84%`** random-noise SR at `3k / 6k` (vs. velocity u `46% / 54%`; zero-noise `96%/82%` vs. `92%/90%`); **1D-UNet-128:** **`82.7%`** params in FiLM (`59.4 ms` vs. `5.7 ms` MLP); **`1k` vs. `6k` BC → RL (@Iter 25):** zero `95.0% vs.` **`96.7%`**, random `21.7% vs.` **`88.3%`** | Endpoint x₀ prediction improves random-noise sampling at both checkpoints; unpooled ViT tokens cause massive FiLM parameter bloat in `1D-UNet`; fine-tuning from a `3.14×` narrower `6k` BC checkpoint preserves substantially higher stochastic success than `1k` BC. |
| **5. Test-Time Reranking vs. RL-to-BC Distillation** | `TwoArmBoxCleanup` & `TwoArmThreading` (`300` successful RL rollouts) | **Best-of-N (Q-Critic):** `BoxCleanup` `41.25% →` **`72.50%`** (`N=32`, `+5.0 pp` over `67.5%` single zero-noise sample; drops to `51.25%` @ `N=64`); `Threading` σ₀=0.25 `37% →` **`71%`** (`N=1`); **RL-to-BC Distillation:** `H=8` zero-noise `11% →` **`89.0%`**, **`\|\|Δ²a\|\|` `1.164 → 0.125` (`9.3×`↓)** | Offline return reranking suffers large-N overoptimization and weak early observability (`AUC 0.53`) on precision insertion, motivating **RL-to-BC distillation**—which restores `2.5 Hz` (`H=8`) closed-loop execution and cuts discrete command second-difference norms by `89.3%` (`H=16` zero-noise `89% → 78%`; 60-ep 2-step ODE random `76.7% vs. 71.7%`). |

---

## 1. Flow Policy Online RL & Trust-Region Gradient Diagnostics (MuJoCo & IsaacLab)

### 1.1 Single-GPU Reproduction & Trust-Region Stability (`TwoArmBoxCleanup` & `TwoArmThreading`)
- **24 GB Single-GPU Equivalence (`16.7 GB` Peak VRAM):** Reference `TwoArmBoxCleanup` training targets 48 GB L40S GPUs (`30 envs × 1600 steps, grad_accum=1`), where 30 headless EGL workers alone allocate `21.1 GB`. Rebalancing to **`15 envs × 3200 steps, num_minibatches=24, grad_accum=3`** preserves the exact `48,000` steps/iteration and `375`-chunk effective minibatch within **`16.7 GB` VRAM**, lifting `TwoArmBoxCleanup` from **`76.5%` (`153/200` pretrained BC at `H=8`) to `99.5%` (`199/200` at `H=16`)**.
- **Full `0 → 7.2M` Alignment & Split-Gradient Diagnostics (`TwoArmThreading`, `200` Independent Episodes/Checkpoint):** Starting from `16.0%` (`32/200`) pretrained BC at `H=16` (`24.5%` at `H=8`), algorithm ranking shifts across training horizon—at **`2.4M` steps**, `Vanilla FPO` leads at **`73.0%`** (vs. `FPO++ 50.5%` and `FPO-ASPO 37.5%`), then oscillates and drops to **`68.0%` at `7.2M` steps**. Over the full **`7.2M`** run, **`FPO++` reaches `92.5%`** (`52.5%` random) and **`FPO-ASPO` climbs steadily to `85.0%`** (`44.5%` random; **`+17.0 pp`** over `Vanilla FPO`, $z = 4.09, p = 4.3 \times 10^{-5}$, while trailing `FPO++` by **`-7.5 pp`**, $z = 2.39, p = 0.017$):
  - **Why `FPO++` avoids `Vanilla FPO`'s mid-run oscillation:** Averaging squared CFM errors before exponentiation in `Vanilla FPO` coincides with heavy-tailed surrogate ratio spikes (logged max `10.46`, `90.6%` clip fraction) and **`4.4×` larger pre-clip actor gradient norms** across iterations `2–150` (`1.584` vs. `0.361`). `FPO++`'s per-sample Modified Huber loss ($\delta=0.1$) + per-sample clipping keeps logged ratios within **`[0.888, 1.297]`** with balanced gradients (`0.84×` median neg/pos ratio).
  - **`FPO-ASPO`'s Stability vs. Sample-Efficiency Trade-Off:** Logging split positive-advantage ($A_t > 0$) and negative-advantage ($A_t \le 0$) gradient norms across all 150 iterations shows that at $\epsilon_{\text{spo}} = 0.01$, `FPO-ASPO` maintains a **`2.99×` median (`3.82×` mean)** negative-to-positive gradient norm ratio and reduces L2 parameter drift at `7.2M` by **`31.7%`** relative to `FPO++` (`2.86` vs. `4.19`). This pullback prevents mid-run collapse and beats `Vanilla FPO` cleanly at `7.2M`, but slows convergence (`70%` vs. `90%` at `4.8M`), finishing `7.5` points behind `FPO++`.

<p align="center">
  <img src="assets/figures/fig01_threading_rl_and_trust_region.svg" width="100%" alt="TwoArmThreading Online RL and Trust-Region Gradient Diagnostics"/>
</p>

### 1.2 Scaling to IsaacLab (`4,096` Parallel Envs) & 20-Actuated-DoF Shadow Hand In-Hand Cube Rotation
- **Legged Locomotion Verification (`Unitree-Go2` & `Unitree-G1`, `39.4k steps/s`):** Across `{FPO++, FPO-ASPO} × {ε = 0.05, 0.01}` on `Unitree-Go2`, tightening $\epsilon: 0.05 \to 0.01$ drops iteration-600 `ASPO` return from `36.10 → 8.54`, where **`FPO++` reaches `23.18` (`2.71×` `ASPO`)** (`39.31` at `ε=0.05`; `Unitree-G1` reaches `25.47`).
- **24-DoF (20-Actuated) `Shadow Hand` In-Hand Cube Rotation (`Goals Reached / Episode`):**
  - *Value-Loss Gradient Starvation Fix:* Under `Shadow Hand`'s `+250` goal bonus, shared `clip_grad_norm_(all_params, 1.0)` allows large value losses (`~2,000`) to starve actor updates; setting `value_loss_coef = 1e-3` restores balanced actor updates. In a separate `163.8M`-step from-scratch budget without expert constraints, diagonal `Gaussian PPO` reaches `25.7–26.0` nominal and `12.53–12.61` across 6 physical shifts (vs. scratch `FPO++ 16.25 / 6.95`).
  - *Shared-Base Multimodal BC → Online RL (`200,000` State Transitions, `65.5M` Steps):* Training on `200,000` transitions pooled from two distinct expert policies (`Gaussian BC`: `14.76` nominal / `6.95` 6-shift mean goals/episode [steps with reward `> 100`]; `Flow BC`: `14.52 / 6.62`) and evaluating across **nominal + 6 physical shifts** (`2×` heavy, `0.5×` light, `0.4×` low friction, `2×` damping, 1-step delay, combined), starting from the **same `Flow BC` checkpoint** with $\epsilon = 0.01$, **`Flow BC → FPO-ASPO` leads all 7/7 BC-initialized conditions (`16.18` nominal, `7.53` 6-shift mean)**, outperforming `Flow BC → FPO++` (`15.08 / 6.16`) while **`Gaussian BC → PPO` degrades to `7.64 / 2.77`** (`~2.71×` lower than `Flow BC → FPO-ASPO`).

<p align="center">
  <img src="assets/figures/fig02_isaaclab_locomotion_and_shadow_hand.svg" width="100%" alt="IsaacLab Go2 Stiffness and 20-DoF Shadow Hand BC to RL"/>
</p>

---

## 2. Simulated Perturbations, Fixed-Length Latency Offset & Grasp Kinematics

### 2.1 14-Condition Simulated Perturbation Audit & Domain-Randomized Fine-Tuning (`TwoArmBoxCleanup`)
- Across **14 simulated evaluation conditions** (`50` eps/cell: `0.2×` friction, `5.0×` lid mass, `0.5× / 1.3×` arm & hand $K_p$, 1st-order actuator lag, `50 / 100 ms` delay, proprioceptive noise + episode bias, `24×24` main/wrist camera patch occlusion, and full main-camera blackout), clean-sim `FPO++` (`H=16`) improves the 14-condition equal mean from **`42.1%` (BC, `H=8`) to `72.0%`**, but remains vulnerable to **main-camera patch occlusion (`14.0%`)** and **`100 ms` delay (`58.0%`)**.
- Continuing `720k` steps with `20%` nominal + `80%` mixed perturbations (frozen ViT) raises the 14-condition mean from **`72.0% → 78.6%`**. Decomposing this improvement shows **`24×24` main-camera patch occlusion climbs from `14.0% → 80.0%`** (accounting for ~72% of the net DR gain; the remaining 13 conditions change by `+2.0` percentage points on average, while full main-camera blackout stays `0%` and wrist patch `34.0%`).

### 2.2 Fixed-Length Action-Chunk Offset Under Control Delay (`6,000` Independent Episodes)
- At `20 Hz` control, `100 ms` equals 2 steps (1 observation + 1 actuation step). After executing the initial 16-step chunk, comparing **`[0:14]`** (first 14 actions) against **`[2:16]`** (skipping 2 stale prefix actions, last 14 actions) holds the replanning period strictly identical at 14 steps with **no retraining** (`100` eps/cell):
- At `100 ms` delay, `[0:14] → [2:16]` jumps from **`60.0% → 97.0%`** on DR (`[0:16]` raw is `61.0%`) and **`51.0% → 95.0%`** on clean `FPO++` (`[0:16]` raw is `60.0%`). Across all 5 delayed regimes, shortening the replanning interval alone (`[0:14] − [0:16]`) **lowers SR in 9/10 pairs** (`-2.6 / -9.6 pp` mean), whereas matched-period offset `[2:16]` **wins 10/10 pairs by `+27.4 / +29.0 pp` on average**, holding **`86.0% / 89.0%`** under `100 ms + 25% +1-step jitter + 15% camera frame hold` (at `0 ms` counterfactual delay, skipping 2 steps lowers DR from `99.0% → 90.0%`).

<p align="center">
  <img src="assets/figures/fig03_sim2real_robustness_and_latency.svg" width="100%" alt="BoxCleanup Simulated Perturbations and Fixed-Length Latency Offset"/>
</p>

### 2.3 Post-RL 24-DoF Dexterous Grasp Kinematics & Finger PCA
Comparing `50` rollouts of `Base BC` (`H=8`, `86%` SR, `242.9` steps) and `50` rollouts of `FPO++` (`H=16`, `98%` SR, `192.9` steps; note both training weights and execution horizon differ):
- **Deeper Seating & Firmer Closure:** Minimum wrist height is **`2.4 cm` lower** (`0.909 → 0.885 m`), peak 4-finger flexion is **`+26.4%` larger** (`0.485 → 0.613 rad`), and minimum inter-wrist separation is **`+3.2 cm` wider** (`0.327 → 0.359 m`).
- **Concentration Along Symmetric Closure (`PC1` / `PC2`):** PCA over 12D bimanual finger actuator commands shows `PC1` explained variance rising from **`84.1% → 95.6%`** (`0.71°` subspace angle) while `PC2` falls from **`14.3% → 1.9%`** (`10.9% → 2.1%` on 24D joint positions).

<p align="center">
  <img src="assets/figures/fig04_dexterous_grasp_kinematics_pca.svg" width="100%" alt="24-DoF Dexterous Grasp Kinematics and Finger PCA"/>
</p>

---

## 3. Contact & Torque Signals in Training vs. Inference (`TwoArmBoxCleanup`)

### 3.1 Simulated Contact Audit (`mj_contactForce`) & Actor/Critic Contact Placement
- **Simulated Contact Statistics:** Summing MuJoCo `mj_contactForce` across **12 anatomical hand regions** (5 fingers + palm per hand) over the final `35%` of each trajectory (lifting proxy) shows mean summed normal-force magnitude rising **`1.95×` (`115.3 → 224.6 N`)** and bilateral contact frames rising from **`56.1% → 95.3%`**, while **`55.2%`** of active region-step samples (`56.3%` full trajectory) exceed a `0.8` tangential-to-friction-limit slip proxy.
- **Actor vs. Critic Contact & Cross-Modal Distillation (`3,600` Episodes, `50` Eps/Cell):** Combining `108D` regional contact features (`12 × 9D`) and `48D` joint actuator torques across nominal + 7 stress shifts:
  - **Critic-Only Contact (`67.1%` 7-shift mean):** Providing contact + torque only to the Critic during training lifts the pure-vision+proprioception Actor from **`61.1% → 67.1%`** and **combined stress (`24×24` patch + `0.25×` friction + `2.5×` lid mass)** from **`30.0% → 84.0%`** (with a nominal trade-off from `100.0% → 74.0%`).
  - **Actor-Critic Contact (`65.7%` mean, `88.0%` on `5×` heavy lid):** Adding zero-initialized contact residuals to the Actor reaches **`88.0%`** on `5.0×` lid mass (vs. `66.0%` Critic-only; `80.0%` nominal).
  - **Cross-Modal Distilled Students:** Distilling `300` Actor-Critic rollouts into touch-free vision (`63.1%` mean) and vision+torque (`60.3%` mean, **`84.0%` under sensor noise + drift + delay + slip**) students retains `92%–96%` of teacher stress performance while lowering discrete command second-difference norms `||Δ²a||` to **`0.261 / 0.420`** (**`4.2–6.8×` lower** than the `1.774` Vision RL baseline and **`2.2–3.6×` lower** than the `0.937` Visuo-Tactile teacher).

<p align="center">
  <img src="assets/figures/fig05_visuotactile_rl_and_distillation.svg" width="100%" alt="Contact Statistics, Visuo-Tactile RL and Cross-Modal Distillation"/>
</p>

### 3.2 Fixed-Architecture Critic Modality Ablation & Simulated Feature Sets Without Privileged State
- **3-Seed Fixed-Architecture Critic Ablation (`11,200` Episodes):** Keeping the pure-vision+proprioception Actor and `156D` two-stream Critic architecture identical (zeroing excluded channels, `50` eps/condition/seed), `best_balanced` 7-shift means progress across **`None (52.9% ±10.0%) → +Torque (59.1% ±18.9%) → +Tactile (60.7% ±11.3%) → +Both (74.6% ±16.6%, +21.7 pp; 75.0% vs. 54.5% on latest, 97.3% nominal)`**. Seed-level variance is non-trivial (torque-only reached `80.6%` vs. `56.9%` combined in Seed 1, leaving overall 7-shift mean interaction at `+7.6 pp`), whereas across the **4 occlusion-containing shifts** combined input reaches **`65.3%` (`+20.8 pp` interaction)**; a 1-seed `30%` nominal-episode anchor check restores **`100.0%`** nominal SR at `72.9%` 7-shift mean.
- **6 Simulated Contact Feature Sets Without Privileged State (`3` Seeds, `8,100` Episodes):** Removing simulator-only friction $\mu$, object geom IDs, and exact 3D contact coordinates across `300` shared teacher rollouts shows **`72D Normal + Shear` (`70.4%` across 3 core shifts, `82.7%` combined stress)** matching the `156D` privileged state (`69.8%` core mean; `56.7%` vs. `68.0%` on `5×` mass alone) while holding **`80.7%`** under simulated `30N` saturation + quantization + drift (vs. `64.0%` for the `96D` `2×2` array).

<p align="center">
  <img src="assets/figures/fig06_critic_modality_and_deployable_sensors.svg" width="100%" alt="3-Seed Critic Modality Ablation and 6 Simulated Contact Feature Sets"/>
</p>

---

## 4. Flow Matching Pretraining Targets & BC Checkpoints (`PickPlaceCan`)

- **Prediction Target & `1D-UNet` FiLM Parameter Bloat (`50` Eps/Cell):** Holding the MLP and geometric image augmentation fixed on `PickPlaceCan`, endpoint prediction **x₀ leads under random initial noise at both `3k` and `6k` steps (`96.0% / 84.0%` vs. `46.0% / 54.0%` for velocity $u$ and `0.0% / 6.0%` for noise $\epsilon$; zero-noise is `96.0% vs. 92.0%` at `3k` and `82.0% vs. 90.0%` at `6k`)**. Profiling 10-step batch-1 ODE inference shows width-128 `1D-UNet` (`90.28M` params, `59.43 ms` vs. `13.37M` MLP at `5.69 ms`) places **`82.7%` (`74.62M`) of its parameters in FiLM conditioning projections** over unpooled ViT tokens.
- **Online `FPO++` from `1k` vs. `6k` BC Checkpoints:** Comparing fine-tuning from an early `1k`-step BC checkpoint (Iter-1: `81.7%` zero / `15.0%` random) against a `6k`-step BC checkpoint (Iter-1: `96.7%` zero / `51.7%` random, `3.14×` narrower multi-sample action spread), at their **matched Iteration 25** zero-noise success reaches **`95.0% vs. 96.7%`** (`100.0%` peak at Iter 10 on `6k`), while random-sampling success reaches **`21.7% vs. 88.3%`** (`31.7%` at Iter 30 on `1k`).

<p align="center">
  <img src="assets/figures/fig07_flow_pretraining_and_plasticity.svg" width="100%" alt="Flow Pretraining Targets, 1D-UNet FiLM Bloat and BC Checkpoints"/>
</p>

---

## 5. Test-Time Reranking vs. Short-Chunk RL-to-BC Policy Distillation

- **Test-Time Best-of-N Reranking vs. Free Inference Baselines:** Scoring random candidate chunks on `TwoArmBoxCleanup` BC (`80` eps/$N$) with an offline two-stream return regressor peaks at **`72.50%` at `N=32`** (from `41.25%` at `N=1`, `+1.0 ms` batched GPU scoring), then regresses to **`51.25% / 52.50%` at `N=64 / 128`** (`46.25%` peak for 1-step IQL)—yielding only `+5.0 pp` (`+4/80` trials) over a free single zero-noise sample (**`67.50%`**). On `TwoArmThreading` (`Vanilla FPO 7.2M`, `100` eps), standard $\sigma_0 = 1.0$ reranking stays at `26%–38%` (early `AUC = 0.52–0.54`), whereas scaling initial noise to **$\sigma_0 = 0.25$ raises single-sample `N=1` from `37.0% → 71.0%`** (`70.0%` zero-noise; `74.0%` at `N=32` conservative ensemble).
- **Short-Horizon (`H=8`) Failure & RL-to-BC Policy Distillation (`TwoArmThreading`, `100` Eps/Cell):** Halving execution horizon from `H=16` (`1.25 Hz` replanning at `20 Hz`) to **`H=8` (`2.5 Hz` replanning, every `0.4 s`)** drops the `FPO++` teacher's zero-noise SR from **`89.0% → 11.0%`** (`random: 54.0% → 4.0%`), with a mean discrete command second-difference norm `||Δ²a||` of **`1.164`** (`0.891` at `H=16`). Distilling `300` successful teacher rollouts into a teacher-initialized Flow-BC student (frozen ViT, `3,000` steps / `56.4 s`) restores **`H=8` zero-noise success to `89.0%`** (`random: 58.0%`) and lowers `H=8` command `||Δ²a||` to **`0.125`** (~`10.7%` of teacher, **`9.3×` lower**), while trading `11` points at `H=16` zero-noise (`89.0% → 78.0%`, `||Δ²a||` `0.891 → 0.135`, `6.6×` lower; in a separate `60`-ep `H=16` random 2-step ODE check, teacher vs. student scored `43/60` [`71.7%`] vs. `46/60` [`76.7%`]).

<p align="center">
  <img src="assets/figures/fig08_test_time_reranking_and_distillation.svg" width="100%" alt="Test-Time Best-of-N Reranking vs RL-to-BC Policy Distillation"/>
</p>

---

## 6. Repository Layout

```text
DexFlow-RL/
├── index.html                             # Bilingual academic project page (GitHub Pages)
├── README.md                              # English overview (this file)
├── README_zh.md                           # Simplified Chinese overview (中文版)
├── assets/
│   ├── figures/                           # 8 multi-panel publication SVGs (generated from raw telemetry)
│   ├── clips/                             # 7 fixed-seed (Episode 3) simulation stress-test clips
│   ├── demo_dexflow_rl.mp4                # 50s simulation overview reel
│   ├── success_vs_failure_comparison.mp4  # 39s side-by-side failure vs. recovery simulation reel
│   └── fig_success_vs_failure_grid.png    # Chronological visual failure-to-recovery board
├── configs/
│   └── training_configs_master.json       # Consolidated hyperparameters across all experiments
├── docs/
│   ├── FINAL_REPORT.md                    # Full mathematical derivations & experimental tables
│   ├── ENVIRONMENT.md                     # Single-GPU RTX 4090 setup, EGL & IsaacLab environment guide
│   ├── EXPERIMENTS.md                     # End-to-end training & evaluation CLI commands
│   └── REPO_ARCHITECTURE.md               # Codebase mapping & implementation notes
├── extensions/                            # Core algorithm & experiment source code (81 Python/Bash files)
│   ├── finetune_online_rl_diag.py         # Online Flow RL trainer w/ split A+/A- gradient & ratio probes
│   ├── eval_track1_200ep.py               # 200-episode dual-mode (zero-noise & stochastic) evaluator
│   ├── sim2real_env.py                    # 14-condition physics, stiffness, lag, delay & occlusion wrapper
│   ├── finetune_sim2real_dr.py            # Mixed domain-randomized online RL trainer
│   ├── eval_sim2real.py / eval_latency_decoupling.py # 14-cond evaluator & fixed-length latency offset suite
│   ├── analyze_inspire_kinematics.py      # 24-DoF Inspire hand 3-phase kinematics & finger PCA
│   ├── audit_inspire_contacts.py          # Native MuJoCo mj_contactForce 12-region force & slip profiler
│   ├── tactile_env.py / tactile_policy.py # Zero-init residual tactile policy & two-stream critic
│   ├── finetune_visuotactile_rl.py        # Visuo-tactile online Flow RL trainer
│   ├── finetune_tactile_ablation.py / eval_tactile_ablation.py # Fixed-architecture 3-seed critic modality ablation
│   ├── deployable_tactile_env.py / train_eval_deployable_tactile.py # 6 simulated contact feature sets w/o privilege
│   ├── distill_visuotactile_to_student.py # Cross-modal teacher-to-vision/torque trajectory distillation
│   ├── pretrain_flow_bc_ext.py / probe_bc_plasticity.py # Flow target/backbone ablation & BC checkpoint probe
│   ├── q_critic_model.py / train_q_critic.py / eval_best_of_n.py # Two-stream Q-Critic & Best-of-N reranking
│   ├── distill_rl_to_bc.py                # Short-horizon (H=8) smooth-command RL-to-BC policy distillation
│   ├── train_isaaclab_diag.py             # IsaacLab 4096-env Go2/G1 Flow RL trainer & stiffness diagnostics
│   ├── track8_models.py / track8_pretrain_bc.py / track8_finetune_rl.py / track8_eval_robustness.py # 20-DoF Shadow Hand suite
│   └── generate_paper_figures.py / build_demo_videos.py # Zero-dependency vector figure & simulation video builders
└── results/                               # Raw JSON, CSV, JSONL & Markdown summaries for all experiments
```

---

## Acknowledgments & Citation

Built upon the open-source [**FPO++ (`amazon-far/fpo-control`)**](https://github.com/amazon-far/fpo-control) codebase, [Robosuite](https://github.com/ARISE-Initiative/robosuite), [DexMimicGen](https://github.com/NVlabs/dexmimicgen), [LeRobot](https://github.com/huggingface/lerobot), [NVIDIA IsaacLab](https://github.com/isaac-sim/IsaacLab), and [RSL-RL](https://github.com/leggedrobotics/rsl_rl). All results are evaluated in physics simulation.

```bibtex
@article{yi2026fpo,
  title   = {Flow Policy Gradients for Robot Control},
  author  = {Yi, Brent and Choi, Hongsuk and Singh, Himanshu Gaurav and Huang, Xiaoyu and Truong, Takara E. and Sferrazza, Carmelo and Ma, Yi and Duan, Rocky and Abbeel, Pieter and Shi, Guanya and Liu, Karen and Kanazawa, Angjoo},
  journal = {arXiv preprint arXiv:2602.02481},
  year    = {2026}
}
```
