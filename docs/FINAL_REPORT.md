# Flow Matching Online RL Post-Training, Visuo-Tactile Fusion & Sim2Real Dexterous Manipulation: Technical Report

**Platform & Hardware:** MuJoCo / Robosuite (`TwoArmBoxCleanup`, `TwoArmThreading`, `PickPlaceCan`) and NVIDIA IsaacLab (`Unitree-Go2`, `Unitree-G1`, `20-Actuated-DoF Shadow Hand`) on a single **NVIDIA RTX 4090 (24 GB)** GPU, built upon the open-source [`amazon-far/fpo-control`](https://github.com/amazon-far/fpo-control) codebase.

---

## 1. Flow Policy Online RL & Trust-Region Gradient Diagnostics (MuJoCo & IsaacLab)

### 1.1 Single-GPU Memory Compression & Batch-Size Equivalence (`TwoArmBoxCleanup`)
- **Bottleneck Diagnosis:** Under the reference 48 GB L40S configuration (`30 envs × 1600 steps, num_minibatches=8, grad_accum=1`), 30 spawned 3-camera MuJoCo EGL worker processes allocate `30 × 721.45 MiB = 21.14 GiB` VRAM before PyTorch model updates, causing immediate OOM on 24 GB GPUs.
- **24 GB Single-GPU Schedule (`16.7 GB` Peak VRAM):** Reconfiguring to **`num_envs=15, data_collection_steps=3200, num_minibatches=24, gradient_accumulation_steps=3`** preserves the exact `48,000` environment steps/iteration, `3,000` chunks/iteration, `125 × 3 = 375` effective minibatch size, and 8 optimizer steps/epoch within **`16.7 GB` peak VRAM**, improving `TwoArmBoxCleanup` (24-DoF bimanual Inspire hands) from **`76.5%` (`153/200` pretrained BC) to `99.5%` (`199/200` zero-noise; `88.3%` stochastic)**.

### 1.2 Trust-Region Objectives & Split-Gradient Analysis (`TwoArmThreading`, `0 → 7.20M` Steps)

| Policy (`TwoArmThreading`, `200` Episodes) | `H` | Zero-Noise SR | Zero AvgLen | Stochastic SR | Stoch AvgLen | Pre-Clip `\|\|g\|\|_2` (`0→2.4M`) | Median `\|\|g-\|\| / \|\|g+\|\|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Pretrained Flow-BC` (`H=8` / `H=16`) | 8 / 16 | `24.5%` / `16.0%` | 354.6 / 371.4 | `12.0%` / `5.0%` | 378.4 / 389.8 | — | — |
| **`FPO++` (Per-Sample Modified Huber, PPO)** | 16 | **`92.5% ±1.9%`** *(185/200)* | **302.6** | **`52.5% ±3.5%`** *(105/200)* | **343.8** | **`0.308`** | **`0.95×`** |
| `Vanilla FPO` (Per-Action MSE, PPO) | 16 | `68.0% ±3.3%` *(136/200)* | 327.1 | `34.0% ±3.3%` *(68/200)* | 364.1 | `1.697` *(4.4–5.5×)* | `2.19×` |
| `FPO-ASPO` (Asymmetric PPO/SPO, `@ 2.40M`) | 16 | `45.0% ±3.5%` *(vs. FPO++ 50.5%)* | 351.2 | `16.0% ±2.6%` *(vs. FPO++ 25.0%)* | 374.0 | `0.661` *(2.14×)* | **`3.06×`** *(mean `3.89×`)* |

#### Theoretical & Empirical Mechanism ([fig01](../assets/figures/fig01_threading_rl_and_trust_region.svg))

**1. Per-Sample Modified Huber (`FPO++`) vs. Per-Action MSE (`Vanilla FPO`):** With $`M = 8`$ Monte Carlo flow samples $`(\tau_j, \epsilon_j)`$ and per-sample CFM loss difference $`\Delta \mathcal{L}_j = \mathcal{L}_{\text{CFM}}(\theta_{\text{old}}; \tau_j, \epsilon_j) - \mathcal{L}_{\text{CFM}}(\theta; \tau_j, \epsilon_j)`$, `Vanilla FPO` averages before exponentiating:

$$
\hat{\rho}_{\text{action}} = \exp\!\left(\frac{1}{M}\sum_{j=1}^M \Delta \mathcal{L}_j\right) \le \frac{1}{M}\sum_{j=1}^M \exp(\Delta \mathcal{L}_j)
$$

Unbounded squared-error residuals produce heavy-tailed ratio excursions (`pos_ratio_std = 0.1511`, window max `10.46`, `90.6%` clip saturation) and **`4.4–5.5×` larger pre-clip actor gradients** (`1.697 / 1.482` vs. `0.308 / 0.373`), causing late-stage oscillation (`88.3% → 68.0%`). `FPO++` clips each $`\hat{\rho}_j`$ independently under Modified Huber ($`\delta = 0.1`$), confining ratios within **`[0.888, 1.297]`** for monotonic convergence to **`92.5%`** ($`+24.5\%, z = 6.4\sigma`$).

**2. Negative-Advantage Pullback Drag in `ASPO`:** For $`A < 0`$, PPO enforces $`\partial \mathcal{L}_{\text{PPO}} / \partial \hat{\rho} = 0`$ once $`\hat{\rho} < 1 - \epsilon`$, whereas SPO minimizes:

$$
\mathcal{L}_{\text{SPO}}(A < 0) = |A|\!\left[\hat{\rho} + \frac{1}{2\epsilon_{\text{spo}}}(\hat{\rho}-1)^2\right], \qquad \frac{\partial \mathcal{L}_{\text{SPO}}}{\partial \hat{\rho}} = |A|\!\left(1 + \frac{\hat{\rho}-1}{\epsilon_{\text{spo}}}\right)
$$

At $`\epsilon_{\text{spo}} = 0.01`$ ($`1/\epsilon_{\text{spo}} = 100`$), any $`\hat{\rho} < 0.99`$ reverses sign and pulls the policy back toward failed actions, inflating negative-advantage gradients to **`3.06×` median (`3.89×` mean)** of positive gradients and cutting L2 exploration drift from the weak BC prior by **`30%`** (`1.535` vs. `2.178`). Once this stagnation was confirmed over `0 → 2.40M` steps, `ASPO` was intentionally early-stopped to conserve single-GPU compute.

### 1.3 Cross-Platform Verification in IsaacLab (`4,096` Parallel Envs) & 20-DoF Shadow Hand ([fig02](../assets/figures/fig02_isaaclab_locomotion_and_shadow_hand.svg))
- **Quadruped & Humanoid Locomotion (`Unitree-Go2` & `Unitree-G1`, `39,409 steps/s`):** Across `{FPO++, FPO-ASPO} × {ε = 0.05, 0.01}` on `Unitree-Go2` (`600` iterations / `59M` steps), tightening $`\epsilon: 0.05 \to 0.01`$ reduces `ASPO` return by `-76%` (`36.10 → 8.54`), where **`FPO++` achieves `+23.18` (`2.71×` `ASPO`)** with balanced post-update `||g-||/||g+|| = 1.05` (vs. `1.41` in `ASPO`). At `ε = 0.05`, `FPO++` reaches `39.31` (and `Unitree-G1` humanoid reaches `25.47`).
- **24-DoF (20-Actuated) `Shadow Hand` In-Hand Cube Reorientation:**
  - *Value-Loss Gradient Starvation Resolution:* Under `Shadow Hand`'s `+250` goal bonus, `isaaclab_fpo`'s shared `clip_grad_norm_(all_params, 1.0)` allows large value losses (`~2,000`) to starve actor updates; setting `value_loss_coef = 1e-3` restores healthy gradient flow (`4.56 GiB` VRAM). From scratch (`163.8M` steps), diagonal `Gaussian PPO` reaches `25.7–26.0` consecutive rotations (vs. `FPO++ 16.25`, `FPO-ASPO 12.44`).
  - *Multimodal 2-Expert BC → Online RL (`200k` Transitions, `65.5M` Steps, `~280k` Perturbation Episodes):* Starting from two distinct expert seeds (`Gaussian BC 14.45` / `Flow BC 14.03–14.52`), **`Gaussian BC → PPO` collapses early (`14.45 → 2.62`) and finishes at `7.64` standard / `2.77` 6-perturbation mean** (`61.6%` drop rate). Conversely, **`Flow BC → FPO-ASPO (ε=0.01)` wins all 7/7 regimes (`16.18` standard, `7.53` across `2×` heavy, `0.5×` light, `0.4×` low friction, `2×` damping, 1-step delay, and compound stress — `2.72×` `Gaussian BC → PPO`, `16.9%` drop rate)**, outperforming `Flow BC → FPO++ (ε=0.01)` (`15.08 / 6.16`) and `Flow BC → FPO-ASPO (ε=0.05)` (`11.63 / 4.55`) by constraining parameter drift on a strong multimodal BC manifold.

---

## 2. Sim2Real Robustness, Zero-Training Latency Compensation & Grasp Behavior Analysis

### 2.1 14-Condition Perturbation Benchmark & Domain-Randomized Fine-Tuning (`TwoArmBoxCleanup`)
Evaluating `50` episodes/cell across 14 physical, actuator, sensor, latency, and visual occlusion regimes ([sim2real_results.csv](../results/track2b_sim2real_after_ft/sim2real_results.csv), [fig03](../assets/figures/fig03_sim2real_robustness_and_latency.svg)):

| Category | Perturbation Condition | `Pretrained BC (H=8)` | `Clean-Sim FPO++` | `DR-Finetuned FPO++` |
|---|---|---:|---:|---:|
| **Physical** | `Standard (Nominal)` | 70.0% | **100.0%** | **98.0%** |
| **Physical** | `0.2× Low Friction` | 66.0% | 98.0% | **100.0%** |
| **Physical** | `5.0× Heavy Lid Mass` | 6.0% | 66.0% | **70.0%** *(peak 86.0%)* |
| **Actuator** | `0.5× Arm & Hand Stiffness Kp` | 14.0% | **88.0%** | **88.0%** *(peak 94.0%)* |
| **Actuator** | `1.3× Arm & Hand Stiffness Kp` | 28.0% | **100.0%** | **100.0%** |
| **Actuator** | `1st-Order EMA Motor Lag (α=0.5)` | 72.0% | 84.0% | **90.0%** |
| **Proprioception** | `Gaussian Noise + Episode Bias` | 68.0% | 92.0% | **98.0%** |
| **Latency (50 ms)** | `1-Step Delay Raw` / `Skip-1 Aligned` | 68.0% / 70.0% | 82.0% / 92.0% | 86.0% / **98.0%** |
| **Latency (100 ms)** | `2-Step Delay Raw` / `Skip-2 Aligned` | 74.0% / 48.0% | 58.0% / **98.0%** | 62.0% / **96.0%** |
| **Occlusion** | `Main-Camera 24×24 Patch` | 2.0% | 14.0% | **80.0%** *(+66.0%, 5.7×)* |
| **Occlusion** | `Right-Wrist 24×24 Patch` / `100% Main Drop` | 4.0% / 0.0% | 34.0% / 2.0% | 34.0% / 0.0% |
| **Overall** | **14-Condition Mean** | **42.1%** | **72.0%** | **78.6%** |

### 2.2 Action-Chunk Skip Alignment vs. Replanning Frequency Decoupling (`6,000` Episodes)
To decouple phase alignment from shorter replanning intervals ([latency_decoupling_results.csv](../results/p0_exp2_latency_decoupling/latency_decoupling_results.csv), `100` eps/cell, `H_pred = 16`):
- **Counterfactual `0 ms` Check:** Skipping 2 prefix actions without delay degrades SR (`[2:16] − [0:14] = -6.0%` on `Clean FPO++`, `-9.0%` on `DR FPO++`).
- **All 5 Delayed Regimes (`50 ms`, `100 ms`, `Random 0/50/100 ms`, `50–100 ms Jitter`, `100 ms + Jitter + 15% Camera Frame Drop`):** Pure replanning frequency (`[0:14] − [0:16]`) **degrades SR in 9/10 pairs** (`-2.6%` / `-9.6%` mean), whereas matched-period phase alignment (`[2:16] − [0:14]`) **improves 10/10 pairs by `+12%` to `+46%`** (**`+27.4%` / `+29.0%` mean**), achieving **`95.0% / 97.0%`** at `100 ms` and **`86.0% / 89.0%`** under `100 ms + jitter + 15% camera frame drop`.

### 2.3 Post-RL 24-DoF Dexterous Grasp Kinematics & Synergy PCA ([fig04](../assets/figures/fig04_dexterous_grasp_kinematics_pca.svg))
From `50` rollouts each of `Pretrained BC` (`86.0%` SR, `242.9` steps) and `FPO++` (`98.0%` SR, `192.9` steps, [kinematics_summary.json](../results/track4_inspire_kinematics/kinematics_summary.json)):
- **Spatial & Closure Shifts:** Minimum wrist height drops **`2.4 cm` deeper** (`0.909 → 0.885 m`), peak 4-finger flexion tightens **`+26.4%`** (`0.485 → 0.613 rad`), and minimum inter-wrist distance widens **`+3.2 cm`** (`0.327 → 0.359 m`).
- **Bimanual Synchronization (`Santello` Synergy PCA):** Across 12D bimanual finger actions, synchronous power-grasp `PC1` increases from **`84.1% → 95.6%`** (`0.71°` subspace angle, preserving natural human grasp posture), while anti-phase left-right desynchronization `PC2` falls **`7.5×` (`14.3% → 1.9%`**; `10.9% → 2.1%` on 24D physical joint `qpos`).

---

## 3. Visuo-Tactile RL, Cross-Modal Distillation & Privilege-Free Deployable Sensing

### 3.1 Physical Contact Audit (`mj_contactForce`) & Visuo-Tactile Architectures ([fig05](../assets/figures/fig05_visuotactile_rl_and_distillation.svg))
- **MuJoCo Contact Physics ([contact_dynamics_comparison.json](../results/track7_visuotactile_rl/step1_audit/contact_dynamics_comparison.json)):** Across 12 anatomical hand regions (5 fingers + palm × 2 hands), `FPO++` reduces premature approach collision force `34×` (`19.24 → 0.56 N`) and increases lift normal force **`1.95×` (`115.3 → 224.6 N`)** with **`95.3%` dual-hand contact** (vs. `56.1%`), while **`55.2%–56.3%`** of active lift frames exceed a `0.8` slip ratio.
- **Visuo-Tactile Comparison (`108D` Contact + `48D` Joint Torque, `3,600` Episodes, [track7_eval_results.csv](../results/track7_visuotactile_audit_clean/eval_unified/track7_eval_results.csv)):**

| Policy Architecture (`TwoArmBoxCleanup`) | Standard | `24px` Main Occ | `5.0×` Mass | Heavy Slip | Occ + Slip | Sensor Noise+Slip | **7-Stress Mean** | **Action Jerk** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Vision-Only RL` | **100.0%** | 14.0% | **96.0%** | **96.0%** | 30.0% | 48.0% | `61.1%` | `1.774` |
| **`Asymmetric Tactile Critic`** *(train-only)* | 74.0% | **36.0%** | 66.0% | 94.0% | **84.0%** | 78.0% | **`67.1% ★`** | `1.090` |
| `Visuo-Tactile Actor-Critic` *(zero-init residual)* | 80.0% | 20.0% | **88.0%** | 94.0% | 80.0% | 68.0% | `65.7%` | `0.937` |
| **`Distilled Vision Student`** *(`H=16` / `H=8` nom `92%`)* | 78.0% | 2.0% | 68.0% | 94.0% | 72.0% | 78.0% | `63.1%` *(96.1% ret.)* | **`0.261` (`6.8×`↓)** |
| **`Distilled Torque Student`** *(`48D` joint torque)* | 58.0% | 2.0% | 50.0% | 94.0% | 74.0% | **84.0% ★** | `60.3%` *(91.7% ret.)* | **`0.420` (`4.2×`↓)** |

### 3.2 3-Seed Fixed-Width Critic Modality Ablation & 6-Tier Privilege-Free Sensor Ladder ([fig06](../assets/figures/fig06_critic_modality_and_deployable_sensors.svg))
1. **Fixed-Width Two-Stream Critic Modality Ablation (`3` Seeds, `11,200` Episodes, [tactile_ablation_eval.csv](../results/p0_exp1_tactile_ablation/eval_merged/tactile_ablation_eval.csv)):** Holding network capacity and LayerNorm identical across all modalities yields strict monotonicity and super-additive synergy (`best_balanced` / `latest`, `n=3`):
   - `Vision Only`: `52.9% ±10.0%` (`54.5%` latest) 7-Stress | `26.5% ±8.7%` (`30.7%`) 4-Occlusion
   - `+ Joint Torque (48D)`: `59.1% ±18.9%` (`60.0%`) 7-Stress | `35.2% ±31.3%` (`34.5%`) 4-Occlusion
   - `+ 3D Tactile (108D)`: `60.7% ±11.3%` (`60.5%`) 7-Stress | `35.8% ±18.1%` (`35.3%`) 4-Occlusion
   - **`+ Tactile & Torque (156D)`**: **`74.6% ±16.6%` (`75.0%`) 7-Stress | `65.3% ±18.3%` (`61.7%`) 4-Occlusion** (`97.3%` latest standard SR; exceeds the sum of individual modality gains by **`+7.6%–+9.1%`** on 7-Stress and **`+20.8%–+22.5%`** on 4-Occlusion; `30%` clean-episode anchor restores **`100.0%`** standard SR).
2. **Privilege-Free 6-Tier Hardware Sensor Ladder (`3` Seeds, `8,100` Episodes, [deployable_tactile_eval.csv](../results/p0_exp3_deployable_tactile/eval/deployable_tactile_eval.csv)):** Stripping true $`\mu`$, target object geom IDs, and exact 3D contact coordinates across 300 shared teacher rollouts shows Core Stress climbing monotonically from `Vision+Proprio (65.1%) → Joint Torque (68.9%) / Normal Force (68.4%) →` **`72D Normal+Shear (70.4%, #1 occlusion+slip 82.7%)`** → `96D 2×2 Taxel Array (71.3%)` > **`156D Privileged Sim Oracle (69.8%)`**. Under `30N` saturation + 5-bit quantization + zero drift, `2×2` arrays drop to `64.0%`, making **`72D Normal+Shear`** the most robust deployable configuration (`80.7%` under `30N` saturation+drift, `80.0%` under `25%` sensor dropout).

---

## 4. Flow Matching Pretraining & BC Convergence Plasticity (`PickPlaceCan`)

- **Prediction Target & 1D-UNet FiLM Bloat ([fig07](../assets/figures/fig07_flow_pretraining_and_plasticity.svg)):** Direct clean-action endpoint prediction $`x_0`$ **achieves `96.0% / 96.0%`** (zero-noise / stochastic SR at `3k` steps), eliminating the `46%` gap of standard velocity prediction $`u`$ (`92.0% / 46.0%` @ `3k`, `90.0% / 54.0%` @ `6k`; noise $`\epsilon`$: `48.0% / 6.0%`). Disabling geometric image augmentation drops zero-noise SR to `76.0%` and doubles action jerk (`0.124 → 0.241`). Parameter profiling reveals that **`1D-UNet-128` (`90.28M` params, `59.4 ms` ODE) spends `82.6%` (`74.62M`) of its parameters in FiLM conditioning projections** (`70.9%` / `149.24M` of `210.64M` in `1D-UNet-256`), whereas the `13.37M` MLP runs `10×` faster (`5.69 ms`).
- **BC Convergence vs. Online RL Fine-Tuning Ceiling:** Although `6k`-step BC compresses pairwise multi-sample action spread by `3.14×` compared to `1k`-step BC (`6.36 → 2.02`), online `FPO++` fine-tuning from the **`6k` BC base reaches `100.0%` zero-noise / `88.3%` stochastic SR** (vs. `86.7%–91.7%` / `31.7%` from the noisy `1k` BC base), maintaining larger parameter updates (`drift 1.44 vs. 1.37`) and balanced `1.07` negative/positive gradient ratios.

---

## 5. Test-Time Reranking vs. RL-to-BC High-Frequency Policy Distillation

- **Offline Q-Critic Best-of-N Reranking ([fig08](../assets/figures/fig08_test_time_reranking_and_distillation.svg)):**
  - On `TwoArmBoxCleanup` (`500` offline rollouts / `21,540` chunks), a balanced two-stream Monte Carlo $`Q`$-Critic lifts stochastic sampling from **`41.25%` (`N=1`) to `72.50%` (`N=32`, `+1.0 ms`)**, then regresses to **`51.25% / 52.50%`** at `N=64 / 128` due to value overoptimization; 1-step expectile IQL peaks at `46.25%` (`N=16`) due to `2.3×` sparse-reward Bellman attenuation.
  - On `TwoArmThreading` (`600` rollouts / `13,751` chunks), $`\sigma_0 = 1.0`$ reranking stalls at `26%–38%` (`early AUROC = 0.526`). Reducing initial flow sampling noise to $`\sigma_0 = 0.25`$ **lifts single-sample `N=1` from `37.0% → 71.0%`** at zero compute overhead (`74.0%` with `N=32` conservative ensemble, $`p = 0.635`$).
- **RL-to-BC Policy Distillation (`TwoArmThreading`, `300` Filtered Successful Rollouts, [distill_results.csv](../results/track5c_threading_distill_audit_clean/distill_results.csv)):**
  - While the `FPO++` teacher achieves `89.0%` zero-noise SR at `H=16` (`0.8 s` open-loop execution at `20 Hz`), it exhibits high physical jerk (`1.164`) and collapses to **`11.0%` zero-noise / `4.0%` stochastic SR** under higher-frequency `H=8` (`0.4 s`) closed-loop replanning.
  - Supervised Flow-BC distillation (`3,000` steps, `56.4 s`, `1.09 GiB` VRAM) lifts **`H=8` closed-loop success from `11.0% → 89.0%` zero-noise (`58.0%` stochastic)**, reduces **action jerk by `9.3×` (`1.164 → 0.125`)**, and reaches **`76.7%` stochastic SR under 2-step fast ODE integration (`3.86 ms`)**, outperforming the teacher (`71.7%`). Distilling purely from pretrained BC initialization reaches **`80.0%` zero-noise / `55.0%` stochastic SR** at `H=16`.
