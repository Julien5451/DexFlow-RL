# Post-Training Flow Policies for Dexterous Manipulation in Simulation: Technical Report

**Platform & Simulation Scope:** All experiments are evaluated in physics simulation across **MuJoCo / Robosuite** (`TwoArmBoxCleanup`, `TwoArmThreading`, `PickPlaceCan`) and **NVIDIA IsaacLab** (`Unitree-Go2`, `Unitree-G1`, `20-Actuated-DoF Shadow Hand`) on a single **NVIDIA RTX 4090 (24 GB)** GPU, built upon the open-source [`amazon-far/fpo-control`](https://github.com/amazon-far/fpo-control) codebase.

---

## 1. Flow Policy Online RL & Trust-Region Gradient Diagnostics (MuJoCo & IsaacLab)

### 1.1 Single-GPU Memory Compression & Batch-Size Equivalence (`TwoArmBoxCleanup`)
- **Bottleneck Diagnosis:** Under the reference 48 GB L40S configuration (`30 envs × 1600 steps, num_minibatches=8, grad_accum=1`), 30 spawned 3-camera MuJoCo EGL worker processes allocate `30 × 721.45 MiB = 21.14 GiB` VRAM before PyTorch model updates, causing immediate OOM on 24 GB GPUs.
- **24 GB Single-GPU Schedule (`16.7 GB` Peak VRAM):** Reconfiguring to **`num_envs=15, data_collection_steps=3200, num_minibatches=24, gradient_accumulation_steps=3`** preserves the exact `48,000` environment steps/iteration, `3,000` chunks/iteration, `125 × 3 = 375` effective minibatch size, and 8 optimizer steps/epoch within **`16.7 GB` peak VRAM**, improving `TwoArmBoxCleanup` (24-DoF bimanual Inspire hands) from **`76.5%` (`153/200` pretrained BC at `H=8`) to `99.5%` (`199/200` zero-noise at `H=16`; `88.3%` stochastic)**.

### 1.2 Trust-Region Objectives, Full `0 → 7.20M` Alignment & Split-Gradient Analysis (`TwoArmThreading`)

| Policy (`TwoArmThreading`, `200` Independent Eps/Cell) | `H` | `2.4M` Zero / Stoch SR | `7.2M` Zero-Noise SR | `7.2M` Stochastic SR | `7.2M` Zero AvgLen | Pre-Clip `\|\|g\|\|_2` (Iter `2–150`) | Median `\|\|g-\|\| / \|\|g+\|\|` | `7.2M` L2 Drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Pretrained Flow-BC` (`H=8` / `H=16`) | 8 / 16 | `24.5%/12.0%` (`H=8`); `16.0%/5.0%` (`H=16`) | — | — | 354.6 / 371.4 | — | — | — |
| **`FPO++` (Per-Sample Modified Huber, PPO)** | 16 | `50.5%` / `25.0%` | **`92.5% ±1.9%`** *(185/200)* | **`52.5% ±3.5%`** *(105/200)* | 302.6 | **`0.361`** | **`0.84×`** | `4.192` |
| `FPO-ASPO` (Asymmetric PPO/SPO) | 16 | `37.5%` / `24.0%` | `85.0% ±2.5%` *(170/200)* | `44.5% ±3.5%` *(89/200)* | **248.2** | `0.680` *(1.88×)* | **`2.99×`** *(mean `3.82×`)* | **`2.864`** *(-31.7%)* |
| `Vanilla FPO` (Per-Action MSE, PPO) | 16 | **`73.0%`** / **`33.0%`** | `68.0% ±3.3%` *(136/200)* | `34.0% ±3.3%` *(68/200)* | 327.1 | `1.584` *(4.39×)* | `1.24×` | `4.249` |

#### Pairwise Significance (`7.20M`, 200-Ep Two-Sided z-Tests) & Mechanism ([fig01](../assets/figures/fig01_threading_rl_and_trust_region.svg))

- **`FPO++` vs. `FPO-ASPO`:** Zero **`+7.5 pp`** ($`z = 2.39, p = 0.017`$), Stochastic `+8.0 pp` ($`z = 1.61, p = 0.108`$).
- **`FPO-ASPO` vs. `Vanilla FPO`:** Zero **`+17.0 pp`** ($`z = 4.09, p = 4.3 \times 10^{-5}`$), Stochastic **`+10.5 pp`** ($`z = 2.16, p = 0.031`$).
- **`FPO++` vs. `Vanilla FPO`:** Zero **`+24.5 pp`** ($`z = 6.4\sigma, p < 10^{-9}`$), Stochastic **`+18.5 pp`** ($`z = 3.85\sigma, p < 10^{-4}`$).

**1. Per-Sample Modified Huber (`FPO++`) vs. Per-Action MSE (`Vanilla FPO`):** With $`M = 8`$ Monte Carlo flow samples $`(\tau_j, \epsilon_j)`$ and per-sample CFM loss difference $`\Delta \mathcal{L}_j = \mathcal{L}_{\text{CFM}}(\theta_{\text{old}}; \tau_j, \epsilon_j) - \mathcal{L}_{\text{CFM}}(\theta; \tau_j, \epsilon_j)`$, `Vanilla FPO` averages squared errors before exponentiating:

$$
\hat{\rho}_{\text{action}} = \exp\left(\frac{1}{M}\sum_{j=1}^M \Delta \mathcal{L}_j\right) \le \frac{1}{M}\sum_{j=1}^M \exp(\Delta \mathcal{L}_j)
$$

Unbounded squared-error residuals allow fast early progress at `2.4M` (`73.0%`) but trigger heavy-tailed ratio excursions (`pos_ratio_std = 0.1511`, logged window max `10.46`, `90.6%` clip saturation) and **`4.39×` larger pre-clip actor gradients** across iterations `2–150` (`1.584` vs. `0.361`), causing mid-training oscillation (`88.3%` logged peak → `68.0%` at `7.2M`). `FPO++` clips each $`\hat{\rho}_j`$ independently under Modified Huber ($`\delta = 0.1`$), keeping logged ratios within **`[0.888, 1.297]`** and positive/negative gradients balanced (`0.84×`) for monotonic improvement to **`92.5%`**.

**2. Negative-Advantage Pullback in `FPO-ASPO`:** Split-advantage gradient norms are logged on the first minibatch of the final epoch per iteration across all 150 iterations. For $`A < 0`$, PPO enforces $`\partial \mathcal{L}_{\text{PPO}} / \partial \hat{\rho} = 0`$ once $`\hat{\rho} < 1 - \epsilon`$, whereas SPO minimizes:

$$
\mathcal{L}_{\text{SPO}}(A < 0) = |A|\left[\hat{\rho} + \frac{1}{2\epsilon_{\text{spo}}}(\hat{\rho}-1)^2\right], \qquad \frac{\partial \mathcal{L}_{\text{SPO}}}{\partial \hat{\rho}} = |A|\left(1 + \frac{\hat{\rho}-1}{\epsilon_{\text{spo}}}\right)
$$

At $`\epsilon_{\text{spo}} = 0.01`$ ($`1/\epsilon_{\text{spo}} = 100`$), any $`\hat{\rho} < 0.99`$ reverses sign and pulls the policy back toward failed actions, maintaining a **`2.99×` median (`3.82×` mean, iter `2–150`)** negative-to-positive gradient norm ratio and reducing L2 parameter drift from the BC initialization by **`31.7%` across `7.20M` steps** (`2.864` vs. `FPO++`'s `4.192`). Compared to `Vanilla FPO`, `FPO-ASPO` avoids mid-run collapse and climbs steadily to **`85.0%` Zero / `44.5%` Stochastic** (`+17.0 pp` over `Vanilla FPO`), but the persistent pullback slows convergence (`70.0%` vs. `90.0%` at `4.8M`) and leaves it `-7.5 pp` Zero / `-8.0 pp` Stochastic behind `FPO++` at `7.20M`.

### 1.3 Cross-Platform Verification in IsaacLab (`4,096` Parallel Envs) & 20-Actuated-DoF Shadow Hand ([fig02](../assets/figures/fig02_isaaclab_locomotion_and_shadow_hand.svg))
- **Quadruped & Humanoid Locomotion (`Unitree-Go2` & `Unitree-G1`, `39,409 steps/s`):** Across `{FPO++, FPO-ASPO} × {ε = 0.05, 0.01}` on `Unitree-Go2` (`600` iterations / `59M` steps), tightening $`\epsilon: 0.05 \to 0.01`$ reduces iteration-600 `ASPO` return by `-76%` (`36.10 → 8.54`), where **`FPO++` achieves `+23.18` (`2.71×` `ASPO`)** with balanced post-update `||g-||/||g+|| = 1.05` (vs. `1.41` in `ASPO`). At `ε = 0.05`, `FPO++` reaches `39.31` (and `Unitree-G1` humanoid reaches `25.47`).
- **24-DoF (20-Actuated) `Shadow Hand` In-Hand Cube Rotation (`Goals Reached / Episode`):**
  - *Metric & Value-Loss Gradient Starvation Resolution:* Scores count steps with single-step reward `> 100` (orientation goals reached) per completed episode. Under `Shadow Hand`'s `+250` goal bonus, `isaaclab_fpo`'s shared `clip_grad_norm_(all_params, 1.0)` allows large value losses (`~2,000`) to starve actor updates; setting `value_loss_coef = 1e-3` restores balanced actor updates (`4.56 GiB` VRAM).
  - *Separate From-Scratch Budget (`163.8M` Steps, `5,000` Iterations):* Without multimodal expert constraints and given `2.5×` more environment steps, diagonal `Gaussian PPO` reaches `25.71–26.00` nominal and `12.53–12.61` across 6 physical perturbations (vs. scratch `FPO++ 16.25 / 6.95` and scratch `FPO-ASPO 12.44 / 5.87`).
  - *Shared-Base Multimodal 2-Expert BC → Online RL (`200,000` State Transitions, `65.5M` Steps / `2,000` Iterations):* Pooling `100,000` transitions each from two distinct expert seeds yields `Gaussian BC` (`14.76` nominal / `6.95` 6-shift mean) and `Flow BC` (`14.52` / `6.62`). Starting from the **same `Flow BC` checkpoint** at $`\epsilon = 0.01`$, **`Flow BC → FPO-ASPO` leads all 7/7 BC-initialized regimes (`16.18` nominal, `7.53` across `2×` mass, `0.5×` mass, `0.4×` friction, `2×` damping, 1-step delay, and combined stress; `16.9%` drop rate)**, outperforming `Flow BC → FPO++ (ε=0.01)` (`15.08 / 6.16`) and `Flow BC → FPO-ASPO (ε=0.05)` (`11.63 / 4.55`), whereas **`Gaussian BC → PPO` collapses early (`14.45 → 2.62`) and finishes at `7.64 / 2.77`** (`~2.71×` lower 6-shift mean, `61.6%` drop rate).

---

## 2. Simulated Perturbations, Fixed-Length Latency Offset & Grasp Kinematics

### 2.1 14-Condition Simulated Perturbation Benchmark & Domain-Randomized Fine-Tuning (`TwoArmBoxCleanup`)
Evaluating `50` episodes/cell across 14 simulated physical, actuator, sensor, latency, and occlusion conditions ([sim2real_results.csv](../results/track2b_sim2real_after_ft/sim2real_results.csv), [fig03](../assets/figures/fig03_sim2real_robustness_and_latency.svg)):

| Category | Simulated Condition (`50` Eps/Cell) | `Pretrained BC (H=8)` | `Clean-Sim FPO++ (H=16)` | `DR-Finetuned (latest)` | `DR-Finetuned (best)` |
|---|---|---:|---:|---:|---:|
| **Physical** | `Nominal` | 70.0% | **100.0%** | 98.0% | **100.0%** |
| **Physical** | `0.2× Low Friction` | 66.0% | 98.0% | **100.0%** | **100.0%** |
| **Physical** | `5.0× Heavy Lid Mass` | 6.0% | 66.0% | 70.0% | **86.0%** |
| **Actuator** | `0.5× Arm & Hand Stiffness Kp` | 14.0% | 88.0% | 88.0% | **94.0%** |
| **Actuator** | `1.3× Arm & Hand Stiffness Kp` | 28.0% | **100.0%** | **100.0%** | **100.0%** |
| **Actuator** | `1st-Order EMA Motor Lag (α=0.5)` | 72.0% | 84.0% | **90.0%** | 84.0% |
| **Proprioception** | `Gaussian Noise + Episode Bias` | 68.0% | 92.0% | 98.0% | **100.0%** |
| **Latency (50 ms)** | `1-Step Delay Raw` / `Skip-1` | 68.0% / 70.0% | 82.0% / 92.0% | 86.0% / 98.0% | 86.0% / **100.0%** |
| **Latency (100 ms)** | `2-Step Delay Raw` / `Skip-2` | 74.0% / 48.0% | 58.0% / **98.0%** | 62.0% / 96.0% | 60.0% / 94.0% |
| **Occlusion** | `Main-Camera 24×24 Patch` | 2.0% | 14.0% | **80.0%** *(+66.0 pp)* | 30.0% |
| **Occlusion** | `Right-Wrist 24×24 Patch` / `Main Blackout` | 4.0% / 0.0% | 34.0% / 2.0% | 34.0% / 0.0% | 28.0% / 0.0% |
| **Overall** | **14-Condition Equal Mean** | **42.1%** | **72.0%** | **78.6%** | **75.9%** |

*Attribution Note:* Online RL improves the 14-condition mean from `42.1% → 72.0%`, while continuing `720k` steps of mixed DR (`20%` nominal + `80%` compound perturbations, frozen ViT) lifts `72.0% → 78.6%`. Roughly `72%` of the net DR increase comes from `24×24` main-camera patch occlusion (`14.0% → 80.0%`; the remaining 13 conditions shift by `+2.0 pp` on average).

### 2.2 Fixed-Length Action-Chunk Offset vs. Replanning Frequency (`6,000` Independent Episodes)
At `20 Hz` control, `100 ms` corresponds to 2 steps (1 observation + 1 actuation delay). After executing the initial 16-step chunk, comparing `[0:14]` against `[2:16]` holds the replanning period identical at 14 steps with **no retraining** ([latency_decoupling_results.csv](../results/p0_exp2_latency_decoupling/latency_decoupling_results.csv), `100` eps/cell, `H_pred = 16`):
- **Counterfactual `0 ms` Check:** Skipping 2 prefix actions without delay degrades SR (`[0:14] → [2:16]` drops `99.0% → 93.0%` on `Clean FPO++` and `99.0% → 90.0%` on `DR FPO++`).
- **All 5 Delayed Regimes (`50 ms`, `100 ms`, `Random 0/50/100 ms`, `50–100 ms Jitter`, `100 ms + 25% +1-Step Jitter + 15% Camera Frame Hold`):** Shortening the execution period alone (`[0:14] − [0:16]`) **lowers SR in 9/10 pairs** (`-2.6 pp` / `-9.6 pp` mean), whereas matched-period offset (`[2:16] − [0:14]`) **improves 10/10 pairs by `+12` to `+46` percentage points** (**`+27.4 pp` / `+29.0 pp` mean**): at `100 ms`, `[0:14] → [2:16]` rises from **`51.0% → 95.0%`** (`Clean FPO++`, raw `[0:16]` `60.0%`) and **`60.0% → 97.0%`** (`DR`, raw `[0:16]` `61.0%`), and under `100 ms + jitter + 15% frame hold` rises from **`44.0% → 86.0%`** and **`43.0% → 89.0%`** (raw `55.0% / 56.0%`).

### 2.3 Post-RL 24-DoF Dexterous Grasp Kinematics & Finger PCA ([fig04](../assets/figures/fig04_dexterous_grasp_kinematics_pca.svg))
From `50` rollouts of `Pretrained BC` (`H=8`, `86.0%` SR, `242.9` steps) and `50` rollouts of `FPO++` (`H=16`, `98.0%` SR, `192.9` steps, [kinematics_summary.json](../results/track4_inspire_kinematics/kinematics_summary.json); note both policy weights and execution horizon differ):
- **Spatial & Closure Shifts:** Minimum wrist height is **`2.4 cm` lower** (`0.909 → 0.885 m`), peak 4-finger flexion is **`+26.4%` larger** (`0.485 → 0.613 rad`), and minimum inter-wrist distance is **`+3.2 cm` wider** (`0.327 → 0.359 m`).
- **Explained Variance Concentration:** In PCA over 12D bimanual finger actuator commands, `PC1` variance share increases from **`84.1% → 95.6%`** (`0.71°` subspace angle), while `PC2` decreases from **`14.3% → 1.9%`** (`10.9% → 2.1%` on 24D joint positions `qpos`).

---

## 3. Contact & Torque Signals in Training vs. Inference (`TwoArmBoxCleanup`)

### 3.1 Simulated Contact Audit (`mj_contactForce`) & Visuo-Tactile Architectures ([fig05](../assets/figures/fig05_visuotactile_rl_and_distillation.svg))
- **MuJoCo Contact Statistics ([contact_dynamics_comparison.json](../results/track7_visuotactile_rl/step1_audit/contact_dynamics_comparison.json)):** Summing native `mj_contactForce` across 12 anatomical hand regions (5 fingers + palm × 2 hands) shows `FPO++` reduces approach collision force `34×` (`19.24 → 0.56 N`) and increases final-35% (lift proxy) summed normal-force magnitude **`1.95×` (`115.3 → 224.6 N`)** with **`95.3%` bilateral contact frames** (vs. `56.1%`), while **`55.2%`** of active lift region-step samples (`56.3%` full trajectory) exceed a `0.8` tangential-to-friction-limit slip proxy.
- **5-Architecture Comparison (`108D` Contact + `48D` Joint Torque, `3,600` Episodes, [track7_eval_results.csv](../results/track7_visuotactile_audit_clean/eval_unified/track7_eval_results.csv)):** *Combined Stress* applies simultaneous `24×24` main-camera patch + `0.25×` low friction + `2.5×` lid mass (`50` eps/cell, `H=16`):

| Policy Architecture (`TwoArmBoxCleanup`) | Nominal | `24px` Main Occ | `5.0×` Mass | Heavy Slip | Combined Stress | Sensor Noise+Slip | **7-Shift Mean** | **Command `\|\|Δ²a\|\|`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Vision & Proprio RL` | **100.0%** | 14.0% | **96.0%** | **96.0%** | 30.0% | 48.0% | `61.1%` | `1.774` |
| **`Critic-Only Contact`** *(train-only)* | 74.0% | **36.0%** | 66.0% | 94.0% | **84.0%** | 78.0% | **`67.1% ★`** | `1.090` |
| `Actor-Critic Contact` *(zero-init residual)* | 80.0% | 20.0% | **88.0%** | 94.0% | 80.0% | 68.0% | `65.7%` | `0.937` |
| **`Distilled Student (No Touch)`** *(`H=8` nom `92%`)* | 78.0% | 2.0% | 68.0% | 94.0% | 72.0% | 78.0% | `63.1%` *(96.1% ret.)* | **`0.261`** *(6.8× vs Vis / 3.6× vs Tchr)* |
| **`Distilled Student (48D Torque)`** | 58.0% | 2.0% | 50.0% | 94.0% | 74.0% | **84.0% ★** | `60.3%` *(91.7% ret.)* | **`0.420`** *(4.2× vs Vis / 2.2× vs Tchr)* |

### 3.2 3-Seed Fixed-Architecture Critic Ablation & 6 Simulated Feature Sets Without Privileged State ([fig06](../assets/figures/fig06_critic_modality_and_deployable_sensors.svg))
1. **Fixed-Architecture Two-Stream Critic Modality Ablation (`3` Seeds, `11,200` Episodes, [tactile_ablation_eval.csv](../results/p0_exp1_tactile_ablation/eval_merged/tactile_ablation_eval.csv)):** Keeping the pure-vision+proprioception Actor and `156D` two-stream Critic architecture fixed (zeroing excluded channels, `50` eps/condition/seed):
   - `None (Vision+Proprio)`: `52.9% ±10.0%` `best_balanced` (`54.5%` `latest`, `90.7%` nom) 7-Shift | `26.5% ±8.7%` (`30.7%`) 4-Occlusion (`57.1% / 41.4% / 60.0%` on Seeds `0 / 1 / 2`)
   - `+ Joint Torque (48D)`: `59.1% ±18.9%` (`60.0%` `latest`, `100.0%` nom) 7-Shift | `35.2% ±31.3%` (`34.5%`) 4-Occlusion (`44.9% / 80.6% / 52.0%` per seed)
   - `+ Regional Tactile (108D)`: `60.7% ±11.3%` (`60.5%` `latest`, `99.3%` nom) 7-Shift | `35.8% ±18.1%` (`35.3%`) 4-Occlusion (`50.0% / 59.4% / 72.6%` per seed)
   - **`+ Tactile & Torque (156D)`**: **`74.6% ±16.6%` (`+21.7 pp`; `75.0%` `latest`, `97.3%` nom) 7-Shift | `65.3% ±18.3%` (`61.7%`) 4-Occlusion** (`77.1% / 56.9% / 89.7%` per seed). Seed-level variance yields one sign reversal in Seed 1 on non-occluded shifts (`+7.6 pp` overall 7-shift mean interaction), while across the **4 occlusion-containing shifts** combined input leads consistently (**`+20.8 pp` mean interaction**). Raising clean training episodes to `30%` (1-seed control) restores **`100.0%`** nominal SR at `72.9%` 7-shift mean.
2. **6 Simulated Contact Feature Sets Without Privileged State (`3` Seeds, `8,100` Episodes, [deployable_tactile_eval.csv](../results/p0_exp3_deployable_tactile/eval/deployable_tactile_eval.csv)):** Removing simulator-only friction $`\mu`$, target object geom IDs, and exact 3D contact coordinates across `300` shared teacher rollouts shows 3-shift Core Stress (`combined_stress`, `unseen_ultraslip`, `5× mass`) progressing across `Vision+Proprio (65.1%) → Joint Torque (68.9%) / Normal Force (68.4%) →` **`72D Normal+Shear (70.4%, #1 combined stress 82.7%)`** → `96D 2×2 Array (71.3%)` vs. **`156D Privileged Sim State (69.8%)`** (on `5×` mass alone, `72D` scores `56.7%` vs. `68.0%` privileged). Under simulated `30N` saturation + 5-bit quantization + zero drift, the `2×2` array drops to `64.0%`, whereas **`72D Normal+Shear` maintains `80.7%`** (`80.0%` under `25%` channel dropout).

---

## 4. Flow Matching Pretraining Targets & BC Checkpoints (`PickPlaceCan`)

- **Prediction Target at `3k` & `6k` Checkpoints & `1D-UNet` FiLM Bloat ([fig07](../assets/figures/fig07_flow_pretraining_and_plasticity.svg), `50` Eps/Cell):** Holding the MLP and geometric image augmentation fixed, clean-action endpoint prediction $`x_0`$ **leads under random initial noise at both `3k` and `6k` steps (`96.0% / 84.0%` vs. `46.0% / 54.0%` for velocity $`u`$ and `0.0% / 6.0%` for noise $`\epsilon`$; zero-noise rankings shift from `96.0% vs. 92.0%` at `3k` to `82.0% vs. 90.0%` at `6k`)**. Disabling geometric image augmentation lowers `3k` zero-noise velocity SR from `92.0% → 72.0%` (`76.0%` at `6k`) and doubles command `||Δ²a||` (`0.124 → 0.241`). Parameter profiling (batch 1, 10 ODE steps) shows **`1D-UNet-128` (`90.28M` params, `59.43 ms`) places `82.7%` (`74.62M`) of its parameters in FiLM conditioning projections** over unpooled ViT tokens (`70.9%` / `149.24M` of `210.64M` in `1D-UNet-256`), whereas the `13.37M` MLP runs `10×` faster (`5.69 ms`).
- **Fine-Tuning from `1k` vs. `6k` BC Checkpoints:** Starting online `FPO++` from an early `1k`-step BC checkpoint (Iter-1: `81.7%` zero / `15.0%` random) versus a `6k`-step BC checkpoint (Iter-1: `96.7%` zero / `51.7%` random, `3.14×` narrower pairwise multi-sample action spread `6.36 → 2.02`), at their **matched Iteration 25** zero-noise success reaches **`95.0% vs. 96.7%`** (peaking at **`100.0%`** at Iter 10 on `6k`), while random-sampling success reaches **`21.7% vs. 88.3%`** (`31.7%` at Iter 30 on `1k`), maintaining balanced `1.07` negative/positive gradient ratios.

---

## 5. Test-Time Reranking vs. Short-Chunk RL-to-BC Policy Distillation

- **Offline Q-Critic Best-of-N Reranking vs. Simple Inference Baselines ([fig08](../assets/figures/fig08_test_time_reranking_and_distillation.svg)):**
  - On `TwoArmBoxCleanup` (`500` offline rollouts / `21,540` chunks, `80` eval eps/$`N`$), a two-stream Monte Carlo return regressor lifts random sampling from **`41.25%` (`N=1`) to `72.50%` (`N=32`, `+1.0 ms`)**, then regresses to **`51.25% / 52.50%`** at `N=64 / 128` due to out-of-distribution value overoptimization (`46.25%` peak for 1-step expectile IQL)—gaining `+5.0 pp` (`+4/80` trials) over a free single zero-noise sample (**`67.50%`**).
  - On `TwoArmThreading` (`Vanilla FPO 7.2M`, `600` rollouts / `13,751` chunks, `100` eval eps), $`\sigma_0 = 1.0`$ reranking stalls at `26%–38%` (`early AUROC = 0.526`). Reducing initial flow sampling noise to $`\sigma_0 = 0.25`$ **lifts single-sample `N=1` from `37.0% → 71.0%`** (`70.0%` zero-noise; `74.0%` with `N=32` conservative ensemble, $`p = 0.635`$).
- **Short-Horizon (`H=8`) Failure & RL-to-BC Policy Distillation (`TwoArmThreading`, `300` Successful Rollouts, [distill_results.csv](../results/track5c_threading_distill_audit_clean/distill_results.csv), `100` Eps/Cell):**
  - Halving the open-loop execution horizon at `20 Hz` from `H=16` (`1.25 Hz` replanning) to **`H=8` (`2.5 Hz` replanning, every `0.4 s`)** drops the `FPO++` teacher's zero-noise SR from **`89.0% → 11.0%`** (`random: 54.0% → 4.0%`), with a mean discrete command second-difference norm `||Δ²a||` of **`1.164`** at `H=8` (`0.891` at `H=16`).
  - Teacher-initialized Flow-BC distillation (frozen ViT, `3,000` steps, `56.4 s`, `1.09 GiB` VRAM) restores **`H=8` closed-loop success from `11.0% → 89.0%` zero-noise (`4.0% → 58.0%` random)** and lowers `H=8` command `||Δ²a||` to **`0.125` (`-89.3%`, `9.3×` lower)**, while trading `11` points at `H=16` zero-noise (`89.0% → 78.0%`, `||Δ²a||` `0.891 → 0.135`, `6.6×` lower; random `54.0% → 58.0%`). In a separate `60`-episode `H=16` random-sampling evaluation with **2-step fast ODE integration (`3.86 ms`)**, the distilled student scores **`76.7%` (`46/60`)** vs. **`71.7%` (`43/60`)** for the teacher. Distilling from pretrained BC weights with unfrozen ViT reaches `80.0%` zero-noise / `55.0%` random at `H=16`.
