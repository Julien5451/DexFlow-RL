# Failure Mode Taxonomy & Targeted Recovery Case Studies (`DexFlow-RL`)

Beyond nominal benchmark scores, we systematically diagnose **where and why generative manipulation policies fail under realistic physical, visual, latency, and optimization perturbations—and verify targeted remedies for each failure mode**.

<p align="center">
  <img src="../assets/fig_success_vs_failure_grid.png" width="100%" alt="Failure vs Recovery Keyframe Comparison"/>
</p>

> **Video Comparisons:** [`assets/success_vs_failure_comparison.mp4`](../assets/success_vs_failure_comparison.mp4) (`39s`) · [`assets/demo_dexflow_rl.mp4`](../assets/demo_dexflow_rl.mp4) (`50s`)  
> **Single-Scenario Clips (`assets/clips/`):** [`Main-Camera Occlusion Recovery`](../assets/clips/track2b_dr_occ24_pass.mp4) · [`100ms Delay Raw (Fail)`](../assets/clips/track2b_lat100_raw.mp4) vs. [`100ms Skip-Aligned (Pass)`](../assets/clips/track2b_lat100_aligned.mp4) · Occlusion+Slip: [`Vision RL`](../assets/clips/track7_armA_occ_slip.mp4) / [`Asymmetric Tactile Critic`](../assets/clips/track7_armB_occ_slip.mp4) / [`Visuo-Tactile Policy`](../assets/clips/track7_armC_occ_slip.mp4) / [`Distilled Vision Student`](../assets/clips/track7_armD1_occ_slip.mp4)

---

## 1. Detailed Case Studies

### Case 1 — Asymmetric Bimanual Lift Under `5.0×` Heavy Payload (`TwoArmBoxCleanup`)
- **Failure (`Pretrained Flow-BC @ H=8`):** Standard SR `76.5%` (`86.0%` in 50-ep kinematic audit); under `5.0×` heavy lid mass, SR collapses to **`6.0%`**.
  - *Mechanism:* The right Inspire hand contacts prematurely (`19.24 N` approach collision) while the left hand lags behind, creating an anti-phase left-right desynchronization (`PC2 = 14.3%` of 12D finger action variance) that tilts and drops the heavy lid (`56.1%` dual-hand lift contact, `115.3 N` normal force).
- **Recovery (`Online FPO++`):** Standard SR **`99.5%`**; zero-shot `5.0×` heavy lid mass jumps **`+60.0%` to `66.0%`** (`88.0%` with visuo-tactile policy; `0.5×` motor stiffness `14.0% → 88.0%`).
  - *Mechanism ([fig04](../assets/figures/fig04_dexterous_grasp_kinematics_pca.svg)):* Both wrists probe **`2.4 cm` deeper** (`0.909 → 0.885 m`), widen inter-wrist clearance by **`+3.2 cm`** (`0.327 → 0.359 m`), tighten 4-finger closure by **`+26.4%`** (`0.485 → 0.613 rad`), and compress left-right desynchronization `PC2` by **`7.5×` (`14.3% → 1.9%`)** with `95.3%` dual-hand force closure (`224.6 N`).

---

### Case 2 — Visual Overfitting Under Third-Person Camera Occlusion & `100 ms` Control Latency (`TwoArmBoxCleanup`)
- **Failure (`Clean-Sim FPO++`):** Masking a `24×24` patch on the third-person main camera crashes clean-sim `FPO++` from **`99.5% → 14.0%`**, and `100 ms` (`2`-step) communication delay drops SR to **`58.0%–60.0%`**. *(Under `100%` third-person camera blackout, SR remains `0%` because initial wrist-camera poses cannot observe the lid at `t=0`, marking a true hardware FOV boundary.)*
- **Verified Recoveries ([fig03](../assets/figures/fig03_sim2real_robustness_and_latency.svg), [fig05](../assets/figures/fig05_visuotactile_rl_and_distillation.svg), [fig06](../assets/figures/fig06_critic_modality_and_deployable_sensors.svg)):**
  1. **Domain-Randomized Fine-Tuning (Frozen ViT):** Lifts the 14-condition perturbation mean from **`42.1% → 78.6%`** and main-camera `24×24` occlusion from **`14.0% → 80.0%`**.
  2. **Zero-Training Action-Chunk Skip Alignment (`[2:16]`):** Restores `100 ms` delayed execution from **`~60% → 95%–98%`** (`86%–89%` under latency jitter + `15%` camera frame drop), beating matched-period pure replanning `[0:14]` by **`+27.4%–29.0%`**.
  3. **Privileged Tactile+Torque Critic & Cross-Modal Distillation:** Under compound occlusion + heavy slip, SR rises from **`30.0%` (`Vision-Only RL`) → `84.0%` (`Asymmetric Tactile Critic`)**, with 3-seed fixed-width Critic ablation confirming super-additive synergy (`52.9% < 59.1% < 60.7% << 74.6%`) and privilege-free `72D Normal+Shear` sensing achieving **`70.4%`** Core Stress (`82.7%` occlusion+slip).

---

### Case 3 — Sub-Millimeter Needle Insertion, High Action Jerk & `H=8` Closed-Loop Collapse (`TwoArmThreading`)
- **Failures:**
  - *`Pretrained BC` (`16.0%`):* Misses the tripod eyelet by several millimeters.
  - *`Vanilla FPO` (`68.0%`):* Unclipped per-action MSE ratio spikes (`4.4–5.5×` noisier gradients) trigger mid-training regression after `3.1M` steps.
  - *`ASPO` (`45.0%` @ `2.4M`):* Negative-advantage pullback gradients (`3.06×` positive gradients) stall exploration from weak BC priors.
  - *High-Frequency `H=8` Closed-Loop Execution on RL Policy (`89.0% → 11.0%`):* Although `FPO++` reaches **`92.5%`** at `H=16`, its high physical jerk (`1.164`) risks hardware oscillation and directly switching to `H=8` (`0.4 s` closed-loop window) collapses SR to **`11.0%`**.
- **Recovery (`FPO++` + `RL-to-BC Policy Distillation`, [fig01](../assets/figures/fig01_threading_rl_and_trust_region.svg), [fig08](../assets/figures/fig08_test_time_reranking_and_distillation.svg)):**
  - Per-sample Modified Huber (`FPO++`) stabilizes ratios within `[0.88, 1.30]` to reach **`92.5%`**.
  - Distilling `300` successful RL rollouts into a Flow-BC student lifts **`H=8` closed-loop SR from `11.0% → 89.0%`**, reduces **action jerk by `9.3×` (`1.164 → 0.125`)**, and reaches **`76.7%` stochastic SR under 2-step fast ODE inference** (exceeding the 10-step teacher's `71.7%`).

---

### Case 4 — Test-Time Value Overoptimization (`BoxCleanup` & `Threading`)
- **Failure ([fig08](../assets/figures/fig08_test_time_reranking_and_distillation.svg)):** Offline $Q$-Critic Best-of-$N$ lifts `BoxCleanup` BC from `41.25% (N=1)` to **`72.50% (N=32)`**, then **falls back to `51.25%` at `N=64`** as out-of-distribution candidates exploit critic errors; on `Threading`, $\sigma_0=1.0$ reranking stalls (`26%–38%`, early `AUC 0.52–0.54`).
- **Resolution:** Lowering initial flow noise to $\sigma_0=0.25$ raises `Threading` single-sample `N=1` from `37.0% → 71.0%` at zero extra compute, and **RL-to-BC distillation** permanently internalizes high-reward trajectories without test-time search overhead.

---

### Case 5 — Catastrophic Forgetting in Multimodal BC → Online RL (`20-DoF Shadow Hand`)
- **Failure (`Gaussian BC → PPO`, [fig02](../assets/figures/fig02_isaaclab_locomotion_and_shadow_hand.svg)):** Fine-tuning a `14.45`-rotation multimodal BC policy with standard Gaussian PPO collapses early to `2.62` rotations and recovers only to **`7.64` standard / `2.77` 6-perturbation mean** (`61.6%` drop rate).
- **Recovery (`Flow BC → FPO-ASPO ε=0.01` + `value_loss_coef=1e-3`):** Eliminates value-loss gradient starvation and uses `ASPO`'s pullback as an anti-forgetting regularizer on the strong BC prior, winning all **7/7** regimes (**`16.18` standard / `7.53` perturbation mean — `2.72×` Gaussian PPO**).

---

## 2. Failure-to-Recovery Summary Matrix

| Failure Mode | Observed Drop | Diagnosed Root Cause | Verified Solution | Recovered Performance |
| :--- | :--- | :--- | :--- | :--- |
| Asymmetric bimanual lift (`5×` lid mass) | `76.5% → 6.0%` | Left-right hand desync (`PC2 = 14.3%`) & shallow grip | Online `FPO++` (+ visuo-tactile fusion) | **`66.0%`** (vision) / **`88.0%`** (visuo-tactile) |
| Third-person `24×24` camera occlusion | `99.5% → 14.0%` | Overfitting to clean third-person global features | Multi-view domain randomization (frozen ViT) | **`80.0%`** (`78.6%` 14-perturbation mean) |
| `100 ms` closed-loop communication delay | `99.5% → 58.0%` | 2-step stale prefix execution at chunk boundaries | Zero-training action-chunk prefix skip `[2:16]` | **`95%–98%`** (`86%–89%` w/ jitter + `15%` drop) |
| Compound occlusion + low-friction slip | `30.0%` (Vision RL) | Visual blindspot + `56%` near-slip frames destabilize Critic | Two-stream Tactile+Torque Critic & 72D Normal+Shear | **`84.0%`** (`67.1%`–`74.6%` 7-stress mean) |
| `Vanilla FPO` mid-training collapse (`Threading`) | `88.3% → 68.0%` | Per-action MSE ratio spikes & `4.4×` noisier gradients | Per-sample Modified Huber clipping (`FPO++`) | **`92.5%`** (`[0.88, 1.30]` bounded ratios) |
| High physical jerk & `H=8` closed-loop collapse | `89.0% → 11.0%` | Open-loop `H=16` RL lock-in & `1.164` action jerk | 300-trajectory RL-to-BC policy distillation | **`89.0%` @ `H=8`**, **`9.3×`↓ jerk**, **`76.7%` 2-step ODE** |
| `Gaussian BC → PPO` forgetting (`Shadow Hand`) | `14.45 → 7.64` (`2.77` OOD) | Unconstrained Gaussian updates destroy multimodal BC prior | `Flow BC → FPO-ASPO (ε=0.01)` + `v_coef=1e-3` | **`16.18` std / `7.53` 6-OOD** (**`2.72×`**) |
