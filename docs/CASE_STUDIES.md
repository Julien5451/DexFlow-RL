# Success vs. Failure Case Comparisons & Failure Mode Taxonomy (`DexFlow-RL`)

A serious robotics RL project should showcase **not only where methods succeed, but exactly where and why policies fail—and which targeted intervention cures each failure mode**.

<p align="center">
  <img src="../assets/fig_success_vs_failure_grid.png" width="100%" alt="Success vs Failure Visual Keyframe Grid"/>
</p>

> **Watch the synchronized side-by-side comparison reel:** [`assets/success_vs_failure_comparison.mp4`](../assets/success_vs_failure_comparison.mp4) (`39s`, 1280×720) · **Full <1 min project showcase:** [`assets/demo_dexflow_rl.mp4`](../assets/demo_dexflow_rl.mp4) (`50s`, 1280×720).  
> **Extra stress-test clips (`assets/clips/`):** [`track2b_dr_occ24_pass.mp4`](../assets/clips/track2b_dr_occ24_pass.mp4) · [`track2b_lat100_raw.mp4`](../assets/clips/track2b_lat100_raw.mp4) vs. [`track2b_lat100_aligned.mp4`](../assets/clips/track2b_lat100_aligned.mp4) · Track 7 Occ+Slip: [`Arm A`](../assets/clips/track7_armA_occ_slip.mp4) / [`Arm B`](../assets/clips/track7_armB_occ_slip.mp4) / [`Arm C`](../assets/clips/track7_armC_occ_slip.mp4) / [`Arm D1`](../assets/clips/track7_armD1_occ_slip.mp4).

---

## 1. Visual & Physical Case Studies (With Exact Rollout Diagnostics)

### Case 1 — 24-DoF Bimanual Force Closure Under Nominal & `5.0×` Heavy Lid Mass (`TwoArmBoxCleanup`)
- **Failure (`Base Flow-BC @ H=8`):** Nominal SR `74%` (`68%` contact audit); under `5.0×` heavy lid mass (`Zero-DR`), SR collapses to **`6.0%`**.
  - *Visual signature (Row 1 above):* The right Inspire hand contacts and lifts prematurely (`19.24 N` approach collision force!) while the left hand lags behind—creating an **anti-phase `Right(−) vs. Left(+)` desynchronization** (`PC2 = 14.3%` of bimanual action variance) that tilts and drops the heavy wooden lid off the box rim.
  - *Contact physics:* Lift-phase both-hands contact is only `56.1%`, total normal force `115.3 N`, finger actuation torque `0.252 N·m`.
- **Success (`Online FPO++ 960k @ H=16`):** Nominal SR **`98.3%–100.0%`**; under `5.0×` heavy lid mass (**zero DR during training**), SR jumps **`+60.0%` to `66.0%`** (`0.5×` motor stiffness `14% → 88%`).
  - *Visual signature (Row 2 above):* Both wrists seat **`-6.1 cm` deeper** onto the lid flanks with **`34×` lower premature approach force** (`0.56 N`), then close synchronously (`PC2` crushed **`7.5×` to `1.9%`**) with **`1.95×` lift normal force (`224.6 N`)**, **`95.3%` both-hands contact**, and **`2.05×` finger torque (`0.515 N·m`)**.

---

### Case 2 — Visual Overfitting Under `24 px` Third-Person Occlusion (`TwoArmBoxCleanup`)
- **Failure (`Clean-Sim FPO++ 960k`):** Despite dominating physical perturbations, masking just an `8.2%` (`24×24` in `84×84`) center patch on `agentview` crashes clean-sim `FPO++` from **`98% → 14.0%` (`-84%`)**!
  - *Visual signature (Row 3 above):* Because clean-sim RL overfit tightly to uncluttered third-person `agentview` pixels, the hands misjudge lid alignment, hover/grasp air, and tip the lid sideways.
  - *Honest hard boundary:* Under **`100%` `agentview` camera blackout (`drop_agentview_full`)**, even Track 2B DR remains **`0%`** because both wrist cameras face outward/downward at `t=0` and cannot see the lid until initial approach—confirming a true **hardware observability limit** rather than an optimization flaw.
- **Verified Recoveries:**
  1. **Track 2B (15-Iter Multi-View DR, Frozen ViT):** `occlude_agentview_24px` surges **`14.0% → 80.0%` (`5.7×`, $z=8.7\sigma$)** while keeping **`98.0%`** clean nominal SR.
  2. **Track 7 & P0 Exp 1 / 3 (Asymmetric Privileged Tactile Critic & Hardware-Deployable Sensors):** Under **compound occlusion + heavy slip** (`24px` occ + `0.25×` friction + `2.5×` mass), SR rises from **`30.0%` (`Arm A Vision DR`) → `84.0%` (`Arm B`)** (`+54%`), with distilled students (`Arm D1 / D2`) retaining `92–96%` of Teacher stress SR while slashing Action Jerk **`4.2–6.8×`** ([Arm A](../assets/clips/track7_armA_occ_slip.mp4) / [Arm B](../assets/clips/track7_armB_occ_slip.mp4) / [Arm C](../assets/clips/track7_armC_occ_slip.mp4) / [Arm D1](../assets/clips/track7_armD1_occ_slip.mp4)). Follow-up **P0 Exp 1 (complete 3-seed core, `11,200` eps)** proves **strict monotonicity + super-additive complementarity (`B0 < BQ < BT << BTQ`)**: `BTQ_tactile_trq` surges to **`74.6% ±16.6%` (`+21.7%`)** All-7 & **`65.3% ±18.3%` (`+38.8%`)** 4-Occ (`best_balanced`; `latest`: **`75.0% ±16.6%` / `61.7% ±24.3%`**, Nom **`97.3% ±2.3%`**)—exceeding the sum of single-modality gains by **`+7.6%~+9.1%` (All-7)** and **`+20.8%~+22.5%` (4-Occ)**—while **`BTQ_clean30` (`p_clean=0.30`)** yields **`100.0%`** nominal on both ckpts. Meanwhile, **P0 Exp 3 (3-seed complete, `8,100` eps)** proves zero-privilege **`T3_normal_shear`** achieves `#1` `compound_occlude_slip` (**`82.7% ±7.6%`**) and best overall deployable robustness (Core `70.4%` / Sensor `76.3%`, surpassing `T5_oracle` `69.8%` while avoiding `T4`'s `64.0%` `30N`-saturation cliff).

---

### Case 3 — Sub-Millimeter Bimanual Needle Insertion (`TwoArmThreading`, `0 → 7.20M`)
- **Failure (`Base BC H=16` `16.0%` & `Vanilla FPO 7.20M` `68.0%`):**
  - *Base BC (`16%` Zero / `5%` Rand):* The right-hand needle consistently misses the tripod eyelet by a few millimeters and stalls until timeout.
  - *`Vanilla FPO` (Per-action MSE ratio):* Sprints ahead early (`73.0%` @ `2.40M`) via unclipped MSE ratios (`9.8×` heavier ratio std, `90.6%` clip saturation), then destabilizes and **regresses backwards (`68.0%` @ `7.20M`, `4×` noisier `gnorm=1.48`)**.
  - *`ASPO` (`ε=0.01`, `45.0%` @ `2.40M`):* Quadratic SPO penalty curvature $1/\epsilon = 100$ amplifies $g_-$ by `6.1×` under `max_grad_norm=1.0`, starving $A > 0$ updates (`-30%` BC drift despite `2.14×` larger pre-clip grad norm).
- **Success (`FPO++ 7.20M` + `Track 5C Distillation`):**
  - *Visual signature (Row 4 above):* Per-sample Modified Huber (`FPO++`) climbs monotonically (`gnorm ≈ 0.35`) to **`92.5% ±1.9%` Zero / `52.5%` Rand** (`+24.5%` vs Vanilla FPO, $z=6.4\sigma$).
  - *Closed-Loop `H=8` Failure → Distillation Breakthrough:* Forcing `FPO++` Teacher to replan at `H=8` collapses it to **`11% Zero / 4% Rand`** (Horizon Lock-In), whereas Track 5C Audit-Clean distillation (`Student_FPOInit_FrozenViT`, `56s` training) surges to **`89.0% Zero / 58.0% Rand @ H=8`** with **`9.3×` lower action jerk**!

---

### Case 4 — Test-Time Value Overoptimization & Low-Temperature Rescue (Track 3A & 3B)
- **Failure 1 (Goodhart's Law Cliff, Track 3A):** `Single_MSE_Q` lifts `BoxCleanup` Base BC from `41.2% (N=1)` to **`72.5% (N=32)`**, then **crashes to `51.2%` at `N=64`** because extreme candidate selection exploits critic approximation errors.
- **Failure 2 (1-Step Sparse IQL Attenuation, Track 3A Audit-Clean):** Even after fixing `.eval()` targets + Clipped Double-Q (`M=2`), IQL (`26.2% → 46.2%` @ `N=16`) suffers `2.3×` Bellman attenuation over 43-chunk sparse-reward horizons vs direct MC (`72.5%`).
- **Success (Low-Temperature Proposal + Full-Data LCB, Track 3B):** On `TwoArmThreading`, shrinking flow noise $\sigma: 1.0 \to 0.25$ raises `N=1` from `37% → 71%`, and adding non-bootstrapped `K=5 LCB (β=0.25, N=32)` reaches **`74.0%`** (`+2.5 ms`, `LCB > Mean` in `5/5` matched configs).

---

### Case 5 — Catastrophic Forgetting in Generative BC→RL (`Track 8: 20-DoF Shadow Hand`)
- **Failure (`B3: Gaussian BC → PPO`):** Starting from a strong `14.45`-rotation multimodal BC policy, standard Gaussian PPO immediately collapses to **`2.62` rotations** early and recovers only to **`7.64` nominal / `2.77` 6-OOD** (`61.6%` drop rate!). Loosening ASPO to `B5b (ε=0.05)` also over-drifts late (`11.63` nominal / `4.55` 6-OOD).
- **Success (`B5a: Flow BC → FPO-ASPO ε=0.01`):** Zero collapse; sweeps **7/7** Part B regimes (**`16.18` nominal / `7.53` 6-OOD**, **`2.72×`** Gaussian BC→PPO, **`16.9%` drop**)—standing as the **only** Part B RL policy that improves *both* nominal (`14.52→16.18`) and every single OOD physics regime (`6.62→7.53`, `+13.7%`) over its BC prior!

---

## 2. Master Failure-to-Recovery Summary Matrix

| Failure Mode Observed | Quantitative Drop | Root Cause Diagnosed | Verified Cure / Mitigation | Recovered Metric |
| :--- | :--- | :--- | :--- | :--- |
| Asymmetric bimanual lift (`Base BC`, `5×` mass) | `74% → 6%` | Anti-phase `R−L` hand desync (`PC2=14.3%`) + weak closure (`0.25 Nm`) | Online `FPO++` (`H=16`) | **`66%`** (`0` DR) / **`96%`** (DR) |
| Clean-sim `FPO++` under `24px` `agentview` occ | `98% → 14%` | Overfitting to uncluttered 3rd-person pixels | Track 2B 15-iter Multi-View DR (frozen ViT) | **`80.0%`** (`98%` nom) |
| `FPO++` under `100 ms` closed-loop delay | `98% → 58%` | Chunk-boundary phase lag (`δ=2` stale actions) | Zero-Training Latency Alignment `[2:16]` *(P0 Exp 2 confirms `+27.4%/+29.0%` phase gain vs `-2.6%/-9.6%` pure freq across 6,000 eps)* | **`95%–98%`** (`100ms`); **`86%–89%`** (jitter+framedrop) |
| Compound `24px` occ + `0.25×` fric + `2.5×` mass | `26%` (`Nom`) / `30%` (`VisDR`) | Visual occlusion + slip destabilize visual-only Critic | Track 7 `Arm B` + P0 Exp 1 `BTQ` (3-seed super-additive) & `BTQ_clean30` + P0 Exp 3 `T3_normal_shear` (3-seed) | **`74.6%/75.0%`** `BTQ` All-7 (`65.3%` 4-Occ) / **`100%`** `BTQ_clean30` nom / **`82.7%`** `T3` occ+slip |
| `FPO++` forced to short horizon `H=8` (`Threading`) | `92.5% → 11%` | Execution-Horizon Lock-In (`H=16` RL training) | Track 5C Audit-Clean RL→BC Distillation (`56s`) | **`89.0%` Zero / `58.0%` Rand** (`9.3×↓` jerk) |
| `Vanilla FPO` late collapse (`Threading 7.2M`) | `88.3% → 68.0%` | Unclipped per-action MSE ratio tail (`9.8×` std) | Per-sample Modified Huber (`FPO++`) | **`92.5%`** (`+24.5%`, $z=6.4\sigma$) |
| `ASPO ε=0.01` stalling on weak/scratch priors | `Go2 -76%`; `Threading -5.5%` | Quadratic SPO $O(1/\epsilon)$ pinning & `6.1×` $g_-$ starvation | Use `FPO-PPO` from scratch / weak BC; reserve tight `ASPO` for strong BC priors | `Go2 PPO 2.71× ASPO`; `Shadow B5a 16.18` |
| `Gaussian BC → PPO` collapse (`Shadow Hand`) | `14.45 → 2.62 → 7.64` | Unconstrained Gaussian trust-region destroys multimodal BC | `Flow BC → FPO-ASPO (ε=0.01)` + `value_loss_coef=1e-3` | **`16.18` nom / `7.53` 6-OOD** (`2.72×`) |
