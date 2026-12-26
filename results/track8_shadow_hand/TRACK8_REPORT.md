# Track 8 (Phase I) — Isaac Lab 20-DoF Shadow Hand: PPO vs. FPO++ (From-Scratch RL, Multimodal BC→RL & Zero-Shot OOD Robustness)

**Task:** `Isaac-Repose-Cube-Shadow-Direct-v0` (20 actuated DOFs / 24 hand joints / 157-D symmetric state, 60 Hz, 600-step horizon)  
**Hardware:** Single AutoDL RTX 4090 (24 GB), `4,096` parallel training envs (`65,536` steps/iter)  
**Repository Integrity:** Upstream `fpo-control/` remains **100% unmodified** (`git status -s` clean); all code lives under `extensions/track8_*.py` and `extensions/run_track8_*.sh`.

---

## 1. Fair Alignment & Hyperparameter Configuration
- **Shared across ALL Gaussian PPO and FPO++ runs:** Identical environment (`clip_actions = 1.0`), `num_envs = 4096`, `num_steps_per_env = 16`, symmetric MLP `[512, 512, 256, 128]` (ELU), `EmpiricalNormalization(157)`, `gamma = 0.99`, `lam = 0.95`, `num_mini_batches = 4`.
- **Part A (From-Scratch, 2,500 iters = `163.8M` env steps):**
  - `A1 (PPO s0/s1)`: Official `ShadowHandPPORunnerCfg` (`lr=5e-4, adaptive, desired_kl=0.016, clip=0.2, epochs=5, entropy=0.005`).
  - `A2/A3 (FPO++ ASPO / PPO)`: `clip_param=0.05`, `lr=1e-4 (fixed)`, `epochs=16`, `n_samples=16`, `sampling_steps=16`, `cfm_loss_reduction=sqrt`, `value_loss_coef=1.0`, `ema_decay=0.95`.
- **Part B (Multimodal BC→RL, 1,000 iters + 10-iter Critic Warmup = `65.5M` env steps):**
  - Dataset: `200,000` transitions (`100k` each from `A1 s0 model_750.pt` [`14.91` rot] and `A1 s1 model_750.pt` [`14.25` rot]; verified cross-seed multimodality `L2 = 3.707 ± 0.818`, `cos = 0.526`).
  - Offline BC (`B1 Gaussian NLL` vs `B2 Flow CFM + EMA 0.995`): `40,000` steps, `bs=1024`, `AdamW(lr=3e-4)` cosine schedule, exact shared `EmpiricalNormalization(157)`.
  - Online FT (`B3 PPO`, `B4 FPO-PPO ε=0.01`, `B5a FPO-ASPO ε=0.01`, `B5b FPO-ASPO ε=0.05`): Inherits exact BC `obs_normalizer`, runs 10-iter Critic-Only Warmup, and sets **`value_loss_coef = 1e-3`** + `modified_huber` CFM loss + `lr = 5e-5` to resolve Part A's shared-clipping critic starvation.

---

## 2. Part A — From-Scratch RL Results (`163.8M` Env Steps)
| Run | `it=500` | `it=750` | `it=1250` | `it=1750` | `it=2500` | Peak Consecutive Rotations (`drop`) | Clean Eval Nominal (Part C) | Wall Time / VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A1`: `shadow_ppo_scratch_s0`** | 6.90 | 11.21 | 16.15 | 19.08 | **21.35** | **21.35** (`19.1%`) | **25.71** | `56.5m / ~6G` |
| **`A1`: `shadow_ppo_scratch_s1`** | 6.08 | 10.85 | 16.89 | 19.41 | **21.63** | **21.63** (`19.1%`) | **26.00** | `55.0m / ~6G` |
| **`A2`: `shadow_fpo_aspo_scratch_s0`** | 0.23 | 2.22 | 8.29 | 0.00 ↓ | 0.00 ↓ | `9.20 @ it1342` (`25.4%`) | `12.44` *(it1250)* | `108.6m / 6.67G` |
| **`A3`: `shadow_fpo_ppo_scratch_s0`** | 1.58 | 5.55 | 11.56 | **14.00** | 0.00 ↓ | **`14.13 @ it1683`** (**`10.0%`**) | `16.25` *(it1750)* | `112.1m / 6.66G` |

- **Key Finding A1:** `FPO-PPO` (`14.13` peak, `10.0%` drop — half of PPO's drop rate!) strongly outperforms `FPO-ASPO` (`9.20` peak) from scratch, while `FPO-ASPO` suffers a catastrophic quadratic SPO blowup (`surr = 146,830`, `gnorm = 1.65e8` at `it=1750`).
- **Key Finding A2 (Root-Cause Diagnosis):** Because Shadow Hand's `reach_goal_bonus = +250` induces `v_loss ≈ 2,000–4,700`, `isaaclab_fpo`'s single shared `clip_grad_norm_(all_params, 1.0)` with `value_loss_coef = 1.0` allows Critic gradients (`~1,800`) to starve Actor gradients by ~2,000× and eventually destabilize both FPO curves. Setting `value_loss_coef = 1e-3` in Part B completely eliminates this bottleneck (`gnorm = 4.8–12.6`, `4.56 GB` VRAM).

**Figure:** [fig02_isaaclab_locomotion_and_shadow_hand.svg](../../assets/figures/fig02_isaaclab_locomotion_and_shadow_hand.svg)

---

## 3. Part B — Multimodal BC Pretraining & Online RL Fine-Tuning (`65.5M` Env Steps)
### 3.1 50-Iter Post-Update Diagnostic Pilot (Verifying Active `log_ratio` Regime)
| 50-Iter Pilot | Iter-0 Zero | End Zero | `pos_clip` | `spo_pb` | `g(A-)/g(A+)` | `cos(g+,g-)` | `logR_std` | `bc_drift` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pilot_B4 (PPO ε=0.01)` | 14.03 | 14.53 | 22.0% | 0.0% | **0.755** | +0.692 | 0.0172 | 1.532 |
| `pilot_B5a (ASPO ε=0.01)` | 14.03 | 14.31 | 15.7% | **18.2%** | **4.226 (5.6×↑)** | **+0.934** | 0.0133 | **0.663 (2.3×↓)** |
| `pilot_B5b (ASPO ε=0.05)` | 14.03 | **14.81** | 4.7% | 6.3% | 1.327 | +0.317 | 0.0271 | 2.447 |

### 3.2 Full 1,000-Iter BC→RL Showdown
| Run | Iter-0 BC (`drop`) | Early Min / Peak | **Final Eval (`zero/det`)** | **Final `drop`** | `bc_drift` | `pos_clip / spo_pb` | `g-/g+` / `cos` | `gnorm` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1_Gaussian_BC` | 14.45 (`18.9%`) | — | 14.45 *(stoch 13.75)* | 18.9% | 0.00 | — | — | — |
| `B2_Flow_BC` | 14.03 (`20.0%`) | — | 14.03 *(rand 13.98)* | 20.0% | 0.00 | — | — | — |
| **`B3_BC_to_PPO`** *(Gauss)* | 14.45 (`18.9%`) | **2.62 ↓** / 11.17 | **7.64** *(train 6.78)* | **61.6% ↑** | 3.06 | — | — | — |
| **`B4_BC_to_FPO_PPO (ε=0.01)`** | 14.03 (`20.0%`) | None / **16.03 ★** | **14.87** *(Part C 15.08)* | 20.4% | 11.28 | 32.4% / 0.0% | 1.74 / +0.22 | 5.67 |
| **`B5a_BC_to_FPO_ASPO (ε=0.01)`** | 14.03 (`20.0%`) | None / 15.62 | **15.91 ★** *(Part C 16.18)* | **16.9% ★** | **5.52** | 18.2% / 20.5% | **3.58 / +0.74** | **4.79** |
| **`B5b_BC_to_FPO_ASPO (ε=0.05)`** | 14.03 (`20.0%`) | None / 15.37 | **11.12** *(Part C 11.63)* | 24.8% | 11.75 | 10.9% / 14.4% | 3.90 / -0.03 | 12.60 |

- **Key Finding B1:** Standard Gaussian PPO (`B3`) suffers catastrophic BC forgetting (`14.45 → 2.62 → 7.64`, `61.6%` drop), whereas both tight-clip FPO++ arms (`B4` & `B5a`) exhibit **zero collapse** and surpass both multimodal teachers (`14.25 / 14.91`).
- **Key Finding B2 (ASPO Double-Edged Sword):** Our 3-way `B4 / B5a / B5b` decoupling reveals that while ASPO's $O(1/\epsilon)$ quadratic pinning hurts when *escaping* a weak/scratch prior (Track 1 `16%` BC, Track 6 & 8 Part A), it acts as an effective **anti-drift regularizer** when fine-tuning a *strong, balanced-advantage* BC prior (`B5a` halves `bc_drift = 5.52`, minimizes `gnorm = 4.79`, and wins `#1` final score `15.91`), whereas loosening to `B5b (ε=0.05)` causes late over-drift (`gnorm = 12.60`, dropping to `11.12`).

**Figure:** [fig02_isaaclab_locomotion_and_shadow_hand.svg](../../assets/figures/fig02_isaaclab_locomotion_and_shadow_hand.svg)

---

## 4. Part C — Zero-Shot OOD Physics Robustness (`2,048 envs × 1,200 steps`, `~280k` Episodes)
| Scenario | `A1 PPO s0` | `A1 PPO s1` | `A2 FPO-ASPO` | `A3 FPO-PPO` | `B1 GaussBC` | `B2 FlowBC` | `B3 BC→PPO` | `B4 FPO-PPO` | **`B5a FPO-ASPO`** | `B5b ASPO 0.05` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nominal` | 25.71 | **26.00** | 12.44 | 16.25 | 14.76 | 14.52 | 7.64 | 15.08 | **16.18 ★** | 11.63 |
| `heavy_cube_2.0x` | 19.77 | **20.26** | 9.74 | 11.53 | 11.72 | 11.14 | 4.81 | 9.36 | **12.08 ★** | 7.07 |
| `light_cube_0.5x` | 24.60 | **24.71** | 11.41 | 15.80 | 14.14 | 13.52 | 5.83 | 14.61 | **15.83 ★** | 10.72 |
| `low_friction_0.4x` | **14.83** | 14.43 | 7.10 | 6.91 | 8.02 | 7.60 | 2.83 | 6.60 | **8.45 ★** | 4.36 |
| `high_damping_2.0x` | 7.92 | **8.10** | 2.62 | 2.77 | 2.95 | 2.99 | 1.92 | 1.88 | **3.62 ★** | 0.98 |
| `action_delay_1step` | 5.27 | **5.28** | 2.87 | 3.21 | 3.25 | 2.97 | 0.75 | 3.13 | **3.53 ★** | 2.83 |
| `compound_ood` | 2.77 | **2.91** | 1.46 | 1.48 | 1.60 | 1.47 | 0.52 | 1.37 | **1.66 ★** | 1.35 |
| **Mean (6 OOD)** | 12.53 | **12.61** | 5.87 | 6.95 | 6.95 | 6.62 | 2.77 | 6.16 | **7.53 ★** | 4.55 |
| **Retention (`OOD/Nom`)** | **48.7%** | 48.5% | 47.2% | 42.8% | 47.1% | 45.6% | 36.3% | 40.8% | **46.5% ★** | 39.1% |

- **Key Finding C1:** `B5a (Flow BC → FPO-ASPO ε=0.01)` sweeps **7/7 regimes** among all Part B policies, beating `B3 Gaussian BC→PPO` by **`2.72×`** (`7.53` vs `2.77`) and standing as the **ONLY Part B RL policy that improves BOTH nominal (`14.52 → 16.18`) AND every single OOD physics regime (`6.62 → 7.53`, `+13.7%`)** over its BC initialization!
- *Engineering note:* Headless Omniverse Kit viewport video recording segfaulted in `omni.kit.widget.viewport` on AutoDL's display-free container; all 3 best checkpoints (`A1_PPO_s0_2500.pt`, `B4_BC_to_FPO_PPO_eps001.pt`, `B5a_BC_to_FPO_ASPO_eps001.pt`) are archived in `saved_policies/track8_shadow_hand/` for local rendering if desired.

**Figure:** [fig02_isaaclab_locomotion_and_shadow_hand.svg](../../assets/figures/fig02_isaaclab_locomotion_and_shadow_hand.svg)
