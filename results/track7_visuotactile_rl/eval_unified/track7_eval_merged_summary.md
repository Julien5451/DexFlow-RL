# Track 7 (Phase H) — Complete 8-Scenario × 9-Policy Merged Evaluation (72 Cells, 3,600 Episodes, v1)

> **Audit Note (2026-12-18):** This table archives the **v1** Step 3 evaluation prior to Round-2 remediation. Upstream `dexmg_env.py` ignores `seed`, so cells are **independent evaluations (unpaired initial states)**. Step 3 v1 is also subject to 5 confirmed implementation confounders (noisy critic obs, `flag==0` noise/bias leakage, `tac_proj_{0,1}.bias` in blackout, `10×/30×` LR without critic warmup & off-by-one `chunk_done`, and `EMAModel` `decay=0.9999` in Arm D); see `FINAL_REPORT.md` §8.3. Clean rerun queued via `extensions/run_audit_rerun_track7.sh` -> `track7_visuotactile_audit_clean/`.

## 1. Success Rate Matrix (50 episodes/cell, independent evaluations, unpaired initial states)
| Scenario | Nominal_FPO++_960k | ArmA_VisionDR | ArmB_AsymCritic | ArmC_VisuoTactile | ArmC_TactileBlackout | ArmD1_VisionStudent_H16 | ArmD1_VisionStudent_H8 | ArmD2_TorqueStudent_H16 | ArmD2_TorqueStudent_H8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nominal` | 100.0% | 94.0% | 86.0% | 94.0% | 92.0% | 52.0% | 44.0% | 66.0% | 28.0% |
| `occlude_agentview_24px` | 22.0% | 24.0% | 46.0% | 54.0% | 54.0% | 28.0% | 14.0% | 10.0% | 4.0% |
| `occlude_wrist0_24px` | 22.0% | 44.0% | 60.0% | 56.0% | 84.0% | 96.0% | 88.0% | 78.0% | 76.0% |
| `high_mass_5.0x` | 70.0% | 72.0% | 44.0% | 4.0% | 10.0% | 12.0% | 36.0% | 24.0% | 12.0% |
| `low_friction_0.2x` | 98.0% | 94.0% | 98.0% | 60.0% | 78.0% | 38.0% | 70.0% | 54.0% | 54.0% |
| `slip_heavy_f0.2_m3.0` | 88.0% | 100.0% | 90.0% | 72.0% | 90.0% | 78.0% | 80.0% | 66.0% | 54.0% |
| `compound_occlude_slip` | 28.0% | 68.0% | 74.0% | 56.0% | 76.0% | 72.0% | 56.0% | 80.0% | 48.0% |
| `sensor_noise_drift_delay_slip` | 26.0% | 66.0% | 82.0% | 70.0% | 82.0% | 86.0% | 52.0% | 74.0% | 46.0% |
| **Mean (All 7 Stress)** | **50.6%** | **66.9%** | **70.6%** | **53.1%** | **67.7%** | **58.6%** | **56.6%** | **55.1%** | **42.0%** |
| **Mean (6 In-Dist Stress, excl. 5x mass)** | **47.3%** | **66.0%** | **75.0%** | **61.3%** | **77.3%** | **66.3%** | **60.0%** | **60.3%** | **47.0%** |
| **Mean (4 Occlusion/Compound Stress)** | **24.5%** | **50.5%** | **65.5%** | **59.0%** | **74.0%** | **70.5%** | **52.5%** | **60.5%** | **43.5%** |
| **Mean (All 8 Scenarios)** | **56.8%** | **70.2%** | **72.5%** | **58.2%** | **70.8%** | **57.8%** | **55.0%** | **56.5%** | **40.2%** |

## 2. Contact Dynamics & Action Smoothness (Mean Across 7 Stress Scenarios)
| Policy | Nominal SR | 7-Stress SR | 6-InDist SR | 4-Occ/Comp SR | Action Jerk | Lift $f_n$ (N) | Both-Hands (%) | Force Sym | Slip Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Nominal_FPO++_960k` | 100.0% | 50.6% | 47.3% | 24.5% | 0.894 | 127.0 | 54.1% | 0.406 | 0.898 |
| `ArmA_VisionDR` | 94.0% | 66.9% | 66.0% | 50.5% | 1.438 | 147.5 | 77.3% | 0.604 | 0.902 |
| `ArmB_AsymCritic` | 86.0% | 70.6% | 75.0% | 65.5% | 1.249 | 160.2 | 71.4% | 0.530 | 0.902 |
| `ArmC_VisuoTactile` | 94.0% | 53.1% | 61.3% | 59.0% | 1.477 | 107.7 | 53.0% | 0.423 | 0.906 |
| `ArmC_TactileBlackout` | 92.0% | 67.7% | 77.3% | 74.0% | 1.295 | 133.2 | 68.0% | 0.539 | 0.902 |
| `ArmD1_VisionStudent_H16` | 52.0% | 58.6% | 66.3% | 70.5% | 0.266 | 107.9 | 56.7% | 0.455 | 0.896 |
| `ArmD1_VisionStudent_H8` | 44.0% | 56.6% | 60.0% | 52.5% | 0.324 | 120.2 | 53.9% | 0.420 | 0.888 |
| `ArmD2_TorqueStudent_H16` | 66.0% | 55.1% | 60.3% | 60.5% | 0.450 | 112.5 | 55.1% | 0.430 | 0.905 |
| `ArmD2_TorqueStudent_H8` | 28.0% | 42.0% | 47.0% | 43.5% | 0.480 | 107.4 | 46.4% | 0.367 | 0.894 |

## 3. Key Derived Scientific Metrics
- **Asymmetric Privileged Tactile Critic Gain (`Arm B - Arm A`)**: **`+3.7%`** (All 7 Stress: `70.6%` vs `66.9%`), **`+9.0%`** (6 In-Dist Stress: `75.0%` vs `66.0%`), **`+15.0%`** (4 Occlusion/Compound: `65.5%` vs `50.5%`).
- **Tactile Causal Delta (`Arm C - Arm C_Blackout`)**: **`-14.6%`** (All 7 Stress: `53.1%` vs `67.7%`), **`-16.0%`** (6 In-Dist Stress: `61.3%` vs `77.3%`).
- **Exploration Breakthrough (`Arm D1 H16 - Arm A`)**: **`+20.0%`** on 4 Occlusion/Compound Stress (`70.5%` vs `50.5%`; peak **`+52.0%`** on `occlude_wrist0_24px` and **`+20.0%`** on `sensor_noise_drift_delay_slip`), **`-8.3%`** across All 7 Stress (`58.6%` vs `66.9%`).
- **Sensor Downgrade Retention Ratio (`Arm D2 H16 / Arm C`)**: **`103.8%`** (All 7 Stress), **`98.4%`** (6 In-Dist Stress), **`102.5%`** (4 Occlusion/Compound; hits **`80.0%` #1 overall** on `compound_occlude_slip`!).
- **Vision-Only Student Retention (`Arm D1 H16 / Arm C`)**: **`110.2%`** (All 7 Stress), **`119.5%`** (4 Occlusion/Compound; hits **`96.0%` #1** on `occlude_wrist0_24px` and **`86.0%` #1** on `sensor_noise_drift_delay_slip`!).
- **Action Jerk Reduction (`Arm D1 H16` vs `Arm A` / `Arm C`)**: `0.266` vs `1.438` (**`5.40x`** smoother) and vs `1.477` (**`5.55x`** smoother).
