# Track 7 (Phase H) Audit-Clean — Complete 8-Scenario × 9-Policy Merged Evaluation (72 Cells, 3,600 Episodes)

## 1. Success Rate Matrix (50 episodes/cell, independent evaluations, unpaired initial states)
| Scenario | Nominal_FPO++_960k | ArmA_VisionDR | ArmB_AsymCritic | ArmC_VisuoTactile | ArmC_TactileBlackout | ArmD1_VisionStudent_H16 | ArmD1_VisionStudent_H8 | ArmD2_TorqueStudent_H16 | ArmD2_TorqueStudent_H8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nominal` | 96.0% | 100.0% | 74.0% | 80.0% | 78.0% | 78.0% | 92.0% | 58.0% | 80.0% |
| `occlude_agentview_24px` | 22.0% | 14.0% | 36.0% | 20.0% | 6.0% | 2.0% | 4.0% | 2.0% | 2.0% |
| `occlude_wrist0_24px` | 30.0% | 44.0% | 20.0% | 34.0% | 30.0% | 38.0% | 26.0% | 28.0% | 8.0% |
| `high_mass_5.0x` | 58.0% | 96.0% | 66.0% | 88.0% | 90.0% | 68.0% | 76.0% | 50.0% | 54.0% |
| `low_friction_0.2x` | 100.0% | 100.0% | 92.0% | 76.0% | 74.0% | 90.0% | 96.0% | 90.0% | 94.0% |
| `slip_heavy_f0.2_m3.0` | 90.0% | 96.0% | 94.0% | 94.0% | 76.0% | 94.0% | 96.0% | 94.0% | 96.0% |
| `compound_occlude_slip` | 26.0% | 30.0% | 84.0% | 80.0% | 82.0% | 72.0% | 66.0% | 74.0% | 66.0% |
| `sensor_noise_drift_delay_slip` | 24.0% | 48.0% | 78.0% | 68.0% | 82.0% | 78.0% | 64.0% | 84.0% | 56.0% |
| **Mean (All 7 Stress)** | **50.0%** | **61.1%** | **67.1%** | **65.7%** | **62.9%** | **63.1%** | **61.1%** | **60.3%** | **53.7%** |
| **Mean (6 In-Dist Stress, excl. 5x mass)** | **48.7%** | **55.3%** | **67.3%** | **62.0%** | **58.3%** | **62.3%** | **58.7%** | **62.0%** | **53.7%** |
| **Mean (4 Occlusion/Compound Stress)** | **25.5%** | **34.0%** | **54.5%** | **50.5%** | **50.0%** | **47.5%** | **40.0%** | **47.0%** | **33.0%** |
| **Mean (3 Pure-Physics Stress)** | **82.7%** | **97.3%** | **84.0%** | **86.0%** | **80.0%** | **84.0%** | **89.3%** | **78.0%** | **81.3%** |
| **Mean (All 8 Scenarios)** | **55.8%** | **66.0%** | **68.0%** | **67.5%** | **64.8%** | **65.0%** | **65.0%** | **60.0%** | **57.0%** |

## 2. Contact Dynamics & Action Smoothness (Mean Across 7 Stress Scenarios)
| Policy | Nominal SR | 7-Stress SR | 6-InDist SR | 4-Occ/Comp SR | 3-Phys SR | Action Jerk | Lift $f_n$ (N) | Both-Hands (%) | Force Sym | Slip Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Nominal_FPO++_960k` | 96.0% | 50.0% | 48.7% | 25.5% | 82.7% | 0.879 | 125.2 | 54.1% | 0.405 | 0.897 |
| `ArmA_VisionDR` | 100.0% | 61.1% | 55.3% | 34.0% | 97.3% | 1.774 | 151.1 | 62.0% | 0.525 | 0.908 |
| `ArmB_AsymCritic` | 74.0% | 67.1% | 67.3% | 54.5% | 84.0% | 1.090 | 175.2 | 65.3% | 0.517 | 0.897 |
| `ArmC_VisuoTactile` | 80.0% | 65.7% | 62.0% | 50.5% | 86.0% | 0.937 | 163.6 | 67.8% | 0.532 | 0.897 |
| `ArmC_TactileBlackout` | 78.0% | 62.9% | 58.3% | 50.0% | 80.0% | 0.953 | 163.3 | 67.9% | 0.544 | 0.886 |
| `ArmD1_VisionStudent_H16` | 78.0% | 63.1% | 62.3% | 47.5% | 84.0% | 0.261 | 162.2 | 67.4% | 0.519 | 0.888 |
| `ArmD1_VisionStudent_H8` | 92.0% | 61.1% | 58.7% | 40.0% | 89.3% | 0.545 | 167.3 | 69.1% | 0.558 | 0.876 |
| `ArmD2_TorqueStudent_H16` | 58.0% | 60.3% | 62.0% | 47.0% | 78.0% | 0.420 | 158.3 | 66.3% | 0.507 | 0.891 |
| `ArmD2_TorqueStudent_H8` | 80.0% | 53.7% | 53.7% | 33.0% | 81.3% | 0.606 | 152.4 | 65.0% | 0.512 | 0.875 |

## 3. Key Derived Scientific Metrics (Audit-Clean)
- **Asymmetric Privileged Tactile Critic Gain (`Arm B - Arm A`)**: All-7 = `+6.0%` (67.1% vs 61.1%), 4-Occ/Comp = `+20.5%` (54.5% vs 34.0%)
- **Full Visuo-Tactile Gain (`Arm C - Arm A`)**: All-7 = `+4.6%` (65.7% vs 61.1%), 4-Occ/Comp = `+16.5%` (50.5% vs 34.0%)
- **True Bias-Free Tactile Causal Delta (`Arm C - Arm C_Blackout`)**: All-7 = `+2.9%` (65.7% vs 62.9%), 4-Occ/Comp = `+0.5%` (50.5% vs 50.0%), 3-Phys = `+6.0%` (86.0% vs 80.0%)
- **Exploration Breakthrough (`Arm D1 H16 / H8 - Arm A`)**: All-7 `H16`: `+2.0%`, `H8`: `+0.0%`; 4-Occ/Comp `H16`: `+13.5%`, `H8`: `+6.0%`
- **Sensor Downgrade Retention (`Arm D2 H16 / Arm C`)**: All-7 = `91.7%`, 4-Occ/Comp = `93.1%`
- **Vision Student Retention (`Arm D1 H16 / Arm C`)**: All-7 = `96.1%`, 4-Occ/Comp = `94.1%`
- **Action Jerk Reduction (`Arm D1 H16` vs `Arm C` / `Arm A`)**: `0.261` vs `0.937` (**3.59x** smoother) and vs `1.774` (**6.80x** smoother)
