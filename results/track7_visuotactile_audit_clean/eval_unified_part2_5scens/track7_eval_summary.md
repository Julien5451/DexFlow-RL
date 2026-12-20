# Track 7 (Phase H) — Unified 5-Arm Visuo-Tactile & Cross-Modal Distillation Evaluation

| Scenario | Nominal_FPO++_960k | ArmA_VisionDR | ArmB_AsymCritic | ArmC_VisuoTactile | ArmC_TactileBlackout | ArmD1_VisionStudent_H16 | ArmD1_VisionStudent_H8 | ArmD2_TorqueStudent_H16 | ArmD2_TorqueStudent_H8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `high_mass_5.0x` | 58.0% | 96.0% | 66.0% | 88.0% | 90.0% | 68.0% | 76.0% | 50.0% | 54.0% |
| `low_friction_0.2x` | 100.0% | 100.0% | 92.0% | 76.0% | 74.0% | 90.0% | 96.0% | 90.0% | 94.0% |
| `slip_heavy_f0.2_m3.0` | 90.0% | 96.0% | 94.0% | 94.0% | 76.0% | 94.0% | 96.0% | 94.0% | 96.0% |
| `compound_occlude_slip` | 26.0% | 30.0% | 84.0% | 80.0% | 82.0% | 72.0% | 66.0% | 74.0% | 66.0% |
| `sensor_noise_drift_delay_slip` | 24.0% | 48.0% | 78.0% | 68.0% | 82.0% | 78.0% | 64.0% | 84.0% | 56.0% |

## Headline Derived Metrics (Mean Across 7 Stress Scenarios)
- `Nominal_FPO++_960k`: **59.6%** mean stress SR
- `ArmA_VisionDR`: **74.0%** mean stress SR
- `ArmB_AsymCritic`: **82.8%** mean stress SR
- `ArmC_VisuoTactile`: **81.2%** mean stress SR
- `ArmC_TactileBlackout`: **80.8%** mean stress SR
- `ArmD1_VisionStudent_H16`: **80.4%** mean stress SR
- `ArmD1_VisionStudent_H8`: **79.6%** mean stress SR
- `ArmD2_TorqueStudent_H16`: **78.4%** mean stress SR
- `ArmD2_TorqueStudent_H8`: **73.2%** mean stress SR
- **Tactile Causal Drop (`Arm C - Arm C_Blackout`)**: **`+0.4%`**
- **Exploration Breakthrough (`Arm D1 H16 - Arm A`)**: **`+6.4%`**
- **Sensor Downgrade Retention Ratio (`Arm D2 H16 / Arm C`)**: **`96.6%`**
- **Sensor Downgrade Retention Ratio (`Arm D2 H8 / Arm C`)**: **`90.1%`**
