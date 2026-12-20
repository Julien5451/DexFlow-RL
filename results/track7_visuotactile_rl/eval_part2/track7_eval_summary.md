# Track 7 (Phase H) — Unified 5-Arm Visuo-Tactile & Cross-Modal Distillation Evaluation

| Scenario | Nominal_FPO++_960k | ArmA_VisionDR | ArmB_AsymCritic | ArmC_VisuoTactile | ArmC_TactileBlackout | ArmD1_VisionStudent_H16 | ArmD1_VisionStudent_H8 | ArmD2_TorqueStudent_H16 | ArmD2_TorqueStudent_H8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `low_friction_0.2x` | 98.0% | 94.0% | 98.0% | 60.0% | 78.0% | 38.0% | 70.0% | 54.0% | 54.0% |
| `slip_heavy_f0.2_m3.0` | 88.0% | 100.0% | 90.0% | 72.0% | 90.0% | 78.0% | 80.0% | 66.0% | 54.0% |
| `compound_occlude_slip` | 28.0% | 68.0% | 74.0% | 56.0% | 76.0% | 72.0% | 56.0% | 80.0% | 48.0% |
| `sensor_noise_drift_delay_slip` | 26.0% | 66.0% | 82.0% | 70.0% | 82.0% | 86.0% | 52.0% | 74.0% | 46.0% |

## Headline Derived Metrics (Mean Across 7 Stress Scenarios)
- `Nominal_FPO++_960k`: **60.0%** mean stress SR
- `ArmA_VisionDR`: **82.0%** mean stress SR
- `ArmB_AsymCritic`: **86.0%** mean stress SR
- `ArmC_VisuoTactile`: **64.5%** mean stress SR
- `ArmC_TactileBlackout`: **81.5%** mean stress SR
- `ArmD1_VisionStudent_H16`: **68.5%** mean stress SR
- `ArmD1_VisionStudent_H8`: **64.5%** mean stress SR
- `ArmD2_TorqueStudent_H16`: **68.5%** mean stress SR
- `ArmD2_TorqueStudent_H8`: **50.5%** mean stress SR
- **Tactile Causal Drop (`Arm C - Arm C_Blackout`)**: **`-17.0%`**
- **Exploration Breakthrough (`Arm D1 H16 - Arm A`)**: **`-13.5%`**
- **Sensor Downgrade Retention Ratio (`Arm D2 H16 / Arm C`)**: **`106.2%`**
- **Sensor Downgrade Retention Ratio (`Arm D2 H8 / Arm C`)**: **`78.3%`**
