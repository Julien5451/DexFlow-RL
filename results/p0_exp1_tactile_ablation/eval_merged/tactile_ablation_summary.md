# P0 Experiment 1 — Independent Tactile vs. Joint-Torque Critic Ablation (Fixed TwoStreamTactileCritic)

## Checkpoint Selection: `best_balanced`

| Arm (Seeds) | `nominal` | `occ_agentview` | `occ_wrist0` | `5x_mass` | `0.2x_fric` | `slip_heavy` | `occ+slip` | `noise+slip` | **All-7 Stress** | **4-Occ/Comp** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_vis_only` (n=1) | 96.0% | 4.0% | 44.0% | 86.0% | 100.0% | 100.0% | 42.0% | 24.0% | **57.1%** | **28.5%** |
| `BT_tactile_only` (n=1) | 98.0% | 14.0% | 20.0% | 74.0% | 100.0% | 96.0% | 22.0% | 24.0% | **50.0%** | **20.0%** |
| `BQ_torque_only` (n=1) | 94.0% | 10.0% | 14.0% | 76.0% | 96.0% | 98.0% | 10.0% | 10.0% | **44.9%** | **11.0%** |
| `BTQ_tactile_trq` (n=1) | 86.0% | 52.0% | 72.0% | 90.0% | 96.0% | 100.0% | 58.0% | 72.0% | **77.1%** | **63.5%** |
| `B_shuffle` (n=1) | 88.0% | 10.0% | 56.0% | 96.0% | 100.0% | 100.0% | 46.0% | 44.0% | **64.6%** | **39.0%** |
| `BTQ_clean30` (n=1) | 100.0% | 58.0% | 72.0% | 80.0% | 100.0% | 88.0% | 58.0% | 54.0% | **72.9%** | **60.5%** |

### Causal Decomposition (All-7 Stress Mean vs. `B0_vis_only`)
- **Pure Tactile Gain (`BT - B0`)**: `-7.1%` (50.0% vs 57.1%; nominal `98.0%`)
- **Pure Torque Gain (`BQ - B0`)**: `-12.3%` (44.9% vs 57.1%; nominal `94.0%`)
- **Combined Tactile+Torque (`BTQ - B0`)**: `+20.0%` (77.1% vs 57.1%; nominal `86.0%`)
- **Shuffle Capacity/Noise Control (`Shuffle - B0`)**: `+7.4%` (64.6% vs 57.1%; nominal `88.0%`)
- **Nominal-Anchor Cure (`BTQ_clean30 - B0`)**: `+15.7%` (72.9% vs 57.1%; nominal `100.0%`)

## Checkpoint Selection: `latest`

| Arm (Seeds) | `nominal` | `occ_agentview` | `occ_wrist0` | `5x_mass` | `0.2x_fric` | `slip_heavy` | `occ+slip` | `noise+slip` | **All-7 Stress** | **4-Occ/Comp** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_vis_only` (n=1) | 98.0% | 12.0% | 72.0% | 76.0% | 100.0% | 98.0% | 36.0% | 52.0% | **63.7%** | **43.0%** |
| `BT_tactile_only` (n=1) | 98.0% | 10.0% | 24.0% | 80.0% | 100.0% | 100.0% | 20.0% | 26.0% | **51.4%** | **20.0%** |
| `BQ_torque_only` (n=1) | 100.0% | 2.0% | 22.0% | 90.0% | 100.0% | 100.0% | 6.0% | 6.0% | **46.6%** | **9.0%** |
| `BTQ_tactile_trq` (n=1) | 96.0% | 42.0% | 80.0% | 96.0% | 100.0% | 100.0% | 70.0% | 72.0% | **80.0%** | **66.0%** |
| `B_shuffle` (n=1) | 92.0% | 14.0% | 46.0% | 98.0% | 98.0% | 96.0% | 54.0% | 60.0% | **66.6%** | **43.5%** |
| `BTQ_clean30` (n=1) | 100.0% | 58.0% | 70.0% | 80.0% | 92.0% | 98.0% | 56.0% | 50.0% | **72.0%** | **58.5%** |

### Causal Decomposition (All-7 Stress Mean vs. `B0_vis_only`)
- **Pure Tactile Gain (`BT - B0`)**: `-12.3%` (51.4% vs 63.7%; nominal `98.0%`)
- **Pure Torque Gain (`BQ - B0`)**: `-17.1%` (46.6% vs 63.7%; nominal `100.0%`)
- **Combined Tactile+Torque (`BTQ - B0`)**: `+16.3%` (80.0% vs 63.7%; nominal `96.0%`)
- **Shuffle Capacity/Noise Control (`Shuffle - B0`)**: `+2.9%` (66.6% vs 63.7%; nominal `92.0%`)
- **Nominal-Anchor Cure (`BTQ_clean30 - B0`)**: `+8.3%` (72.0% vs 63.7%; nominal `100.0%`)

