# Track 2B — Sim2Real Robustness, Motor/Latency/Noise & Multi-View Occlusion Results (`TwoArmBoxCleanup`)

All evaluations use deterministic **`zero_sampling=True`** at each policy's native execution horizon.

| Policy | `H` | Condition | Align Shift | Episodes | Success Rate (%) | SE (%) | Retention (`SR/SR_nom`) | Delta vs Nom | Avg Len | FPS |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sim2Real_FPO++_latest | 16 | `nominal` | 0 | 50 | **98.0%** | ±2.0% | 100.0% | +0.0% | 199.7 | 73.3 |
| Sim2Real_FPO++_best | 16 | `nominal` | 0 | 50 | **100.0%** | ±0.0% | 100.0% | +0.0% | 194.1 | 79.1 |
| Sim2Real_FPO++_latest | 16 | `low_friction_0.2x` | 0 | 50 | **100.0%** | ±0.0% | 102.0% | +2.0% | 182.6 | 69.0 |
| Sim2Real_FPO++_best | 16 | `low_friction_0.2x` | 0 | 50 | **100.0%** | ±0.0% | 100.0% | +0.0% | 182.6 | 79.1 |
| Sim2Real_FPO++_latest | 16 | `high_mass_5.0x` | 0 | 50 | **70.0%** | ±6.5% | 71.4% | -28.0% | 272.9 | 92.3 |
| Sim2Real_FPO++_best | 16 | `high_mass_5.0x` | 0 | 50 | **86.0%** | ±4.9% | 86.0% | -14.0% | 231.4 | 86.1 |
| Sim2Real_FPO++_latest | 16 | `motor_kp_0.5x` | 0 | 50 | **88.0%** | ±4.6% | 89.8% | -10.0% | 259.1 | 75.4 |
| Sim2Real_FPO++_best | 16 | `motor_kp_0.5x` | 0 | 50 | **94.0%** | ±3.4% | 94.0% | -6.0% | 250.5 | 77.9 |
| Sim2Real_FPO++_latest | 16 | `motor_kp_1.3x` | 0 | 50 | **100.0%** | ±0.0% | 102.0% | +2.0% | 183.8 | 73.7 |
| Sim2Real_FPO++_best | 16 | `motor_kp_1.3x` | 0 | 50 | **100.0%** | ±0.0% | 100.0% | +0.0% | 188.1 | 70.4 |
| Sim2Real_FPO++_latest | 16 | `motor_lag_a0.5` | 0 | 50 | **90.0%** | ±4.2% | 91.8% | -8.0% | 251.5 | 77.9 |
| Sim2Real_FPO++_best | 16 | `motor_lag_a0.5` | 0 | 50 | **84.0%** | ±5.2% | 84.0% | -16.0% | 243.1 | 74.3 |
| Sim2Real_FPO++_latest | 16 | `latency_50ms_raw` | 0 | 50 | **86.0%** | ±4.9% | 87.8% | -12.0% | 252.5 | 77.1 |
| Sim2Real_FPO++_best | 16 | `latency_50ms_raw` | 0 | 50 | **86.0%** | ±4.9% | 86.0% | -14.0% | 232.1 | 73.9 |
| Sim2Real_FPO++_latest | 16 | `latency_50ms_aligned` | 1 | 50 | **98.0%** | ±2.0% | 100.0% | +0.0% | 197.5 | 68.2 |
| Sim2Real_FPO++_best | 16 | `latency_50ms_aligned` | 1 | 50 | **100.0%** | ±0.0% | 100.0% | +0.0% | 194.9 | 70.6 |
| Sim2Real_FPO++_latest | 16 | `latency_100ms_raw` | 0 | 50 | **62.0%** | ±6.9% | 63.3% | -36.0% | 295.9 | 88.5 |
| Sim2Real_FPO++_best | 16 | `latency_100ms_raw` | 0 | 50 | **60.0%** | ±6.9% | 60.0% | -40.0% | 295.3 | 105.0 |
| Sim2Real_FPO++_latest | 16 | `latency_100ms_aligned` | 2 | 50 | **96.0%** | ±2.8% | 98.0% | -2.0% | 206.3 | 63.8 |
| Sim2Real_FPO++_best | 16 | `latency_100ms_aligned` | 2 | 50 | **94.0%** | ±3.4% | 94.0% | -6.0% | 202.2 | 76.6 |
| Sim2Real_FPO++_latest | 16 | `proprio_noise_bias` | 0 | 50 | **98.0%** | ±2.0% | 100.0% | +0.0% | 199.3 | 68.5 |
| Sim2Real_FPO++_best | 16 | `proprio_noise_bias` | 0 | 50 | **100.0%** | ±0.0% | 100.0% | +0.0% | 193.9 | 73.0 |
| Sim2Real_FPO++_latest | 16 | `occlude_agentview_24px` | 0 | 50 | **80.0%** | ±5.7% | 81.6% | -18.0% | 247.9 | 80.5 |
| Sim2Real_FPO++_best | 16 | `occlude_agentview_24px` | 0 | 50 | **30.0%** | ±6.5% | 30.0% | -70.0% | 358.3 | 144.2 |
| Sim2Real_FPO++_latest | 16 | `drop_agentview_full` | 0 | 50 | **0.0%** | ±0.0% | 0.0% | -98.0% | 400.0 | 224.1 |
| Sim2Real_FPO++_best | 16 | `drop_agentview_full` | 0 | 50 | **0.0%** | ±0.0% | 0.0% | -100.0% | 400.0 | 250.2 |
| Sim2Real_FPO++_latest | 16 | `occlude_wrist0_24px` | 0 | 50 | **34.0%** | ±6.7% | 34.7% | -64.0% | 343.7 | 145.6 |
| Sim2Real_FPO++_best | 16 | `occlude_wrist0_24px` | 0 | 50 | **28.0%** | ±6.3% | 28.0% | -72.0% | 356.5 | 143.7 |
