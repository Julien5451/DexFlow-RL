# Track 5C — RL-to-BC Policy Self-Distillation & Data Flywheel (`TwoArmThreading`)

## 1. Filtered RL Rollout Collection
- Stats: `{"zero": {"kept_episodes": 200, "attempted_episodes": 236, "teacher_sr": 0.847457627118644, "elapsed_sec": 627.8713987022638}, "sigma_0.25": {"kept_episodes": 100, "attempted_episodes": 110, "teacher_sr": 0.9090909090909091, "elapsed_sec": 275.01221000403166}}`

## 2. Distilled Student Training Summary
| Student | Init | Freeze ViT | Steps | Trainable Params | Final CFM Loss | Time (s) | Peak VRAM (GiB) |
|---|---|---|---:|---:|---:|---:|---:|
| `Student_FPOInit_FrozenViT` | `step_7200000` | True | 3000 | 34,460,896 | 6.6599 | 207.1 | 1.09 |
| `Student_FPOInit_UnfrozenViT` | `step_7200000` | False | 3000 | 34,842,080 | 6.4453 | 252.8 | 2.05 |
| `Student_BCInit_UnfrozenViT` | `6vqrn614_step_10000` | False | 3000 | 34,842,080 | 6.5930 | 252.4 | 2.44 |

## 3. Multi-Axis Evaluation (`Zero` vs `Random`, `K`-Step ODE, `H=8` vs `H=16`)

| Policy | `H` | ODE Steps `K` | Sampling | Eps | Success Rate (%) | SE (%) | Avg Len | ODE Straightness | Action Jerk | `B=1` Chunk ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `Teacher_FPO++_7.2M` | 16 | 10 | zero | 100 | **89.0%** | ±3.1% | 306.6 | 0.9767 | 0.8852 | 7.74 |
| `Teacher_FPO++_7.2M` | 16 | 10 | random | 100 | **50.0%** | ±5.0% | 337.8 | 0.9770 | 1.2474 | 7.28 |
| `Student_FPOInit_FrozenViT` | 16 | 10 | zero | 100 | **80.0%** | ±4.0% | 315.4 | 0.9925 | 0.1366 | 7.32 |
| `Student_FPOInit_FrozenViT` | 16 | 10 | random | 100 | **48.0%** | ±5.0% | 353.3 | 0.9779 | 0.9418 | 7.28 |
| `Student_FPOInit_UnfrozenViT` | 16 | 10 | zero | 100 | **81.0%** | ±3.9% | 315.5 | 0.9930 | 0.1155 | 7.20 |
| `Student_FPOInit_UnfrozenViT` | 16 | 10 | random | 100 | **52.0%** | ±5.0% | 344.1 | 0.9782 | 0.9293 | 6.92 |
| `Student_BCInit_UnfrozenViT` | 16 | 10 | zero | 100 | **67.0%** | ±4.7% | 325.7 | 0.9925 | 0.1134 | 7.73 |
| `Student_BCInit_UnfrozenViT` | 16 | 10 | random | 100 | **52.0%** | ±5.0% | 345.1 | 0.9771 | 0.9285 | 7.28 |
| `Teacher_FPO++_7.2M` | 8 | 10 | zero | 100 | **18.0%** | ±3.8% | 385.8 | 0.9722 | 1.1480 | 7.41 |
| `Teacher_FPO++_7.2M` | 8 | 10 | random | 100 | **11.0%** | ±3.1% | 391.4 | 0.9762 | 1.4000 | 6.96 |
| `Student_FPOInit_UnfrozenViT` | 8 | 10 | zero | 100 | **84.0%** | ±3.7% | 320.4 | 0.9940 | 0.1078 | 7.66 |
| `Student_FPOInit_UnfrozenViT` | 8 | 10 | random | 100 | **71.0%** | ±4.5% | 326.2 | 0.9787 | 0.9267 | 6.90 |
| `Teacher_FPO++_7.2M` | 16 | 1 | zero | 60 | **45.0%** | ±6.4% | 349.4 | 1.0000 | 1.4917 | 3.38 |
| `Teacher_FPO++_7.2M` | 16 | 1 | random | 60 | **38.3%** | ±6.3% | 346.6 | 1.0000 | 1.9428 | 3.38 |
| `Student_FPOInit_UnfrozenViT` | 16 | 1 | zero | 60 | **63.3%** | ±6.2% | 303.5 | 1.0000 | 0.2409 | 3.46 |
| `Student_FPOInit_UnfrozenViT` | 16 | 1 | random | 60 | **33.3%** | ±6.1% | 362.9 | 1.0000 | 1.1866 | 3.41 |
| `Teacher_FPO++_7.2M` | 16 | 2 | zero | 60 | **88.3%** | ±4.1% | 270.3 | 0.9817 | 0.9752 | 3.73 |
| `Teacher_FPO++_7.2M` | 16 | 2 | random | 60 | **71.7%** | ±5.8% | 295.4 | 0.9755 | 1.0900 | 4.80 |
| `Student_FPOInit_UnfrozenViT` | 16 | 2 | zero | 60 | **70.0%** | ±5.9% | 315.9 | 0.9867 | 0.1435 | 3.97 |
| `Student_FPOInit_UnfrozenViT` | 16 | 2 | random | 60 | **65.0%** | ±6.2% | 324.9 | 0.9766 | 0.6629 | 3.83 |
| `Teacher_FPO++_7.2M` | 16 | 5 | zero | 60 | **85.0%** | ±4.6% | 300.0 | 0.9822 | 0.9111 | 5.08 |
| `Teacher_FPO++_7.2M` | 16 | 5 | random | 60 | **60.0%** | ±6.3% | 329.9 | 0.9770 | 1.1880 | 4.99 |
| `Student_FPOInit_UnfrozenViT` | 16 | 5 | zero | 60 | **73.3%** | ±5.7% | 321.0 | 0.9921 | 0.1206 | 5.08 |
| `Student_FPOInit_UnfrozenViT` | 16 | 5 | random | 60 | **51.7%** | ±6.5% | 347.6 | 0.9787 | 0.8612 | 5.06 |
