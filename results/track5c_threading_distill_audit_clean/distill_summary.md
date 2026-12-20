# Track 5C — RL-to-BC Policy Self-Distillation & Data Flywheel (`TwoArmThreading`)

## 1. Filtered RL Rollout Collection
- Stats: `{"zero": {"kept_episodes": 200, "attempted_episodes": 230, "teacher_sr": 0.8695652173913043, "elapsed_sec": 543.1236698366702}, "sigma_0.25": {"kept_episodes": 100, "attempted_episodes": 117, "teacher_sr": 0.8547008547008547, "elapsed_sec": 273.0172705464065}}`

## 2. Distilled Student Training Summary
| Student | Init | Freeze ViT | Steps | Trainable Params | Final CFM Loss | Time (s) | Peak VRAM (GiB) |
|---|---|---|---:|---:|---:|---:|---:|
| `Student_FPOInit_FrozenViT` | `threading_fpo++_7.2M` | True | 3000 | 34,460,896 | 0.4732 | 56.4 | 1.09 |
| `Student_FPOInit_UnfrozenViT` | `threading_fpo++_7.2M` | False | 3000 | 34,842,080 | 0.4896 | 96.2 | 2.05 |
| `Student_BCInit_UnfrozenViT` | `6vqrn614_step_10000` | False | 3000 | 34,842,080 | 0.5041 | 99.9 | 2.44 |

## 3. Multi-Axis Evaluation (`Zero` vs `Random`, `K`-Step ODE, `H=8` vs `H=16`)

| Policy | `H` | ODE Steps `K` | Sampling | Eps | Success Rate (%) | SE (%) | Avg Len | ODE Straightness | Action Jerk | `B=1` Chunk ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `Teacher_FPO++_7.2M` | 16 | 10 | zero | 100 | **89.0%** | ±3.1% | 311.3 | 0.9784 | 0.8913 | 7.20 |
| `Teacher_FPO++_7.2M` | 16 | 10 | random | 100 | **54.0%** | ±5.0% | 343.7 | 0.9748 | 1.2287 | 7.83 |
| `Student_FPOInit_FrozenViT` | 16 | 10 | zero | 100 | **78.0%** | ±4.1% | 324.8 | 0.9924 | 0.1346 | 7.35 |
| `Student_FPOInit_FrozenViT` | 16 | 10 | random | 100 | **58.0%** | ±4.9% | 341.8 | 0.9783 | 0.9329 | 7.39 |
| `Student_FPOInit_UnfrozenViT` | 16 | 10 | zero | 100 | **77.0%** | ±4.2% | 328.7 | 0.9927 | 0.1197 | 7.07 |
| `Student_FPOInit_UnfrozenViT` | 16 | 10 | random | 100 | **58.0%** | ±4.9% | 338.0 | 0.9776 | 0.9304 | 7.20 |
| `Student_BCInit_UnfrozenViT` | 16 | 10 | zero | 100 | **80.0%** | ±4.0% | 322.5 | 0.9933 | 0.1141 | 6.98 |
| `Student_BCInit_UnfrozenViT` | 16 | 10 | random | 100 | **55.0%** | ±5.0% | 350.2 | 0.9778 | 0.9245 | 7.18 |
| `Teacher_FPO++_7.2M` | 8 | 10 | zero | 100 | **11.0%** | ±3.1% | 389.6 | 0.9740 | 1.1643 | 7.33 |
| `Teacher_FPO++_7.2M` | 8 | 10 | random | 100 | **4.0%** | ±2.0% | 395.9 | 0.9791 | 1.3787 | 7.61 |
| `Student_FPOInit_FrozenViT` | 8 | 10 | zero | 100 | **89.0%** | ±3.1% | 315.2 | 0.9938 | 0.1250 | 7.07 |
| `Student_FPOInit_FrozenViT` | 8 | 10 | random | 100 | **58.0%** | ±4.9% | 340.4 | 0.9787 | 0.9246 | 6.87 |
| `Teacher_FPO++_7.2M` | 16 | 1 | zero | 60 | **60.0%** | ±6.3% | 322.6 | 1.0000 | 1.4209 | 3.35 |
| `Teacher_FPO++_7.2M` | 16 | 1 | random | 60 | **28.3%** | ±5.8% | 364.6 | 1.0000 | 1.9197 | 3.34 |
| `Student_FPOInit_FrozenViT` | 16 | 1 | zero | 60 | **55.0%** | ±6.4% | 316.2 | 1.0000 | 0.2994 | 3.91 |
| `Student_FPOInit_FrozenViT` | 16 | 1 | random | 60 | **40.0%** | ±6.3% | 358.0 | 1.0000 | 1.2039 | 4.20 |
| `Teacher_FPO++_7.2M` | 16 | 2 | zero | 60 | **78.3%** | ±5.3% | 285.1 | 0.9785 | 1.0038 | 3.85 |
| `Teacher_FPO++_7.2M` | 16 | 2 | random | 60 | **71.7%** | ±5.8% | 306.3 | 0.9755 | 1.0862 | 4.03 |
| `Student_FPOInit_FrozenViT` | 16 | 2 | zero | 60 | **68.3%** | ±6.0% | 328.4 | 0.9874 | 0.1666 | 3.86 |
| `Student_FPOInit_FrozenViT` | 16 | 2 | random | 60 | **76.7%** | ±5.5% | 329.2 | 0.9769 | 0.6700 | 4.27 |
| `Teacher_FPO++_7.2M` | 16 | 5 | zero | 60 | **86.7%** | ±4.4% | 295.0 | 0.9829 | 0.9136 | 5.12 |
| `Teacher_FPO++_7.2M` | 16 | 5 | random | 60 | **61.7%** | ±6.3% | 331.1 | 0.9758 | 1.1913 | 4.84 |
| `Student_FPOInit_FrozenViT` | 16 | 5 | zero | 60 | **78.3%** | ±5.3% | 312.0 | 0.9928 | 0.1406 | 5.64 |
| `Student_FPOInit_FrozenViT` | 16 | 5 | random | 60 | **65.0%** | ±6.2% | 332.6 | 0.9794 | 0.8576 | 4.98 |
