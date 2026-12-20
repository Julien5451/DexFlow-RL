# Track 3 — Best-of-N Q-Critic Test-Time Scaling (`TwoArmThreading`)

- **Policy Checkpoint:** `/root/autodl-tmp/FPO++/storage/runs/track1_threading_vanilla_fpo_s0/checkpoints/step_7200000` (`use_ema=False`, `H=16`)
- **Q-Critic:** `Single_MSE_Q_vanilla_fpo` (`score_mode=mean`, `lcb_beta=1.0`)
- **Episodes per point:** `100` (nominal physics)

| Mode | N | Success Rate (%) | SE (%) | Δ vs N=1 | Δ vs Zero | Avg Len | Chosen Q | Q Gain | Cand Q Std | Ens Std | Chunk Latency (ms) | Ctrl Freq (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero_sampling` | 1 | **70.0%** | ±4.6% | +33.0% | +0.0% | 325.9 | 0.309 | +0.000 | 0.0000 | 0.0000 | 6.0 | 2682.8 |
| `best_of_n` | 1 | **37.0%** | ±4.8% | +0.0% | -33.0% | 361.4 | 0.164 | +0.000 | 0.0000 | 0.0000 | 5.9 | 2712.2 |
| `best_of_n` | 2 | **26.0%** | ±4.4% | -11.0% | -44.0% | 371.0 | 0.190 | +0.040 | 0.0396 | 0.0000 | 6.5 | 2453.8 |
| `best_of_n` | 4 | **38.0%** | ±4.9% | +1.0% | -32.0% | 359.3 | 0.234 | +0.078 | 0.0568 | 0.0000 | 6.5 | 2477.1 |
| `best_of_n` | 8 | **32.0%** | ±4.7% | -5.0% | -38.0% | 370.4 | 0.275 | +0.112 | 0.0660 | 0.0000 | 6.5 | 2468.3 |
| `best_of_n` | 16 | **29.0%** | ±4.5% | -8.0% | -41.0% | 369.9 | 0.292 | +0.133 | 0.0666 | 0.0000 | 6.5 | 2462.5 |
| `best_of_n` | 32 | **31.0%** | ±4.6% | -6.0% | -39.0% | 368.0 | 0.310 | +0.155 | 0.0654 | 0.0000 | 6.9 | 2321.2 |
| `best_of_n` | 64 | **35.0%** | ±4.8% | -2.0% | -35.0% | 362.5 | 0.355 | +0.192 | 0.0729 | 0.0000 | 6.9 | 2304.1 |
