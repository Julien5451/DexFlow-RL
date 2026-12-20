# Track 3 — Best-of-N Q-Critic Test-Time Scaling (`TwoArmThreading`)

- **Policy Checkpoint:** `/root/autodl-tmp/FPO++/storage/runs/track1_threading_vanilla_fpo_s0/checkpoints/step_7200000` (`use_ema=False`, `H=16`)
- **Q-Critic:** `Ens_K5_Full_Mean_vanilla_fpo` (`score_mode=mean`, `lcb_beta=0.0`)
- **Episodes per point:** `100` (nominal physics)

| Mode | N | Success Rate (%) | SE (%) | Δ vs N=1 | Δ vs Zero | Avg Len | Chosen Q | Q Gain | Cand Q Std | Ens Std | Chunk Latency (ms) | Ctrl Freq (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `best_of_n` | 16 | **27.0%** | ±4.4% | — | — | 375.0 | 0.151 | +0.039 | 0.0192 | 0.0411 | 8.2 | 1952.9 |
| `best_of_n` | 32 | **27.0%** | ±4.4% | — | — | 371.3 | 0.166 | +0.048 | 0.0202 | 0.0434 | 8.6 | 1858.0 |
| `best_of_n` | 64 | **28.0%** | ±4.5% | — | — | 369.3 | 0.182 | +0.060 | 0.0217 | 0.0461 | 8.7 | 1844.9 |
