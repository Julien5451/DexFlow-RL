# Track 3 — Best-of-N Q-Critic Test-Time Scaling (`TwoArmThreading`)

- **Policy Checkpoint:** `/root/autodl-tmp/FPO++/storage/runs/track1_threading_vanilla_fpo_s0/checkpoints/step_7200000` (`use_ema=False`, `H=16`)
- **Q-Critic:** `Ens_K5_Full_Mean_s025` (`score_mode=mean`, `lcb_beta=0.0`, `noise_std=0.25`)
- **Episodes per point:** `100` (nominal physics)

| Mode | N | Success Rate (%) | SE (%) | Δ vs N=1 | Δ vs Zero | Avg Len | Chosen Q | Q Gain | Cand Q Std | Ens Std | Chunk Latency (ms) | Ctrl Freq (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `best_of_n` | 1 | **71.0%** | ±4.5% | +0.0% | — | 321.6 | 0.189 | +0.000 | 0.0000 | 0.0494 | 6.0 | 2662.4 |
| `best_of_n` | 16 | **62.0%** | ±4.9% | -9.0% | — | 331.1 | 0.202 | +0.017 | 0.0092 | 0.0487 | 8.7 | 1837.3 |
| `best_of_n` | 32 | **65.0%** | ±4.8% | -6.0% | — | 329.2 | 0.220 | +0.021 | 0.0101 | 0.0519 | 8.6 | 1864.8 |
