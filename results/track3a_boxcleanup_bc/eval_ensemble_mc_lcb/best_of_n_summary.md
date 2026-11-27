# Track 3 — Best-of-N Q-Critic Test-Time Scaling (`TwoArmBoxCleanup`)

- **Policy Checkpoint:** `downloaded_checkpoints/lainyisy_step_10000` (`use_ema=True`, `H=8`)
- **Q-Critic:** `Ensemble_K5_MC_LCB` (`score_mode=lcb`, `lcb_beta=1.0`)
- **Episodes per point:** `80` (nominal physics)

| Mode | N | Success Rate (%) | SE (%) | Δ vs N=1 | Δ vs Zero | Avg Len | Chosen Q | Q Gain | Cand Q Std | Ens Std | Chunk Latency (ms) | Ctrl Freq (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `best_of_n` | 4 | **40.0%** | ±5.5% | — | — | 338.2 | 0.194 | +0.016 | 0.0171 | 0.0555 | 8.5 | 944.9 |
| `best_of_n` | 8 | **45.0%** | ±5.6% | — | — | 327.0 | 0.207 | +0.023 | 0.0189 | 0.0514 | 8.4 | 952.1 |
| `best_of_n` | 16 | **58.8%** | ±5.5% | — | — | 311.3 | 0.254 | +0.036 | 0.0235 | 0.0634 | 10.0 | 799.5 |
| `best_of_n` | 32 | **52.5%** | ±5.6% | — | — | 317.9 | 0.234 | +0.039 | 0.0231 | 0.0605 | 8.6 | 925.4 |
| `best_of_n` | 64 | **56.2%** | ±5.5% | — | — | 303.2 | 0.246 | +0.045 | 0.0228 | 0.0537 | 8.7 | 917.8 |
