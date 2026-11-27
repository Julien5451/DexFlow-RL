# Track 3 — Best-of-N Q-Critic Test-Time Scaling (`TwoArmBoxCleanup`)

- **Policy Checkpoint:** `downloaded_checkpoints/lainyisy_step_10000` (`use_ema=True`, `H=8`)
- **Q-Critic:** `Ensemble_K5_MC_Mean` (`score_mode=mean`, `lcb_beta=0.0`)
- **Episodes per point:** `80` (nominal physics)

| Mode | N | Success Rate (%) | SE (%) | Δ vs N=1 | Δ vs Zero | Avg Len | Chosen Q | Q Gain | Cand Q Std | Ens Std | Chunk Latency (ms) | Ctrl Freq (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `best_of_n` | 16 | **46.2%** | ±5.6% | — | — | 328.1 | 0.245 | +0.045 | 0.0232 | 0.0829 | 8.3 | 959.8 |
| `best_of_n` | 32 | **57.5%** | ±5.5% | — | — | 308.6 | 0.303 | +0.058 | 0.0263 | 0.0887 | 8.6 | 926.1 |
| `best_of_n` | 64 | **55.0%** | ±5.6% | — | — | 309.6 | 0.270 | +0.059 | 0.0237 | 0.0779 | 8.7 | 919.9 |
