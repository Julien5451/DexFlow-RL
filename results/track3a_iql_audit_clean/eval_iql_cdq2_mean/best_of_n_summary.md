# Track 3 — Best-of-N Q-Critic Test-Time Scaling (`TwoArmBoxCleanup`)

- **Policy Checkpoint:** `downloaded_checkpoints/lainyisy_step_10000` (`use_ema=True`, `H=8`)
- **Q-Critic:** `Ensemble_K5_IQL_CDQ2_Mean` (`score_mode=mean`, `lcb_beta=1.0`, `noise_std=1.0`)
- **Episodes per point:** `80` (nominal physics)

| Mode | N | Success Rate (%) | SE (%) | Δ vs N=1 | Δ vs Zero | Avg Len | Chosen Q | Q Gain | Cand Q Std | Ens Std | Chunk Latency (ms) | Ctrl Freq (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `best_of_n` | 8 | **41.2%** | ±5.5% | — | — | 331.6 | 0.097 | +0.012 | 0.0070 | 0.0115 | 8.4 | 947.3 |
| `best_of_n` | 16 | **42.5%** | ±5.5% | — | — | 327.4 | 0.090 | +0.013 | 0.0062 | 0.0132 | 8.4 | 951.4 |
| `best_of_n` | 32 | **36.2%** | ±5.4% | — | — | 336.8 | 0.107 | +0.018 | 0.0078 | 0.0155 | 8.6 | 925.0 |
