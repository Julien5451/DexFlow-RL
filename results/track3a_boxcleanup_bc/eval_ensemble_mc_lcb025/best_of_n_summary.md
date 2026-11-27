# Track 3 — Best-of-N Q-Critic Test-Time Scaling (`TwoArmBoxCleanup`)

- **Policy Checkpoint:** `downloaded_checkpoints/lainyisy_step_10000` (`use_ema=True`, `H=8`)
- **Q-Critic:** `Ensemble_K5_MC_LCB025` (`score_mode=lcb`, `lcb_beta=0.25`)
- **Episodes per point:** `80` (nominal physics)

| Mode | N | Success Rate (%) | SE (%) | Δ vs N=1 | Δ vs Zero | Avg Len | Chosen Q | Q Gain | Cand Q Std | Ens Std | Chunk Latency (ms) | Ctrl Freq (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `best_of_n` | 16 | **55.0%** | ±5.6% | — | — | 319.5 | 0.256 | +0.045 | 0.0235 | 0.0729 | 8.1 | 987.2 |
| `best_of_n` | 32 | **55.0%** | ±5.6% | — | — | 324.4 | 0.230 | +0.048 | 0.0216 | 0.0686 | 8.4 | 948.8 |
| `best_of_n` | 64 | **50.0%** | ±5.6% | — | — | 326.9 | 0.257 | +0.058 | 0.0232 | 0.0744 | 8.5 | 938.3 |
