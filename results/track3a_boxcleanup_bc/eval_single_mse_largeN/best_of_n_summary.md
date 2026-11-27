# Track 3 — Best-of-N Q-Critic Test-Time Scaling (`TwoArmBoxCleanup`)

- **Policy Checkpoint:** `downloaded_checkpoints/lainyisy_step_10000` (`use_ema=True`, `H=8`)
- **Q-Critic:** `Single_MSE_Q_LargeN` (`score_mode=mean`, `lcb_beta=1.0`)
- **Episodes per point:** `80` (nominal physics)

| Mode | N | Success Rate (%) | SE (%) | Δ vs N=1 | Δ vs Zero | Avg Len | Chosen Q | Q Gain | Cand Q Std | Ens Std | Chunk Latency (ms) | Ctrl Freq (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `best_of_n` | 64 | **51.2%** | ±5.6% | — | — | 317.9 | 0.280 | +0.064 | 0.0252 | 0.0000 | 7.2 | 1109.4 |
| `best_of_n` | 128 | **52.5%** | ±5.6% | — | — | 316.0 | 0.284 | +0.074 | 0.0259 | 0.0000 | 8.0 | 998.4 |
