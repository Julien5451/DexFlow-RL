# Track 3 — Best-of-N Q-Critic Test-Time Scaling (`TwoArmBoxCleanup`)

- **Policy Checkpoint:** `downloaded_checkpoints/lainyisy_step_10000` (`use_ema=True`, `H=8`)
- **Q-Critic:** `Ensemble_K5_IQL_LCB` (`score_mode=lcb`, `lcb_beta=0.5`)
- **Episodes per point:** `80` (nominal physics)

| Mode | N | Success Rate (%) | SE (%) | Δ vs N=1 | Δ vs Zero | Avg Len | Chosen Q | Q Gain | Cand Q Std | Ens Std | Chunk Latency (ms) | Ctrl Freq (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `best_of_n` | 8 | **22.5%** | ±4.7% | — | — | 365.4 | 0.123 | +0.005 | 0.0034 | 0.0077 | 8.3 | 967.1 |
| `best_of_n` | 16 | **26.2%** | ±4.9% | — | — | 358.0 | 0.118 | +0.006 | 0.0035 | 0.0074 | 8.2 | 981.6 |
| `best_of_n` | 32 | **22.5%** | ±4.7% | — | — | 364.7 | 0.130 | +0.012 | 0.0053 | 0.0134 | 8.6 | 927.3 |
| `best_of_n` | 64 | **16.2%** | ±4.1% | — | — | 378.2 | 0.120 | +0.009 | 0.0036 | 0.0074 | 8.7 | 923.2 |
