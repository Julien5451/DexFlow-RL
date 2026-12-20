# Track 3 — Best-of-N Q-Critic Test-Time Scaling (`TwoArmBoxCleanup`)

- **Policy Checkpoint:** `downloaded_checkpoints/lainyisy_step_10000` (`use_ema=True`, `H=8`)
- **Q-Critic:** `Ensemble_K5_IQL_CDQ2_LCB` (`score_mode=lcb`, `lcb_beta=0.5`, `noise_std=1.0`)
- **Episodes per point:** `80` (nominal physics)

| Mode | N | Success Rate (%) | SE (%) | Δ vs N=1 | Δ vs Zero | Avg Len | Chosen Q | Q Gain | Cand Q Std | Ens Std | Chunk Latency (ms) | Ctrl Freq (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero_sampling` | 1 | **73.8%** | ±4.9% | +45.0% | +0.0% | 270.7 | 0.102 | +0.000 | 0.0000 | 0.0106 | 6.3 | 1276.9 |
| `best_of_n` | 1 | **28.7%** | ±5.1% | +0.0% | -45.0% | 365.8 | 0.072 | +0.000 | 0.0000 | 0.0105 | 6.0 | 1343.7 |
| `best_of_n` | 4 | **33.8%** | ±5.3% | +5.0% | -40.0% | 345.3 | 0.074 | +0.006 | 0.0050 | 0.0098 | 8.3 | 969.1 |
| `best_of_n` | 8 | **42.5%** | ±5.5% | +13.8% | -31.3% | 332.5 | 0.096 | +0.012 | 0.0077 | 0.0134 | 8.1 | 986.7 |
| `best_of_n` | 16 | **46.2%** | ±5.6% | +17.5% | -27.5% | 322.1 | 0.099 | +0.015 | 0.0078 | 0.0119 | 8.1 | 985.1 |
| `best_of_n` | 32 | **37.5%** | ±5.4% | +8.8% | -36.3% | 344.7 | 0.095 | +0.017 | 0.0074 | 0.0139 | 8.5 | 935.9 |
| `best_of_n` | 64 | **41.2%** | ±5.5% | +12.5% | -32.5% | 324.0 | 0.106 | +0.021 | 0.0079 | 0.0153 | 8.9 | 897.9 |
