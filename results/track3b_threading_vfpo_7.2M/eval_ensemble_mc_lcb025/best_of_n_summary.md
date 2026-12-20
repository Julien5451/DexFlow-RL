# Track 3 — Best-of-N Q-Critic Test-Time Scaling (`TwoArmThreading`)

- **Policy Checkpoint:** `/root/autodl-tmp/FPO++/storage/runs/track1_threading_vanilla_fpo_s0/checkpoints/step_7200000` (`use_ema=False`, `H=16`)
- **Q-Critic:** `Ens_K5_Full_LCB025_vanilla_fpo` (`score_mode=lcb`, `lcb_beta=0.25`)
- **Episodes per point:** `100` (nominal physics)

| Mode | N | Success Rate (%) | SE (%) | Δ vs N=1 | Δ vs Zero | Avg Len | Chosen Q | Q Gain | Cand Q Std | Ens Std | Chunk Latency (ms) | Ctrl Freq (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `best_of_n` | 16 | **29.0%** | ±4.5% | — | — | 371.1 | 0.145 | +0.036 | 0.0176 | 0.0357 | 8.2 | 1952.3 |
| `best_of_n` | 32 | **32.0%** | ±4.7% | — | — | 365.9 | 0.163 | +0.048 | 0.0201 | 0.0401 | 8.5 | 1889.7 |
| `best_of_n` | 64 | **35.0%** | ±4.8% | — | — | 361.1 | 0.180 | +0.059 | 0.0215 | 0.0436 | 8.5 | 1879.4 |
