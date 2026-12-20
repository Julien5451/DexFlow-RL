# Track 3 — Best-of-N Q-Critic Test-Time Scaling (`TwoArmThreading`)

- **Policy Checkpoint:** `/root/autodl-tmp/FPO++/storage/runs/track1_threading_vanilla_fpo_s0/checkpoints/step_7200000` (`use_ema=False`, `H=16`)
- **Q-Critic:** `Ens_K5_Full_LCB025_s025` (`score_mode=lcb`, `lcb_beta=0.25`, `noise_std=0.25`)
- **Episodes per point:** `100` (nominal physics)

| Mode | N | Success Rate (%) | SE (%) | Δ vs N=1 | Δ vs Zero | Avg Len | Chosen Q | Q Gain | Cand Q Std | Ens Std | Chunk Latency (ms) | Ctrl Freq (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `best_of_n` | 16 | **64.0%** | ±4.8% | — | — | 330.8 | 0.218 | +0.019 | 0.0101 | 0.0520 | 8.3 | 1921.1 |
| `best_of_n` | 32 | **74.0%** | ±4.4% | — | — | 318.8 | 0.230 | +0.021 | 0.0101 | 0.0492 | 8.5 | 1880.4 |
