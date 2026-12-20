# Track 3 — Best-of-N Q-Critic Test-Time Scaling (`TwoArmThreading`)

- **Policy Checkpoint:** `/root/autodl-tmp/FPO++/storage/runs/track1_threading_vanilla_fpo_s0/checkpoints/step_7200000` (`use_ema=False`, `H=16`)
- **Q-Critic:** `Ens_K5_Full_Mean_s050` (`score_mode=mean`, `lcb_beta=0.0`, `noise_std=0.5`)
- **Episodes per point:** `100` (nominal physics)

| Mode | N | Success Rate (%) | SE (%) | Δ vs N=1 | Δ vs Zero | Avg Len | Chosen Q | Q Gain | Cand Q Std | Ens Std | Chunk Latency (ms) | Ctrl Freq (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `best_of_n` | 1 | **60.0%** | ±4.9% | +0.0% | — | 334.2 | 0.177 | +0.000 | 0.0000 | 0.0460 | 5.8 | 2755.6 |
| `best_of_n` | 16 | **59.0%** | ±4.9% | -1.0% | — | 339.0 | 0.197 | +0.031 | 0.0164 | 0.0495 | 8.2 | 1952.7 |
| `best_of_n` | 32 | **64.0%** | ±4.8% | +4.0% | — | 331.7 | 0.229 | +0.040 | 0.0188 | 0.0526 | 8.5 | 1891.7 |
