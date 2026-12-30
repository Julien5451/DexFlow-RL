# Track 1 — Unified 200-Episode Dual-Mode Evaluation (`TwoArmThreading`)

- **Episodes per mode:** `200` | **Seed:** `0` | **Envs:** `15`

## Table 1: Main Benchmark (`@ 7.20M` Steps vs. Base BC Reference)

| Policy | `H` | Zero-Sampling SR (%) | Zero AvgLen | Random-Sampling SR (%) | Random AvgLen | Zero - Random Gap |
|---|---:|---:|---:|---:|---:|---:|
| `ASPO_7.20M_clean` | 16 | **85.0%** ±2.5% | 248.2 | **44.5%** ±3.5% | 323.3 | +40.5% |

## Table 2: Controlled ASPO Mechanism Ablation (`@ 2.40M` Steps — Strict Apple-to-Apple)

| Policy | `H` | Zero-Sampling SR (%) | Zero AvgLen | Random-Sampling SR (%) | Random AvgLen | Zero - Random Gap |
|---|---:|---:|---:|---:|---:|---:|
| `ASPO_2.40M_clean` | 16 | **37.5%** ±3.4% | 333.7 | **24.0%** ±3.0% | 359.7 | +13.5% |

