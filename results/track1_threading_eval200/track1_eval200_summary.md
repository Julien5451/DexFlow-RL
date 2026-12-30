# Track 1 — Unified 200-Episode Dual-Mode Evaluation (`TwoArmThreading`)

- **Episodes per mode:** `200` | **Seed:** `0` | **Envs:** `15`

## Table 1: Main Benchmark (`@ 7.20M` Steps vs. Base BC Reference)

| Policy | `H` | Zero-Sampling SR (%) | Zero AvgLen | Random-Sampling SR (%) | Random AvgLen | Zero - Random Gap |
|---|---:|---:|---:|---:|---:|---:|
| `Base_BC_H8_native` | 8 | **24.5%** ±3.0% | 354.6 | **12.0%** ±2.3% | 378.4 | +12.5% |
| `Base_BC_H16_init` | 16 | **16.0%** ±2.6% | 371.4 | **5.0%** ±1.5% | 389.8 | +11.0% |
| `FPO++_7.20M` | 16 | **92.5%** ±1.9% | 302.6 | **52.5%** ±3.5% | 343.8 | +40.0% |
| `ASPO_7.20M` | 16 | **85.0%** ±2.5% | 248.2 | **44.5%** ±3.5% | 323.3 | +40.5% |
| `Vanilla_FPO_7.20M` | 16 | **68.0%** ±3.3% | 327.1 | **34.0%** ±3.3% | 364.1 | +34.0% |

## Table 2: Midpoint Comparison (`@ 2.40M` Steps)

| Policy | `H` | Zero-Sampling SR (%) | Zero AvgLen | Random-Sampling SR (%) | Random AvgLen | Zero - Random Gap |
|---|---:|---:|---:|---:|---:|---:|
| `FPO++_2.40M` | 16 | **50.5%** ±3.5% | 317.2 | **25.0%** ±3.1% | 363.4 | +25.5% |
| `ASPO_2.40M` | 16 | **37.5%** ±3.4% | 333.7 | **24.0%** ±3.0% | 359.7 | +13.5% |
| `Vanilla_FPO_2.40M` | 16 | **73.0%** ±3.1% | 276.0 | **33.0%** ±3.3% | 344.8 | +40.0% |
