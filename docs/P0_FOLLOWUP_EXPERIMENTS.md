# P0 Follow-Up Verification Suite: Critical Evaluation, Design & AutoDL Execution Guide

Following an external technical code review of Tracks 1–8, we critically audited three core experimental questions (**Q2: Tactile vs. Torque & Critic Attribution**, **Q3: Latency Phase Alignment vs. Replanning Frequency**, **Q5: Sim-to-Real Tactile Deployability**) and implemented **three complete, syntax- and unit-tested P0 experiment suites** under [`extensions/`](../extensions/) ready for single-GPU AutoDL RTX 4090 execution.

---

## 1. Critical Scientific Judgment & Multi-Seed Strategy

Before spending GPU hours, we independently evaluated **which experiments are genuinely high-ROI** and **where multi-seed replication is scientifically necessary vs. wasteful**:

| P0 Experiment | Scientific Verdict | Key Confounder / Gap It Closes | Recommended Multi-Seed & Compute Budget (1× RTX 4090) |
| :--- | :--- | :--- | :--- |
| **P0 Exp 2**<br>Latency vs. Replanning Frequency Decoupling | **100% Essential — Run First** | In `eval_sim2real.py`, slicing `[2:16]` simultaneously skips 2 stale actions AND shortens executed chunk length from `16 → 14` (`1.14×` faster replanning). Without `[0:14]`, phase alignment and frequency are confounded. | **Pure evaluation (0 training), `~40–50 min` total.** Use `100 eps/cell` (`SE ≤ 3–5%`) across 6 latency regimes. No multi-seed training required. |
| **P0 Exp 1**<br>Independent Tactile vs. Torque Critic Ablation + Nominal Drop Cure | **100% Essential — Staged Multi-Seed** | In `finetune_visuotactile_rl.py`, `Arm A` used plain `Critic` (**no LayerNorm**) while `Arm B` used `TwoStreamTactileCritic` (**LayerNorm + 2× wider head**) + `108D` tactile + `48D` torque — changing 3 variables simultaneously. Also, `best` was selected purely on `compound_occlude_slip` with `clean_episode_prob=0.15`, obscuring why `nominal` fell `100% → 74%`. | **Do NOT blindly run `5 arms × 5 seeds = 69h`!**<br>• **Stage 1 (`seed=0`, ~16.5h):** All 5 fixed-width arms (`B0, BT, BQ, BTQ, B_shuffle`) + `BTQ_clean30` (`clean_prob=0.30` nominal-cure probe).<br>• **Stage 2 (`seeds 1–2`, ~22h):** Run 3-seed replication ONLY on the 4 decisive arms (`B0, BT, BQ, BTQ`), skipping extra seeds on `B_shuffle` once `seed=0` confirms the zero-MI null. `3 seeds × 50–100 eps` gives clean mean ± SD at 60% lower cost than 5 seeds. |
| **P0 Exp 3**<br>Hardware-Deployable 6-Tier Tactile Ladder & Sensor Non-Idealities | **High Career & Research Value — Distillation-First Design** | Track 7's `tactile_env.py` uses 3 sim-only cheats: (i) true MuJoCo friction `mu` (`ft / (mu * fn)`), (ii) target-object geom ID filtering (`_task_obj_gids`), and (iii) exact 3D contact coordinates `con.pos`. Running 3-seed online RL across all 6 tiers would burn `>50h` and conflate RL variance with sensor information content. | **Shared-Dataset 3-Seed Distillation (`~3–4h` total!):** Collect ONE shared 300-ep teacher dataset simultaneously logging all 6 tiers (`T0..T5`), train matched students (`~4 min` each × 6 tiers × 3 seeds = `~72 min`), and evaluate across **9 scenarios** (nominal, occ+slip, unseen `0.15×` friction, `5×` mass, async `50/100ms`, `30N` saturation+drift, `25%` dropout, `1×1` coarse resolution). Zero trajectory confounders + affordable 3-seed error bars! |

---

## 2. Detailed Experiment Specifications & AutoDL Commands

### P0 Experiment 2 — Control Latency Phase-Alignment vs. Replanning Frequency Decoupling
- **Code:** [`extensions/eval_latency_decoupling.py`](../extensions/eval_latency_decoupling.py), [`extensions/plot_p0_latency_decoupling.py`](../extensions/plot_p0_latency_decoupling.py), [`extensions/run_p0_exp2_latency_decoupling.sh`](../extensions/run_p0_exp2_latency_decoupling.sh)
- **Decoupled Slicing Protocol (Fixed `H_pred = 16`):**
  - `orig_0_16`: `[0:16]` (`exec_len = 16`, baseline)
  - `freq_0_14`: `[0:14]` (`exec_len = 14`, **replanning frequency control** matching `align_2_16` replan count!)
  - `align_2_16`: `[2:16]` (`exec_len = 14`, **phase-aligned skip-2**)
  - `freq_0_15` vs. `align_1_16`: matched 50 ms pair (`exec_len = 15`)
- **6 Latency Regimes:** `delay_0ms`, `delay_50ms`, `delay_100ms`, `delay_random_0_50_100ms`, `delay_jitter_50_100ms`, `delay_100ms_jitter_framedrop` (100 ms base + 25% 150 ms spike + 15% camera frame freeze).
- **Double-Dissociation Prediction:** At `0 ms`, `freq_0_14 ≈ orig_0_16` while `align_2_16` degrades (lead-phase error); at `100 ms`, `align_2_16 ≫ freq_0_14 ≈ orig_0_16` — cleanly separating phase alignment from replanning frequency!
- **Run on AutoDL:**
```bash
# Fast 5-min smoke check
MODE=smoke NUM_EPISODES=10 AUTO_SHUTDOWN=0 bash extensions/run_p0_exp2_latency_decoupling.sh
# Full 100-ep evaluation across FPO++_960k & Sim2Real_DR_1.68M (~45 min)
MODE=full NUM_EPISODES=100 AUTO_SHUTDOWN=1 bash extensions/run_p0_exp2_latency_decoupling.sh
```

---

### P0 Experiment 1 — Independent Tactile vs. Joint-Torque Critic Ablation (`B0 / BT / BQ / BTQ / Shuffle`)
- **Code:** [`extensions/finetune_tactile_ablation.py`](../extensions/finetune_tactile_ablation.py), [`extensions/eval_tactile_ablation.py`](../extensions/eval_tactile_ablation.py), [`extensions/plot_p0_tactile_ablation.py`](../extensions/plot_p0_tactile_ablation.py), [`extensions/run_p0_exp1_tactile_torque_ablation.sh`](../extensions/run_p0_exp1_tactile_torque_ablation.sh)
- **Strict Controls:** Every arm uses the **exact same Vision+Proprio Actor**, **exact same `TwoStreamTactileCritic(31142, 156)` width & LayerNorm**, identical AdamW LRs, warmup, and `720k`-step budget:
  - `B0_vis_only`: `[zeros(108), zeros(48)]`
  - `BT_tactile_only`: `[tactile(108), zeros(48)]`
  - `BQ_torque_only`: `[zeros(108), torque(48)]`
  - `BTQ_tactile_trq`: `[tactile(108), torque(48)]`
  - `B_shuffle`: reservoir-shuffled rollout + minibatch-permuted `(tactile, torque)` (exact marginal norm & distribution, strictly zero mutual information!)
  - `BTQ_clean30`: `clean_episode_prob=0.30` nominal-anchor diagnostic!
- **Nominal-Regression Diagnostics:** Evaluates BOTH `nominal` AND `compound_occlude_slip` every 5 iters, saves `best_balanced` (`0.5*nom + 0.5*stress`), `best_stress`, and `latest`, and logs Critic `v_explained_var` every iteration to test the value-variance reduction mechanism directly.
- **Run on AutoDL:**
```bash
# Smoke test (2 iters, ~15 min)
STAGE=smoke AUTO_SHUTDOWN=0 bash extensions/run_p0_exp1_tactile_torque_ablation.sh
# Stage 1: Seed 0 across all 5 arms + BTQ_clean30 (~16.5h)
STAGE=seed0 AUTO_SHUTDOWN=1 bash extensions/run_p0_exp1_tactile_torque_ablation.sh
# Stage 2: Seeds 1 & 2 on core 4 arms (B0, BT, BQ, BTQ -> 3-seed mean ± SD, ~22h)
STAGE=multiseed_core AUTO_SHUTDOWN=1 bash extensions/run_p0_exp1_tactile_torque_ablation.sh
```

---

### P0 Experiment 3 — Hardware-Deployable 6-Tier Tactile Ladder & Sensor Non-Ideality Suite
- **Code:** [`extensions/deployable_tactile_env.py`](../extensions/deployable_tactile_env.py), [`extensions/train_eval_deployable_tactile.py`](../extensions/train_eval_deployable_tactile.py), [`extensions/plot_p0_deployable_tactile.py`](../extensions/plot_p0_deployable_tactile.py), [`extensions/run_p0_exp3_deployable_tactile.sh`](../extensions/run_p0_exp3_deployable_tactile.sh)
- **Simulation Cheats Removed:**
  1. **No true friction $\mu$:** Replaced with raw `(fn, ft)` and observable apparent shear ratio `ft / (fn + 0.5)` + temporal deltas `Δfn, Δft`.
  2. **No target-object geom IDs:** Aggregates ALL non-self external contacts (table, box, lid, unknown objects).
  3. **No exact 3D `con.pos`:** Projects contacts into each finger/palm's local pad frame and bins onto a coarse `G×G` taxel array (`2×2` default, `1×1` degradation test) with physical force saturation (`80N` train / `30N` stress) and ADC quantization.
- **6-Tier Ladder:** `T0_vision_prop (0D)` → `T1_torque_only (48D)` → `T2_normal_only (36D)` → `T3_normal_shear (72D)` → `T4_tactile_array (96D)` → `T5_oracle_privileged (156D)`.
- **9 Evaluation Scenarios:** `nominal`, `compound_occlude_slip`, `unseen_material_ultraslip (0.15× mu, 3.5× mass)`, `unseen_heavy_5.0x`, `sensor_async_50ms`, `sensor_async_100ms`, `sensor_sat30N_drift (30N cap + 5-bit ADC + 0.08 drift)`, `sensor_dropout_25pct`, `sensor_res_degrade_1x1`.
- **Run on AutoDL:**
```bash
# Fast smoke test (~10 min)
MODE=smoke AUTO_SHUTDOWN=0 bash extensions/run_p0_exp3_deployable_tactile.sh
# Seed 0 full 6-tier collect + train + 9-scenario eval (~1.5h)
MODE=seed0 AUTO_SHUTDOWN=1 bash extensions/run_p0_exp3_deployable_tactile.sh
# Full 3-seed (seeds 0,1,2) across all 6 tiers x 9 scenarios (~3.5h)
MODE=full3seeds AUTO_SHUTDOWN=1 bash extensions/run_p0_exp3_deployable_tactile.sh
```
