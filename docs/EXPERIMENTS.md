# Reproducible Experiments, Smoke Tests & Extension Launch Guide

[← Back to Main README](../README.md) | [简体中文首页](../README_zh.md) | [Final Report](FINAL_REPORT.md) | [Architecture](REPO_ARCHITECTURE.md) | [Environment](ENVIRONMENT.md)

All commands below are verified against upstream `fpo-control/manipulation_experiments/` (`8f460e4`) and our decoupled research scripts in [`extensions/`](../extensions/).

> **Important Runtime Conventions (Verified from Code):**
> 1. Activate the environment (`source fpo-control/manipulation_experiments/source_env.sh`) and set `export CUDA_VISIBLE_DEVICES=0`, `export MUJOCO_GL=egl`, `export OMP_NUM_THREADS=1`.
> 2. **Always** launch `finetune_online_rl.py` / `finetune_online_rl_diag.py` via `torchrun --nproc_per_node=1 ... --distributed True` (`--distributed False` hits an upstream `UnboundLocalError` on `episodes_global` at line 1073).
> 3. **Never** set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` inside Docker containers (breaks CUDA IPC across `AsyncVectorEnv` workers).
> 4. **Always** pass `--base_policy_local_path downloaded_checkpoints/<dir>` instead of `--base_policy_wandb_run_id` (upstream's default `far-wandb` entity is private).
> 5. Override `--wandb_entity "$WANDB_ENTITY"` (or set `export WANDB_MODE=offline` / `--wandb_enable False`).
> 6. Keep `--save_video True` when calling upstream `eval_checkpoint.py` (`--save_video False` raises `IndexError` at line 226).

---

## 1. Minimal Smoke Tests & Environment Verification

### 1.1 Headless PyTorch / CUDA / ViT SDPA / MuJoCo EGL Check (30 seconds)
```bash
export FPO_ROOT="${FPO_ROOT:-$PWD}"
cd "$FPO_ROOT/fpo-control/manipulation_experiments"
source source_env.sh
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
export OMP_NUM_THREADS=1

python -c "
import torch, mujoco, robosuite, dexmimicgen
print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'GPU:', torch.cuda.get_device_name(0))
print('MuJoCo:', mujoco.__version__)
from src.vit import VitEncoder, VitEncoderConfig
enc = VitEncoder([3, 84, 84], VitEncoderConfig(), num_channel=3, img_h=84, img_w=84).cuda()
x = torch.rand(2, 3, 84, 84, device='cuda') * 255.0
print('ViT output shape:', enc(x, flatten=True).shape)
from src.dexmg_env import create_vectorized_env
env = create_vectorized_env('Can', num_envs=2, device='cuda', debug=True)
obs, _ = env.reset()
frame = env.render()
print('Can obs keys:', {k: tuple(v.shape) for k, v in obs.items()}, 'render shape:', frame.shape)
env.close()
"
```

### 1.2 Pretrained Checkpoint Loading & Rollout Video Smoke Test (1–2 minutes)
```bash
# TwoArmBoxCleanup (24-DoF bimanual Inspire dexterous hands, 3 cameras) — 5 episodes, offline
python eval_checkpoint.py \
  --local_checkpoint_path downloaded_checkpoints/lainyisy_step_10000 \
  --load-ema True \
  --eval_env TwoArmBoxCleanup \
  --eval_num_episodes 5 \
  --eval_num_envs 2 \
  --zero-sampling True \
  --save_video True \
  --wandb_enable False \
  --experiment smoke_eval_boxcleanup
```

---

## 2. Baseline Reproduction Commands (1× RTX 4090 24 GB Verified)

Set session environment variables:
```bash
export FPO_ROOT="${FPO_ROOT:-$PWD}"
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
export OMP_NUM_THREADS=1
export WANDB_ENTITY="${WANDB_ENTITY:-<your-wandb-entity>}"
export WANDB_PROJECT="FPO++"
export WANDB_MODE=offline
```

### 2.1 Phase B — `TwoArmBoxCleanup` (24-DoF Bimanual Inspire Hands, `15×3200, mb24/ga3`)
Mathematically equivalent to official `30×1600, mb8/ga1` (`48,000` env steps/iter, `3,000` chunks/iter, `125×3=375` effective minibatch, 8 optimizer steps/epoch, `16.7 GiB` peak VRAM; reaches **98.3%–100.0% Zero SR** by `480k–960k` steps):

```bash
cd "$FPO_ROOT/fpo-control/manipulation_experiments"
SEED=0
torchrun --nproc_per_node=1 "$FPO_ROOT/extensions/finetune_online_rl_diag.py" \
  --distributed True \
  --base_policy_local_path downloaded_checkpoints/lainyisy_step_10000 \
  --load-ema True \
  --wandb_entity "$WANDB_ENTITY" \
  --wandb_project "$WANDB_PROJECT" \
  --wandb_enable True \
  --experiment "phaseB_fpo++_boxcleanup_s${SEED}" \
  --output_dir "$FPO_ROOT/storage/runs/phaseB_fpo++_boxcleanup_s${SEED}" \
  --total_timesteps 960000 \
  --task TwoArmBoxCleanup --eval_env TwoArmBoxCleanup \
  --gradient_accumulation_steps 3 --num_minibatches 24 \
  --log_freq 1 --save_freq 5 --rollout_freq 5 \
  --eval_num_episodes 60 \
  --data_collection_steps 3200 --num_envs 15 \
  --do_chunk_level_ppo True --eval_ema False \
  --exploration_noise_std None --freeze_vision_encoder True \
  --gae_lambda 0.99 --discount 0.995 \
  --n_action_samples 8 --n_action_steps 16 --sampling_steps 10 \
  --sde_sigma 0 \
  --cfm_loss_average_group_size 1 \
  --cfm_loss_use_huber True --cfm_loss_huber_delta 0.1 \
  --clip_coef 0.03 --spo_clip_coef 0.01 --max_grad_norm 5 \
  --clamp_logratio 5 --clamp_old_cfm_loss 4 \
  --trust_region_mode ppo --zero_sampling True \
  --seed "$SEED"
```

---

## 3. One-Command Research Extension Launchers (`extensions/`)

Run all extension pipelines directly from the repository root (`$FPO_ROOT`). By default, `AUTO_SHUTDOWN=0` leaves your machine running after completion (pass `AUTO_SHUTDOWN=1` only on ephemeral cloud GPU rentals).

### 3.1 Track 1 — `TwoArmThreading` Benchmark (`0 → 7.20M`) & ASPO Mechanistic Ablation (`0 → 2.40M`)
```bash
# 1) Train FPO++, Vanilla FPO (7.20M steps = 150 iters), or ASPO (2.40M steps = 50 iters)
MODE=fpo++       SEED=0 TOTAL_TIMESTEPS=7200000 bash extensions/run_track1_threading.sh
MODE=vanilla_fpo SEED=0 TOTAL_TIMESTEPS=7200000 bash extensions/run_track1_threading.sh
MODE=aspo        SEED=0 TOTAL_TIMESTEPS=2400000 bash extensions/run_track1_threading.sh

# Optional zero-loss checkpoint resume example:
# MODE=fpo++ SEED=0 TOTAL_TIMESTEPS=7200000 RESUME_FROM="$FPO_ROOT/storage/runs/track1_threading_fpo++_s0/checkpoints/latest" bash extensions/run_track1_threading.sh

# 2) Unified 200-episode dual-mode evaluation across all 7 checkpoints (2,800 episodes)
SUITE=all NUM_EPISODES=200 bash extensions/run_track1_eval200.sh

# 3) Regenerate Track 1 learning curve & 2x2 ASPO mechanism SVGs (pure Python stdlib, CPU <1s)
python3 extensions/plot_track1_aspo.py --results_root results --out_dir results/track1_figures
```

### 3.2 Track 2 & Track 2B — Sim2Real 14-Condition Audit, Zero-Training Latency Alignment & 15-Iter DR Recovery
```bash
# 1) Track 2: 30-cell clean zero-shot robustness & execution-horizon matrix (H in {4, 8, 16}, 1,500 eps)
bash extensions/run_track2_robustness.sh
python3 extensions/plot_robustness.py \
  --csv results/track2_robustness_boxcleanup/robustness_results.csv \
  --out_dir results/track2_robustness_boxcleanup/figures

# 2) Track 2B Stage 1 + Track 4: 14-condition Sim2Real audit (with 50ms/100ms zero-training chunk alignment)
#    + 24-DoF Inspire hand kinematics & synergy PCA (50 paired episodes)
bash extensions/run_phaseE_run1_diag_and_kinematics.sh

# 3) Track 2B Stage 2: 15-iter Sim2Real DR + Multi-View Camera Dropout FPO++ fine-tuning (960k -> 1.68M)
#    followed by 14-condition post-FT evaluation
bash extensions/run_phaseE_run2_sim2real_ft.sh

# 4) Regenerate Track 2B architecture & before-vs-after recovery SVGs
python3 extensions/plot_sim2real_recovery.py
```

### 3.3 Track 3A & Track 3B — Chunk-Level $Q$-Critic Best-of-$N$ Test-Time Scaling
```bash
# Track 3A: TwoArmBoxCleanup frozen Base BC (H=8) — pilot, Goodhart large-N & IQL ablation, beta check
bash extensions/run_track3a_pilot.sh
bash extensions/run_track3a_v2.sh
bash extensions/run_track3a_v3_beta_check.sh
python3 extensions/plot_best_of_n.py \
  --run_dir results/track3a_boxcleanup_bc \
  --out_dir results/track3a_boxcleanup_bc/figures

# Track 3B & 3B-v2: TwoArmThreading frozen Vanilla FPO @ 7.20M (H=16) — full-data K=5 ensemble & low-temp sigma sweep
TARGET=vanilla_fpo bash extensions/run_track3b_threading.sh
bash extensions/run_track3b_lowtemp.sh
python3 extensions/plot_best_of_n.py \
  --run_dir results/track3b_threading_vfpo_7.2M \
  --out_dir results/track3b_threading_vfpo_7.2M/figures \
  --title "Track 3B: Best-of-N Q-Critic on TwoArmThreading Vanilla FPO @ 7.20M (sigma=1.0)" \
  --no_fpo_ref
python3 extensions/plot_track3b_lowtemp.py
```

### 3.4 Track 4 — Standalone SVG Regeneration for 24-DoF Inspire Hand Kinematics & Synergy PCA
```bash
python3 extensions/plot_inspire_kinematics.py
```

---

## 4. W&B & `aspo_diag.jsonl` Metric Coverage Audit

| Category | Key(s) | Source | Description |
|---|---|---|---|
| **Task Success Rate** | `charts/success_rate`, `eval/success_rate_zero_sampling`, `eval/success_rate_random_sampling` | Upstream + `aspo_diag.jsonl` | Per-iter rollout SR and dual-mode (`zero` / `random`) eval SR. |
| **Split Ratio Tail Stats** | `diag/pos_ratio_{mean,std,p95,max}`, `diag/neg_ratio_{mean,std,p05,min,p95,max}` | [`finetune_online_rl_diag.py`](../extensions/finetune_online_rl_diag.py) | Separates $A>0$ vs. $A\le 0$ CFM ratios (verifies `9.8×` MSE heavy tail in Prop. 1). |
| **Split Clip & SPO Pinning** | `diag/pos_clip_frac`, `diag/neg_clip_frac`, `diag/neg_spo_pullback_frac` | [`finetune_online_rl_diag.py`](../extensions/finetune_online_rl_diag.py) | Removes upstream ASPO `clipfrac` halving artifact; measures $\Pr(\hat{\rho} < 1-\epsilon_{\text{spo}} \mid A\le 0)$. |
| **Split Actor Gradients** | `diag/grad_norm_pos_adv`, `diag/grad_norm_neg_adv`, `diag/grad_neg_to_pos_ratio`, `diag/grad_cos_pos_neg` | [`finetune_online_rl_diag.py`](../extensions/finetune_online_rl_diag.py) | Exact additive decomposition $g = g_+ + g_-$ on trainable actor parameters (Prop. 2). |
| **BC Manifold Drift** | `diag/bc_param_l2_drift`, `diag/bc_param_rel_drift` | [`finetune_online_rl_diag.py`](../extensions/finetune_online_rl_diag.py) | Exact $L_2$ distance $\|\theta - \theta_{\text{BC}}\|_2$ preserved across checkpoint resumes. |
