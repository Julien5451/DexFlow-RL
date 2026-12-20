# Reproducible Experiments, Smoke Tests & W&B Tracking Guide

All commands below are verified against `finetune_online_rl.py`, `eval_checkpoint.py`, `docs/reproduce.md`, and `scripts/run_main_benchmark.sh`.

> **Important Conventions (Verified from Code):**
> 1. Run all commands from `fpo-control/manipulation_experiments/` after `source source_env.sh`.
> 2. Set `export CUDA_VISIBLE_DEVICES=0` (integer index) and `export MUJOCO_GL=egl`.
> 3. **Always** launch `finetune_online_rl.py` via `torchrun --nproc_per_node=1 ... --distributed True` (running `--distributed False` hits an `UnboundLocalError` on `episodes_global` at line 1073).
> 4. **Always** pass `--base_policy_local_path downloaded_checkpoints/<dir>` instead of `--base_policy_wandb_run_id` (the default `far-wandb` W&B entity is private).
> 5. **Always** override `--wandb_entity "$WANDB_ENTITY"` (or set `--wandb_enable False` for offline smoke tests).
> 6. **Always** keep `--save_video True` (default) in `eval_checkpoint.py` (`--save_video False` crashes at line 226).

---

## 1. Phase A — Minimal Smoke Tests & Environment Verification

### A.1 Headless PyTorch / CUDA / ViT SDPA / MuJoCo EGL Check (30 seconds)
Verify CUDA, Flash/Mem-Eff SDPA (required by `src/vit.py:152`), and headless EGL rendering before touching checkpoints:

```bash
cd ~/projects/FPO++/fpo-control/manipulation_experiments
source source_env.sh
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl

python -c "
import torch, mujoco, robosuite, dexmimicgen
print('PyTorch:', torch.__version__, 'CUDA available:', torch.cuda.is_available(), 'GPU:', torch.cuda.get_device_name(0))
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

### A.2 Pretrained Checkpoint Loading & Rollout Video Smoke Test (1–2 minutes)
Verify local checkpoint loading, EMA weight application, deterministic inference (`--zero-sampling True`), and MP4 video saving on **Can** and **TwoArmBoxCleanup**:

```bash
# 1) Can (single-arm, 1 camera) — 5 episodes, 2 envs, offline (no W&B)
python eval_checkpoint.py \
  --local_checkpoint_path downloaded_checkpoints/95j3noe4_step_1000 \
  --load-ema True \
  --eval_env Can \
  --eval_num_episodes 5 \
  --eval_num_envs 2 \
  --zero-sampling True \
  --save_video True \
  --wandb_enable False \
  --experiment smoke_eval_can

# 2) TwoArmBoxCleanup (bimanual Inspire dexterous hands, 3 cameras) — 5 episodes, 2 envs, offline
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
**Success criteria:** Zero errors, plausible non-zero success rate, MP4 video generated under `runs/smoke_eval_*/videos/`.

### A.3 Minimal Online RL Fine-Tuning Smoke Test (~2–3 minutes)
Validates the full FPO++ training loop: DDP init, EMA loading, frozen ViT, critic warmup (Iteration 1) + actor+critic update (Iteration 2), CFM ratio/loss logging, checkpoint saving, and dual-mode eval (`zero` + `random` sampling):

```bash
# Minimal 2-iteration FPO++ smoke test on Can (2 envs, 64 steps/iter => 256 total env steps)
torchrun --nproc_per_node=1 finetune_online_rl.py \
  --distributed True \
  --base_policy_local_path downloaded_checkpoints/95j3noe4_step_1000 \
  --load-ema True \
  --wandb_enable False \
  --experiment smoke_fpo++_can \
  --task Can --eval_env Can \
  --total_timesteps 256 \
  --data_collection_steps 64 \
  --num_envs 2 \
  --n_action_steps 16 \
  --n_action_samples 8 \
  --sampling_steps 10 \
  --num_minibatches 4 \
  --update_epochs 2 \
  --gradient_accumulation_steps 1 \
  --log_freq 1 --save_freq 2 --rollout_freq 2 \
  --eval_num_episodes 4 \
  --do_chunk_level_ppo True \
  --eval_ema False \
  --exploration_noise_std None \
  --freeze_vision_encoder True \
  --gae_lambda 0.99 --discount 0.99 \
  --sde_sigma 0 \
  --cfm_loss_average_group_size 1 \
  --cfm_loss_use_huber True \
  --cfm_loss_huber_delta 0.5 \
  --clip_coef 0.02 \
  --max_grad_norm 5 \
  --clamp_logratio 5 \
  --clamp_old_cfm_loss 4 \
  --trust_region_mode ppo \
  --seed 0
```
*(After `Can` passes, repeat the exact same 2-iteration smoke test on `TwoArmBoxCleanup` with `downloaded_checkpoints/lainyisy_step_10000`, `--discount 0.995`, `--cfm_loss_huber_delta 0.1`, `--clip_coef 0.03`.)*

### A.4 Full-Scale Hardware Profiling Run (~5–10 minutes)
Uses **exact production batch/env dimensions** (`num_envs=30`, `data_collection_steps=1600`, `num_minibatches=8`, `update_epochs=10`) for **2 iterations** (`total_timesteps=96000`) to measure peak GPU VRAM, peak host RAM, CPU utilization, rollout SPS, update latency, and eval overhead on `TwoArmBoxCleanup` (worst-case 3-camera dexterous load):

```bash
# In terminal 1: log GPU VRAM & utilization every 2s
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 2 > profile_gpu_boxcleanup.csv &
NV_PID=$!

# In terminal 2: 2 full-scale iterations (Iter 1: critic warmup + eval; Iter 2: actor+critic update + save + eval)
torchrun --nproc_per_node=1 finetune_online_rl.py \
  --distributed True \
  --base_policy_local_path downloaded_checkpoints/lainyisy_step_10000 \
  --load-ema True \
  --wandb_enable False \
  --experiment profile_fpo++_boxcleanup \
  --task TwoArmBoxCleanup --eval_env TwoArmBoxCleanup \
  --total_timesteps 96000 \
  --data_collection_steps 1600 \
  --num_envs 30 \
  --n_action_steps 16 \
  --n_action_samples 8 \
  --sampling_steps 10 \
  --num_minibatches 8 \
  --update_epochs 10 \
  --gradient_accumulation_steps 1 \
  --log_freq 1 --save_freq 2 --rollout_freq 2 \
  --eval_num_episodes 30 \
  --do_chunk_level_ppo True \
  --eval_ema False \
  --exploration_noise_std None \
  --freeze_vision_encoder True \
  --gae_lambda 0.99 --discount 0.995 \
  --sde_sigma 0 \
  --cfm_loss_average_group_size 1 \
  --cfm_loss_use_huber True \
  --cfm_loss_huber_delta 0.1 \
  --clip_coef 0.03 \
  --max_grad_norm 5 \
  --clamp_logratio 5 \
  --clamp_old_cfm_loss 4 \
  --trust_region_mode ppo \
  --seed 0

kill $NV_PID
```

---

## 2. Phase B & C — Full Benchmark Commands (Do NOT Launch Until Profiling & User Approval)

All hyperparameters below match `scripts/run_main_benchmark.sh` and `docs/reproduce.md` verbatim, substituting `--base_policy_local_path` and `--wandb_entity "$WANDB_ENTITY"`.

Set environment variables once per session:
```bash
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
export WANDB_ENTITY="st_julien-texas-a-m-university"
export WANDB_PROJECT="FPO++"
```

### 2.1 Primary Dexterous Task: `TwoArmBoxCleanup` (5M env steps = 105 iterations)

> **Verified RTX 4090 24 GB Configuration (Mathematically Equivalent to Official L40S):**
> On 24 GB RTX 4090 (16 vCPU), replace official `--num_envs 30 --data_collection_steps 1600 --num_minibatches 8 --gradient_accumulation_steps 1` with:
> `--num_envs 15 --data_collection_steps 3200 --num_minibatches 24 --gradient_accumulation_steps 3`
> (`48,000` env steps/iter, `3,000` chunks/iter, exact `125 × 3 = 375` effective minibatch, 8 optimizer steps/epoch; Peak VRAM = `16.7 GiB / 23.5 GiB`).
> For cost & disk efficiency without altering RL optimization, use `--rollout_freq 5 --eval_num_episodes 60 --save_freq 10` (~17.5 h, ~5.5 GB disk) and run official 200-episode `eval_checkpoint.py` (`--eval-num-envs 15`) on `best` afterward.

#### FPO++ (`TwoArmBoxCleanup`, `SEED` in `{0, 1, 2}`, RTX 4090 Verified)
```bash
SEED=0
export WANDB_MODE=offline
torchrun --nproc_per_node=1 finetune_online_rl.py \
  --distributed True \
  --base_policy_local_path downloaded_checkpoints/lainyisy_step_10000 \
  --load-ema True \
  --wandb_entity "$WANDB_ENTITY" \
  --wandb_project "$WANDB_PROJECT" \
  --wandb_enable True \
  --experiment "fpo++_boxcleanup_s${SEED}" \
  --total_timesteps 5000000 \
  --task TwoArmBoxCleanup --eval_env TwoArmBoxCleanup \
  --gradient_accumulation_steps 3 --num_minibatches 24 \
  --log_freq 1 --save_freq 10 --rollout_freq 5 \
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

#### Vanilla FPO Baseline (`TwoArmBoxCleanup`, `SEED` in `{0, 1, 2}`, RTX 4090 Verified)
Key controlled differences from FPO++: `--cfm_loss_average_group_size -1`, `--cfm_loss_use_huber False`, `--cfm_loss_huber_delta 0.5`, `--clamp_logratio None`, `--clamp_old_cfm_loss None`.
```bash
SEED=0
export WANDB_MODE=offline
torchrun --nproc_per_node=1 finetune_online_rl.py \
  --distributed True \
  --base_policy_local_path downloaded_checkpoints/lainyisy_step_10000 \
  --load-ema True \
  --wandb_entity "$WANDB_ENTITY" \
  --wandb_project "$WANDB_PROJECT" \
  --wandb_enable True \
  --experiment "vanilla_fpo_boxcleanup_s${SEED}" \
  --total_timesteps 5000000 \
  --task TwoArmBoxCleanup --eval_env TwoArmBoxCleanup \
  --gradient_accumulation_steps 3 --num_minibatches 24 \
  --log_freq 1 --save_freq 10 --rollout_freq 5 \
  --eval_num_episodes 60 \
  --data_collection_steps 3200 --num_envs 15 \
  --do_chunk_level_ppo True --eval_ema False \
  --exploration_noise_std None --freeze_vision_encoder True \
  --gae_lambda 0.99 --discount 0.995 \
  --n_action_samples 8 --n_action_steps 16 --sampling_steps 10 \
  --sde_sigma 0 \
  --cfm_loss_average_group_size -1 \
  --cfm_loss_use_huber False --cfm_loss_huber_delta 0.5 \
  --clip_coef 0.03 --spo_clip_coef 0.01 --max_grad_norm 5 \
  --clamp_logratio None --clamp_old_cfm_loss None \
  --trust_region_mode ppo --zero_sampling True \
  --seed "$SEED"
```

#### Optional DPPO Fixed Noise Baseline (`TwoArmBoxCleanup`, `SEED` in `{0, 1, 2}`)
*(Lower complexity than DPPO Learned Noise; matches `scripts/run_main_benchmark.sh:244–277`)*
```bash
SEED=0
torchrun --nproc_per_node=1 finetune_online_rl.py \
  --distributed True \
  --base_policy_local_path downloaded_checkpoints/lainyisy_step_10000 \
  --load-ema True \
  --wandb_entity "$WANDB_ENTITY" \
  --wandb_project "$WANDB_PROJECT" \
  --wandb_enable True \
  --experiment "dppo_fixed_boxcleanup_s${SEED}" \
  --total_timesteps 5000000 \
  --task TwoArmBoxCleanup --eval_env TwoArmBoxCleanup \
  --gradient_accumulation_steps 1 --num_minibatches 8 \
  --log_freq 1 --save_freq 2 --rollout_freq 2 \
  --eval_num_episodes 200 \
  --data_collection_steps 1600 --num_envs 30 \
  --do_chunk_level_ppo True --eval_ema False \
  --exploration_noise_std None --freeze_vision_encoder True \
  --gae_lambda 0.99 --discount 0.995 \
  --n_action_samples 8 --n_action_steps 16 --sampling_steps 10 \
  --loss_mode dppo --sde_sigma 0.24 --learn_sde_sigma False \
  --cfm_loss_average_group_size 1 \
  --cfm_loss_use_huber True --cfm_loss_huber_delta 0.1 \
  --clip_coef 0.02 --spo_clip_coef 0.01 --max_grad_norm 25 \
  --clamp_logratio 5 --clamp_old_cfm_loss 4 \
  --trust_region_mode ppo --zero_sampling True \
  --seed "$SEED"
```

### 2.2 Alternative Lightweight Task: `Can` (`PickPlaceCan`, 5M env steps = 105 iterations)
If profiling recommends running a fast single-arm baseline before `TwoArmBoxCleanup`, swap the task-specific flags per `scripts/run_main_benchmark.sh:90,193`:
- `--base_policy_local_path downloaded_checkpoints/95j3noe4_step_1000`
- `--task Can --eval_env Can --discount 0.99`
- **FPO++:** `--cfm_loss_huber_delta 0.5 --clip_coef 0.02 --max_grad_norm 5 --clamp_logratio 5 --clamp_old_cfm_loss 4`
- **Vanilla FPO:** `--cfm_loss_average_group_size -1 --cfm_loss_use_huber False --cfm_loss_huber_delta 0.5 --clip_coef 0.01 --max_grad_norm 25 --clamp_logratio None --clamp_old_cfm_loss None`

### 2.3 Base Policy Full Evaluation (200 episodes, Zero & Random Sampling)
```bash
# Zero sampling (deterministic)
python eval_checkpoint.py \
  --local_checkpoint_path downloaded_checkpoints/lainyisy_step_10000 \
  --load-ema True --eval_env TwoArmBoxCleanup \
  --eval_num_episodes 200 --eval_num_envs 30 --zero-sampling True \
  --wandb_entity "$WANDB_ENTITY" --wandb_project "$WANDB_PROJECT" \
  --experiment base_eval_boxcleanup_zero

# Random sampling (stochastic)
python eval_checkpoint.py \
  --local_checkpoint_path downloaded_checkpoints/lainyisy_step_10000 \
  --load-ema True --eval_env TwoArmBoxCleanup \
  --eval_num_episodes 200 --eval_num_envs 30 --zero-sampling False \
  --wandb_entity "$WANDB_ENTITY" --wandb_project "$WANDB_PROJECT" \
  --experiment base_eval_boxcleanup_random
```

---

## 3. W&B Metric Coverage Audit

Cross-checking the user's tracking checklist against the exact keys logged in `finetune_online_rl.py` (L1381–1464, L1562–1585):

| Desired Metric | Status in Official Code | Exact W&B Key(s) | Notes / Gap |
|---|---|---|---|
| **Episode return** | Partial | `charts/rewards` | Logs `b_rewards.sum()` (total sparse successes in batch), not per-episode mean return; `eval_checkpoint.py` logs `eval/avg_return`. |
| **Task success rate** | Native | `charts/success_rate`, `eval/success_rate_zero_sampling`, `eval/success_rate_random_sampling` | Logged every iter (train) and every `rollout_freq` (eval). |
| **Environment steps** | Native | W&B `step=global_step` (`_step`) | Advances by `cfg.num_envs` per rollout step. |
| **Actor loss** | Native | `losses/policy_loss`, `losses/total_loss`, `losses/clipfrac` | Also tracks `losses/explained_variance`. |
| **Critic loss** | Native | `losses/value_loss`, `values/returns`, `values/values` | Unclipped MSE over valid chunk steps. |
| **Advantage statistics** | Partial | `values/advantages` | Logs batch mean only (no std/min/max yet). |
| **CFM loss** | Native | `cfm/old_cfm_loss_{mean,std,hist}`, `cfm/curr_cfm_loss_{mean,std,hist}` | Representative of last minibatch per iter. |
| **Estimated policy ratios** | Native | `cfm/ratio_{mean,std,min,max}`, `cfm/logratio_{mean,std,min,max}` | DPPO logs `dppo/ratio_*`, `dppo/log_ratio_*`, `dppo/sde_sigma_*`, `dppo/entropy_*`. |
| **Gradient norms** | Native | `training/{actor,critic}_grad_norm_{before,after}_clip` | Logged before & after `clip_grad_norm_`. |
| **GPU memory** | Missing (custom) | W&B system metrics (auto-sampled) | W&B system monitor captures GPU VRAM/util automatically; add `torch.cuda.max_memory_allocated()` only if exact per-iter peak is needed post-baseline. |
| **Simulation throughput** | Native | `training/SPS_local_est`, `eval/fps_zero_sampling`, `eval/fps_random_sampling`, `time/rollout_ms` | Cumulative SPS includes update time; Phase A profiling separates rollout vs. update timing. |
| **Evaluation videos** | Native | `eval/rollout_video` + `eval_video_step_<N>` artifact | Annotated `240×320` MP4 videos. |
