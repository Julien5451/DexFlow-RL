# FPO++ Manipulation Codebase Architecture & Algorithm Walkthrough

This document maps every algorithmic component of **FPO++ (Flow Policy Optimization)** to its exact implementation in `fpo-control/manipulation_experiments/`, and explicitly distinguishes the general paper formulation ([arXiv:2602.02481](https://arxiv.org/abs/2602.02481)) from what the manipulation fine-tuning codebase actually executes.

> **Repository Separation:** `fpo-control/` contains two completely independent pipelines:
> - `isaaclab_experiments/` — From-scratch RL for locomotion & motion tracking in NVIDIA Isaac Lab (4096 GPU envs, uses ASPO).
> - `manipulation_experiments/` — **Our focus:** BC pretraining + online RL fine-tuning for vision-based robotic manipulation in Robosuite / DexMimicGen (30 CPU MuJoCo envs + GPU EGL rendering).

---

## 1. High-Level Pipeline Overview

```mermaid
flowchart LR
    A["HF LeRobot Dataset<br/>(Robomimic / DexMimicGen)"] --> B["pretrain_flow_bc.py<br/>Flow Matching BC (L2 velocity loss + EMA)"]
    B --> C["Pretrained Checkpoint<br/>policy/{config.json, model.safetensors}<br/>+ optimizer.pt (ema_state_dict)"]
    C --> D["finetune_online_rl.py<br/>Load EMA -> Freeze ViT -> Init Critic"]
    D --> E["Rollout Collection<br/>AsyncVectorEnv (30 MuJoCo EGL envs)<br/>16-step action chunks"]
    E --> F["Compute Old CFM Loss<br/>(8 MC (t, eps) pairs per chunk)<br/>+ GAE Advantages"]
    F --> G["PPO Minibatch Updates<br/>10 epochs x 8 minibatches<br/>Per-sample / Per-action Ratios"]
    G --> H["Eval (eval_all_ranks)<br/>Zero & Random Sampling<br/>+ Annotated MP4 + W&B"]
    G --> E
```

---

## 2. Component-by-Component Code Mapping

### 2.1 Flow Matching Policy & Model Architectures
- **Config:** `manipulation_experiments/src/flow_model_config.py` (`FlowMatchingConfig`, L25–209)
- **Policy wrapper:** `manipulation_experiments/src/flow_model.py` (`FlowMatchingPolicy`, L43–682)
- **Backbones:**
  - `src/flow_net_mlp.py` (`FlowMatchingMLPModel`, L56–288) — **Used by all 5 official base policies** (`mlp_dims=[1024, 1024, 1024]`, Mish activations, sinusoidal time embedding `dim=32`). Input is flat concatenation `[x_t_flat (horizon * action_dim), t_emb (32), obs_cond]`.
  - `src/flow_net_unet.py` (`FlowMatchingUnetModel`) & `src/flow_net_residual_mlp.py` (`FlowMatchingResidualMLPModel`) — Supported in code, **not used** in the official 5-task benchmark.
  - `src/vit.py` (`VitEncoder` / `MinVit`, L50–235) — Lightweight 1-layer ViT (`depth=1`, `embed_dim=128`, `num_heads=4`, `PatchEmbed2`: `Conv2d(3->128, k=8, s=4)` + `ReLU` + `Conv2d(128->128, k=3, s=2)`). For `84×84` images, produces `9×9 = 81` patches → flattened `repr_dim = 81 × 128 = 10,368` per camera (`src/vit.py` L118–125).
    - **Hardware constraint (`src/vit.py` L152):** `MultiHeadAttention.forward` enforces `with torch.backends.cuda.sdp_kernel(enable_math=False):`, requiring a CUDA GPU supporting Flash or Memory-Efficient SDPA (cannot fall back to math SDPA on CPU or legacy GPUs).
  - `src/noise_injection_network.py` (`NoiseInjectionNetwork`, L11–126) — 2-layer MLP (`[256, 256]`, LayerNorm, Tanh) predicting state-dependent per-timestep/per-dim SDE noise $\sigma \in [\text{min\_noise}, \text{max\_noise}]$ for **DPPO Learned Noise** only.
- **Normalization:** LeRobot `Normalize` and `Unnormalize` (`MEAN_STD` for visual, state, and action features) stored inside the policy state dict (`src/flow_model.py` L92–94).
- **Flow Formulation & ODE Sampling (`src/flow_model.py`):**
  - **Interpolation convention (`get_cfm_loss`, L579):**
    $$x_t = (1 - t) x_0 + t x_1, \quad t \sim \mathcal{U}(0, 1), \quad x_1 = \epsilon \sim \mathcal{N}(0, I)$$
    where $t=0$ is the clean action chunk $x_0$ and $t=1$ is pure Gaussian noise $x_1$. Target velocity (`cfm_loss_mode="u"`, L605) is $u = x_1 - x_0$.
  - **Inference via Euler integration (`predict_action_chunk`, L254–335):**
    - Schedule (`get_schedule`, L196–198): `torch.linspace(1.0, 0.0, sampling_steps + 1)` with `sampling_steps=10` ($dt = -0.1$).
    - Initialization (L266–269): `zero_sampling=True` sets $x_1 = \mathbf{0}$ (deterministic); `zero_sampling=False` samples $x_1 \sim \mathcal{N}(0, I)$ (stochastic).
    - Euler step (L318): $x_{t+dt} = x_t + v_\theta(x_t, t, o) \cdot dt$. If `sde_sampling=True` (DPPO), adds $\sigma \cdot \mathcal{N}(0, I)$ at each flow step (L319–321) and records the intermediate trajectory `mdp_x_t_path` (L322).
  - **Action Chunk Buffering (`select_action`, L200–251):** Maintains per-environment `deque(maxlen=n_action_steps)` queues (`action_buffers` and `mdp_x_t_path_buffers`), replanning only for environments whose queues are empty.

---

### 2.2 Behavior Cloning Pretraining
- **Entry point:** `manipulation_experiments/pretrain_flow_bc.py`
- **Launch script:** `manipulation_experiments/scripts/run_pretrain_base_policies.sh`
- **Details:**
  - Loads HuggingFace LeRobot datasets (`ankile/robomimic-mh-{can,square}-image`, `ankile/dexmg-two-arm-{box-cleanup,lift-tray,threading}`).
  - Optimizes standard L2 velocity CFM loss (`flow_network_output_param="u"`, `cfm_loss_mode="u"`, `cfm_loss_use_huber=False`) via `policy.get_cfm_loss(batch)` (L1118–1124).
  - Shared hyperparameters: `mlp_dims=[1024, 1024, 1024]`, `vision_backbone=vit`, `horizon=16`, `n_action_steps=8`, `sampling_steps=10`, `batch_size=512`, `lr=1e-4`, `lr_backbone=1e-5`, `weight_decay=1e-6`, `grad_clip_norm=25`, `ema_power=0.995`, geometric image augmentations enabled (added in vendored `thirdparty/lerobot/lerobot/common/datasets/transforms.py`, see `thirdparty/lerobot/CHANGES.txt`).
  - Saves `policy/{config.json, model.safetensors}` and `optimizer.pt` (which holds `ema_state_dict`).

---

### 2.3 FPO++ Policy Gradient Objective & Per-Sample vs. Per-Action CFM-Loss Ratios
- **CFM Loss Computation:** `src/flow_model.py` (`forward_fpo` L508–555; `get_cfm_loss` L556–647; `_compute_squared_error` L665–681)
- **Surrogate & Ratio Computation:** `finetune_online_rl.py` (L803–806, L1023–1040, L1181–1235)

1. **Modified Huber CFM Loss (`src/flow_model.py` L665–681):**
   - When `cfm_loss_use_huber=True` (**FPO++**), element-wise error uses a scaled Huber loss matching MSE inside $|e| \le \delta$:
     $$\ell_\delta(e) = \begin{cases} e^2 & |e| \le \delta \\ 2\delta |e| - \delta^2 & |e| > \delta \end{cases}$$
   - When `cfm_loss_use_huber=False` (**Vanilla FPO**), uses standard MSE $e^2$.
   - Averaged over the action dimension `D` (`cfm_loss.mean(-1)` at L550) to produce shape `(T, B, n_action_samples)`.
2. **Monte Carlo Sampling at Rollout Time (`finetune_online_rl.py` L1027–1039):**
   - At the end of every `n_action_steps=16` chunk, `forward_fpo` draws `n_action_samples=8` pairs $(\tau_j, \epsilon_j)$ per chunk:
     - `cfm_loss_t`: shape `(B * 8, 1, 1)` — one scalar flow time $\tau_j \in [0, 1]$ shared across the 16 steps of the chunk.
     - `cfm_loss_eps`: shape `(B * 8, 16, D)` — Gaussian noise per step and action dimension.
   - Evaluates the behavior policy's `old_cfm_loss` and stores `(old_cfm_loss, t, eps)` on CPU.
3. **Chunk-Level Aggregation & Ratio Construction (`finetune_online_rl.py` L1181–1232):**
   - Re-evaluates `curr_cfm_loss` under the updated actor with the **exact same stored** $(\tau_j, \epsilon_j)$ (L1192–1194).
   - Optional straight-through estimator (STE) clamping (`clamp_ste`, L206–208):
     - `old_cfm_loss = clamp_ste(old_cfm_loss, max=cfg.clamp_old_cfm_loss)` (L1200–1202; `4` on Can/Box/Tray/Threading, `None` on Square & Vanilla FPO).
   - Masks out post-termination steps (`valid_idx_mask_in_chunk`, L1171) and **sums** valid losses across the 16-step chunk when `do_chunk_level_ppo=True` and `do_average_cfm_loss_in_chunk=False` (L1204–1212).
   - **Per-Sample vs. Per-Action Ratio (`cfm_loss_average_group_size`, L803–804 & L1197–1220):**
     - `group_size = n_action_samples if cfg.cfm_loss_average_group_size == -1 else cfg.cfm_loss_average_group_size`
     - `n_groups = n_action_samples // group_size`
     - Reshapes `(B, T, 8)` → `(B, T, n_groups, group_size)`, sums over `T`, averages over `group_size` (`dim=-1`), then computes:
       $$\log \hat{\rho} = \mathcal{L}_{\text{CFM}}^{\text{old}} - \mathcal{L}_{\text{CFM}}^{\text{curr}}, \qquad \hat{\rho} = \exp(\text{clamp\_ste}(\log \hat{\rho}, \pm c))$$
     - **FPO++ (`cfm_loss_average_group_size=1`):** `n_groups=8, group_size=1` → **8 independent per-sample ratios** per action chunk (reduces gradient variance, increases effective sample count).
     - **Vanilla FPO (`cfm_loss_average_group_size=-1`):** `n_groups=1, group_size=8` → averages all 8 CFM losses *before* exponentiating into **1 per-action ratio** per chunk.
   - **Chunk-level advantage alignment (L1221):** `mb_advantages = mb_advantages[:, 0:1]` — uses the GAE advantage at the **first** step of the chunk and broadcasts it across `n_groups`.

---

### 2.4 DPPO Baselines (Adapted to the Same Flow Policy)
- **Implementation:** `src/flow_model.py` (`forward_dppo` L343–457, `get_sde_sigma` L458–480) + `finetune_online_rl.py` (L1236–1276).
- Treats the 10-step stochastic Euler-Maruyama SDE trajectory `mdp_x_t_path` as a Gaussian Markov chain, computing exact Gaussian transition log-probabilities for each flow step:
  - **DPPO Fixed Noise:** `loss_mode="dppo"`, `learn_sde_sigma=False`, constant `sde_sigma` (`0.3` for Can/Square, `0.24` for Box/Tray/Threading).
  - **DPPO Learned Noise:** `loss_mode="dppo"`, `learn_sde_sigma=True`, trains `NoiseInjectionNetwork` with bounded $\sigma \in [\text{min}, \text{max}]$ and entropy bonus (`entropy_loss_coef=0.001`).
- Sums valid log-probs over the chunk (`dim=1`), normalizes `log_ratio` by `dppo_norm_factor * horizon` (L1271), and applies standard PPO clipping.

---

### 2.5 Trust Region Implementation: PPO vs. SPO vs. ASPO
- **Implementation:** `finetune_online_rl.py` L1297–1325.
  - **`ppo`:** Standard clipped surrogate $\mathcal{L}_{\text{PPO}} = \mathbb{E}\left[\max(-A \hat{\rho},\; -A\,\text{clip}(\hat{\rho}, 1-\epsilon, 1+\epsilon))\right]$ with tight `clip_coef` (`0.01`–`0.03`).
  - **`spo`:** Quadratic trust-region penalty $\mathcal{L}_{\text{SPO}} = -\mathbb{E}\left[A \hat{\rho} - \frac{|A|}{2\epsilon_{\text{spo}}}(\hat{\rho} - 1)^2\right]$ (`spo_clip_coef=0.01`).
  - **`aspo`:** Asymmetric surrogate — applies `ppo_obj` when $A > 0$ and `spo_obj` when $A \le 0$ via `torch.where(mb_advantages > 0, ppo_obj, spo_obj).mean()` (L1302–1319). Note the inline comment at L1308–1312 confirming a fix so `ppo_obj` stays element-wise before `torch.where`.

---

### 2.6 Critic & Advantage Estimation
- **Critic Network (`finetune_online_rl.py` L163–175):** 3-layer MLP `Linear(global_obs_dim, 512) -> ReLU -> Linear(512, 256) -> ReLU -> Linear(256, 1)`.
  - Shares the actor's **frozen** observation encoder (`actor_module.model.encode_observations`, L765–768 & L1177).
  - Trained with unclipped MSE (`clip_vloss=False`, `vf_coef=1.0`, AdamW `lr=1e-4`), masked to valid pre-termination steps (`v_loss[valid_idx_mask_in_chunk == 1].mean()`, L1334).
  - **Critic Warmup (`n_iterations_train_only_value=1`, L1338):** Iteration 1 trains **only the critic** (`policy_loss = 0.0`); actor updates begin at Iteration 2.
- **Advantage Estimation (`calculate_advantage`, L178–203):**
  - Standard per-environment-step GAE($\gamma, \lambda$) with `gae_lambda=0.99`, `truncation_as_done=True`, and task-specific `discount` ($\gamma \in \{0.99, 0.995, 0.999\}$).
  - Minibatch advantage normalization (`norm_adv=True`, synchronized across DDP ranks at L1280–1295).

---

### 2.7 Rollout Collection & Simulation Wrapper
- **Environment wrapper:** `manipulation_experiments/src/dexmg_env.py` (`RobosuiteGymWrapper` L46–532, `VectorizedEnvWrapper` L562–622, `create_vectorized_env` L624–716).
  - Uses `robosuite.make(...)` with `has_renderer=False`, `has_offscreen_renderer=True`, `renderer="mujoco"`, `control_freq=20`, `camera_heights=84`, `camera_widths=84`, `MUJOCO_EGL_DEVICE_ID` set per worker.
  - Forces `ik_input_ref_frame = "world"` on composite controllers (L170–171).
  - **Sparse binary reward & early termination (L312–314):** `success = (reward == 1.0)` sets `terminated=True`; timeout sets `truncated=True`.
  - **Vectorization (L686–702):** `gym.vector.AsyncVectorEnv(..., shared_memory=True, copy=True, context="spawn", autoreset_mode=SAME_STEP)` in production; `SyncVectorEnv` when `--debug True`.
- **Collection loop (`finetune_online_rl.py` L957–1057):**
  - `reset_every_iteration=True` resets all 30 envs each iteration.
  - Collects `data_collection_steps=1600` steps × `num_envs=30` = **48,000 env steps/iteration** (`3,000` chunks of length 16).
  - All rollout tensors are stored on **CPU RAM** (L906–925) and transferred to GPU per minibatch (`num_minibatches=8` → `375` chunks/minibatch, `update_epochs=10`).

---

### 2.8 Checkpoint Loading, Evaluation & Logging
- **Checkpoint Loading:**
  - `finetune_online_rl.py` (L609–687): Rank 0 loads from `--base_policy_local_path` (recommended: Google Drive folder) or W&B artifact, reads `policy/config.json`, `policy/model.safetensors`, and `optimizer.pt` (`ema_state_dict`), broadcasts to all ranks via `dist.broadcast_object_list`, and copies EMA weights into `actor.model` when `--load-ema True`.
  - `eval_checkpoint.py` (L393–468): Standalone evaluator supporting `--local_checkpoint_path` or `--wandb_run_id`.
- **Evaluation (`finetune_online_rl.py` `eval_all_ranks` L346–459 & L1519–1621):**
  - Triggers at Iteration 1, every `rollout_freq=2` iterations, and final iteration.
  - Deep-copies actor, evaluates **both** `zero_sampling=True` (200 eps) and `zero_sampling=False` (200 eps) = **400 total eval episodes per eval cycle**.
  - Renders `240×320` frames via `env.render()`, annotates with PIL text, writes MP4 via `imageio` (ffmpeg), and uploads both video and checkpoints (`step_<N>`, `latest`, `best`) to W&B.

---

## 3. Paper vs. Manipulation Code: Critical Differences & Codebase Quirks

| Topic | Paper / General FPO++ Description | Actual `manipulation_experiments/` Implementation | Engineering Impact |
|---|---|---|---|
| **Trust Region (`ASPO` vs `PPO`)** | Paper highlights **ASPO** (asymmetric PPO/SPO) as a core component of FPO++ (essential for from-scratch RL in `isaaclab_experiments/`). | **All 5 main manipulation benchmark FPO++ runs use `--trust_region_mode ppo`**, NOT `aspo` (`README.md` L154, `scripts/run_main_benchmark.sh` L122). ASPO hurts BC fine-tuning and is only tested in Experiment 3 ablation (`run_fpo_ablation.sh`). | Do **not** enable `aspo` for the primary manipulation reproduction; keep `trust_region_mode=ppo`. |
| **Huber Loss & STE Clamping** | Paper focuses conceptually on per-sample ratios and trust region stability. | Manipulation FPO++ relies heavily on **modified Huber CFM loss** (`cfm_loss_use_huber=True`, $\delta \in \{0.1, 0.5, 1.0\}$) + **STE clamping** (`clamp_old_cfm_loss=4`, `clamp_logratio=5`, except Square = `None`). Vanilla FPO disables both. | Must preserve exact per-task Huber $\delta$ and clamping flags for faithful reproduction. |
| **Action Execution Horizon** | Base BC policies are pretrained with `horizon=16`, `n_action_steps=8`. | RL fine-tuning overrides `--n_action_steps 16` (`reproduce.md` L227, `finetune_online_rl.py` L694–698) so full 16-step chunks execute open-loop. | Expect a slight shift between BC evaluation (`n_action_steps=8`) and RL chunk execution (`n_action_steps=16`). |
| **Single-GPU DDP Requirement (Bug)** | `reproduce.md` states all runs use `--distributed True`. | Running with `--distributed False` **crashes at `finetune_online_rl.py:1073`** (`UnboundLocalError: episodes_global` is only assigned inside `if is_ddp:`). Also DDP sets `actor.ema_model = None` (L773). | **Always** launch single-GPU training with `torchrun --nproc_per_node=1 finetune_online_rl.py --distributed True`. |
| **`num_iterations` vs. Actual Loop Bound (Quirk)** | `total_timesteps` is 5M (Can/Box) or 8M (Square/Tray/Threading). | L822 computes `num_iterations = total_timesteps // batch_size` (using chunks = 3000 → displays `1666`), **but** the actual `while` loop (L949) terminates at `iteration * 1600 * 30 >= total_timesteps` = **`105` iterations (5M)** or **`167` iterations (8M)**! | Crucial for runtime planning: a 5M run is **105 iterations** (not 1666), with **~53 eval cycles** at `rollout_freq=2`. |
| **Wasted DPPO Forward Pass in FPO Mode (Quirk)** | FPO++ does not use DPPO log-probs. | `finetune_online_rl.py` L1044–1046 still computes `get_log_prob_and_entropy` (10 Euler forward passes/chunk) during rollout collection even when `loss_mode="fpo"`. | Minor compute overhead (~2–5% of iteration time); leave untouched for baseline fidelity. |
| **`eval_checkpoint.py --save_video False` Crash (Bug)** | `--save_video` is a boolean CLI option. | When `save_video=False`, `episode_frames[env_idx]` is empty, so `eval_checkpoint.py:226` (`episode_frames[env_idx].pop(-1)`) raises `IndexError`. | Always keep `--save_video True` when running `eval_checkpoint.py`. |
| **Unused `target_kl` / `early_stop`** | Config exposes `target_kl=0.1`. | `early_stop` (L1148, L1371) is never set to `True`; all 10 epochs always run. | No KL early stopping occurs in the official code. |
| **W&B Default Entity** | `reproduce.md` refers to `SOME-WANDB-ENTITY`. | Scripts default to `--wandb_entity far-wandb` (private Amazon FAR entity). | External users must pass `--wandb_entity <your_entity>` and `--base_policy_local_path`. |
