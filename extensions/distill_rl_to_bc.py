#!/usr/bin/env python
"""
Phase F — Track 5C: RL-to-BC Policy Self-Distillation & Data Flywheel (TwoArmThreading).

Closes the RL-to-IL data flywheel loop without modifying any file inside `fpo-control/`:
  Stage 1 (Collect & Filter):
    Roll out the converged FPO++ teacher (`threading_fpo++_7.2M`, Zero SR=92.5%, Rand SR=52.5%)
    to collect N verified 100%-successful trajectories (`R == 1.0`), mixing deterministic
    `zero_sampling=True` rollouts with low-temperature (`sigma=0.25`) successful rollouts
    for broader state-manifold coverage. Saves compact uint8 frames + states + actions.
  Stage 2 (Supervised CFM Self-Distillation):
    Train student FlowMatchingPolicies via standard velocity-prediction CFM loss on the
    filtered RL rollouts (reusing exact frozen Normalize/Unnormalize buffers, EMA 0.995,
    and optional geometric image augmentations) across controlled arms:
      1. `Student_FPOInit_FrozenViT`   (init from FPO++ teacher, ViT frozen)
      2. `Student_FPOInit_UnfrozenViT` (init from FPO++ teacher, ViT unfrozen lr_backbone=1e-5)
      3. `Student_BCInit_UnfrozenViT`  (init from Base BC 6vqrn614_step_10000, ViT unfrozen)
  Stage 3 (Multi-Axis Evaluation):
    Evaluates Teacher (`FPO++ 7.2M`) + all distilled students on:
      - Zero-Sampling SR vs Random-Sampling SR (collapsing the 40% gap!)
      - Few-Step ODE Inference Acceleration (sampling_steps K in {1, 2, 5, 10}) + B=1 GPU latency
      - ODE Trajectory Straightness & Executed Action Smoothness (Jerk ||Delta^2 a_t||_2)
      - Closed-Loop Execution Horizon Recovery (H=8 vs H=16)

Does NOT modify any file inside `fpo-control/`.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import multiprocessing as mp
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T_v2
import tyro

REPO_MANIP_DIR = os.environ.get(
    "FPO_MANIP_DIR",
    str(Path(__file__).resolve().parent.parent / "fpo-control" / "manipulation_experiments"),
)
if REPO_MANIP_DIR not in sys.path:
    sys.path.insert(0, REPO_MANIP_DIR)

from eval_checkpoint import load_policy
from lerobot.common.constants import ACTION
from src.dexmg_env import VectorizedEnvWrapper, create_vectorized_env
from src.flow_model import FlowMatchingPolicy

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)


# =============================================================================
# Helper: Custom Flow ODE Rollout with Temperature sigma & Straightness Metrics
# =============================================================================

@torch.no_grad()
def predict_chunk_with_metrics(
    policy: FlowMatchingPolicy,
    batch: Dict[str, torch.Tensor],
    sampling_steps: int,
    zero_sampling: bool = False,
    noise_std: float = 1.0,
) -> Tuple[torch.Tensor, float]:
    """Run Euler ODE integration with arbitrary `sampling_steps` and proposal `noise_std`,
    returning (unnormalized_actions [B, H, D], mean_ode_straightness in (0, 1]).

    Straightness = ||x_0 - x_1||_2 / sum_{k=0}^{K-1} ||x_{t_{k+1}} - x_{t_k}||_2
    (1.0 = perfectly straight rectified OT flow trajectory).
    """
    policy.eval()
    norm_batch = policy.normalize_inputs(batch)
    obs_cond = policy.model.encode_observations(norm_batch)
    B = obs_cond.shape[0]
    H = policy.config.horizon
    D = policy.model.action_dim
    device = obs_cond.device

    if zero_sampling or noise_std <= 0.0:
        x_t = torch.zeros((B, H, D), device=device)
    else:
        x_t = torch.randn((B, H, D), device=device) * float(noise_std)
    x_init = x_t.clone()

    t_path = torch.linspace(1.0, 0.0, int(sampling_steps) + 1, device=device)
    path_len = torch.zeros(B, device=device)

    for i in range(int(sampling_steps)):
        t_cur = t_path[i]
        t_next = t_path[i + 1]
        dt = t_next - t_cur  # negative
        time_emb = policy.model.diffusion_step_encoder(torch.tensor([t_cur], device=device)).expand(B, -1)
        net_out = policy.config.mlp_output_scale * policy.model(x_t, time_emb, obs_cond)
        if policy.config.transported_clip_value is not None:
            net_out = net_out.clamp(-policy.config.transported_clip_value, policy.config.transported_clip_value)

        if policy.config.flow_network_output_param == "u":
            vel = net_out
        else:
            vel = (x_t - net_out) / t_cur if t_cur > 1e-5 else torch.zeros_like(x_t)

        step_vec = vel * dt
        path_len += step_vec.reshape(B, -1).norm(dim=-1)
        x_t = x_t + step_vec

    direct_dist = (x_t - x_init).reshape(B, -1).norm(dim=-1)
    straightness = float((direct_dist / (path_len + 1e-8)).clamp(0.0, 1.0).mean().item())

    actions = policy.config.actor_scale * x_t
    actions = policy.unnormalize_outputs({ACTION: actions})[ACTION]
    return actions, straightness


# =============================================================================
# Stage 1: Filtered High-Success RL Rollout Collection
# =============================================================================

def collect_successful_episodes(
    teacher: FlowMatchingPolicy,
    env: VectorizedEnvWrapper,
    image_keys: List[str],
    target_zero_eps: int,
    target_lowtemp_eps: int,
    lowtemp_sigma: float = 0.25,
    n_action_steps: int = 16,
    sampling_steps: int = 10,
) -> Dict[str, Any]:
    """Collect verified 100%-successful (`reward == 1.0`) episodes from teacher policy."""
    teacher.eval()
    num_envs = env.num_envs
    episodes: List[Dict[str, Any]] = []

    phases = [
        ("zero", True, 0.0, int(target_zero_eps)),
        (f"sigma_{lowtemp_sigma:.2f}", False, float(lowtemp_sigma), int(target_lowtemp_eps)),
    ]

    stats = {}
    for phase_name, z_samp, n_std, target_n in phases:
        if target_n <= 0:
            continue
        logger.info(
            f"[Stage 1 Collect | {phase_name}] Collecting {target_n} verified successful episodes "
            f"(zero_sampling={z_samp}, noise_std={n_std}, H={n_action_steps})..."
        )
        obs, _ = env.reset()
        queues: List[deque] = [deque() for _ in range(num_envs)]

        cur_imgs: List[Dict[str, List[np.ndarray]]] = [
            {k: [] for k in image_keys} for _ in range(num_envs)
        ]
        cur_states: List[List[np.ndarray]] = [[] for _ in range(num_envs)]
        cur_actions: List[List[np.ndarray]] = [[] for _ in range(num_envs)]

        collected_here = 0
        attempted_here = 0
        t0 = time.perf_counter()

        while collected_here < target_n:
            need = [i for i in range(num_envs) if len(queues[i]) == 0]
            if need:
                sub = {k: v[need] for k, v in obs.items()}
                chunks, _ = predict_chunk_with_metrics(
                    teacher, sub, sampling_steps=sampling_steps, zero_sampling=z_samp, noise_std=n_std
                )
                for loc_i, env_id in enumerate(need):
                    queues[env_id].extend(chunks[loc_i, :n_action_steps, :])

            action = torch.stack([queues[i].popleft() for i in range(num_envs)], dim=0)

            # Record current obs (compact uint8 images + float32 state) and executed action
            state_np = obs["observation.state"].detach().cpu().numpy()
            act_np = action.detach().cpu().numpy()
            imgs_u8 = {
                k: (obs[k].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                for k in image_keys
            }
            for i in range(num_envs):
                cur_states[i].append(state_np[i])
                cur_actions[i].append(act_np[i])
                for k in image_keys:
                    cur_imgs[i][k].append(imgs_u8[k][i])

            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated | truncated

            if any(done):
                done_ids = torch.where(done)[0]
                for idx_t in done_ids:
                    idx = int(idx_t.item())
                    queues[idx].clear()
                    attempted_here += 1
                    is_success = float(reward[idx].item()) == 1.0
                    if is_success and collected_here < target_n:
                        ep_dict = {
                            "source": phase_name,
                            "length": len(cur_actions[idx]),
                            "state": np.stack(cur_states[idx], axis=0).astype(np.float32),
                            "action": np.stack(cur_actions[idx], axis=0).astype(np.float32),
                            "images": {
                                k: np.stack(cur_imgs[idx][k], axis=0)  # (T, C, H, W) uint8
                                for k in image_keys
                            },
                        }
                        episodes.append(ep_dict)
                        collected_here += 1
                        if collected_here % 25 == 0 or collected_here == target_n:
                            sr_now = collected_here / max(1, attempted_here)
                            logger.info(
                                f"  [{phase_name}] {collected_here}/{target_n} kept "
                                f"(teacher SR={sr_now*100:.1f}% over {attempted_here} attempts, "
                                f"{time.perf_counter()-t0:.1f}s)"
                            )
                    cur_states[idx] = []
                    cur_actions[idx] = []
                    cur_imgs[idx] = {k: [] for k in image_keys}

        stats[phase_name] = {
            "kept_episodes": collected_here,
            "attempted_episodes": attempted_here,
            "teacher_sr": float(collected_here / max(1, attempted_here)),
            "elapsed_sec": float(time.perf_counter() - t0),
        }

    total_frames = sum(e["length"] for e in episodes)
    logger.info(
        f"[Stage 1 Complete] Saved {len(episodes)} verified successful episodes ({total_frames:,} frames)!"
    )
    return {
        "image_keys": image_keys,
        "episodes": episodes,
        "stats": stats,
        "total_frames": total_frames,
    }


# =============================================================================
# Stage 2: Flat In-Memory Batch Sampler (Zero spawn-IPC Pickling!) + GPU Aug
# =============================================================================

class FlatEpisodeChunkStore:
    """Packs all episodes into flat contiguous CPU tensors for zero-copy vectorized
    minibatch slicing (no multiprocessing/spawn pickling of multi-GB arrays) with
    fast GPU-side torchvision.transforms.v2 augmentation.
    """

    def __init__(
        self,
        episodes: List[Dict[str, Any]],
        image_keys: List[str],
        horizon: int = 16,
    ):
        self.image_keys = list(image_keys)
        self.horizon = int(horizon)

        states_list: List[np.ndarray] = []
        chunks_list: List[np.ndarray] = []
        pad_list: List[np.ndarray] = []
        imgs_lists: Dict[str, List[np.ndarray]] = {k: [] for k in self.image_keys}

        for ep in episodes:
            T = int(ep["length"])
            st = ep["state"]   # (T, D_s)
            ac = ep["action"]  # (T, D_a)
            states_list.append(st)
            for k in self.image_keys:
                imgs_lists[k].append(ep["images"][k])

            # Pre-build padded action chunks (T, H, D_a) and action_is_pad (T, H)
            D_a = ac.shape[-1]
            ac_pad = np.concatenate([ac, np.repeat(ac[-1:], self.horizon - 1, axis=0)], axis=0)
            ep_chunks = np.empty((T, self.horizon, D_a), dtype=np.float32)
            ep_is_pad = np.zeros((T, self.horizon), dtype=bool)
            for t in range(T):
                ep_chunks[t] = ac_pad[t : t + self.horizon]
                rem = T - t
                if rem < self.horizon:
                    ep_is_pad[t, rem:] = True
            chunks_list.append(ep_chunks)
            pad_list.append(ep_is_pad)

        self.states = torch.from_numpy(np.concatenate(states_list, axis=0).astype(np.float32))
        self.action_chunks = torch.from_numpy(np.concatenate(chunks_list, axis=0).astype(np.float32))
        self.action_is_pad = torch.from_numpy(np.concatenate(pad_list, axis=0))
        self.images_u8: Dict[str, torch.Tensor] = {
            k: torch.from_numpy(np.concatenate(imgs_lists[k], axis=0))  # (N, C, H, W) uint8
            for k in self.image_keys
        }
        self.num_samples = int(self.states.shape[0])

    def __len__(self) -> int:
        return self.num_samples

    def sample_batch_to_device(
        self,
        indices: torch.Tensor,
        device: str,
        gpu_aug: Optional[nn.Module] = None,
    ) -> Dict[str, torch.Tensor]:
        batch: Dict[str, torch.Tensor] = {
            "observation.state": self.states[indices].to(device, non_blocking=True),
            ACTION: self.action_chunks[indices].to(device, non_blocking=True),
            "action_is_pad": self.action_is_pad[indices].to(device, non_blocking=True),
        }
        for k in self.image_keys:
            imgs = self.images_u8[k][indices].to(device, non_blocking=True).float().div_(255.0)
            if gpu_aug is not None:
                imgs = gpu_aug(imgs)
            batch[k] = imgs
        return batch


def distill_student(
    name: str,
    init_checkpoint: Path,
    init_load_ema: bool,
    freeze_vision_encoder: bool,
    store: FlatEpisodeChunkStore,
    enable_geo_aug: bool,
    steps: int,
    batch_size: int,
    lr: float,
    lr_backbone: float,
    grad_clip_norm: float,
    ema_power: float,
    device: str,
    save_dir: Path,
) -> Tuple[FlowMatchingPolicy, Dict[str, Any]]:
    """Train a student FlowMatchingPolicy via supervised CFM velocity loss on filtered RL episodes."""
    logger.info("=" * 84)
    logger.info(
        f"[Stage 2 Distill] Training {name} | init={init_checkpoint} (ema={init_load_ema}) | "
        f"freeze_vit={freeze_vision_encoder} | steps={steps} | bs={batch_size} | lr={lr} | lr_bb={lr_backbone}"
    )
    logger.info("=" * 84)

    policy = load_policy(init_checkpoint, device=device, load_ema=init_load_ema)
    policy.config.flow_network_output_param = "u"
    policy.config.cfm_loss_mode = "u"
    policy.config.cfm_loss_use_huber = False
    policy.config.ema_power = float(ema_power)

    # [Audit Fix 5] Pass explicit decay=float(ema_power) with use_ema_warmup=False!
    # (In diffusers==0.34, passing only power=0.995 silently defaulted to decay=0.9999!)
    from diffusers import EMAModel
    policy.ema_model = EMAModel(
        policy.model.parameters(),
        decay=float(ema_power),
        use_ema_warmup=False,
        model_cls=type(policy.model),
        model_config=None,
    )
    policy.ema_model.to(device)

    for p in policy.model.vision_encoder.parameters():
        p.requires_grad = not freeze_vision_encoder

    trainable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in policy.parameters())
    logger.info(f"  Trainable params: {trainable_params:,} / {total_params:,}")

    head_params = [
        p for n, p in policy.named_parameters()
        if (not n.startswith("model.vision_encoder")) and p.requires_grad
    ]
    bb_params = [
        p for n, p in policy.named_parameters()
        if n.startswith("model.vision_encoder") and p.requires_grad
    ]
    param_groups = [{"params": head_params, "lr": lr}]
    if bb_params:
        param_groups.append({"params": bb_params, "lr": lr_backbone})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-6)
    # Proportional cosine decay (1.0 -> 0.1) so BOTH head (1e-4->1e-5) and backbone (1e-5->1e-6) decay cleanly
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(s, steps) / max(1, steps))),
    )

    gpu_aug = None
    if enable_geo_aug:
        # [Audit Fix 5] Per-sample independent GPU affine + photometric jitter (not batch-shared!)
        def _per_sample_gpu_aug(x: torch.Tensor) -> torch.Tensor:
            orig_5d = x.ndim == 5
            if orig_5d:
                b0, t0, ch, hh, ww = x.shape
                x = x.reshape(b0 * t0, ch, hh, ww)
            bsz, ch, hh, ww = x.shape
            dev, dt = x.device, x.dtype
            apply_geo = (torch.rand(bsz, device=dev) < 0.5).to(dt)
            angle = (torch.rand(bsz, device=dev, dtype=dt) * 2.0 - 1.0) * (6.0 * math.pi / 180.0) * apply_geo
            scale = 1.0 + ((torch.rand(bsz, device=dev, dtype=dt) * 2.0 - 1.0) * 0.05) * apply_geo
            tx = (torch.rand(bsz, device=dev, dtype=dt) * 2.0 - 1.0) * 0.08 * apply_geo
            ty = (torch.rand(bsz, device=dev, dtype=dt) * 2.0 - 1.0) * 0.08 * apply_geo
            ca, sa = torch.cos(angle) / scale, torch.sin(angle) / scale
            theta = torch.zeros((bsz, 2, 3), device=dev, dtype=dt)
            theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = ca, -sa, tx
            theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sa, ca, ty
            grid = torch.nn.functional.affine_grid(theta, x.size(), align_corners=False)
            out = torch.nn.functional.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
            apply_col = (torch.rand(bsz, 1, 1, 1, device=dev) < 0.4).to(dt)
            bright = 1.0 + (torch.rand(bsz, 1, 1, 1, device=dev, dtype=dt) * 0.30 - 0.15) * apply_col
            contrast = 1.0 + (torch.rand(bsz, 1, 1, 1, device=dev, dtype=dt) * 0.30 - 0.15) * apply_col
            mean = out.mean(dim=(2, 3), keepdim=True)
            out = ((out - mean) * contrast + mean) * bright
            out = out.clamp(0.0, 1.0)
            return out.reshape(b0, t0, ch, hh, ww) if orig_5d else out
        gpu_aug = _per_sample_gpu_aug

    policy.train()
    if freeze_vision_encoder:
        policy.model.vision_encoder.eval()

    losses_log: List[Dict[str, float]] = []
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    n_total = len(store)
    perm = torch.randperm(n_total)
    cursor = 0

    for step in range(1, int(steps) + 1):
        if cursor + batch_size > n_total:
            perm = torch.randperm(n_total)
            cursor = 0
        idx_batch = perm[cursor : cursor + batch_size]
        cursor += batch_size

        batch = store.sample_batch_to_device(idx_batch, device=device, gpu_aug=gpu_aug)
        optimizer.zero_grad(set_to_none=True)
        loss, _ = policy.get_cfm_loss(batch)
        # [Audit Fix 5] Upstream flow_model.py:640-642 divides by mask.sum() missing action_dim D
        if "action_is_pad" in batch:
            loss = loss / float(batch["action"].shape[-1])
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip_norm).item())
        optimizer.step()
        scheduler.step()
        policy.step_ema()

        if step == 1 or step % 200 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            step_ms = (elapsed / step) * 1000.0
            rec = {
                "step": step,
                "cfm_loss": round(float(loss.item()), 5),
                "grad_norm": round(gnorm, 4),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "step_ms": round(step_ms, 2),
            }
            losses_log.append(rec)
            logger.info(
                f"  [{name}] step {step:>4d}/{steps} | cfm_loss={rec['cfm_loss']:.4f} | "
                f"gnorm={rec['grad_norm']:.3f} | lr={rec['lr']:.2e} | {step_ms:.1f} ms/step"
            )

    train_sec = time.perf_counter() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    policy.enable_ema()
    policy.eval()

    pol_dir = save_dir / name / "policy"
    pol_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(pol_dir)
    logger.info(f"  Saved EMA distilled student policy to {pol_dir} ({train_sec:.1f}s, peak VRAM {peak_vram_gb:.2f} GiB)")

    meta = {
        "name": name,
        "init_checkpoint": str(init_checkpoint),
        "init_load_ema": init_load_ema,
        "freeze_vision_encoder": freeze_vision_encoder,
        "steps": steps,
        "batch_size": batch_size,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "train_sec": round(train_sec, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "final_cfm_loss": losses_log[-1]["cfm_loss"],
        "loss_curve": losses_log,
        "saved_policy_dir": str(pol_dir),
    }
    return policy, meta


# =============================================================================
# Stage 3: Multi-Axis Evaluation (Zero/Random, K-Step ODE, H=8/16, Latency, Jerk)
# =============================================================================

@torch.no_grad()
def benchmark_ode_latency_ms(
    policy: FlowMatchingPolicy,
    sample_obs: Dict[str, torch.Tensor],
    sampling_steps: int,
    warmup: int = 10,
    iters: int = 50,
) -> float:
    b1 = {k: v[:1] for k, v in sample_obs.items()}
    for _ in range(warmup):
        predict_chunk_with_metrics(policy, b1, sampling_steps=sampling_steps, zero_sampling=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        predict_chunk_with_metrics(policy, b1, sampling_steps=sampling_steps, zero_sampling=True)
    torch.cuda.synchronize()
    return float((time.perf_counter() - t0) * 1000.0 / iters)


def evaluate_policy_axis(
    policy: FlowMatchingPolicy,
    env: VectorizedEnvWrapper,
    num_episodes: int,
    n_action_steps: int,
    sampling_steps: int,
    zero_sampling: bool,
) -> Dict[str, float]:
    policy.eval()
    num_envs = env.num_envs
    obs, _ = env.reset()
    lat_ms = benchmark_ode_latency_ms(policy, obs, sampling_steps=sampling_steps)

    queues: List[deque] = [deque() for _ in range(num_envs)]
    ep_steps = [0] * num_envs
    ep_acts: List[List[np.ndarray]] = [[] for _ in range(num_envs)]
    all_succ: List[int] = []
    all_lens: List[int] = []
    all_jerks: List[float] = []
    straight_vals: List[float] = []

    t0 = time.perf_counter()
    while len(all_succ) < num_episodes:
        need = [i for i in range(num_envs) if len(queues[i]) == 0]
        if need:
            sub = {k: v[need] for k, v in obs.items()}
            chunks, straight = predict_chunk_with_metrics(
                policy, sub, sampling_steps=sampling_steps, zero_sampling=zero_sampling, noise_std=1.0
            )
            straight_vals.append(straight)
            for loc_i, env_id in enumerate(need):
                queues[env_id].extend(chunks[loc_i, :n_action_steps, :])

        action = torch.stack([queues[i].popleft() for i in range(num_envs)], dim=0)
        act_np = action.detach().cpu().numpy()
        for i in range(num_envs):
            ep_acts[i].append(act_np[i])

        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated | truncated
        for i in range(num_envs):
            ep_steps[i] += 1

        if any(done):
            done_ids = torch.where(done)[0]
            for idx_t in done_ids:
                idx = int(idx_t.item())
                queues[idx].clear()
                is_succ = float(reward[idx].item()) == 1.0
                if len(all_succ) < num_episodes:
                    all_succ.append(int(is_succ))
                    all_lens.append(ep_steps[idx])
                    a_arr = np.asarray(ep_acts[idx], dtype=np.float32)
                    if a_arr.shape[0] >= 3:
                        d2 = np.diff(a_arr, n=2, axis=0)
                        all_jerks.append(float(np.linalg.norm(d2, axis=1).mean()))
                ep_steps[idx] = 0
                ep_acts[idx] = []

    sr = float(np.mean(all_succ))
    se = float(np.sqrt(sr * (1.0 - sr) / max(1, len(all_succ))))
    return {
        "episodes": len(all_succ),
        "successes": int(sum(all_succ)),
        "success_rate": sr,
        "success_rate_se": se,
        "avg_len": float(np.mean(all_lens)),
        "ode_straightness": float(np.mean(straight_vals)) if straight_vals else 1.0,
        "action_jerk": float(np.mean(all_jerks)) if all_jerks else 0.0,
        "chunk_latency_ms": round(lat_ms, 2),
        "effective_hz": round(1000.0 * n_action_steps / max(lat_ms, 1e-6), 1),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def write_summary_md(rows: List[dict], collect_stats: Dict[str, Any], train_metas: List[dict], out_path: Path):
    lines = [
        "# Track 5C — RL-to-BC Policy Self-Distillation & Data Flywheel (`TwoArmThreading`)",
        "",
        "## 1. Filtered RL Rollout Collection",
        f"- Stats: `{json.dumps(collect_stats)}`",
        "",
        "## 2. Distilled Student Training Summary",
        "| Student | Init | Freeze ViT | Steps | Trainable Params | Final CFM Loss | Time (s) | Peak VRAM (GiB) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for m in train_metas:
        lines.append(
            f"| `{m['name']}` | `{Path(m['init_checkpoint']).name}` | {m['freeze_vision_encoder']} | "
            f"{m['steps']} | {m['trainable_params']:,} | {m['final_cfm_loss']:.4f} | {m['train_sec']:.1f} | {m['peak_vram_gb']:.2f} |"
        )
    lines += [
        "",
        "## 3. Multi-Axis Evaluation (`Zero` vs `Random`, `K`-Step ODE, `H=8` vs `H=16`)",
        "",
        "| Policy | `H` | ODE Steps `K` | Sampling | Eps | Success Rate (%) | SE (%) | Avg Len | ODE Straightness | Action Jerk | `B=1` Chunk ms |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['policy']}` | {r['n_action_steps']} | {r['sampling_steps']} | {r['sampling_mode']} | "
            f"{r['episodes']} | **{r['success_rate']*100:.1f}%** | ±{r['success_rate_se']*100:.1f}% | "
            f"{r['avg_len']:.1f} | {r['ode_straightness']:.4f} | {r['action_jerk']:.4f} | {r['chunk_latency_ms']:.2f} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@dataclass
class DistillConfig:
    env_name: str = "TwoArmThreading"
    teacher_checkpoint: str = "/root/autodl-tmp/FPO++/storage/runs/track1_threading_fpo++_s0/checkpoints/step_7200000"
    base_bc_checkpoint: str = "downloaded_checkpoints/6vqrn614_step_10000"
    output_dir: str = "/root/autodl-tmp/FPO++/storage/runs/track5c_threading_distill"

    # Stage 1 collection
    target_zero_eps: int = 200
    target_lowtemp_eps: int = 100
    lowtemp_sigma: float = 0.25
    reuse_dataset_if_exists: bool = True

    # Stage 2 distillation training
    train_steps: int = 3000
    batch_size: int = 256
    lr: float = 1e-4
    lr_backbone: float = 1e-5
    grad_clip_norm: float = 10.0
    ema_power: float = 0.995
    enable_geo_aug: bool = True
    num_workers: int = 6

    # Stage 3 evaluation
    num_envs: int = 15
    eval_episodes_main: int = 100   # Used for main Zero/Random H=16 & H=8 comparisons
    eval_episodes_sweep: int = 80   # Used for few-step ODE K in {1, 2, 5} sweep
    ode_steps_sweep: List[int] = field(default_factory=lambda: [1, 2, 5, 10])
    device: str = "cuda"
    seed: int = 0
    debug: bool = False


def main(cfg: DistillConfig):
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_path = out_dir / "filtered_rl_episodes.pt"
    json_path = out_dir / "distill_results.json"
    csv_path = out_dir / "distill_results.csv"
    md_path = out_dir / "distill_summary.md"

    teacher = load_policy(Path(cfg.teacher_checkpoint), device=cfg.device, load_ema=False)
    image_keys = list(teacher.config.image_features)
    env_image_keys = [k.replace("observation.images.", "") for k in image_keys]

    # Create vectorized env once for Stage 1 & Stage 3
    env = create_vectorized_env(
        env_name=cfg.env_name,
        num_envs=cfg.num_envs,
        device=cfg.device,
        camera_size=84,
        video_key="agentview",
        debug=cfg.debug,
        expected_image_keys=env_image_keys,
    )

    try:
        # ------------------------------------------------------------------
        # Stage 1: Collect or load filtered 100%-successful RL episodes
        # ------------------------------------------------------------------
        if cfg.reuse_dataset_if_exists and ds_path.exists():
            logger.info(f"[Stage 1] Reusing cached filtered dataset at {ds_path}")
            ds_blob = torch.load(ds_path, map_location="cpu", weights_only=False)
        else:
            ds_blob = collect_successful_episodes(
                teacher=teacher,
                env=env,
                image_keys=image_keys,
                target_zero_eps=cfg.target_zero_eps,
                target_lowtemp_eps=cfg.target_lowtemp_eps,
                lowtemp_sigma=cfg.lowtemp_sigma,
                n_action_steps=16,
                sampling_steps=10,
            )
            torch.save(ds_blob, ds_path)
            logger.info(f"[Stage 1] Cached dataset to {ds_path} ({ds_path.stat().st_size / (1024**3):.2f} GB)")

        # ------------------------------------------------------------------
        # Stage 2: Train 3 Student Arms via Supervised CFM Self-Distillation
        # ------------------------------------------------------------------
        collect_stats = ds_blob["stats"]
        chunk_store = FlatEpisodeChunkStore(
            episodes=ds_blob["episodes"],
            image_keys=image_keys,
            horizon=int(teacher.config.horizon),
        )
        del ds_blob  # Free raw episode list right away before GPU training
        logger.info(f"[Stage 2] Built FlatEpisodeChunkStore with {len(chunk_store):,} state-chunk samples")

        student_specs = [
            ("Student_FPOInit_FrozenViT", Path(cfg.teacher_checkpoint), False, True),
            ("Student_FPOInit_UnfrozenViT", Path(cfg.teacher_checkpoint), False, False),
            ("Student_BCInit_UnfrozenViT", Path(cfg.base_bc_checkpoint), True, False),
        ]

        students: Dict[str, FlowMatchingPolicy] = {}
        train_metas: List[dict] = []
        ckpt_root = out_dir / "students"
        for s_name, init_p, init_ema, frz_vit in student_specs:
            pol_s, meta_s = distill_student(
                name=s_name,
                init_checkpoint=init_p,
                init_load_ema=init_ema,
                freeze_vision_encoder=frz_vit,
                store=chunk_store,
                enable_geo_aug=cfg.enable_geo_aug,
                steps=cfg.train_steps,
                batch_size=cfg.batch_size,
                lr=cfg.lr,
                lr_backbone=cfg.lr_backbone,
                grad_clip_norm=cfg.grad_clip_norm,
                ema_power=cfg.ema_power,
                device=cfg.device,
                save_dir=ckpt_root,
            )
            students[s_name] = pol_s
            train_metas.append(meta_s)

        # Free dataset RAM before Stage 3 evaluation
        del chunk_store
        torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # Stage 3: Multi-Axis Evaluation
        # ------------------------------------------------------------------
        eval_rows: List[dict] = []

        def _record(pol_name: str, pol: FlowMatchingPolicy, h: int, k_ode: int, z_samp: bool, n_eps: int):
            mode = "zero" if z_samp else "random"
            logger.info(f"[Stage 3 Eval] {pol_name} | H={h} | K={k_ode} | {mode} ({n_eps} eps)...")
            m = evaluate_policy_axis(
                policy=pol,
                env=env,
                num_episodes=n_eps,
                n_action_steps=h,
                sampling_steps=k_ode,
                zero_sampling=z_samp,
            )
            row = {
                "policy": pol_name,
                "n_action_steps": h,
                "sampling_steps": k_ode,
                "sampling_mode": mode,
                **m,
            }
            eval_rows.append(row)
            logger.info(
                f"    RESULT: {pol_name} | H={h} K={k_ode} {mode} => "
                f"SR={m['success_rate']*100:.1f}% +/- {m['success_rate_se']*100:.1f}% "
                f"| AvgLen={m['avg_len']:.1f} | Straight={m['ode_straightness']:.4f} "
                f"| Jerk={m['action_jerk']:.4f} | {m['chunk_latency_ms']:.2f} ms"
            )
            # Incremental save after every eval cell
            json_path.write_text(
                json.dumps(
                    {
                        "collect_stats": collect_stats,
                        "train_metas": train_metas,
                        "eval_rows": eval_rows,
                    },
                    indent=2,
                )
            )
            with open(csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
                w.writeheader()
                w.writerows(eval_rows)
            write_summary_md(eval_rows, collect_stats, train_metas, md_path)

        # 3A: Main H=16, K=10 Zero & Random comparison (Teacher + all 3 Students)
        all_models = [("Teacher_FPO++_7.2M", teacher)] + list(students.items())
        for pname, pol in all_models:
            _record(pname, pol, h=16, k_ode=10, z_samp=True, n_eps=cfg.eval_episodes_main)
            _record(pname, pol, h=16, k_ode=10, z_samp=False, n_eps=cfg.eval_episodes_main)

        # Pick best student by Random SR (tiebreak by Zero SR) for deeper H=8 & K-step sweeps
        student_scores = {}
        for s_name in students:
            r_sr = next(r["success_rate"] for r in eval_rows if r["policy"] == s_name and r["sampling_mode"] == "random" and r["n_action_steps"] == 16 and r["sampling_steps"] == 10)
            z_sr = next(r["success_rate"] for r in eval_rows if r["policy"] == s_name and r["sampling_mode"] == "zero" and r["n_action_steps"] == 16 and r["sampling_steps"] == 10)
            student_scores[s_name] = (r_sr, z_sr)
        best_student_name = max(student_scores, key=lambda k: student_scores[k])
        logger.info(f"[Stage 3] Best student by Random+Zero SR: {best_student_name} {student_scores[best_student_name]}")

        # 3B: Closed-Loop Horizon Recovery (H=8, K=10): Teacher vs Best Student
        _record("Teacher_FPO++_7.2M", teacher, h=8, k_ode=10, z_samp=True, n_eps=cfg.eval_episodes_main)
        _record("Teacher_FPO++_7.2M", teacher, h=8, k_ode=10, z_samp=False, n_eps=cfg.eval_episodes_main)
        _record(best_student_name, students[best_student_name], h=8, k_ode=10, z_samp=True, n_eps=cfg.eval_episodes_main)
        _record(best_student_name, students[best_student_name], h=8, k_ode=10, z_samp=False, n_eps=cfg.eval_episodes_main)

        # 3C: Few-Step ODE Acceleration Sweep (K in {1, 2, 5}, H=16): Teacher vs Best Student (Zero & Random)
        for k_ode in cfg.ode_steps_sweep:
            if k_ode == 10:
                continue
            _record("Teacher_FPO++_7.2M", teacher, h=16, k_ode=k_ode, z_samp=True, n_eps=cfg.eval_episodes_sweep)
            _record("Teacher_FPO++_7.2M", teacher, h=16, k_ode=k_ode, z_samp=False, n_eps=cfg.eval_episodes_sweep)
            _record(best_student_name, students[best_student_name], h=16, k_ode=k_ode, z_samp=True, n_eps=cfg.eval_episodes_sweep)
            _record(best_student_name, students[best_student_name], h=16, k_ode=k_ode, z_samp=False, n_eps=cfg.eval_episodes_sweep)

        logger.info("=" * 84)
        logger.info(f"Track 5C RL-to-BC Self-Distillation COMPLETE! Summary: {md_path}")
        logger.info("=" * 84)
        print("\n" + md_path.read_text())
    finally:
        env.close()


if __name__ == "__main__":
    cfg = tyro.cli(DistillConfig, config=(tyro.conf.FlagConversionOff,))
    main(cfg)
