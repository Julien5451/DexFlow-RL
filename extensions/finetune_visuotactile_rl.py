#!/usr/bin/env python
"""
Track 7 (Phase H) — Step 3: Controlled 3-Arm Visuo-Tactile FPO++ Online RL Trainer
(`TwoArmBoxCleanup`, Single-GPU RTX 4090 `15x3200, mb24/ga3`).

Supports 3 strictly matched arms on the IDENTICAL compound DR distribution (`build_track7_dr_train_spec()`):
  - `A_vision_dr`:        Pure Vision + Proprio Actor & Pure Vision Critic (31,142D)
  - `B_asym_critic`:      Pure Vision + Proprio Actor & TwoStreamTactileCritic (31,142D + 156D privileged)
  - `C_visuotactile_dr`:  Zero-Init Residual Visuo-Tactile Actor (mode="full") & TwoStreamTactileCritic

Verified safety invariants:
  - `fpo-control/` remains 100% unmodified.
  - Runs Iter-0 Bit-for-Bit Equivalence Check for Arm C before iteration 1 (`max |Delta| < 1e-6`).
  - Uses exact FPO++ hyperparameters (clip=0.02, Huber delta=0.5, n_action_samples=8, H=16, frozen ViT).
  - Logs per-iteration `aspo_diag.jsonl` including `tac_proj_0_norm` and `tac_proj_1_norm`.
"""

from __future__ import annotations

import copy
import json
import logging
import multiprocessing as mp
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import tyro
from torch.nn.parallel import DistributedDataParallel as DDP

EXT_DIR = str(Path(__file__).resolve().parent)
if EXT_DIR not in sys.path:
    sys.path.insert(0, EXT_DIR)

REPO_MANIP_DIR = os.environ.get(
    "FPO_MANIP_DIR",
    str(Path(__file__).resolve().parent.parent / "fpo-control" / "manipulation_experiments"),
)
if REPO_MANIP_DIR not in sys.path:
    sys.path.insert(0, REPO_MANIP_DIR)

from eval_checkpoint import load_policy
from finetune_online_rl_diag import Critic, calculate_advantage, clamp_ste
from tactile_env import (
    RAW_AUX_DIM,
    TACTILE_DIM,
    TORQUE_DIM,
    TactileSim2RealSpec,
    build_track7_dr_train_spec,
    create_tactile_vectorized_env,
)
from tactile_policy import (
    TwoStreamTactileCritic,
    VisuoTactileFlowMatchingModel,
    attach_tactile_adapter,
    save_visuotactile_checkpoint,
    verify_zero_init_equivalence,
)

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


@dataclass
class VisuoTactileFPOConfig:
    arm: Literal["A_vision_dr", "B_asym_critic", "C_visuotactile_dr"] = "C_visuotactile_dr"
    base_policy_local_path: str = "/root/autodl-tmp/FPO++/saved_policies/boxcleanup_fpo++_960k"
    load_ema: bool = False
    task: str = "TwoArmBoxCleanup"
    output_dir: str = "/root/autodl-tmp/FPO++/storage/runs/track7_visuotactile_rl/armC_visuotactile_dr"

    # Official RTX 4090 mathematically equivalent FPO++ hyperparameters
    num_envs: int = 15
    data_collection_steps: int = 3200
    total_timesteps: int = 720000  # 15 iterations * 48,000 steps/iter
    n_action_steps: int = 16
    n_action_samples: int = 8
    sampling_steps: int = 10
    # [Audit Fix 7d] Aligned strictly with official TwoArmBoxCleanup FPO++ defaults (1e-5 LR, gamma=0.995, clip=0.01, grad_norm=1.0, critic warmup)
    discount: float = 0.995
    gae_lambda: float = 0.95
    update_epochs: int = 10
    num_minibatches: int = 24
    gradient_accumulation_steps: int = 3
    learning_rate_actor: float = 1e-5
    learning_rate_adapter: float = 3e-5
    learning_rate_critic: float = 3e-4
    critic_warmup_iters: int = 2
    lr_warmup_steps: int = 5  # Linear actor LR warmup optimizer steps after critic warmup (0 = off)
    clip_coef: float = 0.01
    cfm_loss_use_huber: bool = True
    cfm_loss_huber_delta: float = 0.5
    max_grad_norm: float = 1.0
    clamp_logratio: float = 5.0
    clamp_old_cfm_loss: float = 4.0
    vf_coef: float = 0.5
    freeze_vision_encoder: bool = True
    tactile_latent_dim: int = 128

    # Eval & checkpointing
    eval_freq: int = 5
    eval_episodes: int = 30
    save_freq: int = 5
    seed: int = 0
    distributed: bool = True
    device: str = "cuda"


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _strip_privileged_obs(obs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        k: v
        for k, v in obs.items()
        if k not in (
            "observation.privileged_tactile",
            "observation.privileged_torque",
            "observation.contact_metrics",
        )
    }


def _strip_aux_obs(obs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        k: v
        for k, v in obs.items()
        if k not in (
            "observation.tactile",
            "observation.torque",
            "observation.privileged_tactile",
            "observation.privileged_torque",
            "observation.contact_metrics",
        )
    }


def _pack_raw_aux(obs: Dict[str, torch.Tensor], device: torch.device, privileged: bool = True) -> torch.Tensor:
    if privileged and "observation.privileged_tactile" in obs and "observation.privileged_torque" in obs:
        tac = obs["observation.privileged_tactile"].to(device=device, dtype=torch.float32)
        trq = obs["observation.privileged_torque"].to(device=device, dtype=torch.float32)
    else:
        tac = obs["observation.tactile"].to(device=device, dtype=torch.float32)
        trq = obs["observation.torque"].to(device=device, dtype=torch.float32)
    return torch.cat([tac, trq], dim=-1)


@torch.no_grad()
def _quick_eval_sr(
    actor_module,
    env,
    num_episodes: int,
    n_action_steps: int,
    use_actor_aux: bool,
    zero_sampling: bool = True,
) -> float:
    actor_module.eval()
    actor_module.reset()
    obs, _ = env.reset()
    done_eps, succs = 0, 0
    while done_eps < num_episodes:
        in_obs = _strip_privileged_obs(obs) if use_actor_aux else _strip_aux_obs(obs)
        action, _ = actor_module.select_action(in_obs, zero_sampling=zero_sampling, sde_sampling=False)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated | truncated
        if any(done):
            done_ids = torch.where(done)[0]
            for idx_t in done_ids:
                idx = int(idx_t.item())
                if done_eps < num_episodes:
                    done_eps += 1
                    if float(reward[idx].item()) == 1.0:
                        succs += 1
            actor_module.reset(done_ids)
    actor_module.reset()
    return succs / max(1, done_eps)


def main(cfg: VisuoTactileFPOConfig):
    is_ddp = cfg.distributed and int(os.environ.get("WORLD_SIZE", "1")) >= 1 and "RANK" in os.environ
    if is_ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        device = torch.device(cfg.device)

    _set_seed(cfg.seed + rank * 100)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    diag_jsonl = out_dir / "aspo_diag.jsonl"
    if rank == 0:
        diag_jsonl.write_text("", encoding="utf-8")

    dr_spec: TactileSim2RealSpec = build_track7_dr_train_spec()
    if rank == 0:
        (out_dir / "track7_config.json").write_text(
            json.dumps({"cfg": asdict(cfg), "dr_spec": asdict(dr_spec)}, indent=2),
            encoding="utf-8",
        )
        logger.info("=" * 84)
        logger.info(
            f"[Track 7 RL] Arm={cfg.arm} | base={cfg.base_policy_local_path} | "
            f"steps={cfg.total_timesteps} ({cfg.total_timesteps // (cfg.num_envs * cfg.data_collection_steps)} iters) | "
            f"seed={cfg.seed}"
        )
        logger.info("=" * 84)

    # 1. Load base pretrained FlowMatchingPolicy
    actor = load_policy(Path(cfg.base_policy_local_path), device=str(device), load_ema=cfg.load_ema)
    actor.config.n_action_steps = cfg.n_action_steps
    actor.config.sampling_steps = cfg.sampling_steps
    actor.config.cfm_loss_use_huber = cfg.cfm_loss_use_huber
    actor.config.cfm_loss_huber_delta = cfg.cfm_loss_huber_delta
    actor.exploration_noise_std = 0.0

    use_actor_aux = cfg.arm == "C_visuotactile_dr"
    use_critic_aux = cfg.arm in ("B_asym_critic", "C_visuotactile_dr")

    expected_image_keys = [
        f"{k.replace('observation.images.', '')}_image" for k in actor.config.image_features
    ]

    # 2. Build compound DR tactile vectorized env
    env = create_tactile_vectorized_env(
        env_name=cfg.task,
        num_envs=cfg.num_envs,
        spec=dr_spec,
        device=str(device),
        camera_size=84,
        expected_image_keys=expected_image_keys,
        rng_seed=cfg.seed + rank * 1000,
    )
    eval_spec = TactileSim2RealSpec(
        name="eval_compound_occlude_slip",
        occlusion_mode="patch_agentview",
        patch_size=24,
        friction_scale=0.25,
        mass_scale=2.5,
    )

    try:
        # 3. Attach Zero-Init Residual Tactile Adapter for Arm C + Bit-for-Bit Iter-0 Check
        if use_actor_aux:
            base_copy = copy.deepcopy(actor).eval()
            attach_tactile_adapter(actor, mode="full", latent_dim=cfg.tactile_latent_dim)
            sample_obs, _ = env.reset()
            verify_zero_init_equivalence(base_copy, actor, sample_obs)
            del base_copy
            torch.cuda.empty_cache()

        # Freeze vision encoder (aligned with Track 2B & official FPO++ manipulation)
        if cfg.freeze_vision_encoder:
            for p in actor.model.vision_encoder.parameters():
                p.requires_grad = False

        # 4. Build Critic (standard for Arm A; balanced TwoStreamTactileCritic for Arms B & C)
        vis_cond_dim = int(actor.model.global_cond_dim)
        if use_critic_aux:
            critic: nn.Module = TwoStreamTactileCritic(
                visual_obs_dim=vis_cond_dim, aux_dim=RAW_AUX_DIM, hidden_dim=512
            ).to(device)
        else:
            critic = Critic(global_obs_dim=vis_cond_dim).to(device)

        actor.to(device)
        actor.init_action_buffers(cfg.num_envs)

        # Snapshot initial trainable actor weights for bc_drift tracking
        init_trainable = [p.detach().float().cpu().reshape(-1) for p in actor.parameters() if p.requires_grad]
        init_vec_cpu = torch.cat(init_trainable) if init_trainable else torch.zeros(1)

        if is_ddp:
            actor_ddp = DDP(actor, device_ids=[device.index], find_unused_parameters=True)
            critic_ddp = DDP(critic, device_ids=[device.index], find_unused_parameters=False)
            actor_mod = actor_ddp.module
            critic_mod = critic_ddp.module
        else:
            actor_ddp, critic_ddp = actor, critic
            actor_mod, critic_mod = actor, critic

        # Separate LR group for zero-init tactile adapter so it wakes up briskly while preserving base MLP
        adapter_params, base_params = [], []
        for n, p in actor_mod.named_parameters():
            if not p.requires_grad:
                continue
            if "tactile_adapter" in n:
                adapter_params.append(p)
            else:
                base_params.append(p)

        opt_groups = [{"params": base_params, "lr": cfg.learning_rate_actor}]
        if adapter_params:
            opt_groups.append({"params": adapter_params, "lr": cfg.learning_rate_adapter})
            logger.info(
                f"[Track 7 RL] Actor params: base={sum(p.numel() for p in base_params)/1e6:.2f}M (lr={cfg.learning_rate_actor}), "
                f"tactile_adapter={sum(p.numel() for p in adapter_params)/1e6:.3f}M (lr={cfg.learning_rate_adapter})"
            )
        optimizer_actor = torch.optim.AdamW(opt_groups, weight_decay=0.0)
        optimizer_critic = torch.optim.AdamW(critic_mod.parameters(), lr=cfg.learning_rate_critic, weight_decay=0.0)
        scheduler_actor = torch.optim.lr_scheduler.LambdaLR(
            optimizer_actor,
            lr_lambda=lambda s: min(1.0, float(s + 1) / float(max(1, cfg.lr_warmup_steps)))
            if cfg.lr_warmup_steps > 0
            else 1.0,
        )

        # Rollout storage buffers (chunk-level FPO++)
        steps_per_iter = cfg.data_collection_steps
        n_envs = cfg.num_envs
        H = cfg.n_action_steps
        n_samp = cfg.n_action_samples
        next_obs, _ = env.reset()
        actor_mod.reset()

        state_dim = int(next_obs["observation.state"].shape[-1])
        action_dim = int(actor_mod.model.action_dim)
        img_keys = [k for k in next_obs.keys() if k.startswith("observation.images.")]
        img_h, img_w = int(next_obs[img_keys[0]].shape[-2]), int(next_obs[img_keys[0]].shape[-1])

        obs_state_buf = torch.zeros((steps_per_iter, n_envs, state_dim))
        obs_tac_buf = torch.zeros((steps_per_iter, n_envs, TACTILE_DIM))
        obs_trq_buf = torch.zeros((steps_per_iter, n_envs, TORQUE_DIM))
        obs_priv_tac_buf = torch.zeros((steps_per_iter, n_envs, TACTILE_DIM))
        obs_priv_trq_buf = torch.zeros((steps_per_iter, n_envs, TORQUE_DIM))
        obs_img_buf = {k: torch.zeros((steps_per_iter, n_envs, 3, img_h, img_w)) for k in img_keys}

        actions_buf = torch.zeros((steps_per_iter, n_envs, action_dim))
        rewards_buf = torch.zeros((steps_per_iter, n_envs))
        dones_buf = torch.zeros((steps_per_iter, n_envs))
        values_buf = torch.zeros((steps_per_iter, n_envs))
        cfm_losses_buf = torch.zeros((steps_per_iter, n_envs, n_samp))
        cfm_ts_buf = torch.zeros((steps_per_iter, n_envs, n_samp))
        cfm_eps_buf = torch.zeros((steps_per_iter, n_envs, n_samp, action_dim))
        invalid_buf = torch.zeros((steps_per_iter, n_envs))

        num_chunks_local = (steps_per_iter // H) * n_envs  # 200 * 15 = 3000 chunks/iter
        mb_size = num_chunks_local // cfg.num_minibatches  # 3000 // 24 = 125
        num_iterations = cfg.total_timesteps // (steps_per_iter * n_envs)

        best_eval_sr = -1.0
        global_step = 0
        t_cum0 = time.perf_counter()

        def _encode_visual_cond(obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
            in_obs = {k: v for k, v in _strip_aux_obs(obs_dict).items() if k != "action"}
            in_obs = actor_mod.normalize_inputs(in_obs)
            base_m = (
                actor_mod.model.base_model
                if isinstance(actor_mod.model, VisuoTactileFlowMatchingModel)
                else actor_mod.model
            )
            return base_m.encode_observations(in_obs)

        def _eval_critic(obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
            obs_cond = _encode_visual_cond(obs_dict)
            if use_critic_aux:
                # [Audit Fix 7a] Feed CLEAN noiseless privileged tactile+torque into TwoStreamTactileCritic!
                raw_aux = _pack_raw_aux(obs_dict, device, privileged=True)
                return critic_mod(obs_cond, raw_aux)
            return critic_mod(obs_cond)

        next_done = torch.zeros(n_envs)
        for it in range(1, num_iterations + 1):
            t_it0 = time.perf_counter()
            actor_ddp.eval()
            critic_ddp.eval()
            is_warmup_iter = it <= cfg.critic_warmup_iters
            done_eps = 0
            succs = 0
            step = 0

            with torch.no_grad():
                while step < steps_per_iter:
                    first_obs_chunk = {k: v.clone() for k, v in next_obs.items()}
                    actor_mod.reset()
                    for a_idx in range(H):
                        obs_state_buf[step] = next_obs["observation.state"].cpu()
                        obs_tac_buf[step] = next_obs["observation.tactile"].cpu()
                        obs_trq_buf[step] = next_obs["observation.torque"].cpu()
                        obs_priv_tac_buf[step] = next_obs.get("observation.privileged_tactile", next_obs["observation.tactile"]).cpu()
                        obs_priv_trq_buf[step] = next_obs.get("observation.privileged_torque", next_obs["observation.torque"]).cpu()
                        for k in img_keys:
                            obs_img_buf[k][step] = next_obs[k].cpu()
                        dones_buf[step] = next_done

                        in_obs = _strip_aux_obs(next_obs)
                        if use_actor_aux:
                            in_obs["observation.tactile"] = next_obs["observation.tactile"]
                            in_obs["observation.torque"] = next_obs["observation.torque"]
                        action, _ = actor_mod.select_action(in_obs, zero_sampling=False, sde_sampling=False)
                        val = _eval_critic(next_obs)
                        values_buf[step] = val.reshape(-1).cpu()
                        actions_buf[step] = action.cpu()

                        next_obs, reward, terminated, truncated, _ = env.step(action)
                        rewards_buf[step] = reward.cpu()
                        done = terminated | truncated
                        next_done = done.float().cpu()
                        if any(done):
                            d_ids = torch.where(done)[0]
                            for idx_t in d_ids:
                                done_eps += 1
                                if float(reward[int(idx_t.item())].item()) == 1.0:
                                    succs += 1
                            actor_mod.reset(d_ids)

                        step += 1
                        global_step += n_envs

                    # Compute old CFM loss for this H-step chunk
                    chunk_obs = {k: v.clone() for k, v in _strip_aux_obs(first_obs_chunk).items()}
                    if use_actor_aux:
                        chunk_obs["observation.tactile"] = first_obs_chunk["observation.tactile"].clone()
                        chunk_obs["observation.torque"] = first_obs_chunk["observation.torque"].clone()
                    chunk_obs["action"] = actions_buf[step - H : step].permute(1, 0, 2).to(device)
                    c_loss, c_t, c_eps = actor_mod(chunk_obs, n_action_samples=n_samp)
                    cfm_losses_buf[step - H : step] = c_loss.cpu()
                    cfm_ts_buf[step - H : step] = c_t.cpu()
                    cfm_eps_buf[step - H : step] = c_eps.cpu()

                    # [Audit Fix 7e] Skip index 0 of c_dones (marks previous chunk's terminal step!)
                    # so a done at the end of chunk k never masks all 16 valid steps of chunk k+1!
                    c_dones = dones_buf[step - H : step]
                    inv = torch.zeros((H, n_envs))
                    for ei in range(n_envs):
                        d_pos = torch.where(c_dones[1:, ei] == 1)[0]
                        if len(d_pos) > 0:
                            inv[d_pos[0] + 1 :, ei] = 1.0
                    invalid_buf[step - H : step] = inv

                next_val = _eval_critic(next_obs).reshape(1, -1).cpu()

            train_sr = succs / max(1, done_eps)
            advantages, returns = calculate_advantage(
                values_buf, next_val, rewards_buf, dones_buf, next_done,
                steps_per_iter, cfg.discount, cfg.gae_lambda,
            )

            # Reshape to chunk-level (num_chunks_local, H, ...)
            def _to_chunks(t: torch.Tensor) -> torch.Tensor:
                rest = t.shape[2:]
                return t.reshape(-1, H, n_envs, *rest).permute(0, 2, 1, *range(3, 3 + len(rest))).reshape(num_chunks_local, H, *rest)

            b_actions = _to_chunks(actions_buf)
            b_old_cfm = _to_chunks(cfm_losses_buf)
            b_cfm_t = _to_chunks(cfm_ts_buf)
            b_cfm_eps = _to_chunks(cfm_eps_buf)
            b_invalid = _to_chunks(invalid_buf)
            b_adv = _to_chunks(advantages)
            b_ret = _to_chunks(returns)
            b_state = _to_chunks(obs_state_buf)
            b_tac = _to_chunks(obs_tac_buf)
            b_trq = _to_chunks(obs_trq_buf)
            b_priv_tac = _to_chunks(obs_priv_tac_buf)
            b_priv_trq = _to_chunks(obs_priv_trq_buf)
            b_imgs = {k: _to_chunks(obs_img_buf[k]) for k in img_keys}

            # Normalize chunk-0 advantages globally
            adv_c0 = b_adv[:, 0]
            adv_norm = (adv_c0 - adv_c0.mean()) / (adv_c0.std() + 1e-8)

            # PPO Update
            actor_ddp.train()
            critic_ddp.train()
            if cfg.freeze_vision_encoder:
                actor_mod.model.vision_encoder.eval()

            b_inds = np.arange(num_chunks_local)
            pg_losses, v_losses, clipfracs, gnorms = [], [], [], []
            for _ep in range(cfg.update_epochs):
                np.random.shuffle(b_inds)
                optimizer_actor.zero_grad(set_to_none=True)
                optimizer_critic.zero_grad(set_to_none=True)
                acc = 0

                for start in range(0, num_chunks_local, mb_size):
                    mb_i = b_inds[start : start + mb_size]
                    mb_act = b_actions[mb_i].to(device)
                    mb_old_c = b_old_cfm[mb_i].to(device)  # (B, H, n_samp)
                    mb_inv = b_invalid[mb_i].to(device)    # (B, H)
                    mb_t = b_cfm_t[mb_i].to(device)
                    mb_eps = b_cfm_eps[mb_i].to(device)
                    mb_adv = adv_norm[mb_i].to(device)      # (B,)
                    mb_ret = b_ret[mb_i, 0].to(device)      # (B,)

                    mb_obs: Dict[str, torch.Tensor] = {
                        "observation.state": b_state[mb_i, 0].to(device),
                        "action": mb_act,
                    }
                    for k in img_keys:
                        mb_obs[k] = b_imgs[k][mb_i, 0].to(device)
                    if use_actor_aux:
                        mb_obs["observation.tactile"] = b_tac[mb_i, 0].to(device)
                        mb_obs["observation.torque"] = b_trq[mb_i, 0].to(device)

                    if is_warmup_iter:
                        # Skip actor_ddp forward completely during critic warmup to prevent DDP reducer
                        # unused-forward desync and avoid wasted CFM backward/forward compute.
                        pg_val = 0.0
                        cf_val = 0.0
                    else:
                        # Reshape cfm_t and cfm_eps back to (B * n_samp, ...) expected by forward_fpo
                        B_mb = mb_act.shape[0]
                        t_in = mb_t[:, 0, :].reshape(B_mb * n_samp, 1, 1)
                        eps_in = mb_eps.permute(0, 2, 1, 3).reshape(B_mb * n_samp, H, action_dim)

                        new_c, _, _ = actor_ddp(mb_obs, n_action_samples=n_samp, cfm_loss_t=t_in, cfm_loss_eps=eps_in)
                        # new_c: (H, B_mb, n_samp) -> (B_mb, H, n_samp)
                        new_c = new_c.permute(1, 0, 2)

                        # Chunk-level valid-masked average over H steps, per-sample ratio (FPO++ core: group_size=1 + Huber)
                        valid_w = (1.0 - mb_inv).unsqueeze(-1)  # (B, H, 1)
                        valid_denom = valid_w.sum(dim=1).clamp(min=1.0)
                        old_c_m = ((mb_old_c * valid_w).sum(dim=1) / valid_denom).clamp(max=cfg.clamp_old_cfm_loss)
                        new_c_m = (new_c * valid_w).sum(dim=1) / valid_denom
                        log_r = clamp_ste(old_c_m - new_c_m, min=-cfg.clamp_logratio, max=cfg.clamp_logratio)
                        ratio = torch.exp(log_r)
                        adv_exp = mb_adv.unsqueeze(1).expand_as(ratio)

                        pg1 = -adv_exp * ratio
                        pg2 = -adv_exp * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                        pg_loss = torch.max(pg1, pg2).mean()
                        (pg_loss / cfg.gradient_accumulation_steps).backward()
                        pg_val = float(pg_loss.item())
                        cf_val = float(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())

                    # Critic loss (using detached visual-only obs_cond + clean privileged aux)
                    with torch.no_grad():
                        c_cond = _encode_visual_cond(mb_obs)
                    if use_critic_aux:
                        # [Audit Fix 7a] Train TwoStreamTactileCritic on clean privileged ground truth!
                        raw_aux = torch.cat([b_priv_tac[mb_i, 0].to(device), b_priv_trq[mb_i, 0].to(device)], dim=-1)
                        v_pred = critic_ddp(c_cond, raw_aux).reshape(-1)
                    else:
                        v_pred = critic_ddp(c_cond).reshape(-1)
                    v_loss = 0.5 * ((v_pred - mb_ret) ** 2).mean()

                    (cfg.vf_coef * v_loss / cfg.gradient_accumulation_steps).backward()
                    acc += 1

                    pg_losses.append(pg_val)
                    v_losses.append(float(v_loss.item()))
                    clipfracs.append(cf_val)

                    if acc % cfg.gradient_accumulation_steps == 0:
                        if not is_warmup_iter:
                            gn = float(nn.utils.clip_grad_norm_(actor_mod.parameters(), cfg.max_grad_norm).item())
                            optimizer_actor.step()
                            scheduler_actor.step()
                            optimizer_actor.zero_grad(set_to_none=True)
                        else:
                            gn = 0.0
                        nn.utils.clip_grad_norm_(critic_mod.parameters(), cfg.max_grad_norm)
                        optimizer_critic.step()
                        optimizer_critic.zero_grad(set_to_none=True)
                        gnorms.append(gn)

            # Diagnostics
            cur_vec = torch.cat([p.detach().float().cpu().reshape(-1) for p in actor_mod.parameters() if p.requires_grad])
            bc_drift = float((cur_vec - init_vec_cpu).norm().item())
            tac_norms = (
                actor_mod.model.tactile_adapter.get_proj_norms()
                if isinstance(actor_mod.model, VisuoTactileFlowMatchingModel)
                else {"tac_proj_0_norm": 0.0, "tac_proj_1_norm": 0.0}
            )

            eval_sr = None
            if it % cfg.eval_freq == 0 or it == num_iterations:
                torch.cuda.empty_cache()
                eval_env = create_tactile_vectorized_env(
                    env_name=cfg.task,
                    num_envs=6,
                    spec=eval_spec,
                    device=str(device),
                    camera_size=84,
                    expected_image_keys=expected_image_keys,
                    rng_seed=cfg.seed + 9999,
                )
                try:
                    actor_mod.init_action_buffers(6)
                    eval_sr = _quick_eval_sr(
                        actor_mod, eval_env, cfg.eval_episodes, H, use_actor_aux=use_actor_aux, zero_sampling=True
                    )
                finally:
                    eval_env.close()
                    actor_mod.init_action_buffers(cfg.num_envs)
                    torch.cuda.empty_cache()
                if rank == 0 and eval_sr > best_eval_sr:
                    best_eval_sr = eval_sr
                    save_visuotactile_checkpoint(actor_mod, out_dir / "checkpoints" / "best", adapter_mode=cfg.arm)

            if rank == 0 and (it % cfg.save_freq == 0 or it == num_iterations):
                save_visuotactile_checkpoint(actor_mod, out_dir / "checkpoints" / "latest", adapter_mode=cfg.arm)

            rec = {
                "iteration": it,
                "global_step": global_step,
                "arm": cfg.arm,
                "train_sr": round(train_sr, 4),
                "done_episodes": done_eps,
                "eval_compound_sr": round(eval_sr, 4) if eval_sr is not None else None,
                "pg_loss": round(float(np.mean(pg_losses)), 5),
                "v_loss": round(float(np.mean(v_losses)), 5),
                "clipfrac": round(float(np.mean(clipfracs)), 4),
                "grad_norm_mean": round(float(np.mean(gnorms)) if gnorms else 0.0, 4),
                "bc_drift": round(bc_drift, 4),
                "tac_proj_0_norm": round(tac_norms["tac_proj_0_norm"], 5),
                "tac_proj_1_norm": round(tac_norms["tac_proj_1_norm"], 5),
                "iter_sec": round(time.perf_counter() - t_it0, 1),
                "cum_sec": round(time.perf_counter() - t_cum0, 1),
            }
            if rank == 0:
                with open(diag_jsonl, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                ev_str = f" | Eval(occ+slip)={eval_sr*100:.1f}%" if eval_sr is not None else ""
                logger.info(
                    f"[{cfg.arm} it {it:>2d}/{num_iterations}] DR TrainSR={train_sr*100:5.1f}% ({done_eps} eps)"
                    f"{ev_str} | pg={rec['pg_loss']:.4f} | v={rec['v_loss']:.4f} | clip={rec['clipfrac']*100:.1f}% | "
                    f"gnorm={rec['grad_norm_mean']:.3f} | drift={bc_drift:.3f} | "
                    f"tacW=({rec['tac_proj_0_norm']:.3f},{rec['tac_proj_1_norm']:.3f}) | {rec['iter_sec']:.0f}s"
                )

        if rank == 0:
            logger.info(f"=== [{cfg.arm}] Training Complete! Best Eval(occ+slip)={best_eval_sr*100:.1f}% ===")
    finally:
        env.close()
        if is_ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    cfg = tyro.cli(VisuoTactileFPOConfig, config=(tyro.conf.FlagConversionOff,))
    main(cfg)
