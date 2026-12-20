#!/usr/bin/env python
"""
P0 Experiment 1 — Strictly Controlled Independent Ablation of Tactile vs. Joint-Torque
Privileged Critic Features + Nominal-Regression Diagnosis (`TwoArmBoxCleanup`).

Eliminates ALL confounders from Track 7's Arm A vs. Arm B comparison:
  - IDENTICAL Actor: pure Vision + Proprioception FlowMatchingPolicy (zero extra actor params).
  - IDENTICAL Critic architecture & width: TwoStreamTactileCritic(visual_obs_dim=31142, aux_dim=156, hidden_dim=512).
  - IDENTICAL training budget (720k / 15 iters), optimizer, LR, warmup, DR distribution & init weights.

5 Strictly Controlled Experimental Arms (disabled channels zeroed; width fixed at 156D):
  - `B0_vis_only`      : [0 (108D),          0 (48D)         ] -> Pure Critic architecture control
  - `BT_tactile_only`  : [tactile (108D),    0 (48D)         ] -> Pure tactile gain (BT - B0)
  - `BQ_torque_only`   : [0 (108D),          torque (48D)    ] -> Pure joint-torque gain (BQ - B0)
  - `BTQ_tactile_trq`  : [tactile (108D),    torque (48D)    ] -> Complementarity (BTQ vs max(BT, BQ))
  - `B_shuffle`        : [shuffled_tac(108), shuffled_trq(48)] -> Matched norm/distribution, zero MI control

Nominal-Regression Diagnosis & Cure:
  - Evaluates BOTH `nominal` AND `compound_occlude_slip` every `eval_freq` iterations.
  - Saves `checkpoints/best_balanced` (0.5*nom + 0.5*stress), `checkpoints/best_stress`, and `checkpoints/latest`.
  - Logs Critic `explained_var` every iteration to test the value-variance reduction hypothesis directly.
  - Exposes `--clean_episode_prob` (0.15 default = Track 7 parity; 0.30 = nominal-anchor cure probe).

Does NOT modify any file inside `fpo-control/`.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Literal, Optional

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
from finetune_online_rl_diag import calculate_advantage, clamp_ste
from tactile_env import (
    RAW_AUX_DIM,
    TACTILE_DIM,
    TORQUE_DIM,
    TactileSim2RealSpec,
    build_track7_dr_train_spec,
    create_tactile_vectorized_env,
)
from tactile_policy import TwoStreamTactileCritic, save_visuotactile_checkpoint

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

AblationArm = Literal["B0_vis_only", "BT_tactile_only", "BQ_torque_only", "BTQ_tactile_trq", "B_shuffle"]


class AuxShuffleReservoir:
    """Fixed-capacity ring buffer of real privileged aux vectors `(156D)` used by `B_shuffle`
    during rollout GAE evaluation so shuffled inputs match the exact marginal distribution and
    L2 norm of `BTQ` while carrying strictly zero mutual information with the current state.
    """

    def __init__(self, capacity: int = 2048, dim: int = RAW_AUX_DIM, seed: int = 0):
        self.capacity = int(capacity)
        self.dim = int(dim)
        self.buf = torch.zeros((self.capacity, self.dim), dtype=torch.float32)
        self.count = 0
        self.ptr = 0
        self.gen = torch.Generator()
        self.gen.manual_seed(int(seed) + 4242)

    def push_and_sample(self, real_aux_cpu: torch.Tensor) -> torch.Tensor:
        """Push batch `(B, D)` into ring buffer and return a randomly sampled mismatched batch `(B, D)`."""
        B = int(real_aux_cpu.shape[0])
        x = real_aux_cpu.detach().float().cpu()
        # Sample BEFORE/WHILE updating, using random indices across history (or cyclic shift if buffer tiny)
        for i in range(B):
            self.buf[self.ptr] = x[i]
            self.ptr = (self.ptr + 1) % self.capacity
            self.count = min(self.capacity, self.count + 1)
        if self.count <= B:
            # First step only: cyclic shift by B//2 + 1 across envs so no env sees its own contact
            shift = max(1, B // 2)
            return torch.roll(x, shifts=shift, dims=0)
        idx = torch.randint(0, self.count, (B,), generator=self.gen)
        return self.buf[idx].clone()


def apply_arm_aux_mask(
    priv_tac: torch.Tensor,
    priv_trq: torch.Tensor,
    arm: AblationArm,
    shuffle_gen: Optional[torch.Generator] = None,
    reservoir: Optional[AuxShuffleReservoir] = None,
) -> torch.Tensor:
    """Construct the fixed-width 156D critic aux tensor for a given ablation arm."""
    if arm == "B0_vis_only":
        return torch.zeros((priv_tac.shape[0], RAW_AUX_DIM), device=priv_tac.device, dtype=torch.float32)
    if arm == "BT_tactile_only":
        z_trq = torch.zeros_like(priv_trq)
        return torch.cat([priv_tac, z_trq], dim=-1)
    if arm == "BQ_torque_only":
        z_tac = torch.zeros_like(priv_tac)
        return torch.cat([z_tac, priv_trq], dim=-1)
    if arm == "BTQ_tactile_trq":
        return torch.cat([priv_tac, priv_trq], dim=-1)
    if arm == "B_shuffle":
        real = torch.cat([priv_tac, priv_trq], dim=-1)
        if reservoir is not None:
            return reservoir.push_and_sample(real).to(device=priv_tac.device, dtype=torch.float32)
        B = real.shape[0]
        if B <= 1:
            return torch.zeros_like(real)
        perm = torch.randperm(B, generator=shuffle_gen).to(real.device)
        # Ensure strict derangement-like mismatch (avoid trivial identity permutation)
        if torch.equal(perm, torch.arange(B, device=real.device)):
            perm = torch.roll(perm, shifts=1, dims=0)
        return real[perm]
    raise ValueError(f"Unknown ablation arm: {arm}")


@dataclass
class TactileAblationConfig:
    arm: AblationArm = "BTQ_tactile_trq"
    base_policy_local_path: str = "/root/autodl-tmp/FPO++/saved_policies/boxcleanup_fpo++_960k"
    load_ema: bool = False
    task: str = "TwoArmBoxCleanup"
    output_dir: str = "/root/autodl-tmp/FPO++/storage/runs/p0_exp1_tactile_ablation/BTQ_s0"

    # Identical single-GPU RTX 4090 FPO++ training budget & hyperparams across all 5 arms
    num_envs: int = 15
    data_collection_steps: int = 3200
    total_timesteps: int = 720000  # 15 iters = 2 critic warmup + 13 actor update iters
    n_action_steps: int = 16
    n_action_samples: int = 8
    sampling_steps: int = 10
    discount: float = 0.995
    gae_lambda: float = 0.95
    update_epochs: int = 10
    num_minibatches: int = 24
    gradient_accumulation_steps: int = 3
    learning_rate_actor: float = 1e-5
    learning_rate_critic: float = 3e-4
    critic_warmup_iters: int = 2
    lr_warmup_steps: int = 5
    clip_coef: float = 0.01
    cfm_loss_use_huber: bool = True
    cfm_loss_huber_delta: float = 0.5
    max_grad_norm: float = 1.0
    clamp_logratio: float = 5.0
    clamp_old_cfm_loss: float = 4.0
    vf_coef: float = 0.5
    freeze_vision_encoder: bool = True

    # Nominal-preservation knob (0.15 = Track 7 parity; 0.30 = nominal anchor cure diagnostic)
    clean_episode_prob: float = 0.15

    # Dual evaluation (BOTH nominal and compound_occlude_slip!)
    eval_freq: int = 5
    eval_episodes: int = 30
    save_freq: int = 5
    seed: int = 0
    distributed: bool = True
    device: str = "cuda"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


@torch.no_grad()
def _quick_eval_vision(actor_module, env, num_episodes: int, zero_sampling: bool = True) -> float:
    actor_module.eval()
    actor_module.reset()
    obs, _ = env.reset()
    done_eps, succs = 0, 0
    while done_eps < num_episodes:
        in_obs = _strip_aux_obs(obs)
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


def main(cfg: TactileAblationConfig) -> None:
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
    dr_spec.clean_episode_prob = float(cfg.clean_episode_prob)

    if rank == 0:
        (out_dir / "ablation_config.json").write_text(
            json.dumps({"cfg": asdict(cfg), "dr_spec": asdict(dr_spec)}, indent=2),
            encoding="utf-8",
        )
        logger.info("=" * 84)
        logger.info(
            f"[P0 Exp 1 Ablation] Arm={cfg.arm} | seed={cfg.seed} | clean_prob={cfg.clean_episode_prob:.2f} | "
            f"steps={cfg.total_timesteps} | Fixed Critic=TwoStreamTactileCritic(31142, 156)"
        )
        logger.info("=" * 84)

    actor = load_policy(Path(cfg.base_policy_local_path), device=str(device), load_ema=cfg.load_ema)
    actor.config.n_action_steps = cfg.n_action_steps
    actor.config.sampling_steps = cfg.sampling_steps
    actor.config.cfm_loss_use_huber = cfg.cfm_loss_use_huber
    actor.config.cfm_loss_huber_delta = cfg.cfm_loss_huber_delta
    actor.exploration_noise_std = 0.0

    if cfg.freeze_vision_encoder:
        for p in actor.model.vision_encoder.parameters():
            p.requires_grad = False

    # IDENTICAL Critic architecture & width across ALL 5 arms!
    vis_cond_dim = int(actor.model.global_cond_dim)
    critic = TwoStreamTactileCritic(visual_obs_dim=vis_cond_dim, aux_dim=RAW_AUX_DIM, hidden_dim=512).to(device)
    actor.to(device)
    actor.init_action_buffers(cfg.num_envs)

    init_vec_cpu = torch.cat([p.detach().float().cpu().reshape(-1) for p in actor.parameters() if p.requires_grad])

    if is_ddp:
        actor_ddp = DDP(actor, device_ids=[device.index], find_unused_parameters=True)
        critic_ddp = DDP(critic, device_ids=[device.index], find_unused_parameters=False)
        actor_mod, critic_mod = actor_ddp.module, critic_ddp.module
    else:
        actor_ddp, critic_ddp = actor, critic
        actor_mod, critic_mod = actor, critic

    trainable_actor_params = [p for p in actor_mod.parameters() if p.requires_grad]
    optimizer_actor = torch.optim.AdamW(trainable_actor_params, lr=cfg.learning_rate_actor, weight_decay=0.0)
    optimizer_critic = torch.optim.AdamW(critic_mod.parameters(), lr=cfg.learning_rate_critic, weight_decay=0.0)
    scheduler_actor = torch.optim.lr_scheduler.LambdaLR(
        optimizer_actor,
        lr_lambda=lambda s: min(1.0, float(s + 1) / float(max(1, cfg.lr_warmup_steps)))
        if cfg.lr_warmup_steps > 0
        else 1.0,
    )

    expected_image_keys = [f"{k.replace('observation.images.', '')}_image" for k in actor.config.image_features]
    env = create_tactile_vectorized_env(
        env_name=cfg.task,
        num_envs=cfg.num_envs,
        spec=dr_spec,
        device=str(device),
        camera_size=84,
        expected_image_keys=expected_image_keys,
        rng_seed=cfg.seed + rank * 1000,
    )

    eval_nom_spec = TactileSim2RealSpec(name="eval_nominal")
    eval_stress_spec = TactileSim2RealSpec(
        name="eval_compound_occlude_slip",
        occlusion_mode="patch_agentview",
        patch_size=24,
        friction_scale=0.25,
        mass_scale=2.5,
    )

    reservoir = AuxShuffleReservoir(capacity=2048, dim=RAW_AUX_DIM, seed=cfg.seed) if cfg.arm == "B_shuffle" else None
    mb_shuffle_gen = torch.Generator()
    mb_shuffle_gen.manual_seed(cfg.seed + 777)

    try:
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

        num_chunks_local = (steps_per_iter // H) * n_envs
        mb_size = num_chunks_local // cfg.num_minibatches
        num_iterations = cfg.total_timesteps // (steps_per_iter * n_envs)

        best_balanced_sr = -1.0
        best_stress_sr = -1.0
        global_step = 0
        t_cum0 = time.perf_counter()

        def _encode_visual_cond(obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
            in_obs = {k: v for k, v in _strip_aux_obs(obs_dict).items() if k != "action"}
            in_obs = actor_mod.normalize_inputs(in_obs)
            return actor_mod.model.encode_observations(in_obs)

        def _eval_critic_rollout(obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
            obs_cond = _encode_visual_cond(obs_dict)
            ptac = obs_dict["observation.privileged_tactile"].to(device=device, dtype=torch.float32)
            ptrq = obs_dict["observation.privileged_torque"].to(device=device, dtype=torch.float32)
            raw_aux = apply_arm_aux_mask(ptac, ptrq, cfg.arm, reservoir=reservoir)
            return critic_mod(obs_cond, raw_aux)

        next_done = torch.zeros(n_envs)
        for it in range(1, num_iterations + 1):
            t_it0 = time.perf_counter()
            actor_ddp.eval()
            critic_ddp.eval()
            is_warmup_iter = it <= cfg.critic_warmup_iters
            done_eps, succs, step = 0, 0, 0

            with torch.no_grad():
                while step < steps_per_iter:
                    first_obs_chunk = {k: v.clone() for k, v in next_obs.items()}
                    actor_mod.reset()
                    for _a_idx in range(H):
                        obs_state_buf[step] = next_obs["observation.state"].cpu()
                        obs_priv_tac_buf[step] = next_obs["observation.privileged_tactile"].cpu()
                        obs_priv_trq_buf[step] = next_obs["observation.privileged_torque"].cpu()
                        for k in img_keys:
                            obs_img_buf[k][step] = next_obs[k].cpu()
                        dones_buf[step] = next_done

                        in_obs = _strip_aux_obs(next_obs)
                        action, _ = actor_mod.select_action(in_obs, zero_sampling=False, sde_sampling=False)
                        val = _eval_critic_rollout(next_obs)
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

                    chunk_obs = {k: v.clone() for k, v in _strip_aux_obs(first_obs_chunk).items()}
                    chunk_obs["action"] = actions_buf[step - H : step].permute(1, 0, 2).to(device)
                    c_loss, c_t, c_eps = actor_mod(chunk_obs, n_action_samples=n_samp)
                    cfm_losses_buf[step - H : step] = c_loss.cpu()
                    cfm_ts_buf[step - H : step] = c_t.cpu()
                    cfm_eps_buf[step - H : step] = c_eps.cpu()

                    c_dones = dones_buf[step - H : step]
                    inv = torch.zeros((H, n_envs))
                    for ei in range(n_envs):
                        d_pos = torch.where(c_dones[1:, ei] == 1)[0]
                        if len(d_pos) > 0:
                            inv[d_pos[0] + 1 :, ei] = 1.0
                    invalid_buf[step - H : step] = inv

                next_val = _eval_critic_rollout(next_obs).reshape(1, -1).cpu()

            train_sr = succs / max(1, done_eps)
            advantages, returns = calculate_advantage(
                values_buf, next_val, rewards_buf, dones_buf, next_done,
                steps_per_iter, cfg.discount, cfg.gae_lambda,
            )

            # Explained variance of Critic predictions BEFORE update (mechanistic test!)
            y_true = returns.reshape(-1).numpy()
            y_pred = values_buf.reshape(-1).numpy()
            var_y = float(np.var(y_true))
            explained_var = float(1.0 - np.var(y_true - y_pred) / (var_y + 1e-8)) if var_y > 1e-10 else 0.0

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
            b_priv_tac = _to_chunks(obs_priv_tac_buf)
            b_priv_trq = _to_chunks(obs_priv_trq_buf)
            b_imgs = {k: _to_chunks(obs_img_buf[k]) for k in img_keys}

            adv_c0 = b_adv[:, 0]
            adv_norm = (adv_c0 - adv_c0.mean()) / (adv_c0.std() + 1e-8)

            actor_ddp.train()
            critic_ddp.train()
            if cfg.freeze_vision_encoder:
                actor_mod.model.vision_encoder.eval()

            b_inds = np.arange(num_chunks_local)
            pg_losses, v_losses, clipfracs, gnorms, aux_norms = [], [], [], [], []
            for _ep in range(cfg.update_epochs):
                np.random.shuffle(b_inds)
                optimizer_actor.zero_grad(set_to_none=True)
                optimizer_critic.zero_grad(set_to_none=True)
                acc = 0

                for start in range(0, num_chunks_local, mb_size):
                    mb_i = b_inds[start : start + mb_size]
                    mb_act = b_actions[mb_i].to(device)
                    mb_old_c = b_old_cfm[mb_i].to(device)
                    mb_inv = b_invalid[mb_i].to(device)
                    mb_t = b_cfm_t[mb_i].to(device)
                    mb_eps = b_cfm_eps[mb_i].to(device)
                    mb_adv = adv_norm[mb_i].to(device)
                    mb_ret = b_ret[mb_i, 0].to(device)

                    mb_obs: Dict[str, torch.Tensor] = {
                        "observation.state": b_state[mb_i, 0].to(device),
                        "action": mb_act,
                    }
                    for k in img_keys:
                        mb_obs[k] = b_imgs[k][mb_i, 0].to(device)

                    if is_warmup_iter:
                        pg_val, cf_val = 0.0, 0.0
                    else:
                        B_mb = mb_act.shape[0]
                        t_in = mb_t[:, 0, :].reshape(B_mb * n_samp, 1, 1)
                        eps_in = mb_eps.permute(0, 2, 1, 3).reshape(B_mb * n_samp, H, action_dim)
                        new_c, _, _ = actor_ddp(mb_obs, n_action_samples=n_samp, cfm_loss_t=t_in, cfm_loss_eps=eps_in)
                        new_c = new_c.permute(1, 0, 2)

                        valid_w = (1.0 - mb_inv).unsqueeze(-1)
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

                    with torch.no_grad():
                        c_cond = _encode_visual_cond(mb_obs)
                    ptac = b_priv_tac[mb_i, 0].to(device)
                    ptrq = b_priv_trq[mb_i, 0].to(device)
                    raw_aux = apply_arm_aux_mask(ptac, ptrq, cfg.arm, shuffle_gen=mb_shuffle_gen)
                    aux_norms.append(float(raw_aux.norm(dim=-1).mean().item()))

                    v_pred = critic_ddp(c_cond, raw_aux).reshape(-1)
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

            cur_vec = torch.cat([p.detach().float().cpu().reshape(-1) for p in actor_mod.parameters() if p.requires_grad])
            bc_drift = float((cur_vec - init_vec_cpu).norm().item())

            eval_nom_sr, eval_stress_sr, eval_bal_sr = None, None, None
            if it % cfg.eval_freq == 0 or it == num_iterations:
                torch.cuda.empty_cache()
                for tag, espec in (("nom", eval_nom_spec), ("stress", eval_stress_spec)):
                    e_env = create_tactile_vectorized_env(
                        env_name=cfg.task,
                        num_envs=6,
                        spec=espec,
                        device=str(device),
                        camera_size=84,
                        expected_image_keys=expected_image_keys,
                        rng_seed=cfg.seed + (8888 if tag == "nom" else 9999),
                    )
                    try:
                        actor_mod.init_action_buffers(6)
                        sr_val = _quick_eval_vision(actor_mod, e_env, cfg.eval_episodes, zero_sampling=True)
                        if tag == "nom":
                            eval_nom_sr = sr_val
                        else:
                            eval_stress_sr = sr_val
                    finally:
                        e_env.close()
                actor_mod.init_action_buffers(cfg.num_envs)
                torch.cuda.empty_cache()
                eval_bal_sr = 0.5 * (eval_nom_sr + eval_stress_sr)
                if rank == 0:
                    if eval_bal_sr > best_balanced_sr:
                        best_balanced_sr = eval_bal_sr
                        save_visuotactile_checkpoint(actor_mod, out_dir / "checkpoints" / "best_balanced", adapter_mode=cfg.arm)
                    if eval_stress_sr > best_stress_sr:
                        best_stress_sr = eval_stress_sr
                        save_visuotactile_checkpoint(actor_mod, out_dir / "checkpoints" / "best_stress", adapter_mode=cfg.arm)

            if rank == 0 and (it % cfg.save_freq == 0 or it == num_iterations):
                save_visuotactile_checkpoint(actor_mod, out_dir / "checkpoints" / "latest", adapter_mode=cfg.arm)

            rec = {
                "iteration": it,
                "global_step": global_step,
                "arm": cfg.arm,
                "seed": cfg.seed,
                "clean_episode_prob": cfg.clean_episode_prob,
                "train_sr": round(train_sr, 4),
                "done_episodes": done_eps,
                "eval_nominal_sr": round(eval_nom_sr, 4) if eval_nom_sr is not None else None,
                "eval_compound_sr": round(eval_stress_sr, 4) if eval_stress_sr is not None else None,
                "eval_balanced_sr": round(eval_bal_sr, 4) if eval_bal_sr is not None else None,
                "pg_loss": round(float(np.mean(pg_losses)), 5),
                "v_loss": round(float(np.mean(v_losses)), 5),
                "v_explained_var": round(explained_var, 4),
                "aux_l2_norm": round(float(np.mean(aux_norms)) if aux_norms else 0.0, 4),
                "clipfrac": round(float(np.mean(clipfracs)), 4),
                "grad_norm_mean": round(float(np.mean(gnorms)) if gnorms else 0.0, 4),
                "bc_drift": round(bc_drift, 4),
                "iter_sec": round(time.perf_counter() - t_it0, 1),
                "cum_sec": round(time.perf_counter() - t_cum0, 1),
            }
            if rank == 0:
                with open(diag_jsonl, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                ev_str = (
                    f" | Nom={eval_nom_sr*100:.1f}% Occ+Slip={eval_stress_sr*100:.1f}% Bal={eval_bal_sr*100:.1f}%"
                    if eval_nom_sr is not None
                    else ""
                )
                logger.info(
                    f"[{cfg.arm} s{cfg.seed} it {it:>2d}/{num_iterations}] DR={train_sr*100:5.1f}%{ev_str} | "
                    f"v_loss={rec['v_loss']:.4f} EV={rec['v_explained_var']:.3f} | auxL2={rec['aux_l2_norm']:.2f} | "
                    f"drift={bc_drift:.3f} | {rec['iter_sec']:.0f}s"
                )

        if rank == 0:
            logger.info(
                f"=== [{cfg.arm} s{cfg.seed}] Complete! BestBal={best_balanced_sr*100:.1f}% BestStress={best_stress_sr*100:.1f}% ==="
            )
    finally:
        env.close()
        if is_ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main(tyro.cli(TactileAblationConfig, config=(tyro.conf.FlagConversionOff,)))
