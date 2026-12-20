#!/usr/bin/env python
"""
Track 3 — Chunk-Level Q-Critic Trainer on Precomputed Frozen obs_cond Embeddings.

Supports:
  - Target mode `mc`: Discounted Monte Carlo returns G_t (unbiased policy evaluation of proposal pi).
  - Target mode `td_expectile`: IQL-style Expectile V(s) + TD(0) Q(s, a) backup.
  - Loss type: `mse` (default baseline) or `bce` (binary cross-entropy on sigmoid output).
  - Single critic (`--num_ensembles 1`) or Conservative Ensemble (`--num_ensembles 5`).

Splits train/val strictly by episode_id (zero trajectory leakage) and logs full held-out
calibration, Spearman rank correlation, success AUROC, and action-sensitivity diagnostics.

Does NOT modify any file inside fpo-control/.
"""

from __future__ import annotations

import copy
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro

EXT_DIR = str(Path(__file__).resolve().parent)
if EXT_DIR not in sys.path:
    sys.path.insert(0, EXT_DIR)

from q_critic_model import (
    EnsembleQCritic,
    StateValueNet,
    binary_auroc,
    spearman_corr,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)


@dataclass
class TrainQConfig:
    dataset_path: str = "storage/runs/track3a_boxcleanup_bc/q_dataset.pt"
    output_dir: str = "storage/runs/track3a_boxcleanup_bc/critic_single_mse"
    target_mode: str = "mc"         # "mc" or "td_expectile"
    loss_type: str = "mse"          # "mse" or "bce"
    gamma: float = 0.96             # chunk-level discount (for H=8, 0.96^35 ~ 0.24)
    expectile_tau: float = 0.7      # only used when target_mode == "td_expectile"
    polyak_tau: float = 0.005       # target Q update rate for td_expectile
    iql_target_subset_size: int = 2 # [Audit Fix 4] Clipped Double-Q subset (2) instead of min over all K=5
    num_ensembles: int = 1
    bootstrap_ensemble: bool = True
    latent_dim: int = 256
    hidden_dim: int = 256
    dropout: float = 0.1
    epochs: int = 40
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-4
    val_frac: float = 0.15
    seed: int = 0
    device: str = "cuda"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_mc_returns(
    chunk_rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Compute exact discounted Monte Carlo return G_t backwards across contiguous episodes."""
    N = len(chunk_rewards)
    returns = torch.zeros(N, dtype=torch.float32)
    running = 0.0
    for i in reversed(range(N)):
        if dones[i].item():
            running = float(chunk_rewards[i].item())
        else:
            running = float(chunk_rewards[i].item()) + gamma * running
        returns[i] = running
    return returns


def expectile_loss(diff: torch.Tensor, tau: float) -> torch.Tensor:
    weight = torch.where(diff > 0, tau, 1.0 - tau)
    return (weight * (diff ** 2)).mean()


@torch.no_grad()
def evaluate_critic(
    critic: EnsembleQCritic,
    obs_cond_gpu: torch.Tensor,
    act_flat_gpu: torch.Tensor,
    mc_returns: torch.Tensor,
    ep_success: torch.Tensor,
    chunk_indices: torch.Tensor,
    val_idx: torch.Tensor,
    batch_size: int = 512,
) -> Dict[str, float]:
    critic.eval()
    device = obs_cond_gpu.device
    n_val = len(val_idx)
    preds_mean = []
    preds_std = []
    preds_perm = []

    # Deterministic permutation of actions within validation set for action-sensitivity check
    gen = torch.Generator(device=val_idx.device)
    gen.manual_seed(12345)
    perm_order = val_idx[torch.randperm(n_val, generator=gen, device=val_idx.device)]

    for start in range(0, n_val, batch_size):
        idx = val_idx[start : start + batch_size]
        idx_p = perm_order[start : start + batch_size]
        obs_b = obs_cond_gpu[idx].float()
        act_b = act_flat_gpu[idx].float()
        act_p = act_flat_gpu[idx_p].float()

        _, mean_q, std_q = critic.score(obs_b, act_b, mode="mean")
        _, mean_q_perm, _ = critic.score(obs_b, act_p, mode="mean")
        preds_mean.append(mean_q.cpu())
        preds_std.append(std_q.cpu())
        preds_perm.append(mean_q_perm.cpu())

    q_pred = torch.cat(preds_mean).numpy()
    q_std = torch.cat(preds_std).numpy()
    q_perm = torch.cat(preds_perm).numpy()

    idx_cpu = val_idx.cpu()
    y_mc = mc_returns[idx_cpu].numpy()
    y_succ = ep_success[idx_cpu].numpy()
    c_idx = chunk_indices[idx_cpu].numpy()

    mse = float(np.mean((q_pred - y_mc) ** 2))
    mae = float(np.mean(np.abs(q_pred - y_mc)))
    rho = spearman_corr(y_mc, q_pred)
    auroc_all = binary_auroc(y_succ, q_pred)

    early_mask = c_idx < 10
    late_mask = c_idx >= 10
    auroc_early = binary_auroc(y_succ[early_mask], q_pred[early_mask]) if np.any(early_mask) else 0.5
    auroc_late = binary_auroc(y_succ[late_mask], q_pred[late_mask]) if np.any(late_mask) else 0.5

    act_sens_abs = float(np.mean(np.abs(q_pred - q_perm)))
    q_total_std = float(np.std(q_pred))
    act_sens_ratio = act_sens_abs / max(q_total_std, 1e-8)

    return {
        "val_mse": mse,
        "val_mae": mae,
        "val_spearman_mc": rho,
        "val_auroc_all": auroc_all,
        "val_auroc_early": auroc_early,
        "val_auroc_late": auroc_late,
        "val_pred_mean": float(np.mean(q_pred)),
        "val_pred_std": q_total_std,
        "val_target_mean": float(np.mean(y_mc)),
        "val_ens_std_mean": float(np.mean(q_std)),
        "val_action_sensitivity_l1": act_sens_abs,
        "val_action_sensitivity_ratio": act_sens_ratio,
    }


def main(cfg: TrainQConfig) -> None:
    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    logger.info(f"Loading dataset from {cfg.dataset_path}...")
    data = torch.load(cfg.dataset_path, map_location="cpu", weights_only=False)
    meta = data["metadata"]

    obs_cond_fp16: torch.Tensor = data["obs_cond"]               # (N, D_obs) float16
    act_chunk_fp16: torch.Tensor = data["action_chunk_norm"]     # (N, H, D_act) float16
    chunk_rewards: torch.Tensor = data["chunk_rewards"].float()  # (N,)
    dones: torch.Tensor = data["dones"].bool()                   # (N,)
    episode_ids: torch.Tensor = data["episode_ids"].long()       # (N,)
    chunk_indices: torch.Tensor = data["chunk_indices"].long()   # (N,)
    ep_success: torch.Tensor = data["episode_success"].float()   # (N,)

    N_chunks, obs_dim = obs_cond_fp16.shape
    H, action_dim = act_chunk_fp16.shape[1], act_chunk_fp16.shape[2]
    act_flat_fp16 = act_chunk_fp16.reshape(N_chunks, H * action_dim)

    mc_returns = compute_mc_returns(chunk_rewards, dones, cfg.gamma)

    # Strict episode-level train/val split
    unique_eps = torch.unique(episode_ids).numpy()
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(unique_eps)
    n_val_eps = max(1, int(round(len(unique_eps) * cfg.val_frac)))
    val_ep_set = set(unique_eps[:n_val_eps].tolist())

    is_val = torch.tensor([int(e.item()) in val_ep_set for e in episode_ids], dtype=torch.bool)
    train_idx_cpu = torch.nonzero(~is_val, as_tuple=False).squeeze(-1)
    val_idx_cpu = torch.nonzero(is_val, as_tuple=False).squeeze(-1)

    logger.info(
        f"Dataset: {meta['num_episodes']} eps ({N_chunks} chunks) | obs_dim={obs_dim} | "
        f"act_chunk_dim={H*action_dim} (H={H}, D={action_dim}) | "
        f"Train={len(train_idx_cpu)} chunks ({len(unique_eps)-n_val_eps} eps) | "
        f"Val={len(val_idx_cpu)} chunks ({n_val_eps} eps)"
    )
    logger.info(
        f"MC Return stats (gamma={cfg.gamma}): mean={mc_returns.mean():.4f}, "
        f"std={mc_returns.std():.4f}, min={mc_returns.min():.4f}, max={mc_returns.max():.4f} | "
        f"Dataset Random-N=1 SR={100.0 * meta['random_n1_success_rate']:.2f}%"
    )

    # Move compact float16 tensors to GPU once for ultra-fast training
    obs_cond_gpu = obs_cond_fp16.to(device)
    act_flat_gpu = act_flat_fp16.to(device)
    mc_returns_gpu = mc_returns.to(device)
    rewards_gpu = chunk_rewards.to(device)
    dones_gpu = dones.to(device)
    train_idx_gpu = train_idx_cpu.to(device)
    val_idx_gpu = val_idx_cpu.to(device)

    # Precompute next_obs index (i+1 if not done else i; masked out by (1 - done))
    next_idx_all = torch.clamp(torch.arange(N_chunks, device=device) + 1, max=N_chunks - 1)

    use_sigmoid = True
    critic = EnsembleQCritic(
        obs_dim=obs_dim,
        action_chunk_dim=H * action_dim,
        num_ensembles=cfg.num_ensembles,
        latent_dim=cfg.latent_dim,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        use_sigmoid=use_sigmoid,
    ).to(device)

    # Separate optimizers per ensemble member (and optional bootstrapped index pools)
    member_optims = [
        torch.optim.AdamW(m.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        for m in critic.members
    ]
    member_scheds = [
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))
        for opt in member_optims
    ]

    member_train_pools: List[torch.Tensor] = []
    for k in range(cfg.num_ensembles):
        if cfg.bootstrap_ensemble and cfg.num_ensembles > 1:
            boot = train_idx_gpu[torch.randint(0, len(train_idx_gpu), (len(train_idx_gpu),), device=device)]
            member_train_pools.append(boot)
        else:
            member_train_pools.append(train_idx_gpu)

    # Optional IQL V-net & target Q-net for td_expectile
    value_net = None
    value_optim = None
    value_sched = None
    target_critic = None
    if cfg.target_mode == "td_expectile":
        value_net = StateValueNet(
            obs_dim=obs_dim, latent_dim=cfg.latent_dim, dropout=cfg.dropout, use_sigmoid=True
        ).to(device)
        value_optim = torch.optim.AdamW(value_net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        value_sched = torch.optim.lr_scheduler.CosineAnnealingLR(value_optim, T_max=max(1, cfg.epochs))
        target_critic = copy.deepcopy(critic).to(device)
        target_critic.eval()  # [Audit Fix 4] Keep target_critic in eval() so Dropout is disabled on targets!
        for p in target_critic.parameters():
            p.requires_grad_(False)
    elif cfg.target_mode != "mc":
        raise ValueError(f"Unknown target_mode: {cfg.target_mode}. Expected 'mc' or 'td_expectile'.")

    best_val_score = -1e9
    best_state_dict = None
    best_metrics = None
    history = []

    logger.info(
        f"Training Q-Critic: target_mode={cfg.target_mode} | loss={cfg.loss_type} | "
        f"K={cfg.num_ensembles} | epochs={cfg.epochs} | bs={cfg.batch_size} | lr={cfg.lr}"
    )

    for epoch in range(1, cfg.epochs + 1):
        critic.train()
        if value_net is not None:
            value_net.train()

        epoch_q_losses = []
        epoch_v_losses = []

        if cfg.target_mode == "mc":
            # Train each ensemble member k independently on MC returns
            for k, member in enumerate(critic.members):
                pool = member_train_pools[k]
                perm = pool[torch.randperm(len(pool), device=device)]
                opt = member_optims[k]

                for start in range(0, len(perm), cfg.batch_size):
                    idx = perm[start : start + cfg.batch_size]
                    obs_b = obs_cond_gpu[idx].float()
                    act_b = act_flat_gpu[idx].float()
                    target = mc_returns_gpu[idx].clamp(0.0, 1.0)

                    if cfg.loss_type == "bce":
                        logits = member.forward_logits(obs_b, act_b)
                        loss = F.binary_cross_entropy_with_logits(logits, target)
                    elif cfg.loss_type == "mse":
                        q_pred = member(obs_b, act_b)
                        loss = F.mse_loss(q_pred, target)
                    else:
                        raise ValueError(f"Unknown loss_type: {cfg.loss_type}")

                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(member.parameters(), 1.0)
                    opt.step()
                    epoch_q_losses.append(float(loss.item()))

                member_scheds[k].step()
        else:
            # Standard IQL: joint per-minibatch V(s) expectile + Q(s, a) TD backup + per-step Polyak update
            n_train = len(train_idx_gpu)
            member_perms = [
                pool[torch.randperm(len(pool), device=device)] for pool in member_train_pools
            ]
            perm_v = train_idx_gpu[torch.randperm(n_train, device=device)]

            for start in range(0, n_train, cfg.batch_size):
                # 1. Update V(s) toward expectile_tau of clipped Double-Q target (subset size M=2, .eval()!)
                idx_v = perm_v[start : start + cfg.batch_size]
                obs_v = obs_cond_gpu[idx_v].float()
                act_v = act_flat_gpu[idx_v].float()
                target_critic.eval()
                with torch.no_grad():
                    k_tot = len(target_critic.members)
                    m_sub = min(max(1, cfg.iql_target_subset_size), k_tot)
                    if m_sub == k_tot:
                        q_targ, _, _ = target_critic.score(obs_v, act_v, mode="min")
                    else:
                        sub_ids = torch.randperm(k_tot, device=device)[:m_sub].tolist()
                        q_preds = torch.stack([target_critic.members[sid](obs_v, act_v) for sid in sub_ids], dim=0)
                        q_targ = q_preds.min(dim=0).values
                value_net.train()
                v_pred = value_net(obs_v)
                v_loss = expectile_loss(q_targ - v_pred, cfg.expectile_tau)
                value_optim.zero_grad()
                v_loss.backward()
                torch.nn.utils.clip_grad_norm_(value_net.parameters(), 1.0)
                value_optim.step()
                epoch_v_losses.append(float(v_loss.item()))

                # 2. Update each ensemble Q_k(s, a) toward r + gamma * (1 - done) * V(s') with value_net.eval()!
                value_net.eval()
                for k, member in enumerate(critic.members):
                    idx_q = member_perms[k][start : start + cfg.batch_size]
                    if len(idx_q) == 0:
                        continue
                    obs_b = obs_cond_gpu[idx_q].float()
                    act_b = act_flat_gpu[idx_q].float()
                    with torch.no_grad():
                        next_obs_b = obs_cond_gpu[next_idx_all[idx_q]].float()
                        next_v = value_net(next_obs_b)
                        not_done = (~dones_gpu[idx_q]).float()
                        target = (rewards_gpu[idx_q] + cfg.gamma * not_done * next_v).clamp(0.0, 1.0)

                    if cfg.loss_type == "bce":
                        logits = member.forward_logits(obs_b, act_b)
                        loss = F.binary_cross_entropy_with_logits(logits, target)
                    elif cfg.loss_type == "mse":
                        q_pred = member(obs_b, act_b)
                        loss = F.mse_loss(q_pred, target)
                    else:
                        raise ValueError(f"Unknown loss_type: {cfg.loss_type}")

                    member_optims[k].zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(member.parameters(), 1.0)
                    member_optims[k].step()
                    epoch_q_losses.append(float(loss.item()))

                # 3. Per-minibatch Polyak update of target_critic
                with torch.no_grad():
                    for p, pt in zip(critic.parameters(), target_critic.parameters()):
                        pt.data.mul_(1.0 - cfg.polyak_tau).add_(cfg.polyak_tau * p.data)
                target_critic.eval()

            for sched in member_scheds:
                sched.step()
            value_sched.step()

        # Evaluate on held-out validation episodes
        val_metrics = evaluate_critic(
            critic=critic,
            obs_cond_gpu=obs_cond_gpu,
            act_flat_gpu=act_flat_gpu,
            mc_returns=mc_returns,
            ep_success=ep_success,
            chunk_indices=chunk_indices,
            val_idx=val_idx_gpu,
        )
        val_metrics["epoch"] = epoch
        val_metrics["train_q_loss"] = float(np.mean(epoch_q_losses))
        if epoch_v_losses:
            val_metrics["train_v_loss"] = float(np.mean(epoch_v_losses))
        history.append(val_metrics)

        # Select best checkpoint (penalize MSE overfitting more strongly on MC to prevent late overfit epochs)
        if cfg.target_mode == "td_expectile":
            selection_score = val_metrics["val_spearman_mc"] + 0.5 * val_metrics["val_auroc_all"]
        else:
            selection_score = val_metrics["val_spearman_mc"] - 2.0 * val_metrics["val_mse"]
        if selection_score > best_val_score:
            best_val_score = selection_score
            best_state_dict = copy.deepcopy(critic.state_dict())
            best_metrics = copy.deepcopy(val_metrics)

        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
            logger.info(
                f"Epoch {epoch:02d}/{cfg.epochs} | train_loss={val_metrics['train_q_loss']:.5f} | "
                f"val_mse={val_metrics['val_mse']:.5f} | Spearman={val_metrics['val_spearman_mc']:.4f} | "
                f"AUROC={val_metrics['val_auroc_all']:.4f} (early={val_metrics['val_auroc_early']:.3f}, "
                f"late={val_metrics['val_auroc_late']:.3f}) | "
                f"ActSens={val_metrics['val_action_sensitivity_l1']:.4f} "
                f"(ratio={val_metrics['val_action_sensitivity_ratio']:.2f}) | "
                f"EnsStd={val_metrics['val_ens_std_mean']:.4f}"
            )

    elapsed = time.perf_counter() - t0
    assert best_state_dict is not None and best_metrics is not None

    ckpt_path = out_dir / "q_critic.pt"
    torch.save(
        {
            "model_config": critic.get_config_dict(),
            "state_dict": best_state_dict,
            "train_config": vars(cfg),
            "dataset_metadata": meta,
            "best_val_metrics": best_metrics,
        },
        ckpt_path,
    )

    diag_path = out_dir / "train_diagnostics.json"
    diag_path.write_text(
        json.dumps(
            {
                "train_config": vars(cfg),
                "dataset_metadata": meta,
                "best_val_metrics": best_metrics,
                "elapsed_sec": elapsed,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    logger.info(
        f"Saved best Q-Critic (epoch {best_metrics['epoch']}) to {ckpt_path} in {elapsed:.1f}s | "
        f"Best Spearman={best_metrics['val_spearman_mc']:.4f} | AUROC={best_metrics['val_auroc_all']:.4f} | "
        f"MSE={best_metrics['val_mse']:.5f} | ActSensRatio={best_metrics['val_action_sensitivity_ratio']:.2f}"
    )


if __name__ == "__main__":
    main(tyro.cli(TrainQConfig, config=(tyro.conf.FlagConversionOff,)))
