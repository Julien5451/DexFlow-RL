#!/usr/bin/env python
"""
Track 3 — Shared Q-Critic Models, Batched Flow Candidate Sampling, and Diagnostics.

Does NOT modify any file inside fpo-control/.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lerobot.common.constants import ACTION


class TwoStreamQCritic(nn.Module):
    """Chunk-level Q-function Q(obs_cond, a_{0:H-1}) with balanced obs/action fusion.

    Why Two-Stream?
    For 3-camera ViT policies (e.g. TwoArmBoxCleanup), `obs_cond` has ~31,142 dims while
    the flattened action chunk (H=8, D=24) has only 192 dims. Naive concatenation lets the
    high-dimensional visual features drown out action gradients, collapsing Q(s, a) -> V(s).
    Projecting `obs_cond` and `action_chunk` into equal-width latent streams (default 256d each)
    and fusing `[h_obs, h_act, h_obs * h_act]` preserves strong action sensitivity.
    """

    def __init__(
        self,
        obs_dim: int,
        action_chunk_dim: int,
        latent_dim: int = 256,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        use_sigmoid: bool = True,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_chunk_dim = action_chunk_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.use_sigmoid = use_sigmoid

        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
        )
        self.act_encoder = nn.Sequential(
            nn.Linear(action_chunk_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(latent_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward_logits(self, obs_cond: torch.Tensor, action_chunk_flat: torch.Tensor) -> torch.Tensor:
        h_obs = self.obs_encoder(obs_cond)
        h_act = self.act_encoder(action_chunk_flat)
        fused = torch.cat([h_obs, h_act, h_obs * h_act], dim=-1)
        return self.head(fused).squeeze(-1)

    def forward(self, obs_cond: torch.Tensor, action_chunk_flat: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(obs_cond, action_chunk_flat)
        return torch.sigmoid(logits) if self.use_sigmoid else logits


class StateValueNet(nn.Module):
    """Lightweight state value network V(obs_cond) for IQL-style expectile backups."""

    def __init__(self, obs_dim: int, latent_dim: int = 256, dropout: float = 0.1, use_sigmoid: bool = True):
        super().__init__()
        self.use_sigmoid = use_sigmoid
        self.net = nn.Sequential(
            nn.Linear(obs_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim // 2),
            nn.LayerNorm(latent_dim // 2),
            nn.SiLU(),
            nn.Linear(latent_dim // 2, 1),
        )

    def forward(self, obs_cond: torch.Tensor) -> torch.Tensor:
        out = self.net(obs_cond).squeeze(-1)
        return torch.sigmoid(out) if self.use_sigmoid else out


class EnsembleQCritic(nn.Module):
    """Ensemble of K independent TwoStreamQCritic networks for uncertainty-aware Best-of-N."""

    def __init__(
        self,
        obs_dim: int,
        action_chunk_dim: int,
        num_ensembles: int = 1,
        latent_dim: int = 256,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        use_sigmoid: bool = True,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_chunk_dim = action_chunk_dim
        self.num_ensembles = num_ensembles
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.use_sigmoid = use_sigmoid

        self.members = nn.ModuleList(
            [
                TwoStreamQCritic(
                    obs_dim=obs_dim,
                    action_chunk_dim=action_chunk_dim,
                    latent_dim=latent_dim,
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                    use_sigmoid=use_sigmoid,
                )
                for _ in range(num_ensembles)
            ]
        )

    def forward_all(self, obs_cond: torch.Tensor, action_chunk_flat: torch.Tensor) -> torch.Tensor:
        """Returns tensor of shape (K, B) with each ensemble member's Q prediction."""
        return torch.stack([m(obs_cond, action_chunk_flat) for m in self.members], dim=0)

    def score(
        self,
        obs_cond: torch.Tensor,
        action_chunk_flat: torch.Tensor,
        mode: str = "mean",
        lcb_beta: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (score, mean_q, std_q), each of shape (B,)."""
        q_all = self.forward_all(obs_cond, action_chunk_flat)  # (K, B)
        mean_q = q_all.mean(dim=0)
        std_q = q_all.std(dim=0, unbiased=False) if q_all.shape[0] > 1 else torch.zeros_like(mean_q)

        if mode == "mean":
            score = mean_q
        elif mode == "min":
            score = q_all.min(dim=0).values
        elif mode == "lcb":
            score = mean_q - lcb_beta * std_q
        else:
            raise ValueError(f"Unknown scoring mode: {mode}. Expected one of mean, min, lcb.")
        return score, mean_q, std_q

    def get_config_dict(self) -> dict:
        return {
            "obs_dim": self.obs_dim,
            "action_chunk_dim": self.action_chunk_dim,
            "num_ensembles": self.num_ensembles,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "use_sigmoid": self.use_sigmoid,
        }


def load_q_critic_checkpoint(ckpt_path: str, device: torch.device) -> Tuple[EnsembleQCritic, dict]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = payload["model_config"]
    model = EnsembleQCritic(**cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


# -----------------------------------------------------------------------------
# Batched Flow Candidate Generation (Single ViT Pass + Parallel ODE Rollout)
# -----------------------------------------------------------------------------

@torch.inference_mode()
def encode_obs_cond(policy, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Runs normalize_inputs + frozen vision/state encoder ONCE, returning obs_cond (B, D_obs)."""
    policy.eval()
    norm_batch = policy.normalize_inputs(batch)
    return policy.model.encode_observations(norm_batch)


@torch.inference_mode()
def sample_n_action_chunks_from_obs_cond(
    policy,
    obs_cond: torch.Tensor,
    num_candidates: int,
    n_action_steps: int,
    zero_sampling: bool = False,
    noise_std: float = 1.0,
    max_microbatch: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate N candidate action chunks per env from precomputed obs_cond without re-running ViT.

    Args:
        policy: FlowMatchingPolicy in eval mode.
        obs_cond: (B, D_obs) precomputed observation conditioning.
        num_candidates: N candidate samples per env (forced to 1 if zero_sampling=True).
        n_action_steps: Execution horizon H <= policy.config.horizon.
        zero_sampling: If True, initialize flow ODE at x_1 = 0 (deterministic).
        noise_std: Gaussian proposal std sigma for x_1 ~ N(0, sigma^2 I) when not zero_sampling.
        max_microbatch: Chunk size for B*N to cap peak GPU VRAM.

    Returns:
        actions_env:  (B, N, H, action_dim) unnormalized actions ready for env.step().
        actions_norm: (B, N, H, action_dim) scaled normalized actions for Q-Critic input.
    """
    policy.eval()
    B, D_obs = obs_cond.shape
    N = 1 if zero_sampling else int(num_candidates)
    device = obs_cond.device
    horizon = policy.config.horizon
    action_dim = policy.model.action_dim
    flow_steps = policy.config.sampling_steps
    t_path = policy.get_schedule(device)

    # Precompute time embeddings once (flow_steps, timestep_embed_dim)
    t_embs = [
        policy.model.diffusion_step_encoder(torch.tensor([t_path[i]], device=device))
        for i in range(flow_steps)
    ]

    # Expand obs_cond: (B, N, D_obs) -> (B*N, D_obs)
    obs_rep = obs_cond.unsqueeze(1).expand(B, N, D_obs).reshape(B * N, D_obs)
    total = B * N

    if zero_sampling or noise_std <= 0.0:
        x_init = torch.zeros((total, horizon, action_dim), device=device, dtype=obs_cond.dtype)
    else:
        x_init = float(noise_std) * torch.randn((total, horizon, action_dim), device=device, dtype=obs_cond.dtype)

    out_scaled = torch.empty((total, horizon, action_dim), device=device, dtype=obs_cond.dtype)

    for start in range(0, total, max_microbatch):
        end = min(start + max_microbatch, total)
        mb = end - start
        x_t = x_init[start:end]
        obs_mb = obs_rep[start:end]

        for i in range(flow_steps):
            t_current = t_path[i]
            t_next = t_path[i + 1]
            dt = t_next - t_current
            timeembedding = t_embs[i].expand(mb, -1)

            net_out = policy.model(x_t, timeembedding, obs_mb)
            net_out = policy.config.mlp_output_scale * net_out

            if policy.config.transported_clip_value is not None:
                net_out = net_out.clamp(
                    -policy.config.transported_clip_value,
                    policy.config.transported_clip_value,
                )

            if policy.config.flow_network_output_param == "u":
                velocity = net_out
            elif policy.config.flow_network_output_param == "x0":
                if t_current > 1e-5:
                    velocity = (x_t - net_out) / t_current
                else:
                    velocity = torch.zeros_like(x_t)
            else:
                raise ValueError(f"Unknown flow_network_output_param: {policy.config.flow_network_output_param}")

            x_t = x_t + velocity * dt

        out_scaled[start:end] = policy.config.actor_scale * x_t

    actions_env_full = policy.unnormalize_outputs({ACTION: out_scaled})[ACTION]
    actions_norm = out_scaled[:, :n_action_steps, :].reshape(B, N, n_action_steps, action_dim)
    actions_env = actions_env_full[:, :n_action_steps, :].reshape(B, N, n_action_steps, action_dim)
    return actions_env, actions_norm


# -----------------------------------------------------------------------------
# Pure-NumPy Diagnostic Metrics (no scipy/sklearn required)
# -----------------------------------------------------------------------------

def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_x = x[order]
    n = len(x)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return 0.0
    rt = _average_ranks(y_true)
    rp = _average_ranks(y_pred)
    rt -= rt.mean()
    rp -= rp.mean()
    denom = float(np.sqrt(np.sum(rt * rt) * np.sum(rp * rp)))
    return float(np.sum(rt * rp) / denom) if denom > 1e-12 else 0.0


def binary_auroc(y_binary: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_binary > 0.5
    n_pos = int(np.sum(pos))
    n_neg = int(len(y_binary) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = _average_ranks(y_score)
    sum_pos_ranks = float(np.sum(ranks[pos]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))
