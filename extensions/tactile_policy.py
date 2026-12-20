#!/usr/bin/env python
"""
Track 7 (Phase H) — Zero-Initialized Residual Visuo-Tactile Flow Policy Adapter &
Two-Stream Balanced Tactile Value Critic.

Keeps upstream `fpo-control/` 100% unmodified while supporting all 5 Track 7 Arms:
  - Arm A (Vision-Only DR RL):        Standard FlowMatchingPolicy + Standard Critic(31142)
  - Arm B (Asymmetric Tactile Critic): Standard FlowMatchingPolicy + TwoStreamTactileCritic(31142, 156)
  - Arm C (Full Visuo-Tactile RL):    VisuoTactileFlowMatchingModel(mode="full") + TwoStreamTactileCritic
  - Arm D1 (Distilled Vision Student): Standard FlowMatchingPolicy (100% isomorphic to Arm A/B)
  - Arm D2 (Distilled Vision+Torque): VisuoTactileFlowMatchingModel(mode="torque_only")

Mathematical Guarantee:
  At initialization, `tac_proj_0` and `tac_proj_1` have weight == 0 and bias == 0,
  so `VisuoTactileFlowMatchingModel.forward()` produces BIT-FOR-BIT identical outputs
  (max |Delta| == 0.0) to the pretrained FlowMatchingMLPModel on iteration 0, while
  receiving non-zero gradients dL/dW_zero = (dL/dh) z_tac^T starting on iteration 1.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

import torch
from torch import Tensor, nn

from tactile_env import NUM_SLOTS, RAW_AUX_DIM, TACTILE_DIM, TACTILE_FEATS_PER_SLOT, TORQUE_DIM

logger = logging.getLogger(__name__)


class ZeroInitTactileAdapter(nn.Module):
    """Lightweight tactile/torque encoder with strictly zero-initialized residual projections
    targeting FlowMatchingMLPModel's hidden layers h0 (after mlp[0]) and h1 (after mlp[2]).
    """

    def __init__(
        self,
        mode: Literal["full", "torque_only"] = "full",
        latent_dim: int = 128,
        mlp_hidden_dim: int = 1024,
    ):
        super().__init__()
        self.mode = mode
        self.latent_dim = latent_dim
        self.mlp_hidden_dim = mlp_hidden_dim

        if mode == "full":
            # Shared per-finger / per-slot encoder: (B, 12, 9) -> (B, 12, 32)
            self.slot_encoder = nn.Sequential(
                nn.Linear(TACTILE_FEATS_PER_SLOT, 32),
                nn.LayerNorm(32),
                nn.Mish(),
                nn.Linear(32, 32),
                nn.Mish(),
            )
            # Right-hand pool (mean+max=64) + Left-hand pool (mean+max=64) + Torque (64) = 192
            self.torque_encoder = nn.Sequential(
                nn.Linear(TORQUE_DIM, 64),
                nn.LayerNorm(64),
                nn.Mish(),
            )
            self.fusion = nn.Sequential(
                nn.Linear(192, latent_dim),
                nn.LayerNorm(latent_dim),
                nn.Mish(),
            )
        elif mode == "torque_only":
            self.slot_encoder = None
            self.torque_encoder = nn.Sequential(
                nn.Linear(TORQUE_DIM, 128),
                nn.LayerNorm(128),
                nn.Mish(),
                nn.Linear(128, latent_dim),
                nn.LayerNorm(latent_dim),
                nn.Mish(),
            )
            self.fusion = nn.Identity()
        else:
            raise ValueError(f"Unknown adapter mode: {mode}")

        # Strictly zero-initialized ControlNet-style residual projections (~0.26M params total)
        self.tac_proj_0 = nn.Linear(latent_dim, mlp_hidden_dim)
        self.tac_proj_1 = nn.Linear(latent_dim, mlp_hidden_dim)
        nn.init.zeros_(self.tac_proj_0.weight)
        nn.init.zeros_(self.tac_proj_0.bias)
        nn.init.zeros_(self.tac_proj_1.weight)
        nn.init.zeros_(self.tac_proj_1.bias)

    def encode(self, batch: Dict[str, Tensor], target_batch_size: int, device: torch.device) -> Tensor:
        """Encode tactile/torque inputs into `z_tac` of shape `(target_batch_size, latent_dim)`.
        Automatically handles `n_action_samples` batch expansion from `FlowMatchingPolicy.forward_fpo`.
        """
        def _align(x: Optional[Tensor], dim: int) -> Tensor:
            if x is None:
                return torch.zeros((target_batch_size, dim), device=device, dtype=torch.float32)
            x = x.to(device=device, dtype=torch.float32)
            if x.ndim == 3:
                x = x[:, -1, :]  # take latest obs step if (B, T, D)
            if x.shape[0] == target_batch_size:
                return x
            if target_batch_size % x.shape[0] == 0:
                k = target_batch_size // x.shape[0]
                # Matches forward_fpo's unsqueeze(1).expand(B, k, ...).reshape(-1, ...)
                return x.repeat_interleave(k, dim=0)
            raise ValueError(
                f"Cannot align tactile batch size {x.shape[0]} to target_batch_size {target_batch_size}"
            )

        trq = _align(batch.get("observation.torque", None), TORQUE_DIM)
        h_trq = self.torque_encoder(trq)

        if self.mode == "torque_only":
            return self.fusion(h_trq)

        tac = _align(batch.get("observation.tactile", None), TACTILE_DIM)
        tac_slots = tac.reshape(target_batch_size, NUM_SLOTS, TACTILE_FEATS_PER_SLOT)
        h_slots = self.slot_encoder(tac_slots)  # (B, 12, 32)
        h_r = h_slots[:, 0:6, :]
        h_l = h_slots[:, 6:12, :]
        r_mean, r_max = h_r.mean(dim=1), h_r.max(dim=1).values
        l_mean, l_max = h_l.mean(dim=1), h_l.max(dim=1).values
        fused_in = torch.cat([r_mean, r_max, l_mean, l_max, h_trq], dim=-1)  # (B, 192)
        return self.fusion(fused_in)

    def get_proj_norms(self) -> Dict[str, float]:
        return {
            "tac_proj_0_norm": float(self.tac_proj_0.weight.detach().norm().item()),
            "tac_proj_1_norm": float(self.tac_proj_1.weight.detach().norm().item()),
        }


class VisuoTactileFlowMatchingModel(nn.Module):
    """Non-invasive wrapper around `FlowMatchingMLPModel` implementing stateless
    Zero-Init Residual Tactile/Torque conditioning (`fpo-control/` remains 100% untouched).
    """

    def __init__(
        self,
        base_model: nn.Module,
        mode: Literal["full", "torque_only"] = "full",
        latent_dim: int = 128,
    ):
        super().__init__()
        self.base_model = base_model
        self.base_cond_dim = int(base_model.global_cond_dim)
        self.latent_dim = int(latent_dim)
        self.mode = mode

        # Inspect mlp hidden dim (default 1024 for TwoArmBoxCleanup)
        mlp_h0_dim = int(base_model.mlp[0].out_features)
        self.tactile_adapter = ZeroInitTactileAdapter(
            mode=mode, latent_dim=latent_dim, mlp_hidden_dim=mlp_h0_dim
        )

        # Expose standard attributes expected by FlowMatchingPolicy & finetune_online_rl
        self.config = base_model.config
        self.action_dim = base_model.action_dim
        self.vision_encoder = base_model.vision_encoder
        self.diffusion_step_encoder = base_model.diffusion_step_encoder
        self.global_cond_dim = self.base_cond_dim  # Visual+proprio dim (31142)

        # Optional runtime blackout switch for clean counterfactual evaluation
        self.force_blackout: bool = False

    def encode_observations(self, batch: Dict[str, Tensor]) -> Tensor:
        """Returns stateless `[obs_cond (31142), z_tac (128)]` of shape `(B, 31270)`."""
        obs_cond = self.base_model.encode_observations(batch)
        B = obs_cond.shape[0]
        if self.force_blackout:
            z_tac = torch.zeros((B, self.latent_dim), device=obs_cond.device, dtype=obs_cond.dtype)
        else:
            z_tac = self.tactile_adapter.encode(batch, target_batch_size=B, device=obs_cond.device)
        return torch.cat([obs_cond, z_tac], dim=-1)

    def forward(self, x_t: Tensor, t_emb: Tensor, obs_cond_aug: Tensor) -> Tensor:
        B, T, D = x_t.shape
        x_t_flat = x_t.reshape(B, -1)

        if obs_cond_aug.shape[-1] == self.base_cond_dim + self.latent_dim:
            obs_cond = obs_cond_aug[:, : self.base_cond_dim]
            z_tac = obs_cond_aug[:, self.base_cond_dim :]
        else:
            obs_cond = obs_cond_aug
            z_tac = torch.zeros((B, self.latent_dim), device=x_t.device, dtype=x_t.dtype)

        mlp = self.base_model.mlp
        mlp_in = torch.cat([x_t_flat, t_emb, obs_cond], dim=-1)

        # [Audit Fix 7c] When force_blackout=True, bypass tac_proj_{0,1} completely (including learned biases!)
        if self.force_blackout:
            h = mlp[0](mlp_in)
            h = mlp[1](h)
            h = mlp[2](h)
            h = mlp[3](h)
        else:
            # Layer 0 + Zero-Init residual tactile injection -> Mish
            h = mlp[0](mlp_in) + self.tactile_adapter.tac_proj_0(z_tac)
            h = mlp[1](h)
            # Layer 1 + Zero-Init residual tactile injection -> Mish
            h = mlp[2](h) + self.tactile_adapter.tac_proj_1(z_tac)
            h = mlp[3](h)
        # Remaining layers (Linear(1024,1024) -> Mish -> Linear(1024, T*D))
        for layer in mlp[4:]:
            h = layer(h)

        return h.reshape(B, T, D)

    def initialize_layers(self, init_fn=None):
        self.base_model.initialize_layers(init_fn=init_fn)


class TwoStreamTactileCritic(nn.Module):
    """Balanced Two-Stream Value Critic fusing 31,142-dim visual+proprio `obs_cond`
    with 156-dim privileged tactile+torque features (prevents visual dimensionality
    from drowning out tactile signals, following Track 3's TwoStreamQCritic design).
    """

    def __init__(self, visual_obs_dim: int = 31142, aux_dim: int = RAW_AUX_DIM, hidden_dim: int = 512):
        super().__init__()
        self.visual_obs_dim = int(visual_obs_dim)
        self.aux_dim = int(aux_dim)

        self.vis_branch = nn.Sequential(
            nn.Linear(visual_obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.aux_branch = nn.Sequential(
            nn.Linear(aux_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, obs_cond: Tensor, raw_aux: Tensor) -> Tensor:
        vis_in = obs_cond[:, : self.visual_obs_dim]
        h_v = self.vis_branch(vis_in)
        h_a = self.aux_branch(raw_aux)
        return self.head(torch.cat([h_v, h_a], dim=-1))


def attach_tactile_adapter(
    policy,
    mode: Literal["full", "torque_only"] = "full",
    latent_dim: int = 128,
) -> VisuoTactileFlowMatchingModel:
    """Wrap `policy.model` in-place with `VisuoTactileFlowMatchingModel`."""
    device = next(policy.model.parameters()).device
    wrapped = VisuoTactileFlowMatchingModel(policy.model, mode=mode, latent_dim=latent_dim).to(device)
    policy.model = wrapped
    # Clear EMA model if mismatched parameter count; we evaluate raw online weights in FPO++
    if getattr(policy, "ema_model", None) is not None:
        policy.ema_model = None
    return wrapped


@torch.no_grad()
def verify_zero_init_equivalence(
    base_policy,
    tactile_policy,
    sample_batch: Dict[str, Tensor],
) -> float:
    """Verify that attaching a fresh ZeroInitTactileAdapter yields bit-for-bit identical
    action chunks on Iteration 0 (max_abs_diff == 0.0).
    """
    base_policy.eval()
    tactile_policy.eval()
    clean_batch = {
        k: v.clone()
        for k, v in sample_batch.items()
        if k not in (
            "observation.tactile",
            "observation.torque",
            "observation.privileged_tactile",
            "observation.privileged_torque",
            "observation.contact_metrics",
        )
    }
    full_batch = {
        k: v.clone()
        for k, v in sample_batch.items()
        if k not in (
            "observation.privileged_tactile",
            "observation.privileged_torque",
            "observation.contact_metrics",
        )
    }
    a_base, _ = base_policy.predict_action_chunk(clean_batch, zero_sampling=True, sde_sampling=False)
    a_tac, _ = tactile_policy.predict_action_chunk(full_batch, zero_sampling=True, sde_sampling=False)
    max_diff = float((a_base - a_tac).abs().max().item())
    logger.info(f"[Zero-Init Equivalence Check] max |a_tactile - a_base| = {max_diff:.2e}")
    assert max_diff < 1e-6, f"Zero-init equivalence FAILED! max_diff={max_diff}"
    return max_diff


def save_visuotactile_checkpoint(policy, ckpt_dir: Path, adapter_mode: Optional[str] = None):
    """Save standard base `FlowMatchingPolicy` into `ckpt_dir/policy/` AND (if wrapped)
    save the `ZeroInitTactileAdapter` weights into `ckpt_dir/tactile_adapter.pt`.
    """
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pol_dir = ckpt_dir / "policy"
    pol_dir.mkdir(parents=True, exist_ok=True)

    is_wrapped = isinstance(policy.model, VisuoTactileFlowMatchingModel)
    if is_wrapped:
        wrapped: VisuoTactileFlowMatchingModel = policy.model
        # Temporarily unwrap so save_pretrained writes clean standard safetensors
        policy.model = wrapped.base_model
        try:
            policy.save_pretrained(pol_dir)
        finally:
            policy.model = wrapped
        torch.save(
            {
                "mode": wrapped.mode,
                "latent_dim": wrapped.latent_dim,
                "adapter_state_dict": wrapped.tactile_adapter.state_dict(),
            },
            ckpt_dir / "tactile_adapter.pt",
        )
        (ckpt_dir / "tactile_adapter_cfg.json").write_text(
            json.dumps({"mode": wrapped.mode, "latent_dim": wrapped.latent_dim}, indent=2),
            encoding="utf-8",
        )
    else:
        policy.save_pretrained(pol_dir)
        if adapter_mode is not None:
            (ckpt_dir / "tactile_adapter_cfg.json").write_text(
                json.dumps({"mode": adapter_mode}, indent=2),
                encoding="utf-8",
            )


def load_visuotactile_policy(
    ckpt_dir: Path,
    device: str = "cuda",
    load_ema: bool = False,
):
    """Load either a standard `FlowMatchingPolicy` or a `VisuoTactileFlowMatchingModel`-wrapped
    policy from `ckpt_dir` (auto-detects `tactile_adapter.pt`).
    """
    from eval_checkpoint import load_policy

    policy = load_policy(Path(ckpt_dir), device=device, load_ema=load_ema)
    adapter_pt = Path(ckpt_dir) / "tactile_adapter.pt"
    if adapter_pt.exists():
        blob = torch.load(adapter_pt, map_location=device, weights_only=False)
        wrapped = attach_tactile_adapter(
            policy, mode=blob["mode"], latent_dim=int(blob["latent_dim"])
        )
        wrapped.tactile_adapter.load_state_dict(blob["adapter_state_dict"], strict=True)
        logger.info(
            f"[VisuoTactile] Loaded ZeroInitTactileAdapter (mode={blob['mode']}, "
            f"latent_dim={blob['latent_dim']}, norms={wrapped.tactile_adapter.get_proj_norms()})"
        )
    return policy
