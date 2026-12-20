#!/usr/bin/env python3
"""
Track 8 — Stage 2 (Part B.2): Strictly Fair Offline BC Pretraining
  - Run B1 (`shadow_bc_gaussian`): Gaussian Actor MLP [512,512,256,128] ELU + learned std (Gaussian NLL)
  - Run B2 (`shadow_bc_flow`)    : Flow Matching Velocity MLP [512,512,256,128] ELU + EMA (CFM loss)

Runs pure PyTorch on GPU (no simulator startup; ~2-3 min for 40k steps at bs=1024).
Saves checkpoints with exact `EmpiricalNormalization(157)` buffers and network keys
matching native RSL-RL `ActorCritic` and `isaaclab_fpo` `ActorCritic` for zero-friction
hot-start into `track8_finetune_rl.py`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn


HIDDEN_DIMS = [512, 512, 256, 128]
TIMESTEP_EMBED_DIM = 8
OBS_NORM_EPS = 1e-2  # Exact match to EmpiricalNormalization default eps=1e-2


def build_mlp(in_dim: int, out_dim: int, hidden_dims: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    layers.append(nn.Linear(in_dim, hidden_dims[0]))
    layers.append(nn.ELU())
    for i in range(len(hidden_dims)):
        if i == len(hidden_dims) - 1:
            layers.append(nn.Linear(hidden_dims[i], out_dim))
        else:
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


def embed_timestep(t: torch.Tensor, embed_dim: int = TIMESTEP_EMBED_DIM) -> torch.Tensor:
    freqs = 2.0 ** torch.arange(embed_dim // 2, device=t.device, dtype=t.dtype)
    scaled_t = t * freqs
    return torch.cat([torch.cos(scaled_t), torch.sin(scaled_t)], dim=-1)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def train_gaussian_bc(
    obs_tr: torch.Tensor,
    act_tr: torch.Tensor,
    obs_va: torch.Tensor,
    act_va: torch.Tensor,
    steps: int,
    batch_size: int,
    lr: float,
    device: str,
    out_dir: Path,
    norm_state: dict,
) -> dict:
    t0 = time.perf_counter()
    obs_dim, act_dim = obs_tr.shape[1], act_tr.shape[1]
    actor = build_mlp(obs_dim, act_dim, HIDDEN_DIMS).to(device)
    log_std = nn.Parameter(torch.full((act_dim,), math.log(0.35), device=device))

    opt = torch.optim.AdamW(
        list(actor.parameters()) + [log_std], lr=lr, weight_decay=1e-4
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    n_tr = obs_tr.shape[0]
    history = []
    best_val_nll = float("inf")
    best_state = None

    for step in range(1, steps + 1):
        idx = torch.randint(0, n_tr, (batch_size,), device=device)
        ob, ac = obs_tr[idx], act_tr[idx]
        mu = actor(ob)
        std = torch.exp(log_std.clamp(math.log(0.05), math.log(1.5)))
        # Gaussian NLL per dim
        nll = 0.5 * (((ac - mu) / std) ** 2 + 2.0 * torch.log(std)).mean()

        opt.zero_grad(set_to_none=True)
        nll.backward()
        nn.utils.clip_grad_norm_(list(actor.parameters()) + [log_std], 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 2000 == 0 or step == steps:
            with torch.no_grad():
                v_mu = actor(obs_va)
                v_std = torch.exp(log_std.clamp(math.log(0.05), math.log(1.5)))
                v_nll = float(
                    (0.5 * (((act_va - v_mu) / v_std) ** 2 + 2.0 * torch.log(v_std)).mean()).item()
                )
                v_mse = float(((act_va - v_mu) ** 2).mean().item())
                std_mean = float(v_std.mean().item())
            rec = {
                "step": step,
                "train_nll": round(float(nll.item()), 5),
                "val_nll": round(v_nll, 5),
                "val_mse": round(v_mse, 5),
                "std_mean": round(std_mean, 4),
            }
            history.append(rec)
            print(
                f"[B1 Gaussian BC | step {step:5d}/{steps}] "
                f"train_nll={rec['train_nll']:.4f} | val_nll={rec['val_nll']:.4f} | "
                f"val_mse={rec['val_mse']:.4f} | std={rec['std_mean']:.3f}"
            )
            if v_nll < best_val_nll:
                best_val_nll = v_nll
                best_state = {
                    "actor": copy.deepcopy(actor.state_dict()),
                    "std": v_std.detach().cpu().clone(),
                }

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "bc_gaussian.pt"
    torch.save(
        {
            "type": "gaussian_bc",
            "obs_dim": obs_dim,
            "action_dim": act_dim,
            "hidden_dims": HIDDEN_DIMS,
            "actor_state_dict": best_state["actor"],
            "std": best_state["std"],
            "obs_normalizer_state_dict": norm_state,
            "val_nll": best_val_nll,
            "history": history,
        },
        ckpt_path,
    )
    summary = {
        "policy": "shadow_bc_gaussian",
        "steps": steps,
        "batch_size": batch_size,
        "best_val_nll": round(best_val_nll, 5),
        "final_val_mse": history[-1]["val_mse"],
        "final_std_mean": history[-1]["std_mean"],
        "train_sec": round(time.perf_counter() - t0, 1),
        "ckpt_path": str(ckpt_path),
    }
    (out_dir / "bc_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_flow_bc(
    obs_tr: torch.Tensor,
    act_tr: torch.Tensor,
    obs_va: torch.Tensor,
    act_va: torch.Tensor,
    steps: int,
    batch_size: int,
    lr: float,
    ema_decay: float,
    device: str,
    out_dir: Path,
    norm_state: dict,
) -> dict:
    t0 = time.perf_counter()
    obs_dim, act_dim = obs_tr.shape[1], act_tr.shape[1]
    in_dim = obs_dim + TIMESTEP_EMBED_DIM + act_dim
    actor = build_mlp(in_dim, act_dim, HIDDEN_DIMS).to(device)
    ema_actor = copy.deepcopy(actor).eval()

    opt = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    n_tr = obs_tr.shape[0]
    history = []
    best_val_cfm = float("inf")
    best_ema_state = None
    sqrt_d = math.sqrt(float(act_dim))

    # Fixed validation noise/timesteps for deterministic val tracking
    gen = torch.Generator(device=device)
    gen.manual_seed(12345)
    val_eps = torch.randn(obs_va.shape[0], act_dim, device=device, generator=gen)
    val_t = 0.005 + 0.99 * torch.rand(obs_va.shape[0], 1, device=device, generator=gen)
    val_xt = val_t * val_eps + (1.0 - val_t) * act_va
    val_et = embed_timestep(val_t)
    val_u_tgt = val_eps - act_va

    for step in range(1, steps + 1):
        idx = torch.randint(0, n_tr, (batch_size,), device=device)
        ob, ac = obs_tr[idx], act_tr[idx]
        eps = torch.randn_like(ac)
        t = 0.005 + 0.99 * torch.rand((batch_size, 1), device=device)
        x_t = t * eps + (1.0 - t) * ac
        et = embed_timestep(t)
        u_pred = actor(torch.cat([ob, et, x_t], dim=-1))
        u_tgt = eps - ac
        # Exact sqrt-reduced velocity MSE matching isaaclab_fpo ActorCritic
        cfm_loss = (((u_pred - u_tgt) ** 2).sum(dim=-1) / sqrt_d).mean()

        opt.zero_grad(set_to_none=True)
        cfm_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema_actor, actor, ema_decay)

        if step == 1 or step % 2000 == 0 or step == steps:
            with torch.no_grad():
                vu = ema_actor(torch.cat([obs_va, val_et, val_xt], dim=-1))
                v_cfm = float((((vu - val_u_tgt) ** 2).sum(dim=-1) / sqrt_d).mean().item())
                v_mse = float(((vu - val_u_tgt) ** 2).mean().item())
            rec = {
                "step": step,
                "train_cfm_sqrt": round(float(cfm_loss.item()), 5),
                "val_cfm_sqrt": round(v_cfm, 5),
                "val_vel_mse": round(v_mse, 5),
            }
            history.append(rec)
            print(
                f"[B2 Flow BC     | step {step:5d}/{steps}] "
                f"train_cfm={rec['train_cfm_sqrt']:.4f} | val_cfm={rec['val_cfm_sqrt']:.4f} | "
                f"val_vel_mse={rec['val_vel_mse']:.4f}"
            )
            if v_cfm < best_val_cfm:
                best_val_cfm = v_cfm
                best_ema_state = copy.deepcopy(ema_actor.state_dict())

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "bc_flow.pt"
    torch.save(
        {
            "type": "flow_bc",
            "obs_dim": obs_dim,
            "action_dim": act_dim,
            "hidden_dims": HIDDEN_DIMS,
            "timestep_embed_dim": TIMESTEP_EMBED_DIM,
            "actor_state_dict": best_ema_state,
            "raw_actor_state_dict": actor.state_dict(),
            "obs_normalizer_state_dict": norm_state,
            "val_cfm_sqrt": best_val_cfm,
            "history": history,
        },
        ckpt_path,
    )
    summary = {
        "policy": "shadow_bc_flow",
        "steps": steps,
        "batch_size": batch_size,
        "ema_decay": ema_decay,
        "best_val_cfm_sqrt": round(best_val_cfm, 5),
        "final_val_vel_mse": history[-1]["val_vel_mse"],
        "train_sec": round(time.perf_counter() - t0, 1),
        "ckpt_path": str(ckpt_path),
    }
    (out_dir / "bc_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Track 8 Part B: Offline Gaussian & Flow BC Pretraining")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ema_decay", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = args.device

    print(f"[Track 8 BC] Loading dataset {args.dataset}...")
    ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
    obs_raw = ds["obs"].float()
    actions = ds["actions"].float()
    obs_mean = ds["obs_mean"].float()
    obs_var = ds["obs_var"].float()
    obs_std = ds["obs_std"].float()
    obs_count = int(ds["obs_count"])

    # Exact EmpiricalNormalization formula: (x - _mean) / (_std + eps)
    obs_normed = (obs_raw - obs_mean) / (obs_std + OBS_NORM_EPS)

    # Exact state_dict compatible with both rsl_rl & isaaclab_fpo EmpiricalNormalization
    norm_state = {
        "_mean": obs_mean.clone(),
        "_var": obs_var.clone(),
        "_std": obs_std.clone(),
        "count": torch.tensor(obs_count, dtype=torch.long),
    }

    # 95% / 5% deterministic train/val split
    n = obs_normed.shape[0]
    perm = torch.randperm(n)
    n_val = max(4096, int(0.05 * n))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    obs_tr = obs_normed[tr_idx].to(device)
    act_tr = actions[tr_idx].to(device)
    obs_va = obs_normed[va_idx].to(device)
    act_va = actions[va_idx].to(device)
    print(f"[Track 8 BC] Train={obs_tr.shape[0]}, Val={obs_va.shape[0]}, obs_dim={obs_tr.shape[1]}, act_dim={act_tr.shape[1]}")

    out_root = Path(args.output_root).resolve()
    s_gauss = train_gaussian_bc(
        obs_tr, act_tr, obs_va, act_va,
        steps=args.steps, batch_size=args.batch_size, lr=args.lr,
        device=device, out_dir=out_root / "shadow_bc_gaussian", norm_state=norm_state,
    )
    s_flow = train_flow_bc(
        obs_tr, act_tr, obs_va, act_va,
        steps=args.steps, batch_size=args.batch_size, lr=args.lr, ema_decay=args.ema_decay,
        device=device, out_dir=out_root / "shadow_bc_flow", norm_state=norm_state,
    )
    print("[Track 8 BC] Both B1 (Gaussian) and B2 (Flow) BC pretraining complete!")
    print(json.dumps({"B1_gaussian": s_gauss, "B2_flow": s_flow}, indent=2))


if __name__ == "__main__":
    main()
