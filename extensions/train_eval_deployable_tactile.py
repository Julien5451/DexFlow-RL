#!/usr/bin/env python
"""
P0 Experiment 3 — Hardware-Deployable 6-Tier Tactile Observation Ablation &
Sensor Non-Ideality Stress Pipeline (`TwoArmBoxCleanup`).

Implements a zero-confounder, compute-efficient 3-stage scientific pipeline:
  Stage 1 (`collect`): Roll out the strongest Oracle Visuo-Tactile Teacher (`Arm C`) on mixed
      nominal + compound-DR episodes (`300` successful episodes) and SIMULTANEOUSLY record
      ALL 6 observation tiers per frame in ONE shared dataset (`deployable_6tier_dataset.pt`):
        - `T0_vision_prop`       (  0D aux): Vision + Proprioception (baseline)
        - `T1_torque_only`       ( 48D aux): 24-DoF joint motor-current proxy (`qfrc_actuator`)
        - `T2_normal_only`       ( 36D aux): Pressure-only tactile (NO shear, NO mu, NO obj ID)
        - `T3_normal_shear`      ( 72D aux): Normal + Shear 3-axis tactile (NO true mu, NO obj ID)
        - `T4_tactile_array`     ( 96D aux): Pad-local 2x2 taxel array (NO true mu, NO obj ID, NO xyz)
        - `T5_oracle_privileged` (156D aux): Full sim-privileged (true mu + obj ID + exact xyz + torque)

  Stage 2 (`train`): Train matched students across ALL 6 tiers (supports multi-seed `0,1,2`,
      ~4 min/student on RTX 4090!) from identical initialization (`boxcleanup_fpo++_960k`),
      identical teacher trajectories, identical Zero-Init Residual Adapter capacity (`latent=128`),
      explicit `EMAModel(decay=0.995)`, and per-sample GPU geometric augmentation.

  Stage 3 (`eval`): Evaluate all 6 tiers (multi-seed mean ± SD) across the 9-scenario
      hardware-deployability & sensor non-ideality matrix:
        nominal | compound_occlude_slip | unseen_material_ultraslip (0.15x mu) | unseen_heavy_5.0x
        sensor_async_50ms | sensor_async_100ms | sensor_sat30N_drift | sensor_dropout_25pct | sensor_res_degrade_1x1

Does NOT modify any file inside `fpo-control/`.
"""

from __future__ import annotations

import copy
import csv
import json
import logging
import multiprocessing as mp
import os
import random
import sys
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import tyro
from diffusers.training_utils import EMAModel

EXT_DIR = str(Path(__file__).resolve().parent)
if EXT_DIR not in sys.path:
    sys.path.insert(0, EXT_DIR)

REPO_MANIP_DIR = os.environ.get(
    "FPO_MANIP_DIR",
    str(Path(__file__).resolve().parent.parent / "fpo-control" / "manipulation_experiments"),
)
if REPO_MANIP_DIR not in sys.path:
    sys.path.insert(0, REPO_MANIP_DIR)

from deployable_tactile_env import (
    DEFAULT_TAXEL_GRID,
    TactileTier,
    build_deployable_eval_specs,
    build_deployable_train_dr_spec,
    create_deployable_tactile_vectorized_env,
    get_tier_dim,
)
from distill_visuotactile_to_student import apply_batch_geo_aug
from eval_checkpoint import load_policy
from tactile_policy import load_visuotactile_policy

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", force=True)
logger = logging.getLogger(__name__)

ALL_TIERS: Tuple[TactileTier, ...] = (
    "T0_vision_prop",
    "T1_torque_only",
    "T2_normal_only",
    "T3_normal_shear",
    "T4_tactile_array",
    "T5_oracle_privileged",
)


def extract_tier_aux_tensor(
    obs: Dict[str, torch.Tensor], tier: TactileTier, device: torch.device
) -> Optional[torch.Tensor]:
    """Return the exact observation vector `(B, D_tier)` for a given deployability tier."""
    if tier == "T0_vision_prop":
        return None
    if tier == "T1_torque_only":
        return obs["observation.torque"].to(device=device, dtype=torch.float32)
    if tier == "T2_normal_only":
        return obs["observation.deploy_t2_normal"].to(device=device, dtype=torch.float32)
    if tier == "T3_normal_shear":
        return obs["observation.deploy_t3_shear"].to(device=device, dtype=torch.float32)
    if tier == "T4_tactile_array":
        return obs["observation.deploy_t4_array"].to(device=device, dtype=torch.float32)
    if tier == "T5_oracle_privileged":
        return torch.cat(
            [
                obs["observation.tactile"].to(device=device, dtype=torch.float32),
                obs["observation.torque"].to(device=device, dtype=torch.float32),
            ],
            dim=-1,
        )
    raise ValueError(f"Unknown tier: {tier}")


class GenericZeroInitAuxAdapter(nn.Module):
    """Unified zero-initialized residual adapter accepting ANY deployable tactile tier dimension `aux_dim`
    and injecting into `FlowMatchingMLPModel.mlp[0]` and `mlp[2]` with guaranteed max |Delta| == 0 at step 0.
    """

    def __init__(self, aux_dim: int, latent_dim: int = 128, mlp_hidden_dim: int = 1024):
        super().__init__()
        self.aux_dim = int(aux_dim)
        self.latent_dim = int(latent_dim)
        self.mlp_hidden_dim = int(mlp_hidden_dim)

        self.encoder = nn.Sequential(
            nn.Linear(self.aux_dim, 128),
            nn.LayerNorm(128),
            nn.Mish(),
            nn.Linear(128, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Mish(),
        )
        self.proj_0 = nn.Linear(latent_dim, mlp_hidden_dim)
        self.proj_1 = nn.Linear(latent_dim, mlp_hidden_dim)
        nn.init.zeros_(self.proj_0.weight)
        nn.init.zeros_(self.proj_0.bias)
        nn.init.zeros_(self.proj_1.weight)
        nn.init.zeros_(self.proj_1.bias)

    def encode(self, aux_vec: Optional[torch.Tensor], target_B: int, device: torch.device) -> torch.Tensor:
        if aux_vec is None:
            return torch.zeros((target_B, self.latent_dim), device=device, dtype=torch.float32)
        x = aux_vec.to(device=device, dtype=torch.float32)
        if x.ndim == 3:
            x = x[:, -1, :]
        if x.shape[0] != target_B and target_B % x.shape[0] == 0:
            x = x.repeat_interleave(target_B // x.shape[0], dim=0)
        return self.encoder(x)


class TieredFlowMatchingWrapper(nn.Module):
    """Stateless wrapper injecting `GenericZeroInitAuxAdapter` into `FlowMatchingMLPModel` for any tier."""

    def __init__(self, base_model: nn.Module, tier: TactileTier, aux_dim: int, latent_dim: int = 128):
        super().__init__()
        self.base_model = base_model
        self.tier: TactileTier = tier
        self.aux_dim = int(aux_dim)
        self.base_cond_dim = int(base_model.global_cond_dim)
        self.latent_dim = int(latent_dim)
        mlp_h = int(base_model.mlp[0].out_features)
        self.aux_adapter = GenericZeroInitAuxAdapter(aux_dim=aux_dim, latent_dim=latent_dim, mlp_hidden_dim=mlp_h)

        self.config = base_model.config
        self.action_dim = base_model.action_dim
        self.vision_encoder = base_model.vision_encoder
        self.diffusion_step_encoder = base_model.diffusion_step_encoder
        self.global_cond_dim = self.base_cond_dim

    def encode_observations(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        obs_cond = self.base_model.encode_observations(batch)
        B = obs_cond.shape[0]
        aux = batch.get("observation.tier_aux", None)
        if aux is None:
            aux = extract_tier_aux_tensor(batch, self.tier, obs_cond.device)
        z = self.aux_adapter.encode(aux, B, obs_cond.device)
        return torch.cat([obs_cond, z], dim=-1)

    def forward(self, x_t: torch.Tensor, t_emb: torch.Tensor, obs_cond_aug: torch.Tensor) -> torch.Tensor:
        B, T, D = x_t.shape
        x_flat = x_t.reshape(B, -1)
        obs_cond = obs_cond_aug[:, : self.base_cond_dim]
        z = obs_cond_aug[:, self.base_cond_dim :]
        mlp = self.base_model.mlp
        h = mlp[0](torch.cat([x_flat, t_emb, obs_cond], dim=-1)) + self.aux_adapter.proj_0(z)
        h = mlp[1](h)
        h = mlp[2](h) + self.aux_adapter.proj_1(z)
        h = mlp[3](h)
        for layer in mlp[4:]:
            h = layer(h)
        return h.reshape(B, T, D)


def save_tiered_student(policy, ckpt_dir: Path, tier: TactileTier, aux_dim: int, taxel_grid: int) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pol_dir = ckpt_dir / "policy"
    pol_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(policy.model, TieredFlowMatchingWrapper):
        wrapped = policy.model
        policy.model = wrapped.base_model
        try:
            policy.save_pretrained(pol_dir)
        finally:
            policy.model = wrapped
        torch.save(
            {
                "tier": tier,
                "aux_dim": aux_dim,
                "taxel_grid": taxel_grid,
                "latent_dim": wrapped.latent_dim,
                "adapter_state_dict": wrapped.aux_adapter.state_dict(),
            },
            ckpt_dir / "tier_adapter.pt",
        )
    else:
        policy.save_pretrained(pol_dir)
    (ckpt_dir / "tier_meta.json").write_text(
        json.dumps({"tier": tier, "aux_dim": aux_dim, "taxel_grid": taxel_grid}, indent=2),
        encoding="utf-8",
    )


def load_tiered_student(ckpt_dir: Path, device: str = "cuda"):
    policy = load_policy(ckpt_dir, device=device, load_ema=False)
    ad_path = ckpt_dir / "tier_adapter.pt"
    if ad_path.exists():
        blob = torch.load(ad_path, map_location=device, weights_only=False)
        wrapped = TieredFlowMatchingWrapper(
            policy.model, tier=blob["tier"], aux_dim=int(blob["aux_dim"]), latent_dim=int(blob["latent_dim"])
        ).to(device)
        wrapped.aux_adapter.load_state_dict(blob["adapter_state_dict"], strict=True)
        policy.model = wrapped
        policy.ema_model = None
    policy.eval()
    return policy


def _strip_all_aux(obs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    drop = {
        "observation.tactile",
        "observation.torque",
        "observation.privileged_tactile",
        "observation.privileged_torque",
        "observation.contact_metrics",
        "observation.deploy_t2_normal",
        "observation.deploy_t3_shear",
        "observation.deploy_t4_array",
    }
    return {k: v for k, v in obs.items() if k not in drop}


@torch.no_grad()
def collect_shared_6tier_dataset(
    teacher_ckpt: Path,
    out_path: Path,
    target_nominal_eps: int,
    target_dr_zero_eps: int,
    target_dr_sigma_eps: int,
    num_envs: int,
    taxel_grid: int,
    device: str,
    seed: int,
) -> dict:
    """Collect successful teacher rollouts while simultaneously recording ALL 6 observation tiers per frame."""
    teacher = load_visuotactile_policy(teacher_ckpt, device=device, load_ema=False)
    teacher.eval()
    teacher.config.n_action_steps = 16
    img_keys = [f"{k.replace('observation.images.', '')}_image" for k in teacher.config.image_features]

    ep_list: List[Dict[str, np.ndarray]] = []
    meta_stats = {}

    phases = [
        ("nominal_zero", build_deployable_eval_specs(taxel_grid)[0], target_nominal_eps, True, 0.0),
        ("dr_zero", build_deployable_train_dr_spec(taxel_grid), target_dr_zero_eps, True, 0.0),
        ("dr_sigma025", build_deployable_train_dr_spec(taxel_grid), target_dr_sigma_eps, False, 0.25),
    ]

    for p_idx, (pname, spec, target_n, zero_s, sigma) in enumerate(phases):
        if target_n <= 0:
            continue
        env = create_deployable_tactile_vectorized_env(
            env_name="TwoArmBoxCleanup",
            num_envs=num_envs,
            spec=spec,
            device=device,
            camera_size=84,
            expected_image_keys=img_keys,
            rng_seed=seed + p_idx * 300,
        )
        try:
            obs, _ = env.reset()
            queues = [deque() for _ in range(num_envs)]
            buf = [defaultdict(list) for _ in range(num_envs)]
            kept, total = 0, 0
            while kept < target_n:
                need = [i for i in range(num_envs) if len(queues[i]) == 0]
                if need:
                    sub = {
                        k: v[need]
                        for k, v in obs.items()
                        if k.startswith("observation.images.")
                        or k in ("observation.state", "observation.tactile", "observation.torque")
                    }
                    teacher.exploration_noise_std = sigma
                    chunks, _ = teacher.predict_action_chunk(sub, zero_sampling=zero_s, sde_sampling=False)
                    for li, eid in enumerate(need):
                        queues[eid].extend(chunks[li, :16, :])

                action = torch.stack([queues[i].popleft() for i in range(num_envs)], dim=0)
                for i in range(num_envs):
                    buf[i]["state"].append(obs["observation.state"][i].cpu().numpy().astype(np.float32))
                    for k in obs.keys():
                        if k.startswith("observation.images."):
                            img_u8 = (obs[k][i].cpu().numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8)
                            buf[i][k].append(img_u8)
                    buf[i]["T1_torque_only"].append(obs["observation.torque"][i].cpu().numpy().astype(np.float16))
                    buf[i]["T2_normal_only"].append(obs["observation.deploy_t2_normal"][i].cpu().numpy().astype(np.float16))
                    buf[i]["T3_normal_shear"].append(obs["observation.deploy_t3_shear"][i].cpu().numpy().astype(np.float16))
                    buf[i]["T4_tactile_array"].append(obs["observation.deploy_t4_array"][i].cpu().numpy().astype(np.float16))
                    t5 = np.concatenate(
                        [obs["observation.tactile"][i].cpu().numpy(), obs["observation.torque"][i].cpu().numpy()], axis=-1
                    ).astype(np.float16)
                    buf[i]["T5_oracle_privileged"].append(t5)
                    buf[i]["action"].append(action[i].cpu().numpy().astype(np.float32))

                obs, rew, term, trunc, _ = env.step(action)
                done = term | trunc
                for i in range(num_envs):
                    if bool(done[i].item()):
                        queues[i].clear()
                        total += 1
                        if float(rew[i].item()) == 1.0 and kept < target_n:
                            ep_dict = {k: np.stack(v, axis=0) for k, v in buf[i].items()}
                            ep_list.append(ep_dict)
                            kept += 1
                        buf[i] = defaultdict(list)
            sr = kept / max(1, total)
            meta_stats[pname] = {"kept": kept, "total": total, "teacher_sr": round(sr, 4)}
            logger.info(f"[P0 Exp 3 Collect] Phase {pname}: kept {kept}/{total} (teacher SR={sr*100:.1f}%)")
        finally:
            env.close()

    total_frames = sum(ep["action"].shape[0] for ep in ep_list)
    torch.save({"episodes": ep_list, "taxel_grid": taxel_grid, "stats": meta_stats}, out_path)
    logger.info(f"[P0 Exp 3 Collect] Saved {len(ep_list)} eps ({total_frames} frames) -> {out_path}")
    return {"episodes": len(ep_list), "frames": total_frames, "stats": meta_stats}


def train_single_tier_student(
    dataset: dict,
    tier: TactileTier,
    init_ckpt: Path,
    out_dir: Path,
    train_steps: int,
    batch_size: int,
    lr_base: float,
    lr_adapter: float,
    ema_decay: float,
    seed: int,
    device: str,
) -> dict:
    """Train one student policy on the shared multi-tier dataset for the specified tier."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    t0 = time.perf_counter()
    episodes = dataset["episodes"]
    taxel_grid = int(dataset["taxel_grid"])
    aux_dim = get_tier_dim(tier, taxel_grid)

    # Flatten episode index table for O(1) padded H=16 chunk sampling
    H = 16
    index_pairs = []
    for ei, ep in enumerate(episodes):
        T = ep["action"].shape[0]
        for ti in range(T):
            index_pairs.append((ei, ti))
    n_samples = len(index_pairs)
    img_keys = [k for k in episodes[0].keys() if k.startswith("observation.images.")]

    policy = load_policy(init_ckpt, device=device, load_ema=False)
    policy.config.n_action_steps = H
    if aux_dim > 0:
        policy.model = TieredFlowMatchingWrapper(policy.model, tier=tier, aux_dim=aux_dim, latent_dim=128).to(device)
        policy.ema_model = None

    # Freeze vision encoder? Keep UNFROZEN with small LR (or frozen per Track 7 Arm D — Track 7 Arm D kept ViT trainable
    # with cosine decay; let's freeze ViT=False to match Track 7 Arm D1/D2 exactly for high occlusion recovery!)
    base_params, ad_params = [], []
    for n, p in policy.model.named_parameters():
        p.requires_grad = True
        if "aux_adapter" in n:
            ad_params.append(p)
        else:
            base_params.append(p)

    groups = [{"params": base_params, "lr": lr_base}]
    if ad_params:
        groups.append({"params": ad_params, "lr": lr_adapter})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_steps, eta_min=1e-6)
    ema = EMAModel(policy.model.parameters(), decay=ema_decay, use_ema_warmup=False)

    policy.train()
    losses = []
    for step in range(1, train_steps + 1):
        idxs = np.random.randint(0, n_samples, size=batch_size)
        states = np.zeros((batch_size, episodes[0]["state"].shape[-1]), dtype=np.float32)
        actions = np.zeros((batch_size, H, episodes[0]["action"].shape[-1]), dtype=np.float32)
        pad_mask = np.zeros((batch_size, H), dtype=np.bool_)
        imgs = {k: np.zeros((batch_size, 3, 84, 84), dtype=np.uint8) for k in img_keys}
        aux_arr = np.zeros((batch_size, aux_dim), dtype=np.float32) if aux_dim > 0 else None

        for bi, idx in enumerate(idxs):
            ei, ti = index_pairs[idx]
            ep = episodes[ei]
            T = ep["action"].shape[0]
            states[bi] = ep["state"][ti]
            for k in img_keys:
                imgs[k][bi] = ep[k][ti]
            if aux_arr is not None:
                aux_arr[bi] = ep[tier][ti].astype(np.float32)
            end = min(ti + H, T)
            span = end - ti
            actions[bi, :span] = ep["action"][ti:end]
            if span < H:
                actions[bi, span:] = ep["action"][T - 1]
                pad_mask[bi, span:] = True

        batch = {
            "observation.state": torch.from_numpy(states).to(device),
            "action": torch.from_numpy(actions).to(device),
            "action_is_pad": torch.from_numpy(pad_mask).to(device),
        }
        for k in img_keys:
            im_t = torch.from_numpy(imgs[k]).to(device=device, dtype=torch.float32) / 255.0
            batch[k] = apply_batch_geo_aug(im_t)
        if aux_arr is not None:
            batch["observation.tier_aux"] = torch.from_numpy(aux_arr).to(device)

        # Compute standard CFM loss with action_is_pad masking
        norm_b = policy.normalize_inputs(batch)
        norm_b = policy.normalize_targets(norm_b)
        act_norm = norm_b["action"]
        obs_cond = policy.model.encode_observations(norm_b)
        t_samp = torch.rand((batch_size, 1, 1), device=device)
        noise = torch.randn_like(act_norm)
        x_t = (1.0 - t_samp) * noise + t_samp * act_norm
        u_target = act_norm - noise
        t_emb = policy.model.diffusion_step_encoder(t_samp.squeeze(-1).squeeze(-1))
        v_pred = policy.model(x_t, t_emb, obs_cond)
        valid = (~batch["action_is_pad"]).float().unsqueeze(-1)
        loss = (((v_pred - u_target) ** 2) * valid).sum() / (valid.sum() * act_norm.shape[-1] + 1e-8)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(policy.model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        ema.step(policy.model.parameters())
        losses.append(float(loss.item()))

        if step % 1000 == 0 or step == train_steps:
            logger.info(
                f"  [Train {tier:20s} s{seed} | step {step:4d}/{train_steps}] "
                f"loss={np.mean(losses[-100:]):.5f} | {time.perf_counter()-t0:.1f}s"
            )

    # Copy EMA weights into policy.model before saving
    ema.copy_to(policy.model.parameters())
    policy.eval()
    save_tiered_student(policy, out_dir, tier=tier, aux_dim=aux_dim, taxel_grid=taxel_grid)
    elapsed = round(time.perf_counter() - t0, 1)
    return {"tier": tier, "seed": seed, "aux_dim": aux_dim, "final_loss": round(float(np.mean(losses[-100:])), 5), "train_sec": elapsed}


@torch.no_grad()
def eval_tiered_policy(policy, env, tier: TactileTier, num_episodes: int, n_action_steps: int = 16) -> dict:
    policy.eval()
    policy.config.n_action_steps = n_action_steps
    num_envs = env.num_envs
    obs, _ = env.reset()
    queues = [deque() for _ in range(num_envs)]
    ep_steps = [0] * num_envs
    ep_acts = [[] for _ in range(num_envs)]
    succs, lens, jerks = [], [], []
    t0 = time.perf_counter()

    while len(succs) < num_episodes:
        need = [i for i in range(num_envs) if len(queues[i]) == 0]
        if need:
            sub = {k: v[need] for k, v in _strip_all_aux(obs).items()}
            aux = extract_tier_aux_tensor({k: v[need] for k, v in obs.items()}, tier, sub["observation.state"].device)
            if aux is not None:
                sub["observation.tier_aux"] = aux
            chunks, _ = policy.predict_action_chunk(sub, zero_sampling=True, sde_sampling=False)
            for li, eid in enumerate(need):
                queues[eid].extend(chunks[li, :n_action_steps, :])

        action = torch.stack([queues[i].popleft() for i in range(num_envs)], dim=0)
        act_np = action.detach().cpu().numpy()
        for i in range(num_envs):
            ep_acts[i].append(act_np[i])
        obs, rew, term, trunc, _ = env.step(action)
        done = term | trunc
        for i in range(num_envs):
            ep_steps[i] += 1
            if bool(done[i].item()):
                queues[i].clear()
                if len(succs) < num_episodes:
                    succs.append(1 if float(rew[i].item()) == 1.0 else 0)
                    lens.append(ep_steps[i])
                    a_arr = np.asarray(ep_acts[i], dtype=np.float32)
                    if a_arr.shape[0] >= 3:
                        jerks.append(float(np.linalg.norm(np.diff(a_arr, n=2, axis=0), axis=1).mean()))
                ep_steps[i] = 0
                ep_acts[i] = []

    sr = float(np.mean(succs))
    se = float(np.sqrt(sr * (1.0 - sr) / max(1, len(succs))))
    return {
        "episodes": len(succs),
        "successes": int(sum(succs)),
        "success_rate": round(sr, 4),
        "success_rate_se": round(se, 4),
        "avg_len": round(float(np.mean(lens)), 1),
        "action_jerk": round(float(np.mean(jerks)) if jerks else 0.0, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def write_deployable_summary(rows: List[dict], out_dir: Path) -> None:
    tiers = [t for t in ALL_TIERS if any(r["tier"] == t for r in rows)]
    scens = list(dict.fromkeys(r["scenario"] for r in rows))
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["tier"], r["scenario"])].append(float(r["success_rate"]))

    core_scens = [s for s in ("compound_occlude_slip", "unseen_material_ultraslip", "unseen_heavy_5.0x") if s in scens]
    nonideal_scens = [s for s in scens if s.startswith("sensor_")]

    md = ["# P0 Experiment 3 — Hardware-Deployable 6-Tier Tactile Ladder & Sensor Non-Ideality Evaluation", ""]
    md.append("| Tier (Hardware Cost / Realism) | " + " | ".join(f"`{s}`" for s in scens) + " | **Core Stress** | **Sensor Stress** |")
    md.append("|---|" + "|".join(["---:"] * len(scens)) + "|---:|---:|")

    agg = []
    for tier in tiers:
        cells = []
        for s in scens:
            vs = grouped.get((tier, s), [])
            if not vs:
                cells.append("-")
            elif len(vs) > 1:
                cells.append(f"{np.mean(vs)*100:.1f}% ±{np.std(vs, ddof=1)*100:.1f}%")
            else:
                cells.append(f"{vs[0]*100:.1f}%")
        c_m = float(np.mean([np.mean(grouped[(tier, s)]) for s in core_scens if grouped.get((tier, s))])) if core_scens else 0.0
        n_m = float(np.mean([np.mean(grouped[(tier, s)]) for s in nonideal_scens if grouped.get((tier, s))])) if nonideal_scens else 0.0
        nom_m = float(np.mean(grouped[(tier, "nominal")])) if grouped.get((tier, "nominal")) else 0.0
        md.append(f"| `{tier}` | " + " | ".join(cells) + f" | **{c_m*100:.1f}%** | **{n_m*100:.1f}%** |")
        agg.append({
            "tier": tier,
            "nominal_mean": round(nom_m, 4),
            "core_stress_mean": round(c_m, 4),
            "sensor_stress_mean": round(n_m, 4),
            "per_scenario": {s: round(float(np.mean(grouped[(tier, s)])), 4) for s in scens if grouped.get((tier, s))},
        })

    (out_dir / "deployable_tactile_agg.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    (out_dir / "deployable_tactile_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


@dataclass
class DeployableTactileCfg:
    stage: Literal["collect", "train", "eval", "all"] = "all"
    teacher_checkpoint: str = "/root/autodl-tmp/FPO++/storage/runs/track7_visuotactile_audit_clean/armC_visuotactile_dr/checkpoints/best"
    student_init_checkpoint: str = "/root/autodl-tmp/FPO++/saved_policies/boxcleanup_fpo++_960k"
    output_dir: str = "/root/autodl-tmp/FPO++/storage/runs/p0_exp3_deployable_tactile"
    tiers: List[TactileTier] = field(default_factory=lambda: list(ALL_TIERS))
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    taxel_grid: int = DEFAULT_TAXEL_GRID
    target_nominal_eps: int = 100
    target_dr_zero_eps: int = 140
    target_dr_sigma_eps: int = 60
    collect_num_envs: int = 12
    train_steps: int = 3000
    batch_size: int = 256
    lr_base: float = 5e-5
    lr_adapter: float = 2e-4
    ema_decay: float = 0.995
    eval_episodes: int = 50
    eval_num_envs: int = 10
    scenarios: Optional[List[str]] = None
    resume_existing: bool = True
    device: str = "cuda"


def main(cfg: DeployableTactileCfg) -> None:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_path = out_dir / "deployable_6tier_dataset.pt"
    (out_dir / "p0_exp3_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    if cfg.stage in ("collect", "all"):
        if cfg.resume_existing and ds_path.exists():
            logger.info(f"[SKIP] Shared 6-tier dataset already exists: {ds_path}")
        else:
            t_ckpt = Path(cfg.teacher_checkpoint)
            if not (t_ckpt / "policy" / "model.safetensors").exists():
                fallback = Path("/root/autodl-tmp/FPO++/saved_policies/boxcleanup_armC_visuotactile")
                if (fallback / "policy" / "model.safetensors").exists():
                    t_ckpt = fallback
            collect_shared_6tier_dataset(
                teacher_ckpt=t_ckpt,
                out_path=ds_path,
                target_nominal_eps=cfg.target_nominal_eps,
                target_dr_zero_eps=cfg.target_dr_zero_eps,
                target_dr_sigma_eps=cfg.target_dr_sigma_eps,
                num_envs=cfg.collect_num_envs,
                taxel_grid=cfg.taxel_grid,
                device=cfg.device,
                seed=cfg.seeds[0],
            )

    if cfg.stage in ("train", "all"):
        dataset = torch.load(ds_path, map_location="cpu", weights_only=False)
        train_log = []
        for tier in cfg.tiers:
            for sd in cfg.seeds:
                stu_dir = out_dir / "students" / f"{tier}_s{sd}"
                if cfg.resume_existing and (stu_dir / "policy" / "model.safetensors").exists():
                    logger.info(f"[SKIP] Already trained {tier}_s{sd}")
                    continue
                logger.info(f"[P0 Exp 3 Train] Training {tier} (seed={sd}) ...")
                rec = train_single_tier_student(
                    dataset=dataset,
                    tier=tier,
                    init_ckpt=Path(cfg.student_init_checkpoint),
                    out_dir=stu_dir,
                    train_steps=cfg.train_steps,
                    batch_size=cfg.batch_size,
                    lr_base=cfg.lr_base,
                    lr_adapter=cfg.lr_adapter,
                    ema_decay=cfg.ema_decay,
                    seed=sd,
                    device=cfg.device,
                )
                train_log.append(rec)
        (out_dir / "train_summary.json").write_text(json.dumps(train_log, indent=2), encoding="utf-8")

    if cfg.stage in ("eval", "all"):
        eval_dir = out_dir / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        json_path = eval_dir / "deployable_tactile_eval.json"
        csv_path = eval_dir / "deployable_tactile_eval.csv"

        eval_specs = build_deployable_eval_specs(cfg.taxel_grid)
        if cfg.scenarios:
            wanted = set(cfg.scenarios)
            eval_specs = [s for s in eval_specs if s.name in wanted]

        targets = []
        for tier in cfg.tiers:
            for sd in cfg.seeds:
                p = out_dir / "students" / f"{tier}_s{sd}"
                if (p / "policy" / "model.safetensors").exists():
                    targets.append((tier, sd, p))

        rows: List[dict] = []
        done = set()
        if cfg.resume_existing and json_path.exists():
            rows = json.loads(json_path.read_text(encoding="utf-8"))
            done = {(r["tier"], int(r["seed"]), r["scenario"]) for r in rows}

        pol_cache = {}
        img_keys = ["agentview_image", "robot0_eye_in_hand_image", "robot1_eye_in_hand_image"]
        for spec in eval_specs:
            pending = [t for t in targets if (t[0], t[1], spec.name) not in done]
            if not pending:
                logger.info(f"[SKIP] Scenario {spec.name} complete.")
                continue
            logger.info("=" * 84)
            logger.info(f"[P0 Exp 3 Eval] Scenario: {spec.name} ({len(pending)} models x {cfg.eval_episodes} eps)")
            logger.info("=" * 84)
            env = create_deployable_tactile_vectorized_env(
                env_name="TwoArmBoxCleanup",
                num_envs=cfg.eval_num_envs,
                spec=spec,
                device=cfg.device,
                camera_size=84,
                expected_image_keys=img_keys,
                rng_seed=700 + cfg.seeds[0],
            )
            try:
                for tier, sd, ckpt_p in pending:
                    ck = str(ckpt_p)
                    if ck not in pol_cache:
                        pol_cache[ck] = load_tiered_student(ckpt_p, device=cfg.device)
                    res = eval_tiered_policy(pol_cache[ck], env, tier=tier, num_episodes=cfg.eval_episodes)
                    row = {"tier": tier, "seed": sd, "scenario": spec.name, **res}
                    rows.append(row)
                    done.add((tier, sd, spec.name))
                    logger.info(
                        f"  [{spec.name:28s} | {tier:20s} s{sd}] SR={res['success_rate']*100:5.1f}% ±{res['success_rate_se']*100:4.1f}% | Jerk={res['action_jerk']:.3f}"
                    )
                    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            finally:
                env.close()

        json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        if rows:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        write_deployable_summary(rows, eval_dir)
        logger.info(f"[P0 Exp 3] Complete! Summary written to {eval_dir / 'deployable_tactile_summary.md'}")


if __name__ == "__main__":
    main(tyro.cli(DeployableTactileCfg, config=(tyro.conf.FlagConversionOff,)))
