#!/usr/bin/env python
"""
Track 7 (Phase H) — Arm D: Privileged-to-Deployable Cross-Modal Policy Distillation
(Teacher: Arm C Full Visuo-Tactile FPO++ -> Students: Arm D1 Vision-Only & Arm D2 Vision+Torque).

Reuses Track 5C's FlatEpisodeChunkStore + GPU torchvision.transforms.v2 pipeline cleanly:
  Stage 1: Rolls out converged Arm C Teacher under the COMPOUND DR stress distribution
           (`build_track7_dr_train_spec()`, NEVER nominal-only!), filtering 300 verified
           100%-successful episodes (200 Zero + 100 sigma=0.25) while recording synchronized
           multi-view RGB images (uint8), 38D state, 16-step action chunks, and realistic
           noisy/drifted/delayed 48D joint torque `observation.torque`.
  Stage 2: Trains two deployable students (3,000 CFM steps, bs=256, EMA=0.995, ~4 min each):
           - Arm D1 (Vision-Only Student): 100% isomorphic to Arm A / Arm B (RGB + state only)
           - Arm D2 (Vision + Joint-Torque Student): RGB + state + ZeroInitTactileAdapter(mode="torque_only")
             consuming noisy/drifted/delayed 24-DoF `qfrc_actuator` (no 3D tactile skin!).

Does NOT modify any file inside fpo-control/.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import multiprocessing as mp
import os
import random
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torchvision.transforms.v2 as T_v2
import tyro
from diffusers import EMAModel
from lerobot.common.constants import ACTION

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
from tactile_env import (
    TORQUE_DIM,
    TactileSim2RealSpec,
    build_track7_dr_train_spec,
    create_tactile_vectorized_env,
)
from tactile_policy import (
    VisuoTactileFlowMatchingModel,
    attach_tactile_adapter,
    load_visuotactile_policy,
    save_visuotactile_checkpoint,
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


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_chunk_with_temp(
    policy, batch: Dict[str, torch.Tensor], zero_sampling: bool, noise_std: float = 0.25
) -> torch.Tensor:
    policy.eval()
    norm_b = policy.normalize_inputs({k: v.clone() for k, v in batch.items()})
    obs_cond = policy.model.encode_observations(norm_b)
    B = obs_cond.shape[0]
    if zero_sampling:
        x_t = torch.zeros((B, policy.config.horizon, policy.model.action_dim), device=obs_cond.device)
    else:
        x_t = noise_std * torch.randn((B, policy.config.horizon, policy.model.action_dim), device=obs_cond.device)

    t_path = policy.get_schedule(x_t.device)
    for i in range(policy.config.sampling_steps):
        t_cur, t_nxt = t_path[i], t_path[i + 1]
        dt = t_nxt - t_cur
        t_emb = policy.model.diffusion_step_encoder(torch.tensor([t_cur], device=x_t.device)).expand(B, -1)
        out = policy.config.mlp_output_scale * policy.model(x_t, t_emb, obs_cond)
        if policy.config.transported_clip_value is not None:
            out = out.clamp(-policy.config.transported_clip_value, policy.config.transported_clip_value)
        vel = out if policy.config.flow_network_output_param == "u" else (x_t - out) / max(float(t_cur), 1e-5)
        x_t = x_t + vel * dt

    actions = policy.config.actor_scale * x_t
    return policy.unnormalize_outputs({ACTION: actions})[ACTION]


def collect_filtered_dr_episodes(
    teacher,
    env,
    target_zero: int,
    target_sigma: int,
    noise_std: float,
    n_action_steps: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Collect 100%-successful episodes under compound DR (visual occlusion + heavy slip + torque DR)."""
    num_envs = env.num_envs
    img_keys = list(teacher.config.image_features)
    episodes: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {}

    for tag, target_n, z_samp in [("zero", target_zero, True), (f"sigma_{noise_std}", target_sigma, False)]:
        if target_n <= 0:
            continue
        t0 = time.perf_counter()
        obs, _ = env.reset()
        queues = [deque() for _ in range(num_envs)]
        cur_s = [[] for _ in range(num_envs)]
        cur_trq = [[] for _ in range(num_envs)]
        cur_a = [[] for _ in range(num_envs)]
        cur_imgs = [{k: [] for k in img_keys} for _ in range(num_envs)]
        kept, attempts = 0, 0
        logger.info(f"[Arm D Stage 1 | {tag}] Collecting {target_n} successful compound-DR episodes...")

        while kept < target_n:
            need = [i for i in range(num_envs) if len(queues[i]) == 0]
            if need:
                sub = {
                    k: v[need]
                    for k, v in obs.items()
                    if k not in ("observation.contact_metrics", "observation.privileged_tactile", "observation.privileged_torque")
                }
                chunks = predict_chunk_with_temp(teacher, sub, zero_sampling=z_samp, noise_std=noise_std)
                for li, eid in enumerate(need):
                    queues[eid].extend(chunks[li, :n_action_steps, :])

            action = torch.stack([queues[i].popleft() for i in range(num_envs)], dim=0)
            s_np = obs["observation.state"].detach().cpu().numpy().astype(np.float32)
            trq_np = obs["observation.torque"].detach().cpu().numpy().astype(np.float32)
            a_np = action.detach().cpu().numpy().astype(np.float32)
            imgs_u8 = {
                k: (obs[k].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                for k in img_keys
            }
            for i in range(num_envs):
                cur_s[i].append(s_np[i])
                cur_trq[i].append(trq_np[i])
                cur_a[i].append(a_np[i])
                for k in img_keys:
                    cur_imgs[i][k].append(imgs_u8[k][i])

            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated | truncated
            for i in range(num_envs):
                if bool(done[i].item()):
                    queues[i].clear()
                    attempts += 1
                    if float(reward[i].item()) == 1.0 and kept < target_n:
                        episodes.append(
                            {
                                "states": np.asarray(cur_s[i], dtype=np.float32),
                                "torques": np.asarray(cur_trq[i], dtype=np.float32),
                                "actions": np.asarray(cur_a[i], dtype=np.float32),
                                "images": {k: np.asarray(cur_imgs[i][k], dtype=np.uint8) for k in img_keys},
                            }
                        )
                        kept += 1
                        if kept % 25 == 0 or kept == target_n:
                            logger.info(
                                f"  [{tag}] {kept}/{target_n} kept (teacher DR SR={kept/max(1,attempts)*100:.1f}% "
                                f"over {attempts} attempts, {time.perf_counter()-t0:.1f}s)"
                            )
                    cur_s[i] = []
                    cur_trq[i] = []
                    cur_a[i] = []
                    cur_imgs[i] = {k: [] for k in img_keys}

        stats[tag] = {
            "kept": kept,
            "attempts": attempts,
            "teacher_dr_sr": round(kept / max(1, attempts), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
    return episodes, stats


class FlatTorqueChunkStore:
    """Contiguous RAM store (zero spawn IPC pickling) holding states, uint8 images, 48D torques, and 16-step action chunks."""

    def __init__(self, episodes: List[Dict[str, Any]], image_keys: List[str], horizon: int = 16):
        self.image_keys = list(image_keys)
        states_l, trq_l, chunks_l = [], [], []
        imgs_l = {k: [] for k in image_keys}

        for ep in episodes:
            T = ep["actions"].shape[0]
            a_ep = ep["actions"]
            # Pad end of episode with final action for horizon-step chunks
            pad = np.repeat(a_ep[-1:, :], horizon - 1, axis=0)
            a_pad = np.concatenate([a_ep, pad], axis=0)
            chunks = np.stack([a_pad[t : t + horizon] for t in range(T)], axis=0)
            states_l.append(ep["states"])
            trq_l.append(ep["torques"])
            chunks_l.append(chunks)
            for k in image_keys:
                imgs_l[k].append(ep["images"][k])

        self.states = torch.from_numpy(np.concatenate(states_l, axis=0)).contiguous()
        self.torques = torch.from_numpy(np.concatenate(trq_l, axis=0)).contiguous()
        self.actions = torch.from_numpy(np.concatenate(chunks_l, axis=0)).contiguous()
        self.images = {k: torch.from_numpy(np.concatenate(imgs_l[k], axis=0)).contiguous() for k in image_keys}
        self.n = int(self.states.shape[0])
        logger.info(f"[Arm D Store] Built FlatTorqueChunkStore with {self.n:,} samples from {len(episodes)} episodes")

    def sample_batch(self, idx: torch.Tensor, device: torch.device, include_torque: bool, gpu_aug=None) -> Dict[str, torch.Tensor]:
        b: Dict[str, torch.Tensor] = {
            "observation.state": self.states[idx].to(device, non_blocking=True),
            ACTION: self.actions[idx].to(device, non_blocking=True),
        }
        if include_torque:
            b["observation.torque"] = self.torques[idx].to(device, non_blocking=True)
        for k in self.image_keys:
            im = self.images[k][idx].to(device, non_blocking=True).float().div_(255.0)
            if gpu_aug is not None:
                im = gpu_aug(im)
            b[k] = im
        return b


def apply_batch_geo_aug(x: torch.Tensor) -> torch.Tensor:
    """Per-sample independent GPU affine augmentation (handles 4D and 5D tensors)."""
    orig_5d = x.ndim == 5
    if orig_5d:
        b0, t0, ch, hh, ww = x.shape
        x = x.reshape(b0 * t0, ch, hh, ww)
    bsz, ch, hh, ww = x.shape
    dev, dt = x.device, x.dtype
    apply_geo = (torch.rand(bsz, device=dev) < 0.5).to(dt)
    angle = (torch.rand(bsz, device=dev, dtype=dt) * 2.0 - 1.0) * (8.0 * math.pi / 180.0) * apply_geo
    scale = 1.0 + ((torch.rand(bsz, device=dev, dtype=dt) * 2.0 - 1.0) * 0.04) * apply_geo
    tx = (torch.rand(bsz, device=dev, dtype=dt) * 2.0 - 1.0) * 0.08 * apply_geo
    ty = (torch.rand(bsz, device=dev, dtype=dt) * 2.0 - 1.0) * 0.08 * apply_geo
    ca, sa = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.zeros((bsz, 2, 3), device=dev, dtype=dt)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = ca, -sa, tx
    theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sa, ca, ty
    grid = torch.nn.functional.affine_grid(theta, x.size(), align_corners=False)
    out = torch.nn.functional.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False).clamp(0.0, 1.0)
    return out.reshape(b0, t0, ch, hh, ww) if orig_5d else out


def train_student(
    name: str,
    store: FlatTorqueChunkStore,
    init_checkpoint: str,
    include_torque: bool,
    steps: int,
    batch_size: int,
    lr: float,
    lr_backbone: float,
    device: torch.device,
    out_dir: Path,
    seed: int = 0,
) -> Dict[str, Any]:
    set_seed(seed)
    logger.info("=" * 84)
    logger.info(f"[Arm D Stage 2] Training {name} | include_torque={include_torque} | steps={steps} | bs={batch_size}")
    logger.info("=" * 84)

    policy = load_policy(Path(init_checkpoint), device=str(device), load_ema=False)
    policy.config.cfm_loss_use_huber = False  # Clean supervised L2 CFM for sharp distillation
    if include_torque:
        attach_tactile_adapter(policy, mode="torque_only", latent_dim=128)
    policy.to(device)
    policy.train()

    # Dual LR: unfrozen ViT backbone at lr_backbone (1e-5), MLP + torque adapter at lr (1e-4)
    bb_params, head_params = [], []
    for n, p in policy.named_parameters():
        if not p.requires_grad:
            continue
        if "vision_encoder" in n:
            bb_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW(
        [{"params": head_params, "lr": lr}, {"params": bb_params, "lr": lr_backbone}],
        weight_decay=1e-6,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda st: 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(st, steps) / max(1, steps)))
    )
    # [Audit Fix 5/7] Explicit decay=0.995 (diffusers==0.34 silently defaulted power=0.995 to decay=0.9999!)
    ema = EMAModel(policy.model.parameters(), decay=0.995, use_ema_warmup=False)
    ema.to(device)

    # [Audit Fix 5] Per-sample independent GPU affine augmentation (not batch-shared!)
    gpu_aug = apply_batch_geo_aug

    perm = torch.randperm(store.n)
    cursor = 0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    loss_hist = []

    for step in range(1, steps + 1):
        if cursor + batch_size > store.n:
            perm = torch.randperm(store.n)
            cursor = 0
        idx = perm[cursor : cursor + batch_size]
        cursor += batch_size

        batch = store.sample_batch(idx, device=device, include_torque=include_torque, gpu_aug=gpu_aug)
        optimizer.zero_grad(set_to_none=True)
        loss, _ = policy.get_cfm_loss(batch)
        # [Audit Fix 5] Upstream flow_model.py:640-642 divides by mask.sum() missing action_dim D
        if "action_is_pad" in batch:
            loss = loss / float(batch["action"].shape[-1])
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 25.0).item())
        optimizer.step()
        scheduler.step()
        ema.step(policy.model.parameters())

        if step == 1 or step % 300 == 0 or step == steps:
            lval = float(loss.item())
            loss_hist.append({"step": step, "cfm_loss": round(lval, 5), "grad_norm": round(gn, 3)})
            logger.info(
                f"  [{name}] step {step:>4d}/{steps} | cfm_loss={lval:.4f} | gnorm={gn:.2f} | "
                f"lr={optimizer.param_groups[0]['lr']:.2e}"
            )

    # Copy EMA weights into policy.model before saving
    ema.copy_to(policy.model.parameters())
    ckpt_dir = out_dir / "students" / name
    save_visuotactile_checkpoint(policy, ckpt_dir, adapter_mode=("torque_only" if include_torque else "vision_only"))
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    elapsed = round(time.perf_counter() - t0, 1)
    logger.info(f"  Saved {name} EMA policy to {ckpt_dir} ({elapsed}s, peak VRAM {peak_gb} GiB)")

    del policy, ema, optimizer
    torch.cuda.empty_cache()
    return {
        "name": name,
        "include_torque": include_torque,
        "steps": steps,
        "train_sec": elapsed,
        "peak_vram_gb": peak_gb,
        "final_cfm_loss": loss_hist[-1]["cfm_loss"],
        "loss_curve": loss_hist,
        "checkpoint_dir": str(ckpt_dir),
    }


@dataclass
class DistillArmDConfig:
    teacher_checkpoint: str = "/root/autodl-tmp/FPO++/storage/runs/track7_visuotactile_rl/armC_visuotactile_dr/checkpoints/latest"
    student_init_checkpoint: str = "/root/autodl-tmp/FPO++/saved_policies/boxcleanup_fpo++_960k"
    output_dir: str = "/root/autodl-tmp/FPO++/storage/runs/track7_visuotactile_rl/armD_distill"
    env_name: str = "TwoArmBoxCleanup"
    collect_num_envs: int = 12
    target_nominal_episodes: int = 0  # Optional clean-nominal episodes to mix with compound DR (prevents nominal regression)
    target_zero_episodes: int = 200
    target_sigma_episodes: int = 100
    collect_noise_std: float = 0.25
    train_steps: int = 3000
    batch_size: int = 256
    lr: float = 1e-4
    lr_backbone: float = 1e-5
    seed: int = 0
    device: str = "cuda"


def main(cfg: DistillArmDConfig):
    set_seed(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)

    teacher = load_visuotactile_policy(Path(cfg.teacher_checkpoint), device=str(device), load_ema=False)
    expected_image_keys = [
        f"{k.replace('observation.images.', '')}_image" for k in teacher.config.image_features
    ]

    cache_pt = out_dir / "filtered_dr_teacher_episodes.pt"
    if cache_pt.exists():
        logger.info(f"[Arm D Stage 1] Loading cached filtered DR episodes from {cache_pt}...")
        blob = torch.load(cache_pt, map_location="cpu", weights_only=False)
        episodes, collect_stats = blob["episodes"], blob["collect_stats"]
    else:
        dr_spec = build_track7_dr_train_spec()
        env = create_tactile_vectorized_env(
            env_name=cfg.env_name,
            num_envs=cfg.collect_num_envs,
            spec=dr_spec,
            device=str(device),
            camera_size=84,
            expected_image_keys=expected_image_keys,
            rng_seed=cfg.seed + 777,
        )
        try:
            episodes, collect_stats = collect_filtered_dr_episodes(
                teacher=teacher,
                env=env,
                target_zero=cfg.target_zero_episodes,
                target_sigma=cfg.target_sigma_episodes,
                noise_std=cfg.collect_noise_std,
                n_action_steps=16,
            )
        finally:
            env.close()
        if cfg.target_nominal_episodes > 0:
            nom_spec = TactileSim2RealSpec(name="nominal_distill_collect")
            nom_env = create_tactile_vectorized_env(
                env_name=cfg.env_name,
                num_envs=cfg.collect_num_envs,
                spec=nom_spec,
                device=str(device),
                camera_size=84,
                expected_image_keys=expected_image_keys,
                rng_seed=cfg.seed + 1777,
            )
            try:
                nom_eps, nom_stats = collect_filtered_dr_episodes(
                    teacher=teacher,
                    env=nom_env,
                    target_zero=cfg.target_nominal_episodes,
                    target_sigma=0,
                    noise_std=cfg.collect_noise_std,
                    n_action_steps=16,
                )
            finally:
                nom_env.close()
            episodes.extend(nom_eps)
            collect_stats["nominal_zero"] = nom_stats.get("zero", {})
        torch.save({"episodes": episodes, "collect_stats": collect_stats}, cache_pt)
        logger.info(f"[Arm D Stage 1] Cached {len(episodes)} filtered episodes to {cache_pt}")

    img_keys = list(teacher.config.image_features)
    del teacher
    torch.cuda.empty_cache()

    store = FlatTorqueChunkStore(episodes, image_keys=img_keys, horizon=16)
    del episodes

    meta_d1 = train_student(
        name="ArmD1_VisionOnly_Student",
        store=store,
        init_checkpoint=cfg.student_init_checkpoint,
        include_torque=False,
        steps=cfg.train_steps,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        lr_backbone=cfg.lr_backbone,
        device=device,
        out_dir=out_dir,
        seed=cfg.seed + 1,
    )
    meta_d2 = train_student(
        name="ArmD2_VisionTorque_Student",
        store=store,
        init_checkpoint=cfg.student_init_checkpoint,
        include_torque=True,
        steps=cfg.train_steps,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        lr_backbone=cfg.lr_backbone,
        device=device,
        out_dir=out_dir,
        seed=cfg.seed + 2,
    )

    # Remove huge temp cache after both students succeed to save SSD space
    if cache_pt.exists():
        cache_pt.unlink()
        logger.info(f"[Arm D] Cleaned temporary {cache_pt}")

    summary = {
        "config": asdict(cfg),
        "collect_stats": collect_stats,
        "students": [meta_d1, meta_d2],
    }
    (out_dir / "armD_distill_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(f"=== Arm D Cross-Modal Distillation Complete! -> {out_dir / 'armD_distill_summary.json'} ===")


if __name__ == "__main__":
    cfg = tyro.cli(DistillArmDConfig, config=(tyro.conf.FlagConversionOff,))
    main(cfg)
