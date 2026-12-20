#!/usr/bin/env python
"""
Phase F — Track 5A: Generative IL Objective Parameterization, Augmentation & Temporal Backbone Ablation.

Cleanly extends upstream `pretrain_flow_bc.py` without modifying any file inside `fpo-control/`.
Supports controlled ablations on `Can` (`ankile/robomimic-mh-can-image`) across:
  1. Objective Parameterization (`--flow_network_output_param` x `--cfm_loss_mode`):
     - `u` / `u`   (Flow Velocity prediction)
     - `x0` / `x0` (Clean Action prediction, testing 1/tau singular velocity conversion near tau->0)
     - `u` / `eps` (DDPM-style noise prediction via x1 = x_t + (1-t)*u)
  2. Visual Augmentation (`--enable_geometric_augmentations True` vs `False`)
  3. Temporal Backbone Architecture (`--network_architecture` in `mlp`, `residual_mlp`, `unet`):
     - Exposes `--mlp_dims` and `--down_dims` (supporting compact `[128, 256, 512]` and default `[256, 512, 1024]`)
     - Logs exact parameter breakdown (total / vision / flow / FiLM), peak VRAM, train step ms,
       10-step ODE B=1 inference ms, ODE trajectory straightness, executed action jerk ||Delta^2 a_t||_2,
       and dual-mode (Zero & Random) evaluation success rate at `eval_steps` (e.g., 1000, 3000, 6000).
     - Saves LeRobot-compatible EMA checkpoints (`checkpoints/step_1000`, `checkpoints/step_6000`, `latest`)
       so `can_mlp_u_aug` directly supplies apple-to-apple `step_1000` vs `step_6000` for Track 5B!

Does NOT modify any file inside `fpo-control/`.
"""

from __future__ import annotations

import copy
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import torch
import torchvision.transforms.v2 as T_v2
import tyro

EXT_DIR = str(Path(__file__).resolve().parent)
if EXT_DIR not in sys.path:
    sys.path.insert(0, EXT_DIR)

REPO_MANIP_DIR = os.environ.get(
    "FPO_MANIP_DIR",
    str(Path(__file__).resolve().parent.parent / "fpo-control" / "manipulation_experiments"),
)
if REPO_MANIP_DIR not in sys.path:
    sys.path.insert(0, REPO_MANIP_DIR)

from lerobot.common.constants import ACTION
from lerobot.common.datasets.factory import resolve_delta_timestamps
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.common.utils.random_utils import set_seed

from distill_rl_to_bc import benchmark_ode_latency_ms, predict_chunk_with_metrics
from src.dexmg_env import VectorizedEnvWrapper, create_vectorized_env
from src.flow_model import FlowMatchingPolicy
from src.flow_model_config import FlowMatchingConfig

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


def count_model_params(policy: FlowMatchingPolicy) -> Dict[str, int]:
    total = sum(p.numel() for p in policy.parameters())
    vision = sum(p.numel() for n, p in policy.named_parameters() if "vision_encoder" in n)
    film = sum(p.numel() for n, p in policy.named_parameters() if "cond_encoder" in n)
    flow_head = total - vision
    return {
        "total_params": int(total),
        "vision_params": int(vision),
        "flow_head_params": int(flow_head),
        "film_params": int(film),
    }


def save_lerobot_ckpt(ckpt_dir: Path, step: int, policy: FlowMatchingPolicy, optimizer: torch.optim.Optimizer) -> None:
    """Save checkpoint 100% compatible with upstream `eval_checkpoint.load_policy(..., load_ema=True)`
    and `finetune_online_rl_diag.py --base_policy_local_path ... --load-ema True`.

    CRITICAL: Upstream loaders read `optimizer.pt["ema_state_dict"]` (matching pretrain_flow_bc.py:412-415).
    """
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(ckpt_dir / "policy")
    opt_payload: Dict[str, Any] = {
        "step": int(step),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if policy.ema_model is not None:
        opt_payload["ema_state_dict"] = policy.ema_model.state_dict()
    torch.save(opt_payload, ckpt_dir / "optimizer.pt")


def eval_dual_mode(
    policy: FlowMatchingPolicy,
    env: VectorizedEnvWrapper,
    num_episodes: int,
    n_action_steps: int,
    sampling_steps: int,
) -> Dict[str, Any]:
    """Evaluate EMA policy on BOTH zero_sampling=True and zero_sampling=False, logging SR, straightness, jerk, latency."""
    eval_pol = copy.deepcopy(policy)
    eval_pol.eval()
    if eval_pol.ema_model is not None:
        eval_pol.enable_ema()

    out: Dict[str, Any] = {}
    num_envs = env.num_envs

    for mode_name, z_samp in [("zero", True), ("random", False)]:
        obs, _ = env.reset()
        lat_ms = benchmark_ode_latency_ms(eval_pol, obs, sampling_steps=sampling_steps) if mode_name == "zero" else None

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
                    eval_pol, sub, sampling_steps=sampling_steps, zero_sampling=z_samp, noise_std=1.0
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
        out[mode_name] = {
            "episodes": len(all_succ),
            "successes": int(sum(all_succ)),
            "success_rate": round(sr, 4),
            "success_rate_se": round(se, 4),
            "avg_len": round(float(np.mean(all_lens)), 1),
            "ode_straightness": round(float(np.mean(straight_vals)) if straight_vals else 1.0, 4),
            "action_jerk": round(float(np.mean(all_jerks)) if all_jerks else 0.0, 5),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        if lat_ms is not None:
            out["ode_10step_b1_latency_ms"] = round(lat_ms, 2)

    del eval_pol
    torch.cuda.empty_cache()
    return out


def load_or_build_fast_ram_cache(
    dataset_repo_id: str,
    delta_timestamps: Dict[str, Any],
    image_features: List[str],
    cache_path: Path,
    num_workers: int = 8,
) -> Dict[str, Any]:
    """Decode LeRobot MP4 dataset ONCE into a compact uint8 RAM/disk cache (~0.75 GB for Can)
    so all 6 Track 5A runs train at ~35 ms/step (15-20x faster than per-step CPU MP4 decoding).
    """
    if cache_path.exists():
        logger.info(f"[FastCache] Loading pre-decoded dataset cache from {cache_path}...")
        t0 = time.perf_counter()
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        logger.info(
            f"[FastCache] Loaded {blob['states'].shape[0]:,} samples in {time.perf_counter()-t0:.1f}s!"
        )
        return blob

    logger.info(f"[FastCache] One-time sequential decode of {dataset_repo_id} -> {cache_path} ...")
    t0 = time.perf_counter()
    ds = LeRobotDataset(
        dataset_repo_id,
        delta_timestamps=delta_timestamps,
        download_videos=True,
        image_transforms=None,
    )
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=512,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    states_all: List[torch.Tensor] = []
    actions_all: List[torch.Tensor] = []
    pad_all: List[torch.Tensor] = []
    imgs_all: Dict[str, List[torch.Tensor]] = {k: [] for k in image_features}

    for b_idx, batch in enumerate(loader):
        states_all.append(batch["observation.state"].to(torch.float32))
        actions_all.append(batch[ACTION].to(torch.float32))
        if "action_is_pad" in batch:
            pad_all.append(batch["action_is_pad"].to(torch.bool))
        for k in image_features:
            # Convert [0, 1] float -> uint8 (4x smaller RAM & disk)
            imgs_all[k].append((batch[k] * 255.0).clamp(0, 255).to(torch.uint8))
        if (b_idx + 1) % 20 == 0:
            logger.info(f"  [FastCache] Decoded {(b_idx + 1) * 512:,} / {len(ds):,} frames ({time.perf_counter()-t0:.1f}s)")

    blob = {
        "feature_keys": list(ds.features.keys()),
        "num_episodes": int(ds.num_episodes),
        "states": torch.cat(states_all, dim=0).contiguous(),
        "actions": torch.cat(actions_all, dim=0).contiguous(),
        "action_is_pad": torch.cat(pad_all, dim=0).contiguous() if pad_all else None,
        "images_u8": {k: torch.cat(imgs_all[k], dim=0).contiguous() for k in image_features},
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, cache_path)
    sz_gb = cache_path.stat().st_size / (1024 ** 3)
    logger.info(
        f"[FastCache] Built & saved {blob['states'].shape[0]:,} frames ({sz_gb:.2f} GB) in {time.perf_counter()-t0:.1f}s!"
    )
    return blob


def build_gpu_geo_aug(enable_geo: bool) -> Optional[Any]:
    """[Audit Fix 5] Per-sample independent GPU-vectorized geometric + photometric augmentation."""
    if not enable_geo:
        return None
    import math as _math

    def _per_sample_aug(x: torch.Tensor) -> torch.Tensor:
        bsz, ch, hh, ww = x.shape
        dev, dt = x.device, x.dtype
        apply_geo = (torch.rand(bsz, device=dev) < 0.6).to(dt)
        angle = (torch.rand(bsz, device=dev, dtype=dt) * 2.0 - 1.0) * (10.0 * _math.pi / 180.0) * apply_geo
        scale = 1.0 + ((torch.rand(bsz, device=dev, dtype=dt) * 2.0 - 1.0) * 0.05) * apply_geo
        tx = (torch.rand(bsz, device=dev, dtype=dt) * 2.0 - 1.0) * 0.10 * apply_geo
        ty = (torch.rand(bsz, device=dev, dtype=dt) * 2.0 - 1.0) * 0.10 * apply_geo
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
        return (((out - mean) * contrast + mean) * bright).clamp(0.0, 1.0)

    return _per_sample_aug


@dataclass
class Track5APretrainConfig:
    run_name: str = "can_mlp_u_aug"
    dataset: str = "ankile/robomimic-mh-can-image"
    eval_env: str = "Can"
    image_observation_keys: List[str] = field(default_factory=lambda: ["robot0_eye_in_hand_image"])

    # Training hyperparams (aligned with official run_pretrain_base_policies.sh)
    steps: int = 6000
    batch_size: int = 512
    learning_rate: float = 1e-4
    lr_backbone: float = 1e-5
    weight_decay: float = 1e-6
    grad_clip_norm: float = 25.0
    ema_power: float = 0.995
    num_workers: int = 8
    seed: int = 3

    # Architecture & objective knobs
    vision_backbone: str = "vit"
    network_architecture: Literal["mlp", "residual_mlp", "unet"] = "mlp"
    mlp_dims: List[int] = field(default_factory=lambda: [1024, 1024, 1024])
    down_dims: List[int] = field(default_factory=lambda: [256, 512, 1024])
    horizon: int = 16
    n_action_steps: int = 8
    sampling_steps: int = 10
    flow_network_output_param: Literal["u", "x0"] = "u"
    cfm_loss_mode: Literal["u", "x0", "eps"] = "u"
    cfm_loss_use_huber: bool = False
    cfm_loss_huber_delta: float = 0.5
    enable_geometric_augmentations: bool = True

    # Eval & checkpointing
    eval_steps: List[int] = field(default_factory=lambda: [1000, 3000, 6000])
    save_steps: List[int] = field(default_factory=lambda: [1000, 6000])
    eval_num_envs: int = 15
    eval_num_episodes: int = 50
    log_freq: int = 200
    profile_only_steps: int = 0  # If > 0 (e.g. 20), run quick VRAM/throughput/latency benchmark without full train
    cache_path: Optional[str] = None  # Shared RAM/disk uint8 cache path across all Track 5A runs
    output_dir: str = "/root/autodl-tmp/FPO++/storage/runs/track5a_il_ablation/can_mlp_u_aug"
    device: str = "cuda"
    debug: bool = False


def main(cfg: Track5APretrainConfig):
    set_seed(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "track5a_run_summary.json"
    loss_jsonl = out_dir / "train_metrics.jsonl"
    loss_jsonl.write_text("", encoding="utf-8")  # Truncate cleanly on fresh run/retry

    logger.info("=" * 84)
    logger.info(
        f"[Track 5A] Starting {cfg.run_name} | arch={cfg.network_architecture} "
        f"(mlp={cfg.mlp_dims}, down={cfg.down_dims}) | param={cfg.flow_network_output_param} | "
        f"loss_mode={cfg.cfm_loss_mode} | geo_aug={cfg.enable_geometric_augmentations} | "
        f"steps={cfg.profile_only_steps or cfg.steps} | bs={cfg.batch_size}"
    )
    logger.info("=" * 84)

    ds_meta = LeRobotDatasetMetadata(cfg.dataset)
    policy_cfg = FlowMatchingConfig(
        horizon=cfg.horizon,
        n_action_steps=cfg.n_action_steps,
        sampling_steps=cfg.sampling_steps,
        vision_backbone=cfg.vision_backbone,
        pretrained_backbone_weights=None,
        ema_power=cfg.ema_power,
        optimizer_lr=cfg.learning_rate,
        optimizer_lr_backbone=cfg.lr_backbone,
        optimizer_weight_decay=cfg.weight_decay,
        flow_network_output_param=cfg.flow_network_output_param,
        cfm_loss_mode=cfg.cfm_loss_mode,
        cfm_loss_use_huber=cfg.cfm_loss_use_huber,
        cfm_loss_huber_delta=cfg.cfm_loss_huber_delta,
        network_architecture=cfg.network_architecture,
        mlp_dims=list(cfg.mlp_dims),
        down_dims=list(cfg.down_dims),
    )
    policy_cfg.device = cfg.device.split(":", 1)[0]

    delta_timestamps = resolve_delta_timestamps(policy_cfg, ds_meta)
    image_features = [
        f"observation.images.{k.replace('_image', '')}" for k in cfg.image_observation_keys
    ]

    resolved_cache = (
        Path(cfg.cache_path)
        if cfg.cache_path is not None
        else (out_dir.parent / "can_dataset_cache.pt")
    )
    blob = load_or_build_fast_ram_cache(
        dataset_repo_id=cfg.dataset,
        delta_timestamps=delta_timestamps,
        image_features=image_features,
        cache_path=resolved_cache,
        num_workers=cfg.num_workers,
    )
    n_samples = int(blob["states"].shape[0])
    logger.info(f"Dataset ready in RAM: {blob['num_episodes']} episodes, {n_samples:,} frames")

    # Wire input/output features identically to upstream pretrain_flow_bc.py:866-893
    policy_cfg.input_features = list(blob["feature_keys"])
    policy_cfg.output_features = ["action"]
    policy_cfg.input_shapes = ds_meta.shapes
    policy_cfg.output_shapes = {"action": ds_meta.shapes["action"]}
    policy_cfg.image_features = list(image_features)
    policy_cfg.input_features = [
        f for f in policy_cfg.input_features if ("images" not in f or f in policy_cfg.image_features)
    ]
    policy_cfg.state_features = [k for k in policy_cfg.input_features if "state" in k or "pos" in k]
    logger.info(f"Image features: {policy_cfg.image_features} | State features: {policy_cfg.state_features}")

    policy = FlowMatchingPolicy(policy_cfg, dataset_stats=ds_meta.stats)
    policy.to(cfg.device)
    if policy.ema_model is not None:
        # [Audit Fix 5] Replace upstream EMAModel(power=...) with explicit decay so it does not default to 0.9999
        from diffusers import EMAModel
        policy.ema_model = EMAModel(
            policy.model.parameters(),
            decay=float(cfg.ema_power),
            use_ema_warmup=False,
            model_cls=type(policy.model),
            model_config=None,
        )
        policy.ema_model.to(cfg.device)

    param_stats = count_model_params(policy)
    logger.info(
        f"Parameters: total={param_stats['total_params']/1e6:.2f}M | "
        f"vision={param_stats['vision_params']/1e6:.2f}M | "
        f"flow_head={param_stats['flow_head_params']/1e6:.2f}M | "
        f"FiLM={param_stats['film_params']/1e6:.2f}M"
    )

    optimizer = torch.optim.AdamW(
        policy.get_optim_params(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    gpu_aug = build_gpu_geo_aug(cfg.enable_geometric_augmentations)

    def _next_batch(perm_state: List[Any]) -> Dict[str, torch.Tensor]:
        perm, cursor = perm_state
        if cursor + cfg.batch_size > n_samples:
            perm = torch.randperm(n_samples)
            cursor = 0
        idx = perm[cursor : cursor + cfg.batch_size]
        perm_state[0] = perm
        perm_state[1] = cursor + cfg.batch_size

        b: Dict[str, torch.Tensor] = {
            "observation.state": blob["states"][idx].to(cfg.device, non_blocking=True),
            ACTION: blob["actions"][idx].to(cfg.device, non_blocking=True),
        }
        if blob["action_is_pad"] is not None:
            b["action_is_pad"] = blob["action_is_pad"][idx].to(cfg.device, non_blocking=True)
        for k in image_features:
            imgs = blob["images_u8"][k][idx].to(cfg.device, non_blocking=True).float().div_(255.0)
            if gpu_aug is not None:
                if imgs.ndim == 5:
                    bsz, t_obs, ch, hh, ww = imgs.shape
                    imgs = gpu_aug(imgs.reshape(bsz * t_obs, ch, hh, ww)).reshape(bsz, t_obs, ch, hh, ww)
                else:
                    imgs = gpu_aug(imgs)
            b[k] = imgs
        return b

    perm_state = [torch.randperm(n_samples), 0]

    total_steps = cfg.profile_only_steps if cfg.profile_only_steps > 0 else cfg.steps
    eval_set = set(cfg.eval_steps) if cfg.profile_only_steps == 0 else set()
    save_set = set(cfg.save_steps) if cfg.profile_only_steps == 0 else set()

    eval_env = None
    if eval_set:
        eval_env = create_vectorized_env(
            env_name=cfg.eval_env,
            num_envs=cfg.eval_num_envs,
            device=cfg.device,
            camera_size=84,
            video_key="agentview",
            debug=cfg.debug,
            expected_image_keys=list(cfg.image_observation_keys),
        )

    eval_history: List[Dict[str, Any]] = []
    step_times_ms: List[float] = []
    final_loss = None
    torch.cuda.reset_peak_memory_stats()
    t_train0 = time.perf_counter()

    try:
        policy.train()
        for step in range(1, total_steps + 1):
            t_s = time.perf_counter()
            batch = _next_batch(perm_state)

            optimizer.zero_grad(set_to_none=True)
            loss, _ = policy.get_cfm_loss(batch)
            # [Audit Fix 5] Upstream flow_model.py:640-642 divides by mask.sum() missing action_dim D
            if "action_is_pad" in batch:
                loss = loss / float(batch[ACTION].shape[-1])
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip_norm).item())
            optimizer.step()
            policy.step_ema()

            if step > 2:
                step_times_ms.append((time.perf_counter() - t_s) * 1000.0)
            final_loss = float(loss.item())

            if step == 1 or step % cfg.log_freq == 0 or step == total_steps:
                avg_ms = float(np.mean(step_times_ms[-100:])) if step_times_ms else 0.0
                rec = {
                    "step": step,
                    "loss": round(final_loss, 5),
                    "grad_norm": round(gnorm, 4),
                    "step_ms": round(avg_ms, 2),
                    "steps_per_sec": round(1000.0 / max(avg_ms, 1e-6), 2) if avg_ms > 0 else 0.0,
                }
                with open(loss_jsonl, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                logger.info(
                    f"[{cfg.run_name}] step {step:>5d}/{total_steps} | loss={final_loss:.4f} | "
                    f"gnorm={gnorm:.3f} | {avg_ms:.1f} ms/step ({rec['steps_per_sec']:.1f} steps/s)"
                )

            if step in save_set or (cfg.profile_only_steps == 0 and step == total_steps):
                ckpt_dir = out_dir / "checkpoints" / f"step_{step}"
                save_lerobot_ckpt(ckpt_dir, step, policy, optimizer)
                logger.info(f"  Saved checkpoint to {ckpt_dir}")

            if step in eval_set and eval_env is not None:
                logger.info(f"--> Evaluating {cfg.run_name} @ step {step} ({cfg.eval_num_episodes} eps/mode)...")
                ev = eval_dual_mode(
                    policy=policy,
                    env=eval_env,
                    num_episodes=cfg.eval_num_episodes,
                    n_action_steps=cfg.n_action_steps,
                    sampling_steps=cfg.sampling_steps,
                )
                ev_entry = {"step": step, **ev}
                eval_history.append(ev_entry)
                logger.info(
                    f"    EVAL @ {step}: Zero={ev['zero']['success_rate']*100:.1f}% +/- {ev['zero']['success_rate_se']*100:.1f}% "
                    f"(Straight={ev['zero']['ode_straightness']:.4f}, Jerk={ev['zero']['action_jerk']:.4f}) | "
                    f"Rand={ev['random']['success_rate']*100:.1f}% +/- {ev['random']['success_rate_se']*100:.1f}% | "
                    f"ODE B=1={ev['ode_10step_b1_latency_ms']:.2f} ms"
                )
                policy.train()

        # If profile_only_steps > 0, still benchmark B=1 ODE latency on a real batch tensor!
        b1_lat_ms = eval_history[-1]["ode_10step_b1_latency_ms"] if eval_history else None
        if b1_lat_ms is None:
            sample_b = _next_batch(perm_state)
            sample_obs = {
                k: v
                for k, v in sample_b.items()
                if k in policy_cfg.image_features or k in policy_cfg.state_features
            }
            b1_lat_ms = round(benchmark_ode_latency_ms(policy, sample_obs, sampling_steps=cfg.sampling_steps), 2)

        peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        mean_step_ms = round(float(np.mean(step_times_ms)), 2) if step_times_ms else 0.0

        summary = {
            "run_name": cfg.run_name,
            "config": asdict(cfg),
            "params": param_stats,
            "peak_vram_gb": peak_vram_gb,
            "mean_step_ms": mean_step_ms,
            "train_steps_per_sec": round(1000.0 / max(mean_step_ms, 1e-6), 2) if mean_step_ms > 0 else 0.0,
            "ode_10step_b1_latency_ms": b1_lat_ms,
            "final_train_loss": round(final_loss, 5) if final_loss is not None else None,
            "total_elapsed_sec": round(time.perf_counter() - t_train0, 1),
            "eval_history": eval_history,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info(f"[Track 5A] Saved run summary to {summary_path}")
    finally:
        if eval_env is not None:
            eval_env.close()


if __name__ == "__main__":
    cfg = tyro.cli(Track5APretrainConfig, config=(tyro.conf.FlagConversionOff,))
    main(cfg)
