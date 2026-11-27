#!/usr/bin/env python
"""
Track 3 — Offline Chunk-Level Rollout Collector for Best-of-N Q-Critic Training.

Collects stochastic rollouts (`zero_sampling=False`) from a frozen pretrained FlowMatchingPolicy
on nominal physics, storing compact float16 precomputed frozen `obs_cond` embeddings alongside
normalized executed action chunks, chunk rewards, done flags, and episode outcomes.

Because trajectories are packed contiguously per episode, `next_obs_cond[i] == obs_cond[i + 1]`
whenever `not done[i]`, halving disk and VRAM usage (~1.1 GB for 500 BoxCleanup episodes).

Does NOT modify any file inside fpo-control/.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import tyro

REPO_MANIP_DIR = os.environ.get(
    "FPO_MANIP_DIR",
    str(Path(__file__).resolve().parent.parent / "fpo-control" / "manipulation_experiments"),
)
if REPO_MANIP_DIR not in sys.path:
    sys.path.insert(0, REPO_MANIP_DIR)

from eval_checkpoint import load_policy
from src.dexmg_env import create_vectorized_env

# Local extension imports
EXT_DIR = str(Path(__file__).resolve().parent)
if EXT_DIR not in sys.path:
    sys.path.insert(0, EXT_DIR)

from q_critic_model import encode_obs_cond, sample_n_action_chunks_from_obs_cond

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
class CollectConfig:
    task: str = "TwoArmBoxCleanup"
    checkpoint_path: str = "downloaded_checkpoints/lainyisy_step_10000"
    use_ema: bool = True
    n_action_steps: int = 8
    num_episodes: int = 500
    num_envs: int = 15
    camera_size: int = 84
    seed: int = 0
    output_path: str = "storage/runs/track3a_boxcleanup_bc/q_dataset.pt"
    device: str = "cuda"
    debug: bool = False


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(cfg: CollectConfig) -> None:
    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    out_path = Path(cfg.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading frozen policy from {cfg.checkpoint_path} (use_ema={cfg.use_ema})...")
    policy = load_policy(Path(cfg.checkpoint_path), device=str(device), load_ema=cfg.use_ema)
    policy.eval()
    for p in policy.parameters():
        p.requires_grad_(False)

    assert cfg.n_action_steps <= policy.config.horizon, (
        f"n_action_steps ({cfg.n_action_steps}) > policy horizon ({policy.config.horizon})"
    )
    policy.config.n_action_steps = cfg.n_action_steps
    expected_image_keys = [
        k.replace("observation.images.", "") for k in policy.config.image_features
    ]
    logger.info(
        f"Task={cfg.task} | H={cfg.n_action_steps} (horizon={policy.config.horizon}) | "
        f"sampling_steps={policy.config.sampling_steps} | cameras={expected_image_keys}"
    )

    env = create_vectorized_env(
        env_name=cfg.task,
        num_envs=cfg.num_envs,
        device=str(device),
        camera_size=cfg.camera_size,
        video_key="agentview",
        debug=cfg.debug,
        expected_image_keys=expected_image_keys,
    )

    try:
        t0 = time.perf_counter()
        obs, _ = env.reset()
        num_envs = env.num_envs

        action_buffers: List[deque] = [deque() for _ in range(num_envs)]
        current_chunk: List[Optional[dict]] = [None] * num_envs
        ep_chunks: List[List[dict]] = [[] for _ in range(num_envs)]
        ep_returns = [0.0] * num_envs
        ep_env_steps = [0] * num_envs

        completed_episodes: List[dict] = []
        total_env_steps = 0
        last_log_eps = 0

        logger.info(
            f"Starting stochastic rollout collection (zero_sampling=False): "
            f"target={cfg.num_episodes} episodes across {num_envs} envs..."
        )

        while len(completed_episodes) < cfg.num_episodes:
            envs_needing = [e for e in range(num_envs) if len(action_buffers[e]) == 0]
            if envs_needing:
                sub_batch = {k: v[envs_needing] for k, v in obs.items()}
                obs_cond_sub = encode_obs_cond(policy, sub_batch)  # (M, D_obs)
                actions_env, actions_norm = sample_n_action_chunks_from_obs_cond(
                    policy=policy,
                    obs_cond=obs_cond_sub,
                    num_candidates=1,
                    n_action_steps=cfg.n_action_steps,
                    zero_sampling=False,
                )
                obs_cond_cpu = obs_cond_sub.detach().to(dtype=torch.float16, device="cpu")
                act_norm_cpu = actions_norm[:, 0].detach().to(dtype=torch.float16, device="cpu")

                for idx, e in enumerate(envs_needing):
                    action_buffers[e].extend(actions_env[idx, 0])
                    current_chunk[e] = {
                        "obs_cond": obs_cond_cpu[idx],
                        "action_norm": act_norm_cpu[idx],
                        "reward": 0.0,
                        "done": False,
                    }

            step_actions = torch.stack([action_buffers[e].popleft() for e in range(num_envs)], dim=0)
            obs, rewards, terminated, truncated, _ = env.step(step_actions)
            total_env_steps += num_envs

            for e in range(num_envs):
                r = float(rewards[e].item())
                is_done = bool(terminated[e].item() or truncated[e].item())
                ep_returns[e] += r
                ep_env_steps[e] += 1
                assert current_chunk[e] is not None
                current_chunk[e]["reward"] += r

                if is_done:
                    current_chunk[e]["done"] = True
                    ep_chunks[e].append(current_chunk[e])

                    if len(completed_episodes) < cfg.num_episodes:
                        completed_episodes.append(
                            {
                                "chunks": ep_chunks[e],
                                "success": 1 if ep_returns[e] > 0.5 else 0,
                                "return": ep_returns[e],
                                "env_steps": ep_env_steps[e],
                            }
                        )

                    # Reset per-env buffers for the newly auto-reset episode
                    action_buffers[e].clear()
                    current_chunk[e] = None
                    ep_chunks[e] = []
                    ep_returns[e] = 0.0
                    ep_env_steps[e] = 0
                elif len(action_buffers[e]) == 0:
                    ep_chunks[e].append(current_chunk[e])
                    current_chunk[e] = None

            if len(completed_episodes) >= last_log_eps + max(1, min(50, cfg.num_episodes // 5)):
                last_log_eps = len(completed_episodes)
                elapsed = time.perf_counter() - t0
                sr = 100.0 * float(np.mean([ep["success"] for ep in completed_episodes]))
                avg_len = float(np.mean([ep["env_steps"] for ep in completed_episodes]))
                n_chunks = sum(len(ep["chunks"]) for ep in completed_episodes)
                logger.info(
                    f"[{last_log_eps}/{cfg.num_episodes} eps] Random-N=1 SR={sr:.1f}% | "
                    f"AvgLen={avg_len:.1f} | Chunks={n_chunks} | "
                    f"FPS={total_env_steps / max(elapsed, 1e-6):.1f} | Elapsed={elapsed:.1f}s"
                )
    finally:
        env.close()

    # Pack into contiguous flat tensors (preserves next_obs_cond[i] == obs_cond[i+1] when not done[i])
    obs_list = []
    act_list = []
    rew_list = []
    done_list = []
    ep_id_list = []
    chunk_idx_list = []
    ep_len_chunks_list = []
    ep_success_list = []

    for ep_id, ep in enumerate(completed_episodes):
        L = len(ep["chunks"])
        succ = ep["success"]
        for c_idx, ch in enumerate(ep["chunks"]):
            obs_list.append(ch["obs_cond"])
            act_list.append(ch["action_norm"])
            rew_list.append(ch["reward"])
            done_list.append(ch["done"])
            ep_id_list.append(ep_id)
            chunk_idx_list.append(c_idx)
            ep_len_chunks_list.append(L)
            ep_success_list.append(succ)

    obs_cond_tensor = torch.stack(obs_list, dim=0)           # (N_chunks, D_obs) float16
    action_chunk_tensor = torch.stack(act_list, dim=0)       # (N_chunks, H, action_dim) float16
    chunk_rewards = torch.tensor(rew_list, dtype=torch.float32)
    dones = torch.tensor(done_list, dtype=torch.bool)
    episode_ids = torch.tensor(ep_id_list, dtype=torch.int32)
    chunk_indices = torch.tensor(chunk_idx_list, dtype=torch.int32)
    episode_len_chunks = torch.tensor(ep_len_chunks_list, dtype=torch.int32)
    episode_success = torch.tensor(ep_success_list, dtype=torch.float32)

    elapsed_total = time.perf_counter() - t0
    sr_final = float(np.mean([ep["success"] for ep in completed_episodes]))
    sr_se = float(np.sqrt(sr_final * (1.0 - sr_final) / len(completed_episodes)))
    avg_len_final = float(np.mean([ep["env_steps"] for ep in completed_episodes]))

    metadata = {
        "task": cfg.task,
        "checkpoint_path": cfg.checkpoint_path,
        "use_ema": cfg.use_ema,
        "n_action_steps": cfg.n_action_steps,
        "horizon": int(policy.config.horizon),
        "action_dim": int(policy.model.action_dim),
        "obs_dim": int(obs_cond_tensor.shape[1]),
        "num_episodes": len(completed_episodes),
        "num_chunks": int(obs_cond_tensor.shape[0]),
        "random_n1_success_rate": sr_final,
        "random_n1_success_rate_se": sr_se,
        "avg_episode_length_steps": avg_len_final,
        "avg_episode_length_chunks": float(obs_cond_tensor.shape[0] / len(completed_episodes)),
        "seed": cfg.seed,
        "elapsed_sec": elapsed_total,
    }

    payload = {
        "metadata": metadata,
        "obs_cond": obs_cond_tensor,
        "action_chunk_norm": action_chunk_tensor,
        "chunk_rewards": chunk_rewards,
        "dones": dones,
        "episode_ids": episode_ids,
        "chunk_indices": chunk_indices,
        "episode_len_chunks": episode_len_chunks,
        "episode_success": episode_success,
    }
    torch.save(payload, out_path)

    meta_json_path = out_path.with_suffix(".meta.json")
    meta_json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    logger.info(
        f"Saved dataset to {out_path} ({size_mb:.1f} MB) | "
        f"{metadata['num_episodes']} eps, {metadata['num_chunks']} chunks | "
        f"Random N=1 SR = {100.0 * sr_final:.2f}% ± {100.0 * sr_se:.2f}% | "
        f"AvgLen = {avg_len_final:.1f} | Total time = {elapsed_total:.1f}s"
    )


if __name__ == "__main__":
    main(tyro.cli(CollectConfig, config=(tyro.conf.FlagConversionOff,)))
