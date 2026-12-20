#!/usr/bin/env python
"""
Phase F — Track 5B Pre-RL Plasticity Diagnostic Probe (`Can`: step_1000 vs step_6000).

Quantifies the "Prior Sharpness vs. RL Plasticity" hypothesis BEFORE online RL fine-tuning:
  1. Multi-Sample Stochastic Action-Chunk Diversity:
     E_s[ Std_{x_1 ~ N(0, I)} ( a_theta(s, x_1) ) ] across M=16 independent Gaussian draws per state.
  2. Initial Zero-Sampling SR vs. Random-Sampling SR (`num_episodes` each).
  3. Initial ODE Trajectory Straightness & Executed Action Jerk ||Delta^2 a_t||_2.
  4. Initial Self-CFM Loss Scale (mean & std of L_CFM evaluated on the policy's own sampled chunks).

Does NOT modify any file inside `fpo-control/`.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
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

from distill_rl_to_bc import predict_chunk_with_metrics
from eval_checkpoint import load_policy
from lerobot.common.constants import ACTION
from src.dexmg_env import VectorizedEnvWrapper, create_vectorized_env
from src.flow_model import FlowMatchingPolicy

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


@torch.no_grad()
def measure_diversity_and_cfm(
    policy: FlowMatchingPolicy,
    obs_list: List[Dict[str, torch.Tensor]],
    n_draws: int = 16,
    sampling_steps: int = 10,
) -> Dict[str, float]:
    """Measure multi-sample action diversity and self-CFM loss on a shared state set."""
    policy.eval()
    chunk_stds: List[float] = []
    step0_stds: List[float] = []
    pairwise_l2s: List[float] = []
    cfm_means: List[float] = []

    for obs_single in obs_list:
        rep = {k: v.expand(n_draws, *v.shape[1:]).contiguous() for k, v in obs_single.items()}
        chunks, _ = predict_chunk_with_metrics(
            policy, rep, sampling_steps=sampling_steps, zero_sampling=False, noise_std=1.0
        )  # (M, H, D)
        std_per_coord = chunks.std(dim=0)  # (H, D)
        chunk_stds.append(float(std_per_coord.mean().item()))
        step0_stds.append(float(std_per_coord[0].mean().item()))

        flat = chunks.reshape(n_draws, -1)
        pdist = torch.pdist(flat, p=2)
        pairwise_l2s.append(float(pdist.mean().item()))

        # Compute CFM loss of the policy on its own stochastic samples (8 samples per chunk)
        b_cfm = {k: v[:4] for k, v in rep.items()}
        b_cfm[ACTION] = chunks[:4]
        cfm_loss, _, _ = policy.forward_fpo(b_cfm, n_action_samples=8)
        cfm_means.append(float(cfm_loss.mean().item()))

    return {
        "n_states": len(obs_list),
        "n_draws_per_state": n_draws,
        "action_chunk_coord_std": round(float(np.mean(chunk_stds)), 5),
        "action_step0_coord_std": round(float(np.mean(step0_stds)), 5),
        "chunk_pairwise_l2_spread": round(float(np.mean(pairwise_l2s)), 5),
        "self_cfm_loss_mean": round(float(np.mean(cfm_means)), 5),
    }


def eval_sr_and_collect_states(
    policy: FlowMatchingPolicy,
    env: VectorizedEnvWrapper,
    num_episodes: int,
    n_action_steps: int,
    zero_sampling: bool,
    collect_states: int = 0,
) -> Tuple[Dict[str, float], List[Dict[str, torch.Tensor]]]:
    policy.eval()
    num_envs = env.num_envs
    obs, _ = env.reset()
    queues: List[deque] = [deque() for _ in range(num_envs)]
    ep_steps = [0] * num_envs
    ep_acts: List[List[np.ndarray]] = [[] for _ in range(num_envs)]
    all_succ: List[int] = []
    all_lens: List[int] = []
    all_jerks: List[float] = []
    straight_vals: List[float] = []
    saved_states: List[Dict[str, torch.Tensor]] = []
    step_ctr = 0

    while len(all_succ) < num_episodes:
        if collect_states > 0 and len(saved_states) < collect_states and step_ctr % 4 == 0:
            for e_i in range(min(4, num_envs)):
                if len(saved_states) < collect_states:
                    saved_states.append({k: v[e_i : e_i + 1].clone() for k, v in obs.items()})

        need = [i for i in range(num_envs) if len(queues[i]) == 0]
        if need:
            sub = {k: v[need] for k, v in obs.items()}
            chunks, straight = predict_chunk_with_metrics(
                policy, sub, sampling_steps=10, zero_sampling=zero_sampling, noise_std=1.0
            )
            straight_vals.append(straight)
            for loc_i, env_id in enumerate(need):
                queues[env_id].extend(chunks[loc_i, :n_action_steps, :])

        action = torch.stack([queues[i].popleft() for i in range(num_envs)], dim=0)
        act_np = action.detach().cpu().numpy()
        for i in range(num_envs):
            ep_acts[i].append(act_np[i])

        obs, reward, terminated, truncated, _ = env.step(action)
        step_ctr += 1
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
                        all_jerks.append(float(np.linalg.norm(np.diff(a_arr, n=2, axis=0), axis=1).mean()))
                ep_steps[idx] = 0
                ep_acts[idx] = []

    sr = float(np.mean(all_succ))
    se = float(np.sqrt(sr * (1.0 - sr) / max(1, len(all_succ))))
    return {
        "episodes": len(all_succ),
        "success_rate": round(sr, 4),
        "success_rate_se": round(se, 4),
        "avg_len": round(float(np.mean(all_lens)), 1),
        "ode_straightness": round(float(np.mean(straight_vals)) if straight_vals else 1.0, 4),
        "action_jerk": round(float(np.mean(all_jerks)) if all_jerks else 0.0, 5),
    }, saved_states


@dataclass
class ProbeConfig:
    env_name: str = "Can"
    # List of 'Label::CheckpointPath::load_ema'
    checkpoints: List[str] = field(
        default_factory=lambda: [
            "BC_step1000_early::/root/autodl-tmp/FPO++/storage/runs/track5a_il_ablation/can_mlp_u_aug/checkpoints/step_1000::True",
            "BC_step6000_late::/root/autodl-tmp/FPO++/storage/runs/track5a_il_ablation/can_mlp_u_aug/checkpoints/step_6000::True",
        ]
    )
    eval_episodes: int = 50
    num_envs: int = 15
    n_probe_states: int = 64
    n_draws_per_state: int = 16
    output_dir: str = "/root/autodl-tmp/FPO++/storage/runs/track5b_can_plasticity/pre_rl_probe"
    device: str = "cuda"
    seed: int = 0


def main(cfg: ProbeConfig):
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded = []
    for spec in cfg.checkpoints:
        label, path_s, ema_s = spec.split("::")
        load_ema = ema_s.strip().lower() in ("true", "1", "yes")
        logger.info(f"Loading {label} from {path_s} (load_ema={load_ema})...")
        pol = load_policy(Path(path_s), device=cfg.device, load_ema=load_ema)
        loaded.append((label.strip(), path_s.strip(), pol))

    env_img_keys = [k.replace("observation.images.", "") for k in loaded[0][2].config.image_features]
    env = create_vectorized_env(
        env_name=cfg.env_name,
        num_envs=cfg.num_envs,
        device=cfg.device,
        camera_size=84,
        video_key="agentview",
        debug=False,
        expected_image_keys=env_img_keys,
    )

    try:
        # Collect a shared state probe set from the last (strongest) checkpoint so all models are probed on identical states!
        shared_states: List[Dict[str, torch.Tensor]] = []
        results: List[Dict[str, Any]] = []
        for idx_m, (label, path_s, pol) in enumerate(loaded):
            z_h8, states_cand = eval_sr_and_collect_states(
                pol, env, cfg.eval_episodes, n_action_steps=8, zero_sampling=True,
                collect_states=cfg.n_probe_states if idx_m == len(loaded) - 1 else 0,
            )
            r_h8, _ = eval_sr_and_collect_states(pol, env, cfg.eval_episodes, n_action_steps=8, zero_sampling=False)
            z_h16, _ = eval_sr_and_collect_states(pol, env, cfg.eval_episodes, n_action_steps=16, zero_sampling=True)
            r_h16, _ = eval_sr_and_collect_states(pol, env, cfg.eval_episodes, n_action_steps=16, zero_sampling=False)
            if states_cand:
                shared_states = states_cand
            results.append({
                "label": label,
                "checkpoint": path_s,
                "eval_h8_zero": z_h8,
                "eval_h8_random": r_h8,
                "eval_h16_zero": z_h16,
                "eval_h16_random": r_h16,
            })

        # Measure diversity & self-CFM loss on the exact same shared states!
        for rec, (_, _, pol) in zip(results, loaded):
            div = measure_diversity_and_cfm(pol, shared_states, n_draws=cfg.n_draws_per_state)
            rec["plasticity_probe"] = div
            logger.info(
                f"[{rec['label']}] H=8 Zero={rec['eval_h8_zero']['success_rate']*100:.1f}% / Rand={rec['eval_h8_random']['success_rate']*100:.1f}% | "
                f"H=16 Zero={rec['eval_h16_zero']['success_rate']*100:.1f}% / Rand={rec['eval_h16_random']['success_rate']*100:.1f}% | "
                f"ChunkStd={div['action_chunk_coord_std']:.5f} | PairL2={div['chunk_pairwise_l2_spread']:.4f} | SelfCFM={div['self_cfm_loss_mean']:.4f}"
            )

        (out_dir / "pre_rl_plasticity_probe.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        logger.info(f"Saved pre-RL plasticity probe to {out_dir / 'pre_rl_plasticity_probe.json'}")
    finally:
        env.close()


if __name__ == "__main__":
    cfg = tyro.cli(ProbeConfig, config=(tyro.conf.FlagConversionOff,))
    main(cfg)
