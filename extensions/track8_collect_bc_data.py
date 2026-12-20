#!/usr/bin/env python3
"""
Track 8 — Stage 2 (Part B.1): Multimodal Suboptimal Expert Dataset Collection.

Loads two different-seed mid-training PPO checkpoints from Part A (`s0` and `s1`),
evaluates both individually, measures their cross-seed action multimodality on shared
states (||a_s0(s) - a_s1(s)||_2 and cosine similarity), and rolls out each expert to
collect a balanced 200k-transition offline dataset (`multimodal_bc_dataset.pt`).

Also computes and stores exact EmpiricalNormalization(157) statistics (mean/std/var/count)
so both B1 (Gaussian BC), B2 (Flow BC), and B3/B4/B5a/B5b (RL fine-tuning) share identical
observation normalization with zero Iter-0 distribution mismatch.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import viser  # noqa: F401
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Track 8 Part B: Collect Multimodal Shadow Hand BC Dataset")
parser.add_argument("--task", type=str, default="Isaac-Repose-Cube-Shadow-Direct-v0")
parser.add_argument("--ckpt_s0", type=str, required=True, help="Path to Part A PPO seed-0 checkpoint (.pt)")
parser.add_argument("--ckpt_s1", type=str, required=True, help="Path to Part A PPO seed-1 checkpoint (.pt)")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--transitions_per_expert", type=int, default=100000)
parser.add_argument("--warmup_steps", type=int, default=100, help="Rollout warmup steps before recording")
parser.add_argument("--eval_steps", type=int, default=1200)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output_dir", type=str, required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --- Post-AppLauncher imports ---
EXT_DIR = Path(__file__).resolve().parent
if str(EXT_DIR) not in sys.path:
    sys.path.insert(0, str(EXT_DIR))

from isaaclab_fpo.patches import apply_isaaclab_patches  # noqa: E402

apply_isaaclab_patches()

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab_tasks  # noqa: F401, E402
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402
from isaaclab_tasks.direct.shadow_hand.agents.rsl_rl_ppo_cfg import ShadowHandPPORunnerCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner as RslOnPolicyRunner  # noqa: E402

from track8_models import SHADOW_CLIP_ACTIONS, SHADOW_NUM_STEPS_PER_ENV, eval_shadow_policy  # noqa: E402


def load_rsl_ppo_policy(env, ckpt_path: str, device: str):
    agent_cfg = ShadowHandPPORunnerCfg()
    agent_cfg.clip_actions = SHADOW_CLIP_ACTIONS
    agent_cfg.num_steps_per_env = SHADOW_NUM_STEPS_PER_ENV
    agent_cfg.device = device
    runner = RslOnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
    runner.load(ckpt_path)
    policy_nn = getattr(runner.alg, "policy", None) or getattr(runner.alg, "actor_critic", None)
    assert policy_nn is not None
    policy_nn.eval()
    obs_norm = runner.obs_normalizer
    if hasattr(obs_norm, "eval"):
        obs_norm.eval()
    return policy_nn, obs_norm


@torch.no_grad()
def collect_from_expert(
    env,
    policy_nn,
    obs_norm,
    device: str,
    target_transitions: int,
    warmup_steps: int,
    source_id: int,
):
    obs, _ = env.reset()
    obs = obs.to(device)
    # Warmup to reach steady-state in-hand rotation distribution
    for _ in range(warmup_steps):
        act = torch.clamp(policy_nn.act_inference(obs_norm(obs)), -SHADOW_CLIP_ACTIONS, SHADOW_CLIP_ACTIONS)
        obs, _, _, _ = env.step(act.to(env.device))
        obs = obs.to(device)

    obs_chunks, act_chunks, done_chunks = [], [], []
    collected = 0
    while collected < target_transitions:
        act = torch.clamp(policy_nn.act_inference(obs_norm(obs)), -SHADOW_CLIP_ACTIONS, SHADOW_CLIP_ACTIONS)
        next_obs, _, dones, _ = env.step(act.to(env.device))
        obs_chunks.append(obs.detach().cpu().to(torch.float32))
        act_chunks.append(act.detach().cpu().to(torch.float32))
        done_chunks.append((dones > 0).detach().cpu().to(torch.bool))
        collected += obs.shape[0]
        obs = next_obs.to(device)

    obs_all = torch.cat(obs_chunks, dim=0)[:target_transitions]
    act_all = torch.cat(act_chunks, dim=0)[:target_transitions]
    done_all = torch.cat(done_chunks, dim=0)[:target_transitions]
    src_all = torch.full((target_transitions,), source_id, dtype=torch.int8)
    return obs_all, act_all, done_all, src_all


def main():
    t0 = time.perf_counter()
    out_dir = Path(args_cli.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args_cli.device if args_cli.device is not None else "cuda:0"

    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed
    raw_env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    if isinstance(raw_env.unwrapped, DirectMARLEnv):
        raw_env = multi_agent_to_single_agent(raw_env)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=SHADOW_CLIP_ACTIONS)

    print(f"[Track 8 Collect] Loading expert s0: {args_cli.ckpt_s0}")
    pol_s0, norm_s0 = load_rsl_ppo_policy(env, args_cli.ckpt_s0, device)
    print(f"[Track 8 Collect] Loading expert s1: {args_cli.ckpt_s1}")
    pol_s1, norm_s1 = load_rsl_ppo_policy(env, args_cli.ckpt_s1, device)

    # Evaluate both experts
    eval_s0 = eval_shadow_policy(
        env, lambda o: pol_s0.act_inference(o), norm_s0, device, eval_steps=args_cli.eval_steps, label="expert_s0"
    )
    eval_s1 = eval_shadow_policy(
        env, lambda o: pol_s1.act_inference(o), norm_s1, device, eval_steps=args_cli.eval_steps, label="expert_s1"
    )

    # Collect balanced transitions
    print(f"[Track 8 Collect] Collecting {args_cli.transitions_per_expert} transitions from s0...")
    o0, a0, d0, s0 = collect_from_expert(
        env, pol_s0, norm_s0, device, args_cli.transitions_per_expert, args_cli.warmup_steps, source_id=0
    )
    print(f"[Track 8 Collect] Collecting {args_cli.transitions_per_expert} transitions from s1...")
    o1, a1, d1, s1 = collect_from_expert(
        env, pol_s1, norm_s1, device, args_cli.transitions_per_expert, args_cli.warmup_steps, source_id=1
    )

    obs_cat = torch.cat([o0, o1], dim=0)
    act_cat = torch.cat([a0, a1], dim=0)
    done_cat = torch.cat([d0, d1], dim=0)
    src_cat = torch.cat([s0, s1], dim=0)

    # Quantify cross-seed action multimodality on 8,192 shared states
    with torch.no_grad():
        idx = torch.randperm(obs_cat.shape[0])[:8192]
        probe_obs = obs_cat[idx].to(device)
        a_p0 = torch.clamp(pol_s0.act_inference(norm_s0(probe_obs)), -SHADOW_CLIP_ACTIONS, SHADOW_CLIP_ACTIONS)
        a_p1 = torch.clamp(pol_s1.act_inference(norm_s1(probe_obs)), -SHADOW_CLIP_ACTIONS, SHADOW_CLIP_ACTIONS)
        diff_l2 = torch.norm(a_p0 - a_p1, dim=-1)
        cos_sim = torch.nn.functional.cosine_similarity(a_p0, a_p1, dim=-1)
        multimodal_stats = {
            "probe_states": int(probe_obs.shape[0]),
            "cross_seed_action_l2_mean": round(float(diff_l2.mean().item()), 4),
            "cross_seed_action_l2_std": round(float(diff_l2.std().item()), 4),
            "cross_seed_action_l2_p90": round(float(torch.quantile(diff_l2, 0.90).item()), 4),
            "cross_seed_action_cos_mean": round(float(cos_sim.mean().item()), 4),
            "action_abs_mean": round(float(act_cat.abs().mean().item()), 4),
            "action_std_mean": round(float(act_cat.std(dim=0).mean().item()), 4),
        }

    # Compute exact empirical normalization stats on raw dataset obs
    obs_mean = obs_cat.mean(dim=0, keepdim=True)
    obs_var = obs_cat.var(dim=0, unbiased=False, keepdim=True)
    obs_std = torch.sqrt(obs_var)

    dataset_path = out_dir / "multimodal_bc_dataset.pt"
    torch.save(
        {
            "obs": obs_cat,
            "actions": act_cat,
            "dones": done_cat,
            "source_seed": src_cat,
            "obs_mean": obs_mean,
            "obs_var": obs_var,
            "obs_std": obs_std,
            "obs_count": int(obs_cat.shape[0]),
        },
        dataset_path,
    )

    meta = {
        "task": args_cli.task,
        "ckpt_s0": str(args_cli.ckpt_s0),
        "ckpt_s1": str(args_cli.ckpt_s1),
        "total_transitions": int(obs_cat.shape[0]),
        "obs_dim": int(obs_cat.shape[1]),
        "action_dim": int(act_cat.shape[1]),
        "eval_s0": eval_s0,
        "eval_s1": eval_s1,
        "multimodality": multimodal_stats,
        "dataset_path": str(dataset_path),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[Track 8 Collect] Saved {obs_cat.shape[0]} transitions to {dataset_path} | "
        f"s0={eval_s0['consecutive_successes']:.2f}, s1={eval_s1['consecutive_successes']:.2f} | "
        f"cross-seed L2={multimodal_stats['cross_seed_action_l2_mean']:.3f}, cos={multimodal_stats['cross_seed_action_cos_mean']:.3f}"
    )
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
