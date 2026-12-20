#!/usr/bin/env python3
"""
Track 8 — Stage 1 (Part A): Unified Shadow Hand From-Scratch RL Trainer & Diagnostics.

Supports both:
  - `--algo ppo` : Native Isaac Lab RSL-RL Gaussian PPO (ShadowHandPPORunnerCfg, clip_actions=1.0)
  - `--algo fpo` : FPO++ (isaaclab_fpo OnPolicyRunner, symmetric [512,512,256,128] ELU,
                   clip_actions=1.0, trust_region_mode in {aspo, ppo}, optional modified_huber)

Keeps upstream `fpo-control/` 100% unmodified.
Outputs unified per-iteration `track8_diag.jsonl`, intermediate checkpoints (`model_{it}.pt`),
and post-training `track8_eval_summary.json` (deterministic/stochastic or zero/random/ema).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

# HACK: import viser BEFORE Isaac Sim to avoid websockets conflict (same as upstream train.py)
import viser  # noqa: F401
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Track 8 Shadow Hand Unified RL Trainer (PPO vs FPO++)")
parser.add_argument("--algo", type=str, required=True, choices=["ppo", "fpo"])
parser.add_argument("--task", type=str, default="Isaac-Repose-Cube-Shadow-Direct-v0")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--max_iterations", type=int, default=2500)
parser.add_argument("--save_interval", type=int, default=250)
parser.add_argument("--output_dir", type=str, required=True)
parser.add_argument("--diag_every", type=int, default=5, help="Split A+/A- grad probe interval for FPO.")
parser.add_argument("--eval_steps", type=int, default=1200, help="Steps per eval mode post-training.")

# FPO++ specific knobs
parser.add_argument("--trust_region_mode", type=str, default="aspo", choices=["aspo", "ppo", "spo"])
parser.add_argument("--clip_param", type=float, default=0.05)
parser.add_argument("--learning_rate", type=float, default=1e-4)
parser.add_argument("--schedule", type=str, default="fixed", choices=["fixed", "adaptive"])
parser.add_argument("--desired_kl", type=float, default=1e-4)
parser.add_argument("--num_learning_epochs", type=int, default=16)
parser.add_argument("--num_mini_batches", type=int, default=4)
parser.add_argument("--n_samples_per_action", type=int, default=16)
parser.add_argument("--sampling_steps", type=int, default=16)
parser.add_argument("--cfm_loss_reduction", type=str, default="sqrt", choices=["sqrt", "mean", "sum"])
parser.add_argument("--cfm_loss_type", type=str, default="mse", choices=["mse", "modified_huber"])
parser.add_argument("--huber_delta", type=float, default=1.0)
parser.add_argument("--action_perturb_std", type=float, default=0.02)
parser.add_argument("--ema_decay", type=float, default=0.95)
parser.add_argument("--ema_warmup_steps", type=int, default=500)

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
import torch.nn.functional as F  # noqa: E402
import isaaclab_tasks  # noqa: F401, E402
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402
from isaaclab_tasks.direct.shadow_hand.agents.rsl_rl_ppo_cfg import ShadowHandPPORunnerCfg  # noqa: E402

from track8_models import (  # noqa: E402
    SHADOW_CLIP_ACTIONS,
    SHADOW_NUM_STEPS_PER_ENV,
    ShadowEpisodeTracker,
    build_shadow_fpo_cfg,
    eval_shadow_policy,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _patch_env_step_tracker(vec_env, tracker: ShadowEpisodeTracker):
    """Wrap vec_env.step non-invasively to track exact episode successes and drop rate."""
    orig_step = vec_env.step

    def tracked_step(actions):
        obs, rew, dones, extras = orig_step(actions)
        tracker.step(rew, dones, extras)
        return obs, rew, dones, extras

    vec_env.step = tracked_step


def _compute_split_actor_grads(alg, per_elem_loss: torch.Tensor, adv: torch.Tensor):
    actor_params = [p for p in alg.policy.actor.parameters() if p.requires_grad]
    pos_mask = (adv > 0).expand_as(per_elem_loss)
    neg_mask = ~pos_mask
    n_tot = float(per_elem_loss.numel())

    pos_loss = (per_elem_loss * pos_mask.float()).sum() / max(n_tot, 1.0)
    neg_loss = (per_elem_loss * neg_mask.float()).sum() / max(n_tot, 1.0)

    g_pos = torch.autograd.grad(pos_loss, actor_params, retain_graph=True, allow_unused=True)
    g_neg = torch.autograd.grad(neg_loss, actor_params, retain_graph=True, allow_unused=True)

    vp = torch.cat([g.reshape(-1) for g in g_pos if g is not None])
    vn = torch.cat([g.reshape(-1) for g in g_neg if g is not None])
    np_norm = float(vp.norm(2).item())
    nn_norm = float(vn.norm(2).item())
    cos = float(torch.dot(vp, vn).item() / max(np_norm * nn_norm, 1e-12))
    ratio = nn_norm / max(np_norm, 1e-12)
    return np_norm, nn_norm, ratio, cos


def _attach_fpo_diag_hooks(runner, tracker: ShadowEpisodeTracker, diag_jsonl: Path, diag_every: int):
    from isaaclab_fpo.algorithms.fpo import clamp_ste

    alg = runner.alg
    orig_update = alg.update
    orig_log = runner.log
    latest_diag = {}
    t_start = time.perf_counter()

    def wrapped_update(obs_normalizer=None, privileged_obs_normalizer=None):
        it_idx = alg.update_counter + 1
        diag = {}
        probe_mb = None
        do_probe = (it_idx == 1) or (it_idx % max(1, diag_every) == 0)
        if do_probe:
            # Snapshot minibatch 0 BEFORE orig_update() clears storage, then evaluate AFTER update
            # so theta != theta_old and ratio/clip/SPO pullback reflect real multi-epoch policy drift!
            gen = (
                alg.storage.recurrent_mini_batch_generator(alg.num_mini_batches, 1)
                if alg.policy.is_recurrent
                else alg.storage.mini_batch_generator(alg.num_mini_batches, 1)
            )
            mb = next(gen)
            probe_mb = (
                mb[0].detach().clone(),  # obs_b
                mb[2].detach().clone(),  # act_b
                mb[4].detach().clone(),  # adv_b
                mb[7].detach().clone(),  # old_cfm_b
                mb[8].detach().clone(),  # old_eps_b
                mb[9].detach().clone(),  # old_t_b
            )

        loss_dict = orig_update(obs_normalizer=obs_normalizer, privileged_obs_normalizer=privileged_obs_normalizer)

        if probe_mb is not None:
            obs_b, act_b, adv_b, old_cfm_b, old_eps_b, old_t_b = probe_mb
            with torch.no_grad():
                if alg.normalize_advantage_per_mini_batch:
                    adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)
                p_cl, n_cl = alg.advantage_clamp
                adv_b = adv_b.clamp(-n_cl, p_cl)

            cfm_b, _x1_b, _x0_b = alg.policy.get_cfm_loss(obs_b, act_b, old_eps_b, old_t_b)
            old_cfm_c = torch.clamp(old_cfm_b, max=alg.cfm_loss_clamp) if alg.cfm_loss_clamp > 0 else old_cfm_b
            curr_cfm_c = torch.clamp(cfm_b, max=alg.cfm_loss_clamp) if alg.cfm_loss_clamp > 0 else cfm_b

            neg_clamp_frac = 0.0
            if alg.cfm_loss_clamp_negative_advantages:
                neg_m_full = (adv_b < 0).expand_as(curr_cfm_c)
                if neg_m_full.any():
                    neg_clamp_frac = float(
                        ((curr_cfm_c > alg.cfm_loss_clamp_negative_advantages_max) & neg_m_full)
                        .float()
                        .sum()
                        .item()
                        / max(float(neg_m_full.float().sum().item()), 1.0)
                    )
                curr_cfm_c = torch.where(
                    adv_b < 0,
                    curr_cfm_c.clamp(max=alg.cfm_loss_clamp_negative_advantages_max),
                    curr_cfm_c,
                )

            log_r = clamp_ste(old_cfm_c - curr_cfm_c, max=alg.cfm_diff_clamp_max)
            ratio = torch.exp(log_r)

            eps = alg.clip_param
            surr = -adv_b * ratio
            surr_clip = -adv_b * torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
            ppo_l = torch.max(surr, surr_clip)
            spo_l = -(ratio * adv_b - torch.abs(adv_b) / (2.0 * eps) * (ratio - 1.0) ** 2)

            if alg.trust_region_mode == "ppo":
                per_elem = ppo_l
            elif alg.trust_region_mode == "spo":
                per_elem = spo_l
            else:
                per_elem = torch.where(adv_b > 0, ppo_l, spo_l)

            g_pos, g_neg, g_rat, g_cos = _compute_split_actor_grads(alg, per_elem, adv_b)

            with torch.no_grad():
                pm = (adv_b > 0).expand_as(ratio)
                nm = ~pm
                r_pos = ratio[pm]
                r_neg = ratio[nm]
                neg_below = float((r_neg < 1.0 - eps).float().mean().item()) if r_neg.numel() else 0.0
                diag = {
                    "diag/pos_adv_frac": round(float(pm.float().mean().item()), 4),
                    "diag/pos_ratio_mean": round(float(r_pos.mean().item()), 5) if r_pos.numel() else 1.0,
                    "diag/neg_ratio_mean": round(float(r_neg.mean().item()), 5) if r_neg.numel() else 1.0,
                    "diag/log_ratio_std": round(float(log_r.std().item()), 5),
                    "diag/pos_clip_frac": round(float((r_pos > 1.0 + eps).float().mean().item()), 4) if r_pos.numel() else 0.0,
                    "diag/neg_clip_frac": round(neg_below, 4),
                    "diag/neg_spo_pullback_frac": round(neg_below if alg.trust_region_mode in ("aspo", "spo") else 0.0, 4),
                    "diag/neg_cfm_clamp_frac": round(neg_clamp_frac, 4),
                    "diag/old_cfm_mean": round(float(old_cfm_b.mean().item()), 5),
                    "diag/curr_cfm_mean": round(float(cfm_b.mean().item()), 5),
                    "diag/grad_norm_pos_adv": round(g_pos, 6),
                    "diag/grad_norm_neg_adv": round(g_neg, 6),
                    "diag/grad_neg_to_pos_ratio": round(g_rat, 4),
                    "diag/grad_cos_pos_neg": round(g_cos, 4),
                }
            alg.optimizer.zero_grad(set_to_none=True)

        m = loss_dict.get("metrics", {})
        diag["surrogate_loss"] = round(float(loss_dict.get("surrogate_loss", 0.0)), 6)
        diag["value_loss"] = round(float(loss_dict.get("value_loss", 0.0)), 6)
        diag["kl_mean"] = round(float(m.get("kl", 0.0)), 6)
        diag["learning_rate"] = float(alg.learning_rate)
        diag["clip_param"] = float(alg.clip_param)
        diag["trust_region_mode"] = str(alg.trust_region_mode)
        diag["diag/mean_grad_norm_before_clip"] = round(float(m.get("mean_grad_norm_before_clip", 0.0)), 5)
        diag["diag/mean_grad_norm_after_clip"] = round(float(m.get("mean_grad_norm_after_clip", 0.0)), 5)
        latest_diag.clear()
        latest_diag.update(diag)
        return loss_dict

    def wrapped_log(locs: dict, width: int = 80, pad: int = 35):
        orig_log(locs, width=width, pad=pad)
        it = int(locs["it"])
        rewbuf = locs.get("rewbuffer", [])
        lenbuf = locs.get("lenbuffer", [])
        unwrapped = runner.env.unwrapped
        ema_succ = (
            float(unwrapped.consecutive_successes.mean().item())
            if hasattr(unwrapped, "consecutive_successes")
            else 0.0
        )
        t_sum = tracker.summary()
        rec = {
            "algo": "fpo",
            "iteration": it + 1,
            "total_steps": int(runner.tot_timesteps),
            "wall_time_sec": round(time.perf_counter() - t_start, 1),
            "consecutive_successes_ema": round(ema_succ, 4),
            "exact_ep_successes": t_sum["exact_ep_successes"],
            "drop_rate": t_sum["drop_rate"],
            "completed_episodes_total": t_sum["completed_episodes_total"],
            "mean_reward": round(float(np.mean(rewbuf)), 3) if len(rewbuf) > 0 else None,
            "mean_ep_len": round(float(np.mean(lenbuf)), 2) if len(lenbuf) > 0 else None,
            **latest_diag,
        }
        with open(diag_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    alg.update = wrapped_update
    runner.log = wrapped_log


def _attach_ppo_diag_hooks(runner, tracker: ShadowEpisodeTracker, diag_jsonl: Path):
    alg = runner.alg
    orig_update = alg.update
    orig_log = runner.log
    latest_loss = {}
    t_start = time.perf_counter()

    def wrapped_update(*args, **kwargs):
        out = orig_update(*args, **kwargs)
        d = {}
        if isinstance(out, dict):
            d["value_loss"] = round(float(out.get("value_function", out.get("value_loss", 0.0))), 6)
            d["surrogate_loss"] = round(float(out.get("surrogate", out.get("surrogate_loss", 0.0))), 6)
            d["entropy"] = round(float(out.get("entropy", 0.0)), 6)
        elif isinstance(out, (tuple, list)):
            if len(out) >= 2:
                d["value_loss"] = round(float(out[0]), 6)
                d["surrogate_loss"] = round(float(out[1]), 6)
            if len(out) >= 3:
                d["entropy"] = round(float(out[2]), 6)
        d["learning_rate"] = float(getattr(alg, "learning_rate", 0.0))
        d["clip_param"] = float(getattr(alg, "clip_param", 0.2))
        policy_nn = getattr(alg, "policy", None) or getattr(alg, "actor_critic", None)
        if policy_nn is not None and hasattr(policy_nn, "action_std"):
            try:
                d["action_std_mean"] = round(float(policy_nn.action_std.mean().item()), 5)
            except Exception:
                pass
        latest_loss.clear()
        latest_loss.update(d)
        return out

    def wrapped_log(locs: dict, width: int = 80, pad: int = 35):
        orig_log(locs, width=width, pad=pad)
        it = int(locs["it"])
        rewbuf = locs.get("rewbuffer", [])
        lenbuf = locs.get("lenbuffer", [])
        unwrapped = runner.env.unwrapped
        ema_succ = (
            float(unwrapped.consecutive_successes.mean().item())
            if hasattr(unwrapped, "consecutive_successes")
            else 0.0
        )
        t_sum = tracker.summary()
        rec = {
            "algo": "ppo",
            "iteration": it + 1,
            "total_steps": int(runner.tot_timesteps),
            "wall_time_sec": round(time.perf_counter() - t_start, 1),
            "consecutive_successes_ema": round(ema_succ, 4),
            "exact_ep_successes": t_sum["exact_ep_successes"],
            "drop_rate": t_sum["drop_rate"],
            "completed_episodes_total": t_sum["completed_episodes_total"],
            "mean_reward": round(float(np.mean(rewbuf)), 3) if len(rewbuf) > 0 else None,
            "mean_ep_len": round(float(np.mean(lenbuf)), 2) if len(lenbuf) > 0 else None,
            **latest_loss,
        }
        with open(diag_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    alg.update = wrapped_update
    runner.log = wrapped_log


def _enable_modified_huber_on_policy(policy, delta: float):
    """Non-invasively replace `_compute_squared_error` on FPO ActorCritic with Modified Huber."""
    policy.cfm_loss_type = "modified_huber"
    policy.huber_delta = float(delta)

    def _compute_modified_huber(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        elem = 2.0 * self.huber_delta * F.smooth_l1_loss(
            predictions, targets, reduction="none", beta=self.huber_delta
        )
        if self.cfm_loss_reduction == "mean":
            return torch.mean(elem, dim=-1)
        elif self.cfm_loss_reduction == "sum":
            return torch.sum(elem, dim=-1)
        else:
            return torch.sum(elem, dim=-1) / (elem.shape[-1] ** 0.5)

    policy._compute_squared_error = types.MethodType(_compute_modified_huber, policy)


def run_ppo(out_dir: Path, diag_jsonl: Path):
    from rsl_rl.runners import OnPolicyRunner as RslOnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    agent_cfg = ShadowHandPPORunnerCfg()
    agent_cfg.seed = args_cli.seed
    agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.save_interval = args_cli.save_interval
    agent_cfg.clip_actions = SHADOW_CLIP_ACTIONS
    agent_cfg.num_steps_per_env = SHADOW_NUM_STEPS_PER_ENV
    agent_cfg.logger = "tensorboard"
    if args_cli.device is not None:
        agent_cfg.device = args_cli.device

    print(
        f"[Track 8 | PPO] task={args_cli.task} | num_envs={args_cli.num_envs} | "
        f"iters={args_cli.max_iterations} | seed={args_cli.seed} | clip_actions={agent_cfg.clip_actions} | out={out_dir}"
    )

    raw_env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    if isinstance(raw_env.unwrapped, DirectMARLEnv):
        raw_env = multi_agent_to_single_agent(raw_env)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)

    tracker = ShadowEpisodeTracker(num_envs=env.num_envs, device=agent_cfg.device)
    _patch_env_step_tracker(env, tracker)

    runner = RslOnPolicyRunner(env, agent_cfg.to_dict(), log_dir=str(out_dir), device=agent_cfg.device)
    _attach_ppo_diag_hooks(runner, tracker=tracker, diag_jsonl=diag_jsonl)

    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    train_sec = round(time.perf_counter() - t0, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

    # Save explicit final checkpoint
    final_ckpt = out_dir / f"model_{args_cli.max_iterations}.pt"
    if not final_ckpt.exists():
        runner.save(str(final_ckpt))

    # Post-training evaluation (deterministic mean vs stochastic Gaussian)
    policy_nn = getattr(runner.alg, "policy", None) or getattr(runner.alg, "actor_critic", None)
    assert policy_nn is not None, "Could not locate policy network on RSL-RL PPO runner.alg"
    policy_nn.eval()
    obs_norm = runner.obs_normalizer

    eval_res = {}
    eval_res["deterministic"] = eval_shadow_policy(
        env=env,
        act_fn=lambda o: policy_nn.act_inference(o),
        obs_normalizer=obs_norm,
        device=agent_cfg.device,
        eval_steps=args_cli.eval_steps,
        label="ppo_det",
    )
    eval_res["stochastic"] = eval_shadow_policy(
        env=env,
        act_fn=lambda o: policy_nn.act(o),
        obs_normalizer=obs_norm,
        device=agent_cfg.device,
        eval_steps=args_cli.eval_steps,
        label="ppo_stoch",
    )

    summary = {
        "algo": "ppo",
        "task": args_cli.task,
        "num_envs": args_cli.num_envs,
        "num_steps_per_env": SHADOW_NUM_STEPS_PER_ENV,
        "max_iterations": args_cli.max_iterations,
        "total_env_steps": int(runner.tot_timesteps),
        "seed": args_cli.seed,
        "clip_actions": SHADOW_CLIP_ACTIONS,
        "clip_param": agent_cfg.algorithm.clip_param,
        "learning_rate": agent_cfg.algorithm.learning_rate,
        "schedule": agent_cfg.algorithm.schedule,
        "train_sec": train_sec,
        "steps_per_sec": round(float(runner.tot_timesteps) / max(train_sec, 1e-6), 1),
        "peak_vram_gb": peak_vram_gb,
        "eval": eval_res,
    }
    (out_dir / "track8_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[Track 8 | PPO] Done! train={train_sec}s ({summary['steps_per_sec']:.0f} sps) | "
        f"VRAM={peak_vram_gb} GB | det_succ={eval_res['deterministic']['consecutive_successes']:.2f}"
    )
    env.close()


def run_fpo(out_dir: Path, diag_jsonl: Path):
    from isaaclab_fpo import FpoRslRlVecEnvWrapper
    from isaaclab_fpo.runners import OnPolicyRunner as FpoOnPolicyRunner

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    agent_cfg = build_shadow_fpo_cfg(
        seed=args_cli.seed,
        max_iterations=args_cli.max_iterations,
        trust_region_mode=args_cli.trust_region_mode,
        clip_param=args_cli.clip_param,
        learning_rate=args_cli.learning_rate,
        schedule=args_cli.schedule,
        desired_kl=args_cli.desired_kl,
        num_learning_epochs=args_cli.num_learning_epochs,
        num_mini_batches=args_cli.num_mini_batches,
        n_samples_per_action=args_cli.n_samples_per_action,
        sampling_steps=args_cli.sampling_steps,
        cfm_loss_reduction=args_cli.cfm_loss_reduction,
        action_perturb_std=args_cli.action_perturb_std,
        ema_decay=args_cli.ema_decay,
        ema_warmup_steps=args_cli.ema_warmup_steps,
        save_interval=args_cli.save_interval,
    )
    if args_cli.device is not None:
        agent_cfg.device = args_cli.device

    print(
        f"[Track 8 | FPO++] task={args_cli.task} | num_envs={args_cli.num_envs} | "
        f"iters={args_cli.max_iterations} | seed={args_cli.seed} | mode={args_cli.trust_region_mode} | "
        f"clip={args_cli.clip_param} | lr={args_cli.learning_rate} ({args_cli.schedule}) | "
        f"cfm={args_cli.cfm_loss_type}({args_cli.cfm_loss_reduction}) | K={args_cli.sampling_steps} | out={out_dir}"
    )

    raw_env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    if isinstance(raw_env.unwrapped, DirectMARLEnv):
        raw_env = multi_agent_to_single_agent(raw_env)
    env = FpoRslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)

    tracker = ShadowEpisodeTracker(num_envs=env.num_envs, device=agent_cfg.device)
    _patch_env_step_tracker(env, tracker)

    runner = FpoOnPolicyRunner(env, agent_cfg, log_dir=str(out_dir), device=agent_cfg.device)
    if args_cli.cfm_loss_type == "modified_huber":
        _enable_modified_huber_on_policy(runner.alg.policy, delta=args_cli.huber_delta)
        print(f"[Track 8 | FPO++] Enabled Modified Huber CFM loss (delta={args_cli.huber_delta})")

    _attach_fpo_diag_hooks(runner, tracker=tracker, diag_jsonl=diag_jsonl, diag_every=args_cli.diag_every)

    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    train_sec = round(time.perf_counter() - t0, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

    final_ckpt = out_dir / f"model_{args_cli.max_iterations}.pt"
    if not final_ckpt.exists():
        runner.save(str(final_ckpt))

    # Post-training evaluation: raw actor (zero & random) + EMA actor if active
    runner.eval_mode()
    policy = runner.alg.policy
    obs_norm = runner.obs_normalizer

    eval_res = {}
    eval_res["zero"] = eval_shadow_policy(
        env=env,
        act_fn=lambda o: policy.act_inference(o, eval_mode="zero"),
        obs_normalizer=obs_norm,
        device=agent_cfg.device,
        eval_steps=args_cli.eval_steps,
        label="fpo_zero",
    )
    eval_res["random"] = eval_shadow_policy(
        env=env,
        act_fn=lambda o: policy.act_inference(o, eval_mode="random"),
        obs_normalizer=obs_norm,
        device=agent_cfg.device,
        eval_steps=args_cli.eval_steps,
        label="fpo_random",
    )

    if runner.alg.ema is not None and runner.alg.update_counter > runner.alg.ema_warmup_steps:
        runner.alg.ema.store(policy.actor)
        runner.alg.ema.copy_to(policy.actor)
        try:
            eval_res["ema_zero"] = eval_shadow_policy(
                env=env,
                act_fn=lambda o: policy.act_inference(o, eval_mode="zero"),
                obs_normalizer=obs_norm,
                device=agent_cfg.device,
                eval_steps=args_cli.eval_steps,
                label="fpo_ema_zero",
            )
            eval_res["ema_random"] = eval_shadow_policy(
                env=env,
                act_fn=lambda o: policy.act_inference(o, eval_mode="random"),
                obs_normalizer=obs_norm,
                device=agent_cfg.device,
                eval_steps=args_cli.eval_steps,
                label="fpo_ema_rand",
            )
        finally:
            runner.alg.ema.restore(policy.actor)

    summary = {
        "algo": "fpo",
        "task": args_cli.task,
        "num_envs": args_cli.num_envs,
        "num_steps_per_env": SHADOW_NUM_STEPS_PER_ENV,
        "max_iterations": args_cli.max_iterations,
        "total_env_steps": int(runner.tot_timesteps),
        "seed": args_cli.seed,
        "clip_actions": SHADOW_CLIP_ACTIONS,
        "trust_region_mode": args_cli.trust_region_mode,
        "clip_param": args_cli.clip_param,
        "learning_rate": args_cli.learning_rate,
        "schedule": args_cli.schedule,
        "sampling_steps": args_cli.sampling_steps,
        "n_samples_per_action": args_cli.n_samples_per_action,
        "num_learning_epochs": args_cli.num_learning_epochs,
        "cfm_loss_type": args_cli.cfm_loss_type,
        "cfm_loss_reduction": args_cli.cfm_loss_reduction,
        "train_sec": train_sec,
        "steps_per_sec": round(float(runner.tot_timesteps) / max(train_sec, 1e-6), 1),
        "peak_vram_gb": peak_vram_gb,
        "eval": eval_res,
    }
    (out_dir / "track8_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[Track 8 | FPO++] Done! train={train_sec}s ({summary['steps_per_sec']:.0f} sps) | "
        f"VRAM={peak_vram_gb} GB | zero_succ={eval_res['zero']['consecutive_successes']:.2f} | "
        f"rand_succ={eval_res['random']['consecutive_successes']:.2f}"
    )
    env.close()


def main():
    out_dir = Path(args_cli.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    diag_jsonl = out_dir / "track8_diag.jsonl"
    diag_jsonl.write_text("", encoding="utf-8")

    if args_cli.algo == "ppo":
        run_ppo(out_dir, diag_jsonl)
    else:
        run_fpo(out_dir, diag_jsonl)


if __name__ == "__main__":
    main()
    simulation_app.close()
