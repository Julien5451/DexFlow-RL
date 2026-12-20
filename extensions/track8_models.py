#!/usr/bin/env python3
"""
Track 8 Shared Models, Config Builders, and Unified Shadow Hand Evaluator.

Keeps upstream `fpo-control/` 100% unmodified:
  - Builds symmetric Shadow Hand FPO++ configs matching official ShadowHandPPORunnerCfg
    ([512, 512, 256, 128] ELU, num_steps_per_env=16, clip_actions=1.0, empirical_normalization=True).
  - Provides `Track8FlowActorCritic` subclassing `isaaclab_fpo.modules.ActorCritic` to optionally
    enable Modified Huber CFM loss (Proposition 1 / manipulation_experiments) alongside MSE.
  - Provides `ShadowEpisodeTracker` & `eval_shadow_policy()` for 100%-exact episode-level
    consecutive_successes, drop_rate, mean_reward, mean_ep_len, and action_jerk across both
    native RSL-RL Gaussian PPO and FPO++ (zero / random / EMA).
"""

from __future__ import annotations

import copy
import time
from collections import deque
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from isaaclab_fpo.modules.actor_critic import ActorCritic as FpoActorCritic
from isaaclab_fpo.rl_cfg import (
    FpoRslRlOnPolicyRunnerCfg,
    FpoRslRlPpoActorCriticCfg,
    FpoRslRlPpoAlgorithmCfg,
)


SHADOW_TASK_ID = "Isaac-Repose-Cube-Shadow-Direct-v0"
SHADOW_HIDDEN_DIMS = [512, 512, 256, 128]
SHADOW_CLIP_ACTIONS = 1.0
SHADOW_NUM_STEPS_PER_ENV = 16


class Track8FlowActorCritic(FpoActorCritic):
    """Non-invasive subclass of isaaclab_fpo ActorCritic adding Modified Huber CFM loss option."""

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        cfg: FpoRslRlPpoActorCriticCfg,
        cfm_loss_type: str = "mse",
        huber_delta: float = 1.0,
    ):
        super().__init__(num_actor_obs, num_critic_obs, num_actions, cfg)
        self.cfm_loss_type = cfm_loss_type
        self.huber_delta = float(huber_delta)

    def _compute_squared_error(
        self, predictions: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        if self.cfm_loss_type == "modified_huber":
            # Exact smooth_l1 / Modified Huber per element:
            # 0.5 * e^2 / delta for |e| < delta, else |e| - 0.5 * delta
            # Multiply by 2*delta so near e=0 it equals e^2 (exact scale parity with MSE!)
            elem = (
                2.0
                * self.huber_delta
                * F.smooth_l1_loss(
                    predictions, targets, reduction="none", beta=self.huber_delta
                )
            )
        elif self.cfm_loss_type == "mse":
            elem = (predictions - targets) ** 2
        else:
            raise ValueError(f"Unknown cfm_loss_type: {self.cfm_loss_type}")

        if self.cfm_loss_reduction == "mean":
            return torch.mean(elem, dim=-1)
        elif self.cfm_loss_reduction == "sum":
            return torch.sum(elem, dim=-1)
        else:  # "sqrt" (variance-preserving default in isaaclab_fpo)
            return torch.sum(elem, dim=-1) / (elem.shape[-1] ** 0.5)


def build_shadow_fpo_cfg(
    seed: int = 0,
    max_iterations: int = 2500,
    trust_region_mode: str = "aspo",
    clip_param: float = 0.05,
    learning_rate: float = 1e-4,
    schedule: str = "fixed",
    desired_kl: float = 1e-4,
    num_learning_epochs: int = 16,
    num_mini_batches: int = 4,
    n_samples_per_action: int = 16,
    sampling_steps: int = 16,
    cfm_loss_reduction: str = "sqrt",
    action_perturb_std: float = 0.02,
    value_loss_coef: float = 1.0,
    ema_decay: float = 0.95,
    ema_warmup_steps: int = 500,
    save_interval: int = 250,
    experiment_name: str = "track8_shadow_fpo",
    run_name: str = "",
) -> FpoRslRlOnPolicyRunnerCfg:
    """Build a strictly fair Shadow Hand FPO++ config aligned with ShadowHandPPORunnerCfg."""
    policy_cfg = FpoRslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=list(SHADOW_HIDDEN_DIMS),
        critic_hidden_dims=list(SHADOW_HIDDEN_DIMS),
        activation="elu",
        actor_scale=1.0,
        actor_mlp_output_scale=1.0,
        timestep_embed_dim=8,
        sampling_steps=sampling_steps,
        cfm_loss_reduction=cfm_loss_reduction,
        action_perturb_std=action_perturb_std,
    )
    alg_cfg = FpoRslRlPpoAlgorithmCfg(
        num_learning_epochs=num_learning_epochs,
        num_mini_batches=num_mini_batches,
        learning_rate=learning_rate,
        weight_decay=1e-4,
        schedule=schedule,
        gamma=0.99,
        lam=0.95,
        desired_kl=desired_kl,
        max_grad_norm=1.0,
        value_loss_coef=value_loss_coef,
        use_clipped_value_loss=False,
        clip_param=clip_param,
        trust_region_mode=trust_region_mode,
        normalize_advantage=True,
        normalize_advantage_per_mini_batch=False,
        advantage_clamp=(100.0, 100.0),
        n_samples_per_action=n_samples_per_action,
        cfm_diff_clamp_max=10.0,
        cfm_loss_clamp=20.0,
        cfm_loss_clamp_negative_advantages=True,
        cfm_loss_clamp_negative_advantages_max=20.0,
        ema_decay=ema_decay,
        ema_warmup_steps=ema_warmup_steps,
    )
    return FpoRslRlOnPolicyRunnerCfg(
        seed=seed,
        device="cuda:0",
        num_steps_per_env=SHADOW_NUM_STEPS_PER_ENV,
        max_iterations=max_iterations,
        empirical_normalization=True,
        policy=policy_cfg,
        algorithm=alg_cfg,
        clip_actions=SHADOW_CLIP_ACTIONS,
        save_interval=save_interval,
        experiment_name=experiment_name,
        run_name=run_name,
        logger="tensorboard",
        enable_post_training_eval=False,
    )


class ShadowEpisodeTracker:
    """Tracks exact per-episode consecutive successes and drop rate during online training."""

    def __init__(self, num_envs: int, device: torch.device | str, window: int = 2000):
        self.num_envs = num_envs
        self.device = device
        self.cur_succ = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.ep_succ_buf: deque[float] = deque(maxlen=window)
        self.ep_drop_buf: deque[float] = deque(maxlen=window)
        self.total_completed = 0

    def reset(self):
        self.cur_succ.zero_()
        self.ep_succ_buf.clear()
        self.ep_drop_buf.clear()
        self.total_completed = 0

    def step(self, rewards: torch.Tensor, dones: torch.Tensor, extras: dict):
        # In InHandManipulationEnv, reach_goal_bonus=250 while dense step reward <= 10.
        hits = (rewards > 100.0).float()
        self.cur_succ += hits
        done_ids = (dones > 0).nonzero(as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            time_outs = extras.get("time_outs", None)
            if time_outs is not None:
                is_drop = (~time_outs[done_ids].bool()).float()
            else:
                is_drop = torch.zeros_like(done_ids, dtype=torch.float32)
            succ_vals = self.cur_succ[done_ids].detach().cpu().tolist()
            drop_vals = is_drop.detach().cpu().tolist()
            self.ep_succ_buf.extend(succ_vals)
            self.ep_drop_buf.extend(drop_vals)
            self.total_completed += len(succ_vals)
            self.cur_succ[done_ids] = 0.0

    def summary(self) -> dict:
        if not self.ep_succ_buf:
            return {
                "exact_ep_successes": 0.0,
                "drop_rate": 0.0,
                "completed_episodes_total": self.total_completed,
            }
        return {
            "exact_ep_successes": round(float(np.mean(self.ep_succ_buf)), 4),
            "drop_rate": round(float(np.mean(self.ep_drop_buf)), 4),
            "completed_episodes_total": int(self.total_completed),
        }


@torch.no_grad()
def eval_shadow_policy(
    env,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
    obs_normalizer: torch.nn.Module,
    device: torch.device | str,
    eval_steps: int = 1200,
    label: str = "eval",
) -> dict:
    """
    Evaluate any Shadow Hand policy for `eval_steps` on the vectorized GPU env.
    Resets all envs cleanly first so completed episodes are uncontaminated.
    Reports exact per-episode consecutive_successes, env EMA consecutive_successes,
    drop_rate, mean_reward, mean_ep_len, and action_jerk.
    """
    t0 = time.perf_counter()
    if hasattr(obs_normalizer, "eval"):
        obs_normalizer.eval()

    # De-inference any env buffers left as InferenceMode tensors by rsl_rl PPO rollouts
    unwrapped = env.unwrapped
    for _attr in (
        "reset_goal_buf",
        "successes",
        "consecutive_successes",
        "reset_buf",
        "episode_length_buf",
        "goal_rot",
        "actions",
        "prev_targets",
        "cur_targets",
        "hand_dof_targets",
    ):
        if hasattr(unwrapped, _attr):
            _t = getattr(unwrapped, _attr)
            if isinstance(_t, torch.Tensor) and _t.is_inference():
                setattr(unwrapped, _attr, _t.clone())

    # Reset all environments cleanly
    obs, _ = env.reset()
    obs = obs.to(device)
    if hasattr(unwrapped, "consecutive_successes"):
        unwrapped.consecutive_successes.zero_()

    num_envs = env.num_envs
    cur_rew = torch.zeros(num_envs, device=device)
    cur_len = torch.zeros(num_envs, device=device)
    cur_succ = torch.zeros(num_envs, device=device)
    prev_act = None

    done_rews: list[float] = []
    done_lens: list[float] = []
    done_succs: list[float] = []
    done_drops: list[float] = []
    jerk_sum = 0.0
    jerk_count = 0

    for _ in range(eval_steps):
        obs_n = obs_normalizer(obs)
        act = act_fn(obs_n)
        if SHADOW_CLIP_ACTIONS is not None:
            act_clipped = torch.clamp(act, -SHADOW_CLIP_ACTIONS, SHADOW_CLIP_ACTIONS)
        else:
            act_clipped = act

        if prev_act is not None:
            jerk_sum += float(torch.norm(act_clipped - prev_act, dim=-1).mean().item())
            jerk_count += 1
        prev_act = act_clipped.clone()

        obs, rews, dones, extras = env.step(act_clipped.to(env.device))
        obs = obs.to(device)
        rews = rews.to(device)
        dones = dones.to(device)

        cur_rew += rews
        cur_len += 1.0
        cur_succ += (rews > 100.0).float()

        d_ids = (dones > 0).nonzero(as_tuple=False).squeeze(-1)
        if d_ids.numel() > 0:
            time_outs = extras.get("time_outs", None)
            if time_outs is not None:
                is_drop = (~time_outs[d_ids].bool()).float()
            else:
                is_drop = torch.zeros(d_ids.numel(), device=device)
            done_rews.extend(cur_rew[d_ids].cpu().tolist())
            done_lens.extend(cur_len[d_ids].cpu().tolist())
            done_succs.extend(cur_succ[d_ids].cpu().tolist())
            done_drops.extend(is_drop.cpu().tolist())
            cur_rew[d_ids] = 0.0
            cur_len[d_ids] = 0.0
            cur_succ[d_ids] = 0.0

    # Fallback if episodes never terminated (unlikely over 1200 steps since max_len=600)
    vals_r = done_rews if len(done_rews) >= 16 else cur_rew.cpu().tolist()
    vals_l = done_lens if len(done_lens) >= 16 else cur_len.cpu().tolist()
    vals_s = done_succs if len(done_succs) >= 16 else cur_succ.cpu().tolist()
    drop_rate = float(np.mean(done_drops)) if len(done_drops) > 0 else 0.0
    env_ema_succ = (
        float(unwrapped.consecutive_successes.mean().item())
        if hasattr(unwrapped, "consecutive_successes")
        else float(np.mean(vals_s))
    )

    res = {
        "completed_episodes": int(len(done_rews)),
        "consecutive_successes": round(float(np.mean(vals_s)), 4),
        "consecutive_successes_std": round(float(np.std(vals_s)), 4),
        "consecutive_successes_ema": round(env_ema_succ, 4),
        "drop_rate": round(drop_rate, 4),
        "mean_reward": round(float(np.mean(vals_r)), 3),
        "std_reward": round(float(np.std(vals_r)), 3),
        "mean_ep_len": round(float(np.mean(vals_l)), 2),
        "action_jerk": round(jerk_sum / max(jerk_count, 1), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(
        f"[Track 8 Eval | {label:>12s}] cons_succ={res['consecutive_successes']:.2f} +/- {res['consecutive_successes_std']:.2f} "
        f"(ema={res['consecutive_successes_ema']:.2f}) | drop={100*res['drop_rate']:.1f}% | "
        f"rew={res['mean_reward']:.1f} | len={res['mean_ep_len']:.1f} | jerk={res['action_jerk']:.3f} | eps={res['completed_episodes']}"
    )
    return res
