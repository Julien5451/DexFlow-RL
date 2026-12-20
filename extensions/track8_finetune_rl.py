#!/usr/bin/env python3
"""
Track 8 — Stage 2 (Part B.3): Online RL Fine-Tuning from Pretrained Multimodal BC
  - Run B3  (`--algo ppo`)                            : Gaussian BC -> Native RSL-RL PPO
  - Run B4  (`--algo fpo --trust_region_mode ppo  --clip_param 0.01 --cfm_loss_type modified_huber`)
  - Run B5a (`--algo fpo --trust_region_mode aspo --clip_param 0.01 --cfm_loss_type modified_huber`)
  - Run B5b (`--algo fpo --trust_region_mode aspo --clip_param 0.05 --cfm_loss_type modified_huber`)

Safeguards for 100% clean, artifact-free BC->RL measurement:
  1. Loads exact BC `EmpiricalNormalization(157)` statistics so Iter-0 obs match BC 100%.
  2. Runs Iter-0 zero-shot BC evaluation in Isaac Lab before any RL gradient step.
  3. Runs `--critic_warmup_iters` (default 10) with Actor frozen so Critic converges on BC
     rollouts before policy gradients start (eliminating random-critic advantage noise).
  4. Tracks exact `bc_drift_l2 = ||theta_t - theta_BC||_2` and split A+/A- gradient probes
     at every `--diag_every` iteration in `track8_diag.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import viser  # noqa: F401
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Track 8 Part B: BC -> Online RL Fine-Tuning (Shadow Hand)")
parser.add_argument("--algo", type=str, required=True, choices=["ppo", "fpo"])
parser.add_argument("--bc_ckpt", type=str, required=True, help="Path to bc_gaussian.pt or bc_flow.pt")
parser.add_argument("--task", type=str, default="Isaac-Repose-Cube-Shadow-Direct-v0")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--critic_warmup_iters", type=int, default=10)
parser.add_argument("--max_iterations", type=int, default=1000, help="Post-warmup RL fine-tuning iterations")
parser.add_argument("--save_interval", type=int, default=200)
parser.add_argument("--output_dir", type=str, required=True)
parser.add_argument("--diag_every", type=int, default=2)
parser.add_argument("--eval_steps", type=int, default=1200)

# PPO fine-tuning knobs
parser.add_argument("--ppo_lr", type=float, default=1e-4)
parser.add_argument("--ppo_clip_param", type=float, default=0.2)
parser.add_argument("--init_std_floor", type=float, default=0.25, help="Minimum initial Gaussian std for B3 PPO FT")

# FPO++ fine-tuning knobs
parser.add_argument("--trust_region_mode", type=str, default="ppo", choices=["ppo", "aspo", "spo"])
parser.add_argument("--clip_param", type=float, default=0.01)
parser.add_argument("--learning_rate", type=float, default=5e-5)
parser.add_argument("--schedule", type=str, default="fixed", choices=["fixed", "adaptive"])
parser.add_argument("--desired_kl", type=float, default=1e-4)
parser.add_argument("--num_learning_epochs", type=int, default=16)
parser.add_argument("--num_mini_batches", type=int, default=4)
parser.add_argument("--n_samples_per_action", type=int, default=16)
parser.add_argument("--sampling_steps", type=int, default=16)
parser.add_argument("--cfm_loss_reduction", type=str, default="sqrt", choices=["sqrt", "mean", "sum"])
parser.add_argument("--cfm_loss_type", type=str, default="modified_huber", choices=["mse", "modified_huber"])
parser.add_argument("--huber_delta", type=float, default=1.0)
parser.add_argument("--action_perturb_std", type=float, default=0.02)
parser.add_argument("--value_loss_coef", type=float, default=1e-3, help="Scale Shadow Hand high-magnitude v_loss (~2000) to prevent critic dominating shared clip_grad_norm.")
parser.add_argument("--ema_decay", type=float, default=0.95)
parser.add_argument("--ema_warmup_steps", type=int, default=100)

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
    orig_step = vec_env.step

    def tracked_step(actions):
        obs, rew, dones, extras = orig_step(actions)
        tracker.step(rew, dones, extras)
        return obs, rew, dones, extras

    vec_env.step = tracked_step


def _flatten_actor_params(actor_module: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in actor_module.parameters()])


def _compute_split_actor_grads(alg, per_elem_loss: torch.Tensor, adv: torch.Tensor):
    actor_params = [p for p in alg.policy.actor.parameters() if p.requires_grad]
    if not actor_params:
        return 0.0, 0.0, 0.0, 0.0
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


def _enable_modified_huber_on_policy(policy, delta: float):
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


def _load_obs_normalizer(runner, norm_state: dict, device: str):
    state_dev = {k: v.to(device) for k, v in norm_state.items()}
    if hasattr(runner, "obs_normalizer") and hasattr(runner.obs_normalizer, "_mean"):
        runner.obs_normalizer.load_state_dict(state_dev)
    if hasattr(runner, "privileged_obs_normalizer") and hasattr(runner.privileged_obs_normalizer, "_mean"):
        runner.privileged_obs_normalizer.load_state_dict(state_dev)


def run_bc_to_ppo(out_dir: Path, diag_jsonl: Path):
    from rsl_rl.runners import OnPolicyRunner as RslOnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    device = args_cli.device if args_cli.device is not None else "cuda:0"
    bc_blob = torch.load(args_cli.bc_ckpt, map_location="cpu", weights_only=False)
    assert bc_blob["type"] == "gaussian_bc", f"Expected gaussian_bc ckpt, got {bc_blob.get('type')}"

    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed
    raw_env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    if isinstance(raw_env.unwrapped, DirectMARLEnv):
        raw_env = multi_agent_to_single_agent(raw_env)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=SHADOW_CLIP_ACTIONS)

    tracker = ShadowEpisodeTracker(num_envs=env.num_envs, device=device)
    _patch_env_step_tracker(env, tracker)

    agent_cfg = ShadowHandPPORunnerCfg()
    agent_cfg.seed = args_cli.seed
    agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.save_interval = args_cli.save_interval
    agent_cfg.clip_actions = SHADOW_CLIP_ACTIONS
    agent_cfg.num_steps_per_env = SHADOW_NUM_STEPS_PER_ENV
    agent_cfg.algorithm.learning_rate = args_cli.ppo_lr
    agent_cfg.algorithm.clip_param = args_cli.ppo_clip_param
    agent_cfg.logger = "tensorboard"
    agent_cfg.device = device

    runner = RslOnPolicyRunner(env, agent_cfg.to_dict(), log_dir=str(out_dir), device=device)
    policy_nn = getattr(runner.alg, "policy", None) or getattr(runner.alg, "actor_critic", None)
    assert policy_nn is not None

    # Hot-start actor + std + exact BC obs_normalizer
    policy_nn.actor.load_state_dict(bc_blob["actor_state_dict"], strict=True)
    with torch.no_grad():
        bc_std = bc_blob["std"].to(device).clamp(min=args_cli.init_std_floor)
        if hasattr(policy_nn, "std"):
            policy_nn.std.data.copy_(bc_std)
        elif hasattr(policy_nn, "log_std"):
            policy_nn.log_std.data.copy_(torch.log(bc_std))
    _load_obs_normalizer(runner, bc_blob["obs_normalizer_state_dict"], device)

    theta_bc = _flatten_actor_params(policy_nn.actor).clone()

    # Iter-0 Zero-Shot BC Eval (before any RL update)
    policy_nn.eval()
    iter0_eval = {
        "deterministic": eval_shadow_policy(
            env, lambda o: policy_nn.act_inference(o), runner.obs_normalizer, device,
            eval_steps=args_cli.eval_steps, label="b1_bc_det",
        ),
        "stochastic": eval_shadow_policy(
            env, lambda o: policy_nn.act(o), runner.obs_normalizer, device,
            eval_steps=args_cli.eval_steps, label="b1_bc_stoch",
        ),
    }
    # Clear tracker so Iter-0 eval episodes never contaminate online RL stats
    tracker.reset()

    # Single-pass learn() with seamless Critic-Only Warmup -> Finetune transition
    # (Avoids closing SummaryWriter or repeating iteration indices across two learn() calls)
    warmup_iters = int(args_cli.critic_warmup_iters)
    phase_state = {"phase": "warmup" if warmup_iters > 0 else "finetune", "raw_updates": 0}
    latest_loss = {}
    orig_update = runner.alg.update
    orig_log = runner.log
    t_start = time.perf_counter()

    def _set_ppo_actor_grad(enabled: bool):
        for p in policy_nn.actor.parameters():
            p.requires_grad_(enabled)
        for attr in ("std", "log_std"):
            if hasattr(policy_nn, attr) and isinstance(getattr(policy_nn, attr), torch.nn.Parameter):
                getattr(policy_nn, attr).requires_grad_(enabled)

    def wrapped_update(*a, **kw):
        phase_state["raw_updates"] += 1
        cur_u = phase_state["raw_updates"]
        out = orig_update(*a, **kw)
        d = {}
        if isinstance(out, dict):
            d["value_loss"] = round(float(out.get("value_function", out.get("value_loss", 0.0))), 6)
            d["surrogate_loss"] = round(float(out.get("surrogate", out.get("surrogate_loss", 0.0))), 6)
            d["entropy"] = round(float(out.get("entropy", 0.0)), 6)
        elif isinstance(out, (tuple, list)) and len(out) >= 2:
            d["value_loss"] = round(float(out[0]), 6)
            d["surrogate_loss"] = round(float(out[1]), 6)
        d["learning_rate"] = float(getattr(runner.alg, "learning_rate", 0.0))
        d["bc_drift_l2"] = round(float((_flatten_actor_params(policy_nn.actor) - theta_bc).norm(2).item()), 4)
        if hasattr(policy_nn, "action_std"):
            try:
                d["action_std_mean"] = round(float(policy_nn.action_std.mean().item()), 5)
            except Exception:
                pass
        latest_loss.clear()
        latest_loss.update(d)

        # Transition cleanly from warmup -> finetune right after the last warmup update
        if warmup_iters > 0 and cur_u == warmup_iters:
            _set_ppo_actor_grad(True)
            runner.alg.learning_rate = args_cli.ppo_lr
            for pg in runner.alg.optimizer.param_groups:
                pg["lr"] = args_cli.ppo_lr
            tracker.reset()
            phase_state["phase_next"] = "finetune"
            print(
                f"[Track 8 | BC->PPO] Critic warmup ({warmup_iters} iters) complete! "
                f"Unfroze Actor, reset lr={args_cli.ppo_lr}, cleared episode tracker."
            )
        return out

    def wrapped_log(locs: dict, width: int = 80, pad: int = 35):
        orig_log(locs, width=width, pad=pad)
        it = int(locs["it"])
        rewbuf = locs.get("rewbuffer", [])
        lenbuf = locs.get("lenbuffer", [])
        ema_succ = float(runner.env.unwrapped.consecutive_successes.mean().item())
        t_sum = tracker.summary()
        rec = {
            "algo": "bc_to_ppo",
            "phase": phase_state["phase"],
            "iteration": it + 1,
            "total_steps": int(runner.tot_timesteps),
            "wall_time_sec": round(time.perf_counter() - t_start, 1),
            "consecutive_successes_ema": round(ema_succ, 4),
            "exact_ep_successes": t_sum["exact_ep_successes"],
            "drop_rate": t_sum["drop_rate"],
            "mean_reward": round(float(np.mean(rewbuf)), 3) if len(rewbuf) > 0 else None,
            "mean_ep_len": round(float(np.mean(lenbuf)), 2) if len(lenbuf) > 0 else None,
            **latest_loss,
        }
        with open(diag_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if phase_state.pop("phase_next", None) == "finetune":
            phase_state["phase"] = "finetune"

    runner.alg.update = wrapped_update
    runner.log = wrapped_log

    # Single-pass training (Critic warmup + Fine-tuning)
    torch.cuda.reset_peak_memory_stats()
    if warmup_iters > 0:
        print(f"[Track 8 | BC->PPO] Starting single-pass training: {warmup_iters} warmup + {args_cli.max_iterations} finetune iters...")
        _set_ppo_actor_grad(False)
    else:
        print(f"[Track 8 | BC->PPO] Fine-tuning for {args_cli.max_iterations} iters (lr={args_cli.ppo_lr})...")
    runner.learn(num_learning_iterations=warmup_iters + args_cli.max_iterations, init_at_random_ep_len=True)
    train_sec = round(time.perf_counter() - t_start, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

    final_ckpt = out_dir / f"model_final.pt"
    runner.save(str(final_ckpt))

    policy_nn.eval()
    final_eval = {
        "deterministic": eval_shadow_policy(
            env, lambda o: policy_nn.act_inference(o), runner.obs_normalizer, device,
            eval_steps=args_cli.eval_steps, label="b3_ppo_det",
        ),
        "stochastic": eval_shadow_policy(
            env, lambda o: policy_nn.act(o), runner.obs_normalizer, device,
            eval_steps=args_cli.eval_steps, label="b3_ppo_stoch",
        ),
    }

    summary = {
        "algo": "bc_to_ppo",
        "bc_ckpt": str(args_cli.bc_ckpt),
        "critic_warmup_iters": args_cli.critic_warmup_iters,
        "max_iterations": args_cli.max_iterations,
        "total_env_steps": int(runner.tot_timesteps),
        "seed": args_cli.seed,
        "ppo_lr": args_cli.ppo_lr,
        "ppo_clip_param": args_cli.ppo_clip_param,
        "init_std_floor": args_cli.init_std_floor,
        "final_bc_drift_l2": round(float((_flatten_actor_params(policy_nn.actor) - theta_bc).norm(2).item()), 4),
        "train_sec": train_sec,
        "peak_vram_gb": peak_vram_gb,
        "iter0_bc_eval": iter0_eval,
        "eval": final_eval,
    }
    (out_dir / "track8_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    env.close()


def run_bc_to_fpo(out_dir: Path, diag_jsonl: Path):
    from isaaclab_fpo import FpoRslRlVecEnvWrapper
    from isaaclab_fpo.algorithms.fpo import clamp_ste
    from isaaclab_fpo.runners import OnPolicyRunner as FpoOnPolicyRunner

    device = args_cli.device if args_cli.device is not None else "cuda:0"
    bc_blob = torch.load(args_cli.bc_ckpt, map_location="cpu", weights_only=False)
    assert bc_blob["type"] == "flow_bc", f"Expected flow_bc ckpt, got {bc_blob.get('type')}"

    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed
    raw_env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    if isinstance(raw_env.unwrapped, DirectMARLEnv):
        raw_env = multi_agent_to_single_agent(raw_env)
    env = FpoRslRlVecEnvWrapper(raw_env, clip_actions=SHADOW_CLIP_ACTIONS)

    tracker = ShadowEpisodeTracker(num_envs=env.num_envs, device=device)
    _patch_env_step_tracker(env, tracker)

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
        value_loss_coef=args_cli.value_loss_coef,
        ema_decay=args_cli.ema_decay,
        ema_warmup_steps=args_cli.ema_warmup_steps,
        save_interval=args_cli.save_interval,
    )
    agent_cfg.device = device

    runner = FpoOnPolicyRunner(env, agent_cfg, log_dir=str(out_dir), device=device)
    if args_cli.cfm_loss_type == "modified_huber":
        _enable_modified_huber_on_policy(runner.alg.policy, delta=args_cli.huber_delta)

    # Hot-start Flow Actor (EMA weights from B2) + exact BC obs_normalizer
    runner.alg.policy.actor.load_state_dict(bc_blob["actor_state_dict"], strict=True)
    _load_obs_normalizer(runner, bc_blob["obs_normalizer_state_dict"], device)
    if runner.alg.ema is not None:
        runner.alg.ema.reset_to_current()

    theta_bc = _flatten_actor_params(runner.alg.policy.actor).clone()

    # Iter-0 Zero-Shot BC Eval (before any RL update)
    runner.eval_mode()
    policy = runner.alg.policy
    iter0_eval = {
        "zero": eval_shadow_policy(
            env, lambda o: policy.act_inference(o, eval_mode="zero"), runner.obs_normalizer, device,
            eval_steps=args_cli.eval_steps, label="b2_bc_zero",
        ),
        "random": eval_shadow_policy(
            env, lambda o: policy.act_inference(o, eval_mode="random"), runner.obs_normalizer, device,
            eval_steps=args_cli.eval_steps, label="b2_bc_rand",
        ),
    }
    # Clear tracker so Iter-0 eval episodes never contaminate warmup/finetune metrics
    tracker.reset()

    # Single-pass learn() with seamless Critic-Only Warmup -> Finetune transition
    # AND post-update diagnostic probing (snapshot mb before orig_update, evaluate AFTER
    # orig_update so theta != theta_old and ratio/clip/SPO pullback reflect true multi-epoch drift!)
    warmup_iters = int(args_cli.critic_warmup_iters)
    phase_state = {"phase": "warmup" if warmup_iters > 0 else "finetune", "raw_updates": 0, "ft_updates": 0}
    latest_diag = {}
    alg = runner.alg
    orig_update = alg.update
    orig_log = runner.log
    t_start = time.perf_counter()

    def wrapped_update(obs_normalizer=None, privileged_obs_normalizer=None):
        phase_state["raw_updates"] += 1
        cur_u = phase_state["raw_updates"]
        is_ft = phase_state["phase"] == "finetune"
        if is_ft:
            phase_state["ft_updates"] += 1
        ft_idx = phase_state["ft_updates"]

        diag = {}
        probe_mb = None
        if is_ft and (ft_idx == 1 or (ft_idx % max(1, args_cli.diag_every) == 0)):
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
            if alg.cfm_loss_clamp_negative_advantages:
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
            per_elem = ppo_l if alg.trust_region_mode == "ppo" else (spo_l if alg.trust_region_mode == "spo" else torch.where(adv_b > 0, ppo_l, spo_l))

            g_pos, g_neg, g_rat, g_cos = _compute_split_actor_grads(alg, per_elem, adv_b)
            with torch.no_grad():
                pm = (adv_b > 0).expand_as(ratio)
                nm = ~pm
                r_pos, r_neg = ratio[pm], ratio[nm]
                neg_below = float((r_neg < 1.0 - eps).float().mean().item()) if r_neg.numel() else 0.0
                diag = {
                    "diag/pos_adv_frac": round(float(pm.float().mean().item()), 4),
                    "diag/pos_ratio_mean": round(float(r_pos.mean().item()), 5) if r_pos.numel() else 1.0,
                    "diag/neg_ratio_mean": round(float(r_neg.mean().item()), 5) if r_neg.numel() else 1.0,
                    "diag/pos_clip_frac": round(float((r_pos > 1.0 + eps).float().mean().item()), 4) if r_pos.numel() else 0.0,
                    "diag/neg_clip_frac": round(neg_below, 4),
                    "diag/neg_spo_pullback_frac": round(neg_below if alg.trust_region_mode in ("aspo", "spo") else 0.0, 4),
                    "diag/log_ratio_std": round(float(log_r.std().item()), 5),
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
        diag["bc_drift_l2"] = round(float((_flatten_actor_params(alg.policy.actor) - theta_bc).norm(2).item()), 4)
        diag["diag/mean_grad_norm_before_clip"] = round(float(m.get("mean_grad_norm_before_clip", 0.0)), 5)
        latest_diag.clear()
        latest_diag.update(diag)

        # Clean transition from warmup -> finetune right after the last warmup update
        if warmup_iters > 0 and cur_u == warmup_iters:
            for p in alg.policy.actor.parameters():
                p.requires_grad_(True)
            alg.learning_rate = args_cli.learning_rate
            for pg in alg.optimizer.param_groups:
                pg["lr"] = args_cli.learning_rate
            if alg.ema is not None:
                alg.ema.reset_to_current()
            alg.update_counter = 0
            alg.tot_timesteps = 0
            tracker.reset()
            phase_state["phase_next"] = "finetune"
            print(
                f"[Track 8 | BC->FPO] Critic warmup ({warmup_iters} iters) complete! "
                f"Unfroze Actor, reset lr={args_cli.learning_rate}, EMA & tot_timesteps=0, cleared tracker."
            )
        return loss_dict

    def wrapped_log(locs: dict, width: int = 80, pad: int = 35):
        orig_log(locs, width=width, pad=pad)
        it = int(locs["it"])
        rewbuf = locs.get("rewbuffer", [])
        lenbuf = locs.get("lenbuffer", [])
        ema_succ = float(runner.env.unwrapped.consecutive_successes.mean().item())
        t_sum = tracker.summary()
        rec = {
            "algo": f"bc_to_fpo_{args_cli.trust_region_mode}",
            "phase": phase_state["phase"],
            "iteration": it + 1,
            "total_steps": int(runner.tot_timesteps),
            "wall_time_sec": round(time.perf_counter() - t_start, 1),
            "consecutive_successes_ema": round(ema_succ, 4),
            "exact_ep_successes": t_sum["exact_ep_successes"],
            "drop_rate": t_sum["drop_rate"],
            "mean_reward": round(float(np.mean(rewbuf)), 3) if len(rewbuf) > 0 else None,
            "mean_ep_len": round(float(np.mean(lenbuf)), 2) if len(lenbuf) > 0 else None,
            **latest_diag,
        }
        with open(diag_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if phase_state.pop("phase_next", None) == "finetune":
            phase_state["phase"] = "finetune"

    alg.update = wrapped_update
    runner.log = wrapped_log

    # Single-pass training (Critic warmup + Fine-tuning)
    torch.cuda.reset_peak_memory_stats()
    if warmup_iters > 0:
        print(
            f"[Track 8 | BC->FPO] Starting single-pass training: {warmup_iters} warmup + {args_cli.max_iterations} finetune iters | "
            f"mode={args_cli.trust_region_mode} | clip={args_cli.clip_param} | cfm={args_cli.cfm_loss_type} | lr={args_cli.learning_rate}"
        )
        for p in alg.policy.actor.parameters():
            p.requires_grad_(False)
    else:
        print(
            f"[Track 8 | BC->FPO] Fine-tuning for {args_cli.max_iterations} iters | "
            f"mode={args_cli.trust_region_mode} | clip={args_cli.clip_param} | "
            f"cfm={args_cli.cfm_loss_type} | lr={args_cli.learning_rate}"
        )
    runner.learn(num_learning_iterations=warmup_iters + args_cli.max_iterations, init_at_random_ep_len=True)
    train_sec = round(time.perf_counter() - t_start, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

    final_ckpt = out_dir / "model_final.pt"
    runner.save(str(final_ckpt))

    runner.eval_mode()
    final_eval = {
        "zero": eval_shadow_policy(
            env, lambda o: policy.act_inference(o, eval_mode="zero"), runner.obs_normalizer, device,
            eval_steps=args_cli.eval_steps, label="ft_fpo_zero",
        ),
        "random": eval_shadow_policy(
            env, lambda o: policy.act_inference(o, eval_mode="random"), runner.obs_normalizer, device,
            eval_steps=args_cli.eval_steps, label="ft_fpo_rand",
        ),
    }
    if alg.ema is not None and alg.update_counter > alg.ema_warmup_steps:
        alg.ema.store(policy.actor)
        alg.ema.copy_to(policy.actor)
        try:
            final_eval["ema_zero"] = eval_shadow_policy(
                env, lambda o: policy.act_inference(o, eval_mode="zero"), runner.obs_normalizer, device,
                eval_steps=args_cli.eval_steps, label="ft_ema_zero",
            )
            final_eval["ema_random"] = eval_shadow_policy(
                env, lambda o: policy.act_inference(o, eval_mode="random"), runner.obs_normalizer, device,
                eval_steps=args_cli.eval_steps, label="ft_ema_rand",
            )
        finally:
            alg.ema.restore(policy.actor)

    summary = {
        "algo": f"bc_to_fpo_{args_cli.trust_region_mode}",
        "bc_ckpt": str(args_cli.bc_ckpt),
        "critic_warmup_iters": args_cli.critic_warmup_iters,
        "max_iterations": args_cli.max_iterations,
        "total_env_steps": int(runner.tot_timesteps),
        "seed": args_cli.seed,
        "trust_region_mode": args_cli.trust_region_mode,
        "clip_param": args_cli.clip_param,
        "learning_rate": args_cli.learning_rate,
        "cfm_loss_type": args_cli.cfm_loss_type,
        "cfm_loss_reduction": args_cli.cfm_loss_reduction,
        "final_bc_drift_l2": round(float((_flatten_actor_params(policy.actor) - theta_bc).norm(2).item()), 4),
        "train_sec": train_sec,
        "peak_vram_gb": peak_vram_gb,
        "iter0_bc_eval": iter0_eval,
        "eval": final_eval,
    }
    (out_dir / "track8_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    env.close()


def main():
    out_dir = Path(args_cli.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    diag_jsonl = out_dir / "track8_diag.jsonl"
    diag_jsonl.write_text("", encoding="utf-8")

    if args_cli.algo == "ppo":
        run_bc_to_ppo(out_dir, diag_jsonl)
    else:
        run_bc_to_fpo(out_dir, diag_jsonl)


if __name__ == "__main__":
    main()
    simulation_app.close()
