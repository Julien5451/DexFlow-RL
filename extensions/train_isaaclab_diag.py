#!/usr/bin/env python3
"""
Phase G — Track 6.2 & 6.3: Non-Invasive Isaac Lab FPO++ Trainer with Split ASPO/PPO
Gradient & Trust-Region Diagnostics (`track6_diag.jsonl`) + Dual-Mode Zero/Random Eval.

Keeps upstream `fpo-control/isaaclab_experiments/` 100% unmodified by instrumenting
`FPO.update()` and `OnPolicyRunner.log()` cleanly at runtime.

Recorded per-iteration diagnostics (aligned with Track 1 `aspo_diag.jsonl`):
  - iteration, total_steps, mean_reward, mean_ep_len, wall_time_sec
  - trust_region_mode, clip_param, learning_rate, kl_mean
  - diag/grad_norm_pos_adv, diag/grad_norm_neg_adv, diag/grad_neg_to_pos_ratio, diag/grad_cos_pos_neg
  - diag/pos_clip_frac, diag/neg_clip_frac, diag/neg_spo_pullback_frac, diag/neg_cfm_clamp_frac
  - diag/pos_ratio_mean, diag/neg_ratio_mean, diag/old_cfm_mean, diag/curr_cfm_mean
  - diag/mean_grad_norm_before_clip, diag/mean_grad_norm_after_clip
  - surrogate_loss, value_loss
"""

import argparse
import ast
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# HACK: import viser BEFORE Isaac Sim to avoid websockets conflict (same as upstream train.py)
import viser  # noqa: F401
from isaaclab.app import AppLauncher
from isaaclab_fpo import cli_args  # isort: skip

orig_argv = sys.argv.copy()
sys.argv = [arg if not arg.startswith("seed=") else "--" + arg for arg in sys.argv]

parser = argparse.ArgumentParser(description="Track 6 FPO++ Diagnostic Trainer (Isaac Lab)")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--max_iterations", type=int, default=500)
parser.add_argument("--output_dir", type=str, required=True)
parser.add_argument("--diag_every", type=int, default=1, help="Compute split A+/A- gradient probe every N iters.")
parser.add_argument("--eval_steps", type=int, default=500, help="Steps for post-training zero vs random eval.")
cli_args.add_fpo_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --- Post-AppLauncher imports ---
from isaaclab_fpo.patches import apply_isaaclab_patches  # noqa: E402

apply_isaaclab_patches()

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import isaaclab_tasks  # noqa: F401, E402
import whole_body_tracking  # noqa: F401, E402
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402
from isaaclab_fpo import FpoRslRlVecEnvWrapper  # noqa: E402
from isaaclab_fpo.algorithms.fpo import FPO, clamp_ste  # noqa: E402
from isaaclab_fpo.runners import OnPolicyRunner  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _parse_sweep_overrides():
    agent_overrides, env_overrides = {}, {}
    for arg in sys.argv[1:]:
        if "=" not in arg or arg.startswith("-"):
            continue
        key, value_str = arg.split("=", 1)
        try:
            value = ast.literal_eval(value_str)
        except (ValueError, SyntaxError):
            if value_str.lower() == "true":
                value = True
            elif value_str.lower() == "false":
                value = False
            else:
                value = value_str
        if key.startswith("agent."):
            parts = key[len("agent.") :].split(".")
            d = agent_overrides
        elif key.startswith("env."):
            parts = key[len("env.") :].split(".")
            d = env_overrides
        else:
            continue
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = value
    return agent_overrides, env_overrides


def _compute_split_actor_grads(alg: FPO, per_elem_loss: torch.Tensor, adv: torch.Tensor):
    """Compute separate L2 grad norms and cosine similarity of actor grads from A>0 vs A<=0."""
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


def attach_diag_hooks(runner: OnPolicyRunner, diag_jsonl: Path, diag_every: int = 1):
    """Non-invasively wrap alg.update() and runner.log() to emit Track 1-compatible JSONL diagnostics."""
    alg: FPO = runner.alg
    orig_update = alg.update
    orig_log = runner.log
    latest_diag = {}
    t_start = time.perf_counter()

    def wrapped_update(obs_normalizer=None, privileged_obs_normalizer=None):
        # [Audit Fix 6] Snapshot minibatch 0 BEFORE orig_update() clears storage, then evaluate
        # AFTER orig_update() finishes so theta != theta_old and ratio/clip/SPO pullback are real!
        it_idx = alg.update_counter + 1
        diag = {}
        probe_mb = None
        if it_idx == 1 or (it_idx % max(1, diag_every) == 0):
            gen = (
                alg.storage.recurrent_mini_batch_generator(alg.num_mini_batches, 1)
                if alg.policy.is_recurrent
                else alg.storage.mini_batch_generator(alg.num_mini_batches, 1)
            )
            mb = next(gen)
            probe_mb = (
                mb[0].detach().clone(),
                mb[2].detach().clone(),
                mb[4].detach().clone(),
                mb[7].detach().clone(),
                mb[8].detach().clone(),
                mb[9].detach().clone(),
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
        rec = {
            "iteration": it + 1,
            "total_steps": int(runner.tot_timesteps),
            "wall_time_sec": round(time.perf_counter() - t_start, 1),
            "mean_reward": round(float(np.mean(rewbuf)), 4) if len(rewbuf) > 0 else None,
            "mean_ep_len": round(float(np.mean(lenbuf)), 2) if len(lenbuf) > 0 else None,
            **latest_diag,
        }
        with open(diag_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    alg.update = wrapped_update
    runner.log = wrapped_log


@torch.no_grad()
def run_dual_mode_eval(runner: OnPolicyRunner, eval_steps: int = 500):
    """Evaluate trained policy under zero vs random initial noise on the live GPU vectorized env."""
    runner.eval_mode()
    policy = runner.alg.policy
    obs_norm = runner.obs_normalizer
    env = runner.env
    results = {}

    def _eval_modes(prefix: str = ""):
        for mode in ("zero", "random"):
            t0 = time.perf_counter()
            # [Audit Fix 6] Always reset env cleanly so first episode is full-horizon (1000 steps)
            obs, _ = env.reset()
            obs = obs.to(runner.device)
            cur_rew = torch.zeros(env.num_envs, device=runner.device)
            cur_len = torch.zeros(env.num_envs, device=runner.device)
            done_rews, done_lens = [], []

            for _ in range(eval_steps):
                obs_n = obs_norm(obs)
                if mode == "zero":
                    act = policy.act_inference(obs_n, eval_mode="zero")
                else:
                    act = policy.act_inference(obs_n, eval_mode="random")
                obs, rews, dones, _ = env.step(act.to(env.device))
                obs = obs.to(runner.device)
                rews = rews.to(runner.device)
                dones = dones.to(runner.device)
                cur_rew += rews
                cur_len += 1
                d_ids = (dones > 0).nonzero(as_tuple=False).squeeze(-1)
                if d_ids.numel() > 0:
                    done_rews.extend(cur_rew[d_ids].cpu().tolist())
                    done_lens.extend(cur_len[d_ids].cpu().tolist())
                    cur_rew[d_ids] = 0.0
                    cur_len[d_ids] = 0.0

            vals_r = done_rews if len(done_rews) >= 16 else cur_rew.cpu().tolist()
            vals_l = done_lens if len(done_lens) >= 16 else cur_len.cpu().tolist()
            key = f"{prefix}{mode}"
            results[key] = {
                "completed_episodes": len(done_rews),
                "mean_reward": round(float(np.mean(vals_r)), 4),
                "std_reward": round(float(np.std(vals_r)), 4),
                "mean_ep_len": round(float(np.mean(vals_l)), 2),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            }
            print(
                f"[Track 6 Eval | {key:>10s}] mean_reward={results[key]['mean_reward']:.3f} +/- {results[key]['std_reward']:.3f} "
                f"| mean_len={results[key]['mean_ep_len']:.1f} | completed={len(done_rews)}"
            )

    _eval_modes("")
    if runner.alg.ema is not None and runner.alg.tot_timesteps > runner.alg.ema_warmup_steps:
        runner.alg.ema.store(policy.actor)
        runner.alg.ema.copy_to(policy.actor)
        try:
            _eval_modes("ema_")
        finally:
            runner.alg.ema.restore(policy.actor)
    return results


def main():
    out_dir = Path(args_cli.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    diag_jsonl = out_dir / "track6_diag.jsonl"
    diag_jsonl.write_text("", encoding="utf-8")

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    agent_cfg = cli_args.parse_fpo_cfg(args_cli.task, args_cli)

    agent_overrides, env_overrides = _parse_sweep_overrides()
    if agent_overrides:
        agent_cfg.from_dict(agent_overrides)
    if env_overrides:
        env_cfg.from_dict(env_overrides)

    agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.seed = args_cli.seed
    agent_cfg.enable_post_training_eval = False  # We run our own structured dual-mode eval
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    print(
        f"[Track 6] task={args_cli.task} | num_envs={args_cli.num_envs} | iters={args_cli.max_iterations} | "
        f"trust_region={agent_cfg.algorithm.trust_region_mode} | clip_param={agent_cfg.algorithm.clip_param} | "
        f"schedule={agent_cfg.algorithm.schedule} | out={out_dir}"
    )

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = FpoRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    sys.argv = orig_argv
    runner = OnPolicyRunner(env, agent_cfg, log_dir=str(out_dir), device=agent_cfg.device)
    attach_diag_hooks(runner, diag_jsonl=diag_jsonl, diag_every=args_cli.diag_every)

    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    train_sec = round(time.perf_counter() - t0, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

    eval_res = run_dual_mode_eval(runner, eval_steps=args_cli.eval_steps)
    summary = {
        "task": args_cli.task,
        "num_envs": args_cli.num_envs,
        "max_iterations": args_cli.max_iterations,
        "seed": args_cli.seed,
        "trust_region_mode": agent_cfg.algorithm.trust_region_mode,
        "clip_param": agent_cfg.algorithm.clip_param,
        "schedule": agent_cfg.algorithm.schedule,
        "cfm_loss_reduction": agent_cfg.policy.cfm_loss_reduction,
        "train_sec": train_sec,
        "peak_vram_gb": peak_vram_gb,
        "eval": eval_res,
    }
    (out_dir / "track6_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Track 6] Saved summary to {out_dir / 'track6_eval_summary.json'} (train={train_sec}s, VRAM={peak_vram_gb} GB)")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
