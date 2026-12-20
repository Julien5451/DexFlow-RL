#!/usr/bin/env python3
"""
Track 8 — Stage 3 (Part C.1): Unified Zero-Shot OOD Physics Robustness Evaluation
for Part A (From-Scratch PPO vs FPO++) and Part B (Multimodal BC & BC->RL).

Evaluates all saved checkpoints across 7 physics regimes on Isaac-Repose-Cube-Shadow-Direct-v0:
  1. nominal            (1.0x mass, 1.0x friction, 1.0x damping, 0-step delay)
  2. heavy_cube_2.0x    (2.0x cube mass)
  3. light_cube_0.5x    (0.5x cube mass)
  4. low_friction_0.4x  (0.4x hand & cube static/dynamic friction)
  5. high_damping_2.0x  (2.0x hand joint damping)
  6. action_delay_1step (1-step / 16.7ms FIFO action latency)
  7. compound_ood       (1.5x mass + 0.6x friction + 1-step action delay)

Outputs:
  - track8_robustness_results.json
  - track8_robustness_results.csv
  - track8_robustness_summary.md
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import deque
from pathlib import Path

import viser  # noqa: F401
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Track 8 Part C: Zero-Shot OOD Physics Robustness Eval")
parser.add_argument("--task", type=str, default="Isaac-Repose-Cube-Shadow-Direct-v0")
parser.add_argument("--runs_root", type=str, required=True, help="Root of track8_shadow_hand runs")
parser.add_argument("--output_dir", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--eval_steps", type=int, default=1200)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--sampling_steps", type=int, default=16)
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
from isaaclab_fpo.modules.actor_critic import ActorCritic as FpoActorCritic  # noqa: E402
from isaaclab_fpo.modules.normalizer import EmpiricalNormalization  # noqa: E402

from track8_models import SHADOW_CLIP_ACTIONS, SHADOW_NUM_STEPS_PER_ENV, build_shadow_fpo_cfg  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


SCENARIOS = [
    {"name": "nominal", "mass_scale": 1.0, "friction_scale": 1.0, "damping_scale": 1.0, "action_delay": 0},
    {"name": "heavy_cube_2.0x", "mass_scale": 2.0, "friction_scale": 1.0, "damping_scale": 1.0, "action_delay": 0},
    {"name": "light_cube_0.5x", "mass_scale": 0.5, "friction_scale": 1.0, "damping_scale": 1.0, "action_delay": 0},
    {"name": "low_friction_0.4x", "mass_scale": 1.0, "friction_scale": 0.4, "damping_scale": 1.0, "action_delay": 0},
    {"name": "high_damping_2.0x", "mass_scale": 1.0, "friction_scale": 1.0, "damping_scale": 2.0, "action_delay": 0},
    {"name": "action_delay_1step", "mass_scale": 1.0, "friction_scale": 1.0, "damping_scale": 1.0, "action_delay": 1},
    {"name": "compound_ood", "mass_scale": 1.5, "friction_scale": 0.6, "damping_scale": 1.0, "action_delay": 1},
]


def discover_policies(runs_root: Path) -> list[tuple[str, str, Path]]:
    """Return list of (label, kind, ckpt_path) for all available Part A and Part B policies."""
    candidates = [
        ("A1_PPO_s0", "rsl_ppo", runs_root / "shadow_ppo_scratch_s0/model_2500.pt"),
        ("A1_PPO_s1", "rsl_ppo", runs_root / "shadow_ppo_scratch_s1/model_2500.pt"),
        ("A2_FPO_ASPO_peak", "fpo_rl", runs_root / "shadow_fpo_aspo_scratch_s0/model_1250.pt"),
        ("A3_FPO_PPO_peak", "fpo_rl", runs_root / "shadow_fpo_ppo_scratch_s0/model_1750.pt"),
        ("B1_Gaussian_BC", "bc_gauss", runs_root / "partB/bc_models/shadow_bc_gaussian/bc_gaussian.pt"),
        ("B2_Flow_BC", "bc_flow", runs_root / "partB/bc_models/shadow_bc_flow/bc_flow.pt"),
        ("B3_BC_to_PPO", "rsl_ppo", runs_root / "partB/B3_shadow_bc_to_ppo/model_final.pt"),
        ("B4_BC_to_FPO_PPO_001", "fpo_rl", runs_root / "partB/B4_shadow_bc_to_fpo_ppo_eps001/model_final.pt"),
        ("B5a_BC_to_FPO_ASPO_001", "fpo_rl", runs_root / "partB/B5a_shadow_bc_to_fpo_aspo_eps001/model_final.pt"),
        ("B5b_BC_to_FPO_ASPO_005", "fpo_rl", runs_root / "partB/B5b_shadow_bc_to_fpo_aspo_eps005/model_final.pt"),
    ]
    found = []
    for label, kind, path in candidates:
        if path.exists():
            found.append((label, kind, path))
        else:
            print(f"[WARN] Skipping missing checkpoint: {label} ({path})")
    return found


def load_policy_callable(env, kind: str, ckpt_path: Path, device: str, sampling_steps: int):
    """Load any Track 8 checkpoint and return (act_fn(obs_normed), obs_normalizer)."""
    blob = torch.load(str(ckpt_path), map_location=device, weights_only=False)

    if kind == "rsl_ppo":
        agent_cfg = ShadowHandPPORunnerCfg()
        agent_cfg.clip_actions = SHADOW_CLIP_ACTIONS
        agent_cfg.num_steps_per_env = SHADOW_NUM_STEPS_PER_ENV
        agent_cfg.device = device
        runner = RslOnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
        runner.load(str(ckpt_path))
        pol = getattr(runner.alg, "policy", None) or getattr(runner.alg, "actor_critic", None)
        pol.eval()
        norm = runner.obs_normalizer
        if hasattr(norm, "eval"):
            norm.eval()
        return (lambda o: pol.act_inference(o)), norm

    if kind == "bc_gauss":
        agent_cfg = ShadowHandPPORunnerCfg()
        agent_cfg.clip_actions = SHADOW_CLIP_ACTIONS
        agent_cfg.num_steps_per_env = SHADOW_NUM_STEPS_PER_ENV
        agent_cfg.device = device
        runner = RslOnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
        pol = getattr(runner.alg, "policy", None) or getattr(runner.alg, "actor_critic", None)
        pol.actor.load_state_dict(blob["actor_state_dict"], strict=True)
        pol.eval()
        norm = EmpiricalNormalization(shape=[env.num_obs]).to(device)
        norm.load_state_dict({k: v.to(device) for k, v in blob["obs_normalizer_state_dict"].items()})
        norm.eval()
        return (lambda o: pol.act_inference(o)), norm

    if kind == "bc_flow":
        fpo_cfg = build_shadow_fpo_cfg(sampling_steps=sampling_steps)
        pol = FpoActorCritic(env.num_obs, env.num_obs, env.num_actions, cfg=fpo_cfg.policy).to(device)
        pol.actor.load_state_dict(blob["actor_state_dict"], strict=True)
        pol.eval()
        norm = EmpiricalNormalization(shape=[env.num_obs]).to(device)
        norm.load_state_dict({k: v.to(device) for k, v in blob["obs_normalizer_state_dict"].items()})
        norm.eval()
        return (lambda o: pol.act_inference(o, eval_mode="zero")), norm

    if kind == "fpo_rl":
        fpo_cfg = build_shadow_fpo_cfg(sampling_steps=sampling_steps)
        pol = FpoActorCritic(env.num_obs, env.num_obs, env.num_actions, cfg=fpo_cfg.policy).to(device)
        pol.load_state_dict(blob["model_state_dict"], strict=True)
        pol.eval()
        norm = EmpiricalNormalization(shape=[env.num_obs]).to(device)
        if "obs_norm_state_dict" in blob and blob["obs_norm_state_dict"] is not None:
            norm.load_state_dict({k: v.to(device) for k, v in blob["obs_norm_state_dict"].items()})
        norm.eval()
        return (lambda o: pol.act_inference(o, eval_mode="zero")), norm

    raise ValueError(f"Unknown policy kind: {kind}")


class PhysicsBaselineState:
    """Snapshots and restores default PhysX mass, material friction, and hand joint damping."""

    def __init__(self, unwrapped_env):
        self.env = unwrapped_env
        self.num_envs = unwrapped_env.num_envs
        self.env_ids_cpu = torch.arange(self.num_envs, dtype=torch.int32, device="cpu")
        self.env_ids_dev = torch.arange(self.num_envs, dtype=torch.long, device=unwrapped_env.device)

        self.default_obj_masses = unwrapped_env.object.root_physx_view.get_masses().clone()
        self.default_obj_mats = unwrapped_env.object.root_physx_view.get_material_properties().clone()
        self.default_hand_mats = unwrapped_env.hand.root_physx_view.get_material_properties().clone()
        self.default_hand_damping = unwrapped_env.hand.data.default_joint_damping.clone()

    def apply(self, mass_scale: float = 1.0, friction_scale: float = 1.0, damping_scale: float = 1.0):
        # 1. Object mass
        masses = self.default_obj_masses * float(mass_scale)
        self.env.object.root_physx_view.set_masses(masses, self.env_ids_cpu)

        # 2. Friction (static=col 0, dynamic=col 1; keep restitution=col 2)
        obj_mats = self.default_obj_mats.clone()
        obj_mats[..., 0:2] *= float(friction_scale)
        self.env.object.root_physx_view.set_material_properties(obj_mats, self.env_ids_cpu)

        hand_mats = self.default_hand_mats.clone()
        hand_mats[..., 0:2] *= float(friction_scale)
        self.env.hand.root_physx_view.set_material_properties(hand_mats, self.env_ids_cpu)

        # 3. Hand joint damping
        damping = self.default_hand_damping * float(damping_scale)
        self.env.hand.write_joint_damping_to_sim(damping)


@torch.no_grad()
def eval_with_delay(env, act_fn, obs_norm, device: str, eval_steps: int, action_delay: int) -> dict:
    t0 = time.perf_counter()
    obs_norm.eval()
    unwrapped = env.unwrapped
    for _attr in (
        "reset_goal_buf", "successes", "consecutive_successes", "reset_buf",
        "episode_length_buf", "goal_rot", "actions", "prev_targets", "cur_targets", "hand_dof_targets",
    ):
        if hasattr(unwrapped, _attr):
            _t = getattr(unwrapped, _attr)
            if isinstance(_t, torch.Tensor) and _t.is_inference():
                setattr(unwrapped, _attr, _t.clone())

    obs, _ = env.reset()
    obs = obs.to(device)
    if hasattr(unwrapped, "consecutive_successes"):
        unwrapped.consecutive_successes.zero_()

    n_envs = env.num_envs
    cur_rew = torch.zeros(n_envs, device=device)
    cur_len = torch.zeros(n_envs, device=device)
    cur_succ = torch.zeros(n_envs, device=device)
    prev_act = None
    delay_q: deque[torch.Tensor] = deque()

    done_rews, done_lens, done_succs, done_drops = [], [], [], []
    jerk_sum, jerk_cnt = 0.0, 0

    for _ in range(eval_steps):
        act = torch.clamp(act_fn(obs_norm(obs)), -SHADOW_CLIP_ACTIONS, SHADOW_CLIP_ACTIONS)
        if action_delay > 0:
            delay_q.append(act.clone())
            if len(delay_q) > action_delay:
                exec_act = delay_q.popleft()
            else:
                exec_act = torch.zeros_like(act)
        else:
            exec_act = act

        if prev_act is not None:
            jerk_sum += float(torch.norm(exec_act - prev_act, dim=-1).mean().item())
            jerk_cnt += 1
        prev_act = exec_act.clone()

        obs, rews, dones, extras = env.step(exec_act.to(env.device))
        obs = obs.to(device)
        rews = rews.to(device)
        dones = dones.to(device)

        cur_rew += rews
        cur_len += 1.0
        cur_succ += (rews > 100.0).float()

        d_ids = (dones > 0).nonzero(as_tuple=False).squeeze(-1)
        if d_ids.numel() > 0:
            time_outs = extras.get("time_outs", None)
            is_drop = (~time_outs[d_ids].bool()).float() if time_outs is not None else torch.zeros(d_ids.numel(), device=device)
            done_rews.extend(cur_rew[d_ids].cpu().tolist())
            done_lens.extend(cur_len[d_ids].cpu().tolist())
            done_succs.extend(cur_succ[d_ids].cpu().tolist())
            done_drops.extend(is_drop.cpu().tolist())
            cur_rew[d_ids] = 0.0
            cur_len[d_ids] = 0.0
            cur_succ[d_ids] = 0.0

    vals_s = done_succs if len(done_succs) >= 16 else cur_succ.cpu().tolist()
    vals_r = done_rews if len(done_rews) >= 16 else cur_rew.cpu().tolist()
    vals_l = done_lens if len(done_lens) >= 16 else cur_len.cpu().tolist()
    return {
        "completed_episodes": int(len(done_succs)),
        "consecutive_successes": round(float(np.mean(vals_s)), 4),
        "consecutive_successes_std": round(float(np.std(vals_s)), 4),
        "drop_rate": round(float(np.mean(done_drops)) if done_drops else 0.0, 4),
        "mean_reward": round(float(np.mean(vals_r)), 2),
        "mean_ep_len": round(float(np.mean(vals_l)), 1),
        "action_jerk": round(jerk_sum / max(jerk_cnt, 1), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main():
    runs_root = Path(args_cli.runs_root).resolve()
    out_dir = Path(args_cli.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args_cli.device if args_cli.device is not None else "cuda:0"

    policies = discover_policies(runs_root)
    assert policies, f"No checkpoints found under {runs_root}"
    print(f"[Track 8 Part C] Evaluating {len(policies)} policies across {len(SCENARIOS)} scenarios ({args_cli.num_envs} envs x {args_cli.eval_steps} steps)...")

    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed
    raw_env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    if isinstance(raw_env.unwrapped, DirectMARLEnv):
        raw_env = multi_agent_to_single_agent(raw_env)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=SHADOW_CLIP_ACTIONS)
    phys = PhysicsBaselineState(env.unwrapped)

    loaded = []
    for label, kind, path in policies:
        act_fn, norm = load_policy_callable(env, kind, path, device, args_cli.sampling_steps)
        loaded.append((label, kind, str(path), act_fn, norm))

    all_rows = []
    for sc in SCENARIOS:
        phys.apply(
            mass_scale=sc["mass_scale"],
            friction_scale=sc["friction_scale"],
            damping_scale=sc["damping_scale"],
        )
        print(f"\n=== Scenario: {sc['name']} (mass={sc['mass_scale']}x, fric={sc['friction_scale']}x, damp={sc['damping_scale']}x, delay={sc['action_delay']}) ===")
        for label, kind, path_str, act_fn, norm in loaded:
            res = eval_with_delay(env, act_fn, norm, device, args_cli.eval_steps, sc["action_delay"])
            row = {"scenario": sc["name"], "policy": label, "kind": kind, **res}
            all_rows.append(row)
            print(
                f"  [{sc['name']:<18s} | {label:<24s}] cons_succ={res['consecutive_successes']:6.2f} +/- {res['consecutive_successes_std']:5.2f} "
                f"| drop={100*res['drop_rate']:5.1f}% | jerk={res['action_jerk']:.3f} | eps={res['completed_episodes']}"
            )
        # Incremental save after every scenario
        (out_dir / "track8_robustness_results.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    # Save CSV
    csv_path = out_dir / "track8_robustness_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    # Build Markdown summary with retention ratios
    pol_names = [p[0] for p in loaded]
    sc_names = [s["name"] for s in SCENARIOS]
    ood_names = [s for s in sc_names if s != "nominal"]
    lut = {(r["scenario"], r["policy"]): r for r in all_rows}

    lines = ["# Track 8 (Part C) — Zero-Shot OOD Physics Robustness (`Isaac-Repose-Cube-Shadow-Direct-v0`)", ""]
    lines.append("## Consecutive Successes Matrix (`2048 envs × 1200 steps`)")
    lines.append("| Scenario | " + " | ".join(pol_names) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(pol_names)) + "|")
    for s in sc_names:
        vals = [f"{lut[(s, p)]['consecutive_successes']:.2f}" for p in pol_names]
        lines.append(f"| `{s}` | " + " | ".join(vals) + " |")

    ood_means = {p: float(np.mean([lut[(s, p)]["consecutive_successes"] for s in ood_names])) for p in pol_names}
    retentions = {
        p: (100.0 * ood_means[p] / max(lut[("nominal", p)]["consecutive_successes"], 1e-6)) for p in pol_names
    }
    lines.append("| **Mean (6 OOD Regimes)** | " + " | ".join([f"**{ood_means[p]:.2f}**" for p in pol_names]) + " |")
    lines.append("| **OOD Retention (`OOD / Nom`)** | " + " | ".join([f"**{retentions[p]:.1f}%**" for p in pol_names]) + " |")
    lines.append("")
    md_text = "\n".join(lines) + "\n"
    (out_dir / "track8_robustness_summary.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
