#!/usr/bin/env python3
"""
Track 8 — Stage 3 (Part C.2): Record Crisp Headless MP4 Demo Videos of Shadow Hand
In-Hand Cube Reorientation (Best PPO vs Best FPO++).

Uses `--enable_cameras` with `num_envs=4`, close-up viewport camera aimed at env_0's
Shadow Hand `(0.0, -0.39, 0.6)`, and `gym.wrappers.RecordVideo`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import viser  # noqa: F401
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Track 8 Part C: Record Shadow Hand Demo MP4 Videos")
parser.add_argument("--task", type=str, default="Isaac-Repose-Cube-Shadow-Direct-v0")
parser.add_argument("--kind", type=str, required=True, choices=["rsl_ppo", "fpo_rl", "bc_gauss", "bc_flow"])
parser.add_argument("--ckpt", type=str, required=True)
parser.add_argument("--name", type=str, required=True)
parser.add_argument("--output_dir", type=str, required=True)
parser.add_argument("--video_length", type=int, default=360, help="Steps (360 @ 60Hz = 6s)")
parser.add_argument("--sampling_steps", type=int, default=16)
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

EXT_DIR = Path(__file__).resolve().parent
if str(EXT_DIR) not in sys.path:
    sys.path.insert(0, str(EXT_DIR))

from isaaclab_fpo.patches import apply_isaaclab_patches  # noqa: E402

apply_isaaclab_patches()

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import isaaclab_tasks  # noqa: F401, E402
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.direct.shadow_hand.agents.rsl_rl_ppo_cfg import ShadowHandPPORunnerCfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner as RslOnPolicyRunner  # noqa: E402
from isaaclab_fpo.modules.actor_critic import ActorCritic as FpoActorCritic  # noqa: E402
from isaaclab_fpo.modules.normalizer import EmpiricalNormalization  # noqa: E402

from track8_models import SHADOW_CLIP_ACTIONS, SHADOW_NUM_STEPS_PER_ENV, build_shadow_fpo_cfg  # noqa: E402


def main():
    out_dir = Path(args_cli.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args_cli.device if args_cli.device is not None else "cuda:0"

    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=4)
    env_cfg.seed = args_cli.seed
    # Close-up camera aimed directly at env_0 Shadow Hand & in-hand cube
    env_cfg.viewer.eye = (0.38, -0.78, 0.84)
    env_cfg.viewer.lookat = (0.0, -0.35, 0.58)
    env_cfg.viewer.resolution = (720, 720)

    raw_env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
    if isinstance(raw_env.unwrapped, DirectMARLEnv):
        raw_env = multi_agent_to_single_agent(raw_env)

    raw_env = gym.wrappers.RecordVideo(
        raw_env,
        video_folder=str(out_dir),
        name_prefix=args_cli.name,
        step_trigger=lambda step: step == 0,
        video_length=args_cli.video_length,
        disable_logger=True,
    )
    env = RslRlVecEnvWrapper(raw_env, clip_actions=SHADOW_CLIP_ACTIONS)

    ckpt_path = Path(args_cli.ckpt)
    blob = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    if args_cli.kind == "rsl_ppo":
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
        act_fn = lambda o: pol.act_inference(o)
    else:
        fpo_cfg = build_shadow_fpo_cfg(sampling_steps=args_cli.sampling_steps)
        pol = FpoActorCritic(env.num_obs, env.num_obs, env.num_actions, cfg=fpo_cfg.policy).to(device)
        if args_cli.kind == "fpo_rl":
            pol.load_state_dict(blob["model_state_dict"], strict=True)
            norm = EmpiricalNormalization(shape=[env.num_obs]).to(device)
            if "obs_norm_state_dict" in blob and blob["obs_norm_state_dict"] is not None:
                norm.load_state_dict({k: v.to(device) for k, v in blob["obs_norm_state_dict"].items()})
        else:
            pol.actor.load_state_dict(blob["actor_state_dict"], strict=True)
            norm = EmpiricalNormalization(shape=[env.num_obs]).to(device)
            norm.load_state_dict({k: v.to(device) for k, v in blob["obs_normalizer_state_dict"].items()})
        pol.eval()
        norm.eval()
        act_fn = lambda o: pol.act_inference(o, eval_mode="zero")

    obs, _ = env.reset()
    obs = obs.to(device)
    hits_env0 = 0
    with torch.no_grad():
        for _ in range(args_cli.video_length):
            act = torch.clamp(act_fn(norm(obs)), -SHADOW_CLIP_ACTIONS, SHADOW_CLIP_ACTIONS)
            obs, rews, _, _ = env.step(act.to(env.device))
            obs = obs.to(device)
            if float(rews[0].item()) > 100.0:
                hits_env0 += 1

    print(f"[Track 8 Video] Recorded {args_cli.name} ({args_cli.video_length} steps, env_0 rotations={hits_env0}) -> {out_dir}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
