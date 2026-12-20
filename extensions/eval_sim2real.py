#!/usr/bin/env python
"""
Track 2B — Comprehensive Sim2Real Evaluator & Zero-Training Chunk-Boundary Latency Alignment.

Evaluates one or more frozen FlowMatchingPolicy checkpoints on TwoArmBoxCleanup across the
14-condition Sim2Real diagnostic battery:
  - Physical reference: nominal, low_friction_0.2x, high_mass_5.0x
  - Motor / actuator mismatch: motor_kp_0.5x, motor_kp_1.3x, motor_lag_a0.5
  - Communication & perception latency:
      latency_50ms_raw vs latency_50ms_aligned (delta=1)
      latency_100ms_raw vs latency_100ms_aligned (delta=2)
  - Proprioceptive noise & calibration bias: proprio_noise_bias
  - Multi-view visual occlusion & camera modality dropout:
      occlude_agentview_24px, drop_agentview_full, occlude_wrist0_24px

Zero-Training Action-Chunk Boundary Latency Alignment:
  Under closed-loop latency delta = obs_delay + act_delay, the policy predicts an H-step
  chunk a_{0 : H-1} from stale state s_{t - obs_delay}. Once moving (episode_step > 0),
  discarding the stale prefix a_{0 : delta-1} and executing a_{delta : H-1} (replanning
  every H - delta steps) realigns phase without any policy retraining.

Does NOT modify any file inside fpo-control/.
"""

from __future__ import annotations

import csv
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imageio
import numpy as np
import torch
import tyro
from PIL import Image, ImageDraw, ImageFont

EXT_DIR = str(Path(__file__).resolve().parent)
if EXT_DIR not in sys.path:
    sys.path.insert(0, EXT_DIR)

REPO_MANIP_DIR = os.environ.get(
    "FPO_MANIP_DIR",
    str(Path(__file__).resolve().parent.parent / "fpo-control" / "manipulation_experiments"),
)
if REPO_MANIP_DIR not in sys.path:
    sys.path.insert(0, REPO_MANIP_DIR)

from eval_checkpoint import load_policy
from sim2real_env import Sim2RealSpec, build_default_eval_specs, create_sim2real_vectorized_env
from src.dexmg_env import VectorizedEnvWrapper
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


def _annotate_frame(frame: np.ndarray, title: str, step: int, is_success: bool, font=None) -> np.ndarray:
    pil_img = Image.fromarray(frame)
    draw = ImageDraw.Draw(pil_img)
    status = "SUCCESS" if is_success else "FAIL"
    color = (0, 255, 0) if is_success else (255, 0, 0)
    draw.text((8, 8), title, fill=(255, 255, 255), font=font)
    draw.text((8, 22), f"Step {step} | {status}", fill=color, font=font)
    return np.array(pil_img)


def evaluate_policy_sim2real(
    policy: FlowMatchingPolicy,
    env: VectorizedEnvWrapper,
    num_episodes: int,
    n_action_steps: int,
    latency_align_shift: int = 0,
    zero_sampling: bool = True,
    save_video_path: Optional[Path] = None,
    max_video_episodes: int = 2,
    video_title: str = "",
) -> Dict[str, float]:
    """Evaluate a FlowMatchingPolicy with optional Zero-Training Action-Chunk Boundary Latency Alignment."""
    policy.eval()
    policy.config.n_action_steps = int(n_action_steps)
    num_envs = env.num_envs

    if latency_align_shift < 0 or latency_align_shift >= n_action_steps:
        raise ValueError(
            f"Invalid latency_align_shift={latency_align_shift} for n_action_steps={n_action_steps}"
        )

    obs, _ = env.reset()
    action_queues: List[deque] = [deque() for _ in range(num_envs)]

    ep_steps = [0] * num_envs
    ep_returns = [0.0] * num_envs
    all_successes: List[int] = []
    all_returns: List[float] = []
    all_lengths: List[int] = []
    total_replan_calls = 0

    record_video = save_video_path is not None and max_video_episodes > 0
    video_writer = None
    recorded_eps = 0
    env0_frames: List[np.ndarray] = []
    font = None
    if record_video:
        save_video_path.parent.mkdir(parents=True, exist_ok=True)
        video_writer = imageio.get_writer(save_video_path.as_posix(), fps=20)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 10)
        except Exception:
            font = ImageFont.load_default()

    total_steps = 0
    t0 = time.perf_counter()

    while len(all_successes) < num_episodes:
        envs_needing = [i for i in range(num_envs) if len(action_queues[i]) == 0]
        if envs_needing:
            sub_batch = {k: v[envs_needing] for k, v in obs.items()}
            with torch.inference_mode():
                chunks, _ = policy.predict_action_chunk(
                    sub_batch, zero_sampling=zero_sampling, sde_sampling=False
                )
            total_replan_calls += len(envs_needing)
            for idx_local, env_id in enumerate(envs_needing):
                # At ep_steps == 0, the robot starts stationary at s_0 (zero motion staleness).
                # On all subsequent replanning boundaries while moving, shift forward by delta
                # to skip stale prefix steps a_{0:delta-1} and execute a_{delta:H-1}.
                shift = latency_align_shift if ep_steps[env_id] > 0 else 0
                sliced = chunks[idx_local, shift:n_action_steps, :]
                action_queues[env_id].extend(sliced)

        action = torch.stack([action_queues[i].popleft() for i in range(num_envs)], dim=0)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_steps += num_envs

        if record_video and recorded_eps < max_video_episodes:
            frames = env.render()
            env0_frames.append(frames[0])

        done = terminated | truncated
        for i in range(num_envs):
            ep_steps[i] += 1
            ep_returns[i] += float(reward[i].item())

        if any(done):
            done_ids = torch.where(done)[0]
            for idx_t in done_ids:
                idx = int(idx_t.item())
                action_queues[idx].clear()
                is_success = float(reward[idx].item()) == 1.0
                if len(all_successes) < num_episodes:
                    all_successes.append(int(is_success))
                    all_returns.append(ep_returns[idx])
                    all_lengths.append(ep_steps[idx])

                if record_video and idx == 0 and recorded_eps < max_video_episodes:
                    if env0_frames:
                        env0_frames.pop(-1)
                    for s_idx, fr in enumerate(env0_frames):
                        video_writer.append_data(
                            _annotate_frame(fr, f"{video_title} (Ep {recorded_eps+1})", s_idx + 1, is_success, font)
                        )
                    recorded_eps += 1
                    env0_frames = []

                ep_steps[idx] = 0
                ep_returns[idx] = 0.0

    if video_writer is not None:
        video_writer.close()

    elapsed = time.perf_counter() - t0
    sr = float(np.mean(all_successes))
    se = float(np.sqrt(sr * (1.0 - sr) / max(1, len(all_successes))))
    return {
        "episodes": len(all_successes),
        "successes": int(sum(all_successes)),
        "success_rate": sr,
        "success_rate_se": se,
        "avg_return": float(np.mean(all_returns)),
        "avg_episode_length": float(np.mean(all_lengths)),
        "replan_calls": int(total_replan_calls),
        "fps": float(total_steps / max(1e-6, elapsed)),
        "elapsed_sec": float(elapsed),
    }


def parse_policy_spec(spec_str: str) -> Tuple[str, str, bool, int]:
    """Parse 'Label::CheckpointPath::load_ema::n_action_steps'."""
    parts = spec_str.split("::")
    if len(parts) != 4:
        raise ValueError(
            f"Expected policy spec 'Label::CheckpointPath::load_ema::n_action_steps', got: '{spec_str}'"
        )
    label, ckpt_path, ema_str, h_str = parts
    load_ema = ema_str.strip().lower() in ("true", "1", "yes")
    return label.strip(), ckpt_path.strip(), load_ema, int(h_str.strip())


def write_summary_markdown(results: List[dict], out_path: Path):
    nom_sr: Dict[str, float] = {}
    for r in results:
        if r["condition"] == "nominal":
            nom_sr[r["policy"]] = r["success_rate"]

    lines = [
        "# Track 2B — Sim2Real Robustness, Motor/Latency/Noise & Multi-View Occlusion Results (`TwoArmBoxCleanup`)",
        "",
        "All evaluations use deterministic **`zero_sampling=True`** at each policy's native execution horizon.",
        "",
        "| Policy | `H` | Condition | Align Shift | Episodes | Success Rate (%) | SE (%) | Retention (`SR/SR_nom`) | Delta vs Nom | Avg Len | FPS |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        base = nom_sr.get(r["policy"], None)
        if base is not None and base > 1e-6:
            rel = f"{(r['success_rate'] / base) * 100:.1f}%"
            delta = f"{(r['success_rate'] - base) * 100:+.1f}%"
        else:
            rel = "N/A"
            delta = "N/A"
        lines.append(
            f"| {r['policy']} | {r['n_action_steps']} | `{r['condition']}` | {r['latency_align_shift']} | "
            f"{r['episodes']} | **{r['success_rate']*100:.1f}%** | ±{r['success_rate_se']*100:.1f}% | "
            f"{rel} | {delta} | {r['avg_episode_length']:.1f} | {r['fps']:.1f} |"
        )
    out_path.write_text("\n".join(lines) + "\n")


@dataclass
class Sim2RealEvalConfig:
    env_name: str = "TwoArmBoxCleanup"
    # List of 'Label::CheckpointPath::load_ema::n_action_steps'
    policies: List[str] = field(
        default_factory=lambda: [
            "Base_BC::downloaded_checkpoints/lainyisy_step_10000::True::8",
            "FPO++_960k::/root/autodl-tmp/FPO++/storage/runs/phaseB_fpo++_boxcleanup_s0/checkpoints/step_960000::False::16",
        ]
    )
    num_episodes: int = 50
    num_envs: int = 15
    conditions: Optional[List[str]] = None  # None => all 14 canonical conditions
    save_sample_videos: bool = False
    video_conditions: List[str] = field(
        default_factory=lambda: ["occlude_agentview_24px", "drop_agentview_full", "latency_100ms_raw", "latency_100ms_aligned"]
    )
    output_dir: str = "/root/autodl-tmp/FPO++/storage/runs/track2b_sim2real_diag"
    resume_existing: bool = False
    device: str = "cuda"
    seed: int = 0
    debug: bool = False


def main(cfg: Sim2RealEvalConfig):
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sim2real_results.json"
    csv_path = out_dir / "sim2real_results.csv"
    md_path = out_dir / "sim2real_summary.md"

    loaded_policies: List[Tuple[str, FlowMatchingPolicy, int, str]] = []
    for spec_str in cfg.policies:
        label, ckpt_path, load_ema, h_steps = parse_policy_spec(spec_str)
        logger.info(f"Loading {label} (load_ema={load_ema}, H={h_steps}) from {ckpt_path} ...")
        pol = load_policy(Path(ckpt_path), device=cfg.device, load_ema=load_ema)
        loaded_policies.append((label, pol, h_steps, ckpt_path))

    image_keys = [k.replace("observation.images.", "") for k in loaded_policies[0][1].config.image_features]
    logger.info(f"Using image keys: {image_keys}")

    all_specs = build_default_eval_specs()
    selected_specs = [
        s for s in all_specs if (cfg.conditions is None or s.name in cfg.conditions)
    ]
    if not selected_specs:
        raise ValueError(f"No matching conditions found for {cfg.conditions}. Available: {[s.name for s in all_specs]}")

    all_results: List[dict] = []
    done_keys = set()
    if cfg.resume_existing and json_path.exists():
        try:
            all_results = json.loads(json_path.read_text())
            done_keys = {(r["policy"], r["condition"]) for r in all_results}
            logger.info(f"[RESUME] Loaded {len(all_results)} completed cells from {json_path}")
        except Exception as e:
            logger.warning(f"[RESUME] Failed to parse existing {json_path}: {e}; starting fresh.")
            all_results = []
            done_keys = set()

    t_all = time.perf_counter()

    for c_idx, spec in enumerate(selected_specs):
        pending_policies = [
            p for p in loaded_policies if (p[0], spec.name) not in done_keys
        ]
        if not pending_policies:
            logger.info(f"[{c_idx+1}/{len(selected_specs)}] Skipping completed condition: {spec.name}")
            continue

        logger.info("=" * 84)
        logger.info(
            f"[{c_idx+1}/{len(selected_specs)}] Condition: {spec.name} | "
            f"friction={spec.friction_scale} | mass={spec.mass_scale} | "
            f"arm_kp={spec.arm_kp_scale} | hand_kp={spec.hand_kp_scale} | lag={spec.motor_lag_alpha} | "
            f"delay=(obs:{spec.obs_delay_steps},act:{spec.act_delay_steps},align:{spec.latency_align_shift}) | "
            f"occlusion={spec.occlusion_mode} | pending={[p[0] for p in pending_policies]}"
        )
        logger.info("=" * 84)

        env = create_sim2real_vectorized_env(
            env_name=cfg.env_name,
            num_envs=cfg.num_envs,
            spec=spec,
            device=cfg.device,
            camera_size=84,
            expected_image_keys=image_keys,
            debug=cfg.debug,
            rng_seed=cfg.seed,
        )

        try:
            for policy_name, policy, h_steps, ckpt_path in pending_policies:
                vid_path = None
                if cfg.save_sample_videos and spec.name in cfg.video_conditions:
                    vid_path = out_dir / "videos" / f"{policy_name}_{spec.name}.mp4"

                logger.info(
                    f"--> Evaluating {policy_name} (H={h_steps}, align={spec.latency_align_shift}) "
                    f"on {spec.name} ({cfg.num_episodes} eps)..."
                )
                metrics = evaluate_policy_sim2real(
                    policy=policy,
                    env=env,
                    num_episodes=cfg.num_episodes,
                    n_action_steps=h_steps,
                    latency_align_shift=spec.latency_align_shift,
                    zero_sampling=True,
                    save_video_path=vid_path,
                    max_video_episodes=2 if vid_path is not None else 0,
                    video_title=f"{policy_name} | {spec.name}",
                )
                row = {
                    "policy": policy_name,
                    "checkpoint": ckpt_path,
                    "n_action_steps": h_steps,
                    "condition": spec.name,
                    "friction_scale": spec.friction_scale,
                    "mass_scale": spec.mass_scale,
                    "arm_kp_scale": spec.arm_kp_scale,
                    "hand_kp_scale": spec.hand_kp_scale,
                    "motor_lag_alpha": spec.motor_lag_alpha,
                    "obs_delay_steps": spec.obs_delay_steps,
                    "act_delay_steps": spec.act_delay_steps,
                    "latency_align_shift": spec.latency_align_shift,
                    "proprio_pos_std": spec.proprio_pos_std,
                    "occlusion_mode": spec.occlusion_mode,
                    **metrics,
                }
                all_results.append(row)
                logger.info(
                    f"    RESULT: {policy_name} | {spec.name} => "
                    f"SR={metrics['success_rate']*100:.1f}% +/- {metrics['success_rate_se']*100:.1f}% "
                    f"({metrics['successes']}/{metrics['episodes']}) | avg_len={metrics['avg_episode_length']:.1f} | "
                    f"FPS={metrics['fps']:.1f} | {metrics['elapsed_sec']:.1f}s"
                )

                # Incremental save after every cell
                json_path.write_text(json.dumps(all_results, indent=2))
                with open(csv_path, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
                    writer.writeheader()
                    writer.writerows(all_results)
                write_summary_markdown(all_results, md_path)
        finally:
            env.close()

    total_min = (time.perf_counter() - t_all) / 60.0
    logger.info("=" * 84)
    logger.info(f"Track 2B Sim2Real Evaluation COMPLETE in {total_min:.1f} min! Summary: {md_path}")
    logger.info("=" * 84)
    print("\n" + md_path.read_text())


if __name__ == "__main__":
    cfg = tyro.cli(Sim2RealEvalConfig, config=(tyro.conf.FlagConversionOff,))
    main(cfg)
