#!/usr/bin/env python
"""
Track 3 — Best-of-N Q-Critic Test-Time Scaling Evaluator & Latency Benchmarker.

Evaluates a frozen FlowMatchingPolicy on nominal physics comparing:
  1. Deterministic `zero_sampling=True` (horizontal reference line)
  2. Stochastic `zero_sampling=False` + Best-of-N selection via trained Q-Critic
     for N in {1, 2, 4, 8, 16, 32} and scoring mode in {"mean", "min", "lcb"}.

Also benchmarks single-robot (B=1) GPU inference latency decomposed into
ViT encoding (constant in N), batched flow ODE denoising, and Q-Critic scoring.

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
from typing import Dict, List, Optional

import imageio
import numpy as np
import torch
import tyro
from PIL import Image, ImageDraw, ImageFont

REPO_MANIP_DIR = os.environ.get(
    "FPO_MANIP_DIR",
    str(Path(__file__).resolve().parent.parent / "fpo-control" / "manipulation_experiments"),
)
if REPO_MANIP_DIR not in sys.path:
    sys.path.insert(0, REPO_MANIP_DIR)

from eval_checkpoint import load_policy
from src.dexmg_env import create_vectorized_env

EXT_DIR = str(Path(__file__).resolve().parent)
if EXT_DIR not in sys.path:
    sys.path.insert(0, EXT_DIR)

from q_critic_model import (
    EnsembleQCritic,
    encode_obs_cond,
    load_q_critic_checkpoint,
    sample_n_action_chunks_from_obs_cond,
)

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
class EvalBoNConfig:
    task: str = "TwoArmBoxCleanup"
    checkpoint_path: str = "downloaded_checkpoints/lainyisy_step_10000"
    use_ema: bool = True
    critic_checkpoint_path: str = "storage/runs/track3a_boxcleanup_bc/critic_single_mse/q_critic.pt"
    critic_label: str = "Single_MSE_Q"
    score_mode: str = "mean"        # "mean", "min", "lcb"
    lcb_beta: float = 1.0
    noise_std: float = 1.0          # Gaussian proposal std sigma for x_1 ~ N(0, sigma^2 I)
    n_action_steps: int = 8
    n_candidates_list: List[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32])
    eval_zero_sampling: bool = True
    num_episodes: int = 100
    num_envs: int = 15
    camera_size: int = 84
    max_microbatch: int = 256
    latency_trials: int = 40
    seed: int = 42
    output_dir: str = "storage/runs/track3a_boxcleanup_bc/eval_single_mse"
    save_videos: bool = True
    device: str = "cuda"
    debug: bool = False


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _annotate_frame(frame: np.ndarray, title: str, step: int, is_success: bool, font=None) -> np.ndarray:
    pil_img = Image.fromarray(frame)
    draw = ImageDraw.Draw(pil_img)
    status = "SUCCESS" if is_success else "FAIL"
    color = (0, 255, 0) if is_success else (255, 0, 0)
    draw.text((8, 8), title, fill=(255, 255, 255), font=font)
    draw.text((8, 22), f"Step {step} | {status}", fill=color, font=font)
    return np.array(pil_img)


@torch.inference_mode()
def benchmark_single_robot_latency(
    policy,
    critic: EnsembleQCritic,
    sample_obs_b1: Dict[str, torch.Tensor],
    n_candidates_list: List[int],
    n_action_steps: int,
    score_mode: str,
    lcb_beta: float,
    trials: int = 40,
    max_microbatch: int = 256,
) -> Dict[str, Dict[str, float]]:
    """Measure B=1 GPU wall-clock latency decomposed into ViT, Flow ODE, and Q-Critic."""
    device = next(policy.parameters()).device
    use_cuda = device.type == "cuda"

    def _sync():
        if use_cuda:
            torch.cuda.synchronize(device)

    # Warmup
    for _ in range(5):
        obs_c = encode_obs_cond(policy, sample_obs_b1)
        _, a_norm = sample_n_action_chunks_from_obs_cond(
            policy, obs_c, num_candidates=max(n_candidates_list), n_action_steps=n_action_steps,
            zero_sampling=False, max_microbatch=max_microbatch
        )
        N_max = a_norm.shape[1]
        critic.score(
            obs_c.expand(N_max, -1),
            a_norm.reshape(N_max, -1),
            mode=score_mode,
            lcb_beta=lcb_beta,
        )
    _sync()

    # 1. ViT encoding time (independent of N)
    _sync()
    t0 = time.perf_counter()
    for _ in range(trials):
        obs_c = encode_obs_cond(policy, sample_obs_b1)
    _sync()
    vit_ms = 1000.0 * (time.perf_counter() - t0) / trials

    results: Dict[str, Dict[str, float]] = {}

    # 2. Zero-sampling reference (N=1, no Q)
    _sync()
    t0 = time.perf_counter()
    for _ in range(trials):
        sample_n_action_chunks_from_obs_cond(
            policy, obs_c, num_candidates=1, n_action_steps=n_action_steps,
            zero_sampling=True, max_microbatch=max_microbatch
        )
    _sync()
    flow_zero_ms = 1000.0 * (time.perf_counter() - t0) / trials
    total_zero = vit_ms + flow_zero_ms
    results["zero"] = {
        "vit_ms": vit_ms,
        "flow_ms": flow_zero_ms,
        "q_ms": 0.0,
        "total_chunk_ms": total_zero,
        "effective_ctrl_hz": n_action_steps / (total_zero / 1000.0),
    }

    # 3. Best-of-N for each N
    for N in n_candidates_list:
        _sync()
        t0 = time.perf_counter()
        for _ in range(trials):
            _, a_norm = sample_n_action_chunks_from_obs_cond(
                policy, obs_c, num_candidates=N, n_action_steps=n_action_steps,
                zero_sampling=False, max_microbatch=max_microbatch
            )
        _sync()
        flow_ms = 1000.0 * (time.perf_counter() - t0) / trials

        if N > 1:
            obs_rep = obs_c.expand(N, -1)
            a_flat = a_norm.reshape(N, -1)
            _sync()
            t0 = time.perf_counter()
            for _ in range(trials):
                critic.score(obs_rep, a_flat, mode=score_mode, lcb_beta=lcb_beta)
            _sync()
            q_ms = 1000.0 * (time.perf_counter() - t0) / trials
        else:
            q_ms = 0.0

        total_ms = vit_ms + flow_ms + q_ms
        results[str(N)] = {
            "vit_ms": vit_ms,
            "flow_ms": flow_ms,
            "q_ms": q_ms,
            "total_chunk_ms": total_ms,
            "effective_ctrl_hz": n_action_steps / (total_ms / 1000.0),
        }

    return results


@torch.inference_mode()
def evaluate_mode(
    policy,
    critic: EnsembleQCritic,
    env,
    num_episodes: int,
    n_action_steps: int,
    num_candidates: int,
    zero_sampling: bool,
    score_mode: str,
    lcb_beta: float,
    noise_std: float = 1.0,
    max_microbatch: int = 256,
    save_video_path: Optional[Path] = None,
    max_video_episodes: int = 2,
    video_title: str = "",
) -> Dict[str, float]:
    policy.eval()
    critic.eval()
    policy.config.n_action_steps = n_action_steps

    num_envs = env.num_envs
    obs, _ = env.reset()
    action_buffers: List[deque] = [deque() for _ in range(num_envs)]

    ep_steps = [0] * num_envs
    ep_returns = [0.0] * num_envs
    all_successes: List[int] = []
    all_lengths: List[int] = []

    # Online Q diagnostics across replanning events
    chosen_q_list: List[float] = []
    all_cand_q_list: List[float] = []
    cand_q_std_list: List[float] = []
    chosen_ens_std_list: List[float] = []

    record_video = save_video_path is not None
    video_frames_per_env: List[List[np.ndarray]] = [[] for _ in range(num_envs)]
    saved_video_frames: List[np.ndarray] = []
    video_eps_saved = 0
    font = None
    if record_video:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
        except Exception:
            font = ImageFont.load_default()

    t0 = time.perf_counter()
    total_env_steps = 0

    while len(all_successes) < num_episodes:
        envs_needing = [e for e in range(num_envs) if len(action_buffers[e]) == 0]
        if envs_needing:
            sub_batch = {k: v[envs_needing] for k, v in obs.items()}
            obs_cond_sub = encode_obs_cond(policy, sub_batch)  # (M, D_obs)
            actions_env, actions_norm = sample_n_action_chunks_from_obs_cond(
                policy=policy,
                obs_cond=obs_cond_sub,
                num_candidates=1 if zero_sampling else num_candidates,
                n_action_steps=n_action_steps,
                zero_sampling=zero_sampling,
                noise_std=noise_std,
                max_microbatch=max_microbatch,
            )  # (M, N, H, D)

            M, N, H, D = actions_norm.shape
            if (not zero_sampling) and N > 1:
                obs_rep = obs_cond_sub.unsqueeze(1).expand(M, N, -1).reshape(M * N, -1)
                act_flat = actions_norm.reshape(M * N, H * D)

                # Micro-batched critic scoring for VRAM safety
                scores_parts, means_parts, stds_parts = [], [], []
                for start in range(0, M * N, max_microbatch):
                    end = min(start + max_microbatch, M * N)
                    s_mb, m_mb, sd_mb = critic.score(
                        obs_rep[start:end], act_flat[start:end], mode=score_mode, lcb_beta=lcb_beta
                    )
                    scores_parts.append(s_mb)
                    means_parts.append(m_mb)
                    stds_parts.append(sd_mb)

                scores = torch.cat(scores_parts, dim=0).reshape(M, N)
                means = torch.cat(means_parts, dim=0).reshape(M, N)
                stds = torch.cat(stds_parts, dim=0).reshape(M, N)

                best_idx = scores.argmax(dim=1)  # (M,)
                row_idx = torch.arange(M, device=actions_env.device)
                chosen_env_actions = actions_env[row_idx, best_idx]  # (M, H, D)

                chosen_q = means[row_idx, best_idx]
                chosen_std = stds[row_idx, best_idx]
                chosen_q_list.append(float(chosen_q.mean().item()))
                all_cand_q_list.append(float(means.mean().item()))
                cand_q_std_list.append(float(means.std(dim=1, unbiased=False).mean().item()))
                chosen_ens_std_list.append(float(chosen_std.mean().item()))
            else:
                chosen_env_actions = actions_env[:, 0]  # (M, H, D)
                # Still log critic Q on the single executed chunk for fair comparison
                _, means_1, stds_1 = critic.score(
                    obs_cond_sub, actions_norm[:, 0].reshape(M, H * D), mode=score_mode, lcb_beta=lcb_beta
                )
                chosen_q_list.append(float(means_1.mean().item()))
                all_cand_q_list.append(float(means_1.mean().item()))
                cand_q_std_list.append(0.0)
                chosen_ens_std_list.append(float(stds_1.mean().item()))

            for i, e in enumerate(envs_needing):
                action_buffers[e].extend(chosen_env_actions[i])

        step_actions = torch.stack([action_buffers[e].popleft() for e in range(num_envs)], dim=0)
        obs, rewards, terminated, truncated, _ = env.step(step_actions)
        total_env_steps += num_envs

        if record_video and video_eps_saved < max_video_episodes:
            frames = env.render()
            if frames is not None:
                for e in range(min(num_envs, len(frames))):
                    if ep_steps[e] % 2 == 0:
                        video_frames_per_env[e].append(frames[e])

        for e in range(num_envs):
            r = float(rewards[e].item())
            is_done = bool(terminated[e].item() or truncated[e].item())
            ep_returns[e] += r
            ep_steps[e] += 1

            if is_done:
                is_succ = 1 if ep_returns[e] > 0.5 else 0
                if len(all_successes) < num_episodes:
                    all_successes.append(is_succ)
                    all_lengths.append(ep_steps[e])

                if record_video and video_eps_saved < max_video_episodes and video_frames_per_env[e]:
                    for f_idx, fr in enumerate(video_frames_per_env[e]):
                        saved_video_frames.append(
                            _annotate_frame(fr, video_title, f_idx * 2, bool(is_succ), font=font)
                        )
                    video_eps_saved += 1

                video_frames_per_env[e] = []
                action_buffers[e].clear()
                ep_returns[e] = 0.0
                ep_steps[e] = 0

    elapsed = time.perf_counter() - t0
    if record_video and saved_video_frames and save_video_path is not None:
        save_video_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(save_video_path), saved_video_frames, fps=20)

    sr = float(np.mean(all_successes))
    se = float(np.sqrt(sr * (1.0 - sr) / len(all_successes)))
    chosen_q_mean = float(np.mean(chosen_q_list)) if chosen_q_list else 0.0
    all_cand_q_mean = float(np.mean(all_cand_q_list)) if all_cand_q_list else 0.0

    return {
        "episodes": len(all_successes),
        "successes": int(np.sum(all_successes)),
        "success_rate": sr,
        "success_rate_se": se,
        "avg_episode_length": float(np.mean(all_lengths)),
        "chosen_q_mean": chosen_q_mean,
        "all_cand_q_mean": all_cand_q_mean,
        "q_gain_over_mean": chosen_q_mean - all_cand_q_mean,
        "cand_q_std_mean": float(np.mean(cand_q_std_list)) if cand_q_std_list else 0.0,
        "chosen_ens_std_mean": float(np.mean(chosen_ens_std_list)) if chosen_ens_std_list else 0.0,
        "fps": total_env_steps / max(elapsed, 1e-6),
        "elapsed_sec": elapsed,
    }


def write_summary(rows: List[dict], out_dir: Path, cfg: EvalBoNConfig) -> None:
    csv_path = out_dir / "best_of_n_results.csv"
    json_path = out_dir / "best_of_n_results.json"
    md_path = out_dir / "best_of_n_summary.md"

    fieldnames = [
        "critic_label",
        "score_mode",
        "lcb_beta",
        "noise_std",
        "sampling_mode",
        "N",
        "episodes",
        "successes",
        "success_rate",
        "success_rate_se",
        "avg_episode_length",
        "chosen_q_mean",
        "q_gain_over_mean",
        "cand_q_std_mean",
        "chosen_ens_std_mean",
        "vit_ms",
        "flow_ms",
        "q_ms",
        "total_chunk_ms",
        "effective_ctrl_hz",
        "fps",
        "elapsed_sec",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # Find reference SRs
    zero_sr = next((r["success_rate"] for r in rows if r["sampling_mode"] == "zero_sampling"), None)
    n1_sr = next((r["success_rate"] for r in rows if r["sampling_mode"] == "best_of_n" and r["N"] == 1), None)

    lines = [
        f"# Track 3 — Best-of-N Q-Critic Test-Time Scaling (`{cfg.task}`)",
        "",
        f"- **Policy Checkpoint:** `{cfg.checkpoint_path}` (`use_ema={cfg.use_ema}`, `H={cfg.n_action_steps}`)",
        f"- **Q-Critic:** `{cfg.critic_label}` (`score_mode={cfg.score_mode}`, `lcb_beta={cfg.lcb_beta}`, `noise_std={cfg.noise_std}`)",
        f"- **Episodes per point:** `{cfg.num_episodes}` (nominal physics)",
        "",
        "| Mode | N | Success Rate (%) | SE (%) | Δ vs N=1 | Δ vs Zero | Avg Len | Chosen Q | Q Gain | Cand Q Std | Ens Std | Chunk Latency (ms) | Ctrl Freq (Hz) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        sr_pct = 100.0 * r["success_rate"]
        se_pct = 100.0 * r["success_rate_se"]
        d_n1 = f"{100.0 * (r['success_rate'] - n1_sr):+.1f}%" if n1_sr is not None else "—"
        d_zero = f"{100.0 * (r['success_rate'] - zero_sr):+.1f}%" if zero_sr is not None else "—"
        lines.append(
            f"| `{r['sampling_mode']}` | {r['N']} | **{sr_pct:.1f}%** | ±{se_pct:.1f}% | "
            f"{d_n1} | {d_zero} | {r['avg_episode_length']:.1f} | "
            f"{r['chosen_q_mean']:.3f} | {r['q_gain_over_mean']:+.3f} | {r['cand_q_std_mean']:.4f} | "
            f"{r['chosen_ens_std_mean']:.4f} | {r['total_chunk_ms']:.1f} | {r['effective_ctrl_hz']:.1f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(cfg: EvalBoNConfig) -> None:
    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vid_dir = out_dir / "videos"

    logger.info(f"Loading frozen policy from {cfg.checkpoint_path} (use_ema={cfg.use_ema})...")
    policy = load_policy(Path(cfg.checkpoint_path), device=str(device), load_ema=cfg.use_ema)
    policy.eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    policy.config.n_action_steps = cfg.n_action_steps

    logger.info(f"Loading Q-Critic from {cfg.critic_checkpoint_path}...")
    critic, critic_payload = load_q_critic_checkpoint(cfg.critic_checkpoint_path, device)
    ds_meta = critic_payload.get("dataset_metadata", {})
    if "n_action_steps" in ds_meta:
        assert int(ds_meta["n_action_steps"]) == cfg.n_action_steps, (
            f"Mismatch: critic trained on H={ds_meta['n_action_steps']} vs eval H={cfg.n_action_steps}"
        )
    logger.info(
        f"Loaded {cfg.critic_label} (K={critic.num_ensembles}, score_mode={cfg.score_mode}, "
        f"best val Spearman={critic_payload.get('best_val_metrics', {}).get('val_spearman_mc', 0.0):.4f})"
    )

    expected_image_keys = [
        k.replace("observation.images.", "") for k in policy.config.image_features
    ]
    env = create_vectorized_env(
        env_name=cfg.task,
        num_envs=cfg.num_envs,
        device=str(device),
        camera_size=cfg.camera_size,
        render_size=(240, 320),
        video_key="agentview",
        debug=cfg.debug,
        expected_image_keys=expected_image_keys,
    )

    rows: List[dict] = []
    try:
        # Grab a real B=1 observation for exact GPU latency profiling
        obs_sample, _ = env.reset()
        sample_obs_b1 = {k: v[:1] for k, v in obs_sample.items()}
        logger.info("Benchmarking B=1 GPU inference latency across N...")
        lat_map = benchmark_single_robot_latency(
            policy=policy,
            critic=critic,
            sample_obs_b1=sample_obs_b1,
            n_candidates_list=cfg.n_candidates_list,
            n_action_steps=cfg.n_action_steps,
            score_mode=cfg.score_mode,
            lcb_beta=cfg.lcb_beta,
            trials=cfg.latency_trials,
            max_microbatch=cfg.max_microbatch,
        )
        for k, v in lat_map.items():
            logger.info(
                f"  Latency [N={k:>4s}]: ViT={v['vit_ms']:.2f}ms | Flow={v['flow_ms']:.2f}ms | "
                f"Q={v['q_ms']:.2f}ms | Total={v['total_chunk_ms']:.2f}ms ({v['effective_ctrl_hz']:.1f} Hz)"
            )

        # 1. Zero-sampling reference
        if cfg.eval_zero_sampling:
            set_seed(cfg.seed)
            logger.info(f"--> Evaluating zero_sampling=True reference ({cfg.num_episodes} eps)...")
            vid_path = vid_dir / "zero_sampling.mp4" if cfg.save_videos else None
            m = evaluate_mode(
                policy=policy,
                critic=critic,
                env=env,
                num_episodes=cfg.num_episodes,
                n_action_steps=cfg.n_action_steps,
                num_candidates=1,
                zero_sampling=True,
                score_mode=cfg.score_mode,
                lcb_beta=cfg.lcb_beta,
                noise_std=0.0,
                max_microbatch=cfg.max_microbatch,
                save_video_path=vid_path,
                video_title=f"{cfg.critic_label} | zero_sampling",
            )
            row = {
                "critic_label": cfg.critic_label,
                "score_mode": cfg.score_mode,
                "lcb_beta": cfg.lcb_beta,
                "noise_std": 0.0,
                "sampling_mode": "zero_sampling",
                "N": 1,
                **m,
                **lat_map["zero"],
            }
            rows.append(row)
            write_summary(rows, out_dir, cfg)
            logger.info(
                f"    [zero_sampling] SR={100.0*m['success_rate']:.1f}% ± {100.0*m['success_rate_se']:.1f}% "
                f"({m['successes']}/{m['episodes']}) | AvgLen={m['avg_episode_length']:.1f} | "
                f"Q={m['chosen_q_mean']:.3f}"
            )

        # 2. Best-of-N sweep (strictly zero_sampling=False)
        max_n = max(cfg.n_candidates_list)
        for N in cfg.n_candidates_list:
            set_seed(cfg.seed)
            logger.info(
                f"--> Evaluating Best-of-N (zero_sampling=False, N={N}, mode={cfg.score_mode}, "
                f"{cfg.num_episodes} eps)..."
            )
            save_this_vid = cfg.save_videos and (N in (1, max_n))
            vid_path = vid_dir / f"best_of_N_{N}_{cfg.score_mode}.mp4" if save_this_vid else None
            m = evaluate_mode(
                policy=policy,
                critic=critic,
                env=env,
                num_episodes=cfg.num_episodes,
                n_action_steps=cfg.n_action_steps,
                num_candidates=N,
                zero_sampling=False,
                score_mode=cfg.score_mode,
                lcb_beta=cfg.lcb_beta,
                noise_std=cfg.noise_std,
                max_microbatch=cfg.max_microbatch,
                save_video_path=vid_path,
                video_title=f"{cfg.critic_label} | BoN N={N} ({cfg.score_mode}, s={cfg.noise_std})",
            )
            row = {
                "critic_label": cfg.critic_label,
                "score_mode": cfg.score_mode,
                "lcb_beta": cfg.lcb_beta,
                "noise_std": cfg.noise_std,
                "sampling_mode": "best_of_n",
                "N": N,
                **m,
                **lat_map[str(N)],
            }
            rows.append(row)
            write_summary(rows, out_dir, cfg)
            logger.info(
                f"    [BoN N={N:2d}] SR={100.0*m['success_rate']:.1f}% ± {100.0*m['success_rate_se']:.1f}% "
                f"({m['successes']}/{m['episodes']}) | AvgLen={m['avg_episode_length']:.1f} | "
                f"ChosenQ={m['chosen_q_mean']:.3f} (gain={m['q_gain_over_mean']:+.3f}, "
                f"candStd={m['cand_q_std_mean']:.4f}, ensStd={m['chosen_ens_std_mean']:.4f}) | "
                f"Chunk={lat_map[str(N)]['total_chunk_ms']:.1f}ms"
            )
    finally:
        env.close()

    logger.info(f"Track 3 evaluation complete! Summary saved to {out_dir / 'best_of_n_summary.md'}")


if __name__ == "__main__":
    main(tyro.cli(EvalBoNConfig, config=(tyro.conf.FlagConversionOff,)))
