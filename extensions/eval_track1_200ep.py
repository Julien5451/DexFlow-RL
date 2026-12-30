#!/usr/bin/env python
"""
Track 1 — Unified 200-Episode Dual-Mode (Zero + Random Sampling) Evaluator on TwoArmThreading.

Evaluates cleanly separated apple-to-apple tables:
  - Suite `main` (@ 7.20M): Base BC (H=8 native & H=16 RL-start), FPO++ @ 7.20M (H=16), Vanilla FPO @ 7.20M (H=16)
  - Suite `ablation` (@ 2.40M): FPO++ @ 2.40M (H=16), ASPO @ 2.40M (H=16), Vanilla FPO @ 2.40M (H=16)

Reuses a single 15-env AsyncVectorEnv across all checkpoints for speed, saves incremental
CSV/JSON/Markdown results after every cell, and records sample videos.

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
from dataclasses import dataclass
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
class CheckpointEntry:
    suite: str             # "main_7.2M" or "ablation_2.4M"
    label: str
    checkpoint_path: str
    load_ema: bool
    n_action_steps: int


@dataclass
class EvalTrack1Config:
    task: str = "TwoArmThreading"
    suite: str = "all"     # "all", "main", "ablation"
    num_episodes: int = 200
    num_envs: int = 15
    camera_size: int = 84
    seed: int = 0
    save_videos: bool = True
    runs_root: str = "/root/autodl-tmp/FPO++/storage/runs"
    base_bc_path: str = "downloaded_checkpoints/6vqrn614_step_10000"
    output_dir: str = "/root/autodl-tmp/FPO++/storage/runs/track1_threading_eval200"
    device: str = "cuda"
    debug: bool = False


def build_entries(cfg: EvalTrack1Config) -> List[CheckpointEntry]:
    rr = Path(cfg.runs_root)
    main_entries = [
        CheckpointEntry("main_7.2M", "Base_BC_H8_native", cfg.base_bc_path, True, 8),
        CheckpointEntry("main_7.2M", "Base_BC_H16_init", cfg.base_bc_path, True, 16),
        CheckpointEntry("main_7.2M", "FPO++_7.20M", str(rr / "track1_threading_fpo++_s0/checkpoints/step_7200000"), False, 16),
        CheckpointEntry("main_7.2M", "Vanilla_FPO_7.20M", str(rr / "track1_threading_vanilla_fpo_s0/checkpoints/step_7200000"), False, 16),
    ]
    ablation_entries = [
        CheckpointEntry("ablation_2.4M", "FPO++_2.40M", str(rr / "track1_threading_fpo++_s0/checkpoints/step_2400000"), False, 16),
        CheckpointEntry("ablation_2.4M", "ASPO_2.40M", str(rr / "track1_threading_aspo_s0/checkpoints/step_2400000"), False, 16),
        CheckpointEntry("ablation_2.4M", "Vanilla_FPO_2.40M", str(rr / "track1_threading_vanilla_fpo_s0/checkpoints/step_2400000"), False, 16),
    ]
    aspo_72m_entries = [
        CheckpointEntry("ablation_2.4M", "ASPO_2.40M_clean", str(rr / "track1_threading_aspo_s0/checkpoints/step_2400000"), False, 16),
        CheckpointEntry("main_7.2M", "ASPO_7.20M_clean", str(rr / "track1_threading_aspo_s0/checkpoints/step_7200000"), False, 16),
    ]
    if cfg.suite == "main":
        selected = main_entries
    elif cfg.suite == "ablation":
        selected = ablation_entries
    elif cfg.suite == "all":
        selected = main_entries + ablation_entries
    elif cfg.suite == "aspo_7.2M":
        selected = aspo_72m_entries
    else:
        raise ValueError(f"Unknown suite '{cfg.suite}'. Expected one of: all, main, ablation, aspo_7.2M")
    return selected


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
def eval_one_mode(
    policy,
    env,
    num_episodes: int,
    n_action_steps: int,
    zero_sampling: bool,
    save_video_path: Optional[Path] = None,
    max_video_episodes: int = 3,
    video_title: str = "",
) -> Dict[str, float]:
    policy.eval()
    policy.config.n_action_steps = n_action_steps
    num_envs = env.num_envs
    policy.init_action_buffers(num_envs)
    obs, _ = env.reset()
    policy.reset()

    ep_steps = [0] * num_envs
    ep_returns = [0.0] * num_envs
    all_successes: List[int] = []
    all_lengths: List[int] = []

    record_video = save_video_path is not None and max_video_episodes > 0
    video_writer = None
    recorded_eps = 0
    env0_frames: List[np.ndarray] = []
    font = None
    if record_video:
        save_video_path.parent.mkdir(parents=True, exist_ok=True)
        video_writer = imageio.get_writer(save_video_path.as_posix(), fps=20)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
        except Exception:
            font = ImageFont.load_default()

    total_steps = 0
    t0 = time.perf_counter()

    while len(all_successes) < num_episodes:
        action, _ = policy.select_action(obs, zero_sampling=zero_sampling, sde_sampling=False)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_steps += num_envs

        if record_video and recorded_eps < max_video_episodes:
            frames = env.render()
            if frames is not None and len(frames) > 0:
                env0_frames.append(frames[0])

        done = terminated | truncated
        for i in range(num_envs):
            ep_steps[i] += 1
            ep_returns[i] += float(reward[i].item())

        if any(done):
            done_ids = torch.where(done)[0]
            policy.reset(env_ids=done_ids)
            for idx_t in done_ids:
                idx = int(idx_t.item())
                is_success = ep_returns[idx] > 0.5
                if len(all_successes) < num_episodes:
                    all_successes.append(int(is_success))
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
        "successes": int(np.sum(all_successes)),
        "success_rate": sr,
        "success_rate_se": se,
        "avg_episode_length": float(np.mean(all_lengths)),
        "fps": total_steps / max(elapsed, 1e-6),
        "elapsed_sec": elapsed,
    }


def write_summary(rows: List[dict], out_dir: Path, cfg: EvalTrack1Config) -> None:
    csv_path = out_dir / "track1_eval200_results.csv"
    json_path = out_dir / "track1_eval200_results.json"
    md_path = out_dir / "track1_eval200_summary.md"

    fieldnames = [
        "suite",
        "label",
        "n_action_steps",
        "load_ema",
        "sampling_mode",
        "episodes",
        "successes",
        "success_rate",
        "success_rate_se",
        "avg_episode_length",
        "fps",
        "elapsed_sec",
        "checkpoint_path",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # Build paired Zero + Random Markdown tables grouped by suite
    lines = [
        f"# Track 1 — Unified {cfg.num_episodes}-Episode Dual-Mode Evaluation (`{cfg.task}`)",
        "",
        f"- **Episodes per mode:** `{cfg.num_episodes}` | **Seed:** `{cfg.seed}` | **Envs:** `{cfg.num_envs}`",
        "",
    ]

    for suite_name, heading in [
        ("main_7.2M", "## Table 1: Main Benchmark (`@ 7.20M` Steps vs. Base BC Reference)"),
        ("ablation_2.4M", "## Table 2: Controlled ASPO Mechanism Ablation (`@ 2.40M` Steps — Strict Apple-to-Apple)"),
    ]:
        s_rows = [r for r in rows if r["suite"] == suite_name]
        if not s_rows:
            continue
        lines.append(heading)
        lines.append("")
        lines.append("| Policy | `H` | Zero-Sampling SR (%) | Zero AvgLen | Random-Sampling SR (%) | Random AvgLen | Zero - Random Gap |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")

        seen_labels: List[str] = []
        for r in s_rows:
            if r["label"] not in seen_labels:
                seen_labels.append(r["label"])

        for lbl in seen_labels:
            rz = next((r for r in s_rows if r["label"] == lbl and r["sampling_mode"] == "zero"), None)
            rr = next((r for r in s_rows if r["label"] == lbl and r["sampling_mode"] == "random"), None)
            h = rz["n_action_steps"] if rz else rr["n_action_steps"]
            z_str = f"**{100*rz['success_rate']:.1f}%** ±{100*rz['success_rate_se']:.1f}%" if rz else "—"
            zl_str = f"{rz['avg_episode_length']:.1f}" if rz else "—"
            r_str = f"**{100*rr['success_rate']:.1f}%** ±{100*rr['success_rate_se']:.1f}%" if rr else "—"
            rl_str = f"{rr['avg_episode_length']:.1f}" if rr else "—"
            gap_str = f"{100*(rz['success_rate'] - rr['success_rate']):+.1f}%" if (rz and rr) else "—"
            lines.append(f"| `{lbl}` | {h} | {z_str} | {zl_str} | {r_str} | {rl_str} | {gap_str} |")
        lines.append("")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(cfg: EvalTrack1Config) -> None:
    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vid_dir = out_dir / "videos"

    entries = build_entries(cfg)
    # Filter to existing checkpoints (fail loudly if none exist)
    valid_entries: List[CheckpointEntry] = []
    for e in entries:
        p = Path(e.checkpoint_path)
        if not p.exists():
            logger.warning(f"Skipping missing checkpoint: {e.label} ({p})")
            continue
        valid_entries.append(e)
    if not valid_entries:
        raise FileNotFoundError("No valid checkpoints found to evaluate!")

    # Load first policy briefly to infer expected image keys
    first_pol = load_policy(Path(valid_entries[0].checkpoint_path), device=str(device), load_ema=valid_entries[0].load_ema)
    expected_image_keys = [k.replace("observation.images.", "") for k in first_pol.config.image_features]
    del first_pol
    torch.cuda.empty_cache()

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
        for entry in valid_entries:
            logger.info("=" * 80)
            logger.info(
                f"Loading [{entry.suite}] {entry.label} (H={entry.n_action_steps}, ema={entry.load_ema}) "
                f"from {entry.checkpoint_path}"
            )
            policy = load_policy(Path(entry.checkpoint_path), device=str(device), load_ema=entry.load_ema)
            policy.eval()

            for mode_name, zero_flag in [("zero", True), ("random", False)]:
                set_seed(cfg.seed)
                logger.info(f"  --> Evaluating {entry.label} | {mode_name} ({cfg.num_episodes} eps)...")
                vid_path = vid_dir / f"{entry.label}_{mode_name}.mp4" if cfg.save_videos else None
                m = eval_one_mode(
                    policy=policy,
                    env=env,
                    num_episodes=cfg.num_episodes,
                    n_action_steps=entry.n_action_steps,
                    zero_sampling=zero_flag,
                    save_video_path=vid_path,
                    max_video_episodes=2 if vid_path else 0,
                    video_title=f"{entry.label} | {mode_name}",
                )
                row = {
                    "suite": entry.suite,
                    "label": entry.label,
                    "n_action_steps": entry.n_action_steps,
                    "load_ema": entry.load_ema,
                    "sampling_mode": mode_name,
                    "checkpoint_path": entry.checkpoint_path,
                    **m,
                }
                rows.append(row)
                write_summary(rows, out_dir, cfg)
                logger.info(
                    f"      [{entry.label} | {mode_name}] SR={100*m['success_rate']:.1f}% ± "
                    f"{100*m['success_rate_se']:.1f}% ({m['successes']}/{m['episodes']}) | "
                    f"AvgLen={m['avg_episode_length']:.1f} | FPS={m['fps']:.1f} | {m['elapsed_sec']:.1f}s"
                )

            del policy
            torch.cuda.empty_cache()
    finally:
        env.close()

    logger.info("=" * 80)
    logger.info(f"Track 1 200-ep evaluation COMPLETE! Summary saved to {out_dir / 'track1_eval200_summary.md'}")
    print("\n" + (out_dir / "track1_eval200_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main(tyro.cli(EvalTrack1Config, config=(tyro.conf.FlagConversionOff,)))
