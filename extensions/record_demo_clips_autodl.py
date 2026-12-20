#!/usr/bin/env python
"""
Optional AutoDL Video Recorder for Track 2B (Occlusion Recovery & 100ms Latency Alignment)
and Track 7 (Arm A vs Arm B / Arm C / Arm D1 under compound_occlude_slip).

Records crisp 320x240 MP4 rollout clips (3 episodes each) so you can drop them directly
into `extensions/build_demo_videos.py` to enrich the showcase reel with Track 7 & Track 2B clips.

Usage on AutoDL (RTX 4090):
  python extensions/record_demo_clips_autodl.py \
    --track7_root /root/autodl-tmp/FPO++/storage/runs/track7_visuotactile_audit_clean \
    --out_dir /root/autodl-tmp/FPO++/storage/demo_clips_extra
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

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

from tactile_env import TactileSim2RealSpec, create_tactile_vectorized_env
from tactile_policy import VisuoTactileFlowMatchingModel, load_visuotactile_policy

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", force=True)
logger = logging.getLogger(__name__)


def _annotate(frame: np.ndarray, title: str, step: int, ok: bool, font) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    col = (0, 255, 0) if ok else (255, 64, 64)
    draw.text((8, 8), title, fill=(255, 255, 255), font=font)
    draw.text((8, 22), f"Step {step} | {'SUCCESS' if ok else 'FAIL'}", fill=col, font=font)
    return np.array(img)


@torch.no_grad()
def record_clip(
    ckpt: Path,
    spec: TactileSim2RealSpec,
    out_mp4: Path,
    title: str,
    n_action_steps: int = 16,
    slice_start: int = 0,
    num_episodes: int = 3,
    device: str = "cuda",
    seed: int = 0,
) -> None:
    if not (ckpt / "policy" / "model.safetensors").exists():
        logger.warning(f"[SKIP] Missing checkpoint: {ckpt}")
        return
    pol = load_visuotactile_policy(ckpt, device=device, load_ema=False)
    pol.eval()
    pol.config.n_action_steps = n_action_steps
    is_vt = isinstance(pol.model, VisuoTactileFlowMatchingModel)

    env = create_tactile_vectorized_env(
        env_name="TwoArmBoxCleanup",
        num_envs=1,
        spec=spec,
        device=device,
        camera_size=84,
        render_size=(240, 320),
        expected_image_keys=["agentview_image", "robot0_eye_in_hand_image", "robot1_eye_in_hand_image"],
        debug=True,
        rng_seed=seed,
    )
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out_mp4.as_posix(), fps=20)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 10)
    except Exception:
        font = ImageFont.load_default()

    try:
        obs, _ = env.reset()
        q = deque()
        ep_done = 0
        ep_step = 0
        frames = []
        while ep_done < num_episodes:
            if not q:
                sub = {}
                for k, v in obs.items():
                    if k in ("observation.contact_metrics", "observation.privileged_tactile", "observation.privileged_torque"):
                        continue
                    if (not is_vt) and k in ("observation.tactile", "observation.torque"):
                        continue
                    sub[k] = v
                chunks, _ = pol.predict_action_chunk(sub, zero_sampling=True, sde_sampling=False)
                s0 = slice_start if ep_step > 0 else 0
                q.extend(chunks[0, s0:n_action_steps, :])

            act = q.popleft().unsqueeze(0)
            obs, rew, term, trunc, _ = env.step(act)
            frames.append(env.render()[0])
            ep_step += 1
            if bool((term | trunc)[0].item()):
                ok = float(rew[0].item()) == 1.0
                if frames:
                    frames.pop(-1)
                for idx, fr in enumerate(frames):
                    writer.append_data(_annotate(fr, f"{title} (Ep {ep_done+1})", idx + 1, ok, font))
                logger.info(f"  Recorded {out_mp4.name} Ep {ep_done+1}: {'SUCCESS' if ok else 'FAIL'} ({ep_step} steps)")
                ep_done += 1
                ep_step = 0
                frames = []
                q.clear()
    finally:
        writer.close()
        env.close()


@dataclass
class RecordClipsCfg:
    saved_root: str = "/root/autodl-tmp/FPO++/saved_policies"
    track7_root: str = "/root/autodl-tmp/FPO++/storage/runs/track7_visuotactile_audit_clean"
    out_dir: str = "/root/autodl-tmp/FPO++/storage/demo_clips_extra"
    num_episodes: int = 3
    seed: int = 0
    device: str = "cuda"


def main(cfg: RecordClipsCfg) -> None:
    saved = Path(cfg.saved_root)
    t7 = Path(cfg.track7_root)
    out = Path(cfg.out_dir)

    occ_spec = TactileSim2RealSpec(name="occ24", occlusion_mode="patch_agentview", patch_size=24)
    lat100_spec = TactileSim2RealSpec(name="lat100", obs_delay_steps=1, act_delay_steps=1)
    comp_spec = TactileSim2RealSpec(
        name="compound_occlude_slip", occlusion_mode="patch_agentview", patch_size=24, friction_scale=0.25, mass_scale=2.5
    )

    jobs = [
        (saved / "boxcleanup_sim2real_fpo++_1.68M", occ_spec, out / "track2b_dr_occ24_pass.mp4", "Track2B DR | Occ 24px", 16, 0),
        (saved / "boxcleanup_fpo++_960k", lat100_spec, out / "track2b_lat100_raw.mp4", "FPO++ 960k | 100ms Raw [0:16]", 16, 0),
        (saved / "boxcleanup_fpo++_960k", lat100_spec, out / "track2b_lat100_aligned.mp4", "FPO++ 960k | 100ms Align [2:16]", 16, 2),
        (t7 / "armA_vision_dr/checkpoints/best", comp_spec, out / "track7_armA_occ_slip.mp4", "Track7 ArmA VisionDR | Occ+Slip", 16, 0),
        (t7 / "armB_asym_critic/checkpoints/best", comp_spec, out / "track7_armB_occ_slip.mp4", "Track7 ArmB AsymCritic | Occ+Slip", 16, 0),
        (t7 / "armC_visuotactile_dr/checkpoints/best", comp_spec, out / "track7_armC_occ_slip.mp4", "Track7 ArmC VisuoTac | Occ+Slip", 16, 0),
        (t7 / "armD_distill/students/ArmD1_VisionOnly_Student", comp_spec, out / "track7_armD1_occ_slip.mp4", "Track7 ArmD1 Student | Occ+Slip", 16, 0),
    ]
    for ckpt, spec, mp4, title, h, s0 in jobs:
        logger.info(f"Recording {mp4.name} ...")
        record_clip(ckpt, spec, mp4, title, n_action_steps=h, slice_start=s0, num_episodes=cfg.num_episodes, device=cfg.device, seed=cfg.seed)


if __name__ == "__main__":
    main(tyro.cli(RecordClipsCfg, config=(tyro.conf.FlagConversionOff,)))
