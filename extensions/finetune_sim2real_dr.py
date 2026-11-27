#!/usr/bin/env python
"""
Track 2B.3 — Sim2Real Domain Randomization & Multi-View Camera Dropout RL Fine-Tuning.

Resumes from a converged nominal FPO++ checkpoint (e.g., TwoArmBoxCleanup step_960000 /
checkpoints/latest) and fine-tunes with FPO++ under:
  - Multi-view camera modality dropout & random/center patch cutout on `agentview`
    (forcing fusion of bimanual wrist cameras `robot0/1_eye_in_hand` + proprioception)
  - Physical domain randomization (contact friction, movable lid mass/inertia)
  - Actuator/motor domain randomization (wrist OSC kp/kd, Inspire finger kp, motor lag)
  - Proprioceptive noise & per-episode calibration bias

Reuses `extensions/finetune_online_rl_diag.py` cleanly without modifying `fpo-control/`.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import tyro

EXT_DIR = str(Path(__file__).resolve().parent)
if EXT_DIR not in sys.path:
    sys.path.insert(0, EXT_DIR)

REPO_MANIP_DIR = os.environ.get(
    "FPO_MANIP_DIR",
    str(Path(__file__).resolve().parent.parent / "fpo-control" / "manipulation_experiments"),
)
if REPO_MANIP_DIR not in sys.path:
    sys.path.insert(0, REPO_MANIP_DIR)

import finetune_online_rl_diag as fpo_diag
from sim2real_env import (
    Sim2RealSpec,
    build_default_dr_train_spec,
    create_sim2real_vectorized_env,
)

logger = logging.getLogger(__name__)


@dataclass
class Sim2RealDRFlowPPOConfig(fpo_diag.FlowPPOConfig):
    """Extends FlowPPOConfig with explicit Sim2Real DR + Multi-View Camera Dropout parameters."""

    # Multi-view visual augmentation / modality dropout & nominal anchor
    dr_clean_episode_prob: float = 0.20
    dr_agentview_patch_prob: float = 0.25
    dr_agentview_drop_prob: float = 0.12
    dr_wrist_patch_prob: float = 0.10
    dr_patch_min: int = 20
    dr_patch_max: int = 36

    # Physics / motor / proprioceptive DR toggles & ranges
    dr_enable_physics: bool = True
    dr_friction_min: float = 0.30
    dr_friction_max: float = 1.20
    dr_mass_min: float = 0.70
    dr_mass_max: float = 3.50

    dr_enable_motor: bool = True
    dr_kp_min: float = 0.65
    dr_kp_max: float = 1.30
    dr_motor_lag_max: float = 0.35

    dr_enable_proprio: bool = True
    dr_proprio_prob: float = 0.50
    dr_proprio_pos_std: float = 0.004
    dr_proprio_quat_std: float = 0.012
    dr_proprio_qpos_std: float = 0.030
    dr_proprio_pos_bias_std: float = 0.004
    dr_proprio_qpos_bias_std: float = 0.025


def build_spec_from_cfg(cfg: Sim2RealDRFlowPPOConfig) -> Sim2RealSpec:
    spec = build_default_dr_train_spec(
        clean_episode_prob=cfg.dr_clean_episode_prob,
        agentview_patch_prob=cfg.dr_agentview_patch_prob,
        agentview_drop_prob=cfg.dr_agentview_drop_prob,
        wrist_patch_prob=cfg.dr_wrist_patch_prob,
        enable_physics_dr=cfg.dr_enable_physics,
        enable_motor_dr=cfg.dr_enable_motor,
        enable_proprio_dr=cfg.dr_enable_proprio,
    )
    if cfg.dr_enable_physics:
        spec.friction_range = (cfg.dr_friction_min, cfg.dr_friction_max)
        spec.mass_range = (cfg.dr_mass_min, cfg.dr_mass_max)
    if cfg.dr_enable_motor:
        spec.arm_kp_range = (cfg.dr_kp_min, cfg.dr_kp_max)
        spec.hand_kp_range = (cfg.dr_kp_min, cfg.dr_kp_max)
        spec.motor_lag_range = (0.0, cfg.dr_motor_lag_max)
    if cfg.dr_enable_proprio:
        spec.proprio_dr_prob = cfg.dr_proprio_prob
        spec.proprio_pos_std = cfg.dr_proprio_pos_std
        spec.proprio_quat_std = cfg.dr_proprio_quat_std
        spec.proprio_qpos_std = cfg.dr_proprio_qpos_std
        spec.proprio_pos_bias_std = cfg.dr_proprio_pos_bias_std
        spec.proprio_qpos_bias_std = cfg.dr_proprio_qpos_bias_std
    spec.dr_patch_min = cfg.dr_patch_min
    spec.dr_patch_max = cfg.dr_patch_max
    return spec


def main(cfg: Sim2RealDRFlowPPOConfig):
    dr_spec = build_spec_from_cfg(cfg)

    rank = int(os.environ.get("RANK", "0"))
    if rank == 0 and cfg.output_dir is not None:
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "sim2real_dr_spec.json").write_text(json.dumps(asdict(dr_spec), indent=2))
        logger.info(f"[Track 2B DR] Saved Sim2Real DR spec to {out_dir / 'sim2real_dr_spec.json'}")
        logger.info(f"[Track 2B DR] Active spec: {asdict(dr_spec)}")

    base_seed = int(cfg.seed) if cfg.seed is not None else 0

    def _create_dr_vectorized_env(
        env_name: str,
        num_envs: int,
        device: str = "cuda",
        camera_size: int = 84,
        video_key: str = "agentview",
        debug: bool = False,
        expected_image_keys=None,
        **kwargs,
    ):
        return create_sim2real_vectorized_env(
            env_name=env_name,
            num_envs=num_envs,
            spec=dr_spec,
            device=device,
            camera_size=camera_size,
            video_key=video_key,
            expected_image_keys=expected_image_keys,
            debug=debug,
            rng_seed=base_seed + rank * 1000,
        )

    # Inject Sim2Real DR environment factory into finetune_online_rl_diag
    fpo_diag.create_vectorized_env = _create_dr_vectorized_env
    fpo_diag.main(cfg)


if __name__ == "__main__":
    args_cli = tyro.cli(Sim2RealDRFlowPPOConfig, config=(tyro.conf.FlagConversionOff,))
    main(args_cli)
