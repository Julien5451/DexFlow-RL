#!/usr/bin/env python
"""
P0 Experiment 3 — Hardware-Deployable 6-Tier Tactile Observation Wrapper &
Sensor Non-Ideality Simulator (`TwoArmBoxCleanup`, 24-DoF Inspire Hands).

Eliminates ALL simulation-only privileged assumptions present in Track 7's oracle `tactile_env.py`:
  1. NO ground-truth friction coefficient `mu` (replaces `ft / (mu * fn)` with raw `(fn, ft)` and
     hardware-observable apparent shear ratio `ft / (fn + 0.5)` + temporal deltas).
  2. NO target-object geom ID filtering (reports ALL non-self external contacts — table, box, lid,
     or unknown obstacles — exactly like real tactile skins).
  3. NO exact 3D contact coordinates `con.pos` (for Tactile Array tier, projects contacts into a
     coarse finger-pad local `G x G` taxel grid with physical saturation & quantization).

6-Tier Progressive Deployability Ladder (all simultaneously computable for matched distillation):
  - `T0_vision_prop`       (  0D aux): Vision + Proprioception (baseline)
  - `T1_torque_only`       ( 48D aux): 24-DoF motor-current proxy `qfrc_actuator` + delta
  - `T2_normal_only`       ( 36D aux): 12 slots x 3 [flag, log_fn, delta_log_fn] (pressure-only skin)
  - `T3_normal_shear`      ( 72D aux): 12 slots x 6 [flag, log_fn, log_ft, app_ratio, d_fn, d_ft] (3-axis)
  - `T4_tactile_array`     (12*G*G*2): 12 slots x (G x G) pad-local taxel [log_fn, log_ft] (default G=2 -> 96D)
  - `T5_oracle_privileged` (156D aux): Track 7 full sim-privileged (true mu + obj ID + exact xyz + torque)

Hardware Non-Ideality Perturbations Supported:
  - Spatial taxel resolution (`grid_size` in {1, 2, 3})
  - Tactile-vs-encoder asynchronous time offset (`deploy_tactile_delay_steps` in {0, 1, 2} = 0/50/100ms)
  - Physical force saturation (`force_saturation_n`, e.g. 30N / 60N) & ADC quantization levels
  - Zero-point baseline drift (`deploy_bias_std`) & Gaussian measurement noise
  - Partial sensor / taxel failure (`deploy_taxel_drop_prob`, `deploy_slot_drop_prob`)
  - Unseen materials & heavy loads (friction 0.15x, mass 5.0x)

Does NOT modify any file inside `fpo-control/`.
"""

from __future__ import annotations

import logging
import os
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import gymnasium as gym
import mujoco
import numpy as np

EXT_DIR = str(Path(__file__).resolve().parent)
if EXT_DIR not in sys.path:
    sys.path.insert(0, EXT_DIR)

REPO_MANIP_DIR = os.environ.get(
    "FPO_MANIP_DIR",
    str(Path(__file__).resolve().parent.parent / "fpo-control" / "manipulation_experiments"),
)
if REPO_MANIP_DIR not in sys.path:
    sys.path.insert(0, REPO_MANIP_DIR)

from src.dexmg_env import VectorizedEnvWrapper
from tactile_env import (
    NUM_SLOTS,
    RAW_AUX_DIM,
    TACTILE_DIM,
    TORQUE_DIM,
    TactileSim2RealRobosuiteGymWrapper,
    TactileSim2RealSpec,
)

logger = logging.getLogger(__name__)

TactileTier = Literal[
    "T0_vision_prop",
    "T1_torque_only",
    "T2_normal_only",
    "T3_normal_shear",
    "T4_tactile_array",
    "T5_oracle_privileged",
]

T2_NORMAL_DIM = NUM_SLOTS * 3   # 36
T3_SHEAR_DIM = NUM_SLOTS * 6    # 72
DEFAULT_TAXEL_GRID = 2          # 2x2 taxels per slot -> 12 * 4 * 2 = 96D


def get_tier_dim(tier: TactileTier, taxel_grid: int = DEFAULT_TAXEL_GRID) -> int:
    if tier == "T0_vision_prop":
        return 0
    if tier == "T1_torque_only":
        return TORQUE_DIM  # 48
    if tier == "T2_normal_only":
        return T2_NORMAL_DIM  # 36
    if tier == "T3_normal_shear":
        return T3_SHEAR_DIM  # 72
    if tier == "T4_tactile_array":
        return NUM_SLOTS * (taxel_grid * taxel_grid) * 2  # 96 for G=2
    if tier == "T5_oracle_privileged":
        return RAW_AUX_DIM  # 156
    raise ValueError(f"Unknown tactile tier: {tier}")


def bin_contact_to_taxel(local_xyz: np.ndarray, grid_size: int, pad_half_extent: float) -> Tuple[int, int]:
    """Map a local link-frame 3D contact point onto a discrete `(gx, gy)` taxel index in `[0, G-1]^2`
    using the two largest-span tangential coordinates `(x, z)` normalized by `pad_half_extent`.
    """
    if grid_size <= 1:
        return 0, 0
    u = float(np.clip(local_xyz[0] / max(pad_half_extent, 1e-4), -0.999, 0.999))
    v = float(np.clip(local_xyz[2] / max(pad_half_extent, 1e-4), -0.999, 0.999))
    gx = int(np.floor((u + 1.0) * 0.5 * grid_size))
    gy = int(np.floor((v + 1.0) * 0.5 * grid_size))
    return int(np.clip(gx, 0, grid_size - 1)), int(np.clip(gy, 0, grid_size - 1))


def quantize_normalized(x: np.ndarray, levels: int) -> np.ndarray:
    """Simulate finite ADC bit depth (e.g., levels=64 for 6-bit, 256 for 8-bit; 0 disables)."""
    if levels <= 0:
        return x
    return np.round(x * float(levels)) / float(levels)


@dataclass
class DeployableTactileSpec(TactileSim2RealSpec):
    """Extends TactileSim2RealSpec with hardware-realistic tactile array & non-ideality parameters."""

    taxel_grid_size: int = DEFAULT_TAXEL_GRID  # G in {1, 2, 3}
    force_saturation_n: float = 80.0           # Hardware taxel saturation limit in Newtons
    contact_threshold_n: float = 0.25          # Minimum detectable normal force (deadband)
    adc_quant_levels: int = 0                  # 0 = float32; e.g. 64 = 6-bit tactile ADC
    # Deployable sensor non-idealities (applied strictly to T2/T3/T4)
    deploy_noise_std: float = 0.0              # Gaussian noise in normalized force space
    deploy_bias_std: float = 0.0               # Per-episode zero-point drift (even at zero load!)
    deploy_delay_steps: int = 0                # Async offset vs joint encoders (0/1/2 = 0/50/100 ms)
    deploy_delay_prob: float = 0.0             # Per-episode prob of 1-step async delay during DR
    deploy_slot_drop_prob: float = 0.0         # Whole finger/slot failure probability per episode
    deploy_taxel_drop_prob: float = 0.0        # Per-taxel dead-pixel probability per episode
    deploy_dr_prob: float = 1.0
    # Optional test-time resolution degradation (pool GxG -> 1x1 broadcast to test resolution sensitivity)
    degrade_array_to_1x1: bool = False


def build_deployable_train_dr_spec(taxel_grid: int = DEFAULT_TAXEL_GRID) -> DeployableTactileSpec:
    """Realistic training DR spec for collecting shared multi-tier datasets & training deployable students."""
    return DeployableTactileSpec(
        name="p0_exp3_deployable_dr_train",
        friction_range=(0.20, 1.10),
        mass_range=(0.80, 4.00),
        arm_kp_range=(0.65, 1.30),
        hand_kp_range=(0.65, 1.30),
        arm_kd_mode="same",
        motor_lag_range=(0.0, 0.30),
        proprio_pos_std=0.004,
        proprio_quat_std=0.012,
        proprio_qpos_std=0.030,
        proprio_pos_bias_std=0.004,
        proprio_qpos_bias_std=0.025,
        proprio_dr_prob=0.45,
        occlusion_mode="dr_multiview",
        clean_episode_prob=0.20,
        agentview_patch_prob=0.30,
        agentview_drop_prob=0.0,
        wrist_patch_prob=0.15,
        dr_patch_min=20,
        dr_patch_max=36,
        # Oracle/torque DR (for T1 & T5)
        tactile_fn_noise_std=0.04,
        tactile_ft_noise_std=0.04,
        tactile_slip_noise_std=0.05,
        tactile_pos_noise_std=0.04,
        tactile_bias_std=0.03,
        tactile_delay_prob=0.35,
        tactile_slot_drop_prob=0.10,
        tactile_dr_prob=0.80,
        torque_noise_std_nm=0.05,
        torque_bias_std_nm=0.04,
        torque_delay_prob=0.40,
        torque_joint_drop_prob=0.08,
        torque_dr_prob=0.80,
        # Deployable sensor DR (T2/T3/T4)
        taxel_grid_size=taxel_grid,
        force_saturation_n=80.0,
        contact_threshold_n=0.25,
        adc_quant_levels=128,
        deploy_noise_std=0.035,
        deploy_bias_std=0.025,
        deploy_delay_prob=0.35,
        deploy_slot_drop_prob=0.08,
        deploy_taxel_drop_prob=0.08,
        deploy_dr_prob=0.80,
    )


def build_deployable_eval_specs(taxel_grid: int = DEFAULT_TAXEL_GRID) -> List[DeployableTactileSpec]:
    """Comprehensive 9-scenario hardware-deployability & sensor non-ideality evaluation suite."""
    base_kwargs = dict(taxel_grid_size=taxel_grid, emit_contact_metrics=True)
    return [
        # --- Core & Unseen-Material Scenarios ---
        DeployableTactileSpec(name="nominal", **base_kwargs),
        DeployableTactileSpec(
            name="compound_occlude_slip",
            occlusion_mode="patch_agentview",
            patch_size=24,
            friction_scale=0.25,
            mass_scale=2.5,
            **base_kwargs,
        ),
        DeployableTactileSpec(
            name="unseen_material_ultraslip",
            occlusion_mode="patch_agentview",
            patch_size=24,
            friction_scale=0.15,  # Unseen below training min 0.20!
            mass_scale=3.5,
            **base_kwargs,
        ),
        DeployableTactileSpec(
            name="unseen_heavy_5.0x",
            mass_scale=5.0,       # Unseen above training max 4.0!
            **base_kwargs,
        ),
        # --- Hardware Sensor Non-Ideality Stress Tests (all on compound_occlude_slip baseline) ---
        DeployableTactileSpec(
            name="sensor_async_50ms",
            occlusion_mode="patch_agentview",
            patch_size=24,
            friction_scale=0.25,
            mass_scale=2.5,
            deploy_delay_steps=1,
            tactile_delay_steps=1,
            torque_delay_steps=1,
            **base_kwargs,
        ),
        DeployableTactileSpec(
            name="sensor_async_100ms",
            occlusion_mode="patch_agentview",
            patch_size=24,
            friction_scale=0.25,
            mass_scale=2.5,
            deploy_delay_steps=2,
            tactile_delay_steps=2,
            torque_delay_steps=2,
            **base_kwargs,
        ),
        DeployableTactileSpec(
            name="sensor_sat30N_drift",
            occlusion_mode="patch_agentview",
            patch_size=24,
            friction_scale=0.25,
            mass_scale=2.5,
            force_saturation_n=30.0,  # Hard saturation at 30N!
            adc_quant_levels=32,      # 5-bit coarse ADC
            deploy_noise_std=0.06,
            deploy_bias_std=0.08,     # Severe zero-point drift
            tactile_fn_noise_std=0.06,
            tactile_ft_noise_std=0.06,
            tactile_bias_std=0.08,
            torque_noise_std_nm=0.08,
            torque_bias_std_nm=0.08,
            **base_kwargs,
        ),
        DeployableTactileSpec(
            name="sensor_dropout_25pct",
            occlusion_mode="patch_agentview",
            patch_size=24,
            friction_scale=0.25,
            mass_scale=2.5,
            deploy_slot_drop_prob=0.25,
            deploy_taxel_drop_prob=0.25,
            tactile_slot_drop_prob=0.25,
            torque_joint_drop_prob=0.25,
            **base_kwargs,
        ),
        DeployableTactileSpec(
            name="sensor_res_degrade_1x1",
            occlusion_mode="patch_agentview",
            patch_size=24,
            friction_scale=0.25,
            mass_scale=2.5,
            degrade_array_to_1x1=True,
            **base_kwargs,
        ),
    ]


class DeployableTactileRobosuiteGymWrapper(TactileSim2RealRobosuiteGymWrapper):
    """Extends TactileSim2RealRobosuiteGymWrapper to emit hardware-deployable observations:
      - `observation.deploy_t2_normal` (36D)
      - `observation.deploy_t3_shear`  (72D)
      - `observation.deploy_t4_array`  (12 * G * G * 2)
    alongside `observation.torque` (T1, 48D) and `observation.tactile` (T5 oracle, 108D).
    """

    def __init__(self, *args, spec: Optional[DeployableTactileSpec] = None, rng_seed: int = 0, **kwargs):
        d_spec = spec if spec is not None else DeployableTactileSpec()
        super().__init__(*args, spec=d_spec, rng_seed=rng_seed, **kwargs)
        self.deploy_spec: DeployableTactileSpec = d_spec
        self._grid = int(d_spec.taxel_grid_size)
        self._t4_dim = get_tier_dim("T4_tactile_array", self._grid)

        spaces = dict(self.observation_space.spaces)
        spaces["observation.deploy_t2_normal"] = gym.spaces.Box(-10.0, 10.0, shape=(T2_NORMAL_DIM,), dtype=np.float32)
        spaces["observation.deploy_t3_shear"] = gym.spaces.Box(-10.0, 10.0, shape=(T3_SHEAR_DIM,), dtype=np.float32)
        spaces["observation.deploy_t4_array"] = gym.spaces.Box(-10.0, 10.0, shape=(self._t4_dim,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(spaces)

        # Temporal state & non-ideality state for deployable tactile channels
        self._prev_dep_log_fn = np.zeros(NUM_SLOTS, dtype=np.float32)
        self._prev_dep_log_ft = np.zeros(NUM_SLOTS, dtype=np.float32)
        self._ep_dep_noisy = False
        self._ep_dep_delay = 0
        self._ep_dep_slot_mask = np.ones(NUM_SLOTS, dtype=np.float32)
        self._ep_dep_taxel_mask = np.ones((NUM_SLOTS, self._grid, self._grid), dtype=np.float32)
        self._ep_dep_slot_bias = np.zeros((NUM_SLOTS, 2), dtype=np.float32)
        self._ep_dep_arr_bias = np.zeros((NUM_SLOTS, self._grid, self._grid, 2), dtype=np.float32)
        self._dep_t2_q: deque = deque()
        self._dep_t3_q: deque = deque()
        self._dep_t4_q: deque = deque()

    def _sample_deploy_dr(self) -> None:
        sp = self.deploy_spec
        is_clean = bool(getattr(self, "_ep_is_clean_anchor", False))
        self._ep_dep_noisy = (not is_clean) and (self._rng.random() < sp.deploy_dr_prob)

        if self._ep_dep_noisy and sp.deploy_bias_std > 0.0:
            self._ep_dep_slot_bias = self._rng.normal(0.0, sp.deploy_bias_std, size=(NUM_SLOTS, 2)).astype(np.float32)
            self._ep_dep_arr_bias = self._rng.normal(
                0.0, sp.deploy_bias_std, size=(NUM_SLOTS, self._grid, self._grid, 2)
            ).astype(np.float32)
        else:
            self._ep_dep_slot_bias.fill(0.0)
            self._ep_dep_arr_bias.fill(0.0)

        if self._ep_dep_noisy and sp.deploy_slot_drop_prob > 0.0:
            self._ep_dep_slot_mask = (self._rng.random(NUM_SLOTS) >= sp.deploy_slot_drop_prob).astype(np.float32)
        else:
            self._ep_dep_slot_mask.fill(1.0)

        if self._ep_dep_noisy and sp.deploy_taxel_drop_prob > 0.0:
            self._ep_dep_taxel_mask = (
                self._rng.random((NUM_SLOTS, self._grid, self._grid)) >= sp.deploy_taxel_drop_prob
            ).astype(np.float32)
        else:
            self._ep_dep_taxel_mask.fill(1.0)

        if sp.deploy_delay_steps > 0:
            self._ep_dep_delay = int(sp.deploy_delay_steps)
        elif self._ep_dep_noisy and sp.deploy_delay_prob > 0.0 and self._rng.random() < sp.deploy_delay_prob:
            self._ep_dep_delay = 1
        else:
            self._ep_dep_delay = 0

    def _compute_deployable_tiers(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract strictly hardware-obtainable T2/T3/T4 signals:
        NO true mu, NO task-object geom ID filtering, NO exact 3D contact coordinates!
        """
        self._ensure_tactile_cache()
        mj_model = self.env.sim.model._model
        mj_data = self.env.sim.data._data
        sp = self.deploy_spec
        G = self._grid

        fn_slot = np.zeros(NUM_SLOTS, dtype=np.float32)
        ft_slot = np.zeros(NUM_SLOTS, dtype=np.float32)
        taxel_fn = np.zeros((NUM_SLOTS, G, G), dtype=np.float32)
        taxel_ft = np.zeros((NUM_SLOTS, G, G), dtype=np.float32)

        for c_idx in range(int(mj_data.ncon)):
            con = mj_data.contact[c_idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            s1 = self._geom_to_slot.get(g1, -1)
            s2 = self._geom_to_slot.get(g2, -1)
            if s1 < 0 and s2 < 0:
                continue

            self._cf_buf[:] = 0.0
            mujoco.mj_contactForce(mj_model, mj_data, c_idx, self._cf_buf)
            fn = max(0.0, float(self._cf_buf[0]))
            ft = float(np.hypot(self._cf_buf[1], self._cf_buf[2]))
            cpos = con.pos

            for hand_gid, slot, other_gid in ((g1, s1, g2), (g2, s2, g1)):
                # Strictly hardware-faithful: ignore ONLY self-robot contacts; keep ALL external contacts
                # (table, box, lid, unknown objects) — NO _task_obj_gids cheat!
                if slot < 0 or (other_gid in self._robot_gids):
                    continue
                fn_slot[slot] += fn
                ft_slot[slot] += ft

                # Bin into finger/palm local pad taxel grid (NO exact xyz exposed!)
                bid = int(mj_model.geom_bodyid[hand_gid])
                b_pos = mj_data.xpos[bid]
                b_rotT = mj_data.xmat[bid].reshape(3, 3).T
                local_xyz = b_rotT @ (cpos - b_pos)
                is_palm = (slot % 6) == 5
                pad_ext = 0.055 if is_palm else 0.025
                gx, gy = bin_contact_to_taxel(local_xyz, G, pad_ext)
                taxel_fn[slot, gx, gy] += fn
                taxel_ft[slot, gx, gy] += ft

        # Apply physical saturation + deadband threshold
        sat = float(sp.force_saturation_n)
        fn_slot = np.minimum(fn_slot, sat)
        ft_slot = np.minimum(ft_slot, sat)
        taxel_fn = np.minimum(taxel_fn, sat)
        taxel_ft = np.minimum(taxel_ft, sat)

        flag = (fn_slot >= float(sp.contact_threshold_n)).astype(np.float32)
        log_fn = (np.log1p(fn_slot) / 5.0).astype(np.float32) * flag
        log_ft = (np.log1p(ft_slot) / 5.0).astype(np.float32) * flag

        # Hardware-observable apparent shear ratio (NO true friction coeff mu!)
        app_ratio = np.clip(ft_slot / (fn_slot + 0.5), 0.0, 2.0).astype(np.float32) * 0.5 * flag

        t4_fn = (np.log1p(taxel_fn) / 5.0).astype(np.float32)
        t4_ft = (np.log1p(taxel_ft) / 5.0).astype(np.float32)
        t4_fn *= (taxel_fn >= float(sp.contact_threshold_n)).astype(np.float32)
        t4_ft *= (taxel_fn >= float(sp.contact_threshold_n)).astype(np.float32)

        # Apply hardware noise, zero-point drift (real sensors drift even at zero load!), & ADC quantization
        if self._ep_dep_noisy:
            if sp.deploy_noise_std > 0.0:
                log_fn = np.clip(log_fn + self._rng.normal(0.0, sp.deploy_noise_std, size=NUM_SLOTS), 0.0, 2.0).astype(np.float32)
                log_ft = np.clip(log_ft + self._rng.normal(0.0, sp.deploy_noise_std, size=NUM_SLOTS), 0.0, 2.0).astype(np.float32)
                t4_fn = np.clip(t4_fn + self._rng.normal(0.0, sp.deploy_noise_std, size=(NUM_SLOTS, G, G)), 0.0, 2.0).astype(np.float32)
                t4_ft = np.clip(t4_ft + self._rng.normal(0.0, sp.deploy_noise_std, size=(NUM_SLOTS, G, G)), 0.0, 2.0).astype(np.float32)
            log_fn = np.clip(log_fn + self._ep_dep_slot_bias[:, 0], 0.0, 2.0).astype(np.float32)
            log_ft = np.clip(log_ft + self._ep_dep_slot_bias[:, 1], 0.0, 2.0).astype(np.float32)
            t4_fn = np.clip(t4_fn + self._ep_dep_arr_bias[..., 0], 0.0, 2.0).astype(np.float32)
            t4_ft = np.clip(t4_ft + self._ep_dep_arr_bias[..., 1], 0.0, 2.0).astype(np.float32)

        if sp.adc_quant_levels > 0:
            log_fn = quantize_normalized(log_fn, sp.adc_quant_levels).astype(np.float32)
            log_ft = quantize_normalized(log_ft, sp.adc_quant_levels).astype(np.float32)
            t4_fn = quantize_normalized(t4_fn, sp.adc_quant_levels).astype(np.float32)
            t4_ft = quantize_normalized(t4_ft, sp.adc_quant_levels).astype(np.float32)

        d_log_fn = np.clip(log_fn - self._prev_dep_log_fn, -1.5, 1.5).astype(np.float32)
        d_log_ft = np.clip(log_ft - self._prev_dep_log_ft, -1.5, 1.5).astype(np.float32)
        self._prev_dep_log_fn = log_fn.copy()
        self._prev_dep_log_ft = log_ft.copy()

        # T2: Normal-only (36D)
        t2_mat = np.stack([flag, log_fn, d_log_fn], axis=-1) * self._ep_dep_slot_mask[:, None]
        t2_vec = t2_mat.reshape(-1).astype(np.float32)

        # T3: Normal + Shear (72D)
        t3_mat = np.stack([flag, log_fn, log_ft, app_ratio, d_log_fn, d_log_ft], axis=-1) * self._ep_dep_slot_mask[:, None]
        t3_vec = t3_mat.reshape(-1).astype(np.float32)

        # T4: Taxel Array (12 * G * G * 2)
        if sp.degrade_array_to_1x1 and G > 1:
            t4_fn = np.broadcast_to(t4_fn.mean(axis=(1, 2), keepdims=True), (NUM_SLOTS, G, G)).copy()
            t4_ft = np.broadcast_to(t4_ft.mean(axis=(1, 2), keepdims=True), (NUM_SLOTS, G, G)).copy()
        t4_mask = self._ep_dep_slot_mask[:, None, None] * self._ep_dep_taxel_mask
        t4_mat = np.stack([t4_fn * t4_mask, t4_ft * t4_mask], axis=-1)
        t4_vec = t4_mat.reshape(-1).astype(np.float32)

        return t2_vec, t3_vec, t4_vec

    def _inject_deployable_obs(self, obs: Dict[str, np.ndarray], is_reset: bool) -> Dict[str, np.ndarray]:
        if is_reset:
            self._prev_dep_log_fn.fill(0.0)
            self._prev_dep_log_ft.fill(0.0)
            self._sample_deploy_dr()

        t2, t3, t4 = self._compute_deployable_tiers()
        if is_reset:
            self._dep_t2_q = deque([t2.copy() for _ in range(self._ep_dep_delay + 1)])
            self._dep_t3_q = deque([t3.copy() for _ in range(self._ep_dep_delay + 1)])
            self._dep_t4_q = deque([t4.copy() for _ in range(self._ep_dep_delay + 1)])
        elif self._ep_dep_delay > 0:
            self._dep_t2_q.append(t2.copy()); self._dep_t2_q.popleft()
            self._dep_t3_q.append(t3.copy()); self._dep_t3_q.popleft()
            self._dep_t4_q.append(t4.copy()); self._dep_t4_q.popleft()

        obs["observation.deploy_t2_normal"] = self._dep_t2_q[0].copy() if self._ep_dep_delay > 0 else t2
        obs["observation.deploy_t3_shear"] = self._dep_t3_q[0].copy() if self._ep_dep_delay > 0 else t3
        obs["observation.deploy_t4_array"] = self._dep_t4_q[0].copy() if self._ep_dep_delay > 0 else t4
        return obs

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        return self._inject_deployable_obs(obs, is_reset=True), info

    def step(self, action):
        obs, rew, term, trunc, info = super().step(action)
        return self._inject_deployable_obs(obs, is_reset=False), rew, term, trunc, info


def create_deployable_tactile_vectorized_env(
    env_name: str,
    num_envs: int,
    spec: DeployableTactileSpec,
    device: str = "cuda",
    camera_size: int = 84,
    expected_image_keys: Optional[List[str]] = None,
    debug: bool = False,
    rng_seed: int = 0,
) -> VectorizedEnvWrapper:
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    render_gpu = int(cuda_visible.split(",")[0]) if cuda_visible else 0

    def _make_one(i: int):
        def _fn():
            return DeployableTactileRobosuiteGymWrapper(
                env_name=env_name,
                num_envs=1,
                video_key="agentview",
                render_gpu_device_id=render_gpu,
                camera_size=camera_size,
                render_size=(240, 320),
                env_id=i,
                expected_image_keys=expected_image_keys,
                spec=spec,
                rng_seed=rng_seed,
            )
        return _fn

    env_fns = [_make_one(i) for i in range(num_envs)]
    if debug:
        vec_env = gym.vector.SyncVectorEnv(env_fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    else:
        vec_env = gym.vector.AsyncVectorEnv(
            env_fns,
            shared_memory=True,
            copy=True,
            context="spawn",
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
        )
    wrapped = VectorizedEnvWrapper(vec_env, "agentview", device)
    wrapped.env_name = env_name
    return wrapped
