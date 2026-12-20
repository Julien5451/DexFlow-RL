#!/usr/bin/env python
"""
Track 7 (Phase H) — Step 2: Visuo-Tactile & Joint-Torque Sim2Real Environment Wrapper
(`TwoArmBoxCleanup`, 24-DoF Bimanual Inspire Hands).

Extends `extensions/sim2real_env.py` cleanly without modifying `fpo-control/`.
Provides two strictly separated, empirically calibrated (from Step 1) contact modalities:
  1. `observation.tactile` (108-dim float32 = 12 slots x 9 features):
     Slots: [R_thumb, R_index, R_middle, R_ring, R_pinky, R_palm,
             L_thumb, L_index, L_middle, L_ring, L_pinky, L_palm]
     Per-slot features (calibrated to Step 1 FPO++ 960k percentiles):
       [0] contact_flag      in {0, 1}
       [1] log1p(f_n) / 5.0  (p50=16.1N, p95=70.3N, max=176.5N -> ~[0, 1.04])
       [2] log1p(||f_t||)/5.0(p50=11.5N, p95=52.3N, max=154.5N -> ~[0, 1.01])
       [3] slip_ratio        in [0, 1.0] (||f_t|| / (mu * f_n))
       [4:7] local_pos / 0.15(palm-frame contact xyz, p95=0.135m -> ~[-1.2, 1.2])
       [7] delta_log_fn      (current - prev step log_fn, captures impact / loss of grip)
       [8] delta_slip        (current - prev step slip_ratio, captures incipient slip)
  2. `observation.torque` (48-dim float32 = 24 current + 24 delta):
     24 Inspire finger joint `qfrc_actuator` (12 Right + 12 Left, p95=1.14Nm, p99=1.63Nm):
       [0:24]  tanh(qfrc / 1.5)
       [24:48] clip((qfrc - qfrc_prev) / 1.5, -1.0, 1.0)

Supports realistic tactile & motor-current torque Sim2Real perturbations:
  - Per-step Gaussian sensor noise, per-episode zero-point bias drift,
    1-step (50 ms) FIFO communication delay, per-slot/joint channel dropout,
    and deterministic blackout flags (for Counterfactual Masking Probes).
"""

from __future__ import annotations

import logging
import os
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import mujoco
import numpy as np
import torch

EXT_DIR = str(Path(__file__).resolve().parent)
if EXT_DIR not in sys.path:
    sys.path.insert(0, EXT_DIR)

REPO_MANIP_DIR = os.environ.get(
    "FPO_MANIP_DIR",
    str(Path(__file__).resolve().parent.parent / "fpo-control" / "manipulation_experiments"),
)
if REPO_MANIP_DIR not in sys.path:
    sys.path.insert(0, REPO_MANIP_DIR)

from audit_inspire_contacts import (
    NUM_SLOTS,
    SLOT_NAMES,
    classify_geom_for_contact_audit,
    resolve_finger_dof_indices,
)
from sim2real_env import Sim2RealRobosuiteGymWrapper, Sim2RealSpec
from src.dexmg_env import VectorizedEnvWrapper

logger = logging.getLogger(__name__)

TACTILE_FEATS_PER_SLOT = 9
TACTILE_DIM = NUM_SLOTS * TACTILE_FEATS_PER_SLOT  # 12 * 9 = 108
TORQUE_JOINTS = 24
TORQUE_DIM = TORQUE_JOINTS * 2                    # 24 current + 24 delta = 48
RAW_AUX_DIM = TACTILE_DIM + TORQUE_DIM            # 156


@dataclass
class TactileSim2RealSpec(Sim2RealSpec):
    """Extends Sim2RealSpec with tactile & joint-torque Sim2Real sensor perturbations."""

    # --- 3D Tactile sensor non-idealities ---
    tactile_fn_noise_std: float = 0.0        # Gaussian noise in normalized log_fn space (~0.04)
    tactile_ft_noise_std: float = 0.0        # Gaussian noise in normalized log_ft space (~0.04)
    tactile_slip_noise_std: float = 0.0      # Gaussian noise on slip_ratio (~0.05)
    tactile_pos_noise_std: float = 0.0       # Gaussian noise on normalized local_pos (~0.04)
    tactile_bias_std: float = 0.0            # Per-episode zero-point drift on log_fn/log_ft (~0.03)
    tactile_delay_steps: int = 0             # 0 or 1 step (50ms) deterministic delay
    tactile_delay_prob: float = 0.0          # Per-episode probability of 1-step delay during DR
    tactile_slot_drop_prob: float = 0.0      # Per-slot dropout prob per episode (zeroes whole finger)
    tactile_dr_prob: float = 1.0             # Probability of applying tactile noise/drift on an episode
    tactile_blackout: bool = False           # Counterfactual probe: force entire tactile tensor = 0

    # --- 24-DoF Joint-Torque (motor-current proxy) non-idealities ---
    torque_noise_std_nm: float = 0.0         # Per-step Gaussian noise in N*m (calibrated: 0.05 Nm)
    torque_bias_std_nm: float = 0.0          # Per-episode constant bias drift in N*m (calibrated: 0.04 Nm)
    torque_delay_steps: int = 0              # 0 or 1 step (50ms) deterministic delay
    torque_delay_prob: float = 0.0           # Per-episode probability of 1-step delay during DR
    torque_joint_drop_prob: float = 0.0      # Per-joint channel dropout prob per episode
    torque_dr_prob: float = 1.0
    torque_blackout: bool = False            # Counterfactual probe: force entire torque tensor = 0

    # Optional: expose raw contact telemetry key for evaluation contact-dynamics metrics
    emit_contact_metrics: bool = False


def build_track7_dr_train_spec() -> TactileSim2RealSpec:
    """Shared compound Visuo-Tactile + Heavy-Slip DR training distribution used identically
    across Arm A (Vision-Only), Arm B (Asymmetric Critic), Arm C (Full Visuo-Tactile),
    and Arm D Teacher rollout collection.
    """
    return TactileSim2RealSpec(
        name="track7_compound_dr_train",
        # Physics DR spanning heavy-load + low-friction slip regime
        friction_range=(0.20, 1.10),
        mass_range=(0.80, 4.00),
        # Actuator / motor mismatch DR
        arm_kp_range=(0.65, 1.30),
        hand_kp_range=(0.65, 1.30),
        arm_kd_mode="same",
        motor_lag_range=(0.0, 0.30),
        # Proprioceptive noise DR
        proprio_pos_std=0.004,
        proprio_quat_std=0.012,
        proprio_qpos_std=0.030,
        proprio_pos_bias_std=0.004,
        proprio_qpos_bias_std=0.025,
        proprio_dr_prob=0.45,
        # Multi-view visual occlusion DR (partial cutouts + 15% clean anchor)
        occlusion_mode="dr_multiview",
        clean_episode_prob=0.15,
        agentview_patch_prob=0.30,
        agentview_drop_prob=0.0,
        wrist_patch_prob=0.15,
        dr_patch_min=20,
        dr_patch_max=36,
        # Tactile sensor Sim2Real DR (used by Arm C)
        tactile_fn_noise_std=0.04,
        tactile_ft_noise_std=0.04,
        tactile_slip_noise_std=0.05,
        tactile_pos_noise_std=0.04,
        tactile_bias_std=0.03,
        tactile_delay_prob=0.35,
        tactile_slot_drop_prob=0.10,
        tactile_dr_prob=0.80,
        # Motor-current Joint-Torque Sim2Real DR (used by Arm C & Arm D2)
        torque_noise_std_nm=0.05,
        torque_bias_std_nm=0.04,
        torque_delay_prob=0.40,
        torque_joint_drop_prob=0.08,
        torque_dr_prob=0.80,
    )


def build_track7_eval_specs(emit_contact_metrics: bool = True) -> List[TactileSim2RealSpec]:
    """Unified 8-scenario contact-rich & visual-occlusion stress evaluation suite."""
    return [
        TactileSim2RealSpec(
            name="nominal",
            emit_contact_metrics=emit_contact_metrics,
        ),
        TactileSim2RealSpec(
            name="occlude_agentview_24px",
            occlusion_mode="patch_agentview",
            patch_size=24,
            emit_contact_metrics=emit_contact_metrics,
        ),
        TactileSim2RealSpec(
            name="occlude_wrist0_24px",
            occlusion_mode="patch_robot0_wrist",
            patch_size=24,
            emit_contact_metrics=emit_contact_metrics,
        ),
        TactileSim2RealSpec(
            name="high_mass_5.0x",
            mass_scale=5.0,
            emit_contact_metrics=emit_contact_metrics,
        ),
        TactileSim2RealSpec(
            name="low_friction_0.2x",
            friction_scale=0.2,
            emit_contact_metrics=emit_contact_metrics,
        ),
        TactileSim2RealSpec(
            name="slip_heavy_f0.2_m3.0",
            friction_scale=0.2,
            mass_scale=3.0,
            emit_contact_metrics=emit_contact_metrics,
        ),
        TactileSim2RealSpec(
            name="compound_occlude_slip",
            occlusion_mode="patch_agentview",
            patch_size=24,
            friction_scale=0.25,
            mass_scale=2.5,
            emit_contact_metrics=emit_contact_metrics,
        ),
        TactileSim2RealSpec(
            name="sensor_noise_drift_delay_slip",
            friction_scale=0.25,
            mass_scale=2.5,
            occlusion_mode="patch_agentview",
            patch_size=24,
            tactile_fn_noise_std=0.05,
            tactile_ft_noise_std=0.05,
            tactile_slip_noise_std=0.06,
            tactile_pos_noise_std=0.05,
            tactile_bias_std=0.04,
            tactile_delay_steps=1,
            tactile_slot_drop_prob=0.15,
            torque_noise_std_nm=0.06,
            torque_bias_std_nm=0.05,
            torque_delay_steps=1,
            torque_joint_drop_prob=0.10,
            emit_contact_metrics=emit_contact_metrics,
        ),
    ]


class TactileSim2RealRobosuiteGymWrapper(Sim2RealRobosuiteGymWrapper):
    """Spawn-safe, reset-safe Sim2Real Robosuite wrapper with real-time calibrated
    3D tactile (`observation.tactile`, 108D) & 24-DoF finger torque (`observation.torque`, 48D).
    """

    def __init__(
        self,
        *args,
        spec: Optional[TactileSim2RealSpec] = None,
        rng_seed: int = 0,
        **kwargs,
    ):
        t_spec = spec if spec is not None else TactileSim2RealSpec()
        super().__init__(*args, spec=t_spec, rng_seed=rng_seed, **kwargs)
        self.tactile_spec: TactileSim2RealSpec = t_spec

        # Register fixed-shape tactile & torque keys in observation_space for shared_memory AsyncVectorEnv
        spaces = dict(self.observation_space.spaces)
        spaces["observation.tactile"] = gym.spaces.Box(
            low=-10.0, high=10.0, shape=(TACTILE_DIM,), dtype=np.float32
        )
        spaces["observation.torque"] = gym.spaces.Box(
            low=-10.0, high=10.0, shape=(TORQUE_DIM,), dtype=np.float32
        )
        # [Audit Fix 7a] Clean noiseless, zero-delay ground-truth privileged obs for TwoStreamTactileCritic
        spaces["observation.privileged_tactile"] = gym.spaces.Box(
            low=-10.0, high=10.0, shape=(TACTILE_DIM,), dtype=np.float32
        )
        spaces["observation.privileged_torque"] = gym.spaces.Box(
            low=-10.0, high=10.0, shape=(TORQUE_DIM,), dtype=np.float32
        )
        if t_spec.emit_contact_metrics:
            # Compact 6-float telemetry: [fn_R, fn_L, active_slots, both_hands_flag, mean_slip, mean_abs_qfrc]
            spaces["observation.contact_metrics"] = gym.spaces.Box(
                low=-1e6, high=1e6, shape=(6,), dtype=np.float32
            )
        self.observation_space = gym.spaces.Dict(spaces)

        # Cached MuJoCo geom/dof maps
        self._tac_model_id: Optional[int] = None
        self._geom_to_slot: Dict[int, int] = {}
        self._task_obj_gids: set[int] = set()
        self._robot_gids: set[int] = set()
        self._palm_bids: Tuple[int, int] = (0, 0)
        self._finger_dof_ids: List[int] = []
        self._cf_buf = np.zeros(6, dtype=np.float64)

        # Per-episode temporal & sensor-perturbation state
        self._prev_log_fn = np.zeros(NUM_SLOTS, dtype=np.float32)
        self._prev_slip = np.zeros(NUM_SLOTS, dtype=np.float32)
        self._prev_qfrc_nm = np.zeros(TORQUE_JOINTS, dtype=np.float32)
        self._prev_clean_log_fn = np.zeros(NUM_SLOTS, dtype=np.float32)
        self._prev_clean_slip = np.zeros(NUM_SLOTS, dtype=np.float32)
        self._prev_clean_qfrc_nm = np.zeros(TORQUE_JOINTS, dtype=np.float32)

        self._ep_tac_noisy = False
        self._ep_tac_bias = np.zeros((NUM_SLOTS, 2), dtype=np.float32)
        self._ep_tac_slot_mask = np.ones(NUM_SLOTS, dtype=np.float32)
        self._ep_tac_delay = 0
        self._tac_queue: deque = deque()

        self._ep_trq_noisy = False
        self._ep_trq_bias_nm = np.zeros(TORQUE_JOINTS, dtype=np.float32)
        self._ep_trq_joint_mask = np.ones(TORQUE_JOINTS, dtype=np.float32)
        self._ep_trq_delay = 0
        self._trq_queue: deque = deque()

    def _ensure_tactile_cache(self):
        mj_model = self.env.sim.model._model
        mid = id(mj_model)
        if self._tac_model_id == mid:
            return
        info = classify_geom_for_contact_audit(mj_model)
        self._geom_to_slot = info["geom_to_slot"]
        self._task_obj_gids = set(info["task_object_collision_gids"])
        self._robot_gids = set(info["robot_all_collision_gids"])
        self._palm_bids = (info["palm_body_ids"]["right"], info["palm_body_ids"]["left"])
        self._finger_dof_ids = resolve_finger_dof_indices(self.env, mj_model)
        self._tac_model_id = mid

    def _sample_episode_sensor_dr(self):
        sp = self.tactile_spec
        is_clean = bool(getattr(self, "_ep_is_clean_anchor", False))

        # Tactile per-episode DR
        self._ep_tac_noisy = (not is_clean) and (self._rng.random() < sp.tactile_dr_prob)
        if self._ep_tac_noisy and sp.tactile_bias_std > 0.0:
            self._ep_tac_bias = self._rng.normal(0.0, sp.tactile_bias_std, size=(NUM_SLOTS, 2)).astype(np.float32)
        else:
            self._ep_tac_bias = np.zeros((NUM_SLOTS, 2), dtype=np.float32)

        if self._ep_tac_noisy and sp.tactile_slot_drop_prob > 0.0:
            self._ep_tac_slot_mask = (self._rng.random(NUM_SLOTS) >= sp.tactile_slot_drop_prob).astype(np.float32)
        else:
            self._ep_tac_slot_mask = np.ones(NUM_SLOTS, dtype=np.float32)

        if sp.tactile_delay_steps > 0:
            self._ep_tac_delay = int(sp.tactile_delay_steps)
        elif self._ep_tac_noisy and sp.tactile_delay_prob > 0.0 and self._rng.random() < sp.tactile_delay_prob:
            self._ep_tac_delay = 1
        else:
            self._ep_tac_delay = 0

        # Torque per-episode DR
        self._ep_trq_noisy = (not is_clean) and (self._rng.random() < sp.torque_dr_prob)
        if self._ep_trq_noisy and sp.torque_bias_std_nm > 0.0:
            self._ep_trq_bias_nm = self._rng.normal(0.0, sp.torque_bias_std_nm, size=(TORQUE_JOINTS,)).astype(np.float32)
        else:
            self._ep_trq_bias_nm = np.zeros(TORQUE_JOINTS, dtype=np.float32)

        if self._ep_trq_noisy and sp.torque_joint_drop_prob > 0.0:
            self._ep_trq_joint_mask = (self._rng.random(TORQUE_JOINTS) >= sp.torque_joint_drop_prob).astype(np.float32)
        else:
            self._ep_trq_joint_mask = np.ones(TORQUE_JOINTS, dtype=np.float32)

        if sp.torque_delay_steps > 0:
            self._ep_trq_delay = int(sp.torque_delay_steps)
        elif self._ep_trq_noisy and sp.torque_delay_prob > 0.0 and self._rng.random() < sp.torque_delay_prob:
            self._ep_trq_delay = 1
        else:
            self._ep_trq_delay = 0

    def _compute_raw_tactile_and_torque(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._ensure_tactile_cache()
        mj_model = self.env.sim.model._model
        mj_data = self.env.sim.data._data

        flag = np.zeros(NUM_SLOTS, dtype=np.float32)
        fn_arr = np.zeros(NUM_SLOTS, dtype=np.float32)
        ft_arr = np.zeros(NUM_SLOTS, dtype=np.float32)
        slip_num = np.zeros(NUM_SLOTS, dtype=np.float64)
        pos_num = np.zeros((NUM_SLOTS, 3), dtype=np.float64)
        fn_w = np.zeros(NUM_SLOTS, dtype=np.float64)

        palm_pos = [mj_data.xpos[self._palm_bids[0]], mj_data.xpos[self._palm_bids[1]]]
        palm_rotT = [
            mj_data.xmat[self._palm_bids[0]].reshape(3, 3).T,
            mj_data.xmat[self._palm_bids[1]].reshape(3, 3).T,
        ]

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
            mu = max(float(con.friction[0]), 1e-6)
            slip = min(1.0, ft / (mu * fn)) if fn > 1e-3 else 0.0
            cpos = con.pos

            for slot, other_gid in ((s1, g2), (s2, g1)):
                if slot < 0 or (other_gid in self._robot_gids):
                    continue
                if other_gid in self._task_obj_gids:
                    flag[slot] = 1.0
                    fn_arr[slot] += fn
                    ft_arr[slot] += ft
                    w = max(fn, 1e-4)
                    slip_num[slot] += w * slip
                    hand_idx = 0 if slot < 6 else 1
                    pos_num[slot] += w * (palm_rotT[hand_idx] @ (cpos - palm_pos[hand_idx]))
                    fn_w[slot] += w

        slip_arr = np.zeros(NUM_SLOTS, dtype=np.float32)
        lpos_arr = np.zeros((NUM_SLOTS, 3), dtype=np.float32)
        for s in range(NUM_SLOTS):
            if fn_w[s] > 0.0:
                slip_arr[s] = float(slip_num[s] / fn_w[s])
                lpos_arr[s] = (pos_num[s] / fn_w[s]).astype(np.float32)

        # Ground-truth contact telemetry (BEFORE sensor noise/blackout) for evaluation metrics
        fn_R = float(fn_arr[0:6].sum())
        fn_L = float(fn_arr[6:12].sum())
        act_slots = float(flag.sum())
        both_hands = 1.0 if (flag[0:6].sum() > 0 and flag[6:12].sum() > 0) else 0.0
        c_mask = fn_arr > 1e-3
        mean_slip = float(slip_arr[c_mask].mean()) if c_mask.any() else -1.0  # -1 marks no active contact

        # Calibrated normalization (from Step 1 percentiles)
        log_fn_clean = np.log1p(np.maximum(fn_arr, 0.0)) / 5.0
        log_ft_clean = np.log1p(np.maximum(ft_arr, 0.0)) / 5.0
        slip_clean = slip_arr.copy()
        lpos_clean = np.clip(lpos_arr / 0.15, -2.0, 2.0)

        # Build clean privileged tactile tensor BEFORE any sensor noise/bias/dropout/delay
        d_clean_log_fn = np.clip(log_fn_clean - self._prev_clean_log_fn, -1.5, 1.5)
        d_clean_slip = np.clip(slip_clean - self._prev_clean_slip, -1.0, 1.0)
        self._prev_clean_log_fn = log_fn_clean.astype(np.float32)
        self._prev_clean_slip = slip_clean.astype(np.float32)
        priv_tac_mat = np.zeros((NUM_SLOTS, TACTILE_FEATS_PER_SLOT), dtype=np.float32)
        priv_tac_mat[:, 0] = flag
        priv_tac_mat[:, 1] = log_fn_clean * flag
        priv_tac_mat[:, 2] = log_ft_clean * flag
        priv_tac_mat[:, 3] = slip_clean * flag
        priv_tac_mat[:, 4:7] = lpos_clean * flag[:, None]
        priv_tac_mat[:, 7] = d_clean_log_fn
        priv_tac_mat[:, 8] = d_clean_slip
        priv_tac_vec = priv_tac_mat.reshape(-1).astype(np.float32)

        log_fn = log_fn_clean.copy()
        log_ft = log_ft_clean.copy()
        lpos_norm = lpos_clean.copy()

        # [Audit Fix 7b] Mask ALL tactile noise & bias drift by `flag` so empty slots (flag==0) stay 0.0!
        sp = self.tactile_spec
        if self._ep_tac_noisy:
            if sp.tactile_fn_noise_std > 0.0:
                log_fn = np.clip(log_fn + self._rng.normal(0.0, sp.tactile_fn_noise_std, size=NUM_SLOTS) * flag, 0.0, 2.0)
            if sp.tactile_ft_noise_std > 0.0:
                log_ft = np.clip(log_ft + self._rng.normal(0.0, sp.tactile_ft_noise_std, size=NUM_SLOTS) * flag, 0.0, 2.0)
            if sp.tactile_slip_noise_std > 0.0:
                slip_arr = np.clip(
                    slip_arr + self._rng.normal(0.0, sp.tactile_slip_noise_std, size=NUM_SLOTS) * flag,
                    0.0,
                    1.0,
                )
            if sp.tactile_pos_noise_std > 0.0:
                lpos_norm = np.clip(
                    lpos_norm + self._rng.normal(0.0, sp.tactile_pos_noise_std, size=(NUM_SLOTS, 3)) * flag[:, None],
                    -2.0,
                    2.0,
                )
            log_fn = np.clip(log_fn + self._ep_tac_bias[:, 0] * flag, 0.0, 2.0)
            log_ft = np.clip(log_ft + self._ep_tac_bias[:, 1] * flag, 0.0, 2.0)
        log_fn *= flag
        log_ft *= flag

        d_log_fn = np.clip(log_fn - self._prev_log_fn, -1.5, 1.5)
        d_slip = np.clip(slip_arr - self._prev_slip, -1.0, 1.0)
        self._prev_log_fn = log_fn.astype(np.float32)
        self._prev_slip = slip_arr.astype(np.float32)

        tac_mat = np.zeros((NUM_SLOTS, TACTILE_FEATS_PER_SLOT), dtype=np.float32)
        tac_mat[:, 0] = flag
        tac_mat[:, 1] = log_fn
        tac_mat[:, 2] = log_ft
        tac_mat[:, 3] = slip_arr
        tac_mat[:, 4:7] = lpos_norm
        tac_mat[:, 7] = d_log_fn
        tac_mat[:, 8] = d_slip
        tac_mat *= self._ep_tac_slot_mask[:, None]
        tac_vec = tac_mat.reshape(-1).astype(np.float32)

        # 24-DoF finger qfrc_actuator
        qfrc_clean = np.zeros(TORQUE_JOINTS, dtype=np.float32)
        if self._finger_dof_ids:
            n_c = min(TORQUE_JOINTS, len(self._finger_dof_ids))
            qfrc_clean[:n_c] = mj_data.qfrc_actuator[self._finger_dof_ids[:n_c]].astype(np.float32)
        mean_abs_qfrc = float(np.abs(qfrc_clean).mean())

        d_clean_qfrc = np.clip((qfrc_clean - self._prev_clean_qfrc_nm) / 1.5, -1.0, 1.0)
        self._prev_clean_qfrc_nm = qfrc_clean.astype(np.float32)
        priv_trq_vec = np.concatenate([np.tanh(qfrc_clean / 1.5).astype(np.float32), d_clean_qfrc], axis=0).astype(np.float32)

        qfrc_nm = qfrc_clean.copy()
        if self._ep_trq_noisy:
            if sp.torque_noise_std_nm > 0.0:
                qfrc_nm = qfrc_nm + self._rng.normal(0.0, sp.torque_noise_std_nm, size=TORQUE_JOINTS).astype(np.float32)
            qfrc_nm = qfrc_nm + self._ep_trq_bias_nm

        d_qfrc = np.clip((qfrc_nm - self._prev_qfrc_nm) / 1.5, -1.0, 1.0)
        self._prev_qfrc_nm = qfrc_nm.astype(np.float32)
        qfrc_norm = np.tanh(qfrc_nm / 1.5).astype(np.float32)
        qfrc_norm *= self._ep_trq_joint_mask
        d_qfrc *= self._ep_trq_joint_mask
        trq_vec = np.concatenate([qfrc_norm, d_qfrc], axis=0).astype(np.float32)

        metrics = np.array([fn_R, fn_L, act_slots, both_hands, mean_slip, mean_abs_qfrc], dtype=np.float32)
        return tac_vec, trq_vec, priv_tac_vec, priv_trq_vec, metrics

    def _inject_tactile_obs(self, obs: Dict[str, np.ndarray], is_reset: bool) -> Dict[str, np.ndarray]:
        if is_reset:
            self._prev_log_fn[:] = 0.0
            self._prev_slip[:] = 0.0
            self._prev_qfrc_nm[:] = 0.0
            self._prev_clean_log_fn[:] = 0.0
            self._prev_clean_slip[:] = 0.0
            self._prev_clean_qfrc_nm[:] = 0.0
            self._sample_episode_sensor_dr()

        tac_vec, trq_vec, priv_tac_vec, priv_trq_vec, metrics = self._compute_raw_tactile_and_torque()

        # Delay FIFO for tactile
        if is_reset:
            self._tac_queue = deque([tac_vec.copy() for _ in range(self._ep_tac_delay + 1)])
        elif self._ep_tac_delay > 0:
            self._tac_queue.append(tac_vec.copy())
            self._tac_queue.popleft()
        out_tac = self._tac_queue[0].copy() if self._ep_tac_delay > 0 else tac_vec

        # Delay FIFO for torque
        if is_reset:
            self._trq_queue = deque([trq_vec.copy() for _ in range(self._ep_trq_delay + 1)])
        elif self._ep_trq_delay > 0:
            self._trq_queue.append(trq_vec.copy())
            self._trq_queue.popleft()
        out_trq = self._trq_queue[0].copy() if self._ep_trq_delay > 0 else trq_vec

        if self.tactile_spec.tactile_blackout:
            out_tac = np.zeros_like(out_tac)
        if self.tactile_spec.torque_blackout:
            out_trq = np.zeros_like(out_trq)

        obs["observation.tactile"] = out_tac
        obs["observation.torque"] = out_trq
        obs["observation.privileged_tactile"] = priv_tac_vec
        obs["observation.privileged_torque"] = priv_trq_vec
        if self.tactile_spec.emit_contact_metrics:
            obs["observation.contact_metrics"] = metrics
        return obs

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        obs = self._inject_tactile_obs(obs, is_reset=True)
        return obs, info

    def step(self, action):
        obs, rew, term, trunc, info = super().step(action)
        obs = self._inject_tactile_obs(obs, is_reset=False)
        return obs, rew, term, trunc, info


def make_tactile_env(
    env_name: str,
    video_key: str,
    camera_size: int,
    render_size: Tuple[int, int],
    render_gpu_device_id: int,
    env_id: int,
    expected_image_keys: Optional[List[str]],
    spec: TactileSim2RealSpec,
    rng_seed: int = 0,
):
    def _make():
        return TactileSim2RealRobosuiteGymWrapper(
            env_name=env_name,
            num_envs=1,
            video_key=video_key,
            render_gpu_device_id=render_gpu_device_id,
            camera_size=camera_size,
            render_size=render_size,
            env_id=env_id,
            expected_image_keys=expected_image_keys,
            spec=spec,
            rng_seed=rng_seed,
        )

    return _make


def create_tactile_vectorized_env(
    env_name: str,
    num_envs: int,
    spec: TactileSim2RealSpec,
    device: str = "cuda",
    camera_size: int = 84,
    render_size: Tuple[int, int] = (240, 320),
    video_key: str = "agentview",
    expected_image_keys: Optional[List[str]] = None,
    debug: bool = False,
    rng_seed: int = 0,
) -> VectorizedEnvWrapper:
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    render_gpu = int(cuda_visible.split(",")[0]) if cuda_visible else 0

    env_fns = [
        make_tactile_env(
            env_name=env_name,
            video_key=video_key,
            camera_size=camera_size,
            render_size=render_size,
            render_gpu_device_id=render_gpu,
            env_id=i,
            expected_image_keys=expected_image_keys,
            spec=spec,
            rng_seed=rng_seed,
        )
        for i in range(num_envs)
    ]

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

    wrapped = VectorizedEnvWrapper(vec_env, video_key, device)
    wrapped.env_name = env_name
    wrapped.camera_size = camera_size
    wrapped.render_size = render_size
    return wrapped
