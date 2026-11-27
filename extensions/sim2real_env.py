#!/usr/bin/env python
"""
Shared Sim2Real Perturbation & Domain Randomization Environment Wrapper for FPO++ Track 2B.

Provides a spawn-safe, reset-safe RobosuiteGymWrapper subclass supporting:
  1. Physical perturbations: contact friction scaling, movable object mass/inertia scaling
     (strictly saving/restoring qpos/qvel/ctrl/mocap around mujoco.mj_setConst).
  2. Actuator / motor model mismatch:
     - Wrist OSC_POSE controller stiffness (kp) & damping (kd) scaling.
     - Inspire dexterous hand MuJoCo <position> actuator stiffness (gainprm/biasprm) scaling.
     - First-order EMA motor command lag u_t = (1 - alpha) * a_t + alpha * u_{t-1}.
  3. Communication & perception latency:
     - Observation FIFO delay (obs_delay_steps).
     - Action execution FIFO delay (act_delay_steps).
  4. Proprioceptive sensor noise & calibration bias on the 38-dim TwoArmBoxCleanup state
     (with unit quaternion re-normalization on eef_quat).
  5. Multi-view visual occlusion & camera modality dropout (deterministic eval modes +
     per-episode randomized DR modes targeting agentview & wrist cameras).

Does NOT modify any file inside fpo-control/.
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

REPO_MANIP_DIR = os.environ.get(
    "FPO_MANIP_DIR",
    str(Path(__file__).resolve().parent.parent / "fpo-control" / "manipulation_experiments"),
)
if REPO_MANIP_DIR not in sys.path:
    sys.path.insert(0, REPO_MANIP_DIR)

from src.dexmg_env import RobosuiteGymWrapper, VectorizedEnvWrapper

logger = logging.getLogger(__name__)

NON_OBJECT_BODY_PREFIXES = (
    "world",
    "table",
    "robot0",
    "robot1",
    "gripper0",
    "gripper1",
    "mount",
    "fixed",
    "arena",
    "visual",
    "pedestal",
    "stand",
    "base",
    "floor",
    "wall",
)

# Verified TwoArmBoxCleanup 24-dim action indices:
#   robot0 (Right): wrist delta pose [0:6], Inspire hand drives [6:12]
#   robot1 (Left):  wrist delta pose [12:18], Inspire hand drives [18:24]
WRIST_ACTION_INDICES_24 = (0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17)
FINGER_ACTION_INDICES_24 = (6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23)


@dataclass
class Sim2RealSpec:
    """Configuration for deterministic Sim2Real evaluation or per-episode DR training."""

    name: str = "nominal"

    # --- 1. Physics perturbations ---
    friction_scale: float = 1.0
    friction_range: Optional[Tuple[float, float]] = None
    mass_scale: float = 1.0
    mass_range: Optional[Tuple[float, float]] = None

    # --- 2. Motor / actuator mismatch ---
    arm_kp_scale: float = 1.0
    arm_kp_range: Optional[Tuple[float, float]] = None
    arm_kd_mode: str = "same"  # "same" (torque-constant scaling: kd*=s) or "critical" (kd*=sqrt(s))
    hand_kp_scale: float = 1.0
    hand_kp_range: Optional[Tuple[float, float]] = None
    motor_lag_alpha: float = 0.0  # 0.0 = no lag; u_t = (1-alpha)*a_t + alpha*u_{t-1}
    motor_lag_range: Optional[Tuple[float, float]] = None

    # --- 3. Communication & perception latency (in 20 Hz control steps; 1 step = 50 ms) ---
    obs_delay_steps: int = 0
    act_delay_steps: int = 0
    latency_align_shift: int = 0  # Used by eval_sim2real for Chunk-Boundary Latency Alignment

    # --- 4. Proprioceptive sensor noise & per-episode calibration bias ---
    proprio_pos_std: float = 0.0       # meters (per-step Gaussian)
    proprio_quat_std: float = 0.0      # quaternion noise (per-step Gaussian + re-normalize)
    proprio_qpos_std: float = 0.0      # radians (per-step Gaussian on gripper_qpos)
    proprio_pos_bias_std: float = 0.0  # meters (constant per-episode bias)
    proprio_qpos_bias_std: float = 0.0 # radians (constant per-episode bias)
    proprio_dr_prob: float = 1.0       # Probability of enabling proprio noise on a given episode

    # --- 5. Multi-view visual occlusion & camera modality dropout ---
    # Modes: "none", "patch_agentview", "patch_robot0_wrist", "patch_all",
    #        "drop_agentview", "drop_robot0_wrist", "dr_multiview"
    occlusion_mode: str = "none"
    patch_size: int = 24
    # Only used when occlusion_mode == "dr_multiview":
    clean_episode_prob: float = 0.0  # Probability of keeping an episode 100% nominal (anchor)
    agentview_patch_prob: float = 0.25
    agentview_drop_prob: float = 0.10
    wrist_patch_prob: float = 0.10
    dr_patch_min: int = 20
    dr_patch_max: int = 36


def build_default_eval_specs() -> List[Sim2RealSpec]:
    """Canonical 14-condition Sim2Real diagnostic battery for TwoArmBoxCleanup."""
    return [
        # --- Baseline & Track 2 Physical Reference ---
        Sim2RealSpec(name="nominal"),
        Sim2RealSpec(name="low_friction_0.2x", friction_scale=0.2),
        Sim2RealSpec(name="high_mass_5.0x", mass_scale=5.0),
        # --- Motor / Actuator Dynamics Mismatch ---
        Sim2RealSpec(
            name="motor_kp_0.5x",
            arm_kp_scale=0.5,
            hand_kp_scale=0.5,
            arm_kd_mode="same",
        ),
        Sim2RealSpec(
            name="motor_kp_1.3x",
            arm_kp_scale=1.3,
            hand_kp_scale=1.3,
            arm_kd_mode="same",
        ),
        Sim2RealSpec(
            name="motor_lag_a0.5",
            motor_lag_alpha=0.5,
        ),
        # --- Communication & Perception Latency (Unaligned vs Chunk-Boundary Aligned) ---
        Sim2RealSpec(
            name="latency_50ms_raw",
            obs_delay_steps=1,
            act_delay_steps=0,
            latency_align_shift=0,
        ),
        Sim2RealSpec(
            name="latency_50ms_aligned",
            obs_delay_steps=1,
            act_delay_steps=0,
            latency_align_shift=1,
        ),
        Sim2RealSpec(
            name="latency_100ms_raw",
            obs_delay_steps=1,
            act_delay_steps=1,
            latency_align_shift=0,
        ),
        Sim2RealSpec(
            name="latency_100ms_aligned",
            obs_delay_steps=1,
            act_delay_steps=1,
            latency_align_shift=2,
        ),
        # --- Proprioceptive Sensor Noise & Calibration Bias ---
        Sim2RealSpec(
            name="proprio_noise_bias",
            proprio_pos_std=0.005,
            proprio_quat_std=0.015,
            proprio_qpos_std=0.04,
            proprio_pos_bias_std=0.005,
            proprio_qpos_bias_std=0.03,
        ),
        # --- Multi-View Visual Occlusion & Modality Dropout ---
        Sim2RealSpec(
            name="occlude_agentview_24px",
            occlusion_mode="patch_agentview",
            patch_size=24,
        ),
        Sim2RealSpec(
            name="drop_agentview_full",
            occlusion_mode="drop_agentview",
        ),
        Sim2RealSpec(
            name="occlude_wrist0_24px",
            occlusion_mode="patch_robot0_wrist",
            patch_size=24,
        ),
    ]


def build_default_dr_train_spec(
    clean_episode_prob: float = 0.20,
    agentview_patch_prob: float = 0.25,
    agentview_drop_prob: float = 0.12,
    wrist_patch_prob: float = 0.10,
    enable_physics_dr: bool = True,
    enable_motor_dr: bool = True,
    enable_proprio_dr: bool = True,
) -> Sim2RealSpec:
    """Balanced Sim2Real Domain Randomization + Multi-View Camera Dropout spec for FPO++ RL fine-tuning."""
    return Sim2RealSpec(
        name="sim2real_dr_train",
        friction_range=(0.3, 1.2) if enable_physics_dr else None,
        mass_range=(0.7, 3.5) if enable_physics_dr else None,
        arm_kp_range=(0.65, 1.30) if enable_motor_dr else None,
        hand_kp_range=(0.65, 1.30) if enable_motor_dr else None,
        arm_kd_mode="same",
        motor_lag_range=(0.0, 0.35) if enable_motor_dr else None,
        obs_delay_steps=0,
        act_delay_steps=0,
        proprio_pos_std=0.004 if enable_proprio_dr else 0.0,
        proprio_quat_std=0.012 if enable_proprio_dr else 0.0,
        proprio_qpos_std=0.03 if enable_proprio_dr else 0.0,
        proprio_pos_bias_std=0.004 if enable_proprio_dr else 0.0,
        proprio_qpos_bias_std=0.025 if enable_proprio_dr else 0.0,
        proprio_dr_prob=0.50 if enable_proprio_dr else 0.0,
        occlusion_mode="dr_multiview",
        clean_episode_prob=clean_episode_prob,
        agentview_patch_prob=agentview_patch_prob,
        agentview_drop_prob=agentview_drop_prob,
        wrist_patch_prob=wrist_patch_prob,
        dr_patch_min=20,
        dr_patch_max=36,
    )


class Sim2RealRobosuiteGymWrapper(RobosuiteGymWrapper):
    """Reset-safe, spawn-safe RobosuiteGymWrapper with full Sim2Real physics, motor,
    latency, proprioceptive noise, and multi-view camera dropout support.
    """

    def __init__(
        self,
        *args,
        spec: Optional[Sim2RealSpec] = None,
        rng_seed: int = 0,
        **kwargs,
    ):
        self.sim2real_spec = spec if spec is not None else Sim2RealSpec()
        env_id = int(kwargs.get("env_id", 0))
        self._rng = np.random.default_rng(seed=int(rng_seed) * 1009 + env_id * 37 + 17)
        self._logged_sim2real_details = False

        # Caches keyed by object id to prevent cumulative compounding across resets
        self._cached_mj_model_id: Optional[int] = None
        self._orig_geom_friction: Optional[np.ndarray] = None
        self._orig_body_mass: Optional[np.ndarray] = None
        self._orig_body_inertia: Optional[np.ndarray] = None
        self._orig_actuator_gainprm: Optional[np.ndarray] = None
        self._orig_actuator_biasprm: Optional[np.ndarray] = None
        self._orig_ctrl_gains: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]] = {}

        # Per-episode dynamic state
        self._ep_is_clean_anchor: bool = False
        self._ep_motor_lag_alpha: float = 0.0
        self._prev_filtered_action: Optional[np.ndarray] = None
        self._obs_queue: deque = deque()
        self._act_queue: deque = deque()
        self._ep_proprio_active: bool = False
        self._ep_pos_bias_r0: np.ndarray = np.zeros(3, dtype=np.float32)
        self._ep_pos_bias_r1: np.ndarray = np.zeros(3, dtype=np.float32)
        self._ep_qpos_bias_r0: np.ndarray = np.zeros(12, dtype=np.float32)
        self._ep_qpos_bias_r1: np.ndarray = np.zeros(12, dtype=np.float32)
        self._ep_visual_ops: List[Tuple[str, str, int, int, int]] = []  # (img_key, op, y0, x0, ps)

        super().__init__(*args, **kwargs)

    @staticmethod
    def _is_movable_object_body(body_name: str, body_mass: float) -> bool:
        if body_mass <= 1e-6 or body_mass > 10.0 or not body_name:
            return False
        lower = body_name.lower()
        return not any(lower.startswith(p) for p in NON_OBJECT_BODY_PREFIXES)

    def _sample_scalar(self, fixed_val: float, val_range: Optional[Tuple[float, float]]) -> float:
        if val_range is not None:
            lo, hi = float(val_range[0]), float(val_range[1])
            return float(self._rng.uniform(lo, hi))
        return float(fixed_val)

    def _ensure_mj_originals_cached(self, mj_model) -> None:
        mid = id(mj_model)
        if self._cached_mj_model_id != mid:
            self._cached_mj_model_id = mid
            self._orig_geom_friction = mj_model.geom_friction.copy()
            self._orig_body_mass = mj_model.body_mass.copy()
            self._orig_body_inertia = mj_model.body_inertia.copy()
            self._orig_actuator_gainprm = mj_model.actuator_gainprm.copy()
            self._orig_actuator_biasprm = mj_model.actuator_biasprm.copy()
            self._orig_ctrl_gains = {}

    def _get_gripper_actuator_ids(self, mj_model) -> List[Tuple[int, str]]:
        """Collect all Inspire hand / gripper MuJoCo actuator IDs directly from robots."""
        found: List[Tuple[int, str]] = []
        seen = set()
        for robot in getattr(self.env, "robots", []):
            grippers = getattr(robot, "gripper", {})
            if isinstance(grippers, dict):
                g_iter = grippers.values()
            else:
                g_iter = [grippers]
            for g in g_iter:
                for act_name in getattr(g, "actuators", []):
                    aid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
                    if aid >= 0 and aid not in seen:
                        seen.add(aid)
                        found.append((int(aid), str(act_name)))
        return found

    def _apply_physics_and_motor_perturbations(self) -> Dict[str, Any]:
        spec = self.sim2real_spec
        sim = self.env.sim
        mj_model = sim.model._model
        mj_data = sim.data._data
        self._ensure_mj_originals_cached(mj_model)

        f_scale = 1.0 if self._ep_is_clean_anchor else self._sample_scalar(spec.friction_scale, spec.friction_range)
        m_scale = 1.0 if self._ep_is_clean_anchor else self._sample_scalar(spec.mass_scale, spec.mass_range)
        arm_kp_s = 1.0 if self._ep_is_clean_anchor else self._sample_scalar(spec.arm_kp_scale, spec.arm_kp_range)
        hand_kp_s = 1.0 if self._ep_is_clean_anchor else self._sample_scalar(spec.hand_kp_scale, spec.hand_kp_range)
        self._ep_motor_lag_alpha = (
            0.0 if self._ep_is_clean_anchor else self._sample_scalar(spec.motor_lag_alpha, spec.motor_lag_range)
        )

        # Always restore clean originals first (handles both hard_reset=True and False safely)
        mj_model.geom_friction[:, :] = self._orig_geom_friction * f_scale

        # Movable object mass & inertia scaling with qpos/qvel/ctrl/mocap save/restore around mj_setConst
        perturbed_bodies: List[Tuple[str, float, float]] = []
        if m_scale != 1.0 or not np.allclose(mj_model.body_mass, self._orig_body_mass):
            qpos_saved = mj_data.qpos.copy()
            qvel_saved = mj_data.qvel.copy()
            ctrl_saved = mj_data.ctrl.copy()
            mocap_pos_saved = mj_data.mocap_pos.copy() if mj_model.nmocap > 0 else None
            mocap_quat_saved = mj_data.mocap_quat.copy() if mj_model.nmocap > 0 else None

            mj_model.body_mass[:] = self._orig_body_mass
            mj_model.body_inertia[:, :] = self._orig_body_inertia
            if m_scale != 1.0:
                for bid in range(mj_model.nbody):
                    bname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
                    bmass = float(self._orig_body_mass[bid])
                    if self._is_movable_object_body(bname, bmass):
                        mj_model.body_mass[bid] = bmass * m_scale
                        mj_model.body_inertia[bid, :] = self._orig_body_inertia[bid, :] * m_scale
                        perturbed_bodies.append((bname, round(bmass, 4), round(float(mj_model.body_mass[bid]), 4)))

            mujoco.mj_setConst(mj_model, mj_data)
            mj_data.qpos[:] = qpos_saved
            mj_data.qvel[:] = qvel_saved
            mj_data.ctrl[:] = ctrl_saved
            if mocap_pos_saved is not None:
                mj_data.mocap_pos[:] = mocap_pos_saved
                mj_data.mocap_quat[:] = mocap_quat_saved

        # Arm OSC_POSE controller stiffness/damping scaling
        modified_arm_ctrls: List[str] = []
        for r_idx, robot in enumerate(getattr(self.env, "robots", [])):
            comp_ctrl = getattr(robot, "composite_controller", None)
            if comp_ctrl is None:
                continue
            for part_name, ctrl in getattr(comp_ctrl, "part_controllers", {}).items():
                if hasattr(ctrl, "kp") and hasattr(ctrl, "kd") and part_name in getattr(comp_ctrl, "arms", []):
                    ckey = (r_idx, str(part_name))
                    if ckey not in self._orig_ctrl_gains:
                        self._orig_ctrl_gains[ckey] = (
                            np.array(ctrl.kp, dtype=np.float64, copy=True),
                            np.array(ctrl.kd, dtype=np.float64, copy=True),
                        )
                    orig_kp, orig_kd = self._orig_ctrl_gains[ckey]
                    ctrl.kp = orig_kp * arm_kp_s
                    if spec.arm_kd_mode == "critical":
                        ctrl.kd = orig_kd * np.sqrt(max(arm_kp_s, 1e-6))
                    else:
                        ctrl.kd = orig_kd * arm_kp_s
                    modified_arm_ctrls.append(
                        f"robot{r_idx}.{part_name}(kp:{float(orig_kp[0]):.1f}->{float(ctrl.kp[0]):.1f},"
                        f"kd:{float(orig_kd[0]):.1f}->{float(ctrl.kd[0]):.1f})"
                    )

        # Inspire hand MuJoCo <position> actuator stiffness scaling:
        # In MuJoCo <position kp="K">, gainprm[:,0] = K and biasprm[:,1] = -K.
        mj_model.actuator_gainprm[:, :] = self._orig_actuator_gainprm
        mj_model.actuator_biasprm[:, :] = self._orig_actuator_biasprm
        gripper_acts = self._get_gripper_actuator_ids(mj_model)
        if hand_kp_s != 1.0:
            for aid, _ in gripper_acts:
                mj_model.actuator_gainprm[aid, 0] = self._orig_actuator_gainprm[aid, 0] * hand_kp_s
                mj_model.actuator_biasprm[aid, 1] = self._orig_actuator_biasprm[aid, 1] * hand_kp_s

        sim.forward()

        info = {
            "friction_scale": f_scale,
            "mass_scale": m_scale,
            "arm_kp_scale": arm_kp_s,
            "hand_kp_scale": hand_kp_s,
            "motor_lag_alpha": self._ep_motor_lag_alpha,
            "n_gripper_acts": len(gripper_acts),
            "modified_arm_ctrls": modified_arm_ctrls,
            "perturbed_bodies": perturbed_bodies,
        }

        if not self._logged_sim2real_details and self.env_id == 0:
            logger.info(
                f"[Sim2Real Applied | env_id=0 | spec={spec.name}] "
                f"friction={f_scale:.3f} | mass={m_scale:.3f} (bodies={len(perturbed_bodies)}) | "
                f"arm_kp={arm_kp_s:.3f} ({modified_arm_ctrls}) | "
                f"hand_kp={hand_kp_s:.3f} (gripper_acts={len(gripper_acts)}) | "
                f"lag_alpha={self._ep_motor_lag_alpha:.3f} | "
                f"delay=(obs:{spec.obs_delay_steps}, act:{spec.act_delay_steps}) | "
                f"proprio=(pos_std:{spec.proprio_pos_std}, qpos_std:{spec.proprio_qpos_std}) | "
                f"occlusion={spec.occlusion_mode}"
            )
            self._logged_sim2real_details = True

        return info

    def _sample_episode_proprio_bias(self) -> None:
        spec = self.sim2real_spec
        has_any = (
            spec.proprio_pos_std > 0.0
            or spec.proprio_quat_std > 0.0
            or spec.proprio_qpos_std > 0.0
            or spec.proprio_pos_bias_std > 0.0
            or spec.proprio_qpos_bias_std > 0.0
        )
        self._ep_proprio_active = bool(
            (not self._ep_is_clean_anchor) and has_any and (self._rng.random() < spec.proprio_dr_prob)
        )
        if self._ep_proprio_active:
            self._ep_pos_bias_r0 = self._rng.normal(0.0, spec.proprio_pos_bias_std, size=3).astype(np.float32)
            self._ep_pos_bias_r1 = self._rng.normal(0.0, spec.proprio_pos_bias_std, size=3).astype(np.float32)
            self._ep_qpos_bias_r0 = self._rng.normal(0.0, spec.proprio_qpos_bias_std, size=12).astype(np.float32)
            self._ep_qpos_bias_r1 = self._rng.normal(0.0, spec.proprio_qpos_bias_std, size=12).astype(np.float32)
        else:
            self._ep_pos_bias_r0.fill(0.0)
            self._ep_pos_bias_r1.fill(0.0)
            self._ep_qpos_bias_r0.fill(0.0)
            self._ep_qpos_bias_r1.fill(0.0)

    def _apply_proprio_noise(self, processed_obs: dict) -> dict:
        if not self._ep_proprio_active or "observation.state" not in processed_obs:
            return processed_obs
        spec = self.sim2real_spec
        state = processed_obs["observation.state"].copy()
        if state.shape[0] == 38:
            # Exact TwoArmBoxCleanup ordering:
            # [r0_pos(0:3), r0_quat(3:7), r0_qpos(7:19), r1_pos(19:22), r1_quat(22:26), r1_qpos(26:38)]
            state[0:3] += self._ep_pos_bias_r0 + self._rng.normal(0.0, spec.proprio_pos_std, size=3).astype(np.float32)
            state[19:22] += self._ep_pos_bias_r1 + self._rng.normal(0.0, spec.proprio_pos_std, size=3).astype(np.float32)

            if spec.proprio_quat_std > 0.0:
                q0 = state[3:7] + self._rng.normal(0.0, spec.proprio_quat_std, size=4).astype(np.float32)
                state[3:7] = q0 / max(float(np.linalg.norm(q0)), 1e-8)
                q1 = state[22:26] + self._rng.normal(0.0, spec.proprio_quat_std, size=4).astype(np.float32)
                state[22:26] = q1 / max(float(np.linalg.norm(q1)), 1e-8)

            state[7:19] += self._ep_qpos_bias_r0 + self._rng.normal(0.0, spec.proprio_qpos_std, size=12).astype(np.float32)
            state[26:38] += self._ep_qpos_bias_r1 + self._rng.normal(0.0, spec.proprio_qpos_std, size=12).astype(np.float32)
        else:
            # Generic fallback for non-38-dim tasks
            if spec.proprio_qpos_std > 0.0:
                state += self._rng.normal(0.0, spec.proprio_qpos_std, size=state.shape).astype(np.float32)
        processed_obs["observation.state"] = state
        return processed_obs

    def _sample_episode_visual_ops(self) -> None:
        """Determine per-episode camera occlusion/dropout operations."""
        spec = self.sim2real_spec
        self._ep_visual_ops = []
        mode = spec.occlusion_mode
        h = w = int(self.camera_size)

        if mode == "none" or self._ep_is_clean_anchor:
            return
        if mode == "patch_agentview":
            ps = min(spec.patch_size, h, w)
            self._ep_visual_ops.append(("observation.images.agentview", "patch", (h - ps) // 2, (w - ps) // 2, ps))
            return
        if mode == "patch_robot0_wrist":
            ps = min(spec.patch_size, h, w)
            self._ep_visual_ops.append(("observation.images.robot0_eye_in_hand", "patch", (h - ps) // 2, (w - ps) // 2, ps))
            return
        if mode == "drop_agentview":
            self._ep_visual_ops.append(("observation.images.agentview", "drop", 0, 0, h))
            return
        if mode == "drop_robot0_wrist":
            self._ep_visual_ops.append(("observation.images.robot0_eye_in_hand", "drop", 0, 0, h))
            return
        if mode == "patch_all":
            ps = min(spec.patch_size, h, w)
            for img_key in self.expected_image_keys:
                clean = img_key.replace("_image", "")
                self._ep_visual_ops.append((f"observation.images.{clean}", "patch", (h - ps) // 2, (w - ps) // 2, ps))
            return
        if mode == "dr_multiview":
            # Mutually exclusive agentview degradation: full blackout OR random/center patch OR clean
            u = float(self._rng.random())
            if u < spec.agentview_drop_prob:
                self._ep_visual_ops.append(("observation.images.agentview", "drop", 0, 0, h))
            elif u < spec.agentview_drop_prob + spec.agentview_patch_prob:
                ps = int(self._rng.integers(spec.dr_patch_min, spec.dr_patch_max + 1))
                ps = min(ps, h, w)
                if self._rng.random() < 0.5:
                    # Center-biased patch (covers Track 2 center 24px occlusion + slight jitter)
                    cy = (h - ps) // 2 + int(self._rng.integers(-6, 7))
                    cx = (w - ps) // 2 + int(self._rng.integers(-6, 7))
                    y0 = int(np.clip(cy, 0, h - ps))
                    x0 = int(np.clip(cx, 0, w - ps))
                else:
                    y0 = int(self._rng.integers(0, h - ps + 1))
                    x0 = int(self._rng.integers(0, w - ps + 1))
                self._ep_visual_ops.append(("observation.images.agentview", "patch", y0, x0, ps))

            # Independent wrist-camera partial occlusion (never drops all 3 views simultaneously with agentview full drop)
            agentview_dropped = any(op == "drop" for _, op, _, _, _ in self._ep_visual_ops)
            if (not agentview_dropped) and (float(self._rng.random()) < spec.wrist_patch_prob):
                wrist_key = (
                    "observation.images.robot0_eye_in_hand"
                    if self._rng.random() < 0.5
                    else "observation.images.robot1_eye_in_hand"
                )
                ps = int(self._rng.integers(spec.dr_patch_min, spec.dr_patch_max + 1))
                ps = min(ps, h, w)
                y0 = int(self._rng.integers(0, h - ps + 1))
                x0 = int(self._rng.integers(0, w - ps + 1))
                self._ep_visual_ops.append((wrist_key, "patch", y0, x0, ps))
            return

        raise ValueError(f"Unknown occlusion_mode: {mode}")

    def _apply_visual_occlusion(self, processed_obs: dict) -> dict:
        if not self._ep_visual_ops:
            return processed_obs
        for key, op, y0, x0, ps in self._ep_visual_ops:
            if key not in processed_obs:
                continue
            if op == "drop":
                processed_obs[key] = np.zeros_like(processed_obs[key])
            elif op == "patch":
                out = processed_obs[key].copy()
                out[:, y0 : y0 + ps, x0 : x0 + ps] = 0.0
                processed_obs[key] = out
        return processed_obs

    def _copy_obs(self, obs_dict: dict) -> dict:
        return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in obs_dict.items()}

    def _filter_motor_lag(self, action: np.ndarray) -> np.ndarray:
        alpha = self._ep_motor_lag_alpha
        if alpha <= 0.0:
            return action
        if self._prev_filtered_action is None:
            # At episode start: wrist delta velocities start at 0, finger position targets start at a_0
            prev = np.zeros_like(action, dtype=np.float32)
            if action.shape[-1] == 24:
                prev[list(FINGER_ACTION_INDICES_24)] = action[list(FINGER_ACTION_INDICES_24)]
            self._prev_filtered_action = prev
        filtered = (1.0 - alpha) * action + alpha * self._prev_filtered_action
        self._prev_filtered_action = filtered.copy()
        return filtered

    def reset(self, *, seed=None, options=None):
        obs = self.env.reset()
        self._ep_is_clean_anchor = bool(
            self.sim2real_spec.clean_episode_prob > 0.0
            and (self._rng.random() < self.sim2real_spec.clean_episode_prob)
        )
        self._apply_physics_and_motor_perturbations()
        self._sample_episode_proprio_bias()
        self._sample_episode_visual_ops()

        self._prev_filtered_action = None
        processed_obs = self._process_obs(obs)
        processed_obs = self._apply_proprio_noise(processed_obs)
        processed_obs = self._apply_visual_occlusion(processed_obs)

        # Initialize latency queues cleanly at episode start
        self._obs_queue.clear()
        for _ in range(self.sim2real_spec.obs_delay_steps + 1):
            self._obs_queue.append(self._copy_obs(processed_obs))

        self._act_queue.clear()
        act_dim = int(self.action_space.shape[0])
        for _ in range(self.sim2real_spec.act_delay_steps):
            self._act_queue.append(np.zeros(act_dim, dtype=np.float32))

        delayed_obs = self._copy_obs(self._obs_queue[0])
        self._last_obs = delayed_obs
        self.episode_steps = 0
        return delayed_obs, {}

    def step(self, action):
        if hasattr(action, "cpu"):
            action = action.cpu().numpy()
        action = np.asarray(action, dtype=np.float32)
        if action.ndim > 1:
            action = action[0]

        # Action execution delay queue
        if self.sim2real_spec.act_delay_steps > 0:
            self._act_queue.append(action.copy())
            exec_action = self._act_queue.popleft()
        else:
            exec_action = action

        # First-order motor response lag
        exec_action = self._filter_motor_lag(exec_action)

        processed_obs, reward_scalar, terminated_scalar, truncated_scalar, info = super().step(exec_action)
        processed_obs = self._apply_proprio_noise(processed_obs)
        processed_obs = self._apply_visual_occlusion(processed_obs)

        # Observation delay queue
        if self.sim2real_spec.obs_delay_steps > 0:
            self._obs_queue.append(self._copy_obs(processed_obs))
            self._obs_queue.popleft()
            out_obs = self._copy_obs(self._obs_queue[0])
        else:
            out_obs = processed_obs

        self._last_obs = out_obs
        return out_obs, reward_scalar, terminated_scalar, truncated_scalar, info


def make_sim2real_env(
    env_name: str,
    video_key: str,
    camera_size: int,
    render_size: Tuple[int, int],
    render_gpu_device_id: int,
    env_id: int,
    expected_image_keys: Optional[List[str]],
    spec: Sim2RealSpec,
    rng_seed: int = 0,
):
    """Top-level factory function compatible with Gymnasium AsyncVectorEnv(context='spawn')."""

    def _make():
        return Sim2RealRobosuiteGymWrapper(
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


def create_sim2real_vectorized_env(
    env_name: str,
    num_envs: int,
    spec: Sim2RealSpec,
    device: str = "cuda",
    camera_size: int = 84,
    render_size: Tuple[int, int] = (240, 320),
    video_key: str = "agentview",
    expected_image_keys: Optional[List[str]] = None,
    debug: bool = False,
    rng_seed: int = 0,
) -> VectorizedEnvWrapper:
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible:
        visible_ids = [int(x) for x in cuda_visible.split(",")]
    else:
        visible_ids = list(range(max(1, torch.cuda.device_count())))

    env_fns = [
        make_sim2real_env(
            env_name=env_name,
            video_key=video_key,
            camera_size=camera_size,
            render_size=render_size,
            render_gpu_device_id=visible_ids[0],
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
