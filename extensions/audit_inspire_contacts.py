#!/usr/bin/env python
"""
Track 7 (Phase H) — Step 1: MuJoCo 24-DoF Bimanual Inspire Hand Contact Dynamics Audit
(TwoArmBoxCleanup, Zero GPU Training).

Performs two ground-truth physical audits before designing the Visuo-Tactile Adapter:
  1. Static MuJoCo Geom/Body/Friction Introspection (`mujoco_contact_audit.json`):
     - Maps every collision geom of robot0 (Right Inspire Hand) and robot1 (Left Inspire Hand)
       to 12 anatomical slots: [R_thumb, R_index, R_middle, R_ring, R_pinky, R_palm,
       L_thumb, L_index, L_middle, L_ring, L_pinky, L_palm].
     - Identifies all task-object geoms (lid/box/movable objects) vs environment geoms (table),
       recording contype, conaffinity, friction, and body masses.
  2. Live Independent Rollout Contact Dynamics Comparison (`50` eps each, `zero_sampling=True`, unpaired initial states):
     - Compares `Base BC (EMA, H=8)` vs. `Nominal FPO++ (960k, H=16)` using real-time
       `sim.data.contact` + `mujoco.mj_contactForce` + `qfrc_actuator`.
     - Computes per-finger normal force f_n (N), tangential friction ||f_t|| (N), Coulomb slip
       ratio ||f_t|| / (mu * f_n), contact duty cycle, bimanual Force-Closure Symmetry,
       dual-hand simultaneous contact fraction, and empirical percentiles (p50/p90/p95/p99/max)
       across Approach / Contact / Lift phases to calibrate Step 2 tactile normalization.

Does NOT modify any file inside fpo-control/.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import mujoco
import numpy as np
import torch
import tyro

REPO_MANIP_DIR = os.environ.get(
    "FPO_MANIP_DIR",
    str(Path(__file__).resolve().parent.parent / "fpo-control" / "manipulation_experiments"),
)
if REPO_MANIP_DIR not in sys.path:
    sys.path.insert(0, REPO_MANIP_DIR)

from eval_checkpoint import load_policy
from src.dexmg_env import RobosuiteGymWrapper, VectorizedEnvWrapper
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

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky", "palm")
SLOT_NAMES = (
    "R_thumb", "R_index", "R_middle", "R_ring", "R_pinky", "R_palm",
    "L_thumb", "L_index", "L_middle", "L_ring", "L_pinky", "L_palm",
)
NUM_SLOTS = len(SLOT_NAMES)  # 12 (10 fingers + 2 palms)
FEATS_PER_SLOT = 9           # [obj_flag, obj_ncon, obj_fn, obj_ft, obj_slip, lx, ly, lz, any_fn]
N_FINGER_QFRC = 24           # 12 right + 12 left Inspire finger joint actuator torques
AUDIT_VEC_DIM = NUM_SLOTS * FEATS_PER_SLOT + N_FINGER_QFRC  # 108 + 24 = 132

ENV_PREFIXES = (
    "world", "table", "floor", "wall", "arena", "mount", "pedestal", "stand", "fixed",
)


def classify_geom_for_contact_audit(
    mj_model: mujoco.MjModel,
) -> Dict[str, Any]:
    """Introspect every geom in the MuJoCo model and classify hand slots vs task objects vs env."""
    slot_geoms: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(NUM_SLOTS)}
    geom_to_slot: Dict[int, int] = {}
    robot_arm_geoms: List[Dict[str, Any]] = []
    task_object_geoms: List[Dict[str, Any]] = []
    env_geoms: List[Dict[str, Any]] = []
    palm_body_ids: Dict[int, int] = {}  # hand_idx (0=R, 1=L) -> body_id

    for gid in range(mj_model.ngeom):
        gname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
        bid = int(mj_model.geom_bodyid[gid])
        bname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
        contype = int(mj_model.geom_contype[gid])
        conaff = int(mj_model.geom_conaffinity[gid])
        is_coll = (contype > 0) or (conaff > 0)
        fric = [round(float(x), 4) for x in mj_model.geom_friction[gid].tolist()]
        bmass = round(float(mj_model.body_mass[bid]), 4)

        gl = gname.lower()
        bl = bname.lower()
        combined = f"{bl}::{gl}"

        rec = {
            "geom_id": int(gid),
            "geom_name": gname,
            "body_id": bid,
            "body_name": bname,
            "contype": contype,
            "conaffinity": conaff,
            "is_collision": is_coll,
            "friction": fric,
            "body_mass": bmass,
        }

        # Check Inspire gripper hand membership (gripper0 = Right / hand 0, gripper1 = Left / hand 1)
        is_g0 = ("gripper0" in combined) or ("r_hand" in combined) or ("right_hand" in combined)
        is_g1 = ("gripper1" in combined) or ("l_hand" in combined) or ("left_hand" in combined)
        if is_g0 or is_g1:
            hand_idx = 0 if is_g0 else 1
            if "thumb" in combined:
                part_idx = 0
            elif "index" in combined:
                part_idx = 1
            elif "middle" in combined:
                part_idx = 2
            elif "ring" in combined:
                part_idx = 3
            elif "pinky" in combined or "little" in combined:
                part_idx = 4
            else:
                part_idx = 5  # palm / hand base
                if hand_idx not in palm_body_ids or "base" in bl or "palm" in bl or "eef" in bl:
                    palm_body_ids[hand_idx] = bid
            slot = hand_idx * 6 + part_idx
            slot_geoms[slot].append(rec)
            if is_coll:
                geom_to_slot[int(gid)] = slot
        elif ("robot0" in combined) or ("robot1" in combined):
            robot_arm_geoms.append(rec)
        elif any(bl.startswith(p) or gl.startswith(p) for p in ENV_PREFIXES):
            env_geoms.append(rec)
        else:
            task_object_geoms.append(rec)

    # Fallback for palm_body_ids if not explicitly matched
    for hand_idx in (0, 1):
        if hand_idx not in palm_body_ids:
            # Pick lowest body_id among this hand's geoms
            cands = [r["body_id"] for s in range(hand_idx * 6, hand_idx * 6 + 6) for r in slot_geoms[s]]
            palm_body_ids[hand_idx] = min(cands) if cands else 0

    task_object_gids = sorted([r["geom_id"] for r in task_object_geoms if r["is_collision"]])
    robot_all_gids = sorted(
        list(geom_to_slot.keys()) + [r["geom_id"] for r in robot_arm_geoms if r["is_collision"]]
    )

    return {
        "ngeom": int(mj_model.ngeom),
        "nbody": int(mj_model.nbody),
        "slot_names": list(SLOT_NAMES),
        "palm_body_ids": {
            "right": int(palm_body_ids[0]),
            "right_body_name": mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, palm_body_ids[0]) or "",
            "left": int(palm_body_ids[1]),
            "left_body_name": mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, palm_body_ids[1]) or "",
        },
        "slot_geoms": {SLOT_NAMES[k]: v for k, v in slot_geoms.items()},
        "geom_to_slot": geom_to_slot,
        "task_object_geoms": task_object_geoms,
        "task_object_collision_gids": task_object_gids,
        "env_collision_geoms": [r for r in env_geoms if r["is_collision"]],
        "robot_all_collision_gids": robot_all_gids,
    }


def resolve_finger_dof_indices(env_unwrapped, mj_model: mujoco.MjModel) -> List[int]:
    """Return 24 MuJoCo qvel/qfrc_actuator dof addresses for R (12) + L (12) Inspire finger joints."""
    dof_ids: List[int] = []
    for robot in getattr(env_unwrapped, "robots", []):
        grippers = getattr(robot, "gripper", {})
        g_dict = grippers if isinstance(grippers, dict) else {"default": grippers}
        for _arm_k, g in g_dict.items():
            for jname in getattr(g, "joints", []):
                jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                if jid >= 0:
                    dof_ids.append(int(mj_model.jnt_dofadr[jid]))
    return dof_ids


class ContactAuditRobosuiteGymWrapper(RobosuiteGymWrapper):
    """RobosuiteGymWrapper subclass that extracts real-time 132-dim MuJoCo contact physics
    into `obs["observation.tactile_audit"]` cleanly over AsyncVectorEnv(shared_memory=True).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Register fixed-shape audit vector in observation_space for shared_memory AsyncVectorEnv
        spaces = dict(self.observation_space.spaces)
        spaces["observation.tactile_audit"] = gym.spaces.Box(
            low=-1e6, high=1e6, shape=(AUDIT_VEC_DIM,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Dict(spaces)

        self._cached_model_id: Optional[int] = None
        self._geom_to_slot: Dict[int, int] = {}
        self._task_obj_gids: set[int] = set()
        self._robot_gids: set[int] = set()
        self._palm_bids: Tuple[int, int] = (0, 0)
        self._finger_dof_ids: List[int] = []
        self._cf_buf = np.zeros(6, dtype=np.float64)

    def _ensure_contact_cache(self):
        mj_model = self.env.sim.model._model
        mid = id(mj_model)
        if self._cached_model_id == mid:
            return
        info = classify_geom_for_contact_audit(mj_model)
        self._geom_to_slot = info["geom_to_slot"]
        self._task_obj_gids = set(info["task_object_collision_gids"])
        self._robot_gids = set(info["robot_all_collision_gids"])
        self._palm_bids = (info["palm_body_ids"]["right"], info["palm_body_ids"]["left"])
        self._finger_dof_ids = resolve_finger_dof_indices(self.env, mj_model)
        self._cached_model_id = mid

    def _extract_contact_vector(self) -> np.ndarray:
        self._ensure_contact_cache()
        mj_model = self.env.sim.model._model
        mj_data = self.env.sim.data._data

        out = np.zeros((NUM_SLOTS, FEATS_PER_SLOT), dtype=np.float32)
        slip_num = np.zeros(NUM_SLOTS, dtype=np.float64)
        pos_num = np.zeros((NUM_SLOTS, 3), dtype=np.float64)
        fn_weight = np.zeros(NUM_SLOTS, dtype=np.float64)

        palm_pos = [mj_data.xpos[self._palm_bids[0]], mj_data.xpos[self._palm_bids[1]]]
        palm_rotT = [
            mj_data.xmat[self._palm_bids[0]].reshape(3, 3).T,
            mj_data.xmat[self._palm_bids[1]].reshape(3, 3).T,
        ]

        ncon = int(mj_data.ncon)
        for c_idx in range(ncon):
            con = mj_data.contact[c_idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            s1 = self._geom_to_slot.get(g1, -1)
            s2 = self._geom_to_slot.get(g2, -1)
            if s1 < 0 and s2 < 0:
                continue

            # Extract 6D contact wrench in contact frame: [f_n, f_t1, f_t2, tau_n, tau_t1, tau_t2]
            self._cf_buf[:] = 0.0
            mujoco.mj_contactForce(mj_model, mj_data, c_idx, self._cf_buf)
            fn = max(0.0, float(self._cf_buf[0]))
            ft = float(np.hypot(self._cf_buf[1], self._cf_buf[2]))
            mu = max(float(con.friction[0]), 1e-6)
            slip = min(2.0, ft / (mu * fn)) if fn > 1e-3 else 0.0
            cpos = con.pos

            for slot, other_gid in ((s1, g2), (s2, g1)):
                if slot < 0:
                    continue
                if other_gid in self._robot_gids:
                    continue  # Ignore intra-hand / self-collision
                out[slot, 8] += fn  # any_fn (object + table)
                if other_gid in self._task_obj_gids:
                    out[slot, 0] = 1.0
                    out[slot, 1] += 1.0
                    out[slot, 2] += fn
                    out[slot, 3] += ft
                    w = max(fn, 1e-4)
                    slip_num[slot] += w * slip
                    hand_idx = 0 if slot < 6 else 1
                    p_loc = palm_rotT[hand_idx] @ (cpos - palm_pos[hand_idx])
                    pos_num[slot] += w * p_loc
                    fn_weight[slot] += w

        for s in range(NUM_SLOTS):
            if fn_weight[s] > 0.0:
                out[s, 4] = float(slip_num[s] / fn_weight[s])
                out[s, 5:8] = (pos_num[s] / fn_weight[s]).astype(np.float32)

        qfrc = np.zeros(N_FINGER_QFRC, dtype=np.float32)
        if self._finger_dof_ids:
            n_copy = min(N_FINGER_QFRC, len(self._finger_dof_ids))
            qfrc[:n_copy] = mj_data.qfrc_actuator[self._finger_dof_ids[:n_copy]].astype(np.float32)

        return np.concatenate([out.reshape(-1), qfrc], axis=0)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        obs["observation.tactile_audit"] = self._extract_contact_vector()
        return obs, info

    def step(self, action):
        obs, rew, term, trunc, info = super().step(action)
        obs["observation.tactile_audit"] = self._extract_contact_vector()
        return obs, rew, term, trunc, info


def _make_contact_audit_env(
    env_name: str,
    camera_size: int,
    render_gpu_device_id: int,
    env_id: int,
    expected_image_keys: List[str],
):
    def _make():
        return ContactAuditRobosuiteGymWrapper(
            env_name=env_name,
            num_envs=1,
            video_key="agentview",
            render_gpu_device_id=render_gpu_device_id,
            camera_size=camera_size,
            env_id=env_id,
            expected_image_keys=expected_image_keys,
        )

    return _make


def create_contact_audit_vec_env(
    env_name: str,
    num_envs: int,
    device: str,
    expected_image_keys: List[str],
) -> VectorizedEnvWrapper:
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    render_gpu = int(cuda_visible.split(",")[0]) if cuda_visible else 0
    env_fns = [
        _make_contact_audit_env(env_name, 84, render_gpu, i, expected_image_keys)
        for i in range(num_envs)
    ]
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


def collect_contact_episodes(
    policy: FlowMatchingPolicy,
    env: VectorizedEnvWrapper,
    num_episodes: int,
    n_action_steps: int,
    zero_sampling: bool = True,
) -> List[Dict[str, Any]]:
    policy.eval()
    policy.config.n_action_steps = int(n_action_steps)
    num_envs = env.num_envs

    obs, _ = env.reset()
    queues: List[deque] = [deque() for _ in range(num_envs)]
    cur_tactile: List[List[np.ndarray]] = [[] for _ in range(num_envs)]
    completed: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    while len(completed) < num_episodes:
        need = [i for i in range(num_envs) if len(queues[i]) == 0]
        if need:
            sub = {
                k: v[need]
                for k, v in obs.items()
                if k != "observation.tactile_audit"
            }
            with torch.inference_mode():
                chunks, _ = policy.predict_action_chunk(
                    sub, zero_sampling=zero_sampling, sde_sampling=False
                )
            for li, eid in enumerate(need):
                queues[eid].extend(chunks[li, :n_action_steps, :])

        action = torch.stack([queues[i].popleft() for i in range(num_envs)], dim=0)
        obs, reward, terminated, truncated, _ = env.step(action)
        tac_np = obs["observation.tactile_audit"].detach().cpu().numpy()

        done = terminated | truncated
        for i in range(num_envs):
            cur_tactile[i].append(tac_np[i].copy())
            if bool(done[i].item()):
                queues[i].clear()
                if len(completed) < num_episodes:
                    completed.append(
                        {
                            "success": float(reward[i].item()) == 1.0,
                            "length": len(cur_tactile[i]),
                            "tactile": np.asarray(cur_tactile[i], dtype=np.float32),
                        }
                    )
                cur_tactile[i] = []

    sr = float(np.mean([e["success"] for e in completed]))
    avg_len = float(np.mean([e["length"] for e in completed]))
    logger.info(
        f"Collected {len(completed)} eps in {time.perf_counter()-t0:.1f}s | "
        f"SR={sr*100:.1f}% | AvgLen={avg_len:.1f}"
    )
    return completed


def summarize_contact_episodes(episodes: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    """Aggregate contact forces, slip ratios, force-closure symmetry, and percentiles by phase."""
    sr = float(np.mean([e["success"] for e in episodes]))
    se = float(np.sqrt(sr * (1.0 - sr) / max(1, len(episodes))))
    avg_len = float(np.mean([e["length"] for e in episodes]))

    phase_defs = [
        ("approach", 0.00, 0.35),
        ("contact_grasp", 0.35, 0.65),
        ("bimanual_lift", 0.65, 1.01),
        ("full_episode", 0.00, 1.01),
    ]

    phase_stats: Dict[str, Any] = {}
    all_fn_pos: List[float] = []
    all_ft_pos: List[float] = []
    all_slip_pos: List[float] = []
    all_qfrc_abs: List[float] = []
    all_lpos_abs: List[float] = []

    for pname, u_lo, u_hi in phase_defs:
        chunks = []
        for ep in episodes:
            arr = ep["tactile"]  # (T, 132)
            T = arr.shape[0]
            u = np.linspace(0.0, 1.0, T, endpoint=False)
            m = (u >= u_lo) & (u < u_hi)
            if m.any():
                chunks.append(arr[m])
        cat = np.concatenate(chunks, axis=0)  # (N_steps, 132)
        slots = cat[:, : NUM_SLOTS * FEATS_PER_SLOT].reshape(-1, NUM_SLOTS, FEATS_PER_SLOT)
        qfrc = np.abs(cat[:, NUM_SLOTS * FEATS_PER_SLOT :])  # (N_steps, 24)

        obj_flag = slots[:, :, 0]  # (N, 12)
        obj_fn = slots[:, :, 2]    # (N, 12)
        obj_ft = slots[:, :, 3]    # (N, 12)
        obj_slip = slots[:, :, 4]  # (N, 12)
        obj_lpos = slots[:, :, 5:8]
        any_fn = slots[:, :, 8]

        if pname == "full_episode":
            pos_m = obj_fn > 1e-3
            if pos_m.any():
                all_fn_pos = obj_fn[pos_m].tolist()
                all_ft_pos = obj_ft[pos_m].tolist()
                all_slip_pos = obj_slip[pos_m].tolist()
                all_lpos_abs = np.abs(obj_lpos[pos_m]).reshape(-1).tolist()
            all_qfrc_abs = qfrc.reshape(-1).tolist()

        # Hand-level totals (5 fingers + palm)
        fn_R = obj_fn[:, 0:6].sum(axis=1)
        fn_L = obj_fn[:, 6:12].sum(axis=1)
        ft_R = obj_ft[:, 0:6].sum(axis=1)
        ft_L = obj_ft[:, 6:12].sum(axis=1)
        in_con_R = (obj_flag[:, 0:6].sum(axis=1) > 0)
        in_con_L = (obj_flag[:, 6:12].sum(axis=1) > 0)
        both_con = in_con_R & in_con_L
        any_con = in_con_R | in_con_L

        # Bimanual Force-Closure Symmetry when at least one hand touches object: 1 - |F_R - F_L| / (F_R + F_L)
        if any_con.any():
            fc_sym = 1.0 - np.abs(fn_R[any_con] - fn_L[any_con]) / (fn_R[any_con] + fn_L[any_con] + 1e-6)
            mean_fc_sym = float(np.mean(fc_sym))
            mean_fn_diff = float(np.mean(np.abs(fn_R[any_con] - fn_L[any_con])))
        else:
            mean_fc_sym = 0.0
            mean_fn_diff = 0.0

        # Conditional slip ratio on contacting finger-steps
        c_mask = obj_fn > 1e-3
        mean_slip_active = float(np.mean(obj_slip[c_mask])) if c_mask.any() else 0.0
        high_slip_frac = float(np.mean(obj_slip[c_mask] > 0.8)) if c_mask.any() else 0.0

        # Table/non-object contact fraction
        non_obj_fn = np.maximum(0.0, any_fn - obj_fn)
        table_contact_frac = float(np.mean((non_obj_fn.sum(axis=1)) > 0.1))

        per_slot = {}
        for s_idx, s_name in enumerate(SLOT_NAMES):
            sm = obj_fn[:, s_idx] > 1e-3
            per_slot[s_name] = {
                "contact_duty_pct": round(float(np.mean(obj_flag[:, s_idx]) * 100.0), 2),
                "mean_fn_all": round(float(np.mean(obj_fn[:, s_idx])), 4),
                "mean_fn_active": round(float(np.mean(obj_fn[sm, s_idx])), 4) if sm.any() else 0.0,
                "p95_fn_active": round(float(np.percentile(obj_fn[sm, s_idx], 95)), 4) if sm.any() else 0.0,
                "mean_ft_active": round(float(np.mean(obj_ft[sm, s_idx])), 4) if sm.any() else 0.0,
                "mean_slip_active": round(float(np.mean(obj_slip[sm, s_idx])), 4) if sm.any() else 0.0,
            }

        phase_stats[pname] = {
            "n_steps": int(cat.shape[0]),
            "right_total_fn_mean": round(float(np.mean(fn_R)), 4),
            "left_total_fn_mean": round(float(np.mean(fn_L)), 4),
            "total_fn_mean": round(float(np.mean(fn_R + fn_L)), 4),
            "total_ft_mean": round(float(np.mean(ft_R + ft_L)), 4),
            "active_slots_mean": round(float(np.mean(obj_flag.sum(axis=1))), 3),
            "right_contact_frac": round(float(np.mean(in_con_R)), 4),
            "left_contact_frac": round(float(np.mean(in_con_L)), 4),
            "both_hands_contact_frac": round(float(np.mean(both_con)), 4),
            "bimanual_force_symmetry": round(mean_fc_sym, 4),
            "bimanual_fn_abs_diff": round(mean_fn_diff, 4),
            "mean_slip_ratio_active": round(mean_slip_active, 4),
            "high_slip_gt08_frac": round(high_slip_frac, 4),
            "non_obj_table_contact_frac": round(table_contact_frac, 4),
            "finger_qfrc_abs_mean": round(float(np.mean(qfrc)), 5),
            "finger_qfrc_abs_p95": round(float(np.percentile(qfrc, 95)), 5),
            "per_slot": per_slot,
        }

    def _pcts(vals: List[float]) -> Dict[str, float]:
        if not vals:
            return {"p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "p50": round(float(np.percentile(a, 50)), 4),
            "p90": round(float(np.percentile(a, 90)), 4),
            "p95": round(float(np.percentile(a, 95)), 4),
            "p99": round(float(np.percentile(a, 99)), 4),
            "max": round(float(np.max(a)), 4),
        }

    return {
        "label": label,
        "episodes": len(episodes),
        "success_rate": round(sr, 4),
        "success_rate_se": round(se, 4),
        "avg_len": round(avg_len, 1),
        "signal_scales": {
            "active_slot_fn_N": _pcts(all_fn_pos),
            "active_slot_ft_N": _pcts(all_ft_pos),
            "active_slot_slip_ratio": _pcts(all_slip_pos),
            "active_local_pos_abs_m": _pcts(all_lpos_abs),
            "finger_qfrc_abs_Nm": _pcts(all_qfrc_abs),
        },
        "phases": phase_stats,
    }


def write_markdown_summary(
    audit: Dict[str, Any],
    bc_sum: Dict[str, Any],
    fpo_sum: Dict[str, Any],
    out_md: Path,
):
    lines = [
        "# Track 7 Step 1 — MuJoCo 24-DoF Inspire Hand Contact Dynamics Audit (`TwoArmBoxCleanup`)",
        "",
        "## 1. Ground-Truth MuJoCo Geom Mapping",
        f"- Total geoms: `{audit['ngeom']}` | Total bodies: `{audit['nbody']}`",
        f"- Palm reference bodies: Right = `{audit['palm_body_ids']['right_body_name']}` (id={audit['palm_body_ids']['right']}), "
        f"Left = `{audit['palm_body_ids']['left_body_name']}` (id={audit['palm_body_ids']['left']})",
        f"- Task-object collision geoms (`{len(audit['task_object_collision_gids'])}`):",
    ]
    for g in audit["task_object_geoms"]:
        if g["is_collision"]:
            lines.append(
                f"  - `gid={g['geom_id']}` `{g['geom_name']}` (body=`{g['body_name']}`, mass={g['body_mass']}kg, fric={g['friction']}, ct={g['contype']}, ca={g['conaffinity']})"
            )
    lines.append("- Inspire Hand 12-Slot Collision Geom Count:")
    for s_name in SLOT_NAMES:
        c_geoms = [g for g in audit["slot_geoms"][s_name] if g["is_collision"]]
        g_ids = [g["geom_id"] for g in c_geoms]
        lines.append(f"  - `{s_name:8s}`: `{len(c_geoms)}` collision geoms (ids={g_ids})")

    lines += [
        "",
        "## 2. Paired Contact Dynamics: `Base BC (EMA, H=8)` vs. `Nominal FPO++ (960k, H=16)` (50 eps each)",
        f"- **Base BC:** SR = `{bc_sum['success_rate']*100:.1f}% +/- {bc_sum['success_rate_se']*100:.1f}%`, AvgLen = `{bc_sum['avg_len']}`",
        f"- **FPO++ 960k:** SR = `{fpo_sum['success_rate']*100:.1f}% +/- {fpo_sum['success_rate_se']*100:.1f}%`, AvgLen = `{fpo_sum['avg_len']}`",
        "",
        "| Phase | Policy | Total $f_n$ (N) | R / L $f_n$ (N) | Active Slots | Both-Hands Contact | Force Symmetry | Slip Ratio | High-Slip (>0.8) | Finger `|qfrc|` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ph in ("approach", "contact_grasp", "bimanual_lift", "full_episode"):
        for tag, s in (("Base BC", bc_sum), ("FPO++ 960k", fpo_sum)):
            p = s["phases"][ph]
            lines.append(
                f"| `{ph}` | {tag} | `{p['total_fn_mean']:.2f}` | `{p['right_total_fn_mean']:.2f} / {p['left_total_fn_mean']:.2f}` | "
                f"`{p['active_slots_mean']:.2f}` | `{p['both_hands_contact_frac']*100:.1f}%` | `{p['bimanual_force_symmetry']:.3f}` | "
                f"`{p['mean_slip_ratio_active']:.3f}` | `{p['high_slip_gt08_frac']*100:.1f}%` | `{p['finger_qfrc_abs_mean']:.4f}` |"
            )

    lines += [
        "",
        "## 3. Empirical Contact Signal Percentiles (For Step 2 Normalization Calibration)",
        "| Signal (FPO++ 960k) | p50 | p90 | p95 | p99 | max |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, v in fpo_sum["signal_scales"].items():
        lines.append(f"| `{k}` | `{v['p50']}` | `{v['p90']}` | `{v['p95']}` | `{v['p99']}` | `{v['max']}` |")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


@dataclass
class ContactAuditConfig:
    env_name: str = "TwoArmBoxCleanup"
    bc_checkpoint: str = "downloaded_checkpoints/lainyisy_step_10000"
    fpo_checkpoint: str = "/root/autodl-tmp/FPO++/saved_policies/boxcleanup_fpo++_960k"
    num_episodes: int = 50
    num_envs: int = 10
    output_dir: str = "/root/autodl-tmp/FPO++/storage/runs/track7_step1_contact_audit"
    device: str = "cuda"


def main(cfg: ContactAuditConfig):
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    expected_image_keys = ["agentview_image", "robot0_eye_in_hand_image", "robot1_eye_in_hand_image"]

    # 1. Static MuJoCo Geom/Body Audit
    logger.info("=== [Step 1A] Static MuJoCo Geom & Contact Audit ===")
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    render_gpu = int(cuda_visible.split(",")[0]) if cuda_visible else 0
    single_env = RobosuiteGymWrapper(
        env_name=cfg.env_name,
        num_envs=1,
        video_key="agentview",
        render_gpu_device_id=render_gpu,
        camera_size=84,
        env_id=0,
        expected_image_keys=expected_image_keys,
    )
    try:
        single_env.env.reset()
        mj_model = single_env.env.sim.model._model
        audit = classify_geom_for_contact_audit(mj_model)
        audit["finger_dof_ids"] = resolve_finger_dof_indices(single_env.env, mj_model)
    finally:
        single_env.close()

    (out_dir / "mujoco_contact_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    logger.info(
        f"Saved static geom audit: {len(audit['geom_to_slot'])} hand collision geoms, "
        f"{len(audit['task_object_collision_gids'])} task-object collision geoms, "
        f"{len(audit['finger_dof_ids'])} finger DOFs."
    )
    for s_name in SLOT_NAMES:
        c_g = [g for g in audit["slot_geoms"][s_name] if g["is_collision"]]
        logger.info(f"  Slot {s_name:8s}: {len(c_g)} coll geoms -> {[g['geom_name'] for g in c_g[:4]]}")
    logger.info(
        f"  Task object coll geoms: {[(g['geom_id'], g['geom_name'], g['body_name'], g['body_mass']) for g in audit['task_object_geoms'] if g['is_collision']]}"
    )

    # 2. Paired Live Rollouts: Base BC vs Nominal FPO++ 960k
    logger.info("=== [Step 1B] Paired Live Contact Rollouts (50 eps each) ===")
    vec_env = create_contact_audit_vec_env(
        env_name=cfg.env_name,
        num_envs=cfg.num_envs,
        device=cfg.device,
        expected_image_keys=expected_image_keys,
    )
    try:
        logger.info(f"Loading Base BC from {cfg.bc_checkpoint} (EMA=True, H=8)...")
        bc_pol = load_policy(Path(cfg.bc_checkpoint), device=cfg.device, load_ema=True)
        bc_eps = collect_contact_episodes(bc_pol, vec_env, cfg.num_episodes, n_action_steps=8, zero_sampling=True)
        bc_sum = summarize_contact_episodes(bc_eps, "Base_BC_EMA_H8")
        del bc_pol
        torch.cuda.empty_cache()

        logger.info(f"Loading Nominal FPO++ from {cfg.fpo_checkpoint} (EMA=False, H=16)...")
        fpo_pol = load_policy(Path(cfg.fpo_checkpoint), device=cfg.device, load_ema=False)
        fpo_eps = collect_contact_episodes(fpo_pol, vec_env, cfg.num_episodes, n_action_steps=16, zero_sampling=True)
        fpo_sum = summarize_contact_episodes(fpo_eps, "Nominal_FPO++_960k_H16")
        del fpo_pol
        torch.cuda.empty_cache()
    finally:
        vec_env.close()

    comp = {"audit_meta": {"n_hand_coll_geoms": len(audit["geom_to_slot"]), "n_obj_coll_geoms": len(audit["task_object_collision_gids"])}, "base_bc": bc_sum, "fpo_960k": fpo_sum}
    (out_dir / "contact_dynamics_comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    write_markdown_summary(audit, bc_sum, fpo_sum, out_dir / "contact_dynamics_summary.md")
    logger.info(f"=== Track 7 Step 1 Audit Complete! Summary -> {out_dir / 'contact_dynamics_summary.md'} ===")


if __name__ == "__main__":
    cfg = tyro.cli(ContactAuditConfig, config=(tyro.conf.FlagConversionOff,))
    main(cfg)
