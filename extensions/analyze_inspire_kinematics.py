#!/usr/bin/env python
"""
Track 4 — Post-Hoc 24-DoF Bimanual Inspire Hand Kinematics, Wrist-vs-Finger Counterfactual
Policy Drift & Postural Synergy PCA Analysis (TwoArmBoxCleanup, Zero Extra GPU Training).

Analyses performed between Base BC (EMA, H=8) and FPO++ (step_960000, H=16):
  1. Runtime MuJoCo Kinematic Audit:
     Directly queries the instantiated TwoArmBoxCleanup MuJoCo model to verify exact
     robot0/robot1 gripper actuator names, joint names, kp gains, and 6->12 underactuated
     4-bar linkage index mapping (eliminating any docstring ambiguity).
  2. Paired Deterministic Rollouts (50 episodes each, zero_sampling=True):
     Records full 38-dim proprioceptive state trajectories and 24-dim executed actions.
  3. Counterfactual State-Matched Wrist-vs-Finger Policy Drift:
     Along every FPO++ rollout, queries the frozen Base BC policy at the EXACT same visited
     observations s_t (both instant step-0 command and 8-step chunk comparison at FPO++
     chunk boundaries), decomposing ||a_FPO(s_t) - a_BC(s_t)||_2 into:
       - Wrist Translation (6 dims: r0[0:3], r1[12:15])
       - Wrist Rotation    (6 dims: r0[3:6], r1[15:18])
       - 4-Finger Flexion  (8 dims: r0[6:10], r1[18:22] -> pinky/ring/middle/index)
       - Thumb Flexion     (2 dims: r0[10], r1[22])
       - Thumb Opposition  (2 dims: r0[11], r1[23])
     Aggregated over 20 normalized episode phase bins u in [0, 1] and 3 manipulation phases:
       Approach (u < 0.35), Contact/Grasp Closure (0.35 <= u < 0.65), Bimanual Lift (u >= 0.65).
  4. Postural Hand Synergy PCA (Santello et al.):
     Computes SVD/PCA on 12-DoF bimanual finger commands, pooled 6-DoF single-hand commands,
     and 24-DoF physical finger qpos trajectories for Base BC vs. FPO++, reporting explained
     variance spectra, PC1/PC2/PC3 loadings, effective dimensionality (participation ratio),
     and principal subspace alignment angle.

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
from typing import Any, Dict, List, Tuple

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
from src.dexmg_env import RobosuiteGymWrapper, VectorizedEnvWrapper, create_vectorized_env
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

# Verified action slice groups for TwoArmBoxCleanup (24-dim action):
#   Right arm (robot0): wrist_pos [0:3], wrist_rot [3:6], hand_drives [6:12]
#   Left  arm (robot1): wrist_pos [12:15], wrist_rot [15:18], hand_drives [18:24]
# InspireHand.format_action maps 6 drives -> 12 actuators via [0,0, 1,1, 2,2, 3,3, 4,4,4, 5]:
#   drive 0 = pinky flex (2 joints), drive 1 = ring flex (2), drive 2 = middle flex (2),
#   drive 3 = index flex (2), drive 4 = thumb flex (3), drive 5 = thumb opposition (1, kp=4).
ACTION_GROUPS = {
    "wrist_pos": [0, 1, 2, 12, 13, 14],
    "wrist_rot": [3, 4, 5, 15, 16, 17],
    "wrist_all": [0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17],
    "four_finger_flex": [6, 7, 8, 9, 18, 19, 20, 21],
    "thumb_flex": [10, 22],
    "thumb_opp": [11, 23],
    "fingers_all": [6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23],
    "right_fingers": [6, 7, 8, 9, 10, 11],
    "left_fingers": [18, 19, 20, 21, 22, 23],
}

FINGER_DRIVE_LABELS = [
    "pinky_flex",
    "ring_flex",
    "middle_flex",
    "index_flex",
    "thumb_flex",
    "thumb_opp",
]


def audit_mujoco_inspire_kinematics(env_name: str, expected_image_keys: List[str]) -> Dict[str, Any]:
    """Instantiate a single env briefly to record ground-truth MuJoCo joint & actuator orderings."""
    logger.info(f"Running ground-truth MuJoCo Inspire kinematics audit on {env_name}...")
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    render_gpu = int(cuda_visible.split(",")[0]) if cuda_visible else 0
    single_env = RobosuiteGymWrapper(
        env_name=env_name,
        num_envs=1,
        video_key="agentview",
        render_gpu_device_id=render_gpu,
        camera_size=84,
        env_id=0,
        expected_image_keys=expected_image_keys,
    )
    try:
        raw_obs = single_env.env.reset()
        mj_model = single_env.env.sim.model._model

        audit: Dict[str, Any] = {
            "env_name": env_name,
            "action_dim": int(single_env.action_space.shape[0]),
            "state_dim": int(single_env.observation_space["observation.state"].shape[0]),
            "low_dim_keys": list(single_env._get_expected_low_dim_keys(env_name)),
            "low_dim_shapes": {
                k: list(np.asarray(raw_obs[k]).shape)
                for k in single_env._get_expected_low_dim_keys(env_name)
                if k in raw_obs
            },
            "robots": [],
        }

        for r_idx, robot in enumerate(single_env.env.robots):
            comp = getattr(robot, "composite_controller", None)
            action_splits = {}
            if comp is not None and hasattr(comp, "_action_split_indexes"):
                action_splits = {k: list(v) for k, v in comp._action_split_indexes.items()}

            r_info: Dict[str, Any] = {
                "robot_idx": r_idx,
                "name": getattr(robot, "name", f"robot{r_idx}"),
                "action_split_indexes": action_splits,
                "grippers": {},
            }

            grippers = getattr(robot, "gripper", {})
            g_dict = grippers if isinstance(grippers, dict) else {"default": grippers}
            for arm_name, g in g_dict.items():
                probe_in = np.arange(1, g.dof + 1, dtype=np.float32)
                formatted = np.asarray(g.format_action(probe_in), dtype=np.float32)
                act_details = []
                for idx_a, act_name in enumerate(getattr(g, "actuators", [])):
                    aid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
                    kp_val = float(mj_model.actuator_gainprm[aid, 0]) if aid >= 0 else None
                    jnt_id = int(mj_model.actuator_trnid[aid, 0]) if aid >= 0 else -1
                    jnt_name = (
                        mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id)
                        if jnt_id >= 0
                        else None
                    )
                    drive_idx = int(formatted[idx_a]) - 1 if idx_a < len(formatted) else None
                    act_details.append(
                        {
                            "actuator_idx": idx_a,
                            "actuator_name": act_name,
                            "joint_name": jnt_name,
                            "kp": kp_val,
                            "mapped_from_6dof_drive": drive_idx,
                        }
                    )
                r_info["grippers"][arm_name] = {
                    "class": type(g).__name__,
                    "dof": int(g.dof),
                    "joints": list(getattr(g, "joints", [])),
                    "format_action_mapping_1based": [int(x) for x in formatted.tolist()],
                    "actuators": act_details,
                }
            audit["robots"].append(r_info)

        logger.info("MuJoCo Inspire Kinematics Audit complete:")
        for r in audit["robots"]:
            logger.info(f"  Robot {r['robot_idx']} ({r['name']}) action splits: {r['action_split_indexes']}")
            for arm_k, ginfo in r["grippers"].items():
                logger.info(
                    f"    Gripper[{arm_k}]={ginfo['class']} (dof={ginfo['dof']}) | "
                    f"format_action_map={ginfo['format_action_mapping_1based']}"
                )
                for ad in ginfo["actuators"]:
                    logger.info(
                        f"      drive[{ad['mapped_from_6dof_drive']}] -> {ad['actuator_name']} "
                        f"(joint={ad['joint_name']}, kp={ad['kp']})"
                    )
        return audit
    finally:
        single_env.close()


def collect_rollout_trajectories(
    policy: FlowMatchingPolicy,
    env: VectorizedEnvWrapper,
    num_episodes: int,
    n_action_steps: int,
    counterfactual_policy: FlowMatchingPolicy | None = None,
    zero_sampling: bool = True,
) -> List[Dict[str, Any]]:
    """Collect episodes with per-step 38-dim state, 24-dim executed action, and optional
    state-matched counterfactual actions from `counterfactual_policy` at identical obs s_t.
    """
    policy.eval()
    policy.config.n_action_steps = int(n_action_steps)
    if counterfactual_policy is not None:
        counterfactual_policy.eval()

    num_envs = env.num_envs
    obs, _ = env.reset()
    action_queues: List[deque] = [deque() for _ in range(num_envs)]

    # Per-env episode accumulators
    cur_states: List[List[np.ndarray]] = [[] for _ in range(num_envs)]
    cur_actions: List[List[np.ndarray]] = [[] for _ in range(num_envs)]
    cur_cf_step0: List[List[np.ndarray]] = [[] for _ in range(num_envs)]
    cur_chunk_drifts: List[List[Dict[str, Any]]] = [[] for _ in range(num_envs)]
    ep_steps = [0] * num_envs

    completed: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    while len(completed) < num_episodes:
        envs_needing = [i for i in range(num_envs) if len(action_queues[i]) == 0]
        replan_chunks_main = None
        if envs_needing:
            sub_batch = {k: v[envs_needing] for k, v in obs.items()}
            with torch.inference_mode():
                replan_chunks_main, _ = policy.predict_action_chunk(
                    sub_batch, zero_sampling=zero_sampling, sde_sampling=False
                )
                if counterfactual_policy is not None:
                    replan_chunks_cf, _ = counterfactual_policy.predict_action_chunk(
                        sub_batch, zero_sampling=zero_sampling, sde_sampling=False
                    )
                    # Record exact 8-step open-loop chunk comparison at identical state s_t
                    overlap = min(8, replan_chunks_main.shape[1], replan_chunks_cf.shape[1])
                    diff_np = (
                        replan_chunks_main[:, :overlap, :] - replan_chunks_cf[:, :overlap, :]
                    ).detach().cpu().numpy()
                    for idx_local, env_id in enumerate(envs_needing):
                        cur_chunk_drifts[env_id].append(
                            {
                                "step": int(ep_steps[env_id]),
                                "chunk_diff_8x24": diff_np[idx_local].astype(np.float32),
                            }
                        )

            for idx_local, env_id in enumerate(envs_needing):
                action_queues[env_id].extend(replan_chunks_main[idx_local, :n_action_steps, :])

        # Optional per-step instant counterfactual action a_BC(s_t)[0] at every single step
        cf_step0_np = None
        if counterfactual_policy is not None:
            with torch.inference_mode():
                cf_chunks_all, _ = counterfactual_policy.predict_action_chunk(
                    obs, zero_sampling=zero_sampling, sde_sampling=False
                )
            cf_step0_np = cf_chunks_all[:, 0, :].detach().cpu().numpy()

        action = torch.stack([action_queues[i].popleft() for i in range(num_envs)], dim=0)
        states_np = obs["observation.state"].detach().cpu().numpy()
        actions_np = action.detach().cpu().numpy()

        for i in range(num_envs):
            cur_states[i].append(states_np[i].copy())
            cur_actions[i].append(actions_np[i].copy())
            if cf_step0_np is not None:
                cur_cf_step0[i].append(cf_step0_np[i].copy())

        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated | truncated
        for i in range(num_envs):
            ep_steps[i] += 1

        if any(done):
            done_ids = torch.where(done)[0]
            for idx_t in done_ids:
                idx = int(idx_t.item())
                action_queues[idx].clear()
                is_success = float(reward[idx].item()) == 1.0
                if len(completed) < num_episodes:
                    ep_rec: Dict[str, Any] = {
                        "success": bool(is_success),
                        "length": int(ep_steps[idx]),
                        "states": np.asarray(cur_states[idx], dtype=np.float32),
                        "actions": np.asarray(cur_actions[idx], dtype=np.float32),
                    }
                    if counterfactual_policy is not None:
                        ep_rec["cf_actions_step0"] = np.asarray(cur_cf_step0[idx], dtype=np.float32)
                        ep_rec["chunk_drifts"] = cur_chunk_drifts[idx]
                    completed.append(ep_rec)

                cur_states[idx] = []
                cur_actions[idx] = []
                cur_cf_step0[idx] = []
                cur_chunk_drifts[idx] = []
                ep_steps[idx] = 0

    elapsed = time.perf_counter() - t0
    sr = float(np.mean([e["success"] for e in completed]))
    avg_len = float(np.mean([e["length"] for e in completed]))
    logger.info(
        f"Collected {len(completed)} episodes in {elapsed:.1f}s | SR={sr*100:.1f}% | AvgLen={avg_len:.1f}"
    )
    return completed


def compute_pca_stats(X: np.ndarray, feature_names: List[str]) -> Dict[str, Any]:
    """Compute exact SVD-based PCA, participation ratio (effective dim), and loadings."""
    X = np.asarray(X, dtype=np.float64)
    mean = X.mean(axis=0)
    Xc = X - mean
    # Economy SVD
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    eigvals = (s ** 2) / max(1, Xc.shape[0] - 1)
    total_var = float(np.sum(eigvals))
    evr = (eigvals / max(total_var, 1e-12)).tolist()
    cum_evr = np.cumsum(evr).tolist()
    # Participation ratio: (sum lambda)^2 / sum(lambda^2)
    eff_dim = float((total_var ** 2) / max(float(np.sum(eigvals ** 2)), 1e-12))

    # Sign-canonicalize top PCs so dominant loading is positive for readable interpretation
    components = vt.copy()
    for k in range(min(4, components.shape[0])):
        if np.sum(components[k]) < 0:
            components[k] = -components[k]

    top_loadings = {}
    for k in range(min(3, components.shape[0])):
        top_loadings[f"PC{k+1}"] = {
            fname: round(float(components[k, j]), 4) for j, fname in enumerate(feature_names)
        }

    return {
        "n_samples": int(X.shape[0]),
        "dim": int(X.shape[1]),
        "total_variance": round(total_var, 6),
        "effective_dim_participation_ratio": round(eff_dim, 3),
        "explained_variance_ratio": [round(float(v), 5) for v in evr],
        "cumulative_variance_ratio": [round(float(v), 5) for v in cum_evr],
        "top_loadings": top_loadings,
        "_components_raw": components,
    }


def compute_subspace_principal_angles_deg(V1: np.ndarray, V2: np.ndarray, k: int = 2) -> List[float]:
    """Principal angles (degrees) between top-k PCA subspaces (rows of V1, V2 are orthonormal PCs)."""
    Q1 = V1[:k, :].T
    Q2 = V2[:k, :].T
    sv = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    sv = np.clip(sv, -1.0, 1.0)
    angles = np.degrees(np.arccos(sv))
    return [round(float(a), 2) for a in angles.tolist()]


def resolve_qpos_joint_metadata(audit: Dict[str, Any]) -> Tuple[List[str], int, int]:
    """Resolve exact 24-dim gripper_qpos joint names and the state-vector column indices
    of right/left thumb opposition (`thumb_proximal_1`) directly from the MuJoCo audit.

    Note: In Inspire Hand XMLs, `<worldbody>` `<joint>` order (used by `gripper_qpos`) starts
    at `thumb_proximal_1` (index 0 -> state cols 7 and 26), opposite to `<actuator>` order.
    """
    r0_joints: List[str] = []
    r1_joints: List[str] = []
    if len(audit.get("robots", [])) >= 2:
        g0 = next(iter(audit["robots"][0]["grippers"].values()), {})
        g1 = next(iter(audit["robots"][1]["grippers"].values()), {})
        r0_joints = list(g0.get("joints", []))
        r1_joints = list(g1.get("joints", []))

    if len(r0_joints) != 12:
        r0_joints = [f"R_q{i}" for i in range(12)]
    if len(r1_joints) != 12:
        r1_joints = [f"L_q{i}" for i in range(12)]

    def _find_thumb_opp(jlist: List[str]) -> int:
        for idx, jn in enumerate(jlist):
            if "thumb_proximal_1" in jn.lower():
                return idx
        return 0  # Fallback: verified XML worldbody index 0

    r0_opp_col = 7 + _find_thumb_opp(r0_joints)
    r1_opp_col = 26 + _find_thumb_opp(r1_joints)
    q24_names = [f"R_{n}" for n in r0_joints] + [f"L_{n}" for n in r1_joints]
    logger.info(
        f"Resolved gripper_qpos thumb opposition columns: r0_col={r0_opp_col} ({r0_joints[r0_opp_col - 7]}), "
        f"r1_col={r1_opp_col} ({r1_joints[r1_opp_col - 26]})"
    )
    return q24_names, r0_opp_col, r1_opp_col


def compute_phase_profiles(
    episodes: List[Dict[str, Any]],
    n_bins: int = 20,
    include_cf: bool = False,
    r0_thumb_opp_col: int = 7,
    r1_thumb_opp_col: int = 26,
) -> Dict[str, Any]:
    """Aggregate kinematics & counterfactual policy drift across normalized episode phase u in [0, 1]."""
    bins: Dict[str, List[List[float]]] = {
        "eef_z_mean": [[] for _ in range(n_bins)],
        "inter_hand_dist": [[] for _ in range(n_bins)],
        "finger_qpos_mean": [[] for _ in range(n_bins)],
        "thumb_opp_qpos_mean": [[] for _ in range(n_bins)],
        "wrist_pos_action_norm": [[] for _ in range(n_bins)],
        "wrist_rot_action_norm": [[] for _ in range(n_bins)],
        "finger_action_norm": [[] for _ in range(n_bins)],
        "thumb_opp_action_mean": [[] for _ in range(n_bins)],
    }
    if include_cf:
        for gname in ACTION_GROUPS:
            bins[f"cf_drift_step0_{gname}"] = [[] for _ in range(n_bins)]
            bins[f"cf_drift_step0_rms_{gname}"] = [[] for _ in range(n_bins)]
            bins[f"cf_drift_chunk8_{gname}"] = [[] for _ in range(n_bins)]
            bins[f"cf_drift_chunk8_rms_{gname}"] = [[] for _ in range(n_bins)]

    # 3-stage macro phase accumulators: Approach [0, 0.35), Grasp/Contact [0.35, 0.65), Lift [0.65, 1.0]
    macro_names = ["approach", "contact_grasp", "bimanual_lift"]
    macro: Dict[str, Dict[str, List[float]]] = {m: {} for m in macro_names}

    def _macro_phase(u: float) -> str:
        if u < 0.35:
            return "approach"
        if u < 0.65:
            return "contact_grasp"
        return "bimanual_lift"

    for ep in episodes:
        S = ep["states"]    # (T, 38)
        A = ep["actions"]   # (T, 24)
        T = S.shape[0]
        if T == 0:
            continue

        # Exact 38-dim state slices:
        # r0_pos=0:3, r0_quat=3:7, r0_qpos=7:19; r1_pos=19:22, r1_quat=22:26, r1_qpos=26:38
        # Thumb opposition (`thumb_proximal_1`) resolved dynamically from MuJoCo audit (default cols 7 and 26)
        r0_pos, r1_pos = S[:, 0:3], S[:, 19:22]
        eef_z = 0.5 * (r0_pos[:, 2] + r1_pos[:, 2])
        inter_dist = np.linalg.norm(r0_pos - r1_pos, axis=1)
        f_qpos = np.concatenate([S[:, 7:19], S[:, 26:38]], axis=1)
        f_qpos_mean = f_qpos.mean(axis=1)
        thumb_opp_q = 0.5 * (S[:, r0_thumb_opp_col] + S[:, r1_thumb_opp_col])

        w_pos_n = np.linalg.norm(A[:, ACTION_GROUPS["wrist_pos"]], axis=1)
        w_rot_n = np.linalg.norm(A[:, ACTION_GROUPS["wrist_rot"]], axis=1)
        f_act_n = np.linalg.norm(A[:, ACTION_GROUPS["fingers_all"]], axis=1)
        t_opp_a = 0.5 * (A[:, 11] + A[:, 23])

        diff_step0 = (A - ep["cf_actions_step0"]) if (include_cf and "cf_actions_step0" in ep) else None

        for t in range(T):
            u = float(t) / max(1.0, float(T - 1)) if T > 1 else 0.0
            b = min(n_bins - 1, int(u * n_bins))
            bins["eef_z_mean"][b].append(float(eef_z[t]))
            bins["inter_hand_dist"][b].append(float(inter_dist[t]))
            bins["finger_qpos_mean"][b].append(float(f_qpos_mean[t]))
            bins["thumb_opp_qpos_mean"][b].append(float(thumb_opp_q[t]))
            bins["wrist_pos_action_norm"][b].append(float(w_pos_n[t]))
            bins["wrist_rot_action_norm"][b].append(float(w_rot_n[t]))
            bins["finger_action_norm"][b].append(float(f_act_n[t]))
            bins["thumb_opp_action_mean"][b].append(float(t_opp_a[t]))

            if diff_step0 is not None:
                m_phase = _macro_phase(u)
                for gname, idxs in ACTION_GROUPS.items():
                    dvec = diff_step0[t, idxs]
                    l2 = float(np.linalg.norm(dvec))
                    rms = float(np.sqrt(np.mean(dvec ** 2)))
                    bins[f"cf_drift_step0_{gname}"][b].append(l2)
                    bins[f"cf_drift_step0_rms_{gname}"][b].append(rms)
                    macro[m_phase].setdefault(f"step0_l2_{gname}", []).append(l2)
                    macro[m_phase].setdefault(f"step0_rms_{gname}", []).append(rms)

        if include_cf and "chunk_drifts" in ep:
            for cd in ep["chunk_drifts"]:
                u = float(cd["step"]) / max(1.0, float(T - 1)) if T > 1 else 0.0
                b = min(n_bins - 1, int(u * n_bins))
                m_phase = _macro_phase(u)
                d8 = cd["chunk_diff_8x24"]  # (8, 24)
                for gname, idxs in ACTION_GROUPS.items():
                    sub = d8[:, idxs]
                    # Mean per-step L2 norm & per-dimension RMS across the 8-step overlap
                    l2 = float(np.mean(np.linalg.norm(sub, axis=1)))
                    rms = float(np.sqrt(np.mean(sub ** 2)))
                    bins[f"cf_drift_chunk8_{gname}"][b].append(l2)
                    bins[f"cf_drift_chunk8_rms_{gname}"][b].append(rms)
                    macro[m_phase].setdefault(f"chunk8_l2_{gname}", []).append(l2)
                    macro[m_phase].setdefault(f"chunk8_rms_{gname}", []).append(rms)

    summary_bins = {}
    for k, blist in bins.items():
        summary_bins[k] = {
            "mean": [round(float(np.mean(v)), 5) if v else None for v in blist],
            "std": [round(float(np.std(v)), 5) if v else None for v in blist],
        }

    summary_macro = {}
    for m in macro_names:
        summary_macro[m] = {
            k: round(float(np.mean(v)), 5) for k, v in macro[m].items() if v
        }

    return {
        "n_bins": n_bins,
        "bin_centers": [round((i + 0.5) / n_bins, 4) for i in range(n_bins)],
        "bins": summary_bins,
        "macro_phases": summary_macro,
    }


def write_kinematics_markdown(summary: Dict[str, Any], out_path: Path):
    bc = summary["base_bc"]
    fpo = summary["fpo_pp"]
    pca_act_bc = summary["pca"]["single_hand_6dof_action"]["base_bc"]
    pca_act_fpo = summary["pca"]["single_hand_6dof_action"]["fpo_pp"]
    pca_bi_bc = summary["pca"]["bimanual_12dof_action"]["base_bc"]
    pca_bi_fpo = summary["pca"]["bimanual_12dof_action"]["fpo_pp"]
    pca_q_bc = summary["pca"]["bimanual_24dof_qpos"]["base_bc"]
    pca_q_fpo = summary["pca"]["bimanual_24dof_qpos"]["fpo_pp"]
    macro = summary["phase_profiles"]["fpo_pp"]["macro_phases"]

    lines = [
        "# Track 4 — 24-DoF Bimanual Inspire Hand Kinematics, Wrist-vs-Finger RL Drift & Synergy PCA (`TwoArmBoxCleanup`)",
        "",
        "Zero-training post-hoc kinematic analysis comparing **`Base BC (EMA, H=8)`** vs. **`FPO++ (step_960000, H=16)`** (`zero_sampling=True`).",
        "",
        "## 1. Rollout Performance Summary",
        f"- **Base BC (`H=8`):** SR = **{bc['success_rate']*100:.1f}%** ({bc['successes']}/{bc['episodes']}) | AvgLen = `{bc['avg_length']:.1f}` | Total steps = `{bc['total_steps']}`",
        f"- **FPO++ (`H=16`):** SR = **{fpo['success_rate']*100:.1f}%** ({fpo['successes']}/{fpo['episodes']}) | AvgLen = `{fpo['avg_length']:.1f}` | Total steps = `{fpo['total_steps']}`",
        "",
        "## 2. Counterfactual State-Matched Policy Drift (`||a_FPO(s_t) - a_BC(s_t)||` at Identical Observations)",
        "",
        "| Manipulation Phase | Wrist All `L2` (12D) | Fingers All `L2` (12D) | Wrist Pos `RMS` (6D) | Wrist Rot `RMS` (6D) | 4-Finger Flex `RMS` (8D) | Thumb Flex `RMS` (2D) | Thumb Opp `RMS` (2D) | Finger/Wrist `L2` Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for phase_key, label in [
        ("approach", "Phase 1: Approach (`u ∈ [0.00, 0.35)`)"),
        ("contact_grasp", "Phase 2: Contact / Grasp (`u ∈ [0.35, 0.65)`)"),
        ("bimanual_lift", "Phase 3: Bimanual Lift (`u ∈ [0.65, 1.00]`)"),
    ]:
        mp = macro.get(phase_key, {})
        w_l2 = mp.get("chunk8_l2_wrist_all", 0.0)
        f_l2 = mp.get("chunk8_l2_fingers_all", 0.0)
        ratio = f_l2 / max(w_l2, 1e-8)
        lines.append(
            f"| {label} | {w_l2:.4f} | {f_l2:.4f} | {mp.get('chunk8_rms_wrist_pos', 0.0):.4f} | "
            f"{mp.get('chunk8_rms_wrist_rot', 0.0):.4f} | {mp.get('chunk8_rms_four_finger_flex', 0.0):.4f} | "
            f"{mp.get('chunk8_rms_thumb_flex', 0.0):.4f} | {mp.get('chunk8_rms_thumb_opp', 0.0):.4f} | **{ratio:.2f}×** |"
        )

    lines += [
        "",
        "## 3. Postural Hand Synergy PCA (`Santello et al.`)",
        "",
        "| Space | Policy | PC1 Var (%) | PC2 Var (%) | PC1+PC2 Cum (%) | PC3 Var (%) | Effective Dim (PR) | Subspace Angle (Top-2 PCs) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        f"| 6-DoF Single-Hand Action (pooled L+R) | `Base BC` | {pca_act_bc['explained_variance_ratio'][0]*100:.1f}% | {pca_act_bc['explained_variance_ratio'][1]*100:.1f}% | {pca_act_bc['cumulative_variance_ratio'][1]*100:.1f}% | {pca_act_bc['explained_variance_ratio'][2]*100:.1f}% | `{pca_act_bc['effective_dim_participation_ratio']:.2f}` | {summary['pca']['single_hand_6dof_action']['subspace_angles_deg_top2']}° |",
        f"| 6-DoF Single-Hand Action (pooled L+R) | `FPO++` | {pca_act_fpo['explained_variance_ratio'][0]*100:.1f}% | {pca_act_fpo['explained_variance_ratio'][1]*100:.1f}% | {pca_act_fpo['cumulative_variance_ratio'][1]*100:.1f}% | {pca_act_fpo['explained_variance_ratio'][2]*100:.1f}% | `{pca_act_fpo['effective_dim_participation_ratio']:.2f}` | — |",
        f"| 12-DoF Bimanual Finger Action | `Base BC` | {pca_bi_bc['explained_variance_ratio'][0]*100:.1f}% | {pca_bi_bc['explained_variance_ratio'][1]*100:.1f}% | {pca_bi_bc['cumulative_variance_ratio'][1]*100:.1f}% | {pca_bi_bc['explained_variance_ratio'][2]*100:.1f}% | `{pca_bi_bc['effective_dim_participation_ratio']:.2f}` | {summary['pca']['bimanual_12dof_action']['subspace_angles_deg_top2']}° |",
        f"| 12-DoF Bimanual Finger Action | `FPO++` | {pca_bi_fpo['explained_variance_ratio'][0]*100:.1f}% | {pca_bi_fpo['explained_variance_ratio'][1]*100:.1f}% | {pca_bi_fpo['cumulative_variance_ratio'][1]*100:.1f}% | {pca_bi_fpo['explained_variance_ratio'][2]*100:.1f}% | `{pca_bi_fpo['effective_dim_participation_ratio']:.2f}` | — |",
        f"| 24-DoF Physical Finger `qpos` | `Base BC` | {pca_q_bc['explained_variance_ratio'][0]*100:.1f}% | {pca_q_bc['explained_variance_ratio'][1]*100:.1f}% | {pca_q_bc['cumulative_variance_ratio'][1]*100:.1f}% | {pca_q_bc['explained_variance_ratio'][2]*100:.1f}% | `{pca_q_bc['effective_dim_participation_ratio']:.2f}` | {summary['pca']['bimanual_24dof_qpos']['subspace_angles_deg_top2']}° |",
        f"| 24-DoF Physical Finger `qpos` | `FPO++` | {pca_q_fpo['explained_variance_ratio'][0]*100:.1f}% | {pca_q_fpo['explained_variance_ratio'][1]*100:.1f}% | {pca_q_fpo['cumulative_variance_ratio'][1]*100:.1f}% | {pca_q_fpo['explained_variance_ratio'][2]*100:.1f}% | `{pca_q_fpo['effective_dim_participation_ratio']:.2f}` | — |",
        "",
        "### Single-Hand 6-DoF Action PC1 / PC2 Loadings",
        f"- **Base BC PC1:** `{pca_act_bc['top_loadings']['PC1']}`",
        f"- **Base BC PC2:** `{pca_act_bc['top_loadings']['PC2']}`",
        f"- **FPO++   PC1:** `{pca_act_fpo['top_loadings']['PC1']}`",
        f"- **FPO++   PC2:** `{pca_act_fpo['top_loadings']['PC2']}`",
        "",
    ]
    out_path.write_text("\n".join(lines))


@dataclass
class KinematicsConfig:
    env_name: str = "TwoArmBoxCleanup"
    bc_checkpoint: str = "downloaded_checkpoints/lainyisy_step_10000"
    fpo_checkpoint: str = "/root/autodl-tmp/FPO++/storage/runs/phaseB_fpo++_boxcleanup_s0/checkpoints/step_960000"
    bc_horizon: int = 8
    fpo_horizon: int = 16
    num_episodes: int = 50
    num_envs: int = 10
    output_dir: str = "/root/autodl-tmp/FPO++/storage/runs/track4_inspire_kinematics"
    device: str = "cuda"
    seed: int = 0
    debug: bool = False


def main(cfg: KinematicsConfig):
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading Base BC (EMA=True) from {cfg.bc_checkpoint} ...")
    bc_policy = load_policy(Path(cfg.bc_checkpoint), device=cfg.device, load_ema=True)
    logger.info(f"Loading FPO++ (EMA=False) from {cfg.fpo_checkpoint} ...")
    fpo_policy = load_policy(Path(cfg.fpo_checkpoint), device=cfg.device, load_ema=False)

    image_keys = [k.replace("observation.images.", "") for k in bc_policy.config.image_features]

    # Step 1: Ground-truth MuJoCo Inspire kinematics audit
    audit = audit_mujoco_inspire_kinematics(cfg.env_name, image_keys)
    (out_dir / "mujoco_kinematics_audit.json").write_text(json.dumps(audit, indent=2))

    # Step 2: Vectorized rollout collection (Base BC standalone, then FPO++ + counterfactual Base BC)
    env = create_vectorized_env(
        env_name=cfg.env_name,
        num_envs=cfg.num_envs,
        device=cfg.device,
        camera_size=84,
        video_key="agentview",
        debug=cfg.debug,
        expected_image_keys=image_keys,
    )
    try:
        logger.info(f"--> Collecting {cfg.num_episodes} Base BC (H={cfg.bc_horizon}) episodes...")
        bc_eps = collect_rollout_trajectories(
            policy=bc_policy,
            env=env,
            num_episodes=cfg.num_episodes,
            n_action_steps=cfg.bc_horizon,
            counterfactual_policy=None,
            zero_sampling=True,
        )

        logger.info(
            f"--> Collecting {cfg.num_episodes} FPO++ (H={cfg.fpo_horizon}) episodes "
            f"with state-matched counterfactual Base BC queries..."
        )
        fpo_eps = collect_rollout_trajectories(
            policy=fpo_policy,
            env=env,
            num_episodes=cfg.num_episodes,
            n_action_steps=cfg.fpo_horizon,
            counterfactual_policy=bc_policy,
            zero_sampling=True,
        )
    finally:
        env.close()

    # Step 3: Postural Hand Synergy PCA
    bc_actions_all = np.concatenate([e["actions"] for e in bc_eps], axis=0)
    fpo_actions_all = np.concatenate([e["actions"] for e in fpo_eps], axis=0)
    bc_states_all = np.concatenate([e["states"] for e in bc_eps], axis=0)
    fpo_states_all = np.concatenate([e["states"] for e in fpo_eps], axis=0)

    # Pooled 6-DoF single-hand finger commands (Right + Left stacked)
    bc_6dof = np.concatenate(
        [bc_actions_all[:, ACTION_GROUPS["right_fingers"]], bc_actions_all[:, ACTION_GROUPS["left_fingers"]]], axis=0
    )
    fpo_6dof = np.concatenate(
        [fpo_actions_all[:, ACTION_GROUPS["right_fingers"]], fpo_actions_all[:, ACTION_GROUPS["left_fingers"]]], axis=0
    )

    bc_12dof = bc_actions_all[:, ACTION_GROUPS["fingers_all"]]
    fpo_12dof = fpo_actions_all[:, ACTION_GROUPS["fingers_all"]]

    bc_24q = np.concatenate([bc_states_all[:, 7:19], bc_states_all[:, 26:38]], axis=1)
    fpo_24q = np.concatenate([fpo_states_all[:, 7:19], fpo_states_all[:, 26:38]], axis=1)

    bi12_names = [f"R_{n}" for n in FINGER_DRIVE_LABELS] + [f"L_{n}" for n in FINGER_DRIVE_LABELS]
    q24_names, r0_opp_col, r1_opp_col = resolve_qpos_joint_metadata(audit)

    pca_6_bc = compute_pca_stats(bc_6dof, FINGER_DRIVE_LABELS)
    pca_6_fpo = compute_pca_stats(fpo_6dof, FINGER_DRIVE_LABELS)
    ang_6 = compute_subspace_principal_angles_deg(pca_6_bc.pop("_components_raw"), pca_6_fpo.pop("_components_raw"), k=2)

    pca_12_bc = compute_pca_stats(bc_12dof, bi12_names)
    pca_12_fpo = compute_pca_stats(fpo_12dof, bi12_names)
    ang_12 = compute_subspace_principal_angles_deg(pca_12_bc.pop("_components_raw"), pca_12_fpo.pop("_components_raw"), k=2)

    pca_24_bc = compute_pca_stats(bc_24q, q24_names)
    pca_24_fpo = compute_pca_stats(fpo_24q, q24_names)
    ang_24 = compute_subspace_principal_angles_deg(pca_24_bc.pop("_components_raw"), pca_24_fpo.pop("_components_raw"), k=2)

    # Step 4: Phase-aligned kinematics & counterfactual policy drift
    prof_bc = compute_phase_profiles(bc_eps, n_bins=20, include_cf=False, r0_thumb_opp_col=r0_opp_col, r1_thumb_opp_col=r1_opp_col)
    prof_bc_succ = compute_phase_profiles([e for e in bc_eps if e["success"]], n_bins=20, include_cf=False, r0_thumb_opp_col=r0_opp_col, r1_thumb_opp_col=r1_opp_col)
    prof_bc_fail = compute_phase_profiles([e for e in bc_eps if not e["success"]], n_bins=20, include_cf=False, r0_thumb_opp_col=r0_opp_col, r1_thumb_opp_col=r1_opp_col)
    prof_fpo = compute_phase_profiles(fpo_eps, n_bins=20, include_cf=True, r0_thumb_opp_col=r0_opp_col, r1_thumb_opp_col=r1_opp_col)

    # Global per-dimension mean abs counterfactual drift:
    # (a) step0 across all steps, and (b) pure state-matched 8-step chunk diff at chunk boundaries (unconfounded by horizon phase)
    fpo_cf_all = np.concatenate([e["cf_actions_step0"] for e in fpo_eps], axis=0)
    abs_diff_all = np.abs(fpo_actions_all - fpo_cf_all)
    per_dim_mad = [round(float(x), 5) for x in abs_diff_all.mean(axis=0).tolist()]

    chunk8_diffs_all = [
        cd["chunk_diff_8x24"] for ep in fpo_eps for cd in ep.get("chunk_drifts", [])
    ]
    if chunk8_diffs_all:
        chunk8_arr = np.concatenate(chunk8_diffs_all, axis=0)  # (N_chunks*8, 24)
        per_dim_chunk8_mad = [round(float(x), 5) for x in np.abs(chunk8_arr).mean(axis=0).tolist()]
    else:
        per_dim_chunk8_mad = []

    summary = {
        "env_name": cfg.env_name,
        "base_bc": {
            "checkpoint": cfg.bc_checkpoint,
            "horizon": cfg.bc_horizon,
            "episodes": len(bc_eps),
            "successes": int(sum(e["success"] for e in bc_eps)),
            "success_rate": float(np.mean([e["success"] for e in bc_eps])),
            "avg_length": float(np.mean([e["length"] for e in bc_eps])),
            "total_steps": int(bc_actions_all.shape[0]),
        },
        "fpo_pp": {
            "checkpoint": cfg.fpo_checkpoint,
            "horizon": cfg.fpo_horizon,
            "episodes": len(fpo_eps),
            "successes": int(sum(e["success"] for e in fpo_eps)),
            "success_rate": float(np.mean([e["success"] for e in fpo_eps])),
            "avg_length": float(np.mean([e["length"] for e in fpo_eps])),
            "total_steps": int(fpo_actions_all.shape[0]),
        },
        "counterfactual_per_dim_mean_abs_drift_24": per_dim_mad,
        "counterfactual_per_dim_chunk8_mad_24": per_dim_chunk8_mad,
        "pca": {
            "single_hand_6dof_action": {
                "base_bc": pca_6_bc,
                "fpo_pp": pca_6_fpo,
                "subspace_angles_deg_top2": ang_6,
            },
            "bimanual_12dof_action": {
                "base_bc": pca_12_bc,
                "fpo_pp": pca_12_fpo,
                "subspace_angles_deg_top2": ang_12,
            },
            "bimanual_24dof_qpos": {
                "base_bc": pca_24_bc,
                "fpo_pp": pca_24_fpo,
                "subspace_angles_deg_top2": ang_24,
            },
        },
        "phase_profiles": {
            "base_bc": prof_bc,
            "base_bc_success": prof_bc_succ,
            "base_bc_fail": prof_bc_fail,
            "fpo_pp": prof_fpo,
        },
        "kinematics_audit_summary": {
            "action_dim": audit["action_dim"],
            "state_dim": audit["state_dim"],
            "low_dim_keys": audit["low_dim_keys"],
            "low_dim_shapes": audit["low_dim_shapes"],
        },
    }

    json_path = out_dir / "kinematics_summary.json"
    md_path = out_dir / "kinematics_summary.md"
    json_path.write_text(json.dumps(summary, indent=2))
    write_kinematics_markdown(summary, md_path)

    # Save compact raw action/qpos arrays (float16/32) for any future deep-dive plotting
    np.savez_compressed(
        out_dir / "kinematics_arrays.npz",
        bc_actions=bc_actions_all.astype(np.float32),
        fpo_actions=fpo_actions_all.astype(np.float32),
        fpo_cf_bc_actions=fpo_cf_all.astype(np.float32),
        bc_24q=bc_24q.astype(np.float32),
        fpo_24q=fpo_24q.astype(np.float32),
    )

    logger.info("=" * 84)
    logger.info(f"Track 4 Inspire Kinematics Analysis COMPLETE! Summary saved to: {md_path}")
    logger.info("=" * 84)
    print("\n" + md_path.read_text())


if __name__ == "__main__":
    cfg = tyro.cli(KinematicsConfig, config=(tyro.conf.FlagConversionOff,))
    main(cfg)
