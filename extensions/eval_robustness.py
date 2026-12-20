#!/usr/bin/env python
"""
Track 2 — Clean Zero-Shot Physical Perturbation, Occlusion & Execution-Horizon Robustness Evaluator.

Evaluates pretrained Base BC vs. FPO++ fine-tuned checkpoints on TwoArmBoxCleanup
strictly with deterministic zero-sampling (zero_sampling=True), across:
  - Physical / visual perturbations: nominal, low_friction, high_mass, occlude_patch, drop_wrist_cam
  - Execution horizons: n_action_steps in {4, 8, 16}

Reports both absolute Success Rate and relative retention (SR_perturbed / SR_nominal).
Does NOT modify any file inside fpo-control/.
"""

from __future__ import annotations

import copy
import csv
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imageio
import mujoco
import numpy as np
import torch
import tyro
from PIL import Image, ImageDraw, ImageFont

# Ensure manipulation_experiments is importable both in main process and spawn workers
REPO_MANIP_DIR = os.environ.get(
    "FPO_MANIP_DIR",
    str(Path(__file__).resolve().parent.parent / "fpo-control" / "manipulation_experiments"),
)
if REPO_MANIP_DIR not in sys.path:
    sys.path.insert(0, REPO_MANIP_DIR)

import gymnasium as gym
from src.dexmg_env import RobosuiteGymWrapper, VectorizedEnvWrapper
from src.flow_model import FlowMatchingPolicy
from eval_checkpoint import load_policy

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


# -----------------------------------------------------------------------------
# Perturbation definitions
# -----------------------------------------------------------------------------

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


@dataclass
class PerturbationSpec:
    name: str
    friction_scale: float = 1.0
    mass_scale: float = 1.0
    occlusion_mode: str = "none"  # "none", "patch_agentview", "patch_robot0_wrist", "patch_all", "drop_robot0_wrist"
    patch_size: int = 24          # pixels out of 84x84 (~8.2% area)


DEFAULT_CONDITIONS: List[PerturbationSpec] = [
    PerturbationSpec(name="nominal", friction_scale=1.0, mass_scale=1.0, occlusion_mode="none"),
    PerturbationSpec(name="low_friction_0.2x", friction_scale=0.2, mass_scale=1.0, occlusion_mode="none"),
    PerturbationSpec(name="high_mass_5.0x", friction_scale=1.0, mass_scale=5.0, occlusion_mode="none"),
    PerturbationSpec(name="occlude_agentview_24px", friction_scale=1.0, mass_scale=1.0, occlusion_mode="patch_agentview", patch_size=24),
    PerturbationSpec(name="occlude_wrist0_24px", friction_scale=1.0, mass_scale=1.0, occlusion_mode="patch_robot0_wrist", patch_size=24),
]


class PerturbedRobosuiteGymWrapper(RobosuiteGymWrapper):
    """Subclass of RobosuiteGymWrapper that reapplies physics perturbations on every reset()
    (required because robosuite hard_reset rebuilds self.sim from XML on reset) and applies
    deterministic visual occlusion on camera observations.
    """

    def __init__(
        self,
        *args,
        friction_scale: float = 1.0,
        mass_scale: float = 1.0,
        occlusion_mode: str = "none",
        patch_size: int = 30,
        **kwargs,
    ):
        self.friction_scale = float(friction_scale)
        self.mass_scale = float(mass_scale)
        self.occlusion_mode = occlusion_mode
        self.patch_size = int(patch_size)
        self._logged_perturbation_details = False
        super().__init__(*args, **kwargs)

    def _is_movable_object_body(self, body_name: str, body_mass: float) -> bool:
        # Exclude static/heavy container bases (e.g. box_obj_root ~156 kg) and robot/table bodies
        if body_mass <= 1e-6 or body_mass > 10.0 or not body_name:
            return False
        lower = body_name.lower()
        return not any(lower.startswith(p) for p in NON_OBJECT_BODY_PREFIXES)

    def _apply_physics_perturbations(self):
        if self.friction_scale == 1.0 and self.mass_scale == 1.0:
            return

        sim = self.env.sim
        mj_model = sim.model._model
        mj_data = sim.data._data

        # 1. Contact friction scaling:
        # In MuJoCo, contact friction defaults to max(geom1.friction, geom2.friction).
        # Scaling all geoms uniformly ensures effective contact friction scales by friction_scale.
        if self.friction_scale != 1.0:
            orig_f_mean = float(np.mean(mj_model.geom_friction[:, 0]))
            mj_model.geom_friction[:, :] *= self.friction_scale
            new_f_mean = float(np.mean(mj_model.geom_friction[:, 0]))
        else:
            orig_f_mean = new_f_mean = float(np.mean(mj_model.geom_friction[:, 0]))

        # 2. Movable object mass & inertia scaling (strictly excluding robot links / table / static containers):
        # CRITICAL: mujoco.mj_setConst() resets mj_data.qpos to qpos0 internally!
        # We MUST save and restore qpos/qvel/mocap/ctrl around mj_setConst so initial object poses stay intact.
        perturbed_bodies = []
        if self.mass_scale != 1.0:
            qpos_saved = mj_data.qpos.copy()
            qvel_saved = mj_data.qvel.copy()
            ctrl_saved = mj_data.ctrl.copy()
            mocap_pos_saved = mj_data.mocap_pos.copy() if mj_model.nmocap > 0 else None
            mocap_quat_saved = mj_data.mocap_quat.copy() if mj_model.nmocap > 0 else None

            for bid in range(mj_model.nbody):
                bname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
                bmass = float(mj_model.body_mass[bid])
                if self._is_movable_object_body(bname, bmass):
                    mj_model.body_mass[bid] = bmass * self.mass_scale
                    mj_model.body_inertia[bid, :] *= self.mass_scale
                    perturbed_bodies.append((bname, round(bmass, 4), round(float(mj_model.body_mass[bid]), 4)))

            mujoco.mj_setConst(mj_model, mj_data)
            mj_data.qpos[:] = qpos_saved
            mj_data.qvel[:] = qvel_saved
            mj_data.ctrl[:] = ctrl_saved
            if mocap_pos_saved is not None:
                mj_data.mocap_pos[:] = mocap_pos_saved
                mj_data.mocap_quat[:] = mocap_quat_saved

        sim.forward()

        if not self._logged_perturbation_details and self.env_id == 0:
            all_non_robot = [
                (mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or "", round(float(mj_model.body_mass[bid]), 4))
                for bid in range(mj_model.nbody)
                if not any((mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower().startswith(p) for p in NON_OBJECT_BODY_PREFIXES)
                and float(mj_model.body_mass[bid]) > 1e-6
            ]
            logger.info(
                f"[Perturbation Applied | env_id=0] friction_scale={self.friction_scale} "
                f"(mean sliding friction {orig_f_mean:.3f} -> {new_f_mean:.3f}) | "
                f"mass_scale={self.mass_scale} | perturbed_bodies={perturbed_bodies} | "
                f"all_non_robot_bodies={all_non_robot}"
            )
            self._logged_perturbation_details = True

    def _mask_center_patch(self, img: np.ndarray) -> np.ndarray:
        out = img.copy()  # (C, H, W)
        _, h, w = out.shape
        ps = min(self.patch_size, h, w)
        y0 = (h - ps) // 2
        x0 = (w - ps) // 2
        out[:, y0 : y0 + ps, x0 : x0 + ps] = 0.0
        return out

    def _apply_visual_occlusion(self, processed_obs: dict) -> dict:
        if self.occlusion_mode == "none":
            return processed_obs

        if self.occlusion_mode == "drop_robot0_wrist":
            key = "observation.images.robot0_eye_in_hand"
            if key in processed_obs:
                processed_obs[key] = np.zeros_like(processed_obs[key])
            return processed_obs

        if self.occlusion_mode == "patch_agentview":
            key = "observation.images.agentview"
            if key in processed_obs:
                processed_obs[key] = self._mask_center_patch(processed_obs[key])
            return processed_obs

        if self.occlusion_mode == "patch_robot0_wrist":
            key = "observation.images.robot0_eye_in_hand"
            if key in processed_obs:
                processed_obs[key] = self._mask_center_patch(processed_obs[key])
            return processed_obs

        if self.occlusion_mode == "patch_all":
            for key, val in processed_obs.items():
                if key.startswith("observation.images."):
                    processed_obs[key] = self._mask_center_patch(val)
            return processed_obs

        raise ValueError(f"Unknown occlusion_mode: {self.occlusion_mode}")

    def reset(self, *, seed=None, options=None):
        obs = self.env.reset()
        self._apply_physics_perturbations()
        # Re-read observations after physics forward pass (state unchanged, ensures consistency)
        processed_obs = self._process_obs(obs)
        processed_obs = self._apply_visual_occlusion(processed_obs)
        self._last_obs = processed_obs
        self.episode_steps = 0
        return processed_obs, {}

    def step(self, action):
        processed_obs, reward_scalar, terminated_scalar, truncated_scalar, info = super().step(action)
        processed_obs = self._apply_visual_occlusion(processed_obs)
        return processed_obs, reward_scalar, terminated_scalar, truncated_scalar, info


def make_perturbed_env(
    env_name: str,
    video_key: str,
    camera_size: int,
    render_size: Tuple[int, int],
    render_gpu_device_id: int,
    env_id: int,
    expected_image_keys: Optional[List[str]],
    spec: PerturbationSpec,
):
    def _make():
        return PerturbedRobosuiteGymWrapper(
            env_name=env_name,
            num_envs=1,
            video_key=video_key,
            render_gpu_device_id=render_gpu_device_id,
            camera_size=camera_size,
            render_size=render_size,
            env_id=env_id,
            expected_image_keys=expected_image_keys,
            friction_scale=spec.friction_scale,
            mass_scale=spec.mass_scale,
            occlusion_mode=spec.occlusion_mode,
            patch_size=spec.patch_size,
        )

    return _make


def create_perturbed_vectorized_env(
    env_name: str,
    num_envs: int,
    spec: PerturbationSpec,
    device: str = "cuda",
    camera_size: int = 84,
    render_size: Tuple[int, int] = (240, 320),
    expected_image_keys: Optional[List[str]] = None,
    debug: bool = False,
) -> VectorizedEnvWrapper:
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible:
        visible_ids = [int(x) for x in cuda_visible.split(",")]
    else:
        visible_ids = list(range(max(1, torch.cuda.device_count())))

    env_fns = [
        make_perturbed_env(
            env_name=env_name,
            video_key="agentview",
            camera_size=camera_size,
            render_size=render_size,
            render_gpu_device_id=visible_ids[0],
            env_id=i,
            expected_image_keys=expected_image_keys,
            spec=spec,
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

    wrapped = VectorizedEnvWrapper(vec_env, "agentview", device)
    wrapped.env_name = env_name
    return wrapped


# -----------------------------------------------------------------------------
# Evaluation runner
# -----------------------------------------------------------------------------

def _annotate_frame(frame: np.ndarray, title: str, step: int, is_success: bool, font=None) -> np.ndarray:
    pil_img = Image.fromarray(frame)
    draw = ImageDraw.Draw(pil_img)
    status = "SUCCESS" if is_success else "FAIL"
    color = (0, 255, 0) if is_success else (255, 0, 0)
    draw.text((8, 8), title, fill=(255, 255, 255), font=font)
    draw.text((8, 22), f"Step {step} | {status}", fill=color, font=font)
    return np.array(pil_img)


def evaluate_policy_on_env(
    policy: FlowMatchingPolicy,
    env: VectorizedEnvWrapper,
    num_episodes: int,
    n_action_steps: int,
    zero_sampling: bool = True,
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
    all_returns: List[float] = []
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
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 10)
        except Exception:
            font = ImageFont.load_default()

    total_steps = 0
    t0 = time.perf_counter()

    while len(all_successes) < num_episodes:
        with torch.inference_mode():
            action, _ = policy.select_action(obs, zero_sampling=zero_sampling, sde_sampling=False)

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
            policy.reset(env_ids=done_ids)
            for idx_t in done_ids:
                idx = int(idx_t.item())
                is_success = float(reward[idx].item()) == 1.0
                if len(all_successes) < num_episodes:
                    all_successes.append(int(is_success))
                    all_returns.append(ep_returns[idx])
                    all_lengths.append(ep_steps[idx])

                if record_video and idx == 0 and recorded_eps < max_video_episodes:
                    # Drop post-reset frame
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
        "fps": float(total_steps / max(1e-6, elapsed)),
        "elapsed_sec": float(elapsed),
    }


@dataclass
class RobustnessEvalConfig:
    env_name: str = "TwoArmBoxCleanup"
    bc_checkpoint: str = "downloaded_checkpoints/lainyisy_step_10000"
    fpo_checkpoint: str = "/root/autodl-tmp/FPO++/storage/runs/phaseB_fpo++_boxcleanup_s0/checkpoints/step_960000"
    num_episodes: int = 50
    num_envs: int = 15
    horizons: List[int] = field(default_factory=lambda: [4, 8, 16])
    conditions: Optional[List[str]] = None  # None => all 5 DEFAULT_CONDITIONS
    save_sample_videos: bool = True
    video_horizon: int = 8  # Save 3-episode qualitative videos at this horizon per condition & policy
    output_dir: str = "/root/autodl-tmp/FPO++/storage/runs/track2_robustness_boxcleanup"
    device: str = "cuda"
    seed: int = 0
    debug: bool = False


def write_summary_markdown(results: List[dict], out_path: Path):
    # Index nominal SR by (policy, n_action_steps)
    nom_sr: Dict[Tuple[str, int], float] = {}
    for r in results:
        if r["condition"] == "nominal":
            nom_sr[(r["policy"], r["n_action_steps"])] = r["success_rate"]

    lines = [
        "# Track 2 — Clean Zero-Shot Physical & Visual Robustness Results (`TwoArmBoxCleanup`)",
        "",
        "All evaluations use deterministic **`zero_sampling=True`** (zero DR during training).",
        "",
        "| Policy | `n_action_steps` | Condition | Episodes | Success Rate (%) | SE (%) | Relative Retention (`SR/SR_nom`) | Delta SR (%) | Avg Len | FPS |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        base = nom_sr.get((r["policy"], r["n_action_steps"]), None)
        if base is not None and base > 1e-6:
            rel = f"{(r['success_rate'] / base) * 100:.1f}%"
            delta = f"{(r['success_rate'] - base) * 100:+.1f}%"
        else:
            rel = "N/A"
            delta = "N/A"
        lines.append(
            f"| {r['policy']} | {r['n_action_steps']} | `{r['condition']}` | {r['episodes']} | "
            f"**{r['success_rate']*100:.1f}%** | ±{r['success_rate_se']*100:.1f}% | {rel} | {delta} | "
            f"{r['avg_episode_length']:.1f} | {r['fps']:.1f} |"
        )
    out_path.write_text("\n".join(lines) + "\n")


def main(cfg: RobustnessEvalConfig):
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "robustness_results.json"
    csv_path = out_dir / "robustness_results.csv"
    md_path = out_dir / "robustness_summary.md"

    # Load both policies once on GPU
    logger.info(f"Loading Base BC (EMA=True) from {cfg.bc_checkpoint} ...")
    bc_policy = load_policy(Path(cfg.bc_checkpoint), device=cfg.device, load_ema=True)
    logger.info(f"Loading FPO++ (EMA=False) from {cfg.fpo_checkpoint} ...")
    fpo_policy = load_policy(Path(cfg.fpo_checkpoint), device=cfg.device, load_ema=False)

    policies = [
        ("Base_BC", bc_policy),
        ("FPO++_960k", fpo_policy),
    ]
    image_keys = [k.replace("observation.images.", "") for k in bc_policy.config.image_features]
    logger.info(f"Using image keys: {image_keys}")

    selected_specs = [
        s for s in DEFAULT_CONDITIONS if (cfg.conditions is None or s.name in cfg.conditions)
    ]
    if not selected_specs:
        raise ValueError(f"No matching conditions found for {cfg.conditions}")

    all_results: List[dict] = []
    t_all = time.perf_counter()

    for spec in selected_specs:
        logger.info("=" * 80)
        logger.info(
            f"Condition: {spec.name} | friction={spec.friction_scale} | mass={spec.mass_scale} | "
            f"occlusion={spec.occlusion_mode} (patch={spec.patch_size})"
        )
        logger.info("=" * 80)

        env = create_perturbed_vectorized_env(
            env_name=cfg.env_name,
            num_envs=cfg.num_envs,
            spec=spec,
            device=cfg.device,
            camera_size=84,
            expected_image_keys=image_keys,
            debug=cfg.debug,
        )

        try:
            for policy_name, policy in policies:
                for h_steps in cfg.horizons:
                    vid_path = None
                    if cfg.save_sample_videos and h_steps == cfg.video_horizon:
                        vid_path = out_dir / "videos" / f"{policy_name}_h{h_steps}_{spec.name}.mp4"

                    logger.info(f"--> Evaluating {policy_name} | n_action_steps={h_steps} | {spec.name} ({cfg.num_episodes} eps)...")
                    metrics = evaluate_policy_on_env(
                        policy=policy,
                        env=env,
                        num_episodes=cfg.num_episodes,
                        n_action_steps=h_steps,
                        zero_sampling=True,
                        save_video_path=vid_path,
                        max_video_episodes=3 if vid_path is not None else 0,
                        video_title=f"{policy_name} | H={h_steps} | {spec.name}",
                    )
                    row = {
                        "policy": policy_name,
                        "n_action_steps": h_steps,
                        "condition": spec.name,
                        "friction_scale": spec.friction_scale,
                        "mass_scale": spec.mass_scale,
                        "occlusion_mode": spec.occlusion_mode,
                        **metrics,
                    }
                    all_results.append(row)
                    logger.info(
                        f"    RESULT: {policy_name} | H={h_steps} | {spec.name} => "
                        f"SR={metrics['success_rate']*100:.1f}% +/- {metrics['success_rate_se']*100:.1f}% "
                        f"({metrics['successes']}/{metrics['episodes']}) | avg_len={metrics['avg_episode_length']:.1f} | "
                        f"FPS={metrics['fps']:.1f} | {metrics['elapsed_sec']:.1f}s"
                    )

                    # Save incrementally after every cell so zero progress is ever lost
                    json_path.write_text(json.dumps(all_results, indent=2))
                    with open(csv_path, "w", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
                        writer.writeheader()
                        writer.writerows(all_results)
                    write_summary_markdown(all_results, md_path)
        finally:
            env.close()

    total_min = (time.perf_counter() - t_all) / 60.0
    logger.info("=" * 80)
    logger.info(f"Track 2 Robustness Evaluation COMPLETE in {total_min:.1f} min!")
    logger.info(f"Summary saved to: {md_path}")
    logger.info("=" * 80)
    print("\n" + md_path.read_text())


if __name__ == "__main__":
    cfg = tyro.cli(RobustnessEvalConfig, config=(tyro.conf.FlagConversionOff,))
    main(cfg)
