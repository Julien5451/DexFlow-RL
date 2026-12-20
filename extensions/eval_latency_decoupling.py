#!/usr/bin/env python
"""
P0 Experiment 2 — Decoupling Control Latency Phase-Alignment vs. Replanning Frequency
(`TwoArmBoxCleanup`, Zero Training, Existing Frozen Checkpoints).

Directly answers the scientific question:
  "When skipping the first 2 stale actions [2:16] recovers 100 ms latency SR from 58% -> 98%,
   how much gain comes from phase alignment vs. simply replanning more frequently (every 14 steps)?"

Protocol (Fixed predicted chunk horizon H_pred = 16):
  Slicing strategies compared head-to-head:
    - `orig_0_16`  : execute chunks[:, 0:16, :]  (exec_len = 16, baseline)
    - `freq_0_14`  : execute chunks[:, 0:14, :]  (exec_len = 14 on moving boundaries, replan-freq control!)
    - `align_2_16` : execute chunks[:, 2:16, :]  (exec_len = 14 on moving boundaries, phase-aligned skip-2!)
    - `freq_0_15`  : execute chunks[:, 0:15, :]  (exec_len = 15, matched control for 50 ms)
    - `align_1_16` : execute chunks[:, 1:16, :]  (exec_len = 15, phase-aligned skip-1 for 50 ms)
    - `adaptive`   : execute chunks[:, d:16, :]  using episode-level nominal delay estimate d (optional)

  Latency regimes evaluated:
    1. `delay_0ms`                   : obs=0, act=0 (tests lead-phase overshoot of skip-2!)
    2. `delay_50ms`                  : obs=1, act=0 (50 ms constant)
    3. `delay_100ms`                 : obs=1, act=1 (100 ms constant; exact Track 2B regime)
    4. `delay_random_0_50_100ms`     : per-episode random delay in {0, 50, 100} ms
    5. `delay_jitter_50_100ms`       : per-step stochastic jitter between 1 and 2 steps (50-100 ms)
    6. `delay_100ms_jitter_framedrop`: 100 ms base + stochastic +50 ms spike (25%) + 15% camera frame-drop/hold

Does NOT modify any file inside `fpo-control/`.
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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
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

from eval_checkpoint import load_policy
from sim2real_env import Sim2RealRobosuiteGymWrapper, Sim2RealSpec
from src.dexmg_env import VectorizedEnvWrapper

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
class LatencyConditionSpec(Sim2RealSpec):
    """Extends Sim2RealSpec with random per-episode delay, per-step jitter, and camera frame drops."""

    random_delay_choices: Optional[Tuple[Tuple[int, int], ...]] = None  # tuple of (obs_d, act_d) pairs
    obs_jitter_extra_prob: float = 0.0   # probability of +1 extra step observation staleness on a given step
    frame_drop_prob: float = 0.0         # probability that RGB camera frames freeze (hold previous frame)


def build_latency_decoupling_conditions() -> List[LatencyConditionSpec]:
    return [
        LatencyConditionSpec(
            name="delay_0ms",
            obs_delay_steps=0,
            act_delay_steps=0,
        ),
        LatencyConditionSpec(
            name="delay_50ms",
            obs_delay_steps=1,
            act_delay_steps=0,
        ),
        LatencyConditionSpec(
            name="delay_100ms",
            obs_delay_steps=1,
            act_delay_steps=1,
        ),
        LatencyConditionSpec(
            name="delay_random_0_50_100ms",
            obs_delay_steps=0,
            act_delay_steps=0,
            random_delay_choices=((0, 0), (1, 0), (1, 1)),
        ),
        LatencyConditionSpec(
            name="delay_jitter_50_100ms",
            obs_delay_steps=1,
            act_delay_steps=0,
            obs_jitter_extra_prob=0.50,  # 50% 1-step (50ms), 50% 2-step (100ms)
        ),
        LatencyConditionSpec(
            name="delay_100ms_jitter_framedrop",
            obs_delay_steps=1,
            act_delay_steps=1,
            obs_jitter_extra_prob=0.25,  # 100ms base, 25% spike to 150ms
            frame_drop_prob=0.15,        # 15% camera frame drop (hold last RGB frame)
        ),
    ]


@dataclass(frozen=True)
class ChunkSliceStrategy:
    """Defines how a fixed 16-step predicted chunk is sliced at each replanning boundary."""

    name: str
    slice_start: int   # applied when ep_steps > 0 (stationary step 0 always starts at 0)
    slice_end: int     # applied when ep_steps > 0 (stationary step 0 executes 0:16 for apples-to-apples boundary sync)
    strict_step0: bool = False  # if True, apply [slice_start:slice_end] on step 0 as well

    @property
    def moving_exec_len(self) -> int:
        return self.slice_end - self.slice_start


DEFAULT_STRATEGIES: List[ChunkSliceStrategy] = [
    ChunkSliceStrategy("orig_0_16", slice_start=0, slice_end=16, strict_step0=False),
    ChunkSliceStrategy("freq_0_14", slice_start=0, slice_end=14, strict_step0=False),
    ChunkSliceStrategy("align_2_16", slice_start=2, slice_end=16, strict_step0=False),
    ChunkSliceStrategy("freq_0_15", slice_start=0, slice_end=15, strict_step0=False),
    ChunkSliceStrategy("align_1_16", slice_start=1, slice_end=16, strict_step0=False),
]


class LatencyJitterRobosuiteGymWrapper(Sim2RealRobosuiteGymWrapper):
    """Extends Sim2RealRobosuiteGymWrapper with per-episode random delay, per-step jitter,
    and camera frame-drop/hold perturbations while keeping base physics 100% identical.
    """

    def __init__(self, *args, spec: Optional[LatencyConditionSpec] = None, rng_seed: int = 0, **kwargs):
        lat_spec = spec if spec is not None else LatencyConditionSpec()
        super().__init__(*args, spec=lat_spec, rng_seed=rng_seed, **kwargs)
        self.lat_spec: LatencyConditionSpec = lat_spec
        self._ep_obs_delay: int = int(lat_spec.obs_delay_steps)
        self._ep_act_delay: int = int(lat_spec.act_delay_steps)
        self._obs_history: deque = deque()
        self._last_rgb_frames: Dict[str, np.ndarray] = {}

    def _apply_frame_drop(self, obs_dict: dict, is_reset: bool) -> dict:
        out = self._copy_obs(obs_dict)
        if is_reset:
            self._last_rgb_frames = {
                k: v.copy() for k, v in out.items() if k.startswith("observation.images.")
            }
            return out

        if self.lat_spec.frame_drop_prob > 0.0 and self._rng.random() < self.lat_spec.frame_drop_prob:
            # Drop current camera packet -> hold previous RGB frames (proprioception still arrives)
            for k, prev_img in self._last_rgb_frames.items():
                if k in out:
                    out[k] = prev_img.copy()
        else:
            for k, v in out.items():
                if k.startswith("observation.images."):
                    self._last_rgb_frames[k] = v.copy()
        return out

    def reset(self, *, seed=None, options=None):
        obs = self.env.reset()
        self._ep_is_clean_anchor = False
        self._apply_physics_and_motor_perturbations()
        self._sample_episode_proprio_bias()
        self._sample_episode_visual_ops()
        self._prev_filtered_action = None

        if self.lat_spec.random_delay_choices:
            idx = int(self._rng.integers(0, len(self.lat_spec.random_delay_choices)))
            self._ep_obs_delay, self._ep_act_delay = self.lat_spec.random_delay_choices[idx]
        else:
            self._ep_obs_delay = int(self.lat_spec.obs_delay_steps)
            self._ep_act_delay = int(self.lat_spec.act_delay_steps)

        processed_obs = self._process_obs(obs)
        processed_obs = self._apply_proprio_noise(processed_obs)
        processed_obs = self._apply_visual_occlusion(processed_obs)
        processed_obs = self._apply_frame_drop(processed_obs, is_reset=True)

        max_obs_hist = self._ep_obs_delay + (1 if self.lat_spec.obs_jitter_extra_prob > 0.0 else 0) + 1
        self._obs_history = deque(
            [self._copy_obs(processed_obs) for _ in range(max_obs_hist)],
            maxlen=max_obs_hist,
        )

        self._act_queue.clear()
        act_dim = int(self.action_space.shape[0])
        for _ in range(self._ep_act_delay):
            self._act_queue.append(np.zeros(act_dim, dtype=np.float32))

        self._last_obs = self._copy_obs(processed_obs)
        self.episode_steps = 0
        return self._copy_obs(processed_obs), {}

    def step(self, action):
        if hasattr(action, "cpu"):
            action = action.cpu().numpy()
        action = np.asarray(action, dtype=np.float32)
        if action.ndim > 1:
            action = action[0]

        if self._ep_act_delay > 0:
            self._act_queue.append(action.copy())
            exec_action = self._act_queue.popleft()
        else:
            exec_action = action

        exec_action = self._filter_motor_lag(exec_action)
        # Call RobosuiteGymWrapper.step directly (skip Sim2RealRobosuiteGymWrapper's static delay queues)
        processed_obs, reward_scalar, terminated_scalar, truncated_scalar, info = (
            super(Sim2RealRobosuiteGymWrapper, self).step(exec_action)
        )
        processed_obs = self._apply_proprio_noise(processed_obs)
        processed_obs = self._apply_visual_occlusion(processed_obs)
        processed_obs = self._apply_frame_drop(processed_obs, is_reset=False)

        self._obs_history.append(self._copy_obs(processed_obs))

        extra = (
            1
            if (self.lat_spec.obs_jitter_extra_prob > 0.0 and self._rng.random() < self.lat_spec.obs_jitter_extra_prob)
            else 0
        )
        eff_delay = min(self._ep_obs_delay + extra, len(self._obs_history) - 1)
        # Index -1 is newest (delay=0), -1 - eff_delay is delayed by eff_delay steps
        out_obs = self._copy_obs(self._obs_history[-1 - eff_delay])
        self._last_obs = out_obs
        return out_obs, reward_scalar, terminated_scalar, truncated_scalar, info


def make_latency_env(
    env_name: str,
    video_key: str,
    camera_size: int,
    render_size: Tuple[int, int],
    render_gpu_device_id: int,
    env_id: int,
    expected_image_keys: Optional[List[str]],
    spec: LatencyConditionSpec,
    rng_seed: int = 0,
):
    def _make():
        return LatencyJitterRobosuiteGymWrapper(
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


def create_latency_vectorized_env(
    env_name: str,
    num_envs: int,
    spec: LatencyConditionSpec,
    device: str = "cuda",
    camera_size: int = 84,
    expected_image_keys: Optional[List[str]] = None,
    rng_seed: int = 0,
    debug: bool = False,
) -> VectorizedEnvWrapper:
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    render_gpu = int(cuda_visible.split(",")[0]) if cuda_visible else 0
    env_fns = [
        make_latency_env(
            env_name=env_name,
            video_key="agentview",
            camera_size=camera_size,
            render_size=(240, 320),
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
    wrapped = VectorizedEnvWrapper(vec_env, "agentview", device)
    wrapped.env_name = env_name
    return wrapped


@torch.no_grad()
def evaluate_chunk_slice_strategy(
    policy,
    env: VectorizedEnvWrapper,
    num_episodes: int,
    strategy: ChunkSliceStrategy,
    pred_horizon: int = 16,
    zero_sampling: bool = True,
) -> Dict[str, float]:
    """Evaluate a fixed 16-step FlowMatchingPolicy under an explicit chunk-slicing rule."""
    policy.eval()
    policy.config.n_action_steps = int(pred_horizon)
    num_envs = env.num_envs

    if not (0 <= strategy.slice_start < strategy.slice_end <= pred_horizon):
        raise ValueError(f"Invalid strategy {strategy} for pred_horizon={pred_horizon}")

    obs, _ = env.reset()
    action_queues: List[deque] = [deque() for _ in range(num_envs)]
    ep_steps = [0] * num_envs
    ep_acts: List[List[np.ndarray]] = [[] for _ in range(num_envs)]
    ep_replans = [0] * num_envs

    succs: List[int] = []
    lengths: List[int] = []
    jerks: List[float] = []
    replans_per_ep: List[int] = []
    chunk_lens_used: List[int] = []

    t0 = time.perf_counter()
    while len(succs) < num_episodes:
        need = [i for i in range(num_envs) if len(action_queues[i]) == 0]
        if need:
            sub = {k: v[need] for k, v in obs.items()}
            chunks, _ = policy.predict_action_chunk(sub, zero_sampling=zero_sampling, sde_sampling=False)
            for li, eid in enumerate(need):
                if ep_steps[eid] == 0 and not strategy.strict_step0:
                    s0, s1 = 0, pred_horizon
                else:
                    s0, s1 = strategy.slice_start, strategy.slice_end
                sliced = chunks[li, s0:s1, :]
                action_queues[eid].extend(sliced)
                ep_replans[eid] += 1
                chunk_lens_used.append(s1 - s0)

        action = torch.stack([action_queues[i].popleft() for i in range(num_envs)], dim=0)
        act_np = action.detach().cpu().numpy()
        for i in range(num_envs):
            ep_acts[i].append(act_np[i])

        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated | truncated
        for i in range(num_envs):
            ep_steps[i] += 1
            if bool(done[i].item()):
                action_queues[i].clear()
                if len(succs) < num_episodes:
                    succs.append(1 if float(reward[i].item()) == 1.0 else 0)
                    lengths.append(ep_steps[i])
                    replans_per_ep.append(ep_replans[i])
                    a_arr = np.asarray(ep_acts[i], dtype=np.float32)
                    if a_arr.shape[0] >= 3:
                        jerks.append(float(np.linalg.norm(np.diff(a_arr, n=2, axis=0), axis=1).mean()))
                ep_steps[i] = 0
                ep_acts[i] = []
                ep_replans[i] = 0

    sr = float(np.mean(succs))
    se = float(np.sqrt(sr * (1.0 - sr) / max(1, len(succs))))
    return {
        "episodes": len(succs),
        "successes": int(sum(succs)),
        "success_rate": round(sr, 4),
        "success_rate_se": round(se, 4),
        "avg_len": round(float(np.mean(lengths)), 1),
        "avg_replans_per_ep": round(float(np.mean(replans_per_ep)), 2),
        "avg_exec_chunk_len": round(float(np.mean(chunk_lens_used)) if chunk_lens_used else 0.0, 2),
        "action_jerk": round(float(np.mean(jerks)) if jerks else 0.0, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def write_markdown_report(rows: List[dict], out_path: Path) -> None:
    policies = list(dict.fromkeys(r["policy"] for r in rows))
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    strats = list(dict.fromkeys(r["strategy"] for r in rows))
    lookup = {(r["policy"], r["condition"], r["strategy"]): r for r in rows}

    lines = [
        "# P0 Experiment 2 — Control Latency Phase-Alignment vs. Replanning Frequency Decoupling",
        "",
        "Fixed predicted action chunk horizon `H_pred = 16`, deterministic `zero_sampling=True`, independent episodes.",
        "- `orig_0_16`: `[0:16]` (exec len `16`, baseline)",
        "- `freq_0_14`: `[0:14]` (exec len `14`, **replanning-frequency control** matching `align_2_16`)",
        "- `align_2_16`: `[2:16]` (exec len `14`, **phase-aligned skip-2**)",
        "- `freq_0_15` / `align_1_16`: `[0:15]` vs. `[1:16]` (exec len `15`, matched 50 ms pair)",
        "",
    ]

    for pol in policies:
        lines.append(f"## Policy: `{pol}`")
        lines.append("")
        lines.append("| Latency Condition | " + " | ".join(strats) + " | Phase Gain (`[2:16]-[0:14]`) | Freq Gain (`[0:14]-[0:16]`) |")
        lines.append("|---|" + "|".join(["---:"] * len(strats)) + "|---:|---:|")
        for cond in conds:
            cells = []
            for st in strats:
                r = lookup.get((pol, cond, st))
                cells.append(f"{r['success_rate']*100:.1f}% ±{r['success_rate_se']*100:.1f}%" if r else "-")
            r0 = lookup.get((pol, cond, "orig_0_16"))
            rf = lookup.get((pol, cond, "freq_0_14"))
            ra = lookup.get((pol, cond, "align_2_16"))
            phase_g = f"{(ra['success_rate'] - rf['success_rate'])*100:+.1f}%" if (ra and rf) else "-"
            freq_g = f"{(rf['success_rate'] - r0['success_rate'])*100:+.1f}%" if (rf and r0) else "-"
            lines.append(f"| `{cond}` | " + " | ".join(cells) + f" | **{phase_g}** | {freq_g} |")
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@dataclass
class LatencyDecouplingConfig:
    env_name: str = "TwoArmBoxCleanup"
    # List of 'Label::CheckpointPath::load_ema'
    policies: List[str] = field(
        default_factory=lambda: [
            "FPO++_960k::/root/autodl-tmp/FPO++/saved_policies/boxcleanup_fpo++_960k::False",
            "Sim2Real_DR_1.68M::/root/autodl-tmp/FPO++/saved_policies/boxcleanup_sim2real_fpo++_1.68M::False",
        ]
    )
    strategies: List[str] = field(
        default_factory=lambda: ["orig_0_16", "freq_0_14", "align_2_16", "freq_0_15", "align_1_16"]
    )
    conditions: Optional[List[str]] = None  # None => all 6 canonical conditions
    num_episodes: int = 100
    num_envs: int = 15
    output_dir: str = "/root/autodl-tmp/FPO++/storage/runs/p0_exp2_latency_decoupling"
    resume_existing: bool = True
    seed: int = 0
    device: str = "cuda"
    debug: bool = False


def parse_pol(spec: str) -> Tuple[str, str, bool]:
    parts = spec.split("::")
    if len(parts) != 3:
        raise ValueError(f"Expected 'Label::CheckpointPath::load_ema', got: {spec}")
    return parts[0].strip(), parts[1].strip(), parts[2].strip().lower() in ("true", "1", "yes")


def main(cfg: LatencyDecouplingConfig) -> None:
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "latency_decoupling_results.json"
    csv_path = out_dir / "latency_decoupling_results.csv"
    md_path = out_dir / "latency_decoupling_summary.md"
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    strat_map = {s.name: s for s in DEFAULT_STRATEGIES}
    selected_strats = [strat_map[s] for s in cfg.strategies]

    all_conds = build_latency_decoupling_conditions()
    selected_conds = [c for c in all_conds if (cfg.conditions is None or c.name in cfg.conditions)]
    if not selected_conds:
        raise ValueError(f"No matching conditions for {cfg.conditions}")

    loaded = []
    for pspec in cfg.policies:
        lbl, ckpt, ema = parse_pol(pspec)
        ckpt_p = Path(ckpt)
        if not ckpt_p.exists():
            logger.warning(f"Skipping missing policy checkpoint: {ckpt_p}")
            continue
        logger.info(f"Loading {lbl} (load_ema={ema}) from {ckpt_p} ...")
        pol = load_policy(ckpt_p, device=cfg.device, load_ema=ema)
        loaded.append((lbl, pol))
    if not loaded:
        raise FileNotFoundError("No valid policy checkpoints found.")

    image_keys = [f"{k.replace('observation.images.', '')}_image" for k in loaded[0][1].config.image_features]

    rows: List[dict] = []
    done_keys = set()
    if cfg.resume_existing and json_path.exists():
        rows = json.loads(json_path.read_text(encoding="utf-8"))
        done_keys = {(r["policy"], r["condition"], r["strategy"]) for r in rows}
        logger.info(f"Resuming with {len(done_keys)} completed cells.")

    for c_idx, cspec in enumerate(selected_conds):
        pending = [
            (lbl, pol, st)
            for (lbl, pol) in loaded
            for st in selected_strats
            if (lbl, cspec.name, st.name) not in done_keys
        ]
        if not pending:
            logger.info(f"[SKIP] Condition {cspec.name} already complete.")
            continue

        logger.info("=" * 84)
        logger.info(f"[P0 Exp 2] Condition: {cspec.name} ({len(pending)} evaluations x {cfg.num_episodes} eps)")
        logger.info("=" * 84)
        env = create_latency_vectorized_env(
            env_name=cfg.env_name,
            num_envs=cfg.num_envs,
            spec=cspec,
            device=cfg.device,
            camera_size=84,
            expected_image_keys=image_keys,
            rng_seed=cfg.seed + c_idx * 101,
            debug=cfg.debug,
        )
        try:
            for lbl, pol, st in pending:
                res = evaluate_chunk_slice_strategy(
                    policy=pol,
                    env=env,
                    num_episodes=cfg.num_episodes,
                    strategy=st,
                    pred_horizon=16,
                    zero_sampling=True,
                )
                row = {
                    "policy": lbl,
                    "condition": cspec.name,
                    "strategy": st.name,
                    "slice_start": st.slice_start,
                    "slice_end": st.slice_end,
                    "moving_exec_len": st.moving_exec_len,
                    **res,
                }
                rows.append(row)
                done_keys.add((lbl, cspec.name, st.name))
                logger.info(
                    f"  [{cspec.name:28s} | {lbl:18s} | {st.name:10s}] "
                    f"SR={res['success_rate']*100:5.1f}% ±{res['success_rate_se']*100:4.1f}% | "
                    f"Len={res['avg_len']:5.1f} | Replans={res['avg_replans_per_ep']:4.1f} | "
                    f"ChunkLen={res['avg_exec_chunk_len']:4.1f} | Jerk={res['action_jerk']:.3f}"
                )
                json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        finally:
            env.close()

    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    write_markdown_report(rows, md_path)
    logger.info(f"[P0 Exp 2] Done! Summary written to {md_path}")


if __name__ == "__main__":
    cfg = tyro.cli(LatencyDecouplingConfig, config=(tyro.conf.FlagConversionOff,))
    main(cfg)
