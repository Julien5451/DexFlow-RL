# Environment, Single-GPU Hardware Profiling & Deployment Guide

[← Back to Main README](../README.md) | [简体中文首页](../README_zh.md) | [Final Report](FINAL_REPORT.md) | [Architecture](REPO_ARCHITECTURE.md) | [Experiments](EXPERIMENTS.md)

This document details the exact software dependencies, headless MuJoCo EGL rendering setup, upstream codebase workarounds, and measured single-GPU hardware profiling (1× NVIDIA RTX 4090 24 GB vs. L40S 48 GB) for `fpo-control/manipulation_experiments/`.

---

## 1. Exact Software Dependencies

Verified from `manipulation_experiments/setup_env.sh`, `manipulation_experiments/pyproject.toml`, and `manipulation_experiments/thirdparty/lerobot_requirements.txt`:

| Category | Package / Component | Pinned Version | Notes |
|---|---|---|---|
| **OS (Reference)** | Ubuntu Linux | 22.04 / 24.04 LTS x86_64 | Tested on Ubuntu 22.04 & 24.04 with NVIDIA drivers ≥ 560.xx. |
| **Python / Env** | Miniconda + Mamba | Python `3.10` (`fpo_manipulation`) | `setup_env.sh` installs a **self-contained local Miniconda** under `manipulation_experiments/thirdparty/miniconda3`. |
| **PyTorch & CUDA** | `torch`, `torchvision`, `triton` | `torch==2.7.1`, `torchvision==0.22.1`, `triton==3.3.1` | Bundled with CUDA 12.6 wheels (`nvidia-cuda-runtime-cu12==12.6.77`, `nvidia-cudnn-cu12==9.5.1.17`, `nvidia-nccl-cu12==2.26.2`). **Requires host NVIDIA driver supporting CUDA 12.6+ (driver ≥ 560.xx).** |
| **Simulation** | `mujoco`, `robosuite`, `dexmimicgen`, `gymnasium` | `mujoco==3.3.3`, `gymnasium==1.1.1`, `robosuite` (`75a4c9f4`), `NVlabs/dexmimicgen` | Record `git -C thirdparty/dexmimicgen rev-parse HEAD` after install for strict reproducibility. |
| **Rendering / Video** | `PyOpenGL`, `PyOpenGL-accelerate`, `glfw`, `ffmpeg`, `imageio`, `imageio-ffmpeg`, `av` | `PyOpenGL==3.1.9`, `ffmpeg=7.1.1` (conda-forge), `imageio==2.36.1`, `av==14.4.0` | Headless EGL rendering requires system OpenGL/EGL libraries (`libegl1`, `libgl1`, `libgles2`, `libglew2.2`, `libosmesa6`) and NVIDIA GLVND EGL ICD (`/usr/share/glvnd/egl_vendor.d/10_nvidia.json`). |
| **ML / Policy** | `lerobot` (vendored), `diffusers`, `transformers`, `safetensors`, `einops`, `numpy` | `diffusers==0.34.0`, `transformers==4.46.3`, `safetensors==0.5.3`, `einops==0.8.1`, `numpy==1.26.4` | Vendored `lerobot` (`483be9aa`) has geometric augmentation additions (`thirdparty/lerobot/CHANGES.txt`). |
| **CLI / Tracking** | `tyro`, `wandb`, `gdown`, `matplotlib`, `seaborn`, `pandas` | `wandb==0.20.1`, `gdown==5.2.0`, `pandas==2.3.0` | `tyro` uses `FlagConversionOff` (`--distributed True`, `--load-ema True`). Note: all 6 plotting scripts in `extensions/plot_*.py` use **pure Python stdlib** (zero matplotlib dependency required). |

### Critical Dependency, Asset & Container Constraints
1. **CUDA GPU Required for ViT (`src/vit.py:152`):** `MultiHeadAttention` explicitly disables math SDPA (`torch.backends.cuda.sdp_kernel(enable_math=False)`), requiring an Ampere/Ada/Hopper GPU supporting Flash or Memory-Efficient Attention (RTX 30xx/40xx, L40S, A100).
2. **Upstream Repo Asset Fix (Missing `robosuite` `.png` Textures):** `fpo-control/manipulation_experiments/thirdparty/robosuite/robosuite/models/assets/` omits `.png` texture files (including `textures/light-gray-floor-tile.png`). Because `thirdparty/robosuite/CHANGES.txt` confirms it is an unmodified copy of `ARISE-Initiative/robosuite` at commit `75a4c9f4`, clone `https://github.com/ARISE-Initiative/robosuite.git` at `75a4c9f4` outside `fpo-control/` and run `pip install -e <path> --no-deps` to restore all textures cleanly without modifying `fpo-control/`.
3. **Cloud Docker Container Gotchas (Verified):**
   - **NEVER set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` inside Docker containers:** `finetune_online_rl.py` passes CUDA `action` tensors across `AsyncVectorEnv` workers via CUDA IPC; with `expandable_segments:True`, PyTorch 2.7 invokes the `pidfd_getfd` syscall which standard Docker seccomp profiles block (`RuntimeError: pidfd_getfd: Operation not permitted`). Keep the default PyTorch CUDA allocator.
   - Set `export OMP_NUM_THREADS=1` (prevents CPU thread thrashing across 15–30 spawned MuJoCo workers).
   - Do NOT set `TMPDIR=/dev/shm/...` if `/dev/shm` is mounted `noexec` (breaks Cython wheel builds).
4. **Headless SSH Rendering (`MUJOCO_GL=egl`):**
   - `RobosuiteGymWrapper` (`src/dexmg_env.py:152–165`) sets `has_renderer=False`, `has_offscreen_renderer=True`, `renderer="mujoco"`, and `MUJOCO_EGL_DEVICE_ID`. No X11 display or Xvfb is needed over SSH.
   - **Integer GPU Index Requirement (`dexmg_env.py:649–657`):** Always specify integer GPU IDs in `CUDA_VISIBLE_DEVICES` (e.g., `export CUDA_VISIBLE_DEVICES=0`), never UUID strings (`GPU-...`).

---

## 2. Resource Estimation & Hardware Analysis (Code-Derived)

Derived directly from tensor shapes in `finetune_online_rl.py`, `src/flow_net_mlp.py`, `src/vit.py`, and `src/dexmg_env.py` for 3-camera dexterous manipulation (`TwoArmBoxCleanup` / `TwoArmThreading`, `n_action_steps=16`, `n_action_samples=8`, `mlp_dims=[1024,1024,1024]`, frozen ViT):

### 2.1 Model & Minibatch GPU VRAM Breakdown
- **ViT Representation Dim (`84×84`, `PatchEmbed2`):** `9 × 9 = 81` patches × `128` embed dim = **`10,368` per camera**.
  - 1-camera (`Can`, `Square`): `global_cond_dim ≈ 10,377`; Actor + Critic **~19M params** (~0.3 GB with AdamW states).
  - 3-camera (`TwoArmBoxCleanup`, `TwoArmLiftTray`, `TwoArmThreading`): `global_cond_dim ≈ 31,130–31,142`; Actor + Critic **~51M params** (~0.8 GB with AdamW states).
- **MuJoCo EGL Offscreen Contexts (Dominant VRAM Cost!):** Each spawned 3-camera `AsyncVectorEnv` worker allocates **`721.45 MiB` GPU VRAM** for EGL buffers (`30` workers = **`21.14 GiB`** alone → guaranteed OOM on 24 GB RTX 4090 during the PPO update).
- **System Host RAM Footprint:**
  - CPU rollout image buffers (`obs_images_stored_list` FP32): `~4.06 GB` per camera (`~12.2 GB` raw, up to `~24.4 GB` transient copy during `.permute().reshape()`).
  - 15–30 spawned worker processes (`context="spawn"`): `~20–45 GB` RSS.
  - **Recommended Host RAM:** **≥ 64 GB** (`96–120 GB` comfortable).

---

## 3. Measured Profiling Results (1× RTX 4090 24 GB / 16 vCPU / 120 GB RAM)

Measured directly on **`TwoArmBoxCleanup`** (3 cameras `84×84`, dual Panda + 24-DoF Inspire dexterous hands, `lainyisy_step_10000`, `WANDB_MODE=offline`):

| Configuration | Effective Batch / Iter | Peak VRAM | Host RAM Delta | $T_{\text{rollout}}$ (48k steps) | $T_{\text{update}}$ (10 epochs) | $T_{\text{eval}}$ (30 eps × 2) | Result |
|---|---|---:|---:|---:|---:|---:|---|
| `num_envs=30, steps=1600, mb=8, ga=1` (official L40S) | 48k steps / 3000 chunks (`375`) | 23,877 MiB | ~73 GiB | 318 s (151 SPS) | OOM (0/10) | — | **OOM** (`30 × 721.45 MiB = 21.14 GiB` EGL alone) |
| `num_envs=15, steps=3200, mb=8, ga=1` | 48k steps / 3000 chunks (`375`) | 23,570 MiB | 58.8 GiB | 392 s (122 SPS) | OOM (0/10) | — | **OOM** (`10.57 GiB` EGL + `12.20 GiB` PyTorch) |
| **`num_envs=15, steps=3200, mb=24, ga=3`** *(verified)* | **48k steps / 3000 chunks (`125×3=375`)** | **17,064 MiB (16.7 GiB)** | **64.1 GiB** | **~415 s (116 SPS)** | **~105 s** | **~205 s** | **PASS (`Exit 0`, ~6.9 GiB VRAM headroom)** |

### Mathematical Equivalence Proof (`15×3200, mb24/ga3` vs. Official `30×1600, mb8/ga1`)
- **Environment steps per iteration:** $15 \times 3200 = 48{,}000 = 30 \times 1600$.
- **Action chunks per iteration ($H=16$):** $48{,}000 / 16 = 3{,}000$.
- **Effective minibatch size & optimizer steps:** $(3{,}000 / 24) \times 3 = 125 \times 3 = 375 = 3{,}000 / 8$, yielding the exact same **8 optimizer steps per epoch** (80 updates per iteration).

---

## 4. Clean Environment Setup Procedure

### Step 1: System Packages & Workspace Directories
```bash
# Verify GPU driver (>= 560.xx for CUDA 12.6) and headless EGL libraries
nvidia-smi
ldconfig -p | grep -E "libEGL|libGL|libGLESv2|libOSMesa"

# Install system OpenGL/EGL libraries if missing (Ubuntu/Debian)
# sudo apt-get update && sudo apt-get install -y libegl1 libgl1 libgles2 libglew2.2 libosmesa6 patchelf fonts-dejavu-core git curl tmux

export FPO_ROOT="${FPO_ROOT:-$PWD}"
cd "$FPO_ROOT"
```

### Step 2: Clone Unmodified Upstream `fpo-control` (`8f460e4`) & Install Conda Environment
```bash
# Clone WITHOUT --recursive (skips ~2 GB IsaacLab locomotion submodules)
git clone https://github.com/amazon-far/fpo-control.git
git -C fpo-control checkout 8f460e4415a2a6debfbeb689093f5e36140bd178

cd fpo-control/manipulation_experiments
bash setup_env.sh
source source_env.sh

# Restore missing .png textures via clean upstream robosuite@75a4c9f4 outside fpo-control/
cd "$FPO_ROOT"
git clone https://github.com/ARISE-Initiative/robosuite.git
git -C robosuite checkout 75a4c9f4
pip install -e "$FPO_ROOT/robosuite" --no-deps
```

### Step 3: Download Official Pretrained Flow-BC Base Checkpoints
```bash
cd "$FPO_ROOT/fpo-control/manipulation_experiments"
source source_env.sh

gdown --folder https://drive.google.com/drive/folders/1vQ3Tv-mwNZIFipp5Bv0SQlfYfIhlf8_t -O downloaded_checkpoints
ls -lh downloaded_checkpoints
```
Expected pretrained BC folders inside `downloaded_checkpoints/`:
- `95j3noe4_step_1000/` (`Can` — main), `95j3noe4_step_6000/` (`Can` — ablation)
- `trc7rbt0_step_110000/` (`Square`)
- `lainyisy_step_10000/` (`TwoArmBoxCleanup` — 24-DoF bimanual Inspire dexterous hands)
- `ri0w9j39_step_20000/` (`TwoArmLiftTray` — 24-DoF bimanual Inspire dexterous hands)
- `6vqrn614_step_10000/` (`TwoArmThreading` — 14-DoF precision needle threading)
