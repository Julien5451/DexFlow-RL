# Environment, Hardware Assessment & Cloud Deployment Guide

This document details the exact software dependencies, headless rendering requirements, local WSL2 setup, hardware/bottleneck analysis (RTX 4090 vs. L40S vs. A100), profiling protocol, and SSH deployment plan for `fpo-control/manipulation_experiments/`.

---

## 1. Exact Software Dependencies

Verified from `manipulation_experiments/setup_env.sh`, `manipulation_experiments/pyproject.toml`, and `manipulation_experiments/thirdparty/lerobot_requirements.txt`:

| Category | Package / Component | Pinned Version | Notes |
|---|---|---|---|
| **OS (Reference)** | Ubuntu Linux | 24.04 LTS (official) | Works on Ubuntu 22.04/24.04 x86_64 with NVIDIA drivers. |
| **Python / Env** | Miniconda + Mamba | Python `3.10` (`fpo_manipulation`) | `setup_env.sh` installs a **self-contained local Miniconda** under `manipulation_experiments/thirdparty/miniconda3` — will not pollute global server Python/Conda environments. |
| **PyTorch & CUDA** | `torch`, `torchvision`, `triton` | `torch==2.7.1`, `torchvision==0.22.1`, `triton==3.3.1` | Bundled with CUDA 12.6 wheels (`nvidia-cuda-runtime-cu12==12.6.77`, `nvidia-cudnn-cu12==9.5.1.17`, `nvidia-nccl-cu12==2.26.2`). **Requires host NVIDIA driver supporting CUDA 12.6+ (driver ≥ 560.xx).** |
| **Simulation** | `mujoco`, `robosuite`, `dexmimicgen`, `gymnasium` | `mujoco==3.3.3`, `gymnasium==1.1.1`, vendored `robosuite` (`75a4c9f4`), cloned `NVlabs/dexmimicgen` | `dexmimicgen` is cloned at setup time without a pinned commit hash — record `git -C thirdparty/dexmimicgen rev-parse HEAD` after install for reproducibility! |
| **Rendering / Video** | `PyOpenGL`, `PyOpenGL-accelerate`, `glfw`, `ffmpeg`, `imageio`, `imageio-ffmpeg`, `av` | `PyOpenGL==3.1.9`, `ffmpeg=7.1.1` (conda-forge), `imageio==2.36.1`, `av==14.4.0` | Headless EGL rendering requires system OpenGL/EGL libraries (`libegl1`, `libgl1`, `libgles2`, `libglew2.2`, `libosmesa6`) and NVIDIA GLVND EGL ICD (`/usr/share/glvnd/egl_vendor.d/10_nvidia.json`). |
| **ML / Policy** | `lerobot` (vendored), `diffusers`, `transformers`, `safetensors`, `einops`, `numpy` | `diffusers==0.34.0`, `transformers==4.46.3`, `safetensors==0.5.3`, `einops==0.8.1`, `numpy==1.26.4` | Vendored `lerobot` (`483be9aa`) has minor geometric augmentation additions (`thirdparty/lerobot/CHANGES.txt`). |
| **CLI / Tracking** | `tyro`, `wandb`, `gdown`, `matplotlib`, `seaborn`, `pandas` | `wandb==0.20.1`, `gdown==5.2.0`, `pandas==2.3.0` | `tyro` uses `FlagConversionOff` (`--distributed True`, `--load-ema True`). |

### Critical Dependency & Rendering Constraints
1. **CUDA GPU Required for ViT (`src/vit.py:152`):** `MultiHeadAttention` explicitly disables math SDPA (`torch.backends.cuda.sdp_kernel(enable_math=False)`), requiring a CUDA GPU supporting Flash or Memory-Efficient Attention (Ampere/Ada/Hopper: RTX 30xx/40xx, L40S, A100). CPU-only execution will fail.
2. **Upstream Repo Asset Bug (Missing `robosuite` `.png` Textures):** `fpo-control/manipulation_experiments/thirdparty/robosuite/robosuite/models/assets/` is missing all `.png` files (including `textures/light-gray-floor-tile.png`). Because `thirdparty/robosuite/CHANGES.txt` confirms it is an unmodified copy of `ARISE-Initiative/robosuite` at commit `75a4c9f4`, clone `https://github.com/ARISE-Initiative/robosuite.git` at `75a4c9f4` outside `fpo-control/` and run `pip install -e <path> --no-deps` to restore all assets cleanly without modifying `fpo-control/`.
3. **AutoDL Container Gotchas (Verified):**
   - Set `export OMP_NUM_THREADS=1` (AutoDL defaults to invalid `OMP_NUM_THREADS=0`).
   - Do NOT set `TMPDIR=/dev/shm/...` (`/dev/shm` is `noexec` and breaks Cython wheel builds).
   - Use `CONDARC=/dev/null` when running conda/mamba with `/etc/network_turbo`.
   - `/etc/network_turbo` only accelerates GitHub/HuggingFace (not Google Drive); transfer Google Drive checkpoints from local machine via `scp`.
   - **Do NOT set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` inside Docker containers:** `finetune_online_rl.py` passes CUDA `action` tensors across `AsyncVectorEnv` workers via CUDA IPC; with `expandable_segments:True`, PyTorch 2.7 uses the `pidfd_getfd` syscall which Docker's seccomp profile blocks (`RuntimeError: pidfd_getfd: Operation not permitted`). Keep the default PyTorch CUDA allocator.
4. **Headless SSH Rendering (`MUJOCO_GL=egl`):**
   - `RobosuiteGymWrapper` (`src/dexmg_env.py:152–165`) sets `has_renderer=False`, `has_offscreen_renderer=True`, `renderer="mujoco"`, and `MUJOCO_EGL_DEVICE_ID`.
   - `thirdparty/robosuite/robosuite/utils/binding_utils.py:37–43` automatically selects `MUJOCO_GL="egl"` on Linux. **No X11 display or Xvfb is required over SSH.**
   - **Shared-GPU Gotcha (`binding_utils.py:31–35`, `dexmg_env.py:649–657`):** Always specify integer GPU IDs in `CUDA_VISIBLE_DEVICES` (e.g., `export CUDA_VISIBLE_DEVICES=0`), never UUID strings (`GPU-...`), because `dexmg_env.py:654` parses `int(id)` and `robosuite` asserts `MUJOCO_EGL_DEVICE_ID in CUDA_VISIBLE_DEVICES`.
3. **Font for Video Annotation (`finetune_online_rl.py:253`):** Tries `/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf` and falls back gracefully to `ImageFont.load_default()`.

---

## 2. Local Development Environment (WSL2 Ubuntu)

### Verified Status
- **Direct WSL2 Support:** Confirmed — Antigravity is running directly inside native WSL2 Ubuntu (`6.18.33.2-microsoft-standard-WSL2`, Ubuntu 26.04 LTS) with workspace `/home/julien04/projects/FPO++` on native ext4 (`/dev/sdd`, 919 GB available). No files are placed under `/mnt/c/` or `/mnt/d/`.
- **Single Repository Policy:** Official repo is cloned once at `/home/julien04/projects/FPO++/fpo-control` (keeping project docs cleanly at `/home/julien04/projects/FPO++/` without modifying `fpo-control/`).
- **Local Hardware Limits (Measured):**
  - CPU: 16 vCPU
  - **WSL2 RAM:** **7.4 GiB total** (~953 MiB free at inspection time) + 2.0 GiB swap
  - **Local GPU:** RTX 3050 Ti Laptop **4 GB VRAM**
- **Role of Local Machine:** Strictly for code reading, editing, plotting, W&B analysis, and Git synchronization with the remote Linux GPU server. **Do NOT install `setup_env.sh` or run 30-env MuJoCo rollouts locally** (7.4 GiB RAM + 4 GB VRAM cannot host 30 spawned MuJoCo EGL workers or ViT+MLP training batches).

---

## 3. Resource Estimation & Hardware Analysis (Code-Derived)

All estimates below are derived directly from tensor shapes in `finetune_online_rl.py`, `src/flow_net_mlp.py`, `src/vit.py`, and `src/dexmg_env.py` for the official main benchmark config (`num_envs=30`, `data_collection_steps=1600`, `n_action_steps=16`, `num_minibatches=8`, `n_action_samples=8`, `mlp_dims=[1024,1024,1024]`, `vision_backbone=vit` frozen).

### 3.1 Model & Minibatch GPU VRAM Footprint
- **ViT Representation Dim (`84×84`, `PatchEmbed2`):** `9 × 9 = 81` patches × `128` embed dim = **`10,368` per camera**.
  - 1-camera (`Can`, `Square`): `global_cond_dim ≈ 10,377`; total Actor + Critic params **~19M** (~0.3 GB with AdamW states).
  - 3-camera (`TwoArmBoxCleanup`, `TwoArmLiftTray`, `TwoArmThreading`): `global_cond_dim ≈ 31,130`; total Actor + Critic params **~51M** (~0.8 GB with AdamW states).
- **Minibatch Activations (`minibatch_size = 3000 // 8 = 375` chunks):**
  - **Critic forward (`finetune_online_rl.py:1174–1178`):** `375 × 16 = 6,000` frames through frozen ViT (1-cam: `6,000` images; 3-cam: `18,000` images → `obs_chunk_cond` `(6000, 31130)` ≈ `0.75 GB`, peak conv1 activation ~`3.7 GB` in FP32 without autograd graph since ViT is frozen).
  - **Actor forward (`forward_fpo`, `finetune_online_rl.py:1192–1194`):** `375 × 8 = 3,000` MC samples through frozen ViT + trainable 3-layer MLP (`~1.5–3.0 GB` forward+backward).
- **30 MuJoCo EGL Offscreen Contexts on GPU:** Each of the 30 spawned `AsyncVectorEnv` workers creates an EGL context on GPU (`~100–250 MB` each depending on scene mesh complexity → **~3–8 GB VRAM** collectively; exact value to be measured in profiling).
- **Estimated Total Peak GPU VRAM:**
  - **1-camera (`Can` / `Square`):** **~6–12 GB** → fits comfortably on **RTX 4090 24 GB**.
  - **3-camera dexterous (`TwoArmBoxCleanup` / `Tray` / `Threading`):** **~10–18 GB** → expected to fit on **RTX 4090 24 GB** (and if ever tight, `--num_minibatches 16 --gradient_accumulation_steps 2` halves minibatch VRAM with mathematically identical effective batch size).

### 3.2 System RAM Footprint (Host CPU)
- **CPU Rollout Storage (`finetune_online_rl.py:906–925`):**
  - `obs_images_stored_list` (FP32): `1600 × 30 × 3 × 84 × 84 × 4 B` = **4.06 GB per camera**.
  - Reshaping `.permute().reshape()` (`L1107–1114`) temporarily creates a contiguous copy → up to **8.1 GB (1-cam)** or **24.4 GB (3-cam)** for image buffers alone.
- **30 Spawned Worker Processes (`AsyncVectorEnv`, `context="spawn"`):** Each worker imports PyTorch + Robosuite + MuJoCo + DexMimicGen (~0.8–1.5 GB RSS/worker) → **~25–45 GB RAM**.
- **Estimated Peak System RAM:** **~35–55 GB (1-cam)** and **~50–75 GB (3-cam)** — aligns with the official SkyPilot spec `--memory 64+` (`scripts/skypilot/launch_main_benchmark.sh:34`). Both candidate instances (RTX 4090 120 GB RAM; L40S 96–128 GB RAM) have ample headroom.

### 3.3 CPU Simulation & Evaluation Bottlenecks (Most Important Hardware Finding)
1. **CPU-Bound MuJoCo Physics (`num_envs=30`):** Robosuite steps MuJoCo physics on CPU across 30 separate worker processes. On a **16 vCPU** instance (RTX 4090), 30 workers oversubscribe CPU cores by **~1.9×**, whereas on a **24–32 vCPU** instance (L40S), workers map nearly 1:1 to cores.
2. **Massive Evaluation Overhead (`rollout_freq=2`, `eval_num_episodes=200`):**
   - A 5M-step run executes **`ceil(5,000,000 / 48,000) = 105` iterations** (an 8M-step run executes **167 iterations**).
   - At `rollout_freq=2` (plus Iteration 1), evaluation runs **~53 times per 5M run** (84 times per 8M run).
   - Each evaluation runs **400 episodes** (`200` zero-sampling + `200` random-sampling) WITH `240×320` `env.render()`, PIL annotation, and MP4 encoding on every step!
   - Therefore, evaluation rollouts can account for **~3.2M–8.5M additional rendered env steps** — potentially **40–60% of total wall-clock time**!
3. **Checkpoint & W&B Artifact I/O (`save_freq=2`):** Saves ~52 checkpoints (`step_<N>` + `latest` + `best`) and ~53 MP4 videos per 5M run (~2–5 GB disk + W&B upload overhead per run).

### 3.4 Cloud Instance Comparison & Recommendation

| Candidate Instance | GPU / VRAM | vCPU / RAM | Strengths | Weaknesses | Verdict |
|---|---|---|---|---|---|
| **RTX 4090** | 24 GB | 16 vCPU / 120 GB | Typically **2–3× cheaper/hr** than L40S; strong single-MLP speed; 120 GB RAM handles 3-cam buffers easily. | 16 vCPU oversubscribes `num_envs=30`; tighter VRAM headroom on 3-cam dexterous tasks. | **Best starting instance** for Phase A verification + profiling, and likely lowest `$/run` if 16 vCPU throughput is >50% of L40S. |
| **NVIDIA L40S** | 48 GB | 24–32 vCPU / 96–128 GB | **Exact official reference hardware** (`reproduce.md:6`); 24–32 vCPU eliminates CPU bottleneck for `num_envs=30`; 48 GB VRAM allows huge headroom (or 2 concurrent runs if RAM/CPU permit). | Higher hourly rental rate. | **Best scale-up instance** for Phase B/C multi-seed runs *if* profiling shows 16 vCPU slows rollout SPS by >2× or 3-cam VRAM exceeds 20 GB. |
| **NVIDIA A100** | 80 GB | Varies | Massive VRAM/HBM bandwidth. | Severe overkill for 19–51M param MLP + CPU-bound MuJoCo; worst `$/run`. | **Not recommended.** |

**Concrete Recommendation:** Start on **1× RTX 4090 (24 GB, 16 vCPU, 120 GB RAM)** for Phase A environment setup, checkpoint verification, and the 5-minute profiling run. Do **not** guess full-run wall-clock times — compute exact `hours/run` and `$/run` from the Phase A profiling measurements before deciding whether to run Phase B/C on RTX 4090 or switch to L40S (24–32 vCPU).

---

## 4. Measured Profiling Results (AutoDL RTX 4090 24 GB / 16 vCPU / 120 GB RAM)

Measured directly on **`TwoArmBoxCleanup`** (3 cameras `84×84`, dual Panda + Inspire dexterous hands, 24-DoF action space, `lainyisy_step_10000`, `WANDB_MODE=offline`, 2026-11-22):

| Configuration | Effective Batch / Iter | Peak VRAM | Host RAM Delta | $T_{\text{rollout}}$ (48k steps) | $T_{\text{update}}$ (10 epochs) | $T_{\text{eval}}$ (30 eps × 2) | Result |
|---|---|---:|---:|---:|---:|---:|---|
| `num_envs=30, steps=1600, mb=8, ga=1` (official) | 48k steps / 3000 chunks (`375`) | 23,877 MiB | ~73 GiB | 318 s (151 SPS) | OOM (0/10) | — | **OOM** (`30 × 721.45 MiB = 21.14 GiB` EGL alone) |
| `num_envs=15, steps=3200, mb=8, ga=1` | 48k steps / 3000 chunks (`375`) | 23,570 MiB | 58.8 GiB | 392 s (122 SPS) | OOM (0/10) | — | **OOM** (`10.57 GiB` EGL + `12.20 GiB` PyTorch) |
| **`num_envs=15, steps=3200, mb=24, ga=3`** *(verified)* | **48k steps / 3000 chunks (`125×3=375`)** | **17,064 MiB (16.7 GiB)** | **64.1 GiB** | **~415 s (116 SPS)** | **~105 s** | **~205 s** | **PASS (`Exit 0`, ~6.9 GiB VRAM headroom)** |

### Extrapolated Full 5M-Step Run Duration & Disk Budget (`TwoArmBoxCleanup`, 105 Iterations)
- **Pure training time:** $105 \times (415 + 105)\text{ s} \approx \mathbf{15.2\text{ hours}}$.
- **Official eval/save cadence** (`rollout_freq=2`, `eval_num_episodes=200`, `save_freq=2`): ~53 evals × ~17–23 min ≈ 15–20 h → **~30–35 hours total**, **~30–35 GB disk** (52 ckpts × 400 MB + videos).
- **Recommended cost/disk-efficient eval cadence** (`rollout_freq=5`, `eval_num_episodes=60`, `save_freq=10`, followed by standalone 200-ep `eval_checkpoint.py` on `best`/`latest`): 22 evals × ~6.5 min ≈ 2.3 h → **~17.5 hours total**, **~5.5 GB disk** (zero effect on RL optimization).
- **RTX 4090 vs. L40S Verdict:** L40S (32 vCPU, 48 GB) would cut rollout time ~1.7× (total ~10–11 h vs. ~17.5 h). Unless L40S hourly pricing is <1.6× RTX 4090, **staying on the already-verified RTX 4090 (`15env, mb24/ga3`) achieves the lowest cost per full run.**

---

## 5. Remote Linux GPU Server Deployment Plan (SSH)

### Provisioned Server Specs (Confirmed)
- **GPU:** 1× NVIDIA RTX 4090 (24 GB VRAM), CUDA 12.8 host driver (backward-compatible with `torch==2.7.1` + CUDA 12.6 wheels)
- **CPU / RAM:** 16 vCPU Intel(R) Xeon(R) Platinum 8352V @ 2.10 GHz, 120 GB RAM
- **OS / Base Image:** Ubuntu 22.04 (PyTorch 2.8.0, Python 3.12 — bypassed via isolated Python 3.10 `fpo_manipulation` conda env)
- **Storage (CRITICAL CONSTRAINT):**
  - System disk (`/`): **30 GB** (do NOT put conda envs, pip caches, checkpoints, or runs here!)
  - Data disk (SSD): **50 GB** (mount point e.g. `/root/autodl-tmp` or `/data` — verify via `df -h`)
- **W&B Target:** `WANDB_ENTITY="st_julien-texas-a-m-university"`, `WANDB_PROJECT="FPO++"`

> **Storage Budget Alert (50 GB SSD):**
> - Isolated Miniconda + `fpo_manipulation` env: ~10–12 GB (after `conda clean --all -y` & `pip cache purge`)
> - `fpo-control` (cloned **without** `--recursive`, skipping unneeded IsaacLab submodules) + `dexmimicgen`: ~1 GB
> - Pretrained Google Drive checkpoints: ~1–2 GB
> - Remaining space for `runs/` checkpoints & videos: **~35 GB**
> - **Watch out for Phase B/C full runs:** At `save_freq=2`, a 5M-step 3-camera run saves ~52 checkpoints (`~600 MB` each if storing `model.safetensors` + `optimizer.pt` → potentially >30 GB!). We will measure exact per-checkpoint disk size in Phase A Profiling and plan checkpoint retention/cleanup or `save_freq` accordingly before launching full runs.

Because the remote server may host other projects and has a tight 30 GB system disk, keep everything strictly isolated under the **50 GB data disk** (`$DATA_DIR/FPO++`) and use `setup_env.sh`'s local Miniconda.

### Step 1: Pre-Flight Server Inspection & Data Disk Setup
```bash
# 1. Inspect OS, GPU, CUDA driver, CPU, RAM, and disk mount points
cat /etc/os-release
nvidia-smi
nproc && free -h && df -h

# 2. Verify EGL / OpenGL libraries for headless MuJoCo rendering
ldconfig -p | grep -E "libEGL|libGL|libGLESv2|libOSMesa"
ls -la /usr/share/glvnd/egl_vendor.d/
```
*(If `libEGL.so.1`, `libGL.so.1`, or `libGLESv2.so.2` is missing, install via: `apt-get update && apt-get install -y libegl1 libgl1 libgles2 libglew2.2 libosmesa6 patchelf fonts-dejavu-core git curl tmux`.)*

Set `DATA_DIR` to your 50 GB data disk mount point (e.g., `/root/autodl-tmp`) and redirect all caches off the 30 GB system disk:
```bash
export DATA_DIR="/root/autodl-tmp"   # <-- replace with actual 50GB SSD mount from `df -h`
mkdir -p "$DATA_DIR/FPO++" "$DATA_DIR/.cache/pip" "$DATA_DIR/.cache/wandb" "$DATA_DIR/.cache/hf" "$DATA_DIR/tmp"

export PIP_CACHE_DIR="$DATA_DIR/.cache/pip"
export WANDB_CACHE_DIR="$DATA_DIR/.cache/wandb"
export WANDB_DATA_DIR="$DATA_DIR/.cache/wandb_data"
export HF_HOME="$DATA_DIR/.cache/hf"
export TMPDIR="$DATA_DIR/tmp"
```

### Step 2: Clone Repository (Manipulation Only) & Run Isolated Environment Setup
```bash
cd "$DATA_DIR/FPO++"
# Clone WITHOUT --recursive: .gitmodules only contains isaaclab_experiments submodules, saving ~2 GB disk
git clone https://github.com/amazon-far/fpo-control.git
cd fpo-control/manipulation_experiments

# One-time isolated setup (installs local Miniconda under thirdparty/miniconda3 on the 50GB SSD)
bash setup_env.sh

# Reclaim ~4-6 GB of cached tarballs/wheels right after setup succeeds
source source_env.sh
conda clean --all -y
pip cache purge

# Record exact dexmimicgen commit & check remaining disk space
git -C thirdparty/dexmimicgen rev-parse HEAD
df -h "$DATA_DIR" /
```

### Step 3: Download Official Pretrained BC Checkpoints (Google Drive)
```bash
cd "$DATA_DIR/FPO++/fpo-control/manipulation_experiments"
source source_env.sh

# Download official pretrained BC checkpoints (gdown==5.2.0 is already in lerobot_requirements.txt)
gdown --folder https://drive.google.com/drive/folders/1vQ3Tv-mwNZIFipp5Bv0SQlfYfIhlf8_t -O downloaded_checkpoints
ls -lh downloaded_checkpoints
du -sh downloaded_checkpoints/*
```
Expected folders inside `downloaded_checkpoints/`:
- `95j3noe4_step_1000/` (Can — main), `95j3noe4_step_6000/` (Can — ablation)
- `trc7rbt0_step_110000/` (Square)
- `lainyisy_step_10000/` (Box Clearance — `TwoArmBoxCleanup`)
- `ri0w9j39_step_20000/` (Tray Lifting — `TwoArmLiftTray`)
- `6vqrn614_step_10000/` (Threading — `TwoArmThreading`)

### Step 4: Configure W&B & Session Persistence
```bash
# Authenticate with your personal/lab W&B account (do NOT use default far-wandb entity)
wandb login

# Always run training inside tmux/screen so SSH disconnects do not kill jobs
tmux new -s fpo
```

### Step 5: Code & Artifact Sync Workflow (Local WSL2 ↔ Remote GPU Server)
- Keep code edits tracked in Git (e.g., private fork or feature branch) — push from WSL2, pull on GPU server.
- Pull videos/summaries back to WSL2 selectively via `rsync`/`scp` (never copy gigabytes of intermediate checkpoints back to WSL2):
  ```bash
  rsync -avz --include="*/" --include="*.mp4" --include="*.txt" --exclude="*" \
    user@remote-gpu:~/projects/FPO++/fpo-control/manipulation_experiments/runs/ \
    ~/projects/FPO++/remote_artifacts/
  ```
