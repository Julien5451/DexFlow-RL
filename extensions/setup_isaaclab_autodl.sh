#!/usr/bin/env bash
# =============================================================================
# Phase G — Track 6.1: AutoDL-Safe Isaac Sim 4.5 / Isaac Lab Setup & Smoke Test
#
# Supports two-stage execution to save GPU billing:
#   PHASE=cpu_install  (run in AutoDL 无卡模式: creates conda env + installs
#                       torch 2.5.1+cu121, isaacsim 4.5.0, IsaacLab, isaaclab_fpo,
#                       whole_body_tracking, unitree_description; NO GPU needed!)
#   PHASE=gpu_verify   (run in AutoDL 有卡模式: generates LAFAN1 .npz via GPU FK
#                       + runs 50-iter headless Unitree-Go2 smoke test)
#   PHASE=all          (run both back-to-back on a GPU instance)
#
# Network discipline on AutoDL:
#   - Conda uses direct Tsinghua TUNA mirror (--override-channels, NO proxy).
#   - Pip uses direct network (--no-cache-dir --timeout 120 --retries 5, NO proxy).
#   - AutoDL /etc/network_turbo is scoped ONLY to GitHub / GCS / HuggingFace steps.
# =============================================================================
set -euo pipefail

PHASE="${PHASE:-cpu_install}"
SMOKE_ENVS="${SMOKE_ENVS:-4096}"
SMOKE_ITERS="${SMOKE_ITERS:-50}"

ROOT_DIR="/root/autodl-tmp/FPO++"
ISAAC_DIR="${ROOT_DIR}/fpo-control/isaaclab_experiments"
ENV_PREFIX="${ROOT_DIR}/isaaclab_conda_env"
ACTIVATE_OUT="${ROOT_DIR}/activate_isaaclab.sh"
export TMPDIR="/root/autodl-tmp/tmp"
mkdir -p "${TMPDIR}"

disable_proxy() {
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
}

enable_turbo() {
  if [[ -f /etc/network_turbo ]]; then
    # shellcheck disable=SC1091
    source /etc/network_turbo || true
  fi
}

echo "============================================================"
echo "[$(date '+%F %T')] Track 6.1 Setup | PHASE=${PHASE}"
echo "============================================================"
df -h / /root/autodl-tmp
disable_proxy

# Locate existing conda binary
CONDA_BIN=""
for cand in \
  "${ROOT_DIR}/fpo-control/manipulation_experiments/thirdparty/miniconda3/bin/conda" \
  "/root/miniconda3/bin/conda" \
  "$(command -v conda 2>/dev/null || true)"; do
  if [[ -n "${cand}" && -x "${cand}" ]]; then
    CONDA_BIN="${cand}"
    break
  fi
done
if [[ -z "${CONDA_BIN}" ]]; then
  echo "ERROR: Could not locate conda binary!"
  exit 1
fi
CONDA_ROOT="$(dirname "$(dirname "${CONDA_BIN}")")"
echo "[Conda] Using ${CONDA_BIN} (root=${CONDA_ROOT})"

write_activate_script() {
  cat > "${ACTIVATE_OUT}" << EOF
#!/usr/bin/env bash
source "${CONDA_ROOT}/bin/activate" "${ENV_PREFIX}"
export LD_LIBRARY_PATH="\${LD_LIBRARY_PATH:-}:${ENV_PREFIX}/lib"
export OMNI_KIT_ACCEPT_EULA=YES
export TMPDIR="/root/autodl-tmp/tmp"
export XDG_CACHE_HOME="/root/autodl-tmp/.cache"
export HF_HOME="/root/autodl-tmp/FPO++/.cache/huggingface"
if [[ -z "\${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES=0
fi
EOF
  chmod +x "${ACTIVATE_OUT}"
  echo "[Activate] Wrote ${ACTIVATE_OUT}"
}

if [[ "${PHASE}" == "cpu_install" || "${PHASE}" == "all" ]]; then
  AVAIL_KB=$(df -k /root/autodl-tmp | awk 'NR==2 {print $4}')
  AVAIL_GB=$((AVAIL_KB / 1024 / 1024))
  echo "[Disk] /root/autodl-tmp free: ${AVAIL_GB} GB"
  if [[ "${AVAIL_GB}" -lt 22 ]]; then
    echo "WARNING: Only ${AVAIL_GB} GB free on /root/autodl-tmp (recommended >= 25 GB for Isaac Sim 4.5)."
    if [[ "${FORCE_LOW_DISK:-0}" != "1" ]]; then
      exit 1
    fi
  fi

  if ! command -v gcc >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq build-essential
  fi

  # Create isolated Python 3.10 conda env using direct Tsinghua mirror (fast, no repo.anaconda.com timeout)
  if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
    rm -rf "${ENV_PREFIX}"
    echo "[Conda] Creating Python 3.10 env at ${ENV_PREFIX} via Tsinghua TUNA mirror..."
    CONDA_NO_PLUGINS=false "${CONDA_BIN}" create -y -p "${ENV_PREFIX}" \
      --override-channels \
      -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main \
      python=3.10 pip
  else
    echo "[Conda] Reusing existing env at ${ENV_PREFIX}"
  fi

  write_activate_script
  # shellcheck disable=SC1090
  source "${ACTIVATE_OUT}"
  cd "${ISAAC_DIR}"

  PIP_FLAGS=(--no-cache-dir --timeout 120 --retries 5)

  echo "[Pip 1/6] numpy, torch 2.5.1+cu121, setuptools<71..."
  pip install "${PIP_FLAGS[@]}" "numpy==1.26.4"
  pip install "${PIP_FLAGS[@]}" torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
  pip install "${PIP_FLAGS[@]}" --upgrade pip "setuptools<71"

  echo "[Pip 2/6] isaacsim[all,extscache]==4.5.0 (~10-12 GB, direct NVIDIA PyPI)..."
  pip install "${PIP_FLAGS[@]}" 'isaacsim[all,extscache]==4.5.0' --extra-index-url https://pypi.nvidia.com

  echo "[Pip 3/6] flatdict + IsaacLab + rsl_rl..."
  if [[ ! -f "${ISAAC_DIR}/thirdparty/IsaacLab/isaaclab.sh" ]]; then
    echo "[Git] Initializing IsaacLab & whole_body_tracking submodules (using network_turbo)..."
    enable_turbo
    git -C "${ROOT_DIR}/fpo-control" submodule update --init --recursive
    disable_proxy
  fi
  pip install "${PIP_FLAGS[@]}" --no-build-isolation "flatdict==4.0.1"
  PIP_NO_CACHE_DIR=1 bash thirdparty/IsaacLab/isaaclab.sh --install rsl_rl || true
  pip install "${PIP_FLAGS[@]}" toml prettytable
  pip install "${PIP_FLAGS[@]}" --no-deps --no-build-isolation --editable thirdparty/IsaacLab/source/isaaclab

  echo "[Pip 4/6] opencv, numba, websockets, wandb, viser..."
  pip install "${PIP_FLAGS[@]}" "opencv-python==4.9.0.80" "numba==0.61.2" \
    "websockets==15.0.1" "wandb==0.25.1" "viser==1.0.24"

  echo "[Pip 5/6] unitree_description robot assets (using network_turbo for GCS)..."
  WBT_ASSETS="${ISAAC_DIR}/thirdparty/whole_body_tracking/source/whole_body_tracking/whole_body_tracking/assets"
  if [[ ! -d "${WBT_ASSETS}/unitree_description" ]]; then
    enable_turbo
    curl -L --retry 3 -o "${TMPDIR}/unitree_description.tar.gz" \
      https://storage.googleapis.com/qiayuanl_robot_descriptions/unitree_description.tar.gz
    disable_proxy
    tar -xzf "${TMPDIR}/unitree_description.tar.gz" -C "${WBT_ASSETS}/"
    rm -f "${TMPDIR}/unitree_description.tar.gz"
  else
    echo "[Assets] unitree_description already exists."
  fi

  echo "[Pip 6/6] Editable install of isaaclab_fpo and whole_body_tracking..."
  pip install "${PIP_FLAGS[@]}" --no-build-isolation -e ./isaaclab_fpo \
    -e ./thirdparty/whole_body_tracking/source/whole_body_tracking

  echo "=== CPU Install Verification (import checks) ==="
  python -c "import torch, isaacsim, isaaclab, isaaclab_fpo, viser; print('PyTorch:', torch.__version__, '| Viser:', viser.__version__, '| OK!')"
  df -h / /root/autodl-tmp
  echo "[$(date '+%F %T')] PHASE=cpu_install COMPLETED CLEANLY!"
fi

if [[ "${PHASE}" == "gpu_verify" || "${PHASE}" == "all" ]]; then
  write_activate_script
  # shellcheck disable=SC1090
  source "${ACTIVATE_OUT}"
  cd "${ISAAC_DIR}"

  nvidia-smi
  echo "=== GPU Step 1/2: Download LAFAN1 G1 motions & convert to NPZ via IsaacSim FK ==="
  if [[ ! -f "${ISAAC_DIR}/whole_body_tracking_reference_data/walk1_subject1.npz" ]]; then
    enable_turbo
    python "${ISAAC_DIR}/whole_body_tracking_reference_data/download_lafan_data.py" --headless
    disable_proxy
  else
    echo "[SKIP] LAFAN1 NPZ files already generated."
  fi
  ls -lh "${ISAAC_DIR}/whole_body_tracking_reference_data/"*.npz

  echo "=== GPU Step 2/2: 50-Iter Headless Smoke Test (Unitree Go2, num_envs=${SMOKE_ENVS}) ==="
  python "${ISAAC_DIR}/isaaclab_fpo/scripts/train.py" \
    --task Isaac-Velocity-Flat-Unitree-Go2-v0 \
    --headless \
    --num_envs "${SMOKE_ENVS}" \
    --max_iterations "${SMOKE_ITERS}" \
    --seed 0 \
    --run_name smoke_track6_1

  nvidia-smi --query-gpu=memory.used,memory.total --format=csv
  echo "[$(date '+%F %T')] PHASE=gpu_verify COMPLETED CLEANLY!"
fi
