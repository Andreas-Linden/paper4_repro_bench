#!/usr/bin/env bash
set -euo pipefail

# Dual-venv setup for MarathonTS open 12-method track (commit d4424d9eb7c1e563ea4aa68030f97f24430c943d)
if [ "$(uname -s)" = "Darwin" ]; then
  echo "WARNING: Native macOS Darwin silently falls back to sklearn HistGradientBoosting and drops task ms_h24." >&2
  echo "Use Linux CUDA (or Docker) for full MarathonTS reproduction." >&2
fi

WORKDIR="${1:-./.venvs/marathonts}"
REPO_DIR="${WORKDIR}/repo"
CORE_VENV="${WORKDIR}/venv_core"
TSGM_VENV="${WORKDIR}/venv_tsgm"
DIFFTS_DIR="${WORKDIR}/Diffusion-TS"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"

if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/zypl-ai/MarathonTS.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout d4424d9eb7c1e563ea4aa68030f97f24430c943d

# Pin Diffusion-TS companion repo required by marathonts diffusion_ts generator
if [ ! -d "${DIFFTS_DIR}" ]; then
  git clone https://github.com/Y-debug-sys/Diffusion-TS.git "${DIFFTS_DIR}"
fi
git -C "${DIFFTS_DIR}" fetch origin
git -C "${DIFFTS_DIR}" checkout 566307e6cf2d8095e58de4c6e3a6ae965b69b5b5

# 1. Core PyTorch / utility / foundation-model venv
"${PYTHON_BIN}" -m venv "${CORE_VENV}"
"${CORE_VENV}/bin/pip" install --upgrade pip wheel
"${CORE_VENV}/bin/pip" install "pandas>=2.2,<3" "ortools>=9.8,<10"
"${CORE_VENV}/bin/pip" install -e "${REPO_DIR}"

# 2. Separate TensorFlow/Keras 3 + tsgm==0.1.0 venv with two-step --no-deps resolver fix
"${PYTHON_BIN}" -m venv "${TSGM_VENV}"
"${TSGM_VENV}/bin/pip" install --upgrade pip wheel
"${TSGM_VENV}/bin/pip" install "numpy>=2,<2.3" "tensorflow>=2.16" "keras>=3" "scipy" "scikit-learn" "pandas>=2.2,<3"
"${TSGM_VENV}/bin/pip" install --no-deps "tsgm==0.1.0"

echo "MarathonTS dual venvs ready: ${CORE_VENV} and ${TSGM_VENV}"
