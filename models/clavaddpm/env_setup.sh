#!/usr/bin/env bash
set -euo pipefail

# Minimal isolated venv setup for ClavaDDPM (weipang142857/ClavaDDPM @ fa6ef4d7; no LICENSE — pin externally only)
WORKDIR="${1:-./.venvs/clavaddpm}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/weipang142857/ClavaDDPM.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout fa6ef4d7c6d2c584b45a398c4471bb51e0bb5e17

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
# Clean minimal stack (avoid raw Linux CUDA 11 requirements.txt freeze)
pip install "torch>=2.1,<2.6" "numpy<2" "pandas<2.3" "scikit-learn>=1.3" "scipy" "faiss-cpu" "tqdm" "pyyaml"
echo "ClavaDDPM venv ready at ${VENV_DIR}"
echo "Reminder: force key_scale=0 and apply pipeline_modules.py:215-216,240 fixes per repo_pin.yaml."
