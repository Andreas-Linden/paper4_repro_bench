#!/usr/bin/env bash
set -euo pipefail

# Isolated Linux CUDA venv setup for RelDiff diffusion core (ValterH/RelDiff @ 792f4982c9c82c1944dee7099e9fe5dc6eda1094, MIT)
if [ "$(uname -s)" = "Darwin" ]; then
  echo "WARNING: RelDiff NeighborLoader(disjoint=True) requires compiled pyg-lib on Linux CUDA." >&2
fi

WORKDIR="${1:-./.venvs/reldiff}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.10}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/ValterH/RelDiff.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout 792f4982c9c82c1944dee7099e9fe5dc6eda1094

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
pip install "numpy<2" "tomli" "scikit-learn" "pandas" "scipy" "tqdm"
pip install -e "${REPO_DIR}"
echo "RelDiff diffusion venv initialized at ${VENV_DIR}; install matching torch + torch-geometric + pyg-lib wheel for CUDA."
echo "Reminder: bypass 1x 2K+SBM on P02, force dimension_tables=[], and apply repo_pin.yaml fixes."
