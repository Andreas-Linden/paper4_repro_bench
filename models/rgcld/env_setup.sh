#!/usr/bin/env bash
set -euo pipefail

# Isolated Linux CUDA venv setup for RGCLD (ValterH/relational-graph-conditioned-diffusion @ 7d1c93b1, MIT)
WORKDIR="${1:-./.venvs/rgcld}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.10}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/ValterH/relational-graph-conditioned-diffusion.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout 7d1c93b1ce548f4a669e668e3cba1c91168de89e

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
pip install "numpy<2" "torch>=2.1,<2.5" "torch_geometric==2.4.0" "tomli" "tqdm" "matplotlib"
pip install -r "${REPO_DIR}/requirements.txt"
pip install -e "${REPO_DIR}"
echo "RGCLD venv ready at ${VENV_DIR}; apply 6 documented patches in repo_pin.yaml before P02/P03 runs."
