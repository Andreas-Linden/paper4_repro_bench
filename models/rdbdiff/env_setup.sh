#!/usr/bin/env bash
set -euo pipefail

# Isolated Linux CUDA venv setup for RDBDiff/GRDM (ketatam/rdb-diffusion @ bc0fb67b9cc6fc9a074e4c346cb2b717521f5444)
if [ "$(uname -s)" = "Darwin" ]; then
  echo "WARNING: RDBDiff/GRDM NeighborLoader(disjoint=True) requires compiled pyg-lib on Linux CUDA." >&2
fi

WORKDIR="${1:-./.venvs/rdbdiff}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/ketatam/rdb-diffusion.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout bc0fb67b9cc6fc9a074e4c346cb2b717521f5444

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
# Requires numpy>=2.0 for np.concat (random_graph_sampler.py:215) + torch 2.5.1 + pyg-lib
pip install "numpy>=2.0" "sdmetrics==0.18.0"
pip install -e "${REPO_DIR}"
echo "RDBDiff venv initialized at ${VENV_DIR}; install matching torch + pyg-lib wheel for your CUDA version."
echo "Reminder: force dimension_tables=[] and fixed_structure=False on P02/P03."
