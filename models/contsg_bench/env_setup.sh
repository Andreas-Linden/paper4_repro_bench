#!/usr/bin/env bash
set -euo pipefail

# Isolated venv setup for ConTSG-Bench (commit 6c74409a6bc24825d8f08d878229485c68d41d67)
WORKDIR="${1:-./.venvs/contsg_bench}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"

if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/seqml/ConTSG-Bench.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout 6c74409a6bc24825d8f08d878229485c68d41d67

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel

# Install core package; omit pykeops on macOS (WaveStitch uses pure-PyTorch cauchy_slow)
if [ "$(uname -s)" = "Darwin" ]; then
  pip install -e "${REPO_DIR}"
  pip install "transformers>=4.30.0" "einops>=0.6.0" "linear-attention-transformer>=0.19.0" \
    "opt_einsum>=3.3.0" "timm>=0.9.0" "datasets>=2.14.0" "sentence-transformers>=2.2.0" \
    "scipy>=1.10.0" "matplotlib>=3.7.0" "tslearn>=0.6.0" "omegaconf>=2.3.0" "huggingface_hub"
else
  pip install -e "${REPO_DIR}[full]" "huggingface_hub"
fi

echo "ConTSG-Bench venv ready at ${VENV_DIR}"
echo "Reminder: download zer0int/LongCLIP-GmP-ViT-L-14 and set LONGCLIP_ROOT before running CTTP evaluation."
