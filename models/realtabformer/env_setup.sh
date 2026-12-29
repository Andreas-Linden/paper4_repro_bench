#!/usr/bin/env bash
set -euo pipefail

# Isolated venv setup for REaLTabFormer (worldbank/REaLTabFormer @ 73f239643f9ea5abc877f685ce927e986302ac2d, MIT)
WORKDIR="${1:-./.venvs/realtabformer}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/worldbank/REaLTabFormer.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout 73f239643f9ea5abc877f685ce927e986302ac2d

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
# Pin transformers <4.49 to prevent EncoderDecoderCache / 5.x breakage
pip install "transformers>=4.46.0,<4.49"
pip install -e "${REPO_DIR}"
echo "REaLTabFormer venv ready at ${VENV_DIR}"
echo "Reminder: apply the 3 v0.2.4 crash fixes & avoid datetime64 columns (use categorical/integer steps) per repo_pin.yaml."
