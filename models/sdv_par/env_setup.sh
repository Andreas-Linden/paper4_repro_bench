#!/usr/bin/env bash
set -euo pipefail

# Isolated venv setup for SDV PARSynthesizer + DeepEcho (BSL 1.1 academic non-service license)
WORKDIR="${1:-./.venvs/sdv_par}"
SDV_DIR="${WORKDIR}/SDV"
DE_DIR="${WORKDIR}/DeepEcho"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${DE_DIR}" ]; then
  git clone https://github.com/sdv-dev/DeepEcho.git "${DE_DIR}"
fi
git -C "${DE_DIR}" fetch origin
git -C "${DE_DIR}" checkout 836f7c48e098c4adc84b2a60b9d6e26f52c0aa5b

if [ ! -d "${SDV_DIR}" ]; then
  git clone https://github.com/sdv-dev/SDV.git "${SDV_DIR}"
fi
git -C "${SDV_DIR}" fetch origin
git -C "${SDV_DIR}" checkout 917f6fed7850668ba22b50c490cc514a32f6f969

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
pip install -e "${DE_DIR}" -e "${SDV_DIR}"
echo "SDV + DeepEcho venv ready at ${VENV_DIR} (BSL 1.1 academic/non-service terms)."
