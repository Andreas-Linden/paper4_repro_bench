#!/usr/bin/env bash
set -euo pipefail

# Isolated venv setup for TabularARGN (mostly-ai/mostlyai-engine @ ba62fd28cbd3ed676d7292c5c90dd631c8295b8a, Apache-2.0)
WORKDIR="${1:-./.venvs/tabularargn}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/mostly-ai/mostlyai-engine.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout ba62fd28cbd3ed676d7292c5c90dd631c8295b8a

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
pip install -e "${REPO_DIR}"
echo "TabularARGN (mostlyai-engine) venv ready at ${VENV_DIR}"
