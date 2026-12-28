#!/usr/bin/env bash
set -euo pipefail

# Isolated venv for Seq2Synth diagnostic metrics only (commit 8346a95d6d84876a9ddf9196eb2758082619bd9)
# NOTE: Does NOT use environment.yml (Linux-64 pinned binaries fail on macOS).
WORKDIR="${1:-./.venvs/seq2synth_eval}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"

if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/KiwanKwon/Seq2Synth.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout 8346a95d6d84876a9ddf9196eb2758082619bd9

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
pip install -r "${REPO_DIR}/requirements.txt"
# Install dependencies imported by seq2synth/utility & preprocessing but omitted from requirements.txt
pip install "POT" "sdmetrics" "xgboost" "tsfresh" "wfdb"

echo "Seq2Synth diagnostic venv ready at ${VENV_DIR}"
echo "Reminder: apply documented patches in models/seq2synth_eval/repo_pin.yaml before invoking CLIs."
