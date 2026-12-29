#!/usr/bin/env bash
set -euo pipefail

# Legacy Python 3.9 isolated venv setup for RCTGAN (croesuslab/RCTGAN @ e4e92cdca626709c3f95ecffa2fe401bf02df008, Apache-2.0)
WORKDIR="${1:-./.venvs/rctgan}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.9}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/croesuslab/RCTGAN.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout e4e92cdca626709c3f95ecffa2fe401bf02df008

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
# Install 8 mandatory runtime deps omitted from setup.py alongside legacy pins
pip install "numpy<2" "pandas<2" "torch>=1.13,<2.3" "scikit-learn<1.4" "scipy<1.12" \
  "copulas>=0.6,<0.8" "matplotlib" "psutil" "joblib" "packaging" "rdt>=0.6.1,<0.7"
pip install --no-deps -e "${REPO_DIR}"
echo "RCTGAN legacy Python 3.9 venv ready at ${VENV_DIR}."
echo "Reminder: import via 'from rctgan.relational import RCTGAN' and map booleans to categorical."
