#!/usr/bin/env bash
set -euo pipefail

# Isolated TensorFlow 2.15 (Keras 2) venv setup for TimeVAE (abudesai/timeVAE @ 9914576bd44a6facbc94a594a82dd14724969a50, MIT)
# Companion paper fn. 1 archive: abudesai/syntheticdatagen @ 139d63f18ce12f2fd6e8df4403837acbc574ba4c (no root LICENSE).
# Pins TF 2.15.* (Keras 3 in TF 2.16 breaks K.stack / backend.random_normal / get_shape) and fixes vae_base.py:53 monitor bug.
WORKDIR="${1:-./.venvs/timevae}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/abudesai/timeVAE.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout 9914576bd44a6facbc94a594a82dd14724969a50

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
# Pin TF 2.15.* (Keras 2) + compatible numpy/pandas (avoids requirements.txt TF 2.16 Keras 3 & pandas==1.3.4 breakage)
pip install "tensorflow>=2.15,<2.16" "numpy>=1.24,<2.0" "pandas>=2.0,<2.3" "scikit-learn>=1.3" \
  "scipy>=1.11" "pyyaml>=6.0.1" "matplotlib>=3.7"

# Patch dead callback monitor bug ("total_loss" -> "loss") at src/vae/vae_base.py:53 inside isolated clone
"${VENV_DIR}/bin/python" - "${REPO_DIR}" <<'PY'
from pathlib import Path
import sys

vae_base = Path(sys.argv[1]) / "src" / "vae" / "vae_base.py"
if vae_base.exists():
    txt = vae_base.read_text(encoding="utf-8")
    if 'loss_to_monitor = "total_loss"' in txt:
        txt = txt.replace('loss_to_monitor = "total_loss"', 'loss_to_monitor = "loss"')
        vae_base.write_text(txt, encoding="utf-8")
        print("Patched src/vae/vae_base.py:53 ('total_loss' -> 'loss')")
PY

echo "TimeVAE (TF 2.15 / Keras 2) venv ready at ${VENV_DIR}"
echo "Reminder: bypass src/data_utils.py:103-116 per-timestep MinMaxScaler and evaluate via canonical P01/evaluate.py."
