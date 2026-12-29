#!/usr/bin/env bash
set -euo pipefail

# Isolated pure-PyTorch venv setup for TimeBridge (JinseongP/TimeBridge @ 023a0aa9f6dbd24f66bd84eb8983bb78affd4e27, MIT)
# Installs omitted scikit-learn/pandas/scipy deps, omits legacy TF1 evaluators (canonical P01/P03 evaluators used),
# and patches NumPy >= 1.24 np.bool removal inside isolated clone.
WORKDIR="${1:-./.venvs/timebridge}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/JinseongP/TimeBridge.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout 023a0aa9f6dbd24f66bd84eb8983bb78affd4e27

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
pip install "torch>=2.0,<2.6" "numpy>=1.24,<2.0" "pandas>=2.0,<2.3" "scikit-learn>=1.3" "scipy>=1.11" \
  "einops>=0.6" "ema-pytorch>=0.2.1,<0.6" "pyyaml>=6.0" "tqdm>=4.65" "matplotlib>=3.7" "numba>=0.57" "statsmodels>=0.14"

"${VENV_DIR}/bin/python" - "${REPO_DIR}" <<'PY'
from pathlib import Path
import sys

repo = Path(sys.argv[1])
ts2vec_utils = repo / "Models" / "ts2vec" / "utils.py"
if ts2vec_utils.exists():
    txt = ts2vec_utils.read_text(encoding="utf-8")
    if "dtype=np.bool)" in txt:
        ts2vec_utils.write_text(txt.replace("dtype=np.bool)", "dtype=bool)"), encoding="utf-8")
        print("Patched Models/ts2vec/utils.py: dtype=np.bool -> dtype=bool")
PY

echo "TimeBridge venv ready at ${VENV_DIR}"
echo "Reminder: evaluate exclusively via pipelines/P01_uncond_ts_w24/evaluate.py (or P03 CMAPSS continuous-only companion)."
echo "Never run TimeBridge imputation notebooks (97.9% stride-1 random overlap leakage + undisclosed d_model=192)."
