#!/usr/bin/env bash
set -euo pipefail

# Isolated pure-PyTorch venv setup for Diffusion-TS (Y-debug-sys/Diffusion-TS @ 566307e6cf2d8095e58de4c6e3a6ae965b69b5b5, MIT)
# Drops legacy TF1 evaluators (canonical P01/evaluate.py is used instead) and patches NumPy >= 1.24 np.bool removal.
WORKDIR="${1:-./.venvs/diffusion_ts}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/Y-debug-sys/Diffusion-TS.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout 566307e6cf2d8095e58de4c6e3a6ae965b69b5b5

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
# Clean pure-PyTorch stack (omits omitted/legacy TF1 evaluator stack and heavy dm-control unless MuJoCo sim is needed)
pip install "torch>=2.0,<2.6" "numpy>=1.24,<2.0" "pandas>=2.0,<2.3" "scikit-learn>=1.3" "scipy>=1.11" \
  "einops>=0.6" "ema-pytorch>=0.2.1,<0.6" "pyyaml>=6.0" "tqdm>=4.65" "matplotlib>=3.7"

# Apply documented non-destructive runtime patch for NumPy >= 1.24 (`np.bool` -> `bool`) inside isolated clone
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

echo "Diffusion-TS venv ready at ${VENV_DIR}"
echo "Reminder: evaluate exclusively via pipelines/P01_uncond_ts_w24/evaluate.py; never use Utils/masking_utils.py at 90% missing (75% saturation bug)."
