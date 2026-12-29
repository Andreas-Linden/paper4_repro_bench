#!/usr/bin/env bash
set -euo pipefail

# Isolated CPU/Numba venv setup for Robust SBTS (alexouadi/SBTS @ b42c0d7248cbec35ced25d9bdf184bbc1d742b84)
# WARNING: Upstream repo has NO LICENSE file (All Rights Reserved by default) — pin externally only, do not vendor.
# Fixes: numba>=0.57 (Python 3.11 compat vs pinned 0.56.4), omitted PyYAML/tqdm/openpyxl/ml_collections,
# and operator-precedence bug in models/sbts_uni_markovian.py:97 ('/ 2 * deltati' -> '/ (2 * deltati)').
WORKDIR="${1:-./.venvs/robust_sbts}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/alexouadi/SBTS.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout b42c0d7248cbec35ced25d9bdf184bbc1d742b84

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
pip install "numpy>=1.24,<2.0" "numba>=0.57" "scipy>=1.11" "pandas>=2.0,<2.3" "scikit-learn>=1.3" \
  "pyyaml>=6.0" "tqdm>=4.65" "openpyxl>=3.1" "ml-collections>=0.1.1" "matplotlib>=3.7"

# Apply documented surgical patch inside isolated clone (fixing models/sbts_uni_markovian.py:97 operator precedence)
"${VENV_DIR}/bin/python" - "${REPO_DIR}" <<'PY'
from pathlib import Path
import sys

repo = Path(sys.argv[1])
uni_mark = repo / "models" / "sbts_uni_markovian.py"
if uni_mark.exists():
    txt = uni_mark.read_text(encoding="utf-8")
    bad = "(X[:, i + 1] - X_) ** 2 / 2 * deltati"
    good = "(X[:, i + 1] - X_) ** 2 / (2 * deltati)"
    if bad in txt:
        uni_mark.write_text(txt.replace(bad, good, 1), encoding="utf-8")
        print("Patched models/sbts_uni_markovian.py:97: '/ 2 * deltati' -> '/ (2 * deltati)'")
PY

echo "Robust SBTS venv ready at ${VENV_DIR}"
echo "Reminder: NEVER call utils/data_loading.py (blind [::-1] reversal) or metrics/eval_functions.py (independent real/syn MinMax)."
