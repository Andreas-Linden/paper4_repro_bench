#!/usr/bin/env bash
set -euo pipefail

# Isolated pure-PyTorch venv setup for TSDiff (amazon-science/unconditional-time-series-diffusion @ 3eafeffdffefd4d2f5344ac63e5627a746c331a3, Apache-2.0).
# Intentionally OMITS pykeops (hardcodes backend='GPU' at s4.py:89,111,144) so s4.py:147-195 uses pure-PyTorch cauchy_naive,
# and OMITS EOL gluonts[mxnet] (needed only for legacy MXNet DeepAR/Transformer TSTR/refinement).
WORKDIR="${1:-./.venvs/tsdiff}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.10}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/amazon-science/unconditional-time-series-diffusion.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout 3eafeffdffefd4d2f5344ac63e5627a746c331a3

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
# Pure-PyTorch core stack (zero pykeops, zero EOL MXNet)
pip install "torch>=2.0,<2.5" "pytorch-lightning>=1.9.4,<2.2" "gluonts>=0.12.3,<0.15" \
  "numpy>=1.24,<2.0" "pandas>=1.5,<2.3" "scipy>=1.10" "scikit-learn>=1.2" \
  "einops>=0.6" "opt_einsum>=3.3" "pyyaml>=6.0" "tqdm>=4.65" "numba"
pip install --no-deps -e "${REPO_DIR}"

# Patch validation-in-train overlap bug (`_, val_gen` -> `train_split, val_gen`) in bin/train_model.py & bin/train_cond_model.py
"${VENV_DIR}/bin/python" - "${REPO_DIR}" <<'PY'
from pathlib import Path
import sys

repo = Path(sys.argv[1])
for rel in ("bin/train_model.py", "bin/train_cond_model.py"):
    p = repo / rel
    if not p.exists():
        continue
    txt = p.read_text(encoding="utf-8")
    old = """        transformed_data = transformation.apply(training_data, is_train=True)
        train_val_splitter = OffsetSplitter(
            offset=-config["prediction_length"] * num_rolling_evals
        )
        _, val_gen = train_val_splitter.split(training_data)"""
    new = """        train_val_splitter = OffsetSplitter(
            offset=-config["prediction_length"] * num_rolling_evals
        )
        train_split, val_gen = train_val_splitter.split(training_data)
        transformed_data = transformation.apply(train_split, is_train=True)"""
    if old in txt:
        txt = txt.replace(old, new, 1)
        p.write_text(txt, encoding="utf-8")
        print(f"Patched {rel}: fixed _, val_gen train-val overlap leakage.")
PY

echo "TSDiff pure-PyTorch venv ready at ${VENV_DIR} (pykeops omitted -> pure-PyTorch cauchy_naive active)."
echo "Reminder: do NOT run TSDiff-Cond on KDDCup (tsdiff_cond.py:123-128 future-lag leakage)."
