#!/usr/bin/env bash
set -euo pipefail

# Isolated pure-PyTorch venv setup for FlowTS (UNITES-Lab/FlowTS @ 1ec35fb1d3d89d91a1607a9f949a515347d54c8c, MIT in FMTS/LICENSE)
# Note: legacy URL https://github.com/unites-lab/fmts 301-redirects to UNITES-Lab/FlowTS.
# The upstream repo omits engine/ completely; run_P01_uncond_ts_w24.sh provides the clean standalone Trainer wrapper.
WORKDIR="${1:-./.venvs/flowts}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/UNITES-Lab/FlowTS.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout 1ec35fb1d3d89d91a1607a9f949a515347d54c8c

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
pip install "torch>=2.0,<2.6" "numpy>=1.24,<2.0" "pandas>=2.0,<2.3" "scikit-learn>=1.3" "scipy>=1.11" \
  "einops>=0.6" "ema-pytorch>=0.2.1,<0.6" "pyyaml>=6.0" "tqdm>=4.65" "matplotlib>=3.7"

# Patch hardcoded .cuda() and NumPy >= 1.24 np.bool inside isolated clone for CPU/CUDA/MPS portability
"${VENV_DIR}/bin/python" - "${REPO_DIR}" <<'PY'
from pathlib import Path
import sys

fmts_root = Path(sys.argv[1]) / "FMTS"

fmts_py = fmts_root / "Models" / "interpretable_diffusion" / "FMTS.py"
if fmts_py.exists():
    txt = fmts_py.read_text(encoding="utf-8")
    txt = txt.replace(".cuda()", ".to(next(self.parameters()).device)")
    fmts_py.write_text(txt, encoding="utf-8")

tr_py = fmts_root / "Models" / "interpretable_diffusion" / "transformer.py"
if tr_py.exists():
    txt = tr_py.read_text(encoding="utf-8")
    txt = txt.replace("self.freqs_cis.cuda()", "self.freqs_cis.to(x.device)")
    tr_py.write_text(txt, encoding="utf-8")

ts2vec_utils = fmts_root / "Models" / "ts2vec" / "utils.py"
if ts2vec_utils.exists():
    txt = ts2vec_utils.read_text(encoding="utf-8")
    ts2vec_utils.write_text(txt.replace("dtype=np.bool)", "dtype=bool)"), encoding="utf-8")

print("Patched FMTS.py (.cuda()), transformer.py (freqs_cis), and ts2vec/utils.py (np.bool).")
PY

echo "FlowTS venv ready at ${VENV_DIR}"
echo "Reminder: upstream engine/ is missing; use run_P01_uncond_ts_w24.sh (clean Trainer + explicit hucfg_* + SD3 alpha=3)."
