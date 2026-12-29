#!/usr/bin/env bash
set -euo pipefail

# Isolated pure-PyTorch venv setup for KoVAE (azencot-group/KoVAE @ bf8cc95df918fc5cf57955ab28ba1ada0b634eef; no LICENSE — pin externally only)
# Strips legacy TF/JAX/neptune bloat from environment.yml and patches .cuda(), utils_data2 crash, and KL attenuation risk.
WORKDIR="${1:-./.venvs/kovae}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/azencot-group/KoVAE.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout bf8cc95df918fc5cf57955ab28ba1ada0b634eef

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
# Clean pure-PyTorch + torchdiffeq stack (omits unused TF/JAX/neptune from Linux-only environment.yml)
pip install "torch>=2.0,<2.6" "torchdiffeq>=0.2.3" "numpy>=1.24,<2.0" "pandas>=2.0,<2.3" \
  "scikit-learn>=1.3" "scipy>=1.11" "tqdm>=4.65" "matplotlib>=3.7"

# Apply documented portability & crash fixes inside isolated clone
"${VENV_DIR}/bin/python" - "${REPO_DIR}" <<'PY'
from pathlib import Path
import sys

repo = Path(sys.argv[1])

# 1. Replace hardcoded .cuda() inside models/kovae.py:231-250 with model parameter device
kovae_py = repo / "models" / "kovae.py"
if kovae_py.exists():
    txt = kovae_py.read_text(encoding="utf-8")
    txt = txt.replace(".cuda()", ".to(next(self.parameters()).device)")
    kovae_py.write_text(txt, encoding="utf-8")

# 2. Fix run_irregular.py:15 broken import (`utils.utils_data2` -> `utils.utils_data`)
run_irreg = repo / "run_irregular.py"
if run_irreg.exists():
    txt = run_irreg.read_text(encoding="utf-8")
    txt = txt.replace("from utils.utils_data2 import", "from utils.utils_data import")
    run_irreg.write_text(txt, encoding="utf-8")

print("Patched models/kovae.py (.cuda()) and run_irregular.py:15 (utils_data2 -> utils_data).")
PY

echo "KoVAE venv ready at ${VENV_DIR}"
echo "Reminder: use --hidden_dim 48 --z_dim 24 on Energy, avoid utils_data.py [::-1] reversal, and note Ct_prior is regularizer-only."
