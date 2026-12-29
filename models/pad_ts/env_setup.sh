#!/usr/bin/env bash
set -euo pipefail

# Isolated pure-PyTorch venv setup for PaD-TS (wmd3i/PaD-TS @ 4ec60058b32d0731d729c046c36aecdb3ae0e471; no LICENSE — pin externally only)
# Decouples pure-PyTorch training/sampling from the repo's EOL Python 3.8 + TF1-compat PaD-TS.yml environment.
WORKDIR="${1:-./.venvs/pad_ts}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/wmd3i/PaD-TS.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout 4ec60058b32d0731d729c046c36aecdb3ae0e471

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
# Clean PyTorch + timm stack (zero TF1 co-residency; avoids PaD-TS.yml Python 3.8 + tensorflow-gpu==2.10.0 conflict)
pip install "torch>=2.1,<2.6" "timm>=0.9.12,<1.1" "numpy>=1.24,<2.0" "pandas>=2.0,<2.3" \
  "scikit-learn>=1.3" "scipy>=1.11" "tqdm>=4.65" "pyyaml>=6.0"

# Apply documented portability fixes inside isolated clone: /sciclone/ sys.path & MMD.py:128 hardcoded .cuda()
"${VENV_DIR}/bin/python" - "${REPO_DIR}" <<'PY'
from pathlib import Path
import sys

repo = Path(sys.argv[1])

mmd_py = repo / "eval_utils" / "MMD.py"
if mmd_py.exists():
    txt = mmd_py.read_text(encoding="utf-8")
    txt = txt.replace(".cuda()", ".to(device)")
    mmd_py.write_text(txt, encoding="utf-8")

for fname in ("discriminative_metric.py", "predictive_metric.py"):
    p = repo / "eval_utils" / fname
    if p.exists():
        txt = p.read_text(encoding="utf-8")
        txt = txt.replace(
            "sys.path.append('/sciclone/home/yli102/diffusion_rebuild/improved_diffusion/eval_utils')",
            "sys.path.append(str(Path(__file__).resolve().parent))",
        )
        if "from pathlib import Path" not in txt:
            txt = "from pathlib import Path\n" + txt
        p.write_text(txt, encoding="utf-8")

print("Patched eval_utils/MMD.py (.cuda() -> .to(device)) and removed hardcoded /sciclone/ sys.path.")
PY

echo "PaD-TS pure-PyTorch venv ready at ${VENV_DIR}"
echo "Reminder: do not rely on circular RBF-MMD VDS/FDDS alone; score via canonical pipelines/P01_uncond_ts_w24/evaluate.py."
