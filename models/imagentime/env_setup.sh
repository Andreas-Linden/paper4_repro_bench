#!/usr/bin/env bash
set -euo pipefail

# Isolated pure-PyTorch venv setup for ImagenTime (azencot-group/ImagenTime @ f372626ed20a7dc60ae47aa853155a528a3e11b8)
# LICENSE NOTICE: No root LICENSE + NVIDIA EDM models/networks.py carries CC BY-NC-SA 4.0 (Non-Commercial); pin externally only.
WORKDIR="${1:-./.venvs/imagentime}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/azencot-group/ImagenTime.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout f372626ed20a7dc60ae47aa853155a528a3e11b8

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
# Adds missing opt_einsum, drops spurious 'extensions' & legacy TF1 tensorflow==2.12.0 (uses canonical P01/evaluate.py)
pip install "torch>=2.0,<2.6" "torchaudio>=2.0,<2.6" "numpy>=1.24,<2.0" "scipy>=1.11" \
  "scikit-learn>=1.3" "einops>=0.6" "opt_einsum>=3.3" "omegaconf>=2.3" "tqdm>=4.65" "pillow" "requests"

# Patch hardcoded .cuda() at models/img_transformations.py:123 inside isolated clone
"${VENV_DIR}/bin/python" - "${REPO_DIR}" <<'PY'
from pathlib import Path
import sys

img_tf = Path(sys.argv[1]) / "models" / "img_transformations.py"
if img_tf.exists():
    txt = img_tf.read_text(encoding="utf-8")
    txt = txt.replace(
        "return reconstructed_x_time_series.cuda()",
        "return reconstructed_x_time_series.to(x_image.device)",
    )
    img_tf.write_text(txt, encoding="utf-8")
    print("Patched models/img_transformations.py:123 (.cuda() -> .to(x_image.device))")
PY

echo "ImagenTime venv ready at ${VENV_DIR}"
echo "Reminder: non-commercial CC BY-NC-SA 4.0 (models/networks.py); bypass missing data/ Drive imports via run_P01_uncond_ts_w24.sh."
