#!/usr/bin/env bash
set -euo pipefail

# Isolated pure-PyTorch venv setup for Irregular ImagenTime / ImagenI2R (azencot-group/ImagenI2R @ 10eb8db6356c7824d50238e44e14d1d92a5105e2)
# LICENSE NOTICE: Conflicting README MIT badge vs NVIDIA CC-BY-NC-SA 4.0 Non-Commercial (models/networks.py:1-6); pin externally only.
WORKDIR="${1:-./.venvs/irregular_imagentime}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/azencot-group/ImagenI2R.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout 10eb8db6356c7824d50238e44e14d1d92a5105e2

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
# Clean pure-PyTorch stack (compatible with PyTorch 2.x; avoids optional neptune/tensorboard unless needed)
pip install "torch>=2.1,<2.8" "numpy>=1.24,<2.0" "scipy>=1.11.2" "scikit-learn>=1.3.0" \
  "omegaconf>=2.3.0" "requests>=2.31.0" "Pillow>=10.0.0" "tqdm>=4.66.1" "matplotlib>=3.8"

# Apply mandatory documented safety patches inside the isolated clone
"${VENV_DIR}/bin/python" - "${REPO_DIR}" <<'PY'
from pathlib import Path
import sys

repo = Path(sys.argv[1])

# 1. Remove hardcoded .cuda() at models/img_transformations.py:170
img_tf = repo / "models" / "img_transformations.py"
if img_tf.exists():
    txt = img_tf.read_text(encoding="utf-8")
    txt = txt.replace("return reconstructed_ts.cuda()", "return reconstructed_ts.to(img.device)")
    img_tf.write_text(txt, encoding="utf-8")

# 2. Fix first_epoch CLI override bug (utils/utils_args.py:68) so YAML first_epoch: 30 is respected
args_py = repo / "utils" / "utils_args.py"
if args_py.exists():
    txt = args_py.read_text(encoding="utf-8")
    txt = txt.replace("default=2,", "default=None,")
    args_py.write_text(txt, encoding="utf-8")

# 3. Fix NumPy >= 1.24 dtype=np.bool at metrics/context_fid.py:70
cfid_py = repo / "metrics" / "context_fid.py"
if cfid_py.exists():
    txt = cfid_py.read_text(encoding="utf-8")
    txt = txt.replace("dtype=np.bool)", "dtype=bool)")
    cfid_py.write_text(txt, encoding="utf-8")

# 4. Fix broken YAML configs/seq_len_768/weather.yaml (`dataset: energy` -> `dataset: weather`)
w768 = repo / "configs" / "seq_len_768" / "weather.yaml"
if w768.exists():
    txt = w768.read_text(encoding="utf-8")
    txt = txt.replace("dataset: energy", "dataset: weather")
    w768.write_text(txt, encoding="utf-8")

print("Patched img_transformations.py (.cuda()), utils_args.py (first_epoch), context_fid.py (np.bool), and seq_len_768/weather.yaml.")
PY

echo "Irregular ImagenTime (ImagenI2R) venv ready at ${VENV_DIR}"
echo "CRITICAL REMINDERS (see repo_pin.yaml):"
echo "  1. NEVER use metrics/predictive_metrics.py (iterations=2 debug bug at line 133)."
echo "  2. Disable run_irregular.py:247-285 oracle test-metric checkpointing & fix run_irregular.py:292 unseeded NumPy."
echo "  3. Disable utils/utils_data.py:171 [::-1] flip on chronological CSVs & note run_irregular.py:241 optimizer_er.zero_grad()."
