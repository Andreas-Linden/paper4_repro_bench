#!/usr/bin/env bash
set -euo pipefail

# Isolated pure-PyTorch venv setup for Time Weaver TW-CSDI (UTAustin-SwarmLab/TimeWeaver-CPS @ a077f552eb303a3b0fc73bc79bffcedfa458b3c1)
# LICENSE NOTICE: No root LICENSE (MIT only in vendored evaluation/ subdirs); pin externally only, do not vendor.
# Installs minimal pure-PyTorch stack for TW-CSDI (CSDITSDenoiser_v4) without unused fastai/pinecone/laion-clap/mega-py bloat,
# and patches shuffle=False (dataloader_utils.py:84) and sleep(0.001) stalls (synthesis_utils.py:27).
WORKDIR="${1:-./.venvs/time_weaver}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/UTAustin-SwarmLab/TimeWeaver-CPS.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout a077f552eb303a3b0fc73bc79bffcedfa458b3c1

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
# Clean minimal pure-PyTorch stack for CSDITSDenoiser_v4 (zero S4/CUDA extensions; TW-SSSD is absent from repo)
pip install "torch>=2.0,<2.6" "lightning>=2.1,<2.5" "hydra-core>=1.3" "omegaconf>=2.3" \
  "numpy>=1.24,<2.0" "pandas>=2.0,<2.3" "scipy>=1.11" "scikit-learn>=1.3" "tqdm>=4.65" "pyyaml>=6.0"

# Apply documented surgical patches inside isolated clone: shuffle=True & remove sleep(0.001)
"${VENV_DIR}/bin/python" - "${REPO_DIR}" <<'PY'
from pathlib import Path
import sys

repo = Path(sys.argv[1])

# 1. Fix shuffle=False in TimeWeaverBaseDataModule.train_dataloader() (dataloader_utils.py:84)
dl_py = repo / "timeseries_synthesis" / "datasets" / "lightening_dataloaders" / "dataloader_utils.py"
if dl_py.exists():
    txt = dl_py.read_text(encoding="utf-8")
    txt = txt.replace('self.kwargs["shuffle"] = False', 'self.kwargs["shuffle"] = True')
    dl_py.write_text(txt, encoding="utf-8")

# 2. Remove artificial sleep(0.001) stalls inside T=200 sampling loops
for rel in (
    "timeseries_synthesis/utils/synthesis_utils.py",
    "timeseries_synthesis/utils/constrained_synthesis_utils.py",
):
    p = repo / rel
    if p.exists():
        txt = p.read_text(encoding="utf-8")
        txt = txt.replace("sleep(0.001)", "pass  # removed artificial sleep(0.001)")
        p.write_text(txt, encoding="utf-8")

print("Patched dataloader_utils.py (shuffle=True) and removed sleep(0.001) in synthesis_utils / constrained_synthesis_utils.")
PY

echo "Time Weaver (TW-CSDI) venv ready at ${VENV_DIR}"
echo "Reminder: TW-CSDI only (SSSD/Pulse2Pulse/Electricity/ECG/ResNet-1D TSTR absent); hoist MetaDataEncoder & use canonical P05/evaluate.py."
