#!/usr/bin/env bash
set -euo pipefail

# Isolated setup for TimeGAN (jsyoon0823/TimeGAN @ 8f6181cb9b9d2fa0c930cd902411d9ac8a308e07, Apache-2.0).
# NOTE: Original Bitbucket URL returns HTTP 410 Gone, and requirements.txt pins EOL tensorflow==1.15.0 + tf.contrib
# (Python 3.5-3.7 / CUDA 10.0 only). This script pins the canonical GitHub mirror (for reference CSVs & code verification)
# and builds a clean modern PyTorch venv for the audited 5-network PyTorch port in run_P01_uncond_ts_w24.sh.
# For legacy x86_64 TF 1.15 container reproduction (CPU only):
#   docker run --rm --platform linux/amd64 -v "$PWD:/work" -w /work tensorflow/tensorflow:1.15.0-py3 \
#     python3 main_timegan.py --data_name stock --seq_len 24 --module gru --hidden_dim 24 --num_layer 3 --iteration 10000
WORKDIR="${1:-./.venvs/timegan}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/jsyoon0823/TimeGAN.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout 8f6181cb9b9d2fa0c930cd902411d9ac8a308e07

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
pip install "torch>=2.0,<2.6" "numpy>=1.24,<2.0" "pandas>=2.0,<2.3" "scikit-learn>=1.3" "scipy>=1.11" "tqdm>=4.65"

echo "TimeGAN PyTorch-port venv ready at ${VENV_DIR} (official repo pinned at ${REPO_DIR})."
echo "Reminder: do NOT apply data_loading.py:98 [::-1] reversal on ascending CSVs; preserve 5-network supervisor + 100*G_loss_V."
