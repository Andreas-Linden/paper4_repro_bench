#!/usr/bin/env bash
set -euo pipefail

# Reproducible P01 runner for TimeVAE (abudesai/timeVAE @ 9914576b, MIT) on TensorFlow 2.15 (Keras 2).
# Enforces: TF 2.15 pin, "total_loss" -> "loss" callback fix, bypasses per-(t,d) MinMaxScaler & discarded valid_data
# by feeding canonical P01 normalized windows directly into TimeVAE, and scores via canonical P01/evaluate.py.
# Usage: ./run_P01_uncond_ts_w24.sh [stocks|etth1|energy|sines|mujoco|fmri] [seed] [workdir] [--smoke-synthetic]
DATASET="${1:-stocks}"
SEED="${2:-42}"
WORKDIR="${3:-./.runs/P01_timevae}"
EXTRA_PREP="${4:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${TIMEVAE_VENV:-./.venvs/timevae/venv}"
REPO_DIR="${TIMEVAE_REPO:-./.venvs/timevae/repo}"
MAX_EPOCHS="${TIMEVAE_EPOCHS:-500}"
TRACK="${P01_TRACK:-clean_chronological}"
PREP_DIR="${WORKDIR}/data/${DATASET}_w24_${TRACK}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/${DATASET}_${TRACK}_seed${SEED}"

# 1. Prepare canonical P01 split + SHA-256 manifest
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/prepare_data.py" \
  --dataset "${DATASET}" --window-len 24 --track "${TRACK}" --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ] || [ ! -d "${REPO_DIR}" ]; then
  echo "ERROR: TimeVAE venv/repo not found at ${VENV_DIR} / ${REPO_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/${DATASET}_${TRACK}_seed${SEED}"

# 2. Train TimeVAE directly on canonical P01 [0,1] windows (bypassing broken per-(t,d) data_utils.MinMaxScaler)
"${VENV_DIR}/bin/python" - "${REPO_DIR}" "${PREP_DIR}" "${OUT_DIR}" "${DATASET}" "${SEED}" "${MAX_EPOCHS}" <<'PY'
import os, random, sys
from pathlib import Path
import numpy as np
import tensorflow as tf

repo_dir = Path(sys.argv[1]).resolve()
prep_dir = Path(sys.argv[2]).resolve()
out_dir = Path(sys.argv[3]).resolve()
dataset = sys.argv[4]
seed = int(sys.argv[5])
max_epochs = int(sys.argv[6])

sys.path.insert(0, str(repo_dir / "src"))
from vae.timevae import TimeVAE

os.environ["PYTHONHASHSEED"] = str(seed)
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)

x_train = np.load(prep_dir / "train.npy").astype(np.float32)  # (N, W, D) already per-feature scaled in [0, 1] by P01
n_train, seq_len, feat_dim = x_train.shape

# Match verified paper notebook configs (syntheticdatagen:generate_data_main_NEW.ipynb cell 19)
CFG = {
    "sines":  dict(latent_dim=10, reconstruction_wt=2.93, bs=32),
    "stocks": dict(latent_dim=8,  reconstruction_wt=2.50, bs=32),
    "etth1":  dict(latent_dim=8,  reconstruction_wt=3.00, bs=32),
    "energy": dict(latent_dim=10, reconstruction_wt=0.80, bs=32),
    "mujoco": dict(latent_dim=10, reconstruction_wt=3.00, bs=32),
    "fmri":   dict(latent_dim=16, reconstruction_wt=3.00, bs=32),
}
cfg = CFG.get(dataset, CFG["stocks"])
if n_train < 256:
    max_epochs = min(max_epochs, 15)
    cfg = {**cfg, "bs": min(cfg["bs"], max(8, n_train // 2))}

model = TimeVAE(
    seq_len=seq_len,
    feat_dim=feat_dim,
    latent_dim=cfg["latent_dim"],
    hidden_layer_sizes=[50, 100, 200],
    reconstruction_wt=cfg["reconstruction_wt"],
    batch_size=cfg["bs"],
    use_residual_conn=True,
    trend_poly=0,
    custom_seas=None,
)
model.compile(optimizer=tf.keras.optimizers.Adam())
model.fit_on_data(x_train, max_epochs=max_epochs, verbose=1)

eval_ref_path = prep_dir / "test.npy"
n_gen = len(np.load(eval_ref_path)) if eval_ref_path.exists() else n_train
syn = model.get_prior_samples(num_samples=n_gen)
# TimeVAE decoder is linear unbounded; clip to canonical [0, 1] P01 bank range
syn_01 = np.clip(np.asarray(syn, dtype=np.float32), 0.0, 1.0)
np.save(out_dir / "syn_windows.npy", syn_01)
model.save_weights(str(out_dir / "timevae.weights.h5"))
print(f"Saved TimeVAE synthetic bank {syn_01.shape} to {out_dir / 'syn_windows.npy'}")
PY

# 3. Emit canonical P01 evaluation receipt (never syntheticdatagen's Conv1D / raw-logit > 0.5 evaluators)
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/evaluate.py" \
  --prepared-dir "${PREP_DIR}" \
  --syn-npy "${OUT_DIR}/syn_windows.npy" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p01_canonical_receipt.json"
