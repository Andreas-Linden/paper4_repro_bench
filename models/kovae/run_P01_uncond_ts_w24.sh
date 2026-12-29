#!/usr/bin/env bash
set -euo pipefail

# Reproducible P01 runner for KoVAE (azencot-group/KoVAE @ bf8cc95d; no LICENSE — pin externally only).
# Fixes: bypasses utils_data.py:133 [::-1] reversal via clean ascending P01 splits, patches hardcoded .cuda(),
# applies reverse-engineered --hidden_dim 48 --z_dim 24 on Energy/MuJoCo/fMRI, documents Ct_prior regularizer-only
# generation & irregular batch_size=N_obs KL bug, and evaluates via canonical P01/evaluate.py.
# Usage: ./run_P01_uncond_ts_w24.sh [stocks|etth1|energy|sines|mujoco|fmri] [seed] [workdir] [--smoke-synthetic]
DATASET="${1:-stocks}"
SEED="${2:-42}"
WORKDIR="${3:-./.runs/P01_kovae}"
EXTRA_PREP="${4:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${KOVAE_VENV:-./.venvs/kovae/venv}"
REPO_DIR="${KOVAE_REPO:-./.venvs/kovae/repo}"
EPOCHS="${KOVAE_EPOCHS:-600}"
TRACK="${P01_TRACK:-clean_chronological}"
PREP_DIR="${WORKDIR}/data/${DATASET}_w24_${TRACK}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/${DATASET}_${TRACK}_seed${SEED}"

# 1. Prepare canonical ascending P01 split + SHA-256 manifest
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/prepare_data.py" \
  --dataset "${DATASET}" --window-len 24 --track "${TRACK}" --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ] || [ ! -d "${REPO_DIR}" ]; then
  echo "ERROR: KoVAE venv/repo not found at ${VENV_DIR} / ${REPO_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/${DATASET}_${TRACK}_seed${SEED}"

# 2. Train KoVAE cleanly on canonical P01 [0,1] windows (no neptune/tf imports, proper batch_size KL scaling)
"${VENV_DIR}/bin/python" - "${REPO_DIR}" "${PREP_DIR}" "${OUT_DIR}" "${DATASET}" "${SEED}" "${EPOCHS}" <<'PY'
import json, random, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

repo_dir = Path(sys.argv[1]).resolve()
prep_dir = Path(sys.argv[2]).resolve()
out_dir = Path(sys.argv[3]).resolve()
dataset = sys.argv[4]
seed = int(sys.argv[5])
epochs = int(sys.argv[6])

sys.path.insert(0, str(repo_dir))
from models.kovae import KoVAE

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

x_train = np.load(prep_dir / "train.npy").astype(np.float32)  # (N, W, D) in [0, 1]
n_train, seq_len, feat_dim = x_train.shape

# Verified per-dataset capacity (Table 5 reverse-engineering: Energy/MuJoCo require hidden_dim=48, z_dim=24)
# Weights from sine_regular.sh (0.007, 0.005) and stock_regular.sh (0.009, 0.03)
ARCH = {
    "sines":  dict(hidden_dim=20, z_dim=16, w_kl=0.007, w_pred_prior=0.005),
    "stocks": dict(hidden_dim=20, z_dim=16, w_kl=0.009, w_pred_prior=0.030),
    "etth1":  dict(hidden_dim=20, z_dim=16, w_kl=0.009, w_pred_prior=0.030),
    "energy": dict(hidden_dim=48, z_dim=24, w_kl=0.009, w_pred_prior=0.030),
    "mujoco": dict(hidden_dim=48, z_dim=24, w_kl=0.009, w_pred_prior=0.030),
    "fmri":   dict(hidden_dim=48, z_dim=24, w_kl=0.009, w_pred_prior=0.030),
}
cfg = ARCH.get(dataset, ARCH["stocks"])
bs = 64
if n_train < 256:
    epochs = min(epochs, 15)
    bs = min(bs, max(8, n_train // 2))

args = SimpleNamespace(
    inp_dim=feat_dim,
    hidden_dim=cfg["hidden_dim"],
    z_dim=cfg["z_dim"],
    num_layers=3,
    seq_len=seq_len,
    batch_norm=True,
    w_rec=1.0,
    w_kl=cfg["w_kl"],
    w_pred_prior=cfg["w_pred_prior"],
    pinv_solver=False,
    missing_value=0.0,
    device=device,
)

model = KoVAE(args).to(device)
opt = torch.optim.Adam(model.parameters(), lr=7e-4)
loader = DataLoader(
    TensorDataset(torch.from_numpy(x_train)),
    batch_size=min(bs, n_train),
    shuffle=True,
    drop_last=False,
)

# Note: For irregular training, preserve true batch_size = xb.size(0) (NOT flattened N_obs) to prevent 43x-470x KL attenuation!
for _epoch in range(epochs):
    model.train()
    for (xb,) in loader:
        xb = xb.to(device)
        opt.zero_grad()
        x_rec, z_enc, z_enc_prior = model(xb)
        losses = model.loss(xb, x_rec, z_enc, z_enc_prior)
        losses[0].backward()
        opt.step()

# Note: model.sample_data(n) decodes nonlinear GRUCell prior z_out directly (Ct_prior is training regularizer only)
eval_ref_path = prep_dir / "test.npy"
n_gen = len(np.load(eval_ref_path)) if eval_ref_path.exists() else n_train
model.eval()
chunks = []
rem = n_gen
with torch.no_grad():
    while rem > 0:
        cur = min(256, rem)
        s = model.sample_data(cur)
        chunks.append(s.detach().cpu().numpy())
        rem -= cur

syn_01 = np.clip(np.concatenate(chunks, axis=0)[:n_gen], 0.0, 1.0).astype(np.float32)
np.save(out_dir / "syn_windows.npy", syn_01)
torch.save({"model": model.state_dict(), "seed": seed, "epochs": epochs, "cfg": cfg}, out_dir / "checkpoint.pt")
print(f"Saved KoVAE synthetic bank {syn_01.shape} to {out_dir / 'syn_windows.npy'}")
PY

# 3. Emit canonical P01 evaluation receipt
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/evaluate.py" \
  --prepared-dir "${PREP_DIR}" \
  --syn-npy "${OUT_DIR}/syn_windows.npy" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p01_canonical_receipt.json"
