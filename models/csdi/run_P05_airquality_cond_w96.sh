#!/usr/bin/env bash
set -euo pipefail

# Reproducible P05 runner for CSDI (ermongroup/CSDI @ 7f24a436, MIT) on Beijing Air Quality (W=96, STATION_MONTH_HOLDOUT 460/58/58).
# Fixes: strictly train-only scaling (eliminating download.py:26-39 validation-month scaler leak), exact 2D Transformer
# (is_linear=False), best_valid_loss checkpointing, full RNG seeding, and canonical P05 masked-missing evaluation.
# Usage: ./run_P05_airquality_cond_w96.sh [seed] [workdir] [--smoke-synthetic | --raw-dir DIR]
SEED="${1:-42}"
WORKDIR="${2:-./.runs/P05_csdi}"
EXTRA_PREP="${*:3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${CSDI_VENV:-./.venvs/csdi/venv}"
REPO_DIR="${CSDI_REPO:-./.venvs/csdi/repo}"
EPOCHS="${CSDI_P05_EPOCHS:-200}"
NSAMPLE="${CSDI_P05_NSAMPLE:-20}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/seed${SEED}"

# 1. Prepare canonical P05 STATION_MONTH_HOLDOUT (460/58/58) split + SHA-256 manifest (train-only scalers & masks)
python3 "${ROOT_DIR}/pipelines/P05_airquality_cond_w96/prepare_data.py" \
  --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ] || [ ! -d "${REPO_DIR}" ]; then
  echo "ERROR: CSDI venv/repo not found at ${VENV_DIR} / ${REPO_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/seed${SEED}"

# 2. Train CSDI_base on P05 W=96 conditional synthesis (covariates observed mask=1, target pollutants mask=0)
"${VENV_DIR}/bin/python" - "${REPO_DIR}" "${WORKDIR}/data" "${OUT_DIR}" "${SEED}" "${EPOCHS}" "${NSAMPLE}" <<'PY'
import json, random, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

repo_dir = Path(sys.argv[1]).resolve()
prep_dir = Path(sys.argv[2]).resolve()
out_dir = Path(sys.argv[3]).resolve()
seed = int(sys.argv[4])
epochs = int(sys.argv[5])
nsample = int(sys.argv[6])

sys.path.insert(0, str(repo_dir))
from main_model import CSDI_base
from utils import train as csdi_train

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load canonical P05 outputs ({split}_{x,mask,meta}.npy, scaler_stats.json, manifest.json)
manifest = json.loads((prep_dir / "manifest.json").read_text(encoding="utf-8"))
scaler_stats = json.loads((prep_dir / "scaler_stats.json").read_text(encoding="utf-8"))
target_cols = manifest["schema"]["target_channels"]
meteo_cols = manifest["schema"]["continuous_meteo"]
n_stations = len(manifest["schema"]["station_vocab"])

y_mu = np.array([scaler_stats["targets"][c]["mean"] for c in target_cols], dtype=np.float32)[None, None, :]
y_sd = np.array([scaler_stats["targets"][c]["std"] for c in target_cols], dtype=np.float32)[None, None, :]
m_mu = np.array([scaler_stats["meteo"][c]["mean"] for c in meteo_cols], dtype=np.float32)[None, None, :]
m_sd = np.array([scaler_stats["meteo"][c]["std"] for c in meteo_cols], dtype=np.float32)[None, None, :]

def encode_p05_cond(meta: np.ndarray) -> np.ndarray:
    """Encode (N, 96, 16) P05 metadata deterministically using strictly train-only continuous scalers + cyclic/one-hot."""
    cont = (meta[:, :, 0:5] - m_mu) / np.maximum(m_sd, 1e-6)
    obs_flags = meta[:, :, 11:16]
    st_idx = np.clip(np.round(meta[:, :, 5]).astype(np.int64), 0, max(n_stations - 1, 0))
    st_oh = np.eye(n_stations, dtype=np.float32)[st_idx]
    wd_idx = np.clip(np.round(meta[:, :, 6]).astype(np.int64), 0, 16)
    wd_unk = (wd_idx == 16).astype(np.float32)[..., None]
    wd_ang = 2.0 * np.pi * (wd_idx % 16) / 16.0
    wd_sin = np.where(wd_idx == 16, 0.0, np.sin(wd_ang)).astype(np.float32)[..., None]
    wd_cos = np.where(wd_idx == 16, 0.0, np.cos(wd_ang)).astype(np.float32)[..., None]
    yr_scaled = ((meta[:, :, 7:8] - 2015.0) / 2.0).astype(np.float32)
    mo_ang = 2.0 * np.pi * (meta[:, :, 8:9] - 1.0) / 12.0
    dy_ang = 2.0 * np.pi * (meta[:, :, 9:10] - 1.0) / 31.0
    hr_ang = 2.0 * np.pi * meta[:, :, 10:11] / 24.0
    cyc = np.concatenate(
        [np.sin(mo_ang), np.cos(mo_ang), np.sin(dy_ang), np.cos(dy_ang), np.sin(hr_ang), np.cos(hr_ang)],
        axis=-1,
    ).astype(np.float32)
    return np.concatenate([cont, obs_flags, yr_scaled, cyc, wd_sin, wd_cos, wd_unk, st_oh], axis=-1).astype(np.float32)

def load_split(split: str):
    y = np.load(prep_dir / f"{split}_x.npy").astype(np.float32)
    m = np.load(prep_dir / f"{split}_mask.npy").astype(np.float32)
    meta = np.load(prep_dir / f"{split}_meta.npy").astype(np.float32)
    return y, m, encode_p05_cond(meta)

y_tr, m_tr, c_tr = load_split("train")
y_va, m_va, c_va = load_split("val")
y_te, m_te, c_te = load_split("test")
n_tr, seq_len, n_poll = y_tr.shape
n_cond = c_tr.shape[-1]
total_dim = n_poll + n_cond

def pack(y, m, c):
    yn = ((y - y_mu) / np.maximum(y_sd, 1e-6)) * m
    obs = np.concatenate([yn, c], axis=-1)
    obs_mask = np.concatenate([m, np.ones_like(c, dtype=np.float32)], axis=-1)
    # Condition strictly on metadata channels; generate target pollutants
    gt_mask = np.concatenate([np.zeros_like(m, dtype=np.float32), np.ones_like(c, dtype=np.float32)], axis=-1)
    return obs, obs_mask, gt_mask

class P05CSDIDataset(Dataset):
    def __init__(self, y, m, c):
        self.obs, self.obs_mask, self.gt_mask = pack(y, m, c)

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, idx):
        return {
            "observed_data": self.obs[idx],
            "observed_mask": self.obs_mask[idx],
            "gt_mask": self.gt_mask[idx],
            "timepoints": np.arange(seq_len, dtype=np.float32),
        }

class CSDI_P05(CSDI_base):
    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float().permute(0, 2, 1)
        observed_mask = batch["observed_mask"].to(self.device).float().permute(0, 2, 1)
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float().permute(0, 2, 1)
        cut_length = torch.zeros(len(observed_data), dtype=torch.long, device=self.device)
        for_pattern_mask = observed_mask
        return observed_data, observed_mask, observed_tp, gt_mask, for_pattern_mask, cut_length

    def forward(self, batch, is_train=1):
        observed_data, observed_mask, observed_tp, gt_mask, _, _ = self.process_data(batch)
        # Train directly to synthesize target pollutants conditioned on observed metadata (gt_mask)
        cond_mask = gt_mask
        side_info = self.get_side_info(observed_tp, cond_mask)
        loss_func = self.calc_loss if is_train == 1 else self.calc_loss_valid
        return loss_func(observed_data, cond_mask, observed_mask, side_info, is_train)

is_smoke = manifest.get("mode") == "smoke_synthetic"
if is_smoke:
    epochs = min(epochs, 5)
    nsample = min(nsample, 4)
    n_diff_steps = 10
else:
    n_diff_steps = 50

bs = min(16, max(4, n_tr // 2))
tr_loader = DataLoader(P05CSDIDataset(y_tr, m_tr, c_tr), batch_size=bs, shuffle=True)
va_loader = DataLoader(P05CSDIDataset(y_va, m_va, c_va), batch_size=bs, shuffle=False)
te_loader = DataLoader(P05CSDIDataset(y_te, m_te, c_te), batch_size=bs, shuffle=False)

config = {
    "train": {
        "epochs": epochs,
        "batch_size": bs,
        "lr": 1.0e-3,
        "itr_per_epoch": 1.0e8,
        "valid_epoch_interval": max(1, min(10, epochs // 2)),
    },
    "diffusion": {
        "layers": 4,
        "channels": 64,
        "nheads": 8,
        "diffusion_embedding_dim": 128,
        "beta_start": 0.0001,
        "beta_end": 0.5,
        "num_steps": n_diff_steps,
        "schedule": "quad",
        "is_linear": False,
    },
    "model": {
        "is_unconditional": 0,
        "timeemb": 128,
        "featureemb": 16,
        "target_strategy": "test",
    },
}

model = CSDI_P05(target_dim=total_dim, config=config, device=device).to(device)
csdi_train(model, config["train"], tr_loader, valid_loader=va_loader, foldername=str(out_dir))

best_ckpt = out_dir / "best_model.pth"
final_ckpt = out_dir / "model.pth"
ckpt = best_ckpt if best_ckpt.exists() else final_ckpt
if ckpt.exists():
    model.load_state_dict(torch.load(ckpt, map_location=device))

model.eval()
syn_batches = []
with torch.no_grad():
    for batch in te_loader:
        samples, *_ = model.evaluate(batch, nsample)  # (B, nsample, K, L)
        # Take first stochastic draw for distributional conditional synthesis (preserve full spread, no median collapse)
        draw = samples[:, 0, :n_poll, :].permute(0, 2, 1).cpu().numpy()  # (B, L, n_poll)
        phys = draw * y_sd + y_mu
        syn_batches.append(phys)

syn_pollutants = np.concatenate(syn_batches, axis=0).astype(np.float32)  # (N_test, 96, 6)
np.save(out_dir / "syn_pollutants.npy", syn_pollutants)
print(f"Saved CSDI P05 conditional pollutants {syn_pollutants.shape} to {out_dir / 'syn_pollutants.npy'}")
PY

# 3. Emit canonical P05 evaluation receipt (observed-only fidelity, leak-free proxy FTSD/J-FTSD, TSTR, physical guards)
python3 "${ROOT_DIR}/pipelines/P05_airquality_cond_w96/evaluate.py" \
  --prepared-dir "${WORKDIR}/data" \
  --syn-npy "${OUT_DIR}/syn_pollutants.npy" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p05_canonical_receipt.json"
