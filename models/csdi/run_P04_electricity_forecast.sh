#!/usr/bin/env bash
set -euo pipefail

# Reproducible P04 runner for CSDI (ermongroup/CSDI @ 7f24a436, MIT) on Electricity (168 -> 24, K=370, 7 rolling starts).
# Fixes: strict train-only scaling on [0, 5713) (eliminating [5713, 5833) val-period scaler leak & Drive pkl opacity),
# max_seq_len >= 370, feature_id/target_dim restore in evaluate(), saving best_valid_loss checkpoint, and full RNG seeding.
# Usage: ./run_P04_electricity_forecast.sh [seed] [workdir] [--smoke-synthetic | --raw-npy PATH]
SEED="${1:-42}"
WORKDIR="${2:-./.runs/P04_csdi}"
EXTRA_PREP="${*:3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${CSDI_VENV:-./.venvs/csdi/venv}"
REPO_DIR="${CSDI_REPO:-./.venvs/csdi/repo}"
EPOCHS="${CSDI_P04_EPOCHS:-200}"
NSAMPLE="${CSDI_P04_NSAMPLE:-100}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/seed${SEED}"

# 1. Prepare canonical P04 split (strict [0,5713) fit, [5713,5833) val, 7 rolling 24h test starts) + SHA-256 manifest
python3 "${ROOT_DIR}/pipelines/P04_electricity_forecast/prepare_data.py" \
  --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ] || [ ! -d "${REPO_DIR}" ]; then
  echo "ERROR: CSDI venv/repo not found at ${VENV_DIR} / ${REPO_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/seed${SEED}"

# 2. Train CSDI_Forecasting on P04 with strict [0, 5713) train-only scaler, best_valid_loss checkpointing, and seeded sampling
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
from main_model import CSDI_Forecasting
from utils import train as csdi_train

# Full RNG seeding (fixes exe_forecasting.py:16 unused --seed)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load canonical P04 arrays & strict [0, 5713) train-only scaler_stats.json (zero val [5713, 5833) leakage)
manifest = json.loads((prep_dir / "manifest.json").read_text(encoding="utf-8"))
scaler_stats = json.loads((prep_dir / "scaler_stats.json").read_text(encoding="utf-8"))
train_series = np.load(prep_dir / "train_series.npy").astype(np.float32)  # (5713, K)
val_windows = np.load(prep_dir / "val_windows.npy").astype(np.float32)    # (5, 192, K)
test_windows = np.load(prep_dir / "test_windows.npy").astype(np.float32)  # (7, 192, K)

train_end, target_dim = train_series.shape
history_len, pred_len = 168, 24
seq_len = history_len + pred_len

mean_data = np.asarray(scaler_stats["mean"], dtype=np.float32)[None, :]  # (1, K)
std_data = np.asarray(scaler_stats["std"], dtype=np.float32)[None, :]    # (1, K)
std_data = np.where(std_data < 1e-6, 1.0, std_data)

norm_train = (train_series - mean_data) / std_data
norm_val = (val_windows - mean_data[None, :, :]) / std_data[None, :, :]
norm_test = (test_windows - mean_data[None, :, :]) / std_data[None, :, :]

class P04TrainDataset(Dataset):
    def __init__(self, series_norm, indices):
        self.series = series_norm
        self.indices = indices
        self.obs_mask = np.ones((seq_len, target_dim), dtype=np.float32)
        self.gt_mask = self.obs_mask.copy()
        self.gt_mask[history_len:, :] = 0.0
        self.tp = np.arange(seq_len, dtype=np.float32)
        self.fid = np.arange(target_dim, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        s = int(self.indices[idx])
        return {
            "observed_data": self.series[s : s + seq_len],
            "observed_mask": self.obs_mask,
            "gt_mask": self.gt_mask,
            "timepoints": self.tp,
            "feature_id": self.fid,
        }

class P04WindowDataset(Dataset):
    def __init__(self, windows_norm):
        self.windows = windows_norm
        self.obs_mask = np.ones((seq_len, target_dim), dtype=np.float32)
        self.gt_mask = self.obs_mask.copy()
        self.gt_mask[history_len:, :] = 0.0
        self.tp = np.arange(seq_len, dtype=np.float32)
        self.fid = np.arange(target_dim, dtype=np.int64)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        return {
            "observed_data": self.windows[idx],
            "observed_mask": self.obs_mask,
            "gt_mask": self.gt_mask,
            "timepoints": self.tp,
            "feature_id": self.fid,
        }

is_smoke = manifest.get("mode") == "smoke_synthetic"
if is_smoke:
    epochs = min(epochs, 4)
    nsample = min(nsample, 5)
    n_diff_steps = 10
    is_linear = False
    train_idx = np.arange(0, max(1, train_end - seq_len + 1), 24)
else:
    n_diff_steps = 50
    is_linear = True
    train_idx = np.arange(0, max(1, train_end - seq_len + 1), 1)

train_loader = DataLoader(P04TrainDataset(norm_train, train_idx), batch_size=min(8, len(train_idx)), shuffle=True)
val_loader = DataLoader(P04WindowDataset(norm_val), batch_size=min(8, len(norm_val)), shuffle=False)
test_loader = DataLoader(P04WindowDataset(norm_test), batch_size=1, shuffle=False)

config = {
    "train": {
        "epochs": epochs,
        "batch_size": min(8, len(train_idx)),
        "lr": 1.0e-3,
        "itr_per_epoch": 1.0e8,
        "valid_epoch_interval": max(1, min(20, epochs // 2)),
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
        "is_linear": is_linear,
    },
    "model": {
        "is_unconditional": 0,
        "timeemb": 128,
        "featureemb": 16,
        "target_strategy": "test",
        "num_sample_features": min(64, target_dim),
    },
}

model = CSDI_Forecasting(config, device, target_dim).to(device)
csdi_train(model, config["train"], train_loader, valid_loader=val_loader, foldername=str(out_dir))

# Load best validation checkpoint (saved by patched utils.py:64-74), fallback to final model.pth
best_ckpt = out_dir / "best_model.pth"
final_ckpt = out_dir / "model.pth"
ckpt = best_ckpt if best_ckpt.exists() else final_ckpt
if ckpt.exists():
    model.load_state_dict(torch.load(ckpt, map_location=device))

# Restore target_dim explicitly (guarding main_model.py:324/413 bug) and sample 7 rolling 24h windows
model.target_dim = target_dim
model.eval()
all_forecasts = []
with torch.no_grad():
    for batch in test_loader:
        samples, *_ = model.evaluate(batch, nsample)  # (B, nsample, K, L)
        samples = samples.permute(0, 1, 3, 2).cpu().numpy()  # (B, nsample, L, K)
        # Unnormalize strictly using [0, 5713) train-only statistics and slice forecast horizon [168:192]
        phys = samples[:, :, history_len:, :] * std_data[None, None, :, :] + mean_data[None, None, :, :]
        all_forecasts.append(phys)

pred_samples = np.concatenate(all_forecasts, axis=0).astype(np.float32)  # (7, nsample, 24, K)
np.save(out_dir / "pred_samples.npy", pred_samples)
meta = {
    "seed": seed,
    "mode": manifest.get("mode"),
    "train_scaler_end_idx": int(train_end),
    "shape": list(pred_samples.shape),
    "best_ckpt_used": best_ckpt.exists(),
}
(out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print(f"Saved CSDI P04 forecasts {pred_samples.shape} to {out_dir / 'pred_samples.npy'}")
PY

# 3. Emit canonical P04 evaluation receipt (CRPS, Sum CRPS, Median MAE, RMSE, persistence baselines, negative-load audit)
python3 "${ROOT_DIR}/pipelines/P04_electricity_forecast/evaluate.py" \
  --prepared-dir "${WORKDIR}/data" \
  --pred-samples "${OUT_DIR}/pred_samples.npy" \
  --run-persistence-baselines \
  --out-json "${OUT_DIR}/p04_canonical_receipt.json"
