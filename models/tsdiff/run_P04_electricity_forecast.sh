#!/usr/bin/env bash
set -euo pipefail

# Reproducible P04 runner for TSDiff (amazon-science/unconditional-time-series-diffusion @ 3eafeffd, Apache-2.0).
# Supports TWO explicitly separated univariate C=1 tracks on Electricity (electricity_nips, 370 customers x 7 rolling 24h windows):
#   1. strict_168     : context_length=168, prediction_length=24, use_lags=False (C=1; exact 168h lookback parity with CSDI/SSSD/DISB)
#   2. paper_lags_336 : context_length=336, prediction_length=24, use_lags=True  (C=11 = 1,008h effective lookback; Paper Table 1 reference)
# Enforces: pure-PyTorch cauchy_naive (no pykeops), disjoint train/val split (fixing `_, val_gen`), RNG seeding,
# and canonical P04 evaluation (tracking both marginal CRPS and univariate-independent Sum CRPS limitation).
# Usage: ./run_P04_electricity_forecast.sh [strict_168|paper_lags_336] [seed] [workdir] [--smoke-synthetic | --raw-npy PATH]
TRACK="${1:-strict_168}"
SEED="${2:-42}"
WORKDIR="${3:-./.runs/P04_tsdiff}"
EXTRA_PREP="${*:4}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${TSDIFF_VENV:-./.venvs/tsdiff/venv}"
REPO_DIR="${TSDIFF_REPO:-./.venvs/tsdiff/repo}"
MAX_EPOCHS="${TSDIFF_P04_EPOCHS:-200}"
NSAMPLE="${TSDIFF_P04_NSAMPLE:-100}"

if [ "${TRACK}" != "strict_168" ] && [ "${TRACK}" != "paper_lags_336" ]; then
  echo "ERROR: TRACK must be 'strict_168' or 'paper_lags_336' (got '${TRACK}')." >&2
  exit 1
fi

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/${TRACK}_seed${SEED}"

# 1. Prepare canonical P04 Electricity chronological split ([0,5713) train, [5713,5833) val, 7 rolling test starts)
python3 "${ROOT_DIR}/pipelines/P04_electricity_forecast/prepare_data.py" \
  --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ] || [ ! -d "${REPO_DIR}" ]; then
  echo "ERROR: TSDiff venv/repo not found at ${VENV_DIR} / ${REPO_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/${TRACK}_seed${SEED}"

# 2. Train unconditional TSDiff (pure-PyTorch S4 cauchy_naive) strictly on disjoint [0, 5713) & run DDPMGuidance (TSDiff-Q)
"${VENV_DIR}/bin/python" - "${REPO_DIR}" "${WORKDIR}/data" "${OUT_DIR}" "${TRACK}" "${SEED}" "${MAX_EPOCHS}" "${NSAMPLE}" <<'PY'
import json, random, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import pytorch_lightning as pl
from gluonts.dataset.common import ListDataset
from gluonts.dataset.loader import TrainDataLoader
from gluonts.itertools import Cached
from gluonts.torch.batchify import batchify

repo_dir = Path(sys.argv[1]).resolve()
prep_dir = Path(sys.argv[2]).resolve()
out_dir = Path(sys.argv[3]).resolve()
track = sys.argv[4]
seed = int(sys.argv[5])
max_epochs = int(sys.argv[6])
nsample = int(sys.argv[7])

sys.path.insert(0, str(repo_dir / "src"))
import uncond_ts_diff.configs as diffusion_configs
from uncond_ts_diff.model import TSDiff
from uncond_ts_diff.sampler import DDPMGuidance
from uncond_ts_diff.utils import create_transforms, create_splitter, get_lags_for_frequency

pl.seed_everything(seed, workers=True)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# Load canonical P04 splits & reconstruct full chronological (6001, K) series while training strictly on [0, 5713)
manifest = json.loads((prep_dir / "manifest.json").read_text(encoding="utf-8"))
train_series = np.load(prep_dir / "train_series.npy").astype(np.float32)  # (5713, K)
val_windows = np.load(prep_dir / "val_windows.npy").astype(np.float32)    # (5, 192, K)
test_windows = np.load(prep_dir / "test_windows.npy").astype(np.float32)  # (7, 192, K)

history_len, pred_len = 168, 24
val_targets = val_windows[:, history_len:, :].reshape(-1, train_series.shape[1])    # (120, K)
test_targets = test_windows[:, history_len:, :].reshape(-1, train_series.shape[1])  # (168, K)
raw_data = np.concatenate([train_series, val_targets, test_targets], axis=0)        # (6001, K)
total_len, n_customers = raw_data.shape
train_end = int(train_series.shape[0])  # 5713 (strictly disjoint from [5713, 5833) val!)
valid_len = int(val_targets.shape[0])   # 120

if track == "strict_168":
    context_len = 168
    use_lags = False
    lags_seq = [0]
else:
    context_len = 336 if train_end > 1008 else 168
    use_lags = train_end > 1008
    lags_seq = get_lags_for_frequency("H") if use_lags else [0]

is_smoke = manifest.get("mode") == "smoke_synthetic"
if is_smoke:
    max_epochs = min(max_epochs, 2)
    nsample = min(nsample, 5)
    num_batches_per_epoch = 8
    diff_cfg = {**diffusion_configs.diffusion_small_config, "timesteps": 10}
else:
    num_batches_per_epoch = 128
    diff_cfg = dict(diffusion_configs.diffusion_small_config)

start_ts = pd.Timestamp("2014-01-01 00:00:00")
# Disjoint training dataset strictly inside [0, 5713) (fixes bin/train_model.py:163-167 `_, val_gen` leak)
train_ds = ListDataset(
    [{"start": start_ts, "target": train_series[:, k]} for k in range(n_customers)],
    freq="H",
)

model = TSDiff(
    **diff_cfg,
    freq="H",
    use_features=False,
    use_lags=use_lags,
    normalization="mean",
    context_length=context_len,
    prediction_length=pred_len,
    lr=1e-3,
    init_skip=False,
)

transformation = create_transforms(
    num_feat_dynamic_real=0,
    num_feat_static_cat=0,
    num_feat_static_real=0,
    time_features=model.time_features,
    prediction_length=pred_len,
)
transformed_train = transformation.apply(train_ds, is_train=True)
training_splitter = create_splitter(
    past_length=context_len + max(lags_seq),
    future_length=pred_len,
    mode="train",
)
train_loader = TrainDataLoader(
    Cached(transformed_train),
    batch_size=64,
    stack_fn=batchify,
    transform=training_splitter,
    num_batches_per_epoch=num_batches_per_epoch,
)

accelerator = "gpu" if torch.cuda.is_available() else "cpu"
trainer = pl.Trainer(
    accelerator=accelerator,
    devices=1,
    max_epochs=max_epochs,
    enable_progress_bar=False,
    enable_checkpointing=False,
    logger=False,
    gradient_clip_val=0.5,
)
trainer.fit(model, train_dataloaders=train_loader)

# Guidance inference (TSDiff-Q, scale=4 per configs/guidance/guidance_electricity.yaml) across 7 rolling 24h test starts
# Note: DDPMGuidance._reverse_diffusion executes 200 fwd + 100 bwd passes per sample path; independent across 370 customers.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device).eval()
sampler = DDPMGuidance(
    model=model,
    prediction_length=pred_len,
    num_samples=nsample,
    guidance="quantile",
    scale=4.0,
)
predictor = sampler.get_predictor(
    create_splitter(past_length=context_len + max(lags_seq), future_length=pred_len, mode="test"),
    batch_size=max(1, min(64, n_customers)),
    device=device,
)

# 7 rolling test starts covering [5833, 6001) on canonical P04
test_target_starts = [int(s) + history_len for s in manifest["geometry"]["test_start_indices"]]
pred_samples = np.zeros((len(test_target_starts), nsample, pred_len, n_customers), dtype=np.float32)

for w_idx, t_start in enumerate(test_target_starts):
    t_end = t_start + pred_len
    window_ds = ListDataset(
        [{"start": start_ts, "target": raw_data[:t_end, k]} for k in range(n_customers)],
        freq="H",
    )
    transformed_test = transformation.apply(window_ds, is_train=False)
    for k, fcst in enumerate(predictor.predict(transformed_test)):
        pred_samples[w_idx, :, :, k] = np.asarray(fcst.samples, dtype=np.float32)

np.save(out_dir / "pred_samples.npy", pred_samples)
meta = {
    "track": track,
    "mode": manifest.get("mode"),
    "seed": seed,
    "context_length": context_len,
    "use_lags": use_lags,
    "effective_lookback_hours": int(context_len + max(lags_seq)),
    "train_end_idx": int(train_end),
    "shape": list(pred_samples.shape),
    "univariate_caveat": "Independent univariate C=1 sampling across 370 customers; zero cross-customer covariance for Sum CRPS.",
}
(out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
torch.save({"model": model.state_dict(), "meta": meta}, out_dir / "checkpoint.pt")
print(f"Saved TSDiff ({track}) P04 forecasts {pred_samples.shape} to {out_dir / 'pred_samples.npy'}")
PY

# 3. Emit canonical P04 evaluation receipt (CRPS, Sum CRPS, Median MAE, RMSE, persistence baselines, negative-load audit)
python3 "${ROOT_DIR}/pipelines/P04_electricity_forecast/evaluate.py" \
  --prepared-dir "${WORKDIR}/data" \
  --pred-samples "${OUT_DIR}/pred_samples.npy" \
  --run-persistence-baselines \
  --out-json "${OUT_DIR}/p04_canonical_receipt.json"
