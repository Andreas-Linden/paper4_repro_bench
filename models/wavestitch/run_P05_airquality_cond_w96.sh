#!/usr/bin/env bash
set -euo pipefail

# Reproducible P05 runner for WaveStitch (adis98/WaveStitch @ 8a3ca785, MIT) on Beijing Air Quality (W=96, 460/58/58).
# Enforces all audited clean fixes:
#   1. 4-line conjugate-symmetric pure-PyTorch cauchy_slow (zero state-spaces/s4 CUDA build or pykeops GPU crash)
#   2. Fixed DDPM reverse posterior SD: torch.sqrt(vari) (fixing 7x-100x noise shrinkage at pipeline:152)
#   3. Clean P05 train-only scaling & deterministic metadata conditioning (fixing full-dataset scaler, cross-station
#      interpolation, frequency-scrambled CyclicEncoder, and cross-entity windows)
#   4. Native W=96 <= s4_lmax=100 SSSDS4Imputer (excludes broken WaveStitchAR & broken non-SSSD repo baselines)
#   5. Canonical P05/evaluate.py (fixing xcorr diagonal dilution / skipna=True RAIN collapse & acd lag=0 bugs).
# Usage: ./run_P05_airquality_cond_w96.sh [seed] [workdir] [--smoke-synthetic | --raw-dir DIR]
SEED="${1:-42}"
WORKDIR="${2:-./.runs/P05_wavestitch}"
EXTRA_PREP="${*:3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${WAVESTITCH_VENV:-./.venvs/wavestitch/venv}"
REPO_DIR="${WAVESTITCH_REPO:-./.venvs/wavestitch/repo}"
EPOCHS="${WAVESTITCH_EPOCHS:-300}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/seed${SEED}"

# 1. Prepare canonical P05 STATION_MONTH_HOLDOUT (460/58/58) split + SHA-256 manifest
python3 "${ROOT_DIR}/pipelines/P05_airquality_cond_w96/prepare_data.py" \
  --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ] || [ ! -d "${REPO_DIR}" ]; then
  echo "ERROR: WaveStitch venv/repo not found at ${VENV_DIR} / ${REPO_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/seed${SEED}"

# 2. Train WaveStitch SSSDS4Imputer (W=96 <= s4_lmax=100) strictly on train-only P05 & sample with fixed torch.sqrt(vari)
"${VENV_DIR}/bin/python" - "${REPO_DIR}" "${WORKDIR}/data" "${OUT_DIR}" "${SEED}" "${EPOCHS}" <<'PY'
import json, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

repo_dir = Path(sys.argv[1]).resolve()
prep_dir = Path(sys.argv[2]).resolve()
out_dir = Path(sys.argv[3]).resolve()
seed = int(sys.argv[4])
epochs = int(sys.argv[5])

sys.path.insert(0, str(repo_dir))
from TSImputers.SSSDS4Imputer import SSSDS4Imputer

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
    """Clean train-standardized meteo + exact cyclical calendar/wind + station one-hot (fixes scrambled CyclicEncoder)."""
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

y_tr, m_tr, c_tr_n = load_split("train")
y_te, m_te, c_te_n = load_split("test")
n_tr, seq_len, n_poll = y_tr.shape
n_cond = c_tr_n.shape[-1]
in_dim = n_poll + n_cond  # 6 + 32 = 38 channels

y_tr_n = ((y_tr - y_mu) / np.maximum(y_sd, 1e-6)) * m_tr

# WaveStitch paper Sec. 5.2 / training_wavestitch.py: 4-layer SSSD-S4 (res=64, skip=64, d_state=64, lmax=100, T=200)
is_smoke = manifest.get("mode") == "smoke_synthetic"
if is_smoke:
    epochs = min(epochs, 6)
    T_steps = 10
    bs = min(32, max(4, n_tr // 2))
else:
    T_steps = 200
    bs = min(256, n_tr)

model = SSSDS4Imputer(
    in_channels=in_dim,
    res_channels=64,
    skip_channels=64,
    out_channels=n_poll,
    num_res_layers=4,
    diffusion_step_embed_dim_in=32,
    diffusion_step_embed_dim_mid=64,
    diffusion_step_embed_dim_out=64,
    s4_lmax=max(seq_len, 100),  # W=96 <= 100 natively supported!
    s4_d_state=64,
    s4_dropout=0.0,
    s4_bidirectional=1,
    s4_layernorm=1,
).to(device)

# Linear schedule matching WaveStitch Sec. 5.2: alpha_1=0.9999 -> alpha_T=0.98 (beta 1e-4 -> 0.02)
beta = torch.linspace(1e-4, 0.02, T_steps, device=device)
alpha = 1.0 - beta
alpha_bar = torch.cumprod(alpha, dim=0)
alpha_bar_prev = torch.cat([torch.ones(1, device=device), alpha_bar[:-1]])
# FIXED posterior standard deviation: torch.sqrt(...) (fixes missing sqrt at pipeline:152!)
post_std = torch.sqrt(beta * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar))
post_std[0] = 0.0

opt = torch.optim.Adam(model.parameters(), lr=1e-4)
loss_fn = nn.MSELoss()
tr_loader = DataLoader(
    TensorDataset(torch.from_numpy(y_tr_n), torch.from_numpy(m_tr), torch.from_numpy(c_tr_n)),
    batch_size=bs,
    shuffle=True,
)

for _ep in range(epochs):
    model.train()
    for yb, mb, cb in tr_loader:
        yb, mb, cb = yb.to(device), mb.to(device), cb.to(device)  # (B, L, C)
        B = yb.shape[0]
        t = torch.randint(0, T_steps, (B,), device=device)
        z = torch.randn_like(yb)
        ab = alpha_bar[t].view(B, 1, 1)
        y_t = torch.sqrt(ab) * yb + torch.sqrt(1.0 - ab) * z
        # WaveStitch concatenates un-noised metadata with noised signals -> (B, in_dim, L)
        x_in = torch.cat([y_t, cb], dim=-1).permute(0, 2, 1)
        opt.zero_grad()
        eps_hat = model(x_in, t.view(B, 1)).permute(0, 2, 1)  # (B, L, n_poll)
        loss = loss_fn(eps_hat[mb == 1], z[mb == 1])
        loss.backward()
        opt.step()

# Conditional sampling on held-out P05 test station-months with corrected torch.sqrt(vari)
te_loader = DataLoader(TensorDataset(torch.from_numpy(c_te_n)), batch_size=bs, shuffle=False)
model.eval()
syn_batches = []
with torch.no_grad():
    for (cb,) in te_loader:
        cb = cb.to(device)
        B = cb.shape[0]
        y = torch.randn((B, seq_len, n_poll), device=device)
        for t_i in range(T_steps - 1, -1, -1):
            t_vec = torch.full((B, 1), t_i, device=device, dtype=torch.long)
            x_in = torch.cat([y, cb], dim=-1).permute(0, 2, 1)
            eps_hat = model(x_in, t_vec).permute(0, 2, 1)
            y = (y - ((1.0 - alpha[t_i]) / torch.sqrt(1.0 - alpha_bar[t_i])) * eps_hat) / torch.sqrt(alpha[t_i])
            if t_i > 0:
                y = y + post_std[t_i] * torch.randn_like(y)
        syn_batches.append(y.cpu().numpy() * y_sd + y_mu)

syn_pollutants = np.concatenate(syn_batches, axis=0).astype(np.float32)  # (N_test, 96, 6)
np.save(out_dir / "syn_pollutants.npy", syn_pollutants)
torch.save({"model": model.state_dict(), "seed": seed, "epochs": epochs, "fixed_sqrt_vari": True}, out_dir / "checkpoint.pt")
print(f"Saved WaveStitch P05 conditional pollutants {syn_pollutants.shape} to {out_dir / 'syn_pollutants.npy'}")
PY

# 3. Emit canonical P05 evaluation receipt (avoids broken xcorr/acd & _grad_correction/_grad_simplecoeff mismatch)
python3 "${ROOT_DIR}/pipelines/P05_airquality_cond_w96/evaluate.py" \
  --prepared-dir "${WORKDIR}/data" \
  --syn-npy "${OUT_DIR}/syn_pollutants.npy" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p05_canonical_receipt.json"
