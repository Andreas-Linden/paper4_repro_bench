#!/usr/bin/env bash
set -euo pipefail

# Reproducible P05 runner for SSSD^S4 (AI4HealthUOL/SSSD @ 4d3b7a51, MIT) on Beijing Air Quality (W=96, 460/58/58).
# Direct unchunked SSSDS4Imputer run (total channels < 100 ceiling) using 2-line conjugate-symmetric pure-PyTorch
# cauchy_slow, fixed util.py:189-192 D_1 scaling, metadata mask=1 / target pollutants mask=0, and canonical P05/evaluate.py.
# Usage: ./run_P05_airquality_cond_w96.sh [seed] [workdir] [--smoke-synthetic | --raw-dir DIR]
SEED="${1:-42}"
WORKDIR="${2:-./.runs/P05_sssd}"
EXTRA_PREP="${*:3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${SSSD_VENV:-./.venvs/sssd/venv}"
REPO_DIR="${SSSD_REPO:-./.venvs/sssd/repo}"
N_ITERS="${SSSD_P05_ITERS:-20000}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/seed${SEED}"

# 1. Prepare canonical P05 STATION_MONTH_HOLDOUT (460/58/58) split + SHA-256 manifest
python3 "${ROOT_DIR}/pipelines/P05_airquality_cond_w96/prepare_data.py" \
  --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ] || [ ! -d "${REPO_DIR}" ]; then
  echo "ERROR: SSSD venv/repo not found at ${VENV_DIR} / ${REPO_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/seed${SEED}"

# 2. Direct unchunked SSSDS4Imputer training & conditional sampling on P05 W=96
"${VENV_DIR}/bin/python" - "${REPO_DIR}" "${WORKDIR}/data" "${OUT_DIR}" "${SEED}" "${N_ITERS}" <<'PY'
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
n_iters = int(sys.argv[5])

sys.path.insert(0, str(repo_dir / "src"))
from imputers.SSSDS4Imputer import SSSDS4Imputer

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
y_te, m_te, c_te = load_split("test")
n_tr, seq_len, n_poll = y_tr.shape
n_cond = c_tr.shape[-1]
total_ch = n_poll + n_cond  # 6 + 32 = 38 channels (< 100 SSSD unchunked ceiling)

# Pack into (N, C, L) tensors; cond_mask=1 on metadata channels, 0 on target pollutants; loss on observed pollutants only
x_tr = np.concatenate([((y_tr - y_mu) / np.maximum(y_sd, 1e-6)) * m_tr, c_tr], axis=-1).transpose(0, 2, 1)
loss_m_tr = np.concatenate([m_tr, np.zeros_like(c_tr, dtype=np.float32)], axis=-1).transpose(0, 2, 1)
cond_m_tr = np.concatenate([np.zeros_like(m_tr, dtype=np.float32), np.ones_like(c_tr, dtype=np.float32)], axis=-1).transpose(0, 2, 1)

is_smoke = manifest.get("mode") == "smoke_synthetic"
if is_smoke:
    T_steps = 10
    n_iters = min(n_iters, 25)
    num_res_layers, res_ch, skip_ch = 2, 32, 32
else:
    T_steps = 200
    num_res_layers, res_ch, skip_ch = 36, 256, 256

beta = torch.linspace(1e-4, 0.02, T_steps, device=device)
alpha = 1.0 - beta
alpha_bar = torch.cumprod(alpha, dim=0)
alpha_bar_prev = torch.cat([torch.ones(1, device=device), alpha_bar[:-1]])
sigma = torch.sqrt(beta * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar))
sigma[0] = 0.0

model = SSSDS4Imputer(
    in_channels=total_ch,
    res_channels=res_ch,
    skip_channels=skip_ch,
    out_channels=total_ch,
    num_res_layers=num_res_layers,
    diffusion_step_embed_dim_in=128,
    diffusion_step_embed_dim_mid=512,
    diffusion_step_embed_dim_out=512,
    s4_lmax=max(seq_len, 100),
    s4_d_state=64,
    s4_dropout=0.0,
    s4_bidirectional=1,
    s4_layernorm=1,
).to(device)

opt = torch.optim.Adam(model.parameters(), lr=2e-4)
loss_fn = nn.MSELoss()
bs = min(32, max(4, n_tr // 2))
loader = DataLoader(
    TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(cond_m_tr), torch.from_numpy(loss_m_tr)),
    batch_size=bs,
    shuffle=True,
)

model.train()
step = 0
while step < n_iters:
    for xb, cm, lm in loader:
        xb, cm, lm = xb.to(device), cm.to(device), lm.to(device)
        B = xb.shape[0]
        t = torch.randint(0, T_steps, (B, 1, 1), device=device)
        z = torch.randn_like(xb)
        a_bar_t = alpha_bar[t]
        # Fixed D_1 scaling (fixes util.py:189-192 sqrt(a_bar)+sqrt(1-a_bar) corruption)
        x_t = xb * cm + (torch.sqrt(a_bar_t) * xb + torch.sqrt(1.0 - a_bar_t) * z) * (1.0 - cm)
        cond = xb * cm
        opt.zero_grad()
        eps_hat = model((x_t, cond, cm, t.view(B, 1)))
        loss = loss_fn(eps_hat[lm == 1], z[lm == 1])
        loss.backward()
        opt.step()
        step += 1
        if step >= n_iters:
            break

# Conditional generation on held-out P05 test station-months
x_te_cond = np.concatenate([np.zeros_like(y_te, dtype=np.float32), c_te], axis=-1).transpose(0, 2, 1)
cm_te = np.concatenate([np.zeros_like(y_te, dtype=np.float32), np.ones_like(c_te, dtype=np.float32)], axis=-1).transpose(0, 2, 1)
te_loader = DataLoader(TensorDataset(torch.from_numpy(x_te_cond), torch.from_numpy(cm_te)), batch_size=bs, shuffle=False)

model.eval()
syn_batches = []
with torch.no_grad():
    for cond_b, cm_b in te_loader:
        cond_b, cm_b = cond_b.to(device), cm_b.to(device)
        B = cond_b.shape[0]
        x = torch.randn((B, total_ch, seq_len), device=device)
        for t_i in range(T_steps - 1, -1, -1):
            x = x * (1.0 - cm_b) + cond_b
            t_vec = torch.full((B, 1), t_i, device=device, dtype=torch.long)
            eps_hat = model((x, cond_b, cm_b, t_vec))
            x = (x - (beta[t_i] / torch.sqrt(1.0 - alpha_bar[t_i])) * eps_hat) / torch.sqrt(alpha[t_i])
            if t_i > 0:
                x = x + sigma[t_i] * torch.randn_like(x)
        poll_norm = x[:, :n_poll, :].permute(0, 2, 1).cpu().numpy()  # (B, 96, 6)
        syn_batches.append(poll_norm * y_sd + y_mu)

syn_pollutants = np.concatenate(syn_batches, axis=0).astype(np.float32)
np.save(out_dir / "syn_pollutants.npy", syn_pollutants)
torch.save({"model": model.state_dict(), "seed": seed, "steps": step}, out_dir / "checkpoint.pt")
print(f"Saved SSSD^S4 P05 conditional pollutants {syn_pollutants.shape} to {out_dir / 'syn_pollutants.npy'}")
PY

# 3. Emit canonical P05 evaluation receipt
python3 "${ROOT_DIR}/pipelines/P05_airquality_cond_w96/evaluate.py" \
  --prepared-dir "${WORKDIR}/data" \
  --syn-npy "${OUT_DIR}/syn_pollutants.npy" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p05_canonical_receipt.json"
