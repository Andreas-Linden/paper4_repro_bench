#!/usr/bin/env bash
set -euo pipefail

# Reproducible P04 runner for SSSD^S4 (AI4HealthUOL/SSSD @ 4d3b7a51, MIT) on Electricity (168 -> 24, K=370, 7 rolling starts).
# Enforces: 2-line conjugate-symmetric pure-PyTorch cauchy_slow (zero legacy THC CUDA extension), fixed util.py:189-192
# D_1 observed-entry scaling, strict [0, 5713) train-only scaling, documented 10x37 consecutive channel chunking
# (K=370 > SSSD's ~100-channel ceiling; explicitly logs cross-chunk independence limitation on Sum CRPS), and S=100 draws.
# Usage: ./run_P04_electricity_forecast.sh [seed] [workdir] [--smoke-synthetic | --raw-npy PATH]
SEED="${1:-42}"
WORKDIR="${2:-./.runs/P04_sssd}"
EXTRA_PREP="${*:3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${SSSD_VENV:-./.venvs/sssd/venv}"
REPO_DIR="${SSSD_REPO:-./.venvs/sssd/repo}"
N_ITERS="${SSSD_P04_ITERS:-20000}"
NSAMPLE="${SSSD_P04_NSAMPLE:-100}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/seed${SEED}"

# 1. Prepare canonical P04 Electricity split ([0,5713) fit, [5713,5833) val, 7 rolling test starts)
python3 "${ROOT_DIR}/pipelines/P04_electricity_forecast/prepare_data.py" \
  --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ] || [ ! -d "${REPO_DIR}" ]; then
  echo "ERROR: SSSD venv/repo not found at ${VENV_DIR} / ${REPO_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/seed${SEED}"

# 2. Train 10x37 chunked SSSDS4Imputer (fixed D_1 loss + conjugate-symmetric pure-PyTorch S4) & sample 7 rolling windows
"${VENV_DIR}/bin/python" - "${REPO_DIR}" "${WORKDIR}/data" "${OUT_DIR}" "${SEED}" "${N_ITERS}" "${NSAMPLE}" <<'PY'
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
nsample = int(sys.argv[6])

sys.path.insert(0, str(repo_dir / "src"))
from imputers.SSSDS4Imputer import SSSDS4Imputer

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load canonical P04 arrays & strict [0, 5713) train-only scaler_stats.json
manifest = json.loads((prep_dir / "manifest.json").read_text(encoding="utf-8"))
scaler_stats = json.loads((prep_dir / "scaler_stats.json").read_text(encoding="utf-8"))
train_series = np.load(prep_dir / "train_series.npy").astype(np.float32)  # (5713, K)
test_windows = np.load(prep_dir / "test_windows.npy").astype(np.float32)  # (7, 192, K)

train_end, n_channels = train_series.shape
history_len, pred_len = 168, 24
seq_len = history_len + pred_len

mean_data = np.asarray(scaler_stats["mean"], dtype=np.float32)[None, :]
std_data = np.asarray(scaler_stats["std"], dtype=np.float32)[None, :]
std_data = np.where(std_data < 1e-6, 1.0, std_data)

norm_train = (train_series - mean_data) / std_data
norm_test = (test_windows - mean_data[None, :, :]) / std_data[None, :, :]

# Documented 10x37 consecutive channel split when K == 370 (docs/instructions/Electricity/README.md:28)
chunk_size = 37 if n_channels % 37 == 0 else min(37, n_channels)
n_chunks = (n_channels + chunk_size - 1) // chunk_size

# Linear diffusion schedule (config_SSSDS4.json: T=200, beta_0=0.0001, beta_T=0.02)
is_smoke = manifest.get("mode") == "smoke_synthetic"
if is_smoke:
    T_steps = 10
    n_iters = min(n_iters, 20)
    nsample = min(nsample, 4)
    num_res_layers, res_ch, skip_ch = 2, 32, 32
    train_starts = np.arange(0, max(1, train_end - seq_len + 1), 24)
else:
    T_steps = 200
    num_res_layers, res_ch, skip_ch = 36, 256, 256
    train_starts = np.arange(0, max(1, train_end - seq_len + 1), 1)

beta = torch.linspace(1e-4, 0.02, T_steps, device=device)
alpha = 1.0 - beta
alpha_bar = torch.cumprod(alpha, dim=0)
alpha_bar_prev = torch.cat([torch.ones(1, device=device), alpha_bar[:-1]])
sigma = torch.sqrt(beta * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar))
sigma[0] = 0.0

n_test_windows = norm_test.shape[0]
pred_samples = np.zeros((n_test_windows, nsample, pred_len, n_channels), dtype=np.float32)

# Deterministic forecasting mask: 1 on [0:168] context, 0 on [168:192] target
base_mask = np.ones((seq_len,), dtype=np.float32)
base_mask[history_len:] = 0.0

for c_idx in range(n_chunks):
    c0 = c_idx * chunk_size
    c1 = min(n_channels, c0 + chunk_size)
    c_dim = c1 - c0

    train_wins = np.stack([norm_train[s : s + seq_len, c0:c1].T for s in train_starts], axis=0)  # (N, C, L)
    loader = DataLoader(TensorDataset(torch.from_numpy(train_wins)), batch_size=min(32, len(train_wins)), shuffle=True)

    model = SSSDS4Imputer(
        in_channels=c_dim,
        res_channels=res_ch,
        skip_channels=skip_ch,
        out_channels=c_dim,
        num_res_layers=num_res_layers,
        diffusion_step_embed_dim_in=128,
        diffusion_step_embed_dim_mid=512,
        diffusion_step_embed_dim_out=512,
        s4_lmax=seq_len,
        s4_d_state=64,
        s4_dropout=0.0,
        s4_bidirectional=1,
        s4_layernorm=1,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)
    loss_fn = nn.MSELoss()

    mask_c = torch.from_numpy(base_mask).to(device).view(1, 1, seq_len).expand(1, c_dim, seq_len)
    model.train()
    step = 0
    while step < n_iters:
        for (xb,) in loader:
            xb = xb.to(device)  # (B, C, L)
            B = xb.shape[0]
            m = mask_c.expand(B, -1, -1)
            t = torch.randint(0, T_steps, (B, 1, 1), device=device)
            z = torch.randn_like(xb)
            # Fixed D_1 observed-entry preservation (fixes util.py:189-192 sqrt(a_bar)+sqrt(1-a_bar) bug!)
            a_bar_t = alpha_bar[t]
            x_t = xb * m + (torch.sqrt(a_bar_t) * xb + torch.sqrt(1.0 - a_bar_t) * z) * (1.0 - m)
            cond = xb * m
            opt.zero_grad()
            eps_hat = model((x_t, cond, m, t.view(B, 1)))
            loss = loss_fn(eps_hat[m == 0], z[m == 0])
            loss.backward()
            opt.step()
            step += 1
            if step >= n_iters:
                break

    # Multi-sample DDPM forecasting across all 7 canonical rolling test windows
    model.eval()
    with torch.no_grad():
        for w_i in range(n_test_windows):
            cond_np = norm_test[w_i, :, c0:c1].T  # (C, 192)
            cond = torch.from_numpy(cond_np).to(device).unsqueeze(0).expand(nsample, -1, -1)
            m = mask_c.expand(nsample, -1, -1)
            cond_masked = cond * m
            x = torch.randn((nsample, c_dim, seq_len), device=device)
            for t_i in range(T_steps - 1, -1, -1):
                x = x * (1.0 - m) + cond_masked
                t_vec = torch.full((nsample, 1), t_i, device=device, dtype=torch.long)
                eps_hat = model((x, cond_masked, m, t_vec))
                x = (x - (beta[t_i] / torch.sqrt(1.0 - alpha_bar[t_i])) * eps_hat) / torch.sqrt(alpha[t_i])
                if t_i > 0:
                    x = x + sigma[t_i] * torch.randn_like(x)
            # Extract horizon [168:192] and unnormalize strictly with [0, 5713) train stats
            pred_norm = x[:, :, history_len:].permute(0, 2, 1).cpu().numpy()  # (S, 24, C)
            pred_samples[w_i, :, :, c0:c1] = pred_norm * std_data[:, c0:c1] + mean_data[:, c0:c1]

np.save(out_dir / "pred_samples.npy", pred_samples)
meta = {
    "seed": seed,
    "mode": manifest.get("mode"),
    "train_scaler_end_idx": int(train_end),
    "n_chunks": n_chunks,
    "chunk_size": chunk_size,
    "shape": list(pred_samples.shape),
    "cross_chunk_caveat": "10x37 channel chunks are modeled independently; cross-chunk covariance is unmodeled for Sum CRPS.",
}
(out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print(f"Saved SSSD^S4 ({n_chunks}x{chunk_size}) P04 forecasts {pred_samples.shape} to {out_dir / 'pred_samples.npy'}")
PY

# 3. Emit canonical P04 evaluation receipt (CRPS, Sum CRPS, Median MAE, RMSE, persistence baselines, negative-load audit)
python3 "${ROOT_DIR}/pipelines/P04_electricity_forecast/evaluate.py" \
  --prepared-dir "${WORKDIR}/data" \
  --pred-samples "${OUT_DIR}/pred_samples.npy" \
  --run-persistence-baselines \
  --out-json "${OUT_DIR}/p04_canonical_receipt.json"
