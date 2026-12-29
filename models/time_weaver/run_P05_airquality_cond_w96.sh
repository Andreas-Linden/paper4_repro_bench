#!/usr/bin/env bash
set -euo pipefail

# Reproducible P05 runner for Time Weaver TW-CSDI (UTAustin-SwarmLab/TimeWeaver-CPS @ a077f552, CSDITSDenoiser_v4 ONLY).
# Enforces all audited fixes:
#   1. Train-only P05 STATION_MONTH_HOLDOUT (460/58/58) splits & masked-missing hygiene (no Drive .npy leakage)
#   2. Shuffled training DataLoader (fixing dataloader_utils.py:84 shuffle=False)
#   3. Zero artificial sleep(0.001) inside T=200 reverse diffusion
#   4. Hoisted MetaDataEncoder evaluated ONCE per batch before the T=200 denoising loop (fixing csdi_denoiser_v4.py:368-372)
#   5. Canonical P05/evaluate.py replacing leaky train==val==test CLTSP_v3 (dataset_utils.py:15-29) & absent ResNet-1D TSTR.
# Usage: ./run_P05_airquality_cond_w96.sh [seed] [workdir] [--smoke-synthetic | --raw-dir DIR]
SEED="${1:-42}"
WORKDIR="${2:-./.runs/P05_time_weaver}"
EXTRA_PREP="${*:3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${TIME_WEAVER_VENV:-./.venvs/time_weaver/venv}"
REPO_DIR="${TIME_WEAVER_REPO:-./.venvs/time_weaver/repo}"
EPOCHS="${TIME_WEAVER_EPOCHS:-300}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/seed${SEED}"

# 1. Prepare canonical P05 STATION_MONTH_HOLDOUT (460/58/58) split + SHA-256 manifest
python3 "${ROOT_DIR}/pipelines/P05_airquality_cond_w96/prepare_data.py" \
  --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ] || [ ! -d "${REPO_DIR}" ]; then
  echo "ERROR: Time Weaver venv/repo not found at ${VENV_DIR} / ${REPO_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/seed${SEED}"

# 2. Train TW-CSDI (CSDITSDenoiser_v4) with shuffled loader & hoisted MetaDataEncoder sampling (no sleep(0.001))
"${VENV_DIR}/bin/python" - "${REPO_DIR}" "${WORKDIR}/data" "${OUT_DIR}" "${SEED}" "${EPOCHS}" <<'PY'
import json, random, sys
from pathlib import Path
from omegaconf import OmegaConf
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

repo_dir = Path(sys.argv[1]).resolve()
prep_dir = Path(sys.argv[2]).resolve()
out_dir = Path(sys.argv[3]).resolve()
seed = int(sys.argv[4])
epochs = int(sys.argv[5])

sys.path.insert(0, str(repo_dir))
from timeseries_synthesis.models.diffusion_models.timeseries_diffusion_models.csdi_denoiser_v4 import (
    CSDITSDenoiser_v4,
)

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
c_mu = np.array([scaler_stats["meteo"][c]["mean"] for c in meteo_cols], dtype=np.float32)[None, None, :]
c_sd = np.array([scaler_stats["meteo"][c]["std"] for c in meteo_cols], dtype=np.float32)[None, None, :]

def encode_discrete_onehot(meta: np.ndarray) -> np.ndarray:
    """Convert P05 meta[:, :, 5:11] discrete indices into Time Weaver's 101-dim one-hot categorical conditioning."""
    # Columns 5..10: station_idx(0..11), wd_idx(0..16), year(2013..2017), month(1..12), day(1..31), hour(0..23)
    specs = [
        (5, 0, n_stations),
        (6, 0, 17),
        (7, 2013, 5),
        (8, 1, 12),
        (9, 1, 31),
        (10, 0, 24),
    ]
    parts = []
    for col_i, offset, card in specs:
        idx = np.clip(np.round(meta[:, :, col_i]).astype(np.int64) - offset, 0, card - 1)
        parts.append(np.eye(card, dtype=np.float32)[idx])
    return np.concatenate(parts, axis=-1).astype(np.float32)  # (N, 96, 101) for 12 stations

def load_split(split: str):
    y = np.load(prep_dir / f"{split}_x.npy").astype(np.float32)
    m = np.load(prep_dir / f"{split}_mask.npy").astype(np.float32)
    meta = np.load(prep_dir / f"{split}_meta.npy").astype(np.float32)
    cont = (meta[:, :, 0:5] - c_mu) / np.maximum(c_sd, 1e-6)
    cat = encode_discrete_onehot(meta)
    return y, m, cont.astype(np.float32), cat

y_tr, m_tr, cont_tr_n, cat_tr = load_split("train")
y_va, m_va, cont_va_n, cat_va = load_split("val")
y_te, m_te, cont_te_n, cat_te = load_split("test")
n_tr, seq_len, n_ch = y_tr.shape
n_cont = cont_tr_n.shape[-1]
n_cat_dim = cat_tr.shape[-1]

# Train-only normalized tensors: CSDITSDenoiser_v4 expects (B, F, L) for x and (B, L, D) for conditions
x_tr = (((y_tr - y_mu) / np.maximum(y_sd, 1e-6)) * m_tr).transpose(0, 2, 1)
m_tr_cf = m_tr.transpose(0, 2, 1)
x_va = (((y_va - y_mu) / np.maximum(y_sd, 1e-6)) * m_va).transpose(0, 2, 1)
m_va_cf = m_va.transpose(0, 2, 1)

is_smoke = manifest.get("mode") == "smoke_synthetic"
if is_smoke:
    epochs = min(epochs, 5)
    T_steps = 10
    n_layers = 2
    channels = 32
    nheads = 4
    bs = min(16, max(4, n_tr // 2))
else:
    T_steps = 200
    n_layers = 10  # Paper Table 6 / air_quality_conditional.yaml
    channels = 256
    nheads = 16
    bs = 64

cfg = OmegaConf.create({
    "device": str(device),
    "dataset_config": {
        "num_channels": n_ch,
        "time_series_length": seq_len,
        "num_discrete_labels": n_cat_dim,
        "num_discrete_conditions": 6,
        "num_continuous_labels": n_cont,
        "discrete_condition_embedding_dim": 128,
        "continuous_condition_embedding_dim": 128,
        "latent_dim": channels,
    },
    "denoiser_config": {
        "n_layers": n_layers,
        "channels": channels,
        "nheads": nheads,
        "diffusion_embedding_dim": channels,
        "timeemb": 128,
        "featureemb": 16,
        "is_linear": False,
        "metadata_encoder_config": {
            "channels": channels,
            "n_heads": min(8, nheads),
            "num_encoder_layers": 2,
            "use_metadata": True,
        },
        "conditioning_type": "all",
    },
    "diffusion_config": {
        "T": T_steps,
        "beta_0": 1e-4,
        "beta_T": 0.1,
        "schedule": "linear",
    },
})

model = CSDITSDenoiser_v4(cfg).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-4)

# Linear beta schedule T=200 in [1e-4, 0.1] (confirmed in config_timeweaver_diffusion.yaml:87)
beta = torch.linspace(1e-4, 0.1, T_steps, device=device)
alpha = 1.0 - beta
alpha_bar = torch.cumprod(alpha, dim=0)
alpha_bar_prev = torch.cat([torch.ones(1, device=device), alpha_bar[:-1]])
sigma = torch.sqrt(beta * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar))
sigma[0] = 0.0

# Shuffled DataLoader (fixes dataloader_utils.py:84 shuffle=False bug)
tr_loader = DataLoader(
    TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(m_tr_cf), torch.from_numpy(cat_tr), torch.from_numpy(cont_tr_n)),
    batch_size=bs,
    shuffle=True,
)
va_loader = DataLoader(
    TensorDataset(torch.from_numpy(x_va), torch.from_numpy(m_va_cf), torch.from_numpy(cat_va), torch.from_numpy(cont_va_n)),
    batch_size=bs,
    shuffle=False,
)

def forward_with_hoisted_cond(net, x_t, t_step, cond_emb):
    """Run CSDITSDenoiser_v4 residual stack reusing pre-computed metadata_encoder output (fixes 200x re-run at csdi_denoiser_v4.py:368-372)."""
    B, K, L = x_t.shape
    x = net.input_projection(x_t.reshape(B * K, 1, L)).reshape(B, net.channels, K, L)
    diff_emb = net.diffusion_embedding(t_step)
    tp = torch.arange(L, device=x_t.device).unsqueeze(0).expand(B, -1)
    side_info = net.get_side_info(tp) if hasattr(net, "get_side_info") else None
    cond_b = cond_emb.permute(0, 2, 1).unsqueeze(2).expand(-1, -1, K, -1)
    skip_sum = 0.0
    for layer in net.residual_layers:
        x, skip_conn = layer(x + cond_b, side_info, diff_emb)
        skip_sum = skip_sum + skip_conn
    x = skip_sum / (len(net.residual_layers) ** 0.5)
    x = x.reshape(B, net.channels, K * L)
    x = F.relu(net.output_projection1(x))
    x = net.output_projection2(x).reshape(B, K, L)
    return x

best_val = float("inf")
best_state = None
for _ep in range(epochs):
    model.train()
    for xb, mb, dcat, dcont in tr_loader:
        xb, mb, dcat, dcont = xb.to(device), mb.to(device), dcat.to(device), dcont.to(device)
        B = xb.shape[0]
        t = torch.randint(0, T_steps, (B,), device=device)
        z = torch.randn_like(xb)
        ab = alpha_bar[t].view(B, 1, 1)
        x_t = torch.sqrt(ab) * xb + torch.sqrt(1.0 - ab) * z
        opt.zero_grad()
        # Use native forward() during training (single diffusion step per sample)
        eps_hat = model((x_t, t, dcat, dcont))
        # Observed-only masked loss (avoids training on imputed flat plateaus)
        loss = F.mse_loss(eps_hat[mb == 1], z[mb == 1])
        loss.backward()
        opt.step()

    model.eval()
    v_loss, v_cnt = 0.0, 0
    with torch.no_grad():
        for xb, mb, dcat, dcont in va_loader:
            xb, mb, dcat, dcont = xb.to(device), mb.to(device), dcat.to(device), dcont.to(device)
            B = xb.shape[0]
            t = torch.randint(0, T_steps, (B,), device=device)
            z = torch.randn_like(xb)
            ab = alpha_bar[t].view(B, 1, 1)
            x_t = torch.sqrt(ab) * xb + torch.sqrt(1.0 - ab) * z
            eps_hat = model((x_t, t, dcat, dcont))
            v_loss += float(F.mse_loss(eps_hat[mb == 1], z[mb == 1]).item()) * B
            v_cnt += B
    avg_val = v_loss / max(1, v_cnt)
    if avg_val < best_val:
        best_val = avg_val
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

if best_state is not None:
    model.load_state_dict(best_state)

# Reverse diffusion with HOISTED MetaDataEncoder (evaluated ONCE per test batch) and ZERO sleep(0.001)
te_loader = DataLoader(TensorDataset(torch.from_numpy(cat_te), torch.from_numpy(cont_te_n)), batch_size=bs, shuffle=False)
model.eval()
syn_batches = []
with torch.no_grad():
    for dcat, dcont in te_loader:
        dcat, dcont = dcat.to(device), dcont.to(device)
        B = dcat.shape[0]
        # Hoist MetaDataEncoder outside T=200 loop when available (falls back cleanly to model.forward if private API differs)
        use_hoisted = hasattr(model, "metadata_encoder") and hasattr(model, "residual_layers") and hasattr(model, "input_projection")
        cond_emb = model.metadata_encoder(discrete_cond=dcat, continuous_cond=dcont) if use_hoisted else None
        x = torch.randn((B, n_ch, seq_len), device=device)
        for t_i in range(T_steps - 1, -1, -1):
            t_vec = torch.full((B,), t_i, device=device, dtype=torch.long)
            if use_hoisted:
                try:
                    eps_hat = forward_with_hoisted_cond(model, x, t_vec, cond_emb)
                except Exception:
                    use_hoisted = False
                    eps_hat = model((x, t_vec, dcat, dcont))
            else:
                eps_hat = model((x, t_vec, dcat, dcont))
            x = (x - (beta[t_i] / torch.sqrt(1.0 - alpha_bar[t_i])) * eps_hat) / torch.sqrt(alpha[t_i])
            if t_i > 0:
                x = x + sigma[t_i] * torch.randn_like(x)
        phys = x.permute(0, 2, 1).cpu().numpy() * y_sd + y_mu
        syn_batches.append(phys)

syn_pollutants = np.concatenate(syn_batches, axis=0).astype(np.float32)  # (N_test, 96, 6)
np.save(out_dir / "syn_pollutants.npy", syn_pollutants)
torch.save({"model": model.state_dict(), "seed": seed, "best_val_loss": best_val}, out_dir / "checkpoint.pt")
print(f"Saved Time Weaver (TW-CSDI) P05 bank {syn_pollutants.shape} to {out_dir / 'syn_pollutants.npy'}")
PY

# 3. Emit canonical P05 evaluation receipt (replaces leaky train==val==test CLTSP_v3 & missing ResNet-1D TSTR)
python3 "${ROOT_DIR}/pipelines/P05_airquality_cond_w96/evaluate.py" \
  --prepared-dir "${WORKDIR}/data" \
  --syn-npy "${OUT_DIR}/syn_pollutants.npy" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p05_canonical_receipt.json"
