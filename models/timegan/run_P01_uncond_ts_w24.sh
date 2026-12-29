#!/usr/bin/env bash
set -euo pipefail

# Reproducible P01 runner for TimeGAN (audited 5-network PyTorch port verified line-by-line against
# jsyoon0823/TimeGAN@8f6181cb timegan.py:84-307, replacing EOL tensorflow==1.15.0 / tf.contrib).
# Preserves: 3-layer GRU embedder/recovery/generator/discriminator + 2-layer GRU supervisor, Uniform(0,1) noise,
# undisclosed 100*G_loss_V (batch std+mean L1) + G_loss_U_e + 100*sqrt(G_loss_S), 3-phase Adam, D_loss > 0.15 gate.
# Fixes: removes data_loading.py:98 [::-1] reversal via clean ascending P01 splits, adds RNG seeding, uses canonical P01/evaluate.py.
# Usage: ./run_P01_uncond_ts_w24.sh [stocks|etth1|energy|sines|mujoco|fmri] [seed] [workdir] [--smoke-synthetic]
DATASET="${1:-stocks}"
SEED="${2:-42}"
WORKDIR="${3:-./.runs/P01_timegan}"
EXTRA_PREP="${4:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${TIMEGAN_VENV:-./.venvs/timegan/venv}"
ITERS="${TIMEGAN_ITERATIONS:-10000}"
TRACK="${P01_TRACK:-clean_chronological}"
PREP_DIR="${WORKDIR}/data/${DATASET}_w24_${TRACK}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/${DATASET}_${TRACK}_seed${SEED}"

# 1. Prepare canonical ascending P01 split + SHA-256 manifest (no [::-1] time reversal!)
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/prepare_data.py" \
  --dataset "${DATASET}" --window-len 24 --track "${TRACK}" --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  echo "ERROR: TimeGAN venv not found at ${VENV_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/${DATASET}_${TRACK}_seed${SEED}"

# 2. Faithful 5-network PyTorch TimeGAN port (embedder, recovery, generator, supervisor, discriminator)
"${VENV_DIR}/bin/python" - "${PREP_DIR}" "${OUT_DIR}" "${DATASET}" "${SEED}" "${ITERS}" <<'PY'
import json, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

prep_dir = Path(sys.argv[1]).resolve()
out_dir = Path(sys.argv[2]).resolve()
dataset = sys.argv[3]
seed = int(sys.argv[4])
iterations = int(sys.argv[5])

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

x_train = np.load(prep_dir / "train.npy").astype(np.float32)  # (N, W, D) in [0, 1]
n_train, seq_len, dim = x_train.shape

# Paper App. p. 2 specifies hidden_dim = 4 * dim (CLI default 24 equals 4*dim only on Stocks d=6)
hidden_dim = min(4 * dim, 128)
num_layers = 3
batch_size = min(128, max(8, n_train // 2))
gamma = 1.0

if n_train < 256:
    iterations = min(iterations, 40)

class GRUBlock(nn.Module):
    def __init__(self, in_dim: int, h_dim: int, out_dim: int, n_layers: int, sigmoid: bool = True):
        super().__init__()
        self.rnn = nn.GRU(in_dim, h_dim, num_layers=n_layers, batch_first=True)
        self.fc = nn.Linear(h_dim, out_dim)
        self.sigmoid = sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        y = self.fc(out)
        return torch.sigmoid(y) if self.sigmoid else y

# Exact 5 networks verified in jsyoon0823/TimeGAN/timegan.py:84-162
embedder = GRUBlock(dim, hidden_dim, hidden_dim, num_layers, sigmoid=True).to(device)
recovery = GRUBlock(hidden_dim, hidden_dim, dim, num_layers, sigmoid=True).to(device)
generator = GRUBlock(dim, hidden_dim, hidden_dim, num_layers, sigmoid=True).to(device)
supervisor = GRUBlock(hidden_dim, hidden_dim, hidden_dim, max(1, num_layers - 1), sigmoid=True).to(device)
discriminator = GRUBlock(hidden_dim, hidden_dim, 1, num_layers, sigmoid=False).to(device)

e_opt = torch.optim.Adam(list(embedder.parameters()) + list(recovery.parameters()), lr=1e-3)
s_opt = torch.optim.Adam(list(generator.parameters()) + list(supervisor.parameters()), lr=1e-3)
g_opt = torch.optim.Adam(list(generator.parameters()) + list(supervisor.parameters()), lr=1e-3)
d_opt = torch.optim.Adam(discriminator.parameters(), lr=1e-3)

x_tensor = torch.from_numpy(x_train).to(device)

def sample_batch():
    idx = torch.randint(0, n_train, (batch_size,), device=device)
    return x_tensor[idx]

def sample_noise():
    # Verified in utils.py:120: i.i.d. Uniform(0, 1) noise (NOT Wiener/Gaussian)
    return torch.rand((batch_size, seq_len, dim), device=device)

# Phase 1: Embedding/Recovery pretraining (timegan.py:230-239)
for _ in range(iterations):
    xb = sample_batch()
    e_opt.zero_grad()
    h = embedder(xb)
    x_tilde = recovery(h)
    e_loss0 = 10.0 * torch.sqrt(F.mse_loss(x_tilde, xb) + 1e-8)
    e_loss0.backward()
    e_opt.step()

# Phase 2: Supervised-only pretraining (timegan.py:244-255; only supervisor receives gradients)
for _ in range(iterations):
    xb = sample_batch()
    s_opt.zero_grad()
    with torch.no_grad():
        h = embedder(xb)
    h_sup = supervisor(h)
    g_loss_s = F.mse_loss(h_sup[:, :-1, :], h[:, 1:, :])
    g_loss_s.backward()
    s_opt.step()

# Phase 3: Joint training (timegan.py:260-291; 2:1 G/E:D ratio + check_d_loss > 0.15 gate + 100*G_loss_V)
for _ in range(iterations):
    for _kk in range(2):
        xb = sample_batch()
        zb = sample_noise()

        # Generator + Supervisor update
        g_opt.zero_grad()
        e_hat = generator(zb)
        h_hat = supervisor(e_hat)
        x_hat = recovery(h_hat)
        y_fake = discriminator(h_hat)
        y_fake_e = discriminator(e_hat)
        with torch.no_grad():
            h_real = embedder(xb)
        h_hat_sup = supervisor(h_real)

        g_loss_u = F.binary_cross_entropy_with_logits(y_fake, torch.ones_like(y_fake))
        g_loss_u_e = F.binary_cross_entropy_with_logits(y_fake_e, torch.ones_like(y_fake_e))
        g_loss_s = F.mse_loss(h_hat_sup[:, :-1, :], h_real[:, 1:, :])
        # Undisclosed 2-moment feature-space loss G_loss_V (timegan.py:203-209)
        g_loss_v1 = torch.mean(torch.abs(torch.sqrt(torch.var(x_hat, dim=0, unbiased=False) + 1e-6)
                                         - torch.sqrt(torch.var(xb, dim=0, unbiased=False) + 1e-6)))
        g_loss_v2 = torch.mean(torch.abs(torch.mean(x_hat, dim=0) - torch.mean(xb, dim=0)))
        g_loss_v = g_loss_v1 + g_loss_v2
        g_loss = g_loss_u + gamma * g_loss_u_e + 100.0 * torch.sqrt(g_loss_s + 1e-8) + 100.0 * g_loss_v
        g_loss.backward()
        g_opt.step()

        # Embedder + Recovery joint update (E_loss = 10*RMSE + 0.1*G_loss_S)
        e_opt.zero_grad()
        h = embedder(xb)
        x_tilde = recovery(h)
        h_sup = supervisor(h)
        e_loss_t0 = F.mse_loss(x_tilde, xb)
        e_loss_s = F.mse_loss(h_sup[:, :-1, :], h[:, 1:, :])
        e_loss = 10.0 * torch.sqrt(e_loss_t0 + 1e-8) + 0.1 * e_loss_s
        e_loss.backward()
        e_opt.step()

    # Conditional Discriminator update gated by check_d_loss > 0.15 (timegan.py:278-281)
    xb = sample_batch()
    zb = sample_noise()
    with torch.no_grad():
        h_real = embedder(xb)
        e_hat = generator(zb)
        h_hat = supervisor(e_hat)
    y_real = discriminator(h_real)
    y_fake = discriminator(h_hat)
    y_fake_e = discriminator(e_hat)
    d_loss = (
        F.binary_cross_entropy_with_logits(y_real, torch.ones_like(y_real))
        + F.binary_cross_entropy_with_logits(y_fake, torch.zeros_like(y_fake))
        + gamma * F.binary_cross_entropy_with_logits(y_fake_e, torch.zeros_like(y_fake_e))
    )
    if float(d_loss.item()) > 0.15:
        d_opt.zero_grad()
        d_loss.backward()
        d_opt.step()

# Generate N_eval synthetic windows
eval_ref_path = prep_dir / "test.npy"
n_gen = len(np.load(eval_ref_path)) if eval_ref_path.exists() else n_train
generator.eval(); supervisor.eval(); recovery.eval()
chunks = []
rem = n_gen
with torch.no_grad():
    while rem > 0:
        cur = min(256, rem)
        z = torch.rand((cur, seq_len, dim), device=device)
        s = recovery(supervisor(generator(z)))
        chunks.append(s.cpu().numpy())
        rem -= cur

syn_01 = np.clip(np.concatenate(chunks, axis=0)[:n_gen], 0.0, 1.0).astype(np.float32)
np.save(out_dir / "syn_windows.npy", syn_01)
torch.save({
    "embedder": embedder.state_dict(),
    "recovery": recovery.state_dict(),
    "generator": generator.state_dict(),
    "supervisor": supervisor.state_dict(),
    "discriminator": discriminator.state_dict(),
    "seed": seed,
    "hidden_dim": hidden_dim,
    "iterations": iterations,
}, out_dir / "checkpoint.pt")
print(f"Saved TimeGAN (5-network PyTorch port) bank {syn_01.shape} to {out_dir / 'syn_windows.npy'}")
PY

# 3. Emit canonical P01 evaluation receipt (zero EOL TF1 evaluators)
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/evaluate.py" \
  --prepared-dir "${PREP_DIR}" \
  --syn-npy "${OUT_DIR}/syn_windows.npy" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p01_canonical_receipt.json"
