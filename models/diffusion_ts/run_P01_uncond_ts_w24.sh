#!/usr/bin/env bash
set -euo pipefail

# Reproducible P01 runner for Diffusion-TS (Y-debug-sys/Diffusion-TS @ 566307e6) -> physical [0,1] bank + canonical P01 receipt.
# Applies documented patches: np.bool fix, device-portable training (no hardcoded .cuda()), clean P01 splits,
# no TF1 evaluators, and guards against Utils/masking_utils.py:131-143 75% masking saturation if conditional.
# Usage: ./run_P01_uncond_ts_w24.sh [stocks|etth1|energy|sines|mujoco|fmri] [seed] [workdir] [--smoke-synthetic]
DATASET="${1:-stocks}"
SEED="${2:-42}"
WORKDIR="${3:-./.runs/P01_diffusion_ts}"
EXTRA_PREP="${4:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${DIFFUSION_TS_VENV:-./.venvs/diffusion_ts/venv}"
REPO_DIR="${DIFFUSION_TS_REPO:-./.venvs/diffusion_ts/repo}"
TRAIN_STEPS="${DIFFUSION_TS_STEPS:-10000}"
TRACK="${P01_TRACK:-clean_chronological}"
PREP_DIR="${WORKDIR}/data/${DATASET}_w24_${TRACK}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/${DATASET}_${TRACK}_seed${SEED}"

# 1. Prepare canonical P01 split + SHA-256 manifest
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/prepare_data.py" \
  --dataset "${DATASET}" --window-len 24 --track "${TRACK}" --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ] || [ ! -d "${REPO_DIR}" ]; then
  echo "ERROR: Diffusion-TS venv/repo not found at ${VENV_DIR} / ${REPO_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/${DATASET}_${TRACK}_seed${SEED}"

# 2. Train Diffusion_TS cleanly on prepared P01 train windows (device-agnostic, seeded, EMA, zero TF1)
"${VENV_DIR}/bin/python" - "${REPO_DIR}" "${PREP_DIR}" "${OUT_DIR}" "${DATASET}" "${SEED}" "${TRAIN_STEPS}" <<'PY'
import json, math, os, random, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

repo_dir = Path(sys.argv[1]).resolve()
prep_dir = Path(sys.argv[2]).resolve()
out_dir = Path(sys.argv[3]).resolve()
dataset = sys.argv[4]
seed = int(sys.argv[5])
max_steps = int(sys.argv[6])

sys.path.insert(0, str(repo_dir))
from Models.interpretable_diffusion.gaussian_diffusion import Diffusion_TS
from ema_pytorch import EMA

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load canonical prepared P01 windows in [0, 1] scale (never use Diffusion-TS's global-leaking real_datasets.py)
x_train_01 = np.load(prep_dir / "train.npy").astype(np.float32)  # (N, W, D) in [0, 1]
n_train, seq_len, feat_dim = x_train_01.shape
x_train_m11 = x_train_01 * 2.0 - 1.0

# Match Table 8 / Config/*.yaml per-dataset architecture specs
ARCH = {
    "sines":  dict(n_layer_enc=1, n_layer_dec=2, d_model=64,  timesteps=500,  bs=128, ks=1),
    "stocks": dict(n_layer_enc=2, n_layer_dec=2, d_model=64,  timesteps=500,  bs=64,  ks=1),
    "etth1":  dict(n_layer_enc=3, n_layer_dec=2, d_model=64,  timesteps=500,  bs=128, ks=1),
    "mujoco": dict(n_layer_enc=3, n_layer_dec=2, d_model=64,  timesteps=1000, bs=128, ks=1),
    "energy": dict(n_layer_enc=4, n_layer_dec=3, d_model=96,  timesteps=1000, bs=64,  ks=1),
    "fmri":   dict(n_layer_enc=4, n_layer_dec=4, d_model=96,  timesteps=1000, bs=64,  ks=5),
}
cfg = ARCH.get(dataset, ARCH["stocks"])
if n_train < 256:
    # Smoke-synthetic fast path
    max_steps = min(max_steps, 50)
    cfg = {**cfg, "timesteps": min(cfg["timesteps"], 50), "bs": min(cfg["bs"], max(8, n_train // 2))}

model = Diffusion_TS(
    seq_length=seq_len,
    feature_size=feat_dim,
    n_layer_enc=cfg["n_layer_enc"],
    n_layer_dec=cfg["n_layer_dec"],
    d_model=cfg["d_model"],
    timesteps=cfg["timesteps"],
    sampling_timesteps=cfg["timesteps"],
    loss_type="l1",
    beta_schedule="cosine",
    n_heads=4,
    mlp_hidden_times=4,
    attn_pd=0.0,
    resid_pd=0.0,
    kernel_size=cfg["ks"],
    padding_size=0,
    use_ff=True,
).to(device)

ema = EMA(model, beta=0.995, update_every=10).to(device)
opt = torch.optim.Adam(model.parameters(), lr=8e-4, betas=(0.9, 0.96))
loader = DataLoader(
    TensorDataset(torch.from_numpy(x_train_m11)),
    batch_size=min(cfg["bs"], n_train),
    shuffle=True,
    drop_last=False,
)

# Guard note: conditional geometric masking at 90% in Utils/masking_utils.py:131-143 saturates at 75% (lm=3 -> p_u=3.0).
# This P01 runner executes strictly unconditional synthesis.
model.train()
step = 0
grad_accum = 2
opt.zero_grad()
while step < max_steps:
    for (xb,) in loader:
        xb = xb.to(device)
        loss = model(xb, target=xb) / grad_accum
        loss.backward()
        if (step + 1) % grad_accum == 0 or (step + 1) == max_steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            ema.update()
        step += 1
        if step >= max_steps:
            break

# Sample N_eval windows with EMA model and map [-1, 1] -> [0, 1]
eval_ref_path = prep_dir / "test.npy"
n_gen = len(np.load(eval_ref_path)) if eval_ref_path.exists() else n_train
ema.ema_model.eval()
chunks = []
rem = n_gen
sample_bs = min(256, max(16, n_gen))
with torch.no_grad():
    while rem > 0:
        cur = min(sample_bs, rem)
        s = ema.ema_model.generate_mts(batch_size=cur)
        chunks.append(s.detach().cpu().numpy())
        rem -= cur

syn_m11 = np.concatenate(chunks, axis=0)[:n_gen]
syn_01 = np.clip((syn_m11 + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
np.save(out_dir / "syn_windows.npy", syn_01)
torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "seed": seed, "steps": step}, out_dir / "checkpoint.pt")
print(f"Saved Diffusion-TS synthetic bank {syn_01.shape} to {out_dir / 'syn_windows.npy'}")
PY

# 3. Emit canonical P01 evaluation receipt (zero TF1 legacy evaluators)
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/evaluate.py" \
  --prepared-dir "${PREP_DIR}" \
  --syn-npy "${OUT_DIR}/syn_windows.npy" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p01_canonical_receipt.json"
