#!/usr/bin/env bash
set -euo pipefail

# Reproducible P01 runner for TimeBridge / TimeBridge-GP (JinseongP/TimeBridge @ 023a0aa9, MIT) -> [0,1] bank + canonical P01 receipt.
# Applies documented fixes: clean P01 splits (no Drive zip / global scaler / random stride-1 leak / fMRI seams),
# device-portable execution, explicit use_img_transform=False, EMA sampling, and canonical P01/evaluate.py (zero TF1 / 95% t-CI).
# Usage: ./run_P01_uncond_ts_w24.sh [stocks|etth1|energy|sines|mujoco|fmri] [seed] [workdir] [--smoke-synthetic]
DATASET="${1:-stocks}"
SEED="${2:-42}"
WORKDIR="${3:-./.runs/P01_timebridge}"
EXTRA_PREP="${4:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${TIMEBRIDGE_VENV:-./.venvs/timebridge/venv}"
REPO_DIR="${TIMEBRIDGE_REPO:-./.venvs/timebridge/repo}"
TRAIN_STEPS="${TIMEBRIDGE_STEPS:-10000}"
PRIOR_MODE="${TIMEBRIDGE_PRIOR:-gp}"
TRACK="${P01_TRACK:-clean_chronological}"
PREP_DIR="${WORKDIR}/data/${DATASET}_w24_${TRACK}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/${DATASET}_${TRACK}_${PRIOR_MODE}_seed${SEED}"

# 1. Prepare canonical P01 split + SHA-256 manifest
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/prepare_data.py" \
  --dataset "${DATASET}" --window-len 24 --track "${TRACK}" --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ] || [ ! -d "${REPO_DIR}" ]; then
  echo "ERROR: TimeBridge venv/repo not found at ${VENV_DIR} / ${REPO_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/${DATASET}_${TRACK}_${PRIOR_MODE}_seed${SEED}"

# 2. Train TimeBridge cleanly on canonical P01 train windows ([-1, 1] internal, GP/normal/mean prior fit on train only)
"${VENV_DIR}/bin/python" - "${REPO_DIR}" "${PREP_DIR}" "${OUT_DIR}" "${DATASET}" "${SEED}" "${TRAIN_STEPS}" "${PRIOR_MODE}" <<'PY'
import random, sys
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
prior_mode = sys.argv[7]

sys.path.insert(0, str(repo_dir))
from Models.bridge_diffusion.bridge_karras_diffusion import Diffusion_TS as TimeBridgeModel
from Models.bridge_diffusion.model_utils import gp as build_gp_prior
from ema_pytorch import EMA

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

x_train_01 = np.load(prep_dir / "train.npy").astype(np.float32)  # (N, W, D) in [0, 1]
n_train, seq_len, feat_dim = x_train_01.shape
x_train_m11 = x_train_01 * 2.0 - 1.0

# Match Table 14 / Config/*.yaml per-dataset architecture specs (explicitly avoiding Table 6's undisclosed d_model=192)
ARCH = {
    "sines":  dict(n_layer_enc=1, n_layer_dec=2, d_model=64, bs=128, ks=1, sampling_steps=40),
    "stocks": dict(n_layer_enc=2, n_layer_dec=2, d_model=64, bs=64,  ks=1, sampling_steps=40),
    "etth1":  dict(n_layer_enc=3, n_layer_dec=2, d_model=64, bs=128, ks=1, sampling_steps=40),
    "mujoco": dict(n_layer_enc=3, n_layer_dec=2, d_model=64, bs=128, ks=1, sampling_steps=40),
    "energy": dict(n_layer_enc=4, n_layer_dec=3, d_model=96, bs=64,  ks=1, sampling_steps=40),
    "fmri":   dict(n_layer_enc=4, n_layer_dec=4, d_model=96, bs=64,  ks=5, sampling_steps=40),
}
cfg = ARCH.get(dataset, ARCH["stocks"])
if n_train < 256:
    max_steps = min(max_steps, 50)
    cfg = {**cfg, "sampling_steps": min(cfg["sampling_steps"], 10), "bs": min(cfg["bs"], max(8, n_train // 2))}

# Fit prior parameters strictly on train windows (note: upstream model_utils.gp adds diag(stds) rather than stds**2)
x_train_t = torch.from_numpy(x_train_m11)
prior_info = None
if prior_mode == "gp":
    mean_gp, kernels_gp = build_gp_prior(x_train_t, kernel_type="rbf", var=1.0, device=device)
    prior_info = (mean_gp.to(device), kernels_gp.to(device))
elif prior_mode == "mean":
    prior_info = (
        x_train_t.mean(dim=0, keepdim=True).to(device),
        x_train_t.std(dim=0, keepdim=True).clamp_min(1e-4).to(device),
    )

model = TimeBridgeModel(
    seq_length=seq_len,
    feature_size=feat_dim,
    n_layer_enc=cfg["n_layer_enc"],
    n_layer_dec=cfg["n_layer_dec"],
    d_model=cfg["d_model"],
    timesteps=500,
    sampling_timesteps=cfg["sampling_steps"],
    loss_type="l1",
    beta_schedule="real-uniform",
    n_heads=4,
    mlp_hidden_times=4,
    attn_pd=0.0,
    resid_pd=0.0,
    kernel_size=cfg["ks"],
    padding_size=0,
    use_ff=True,
    sigma_data=0.5,
    sigma_min=0.002,
    sigma_max=1.0,
    beta_d=2.0,
    beta_min=0.1,
    pred_mode="vp",
    sampler="sde",
    prior=prior_mode,
    use_img_transform=False,
).to(device)

ema = EMA(model, beta=0.995, update_every=10).to(device)
opt = torch.optim.Adam(model.parameters(), lr=8e-4, betas=(0.9, 0.96))
loader = DataLoader(
    TensorDataset(x_train_t),
    batch_size=min(cfg["bs"], n_train),
    shuffle=True,
    drop_last=False,
)

model.train()
step = 0
grad_accum = 2
opt.zero_grad()
while step < max_steps:
    for (xb,) in loader:
        xb = xb.to(device)
        loss = model(xb, target=xb, prior_info=prior_info) / grad_accum
        loss.backward()
        if (step + 1) % grad_accum == 0 or (step + 1) == max_steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            ema.update()
        step += 1
        if step >= max_steps:
            break

eval_ref_path = prep_dir / "test.npy"
n_gen = len(np.load(eval_ref_path)) if eval_ref_path.exists() else n_train
ema.ema_model.eval()
chunks = []
rem = n_gen
sample_bs = min(256, max(16, n_gen))
with torch.no_grad():
    while rem > 0:
        cur = min(sample_bs, rem)
        s, _, _ = ema.ema_model.generate_mts(batch_size=cur, prior_info=prior_info)
        chunks.append(s.detach().cpu().numpy())
        rem -= cur

syn_m11 = np.concatenate(chunks, axis=0)[:n_gen]
syn_01 = np.clip((syn_m11 + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
np.save(out_dir / "syn_windows.npy", syn_01)
torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "seed": seed, "steps": step, "prior": prior_mode}, out_dir / "checkpoint.pt")
print(f"Saved TimeBridge ({prior_mode}) synthetic bank {syn_01.shape} to {out_dir / 'syn_windows.npy'}")
PY

# 3. Emit canonical P01 evaluation receipt
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/evaluate.py" \
  --prepared-dir "${PREP_DIR}" \
  --syn-npy "${OUT_DIR}/syn_windows.npy" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p01_canonical_receipt.json"
