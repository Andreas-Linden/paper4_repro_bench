#!/usr/bin/env bash
set -euo pipefail

# Reproducible P01 runner for PaD-TS (wmd3i/PaD-TS @ 4ec60058) -> physical [0,1] bank + canonical P01 receipt.
# Decouples pure-PyTorch PaD-TS model/PAT training from TF1 run.py/eval_run.py, fixes /sciclone/ & .cuda() bugs,
# fixes training.py:66 DataLoader iterator recreation, seeds globally, and evaluates via canonical P01/evaluate.py.
# Usage: ./run_P01_uncond_ts_w24.sh [stocks|etth1|energy|sines|mujoco|fmri] [seed] [workdir] [--smoke-synthetic]
DATASET="${1:-stocks}"
SEED="${2:-42}"
WORKDIR="${3:-./.runs/P01_pad_ts}"
EXTRA_PREP="${4:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${PAD_TS_VENV:-./.venvs/pad_ts/venv}"
REPO_DIR="${PAD_TS_REPO:-./.venvs/pad_ts/repo}"
TRAIN_STEPS="${PAD_TS_STEPS:-70000}"
TRACK="${P01_TRACK:-clean_chronological}"
PREP_DIR="${WORKDIR}/data/${DATASET}_w24_${TRACK}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/${DATASET}_${TRACK}_seed${SEED}"

# 1. Prepare canonical P01 split + SHA-256 manifest
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/prepare_data.py" \
  --dataset "${DATASET}" --window-len 24 --track "${TRACK}" --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ] || [ ! -d "${REPO_DIR}" ]; then
  echo "ERROR: PaD-TS venv/repo not found at ${VENV_DIR} / ${REPO_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/${DATASET}_${TRACK}_seed${SEED}"

# 2. Pure-PyTorch PaD-TS training & DDPM sampling directly on canonical P01 windows (zero TF1, zero /sciclone/)
"${VENV_DIR}/bin/python" - "${REPO_DIR}" "${PREP_DIR}" "${OUT_DIR}" "${DATASET}" "${SEED}" "${TRAIN_STEPS}" <<'PY'
import json, random, sys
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
from diffmodel_init import create_model_and_diffusion
from resample import Batch_Same_Sampler

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

x_train_01 = np.load(prep_dir / "train.npy").astype(np.float32)  # (N, W, D) in [0, 1]
n_train, seq_len, feat_dim = x_train_01.shape
x_train_m11 = x_train_01 * 2.0 - 1.0

# Match configs/{sine,stock,energy,fmri,mujoco}_config.py verified in Stage 2
ARCH = {
    "sines":  dict(h=128, steps=250, alpha=0.0005,  bs=64, lr_steps=70000),
    "stocks": dict(h=128, steps=250, alpha=0.0008,  bs=64, lr_steps=70000),
    "etth1":  dict(h=128, steps=250, alpha=0.0005,  bs=64, lr_steps=70000),
    "energy": dict(h=256, steps=500, alpha=0.0005,  bs=64, lr_steps=100000),
    "mujoco": dict(h=256, steps=500, alpha=0.0005,  bs=64, lr_steps=100000),
    "fmri":   dict(h=256, steps=500, alpha=0.00002, bs=32, lr_steps=70000),
}
cfg = ARCH.get(dataset, ARCH["stocks"])
if n_train < 256:
    max_steps = min(max_steps, 40)
    cfg = {**cfg, "steps": min(cfg["steps"], 40), "bs": min(cfg["bs"], max(8, n_train // 2))}
else:
    max_steps = min(max_steps, cfg["lr_steps"])

model, diffusion = create_model_and_diffusion(
    sequence_length=seq_len,
    feature_num=feat_dim,
    hidden_size=cfg["h"],
    n_encoder=1,
    n_decoder=3,
    num_heads=4,
    mlp_ratio=4.0,
    diffusion_steps=cfg["steps"],
    noise_schedule="cosine",
    predict_xstart=True,
    rescale_timesteps=False,
    loss_type="MSE_MMD",
)
model = model.to(device)
sampler = Batch_Same_Sampler(diffusion)
base_lr = 1e-4
opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0)

loader = DataLoader(
    TensorDataset(torch.from_numpy(x_train_m11)),
    batch_size=min(cfg["bs"], n_train),
    shuffle=True,
    drop_last=False,
)

# Clean epoch-persisted iterator (fixes training.py:66 per-step DataLoader recreation bug)
model.train()
step = 0
while step < max_steps:
    for (xb,) in loader:
        xb = xb.to(device)
        t, _ = sampler.sample(xb.shape[0], device)
        opt.zero_grad()
        losses = diffusion.training_losses(model, xb, t)
        loss = losses["loss"].mean()
        if "mmd" in losses:
            loss = loss + cfg["alpha"] * losses["mmd"]
        loss.backward()
        opt.step()
        # Linear LR anneal matching training.py:87-93
        frac = 1.0 - (step + 1) / max(1, max_steps)
        for pg in opt.param_groups:
            pg["lr"] = base_lr * max(0.0, frac)
        step += 1
        if step >= max_steps:
            break

# Pure DDPM reverse sampling (use_ddim=False, clip_denoised=True matching sampling.py:5-22)
eval_ref_path = prep_dir / "test.npy"
n_gen = len(np.load(eval_ref_path)) if eval_ref_path.exists() else n_train
model.eval()
chunks = []
rem = n_gen
sample_bs = min(256, max(16, n_gen))
with torch.no_grad():
    while rem > 0:
        cur = min(sample_bs, rem)
        s = diffusion.p_sample_loop(model, (cur, seq_len, feat_dim), clip_denoised=True, device=device)
        chunks.append(s.detach().cpu().numpy())
        rem -= cur

syn_m11 = np.concatenate(chunks, axis=0)[:n_gen]
syn_01 = np.clip((syn_m11 + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
np.save(out_dir / "syn_windows.npy", syn_01)
torch.save({"model": model.state_dict(), "seed": seed, "steps": step, "cfg": cfg}, out_dir / "checkpoint.pt")
print(f"Saved PaD-TS synthetic bank {syn_01.shape} to {out_dir / 'syn_windows.npy'}")
PY

# 3. Emit canonical P01 evaluation receipt (non-circular metrics; avoids circular 7-vs-9 RBF-MMD VDS/FDDS)
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/evaluate.py" \
  --prepared-dir "${PREP_DIR}" \
  --syn-npy "${OUT_DIR}/syn_windows.npy" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p01_canonical_receipt.json"
