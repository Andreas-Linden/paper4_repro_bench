#!/usr/bin/env bash
set -euo pipefail

# Reproducible P01 runner for ImagenTime (azencot-group/ImagenTime @ f372626e, CC BY-NC-SA 4.0 Non-Commercial).
# Bypasses missing data/ Drive imports, fixes img_transformations.py:123 .cuda(), properly seeds NumPy/Torch/Python,
# removes test-metric checkpointing leakage, uses 18-step EDM Heun (35 NFE), and scores via canonical P01/evaluate.py.
# Usage: ./run_P01_uncond_ts_w24.sh [stocks|etth1|energy|sines|mujoco|fmri] [seed] [workdir] [--smoke-synthetic]
DATASET="${1:-stocks}"
SEED="${2:-42}"
WORKDIR="${3:-./.runs/P01_imagentime}"
EXTRA_PREP="${4:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${IMAGENTIME_VENV:-./.venvs/imagentime/venv}"
REPO_DIR="${IMAGENTIME_REPO:-./.venvs/imagentime/repo}"
EPOCHS="${IMAGENTIME_EPOCHS:-400}"
TRACK="${P01_TRACK:-clean_chronological}"
PREP_DIR="${WORKDIR}/data/${DATASET}_w24_${TRACK}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/${DATASET}_${TRACK}_seed${SEED}"

# 1. Prepare canonical P01 split + SHA-256 manifest
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/prepare_data.py" \
  --dataset "${DATASET}" --window-len 24 --track "${TRACK}" --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ] || [ ! -d "${REPO_DIR}" ]; then
  echo "ERROR: ImagenTime venv/repo not found at ${VENV_DIR} / ${REPO_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/${DATASET}_${TRACK}_seed${SEED}"

# 2. Direct ImagenTime DelayEmbedder + EDMPrecond(DhariwalUNet) + LitEma training (no data/ Drive imports, no test peeking)
"${VENV_DIR}/bin/python" - "${REPO_DIR}" "${PREP_DIR}" "${OUT_DIR}" "${DATASET}" "${SEED}" "${EPOCHS}" <<'PY'
import json, random, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

repo_dir = Path(sys.argv[1]).resolve()
prep_dir = Path(sys.argv[2]).resolve()
out_dir = Path(sys.argv[3]).resolve()
dataset = sys.argv[4]
seed = int(sys.argv[5])
epochs = int(sys.argv[6])

sys.path.insert(0, str(repo_dir))
from models.model import ImagenTime
from models.sampler import DiffusionProcess

# Fix discarded np.random.default_rng(args.seed) at run_unconditional.py:121
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

x_train_01 = np.load(prep_dir / "train.npy").astype(np.float32)  # (N, 24, D) in [0, 1]
n_train, seq_len, feat_dim = x_train_01.shape

# Match configs/unconditional/{stocks,energy,mujoco,sine}.yaml (8x8 DelayEmbedder n=8, m=3, 18 Heun steps = 35 NFE)
ARCH = {
    "sines":  dict(unet_channels=128, ch_mult=[1, 2, 2, 2], bs=128),
    "stocks": dict(unet_channels=128, ch_mult=[1, 2, 2, 2], bs=128),
    "etth1":  dict(unet_channels=128, ch_mult=[1, 2, 2, 2], bs=128),
    "mujoco": dict(unet_channels=64,  ch_mult=[1, 2, 2, 2], bs=128),
    "energy": dict(unet_channels=128, ch_mult=[1, 2, 2, 4], bs=128),
    "fmri":   dict(unet_channels=128, ch_mult=[1, 2, 2, 4], bs=64),
}
cfg = ARCH.get(dataset, ARCH["stocks"])
diff_steps = 18
if n_train < 256:
    epochs = min(epochs, 5)
    diff_steps = 6
    cfg = {**cfg, "unet_channels": 32, "ch_mult": [1, 2], "bs": min(cfg["bs"], max(8, n_train // 2))}

args = SimpleNamespace(
    device=str(device),
    seq_len=seq_len,
    input_channels=feat_dim,
    img_resolution=8,
    delay=3,
    embedding=8,
    use_stft=False,
    unet_channels=cfg["unet_channels"],
    ch_mult=cfg["ch_mult"],
    attn_resolution=[8, 4, 2],
    diffusion_steps=diff_steps,
    ema=True,
    ema_warmup=100,
    lr=1e-4,
    weight_decay=1e-5,
)

model = ImagenTime(args=args, device=device).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
loader = DataLoader(
    TensorDataset(torch.from_numpy(x_train_01)),
    batch_size=min(cfg["bs"], n_train),
    shuffle=True,
    drop_last=False,
)

# Fixed-budget training (eliminates run_unconditional.py:81-113 test-metric checkpoint selection leakage)
for epoch in range(epochs):
    model.train()
    for (xb,) in loader:
        xb = xb.to(device)
        x_img = model.ts_to_img(xb)
        opt.zero_grad()
        loss = model.loss_fn(x_img)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.on_train_batch_end()

# Deterministic 2nd-order Heun ODE sampling (2*N - 1 = 35 NFEs for N=18) under EMA scope
eval_ref_path = prep_dir / "test.npy"
n_gen = len(np.load(eval_ref_path)) if eval_ref_path.exists() else n_train
model.eval()
process = DiffusionProcess(args, model.net, (feat_dim, args.img_resolution, args.img_resolution))
chunks = []
rem = n_gen
sample_bs = min(256, max(16, n_gen))
with torch.no_grad():
    with model.ema_scope():
        # Prime DelayEmbedder.img_shape using a dummy tensor of target seq_len
        _ = model.ts_to_img(torch.zeros((1, seq_len, feat_dim), device=device))
        while rem > 0:
            cur = min(sample_bs, rem)
            x_img_gen = process.sampling(sampling_number=cur)
            x_ts_gen = model.img_to_ts(x_img_gen)
            chunks.append(x_ts_gen.detach().cpu().numpy())
            rem -= cur

syn_01 = np.clip(np.concatenate(chunks, axis=0)[:n_gen], 0.0, 1.0).astype(np.float32)
np.save(out_dir / "syn_windows.npy", syn_01)
torch.save({"model": model.state_dict(), "seed": seed, "epochs": epochs}, out_dir / "checkpoint.pt")
print(f"Saved ImagenTime synthetic bank {syn_01.shape} to {out_dir / 'syn_windows.npy'}")
PY

# 3. Emit canonical P01 evaluation receipt (zero TF1 legacy evaluators)
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/evaluate.py" \
  --prepared-dir "${PREP_DIR}" \
  --syn-npy "${OUT_DIR}/syn_windows.npy" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p01_canonical_receipt.json"
