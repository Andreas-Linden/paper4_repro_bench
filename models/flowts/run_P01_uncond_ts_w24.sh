#!/usr/bin/env bash
set -euo pipefail

# Reproducible P01 runner for FlowTS (UNITES-Lab/FlowTS @ 1ec35fb1) with clean standalone Trainer replacing missing engine/.
# Explicitly pins hucfg_* flags (hucfg_t_sampling=logitnorm, hucfg_num_steps, hucfg_attention_rope_use, hucfg_lr),
# documents dead commented-out registers & SD3 alpha=3 unconditional shift, and scores via canonical P01/evaluate.py.
# Usage: ./run_P01_uncond_ts_w24.sh [stocks|etth1|energy|sines|mujoco|fmri] [seed] [workdir] [--smoke-synthetic]
DATASET="${1:-stocks}"
SEED="${2:-42}"
WORKDIR="${3:-./.runs/P01_flowts}"
EXTRA_PREP="${4:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${FLOWTS_VENV:-./.venvs/flowts/venv}"
REPO_DIR="${FLOWTS_REPO:-./.venvs/flowts/repo}"
TRAIN_STEPS="${FLOWTS_STEPS:-10000}"
TRACK="${P01_TRACK:-clean_chronological}"
PREP_DIR="${WORKDIR}/data/${DATASET}_w24_${TRACK}"

# Explicit hucfg_* configuration (FMTS.py defaults t_sampling to uniform and FullAttention RoPE to -1 if unset)
export hucfg_t_sampling="${hucfg_t_sampling:-logitnorm}"
export hucfg_num_steps="${hucfg_num_steps:-100}"
export hucfg_attention_rope_use="${hucfg_attention_rope_use:-1}"
export hucfg_lr="${hucfg_lr:-1e-3}"
export hucfg_Kscale="${hucfg_Kscale:-0.03125}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/${DATASET}_${TRACK}_seed${SEED}"

# 1. Prepare canonical P01 split + SHA-256 manifest
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/prepare_data.py" \
  --dataset "${DATASET}" --window-len 24 --track "${TRACK}" --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ] || [ ! -d "${REPO_DIR}/FMTS" ]; then
  echo "ERROR: FlowTS venv/repo not found at ${VENV_DIR} / ${REPO_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/${DATASET}_${TRACK}_seed${SEED}"

# 2. Standalone clean PyTorch Trainer wrapping FM_TS (replacing missing engine/solver.py)
"${VENV_DIR}/bin/python" - "${REPO_DIR}/FMTS" "${PREP_DIR}" "${OUT_DIR}" "${DATASET}" "${SEED}" "${TRAIN_STEPS}" <<'PY'
import json, os, random, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

fmts_dir = Path(sys.argv[1]).resolve()
prep_dir = Path(sys.argv[2]).resolve()
out_dir = Path(sys.argv[3]).resolve()
dataset = sys.argv[4]
seed = int(sys.argv[5])
max_steps = int(sys.argv[6])

sys.path.insert(0, str(fmts_dir))
from Models.interpretable_diffusion.FMTS import FM_TS
from ema_pytorch import EMA

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

x_train_01 = np.load(prep_dir / "train.npy").astype(np.float32)
n_train, seq_len, feat_dim = x_train_01.shape
x_train_m11 = x_train_01 * 2.0 - 1.0

# Match FMTS/Config/*.yaml architecture specs (note: transformer.py keeps Attention Registers commented out)
ARCH = {
    "sines":  dict(n_layer_enc=1, n_layer_dec=2, d_model=64, bs=128, ks=1),
    "stocks": dict(n_layer_enc=2, n_layer_dec=2, d_model=64, bs=64,  ks=1),
    "etth1":  dict(n_layer_enc=3, n_layer_dec=2, d_model=64, bs=128, ks=1),
    "mujoco": dict(n_layer_enc=3, n_layer_dec=2, d_model=64, bs=128, ks=1),
    "energy": dict(n_layer_enc=4, n_layer_dec=3, d_model=96, bs=64,  ks=1),
    "fmri":   dict(n_layer_enc=4, n_layer_dec=4, d_model=96, bs=64,  ks=5),
}
cfg = ARCH.get(dataset, ARCH["stocks"])
if n_train < 256:
    max_steps = min(max_steps, 50)
    os.environ["hucfg_num_steps"] = str(min(int(os.environ.get("hucfg_num_steps", "100")), 20))
    cfg = {**cfg, "bs": min(cfg["bs"], max(8, n_train // 2))}

model = FM_TS(
    seq_length=seq_len,
    feature_size=feat_dim,
    n_layer_enc=cfg["n_layer_enc"],
    n_layer_dec=cfg["n_layer_dec"],
    d_model=cfg["d_model"],
    n_heads=4,
    mlp_hidden_times=4,
    attn_pd=0.0,
    resid_pd=0.0,
    kernel_size=cfg["ks"],
    padding_size=0,
).to(device)

ema = EMA(model, beta=0.995, update_every=10).to(device)
lr = float(os.environ.get("hucfg_lr", "1e-3"))
opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.96), weight_decay=1e-4)
loader = DataLoader(
    TensorDataset(torch.from_numpy(x_train_m11)),
    batch_size=min(cfg["bs"], n_train),
    shuffle=True,
    drop_last=False,
)

# Train velocity field v = z1 - z0 with Logit-Normal(0,1) t-sampling (via hucfg_t_sampling=logitnorm)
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

# Sample via FMTS.sample() (uses SD3 hyperbolic shift alpha=3, NOT Paper Alg. 1 t^k)
eval_ref_path = prep_dir / "test.npy"
n_gen = len(np.load(eval_ref_path)) if eval_ref_path.exists() else n_train
ema.ema_model.eval()
chunks = []
rem = n_gen
sample_bs = min(256, max(16, n_gen))
with torch.no_grad():
    while rem > 0:
        cur = min(sample_bs, rem)
        s = ema.ema_model.sample((cur, seq_len, feat_dim))
        chunks.append(s.detach().cpu().numpy())
        rem -= cur

syn_m11 = np.concatenate(chunks, axis=0)[:n_gen]
syn_01 = np.clip((syn_m11 + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
np.save(out_dir / "syn_windows.npy", syn_01)
meta = {
    "seed": seed,
    "steps": step,
    "hucfg_t_sampling": os.environ["hucfg_t_sampling"],
    "hucfg_num_steps": int(os.environ["hucfg_num_steps"]),
    "hucfg_attention_rope_use": int(os.environ["hucfg_attention_rope_use"]),
    "hucfg_lr": lr,
    "uncond_sampler_shift": "SD3 alpha=3 (FMTS.py:38,59-69)",
    "attention_registers_active": False,
}
(out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "meta": meta}, out_dir / "checkpoint.pt")
print(f"Saved FlowTS synthetic bank {syn_01.shape} to {out_dir / 'syn_windows.npy'}")
PY

# 3. Emit canonical P01 evaluation receipt (zero TF1 legacy evaluators)
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/evaluate.py" \
  --prepared-dir "${PREP_DIR}" \
  --syn-npy "${OUT_DIR}/syn_windows.npy" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p01_canonical_receipt.json"
