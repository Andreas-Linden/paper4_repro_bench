#!/usr/bin/env bash
set -euo pipefail

# Continuous-only P03 CMAPSS companion runner for TimeBridge (JinseongP/TimeBridge @ 023a0aa9, MIT).
# SCOPE NOTE: TimeBridge supports ONLY fixed-length continuous multivariate windows (zero categorical / parent /
# variable-length support). On P03 CMAPSS, it models only the 6 continuous sensors (s_2, s_3, s_4, s_7, s_11, s_12)
# over fixed window W (padded/truncated to manifest W), while op_regime and engine_cluster are sampled independently
# from empirical marginals purely for schema completeness (clearly tagged continuous_only_companion).
# Usage: ./run_P03_reference_cohorts_cmapss.sh [seed] [workdir] [--smoke-synthetic]
SEED="${1:-42}"
WORKDIR="${2:-./.runs/P03_timebridge_cmapss}"
EXTRA_PREP="${3:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${TIMEBRIDGE_VENV:-./.venvs/timebridge/venv}"
REPO_DIR="${TIMEBRIDGE_REPO:-./.venvs/timebridge/repo}"
TRAIN_STEPS="${TIMEBRIDGE_STEPS:-5000}"
PRIOR_MODE="${TIMEBRIDGE_PRIOR:-gp}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/cmapss_${PRIOR_MODE}_seed${SEED}"

# 1. Prepare canonical P03 CMAPSS cohort
python3 "${ROOT_DIR}/pipelines/P03_reference_cohorts/prepare_data.py" \
  --dataset cmapss --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ] || [ ! -d "${REPO_DIR}" ]; then
  echo "ERROR: TimeBridge venv/repo not found at ${VENV_DIR} / ${REPO_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

PREP_DIR="${WORKDIR}/data/cmapss"
OUT_DIR="${WORKDIR}/out/cmapss_${PRIOR_MODE}_seed${SEED}"

# 2. Train fixed-window continuous-only TimeBridge on CMAPSS sensors & export physical cohort CSVs
"${VENV_DIR}/bin/python" - "${REPO_DIR}" "${PREP_DIR}" "${OUT_DIR}" "${SEED}" "${TRAIN_STEPS}" "${PRIOR_MODE}" <<'PY'
import json, random, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

repo_dir = Path(sys.argv[1]).resolve()
prep_dir = Path(sys.argv[2]).resolve()
out_dir = Path(sys.argv[3]).resolve()
seed = int(sys.argv[4])
max_steps = int(sys.argv[5])
prior_mode = sys.argv[6]

sys.path.insert(0, str(repo_dir))
from Models.bridge_diffusion.bridge_karras_diffusion import Diffusion_TS as TimeBridgeModel
from Models.bridge_diffusion.model_utils import gp as build_gp_prior
from ema_pytorch import EMA

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
rng = np.random.default_rng(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
manifest = json.loads((prep_dir / "manifest.json").read_text(encoding="utf-8"))
cont_cols = manifest["schema"]["cont_cols"]
cat_cols = manifest["schema"]["cat_cols"]
parent_cols = manifest["schema"]["parent_cols"]
time_col = manifest["schema"]["time_col"]
target_col = manifest["schema"]["target_col"]
W = int(manifest["schema"]["W"])

real_p = pd.read_csv(prep_dir / "real_parent.csv")
real_c = pd.read_csv(prep_dir / "real_child.csv").sort_values(["entity_id", time_col])

# Pack continuous sensors into fixed (N, W, D) with last-value carry-forward padding; record empirical lengths
ent_ids = real_p["entity_id"].tolist()
lengths = []
mats = []
for eid in ent_ids:
    sub = real_c[real_c["entity_id"] == eid]
    arr = sub[cont_cols].to_numpy(dtype=np.float32)
    L = min(len(arr), W)
    lengths.append(L)
    buf = np.zeros((W, len(cont_cols)), dtype=np.float32)
    buf[:L] = arr[:L]
    if L < W and L > 0:
        buf[L:] = arr[L - 1]
    mats.append(buf)

X_phys = np.stack(mats, axis=0)  # (N, W, D)
lo = X_phys.min(axis=(0, 1), keepdims=True)
hi = X_phys.max(axis=(0, 1), keepdims=True)
span = np.where((hi - lo) > 1e-8, hi - lo, 1.0)
X_m11 = ((X_phys - lo) / span) * 2.0 - 1.0

n_ent, seq_len, feat_dim = X_m11.shape
bs = min(32, max(8, n_ent // 2))
sampling_steps = 40
if n_ent < 128:
    max_steps = min(max_steps, 40)
    sampling_steps = 10

x_t = torch.from_numpy(X_m11)
prior_info = None
if prior_mode == "gp":
    mean_gp, kernels_gp = build_gp_prior(x_t, kernel_type="rbf", var=1.0, device=device)
    prior_info = (mean_gp.to(device), kernels_gp.to(device))

model = TimeBridgeModel(
    seq_length=seq_len,
    feature_size=feat_dim,
    n_layer_enc=2,
    n_layer_dec=2,
    d_model=64,
    timesteps=500,
    sampling_timesteps=sampling_steps,
    loss_type="l1",
    beta_schedule="real-uniform",
    n_heads=4,
    mlp_hidden_times=4,
    kernel_size=1,
    padding_size=0,
    use_ff=True,
    sigma_data=0.5,
    sigma_min=0.002,
    sigma_max=1.0,
    pred_mode="vp",
    sampler="sde",
    prior=prior_mode,
    use_img_transform=False,
).to(device)

ema = EMA(model, beta=0.995, update_every=10).to(device)
opt = torch.optim.Adam(model.parameters(), lr=8e-4, betas=(0.9, 0.96))
loader = DataLoader(TensorDataset(x_t), batch_size=bs, shuffle=True, drop_last=False)

model.train()
step = 0
while step < max_steps:
    for (xb,) in loader:
        xb = xb.to(device)
        opt.zero_grad()
        loss = model(xb, target=xb, prior_info=prior_info)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update()
        step += 1
        if step >= max_steps:
            break

ema.ema_model.eval()
chunks = []
rem = n_ent
with torch.no_grad():
    while rem > 0:
        cur = min(64, rem)
        s, _, _ = ema.ema_model.generate_mts(batch_size=cur, prior_info=prior_info)
        chunks.append(s.detach().cpu().numpy())
        rem -= cur

syn_m11 = np.concatenate(chunks, axis=0)[:n_ent]
syn_phys = ((np.clip(syn_m11, -1.0, 1.0) + 1.0) * 0.5) * span + lo

# Synthesize fresh parent IDs & empirical marginal categoricals (never copy real_parent.csv verbatim!)
syn_p_rows = []
syn_c_rows = []
emp_lengths = rng.choice(lengths, size=n_ent, replace=True)
for idx in range(n_ent):
    syn_eid = 200000 + idx
    p_row = {"entity_id": syn_eid}
    for pc in parent_cols:
        p_row[pc] = rng.choice(real_p[pc].to_numpy())
    if target_col in real_p.columns:
        p_row[target_col] = int(rng.choice(real_p[target_col].to_numpy()))
    syn_p_rows.append(p_row)
    L = int(emp_lengths[idx])
    for t in range(L):
        c_row = {"entity_id": syn_eid, time_col: t}
        for d_i, col in enumerate(cont_cols):
            c_row[col] = float(syn_phys[idx, t, d_i])
        for cc in cat_cols:
            c_row[cc] = rng.choice(real_c[cc].to_numpy())
        syn_c_rows.append(c_row)

pd.DataFrame(syn_p_rows).to_csv(out_dir / "syn_parent.csv", index=False)
pd.DataFrame(syn_c_rows).to_csv(out_dir / "syn_child.csv", index=False)
(out_dir / "companion_scope.json").write_text(json.dumps({
    "model": "TimeBridge (continuous-only companion)",
    "modeled_cols": cont_cols,
    "marginal_stub_cols": cat_cols + parent_cols,
    "note": "TimeBridge models only continuous sensors over fixed W; discrete op_regime/parent columns are unconditioned marginal draws."
}, indent=2), encoding="utf-8")
print(f"Saved TimeBridge continuous-only CMAPSS cohort ({n_ent} entities) to {out_dir}")
PY

# 3. Emit canonical P03 evaluation receipt
python3 "${ROOT_DIR}/pipelines/P03_reference_cohorts/evaluate.py" \
  --prepared-dir "${PREP_DIR}" \
  --syn-parent "${OUT_DIR}/syn_parent.csv" \
  --syn-child "${OUT_DIR}/syn_child.csv" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p03_canonical_receipt.json"
