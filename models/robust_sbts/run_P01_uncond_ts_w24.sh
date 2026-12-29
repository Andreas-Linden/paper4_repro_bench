#!/usr/bin/env bash
set -euo pipefail

# Reproducible P01 runner for Robust SBTS standalone multivariate Markovian core (alexouadi/SBTS @ b42c0d72).
# Fixes: bypasses utils/data_loading.py:64 [::-1] reversal via canonical ascending P01 splits, applies train-only
# Section 6 increment scaling, samples initial states X_{t0} empirically from train windows (not fixed X[0,0]),
# seeds RNG deterministically, and evaluates via canonical pipelines/P01_uncond_ts_w24/evaluate.py (zero independent MinMax).
# Usage: ./run_P01_uncond_ts_w24.sh [stocks|etth1|energy|sines|mujoco|fmri] [seed] [workdir] [--smoke-synthetic]
DATASET="${1:-stocks}"
SEED="${2:-42}"
WORKDIR="${3:-./.runs/P01_robust_sbts}"
EXTRA_PREP="${4:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${ROBUST_SBTS_VENV:-./.venvs/robust_sbts/venv}"
REPO_DIR="${ROBUST_SBTS_REPO:-./.venvs/robust_sbts/repo}"
TRACK="${P01_TRACK:-clean_chronological}"
MARKOV_ORDER="${SBTS_K:-3}"
BANDWIDTH="${SBTS_H:-1.5}"
N_PI="${SBTS_N_PI:-10}"
DELTATI="${SBTS_DELTATI:-0.05}"
PREP_DIR="${WORKDIR}/data/${DATASET}_w24_${TRACK}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/${DATASET}_${TRACK}_K${MARKOV_ORDER}_seed${SEED}"

# 1. Prepare canonical ascending P01 split + SHA-256 manifest (explicitly disabling [::-1] reversal)
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/prepare_data.py" \
  --dataset "${DATASET}" --window-len 24 --track "${TRACK}" --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ] || [ ! -d "${REPO_DIR}" ]; then
  echo "ERROR: Robust SBTS venv/repo not found at ${VENV_DIR} / ${REPO_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/${DATASET}_${TRACK}_K${MARKOV_ORDER}_seed${SEED}"

# 2. Simulate multivariate Markovian SBTS trajectories in train-only scaled coordinates & invert to [0, 1]
"${VENV_DIR}/bin/python" - "${REPO_DIR}" "${PREP_DIR}" "${OUT_DIR}" "${SEED}" "${MARKOV_ORDER}" "${BANDWIDTH}" "${N_PI}" "${DELTATI}" <<'PY'
import json, math, sys
from pathlib import Path
import numba as nb
import numpy as np

repo_dir = Path(sys.argv[1]).resolve()
prep_dir = Path(sys.argv[2]).resolve()
out_dir = Path(sys.argv[3]).resolve()
seed = int(sys.argv[4])
K = int(sys.argv[5])
h_base = float(sys.argv[6])
N_pi = int(sys.argv[7])
deltati = float(sys.argv[8])

sys.path.insert(0, str(repo_dir))
from models.sbts_multi_markovian import simulate_kernel_vectorized_mark

@nb.jit(nopython=True)
def _seed_numba(s):
    np.random.seed(s)

np.random.seed(seed)
_seed_numba(seed)
rng = np.random.default_rng(seed)

# Canonical ascending P01 train windows in [0, 1] (zero [::-1] reversal)
x_train_01 = np.load(prep_dir / "train.npy").astype(np.float64)  # (M, W, D)
M, W, D = x_train_01.shape
eval_ref_path = prep_dir / "test.npy"
n_gen = len(np.load(eval_ref_path)) if eval_ref_path.exists() else M

# Section 6 train-only increment-volatility standardization: scale increments to match sqrt(deltati)
dx_train = np.diff(x_train_01, axis=1)  # (M, W-1, D)
sigma_r = np.std(dx_train, axis=(0, 1))
sigma_r = np.where(sigma_r > 1e-6, sigma_r, 1.0)
scale_vec = math.sqrt(deltati) / sigma_r  # (D,)
mu0 = np.mean(x_train_01[:, 0:1, :], axis=0, keepdims=True)  # (1, 1, D)
X_scaled = (x_train_01 - mu0) * scale_vec[None, None, :]  # (M, W, D)

# Scale bandwidth gracefully with dimension sqrt(D) for isotropic L2 kernel
h_eff = h_base * math.sqrt(float(D)) * math.sqrt(deltati)
N_steps = W - 1

# Upstream simulate_kernel_vectorized_mark hardcodes X_ = X[0, 0].copy() (line 64).
# To preserve empirical initial distribution p(X_{t0}) without collapsing all paths to row 0,
# swap each drawn empirical initial row into index 0 of a shallow view per trajectory.
syn_scaled = np.zeros((n_gen, W, D), dtype=np.float64)
init_indices = rng.integers(0, M, size=n_gen)
X_work = X_scaled.copy()
for m_idx in range(n_gen):
    r0 = int(init_indices[m_idx])
    if r0 != 0:
        tmp = X_work[0].copy()
        X_work[0] = X_work[r0]
        X_work[r0] = tmp
    path = simulate_kernel_vectorized_mark(N_steps, M, D, K, X_work, N_pi, h_eff, deltati)
    syn_scaled[m_idx] = path
    if r0 != 0:
        X_work[r0] = X_work[0]
        X_work[0] = tmp

# Invert train-only Section 6 scaling back to physical [0, 1] P01 observation domain
syn_01 = np.clip(syn_scaled / scale_vec[None, None, :] + mu0, 0.0, 1.0).astype(np.float32)
np.save(out_dir / "syn_windows.npy", syn_01)
(out_dir / "sbts_run_meta.json").write_text(json.dumps({
    "seed": seed,
    "K": K,
    "h_base": h_base,
    "h_eff": h_eff,
    "N_pi": N_pi,
    "deltati": deltati,
    "M_train": M,
    "n_gen": n_gen,
    "W": W,
    "D": D,
    "reverse_time_disabled": True,
    "empirical_init_sampling": True,
}, indent=2), encoding="utf-8")
print(f"Saved Robust SBTS synthetic bank {syn_01.shape} to {out_dir / 'syn_windows.npy'}")
PY

# 3. Emit canonical P01 evaluation receipt (strictly avoiding upstream independent real/syn MinMax)
python3 "${ROOT_DIR}/pipelines/P01_uncond_ts_w24/evaluate.py" \
  --prepared-dir "${PREP_DIR}" \
  --syn-npy "${OUT_DIR}/syn_windows.npy" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p01_canonical_receipt.json"
