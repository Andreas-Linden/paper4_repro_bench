#!/usr/bin/env bash
set -euo pipefail

# Reproducible runner for P07_marathonts_open12 (Linux CUDA required for full benchmark parity).
# Explicitly refuses native macOS execution unless ALLOW_DARWIN_NONCANONICAL=1 is set.

if [ "$(uname -s)" = "Darwin" ] && [ "${ALLOW_DARWIN_NONCANONICAL:-0}" != "1" ]; then
  echo "ERROR: Native macOS Darwin triggers silent GBDT fallback (sklearn) and drops task ms_h24 (models.py:337-345)." >&2
  echo "Run on Linux CUDA / Docker, or pass ALLOW_DARWIN_NONCANONICAL=1 only for debugging." >&2
  exit 1
fi

DATASET="${1:-ett}"
PROFILE="${2:-min}"
WORKDIR="${3:-./.runs/P07_marathonts_open12}"
CORE_VENV="${MARATHONTS_CORE_VENV:-./.venvs/marathonts/venv_core}"
TSGM_VENV="${MARATHONTS_TSGM_VENV:-./.venvs/marathonts/venv_tsgm}"
DIFFTS_DIR="${MARATHONTS_DIFFTS_DIR:-./.venvs/marathonts/Diffusion-TS}"

if [ ! -x "${CORE_VENV}/bin/python" ]; then
  echo "ERROR: MarathonTS core venv not found at ${CORE_VENV}. Run env_setup.sh first." >&2
  exit 1
fi

mkdir -p "${WORKDIR}"

# Run strictly the 12 open end-to-end methods (no frozen proprietary zypl.ai Parquet carryovers)
export BENCH_GBDT_BACKEND=xgboost
export DIFFUSION_TS_REPO="${DIFFTS_DIR}"
export TSGM_PYTHON="${TSGM_VENV}/bin/python"

"${CORE_VENV}/bin/python" -m marathonts.bench.run \
  --profile "${PROFILE}" \
  --datasets "${DATASET}" \
  --out-dir "${WORKDIR}/${DATASET}_${PROFILE}" \
  --no-frozen
