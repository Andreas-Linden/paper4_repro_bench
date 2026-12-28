#!/usr/bin/env bash
set -euo pipefail

# Reproducible runner for P06_contsg_synth (Synth-U / Synth-M) -> physical bank + dual evaluation receipt.
# Usage:
#   ./run_P06_contsg_synth.sh [synth-u|synth-m] [verbalts|tedit|text2motion|timeweaver|diffusets|wavestitch|bridge|timevqvae|ttscgan|t2s] [seed] [workdir]

DATASET="${1:-synth-u}"
MODEL="${2:-verbalts}"
SEED="${3:-0}"
WORKDIR="${4:-./.runs/P06_contsg_synth}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${CONTSG_VENV:-./.venvs/contsg_bench/venv}"
REPO_DIR="${CONTSG_REPO:-./.venvs/contsg_bench/repo}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/outputs/${DATASET}/${MODEL}_seed${SEED}"

# 1. Prepare and verify dataset with SHA-256 manifest
python3 "${ROOT_DIR}/pipelines/P06_contsg_synth/prepare_data.py" \
  --dataset "${DATASET}" \
  --out-dir "${WORKDIR}/data"

# 2. Verify LongCLIP root before running upstream contsg CLI
if [ -z "${LONGCLIP_ROOT:-}" ]; then
  echo "ERROR: Set LONGCLIP_ROOT to local checkout of zer0int/LongCLIP-GmP-ViT-L-14 before running upstream contsg." >&2
  exit 1
fi

if [ ! -x "${VENV_DIR}/bin/contsg" ]; then
  echo "ERROR: ConTSG-Bench venv not found at ${VENV_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

CONFIG_YAML="${REPO_DIR}/configs/generators/${MODEL}_${DATASET//-/_}.yaml"
if [ ! -f "${CONFIG_YAML}" ]; then
  echo "ERROR: Config not found: ${CONFIG_YAML}" >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/outputs/${DATASET}/${MODEL}_seed${SEED}"

# 3. Train & sample via upstream ConTSG-Bench CLI (CUDA GPU recommended)
"${VENV_DIR}/bin/contsg" train \
  --config "${CONFIG_YAML}" \
  --data-dir "${WORKDIR}/data/${DATASET}" \
  --output-dir "${OUT_DIR}" \
  --seed "${SEED}"

# 4. Run canonical dual-mode evaluator once generated bank `gen_samples.npy` (K, N, 128, F) is exported
if [ -f "${OUT_DIR}/gen_samples.npy" ]; then
  python3 "${ROOT_DIR}/pipelines/P06_contsg_synth/evaluate.py" \
    --real-test "${WORKDIR}/data/${DATASET}/test_ts.npy" \
    --gen-samples "${OUT_DIR}/gen_samples.npy" \
    --out-json "${OUT_DIR}/p06_canonical_receipt.json"
else
  echo "NOTE: Export (K, N, 128, F) physical samples to ${OUT_DIR}/gen_samples.npy to emit p06_canonical_receipt.json."
fi
