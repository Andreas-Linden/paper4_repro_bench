#!/usr/bin/env bash
set -euo pipefail

# Reproducible P02 runner for SDV PARSynthesizer (single-table denormalized context + sequence).
DATASET="${1:-rossmann}"
SEED="${2:-42}"
WORKDIR="${3:-./.runs/P02_sdv_par}"
EXTRA_PREP="${4:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${SDV_PAR_VENV:-./.venvs/sdv_par/venv}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/${DATASET}_seed${SEED}"
python3 "${ROOT_DIR}/pipelines/P02_entity_mixed_holdout/prepare_data.py" \
  --dataset "${DATASET}" --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  echo "ERROR: SDV PAR venv not found at ${VENV_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/${DATASET}_seed${SEED}"
"${VENV_DIR}/bin/python" - "${WORKDIR}/data/${DATASET}" "${OUT_DIR}" "${SEED}" <<'PY'
import json, random, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sdv.metadata import Metadata
from sdv.sequential import PARSynthesizer

prep_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
seed = int(sys.argv[3])
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

manifest = json.loads((prep_dir / "manifest.json").read_text())
spec = manifest["schema"]
n_test = int(manifest["test_entities"])

tr_p = pd.read_csv(prep_dir / "train_parent.csv")
tr_c = pd.read_csv(prep_dir / "train_child.csv")
ctx_cols = [c for c in tr_p.columns if c != "entity_id"]
merged = tr_c.merge(tr_p, on="entity_id", how="inner").sort_values(["entity_id", spec["time_col"]])

meta = Metadata.detect_from_dataframe(merged)
meta.update_column(column_name="entity_id", sdtype="id")
meta.set_sequence_key(column_name="entity_id")
meta.set_sequence_index(column_name=spec["time_col"])

synth = PARSynthesizer(meta, context_columns=ctx_cols, epochs=128, verbose=True)
synth.fit(merged)
syn_merged = synth.sample(num_sequences=n_test)

syn_p = syn_merged[["entity_id"] + ctx_cols].drop_duplicates(subset=["entity_id"]).reset_index(drop=True)
syn_c = syn_merged[["entity_id", spec["time_col"]] + spec["cont_cols"] + spec["cat_cols"]].copy()
syn_p.to_csv(out_dir / "syn_parent.csv", index=False)
syn_c.to_csv(out_dir / "syn_child.csv", index=False)
PY

python3 "${ROOT_DIR}/pipelines/P02_entity_mixed_holdout/evaluate.py" \
  --prepared-dir "${WORKDIR}/data/${DATASET}" \
  --syn-parent "${OUT_DIR}/syn_parent.csv" \
  --syn-child "${OUT_DIR}/syn_child.csv" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p02_canonical_receipt.json"
