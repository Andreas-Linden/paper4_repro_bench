#!/usr/bin/env bash
set -euo pipefail

# Reproducible P03 runner for TabularARGN (mostlyai-engine) -> physical cohort CSVs + canonical receipt.
# Usage: ./run_P03_reference_cohorts.sh [cmapss|ptbxl|citi_bike|walmart] [seed] [workdir] [--smoke-synthetic]
DATASET="${1:-ptbxl}"
SEED="${2:-42}"
WORKDIR="${3:-./.runs/P03_tabularargn}"
EXTRA_PREP="${4:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${TABULARARGN_VENV:-./.venvs/tabularargn/venv}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/${DATASET}_seed${SEED}"

python3 "${ROOT_DIR}/pipelines/P03_reference_cohorts/prepare_data.py" \
  --dataset "${DATASET}" --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  echo "ERROR: TabularARGN venv not found at ${VENV_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/${DATASET}_seed${SEED}"
"${VENV_DIR}/bin/python" - "${WORKDIR}/data/${DATASET}" "${OUT_DIR}" "${SEED}" <<'PY'
import json, sys
from pathlib import Path
import pandas as pd
import mostlyai.engine as engine

prep_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
seed = int(sys.argv[3])
manifest = json.loads((prep_dir / "manifest.json").read_text())
w_max = int(manifest["schema"]["W"])
n_ent = int(manifest["n_entities"])

real_p = pd.read_csv(prep_dir / "real_parent.csv")
real_c = pd.read_csv(prep_dir / "real_child.csv")

engine.set_random_state(seed)
ws_p = out_dir / "ws_parent"
ws_c = out_dir / "ws_child"

# Always synthesize parent table (never copy real_parent.csv!)
engine.split(workspace_dir=ws_p, tgt_data=real_p.drop(columns=["entity_id"]))
engine.analyze(workspace_dir=ws_p)
engine.encode(workspace_dir=ws_p)
engine.train(workspace_dir=ws_p, max_epochs=50)
engine.generate(workspace_dir=ws_p, sample_size=n_ent)
syn_p = pd.read_parquet(ws_p / "SyntheticData")
syn_p.insert(0, "entity_id", range(100000, 100000 + len(syn_p)))
syn_p.to_csv(out_dir / "syn_parent.csv", index=False)

engine.split(
    workspace_dir=ws_c,
    tgt_data=real_c,
    ctx_data=real_p,
    tgt_context_key="entity_id",
    ctx_primary_key="entity_id",
)
engine.analyze(workspace_dir=ws_c)
engine.encode(workspace_dir=ws_c)
engine.train(workspace_dir=ws_c, max_epochs=50, max_sequence_window=max(w_max, 100))
engine.generate(workspace_dir=ws_c, ctx_data=syn_p)
syn_c = pd.read_parquet(ws_c / "SyntheticData")
syn_c.to_csv(out_dir / "syn_child.csv", index=False)
PY

python3 "${ROOT_DIR}/pipelines/P03_reference_cohorts/evaluate.py" \
  --prepared-dir "${WORKDIR}/data/${DATASET}" \
  --syn-parent "${OUT_DIR}/syn_parent.csv" \
  --syn-child "${OUT_DIR}/syn_child.csv" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p03_canonical_receipt.json"
