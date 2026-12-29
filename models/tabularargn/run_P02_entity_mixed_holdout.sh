#!/usr/bin/env bash
set -euo pipefail

# Reproducible P02 runner for TabularARGN (mostlyai-engine) -> physical parent/child CSVs + canonical evaluation receipt.
# Usage: ./run_P02_entity_mixed_holdout.sh [rossmann|airbnb|berka] [seed] [workdir] [--smoke-synthetic]
DATASET="${1:-rossmann}"
SEED="${2:-42}"
WORKDIR="${3:-./.runs/P02_tabularargn}"
EXTRA_PREP="${4:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${TABULARARGN_VENV:-./.venvs/tabularargn/venv}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/${DATASET}_seed${SEED}"

# 1. Prepare canonical ENTITY_HOLDOUT split + SHA-256 manifest
python3 "${ROOT_DIR}/pipelines/P02_entity_mixed_holdout/prepare_data.py" \
  --dataset "${DATASET}" --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  echo "ERROR: TabularARGN venv not found at ${VENV_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/${DATASET}_seed${SEED}"
# 2. Fit fresh parent + sequential child TabularARGN models strictly on train_parent/train_child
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
n_test = int(manifest["test_entities"])

tr_p = pd.read_csv(prep_dir / "train_parent.csv")
tr_c = pd.read_csv(prep_dir / "train_child.csv")

engine.set_random_state(seed)
ws_p = out_dir / "ws_parent"
ws_c = out_dir / "ws_child"

# Stage A: Unconditional parent table
engine.split(workspace_dir=ws_p, tgt_data=tr_p.drop(columns=["entity_id"]))
engine.analyze(workspace_dir=ws_p)
engine.encode(workspace_dir=ws_p)
engine.train(workspace_dir=ws_p, max_epochs=50)
engine.generate(workspace_dir=ws_p, sample_size=n_test)
syn_p = pd.read_parquet(ws_p / "SyntheticData")
syn_p.insert(0, "entity_id", range(100000, 100000 + len(syn_p)))
syn_p.to_csv(out_dir / "syn_parent.csv", index=False)

# Stage B: Sequential child table conditioned on parent context
engine.split(
    workspace_dir=ws_c,
    tgt_data=tr_c,
    ctx_data=tr_p,
    tgt_context_key="entity_id",
    ctx_primary_key="entity_id",
)
engine.analyze(workspace_dir=ws_c)
engine.encode(workspace_dir=ws_c)
engine.train(workspace_dir=ws_c, max_epochs=50, max_sequence_window=max(w_max, 64))
engine.generate(workspace_dir=ws_c, ctx_data=syn_p)
syn_c = pd.read_parquet(ws_c / "SyntheticData")
syn_c.to_csv(out_dir / "syn_child.csv", index=False)
PY

# 3. Emit canonical repaired P02 evaluation receipt
python3 "${ROOT_DIR}/pipelines/P02_entity_mixed_holdout/evaluate.py" \
  --prepared-dir "${WORKDIR}/data/${DATASET}" \
  --syn-parent "${OUT_DIR}/syn_parent.csv" \
  --syn-child "${OUT_DIR}/syn_child.csv" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p02_canonical_receipt.json"
