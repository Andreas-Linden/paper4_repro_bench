#!/usr/bin/env bash
set -euo pipefail

# Reproducible P02 runner for REaLTabFormer (worldbank/REaLTabFormer @ 73f23964) with integer/categorical dates.
DATASET="${1:-rossmann}"
SEED="${2:-42}"
WORKDIR="${3:-./.runs/P02_realtabformer}"
EXTRA_PREP="${4:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${RTF_VENV:-./.venvs/realtabformer/venv}"

mkdir -p "${WORKDIR}/data" "${WORKDIR}/out/${DATASET}_seed${SEED}"
python3 "${ROOT_DIR}/pipelines/P02_entity_mixed_holdout/prepare_data.py" \
  --dataset "${DATASET}" --out-dir "${WORKDIR}/data" --seed "${SEED}" ${EXTRA_PREP}

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  echo "ERROR: REaLTabFormer venv not found at ${VENV_DIR}. Run env_setup.sh first." >&2
  exit 1
fi

OUT_DIR="${WORKDIR}/out/${DATASET}_seed${SEED}"
# NOTE: Dates are passed as nonnegative integer `step` (never datetime64) to avoid rtf_sampler.py:332 mirror-folding.
"${VENV_DIR}/bin/python" - "${WORKDIR}/data/${DATASET}" "${OUT_DIR}" "${SEED}" <<'PY'
import json, sys
from pathlib import Path
import pandas as pd
from realtabformer import REaLTabFormer

prep_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
seed = int(sys.argv[3])
manifest = json.loads((prep_dir / "manifest.json").read_text())
n_test = int(manifest["test_entities"])

tr_p = pd.read_csv(prep_dir / "train_parent.csv")
tr_c = pd.read_csv(prep_dir / "train_child.csv")

# 1. Fit parent tabular GPT-2 (pass gen_kwargs={} and disable broken save_full_every_epoch)
parent_model = REaLTabFormer(model_type="tabular", epochs=50, random_state=seed, save_full_every_epoch=0)
parent_model.fit(tr_p.drop(columns=["entity_id"]), gen_kwargs={})
syn_p = parent_model.sample(n_samples=n_test)
syn_p.insert(0, "entity_id", range(100000, 100000 + len(syn_p)))
syn_p.to_csv(out_dir / "syn_parent.csv", index=False)

# 2. Fit relational Seq2Seq child model with output_max_length=None & train_size=0.8
child_model = REaLTabFormer(
    model_type="relational",
    epochs=50,
    output_max_length=None,
    random_state=seed,
    save_full_every_epoch=0,
)
child_model.fit(df=tr_c, in_df=tr_p, join_on="entity_id", train_size=0.8)
syn_c = child_model.sample(input_unique_ids=syn_p["entity_id"], input_df=syn_p.drop(columns=["entity_id"]))
syn_c.to_csv(out_dir / "syn_child.csv", index=False)
PY

python3 "${ROOT_DIR}/pipelines/P02_entity_mixed_holdout/evaluate.py" \
  --prepared-dir "${WORKDIR}/data/${DATASET}" \
  --syn-parent "${OUT_DIR}/syn_parent.csv" \
  --syn-child "${OUT_DIR}/syn_child.csv" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/p02_canonical_receipt.json"
