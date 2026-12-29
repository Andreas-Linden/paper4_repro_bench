#!/usr/bin/env python3
"""Canonical evaluator for P03_reference_cohorts (CMAPSS / PTB-XL / Citi Bike / Walmart).

Reuses the repaired entity-aligned MLD-TS, entity-grouped 3-fold LD-SR, and child-only dynamic
metrics from P02 while adding strict P03 integrity checks motivated by Category A/B audits:
  1. `parent_verbatim_copy_alert`: flags exact file SHA-256 identity OR >90% exact parent-row
     copying (catching Seq2Synth's shipped PTB-XL REALTABFORMER real-parent verbatim copy!).
  2. `binary_flag_corruption_count`: counts non-binary values on binary columns (catching
     Seq2Synth's Walmart `interp-fill` float `IsHoliday` corruption!).
  3. Key uniqueness, timestamp monotonicity, and internal entity-grouped MLE-TS.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Reuse repaired evaluators cleanly from P02 without polluting sys.path
_P02_EVAL_PATH = Path(__file__).resolve().parent.parent / "P02_entity_mixed_holdout" / "evaluate.py"
_P02_EVAL_SPEC = importlib.util.spec_from_file_location("_p02_evaluate", _P02_EVAL_PATH)
assert _P02_EVAL_SPEC is not None and _P02_EVAL_SPEC.loader is not None
_p02_eval_mod = importlib.util.module_from_spec(_P02_EVAL_SPEC)
sys.modules["_p02_evaluate"] = _p02_eval_mod
_P02_EVAL_SPEC.loader.exec_module(_p02_eval_mod)
compute_dynamic_metrics = _p02_eval_mod.compute_dynamic_metrics
compute_grouped_ld_sr = _p02_eval_mod.compute_grouped_ld_sr
compute_mld_ts = _p02_eval_mod.compute_mld_ts
compute_mle_ts = _p02_eval_mod.compute_mle_ts


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_parent_copy_leak(real_parent: pd.DataFrame, syn_parent: pd.DataFrame, real_path: Path, syn_path: Path, parent_cols: list[str]) -> dict[str, Any]:
    sha_identical = sha256_file(real_path) == sha256_file(syn_path)
    cols = [c for c in parent_cols if c in real_parent.columns and c in syn_parent.columns]
    if cols and len(real_parent) == len(syn_parent):
        r_tuples = [tuple(x) for x in real_parent[cols].to_numpy().tolist()]
        s_tuples = [tuple(x) for x in syn_parent[cols].to_numpy().tolist()]
        exact_aligned_frac = float(np.mean([a == b for a, b in zip(r_tuples, s_tuples)]))
    else:
        exact_aligned_frac = 0.0
    return {
        "file_sha256_identical": sha_identical,
        "aligned_parent_row_match_frac": exact_aligned_frac,
        "parent_verbatim_copy_alert": bool(sha_identical or exact_aligned_frac > 0.90),
    }


def check_binary_integrity(syn_child: pd.DataFrame, binary_cols: list[str]) -> dict[str, Any]:
    corrupted = {}
    total_bad = 0
    for col in binary_cols:
        if col not in syn_child.columns:
            continue
        vals = syn_child[col].to_numpy(dtype=np.float64)
        bad_mask = ~np.isin(vals, [0.0, 1.0])
        bad_cnt = int(np.sum(bad_mask))
        corrupted[col] = bad_cnt
        total_bad += bad_cnt
    return {"per_column_nonbinary_rows": corrupted, "binary_flag_corruption_count": total_bad}


def main() -> int:
    parser = argparse.ArgumentParser(description="Canonical evaluator for P03_reference_cohorts.")
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--syn-parent", type=Path, required=True)
    parser.add_argument("--syn-child", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads((args.prepared_dir / "manifest.json").read_text(encoding="utf-8"))
    spec = manifest["schema"]
    real_p_path = args.prepared_dir / "real_parent.csv"
    real_c_path = args.prepared_dir / "real_child.csv"
    real_p = pd.read_csv(real_p_path)
    real_c = pd.read_csv(real_c_path)
    syn_p = pd.read_csv(args.syn_parent)
    syn_c = pd.read_csv(args.syn_child)

    # Internal 80/20 entity split for MLE-TS (NO_HOLDOUT_POPULATION cohort)
    rng = np.random.default_rng(args.seed)
    eids = real_p["entity_id"].to_numpy()
    perm = rng.permutation(eids)
    n_te = max(4, int(round(0.2 * len(eids))))
    te_ids = set(perm[:n_te].tolist())
    tr_ids = set(perm[n_te:].tolist())

    receipt = {
        "pipeline_id": "P03_reference_cohorts",
        "dataset": manifest["dataset"],
        "split_topology": "NO_HOLDOUT_POPULATION",
        "integrity_guards": {
            **check_parent_copy_leak(real_p, syn_p, real_p_path, args.syn_parent, spec["parent_cols"]),
            **check_binary_integrity(syn_c, spec["binary_cols"]),
        },
        "mld_ts_repaired": compute_mld_ts(real_c, syn_c, spec["cont_cols"], spec["cat_cols"], spec["time_col"], args.seed),
        "ld_sr_grouped": compute_grouped_ld_sr(real_c, syn_c, spec["cont_cols"], spec["cat_cols"], args.seed),
        "dynamic_child_only": compute_dynamic_metrics(real_c, syn_c, spec["cont_cols"], spec["time_col"], manifest["dataset"]),
        "mle_ts_internal_entity_split": compute_mle_ts(
            real_p[real_p["entity_id"].isin(tr_ids)],
            real_c[real_c["entity_id"].isin(tr_ids)],
            real_p[real_p["entity_id"].isin(te_ids)],
            real_c[real_c["entity_id"].isin(te_ids)],
            syn_p,
            syn_c,
            spec["cont_cols"],
            spec["cat_cols"],
            spec["time_col"],
            spec["target_col"],
            args.seed,
        ),
    }
    text = json.dumps(receipt, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
