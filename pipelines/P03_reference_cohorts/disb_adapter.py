#!/usr/bin/env python3
"""Exact DISB WindowAxial packing/decoding adapter for P03_reference_cohorts."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

# Reuse exact WindowAxial packer/decoder contract from P02 without polluting sys.path
_P02_ADAPTER_PATH = Path(__file__).resolve().parent.parent / "P02_entity_mixed_holdout" / "disb_adapter.py"
_P02_SPEC = importlib.util.spec_from_file_location("_p02_disb_adapter", _P02_ADAPTER_PATH)
assert _P02_SPEC is not None and _P02_SPEC.loader is not None
_p02_mod = importlib.util.module_from_spec(_P02_SPEC)
sys.modules["_p02_disb_adapter"] = _p02_mod
_P02_SPEC.loader.exec_module(_p02_mod)
DISBEntityBatch = _p02_mod.DISBEntityBatch
decode_entity_batch = _p02_mod.decode_entity_batch
pack_entity_tables = _p02_mod.pack_entity_tables


def self_test() -> dict[str, object]:
    from prepare_data import COHORT_SPEC, generate_smoke_cohort

    out = {}
    for ds in ("cmapss", "ptbxl", "citi_bike", "walmart"):
        spec = COHORT_SPEC[ds]
        p_df, c_df = generate_smoke_cohort(ds, n_entities=8, seed=0)
        batch = pack_entity_tables(
            p_df, c_df, spec["cont_cols"], spec["cat_cols"], spec["parent_cols"], spec["time_col"], spec["W"]
        )
        rec = decode_entity_batch(batch, spec["cont_cols"], spec["cat_cols"], spec["time_col"])
        orig_sorted = c_df.sort_values(["entity_id", spec["time_col"]]).reset_index(drop=True)
        rec_sorted = rec.sort_values(["entity_id", spec["time_col"]]).reset_index(drop=True)
        assert len(orig_sorted) == len(rec_sorted), f"Row count mismatch on {ds}"
        max_cont_err = float(np.max(np.abs(orig_sorted[spec["cont_cols"]].to_numpy() - rec_sorted[spec["cont_cols"]].to_numpy())))
        assert max_cont_err < 1e-2, f"Round-trip continuous error on {ds}: {max_cont_err}"
        if spec["cat_cols"]:
            assert np.array_equal(orig_sorted[spec["cat_cols"]].to_numpy(), rec_sorted[spec["cat_cols"]].to_numpy())
        out[ds] = {
            "x_cont": list(batch.x_cont.shape),
            "x_cat": list(batch.x_cat.shape),
            "design_D": list(batch.design_D.shape),
            "active_fraction": float(batch.active_mask.mean()),
            "round_trip_max_cont_err": max_cont_err,
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="DISB WindowAxial adapter for P03_reference_cohorts.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
