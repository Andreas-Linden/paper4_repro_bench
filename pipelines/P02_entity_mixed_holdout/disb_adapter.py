#!/usr/bin/env python3
"""Exact DISB WindowAxial packing/decoding adapter for P02_entity_mixed_holdout.

Packing Contract:
  - Window length: W = 61 (Rossmann), W = 50 (Airbnb & Berka)
  - Continuous channels: x_cont (N, W, p) standardized strictly via train-only mean/std
  - Categorical channels: x_cat (N, W, q) zero-indexed integer codes
  - Active mask: active_mask (N, W) bool (1 on observed steps, 0 on trailing padding)
  - Supplied design: design_D (N, W, d_parent) static parent attributes broadcast over active steps
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DISBEntityBatch:
    entity_ids: np.ndarray      # (N,)
    x_cont: np.ndarray          # (N, W, p) float32
    x_cat: np.ndarray           # (N, W, q) int64
    active_mask: np.ndarray     # (N, W) bool
    design_D: np.ndarray        # (N, W, d_parent) float32
    scaler_mean: np.ndarray     # (p,)
    scaler_std: np.ndarray      # (p,)


def pack_entity_tables(
    parent_df: pd.DataFrame,
    child_df: pd.DataFrame,
    cont_cols: list[str],
    cat_cols: list[str],
    parent_cols: list[str],
    time_col: str,
    window_w: int,
    scaler_mean: np.ndarray | None = None,
    scaler_std: np.ndarray | None = None,
) -> DISBEntityBatch:
    parent_df = parent_df.sort_values("entity_id").reset_index(drop=True)
    child_df = child_df.sort_values(["entity_id", time_col]).reset_index(drop=True)
    eids = parent_df["entity_id"].to_numpy()
    n = len(eids)
    p = len(cont_cols)
    q = len(cat_cols)
    d_p = len(parent_cols)

    if scaler_mean is None or scaler_std is None:
        raw_all = child_df[cont_cols].to_numpy(dtype=np.float64)
        scaler_mean = raw_all.mean(axis=0)
        scaler_std = np.maximum(raw_all.std(axis=0), 1e-8)

    x_cont = np.zeros((n, window_w, p), dtype=np.float32)
    x_cat = np.zeros((n, window_w, q), dtype=np.int64)
    active_mask = np.zeros((n, window_w), dtype=bool)
    design_D = np.zeros((n, window_w, d_p), dtype=np.float32)

    grouped = {eid: grp for eid, grp in child_df.groupby("entity_id", sort=False)}
    p_vals = parent_df[parent_cols].to_numpy(dtype=np.float32)

    for i, eid in enumerate(eids):
        grp = grouped.get(eid)
        if grp is None or len(grp) == 0:
            continue
        L = min(len(grp), window_w)
        c_mat = grp[cont_cols].to_numpy(dtype=np.float64)[:L]
        x_cont[i, :L, :] = ((c_mat - scaler_mean[None, :]) / scaler_std[None, :]).astype(np.float32)
        if q > 0:
            x_cat[i, :L, :] = grp[cat_cols].to_numpy(dtype=np.int64)[:L]
        active_mask[i, :L] = True
        design_D[i, :L, :] = p_vals[i][None, :]

    return DISBEntityBatch(
        entity_ids=eids,
        x_cont=x_cont,
        x_cat=x_cat,
        active_mask=active_mask,
        design_D=design_D,
        scaler_mean=np.asarray(scaler_mean, dtype=np.float64),
        scaler_std=np.asarray(scaler_std, dtype=np.float64),
    )


def decode_entity_batch(
    batch: DISBEntityBatch, cont_cols: list[str], cat_cols: list[str], time_col: str = "step"
) -> pd.DataFrame:
    rows = []
    for i, eid in enumerate(batch.entity_ids):
        active_steps = np.flatnonzero(batch.active_mask[i])
        for t in active_steps:
            rec: dict[str, object] = {"entity_id": int(eid), time_col: int(t)}
            phys = batch.x_cont[i, t].astype(np.float64) * batch.scaler_std + batch.scaler_mean
            for j, col in enumerate(cont_cols):
                rec[col] = float(phys[j])
            for j, col in enumerate(cat_cols):
                rec[col] = int(batch.x_cat[i, t, j])
            rows.append(rec)
    return pd.DataFrame(rows)


def self_test() -> dict[str, object]:
    from prepare_data import DATASET_SPEC, generate_smoke_tables

    out = {}
    for ds in ("rossmann", "airbnb", "berka"):
        spec = DATASET_SPEC[ds]
        p_df, c_df = generate_smoke_tables(ds, n_train=8, n_test=4, seed=0)
        batch = pack_entity_tables(
            p_df, c_df, spec["cont_cols"], spec["cat_cols"], spec["parent_cols"], spec["time_col"], spec["W"]
        )
        rec = decode_entity_batch(batch, spec["cont_cols"], spec["cat_cols"], spec["time_col"])
        orig_sorted = c_df.sort_values(["entity_id", spec["time_col"]]).reset_index(drop=True)
        rec_sorted = rec.sort_values(["entity_id", spec["time_col"]]).reset_index(drop=True)
        assert len(orig_sorted) == len(rec_sorted), f"Row count mismatch on {ds}"
        max_cont_err = float(np.max(np.abs(orig_sorted[spec["cont_cols"]].to_numpy() - rec_sorted[spec["cont_cols"]].to_numpy())))
        assert max_cont_err < 1e-2, f"Round-trip continuous error too large on {ds}: {max_cont_err}"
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
    parser = argparse.ArgumentParser(description="DISB WindowAxial adapter for P02_entity_mixed_holdout.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
