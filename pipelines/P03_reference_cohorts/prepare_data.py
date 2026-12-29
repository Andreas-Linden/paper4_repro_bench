#!/usr/bin/env python3
"""From-scratch NO_HOLDOUT_POPULATION cohort preparer & SHA-256 manifest builder for P03_reference_cohorts.

Enforces:
  1. Canonical ascending `(entity_id, step)` ordering on Citi Bike & Walmart.
  2. Strict integer binary `{0, 1}` enforcement on Walmart `IsHoliday` (never interpolated floats).
  3. Full reference cohort statistics & SHA-256 parent-table fingerprint to detect verbatim parent leaks.
  4. Offline `--smoke-synthetic` fixture mode for all 4 cohorts (`cmapss`, `ptbxl`, `citi_bike`, `walmart`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

COHORT_SPEC: dict[str, dict[str, Any]] = {
    "cmapss": {
        "W": 120,
        "cont_cols": ["s_2", "s_3", "s_4", "s_7", "s_11", "s_12"],
        "cat_cols": ["op_regime"],
        "binary_cols": [],
        "parent_cols": ["engine_cluster"],
        "time_col": "step",
        "target_col": "early_failure",
    },
    "ptbxl": {
        "W": 100,
        "cont_cols": ["lead_I", "lead_II", "lead_V1", "lead_V5"],
        "cat_cols": [],
        "binary_cols": [],
        "parent_cols": ["age", "sex", "diagnostic_superclass"],
        "time_col": "step",
        "target_col": "sex",
    },
    "citi_bike": {
        "W": 80,
        "cont_cols": ["tripduration", "start_lat", "start_lng"],
        "cat_cols": ["usertype", "gender"],
        "binary_cols": ["usertype"],
        "parent_cols": ["bike_tier"],
        "time_col": "step",
        "target_col": "heavy_bike",
    },
    "walmart": {
        "W": 143,
        "cont_cols": ["Temperature", "Fuel_Price", "CPI", "Unemployment", "Weekly_Sales"],
        "cat_cols": ["IsHoliday"],
        "binary_cols": ["IsHoliday"],
        "parent_cols": ["Type", "Size"],
        "time_col": "step",
        "target_col": "high_volume_store",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_smoke_cohort(dataset: str, n_entities: int = 36, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    p_rows, c_rows = [], []

    if dataset == "ptbxl":
        w = 100
        t = np.linspace(0.0, 4.0 * np.pi, w)
        for eid in range(1, n_entities + 1):
            age = float(rng.integers(25, 85))
            sex = int(rng.integers(0, 2))
            diag = int(rng.integers(0, 5))
            hr = 1.0 + 0.15 * sex + 0.08 * diag
            l1 = np.sin(hr * t) + 0.3 * np.sin(3 * hr * t) + rng.normal(0, 0.05, size=w)
            l2 = 0.8 * np.cos(hr * t) + rng.normal(0, 0.05, size=w)
            v1 = -0.6 * l1 + 0.2 * l2 + rng.normal(0, 0.05, size=w)
            v5 = 0.7 * l1 + 0.4 * l2 + rng.normal(0, 0.05, size=w)
            p_rows.append({"entity_id": eid, "age": age, "sex": sex, "diagnostic_superclass": diag})
            for k in range(w):
                c_rows.append(
                    {
                        "entity_id": eid,
                        "step": k,
                        "lead_I": round(float(l1[k]), 4),
                        "lead_II": round(float(l2[k]), 4),
                        "lead_V1": round(float(v1[k]), 4),
                        "lead_V5": round(float(v5[k]), 4),
                    }
                )
    elif dataset == "walmart":
        w = 143
        for eid in range(1, n_entities + 1):
            stype = int(rng.integers(0, 3))
            size = float(rng.integers(40000, 210000))
            sales_base = 12000.0 + 0.12 * size
            sales_vals = []
            for k in range(w):
                is_hol = 1 if (k % 52) in (6, 35, 46, 51) else 0
                temp = 55.0 + 22.0 * np.sin(2 * np.pi * k / 52.0) + rng.normal(0, 3.0)
                fuel = 3.1 + 0.004 * k + rng.normal(0, 0.05)
                cpi = 190.0 + 0.1 * k + rng.normal(0, 0.5)
                unemp = 7.5 - 0.008 * k + rng.normal(0, 0.1)
                ws = max(500.0, sales_base * (1.0 + 0.25 * is_hol) + rng.normal(0, 1200.0))
                sales_vals.append(ws)
                c_rows.append(
                    {
                        "entity_id": eid,
                        "step": k,
                        "Temperature": round(float(temp), 2),
                        "Fuel_Price": round(float(fuel), 3),
                        "CPI": round(float(cpi), 2),
                        "Unemployment": round(float(unemp), 2),
                        "Weekly_Sales": round(float(ws), 2),
                        "IsHoliday": int(is_hol),
                    }
                )
            p_rows.append(
                {
                    "entity_id": eid,
                    "Type": stype,
                    "Size": size,
                    "high_volume_store": int(np.mean(sales_vals) > 27000.0),
                }
            )
    elif dataset == "cmapss":
        for eid in range(1, n_entities + 1):
            cluster = int(rng.integers(0, 3))
            length = int(rng.integers(45, 121))
            t_norm = np.linspace(0.0, 1.0, length)
            deg = np.exp(2.2 * t_norm) - 1.0
            p_rows.append({"entity_id": eid, "engine_cluster": cluster, "early_failure": int(length < 80)})
            for k in range(length):
                c_rows.append(
                    {
                        "entity_id": eid,
                        "step": k,
                        "s_2": round(float(642.0 + 0.4 * deg[k] + rng.normal(0, 0.2)), 3),
                        "s_3": round(float(1585.0 + 3.0 * deg[k] + rng.normal(0, 1.2)), 3),
                        "s_4": round(float(1400.0 + 4.5 * deg[k] + rng.normal(0, 1.5)), 3),
                        "s_7": round(float(554.0 - 0.5 * deg[k] + rng.normal(0, 0.3)), 3),
                        "s_11": round(float(47.2 + 0.25 * deg[k] + rng.normal(0, 0.1)), 3),
                        "s_12": round(float(522.0 - 0.4 * deg[k] + rng.normal(0, 0.2)), 3),
                        "op_regime": int((k // 15 + cluster) % 3),
                    }
                )
    elif dataset == "citi_bike":
        for eid in range(1, n_entities + 1):
            tier = int(rng.integers(0, 3))
            length = int(rng.integers(20, 81))
            p_rows.append({"entity_id": eid, "bike_tier": tier, "heavy_bike": int(length >= 50)})
            for k in range(length):
                c_rows.append(
                    {
                        "entity_id": eid,
                        "step": k,
                        "tripduration": round(float(max(60.0, rng.lognormal(6.3, 0.6))), 1),
                        "start_lat": round(float(40.73 + rng.normal(0, 0.015)), 5),
                        "start_lng": round(float(-73.99 + rng.normal(0, 0.015)), 5),
                        "usertype": int(rng.integers(0, 2)),
                        "gender": int(rng.integers(0, 3)),
                    }
                )
    else:
        raise ValueError(f"Unsupported P03 dataset: {dataset}")

    return pd.DataFrame(p_rows), pd.DataFrame(c_rows)


def prepare_and_write(
    dataset: str, parent_df: pd.DataFrame, child_df: pd.DataFrame, out_dir: Path, mode: str = "smoke_synthetic"
) -> dict[str, Any]:
    spec = COHORT_SPEC[dataset]
    parent_df = parent_df.sort_values("entity_id").reset_index(drop=True)
    child_df = child_df.sort_values(["entity_id", spec["time_col"]]).reset_index(drop=True)

    # Validate strict binary columns (e.g. Walmart IsHoliday)
    for bcol in spec["binary_cols"]:
        vals = set(child_df[bcol].dropna().unique().tolist())
        if not vals.issubset({0, 1, 0.0, 1.0}):
            raise ValueError(f"Binary column {bcol!r} corrupted with non-binary values: {sorted(vals)}")
        child_df[bcol] = child_df[bcol].astype(int)

    ds_dir = out_dir / dataset
    ds_dir.mkdir(parents=True, exist_ok=True)
    p_path = ds_dir / "real_parent.csv"
    c_path = ds_dir / "real_child.csv"
    parent_df.to_csv(p_path, index=False)
    child_df.to_csv(c_path, index=False)

    scaler_stats = {}
    for col in spec["cont_cols"]:
        v = child_df[col].to_numpy(dtype=np.float64)
        scaler_stats[col] = {"mean": float(v.mean()), "std": float(max(v.std(), 1e-8))}

    manifest = {
        "pipeline_id": "P03_reference_cohorts",
        "dataset": dataset,
        "mode": mode,
        "split_topology": "NO_HOLDOUT_POPULATION",
        "n_entities": int(len(parent_df)),
        "n_child_rows": int(len(child_df)),
        "schema": spec,
        "scaler_stats": scaler_stats,
        "files": {
            "real_parent.csv": {"sha256": sha256_file(p_path), "bytes": p_path.stat().st_size},
            "real_child.csv": {"sha256": sha256_file(c_path), "bytes": c_path.stat().st_size},
        },
    }
    (ds_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare NO_HOLDOUT_POPULATION cohorts for P03_reference_cohorts.")
    parser.add_argument("--dataset", choices=sorted(COHORT_SPEC.keys()), default="ptbxl")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--parent-csv", type=Path, default=None)
    parser.add_argument("--child-csv", type=Path, default=None)
    parser.add_argument("--smoke-synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.smoke_synthetic:
        p_df, c_df = generate_smoke_cohort(args.dataset, seed=args.seed)
        mode = "smoke_synthetic"
    elif args.parent_csv and args.child_csv:
        p_df = pd.read_csv(args.parent_csv)
        c_df = pd.read_csv(args.child_csv)
        mode = "csv_input"
    else:
        raise ValueError("Provide --smoke-synthetic or both --parent-csv and --child-csv.")

    manifest = prepare_and_write(args.dataset, p_df, c_df, args.out_dir, mode=mode)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
