#!/usr/bin/env python3
"""From-scratch ENTITY_HOLDOUT split builder and SHA-256 manifest emitter for P02_entity_mixed_holdout.

Enforces:
  1. Disjoint parent-entity holdout (Rossmann 892/223, Airbnb 8000/2000, Berka 3600/900)
     with zero overlap between train and test entity IDs.
  2. Strictly ascending temporal order within every entity (fixing TabDiT Rossmann reversal).
  3. Strictly train-only scaler/vocabulary statistics (zero test leakage).
  4. Offline `--smoke-synthetic` fixture mode for all 3 datasets for local CI/Mac verification.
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

DATASET_SPEC: dict[str, dict[str, Any]] = {
    "rossmann": {
        "train_entities": 892,
        "test_entities": 223,
        "W": 61,
        "cont_cols": ["Sales", "Customers"],
        "cat_cols": ["DayOfWeek", "Open", "Promo", "StateHoliday", "SchoolHoliday"],
        "parent_cols": ["StoreType", "Assortment", "CompetitionDistance", "Promo2"],
        "time_col": "step",
        "target_col": "high_sales_store",
    },
    "airbnb": {
        "train_entities": 8000,
        "test_entities": 2000,
        "W": 50,
        "cont_cols": ["secs_elapsed"],
        "cat_cols": ["action", "action_type", "action_detail", "device_type"],
        "parent_cols": ["gender", "age", "signup_method", "language"],
        "time_col": "step",
        "target_col": "engaged_user",
    },
    "berka": {
        "train_entities": 3600,
        "test_entities": 900,
        "W": 50,
        "cont_cols": ["amount", "balance", "delta_days"],
        "cat_cols": ["type", "operation", "k_symbol"],
        "parent_cols": ["district_id", "frequency", "account_age_days"],
        "time_col": "step",
        "target_col": "high_balance_account",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_smoke_tables(
    dataset: str, n_train: int = 48, n_test: int = 16, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic mixed-type parent + child tables matching exact P02 schemas."""
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test
    parent_rows = []
    child_rows = []

    if dataset == "rossmann":
        w = 61
        for eid in range(1, n_total + 1):
            st = int(rng.integers(0, 4))
            assort = int(rng.integers(0, 3))
            comp_dist = float(np.round(rng.lognormal(7.5, 1.0), 1))
            promo2 = int(rng.integers(0, 2))
            base_level = 4500.0 + 1800.0 * st + 600.0 * assort
            sales_hist = []
            for t in range(w):
                dow = (t % 7) + 1  # 1..7 where 7=Sunday
                is_open = 0 if dow == 7 and st != 1 else 1
                promo = 1 if (t % 14) < 5 else 0
                shol = 0
                schol = 1 if t >= 45 else 0
                if is_open == 0:
                    sales, cust = 0.0, 0.0
                else:
                    prev = sales_hist[-1] if sales_hist else base_level
                    ar = 0.35 * prev + 0.65 * base_level * (1.0 + 0.25 * promo)
                    sales = float(max(100.0, ar + rng.normal(0.0, 350.0)))
                    cust = float(max(10.0, sales / 9.5 + rng.normal(0.0, 35.0)))
                sales_hist.append(sales)
                child_rows.append(
                    {
                        "entity_id": eid,
                        "step": t,
                        "Sales": round(sales, 2),
                        "Customers": round(cust, 1),
                        "DayOfWeek": dow,
                        "Open": is_open,
                        "Promo": promo,
                        "StateHoliday": shol,
                        "SchoolHoliday": schol,
                    }
                )
            parent_rows.append(
                {
                    "entity_id": eid,
                    "StoreType": st,
                    "Assortment": assort,
                    "CompetitionDistance": comp_dist,
                    "Promo2": promo2,
                    "high_sales_store": int(np.mean(sales_hist) > 6500.0),
                }
            )
    elif dataset == "airbnb":
        for eid in range(1, n_total + 1):
            gender = int(rng.integers(0, 3))
            age = float(rng.integers(20, 68))
            signup = int(rng.integers(0, 3))
            lang = int(rng.integers(0, 4))
            length = int(rng.integers(5, 51))
            secs = np.abs(rng.lognormal(5.5 + 0.2 * signup, 1.1, size=length))
            # Induce positive autocorrelation in secs_elapsed
            for t in range(1, length):
                secs[t] = 0.55 * secs[t - 1] + 0.45 * secs[t]
            for t in range(length):
                child_rows.append(
                    {
                        "entity_id": eid,
                        "step": t,
                        "secs_elapsed": round(float(secs[t]), 2),
                        "action": int((t + signup) % 6),
                        "action_type": int((t // 3) % 4),
                        "action_detail": int((t + gender) % 5),
                        "device_type": int(rng.integers(0, 4)),
                    }
                )
            parent_rows.append(
                {
                    "entity_id": eid,
                    "gender": gender,
                    "age": age,
                    "signup_method": signup,
                    "language": lang,
                    "engaged_user": int(np.mean(secs) > 450.0),  # Non-trivial target (no n_sessions leak!)
                }
            )
    elif dataset == "berka":
        for eid in range(1, n_total + 1):
            dist = int(rng.integers(1, 20))
            freq = int(rng.integers(0, 3))
            acct_age = float(rng.integers(100, 1800))
            length = int(rng.integers(8, 51))
            bal = float(rng.uniform(5000.0, 35000.0))
            bals = []
            for t in range(length):
                ttype = int(rng.integers(0, 2))  # 0=credit, 1=withdrawal
                amt = float(max(50.0, rng.lognormal(7.0, 0.7)))
                bal = bal + amt if ttype == 0 else max(0.0, bal - 0.6 * amt)
                dt = float(rng.integers(0, 15))  # strictly nonnegative delta_days >= 0
                bals.append(bal)
                child_rows.append(
                    {
                        "entity_id": eid,
                        "step": t,
                        "amount": round(amt, 2),
                        "balance": round(bal, 2),
                        "delta_days": dt,
                        "type": ttype,
                        "operation": int(rng.integers(0, 4)),
                        "k_symbol": int(rng.integers(0, 4)),
                    }
                )
            parent_rows.append(
                {
                    "entity_id": eid,
                    "district_id": dist,
                    "frequency": freq,
                    "account_age_days": acct_age,
                    "high_balance_account": int(np.mean(bals) > 25000.0),
                }
            )
    else:
        raise ValueError(f"Unsupported P02 dataset: {dataset}")

    return pd.DataFrame(parent_rows), pd.DataFrame(child_rows)


def split_and_write(
    dataset: str,
    parent_df: pd.DataFrame,
    child_df: pd.DataFrame,
    out_dir: Path,
    seed: int = 42,
    test_ratio: float = 0.2,
    mode: str = "smoke_synthetic",
) -> dict[str, Any]:
    spec = DATASET_SPEC[dataset]
    parent_df = parent_df.sort_values("entity_id").reset_index(drop=True)
    child_df = child_df.sort_values(["entity_id", spec["time_col"]]).reset_index(drop=True)

    eids = parent_df["entity_id"].to_numpy()
    if len(np.unique(eids)) != len(eids):
        raise ValueError("Duplicate entity_id in parent table")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(eids)
    n_test = int(round(len(eids) * test_ratio))
    test_ids = set(perm[:n_test].tolist())
    train_ids = set(perm[n_test:].tolist())
    assert train_ids.isdisjoint(test_ids), "ENTITY_HOLDOUT violation: overlapping entities!"

    tr_parent = parent_df[parent_df["entity_id"].isin(train_ids)].sort_values("entity_id").reset_index(drop=True)
    te_parent = parent_df[parent_df["entity_id"].isin(test_ids)].sort_values("entity_id").reset_index(drop=True)
    tr_child = child_df[child_df["entity_id"].isin(train_ids)].sort_values(["entity_id", spec["time_col"]]).reset_index(drop=True)
    te_child = child_df[child_df["entity_id"].isin(test_ids)].sort_values(["entity_id", spec["time_col"]]).reset_index(drop=True)

    # Fit continuous scalers strictly on train child rows (zero test leakage)
    scaler_stats: dict[str, dict[str, float]] = {}
    for col in spec["cont_cols"]:
        vals = tr_child[col].to_numpy(dtype=np.float64)
        scaler_stats[col] = {
            "mean": float(np.mean(vals)),
            "std": float(max(np.std(vals), 1e-8)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    ds_dir = out_dir / dataset
    ds_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "train_parent.csv": tr_parent,
        "train_child.csv": tr_child,
        "test_parent.csv": te_parent,
        "test_child.csv": te_child,
    }
    file_hashes: dict[str, Any] = {}
    for fname, df in outputs.items():
        fpath = ds_dir / fname
        df.to_csv(fpath, index=False)
        file_hashes[fname] = {"sha256": sha256_file(fpath), "rows": int(len(df)), "bytes": fpath.stat().st_size}

    manifest = {
        "pipeline_id": "P02_entity_mixed_holdout",
        "dataset": dataset,
        "mode": mode,
        "split_topology": "ENTITY_HOLDOUT",
        "seed": seed,
        "disjoint_verified": True,
        "train_entities": int(len(tr_parent)),
        "test_entities": int(len(te_parent)),
        "schema": spec,
        "train_only_scaler_stats": scaler_stats,
        "files": file_hashes,
    }
    (ds_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare ENTITY_HOLDOUT splits for P02_entity_mixed_holdout.")
    parser.add_argument("--dataset", choices=sorted(DATASET_SPEC.keys()), default="rossmann")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--parent-csv", type=Path, default=None)
    parser.add_argument("--child-csv", type=Path, default=None)
    parser.add_argument("--smoke-synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.smoke_synthetic:
        p_df, c_df = generate_smoke_tables(args.dataset, seed=args.seed)
        mode = "smoke_synthetic"
    elif args.parent_csv and args.child_csv:
        p_df = pd.read_csv(args.parent_csv)
        c_df = pd.read_csv(args.child_csv)
        mode = "csv_input"
    else:
        raise ValueError("Provide --smoke-synthetic or both --parent-csv and --child-csv.")

    manifest = split_and_write(args.dataset, p_df, c_df, args.out_dir, seed=args.seed, mode=mode)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
